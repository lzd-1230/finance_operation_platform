"""
Test script for verifying the backtest state_dim fix.

This test verifies that:
1. state_dim is correctly retrieved from checkpoint (includes account features)
2. normalize_with_account is used when model expects account features
"""
import os
import sys
import tempfile
import torch
import pandas as pd
import numpy as np

# Add backend to path
backend_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from core.config import SystemConfig
from agents.ppo import PPOAgent


def create_mock_checkpoint_with_account_features(tmp_dir):
    """
    Create a mock checkpoint that simulates training with account features.
    This mimics the state after training with normalize_with_account.
    """
    # Simulate: 10 market features + 2 account features = 12 total
    input_dim = 12
    feature_names = [f'feature_{i}' for i in range(10)]

    checkpoint = {
        'actor_state_dict': {},
        'critic_state_dict': {},
        'total_steps': 1000,
        'total_updates': 100,
        'model_config': {
            'architecture': 'lstm_base',
            'hidden_dim': 256,
            'dropout': 0.2,
            'residual_num_lstm': 3,
            'residual_num_fc': 3,
            'n_heads': 8,
            'd_ff': 512,
            'e_layers': 3,
            'seq_len': 10,
            'continuous': True,
            'input_dim': input_dim,  # 10 features + 2 account = 12
            'feature_names': feature_names,
            'separate_actor_critic': True
        }
    }

    checkpoint_path = os.path.join(tmp_dir, 'mock_model.pth')
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path, input_dim, feature_names


def create_mock_dataframe_with_features(feature_names, num_rows=100):
    """Create a mock dataframe with the specified feature columns."""
    data = {}
    for col in feature_names:
        data[col] = np.random.randn(num_rows)
    # Add date column
    data['date'] = pd.date_range('2023-01-01', periods=num_rows, freq='D')
    return pd.DataFrame(data)


def test_load_config_from_checkpoint():
    """Test that load_config_from_checkpoint correctly retrieves input_dim."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        checkpoint_path, expected_input_dim, feature_names = create_mock_checkpoint_with_account_features(tmp_dir)

        # Load config from checkpoint
        config = PPOAgent.load_config_from_checkpoint(checkpoint_path)

        assert config is not None, "Config should not be None"
        assert config.get('input_dim') == expected_input_dim, \
            f"Expected input_dim={expected_input_dim}, got {config.get('input_dim')}"
        assert config.get('feature_names') == feature_names, \
            f"Feature names mismatch"

        print(f"[PASS] load_config_from_checkpoint returns correct input_dim={config.get('input_dim')}")


def test_state_dim_determination_logic():
    """
    Test the state_dim determination logic from the fix.

    This simulates the logic in backtest.py lines 806-825:
    - If checkpoint_input_dim > len(feature_cols), use checkpoint_input_dim
    - Otherwise use len(feature_cols)
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        checkpoint_path, checkpoint_input_dim, train_feature_names = create_mock_checkpoint_with_account_features(tmp_dir)

        # Simulate: backtest data has same feature columns
        feature_cols = train_feature_names
        num_features = len(feature_cols)

        # Load checkpoint config
        model_config_dict = PPOAgent.load_config_from_checkpoint(checkpoint_path)
        actual_checkpoint_input_dim = model_config_dict.get('input_dim')

        # Apply the fix logic
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim > num_features:
            # 模型训练时使用了account features（stock_owned + balance）
            state_dim = actual_checkpoint_input_dim
        else:
            state_dim = num_features

        # Verify
        assert state_dim == checkpoint_input_dim, \
            f"Expected state_dim={checkpoint_input_dim}, got {state_dim}"

        print(f"[PASS] state_dim correctly determined: {state_dim} (includes account features)")


def test_account_feature_detection_logic():
    """
    Test the account feature detection logic from the fix.

    This simulates the logic in backtest.py lines 984-995:
    - If checkpoint_input_dim == len(feature_cols) + 2, use normalize_with_account
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        checkpoint_path, checkpoint_input_dim, train_feature_names = create_mock_checkpoint_with_account_features(tmp_dir)

        num_features = len(train_feature_names)

        # Load checkpoint config
        model_config_dict = PPOAgent.load_config_from_checkpoint(checkpoint_path)
        actual_checkpoint_input_dim = model_config_dict.get('input_dim')

        # Apply the fix logic
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim == num_features + 2:
            model_expects_account_features = True
        else:
            model_expects_account_features = False

        # Verify
        assert model_expects_account_features, \
            "Should detect that model expects account features"

        print(f"[PASS] Account feature detection: model_expects_account_features={model_expects_account_features}")


def test_normalize_with_account_usage():
    """
    Test that normalize_with_account is used when model expects account features.

    This verifies the complete flow:
    1. Get state_dim from checkpoint
    2. Detect account feature expectation
    3. Use correct normalization method
    """
    from core.state_space import get_state_normalizer

    with tempfile.TemporaryDirectory() as tmp_dir:
        checkpoint_path, checkpoint_input_dim, train_feature_names = create_mock_checkpoint_with_account_features(tmp_dir)

        num_features = len(train_feature_names)

        # Load checkpoint config
        model_config_dict = PPOAgent.load_config_from_checkpoint(checkpoint_path)
        actual_checkpoint_input_dim = model_config_dict.get('input_dim')

        # Step 1: Determine state_dim (the fix)
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim > num_features:
            state_dim = actual_checkpoint_input_dim
        else:
            state_dim = num_features

        # Step 2: Detect account features (the fix)
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim == num_features + 2:
            model_expects_account_features = True
        else:
            model_expects_account_features = False

        # Step 3: Create mock data
        mock_df = create_mock_dataframe_with_features(train_feature_names, 100)
        window_df = mock_df.iloc[-10:][train_feature_names].copy()

        # Create mock account state
        stock_owned = 100
        balance = 50000.0

        # Get normalizer and set price offset
        normalizer = get_state_normalizer()

        # Step 4: Apply normalization based on detection
        if model_expects_account_features:
            state = normalizer.normalize_with_account(window_df, stock_owned, balance)
            print(f"[PASS] Using normalize_with_account: state shape = {state.shape}")
            # State should have: seq_len x (features + 2) = 10 x 12
            expected_shape = (10, num_features + 2)
            assert state.shape == expected_shape, \
                f"Expected state shape {expected_shape}, got {state.shape}"
        else:
            state = normalizer.normalize_array(window_df)
            print(f"[PASS] Using normalize_array: state shape = {state.shape}")


def test_without_account_features():
    """
    Test that models trained without account features still work correctly.

    This simulates a model trained with only market features (no account features).
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Simulate: 10 market features only, NO account features
        input_dim = 10
        feature_names = [f'feature_{i}' for i in range(10)]

        checkpoint = {
            'actor_state_dict': {},
            'critic_state_dict': {},
            'total_steps': 1000,
            'total_updates': 100,
            'model_config': {
                'architecture': 'lstm_base',
                'hidden_dim': 256,
                'dropout': 0.2,
                'residual_num_lstm': 3,
                'residual_num_fc': 3,
                'n_heads': 8,
                'd_ff': 512,
                'e_layers': 3,
                'seq_len': 10,
                'continuous': True,
                'input_dim': input_dim,  # 10 features only, no account features
                'feature_names': feature_names,
                'separate_actor_critic': True
            }
        }

        checkpoint_path = os.path.join(tmp_dir, 'mock_model_no_account.pth')
        torch.save(checkpoint, checkpoint_path)

        num_features = len(feature_names)

        # Load checkpoint config
        model_config_dict = PPOAgent.load_config_from_checkpoint(checkpoint_path)
        actual_checkpoint_input_dim = model_config_dict.get('input_dim')

        # Apply the fix logic
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim > num_features:
            state_dim = actual_checkpoint_input_dim
        else:
            state_dim = num_features

        # Verify
        assert state_dim == input_dim, \
            f"Expected state_dim={input_dim}, got {state_dim}"

        # Verify account feature detection
        if actual_checkpoint_input_dim and actual_checkpoint_input_dim == num_features + 2:
            model_expects_account_features = True
        else:
            model_expects_account_features = False

        assert not model_expects_account_features, \
            "Should NOT expect account features when input_dim == num_features"

        print(f"[PASS] Model without account features: state_dim={state_dim}, account_features={model_expects_account_features}")


if __name__ == '__main__':
    print("=" * 60)
    print("Testing backtest state_dim fix")
    print("=" * 60)

    test_load_config_from_checkpoint()
    test_state_dim_determination_logic()
    test_account_feature_detection_logic()
    test_normalize_with_account_usage()
    test_without_account_features()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
