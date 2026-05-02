"""
Test script for new technical indicators implementation.

This script validates:
1. New technical indicator calculations in DataPreprocessor
2. Updated state space configuration in StateNormalizer
3. PPO agent weight loading with strict=False compatibility
"""

import sys
import os
import numpy as np
import pandas as pd
import torch

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_preprocessor_indicators():
    """Test new technical indicator calculations."""
    print("=" * 60)
    print("Testing DataPreprocessor - New Indicators")
    print("=" * 60)

    from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS

    # Create test data with enough rows for all indicators
    dates = pd.date_range('2024-01-01', periods=300)
    np.random.seed(42)
    base_price = 100

    df = pd.DataFrame({
        'date': dates,
        'open': base_price + np.random.randn(300).cumsum(),
        'close': base_price + np.random.randn(300).cumsum(),
        'high': base_price + np.random.randn(300).cumsum() + 2,
        'low': base_price + np.random.randn(300).cumsum() - 2,
        'volume': np.random.randint(1000000, 10000000, 300),
    })

    preprocessor = DataPreprocessor()

    # Test all indicators in TRAINING_INDICATORS
    result = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)

    new_cols = [c for c in result.columns if c not in df.columns]

    print(f"\nTRAINING_INDICATORS list:")
    for ind in TRAINING_INDICATORS:
        print(f"  - {ind}")

    print(f"\nGenerated columns: {len(new_cols)}")
    for col in new_cols:
        if col in result.columns:
            non_null = result[col].notna().sum()
            print(f"  - {col}: {non_null} non-null values")

    # Validate each indicator
    tests_passed = 0
    tests_total = 0

    # Test RSI-14 range
    tests_total += 1
    if 'rsi_14' in result.columns:
        rsi_valid = (result['rsi_14'].dropna() >= 0).all() and (result['rsi_14'].dropna() <= 100).all()
        if rsi_valid:
            print("\n[PASS] RSI-14: values in 0-100 range")
            tests_passed += 1
        else:
            print(f"\n[FAIL] RSI-14: invalid range - min={result['rsi_14'].min():.2f}, max={result['rsi_14'].max():.2f}")
    else:
        print("\n[FAIL] RSI-14: column not found")

    # Test KDJ range
    tests_total += 1
    for kdj_col in ['kdj_k', 'kdj_d', 'kdj_j']:
        if kdj_col in result.columns:
            kdj_valid = (result[kdj_col].dropna() >= 0).all() and (result[kdj_col].dropna() <= 100).all()
            if kdj_valid:
                print(f"[PASS] {kdj_col}: values in 0-100 range")
            else:
                print(f"[FAIL] {kdj_col}: invalid range")
                kdj_valid = False
            if kdj_col == 'kdj_k':
                if kdj_valid:
                    tests_passed += 1
        else:
            print(f"[FAIL] {kdj_col}: column not found")

    # Test WR range (-100 to 0)
    tests_total += 1
    if 'wr' in result.columns:
        wr_valid = (result['wr'].dropna() >= -100).all() and (result['wr'].dropna() <= 0).all()
        if wr_valid:
            print("[PASS] WR (Williams %R): values in -100 to 0 range")
            tests_passed += 1
        else:
            print(f"[FAIL] WR: invalid range - min={result['wr'].min():.2f}, max={result['wr'].max():.2f}")
    else:
        print("[FAIL] WR: column not found")

    # Test ATR (should be positive)
    tests_total += 1
    if 'atr' in result.columns:
        atr_valid = (result['atr'].dropna() >= 0).all()
        if atr_valid:
            print("[PASS] ATR: all positive values")
            tests_passed += 1
        else:
            print(f"[FAIL] ATR: contains negative values - min={result['atr'].min():.2f}")
    else:
        print("[FAIL] ATR: column not found")

    print(f"\n{'='*60}")
    print(f"Preprocessor Tests: {tests_passed}/{tests_total} passed")
    print(f"{'='*60}")

    return tests_passed == tests_total


def test_state_normalizer():
    """Test updated StateNormalizer with new column categories."""
    print("\n" + "=" * 60)
    print("Testing StateNormalizer - New Column Categories")
    print("=" * 60)

    from core.state_space import StateNormalizer

    normalizer = StateNormalizer()

    # Get feature info
    info = normalizer.get_feature_info()

    print("\nNew Scaling Constants:")
    for key, value in info['scaling_constants'].items():
        print(f"  {key}: {value}")

    print("\nNew Column Categories:")
    for category, cols in info['column_categories'].items():
        print(f"  {category}: {len(cols)} columns")

    # Test scaling for new columns
    tests_passed = 0
    tests_total = 0

    # Test ATR scale
    tests_total += 1
    atr_scale = normalizer.get_column_scale('atr')
    if atr_scale == normalizer.scaling.ATR_SCALE:
        print(f"\n[PASS] ATR scale: {atr_scale} (matches ATR_SCALE)")
        tests_passed += 1
    else:
        print(f"\n[FAIL] ATR scale: {atr_scale} (expected {normalizer.scaling.ATR_SCALE})")

    # Test normalization with new columns
    print("\nTesting normalization with new columns:")
    test_df = pd.DataFrame({
        'atr': [5.0, 6.0, 7.0],
        'kdj_k': [50.0, 60.0, 70.0],
        'wr': [-50.0, -40.0, -30.0],
        'rsi_14': [30.0, 50.0, 70.0],
    })

    normalized = normalizer.normalize(test_df)

    tests_total += 1
    if not normalized.isna().any().any():
        print("[PASS] Normalization: no NaN values produced")
        tests_passed += 1
    else:
        print("[FAIL] Normalization: produced NaN values")

    print(f"\n{'='*60}")
    print(f"StateNormalizer Tests: {tests_passed}/{tests_total} passed")
    print(f"{'='*60}")

    return tests_passed == tests_total


def test_ppo_weight_loading():
    """Test PPO agent weight loading with strict=False."""
    print("\n" + "=" * 60)
    print("Testing PPO Agent - Partial Weight Loading")
    print("=" * 60)

    from agents.ppo import PPOAgent
    from core.config import TrainingConfig, ModelConfig

    # Create a small model for testing
    training_config = TrainingConfig(K_epochs=1, update_num=1)
    model_config = ModelConfig(hidden_dim=64, residual_num_lstm=1, residual_num_fc=1)

    # Create agent with original dimensions
    agent = PPOAgent(
        state_dim=17,
        action_dim=21,
        training_config=training_config,
        model_config=model_config,
        continuous=True
    )

    # Save a checkpoint
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
        checkpoint_path = f.name

    # Create a mock checkpoint with state dict
    checkpoint = {
        'policy_state_dict': agent.policy.state_dict(),
        'total_steps': 100,
        'total_updates': 10,
    }
    torch.save(checkpoint, checkpoint_path)

    # Now create a new agent with larger state dimension
    agent2 = PPOAgent(
        state_dim=28,
        action_dim=21,
        training_config=training_config,
        model_config=model_config,
        continuous=True
    )

    tests_passed = 0
    tests_total = 0

    # Test 1: Load with larger state dimension should not raise error
    tests_total += 1
    try:
        agent2.load(checkpoint_path)
        print("\n[PASS] Loading checkpoint with different state_dim: no error raised")
        tests_passed += 1
    except RuntimeError as e:
        print(f"\n[FAIL] Loading checkpoint with different state_dim: {e}")

    # Test 2: _partial_load_warning should be set
    tests_total += 1
    if getattr(agent2, '_partial_load_warning', False):
        print("[PASS] _partial_load_warning: correctly set to True")
        tests_passed += 1
    else:
        print("[FAIL] _partial_load_warning: not set to True")

    # Clean up
    os.unlink(checkpoint_path)

    print(f"\n{'='*60}")
    print(f"PPO Weight Loading Tests: {tests_passed}/{tests_total} passed")
    print(f"{'='*60}")

    return tests_passed == tests_total


def test_feature_dimension_calculation():
    """Calculate and display new feature dimensions."""
    print("\n" + "=" * 60)
    print("Feature Dimension Analysis")
    print("=" * 60)

    from data_sources.preprocessor import TRAINING_INDICATORS

    # Count features from TRAINING_INDICATORS
    indicator_features = {
        'macd': 3,
        'boll': 3,
        'rsi_14': 1,
        'rsi_30': 1,
        'kdj': 3,
        'wr': 1,
        'cci_30': 1,
        'dx_30': 1,
        'atr': 1,
        'ma5': 1,
        'ma10': 1,
        'ma20': 1,
        'close_30_sma': 1,
        'close_60_sma': 1,
        'close_120_sma': 1,
        'obv': 1,
    }

    total_new_features = sum(
        indicator_features.get(ind, 0)
        for ind in TRAINING_INDICATORS
        if ind in indicator_features
    )

    # Original OHLCV features
    ohlcv_features = 6

    print(f"\nOriginal features (OHLCV): {ohlcv_features}")
    print(f"New technical indicators: {total_new_features}")
    print(f"Total state dimension: {ohlcv_features + total_new_features}")

    print(f"\nBreakdown by indicator type:")
    for ind in TRAINING_INDICATORS:
        if ind in indicator_features:
            print(f"  {ind}: +{indicator_features[ind]} features")

    print(f"\n{'='*60}")


def main():
    """Run all tests."""
    print("\n" + "#" * 60)
    print("# Technical Indicators Implementation Test Suite")
    print("#" * 60)

    all_passed = True

    # Test 1: Preprocessor
    if not test_preprocessor_indicators():
        all_passed = False

    # Test 2: State Normalizer
    if not test_state_normalizer():
        all_passed = False

    # Test 3: PPO Weight Loading
    if not test_ppo_weight_loading():
        all_passed = False

    # Test 4: Feature Dimension Analysis
    test_feature_dimension_calculation()

    # Summary
    print("\n" + "#" * 60)
    if all_passed:
        print("# ALL TESTS PASSED")
    else:
        print("# SOME TESTS FAILED - Please review the output above")
    print("#" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
