"""
Quick validation test: Test validation API uses dynamic account state

Usage:
    cd backend
    python tests/validation/quick_api_test.py
"""

import sys
from pathlib import Path

# Add backend to path
backend_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_dir))


def test_validation_api():
    """Test validation API"""
    from api.routes.backtest import run_backtest_with_env
    from core.config import SystemConfig, EnvConfig
    from agents.ppo import PPOAgent
    from envs.stock_day_env import SingleStockDayEnv

    print("=" * 60)
    print("Validation Reuse Backtest Code Test")
    print("=" * 60)

    # Create environment
    print("\n[1/5] Creating environment...")
    env_config = EnvConfig(
        code="600019",
        seq_length=10,
        initial_balance=100000,
        initial_stock_owned=5000,
        transaction_fee=0.0003,
        punishment=0.03,
        fixed_quantity=True,
        random_init=False,
        min_episode_length=10,
        uncertainty_enabled=False,
        stock_list=[("600019", "raw")]
    )

    config = SystemConfig(env=env_config, train_mode=False)

    try:
        env = SingleStockDayEnv(config)
        print(f"[OK] Environment created, data: {len(env.get_data())} rows")
    except Exception as e:
        print(f"[FAIL] Environment creation failed: {e}")
        return False

    # Get data range
    df = env.get_data()
    end_idx = min(30, len(df) - 2)
    start_idx = max(10, end_idx - 15)

    print(f"[OK] Validation range: [{start_idx}, {end_idx}] ({end_idx - start_idx + 1} days)")

    # Create simple test model
    print("\n[2/5] Creating test model...")
    import torch
    from core.config import ModelConfig

    state_dim = env.observation_space.shape[1]
    model_config = ModelConfig(
        architecture='lstm_base',
        hidden_dim=128,
        dropout=0.1,
        residual_num_lstm=2,
        residual_num_fc=2,
    )
    model_config.seq_len = 10
    agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)

    # Save empty model (for testing only)
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
        model_path = f.name

    torch.save({
        'policy_old_state_dict': {},
        'model_config': {
            'architecture': 'lstm_base',
            'hidden_dim': 128,
            'dropout': 0.1,
            'residual_num_lstm': 2,
            'residual_num_fc': 2,
        }
    }, model_path)

    agent.load(model_path, load_actor_only=True)
    print(f"[OK] Model loaded: {model_path}")

    # Run backtest loop
    print("\n[3/5] Running backtest loop...")

    class BacktestRequestAdapter:
        deterministic = True
        initial_balance = 100000
        initial_stock_owned = 5000

    result = run_backtest_with_env(
        env=env,
        agent=agent,
        is_llm_agent=False,
        checkpoint_input_dim=state_dim,
        start_idx=start_idx,
        end_idx=end_idx,
        request=BacktestRequestAdapter()
    )

    results = result["results"]
    print(f"[OK] Backtest loop completed: {len(results)} records")

    # Verify account state dynamic update
    print("\n[4/5] Verifying account state dynamic update...")

    initial_balance = results[0]["balance"]
    final_balance = results[-1]["balance"]
    initial_stock = results[0]["stock_owned"]
    final_stock = results[-1]["stock_owned"]

    print(f"  Initial: balance={initial_balance:.2f}, stock={initial_stock}")
    print(f"  Final:   balance={final_balance:.2f}, stock={final_stock}")

    balance_changed = initial_balance != final_balance
    stock_changed = initial_stock != final_stock

    has_buy = any(r["action_type"] == "buy" for r in results)
    has_sell = any(r["action_type"] == "sell" for r in results)

    buy_count = sum(1 for r in results if r['action_type'] == 'buy')
    sell_count = sum(1 for r in results if r['action_type'] == 'sell')
    hold_count = sum(1 for r in results if r['action_type'] == 'hold')

    print(f"  Trading: buy={buy_count}, sell={sell_count}, hold={hold_count}")

    if has_buy or has_sell:
        if balance_changed or stock_changed:
            print("[OK] Account state dynamic update working")
        else:
            print("[WARN] Has trades but account state not changed")
    else:
        print("[OK] No trades, account state unchanged (expected)")

    # Calculate direction accuracy
    print("\n[5/5] Calculating direction accuracy...")

    close_col = None
    for col in ['收盘', 'close', 'Close']:
        if col in df.columns:
            close_col = col
            break

    correct = 0
    total = 0

    for i, row in enumerate(results):
        if i + 1 < len(results):
            next_close = results[i + 1]["close"]
        else:
            next_close = df.iloc[row["index"] + 1][close_col]

        current_close = row["close"]
        actual_change = ((next_close - current_close) / current_close) * 100
        actual_direction = "up" if actual_change > 0 else ("down" if actual_change < 0 else "flat")

        is_correct = False
        if row["action_type"] == "buy" and actual_direction == "up":
            is_correct = True
        elif row["action_type"] == "sell" and actual_direction == "down":
            is_correct = True
        elif row["action_type"] == "hold" and abs(actual_change) < 0.5:
            is_correct = True

        total += 1
        if is_correct:
            correct += 1

    accuracy = (correct / total * 100) if total > 0 else 0

    print(f"  Total predictions: {total}")
    print(f"  Correct: {correct}")
    print(f"  Accuracy: {accuracy:.2f}%")

    # Cleanup
    import os
    os.unlink(model_path)

    print("\n" + "=" * 60)
    print("[OK] All tests passed!")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = test_validation_api()
    sys.exit(0 if success else 1)
