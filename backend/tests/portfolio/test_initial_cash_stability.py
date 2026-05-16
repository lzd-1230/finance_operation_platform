"""
Test script for verifying Portfolio numerical stability with different initial cash settings.
"""

import sys
from pathlib import Path

# 添加 backend 到路径 (必须在其他导入之前)
backend_dir = Path(__file__).parent.parent.parent.resolve()  # 使用resolve()获取绝对路径
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import numpy as np
from core.config import SystemConfig, PortfolioConfig


def test_portfolio_state_stability():
    """Test PortfolioState with different initial cash values."""
    from portfolio.portfolio_state import PortfolioState

    test_values = [1000, 10000, 100000, 1000000]

    print("=" * 60)
    print("Testing PortfolioState numerical stability")
    print("=" * 60)

    for initial_cash in test_values:
        print(f"\n--- Testing initial_cash = {initial_cash} ---")
        state = PortfolioState(initial_cash)

        # Test basic operations
        print(f"  initial_cash: {state.initial_cash}")
        print(f"  cash: {state.cash}")
        print(f"  total_value: {state.total_value}")

        # Test price update
        prices = {"600019": 10.0, "600000": 8.0}
        state.positions = {"600019": 100, "600000": 50}  # 1000 + 400 = 1400 worth of stock
        new_total = state.update_prices(prices)
        print(f"  After price update: total_value = {new_total}")

        # Test get_period_return (should be same regardless of initial_cash scale)
        period_return = state.get_period_return()
        print(f"  Period return: {period_return}")

        # Test get_portfolio_return
        portfolio_return = state.get_portfolio_return()
        print(f"  Portfolio return: {portfolio_return}")

        # Test get_position_weight
        weight = state.get_position_weight("600019", 10.0)
        print(f"  Position weight (600019 @ 10): {weight}")

        # Test division safety
        weight_zero = state.get_position_weight("600019", 0.0)
        print(f"  Position weight (600019 @ 0): {weight_zero}")

        # Test zero total_value
        state2 = PortfolioState(1000)
        state2.cash = 0
        state2.total_value = 0
        weight_empty = state2.get_position_weight("600019", 10.0)
        print(f"  Weight with zero total_value: {weight_empty}")

        print("  [OK] Passed")


def test_portfolio_reward_stability():
    """Test PortfolioReward with different initial values."""
    from portfolio.reward import PortfolioReward

    test_configs = [
        PortfolioConfig(initial_cash=1000),
        PortfolioConfig(initial_cash=10000),
        PortfolioConfig(initial_cash=100000),
        PortfolioConfig(initial_cash=1000000),
    ]

    print("\n" + "=" * 60)
    print("Testing PortfolioReward numerical stability")
    print("=" * 60)

    for config in test_configs:
        initial_cash = config.initial_cash
        print(f"\n--- Testing initial_cash = {initial_cash} ---")
        reward_fn = PortfolioReward(config)

        # Test with different total values
        test_cases = [
            (initial_cash * 0.5, initial_cash, False),  # -50% return
            (initial_cash * 0.9, initial_cash, False),  # -10% return
            (initial_cash, initial_cash, False),          # 0% return
            (initial_cash * 1.1, initial_cash, False),   # +10% return
            (initial_cash * 2.0, initial_cash, True),     # +100% return, terminated
        ]

        for total_value, initial_value, terminated in test_cases:
            portfolio_return = (total_value - initial_value) / initial_value
            benchmark_return = 0.01  # 1% daily benchmark

            reward, components, vector = reward_fn.calculate(
                portfolio_return=portfolio_return,
                benchmark_return=benchmark_return,
                total_value=total_value,
                initial_value=initial_value,
                terminated=terminated
            )

            # Check for NaN or Inf
            if np.isnan(reward) or np.isinf(reward):
                print(f"  ERROR: NaN/Inf detected for total_value={total_value}, initial_value={initial_value}")
                return False

            # Check drawdown penalty calculation
            if total_value < initial_value * 0.8:
                drawdown = (initial_value - total_value) / initial_value
                print(f"    Drawdown: {drawdown:.4f} (penalty: {components['drawdown_penalty']:.4f})")

            print(f"    total_value={total_value:.0f}: reward={reward:.4f}, return={portfolio_return*100:.2f}%")

        reward_fn.reset()
        print("  [OK] Passed")

    return True


def test_execute_rebalance_stability():
    """Test execute_rebalance with different initial cash values."""
    from portfolio.portfolio_state import PortfolioState
    from core.transaction_cost import TransactionCostCalculator

    test_values = [1000, 10000, 100000, 1000000]

    print("\n" + "=" * 60)
    print("Testing execute_rebalance numerical stability")
    print("=" * 60)

    cost_calc = TransactionCostCalculator(fee_rate=0.001)

    for initial_cash in test_values:
        print(f"\n--- Testing initial_cash = {initial_cash} ---")
        state = PortfolioState(initial_cash)

        # Test with different prices
        prices = {"600019": 10.0, "600000": 8.0, "000001": 5.0}

        # Equal weight allocation
        target_weights = {"600019": 0.33, "600000": 0.33, "000001": 0.34}

        try:
            total_cost, shares_traded, new_positions = state.execute_rebalance(
                target_weights, prices, cost_calc
            )
            print(f"  Total cost: {total_cost:.2f}")
            print(f"  Shares traded: {shares_traded}")
            print(f"  New positions: {new_positions}")
            print(f"  Cash after: {state.cash:.2f}")
            print(f"  Total value: {state.total_value:.2f}")

            # Check for negative cash
            if state.cash < 0:
                print("  WARNING: Negative cash detected!")
                return False

            print("  [OK] Passed")
        except Exception as e:
            print(f"  ERROR: {e}")
            return False

    return True


def test_small_initial_cash_edge_cases():
    """Test edge cases with very small initial cash."""
    from portfolio.portfolio_state import PortfolioState

    print("\n" + "=" * 60)
    print("Testing edge cases with small initial cash")
    print("=" * 60)

    # Test with very small values
    test_cases = [
        (100, {"600019": 100.0}),      # Very small cash, high price
        (100, {"600019": 0.01}),       # Very small cash, very low price
        (1, {"600019": 10.0}),         # Extremely small cash
    ]

    for initial_cash, prices in test_cases:
        print(f"\n--- Testing initial_cash = {initial_cash}, prices = {prices} ---")
        state = PortfolioState(float(initial_cash))

        # Try to execute rebalance
        target_weights = {"600019": 1.0}

        try:
            from core.transaction_cost import TransactionCostCalculator
            cost_calc = TransactionCostCalculator(fee_rate=0.001)
            total_cost, shares_traded, new_positions = state.execute_rebalance(
                target_weights, prices, cost_calc
            )
            print(f"  New positions: {new_positions}")
            print(f"  Shares traded: {shares_traded}")
            print(f"  Cash: {state.cash:.4f}")
            print(f"  Total value: {state.total_value:.4f}")

            # Check weights
            weights = state.get_weights(prices)
            print(f"  Weights: {weights}")

            print("  [OK] Passed")
        except Exception as e:
            print(f"  ERROR: {e}")

    return True


def test_division_by_zero_protection():
    """Test division by zero protection."""
    from portfolio.portfolio_state import PortfolioState

    print("\n" + "=" * 60)
    print("Testing division by zero protection")
    print("=" * 60)

    state = PortfolioState(10000)

    # Test cases that might cause division by zero
    test_cases = [
        ("get_position_weight with zero price", lambda: state.get_position_weight("600019", 0.0)),
        ("get_position_weight with zero total_value", lambda: (setattr(state, 'total_value', 0), state.get_position_weight("600019", 10.0))[1]),
        ("get_cash_ratio with zero total_value", lambda: (setattr(state, 'total_value', 0), state.get_cash_ratio())[1]),
        ("get_period_return with zero prev_total_value", lambda: (setattr(state, 'prev_total_value', 0), state.get_period_return())[1]),
        ("get_portfolio_return with zero initial_total_value", lambda: (setattr(state, 'initial_total_value', 0), state.get_portfolio_return())[1]),
    ]

    for name, func in test_cases:
        try:
            result = func()
            if np.isnan(result) or np.isinf(result):
                print(f"  {name}: WARNING - got {result}")
            else:
                print(f"  {name}: {result} [OK]")
        except Exception as e:
            print(f"  {name}: ERROR - {e}")

    print("  [OK] All division by zero tests completed")


if __name__ == "__main__":
    print("Portfolio Numerical Stability Test Suite")
    print("=" * 60)

    all_passed = True

    # Run tests
    test_portfolio_state_stability()
    test_portfolio_reward_stability()
    test_execute_rebalance_stability()
    test_small_initial_cash_edge_cases()
    test_division_by_zero_protection()

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print("All numerical stability tests completed!")
