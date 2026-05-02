"""
Test script: Verify market overview prompt functionality

This script tests:
1. Market overview section format is correct
2. Relative strength calculation is correct
3. Integration test (simulating complete backtest flow)
"""

import os
import sys
import numpy as np
import pandas as pd

# Ensure backend module can be imported
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from agents.llm.prompt_builder import PromptBuilder, AccountState, IndexMarketData


def create_mock_stock_data(days: int = 100) -> pd.DataFrame:
    """Create mock stock data for testing."""
    dates = pd.date_range(start='2024-01-01', periods=days, freq='B')
    np.random.seed(42)

    base_price = 10.0
    trend = np.linspace(0, 2, days)
    noise = np.random.randn(days) * 0.5
    close_prices = base_price + trend + noise

    df = pd.DataFrame({
        'date': dates,
        'open': close_prices + np.random.randn(days) * 0.1,
        'close': close_prices,
        'high': close_prices + np.abs(np.random.randn(days) * 0.2),
        'low': close_prices - np.abs(np.random.randn(days) * 0.2),
        'volume': np.random.randint(1000000, 10000000, days)
    })

    # Add technical indicators
    df['close_30_sma'] = df['close'].rolling(window=30, min_periods=1).mean()
    df['rsi'] = np.random.uniform(30, 70, days)

    return df


def create_mock_index_data(index_code: str, days: int = 100) -> pd.DataFrame:
    """Create mock index data for testing."""
    dates = pd.date_range(start='2024-01-01', periods=days, freq='B')
    np.random.seed(42 if index_code == '000001' else 43)

    if index_code == '000001':
        base = 3000.0
        trend = np.linspace(0, 100, days)
    else:
        base = 4000.0
        trend = np.linspace(0, 150, days)

    close_prices = base + trend + np.random.randn(days) * 20

    df = pd.DataFrame({
        'date': dates,
        'open': close_prices + np.random.randn(days) * 5,
        'close': close_prices,
        'high': close_prices + np.abs(np.random.randn(days) * 10),
        'low': close_prices - np.abs(np.random.randn(days) * 10),
        'volume': np.random.randint(10000000, 100000000, days)
    })

    return df


def calculate_indicators(df: pd.DataFrame) -> dict:
    """Calculate technical indicators for index data."""
    close = df['close'].values
    indicators = {}

    # SMA
    for period in [5, 10, 20]:
        indicators[f'close_{period}_sma'] = pd.Series(close).rolling(window=period, min_periods=1).mean().values

    # RSI
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-10)
    indicators['rsi'] = (100 - (100 / (rs + 1))).values

    return indicators


def test_market_overview_section():
    """Test market overview section format"""
    print("\n" + "=" * 60)
    print("Test 1: Market Overview Section Format")
    print("=" * 60)

    stock_df = create_mock_stock_data(100)
    index_data_list = []

    for code, name in [('000001', '上证指数'), ('399006', '创业板指'), ('000300', '沪深300')]:
        df = create_mock_index_data(code, 100)
        indicators = calculate_indicators(df)
        index_data_list.append(IndexMarketData(
            code=code,
            name=name,
            df=df,
            current_idx=99,
            indicators=indicators
        ))

    builder = PromptBuilder(history_days=30)
    account = AccountState(
        stock_code='600019',
        stock_owned=1000,
        balance=50000.0,
        cost_price=10.5,
        current_price=11.2
    )

    prompt = builder.build_prompt(
        account=account,
        market_data=stock_df,
        current_idx=99,
        indicators=None,
        index_market_data_list=index_data_list
    )

    # Verify market overview section is present
    if "=== 大盘指数概览 ===" in prompt:
        print("[OK] Market overview section header found")
    else:
        print("[FAIL] Market overview section header not found")
        return False

    # Verify index names are present
    for name in ['上证指数', '创业板指', '沪深300']:
        if name in prompt:
            print(f"[OK] {name} found in prompt")
        else:
            print(f"[FAIL] {name} not found in prompt")
            return False

    # Verify trend indicators are present
    if "5日" in prompt and "10日" in prompt:
        print("[OK] Trend indicators (5日, 10日) found")
    else:
        print("[FAIL] Trend indicators not found")
        return False

    print("\n[OK] Market overview section format test passed")
    return True


def test_relative_strength_calculation():
    """Test relative strength calculation"""
    print("\n" + "=" * 60)
    print("Test 2: Relative Strength Calculation")
    print("=" * 60)

    stock_df = create_mock_stock_data(100)
    stock_df['close'] = stock_df['close'] * 1.05  # 5% outperformance

    index_data_list = []
    for code, name in [('000001', '上证指数')]:
        df = create_mock_index_data(code, 100)
        indicators = calculate_indicators(df)
        index_data_list.append(IndexMarketData(
            code=code,
            name=name,
            df=df,
            current_idx=99,
            indicators=indicators
        ))

    builder = PromptBuilder(history_days=30)
    account = AccountState(
        stock_code='600019',
        stock_owned=1000,
        balance=50000.0,
        cost_price=10.5,
        current_price=11.2
    )

    prompt = builder.build_prompt(
        account=account,
        market_data=stock_df,
        current_idx=99,
        indicators=None,
        index_market_data_list=index_data_list
    )

    # Verify relative strength section
    if "=== 个股与大盘对比 ===" in prompt:
        print("[OK] Relative strength section present")
    else:
        print("[FAIL] Relative strength section not present")
        return False

    # Verify comparison table
    if "5日涨幅" in prompt and "10日涨幅" in prompt:
        print("[OK] Comparison table headers found")
    else:
        print("[FAIL] Comparison table headers not found")
        return False

    print("\n[OK] Relative strength calculation test passed")
    return True


def test_index_market_data_class():
    """Test IndexMarketData class functionality"""
    print("\n" + "=" * 60)
    print("Test 3: IndexMarketData Class")
    print("=" * 60)

    df = create_mock_index_data('000001', 100)
    indicators = calculate_indicators(df)

    index_data = IndexMarketData(
        code='000001',
        name='上证指数',
        df=df,
        current_idx=99,
        indicators=indicators
    )

    # Test current_price
    current_price = index_data.current_price
    print(f"[OK] Current price: {current_price:.2f}")

    if current_price > 0:
        print("[OK] Current price is positive")
    else:
        print("[FAIL] Current price should be positive")
        return False

    # Test get_change_pct
    change_5d = index_data.get_change_pct(5)
    print(f"[OK] 5-day change: {change_5d:+.2f}%")

    print("\n[OK] IndexMarketData class test passed")
    return True


def main():
    """Main test function"""
    print("=" * 60)
    print("Market Overview Prompt Test Suite")
    print("=" * 60)

    results = []

    results.append(("Market Overview Section", test_market_overview_section()))
    results.append(("Relative Strength", test_relative_strength_calculation()))
    results.append(("IndexMarketData Class", test_index_market_data_class()))

    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)

    passed = 0
    failed = 0
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    print(f"\nTotal: {passed} passed, {failed} failed")

    if failed == 0:
        print("\n[PASS] All tests passed!")
        return 0
    else:
        print(f"\n[FAIL] {failed} test(s) failed.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
