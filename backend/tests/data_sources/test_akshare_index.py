"""
Test script: Verify AKShare can fetch major index data

This script tests fetching:
- Shanghai Composite Index (上证指数): 000001
- ChiNext Index (创业板指): 399006
- CSI 300 Index (沪深300): 000300

Validates data format and field completeness.
"""

import os
import sys
import pandas as pd

# Ensure backend module can be imported
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_akshare_index_data():
    """Test AKShare index data fetching for major Chinese indices"""
    print("=" * 60)
    print("Testing AKShare Index Data Fetching")
    print("=" * 60)

    try:
        import akshare as ak
        print("[OK] AKShare module imported successfully")
    except ImportError as e:
        print(f"[FAIL] Failed to import AKShare: {e}")
        return False

    # Define major indices to test
    indices = {
        '上证指数': '000001',
        '创业板指': '399006',
        '沪深300': '000300'
    }

    results = {}

    for name, code in indices.items():
        print(f"\n--- Testing {name} ({code}) ---")
        try:
            # Fetch index data using different AKShare APIs
            if code == '000001':
                df = ak.stock_zh_index_daily(symbol="sh000001")
            elif code == '399006':
                df = ak.stock_zh_index_daily(symbol="sz399006")
            elif code == '000300':
                df = ak.stock_zh_index_daily(symbol="sh000300")
            else:
                print(f"  [SKIP] Unknown index code: {code}")
                continue

            if df is None or df.empty:
                print(f"  [FAIL] No data returned for {name}")
                results[name] = False
                continue

            print(f"  [OK] Fetched {len(df)} rows")
            print(f"  Columns: {df.columns.tolist()}")

            # Validate required fields
            required_fields = ['date', 'open', 'close', 'high', 'low', 'volume']
            missing_fields = [f for f in required_fields if f not in df.columns]

            if missing_fields:
                print(f"  [WARN] Missing fields: {missing_fields}")
            else:
                print(f"  [OK] All required fields present")

            # Show sample data
            print(f"  Sample data (first row):")
            print(f"    Date: {df.iloc[0]['date']}")
            print(f"    Open: {df.iloc[0]['open']}")
            print(f"    Close: {df.iloc[0]['close']}")

            # Check data quality
            has_nan = df[required_fields].isna().any().any()
            if has_nan:
                print(f"  [WARN] Contains NaN values in required fields")
            else:
                print(f"  [OK] No NaN values in required fields")

            results[name] = True

        except Exception as e:
            print(f"  [FAIL] Error fetching {name}: {type(e).__name__}: {e}")
            results[name] = False

    # Summary
    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)

    passed = 0
    failed = 0
    for name, result in results.items():
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    print(f"\nTotal: {passed} passed, {failed} failed")

    if failed == 0:
        print("\n[PASS] All index data tests passed!")
        return True
    else:
        print(f"\n[FAIL] {failed} test(s) failed.")
        return False


def test_akshare_index_indicators():
    """Test technical indicator calculation for indices"""
    print("\n" + "=" * 60)
    print("Testing Index Technical Indicator Calculation")
    print("=" * 60)

    try:
        import akshare as ak
    except ImportError:
        print("[SKIP] AKShare not installed")
        return False

    # Fetch Shanghai Composite Index
    try:
        print("\n--- Fetching Shanghai Composite Index ---")
        df = ak.stock_zh_index_daily(symbol="sh000001")
        print(f"[OK] Fetched {len(df)} rows")
    except Exception as e:
        print(f"[FAIL] Failed to fetch index data: {e}")
        return False

    # Calculate technical indicators
    print("\n--- Calculating Technical Indicators ---")

    close = df['close'].values

    # SMA calculations
    df['sma_5'] = pd.Series(close).rolling(window=5, min_periods=1).mean().values
    df['sma_10'] = pd.Series(close).rolling(window=10, min_periods=1).mean().values
    df['sma_20'] = pd.Series(close).rolling(window=20, min_periods=1).mean().values

    # RSI calculation
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0).rolling(window=14, min_periods=1).mean().values
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean().values
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (rs + 1))

    # MACD calculation (standard 12, 26, 9)
    ema_12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    ema_26 = pd.Series(close).ewm(span=26, adjust=False).mean().values
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = pd.Series(df['macd']).ewm(span=9, adjust=False).mean().values
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Bands
    sma_20 = pd.Series(close).rolling(window=20, min_periods=1).mean().values
    std_20 = pd.Series(close).rolling(window=20, min_periods=1).std().values
    df['boll_upper'] = sma_20 + (std_20 * 2)
    df['boll_lower'] = sma_20 - (std_20 * 2)

    # Show latest indicator values
    latest = df.iloc[-1]
    print(f"Latest values for {df.iloc[-1]['date']}:")
    print(f"  Close: {latest['close']:.2f}")
    print(f"  SMA-5: {latest['sma_5']:.2f}")
    print(f"  RSI-14: {latest['rsi']:.1f}")
    print(f"  MACD: {latest['macd']:.4f}")

    return True


def test_relative_strength_calculation():
    """Test relative strength calculation between stock and indices"""
    print("\n" + "=" * 60)
    print("Testing Relative Strength Calculation")
    print("=" * 60)

    import numpy as np

    # Stock data
    stock_dates = pd.date_range(start='2024-01-01', periods=100, freq='B')
    stock_close = np.linspace(10, 15, 100) + np.random.randn(100) * 0.5

    # Index data (slightly different performance)
    index_dates = pd.date_range(start='2024-01-01', periods=100, freq='B')
    index_close = np.linspace(3000, 3200, 100) + np.random.randn(100) * 10

    stock_df = pd.DataFrame({'date': stock_dates, 'close': stock_close})
    index_df = pd.DataFrame({'date': index_dates, 'close': index_close})

    print(f"Created mock data: {len(stock_df)} stock prices, {len(index_df)} index prices")

    # 5-day return
    stock_5d = (stock_close[-1] / stock_close[-6] - 1) * 100
    index_5d = (index_close[-1] / index_close[-6] - 1) * 100
    rs_5d = stock_5d - index_5d
    print(f"5-day return: Stock {stock_5d:+.2f}%, Index {index_5d:+.2f}%, RS {rs_5d:+.2f}%")

    print("\n[OK] Relative strength calculation test completed")
    return True


def main():
    """Main test function"""
    print("=" * 60)
    print("AKShare Index Data Test Suite")
    print("=" * 60)

    results = []

    # Test 1: Index data fetching
    results.append(("Index Data Fetching", test_akshare_index_data()))

    # Test 2: Technical indicators for indices
    results.append(("Index Indicators", test_akshare_index_indicators()))

    # Test 3: Relative strength calculation
    results.append(("Relative Strength", test_relative_strength_calculation()))

    # Summary
    print("\n" + "=" * 60)
    print("Overall Test Results Summary")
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
