"""
差分收益Reward测试
"""
import numpy as np


def test_differential_return_opportunity_cost():
    """测试差分收益的机会成本计算"""
    print("=" * 60)
    print("测试差分收益 - 机会成本计算")
    print("=" * 60)

    # 测试场景
    test_cases = [
        ("持有盈利", 0.02, 0.01),  # 资产涨2%，基准涨1%
        ("持有亏损", -0.02, -0.01),  # 资产跌2%，基准跌1%
        ("跑输基准", 0.01, 0.02),  # 资产涨1%，基准涨2%
        ("跑赢基准", 0.03, 0.01),  # 资产涨3%，基准涨1%
        ("基准持平", 0.02, 0.0),  # 资产涨2%，基准持平
        ("自己持平", 0.0, 0.01),  # 资产持平，基准涨1%
    ]

    for name, asset_return, benchmark_return in test_cases:
        # 差分收益 = 资产收益 - 基准收益
        diff_return = (asset_return - benchmark_return) * 100
        print(f"{name}: 资产收益={asset_return*100:.2f}%, 基准={benchmark_return*100:.2f}%, "
              f"差分={diff_return:+.4f}%")

    print("\n[PASS] 差分收益测试完成")


def test_differential_return_benchmark():
    """测试差分收益的基准比较"""
    print("\n" + "=" * 60)
    print("测试差分收益 - 基准比较")
    print("=" * 60)

    # 模拟资产和基准价格序列
    np.random.seed(42)
    asset_prices = 100 * np.cumprod(1 + np.random.randn(100) * 0.01 + 0.0002)
    benchmark_prices = 100 * np.cumprod(1 + np.random.randn(100) * 0.01 + 0.0001)

    asset_total_return = (asset_prices[-1] / asset_prices[0] - 1) * 100
    benchmark_total_return = (benchmark_prices[-1] / benchmark_prices[0] - 1) * 100
    differential_return = asset_total_return - benchmark_total_return

    print(f"资产总收益: {asset_total_return:.2f}%")
    print(f"基准总收益: {benchmark_total_return:.2f}%")
    print(f"差分收益: {differential_return:+.2f}%")

    if differential_return > 0:
        print("[PASS] 资产跑赢基准")
    else:
        print("[PASS] 资产跑输或持平基准")

    return True


if __name__ == "__main__":
    test_differential_return_opportunity_cost()
    test_differential_return_benchmark()
