"""
测试下行风险计算的新旧公式对比

用于验证简化后的下行风险公式与原公式的输出范围差异，
帮助选择合适的缩放因子。
"""
import numpy as np


def old_downside_risk(returns: list) -> float:
    """旧公式 (tanh + clamp)"""
    squared_negatives = []
    for r in returns:
        r_log = np.log(1 + r) * 100
        r_normalized = 20.0 * np.tanh(r_log / 20.0)
        if r_normalized < 0:
            squared_negatives.append(r_normalized ** 2)
        else:
            squared_negatives.append(0.0)

    if not squared_negatives:
        return 0.0

    mean_squared = sum(squared_negatives) / len(squared_negatives)
    downside_risk = mean_squared ** 0.5
    downside_risk = min(10.0, downside_risk)
    return downside_risk / 5.0


def new_downside_risk(returns: list, scale: float = 1.0) -> float:
    """新公式 (简化版)"""
    squared_negatives = []
    for r in returns:
        r_pct = r * 100
        if r_pct < 0:
            squared_negatives.append(r_pct ** 2)
        else:
            squared_negatives.append(0.0)

    if not squared_negatives or sum(squared_negatives) == 0:
        return 0.0

    mean_squared = sum(squared_negatives) / len(squared_negatives)
    downside_risk = mean_squared ** 0.5
    return downside_risk / scale


def test_compare():
    """对比测试"""
    # 测试场景
    test_cases = [
        ("温和波动", [0.01, -0.01, 0.02, -0.015, 0.005, -0.008]),
        ("单边下跌", [-0.02, -0.03, -0.01, -0.025, -0.015, -0.02]),
        ("大幅波动", [0.05, -0.08, 0.03, -0.06, 0.04, -0.07]),
        ("极端下跌", [-0.10, -0.08, -0.12, -0.05, -0.09, -0.07]),
        ("小幅波动", [0.002, -0.003, 0.001, -0.002, 0.003, -0.001]),
    ]

    print("=" * 70)
    print(f"{'场景':<15} {'旧公式':>12} {'新(scale=1)':>12} {'新(scale=2)':>12} {'新(scale=5)':>12}")
    print("=" * 70)

    for name, returns in test_cases:
        old = old_downside_risk(returns)
        new_1 = new_downside_risk(returns, scale=1.0)
        new_2 = new_downside_risk(returns, scale=2.0)
        new_5 = new_downside_risk(returns, scale=5.0)
        print(f"{name:<15} {old:>12.4f} {new_1:>12.4f} {new_2:>12.4f} {new_5:>12.4f}")

    print("=" * 70)
    print("\n建议: 找到使 '新公式' 输出范围与 '旧公式' 相近的 scale 值")


def test_find_optimal_scale():
    """寻找最优缩放因子"""
    test_cases = [
        ("温和波动", [0.01, -0.01, 0.02, -0.015, 0.005, -0.008]),
        ("单边下跌", [-0.02, -0.03, -0.01, -0.025, -0.015, -0.02]),
        ("大幅波动", [0.05, -0.08, 0.03, -0.06, 0.04, -0.07]),
        ("极端下跌", [-0.10, -0.08, -0.12, -0.05, -0.09, -0.07]),
        ("小幅波动", [0.002, -0.003, 0.001, -0.002, 0.003, -0.001]),
    ]

    print("\n" + "=" * 50)
    print("寻找最优缩放因子 (最小化新旧公式差异)")
    print("=" * 50)

    # 测试不同的scale值
    scales = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

    for scale in scales:
        total_diff = 0
        for name, returns in test_cases:
            old = old_downside_risk(returns)
            new = new_downside_risk(returns, scale=scale)
            total_diff += abs(old - new)
        avg_diff = total_diff / len(test_cases)
        print(f"scale={scale:>5.1f}: 平均差异 = {avg_diff:.4f}")

    print("=" * 50)


if __name__ == "__main__":
    test_compare()
    test_find_optimal_scale()
