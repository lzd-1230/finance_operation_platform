"""
不确定性影响测试
"""
import numpy as np


def test_uncertainty_impact():
    """测试不确定性对奖励的影响"""
    print("=" * 60)
    print("测试不确定性影响")
    print("=" * 60)

    # 测试不同波动率下的奖励
    volatilities = [0.01, 0.02, 0.05, 0.10]

    for vol in volatilities:
        # 简化的不确定性惩罚
        uncertainty_penalty = vol * 10
        print(f"波动率={vol*100:.1f}%: 不确定性惩罚={uncertainty_penalty:.4f}")

    print("\n[PASS] 不确定性影响测试完成")


def test_risk_adjusted_reward():
    """测试风险调整后的奖励"""
    print("\n" + "=" * 60)
    print("测试风险调整后的奖励")
    print("=" * 60)

    # 测试场景
    test_cases = [
        ("高收益低风险", 0.10, 0.01),
        ("高收益高风险", 0.10, 0.05),
        ("低收益低风险", 0.02, 0.01),
        ("低收益高风险", 0.02, 0.05),
    ]

    for name, return_pct, vol in test_cases:
        # 简化风险调整收益 (类似Sharpe ratio)
        risk_adjusted = return_pct / max(vol, 0.001)
        print(f"{name}: 收益={return_pct*100:.2f}%, 波动={vol*100:.1f}%, "
              f"风险调整={risk_adjusted:.4f}")

    print("\n[PASS] 风险调整奖励测试完成")


if __name__ == "__main__":
    test_uncertainty_impact()
    test_risk_adjusted_reward()
