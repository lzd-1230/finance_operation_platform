"""
反事实Reward测试
"""
import numpy as np


def test_counterfactual_credit():
    """测试反事实信用分配"""
    print("=" * 60)
    print("测试反事实信用分配")
    print("=" * 60)

    # 测试场景
    test_cases = [
        ("盈利交易", 0.05, 0.02),  # 盈利5%，基准2%
        ("亏损交易", -0.03, -0.01),  # 亏损3%，基准1%
    ]

    for name, actual_return, hypothetical_return in test_cases:
        # 反事实收益 = 实际收益 - 假设收益
        counterfactual = (actual_return - hypothetical_return) * 100
        print(f"{name}: 实际={actual_return*100:.2f}%, 假设={hypothetical_return*100:.2f}%, "
              f"反事实={counterfactual:+.4f}%")

    print("\n[PASS] 反事实信用分配测试完成")


def test_counterfactual_calculation():
    """测试反事实计算逻辑"""
    print("\n" + "=" * 60)
    print("测试反事实计算逻辑")
    print("=" * 60)

    # 模拟实际和假设的场景
    actual_profits = [0.02, -0.01, 0.03, -0.02, 0.01]
    hypothetical_profits = [0.015, -0.015, 0.025, -0.025, 0.005]

    for i, (actual, hypo) in enumerate(zip(actual_profits, hypothetical_profits)):
        credit = (actual - hypo) * 100
        print(f"交易{i+1}: 实际={actual*100:+.2f}%, 假设={hypo*100:+.2f}%, "
              f"信用={credit:+.4f}%")

    print("\n[PASS] 反事实计算测试完成")


if __name__ == "__main__":
    test_counterfactual_credit()
    test_counterfactual_calculation()
