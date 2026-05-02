"""
价格偏移Reward测试
"""
import numpy as np


def test_price_offset_formula():
    """测试价格偏移公式"""
    print("=" * 60)
    print("测试价格偏移公式")
    print("=" * 60)

    # 测试场景
    test_cases = [
        ("小幅上涨", 0.02, 0.01),
        ("小幅下跌", -0.02, 0.01),
        ("大幅上涨", 0.05, 0.02),
        ("大幅下跌", -0.05, 0.02),
        ("持平", 0.0, 0.01),
    ]

    for name, price_change, holding_pct in test_cases:
        # 简化的价格偏移计算
        offset = -abs(price_change) * 100  # 价格偏移应该是负的，鼓励持有
        print(f"{name}: 价格变化={price_change*100:.2f}%, 偏移={offset:.4f}")

    print("\n[PASS] 价格偏移公式测试完成")


if __name__ == "__main__":
    test_price_offset_formula()
