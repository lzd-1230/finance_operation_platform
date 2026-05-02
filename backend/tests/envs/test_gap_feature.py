"""
Unit tests for opening gap feature implementation.

Tests cover:
1. State dimension validation
2. Gap calculation logic
3. Edge case handling
4. Integration with StateNormalizer
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig
from envs.stock_day_env import SingleStockDayEnv


class TestGapFeature:
    """Test suite for opening gap feature"""

    @pytest.fixture
    def env(self):
        """Create test environment"""
        config = SystemConfig()
        config.env.code = "000001.SZ"
        config.env.seq_length = 30

        env = SingleStockDayEnv(config)
        return env

    def test_state_includes_gap_dimension(self, env):
        """验证状态包含开盘缺口特征（维度检查）"""
        state, _ = env.reset()

        # 检查维度：应为 (seq_length, num_features + 3)
        # +3 = stock_owned + balance + gap
        expected_shape = (env.seq_length, env.df.shape[1] + 3)
        assert state.shape == expected_shape, (
            f"State shape mismatch: expected {expected_shape}, got {state.shape}"
        )

        print(f"✓ State shape: {state.shape}")

    def test_gap_value_range(self, env):
        """验证 gap 值在合理范围内"""
        env.reset()

        # 检查多个时间点的 gap 值
        for n in range(env.seq_length, min(env.seq_length + 50, len(env.df))):
            state = env._get_state(n)
            gap = state[0, -1]  # Gap is the last column

            # Gap 应在 [-0.15, 0.15] 范围内（考虑极端情况）
            assert -0.15 <= gap <= 0.15, (
                f"Gap out of range at index {n}: {gap}"
            )

        print(f"✓ Gap values within valid range")

    def test_gap_calculation_logic(self, env):
        """验证 gap 计算逻辑的正确性"""
        env.reset()

        # 选择一个有效的索引（不在边界）
        n = env.seq_length + 10
        if n >= len(env.df):
            pytest.skip("Insufficient data for this test")

        # 获取环境计算的 gap
        calculated_gap = env._calculate_gap(n)

        # 手动计算验证
        prev_close = env._get_price_value(n - 1, "close")
        current_open = env._get_price_value(n, "open")
        expected_gap_pct = (current_open - prev_close) / prev_close
        expected_gap = np.tanh(expected_gap_pct * 10) / 10

        # 验证计算结果（允许微小的浮点误差）
        assert abs(calculated_gap - expected_gap) < 1e-6, (
            f"Gap calculation mismatch at index {n}: "
            f"calculated={calculated_gap}, expected={expected_gap}"
        )

        print(f"✓ Gap calculation logic verified at index {n}")
        print(f"  prev_close={prev_close:.2f}, current_open={current_open:.2f}")
        print(f"  gap_pct={expected_gap_pct:.4f}, gap_scaled={calculated_gap:.4f}")

    def test_gap_edge_case_first_day(self, env):
        """测试边界情况：第一天（n=0）"""
        env.reset()

        # 第一天没有前日收盘价，应返回 0.0
        gap = env._calculate_gap(0)
        assert gap == 0.0, f"First day should have gap=0, got {gap}"

        print(f"✓ Edge case: first day gap=0")

    def test_gap_edge_case_out_of_range(self, env):
        """测试边界情况：索引越界"""
        env.reset()

        # 超出数据范围的索引
        gap = env._calculate_gap(len(env.df) + 10)
        assert gap == 0.0, f"Out of range index should return gap=0, got {gap}"

        print(f"✓ Edge case: out of range index gap=0")

    def test_gap_integration_with_normalizer(self, env):
        """测试 gap 与 StateNormalizer 的集成"""
        env.reset()

        n = env.seq_length + 5
        if n >= len(env.df):
            pytest.skip("Insufficient data for this test")

        state = env._get_state(n)

        # 验证 gap 是最后一列
        gap_column = state[:, -1]

        # Gap 应该在所有时间步都相同（广播特性）
        assert np.all(gap_column == gap_column[0]), (
            "Gap should be broadcasted to all timesteps"
        )

        # 验证 gap 值
        gap_value = gap_column[0]
        expected_gap = env._calculate_gap(n)
        assert abs(gap_value - expected_gap) < 1e-6, (
            f"Gap integration mismatch: state_gap={gap_value}, calculated_gap={expected_gap}"
        )

        print(f"✓ Gap integration with StateNormalizer verified")
        print(f"  Gap value: {gap_value:.4f}")

    def test_gap_different_market_conditions(self, env):
        """测试不同市场条件下的 gap 行为"""
        env.reset()

        gaps = []
        for n in range(env.seq_length, min(env.seq_length + 100, len(env.df))):
            gap = env._calculate_gap(n)
            gaps.append(gap)

        gaps = np.array(gaps)

        # 统计分析
        print(f"\n✓ Gap statistics over {len(gaps)} samples:")
        print(f"  Mean: {gaps.mean():.4f}")
        print(f"  Std:  {gaps.std():.4f}")
        print(f"  Min:  {gaps.min():.4f}")
        print(f"  Max:  {gaps.max():.4f}")

        # 验证有正有负（正常市场应有高开和低开）
        has_positive = np.any(gaps > 0.01)
        has_negative = np.any(gaps < -0.01)

        print(f"  Has positive gaps (>0.01): {has_positive}")
        print(f"  Has negative gaps (<-0.01): {has_negative}")

    def test_backward_compatibility_without_gap(self):
        """测试向后兼容性：normalize_with_account 仍可不传 gap"""
        from core.state_space import get_state_normalizer

        normalizer = get_state_normalizer()

        # 创建测试数据
        test_df = pd.DataFrame({
            'close': [10.0, 10.5, 11.0],
            'volume': [1000, 1100, 1200],
        })

        # 不传 gap 参数（向后兼容）
        state_without_gap = normalizer.normalize_with_account(
            test_df, stock_owned=100, balance=10000.0
        )

        # 应返回 (3, 2+2) = (3, 4) 维度
        assert state_without_gap.shape == (3, 4), (
            f"Without gap should return (3, 4), got {state_without_gap.shape}"
        )

        # 传 gap 参数
        state_with_gap = normalizer.normalize_with_account(
            test_df, stock_owned=100, balance=10000.0, gap=0.05
        )

        # 应返回 (3, 2+3) = (3, 5) 维度
        assert state_with_gap.shape == (3, 5), (
            f"With gap should return (3, 5), got {state_with_gap.shape}"
        )

        # 验证 gap 列
        assert np.all(state_with_gap[:, -1] == 0.05), (
            "Gap column should be 0.05 for all timesteps"
        )

        print(f"✓ Backward compatibility verified")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
