"""
测试简化后的Portfolio奖励函数

验证移除换手率和集中度惩罚后的正确性
"""

import pytest
import numpy as np
from core.config import PortfolioConfig
from portfolio.reward import PortfolioReward


class TestPortfolioRewardSimplified:
    """测试简化后的Portfolio奖励函数"""

    @pytest.fixture
    def config(self):
        """创建测试配置"""
        return PortfolioConfig(
            stock_pool=[("000001.SZ", "train"), ("000002.SZ", "train")],
            weight_return=1.0,
            weight_downside=0.5,
            weight_differential=2.0,
            # 确认已移除 weight_turnover 和 weight_concentration
        )

    @pytest.fixture
    def reward_fn(self, config):
        """创建奖励函数实例"""
        return PortfolioReward(config)

    def test_init_simplified(self, reward_fn):
        """测试初始化是否正确移除了w4和w5"""
        assert hasattr(reward_fn, 'w1')
        assert hasattr(reward_fn, 'w2')
        assert hasattr(reward_fn, 'w3')
        # 验证不再有 w4 和 w5
        assert not hasattr(reward_fn, 'w4')
        assert not hasattr(reward_fn, 'w5')

    def test_calculate_signature(self, reward_fn):
        """测试calculate方法的新签名（移除weights和turnover参数）"""
        # 不再需要 weights 和 turnover 参数
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        reward, components, vector = reward_fn.calculate(
            portfolio_return=portfolio_return,
            benchmark_return=benchmark_return,
            total_value=total_value,
            initial_value=initial_value,
            terminated=False
        )

        # 验证返回值类型
        assert isinstance(reward, (float, np.floating))
        assert isinstance(components, dict)
        assert isinstance(vector, np.ndarray)

    def test_reward_components_simplified(self, reward_fn):
        """测试reward_components字典移除了相关字段"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        _, components, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        # 验证保留的字段
        assert 'annualized_return' in components
        assert 'downside_penalty' in components
        assert 'differential_return' in components
        assert 'drawdown_penalty' in components
        assert 'terminal_reward' in components
        assert 'terminal_diff_reward' in components
        assert 'raw_portfolio_return' in components
        assert 'raw_benchmark_return' in components
        assert 'excess_return' in components

        # 验证移除的字段
        assert 'turnover_penalty' not in components
        assert 'concentration_penalty' not in components
        assert 'hhi' not in components
        assert 'turnover' not in components

    def test_mhv_vector_simplified(self, reward_fn):
        """测试MHV向量Head 4改为占位符"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        _, _, vector = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        # 验证向量维度
        assert vector.shape == (5,)
        assert vector.dtype == np.float32

        # Head 0: Return (非零)
        assert vector[0] != 0.0

        # Head 1: Risk (负数或零)
        assert vector[1] <= 0.0

        # Head 2: Alpha (非零，因为有超额收益)
        assert vector[2] != 0.0

        # Head 3: Efficiency (占位符，应为0)
        assert vector[3] == 0.0

        # Head 4: Cost (占位符，应为0，不再有turnover/concentration惩罚)
        assert vector[4] == 0.0

    def test_reward_calculation_logic(self, reward_fn):
        """测试奖励计算逻辑（简化公式）"""
        portfolio_return = 0.02  # 2% return
        benchmark_return = 0.01  # 1% benchmark
        total_value = 1020000.0
        initial_value = 1000000.0

        reward, components, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        # 验证奖励由以下组件构成
        # reward = w1 * normalized_return - w2 * downside_risk + w3 * differential_return - drawdown_penalty

        # 正收益应该贡献正奖励
        assert components['annualized_return'] > 0

        # 超额收益应该贡献正奖励
        assert components['differential_return'] > 0

        # 无回撤，回撤惩罚应为0
        assert components['drawdown_penalty'] == 0

    def test_terminal_reward(self, reward_fn):
        """测试终端奖励计算"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1100000.0  # 10% total return
        initial_value = 1000000.0

        # 非终端状态
        reward_non_terminal, comp_non_terminal, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        # 终端状态
        reward_terminal, comp_terminal, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, True
        )

        # 终端奖励应该非零
        assert comp_terminal['terminal_reward'] != 0
        assert comp_terminal['terminal_diff_reward'] != 0

        # 非终端奖励应该为0
        assert comp_non_terminal['terminal_reward'] == 0
        assert comp_non_terminal['terminal_diff_reward'] == 0

        # 终端奖励应该更大
        assert reward_terminal > reward_non_terminal

    def test_drawdown_penalty(self, reward_fn):
        """测试回撤惩罚逻辑"""
        portfolio_return = -0.01
        benchmark_return = 0.0
        initial_value = 1000000.0

        # 无回撤（总资产 > 初始值的80%）
        total_value_no_drawdown = 850000.0  # 85%
        _, comp_no_dd, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value_no_drawdown, initial_value, False
        )
        assert comp_no_dd['drawdown_penalty'] == 0

        # 有回撤（总资产 < 初始值的80%）
        total_value_drawdown = 750000.0  # 75%
        _, comp_dd, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value_drawdown, initial_value, False
        )
        assert comp_dd['drawdown_penalty'] < 0  # 回撤惩罚为负

    def test_reset(self, reward_fn):
        """测试reset方法"""
        # 添加一些历史数据
        reward_fn.portfolio_returns_history = [0.01, 0.02, 0.03]
        reward_fn.market_returns_history = [0.01, 0.015, 0.02]
        reward_fn.benchmark_returns_history = [0.008, 0.012, 0.015]

        # 重置
        reward_fn.reset()

        # 验证历史数据被清空
        assert len(reward_fn.portfolio_returns_history) == 0
        assert len(reward_fn.market_returns_history) == 0
        assert len(reward_fn.benchmark_returns_history) == 0

    def test_no_nan_or_inf(self, reward_fn):
        """测试奖励计算不产生NaN或Inf"""
        # 极端情况测试
        test_cases = [
            # (portfolio_return, benchmark_return, total_value, initial_value)
            (0.0, 0.0, 1000000.0, 1000000.0),       # 零收益
            (0.1, 0.05, 1100000.0, 1000000.0),       # 大收益
            (-0.1, -0.05, 900000.0, 1000000.0),      # 负收益
            (0.001, 0.001, 1001000.0, 1000000.0),    # 小收益
        ]

        for pr, br, tv, iv in test_cases:
            reward, components, vector = reward_fn.calculate(pr, br, tv, iv, False)

            # 验证无NaN或Inf
            assert not np.isnan(reward)
            assert not np.isinf(reward)
            assert not np.any(np.isnan(vector))
            assert not np.any(np.isinf(vector))

            for value in components.values():
                assert not np.isnan(value)
                assert not np.isinf(value)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
