"""
测试简化后的Portfolio奖励函数

验证组合奖励函数的核心口径：
absolute_return + alpha_return_vs_equal_weight_BH - transaction_cost_penalty - drawdown_increment_penalty。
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
        )

    @pytest.fixture
    def reward_fn(self, config):
        """创建奖励函数实例"""
        return PortfolioReward(config)

    def test_init_simplified(self, reward_fn):
        """测试初始化是否只保留收益和alpha权重"""
        assert hasattr(reward_fn, 'w1')
        assert hasattr(reward_fn, 'w3')
        # 验证不再有 downside / rolling-risk / MHV trick 权重
        assert not hasattr(reward_fn, 'w2')
        assert not hasattr(reward_fn, 'w4')
        assert not hasattr(reward_fn, 'w5')

    def test_calculate_signature(self, reward_fn):
        """测试calculate方法保留交易成本输入，但不需要权重/MHV目标"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        reward, components, vector = reward_fn.calculate(
            portfolio_return=portfolio_return,
            benchmark_return=benchmark_return,
            total_value=total_value,
            initial_value=initial_value,
            transaction_cost=120.0,
            terminated=False
        )

        # 验证返回值类型
        assert isinstance(reward, (float, np.floating))
        assert isinstance(components, dict)
        assert isinstance(vector, np.ndarray)

    def test_reward_components_simplified(self, reward_fn):
        """reward只保留四个核心组件，其他复杂项只允许以raw字段记录"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        _, components, vector = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value,
            transaction_cost=500.0,
            terminated=False
        )

        # 验证保留的四个训练组件
        assert 'absolute_return' in components
        assert 'alpha_return' in components
        assert 'transaction_penalty' in components
        assert 'drawdown_penalty' in components

        # 验证不再作为reward组件输出的复杂项
        removed = {
            'annualized_return',
            'downside_penalty',
            'differential_return',
            'concentration_penalty',
            'uncertainty_penalty',
            'turnover_penalty',
            'terminal_reward',
            'terminal_diff_reward',
            'rolling_excess_return',
        }
        assert removed.isdisjoint(components.keys())

        # 原始值仍可用于可视化/诊断
        assert 'raw_portfolio_return' in components
        assert 'raw_benchmark_return' in components
        assert 'excess_return' in components

        assert components['transaction_penalty'] < 0
        assert vector.shape == (1,)
        assert vector[0] == pytest.approx(sum(
            components[k] for k in (
                'absolute_return',
                'alpha_return',
                'transaction_penalty',
                'drawdown_penalty',
            )
        ))

    def test_mhv_vector_simplified(self, reward_fn):
        """reward_vector不再是5维MHV目标，只保留单标量兼容字段"""
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 1050000.0
        initial_value = 1000000.0

        _, _, vector = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        assert vector.shape == (1,)
        assert vector.dtype == np.float32
        assert vector[0] != 0.0

    def test_reward_calculation_logic(self, reward_fn):
        """测试奖励计算逻辑（简化公式）"""
        portfolio_return = 0.02  # 2% return
        benchmark_return = 0.01  # 1% benchmark
        total_value = 1020000.0
        initial_value = 1000000.0

        reward, components, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value, initial_value, False
        )

        # 验证奖励由以下组件构成：
        # reward = absolute_return + alpha_return - transaction_penalty - drawdown_increment_penalty

        # 正收益应该贡献正奖励
        assert components['absolute_return'] > 0

        # 超额收益应该贡献正奖励
        assert components['alpha_return'] > 0

        # 无回撤，回撤惩罚应为0
        assert components['drawdown_penalty'] == 0

    def test_no_terminal_reward(self, reward_fn):
        """终端状态不再添加Sharpe/终端alpha奖励"""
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

        assert 'terminal_reward' not in comp_terminal
        assert 'terminal_diff_reward' not in comp_terminal
        assert comp_terminal == comp_non_terminal
        assert reward_terminal == pytest.approx(reward_non_terminal)

    def test_drawdown_penalty(self, reward_fn):
        """测试回撤惩罚逻辑"""
        portfolio_return = -0.01
        benchmark_return = 0.0
        initial_value = 1000000.0

        # 第一次低于初始峰值会产生新增最大回撤惩罚。
        total_value_no_drawdown = 850000.0  # 85%
        _, comp_no_dd, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value_no_drawdown, initial_value, False
        )
        assert comp_no_dd['drawdown_penalty'] < 0

        reward_fn.reset()

        # 只惩罚“新增”的最大回撤；第一次跌破峰值产生惩罚。
        total_value_drawdown = 750000.0
        _, comp_dd, _ = reward_fn.calculate(
            portfolio_return, benchmark_return, total_value_drawdown, initial_value, False
        )
        assert comp_dd['drawdown_penalty'] < 0  # 回撤惩罚为负

        # 相同回撤未继续扩大，不重复惩罚。
        _, comp_same_dd, _ = reward_fn.calculate(
            0.0, 0.0, total_value_drawdown, initial_value, False
        )
        assert comp_same_dd['drawdown_penalty'] == 0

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
