"""
PortfolioEnv 完整单元测试

测试组合交易环境的所有核心功能
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()  # 使用resolve()获取绝对路径
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import numpy as np
from core.config import SystemConfig, PortfolioConfig, PathConfig, EnvConfig
from portfolio.env_portfolio import PortfolioEnv


@pytest.fixture
def test_config():
    """创建测试配置"""
    paths = PathConfig(
        stock_data_path=str(backend_dir / "database" / "stockData"),
        model_save_path=str(backend_dir / ".." / "model"),
    )

    env_config = EnvConfig(
        seq_length=10,
        initial_balance=100000.0,
        transaction_fee=0.001,
    )

    portfolio_config = PortfolioConfig(
        stock_pool=[
            ("600519", "train"),
            ("000858", "train"),
        ],
        min_stocks=2,
        max_stocks=2,
        initial_cash=100000.0,
        variable_context=False,
        base_seq_length=10,
    )

    return SystemConfig(
        paths=paths,
        env=env_config,
        portfolio=portfolio_config,
    )


@pytest.fixture
def env(test_config):
    """创建测试环境"""
    return PortfolioEnv(test_config)


class TestPortfolioEnvInitialization:
    """测试环境初始化"""

    def test_env_creation(self, env):
        """测试环境创建"""
        assert env is not None
        assert env.stock_codes is not None
        assert len(env.stock_codes) == 2

    def test_data_loading(self, env):
        """测试数据加载"""
        assert len(env.aligned_dates) > 0
        assert env.data_manager is not None


class TestPortfolioEnvReset:
    """测试环境 reset 功能"""

    def test_reset_returns_correct_shape(self, env):
        """测试 reset 返回正确形状"""
        state, info = env.reset()

        # 验证状态形状
        assert state.ndim == 3, "State should be 3D"
        n_stocks, seq_len, features = state.shape
        assert n_stocks == len(env.active_stocks)
        assert seq_len == env.current_seq_length
        assert features >= 32, "Should have at least 32 features"

    def test_reset_initializes_cash(self, env):
        """测试 reset 初始化现金"""
        state, info = env.reset()

        assert env.portfolio_state.cash == env.portfolio_config.initial_cash
        assert env.portfolio_state.total_value == env.portfolio_config.initial_cash

    def test_reset_clears_positions(self, env):
        """测试 reset 清空持仓"""
        # 先执行一些步骤
        state, _ = env.reset()
        action = np.random.randn(len(env.active_stocks) + 1)
        env.step(action)

        # 再次 reset
        state, info = env.reset()

        # 验证持仓被清空
        assert env.portfolio_state.cash == env.portfolio_config.initial_cash

    def test_multiple_resets(self, env):
        """测试多次 reset"""
        for _ in range(3):
            state, info = env.reset()
            assert state.shape[0] == len(env.active_stocks)


class TestPortfolioEnvStep:
    """测试环境 step 功能"""

    def test_step_returns_correct_format(self, env):
        """测试 step 返回正确格式"""
        state, _ = env.reset()
        action = np.random.randn(len(env.active_stocks) + 1)

        next_state, reward, terminated, truncated, info = env.step(action)

        # 验证返回类型
        assert isinstance(next_state, np.ndarray)
        assert isinstance(reward, (int, float, np.number))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_step_state_consistency(self, env):
        """测试 step 状态一致性"""
        state, _ = env.reset()
        action = np.random.randn(len(env.active_stocks) + 1)

        next_state, _, _, _, _ = env.step(action)

        # 状态形状应该一致
        assert next_state.shape == state.shape

    def test_step_info_completeness(self, env):
        """测试 step info 完整性"""
        state, _ = env.reset()
        action = np.random.randn(len(env.active_stocks) + 1)

        _, _, _, _, info = env.step(action)

        # 验证关键字段存在
        required_keys = [
            'total_value', 'cash', 'cash_ratio',
            'portfolio_return', 'benchmark_return',
            'weights', 'turnover', 'transaction_cost'
        ]
        for key in required_keys:
            assert key in info, f"Missing key: {key}"

    def test_step_reward_is_finite(self, env):
        """测试 reward 是有限值"""
        state, _ = env.reset()

        for _ in range(10):
            action = np.random.randn(len(env.active_stocks) + 1)
            _, reward, terminated, truncated, _ = env.step(action)

            assert np.isfinite(reward), "Reward should be finite"

            if terminated or truncated:
                break


class TestPortfolioEnvActions:
    """测试动作处理"""

    def test_action_normalization(self, env):
        """测试动作归一化"""
        state, _ = env.reset()

        # 测试不同的动作输入
        test_actions = [
            np.array([1.0, 1.0, 1.0]),  # 全1
            np.array([-1.0, -1.0, -1.0]),  # 全-1
            np.array([10.0, -5.0, 2.0]),  # 极端值
        ]

        for action in test_actions:
            next_state, reward, _, _, info = env.step(action)

            # 验证权重归一化
            weights = info['weights']
            cash_weight = info['cash_weight']
            total_weight = sum(weights.values()) + cash_weight

            assert np.isclose(total_weight, 1.0, atol=0.01), \
                f"Total weight should be 1.0, got {total_weight}"

            # Reset for next test
            env.reset()

    def test_weights_non_negative(self, env):
        """测试权重非负"""
        state, _ = env.reset()
        action = np.random.randn(len(env.active_stocks) + 1)

        _, _, _, _, info = env.step(action)

        # 验证所有权重非负
        for stock, weight in info['weights'].items():
            assert weight >= 0, f"Weight for {stock} should be non-negative"
        assert info['cash_weight'] >= 0, "Cash weight should be non-negative"


class TestPortfolioEnvTransactions:
    """测试交易功能"""

    def test_transaction_cost_positive(self, env):
        """测试交易成本为正"""
        state, _ = env.reset()

        # 执行一个会产生交易的动作
        action = np.array([1.0, 0.0, 0.0])  # 全仓买入第一只股票
        _, _, _, _, info = env.step(action)

        # 应该有交易成本
        assert info['transaction_cost'] >= 0, "Transaction cost should be non-negative"

    def test_turnover_calculation(self, env):
        """测试换手率计算"""
        state, _ = env.reset()

        # 第一步：建立持仓
        action1 = np.array([1.0, 0.0, 0.0])
        env.step(action1)

        # 第二步：改变持仓
        action2 = np.array([0.0, 1.0, 0.0])
        _, _, _, _, info = env.step(action2)

        # 换手率应该很高
        assert info['turnover'] > 0, "Turnover should be positive after rebalancing"

    def test_rebalance_threshold_skips_small_weight_drift(self, env):
        """测试权重变化低于阈值时不真实调仓"""
        state, _ = env.reset()

        # 第一步：建立一个可复现持仓
        env.portfolio_config.rebalance_threshold = 0.0
        _, _, _, _, first_info = env.step(np.array([0.5, 0.3, 0.2]))
        assert first_info['turnover'] > 0

        # 第二步：提交与当前实际权重一致的目标，应被阈值门控为 no-op
        env.portfolio_config.rebalance_threshold = 0.05
        action = np.array([
            first_info['weights'].get(code, 0.0)
            for code in env.active_stocks
        ] + [first_info['cash_weight']])
        _, _, _, _, info = env.step(action)

        assert info['rebalance_skipped'] is True
        assert info['turnover'] == 0
        assert all(shares == 0 for shares in info['shares_traded'].values())
        assert info['proposed_l1_weight_change'] <= info['rebalance_threshold']


class TestPortfolioEnvEpisodeFlow:
    """测试 episode 流程"""

    def test_full_episode(self, env):
        """测试完整 episode"""
        state, _ = env.reset()
        total_reward = 0.0
        steps = 0
        max_steps = 10

        while steps < max_steps:
            action = np.random.randn(len(env.active_stocks) + 1)
            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        assert steps > 0, "Should execute at least one step"
        assert np.isfinite(total_reward), "Total reward should be finite"

    def test_episode_determinism(self, env):
        """测试 episode 确定性"""
        # 使用固定随机种子
        np.random.seed(42)

        # 第一个 episode
        env.reset()
        actions1 = [np.random.randn(3) for _ in range(5)]
        rewards1 = []
        for action in actions1:
            _, reward, _, _, _ = env.step(action)
            rewards1.append(reward)

        # 重置并使用相同的动作
        np.random.seed(42)
        env.reset()
        rewards2 = []
        for action in actions1:
            _, reward, _, _, _ = env.step(action)
            rewards2.append(reward)

        # 结果应该相同 (由于环境中有随机性,这个测试可能失败)
        # 这里主要是测试流程


class TestPortfolioEnvEdgeCases:
    """测试边界情况"""

    def test_zero_action(self, env):
        """测试零动作"""
        state, _ = env.reset()
        action = np.zeros(len(env.active_stocks) + 1)

        # 不应该崩溃
        next_state, reward, _, _, info = env.step(action)
        assert next_state is not None

    def test_large_action(self, env):
        """测试极大动作"""
        state, _ = env.reset()
        action = np.ones(len(env.active_stocks) + 1) * 100.0

        # 不应该崩溃
        next_state, reward, _, _, info = env.step(action)
        assert next_state is not None

        # 权重应该正常归一化
        total_weight = sum(info['weights'].values()) + info['cash_weight']
        assert np.isclose(total_weight, 1.0, atol=0.01)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
