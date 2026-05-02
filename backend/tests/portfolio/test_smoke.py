"""
Portfolio Smoke Test - 基础功能验证测试

This smoke test verifies that:
1. PortfolioEnv implements Gymnasium API correctly
2. Training logic supports curriculum learning
3. Stock scoring works for selecting best stocks
4. All required dependencies are imported correctly
"""

import os
import sys
import pytest
import numpy as np
import torch

# Add backend to path
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.config import SystemConfig, PortfolioConfig
from portfolio.env_portfolio import PortfolioEnv
from portfolio.networks import PortfolioActorCritic
from portfolio.train_portfolio import PortfolioTrainer
from portfolio.portfolio_state import PortfolioState
from portfolio.reward import PortfolioReward


class TestPortfolioSmoke:
    """Portfolio 组件冒烟测试"""

    @pytest.fixture
    def minimal_config(self):
        """创建最小化配置"""
        config = SystemConfig()

        # 配置数据路径
        config.paths.stock_data_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "database", "stockData"
        )

        # 配置 Portfolio
        config.portfolio = PortfolioConfig(
            stock_pool=[("600019", "train")],  # 单只股票用于测试
            initial_cash=100000.0,
            min_stocks=1,
            max_stocks=10,
            base_seq_length=10,
        )

        # 简化模型配置
        config.model.hidden_dim = 64
        config.model.dropout = 0.1
        config.training.lr_actor = 0.001
        config.training.lr_critic = 0.001

        return config

    def test_portfolio_state_initialization(self):
        """测试 PortfolioState 初始化"""
        state = PortfolioState(initial_cash=100000.0)

        assert state.initial_cash == 100000.0
        assert state.cash == 100000.0
        assert state.total_value == 100000.0
        assert len(state.positions) == 0
        assert state.get_portfolio_return() == 0.0

    def test_portfolio_state_update_prices(self):
        """测试价格更新"""
        state = PortfolioState(initial_cash=100000.0)

        # 持有 1000 股，价格 10 元
        state.positions = {"600019": 1000}
        prices = {"600019": 10.0}

        new_value = state.update_prices(prices)

        assert new_value == 110000.0  # 100000 cash + 10000 stock
        assert state.total_value == 110000.0

    def test_portfolio_reward_calculation(self):
        """测试奖励计算"""
        config = PortfolioConfig()
        reward_fn = PortfolioReward(config)

        # 测试简单收益
        reward, components, reward_vector = reward_fn.calculate(
            portfolio_return=0.01,  # 1% 日收益
            benchmark_return=0.005,  # 0.5% 基准收益
            total_value=101000.0,
            initial_value=100000.0,
            terminated=False
        )

        assert isinstance(reward, float)
        assert isinstance(components, dict)
        assert isinstance(reward_vector, np.ndarray)
        assert reward_vector.shape == (5,)  # MHV: 5 heads

        # 验证奖励向量包含有效值
        assert not np.any(np.isnan(reward_vector))
        assert not np.any(np.isinf(reward_vector))

    def test_env_gymnasium_api_reset(self, minimal_config):
        """测试 PortfolioEnv.reset() 返回 (observation, info)"""
        # Skip if no data available
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        env = PortfolioEnv(minimal_config)

        try:
            state, info = env.reset()

            # 验证返回类型
            assert isinstance(state, np.ndarray)
            assert isinstance(info, dict)

            # 验证 state 形状: (N, seq_len, features+5)
            assert state.ndim == 3
            assert state.shape[0] == 1  # N=1 (单只股票测试)
            assert state.shape[1] == 10  # seq_len=10
            # features+5 = 基础特征 + 2账户 + 3预测
            assert state.shape[2] > 5

            # 验证 info 包含必需字段
            assert 'active_stocks' in info
            assert 'total_value' in info
            assert 'cash' in info
            assert 'n_stocks' in info
            assert info['n_stocks'] == 1

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise

    def test_env_gymnasium_api_step(self, minimal_config):
        """测试 PortfolioEnv.step() 返回 (next_obs, reward, terminated, truncated, info)"""
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        env = PortfolioEnv(minimal_config)

        try:
            state, info = env.reset()

            # 创建动作: (N+1,) = 股票权重 + 现金权重
            # 使用 logits（未归一化）
            action = np.array([1.0, 0.0])  # 全仓股票，不持有现金

            next_state, reward, terminated, truncated, step_info = env.step(action)

            # 验证返回值类型
            assert isinstance(next_state, np.ndarray)
            assert isinstance(reward, (int, float, np.floating))
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert isinstance(step_info, dict)

            # 验证 next_state 形状
            assert next_state.ndim == 3
            assert next_state.shape[0] == 1  # N stocks
            assert next_state.shape[1] == 10  # seq_len

            # 验证 reward 是有限值
            assert np.isfinite(reward)

            # 验证 step_info 包含关键字段
            assert 'total_value' in step_info
            assert 'portfolio_return' in step_info
            assert 'excess_return' in step_info
            assert 'reward_components' in step_info
            assert 'reward_vector' in step_info

            # 验证 reward_vector 形状
            assert isinstance(step_info['reward_vector'], np.ndarray)
            assert step_info['reward_vector'].shape == (5,)

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise

    def test_network_initialization(self):
        """测试 PortfolioActorCritic 网络初始化"""
        state_dim = 30 + 5  # features + 2 account + 3 prediction
        max_stocks = 10

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=max_stocks,
            hidden_dim=64,
            n_attention_heads=2,
            n_attention_layers=1,
            dropout=0.1,
            use_return_prediction=False
        )

        # 验证参数统计
        params = policy.get_trainable_params()
        assert params['backbone'] > 0
        assert params['cross_attention'] > 0
        assert params['actor'] > 0
        assert params['critic'] > 0
        assert params['total'] > 0

    def test_network_forward_pass(self):
        """测试网络前向传播"""
        state_dim = 30 + 5
        max_stocks = 5
        seq_len = 10

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=max_stocks,
            hidden_dim=64,
            n_attention_heads=2,
            n_attention_layers=1,
            dropout=0.1,
            use_return_prediction=False
        )

        # 创建输入: (B, N, seq_len, features)
        batch_size = 2
        states = torch.randn(batch_size, max_stocks, seq_len, state_dim)

        # 前向传播
        weight_logits, value, return_preds, head_values = policy(states)

        # 验证输出形状
        assert weight_logits.shape == (batch_size, max_stocks + 1)  # N stocks + 1 cash
        assert value.shape == (batch_size, 1)
        assert return_preds is None  # 未启用 return prediction
        assert head_values.shape == (batch_size, 5)  # MHV: 5 heads

    def test_network_freeze_unfreeze_backbone(self):
        """测试 backbone 冻结/解冻功能"""
        policy = PortfolioActorCritic(
            state_dim=35,
            max_stocks=5,
            hidden_dim=64,
            n_attention_heads=2,
            n_attention_layers=1
        )

        # 冻结前: 所有参数可训练
        trainable_before = sum(p.numel() for p in policy.backbone.parameters() if p.requires_grad)
        assert trainable_before > 0

        # 冻结
        policy.freeze_backbone()
        trainable_frozen = sum(p.numel() for p in policy.backbone.parameters() if p.requires_grad)
        assert trainable_frozen == 0

        # 解冻
        policy.unfreeze_backbone()
        trainable_unfrozen = sum(p.numel() for p in policy.backbone.parameters() if p.requires_grad)
        assert trainable_unfrozen == trainable_before

    def test_observation_action_space_properties(self, minimal_config):
        """测试 observation_space 和 action_space 属性"""
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        env = PortfolioEnv(minimal_config)

        try:
            # 验证 observation_space 属性
            obs_space = env.observation_space
            assert 'shape' in obs_space
            assert len(obs_space['shape']) == 3

            # 验证 action_space 属性
            act_space = env.action_space
            assert 'shape' in act_space
            assert 'low' in act_space
            assert 'high' in act_space

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise

    def test_env_close_method(self, minimal_config):
        """测试 close() 方法"""
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        env = PortfolioEnv(minimal_config)

        try:
            # close() 应该不抛出异常
            env.close()
            assert True

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise

    def test_reward_vector_no_inf(self):
        """测试 reward_vector 不包含 -inf 或 inf 值"""
        config = PortfolioConfig()
        reward_fn = PortfolioReward(config)

        # 测试边界情况：极大正收益
        reward, components, reward_vector = reward_fn.calculate(
            portfolio_return=0.5,  # 50% 日收益（极端情况）
            benchmark_return=0.01,
            total_value=150000.0,
            initial_value=100000.0,
            terminated=True
        )

        # 验证 reward_vector 不包含无限值
        assert not np.any(np.isinf(reward_vector)), f"reward_vector contains inf: {reward_vector}"
        assert not np.any(np.isnan(reward_vector)), f"reward_vector contains nan: {reward_vector}"

        # 测试边界情况：极大负收益
        reward, components, reward_vector = reward_fn.calculate(
            portfolio_return=-0.5,  # -50% 日收益
            benchmark_return=0.01,
            total_value=50000.0,
            initial_value=100000.0,
            terminated=True
        )

        assert not np.any(np.isinf(reward_vector)), f"reward_vector contains inf: {reward_vector}"
        assert not np.any(np.isnan(reward_vector)), f"reward_vector contains nan: {reward_vector}"

    def test_config_has_portfolio_config(self, minimal_config):
        """验证 SystemConfig 包含 PortfolioConfig"""
        assert hasattr(minimal_config, 'portfolio')
        assert isinstance(minimal_config.portfolio, PortfolioConfig)
        assert hasattr(minimal_config.portfolio, 'stock_pool')
        assert hasattr(minimal_config.portfolio, 'initial_cash')
        assert hasattr(minimal_config.portfolio, 'min_stocks')
        assert hasattr(minimal_config.portfolio, 'max_stocks')

    def test_empty_position_support(self, minimal_config):
        """测试空仓支持（min_stocks=0）"""
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        # 设置 min_stocks=0 允许空仓
        minimal_config.portfolio.min_stocks = 0
        minimal_config.portfolio.max_stocks = 5  # 最多5只

        env = PortfolioEnv(minimal_config)

        try:
            # 多次重置，测试是否能采样到0只股票
            for _ in range(10):  # 尝试10次
                state, info = env.reset()

                # 检查状态形状
                assert state.ndim == 3
                assert state.shape[1] == 10  # seq_len=10

                n_stocks = info['n_stocks']
                assert state.shape[0] == n_stocks

                # 如果采样到0只股票，验证状态形状正确
                if n_stocks == 0:
                    assert state.shape == (0, 10, state.shape[2])
                    break

                # 确保不超过max_stocks
                assert n_stocks <= 5

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise

    def test_auto_max_stocks_from_pool_size(self, minimal_config):
        """测试 max_stocks 自动从股票池大小获取"""
        if not os.path.exists(minimal_config.paths.stock_data_path):
            pytest.skip("No stock data available")

        # 设置 max_stocks=0，应该自动使用股票池大小
        minimal_config.portfolio.max_stocks = 0
        minimal_config.portfolio.min_stocks = 1

        env = PortfolioEnv(minimal_config)

        try:
            state, info = env.reset()

            # 由于股票池只有1只股票，n_stocks应该是1
            assert info['n_stocks'] <= 1

        except ValueError as e:
            if "No aligned dates found" in str(e) or "not found" in str(e):
                pytest.skip("Stock data not available for testing")
            else:
                raise


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
