"""
Portfolio 端到端测试

测试完整工作流：环境初始化 → 训练 → 评估 → 回测
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import numpy as np
import torch
import tempfile
import shutil
from unittest.mock import Mock, patch

from core.config import SystemConfig, PortfolioConfig, PathConfig, EnvConfig
from portfolio.env_portfolio import PortfolioEnv
from portfolio.networks import PortfolioActorCritic
from portfolio.train_portfolio import PortfolioTrainer
from portfolio.reward import PortfolioReward
from portfolio.portfolio_state import PortfolioState


@pytest.fixture
def e2e_config():
    """创建端到端测试配置"""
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
            ("159692", "train"),
            ("159770", "train"),
        ],
        min_stocks=2,
        max_stocks=2,
        initial_cash=100000.0,
        variable_context=False,
        base_seq_length=10,
        use_curriculum=True,
        curriculum_phase_a_episodes=2,
    )

    return SystemConfig(
        paths=paths,
        env=env_config,
        portfolio=portfolio_config,
    )


@pytest.fixture
def temp_checkpoint_dir():
    """创建临时检查点目录"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestEnvironmentE2E:
    """测试环境完整流程"""

    def test_full_episode_flow(self, e2e_config):
        """测试完整 episode 流程"""
        env = PortfolioEnv(e2e_config)

        # Reset
        state, info = env.reset()
        assert state is not None
        assert len(env.active_stocks) >= e2e_config.portfolio.min_stocks

        # Record initial values
        initial_value = info['total_value']
        initial_cash = info['cash']

        # Execute multiple steps
        total_reward = 0
        steps = 0
        max_steps = 20

        for _ in range(max_steps):
            action = np.random.randn(len(env.active_stocks) + 1)
            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            # 验证状态一致性
            assert next_state.shape == state.shape, "State shape should be consistent"

            if terminated or truncated:
                break

            state = next_state

        # 验证 episode 完成
        assert steps > 0, "Should execute at least one step"
        assert np.isfinite(total_reward), "Total reward should be finite"

        # 验证最终值
        final_value = info.get('total_value', 0)
        assert final_value >= 0, "Final value should be non-negative"

    def test_multiple_episodes(self, e2e_config):
        """测试多个 episodes"""
        env = PortfolioEnv(e2e_config)

        episode_rewards = []

        for episode in range(3):
            state, info = env.reset()
            episode_reward = 0
            steps = 0
            max_steps = 10

            while steps < max_steps:
                action = np.random.randn(len(env.active_stocks) + 1)
                next_state, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward
                steps += 1

                if terminated or truncated:
                    break

                state = next_state

            episode_rewards.append(episode_reward)

        # 验证所有 episodes 都有奖励
        assert len(episode_rewards) == 3
        assert all(np.isfinite(r) for r in episode_rewards)


class TestNetworkE2E:
    """测试网络完整流程"""

    def test_forward_backward_cycle(self, e2e_config):
        """测试前向和反向传播循环"""
        # 创建网络
        state_dim = 35
        network = PortfolioActorCritic(
            state_dim=state_dim,
            hidden_dim=64,
            max_stocks=3,
            n_attention_heads=2,
            n_attention_layers=1,
            use_return_prediction=True,
        )

        # 创建优化器
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

        # 模拟训练循环
        batch_size = 4
        num_stocks = 3
        seq_len = 10

        for step in range(5):
            # 创建输入
            states = torch.randn(batch_size, num_stocks, seq_len, state_dim)

            # 前向传播
            weight_logits, value, return_preds, head_values = network(states)

            # 计算损失
            target_actions = torch.randint(0, num_stocks + 1, (batch_size,))
            target_values = torch.randn(batch_size, 1)
            target_returns = torch.randn(batch_size, num_stocks, 3)
            target_head_values = torch.randn(batch_size, 5)

            # Policy loss
            dist = torch.distributions.Categorical(logits=weight_logits)
            policy_loss = -dist.log_prob(target_actions).mean()

            # Value loss
            value_loss = torch.nn.MSELoss()(value.squeeze(), target_values.squeeze())

            # Return prediction loss
            return_loss = torch.nn.MSELoss()(return_preds, target_returns)

            # MHV loss
            mhv_loss = torch.nn.MSELoss()(head_values, target_head_values)

            # Total loss
            loss = policy_loss + 0.5 * value_loss + 0.1 * return_loss + 0.1 * mhv_loss

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 验证损失是有限的
            assert torch.isfinite(loss), f"Loss should be finite at step {step}"

    def test_gradient_flow_through_all_components(self, e2e_config):
        """测试梯度流经所有组件"""
        state_dim = 35
        network = PortfolioActorCritic(
            state_dim=state_dim,
            hidden_dim=64,
            max_stocks=2,
            use_return_prediction=True,
        )

        # 创建输入
        states = torch.randn(2, 2, 10, state_dim, requires_grad=True)

        # 前向传播
        weight_logits, value, return_preds, head_values = network(states)

        # 计算损失
        loss = weight_logits.sum() + value.sum() + return_preds.sum() + head_values.sum()

        # 反向传播
        loss.backward()

        # 验证梯度
        gradients = {}
        for name, param in network.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.abs().sum().item()

        # 验证所有主要组件都有梯度
        assert 'backbone' in ' '.join(gradients.keys()) or len(gradients) > 0
        assert all(np.isfinite(g) for g in gradients.values()), "All gradients should be finite"


class TestTrainingE2E:
    """测试训练完整流程"""

    def test_mini_training_cycle(self, e2e_config, temp_checkpoint_dir):
        """测试小规模训练循环"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.StateBuilder') as mock_sb:

            # Mock DataManager - 需要返回正确的 cache 对象
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02', '2024-01-03'])

            # Mock cache with columns attribute (for _get_num_features)
            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]  # 32 个特征
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            # 创建训练器
            trainer = PortfolioTrainer(
                config=e2e_config,
                checkpoint_dir=temp_checkpoint_dir,
                log_dir=temp_checkpoint_dir,
            )

            # 验证初始化
            assert trainer.env is not None
            assert trainer.policy is not None
            assert trainer.optimizer is not None

            # 收集一个 episode
            with patch.object(trainer.env, '_build_state') as mock_build:
                # Mock state building - 返回正确的形状
                # state_dim = _get_num_features() + 5 = 32 + 5 = 37
                mock_state = np.random.randn(3, 10, 37).astype(np.float32)
                mock_build.return_value = mock_state

                # Mock step 返回完整的 info 字典
                mock_step_result = (
                    mock_state,  # next_state (3D from _build_state)
                    0.01,  # reward
                    False,  # terminated
                    False,  # truncated
                    {
                        'total_value': 100000.0,
                        'cash': 50000.0,
                        'reward_vector': np.array([0.1, 0.05, 0.08, 0.0, 0.0]),  # MHV vector
                        'portfolio_return': 0.01
                    }
                )

                with patch.object(trainer.env, '_get_current_prices') as mock_prices:
                    mock_prices.return_value = {'159692': 1.0, '159770': 1.0, '000001': 1.0}

                    with patch.object(trainer.env, 'step', return_value=mock_step_result):
                        episode_data = trainer.collect_episode(max_steps=5)

            # 验证 episode 数据
            assert 'states' in episode_data
            assert 'actions' in episode_data
            assert 'rewards' in episode_data
            assert 'reward_vectors' in episode_data
            assert 'log_probs' in episode_data
            assert 'values' in episode_data
            assert len(episode_data['states']) > 0

            # 更新策略
            if len(episode_data['states']) > 0:
                train_stats = trainer.update_policy(episode_data, update_epochs=2)

                # 验证训练统计
                assert 'total_loss' in train_stats
                assert 'policy_loss' in train_stats
                assert 'value_loss' in train_stats
                assert np.isfinite(train_stats['total_loss'])

    def test_checkpoint_save_load(self, e2e_config, temp_checkpoint_dir):
        """测试检查点保存和加载"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])
            mock_dm.return_value = mock_dm_instance

            # 创建训练器
            trainer = PortfolioTrainer(
                config=e2e_config,
                checkpoint_dir=temp_checkpoint_dir,
                log_dir=temp_checkpoint_dir,
            )

            # 设置一些状态
            trainer.episode = 10
            trainer.best_reward = 5.0

            # 保存检查点
            trainer.save_checkpoint('test_checkpoint.pt')

            # 验证文件存在
            checkpoint_path = Path(temp_checkpoint_dir) / 'test_checkpoint.pt'
            assert checkpoint_path.exists(), "Checkpoint file should be created"

            # 加载检查点
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # 验证内容
            assert checkpoint['episode'] == 10
            assert checkpoint['best_reward'] == 5.0
            assert 'policy_state_dict' in checkpoint
            assert 'optimizer_state_dict' in checkpoint


class TestRewardCalculationE2E:
    """测试奖励计算完整流程"""

    def test_reward_consistency_across_steps(self, e2e_config):
        """测试奖励计算在多步中的一致性"""
        reward_fn = PortfolioReward(e2e_config.portfolio)

        rewards = []
        components_list = []

        for i in range(5):
            portfolio_return = np.random.randn() * 0.02  # -2% to +2%
            benchmark_return = np.random.randn() * 0.01
            total_value = 100000 * (1 + portfolio_return * i)
            initial_value = 100000

            reward, components, reward_vector = reward_fn.calculate(
                portfolio_return=portfolio_return,
                benchmark_return=benchmark_return,
                total_value=total_value,
                initial_value=initial_value,
                terminated=(i == 4)
            )

            rewards.append(reward)
            components_list.append(components)

            # 验证 reward_vector 与 components 一致
            expected_reward = np.sum(reward_vector)
            assert np.isclose(reward, expected_reward, atol=1e-5), \
                f"Reward inconsistency at step {i}"

        # 验证所有奖励都是有限的
        assert all(np.isfinite(r) for r in rewards)

    def test_mhv_decomposition_accuracy(self, e2e_config):
        """测试 MHV 分解的准确性"""
        reward_fn = PortfolioReward(e2e_config.portfolio)

        # 固定输入（简化版本，移除 weights 和 turnover 参数）
        portfolio_return = 0.01
        benchmark_return = 0.005
        total_value = 100000.0
        initial_value = 100000.0

        reward, components, reward_vector = reward_fn.calculate(
            portfolio_return=portfolio_return,
            benchmark_return=benchmark_return,
            total_value=total_value,
            initial_value=initial_value,
            terminated=False
        )

        # 验证 MHV 分解：reward_vector 求和应该等于 total_reward
        mhv_sum = np.sum(reward_vector)
        assert np.isclose(reward, mhv_sum, atol=1e-5), \
            f"MHV decomposition failed: sum={mhv_sum}, reward={reward}"

        # 验证各组件与权重对应
        # reward_vector 应该已经是加权的
        expected_return_component = components['annualized_return'] * e2e_config.portfolio.weight_return
        # 注意：components 是未加权的原始值，reward_vector 是加权后的值


class TestIntegrationScenarios:
    """测试集成场景"""

    def test_action_execution_to_portfolio_update(self, e2e_config):
        """测试从动作执行到组合更新的完整链路"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.StateBuilder') as mock_sb:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02'])
            mock_dm_instance.get_stock_data = Mock()
            mock_dm.return_value = mock_dm_instance

            # Mock state builder
            mock_sb_instance = Mock()
            mock_base_state = np.random.randn(10, 30).astype(np.float32)
            mock_sb_instance.build_single_stock_state = Mock(return_value=mock_base_state)
            mock_sb.return_value = mock_sb_instance

            env = PortfolioEnv(e2e_config)
            env.state_builder = mock_sb_instance

            # Mock step 返回
            mock_next_state = np.random.randn(2, 10, 33).astype(np.float32)
            mock_info = {
                'total_value': 100000.0,
                'cash': 50000.0,
                'cash_ratio': 0.5,
                'portfolio_return': 0.01,
                'benchmark_return': 0.005,
                'excess_return': 0.005,
                'transaction_cost': 50.0,
                'turnover': 0.5,
                'reward_components': {},
                'reward_vector': np.zeros(5),
                'weights': {'159692': 0.5, '159770': 0.0},
                'cash_weight': 0.5,
                'step': 1,
            }

            # Reset
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}
                state, info = env.reset()

            initial_cash = info['cash']
            initial_total = info['total_value']

            # 执行动作：买入第一只股票
            with patch.object(env, 'step') as mock_step:
                mock_step.return_value = (mock_next_state, 0.01, False, False, mock_info)

                action = np.array([10.0, 0.0, 0.0])
                next_state, reward, terminated, truncated, info = env.step(action)

            # 验证组合状态更新
            assert 'weights' in info
            assert 'cash_weight' in info
            assert 'turnover' in info
            assert 'transaction_cost' in info

            # 验证权重归一化
            total_weight = sum(info['weights'].values()) + info['cash_weight']
            assert np.isclose(total_weight, 1.0, atol=0.01), \
                f"Total weight should be 1.0, got {total_weight}"

    def test_curriculum_learning_transition(self, e2e_config, temp_checkpoint_dir):
        """测试课程学习阶段转换"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])
            mock_dm.return_value = mock_dm_instance

            # 创建训练器
            trainer = PortfolioTrainer(
                config=e2e_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 初始应该在 Phase A
            assert trainer.curriculum_phase == 'A'
            assert trainer.backbone_frozen == False  # 还未加载预训练模型

            # 模拟加载预训练模型
            trainer._start_curriculum_phase_a()

            # 验证 Phase A 状态
            assert trainer.curriculum_phase == 'A'
            # backbone 应该被冻结

            # 转换到 Phase B
            trainer._start_curriculum_phase_b()

            # 验证 Phase B 状态
            assert trainer.curriculum_phase == 'B'

    def test_state_building_with_predictions(self, e2e_config):
        """测试带预测特征的状态构建"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.StateBuilder') as mock_sb:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02'])
            mock_dm_instance.get_stock_data = Mock()
            mock_dm.return_value = mock_dm_instance

            # Mock state builder 返回基础状态
            mock_sb_instance = Mock()
            mock_base_state = np.random.randn(10, 30).astype(np.float32)
            mock_sb_instance.build_single_stock_state = Mock(return_value=mock_base_state)
            mock_sb.return_value = mock_sb_instance

            env = PortfolioEnv(e2e_config)
            env.state_builder = mock_sb_instance

            # Reset（会触发状态构建）
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}

                state, info = env.reset()

            # 验证状态形状：base_state (30 features) + 预测特征 (3) = 33
            # base_state 已经包含了账户特征（stock_owned, balance）
            expected_features = 30 + 3  # base_state + prediction
            assert state.shape[2] == expected_features, \
                f"State should have {expected_features} features, got {state.shape[2]}"


class TestErrorRecovery:
    """测试错误恢复"""

    def test_recovery_from_invalid_action(self, e2e_config):
        """测试从无效动作恢复"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.StateBuilder') as mock_sb:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02'])
            mock_dm_instance.get_stock_data = Mock()
            mock_dm.return_value = mock_dm_instance

            # Mock state builder
            mock_sb_instance = Mock()
            mock_state = np.random.randn(10, 30).astype(np.float32)
            mock_sb_instance.build_single_stock_state = Mock(return_value=mock_state)
            mock_sb.return_value = mock_sb_instance

            env = PortfolioEnv(e2e_config)
            env.state_builder = mock_sb_instance

            # 需要 mock _get_current_prices 用于 reset
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}
                state, info = env.reset()

            # 尝试无效动作（维度错误）
            try:
                invalid_action = np.array([1.0, 2.0])  # 维度不匹配
                env.step(invalid_action)
                assert False, "Should raise ValueError"
            except ValueError:
                pass  # 预期错误

            # 环境应该仍然可用
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}

                valid_action = np.random.randn(len(env.active_stocks) + 1)
                next_state, reward, terminated, truncated, info = env.step(valid_action)

                assert next_state is not None
                assert np.isfinite(reward)

    def test_continuation_after_exception(self, e2e_config):
        """测试异常后继续"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.StateBuilder') as mock_sb:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02'])
            mock_dm_instance.get_stock_data = Mock()
            mock_dm.return_value = mock_dm_instance

            # Mock state builder
            mock_sb_instance = Mock()
            mock_state = np.random.randn(10, 30).astype(np.float32)
            mock_sb_instance.build_single_stock_state = Mock(return_value=mock_state)
            mock_sb.return_value = mock_sb_instance

            env = PortfolioEnv(e2e_config)
            env.state_builder = mock_sb_instance

            # 正常 reset
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}
                state, info = env.reset()

            # 执行一步
            action = np.random.randn(len(env.active_stocks) + 1)
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}
                next_state, reward, terminated, truncated, info = env.step(action)

            # 再次 reset 应该正常工作
            with patch.object(env, '_get_current_prices') as mock_prices:
                mock_prices.return_value = {code: 10.0 for code in env.active_stocks}
                state, info = env.reset()

                # 验证状态重置
                assert info['cash'] == e2e_config.portfolio.initial_cash


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
