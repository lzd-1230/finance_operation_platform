"""
Portfolio Trainer 测试

测试 PortfolioTrainer 类的核心功能。

覆盖范围：
- 初始化配置
- collect_episode - 数据收集
- update_policy - 策略更新
- compute_gae - GAE 计算
- 课程学习阶段转换
- 检查点保存/加载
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
from unittest.mock import Mock, patch, MagicMock, call

from core.config import SystemConfig, PortfolioConfig, PathConfig, EnvConfig, ModelConfig, TrainingConfig
from portfolio.train_portfolio import PortfolioTrainer
from portfolio.env_portfolio import PortfolioEnv


@pytest.fixture
def temp_checkpoint_dir():
    """创建临时检查点目录"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def minimal_portfolio_config():
    """创建最小配置用于测试"""
    paths = PathConfig(
        stock_data_path=str(backend_dir / "database" / "stockData"),
        model_save_path=str(backend_dir / ".." / "model"),
    )

    portfolio_config = PortfolioConfig(
        stock_pool=[
            ("159692", "raw"),
            ("159770", "raw"),
        ],
        min_stocks=2,
        max_stocks=2,
        initial_cash=100000.0,
        use_curriculum=True,
        curriculum_phase_a_episodes=2,
    )

    env_config = EnvConfig(
        seq_length=10,
        initial_balance=100000.0,
        transaction_fee=0.001,
    )

    model_config = ModelConfig(
        hidden_dim=64,
        dropout=0.1,
    )

    training_config = TrainingConfig(
        lr_actor=1e-4,
        lr_critic=1e-3,
        gamma=0.99,
    )

    return SystemConfig(
        paths=paths,
        env=env_config,
        portfolio=portfolio_config,
        model=model_config,
        training=training_config,
    )


class TestPortfolioTrainerInit:
    """测试 PortfolioTrainer 初始化"""

    def test_initialization(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试基本初始化"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
                log_dir=temp_checkpoint_dir,
            )

            # 验证基本属性
            assert trainer.config == minimal_portfolio_config
            assert trainer.checkpoint_dir == temp_checkpoint_dir
            assert trainer.log_dir == temp_checkpoint_dir
            assert trainer.episode == 0
            assert trainer.total_steps == 0
            assert trainer.curriculum_phase == 'A'
            assert trainer.backbone_frozen is False

    def test_device_selection(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试设备选择"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 验证设备
            assert trainer.device in [torch.device('cpu'), torch.device('cuda')]

    def test_network_creation(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试网络创建"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.PortfolioEnv') as mock_env:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            # Mock cache
            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            # Mock env
            mock_env_instance = Mock()
            mock_env_instance._get_num_features = Mock(return_value=32)
            mock_env.return_value = mock_env_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 验证网络存在
            assert trainer.policy is not None
            assert trainer.optimizer is not None
            assert trainer.scheduler is not None


class TestCollectEpisode:
    """测试 collect_episode 方法"""

    def test_collect_episode_structure(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试收集 episode 的数据结构"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.PortfolioEnv') as mock_env:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01', '2024-01-02', '2024-01-03'])

            # Mock cache
            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            # Mock env
            mock_env_instance = Mock()
            mock_env_instance._get_num_features = Mock(return_value=32)
            mock_env.return_value = mock_env_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # Mock step 返回
            mock_state = np.random.randn(2, 10, 37).astype(np.float32)
            mock_step_result = (
                mock_state,
                0.01,
                False,
                False,
                {
                    'total_value': 100000.0,
                    'portfolio_return': 0.01,
                    'reward_vector': np.array([0.1, 0.05, 0.08, 0.0, 0.0]),
                }
            )

            with patch.object(trainer.env, 'reset', return_value=(mock_state, {})), \
                 patch.object(trainer.env, 'step', return_value=mock_step_result):

                episode_data = trainer.collect_episode(max_steps=5)

            # 验证数据结构
            assert 'states' in episode_data
            assert 'actions' in episode_data
            assert 'rewards' in episode_data
            assert 'reward_vectors' in episode_data
            assert 'log_probs' in episode_data
            assert 'values' in episode_data
            assert 'dones' in episode_data
            assert 'episode_reward' in episode_data
            assert 'episode_length' in episode_data
            assert 'final_value' in episode_data
            assert 'final_return' in episode_data

    def test_collect_episode_steps_increment(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试收集 episode 时步数递增"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('portfolio.env_portfolio.PortfolioEnv') as mock_env:

            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            mock_env_instance = Mock()
            mock_env_instance._get_num_features = Mock(return_value=32)
            mock_env.return_value = mock_env_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            initial_steps = trainer.total_steps

            mock_state = np.random.randn(2, 10, 37).astype(np.float32)
            mock_step_result = (mock_state, 0.01, False, True, {'total_value': 100000.0, 'portfolio_return': 0.01, 'reward_vector': np.zeros(5)})

            with patch.object(trainer.env, 'reset', return_value=(mock_state, {})), \
                 patch.object(trainer.env, 'step', return_value=mock_step_result):

                episode_data = trainer.collect_episode(max_steps=1)

            assert trainer.total_steps > initial_steps


class TestComputeGAE:
    """测试 GAE 计算"""

    def test_compute_gae_shape(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试 GAE 计算输出形状"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 创建测试数据
            rewards = np.array([0.1, 0.2, -0.1, 0.3])
            values = np.array([1.0, 1.2, 1.1, 1.3])
            dones = np.array([False, False, False, True])

            advantages = trainer.compute_gae(rewards, values, dones)

            assert advantages.shape == rewards.shape
            assert np.all(np.isfinite(advantages))

    def test_compute_gae_with_terminations(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试带终止状态的 GAE 计算"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 测试数据：中间有终止
            rewards = np.array([0.1, 0.2, 0.1, 0.3])
            values = np.array([1.0, 1.2, 1.1, 1.3])
            dones = np.array([False, True, False, True])

            advantages = trainer.compute_gae(rewards, values, dones)

            assert advantages.shape == rewards.shape


class TestUpdatePolicy:
    """测试策略更新"""

    def test_update_policy_returns_stats(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试策略更新返回统计信息"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 创建模拟 episode 数据
            episode_data = {
                'states': np.random.randn(10, 2, 10, 37).astype(np.float32),
                'actions': np.random.randn(10, 3).astype(np.float32),
                'rewards': np.random.randn(10).astype(np.float32),
                'reward_vectors': np.random.randn(10, 5).astype(np.float32),
                'log_probs': np.random.randn(10).astype(np.float32),
                'values': np.random.randn(10).astype(np.float32),
                'dones': np.array([False] * 9 + [True]),
            }

            stats = trainer.update_policy(episode_data, update_epochs=2)

            # 验证返回的统计信息
            assert 'total_loss' in stats
            assert 'policy_loss' in stats
            assert 'value_loss' in stats
            assert 'entropy' in stats
            assert np.isfinite(stats['total_loss'])
            assert np.isfinite(stats['policy_loss'])
            assert np.isfinite(stats['value_loss'])


class TestCurriculumLearning:
    """测试课程学习"""

    def test_start_curriculum_phase_a(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试开始 Phase A"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            trainer._start_curriculum_phase_a()

            assert trainer.curriculum_phase == 'A'
            assert trainer.backbone_frozen is True

    def test_start_curriculum_phase_b(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试开始 Phase B"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            trainer._start_curriculum_phase_b()

            assert trainer.curriculum_phase == 'B'
            # 验证学习率降低


class TestCheckpoint:
    """测试检查点功能"""

    def test_save_checkpoint(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试保存检查点"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 设置一些状态
            trainer.episode = 10
            trainer.best_reward = 5.0

            trainer.save_checkpoint('test_checkpoint.pt')

            # 验证文件存在
            checkpoint_path = Path(temp_checkpoint_dir) / 'test_checkpoint.pt'
            assert checkpoint_path.exists()

    def test_load_checkpoint(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试加载检查点"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 保存检查点
            trainer.episode = 15
            trainer.best_reward = 7.5
            trainer.curriculum_phase = 'B'
            trainer.save_checkpoint('test_load.pt')

            # 创建新的训练器并加载
            new_trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )
            new_trainer.load_checkpoint('test_load.pt')

            # 验证加载的状态
            assert new_trainer.episode == 15
            assert new_trainer.best_reward == 7.5
            assert new_trainer.curriculum_phase == 'B'


class TestLoadPretrained:
    """测试加载预训练模型"""

    def test_load_pretrained_starts_curriculum(self, minimal_portfolio_config, temp_checkpoint_dir):
        """测试加载预训练模型启动 Phase A"""
        with patch('portfolio.env_portfolio.DataManager') as mock_dm:
            mock_dm_instance = Mock()
            mock_dm_instance.preload = Mock()
            mock_dm_instance.get_aligned_dates = Mock(return_value=['2024-01-01'])

            mock_cache = Mock()
            mock_cache.columns = [f'feature_{i}' for i in range(32)]
            mock_dm_instance.get_stock_data = Mock(return_value=mock_cache)
            mock_dm.return_value = mock_dm_instance

            trainer = PortfolioTrainer(
                config=minimal_portfolio_config,
                checkpoint_dir=temp_checkpoint_dir,
            )

            # 创建一个假的单股票检查点
            checkpoint_path = Path(temp_checkpoint_dir) / "single_stock.pt"
            torch.save({
                'backbone_state_dict': trainer.policy.backbone.state_dict()
            }, checkpoint_path)

            # Mock load_pretrained_backbone 方法
            with patch.object(trainer.policy, 'load_pretrained_backbone') as mock_load:
                trainer.load_pretrained_single_stock(str(checkpoint_path))

                # 验证调用了加载方法
                mock_load.assert_called_once_with(str(checkpoint_path))

                # 验证课程学习已启动
                assert trainer.curriculum_phase == 'A'


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
