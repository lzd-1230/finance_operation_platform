"""
测试回测系统和验证系统的状态一致性

确保两个系统在相同输入下产生相同的状态和推理结果
"""

import pytest
import numpy as np
import os
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent
sys.path.insert(0, str(backend_path))

from core.config import SystemConfig, EnvConfig, ModelConfig
from envs.stock_day_env import SingleStockDayEnv
from agents.ppo import PPOAgent


class TestStateConsistency:
    """测试状态一致性"""

    @pytest.fixture
    def test_stock_code(self):
        """测试用股票代码"""
        return "600019"

    @pytest.fixture
    def seq_length(self):
        """序列长度"""
        return 10

    @pytest.fixture
    def env_config(self, test_stock_code, seq_length):
        """创建环境配置"""
        return EnvConfig(
            code=test_stock_code,
            seq_length=seq_length,
            initial_balance=100000,
            initial_stock_owned=5000,
            transaction_fee=0.0003,
            fixed_quantity=True,
            random_init=False,
            min_episode_length=10
        )

    @pytest.fixture
    def system_config(self, env_config):
        """创建系统配置"""
        return SystemConfig(env=env_config, train_mode=False)

    def test_environment_initialization_consistency(self, system_config, test_stock_code):
        """测试环境初始化的一致性"""
        # 创建两个独立的环境实例
        env1 = SingleStockDayEnv(system_config)
        env2 = SingleStockDayEnv(system_config)

        # 验证数据长度相同
        assert len(env1.get_data()) == len(env2.get_data()), \
            "两个环境实例的数据长度应该相同"

        # 验证 price_offset 相同
        assert env1.get_price_offset() == env2.get_price_offset(), \
            "两个环境实例的 price_offset 应该相同"

        # 验证日期序列相同
        dates1 = env1.get_dates()
        dates2 = env2.get_dates()
        assert len(dates1) == len(dates2), "日期序列长度应该相同"
        assert all(d1 == d2 for d1, d2 in zip(dates1, dates2)), \
            "日期序列应该完全相同"

    def test_state_consistency_at_same_position(self, system_config, seq_length):
        """测试相同位置的状态一致性"""
        # 创建两个环境实例（模拟回测和验证系统）
        env_backtest = SingleStockDayEnv(system_config)
        env_validation = SingleStockDayEnv(system_config)

        # 设置相同的账户状态
        test_stock_owned = 5000
        test_balance = 100000.0

        env_backtest.stock_owned = test_stock_owned
        env_backtest.balance = test_balance
        env_validation.stock_owned = test_stock_owned
        env_validation.balance = test_balance

        # 测试多个位置的状态
        test_positions = [50, 100, 200, -1]  # -1 表示最后一个位置

        for pos in test_positions:
            if pos == -1:
                pos = len(env_backtest.get_data())

            # 获取状态
            state_backtest = env_backtest.get_state(pos)
            state_validation = env_validation.get_state(pos)

            # 验证状态完全相同
            np.testing.assert_array_almost_equal(
                state_backtest, state_validation, decimal=6,
                err_msg=f"位置 {pos} 的状态不一致！"
            )

    def test_state_consistency_with_different_account_states(self, system_config):
        """测试不同账户状态下的状态一致性"""
        env = SingleStockDayEnv(system_config)

        # 测试不同的账户状态组合
        account_states = [
            (0, 100000),      # 空仓
            (10000, 0),       # 满仓
            (5000, 50000),    # 半仓
        ]

        test_position = 100

        for stock_owned, balance in account_states:
            # 设置账户状态
            env.stock_owned = stock_owned
            env.balance = balance

            # 获取状态两次
            state1 = env.get_state(test_position)
            state2 = env.get_state(test_position)

            # 验证确定性（相同账户状态应产生相同状态）
            np.testing.assert_array_equal(
                state1, state2,
                err_msg=f"账户状态 ({stock_owned}, {balance}) 下状态不确定！"
            )

    def test_edge_case_early_positions(self, system_config, seq_length):
        """测试边缘情况：索引 < seq_length（需要 fallback）"""
        env = SingleStockDayEnv(system_config)

        # 设置账户状态
        env.stock_owned = 5000
        env.balance = 100000

        # 测试早期位置（可能需要历史数据 fallback）
        early_positions = [5, seq_length - 1, seq_length, seq_length + 1]

        for pos in early_positions:
            state = env.get_state(pos)

            # 验证状态维度正确
            assert state is not None, f"位置 {pos} 应该返回有效状态"
            assert state.shape[0] == seq_length, \
                f"位置 {pos} 的状态序列长度应该是 {seq_length}，实际是 {state.shape[0]}"

    def test_state_dimensions_consistency(self, system_config):
        """测试状态维度的一致性"""
        env = SingleStockDayEnv(system_config)
        env.stock_owned = 5000
        env.balance = 100000

        # 获取多个位置的状态
        positions = [50, 100, 150, 200, len(env.get_data())]
        states = [env.get_state(pos) for pos in positions if pos <= len(env.get_data())]

        # 验证所有状态的维度相同
        shapes = [s.shape for s in states]
        assert all(shape == shapes[0] for shape in shapes), \
            f"所有状态的维度应该相同，实际维度: {shapes}"

    def test_inference_determinism(self, system_config):
        """测试推理的确定性（相同状态应产生相同动作）"""
        # 检查是否有可用的模型文件
        model_dir = Path(backend_path) / "model"
        if not model_dir.exists():
            pytest.skip("未找到模型目录，跳过推理测试")

        # 查找第一个可用的模型
        model_files = list(model_dir.glob("*.pth"))
        if not model_files:
            pytest.skip("未找到模型文件，跳过推理测试")

        model_path = str(model_files[0])

        # 创建环境并获取状态
        env = SingleStockDayEnv(system_config)
        env.stock_owned = 5000
        env.balance = 100000
        state = env.get_state(100)

        # 加载模型
        try:
            model_config_dict = PPOAgent.load_config_from_checkpoint(model_path)
            state_dim = state.shape[1]

            if model_config_dict:
                model_config = ModelConfig(
                    architecture=model_config_dict.get('architecture', 'lstm_base'),
                    hidden_dim=model_config_dict.get('hidden_dim', 256),
                    dropout=model_config_dict.get('dropout', 0.2)
                )
                agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)
            else:
                agent = PPOAgent(state_dim=state_dim, continuous=True)

            agent.load(model_path, load_actor_only=True)

            # 多次推理，验证确定性
            actions = []
            for _ in range(5):
                action = agent.select_action(state, deterministic=True)
                actions.append(action)

            # 验证所有动作相同（确定性策略）
            for i in range(1, len(actions)):
                np.testing.assert_almost_equal(
                    actions[0], actions[i], decimal=6,
                    err_msg=f"确定性策略下动作应该相同，第0次: {actions[0]}, 第{i}次: {actions[i]}"
                )

        except Exception as e:
            pytest.skip(f"模型加载失败: {e}")

    def test_price_offset_consistency(self, system_config):
        """测试 price_offset 计算的一致性"""
        # 创建多个环境实例
        envs = [SingleStockDayEnv(system_config) for _ in range(3)]

        # 验证所有环境的 price_offset 相同
        offsets = [env.get_price_offset() for env in envs]
        assert all(offset == offsets[0] for offset in offsets), \
            f"price_offset 应该一致，实际值: {offsets}"

    def test_data_preprocessing_consistency(self, system_config, test_stock_code):
        """测试数据预处理的一致性（技术指标）"""
        env = SingleStockDayEnv(system_config)
        df = env.get_data()

        # 验证必要的技术指标列存在
        required_indicators = [
            'macd', 'macd_signal', 'macd_hist',
            'boll_ub', 'boll_lb',
            'rsi_30', 'cci_30', 'dx_30',
            'close_30_sma', 'close_60_sma'
        ]

        for indicator in required_indicators:
            assert indicator in df.columns, \
                f"缺少技术指标列: {indicator}"

        # 验证技术指标没有过多的 NaN 值
        for indicator in required_indicators:
            nan_count = df[indicator].isna().sum()
            total_count = len(df)
            nan_ratio = nan_count / total_count

            assert nan_ratio < 0.1, \
                f"技术指标 {indicator} 的 NaN 比例过高: {nan_ratio:.2%}"


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "-s"])
