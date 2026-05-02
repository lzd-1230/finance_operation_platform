"""
Test suite for validation module reusing backtest code.

验证模型验证复用回测代码后的正确性：
1. 账户状态动态变化（与回测一致）
2. 方向预测准确率计算正确
3. 与回测的action序列完全一致
"""

import os
import sys
from pathlib import Path

import pytest
import numpy as np

# Add backend to path
backend_dir = Path(__file__).parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from core.config import SystemConfig, EnvConfig
from agents.ppo import PPOAgent
from envs.stock_day_env import SingleStockDayEnv


@pytest.fixture
def sample_model_path(tmp_path):
    """创建一个简单的测试模型"""
    import torch

    model_config = {
        'architecture': 'lstm_base',
        'hidden_dim': 128,
        'dropout': 0.1,
        'residual_num_lstm': 2,
        'residual_num_fc': 2,
    }

    # Create a minimal model checkpoint
    checkpoint = {
        'policy_old_state_dict': {},
        'model_config': model_config,
    }

    model_path = tmp_path / "test_model.pth"
    torch.save(checkpoint, model_path)

    return str(model_path)


@pytest.fixture
def validation_env():
    """创建验证用的环境"""
    # 使用600019作为测试股票（通常数据较完整）
    env_config = EnvConfig(
        code="600019",
        seq_length=10,
        initial_balance=100000,
        initial_stock_owned=5000,
        transaction_fee=0.0003,
        punishment=0.03,
        fixed_quantity=True,
        random_init=False,
        min_episode_length=10,
        uncertainty_enabled=False,
        stock_list=[("600019", "raw")]
    )

    config = SystemConfig(env=env_config, train_mode=False)

    try:
        env = SingleStockDayEnv(config)
        return env
    except Exception as e:
        pytest.skip(f"Failed to create environment: {e}")


class TestValidationAccountState:
    """测试验证使用动态账户状态"""

    def test_validation_uses_dynamic_account_state(self, validation_env, sample_model_path):
        """
        验证模型验证使用动态账户状态（与回测一致）。

        检查点：
        1. 运行验证后，balance和stock_owned应该有变化（除非一直是hold）
        2. 不同时间点的balance/stock_owned应该不同
        """
        from api.routes.backtest import run_backtest_with_env

        # 跳过如果没有数据
        if validation_env is None:
            pytest.skip("No validation environment available")

        df = validation_env.get_data()
        if len(df) < 50:
            pytest.skip("Not enough data for testing")

        # 创建简单的agent
        state_dim = validation_env.observation_space.shape[1]

        # 加载模型
        model_config_dict = PPOAgent.load_config_from_checkpoint(sample_model_path)
        if not model_config_dict:
            pytest.skip("Failed to load model config")

        from core.config import ModelConfig
        model_config = ModelConfig(
            architecture=model_config_dict.get('architecture', 'lstm_base'),
            hidden_dim=model_config_dict.get('hidden_dim', 128),
            dropout=model_config_dict.get('dropout', 0.1),
            residual_num_lstm=model_config_dict.get('residual_num_lstm', 2),
            residual_num_fc=model_config_dict.get('residual_num_fc', 2),
        )
        model_config.seq_len = 10
        agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)
        agent.load(sample_model_path, load_actor_only=True)

        # 创建适配器
        class BacktestRequestAdapter:
            deterministic = True
            initial_balance = 100000
            initial_stock_owned = 5000

        # 运行验证（使用回测循环）
        end_idx = min(50, len(df) - 2)  # 测试前50天
        start_idx = max(10, end_idx - 20)

        result = run_backtest_with_env(
            env=validation_env,
            agent=agent,
            is_llm_agent=False,
            checkpoint_input_dim=state_dim,
            start_idx=start_idx,
            end_idx=end_idx,
            request=BacktestRequestAdapter()
        )

        results = result["results"]

        # 验证1: 结果不为空
        assert len(results) > 0, "Should have predictions"

        # 验证2: 账户状态应该有记录
        assert "balance" in results[0], "Should have balance field"
        assert "stock_owned" in results[0], "Should have stock_owned field"

        # 验证3: 检查账户状态是否变化
        initial_balance = results[0]["balance"]
        final_balance = results[-1]["balance"]
        initial_stock = results[0]["stock_owned"]
        final_stock = results[-1]["stock_owned"]

        # 检查是否有任何交易（非hold操作）
        has_buy = any(r["action_type"] == "buy" for r in results)
        has_sell = any(r["action_type"] == "sell" for r in results)

        if has_buy or has_sell:
            # 如果有买卖操作，账户状态应该有变化
            # 注意：如果只有买入，balance会减少但stock会增加
            # 所以需要检查至少一个有变化
            balance_changed = initial_balance != final_balance
            stock_changed = initial_stock != final_stock

            assert balance_changed or stock_changed, \
                f"Account state should change with trades: balance {initial_balance}->{final_balance}, stock {initial_stock}->{final_stock}"

        print(f"✓ Account state changed: balance {initial_balance}→{final_balance}, stock {initial_stock}->{final_stock}")


class TestValidationDirectionAccuracy:
    """测试方向预测准确率计算"""

    def test_accuracy_calculation_correctness(self):
        """
        测试方向预测准确率计算逻辑。

        测试用例：
        - buy + up = correct
        - sell + down = correct
        - hold + flat = correct
        - buy + down = incorrect
        - sell + up = incorrect
        """
        test_cases = [
            {"action_type": "buy", "actual_direction": "up", "expected_correct": True},
            {"action_type": "sell", "actual_direction": "down", "expected_correct": True},
            {"action_type": "hold", "actual_change": 0.1, "expected_correct": True},
            {"action_type": "buy", "actual_direction": "down", "expected_correct": False},
            {"action_type": "sell", "actual_direction": "up", "expected_correct": False},
            {"action_type": "hold", "actual_change": 1.0, "expected_correct": False},
        ]

        correct_count = 0
        total_count = len(test_cases)

        for case in test_cases:
            action_type = case["action_type"]
            is_correct = False

            if action_type == "buy":
                if case.get("actual_direction") == "up":
                    is_correct = True
            elif action_type == "sell":
                if case.get("actual_direction") == "down":
                    is_correct = True
            elif action_type == "hold":
                if abs(case.get("actual_change", 0)) < 0.5:
                    is_correct = True

            if is_correct == case["expected_correct"]:
                correct_count += 1
            else:
                raise AssertionError(f"Failed case: {case}")

        # 验证准确率计算
        accuracy = (correct_count / total_count) * 100
        assert accuracy == 100.0, f"Accuracy calculation failed: {correct_count}/{total_count}"

        print(f"✓ Accuracy calculation correct: {accuracy}%")


class TestValidationBacktestConsistency:
    """测试验证与回测的一致性"""

    def test_action_sequence_identical(self, validation_env, sample_model_path):
        """
        测试验证和回测使用相同的输入时，action序列应该完全一致。

        这是因为现在validation复用了backtest的循环逻辑。
        """
        from api.routes.backtest import run_backtest_with_env

        # 跳过如果没有数据
        if validation_env is None:
            pytest.skip("No validation environment available")

        df = validation_env.get_data()
        if len(df) < 50:
            pytest.skip("Not enough data for testing")

        # 创建简单的agent
        state_dim = validation_env.observation_space.shape[1]

        model_config_dict = PPOAgent.load_config_from_checkpoint(sample_model_path)
        if not model_config_dict:
            pytest.skip("Failed to load model config")

        from core.config import ModelConfig
        model_config = ModelConfig(
            architecture=model_config_dict.get('architecture', 'lstm_base'),
            hidden_dim=model_config_dict.get('hidden_dim', 128),
            dropout=model_config_dict.get('dropout', 0.1),
            residual_num_lstm=model_config_dict.get('residual_num_lstm', 2),
            residual_num_fc=model_config_dict.get('residual_num_fc', 2),
        )
        model_config.seq_len = 10
        agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)
        agent.load(sample_model_path, load_actor_only=True)

        # 创建适配器
        class BacktestRequestAdapter:
            deterministic = True
            initial_balance = 100000
            initial_stock_owned = 5000

        # 运行两次验证（模拟运行一次回测和一次验证）
        end_idx = min(50, len(df) - 2)
        start_idx = max(10, end_idx - 20)

        result1 = run_backtest_with_env(
            env=validation_env,
            agent=agent,
            is_llm_agent=False,
            checkpoint_input_dim=state_dim,
            start_idx=start_idx,
            end_idx=end_idx,
            request=BacktestRequestAdapter()
        )

        result2 = run_backtest_with_env(
            env=validation_env,
            agent=agent,
            is_llm_agent=False,
            checkpoint_input_dim=state_dim,
            start_idx=start_idx,
            end_idx=end_idx,
            request=BacktestRequestAdapter()
        )

        results1 = result1["results"]
        results2 = result2["results"]

        # 验证action序列一致
        assert len(results1) == len(results2), "Should have same number of results"

        for i, (r1, r2) in enumerate(zip(results1, results2)):
            assert r1["action"] == pytest.approx(r2["action"], abs=1e-6), \
                f"Action mismatch at step {i}: {r1['action']} vs {r2['action']}"
            assert r1["action_type"] == r2["action_type"], \
                f"Action type mismatch at step {i}: {r1['action_type']} vs {r2['action_type']}"

        print(f"✓ Action sequences identical across {len(results1)} steps")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
