"""
单元测试：收益率分类预测辅助任务

验证内容:
1. ReturnPredictionHead 输出维度正确
2. ReturnPredictionLoss 损失计算正确
3. 动态权重调度函数正确
"""

import sys
import os
import torch
import numpy as np
import unittest

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestReturnPredictionHead(unittest.TestCase):
    """测试 ReturnPredictionHead 模块"""

    def setUp(self):
        from models.aux_heads import ReturnPredictionHead
        self.hidden_dim = 256
        self.horizons = (1, 5, 10)
        self.head = ReturnPredictionHead(
            hidden_dim=self.hidden_dim,
            horizons=self.horizons,
            dropout=0.1,
            target_mode="threshold_binary",
        )

    def test_single_stock_output_shape(self):
        """测试单股票输入的输出维度"""
        batch_size = 4
        features = torch.randn(batch_size, self.hidden_dim)
        output = self.head(features)
        self.assertEqual(output.shape, (batch_size, len(self.horizons)))

    def test_multi_stock_output_shape(self):
        """测试多股票输入的输出维度"""
        batch_size = 4
        num_stocks = 5
        features = torch.randn(batch_size, num_stocks, self.hidden_dim)
        output = self.head(features)
        self.assertEqual(output.shape, (batch_size, num_stocks, len(self.horizons)))

    def test_horizon_scaling(self):
        """分类头不再使用horizon缩放"""
        self.assertFalse(hasattr(self.head, 'horizon_scales'))

    def test_direction_value_mode_outputs_single_bounded_scalar(self):
        """方向值模式只输出一个 tanh 标量，语义为 -1=偏跌，+1=偏涨"""
        from models.aux_heads import ReturnPredictionHead
        head = ReturnPredictionHead(
            hidden_dim=self.hidden_dim,
            horizons=(20, -20),
            dropout=0.0,
            target_mode="direction_value",
        )
        features = torch.randn(8, self.hidden_dim)
        output = head(features)
        self.assertEqual(output.shape, (8, 1))
        self.assertTrue(torch.all(output <= 1.0))
        self.assertTrue(torch.all(output >= -1.0))

    def test_large_trend_binary_outputs_single_raw_logit(self):
        """大趋势方向头输出一个未 tanh 裁剪的原始 logit"""
        from models.aux_heads import ReturnPredictionHead
        head = ReturnPredictionHead(
            hidden_dim=self.hidden_dim,
            horizons=(20, -20),
            dropout=0.0,
            target_mode="large_trend_binary",
        )
        features = torch.randn(8, self.hidden_dim)
        with torch.no_grad():
            for module in head.predictor.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.zero_()
                    module.bias.fill_(2.5)

        output = head(features)

        self.assertEqual(output.shape, (8, 1))
        self.assertTrue(torch.all(output > 1.0))


class TestReturnPredictionLoss(unittest.TestCase):
    """测试 ReturnPredictionLoss 模块"""

    def setUp(self):
        from models.losses import ReturnPredictionLoss
        self.horizons = (1, 5, 10)
        self.horizon_weights = (0.5, 0.3, 0.2)
        self.loss_fn = ReturnPredictionLoss(
            horizons=self.horizons,
            horizon_weights=self.horizon_weights
        )

    def test_loss_calculation(self):
        """测试损失计算"""
        batch_size = 4
        num_horizons = len(self.horizons)
        predictions = torch.randn(batch_size, num_horizons)  # logits
        targets = torch.randint(0, 2, (batch_size, num_horizons)).float()
        masks = torch.ones(batch_size, num_horizons)
        loss = self.loss_fn(predictions, targets, masks)
        self.assertTrue(loss.item() >= 0)
        self.assertEqual(loss.dim(), 0)

    def test_mask_handling(self):
        """测试mask处理"""
        batch_size = 4
        num_horizons = len(self.horizons)
        predictions = torch.zeros(batch_size, num_horizons)
        targets = torch.ones(batch_size, num_horizons)
        masks_zero = torch.zeros(batch_size, num_horizons)
        loss_zero = self.loss_fn(predictions, targets, masks_zero)
        self.assertLess(loss_zero.item(), 0.01)

    def test_weight_schedule(self):
        """测试动态权重调度"""
        from models.losses import ReturnPredictionLoss
        total_steps = 1000
        weight_0 = ReturnPredictionLoss.get_weight_schedule(0, total_steps)
        weight_500 = ReturnPredictionLoss.get_weight_schedule(500, total_steps)
        weight_1000 = ReturnPredictionLoss.get_weight_schedule(1000, total_steps)
        self.assertGreater(weight_0, weight_500)
        self.assertGreater(weight_500, weight_1000)

    def test_direction_value_smooth_l1_loss_respects_mask(self):
        """方向值损失只在有效样本上做 SmoothL1 回归"""
        from models.losses import ReturnPredictionValueLoss
        loss_fn = ReturnPredictionValueLoss()
        predictions = torch.tensor([[0.8], [-0.5], [0.1]], dtype=torch.float32)
        targets = torch.tensor([[1.0], [-1.0], [-0.9]], dtype=torch.float32)
        masks = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float32)
        loss = loss_fn(predictions, targets, masks)
        expected = torch.nn.functional.smooth_l1_loss(
            predictions[:2], targets[:2], reduction="mean"
        )
        self.assertTrue(torch.allclose(loss, expected))


class TestReturnPredictionConfig(unittest.TestCase):
    """测试 ReturnPredictionConfig 配置"""

    def test_config_defaults(self):
        """测试配置默认值"""
        from core.config import ReturnPredictionConfig
        config = ReturnPredictionConfig()
        self.assertFalse(config.enabled)
        self.assertEqual(config.horizons, (20, -20))
        self.assertEqual(config.horizon_weights, (1.0, 1.0))
        self.assertEqual(config.threshold_return, 0.20)
        self.assertEqual(config.target_mode, "direction_value")
        self.assertAlmostEqual(config.direction_value_scale, np.log(1.2))
        self.assertTrue(config.stage2_imitation_enabled)
        self.assertEqual(config.stage2_imitation_weight_initial, 0.08)
        self.assertEqual(config.stage2_imitation_weight_final, 0.01)
        self.assertEqual(config.stage2_imitation_decay_steps, 80000)

    def test_config_in_system_config(self):
        """测试配置集成到 SystemConfig"""
        from core.config import SystemConfig
        config = SystemConfig()
        self.assertTrue(hasattr(config, 'return_prediction'))


class TestLargeTrendMetrics(unittest.TestCase):
    """测试大趋势二分类方向头指标"""

    def test_large_trend_binary_metrics_include_baseline_and_balanced_accuracy(self):
        from agents.ppo import PPOAgent

        agent = object.__new__(PPOAgent)
        agent.return_pred_target_mode = "large_trend_binary"
        agent.return_pred_horizons = (20,)

        logits = torch.tensor([[2.0], [-2.0], [2.0], [-2.0]], dtype=torch.float32)
        targets = torch.tensor([[1.0], [0.0], [0.0], [1.0]], dtype=torch.float32)
        masks = torch.ones_like(targets)

        metrics = agent._compute_return_prediction_stats(logits, targets, masks)

        self.assertEqual(metrics["return_pred_large_trend_valid_count"], 4.0)
        self.assertAlmostEqual(metrics["return_pred_large_trend_pos_rate"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_majority_baseline_acc"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_acc"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_balanced_acc"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_precision"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_recall"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_large_trend_f1"], 0.5)
        self.assertIn("return_pred_large_trend_prob_mean", metrics)
        self.assertIn("return_pred_large_trend_prob_std", metrics)


class TestBacktestReturnPredictionFormatting(unittest.TestCase):
    """测试回测输出的收益方向头语义"""

    def test_direction_value_backtest_output_remains_signed_scalar(self):
        """direction_value 模式应保留 -1 到 1 的方向强度，不应再 sigmoid"""
        from api.routes.backtest import _format_return_prediction_outputs
        from core.config import ReturnPredictionConfig

        config = ReturnPredictionConfig(enabled=True, target_mode="direction_value")
        logits = torch.tensor([[-0.40]], dtype=torch.float32)

        output = _format_return_prediction_outputs(logits, config)

        self.assertEqual(output, [-0.40])

    def test_binary_backtest_output_uses_sigmoid_probability(self):
        """二分类模式仍输出上涨概率"""
        from api.routes.backtest import _format_return_prediction_outputs
        from core.config import ReturnPredictionConfig

        config = ReturnPredictionConfig(enabled=True, target_mode="threshold_binary")
        logits = torch.tensor([[0.0]], dtype=torch.float32)

        output = _format_return_prediction_outputs(logits, config)

        self.assertEqual(output, [0.5])


class TestTrainingSessionMode(unittest.TestCase):
    """测试训练session的mode字段"""

    def test_session_mode_field(self):
        """测试TrainingSession包含mode字段"""
        from training.trainer import TrainingSession
        session = TrainingSession(id="test_session")
        self.assertEqual(session.mode, "single")

    def test_session_to_dict_includes_mode(self):
        """测试to_dict包含mode字段"""
        from training.trainer import TrainingSession
        session = TrainingSession(id="test_session", mode="portfolio")
        session_dict = session.to_dict()
        self.assertIn('mode', session_dict)
        self.assertEqual(session_dict['mode'], "portfolio")


class TestRolloutBufferReturnTargets(unittest.TestCase):
    """测试 RolloutBuffer 的收益率标签存储"""

    def test_store_return_targets(self):
        """测试存储收益率标签"""
        from agents.buffer import RolloutBuffer
        buffer = RolloutBuffer(store_return_targets=True)
        state = torch.randn(1, 10, 20)
        action = torch.tensor([0.5])
        logprob = torch.tensor([-0.5])
        reward = 1.0
        state_value = torch.tensor([10.0])
        is_terminal = False
        return_targets = np.array([0.0, 1.0, 0.0])
        return_masks = np.array([1.0, 1.0, 0.0])
        buffer.add(state, action, logprob, reward, state_value, is_terminal,
                   return_targets=return_targets, return_masks=return_masks)
        self.assertEqual(len(buffer.return_targets), 1)
        self.assertEqual(len(buffer.return_masks), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
