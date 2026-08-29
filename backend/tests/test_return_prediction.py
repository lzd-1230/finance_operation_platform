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

    def test_event_triclass_outputs_down_neutral_up_logits(self):
        """事件三分类模式输出 down/neutral/up 三个互斥类别 logits"""
        from models.aux_heads import ReturnPredictionHead
        head = ReturnPredictionHead(
            hidden_dim=self.hidden_dim,
            horizons=(20, -20),
            dropout=0.0,
            target_mode="event_triclass",
        )
        features = torch.randn(8, self.hidden_dim)
        output = head(features)
        self.assertEqual(output.shape, (8, 3))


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

    def test_event_triclass_loss_uses_one_hot_event_classes(self):
        """事件三分类损失按 down/neutral/up one-hot 标签计算互斥 CE"""
        from models.losses import ReturnPredictionTriClassLoss
        loss_fn = ReturnPredictionTriClassLoss()
        logits = torch.tensor([
            [4.0, 0.0, -4.0],
            [0.0, 4.0, -4.0],
            [-4.0, 0.0, 4.0],
        ], dtype=torch.float32)
        targets = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)
        masks = torch.ones_like(targets)
        loss = loss_fn(logits, targets, masks)
        self.assertLess(loss.item(), 0.05)

    def test_event_triclass_loss_can_upweight_rare_extreme_classes(self):
        """三分类损失应能放大 down/up 少数类，避免 neutral 多数类吞掉监督信号"""
        from models.losses import ReturnPredictionTriClassLoss

        logits = torch.tensor([
            [0.0, 4.0, 0.0],  # wrong: down sample predicted as neutral
            [0.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ], dtype=torch.float32)
        targets = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        masks = torch.ones_like(targets)

        plain_loss = ReturnPredictionTriClassLoss(
            class_weights=(1.0, 1.0, 1.0),
            class_weight_mode="fixed",
        )(logits, targets, masks)
        balanced_loss = ReturnPredictionTriClassLoss(
            class_weight_mode="balanced",
            max_class_weight=8.0,
        )(logits, targets, masks)

        self.assertGreater(balanced_loss.item(), plain_loss.item())

    def test_event_triclass_loss_supports_focal_mode(self):
        """focal 三分类应更关注难样本，降低已正确 neutral 样本主导程度"""
        from models.losses import ReturnPredictionTriClassLoss

        logits = torch.tensor([
            [0.0, 4.0, 0.0],  # wrong hard down sample
            [0.0, 4.0, 0.0],  # easy neutral sample
        ], dtype=torch.float32)
        targets = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        masks = torch.ones_like(targets)

        ce_loss = ReturnPredictionTriClassLoss(
            class_weights=(1.0, 1.0, 1.0),
            class_weight_mode="fixed",
            focal_gamma=0.0,
        )(logits, targets, masks)
        focal_loss = ReturnPredictionTriClassLoss(
            class_weights=(1.0, 1.0, 1.0),
            class_weight_mode="fixed",
            focal_gamma=2.0,
        )(logits, targets, masks)

        self.assertLess(focal_loss.item(), ce_loss.item())
        self.assertGreater(focal_loss.item(), 0.0)

    def test_event_triclass_loss_penalizes_neutral_false_alert_probability(self):
        """true neutral 上的 down/up 概率应有额外惩罚，符合大多数时间沉默的语义"""
        from models.losses import ReturnPredictionTriClassLoss

        targets = torch.tensor([
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        masks = torch.ones_like(targets)
        event_biased_logits = torch.tensor([
            [2.0, 2.0, -8.0],
            [-8.0, 2.0, 2.0],
        ], dtype=torch.float32)
        neutral_biased_logits = torch.tensor([
            [-8.0, 2.0, 2.0],
            [2.0, 2.0, -8.0],
        ], dtype=torch.float32)

        base_loss_fn = ReturnPredictionTriClassLoss(
            class_weights=(1.0, 1.0, 1.0),
            class_weight_mode="fixed",
            neutral_false_positive_weight=0.0,
        )
        alert_penalty_loss_fn = ReturnPredictionTriClassLoss(
            class_weights=(1.0, 1.0, 1.0),
            class_weight_mode="fixed",
            neutral_false_positive_weight=1.0,
        )

        base_event_loss = base_loss_fn(event_biased_logits, targets, masks)
        base_neutral_loss = base_loss_fn(neutral_biased_logits, targets, masks)
        penalized_event_loss = alert_penalty_loss_fn(event_biased_logits, targets, masks)

        self.assertTrue(torch.allclose(base_event_loss, base_neutral_loss))
        self.assertGreater(penalized_event_loss.item(), base_event_loss.item())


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
        self.assertAlmostEqual(config.pivot_event_tolerance, 0.03)
        self.assertEqual(config.pivot_event_radius, 3)
        self.assertIsNone(config.pivot_event_merge_gap)
        self.assertIsNone(config.pivot_event_lookback)
        self.assertTrue(config.stage2_imitation_enabled)
        self.assertEqual(config.stage2_imitation_weight_initial, 0.08)
        self.assertEqual(config.stage2_imitation_weight_final, 0.01)
        self.assertEqual(config.stage2_imitation_decay_steps, 80000)
        self.assertEqual(config.stage2_aux_update_mode, "auto")
        self.assertAlmostEqual(config.stage2_aux_max_policy_ratio, 0.10)
        self.assertEqual(config.triclass_class_weight_mode, "balanced")
        self.assertEqual(config.triclass_class_weights, (3.0, 1.0, 3.0))
        self.assertEqual(config.triclass_max_class_weight, 8.0)
        self.assertGreater(config.triclass_neutral_false_positive_weight, 0.0)

    def test_ppo_event_triclass_uses_configured_balanced_focal_loss(self):
        """event_triclass 不应无条件退回普通 CE，应尊重 focal/类权重配置"""
        from agents.ppo import PPOAgent
        from core.config import ModelConfig, ReturnPredictionConfig, TrainingConfig
        from models.losses import ReturnPredictionTriClassLoss

        config = ReturnPredictionConfig(
            enabled=True,
            target_mode="event_triclass",
            aux_loss_type="focal",
            focal_gamma=1.5,
            triclass_class_weight_mode="balanced",
            triclass_max_class_weight=6.0,
        )
        agent = PPOAgent(
            state_dim=4,
            action_dim=1,
            training_config=TrainingConfig(),
            model_config=ModelConfig(hidden_dim=16, residual_num_lstm=1, residual_num_fc=1),
            device=torch.device("cpu"),
            continuous=True,
            return_prediction_config=config,
        )

        self.assertIsInstance(agent.return_pred_loss_fn, ReturnPredictionTriClassLoss)
        self.assertEqual(agent.return_pred_aux_loss_type, "focal")
        self.assertEqual(agent.return_pred_loss_fn.class_weight_mode, "balanced")
        self.assertAlmostEqual(agent.return_pred_loss_fn.focal_gamma, 1.5)
        self.assertAlmostEqual(agent.return_pred_loss_fn.max_class_weight, 6.0)

    def test_stage2_event_triclass_defaults_to_frozen_aux_updates(self):
        """Stage2 默认冻结三分类方向头，避免在线 rollout 不均衡 batch 拉塌事件分类"""
        from agents.ppo import PPOAgent
        from core.config import ModelConfig, ReturnPredictionConfig, TrainingConfig

        config = ReturnPredictionConfig(
            enabled=True,
            target_mode="event_triclass",
            training_stage="two_stage",
            stage1_steps=10,
        )
        agent = PPOAgent(
            state_dim=4,
            action_dim=1,
            training_config=TrainingConfig(),
            model_config=ModelConfig(hidden_dim=16, residual_num_lstm=1, residual_num_fc=1),
            device=torch.device("cpu"),
            continuous=True,
            return_prediction_config=config,
        )
        agent.total_steps = 11

        self.assertFalse(agent._is_stage1_active())
        self.assertEqual(agent.return_pred_stage2_aux_update_mode, "frozen")
        self.assertEqual(agent._get_return_pred_aux_weight(False), 0.0)

    def test_stage2_pivot_event_triclass_auto_uses_head_only_online_calibration(self):
        """pivot_event_triclass 进入 Stage2 后需要用真实 rollout 轻量校准方向头"""
        from agents.ppo import PPOAgent
        from core.config import ModelConfig, ReturnPredictionConfig, TrainingConfig

        config = ReturnPredictionConfig(
            enabled=True,
            target_mode="pivot_event_triclass",
            training_stage="two_stage",
            stage1_steps=10,
            loss_weight_initial=0.02,
            loss_weight_final=0.02,
            aux_weight_min=0.0,
            stage2_aux_update_mode="auto",
            stage2_aux_backbone_grad=False,
        )
        agent = PPOAgent(
            state_dim=4,
            action_dim=1,
            training_config=TrainingConfig(),
            model_config=ModelConfig(hidden_dim=16, residual_num_lstm=1, residual_num_fc=1),
            device=torch.device("cpu"),
            continuous=True,
            return_prediction_config=config,
        )
        agent.total_steps = 11

        self.assertFalse(agent._is_stage1_active())
        self.assertEqual(agent.return_pred_stage2_aux_update_mode, "online")
        self.assertGreater(agent._get_return_pred_aux_weight(False), 0.0)
        self.assertTrue(agent._return_pred_detach_backbone(False))

    def test_stage2_online_aux_weight_is_capped_by_policy_ratio(self):
        """显式在线微调时，方向头辅助损失不能相对 PPO policy loss 失控"""
        from agents.ppo import PPOAgent
        from core.config import ModelConfig, ReturnPredictionConfig, TrainingConfig

        config = ReturnPredictionConfig(
            enabled=True,
            target_mode="event_triclass",
            training_stage="two_stage",
            stage1_steps=10,
            loss_weight_initial=0.05,
            loss_weight_final=0.05,
            aux_weight_min=0.0,
            stage2_aux_update_mode="online",
            stage2_aux_max_policy_ratio=0.10,
        )
        agent = PPOAgent(
            state_dim=4,
            action_dim=1,
            training_config=TrainingConfig(),
            model_config=ModelConfig(hidden_dim=16, residual_num_lstm=1, residual_num_fc=1),
            device=torch.device("cpu"),
            continuous=True,
            return_prediction_config=config,
        )
        agent.total_steps = 11

        effective = agent._cap_stage2_aux_weight_by_policy_ratio(
            scheduled_weight=0.05,
            raw_aux_loss=2.0,
            policy_loss_value=0.001,
            stage1_active=False,
        )

        self.assertLess(effective, 0.05)
        self.assertAlmostEqual(effective * 2.0 / 0.001, 0.10, places=5)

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


class TestEventTriClassMetrics(unittest.TestCase):
    """测试事件三分类方向头指标"""

    def test_event_triclass_metrics_report_class_rates_and_accuracy(self):
        from agents.ppo import PPOAgent

        agent = object.__new__(PPOAgent)
        agent.return_pred_target_mode = "event_triclass"
        agent.return_pred_horizons = (20, -20)

        logits = torch.tensor([
            [4.0, 0.0, -4.0],
            [0.0, 4.0, -4.0],
            [-4.0, 0.0, 4.0],
            [4.0, 0.0, -4.0],
        ], dtype=torch.float32)
        targets = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)
        masks = torch.ones_like(targets)

        metrics = agent._compute_return_prediction_stats(logits, targets, masks)

        self.assertEqual(metrics["return_pred_event_triclass_valid_count"], 4.0)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_acc"], 0.75)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_down_rate"], 0.25)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_neutral_rate"], 0.25)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_up_rate"], 0.5)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_alert_rate"], 0.75)
        self.assertAlmostEqual(metrics["return_pred_event_triclass_neutral_false_positive_rate"], 0.0)
        self.assertIn("return_pred_event_triclass_up_f1", metrics)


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

    def test_event_triclass_backtest_output_uses_softmax_probabilities(self):
        """三分类模式输出 down/neutral/up softmax 概率"""
        from api.routes.backtest import _format_return_prediction_outputs
        from core.config import ReturnPredictionConfig

        config = ReturnPredictionConfig(enabled=True, target_mode="event_triclass")
        logits = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float32)

        output = _format_return_prediction_outputs(logits, config)

        self.assertEqual(len(output), 3)
        self.assertGreater(output[1], output[0])
        self.assertAlmostEqual(sum(output), 1.0, places=5)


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
