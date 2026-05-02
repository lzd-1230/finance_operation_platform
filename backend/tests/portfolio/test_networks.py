"""
PortfolioActorCritic 网络单元测试

测试组合交易网络的所有功能
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()  # 使用resolve()获取绝对路径
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import torch
import numpy as np
from portfolio.networks import PortfolioActorCritic


@pytest.fixture
def network_params():
    """网络参数"""
    return {
        'state_dim': 35,
        'hidden_dim': 128,
        'max_stocks': 5,
        'n_attention_heads': 2,
        'n_attention_layers': 1,
        'use_return_prediction': True,
    }


@pytest.fixture
def network(network_params):
    """创建测试网络"""
    return PortfolioActorCritic(**network_params)


class TestNetworkInitialization:
    """测试网络初始化"""

    def test_network_creation(self, network):
        """测试网络创建"""
        assert network is not None
        assert network.backbone is not None
        assert network.cross_attention is not None

    def test_network_parameters(self, network):
        """测试网络参数"""
        # 统计参数数量
        total_params = sum(p.numel() for p in network.parameters())
        trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)

        assert total_params > 0, "Should have parameters"
        assert trainable_params > 0, "Should have trainable parameters"
        print(f"\nTotal params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")


class TestNetworkForward:
    """测试网络前向传播"""

    def test_forward_output_shapes(self, network):
        """测试前向传播输出形状"""
        batch_size = 4
        num_stocks = 3
        seq_len = 10
        state_dim = 35

        # 创建输入
        states = torch.randn(batch_size, num_stocks, seq_len, state_dim)

        # 前向传播 (4 returns: weight_logits, value, return_preds, head_values)
        weight_logits, value, return_preds, head_values = network(states)

        # 验证形状
        assert weight_logits.shape == (batch_size, num_stocks + 1), \
            f"Weight logits shape: {weight_logits.shape}"
        assert value.shape == (batch_size, 1), \
            f"Value shape: {value.shape}"
        assert return_preds.shape == (batch_size, num_stocks, 3), \
            f"Return preds shape: {return_preds.shape}"
        assert head_values.shape == (batch_size, 5), \
            f"Head values shape: {head_values.shape}"  # MHV: 5 heads

    def test_forward_different_batch_sizes(self, network):
        """测试不同批次大小"""
        for batch_size in [1, 2, 4, 8]:
            states = torch.randn(batch_size, 3, 10, 35)
            weight_logits, value, return_preds, head_values = network(states)

            assert weight_logits.shape[0] == batch_size
            assert value.shape[0] == batch_size
            assert return_preds.shape[0] == batch_size
            assert head_values.shape[0] == batch_size

    def test_forward_output_ranges(self, network):
        """测试输出值范围"""
        states = torch.randn(2, 3, 10, 35)
        weight_logits, value, return_preds, head_values = network(states)

        # 所有输出应该是有限值
        assert torch.all(torch.isfinite(weight_logits)), "Weight logits should be finite"
        assert torch.all(torch.isfinite(value)), "Value should be finite"
        assert torch.all(torch.isfinite(return_preds)), "Return preds should be finite"
        assert torch.all(torch.isfinite(head_values)), "Head values should be finite"


class TestSoftmaxNormalization:
    """测试 Softmax 归一化"""

    def test_softmax_sum_to_one(self, network):
        """测试 softmax 后权重和为 1"""
        states = torch.randn(4, 3, 10, 35)
        weight_logits, _, _, _ = network(states)

        # Softmax 归一化
        weights = torch.softmax(weight_logits, dim=-1)
        weights_sum = weights.sum(dim=-1)

        # 验证和为 1
        assert torch.allclose(weights_sum, torch.ones(4), atol=1e-5), \
            f"Weights sum: {weights_sum}"

    def test_softmax_non_negative(self, network):
        """测试 softmax 后权重非负"""
        states = torch.randn(2, 3, 10, 35)
        weight_logits, _, _, _ = network(states)

        weights = torch.softmax(weight_logits, dim=-1)

        assert torch.all(weights >= 0), "All weights should be non-negative"
        assert torch.all(weights <= 1), "All weights should be <= 1"


class TestCurriculumLearning:
    """测试课程学习功能"""

    def test_freeze_backbone(self, network):
        """测试冻结 backbone"""
        network.freeze_backbone()

        # 验证 backbone 参数被冻结
        for param in network.backbone.parameters():
            assert not param.requires_grad, "Backbone params should be frozen"

        # 验证其他参数仍可训练
        for name, param in network.named_parameters():
            if 'backbone' not in name:
                assert param.requires_grad, f"{name} should be trainable"

    def test_unfreeze_backbone(self, network):
        """测试解冻 backbone"""
        # 先冻结
        network.freeze_backbone()

        # 再解冻
        network.unfreeze_backbone()

        # 验证所有参数可训练
        for param in network.parameters():
            assert param.requires_grad, "All params should be trainable"

    def test_freeze_unfreeze_cycle(self, network):
        """测试冻结-解冻循环"""
        original_state = [p.requires_grad for p in network.parameters()]

        # 冻结
        network.freeze_backbone()

        # 解冻
        network.unfreeze_backbone()

        # 应该恢复到原始状态
        current_state = [p.requires_grad for p in network.parameters()]
        assert current_state == original_state


class TestGradientFlow:
    """测试梯度流"""

    def test_backward_pass(self, network):
        """测试反向传播"""
        states = torch.randn(2, 3, 10, 35, requires_grad=True)
        weight_logits, value, return_preds, head_values = network(states)

        # 计算损失
        loss = weight_logits.sum() + value.sum() + return_preds.sum() + head_values.sum()

        # 反向传播
        loss.backward()

        # 验证梯度存在
        has_grad = False
        for param in network.parameters():
            if param.grad is not None:
                has_grad = True
                assert torch.all(torch.isfinite(param.grad)), "Gradients should be finite"

        assert has_grad, "Should have gradients"

    def test_gradient_with_frozen_backbone(self, network):
        """测试冻结 backbone 时的梯度"""
        network.freeze_backbone()

        states = torch.randn(2, 3, 10, 35, requires_grad=True)
        weight_logits, value, _, _ = network(states)

        loss = weight_logits.sum() + value.sum()
        loss.backward()

        # backbone 参数不应该有梯度
        for param in network.backbone.parameters():
            assert param.grad is None or torch.all(param.grad == 0), \
                "Frozen backbone should have no gradients"


class TestReturnPrediction:
    """测试收益预测功能"""

    def test_return_prediction_enabled(self):
        """测试启用收益预测"""
        network = PortfolioActorCritic(
            state_dim=35,
            hidden_dim=128,
            max_stocks=3,
            use_return_prediction=True
        )

        states = torch.randn(2, 3, 10, 35)
        _, _, return_preds, _ = network(states)

        assert return_preds is not None
        assert return_preds.shape == (2, 3, 3)  # (batch, stocks, horizons)

    def test_return_prediction_disabled(self):
        """测试禁用收益预测"""
        network = PortfolioActorCritic(
            state_dim=35,
            hidden_dim=128,
            max_stocks=3,
            use_return_prediction=False
        )

        states = torch.randn(2, 3, 10, 35)
        _, _, return_preds, _ = network(states)

        # 应该返回 None 或 全零
        assert return_preds is None or torch.all(return_preds == 0)


class TestNetworkConsistency:
    """测试网络一致性"""

    def test_deterministic_output(self, network):
        """测试确定性输出"""
        network.eval()  # 设置为评估模式

        states = torch.randn(2, 3, 10, 35)

        # 两次前向传播
        with torch.no_grad():
            out1 = network(states)
            out2 = network(states)

        # 输出应该相同
        assert torch.allclose(out1[0], out2[0]), "Weight logits should be deterministic"
        assert torch.allclose(out1[1], out2[1]), "Value should be deterministic"
        assert torch.allclose(out1[2], out2[2]), "Return preds should be deterministic"

    def test_training_mode_difference(self, network):
        """测试训练/评估模式差异"""
        states = torch.randn(2, 3, 10, 35)

        # 训练模式
        network.train()
        train_out = network(states)

        # 评估模式
        network.eval()
        with torch.no_grad():
            eval_out = network(states)

        # 由于 dropout,输出可能不同
        # 但形状应该相同
        assert train_out[0].shape == eval_out[0].shape
        assert train_out[1].shape == eval_out[1].shape
        assert train_out[2].shape == eval_out[2].shape


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
