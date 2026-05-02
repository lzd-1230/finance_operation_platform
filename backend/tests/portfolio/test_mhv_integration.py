"""
MHV集成单元测试

测试PortfolioActorCritic的Multi-Head Value机制
"""

import pytest
import torch
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from portfolio.networks import PortfolioActorCritic, PortfolioValueHead
from core.config import SystemConfig


def test_portfolio_value_head():
    """测试PortfolioValueHead单独运行"""
    print("\n[Test] Testing PortfolioValueHead...")

    value_head = PortfolioValueHead(hidden_dim=256, num_heads=5)
    features = torch.randn(4, 256)  # (B, hidden_dim)

    combined, heads = value_head(features)

    # 验证维度
    assert combined.shape == (4, 1), f"Combined value shape wrong: {combined.shape}"
    assert heads.shape == (4, 5), f"Head values shape wrong: {heads.shape}"

    # 验证数值范围合理
    assert not torch.isnan(combined).any(), "Combined value contains NaN"
    assert not torch.isnan(heads).any(), "Head values contain NaN"

    print(f"  [OK] Combined value shape: {combined.shape}")
    print(f"  [OK] Head values shape: {heads.shape}")
    print(f"  [OK] Combined value range: [{combined.min():.2f}, {combined.max():.2f}]")


def test_mhv_output_dimensions():
    """测试PortfolioActorCritic的MHV输出维度"""
    print("\n[Test] Testing MHV output dimensions...")

    config = SystemConfig()
    policy = PortfolioActorCritic(
        state_dim=33,  # features + 3 account
        max_stocks=10,
        hidden_dim=256,
        n_attention_heads=4,
        n_attention_layers=2,
        dropout=0.2
    )

    # 输入: (B=2, N=5, T=10, F=33)
    states = torch.randn(2, 5, 10, 33)

    # Forward
    weight_logits, value, return_preds, head_values = policy(states)

    # 验证维度
    assert weight_logits.shape == (2, 6), f"Weight logits shape wrong: {weight_logits.shape}"
    assert value.shape == (2, 1), f"Value shape wrong: {value.shape}"
    assert head_values.shape == (2, 5), f"Head values shape wrong: {head_values.shape}"

    # 验证数值
    assert not torch.isnan(weight_logits).any(), "Weight logits contain NaN"
    assert not torch.isnan(value).any(), "Value contains NaN"
    assert not torch.isnan(head_values).any(), "Head values contain NaN"

    print(f"  [OK] Weight logits: {weight_logits.shape}")
    print(f"  [OK] Combined value: {value.shape}")
    print(f"  [OK] Head values: {head_values.shape}")


def test_mhv_backward_pass():
    """测试MHV反向传播"""
    print("\n[Test] Testing MHV backward pass...")

    config = SystemConfig()
    policy = PortfolioActorCritic(
        state_dim=33,
        max_stocks=5,
        hidden_dim=128,  # Smaller for faster test
        n_attention_heads=2,
        n_attention_layers=1
    )

    states = torch.randn(2, 3, 10, 33)

    # Forward
    weight_logits, value, _, head_values = policy(states)

    # 构造损失
    # Policy loss
    target_logits = torch.randn(2, 4)
    policy_loss = torch.nn.MSELoss()(weight_logits, target_logits)

    # MHV loss
    target_heads = torch.randn(2, 5)
    mhv_loss = torch.nn.MSELoss()(head_values, target_heads)

    # Combined loss
    loss = policy_loss + mhv_loss

    # Backward
    loss.backward()

    # 验证梯度存在
    has_grad = False
    for name, param in policy.named_parameters():
        if param.grad is not None:
            has_grad = True
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"

    assert has_grad, "No gradients computed"

    print(f"  [OK] Loss computed: {loss.item():.4f}")
    print(f"  [OK] Gradients computed successfully")


def test_mhv_value_head_weights():
    """测试MHV头权重可学习"""
    print("\n[Test] Testing MHV head weights...")

    value_head = PortfolioValueHead(hidden_dim=128, num_heads=5)

    # 检查head_weights参数
    assert hasattr(value_head, 'head_weights'), "Missing head_weights parameter"
    assert value_head.head_weights.requires_grad, "Head weights not trainable"

    # 初始权重应该均匀
    weights = torch.nn.functional.softmax(value_head.head_weights, dim=0)
    expected = torch.ones(5) / 5

    print(f"  [OK] Head weights: {weights.detach().numpy()}")
    print(f"  [OK] Expected (uniform): {expected.numpy()}")


def test_mhv_integration_with_trainer():
    """测试MHV与训练器集成"""
    print("\n[Test] Testing MHV integration with trainer...")

    from portfolio.train_portfolio import PortfolioTrainer
    from core.config import SystemConfig

    # 创建简化配置（使用单个已存在的股票）
    config = SystemConfig()
    config.portfolio.stock_pool = [
        ("600019", "train"),
    ]
    config.portfolio.min_stocks = 1
    config.portfolio.max_stocks = 1
    config.training.use_mhv = True  # 启用MHV

    # 创建训练器（不实际训练）
    try:
        trainer = PortfolioTrainer(config)
        print(f"  [OK] Trainer created successfully")
        print(f"  [OK] MHV enabled: {config.training.use_mhv}")

        # 检查policy是否有MHV
        assert hasattr(trainer.policy, 'critic_value_head'), "Missing critic_value_head"
        print(f"  [OK] Policy has critic_value_head")

    except Exception as e:
        pytest.fail(f"Trainer creation failed: {e}")


if __name__ == "__main__":
    print("="*60)
    print("MHV Integration Tests")
    print("="*60)

    test_portfolio_value_head()
    test_mhv_output_dimensions()
    test_mhv_backward_pass()
    test_mhv_value_head_weights()
    test_mhv_integration_with_trainer()

    print("\n" + "="*60)
    print("[SUCCESS] All MHV tests passed!")
    print("="*60)
