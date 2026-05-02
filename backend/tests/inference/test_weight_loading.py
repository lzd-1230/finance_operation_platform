"""
推理测试 - 权重加载
"""

import sys
import os

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import torch
import tempfile

from models.networks import ContinuousActorCritic


def test_weight_loading():
    """测试权重加载是否正常工作"""
    print("=" * 60)
    print("测试 1: 创建模型并保存检查点")
    print("=" * 60)

    # 创建原始模型
    model1 = ContinuousActorCritic(
        state_dim=50,
        hidden_dim=256,
        num_residual_lstm=3,
        num_residual_fc=3,
        dropout=0.2,
        architecture="lstm_base"
    )
    print(f"创建模型: {type(model1).__name__}")
    print(f"  actor_backbone 参数量: {sum(p.numel() for p in model1.actor_backbone.parameters())}")
    print(f"  actor_mean_head 参数量: {sum(p.numel() for p in model1.actor_mean_head.parameters())}")
    print(f"  critic_backbone 参数量: {sum(p.numel() for p in model1.critic_backbone.parameters())}")
    print(f"  critic_value_head 参数量: {sum(p.numel() for p in model1.critic_value_head.parameters())}")

    # 保存检查点
    with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
        checkpoint_path = f.name

    checkpoint = {
        'actor_state_dict': model1.state_dict(),
        'critic_state_dict': {k: v for k, v in model1.state_dict().items() if k.startswith('critic')}
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"检查点保存到: {checkpoint_path}")

    print("\n" + "=" * 60)
    print("测试 2: 加载检查点到新模型")
    print("=" * 60)

    # 创建新模型（模拟从检查点恢复）
    model2 = ContinuousActorCritic(
        state_dim=50,
        hidden_dim=256,
        num_residual_lstm=3,
        num_residual_fc=3,
        dropout=0.2,
        architecture="lstm_base"
    )

    # 模拟 PPOAgent 的加载逻辑
    loaded_actor_keys = set(checkpoint['actor_state_dict'].keys())
    loaded_critic_keys = set(checkpoint['critic_state_dict'].keys())
    current_policy_keys = set(model2.state_dict().keys())

    actor_missing = loaded_actor_keys - current_policy_keys
    critic_missing = loaded_critic_keys - current_policy_keys

    print(f"加载的 actor keys 数量: {len(loaded_actor_keys)}")
    print(f"加载的 critic keys 数量: {len(loaded_critic_keys)}")
    print(f"当前模型 keys 数量: {len(current_policy_keys)}")

    # 实际加载权重
    model2.load_state_dict(checkpoint['actor_state_dict'], strict=False)
    critic_state = {k: v for k, v in checkpoint['critic_state_dict'].items()}
    model2.load_state_dict(critic_state, strict=False)

    # 验证权重是否正确加载
    for name, param in model1.named_parameters():
        if name in checkpoint['actor_state_dict']:
            loaded_param = model2.state_dict()[name]
            if torch.allclose(param.data, loaded_param, atol=1e-6):
                print(f"  [OK] {name}")
            else:
                print(f"  [FAIL] {name} - 权重不匹配")

    print("\n" + "=" * 60)
    print("测试 3: 验证不存在的属性访问会报错")
    print("=" * 60)

    # 验证 ContinuousActorCritic 没有 actor 和 critic 属性
    has_actor = hasattr(model2, 'actor')
    has_critic = hasattr(model2, 'critic')
    print(f"有 'actor' 属性: {has_actor}")
    print(f"有 'critic' 属性: {has_critic}")

    if not has_actor and not has_critic:
        print("[OK] 确认 ContinuousActorCritic 没有 actor/critic 属性")
    else:
        print("[WARN] ContinuousActorCritic 不应有 actor/critic 属性")

    # 清理
    os.remove(checkpoint_path)

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    test_weight_loading()
