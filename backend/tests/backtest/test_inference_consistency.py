"""
训练与回测推理一致性测试

验证训练模式(deterministic=False)和回测模式(deterministic=True)
在加载相同权重时的推理输出是否符合预期：
- mu（均值）应该完全一致
- std（标准差）应该完全一致
- action 差异应该仅来自采样 vs 直接使用均值

模型路径：backend/model/PPO_60d159770L5F5R2H256U64K20DP0.2_unfixed_ex_10000.pth
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# 添加项目路径
project_root = Path(__file__).parent.parent.parent.parent
backend_root = project_root / "backend"
sys.path.insert(0, str(backend_root))

from agents.ppo import PPOAgent
from core.config import TrainingConfig, ModelConfig
from core.state_space import StateNormalizer
from data_sources.preprocessor import load_stock_data


@dataclass
class InferenceRecord:
    """单步推理记录"""
    step: int
    action_train: float      # 训练模式下的action（采样）
    action_backtest: float   # 回测模式下的action（均值）
    mu_train: float          # 训练模式下的mu
    mu_backtest: float       # 回测模式下的mu
    std_train: float         # 训练模式下的std
    std_backtest: float      # 回测模式下的std
    state_val_train: float   # 训练模式下的state value
    state_val_backtest: float  # 回测模式下的state value
    mu_diff: float           # mu差异
    std_diff: float          # std差异
    action_diff: float       # action差异


def set_random_seed(seed: int = 42):
    """固定随机种子确保可复现性"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_model_and_config(checkpoint_path: str, device: torch.device) -> Tuple[PPOAgent, dict]:
    """
    加载模型权重和配置

    Returns:
        (agent, model_config_dict)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config_dict = checkpoint.get('model_config', {})

    # 从checkpoint中提取模型配置
    architecture = model_config_dict.get('architecture', 'lstm_base')
    hidden_dim = model_config_dict.get('hidden_dim', 256)
    dropout = model_config_dict.get('dropout', 0.2)
    residual_num_lstm = model_config_dict.get('residual_num_lstm', 5)
    residual_num_fc = model_config_dict.get('residual_num_fc', 5)
    seq_len = model_config_dict.get('seq_len', 60)
    input_dim = model_config_dict.get('input_dim', None)
    feature_names = model_config_dict.get('feature_names', None)

    print(f"[Config] architecture: {architecture}")
    print(f"[Config] hidden_dim: {hidden_dim}")
    print(f"[Config] seq_len: {seq_len}")
    print(f"[Config] input_dim: {input_dim}")
    print(f"[Config] feature_names count: {len(feature_names) if feature_names else 'None'}")

    # 创建配置对象
    training_config = TrainingConfig()
    model_config = ModelConfig(
        architecture=architecture,
        hidden_dim=hidden_dim,
        dropout=dropout,
        residual_num_lstm=residual_num_lstm,
        residual_num_fc=residual_num_fc
    )
    # seq_len 需要通过属性设置（ModelConfig 使用 getattr 获取）
    model_config.seq_len = seq_len

    # 创建agent - 需要加2是因为state包含account features (stock_owned, balance)
    state_dim = input_dim + 2 if input_dim else 30  # fallback

    agent = PPOAgent(
        state_dim=state_dim,
        training_config=training_config,
        model_config=model_config,
        device=device,
        continuous=True
    )

    # 加载权重（只加载actor，不加载优化器状态，用于推理测试）
    agent.load(checkpoint_path, load_actor_only=True)
    agent.feature_names = feature_names

    return agent, model_config_dict


def prepare_test_data(
    stock_code: str,
    dataset: str,
    stock_data_path: str,
    feature_names: Optional[List[str]],
    seq_length: int = 60
) -> Tuple[pd.DataFrame, List[str]]:
    """
    准备测试数据

    Returns:
        (df, dates)
    """
    df, dates, dropped = load_stock_data(
        stock_code=stock_code,
        dataset=dataset,
        stock_data_path=stock_data_path,
        feature_names=feature_names,
        return_dates=True
    )

    print(f"[Data] Loaded {len(df)} rows, dropped {dropped} rows due to warmup")
    print(f"[Data] Columns: {list(df.columns)}")

    return df, dates


def run_inference_comparison(
    agent: PPOAgent,
    df: pd.DataFrame,
    seq_length: int,
    num_steps: int = 300,
    start_idx: int = 0
) -> List[InferenceRecord]:
    """
    运行推理对比测试

    对同一状态分别以训练模式和回测模式进行推理，记录结果差异。

    Args:
        agent: PPO agent
        df: 数据DataFrame
        seq_length: 序列长度
        num_steps: 测试步数
        start_idx: 起始索引

    Returns:
        推理记录列表
    """
    records = []
    normalizer = StateNormalizer()

    # 模拟账户状态
    stock_owned = 100
    balance = 100000.0

    # 确保不超出数据范围
    max_steps = min(num_steps, len(df) - seq_length - start_idx)
    print(f"[Test] Running {max_steps} steps from index {start_idx}")

    for step in range(max_steps):
        idx = start_idx + step

        # 获取状态窗口
        state_df = df.iloc[idx:idx + seq_length]

        # 归一化状态（包含账户特征）
        state = normalizer.normalize_with_account(state_df, stock_owned, balance)

        # ============ 训练模式推理 (deterministic=False) ============
        # 重置随机种子以确保每次采样相同
        set_random_seed(42 + step)

        # 清空buffer避免干扰
        agent.buffer.clear()

        action_train, dist_train = agent.select_action(
            state,
            deterministic=False,
            return_dist=True
        )

        mu_train = dist_train['mu'].flatten()[0]
        # 获取std需要从模型中获取
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            _, std_tensor = agent.policy_old.get_action_mean_std(state_tensor)
            std_train = std_tensor.cpu().numpy().flatten()[0]
        state_val_train = dist_train['state_val']

        # ============ 回测模式推理 (deterministic=True) ============
        action_backtest, dist_backtest = agent.select_action(
            state,
            deterministic=True,
            return_dist=True
        )

        mu_backtest = dist_backtest['mu'].flatten()[0]
        with torch.no_grad():
            _, std_tensor = agent.policy_old.get_action_mean_std(state_tensor)
            std_backtest = std_tensor.cpu().numpy().flatten()[0]
        state_val_backtest = dist_backtest['state_val']

        # 计算差异
        mu_diff = abs(mu_train - mu_backtest)
        std_diff = abs(std_train - std_backtest)
        action_diff = abs(action_train - action_backtest)

        record = InferenceRecord(
            step=step,
            action_train=action_train,
            action_backtest=action_backtest,
            mu_train=mu_train,
            mu_backtest=mu_backtest,
            std_train=std_train,
            std_backtest=std_backtest,
            state_val_train=state_val_train,
            state_val_backtest=state_val_backtest,
            mu_diff=mu_diff,
            std_diff=std_diff,
            action_diff=action_diff
        )
        records.append(record)

        # 每50步打印一次
        if step % 50 == 0:
            print(f"\n[Step {step}]")
            print(f"  mu:     train={mu_train:.6f}, backtest={mu_backtest:.6f}, diff={mu_diff:.2e}")
            print(f"  std:    train={std_train:.6f}, backtest={std_backtest:.6f}, diff={std_diff:.2e}")
            print(f"  action: train={action_train:.6f}, backtest={action_backtest:.6f}, diff={action_diff:.6f}")
            print(f"  value:  train={state_val_train:.6f}, backtest={state_val_backtest:.6f}")

    return records


def analyze_results(records: List[InferenceRecord]) -> Dict[str, any]:
    """
    分析推理结果

    Returns:
        分析报告字典
    """
    mu_diffs = [r.mu_diff for r in records]
    std_diffs = [r.std_diff for r in records]
    action_diffs = [r.action_diff for r in records]

    # mu一致性分析
    mu_max_diff = max(mu_diffs)
    mu_mean_diff = np.mean(mu_diffs)
    mu_consistent = mu_max_diff < 1e-6

    # std一致性分析
    std_max_diff = max(std_diffs)
    std_mean_diff = np.mean(std_diffs)
    std_consistent = std_max_diff < 1e-6

    # action差异分析
    action_mean_diff = np.mean(action_diffs)
    action_std_diff = np.std(action_diffs)
    action_max_diff = max(action_diffs)

    # 理论分析：如果mu和std一致，action差异应该来自采样
    # 回测模式下 action = mu，训练模式下 action = sample(Normal(mu, std))
    # 因此差异应该在 ~std 范围内
    avg_std = np.mean([r.std_train for r in records])

    report = {
        'total_steps': len(records),
        'mu_consistency': {
            'max_diff': mu_max_diff,
            'mean_diff': mu_mean_diff,
            'is_consistent': mu_consistent,
            'threshold': 1e-6
        },
        'std_consistency': {
            'max_diff': std_max_diff,
            'mean_diff': std_mean_diff,
            'is_consistent': std_consistent,
            'threshold': 1e-6
        },
        'action_difference': {
            'mean_diff': action_mean_diff,
            'std_of_diff': action_std_diff,
            'max_diff': action_max_diff,
            'avg_policy_std': avg_std,
            'diff_within_expected_range': action_mean_diff < 2 * avg_std
        },
        'diagnosis': None
    }

    # 诊断
    if mu_consistent and std_consistent:
        report['diagnosis'] = "模型推理完全一致，action差异仅来自采样 vs 均值"
    elif not mu_consistent:
        report['diagnosis'] = "BUG: mu不一致，可能是dropout状态或数据归一化问题"
    elif not std_consistent:
        report['diagnosis'] = "BUG: std不一致，可能是log_std参数状态问题"

    return report


def save_results(records: List[InferenceRecord], output_path: str):
    """保存详细结果到CSV"""
    data = {
        'step': [r.step for r in records],
        'action_train': [r.action_train for r in records],
        'action_backtest': [r.action_backtest for r in records],
        'mu_train': [r.mu_train for r in records],
        'mu_backtest': [r.mu_backtest for r in records],
        'std_train': [r.std_train for r in records],
        'std_backtest': [r.std_backtest for r in records],
        'state_val_train': [r.state_val_train for r in records],
        'state_val_backtest': [r.state_val_backtest for r in records],
        'mu_diff': [r.mu_diff for r in records],
        'std_diff': [r.std_diff for r in records],
        'action_diff': [r.action_diff for r in records],
    }

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"\n[Output] Detailed results saved to: {output_path}")


def print_report(report: Dict[str, any]):
    """打印分析报告"""
    print("\n" + "=" * 60)
    print("              推理一致性分析报告")
    print("=" * 60)

    print(f"\n总测试步数: {report['total_steps']}")

    print("\n【mu（均值）一致性】")
    mu = report['mu_consistency']
    status = "✓ 一致" if mu['is_consistent'] else "✗ 不一致"
    print(f"  状态: {status}")
    print(f"  最大差异: {mu['max_diff']:.2e}")
    print(f"  平均差异: {mu['mean_diff']:.2e}")
    print(f"  阈值: {mu['threshold']:.2e}")

    print("\n【std（标准差）一致性】")
    std = report['std_consistency']
    status = "✓ 一致" if std['is_consistent'] else "✗ 不一致"
    print(f"  状态: {status}")
    print(f"  最大差异: {std['max_diff']:.2e}")
    print(f"  平均差异: {std['mean_diff']:.2e}")
    print(f"  阈值: {std['threshold']:.2e}")

    print("\n【action差异分析】")
    action = report['action_difference']
    print(f"  平均差异: {action['mean_diff']:.6f}")
    print(f"  差异标准差: {action['std_of_diff']:.6f}")
    print(f"  最大差异: {action['max_diff']:.6f}")
    print(f"  策略平均std: {action['avg_policy_std']:.6f}")
    within = "✓ 是" if action['diff_within_expected_range'] else "✗ 否"
    print(f"  差异在预期范围内: {within}")

    print("\n【诊断结论】")
    print(f"  {report['diagnosis']}")

    print("\n" + "=" * 60)


def main():
    """主测试函数"""
    print("=" * 60)
    print("    训练与回测推理一致性测试")
    print("=" * 60)

    # 配置
    checkpoint_path = str(backend_root / "model" / "PPO_60d159770L5F5R2H256U64K20DP0.2_unfixed_ex_10000.pth")
    stock_code = "159770"  # 从模型名称推断
    dataset = "raw"  # 使用全量数据
    stock_data_path = str(backend_root / "database" / "stockData")
    output_path = str(backend_root / "tests" / "backtest" / "inference_consistency_results.csv")

    num_steps = 300
    start_idx = 100  # 从第100个位置开始，避免初始数据

    print(f"\n[Config] Checkpoint: {checkpoint_path}")
    print(f"[Config] Stock: {stock_code}")
    print(f"[Config] Dataset: {dataset}")
    print(f"[Config] Steps: {num_steps}")

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Config] Device: {device}")

    # 固定随机种子
    set_random_seed(42)

    # 1. 加载模型
    print("\n[Step 1] Loading model...")
    agent, model_config = load_model_and_config(checkpoint_path, device)

    seq_length = model_config.get('seq_len', 60)
    feature_names = model_config.get('feature_names', None)

    # 2. 准备数据
    print("\n[Step 2] Preparing test data...")
    df, dates = prepare_test_data(
        stock_code=stock_code,
        dataset=dataset,
        stock_data_path=stock_data_path,
        feature_names=feature_names,
        seq_length=seq_length
    )

    # 3. 运行推理对比
    print("\n[Step 3] Running inference comparison...")
    records = run_inference_comparison(
        agent=agent,
        df=df,
        seq_length=seq_length,
        num_steps=num_steps,
        start_idx=start_idx
    )

    # 4. 分析结果
    print("\n[Step 4] Analyzing results...")
    report = analyze_results(records)

    # 5. 输出报告
    print_report(report)

    # 6. 保存详细结果
    save_results(records, output_path)

    # 返回是否通过测试
    passed = report['mu_consistency']['is_consistent'] and report['std_consistency']['is_consistent']

    if passed:
        print("\n✓ 测试通过：模型推理一致，差异仅来自采样机制")
    else:
        print("\n✗ 测试失败：存在非预期的推理不一致")

    return passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
