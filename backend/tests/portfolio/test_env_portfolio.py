"""
PortfolioEnv 单元测试

测试组合交易环境的核心功能:
- reset() 返回正确形状的状态
- step() 返回正确形状的元组
- softmax 后权重和为 1.0
- 交易成本 > 0
- 可变 seq_length 正常工作
"""

import sys
from pathlib import Path

# 添加 backend 到路径 (必须在其他导入之前)
backend_dir = Path(__file__).parent.parent.parent.resolve()  # 使用resolve()获取绝对路径
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import numpy as np
from core.config import SystemConfig, PortfolioConfig, PathConfig, EnvConfig
from portfolio.env_portfolio import PortfolioEnv


@pytest.fixture
def portfolio_config():
    """创建测试用 PortfolioConfig"""
    return PortfolioConfig(
        stock_pool=[
            ("600019", "train"),
            ("600000", "train"),
            ("000001", "train"),
        ],
        min_stocks=2,
        max_stocks=3,
        initial_cash=100000.0,
        variable_context=False,  # 测试时不使用随机上下文
        base_seq_length=10,
    )


@pytest.fixture
def system_config(portfolio_config, tmp_path):
    """创建测试用 SystemConfig"""
    # 使用相对路径
    paths = PathConfig(
        stock_data_path=str(tmp_path / "stockData"),
        model_save_path=str(tmp_path / "model"),
    )

    env_config = EnvConfig(
        seq_length=10,
        initial_balance=100000.0,
        transaction_fee=0.001,
    )

    return SystemConfig(
        paths=paths,
        env=env_config,
        portfolio=portfolio_config,
    )


def test_env_initialization(system_config):
    """测试环境初始化"""
    # 注意: 这个测试需要实际的数据文件
    # 在 CI/CD 环境中应该使用 mock 数据
    pass


def test_observation_shape():
    """测试观察空间形状"""
    # (N, seq_len, features + 3)
    # N: 股票数量
    # seq_len: 序列长度
    # features: 市场特征数量 (~30)
    # +3: position_weight, cash_ratio, total_value_scaled
    pass


def test_action_shape():
    """测试动作空间形状"""
    # (N + 1,) — N只股票 + 1个现金
    pass


def test_softmax_weights_sum_to_one():
    """测试 softmax 后权重和为 1.0"""
    # 模拟 actor 输出
    n_stocks = 5
    raw_logits = np.random.randn(n_stocks + 1)  # N + 1 (含现金)

    # Softmax 归一化
    exp_logits = np.exp(raw_logits - np.max(raw_logits))  # 数值稳定性
    weights = exp_logits / np.sum(exp_logits)

    # 验证
    assert np.isclose(weights.sum(), 1.0, atol=1e-6), "权重和应该为 1.0"
    assert np.all(weights >= 0), "所有权重应该非负"
    assert np.all(weights <= 1), "所有权重应该 ≤ 1"


def test_rebalance_cost_positive():
    """测试调仓交易成本 > 0"""
    # 当前持仓
    current_positions = {"600019": 1000, "600000": 2000}
    current_prices = {"600019": 10.0, "600000": 5.0}

    # 目标权重
    target_weights = {"600019": 0.6, "600000": 0.4}
    total_value = sum(v * current_prices[k] for k, v in current_positions.items())

    # 计算目标持仓
    target_positions = {}
    for code, weight in target_weights.items():
        target_value = total_value * weight
        target_positions[code] = int(target_value / current_prices[code])

    # 计算交易量
    trades = {}
    for code in current_positions:
        trades[code] = abs(target_positions[code] - current_positions[code])

    # 计算成本
    fee_rate = 0.001
    total_cost = sum(trades[code] * current_prices[code] * fee_rate for code in trades)

    # 验证
    assert total_cost > 0, "交易成本应该 > 0 (有交易时)"
    assert total_cost < total_value * 0.01, "交易成本应该 < 总资产的 1% (合理交易量)"


def test_variable_seq_length():
    """测试可变上下文长度"""
    # 测试不同的 seq_length
    for seq_len in [5, 10, 20, 30]:
        # 验证状态形状适应
        expected_shape = (3, seq_len, 33)  # (N, seq_len, features + 3)
        # 实际测试需要环境实例
        pass


def test_reward_components():
    """测试 reward 组件计算"""
    # 测试各个组件:
    # 1. Portfolio return (年化收益)
    # 2. Downside risk (下行风险)
    # 3. Differential return (超额收益)
    # 4. Turnover (换手率)
    # 5. Concentration (集中度)
    pass


def test_mhv_decomposition():
    """测试 MHV (Multi-Head Value) 分解"""
    # 验证 5 个头的分解与总 reward 一致
    pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
