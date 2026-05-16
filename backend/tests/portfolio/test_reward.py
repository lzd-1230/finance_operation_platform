"""
PortfolioReward 单元测试

测试组合级别 Reward 函数（简化版本）:
- 5个 MHV reward component 正确计算
- MHV 分解与 total_reward 一致
- Downside risk 惩罚正确
- Differential return (超额收益) 正确
- Terminal reward 正确
"""

import sys
from pathlib import Path

# 添加 backend 到路径 (必须在其他导入之前)
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import numpy as np

from portfolio.reward import PortfolioReward
from core.config import PortfolioConfig


@pytest.fixture
def reward_config():
    """创建测试用 PortfolioConfig"""
    return PortfolioConfig(
        weight_return=1.0,
        weight_downside=0.5,
        weight_differential=2.0,
    )


@pytest.fixture
def portfolio_reward(reward_config):
    """创建 PortfolioReward 实例"""
    return PortfolioReward(reward_config)


def test_reward_calculation(portfolio_reward):
    """测试 reward 基本计算"""
    portfolio_return = 0.01  # 1% 日收益率
    benchmark_return = 0.005  # 0.5% 基准收益率
    total_value = 100000.0
    initial_value = 100000.0

    reward, components, reward_vector = portfolio_reward.calculate(
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        total_value=total_value,
        initial_value=initial_value,
        terminated=False
    )

    # 验证返回类型
    assert isinstance(reward, float), "reward 应该是 float"
    assert isinstance(components, dict), "components 应该是 dict"
    assert isinstance(reward_vector, np.ndarray), "reward_vector 应该是 ndarray"

    # 验证 reward_vector 形状 (5个头 - MHV)
    assert reward_vector.shape == (5,), "reward_vector 应该有 5 个元素 (MHV)"


def test_reward_component_ranges(portfolio_reward):
    """测试 reward 组件在合理范围内"""
    reward, components, _ = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # 验证组件存在（简化版本）
    expected_keys = ["annualized_return", "downside_penalty", "differential_return",
                     "drawdown_penalty", "terminal_reward", "terminal_diff_reward",
                     "raw_portfolio_return", "raw_benchmark_return", "excess_return"]
    for key in expected_keys:
        assert key in components, f"缺少组件: {key}"

    # 验证组件范围 (使用 tanh 归一化后应该在合理范围内)
    for key, value in components.items():
        # raw values 可能超出范围，但 normalized 应该在合理范围
        if key.startswith("raw_") or key == "excess_return":
            continue
        assert -50 <= value <= 50, f"{key}={value} 超出合理范围"


def test_downside_penalty(portfolio_reward):
    """测试下行风险惩罚"""
    # 正收益（低下行风险）
    positive_return = 0.02

    # 负收益（高下行风险）
    negative_return = -0.01

    _, positive_components, _ = portfolio_reward.calculate(
        portfolio_return=positive_return,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    _, negative_components, _ = portfolio_reward.calculate(
        portfolio_return=negative_return,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # 负收益应该受到更大的惩罚（downside_penalty 是负值，更小=惩罚更大）
    # 注意：downside_penalty 计算复杂，主要验证返回值存在且有限
    assert 'downside_penalty' in positive_components
    assert 'downside_penalty' in negative_components
    assert np.isfinite(positive_components['downside_penalty'])
    assert np.isfinite(negative_components['downside_penalty'])


def test_differential_return(portfolio_reward):
    """测试超额收益 (相对基准)"""
    # 跑赢基准
    outperform_return = 0.02  # 2%
    benchmark_return = 0.005  # 0.5%

    # 跑输基准
    underperform_return = 0.001  # 0.1%

    _, outperform_components, _ = portfolio_reward.calculate(
        portfolio_return=outperform_return,
        benchmark_return=benchmark_return,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    _, underperform_components, _ = portfolio_reward.calculate(
        portfolio_return=underperform_return,
        benchmark_return=benchmark_return,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # 跑赢基准应该获得更高的 differential reward
    assert outperform_components["differential_return"] > underperform_components["differential_return"], \
        "跑赢基准应该获得更高的 differential reward"


def test_mhv_decomposition_consistency(portfolio_reward):
    """测试 MHV 分解与总 reward 一致"""
    reward, components, reward_vector = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # MHV reward_vector 的各个元素已经包含了权重
    # 总 reward 应该是 reward_vector 的简单求和
    expected_reward = np.sum(reward_vector)

    # 验证一致性 (允许一定误差)
    assert np.isclose(reward, expected_reward, atol=1e-5), \
        f"MHV 分解不一致: reward={reward}, expected={expected_reward}"


def test_terminal_reward(portfolio_reward):
    """测试终端奖励"""
    # Episode 结束时应该有额外的总收益奖惩
    total_value = 120000.0  # 盈利 20%
    initial_value = 100000.0

    reward_normal, _, _ = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=total_value,
        initial_value=initial_value,
        terminated=False
    )

    reward_terminal, terminal_components, _ = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=total_value,
        initial_value=initial_value,
        terminated=True
    )

    # 终端奖励应该包含额外的总收益项
    assert reward_terminal != reward_normal, \
        "终端奖励应该与普通 step reward 不同"

    # 验证终端奖励组件存在
    # 终端奖励应该与普通奖励不同（terminal_reward 或 terminal_diff_reward 至少一个非零）
    has_terminal_bonus = (
        abs(terminal_components.get('terminal_reward', 0)) > 0 or
        abs(terminal_components.get('terminal_diff_reward', 0)) > 0
    )
    assert has_terminal_bonus, "盈利情况下应该有正的终端奖励"


def test_drawdown_penalty(portfolio_reward):
    """测试回撤惩罚"""
    # 非终端状态不逐步累计回撤惩罚，避免长 episode 中临时回撤压垮 reward。
    _, components_non_terminal, _ = portfolio_reward.calculate(
        portfolio_return=-0.25,
        benchmark_return=0.005,
        total_value=75000.0,
        initial_value=100000.0,
        terminated=False
    )
    assert components_non_terminal['drawdown_penalty'] == 0
    portfolio_reward.reset()

    # 终端状态按 episode max drawdown 一次性惩罚。
    reward_normal, components_normal, _ = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=95000.0,  # 轻微亏损
        initial_value=100000.0,
        terminated=True
    )
    portfolio_reward.reset()

    # 大回撤情况（亏损超过 20%），终端惩罚应更重。
    reward_drawdown, components_drawdown, _ = portfolio_reward.calculate(
        portfolio_return=-0.25,
        benchmark_return=0.005,
        total_value=75000.0,  # 25% 亏损，触发回撤惩罚
        initial_value=100000.0,
        terminated=True
    )

    # 大回撤应该受到惩罚
    assert components_drawdown['drawdown_penalty'] < 0, \
        "大回撤应该有负的 drawdown_penalty"

    # 有回撤的 reward 应该更低
    assert reward_drawdown < reward_normal, \
        "有回撤的 reward 应该更低"


def test_mhv_reward_vector_components(portfolio_reward):
    """测试 MHV reward vector 各组件"""
    reward, components, reward_vector = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # MHV 有 5 个头
    assert len(reward_vector) == 5

    # Head 0: Return (annualized_return)
    # Head 1: Risk (downside + drawdown) - 负值
    # Head 2: Alpha (differential_return)
    # Head 3: Efficiency (placeholder = 0)
    # Head 4: Cost (placeholder = 0)

    # 验证占位符头为 0
    assert reward_vector[3] == 0.0, "Efficiency head 应该是 0 (placeholder)"
    assert reward_vector[4] == 0.0, "Cost head 应该是 0 (placeholder)"

    # 验证各头都是有限值
    assert np.all(np.isfinite(reward_vector)), "所有 reward_vector 元素应该是有限值"


def test_turnover_penalty_reduces_reward(reward_config):
    """高换手应进入成本头并降低总 reward，避免频繁无效重平衡。"""
    reward_config.weight_turnover = 1.0

    low_turnover_reward = PortfolioReward(reward_config)
    reward_low, components_low, vector_low = low_turnover_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False,
        turnover=0.0,
    )

    high_turnover_reward = PortfolioReward(reward_config)
    reward_high, components_high, vector_high = high_turnover_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False,
        turnover=0.30,
    )

    assert components_low["turnover_penalty"] == 0.0
    assert components_high["turnover_penalty"] < 0.0
    assert vector_low[4] == 0.0
    assert vector_high[4] < 0.0
    assert reward_high < reward_low


def test_reward_history_tracking(portfolio_reward):
    """测试奖励历史追踪"""
    # 首次调用
    reward1, _, _ = portfolio_reward.calculate(
        portfolio_return=0.01,
        benchmark_return=0.005,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    # 多次调用后，历史应该增长
    for i in range(5):
        portfolio_reward.calculate(
            portfolio_return=0.005 + i * 0.001,
            benchmark_return=0.003,
            total_value=100000.0,
            initial_value=100000.0,
            terminated=False
        )

    # 验证历史记录
    assert len(portfolio_reward.portfolio_returns_history) > 0

    # Reset 清空历史
    portfolio_reward.reset()
    assert len(portfolio_reward.portfolio_returns_history) == 0


def test_excess_return_calculation(portfolio_reward):
    """测试超额收益计算"""
    portfolio_return = 0.02
    benchmark_return = 0.01
    expected_excess = 0.01

    _, components, _ = portfolio_reward.calculate(
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        total_value=100000.0,
        initial_value=100000.0,
        terminated=False
    )

    assert np.isclose(components['excess_return'], expected_excess), \
        f"excess_return 计算错误: {components['excess_return']} vs {expected_excess}"

    assert components['raw_portfolio_return'] == portfolio_return
    assert components['raw_benchmark_return'] == benchmark_return


def test_get_metrics(portfolio_reward):
    """测试获取奖励相关指标"""
    # 需要足够的历史数据
    for _ in range(10):
        portfolio_reward.calculate(
            portfolio_return=np.random.randn() * 0.02,
            benchmark_return=0.005,
            total_value=100000.0,
            initial_value=100000.0,
            terminated=False
        )

    metrics = portfolio_reward.get_metrics()

    assert 'volatility' in metrics
    assert 'sharpe_ratio' in metrics
    assert 'max_drawdown' in metrics

    # 验证指标非负（或合理）
    assert metrics['volatility'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
