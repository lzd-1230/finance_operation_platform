# ROADMAP.md — 基准评测集与多场景回测

> Phase 1 范围: 后端基准评测集 API + 多场景批量回测 + 聚合统计报告

---

## Phase 1: Benchmark Evaluation Suite

**目标**: 建立一套可扩展的基准评测框架，支持 PPO、LLM 和经典策略（买入持有、随机交易、均线策略等）在相同场景下的公平对比。

### Task 1: 基准评测集 API — 策略注册器与基准策略

**目标**: 创建策略抽象层，让基准策略和 RL/LLM 策略使用统一接口。

#### 子任务

| # | 任务 | 产出文件 | 依赖 |
|---|------|---------|------|
| 1.1 | 定义 `BaseStrategy` 抽象基类 | `benchmark/strategies/base.py` | - |
| 1.2 | 实现 `BuyAndHoldStrategy`（买入持有） | `benchmark/strategies/buy_and_hold.py` | 1.1 |
| 1.3 | 实现 `RandomStrategy`（随机交易） | `benchmark/strategies/random.py` | 1.1 |
| 1.4 | 实现 `MAStrategy`（均线交叉策略） | `benchmark/strategies/moving_average.py` | 1.1 |
| 1.5 | 实现 `MomentumStrategy`（动量策略） | `benchmark/strategies/momentum.py` | 1.1 |
| 1.6 | 创建 `StrategyRegistry` 注册器 | `benchmark/strategies/registry.py` | 1.2-1.5 |
| 1.7 | 适配现有 `BenchmarkManager` 支持策略选择 | 修改 `benchmark/manager.py` | 1.6 |
| 1.8 | 更新 `/api/benchmark/run` API 支持策略参数 | 修改 `api/routes/benchmark.py` | 1.7 |
| 1.9 | 单元测试 | `tests/benchmark/test_strategies.py` | 1.6 |

#### 关键设计

```python
# benchmark/strategies/base.py
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class BaseStrategy(ABC):
    """所有回测策略的统一接口。"""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @abstractmethod
    def select_action(self, env_state: dict) -> float:
        """根据当前环境状态返回动作 [-1, 1]。"""
        ...

    def reset(self, scenario_config: dict) -> None:
        """每个场景开始前重置内部状态。"""
        pass
```

#### API 变更

```python
# 扩展 BenchmarkRunRequest
class BenchmarkRunRequest(BaseModel):
    name: str
    description: str = ""
    # 策略选择（新增）
    strategy: str = "llm"  # "llm" | "ppo" | "buy_and_hold" | "random" | "ma_cross" | "momentum"
    model_path: Optional[str] = None  # PPO 模型路径
    llm_profile_id: Optional[str] = None  # LLM profile
    scenarios: List[ScenarioConfig]
    # ... 现有字段
```

#### 验收标准
- [x] 5 种策略可独立运行（LLM, PPO, 买入持有, 随机, 均线交叉, 动量）
- [x] `GET /api/benchmark/strategies` 返回可用策略列表
- [x] 每种策略可通过 `/api/benchmark/run` 的 `strategy` 参数选择
- [x] 策略输出统一的动作值 [-1, 1]
- [x] 单元测试覆盖所有策略

---

### Task 2: 多场景批量回测

**目标**: 支持对一组股票 x 一组时间段进行笛卡尔展开批量回测。

#### 子任务

| # | 任务 | 产出文件 | 依赖 |
|---|------|---------|------|
| 2.1 | 实现 `ScenarioGenerator` — 股票列表 × 时间段自动展开 | `benchmark/scenario_generator.py` | - |
| 2.2 | 实现并行执行器（asyncio.Semaphore 控制并发） | `benchmark/executor.py` | - |
| 2.3 | 添加批量回测 API 端点 | 修改 `api/routes/benchmark.py` | 2.1, 2.2 |
| 2.4 | 进度追踪：per-scenario 状态 + SSE 事件推送 | 修改 `benchmark/manager.py` | 2.2 |
| 2.5 | 集成测试 | `tests/benchmark/test_batch_backtest.py` | 2.3 |

#### 关键设计

```python
# benchmark/scenario_generator.py
class ScenarioGenerator:
    """自动展开股票 × 时间段为场景列表。"""

    @staticmethod
    def expand(
        stock_codes: List[str],
        time_windows: List[TimeWindow],
        initial_balance: float = 100000,
    ) -> List[ScenarioConfig]:
        """
        笛卡尔展开: 每只股票 × 每个时间窗口 = 一个场景。

        Args:
            stock_codes: ["600019", "601919", "000001"]
            time_windows: [{"start": "2022-01-01", "end": "2022-12-31"},
                           {"start": "2023-01-01", "end": "2023-12-31"}]

        Returns:
            3 × 2 = 6 个 ScenarioConfig
        """
        ...
```

#### 新增 API 端点

```
POST /api/benchmark/batch-run
{
    "name": "2022-2023 A股蓝筹股评测",
    "strategy": "ppo",
    "model_path": "./model/PPO_600019_100.pth",
    "stock_codes": ["600019", "601919", "000001"],
    "time_windows": [
        {"start_date": "2022-01-01", "end_date": "2022-12-31"},
        {"start_date": "2023-01-01", "end_date": "2023-12-31"}
    ],
    "initial_balance": 100000,
    "max_concurrent": 2
}
```

#### 验收标准
- [x] 支持股票列表 × 时间窗口自动展开
- [x] 并发控制（max_concurrent 参数）
- [x] 每个场景独立运行，互不干扰
- [x] SSE 实时推送每个场景的完成状态
- [x] 单个场景失败不影响其他场景

---

### Task 3: 聚合统计报告

**目标**: 汇总回测结果，生成多策略对比统计报告。

#### 子任务

| # | 任务 | 产出文件 | 依赖 |
|---|------|---------|------|
| 3.1 | 扩展 `ScenarioResult` 数据模型 | 修改 `benchmark/manager.py` | Task 1 |
| 3.2 | 实现 `MetricsAggregator` — 聚合计算 | `benchmark/metrics_aggregator.py` | 3.1 |
| 3.3 | 实现多策略对比排名表生成 | `benchmark/ranking.py` | 3.2 |
| 3.4 | 添加报告 API 端点 | 修改 `api/routes/benchmark.py` | 3.3 |
| 3.5 | 单元测试 | `tests/benchmark/test_metrics_aggregator.py` | 3.2 |

#### 统计指标

| 指标类别 | 具体指标 | 计算方式 |
|---------|---------|---------|
| **收益** | 总收益率 | (期末资产 - 初始资金) / 初始资金 × 100% |
| | 年化收益率 | (1 + R)^{252/N} - 1 |
| | 超额收益 | 策略收益 - 买入持有收益 |
| **风险** | 最大回撤 | max((peak - trough) / peak) |
| | 年化波动率 | daily_returns.std() × √252 |
| | 下行偏差 | negative_returns.std() × √252 |
| **风险调整** | 夏普比率 | (R_p - R_f) / σ_p |
| | Sortino 比率 | (R_p - R_f) / σ_downside |
| | Calmar 比率 | 年化收益 / 最大回撤 |
| **交易质量** | 胜率 | 盈利交易日 / 总交易日 |
| | 盈亏比 | 平均盈利 / 平均亏损 |
| | 交易频率 | 交易次数 / 总交易日 |
| | 换手率 | Σ|权重变化| / 总交易日 |
| **对比** | 策略排名 | 按夏普比率降序 |
| | 击败基准率 | 跑赢买入持有的场景比例 |

#### 新增 API 端点

```
GET /api/benchmark/runs/{run_id}/report
→ {
    "run_id": "...",
    "strategy": "ppo",
    "scenario_count": 6,
    "summary": {
        "avg_annualized_return": 15.3,
        "avg_sharpe_ratio": 1.2,
        "avg_max_drawdown": -12.5,
        "beat_benchmark_rate": 0.67
    },
    "per_scenario": [...],
    "ranking": [
        {"strategy": "ppo", "sharpe": 1.2, "annualized_return": 15.3, "rank": 1},
        {"strategy": "buy_and_hold", "sharpe": 0.8, "annualized_return": 10.1, "rank": 2},
        ...
    ]
}
```

#### 验收标准
- [x] 报告包含完整指标（夏普、Sortino、Calmar、最大回撤、胜率、盈亏比）
- [x] 多策略排名对比表
- [x] 击败基准率统计
- [x] 每个场景的独立指标 + 全局聚合
- [x] 单元测试覆盖聚合计算

---

## Phase 1 执行顺序

```
Task 1 (策略注册器) ──→ Task 2 (批量回测) ──→ Task 3 (聚合统计)
  │                       │
  └── 1.1 BaseStrategy    └── 2.1 ScenarioGenerator
  └── 1.2-1.5 策略实现     └── 2.2 Executor
  └── 1.6 Registry         └── 2.3 API
  └── 1.7 Manager适配      └── 2.4 进度追踪
  └── 1.8 API更新          └── 2.5 集成测试
  └── 1.9 单元测试
```

预计工作量: 2-3 天。
