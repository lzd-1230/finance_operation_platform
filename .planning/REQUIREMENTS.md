# REQUIREMENTS.md — Phase 1: 基准评测集与多场景批量回测

> 基于 STATE.md 中记录的项目现状，补充 Phase 1 的详细需求规格。

---

## 1. 策略抽象层与基准策略

### REQ-1.1: BaseStrategy 抽象基类

**描述**: 定义所有回测策略（RL、LLM、经典策略）的统一接口。

**需求**:
- 所有策略实现 `select_action(env_state: dict) -> float` 方法
- 返回值范围 [-1, 1]，负值卖出、正值买入、0 持有
- `env_state` 字典包含: `prices` (最近N天收盘价)、`volumes` (成交量)、`current_position` (当前持仓)、`balance` (现金余额)、`step` (当前步数)、`total_steps` (总步数)、`date` (当前日期)、`indicators` (技术指标字典)
- 策略可配置: 构造函数接受 `config: dict` 参数
- `reset()` 方法在每个场景开始前调用，用于重置内部状态

**约束**:
- 策略不直接修改环境状态，只返回动作
- 策略可访问完整历史数据（通过 env_state），但不能"偷看"未来数据
- 策略初始化时不能阻塞（API 调用等放在 select_action 中）

### REQ-1.2: BuyAndHoldStrategy（买入持有）

**描述**: 第一步全仓买入，之后一直持有。作为最基础的基准。

**需求**:
- Episode 开始时返回 action=1.0（全仓买入）
- 之后所有 step 返回 action=0.0（持有不动）
- `config` 无特殊参数

**验收**: 在上涨市场中收益应等于标的涨幅，无交易成本（仅有第一次买入手续费）。

### REQ-1.3: RandomStrategy（随机交易）

**描述**: 每步随机生成 [-1, 1] 动作。

**需求**:
- 每步 `action = random.uniform(-1, 1)`
- 支持 `seed` 参数（config.seed）确保可复现
- 默认 seed=None（不可复现）

**验收**: 多次运行统计上应接近零收益（扣除交易成本后为负）。

### REQ-1.4: MAStrategy（均线交叉策略）

**描述**: 短期均线上穿长期均线时买入，下穿时卖出。

**需求**:
- 可配置参数: `short_window` (默认 5), `long_window` (默认 20)
- 使用 env_state.prices 计算移动平均
- 短均线 > 长均线 → action=0.8 (买入)
- 短均线 < 长均线 → action=-0.8 (卖出)
- 金叉/死叉边界 → action=0 (观望)
- 前长期窗口天数返回 action=0（数据不足）

**验收**: 在趋势明显的标的上应优于随机策略。

### REQ-1.5: MomentumStrategy（动量策略）

**描述**: 基于过去N天收益率决定交易方向。

**需求**:
- 可配置参数: `lookback` (默认 20, 回看天数), `threshold` (默认 0.02, 2%阈值)
- 计算过去 lookback 天收益率: `(price_now / price_n_days_ago) - 1`
- 收益率 > threshold → action = 0.6 (追涨)
- 收益率 < -threshold → action = -0.6 (止损)
- 中间 → action = 0 (观望)
- 动作幅度与收益率绝对值成正比（在阈值以上时线性缩放）

**验收**: 在趋势市场中应产生比均值回归更好的收益。

### REQ-1.6: StrategyRegistry（策略注册器）

**描述**: 策略名到策略类的映射，支持动态注册。

**需求**:
- 内置注册: `"buy_and_hold"`, `"random"`, `"ma_cross"`, `"momentum"`, `"llm"`, `"ppo"`
- `StrategyRegistry.get(name: str) -> Type[BaseStrategy]`
- `StrategyRegistry.list() -> List[StrategyInfo]`（名称、描述、默认配置）
- `StrategyRegistry.register(name, cls)` 装饰器
- 未知策略名时抛出 `ValueError`

**API 端点**:
```
GET /api/benchmark/strategies
→ {
    "strategies": [
        {"name": "buy_and_hold", "description": "买入持有", "config_schema": {}},
        {"name": "ma_cross", "description": "均线交叉", "config_schema": {"short_window": 5, "long_window": 20}},
        ...
    ]
}
```

### REQ-1.7: BenchmarkManager 适配

**描述**: 修改现有 BenchmarkManager 以支持策略参数。

**需求**:
- `create_run()` 新增 `strategy` 字段（默认 "llm"，保持向后兼容）
- `_run_single_scenario()` 根据策略类型分发:
  - `"llm"` → 现有 LLMAgent 逻辑（不变）
  - `"ppo"` → 加载模型 + PPOAgent 推理
  - 其他 → 从 StrategyRegistry 获取策略类 + BaseStrategy 接口
- PPO 策略需要 `model_path` 参数
- LLM 策略需要 `llm_profile_id` 或内联配置

**向后兼容**: 不传 strategy 参数时，默认行为与现有完全一致。

---

## 2. 多场景批量回测

### REQ-2.1: ScenarioGenerator（场景生成器）

**描述**: 将股票列表 × 时间窗口自动展开为场景列表。

**需求**:
- 输入: `stock_codes: List[str]`, `time_windows: List[TimeWindow]`
- 输出: 笛卡尔积 `List[ScenarioConfig]`，自动命名如 `"600019_2022-01-01~2022-12-31"`
- 场景命名格式: `{stock_code}_{start}_{end}`
- 时间窗口验证: start_date < end_date，格式 YYYY-MM-DD
- 空列表时抛出 ValueError

**TimeWindow 结构**:
```python
class TimeWindow(BaseModel):
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD
    label: Optional[str] = None  # 可选标签，如 "2022全年"
```

### REQ-2.2: 并行执行器

**描述**: 控制场景并行度，避免资源耗尽。

**需求**:
- 使用 `asyncio.Semaphore` 控制最大并发数
- 默认 `max_concurrent=1`（串行），最大限制 5
- 每个场景在 executor 线程中同步执行
- 场景间无共享状态
- 单个场景失败时记录错误，不中断其他场景

### REQ-2.3: 批量回测 API

**描述**: 新增 `/api/benchmark/batch-run` 端点。

**请求模型**:
```python
class BatchBenchmarkRequest(BaseModel):
    name: str
    description: str = ""
    strategy: str = "buy_and_hold"        # 策略名
    strategy_config: dict = {}             # 策略参数
    model_path: Optional[str] = None       # PPO 模型路径
    llm_profile_id: Optional[str] = None   # LLM profile
    stock_codes: List[str]                 # 股票代码列表
    time_windows: List[TimeWindow]          # 时间窗口列表
    initial_balance: float = 100000
    max_concurrent: int = 1                # 最大并发数 (1-5)
```

**响应**:
```json
{
    "run_id": "abc12345",
    "status": "running",
    "scenario_count": 6,
    "scenarios": [
        {"name": "600019_2022-01-01~2022-12-31", "status": "pending"},
        {"name": "600019_2023-01-01~2023-12-31", "status": "pending"},
        ...
    ],
    "message": "Batch benchmark 'xxx' started"
}
```

**约束**:
- `stock_codes` 最多 20 只股票
- `time_windows` 最多 10 个窗口
- 总场景数上限 100（20 × 10 足够，超出拒绝）
- `max_concurrent` 范围 [1, 5]

### REQ-2.4: 进度追踪

**描述**: 批量回测过程中实时推送进度。

**需求**:
- 每个场景完成时通过 EventBus 发布 `benchmark_scenario_completed` 事件
- SSE 端点: `GET /api/benchmark/runs/{run_id}/stream`
- 事件包含: `completed_count`, `total_count`, `current_scenario`, `scenario_result`
- `GET /api/benchmark/runs/{run_id}` 实时返回当前进度（无需 SSE）

---

## 3. 聚合统计报告

### REQ-3.1: 扩展指标模型

**描述**: 在现有 `ScenarioResult` 基础上增加风险调整指标。

**新增字段**:
```python
@dataclass
class ScenarioResult:
    # ... 现有字段 ...

    # 新增风险调整指标
    sharpe_ratio: Optional[float] = None       # 夏普比率
    sortino_ratio: Optional[float] = None      # Sortino 比率
    calmar_ratio: Optional[float] = None       # Calmar 比率
    annualized_volatility: Optional[float] = None  # 年化波动率
    downside_deviation: Optional[float] = None     # 下行偏差
    turnover_rate: Optional[float] = None          # 换手率
```

### REQ-3.2: MetricsAggregator（指标聚合器）

**描述**: 从回测原始结果计算完整统计指标。

**需求**:
- 输入: 回测 `results` 列表（每日资产、动作等）+ 场景配置
- 输出: 完整的 `ScenarioResult`（含所有指标）

**计算公式**:
| 指标 | 公式 | 备注 |
|------|------|------|
| 夏普比率 | (mean(daily_return) - risk_free_rate) / std(daily_return) × √252 | risk_free_rate = 0.03 (3% 年化) |
| Sortino 比率 | (mean(daily_return) - risk_free_rate) / downside_dev × √252 | downside_dev = std(negative_returns) |
| Calmar 比率 | annualized_return / abs(max_drawdown) | max_drawdown 必须非零 |
| 年化波动率 | std(daily_return) × √252 | |
| 下行偏差 | std(returns[returns < 0]) × √252 | |
| 换手率 | sum(abs(action_diff)) / N | action_diff = 当前动作 - 上次动作 |

**边界处理**:
- 交易日 < 10 天: 夏普/Sortino/Calmar 返回 None
- 无正收益日: Sortino 返回 None
- 最大回撤 = 0: Calmar 返回 None
- 日收益全为 0: 所有比率指标返回 None

### REQ-3.3: 多策略对比排名

**描述**: 生成策略间的横向对比表。

**需求**:
- 按夏普比率降序排名
- 每个策略显示: 平均年化收益、平均夏普比率、平均最大回撤、平均胜率、击败基准率
- 击败基准率 = 策略收益 > 买入持有收益的场景数 / 总场景数

**跨 run 对比**: 支持 `GET /api/benchmark/compare?run_ids=id1,id2,id3`，将不同 run（不同策略）的结果合并排名。

### REQ-3.4: 报告 API 端点

**端点 1 — 单 run 报告**:
```
GET /api/benchmark/runs/{run_id}/report
→ {
    "run_id": "abc12345",
    "name": "...",
    "strategy": "ppo",
    "created_at": "...",
    "completed_at": "...",
    "summary": {
        "scenario_count": 6,
        "completed_count": 6,
        "avg_annualized_return": 15.3,
        "avg_sharpe_ratio": 1.2,
        "avg_max_drawdown": -12.5,
        "avg_win_rate": 0.55,
        "avg_profit_loss_ratio": 1.8,
        "beat_benchmark_rate": 0.67
    },
    "per_scenario": [
        {
            "name": "600019_2022-01-01~2022-12-31",
            "status": "completed",
            "total_return": 12.5,
            "annualized_return": 12.5,
            "sharpe_ratio": 1.1,
            "sortino_ratio": 1.5,
            "max_drawdown": -8.3,
            "win_rate": 0.52,
            ...
        },
        ...
    ]
}
```

**端点 2 — 跨 run 对比**:
```
GET /api/benchmark/compare?run_ids=id1,id2,id3
→ {
    "strategies": [
        {
            "strategy": "ppo",
            "run_id": "id1",
            "rank": 1,
            "avg_sharpe_ratio": 1.2,
            "avg_annualized_return": 15.3,
            "avg_max_drawdown": -12.5,
            "avg_win_rate": 0.55,
            "scenario_count": 6
        },
        {
            "strategy": "buy_and_hold",
            "run_id": "id2",
            "rank": 2,
            ...
        },
        ...
    ],
    "comparison": {
        "best_sharpe": {"strategy": "ppo", "value": 1.2},
        "best_return": {"strategy": "ppo", "value": 15.3},
        "lowest_drawdown": {"strategy": "buy_and_hold", "value": -8.1},
        "highest_win_rate": {"strategy": "ppo", "value": 0.55}
    }
}
```

---

## 4. 非功能需求

### NFR-1: 性能
- 基准策略（非 LLM）单场景执行 < 5 秒
- 100 个场景的批量回测在 10 分钟内完成（max_concurrent=2）
- API 响应时间 < 200ms（不含回测执行时间）

### NFR-2: 可靠性
- 单个场景失败不影响其他场景
- 所有 run 结果持久化到 `backend/benchmark_state/`
- 服务器重启后可查看历史 run（不需要恢复运行中的 run）

### NFR-3: 向后兼容
- 现有 `/api/benchmark/run` API 不破坏（新增字段有默认值）
- 现有 `BenchmarkManager` 的 `create_run`/`start_run`/`get_run`/`list_runs` 保持兼容
- `storage.py` 格式不变（JSON 文件）

### NFR-4: 可测试性
- 每种策略有独立单元测试
- ScenarioGenerator 有独立测试
- MetricsAggregator 有独立测试（使用已知数据的期望值）
- API 端点有集成测试（使用 mock 环境）

---

## 5. 新增文件清单

| 文件 | 用途 |
|------|------|
| `benchmark/strategies/__init__.py` | 策略包 |
| `benchmark/strategies/base.py` | BaseStrategy 抽象基类 |
| `benchmark/strategies/buy_and_hold.py` | 买入持有策略 |
| `benchmark/strategies/random.py` | 随机交易策略 |
| `benchmark/strategies/moving_average.py` | 均线交叉策略 |
| `benchmark/strategies/momentum.py` | 动量策略 |
| `benchmark/strategies/registry.py` | 策略注册器 |
| `benchmark/scenario_generator.py` | 场景自动展开 |
| `benchmark/executor.py` | 并行执行器 |
| `benchmark/metrics_aggregator.py` | 指标聚合计算 |
| `benchmark/ranking.py` | 多策略排名 |
| `tests/benchmark/test_strategies.py` | 策略单元测试 |
| `tests/benchmark/test_batch_backtest.py` | 批量回测集成测试 |
| `tests/benchmark/test_metrics_aggregator.py` | 聚合器单元测试 |

**修改文件**:
| 文件 | 修改内容 |
|------|---------|
| `benchmark/manager.py` | 适配策略分发、并行执行、扩展指标 |
| `api/routes/benchmark.py` | 新增 batch-run、report、compare、strategies 端点 |
