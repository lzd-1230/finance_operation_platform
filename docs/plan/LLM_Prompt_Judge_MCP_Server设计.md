# LLM System Prompt 自动调优 - Judge 分析 MCP Server 设计

## 问题背景

当前 Judge LLM 只能获取以下信息：

**已获取（汇总级别）**：
- 每个测试用例的总收益、超额收益、最大回撤
- 每轮的平均评分
- 历史轮次的趋势数据

**缺失（诊断级别）**：
1. 哪些 step 和基准策略偏差最多
2. 某个 step 的具体输入输出（LLM prompt、action、reasoning）
3. 当前 prompt 所有回测点的逐日/逐step表现
4. 历史 prompt 和当前 prompt 的综合对比
5. 市场状态与决策的关联分析
6. 买卖点选择的合理性分析

---

## MCP Server 设计：BacktestAnalysisMCPServer

### 设计原则

1. **解耦**：Judge LLM 通过工具调用获取数据，不直接访问数据库
2. **细粒度**：提供多层次的数据查询能力
3. **可扩展**：易于添加新的分析工具
4. **上下文感知**：支持按股票、时间范围、市场状态筛选

### 工具列表

```
┌─────────────────────────────────────────────────────────────┐
│                    BacktestAnalysisMCP                       │
├─────────────────────────────────────────────────────────────┤
│  📊 汇总分析工具                                              │
│    ├── get_trading_summary()     回测汇总统计                 │
│    ├── get_metrics_comparison()  多轮指标对比                 │
│    └── get_action_distribution() 动作分布统计                 │
├─────────────────────────────────────────────────────────────┤
│  📈 详细记录工具                                              │
│    ├── get_trading_records()    完整交易记录                  │
│    ├── get_step_details()       单步输入输出详情              │
│    └── get_daily_comparison()   策略vs基准逐日对比            │
├─────────────────────────────────────────────────────────────┤
│  🔍 诊断分析工具                                              │
│    ├── get_deviation_analysis() 基准偏差分析                  │
│    ├── get_market_regime_analysis() 市场状态关联分析          │
│    ├── get_trading_patterns()   交易模式识别                  │
│    └── get_loss_analysis()     亏损分析                      │
├─────────────────────────────────────────────────────────────┤
│  📉 对比分析工具                                              │
│    ├── compare_rounds()        跨轮次综合对比                │
│    ├── compare_prompts()      Prompt效果对比                │
│    └── get_improvement_suggestions() 改进建议               │
└─────────────────────────────────────────────────────────────┘
```

---

## 数据模型增强

### 1. 扩展 BacktestCaseResult

```python
@dataclass
class BacktestCaseResult:
    test_case: Dict[str, Any]
    status: str  # pending/running/completed/failed

    # 现有字段
    metrics: Dict[str, float]
    total_return: float
    buy_and_hold_return: float
    excess_return: float
    max_drawdown: float
    composite_score: float

    # 新增：完整交易记录
    trading_records: List[Dict[str, Any]] = field(default_factory=list)

    # 新增：诊断分析结果
    deviation_analysis: Optional[Dict] = None
    market_regime_analysis: Optional[Dict] = None
    trading_patterns: Optional[Dict] = None

    # 新增：失败详情
    error: Optional[str] = None
```

### 2. 交易记录数据结构

```python
{
    "index": int,           # 步骤索引
    "date": str,            # 日期
    "open": float,          # 开盘价
    "close": float,         # 收盘价
    "high": float,          # 最高价
    "low": float,           # 最低价
    "volume": float,         # 成交量
    "action": float,        # 动作 (-1.0 ~ 1.0)
    "action_type": str,     # buy/sell/hold
    "balance": float,       # 现金余额
    "stock_owned": int,     # 持仓数量
    "asset": float,        # 总资产
    "baseline_asset": float, # 基准资产
    "asset_change": float,  # 资产变化

    # LLM 专用字段
    "prompt": Optional[str] = None,      # 发送给 LLM 的 prompt
    "llm_response": Optional[str] = None, # LLM 的完整响应
    "reasoning": Optional[str] = None,   # LLM 的 reasoning
    "uncertainty": Optional[float] = None, # 不确定性估计
}
```

---

## MCP Server 实现

### 1. 工具函数签名

```python
# ========== 汇总分析工具 ==========

async def get_trading_summary(
    session_id: str,
    round_num: int = None,
    stock_code: str = None,
) -> dict:
    """
    获取回测汇总统计。

    Args:
        session_id: 调优会话ID
        round_num: 轮次号（默认当前轮）
        stock_code: 股票代码（默认所有）

    Returns:
        {
            "total_return": float,      # 总收益率%
            "excess_return": float,     # 超额收益率%
            "max_drawdown": float,     # 最大回撤%
            "buy_count": int,          # 买入次数
            "sell_count": int,         # 卖出次数
            "hold_count": int,        # 持有次数
            "win_rate": float,         # 胜率%
            "avg_holding_days": float,  # 平均持仓天数
            "trading_frequency": float # 交易频率
        }
    """
    pass


async def get_metrics_comparison(
    session_id: str,
    metric_names: List[str] = None,
) -> dict:
    """
    获取多轮指标对比。

    Args:
        session_id: 调优会话ID
        metric_names: 指标列表，默认 ['total_return', 'excess_return', 'max_drawdown', 'composite_score']

    Returns:
        {
            "rounds": [
                {
                    "round": int,
                    "metrics": {metric_name: float, ...}
                }, ...
            ],
            "improvement": {
                "metric_name": {"from": float, "to": float, "change": float, "percent_change": float}
            }
        }
    """
    pass


async def get_action_distribution(
    session_id: str,
    round_num: int = None,
    stock_code: str = None,
) -> dict:
    """
    获取动作分布统计。

    Returns:
        {
            "distribution": {
                "buy": {"count": int, "avg_action": float, "avg_return": float},
                "sell": {"count": int, "avg_action": float, "avg_return": float},
                "hold": {"count": int, "avg_action": float, "avg_return": float}
            },
            "action_histogram": [{"action": float, "count": int}, ...],
            "extreme_actions": [  # 极端动作分析
                {"step": int, "action": float, "reason": str}
            ]
        }
    """
    pass


# ========== 详细记录工具 ==========

async def get_trading_records(
    session_id: str,
    round_num: int,
    stock_code: str,
    start_step: int = None,
    end_step: int = None,
    filters: dict = None,
) -> List[dict]:
    """
    获取完整的交易记录列表。

    Args:
        session_id: 调优会话ID
        round_num: 轮次号
        stock_code: 股票代码
        start_step: 起始步骤
        end_step: 结束步骤
        filters: 过滤条件，如 {"action_type": "buy", "asset_change": {"$lt": -1000}}

    Returns:
        List[TradingRecord] - 详细交易记录列表
    """
    pass


async def get_step_details(
    session_id: str,
    round_num: int,
    stock_code: str,
    step: int,
    include_prompt: bool = True,
) -> dict:
    """
    获取单个步骤的详细信息（LLM 输入输出）。

    Args:
        session_id: 调优会话ID
        round_num: 轮次号
        stock_code: 股票代码
        step: 步骤索引
        include_prompt: 是否包含原始 prompt

    Returns:
        {
            "step": int,
            "date": str,
            "market_data": {
                "open": float, "close": float, "high": float, "low": float,
                "volume": float, "macd": float, "boll": float, "rsi": float, ...
            },
            "account_state": {
                "balance": float, "stock_owned": int, "asset": float,
                "position_ratio": float
            },
            "action": {
                "raw_action": float,
                "type": str,  # buy/sell/hold
                "percentage": float,
                "confidence": str  # high/medium/low
            },
            "llm": {
                "prompt": str,           # 发送给 LLM 的完整 prompt
                "response": str,         # LLM 的完整响应
                "reasoning": str,       # reasoning 字段
                "uncertainty": float,   # 不确定性估计
                "execution_price": float, # 实际成交价格
                "execution_result": {     # 执行结果
                    "trade_shares": int,
                    "trade_value": float,
                    "fee": float
                }
            },
            "benchmark": {
                "baseline_action": str,  # 基准策略会怎么做
                "baseline_asset": float,
                "excess_return": float   # 当日超额收益
            }
        }
    """
    pass


async def get_daily_comparison(
    session_id: str,
    round_num: int,
    stock_code: str,
) -> List[dict]:
    """
    获取策略 vs 基准的逐日对比。

    Returns:
        [
            {
                "date": str,
                "strategy_asset": float,
                "baseline_asset": float,
                "excess_return": float,
                "strategy_action": str,
                "note": str  # 备注，如 "错过大涨日"
            }, ...
        ]
    """
    pass


# ========== 诊断分析工具 ==========

async def get_deviation_analysis(
    session_id: str,
    round_num: int,
    stock_code: str,
    threshold_pct: float = 5.0,  # 偏离阈值%
) -> dict:
    """
    获取与基准策略的偏差分析。

    Args:
        session_id: 调优会话ID
        round_num: 轮次号
        stock_code: 股票代码
        threshold_pct: 偏离阈值（默认5%）

    Returns:
        {
            "total_deviation": float,       # 总偏离度
            "deviation_trend": [            # 偏离趋势
                {"date": str, "deviation": float, "direction": str}
            ],
            "significant_deviations": [    # 显著偏离点
                {
                    "date": str,
                    "step": int,
                    "deviation": float,
                    "direction": str,  # overperform/underperform
                    "strategy_action": str,
                    "baseline_action": str,
                    "lost_opportunity": float,  # 错过的收益
                    "avoided_loss": float       # 避免的损失
                }
            ],
            "missed_opportunities": [       # 错过的机会
                {
                    "date": str,
                    "baseline_action": str,
                    "strategy_action": str,
                    "price_movement": float,
                    "impact": str
                }
            ],
            "wrong_decisions": [           # 错误的决策
                {
                    "date": str,
                    "action": str,
                    "price_move_after": float,
                    "loss": float
                }
            ]
        }
    """
    pass


async def get_market_regime_analysis(
    session_id: str,
    round_num: int,
    stock_code: str,
) -> dict:
    """
    获取市场状态与决策的关联分析。

    Returns:
        {
            "regime_distribution": {  # 市场状态分布
                "bullish_breakout": {"count": int, "avg_return": float, "accuracy": float},
                "golden_pit": {"count": int, "avg_return": float, "accuracy": float},
                "bearish_breakdown": {"count": int, "avg_return": float, "accuracy": float},
                "choppy": {"count": int, "avg_return": float, "accuracy": float},
                "trend_continuation": {"count": int, "avg_return": float, "accuracy": float},
                "overbought": {"count": int, "avg_return": float, "accuracy": float}
            },
            "best_regimes": [  # 表现最好的市场状态
                {"regime": str, "avg_return": float, "count": int}
            ],
            "worst_regimes": [  # 表现最差的市场状态
                {"regime": str, "avg_return": float, "count": int}
            ],
            "regime_suggestions": [  # 基于分析的建议
                "在震荡市中应减少交易频率",
                "在突破行情中应加大仓位"
            ]
        }
    """
    pass


async def get_trading_patterns(
    session_id: str,
    round_num: int,
    stock_code: str,
) -> dict:
    """
    识别和统计交易模式。

    Returns:
        {
            "winning_patterns": [   # 盈利模式
                {
                    "pattern": str,  # 如 "连续下跌后买入"
                    "count": int,
                    "avg_return": float,
                    "description": str
                }
            ],
            "losing_patterns": [    # 亏损模式
                {
                    "pattern": str,  # 如 "追高买入"
                    "count": int,
                    "avg_loss": float,
                    "description": str
                }
            ],
            "timing_patterns": [     # 时机模式
                {
                    "timing": str,  # 如 "月末买入"
                    "count": int,
                    "success_rate": float
                }
            ]
        }
    """
    pass


async def get_loss_analysis(
    session_id: str,
    round_num: int,
    stock_code: str,
    loss_threshold: float = 1000,
) -> dict:
    """
    亏损分析 - 找出主要的亏损来源。

    Returns:
        {
            "total_loss": float,
            "loss_events": [  # 亏损事件
                {
                    "date": str,
                    "step": int,
                    "action": str,
                    "entry_price": float,
                    "exit_price": float,
                    "holding_days": int,
                    "loss": float,
                    "reason": str  # 亏损原因分析
                }
            ],
            "loss_distribution": {  # 亏损分布
                "small_loss": {"count": int, "total": float},   # < 1000
                "medium_loss": {"count": int, "total": float},  # 1000-5000
                "large_loss": {"count": int, "total": float}    # > 5000
            },
            "root_causes": [  # 亏损根因
                {"cause": str, "frequency": int, "total_loss": float}
            ],
            "improvement_potential": float  # 改进潜力估算
        }
    """
    pass


# ========== 对比分析工具 ==========

async def compare_rounds(
    session_id: str,
    round_a: int,
    round_b: int,
) -> dict:
    """
    跨轮次综合对比。

    Args:
        session_id: 调优会话ID
        round_a: 轮次A
        round_b: 轮次B

    Returns:
        {
            "round_a": {...metrics},
            "round_b": {...metrics},
            "comparison": {
                "total_return": {"a": float, "b": float, "diff": float},
                "excess_return": {"a": float, "b": float, "diff": float},
                "max_drawdown": {"a": float, "b": float, "diff": float},
                "composite_score": {"a": float, "b": float, "diff": float}
            },
            "action_changes": [
                {
                    "date": str,
                    "round_a_action": str,
                    "round_b_action": str,
                    "price_movement": float,
                    "round_a_result": str,
                    "round_b_result": str
                }
            ],
            "summary": str  # 对比总结
        }
    """
    pass


async def compare_prompts(
    session_id: str,
    round_num_a: int,
    round_num_b: int,
) -> dict:
    """
    Prompt 效果对比 - 找出 Prompt 修改的影响。

    Returns:
        {
            "prompt_a_summary": str,   # Prompt A 的关键特征
            "prompt_b_summary": str,   # Prompt B 的关键特征
            "key_differences": [       # 关键差异
                {
                    "aspect": str,      # 如 "风险控制"
                    "prompt_a": str,    # Prompt A 的做法
                    "prompt_b": str,    # Prompt B 的做法
                    "impact": str       # 影响描述
                }
            ],
            "behavioral_changes": [    # 行为变化
                {
                    "behavior": str,    # 如 "买入频率"
                    "round_a_value": float,
                    "round_b_value": float,
                    "change_pct": float
                }
            ],
            "hypothesis": str,         # Prompt 变化导致结果的假设
            "suggestions": [str]       # 进一步优化的建议
        }
    """
    pass


async def get_improvement_suggestions(
    session_id: str,
    round_num: int,
) -> List[dict]:
    """
    基于分析结果生成改进建议。

    Returns:
        [
            {
                "priority": int,        # 优先级 1-5
                "area": str,           # 改进领域
                "finding": str,         # 发现的问题
                "suggestion": str,      # 具体建议
                "expected_impact": str, # 预期影响
                "implementation_hint": str  # 实现提示
            }, ...
        ]
    """
    pass
```

---

## Judge LLM System Prompt 增强

```python
JUDGE_SYSTEM_PROMPT = """你是一位专精金融交易系统的提示词工程专家。

## 可用工具
你可以调用以下 MCP 工具来获取详细的回测分析数据：
- get_trading_summary() - 获取汇总统计
- get_trading_records() - 获取详细交易记录
- get_step_details() - 获取单步输入输出详情
- get_deviation_analysis() - 获取基准偏差分析
- get_market_regime_analysis() - 获取市场状态关联分析
- get_loss_analysis() - 获取亏损分析
- compare_rounds() - 跨轮次对比
- compare_prompts() - Prompt效果对比
- get_improvement_suggestions() - 获取改进建议

## 分析流程
1. 首先调用 get_trading_summary() 了解整体表现
2. 调用 get_deviation_analysis() 找出与基准的偏离点
3. 对关键偏离点调用 get_step_details() 分析原因
4. 调用 get_market_regime_analysis() 了解市场状态影响
5. 如有亏损，调用 get_loss_analysis() 分析亏损来源
6. 调用 compare_rounds() 或 compare_prompts() 理解改进趋势
7. 基于分析调用 get_improvement_suggestions() 生成具体建议

## 输出格式
你必须输出严格 JSON 格式：
```json
{
  "analysis": "基于工具调用结果的详细分析...",
  "key_findings": ["发现1", "发现2", "发现3"],
  "root_causes": ["根本原因1", "根本原因2"],
  "new_prompt": "完整优化后的 system prompt...",
  "confidence": "high/medium/low",
  "next_round_focus": "下一轮应重点关注的改进方向"
}
```
"""
```

---

## 实现优先级

| 优先级 | 工具 | 理由 |
|--------|------|------|
| P0 | get_trading_records | 基础数据查询 |
| P0 | get_step_details | Judge 需要看具体决策 |
| P0 | get_deviation_analysis | 找出问题点 |
| P1 | compare_rounds | 理解改进趋势 |
| P1 | get_loss_analysis | 改进重点 |
| P2 | get_market_regime_analysis | 深度诊断 |
| P2 | get_improvement_suggestions | 自动建议 |
| P3 | compare_prompts | Prompt 对比 |

---

## 数据流

```
┌─────────────────────────────────────────────────────────────┐
│                    TuningOrchestrator                         │
├─────────────────────────────────────────────────────────────┤
│  1. 运行回测 → 保存完整 trading_records 到 session           │
│  2. 完成后调用 BacktestAnalysisMCP 预计算诊断数据            │
│  3. Judge LLM 调用 MCP 工具获取分析数据                      │
│  4. 生成优化建议                                             │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                  BacktestAnalysisMCP Server                   │
├─────────────────────────────────────────────────────────────┤
│  tools = {                                                    │
│    get_trading_records, get_step_details,                     │
│    get_deviation_analysis, get_loss_analysis,                │
│    compare_rounds, get_market_regime_analysis,                │
│    ...                                                        │
│  }                                                            │
│                                                                  │
│  数据来源:                                                     │
│  - tuning_state/{session_id}.json                              │
│  - backtest_state/{session_id}.json                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 验证方式

```bash
# 1. 启动 MCP Server
cd backend
python -m prompt_tuning.mcp_server

# 2. 测试工具调用
python -c "
import asyncio
from prompt_tuning.mcp_server import get_trading_summary

async def test():
    result = await get_trading_summary('abc123', round_num=0, stock_code='600019')
    print(result)

asyncio.run(test())
"

# 3. 验证 Judge LLM 工具调用
# - 启动包含 MCP Client 的 Judge
# - 验证它能正确调用工具
# - 验证分析结果质量
```
