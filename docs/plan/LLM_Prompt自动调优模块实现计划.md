# LLM System Prompt 自动调优模块 - 实现计划

## Context

当前系统已有完整的 LLM 回测功能（LLMAgent + BacktestSession）和基础 Prompt 调优模块（`backend/prompt_tuning/`）。但 Judge LLM 只能获取汇总指标，无法进行深度诊断分析。本计划使用 **FastMCP** 框架扩展 Judge 的分析能力，实现一套解耦的回测分析 MCP Server。

## 问题背景

**当前 Judge 能获取的信息**（汇总级别）：
- 每个测试用例的总收益、超额收益、最大回撤
- 每轮的平均评分
- 历史轮次的趋势数据

**Judge 缺失的诊断能力**：
1. 哪些 step 和基准策略偏差最多
2. 某个 step 的具体输入输出（LLM prompt、action、reasoning）
3. 当前 prompt 所有回测点的逐日/逐 step 表现
4. 历史 prompt 和当前 prompt 的综合对比
5. 市场状态与决策的关联分析
6. 买卖点选择的合理性分析

---

## 一、FastMCP 框架选型

### 为什么选 FastMCP

| 特性 | FastMCP | 传统 MCP 实现 |
|------|---------|---------------|
| 代码量 | 极少（装饰器） | 大量样板代码 |
| 类型安全 | Pydantic 自动 | 手动 JSON Schema |
| 异步支持 | 原生 | 需自行处理 |
| 工具注册 | 自动（装饰器） | 手动 |
| 学习成本 | 低 | 高 |

### FastMCP 示例

```python
from fastmcp import FastMCP
from pydantic import BaseModel

mcp = FastMCP("Backtest Analysis Server")

@mcp.tool
def get_trading_summary(session_id: str, round_num: int) -> dict:
    """获取回测汇总统计"""
    # 实现逻辑
    return {...}

@mcp.tool
async def get_step_details(session_id: str, step: int) -> dict:
    """获取单步输入输出详情"""
    return {...}

if __name__ == "__main__":
    mcp.run()
```

---

## 二、MCP Server 设计

### 文件结构

```
backend/
  prompt_tuning/
    __init__.py
    mcp_server.py              # FastMCP Server 主文件
    mcp_tools/                   # 工具模块
      __init__.py
      summary_tools.py          # 汇总分析工具
      detailed_tools.py         # 详细记录工具
      diagnostic_tools.py       # 诊断分析工具
      comparison_tools.py      # 对比分析工具
    data_enricher.py           # 数据增强器
```

### 工具分类

```
┌─────────────────────────────────────────────────────────────┐
│                 BacktestAnalysisMCPServer                      │
├─────────────────────────────────────────────────────────────┤
│  📊 汇总分析 (P0)                                             │
│    ├── get_trading_summary()                                 │
│    ├── get_metrics_comparison()                              │
│    └── get_action_distribution()                             │
├─────────────────────────────────────────────────────────────┤
│  📈 详细记录 (P0)                                            │
│    ├── get_trading_records()                                 │
│    ├── get_step_details()                                    │
│    └── get_daily_comparison()                                │
├─────────────────────────────────────────────────────────────┤
│  🔍 诊断分析 (P1)                                            │
│    ├── get_deviation_analysis()      # 基准偏差分析          │
│    ├── get_market_regime_analysis()  # 市场状态关联          │
│    ├── get_trading_patterns()        # 交易模式识别          │
│    └── get_loss_analysis()            # 亏损分析              │
├─────────────────────────────────────────────────────────────┤
│  📉 对比分析 (P1)                                            │
│    ├── compare_rounds()                                     │
│    └── compare_prompts()                                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 三、工具详细设计

### 3.1 数据模型增强

```python
# backend/prompt_tuning/models.py (扩展)

@dataclass
class TradingRecord:
    """单步交易记录"""
    index: int
    date: str
    open: float
    close: float
    high: float
    low: float
    volume: float
    action: float
    action_type: str  # buy/sell/hold
    balance: float
    stock_owned: int
    asset: float
    baseline_asset: float
    asset_change: float

    # LLM 专用
    prompt: Optional[str] = None
    llm_response: Optional[str] = None
    reasoning: Optional[str] = None
    uncertainty: Optional[float] = None


@dataclass
class DeviationPoint:
    """偏离基准的点"""
    date: str
    step: int
    deviation: float  # 偏离百分比
    direction: str  # overperform / underperform
    strategy_action: str
    baseline_action: str
    lost_opportunity: float  # 错过的收益
    avoided_loss: float  # 避免的损失


@dataclass
class MarketRegimeResult:
    """市场状态分析结果"""
    regime: str  # bullish_breakout / golden_pit / etc.
    count: int
    avg_return: float
    accuracy: float  # 正确率


@dataclass
class DiagnosticReport:
    """综合诊断报告"""
    session_id: str
    round_num: int
    stock_code: str

    # 汇总
    summary: dict

    # 偏差分析
    significant_deviations: List[DeviationPoint]
    total_deviation: float

    # 市场状态
    regime_results: List[MarketRegimeResult]
    best_regime: str
    worst_regime: str

    # 亏损分析
    loss_events: List[dict]
    root_causes: List[str]

    # 改进建议
    suggestions: List[str]
```

### 3.2 Pydantic 输入模型

```python
# backend/prompt_tuning/mcp_tools/models.py

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class TradingSummaryInput(BaseModel):
    """获取汇总统计的输入"""
    session_id: str = Field(..., description="调优会话ID")
    round_num: Optional[int] = Field(None, description="轮次号，默认当前轮")
    stock_code: Optional[str] = Field(None, description="股票代码，默认所有")


class StepDetailsInput(BaseModel):
    """获取单步详情的输入"""
    session_id: str
    round_num: int
    stock_code: str
    step: int
    include_prompt: bool = True


class DeviationAnalysisInput(BaseModel):
    """偏差分析的输入"""
    session_id: str
    round_num: int
    stock_code: str
    threshold_pct: float = Field(5.0, description="偏离阈值%")


class RoundComparisonInput(BaseModel):
    """轮次对比的输入"""
    session_id: str
    round_a: int
    round_b: int
```

---

## 四、核心实现

### 4.1 FastMCP Server (`mcp_server.py`)

```python
"""
FastMCP Server for Backtest Analysis.

提供 Judge LLM 所需的回测分析工具。
"""

import sys
import os
from contextlib import asynccontextmanager
from fastmcp import FastMCP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_tuning.models import TuningSession, TuningRound, BacktestCaseResult
from prompt_tuning.state_manager import get_tuning_state_manager
from prompt_tuning.data_enricher import enrich_backtest_result


# 创建 FastMCP 实例
mcp = FastMCP(
    name="BacktestAnalysisServer",
    description="提供回测分析工具，支持交易记录查询、诊断分析、对比分析"
)


# ========== 汇总分析工具 ==========

@mcp.tool
def get_trading_summary(
    session_id: str,
    round_num: int | None = None,
    stock_code: str | None = None,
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
            "buy_count": int,
            "sell_count": int,
            "hold_count": int,
            "win_rate": float,
            "trading_frequency": float
        }
    """
    session = _load_session(session_id)
    target_round = _get_target_round(session, round_num)

    if not target_round.backtest_results:
        return {"error": "No backtest results found"}

    # 聚合所有完成的回测结果
    completed = [
        r for r in target_round.backtest_results
        if r.status == "completed" and (not stock_code or r.test_case.get("stock_code") == stock_code)
    ]

    if not completed:
        return {"error": "No matching completed results"}

    # 计算汇总
    n = len(completed)
    total_return = sum(r.total_return for r in completed) / n
    excess_return = sum(r.excess_return for r in completed) / n
    max_drawdown = sum(r.max_drawdown for r in completed) / n

    return {
        "total_return": round(total_return, 2),
        "excess_return": round(excess_return, 2),
        "max_drawdown": round(max_drawdown, 2),
        "buy_count": sum(1 for r in completed),
        "sell_count": sum(1 for r in completed),
        "hold_count": sum(1 for r in completed),
        "win_rate": round(sum(1 for r in completed if r.total_return > 0) / n * 100, 2),
        "trading_frequency": round(n / len(completed), 2) if completed else 0,
    }


@mcp.tool
async def get_step_details(
    session_id: str,
    round_num: int,
    stock_code: str,
    step: int,
    include_prompt: bool = True,
) -> dict:
    """
    获取单个步骤的详细信息（LLM 输入输出）。

    Returns:
        {
            "step": int,
            "date": str,
            "market_data": {...},
            "account_state": {...},
            "action": {...},
            "llm": {...},
            "benchmark": {...}
        }
    """
    session = _load_session(session_id)
    result = _find_result(session, round_num, stock_code)

    if not result or not result.trading_records:
        return {"error": "Trading records not found"}

    if step >= len(result.trading_records):
        return {"error": f"Step {step} not found"}

    record = result.trading_records[step]

    return {
        "step": record.index,
        "date": record.date,
        "market_data": {
            "open": record.open,
            "close": record.close,
            "high": record.high,
            "low": record.low,
            "volume": record.volume,
        },
        "account_state": {
            "balance": record.balance,
            "stock_owned": record.stock_owned,
            "asset": record.asset,
            "position_ratio": round(record.stock_owned * record.close / record.asset, 2) if record.asset > 0 else 0,
        },
        "action": {
            "raw_action": record.action,
            "type": record.action_type,
            "percentage": round(abs(record.action) * 100, 1),
        },
        "llm": {
            "prompt": record.prompt if include_prompt else None,
            "reasoning": record.reasoning,
            "uncertainty": record.uncertainty,
        } if include_prompt else {},
        "benchmark": {
            "baseline_action": "buy" if record.asset < record.baseline_asset else "hold",
            "baseline_asset": record.baseline_asset,
            "excess_return": round((record.asset - record.baseline_asset) / record.baseline_asset * 100, 2),
        },
    }


@mcp.tool
def get_deviation_analysis(
    session_id: str,
    round_num: int,
    stock_code: str,
    threshold_pct: float = 5.0,
) -> dict:
    """
    获取与基准策略的偏差分析。

    Returns:
        {
            "total_deviation": float,
            "significant_deviations": [...],
            "missed_opportunities": [...],
            "wrong_decisions": [...]
        }
    """
    session = _load_session(session_id)
    result = _find_result(session, round_num, stock_code)

    if not result or not result.trading_records:
        return {"error": "Trading records not found"}

    deviations = []
    missed_opps = []
    wrong_decisions = []

    for record in result.trading_records:
        excess = (record.asset - record.baseline_asset) / record.baseline_asset * 100

        # 显著偏离
        if abs(excess) >= threshold_pct:
            deviations.append({
                "date": record.date,
                "step": record.index,
                "deviation": round(excess, 2),
                "direction": "overperform" if excess > 0 else "underperform",
                "strategy_action": record.action_type,
                "baseline_action": "buy" if excess < 0 else "hold",
            })

        # 错过的机会（基准盈利但策略亏损）
        if excess < -threshold_pct:
            missed_opps.append({
                "date": record.date,
                "baseline_action": "buy",
                "strategy_action": record.action_type,
                "impact": round(-excess, 2),
            })

    return {
        "total_deviation": round(sum(abs(d["deviation"]) for d in deviations) / len(deviations), 2) if deviations else 0,
        "significant_deviations": deviations[:20],  # 最多返回20个
        "missed_opportunities": missed_opps[:10],
        "wrong_decisions": wrong_decisions[:10],
    }


@mcp.tool
def compare_rounds(
    session_id: str,
    round_a: int,
    round_b: int,
) -> dict:
    """
    跨轮次综合对比。

    Returns:
        {
            "round_a_metrics": {...},
            "round_b_metrics": {...},
            "comparison": {...},
            "summary": str
        }
    """
    session = _load_session(session_id)

    round_a_data = _get_round_metrics(session, round_a)
    round_b_data = _get_round_metrics(session, round_b)

    if not round_a_data or not round_b_data:
        return {"error": "Round data not found"}

    comparison = {
        "total_return": {"a": round_a_data["total_return"], "b": round_b_data["total_return"], "diff": round(round_b_data["total_return"] - round_a_data["total_return"], 2)},
        "excess_return": {"a": round_a_data["excess_return"], "b": round_b_data["excess_return"], "diff": round(round_b_data["excess_return"] - round_a_data["excess_return"], 2)},
        "max_drawdown": {"a": round_a_data["max_drawdown"], "b": round_b_data["max_drawdown"], "diff": round(round_a_data["max_drawdown"] - round_b_data["max_drawdown"], 2)},
    }

    summary = f"第{round_b+1}轮相比第{round_a+1}轮："
    if comparison["excess_return"]["diff"] > 0:
        summary += f"超额收益提升{comparison['excess_return']['diff']}%"
    else:
        summary += f"超额收益下降{abs(comparison['excess_return']['diff'])}%"

    return {
        "round_a_metrics": round_a_data,
        "round_b_metrics": round_b_data,
        "comparison": comparison,
        "summary": summary,
    }


# ========== 辅助函数 ==========

def _load_session(session_id: str) -> TuningSession:
    """加载会话"""
    state_mgr = get_tuning_state_manager()
    session = state_mgr.load_session(session_id)
    if not session:
        raise ValueError(f"Session not found: {session_id}")
    return session


def _get_target_round(session: TuningSession, round_num: int | None) -> TuningRound:
    """获取目标轮次"""
    if round_num is None:
        round_num = session.current_round
    if round_num >= len(session.rounds):
        raise ValueError(f"Round {round_num} not found")
    return session.rounds[round_num]


def _find_result(session: TuningSession, round_num: int, stock_code: str) -> BacktestCaseResult | None:
    """查找指定轮次和股票的结果"""
    round_data = _get_target_round(session, round_num)
    for r in round_data.backtest_results:
        if r.test_case.get("stock_code") == stock_code:
            return r
    return None


def _get_round_metrics(session: TuningSession, round_num: int) -> dict:
    """获取轮次汇总指标"""
    round_data = _get_target_round(session, round_num)
    completed = [r for r in round_data.backtest_results if r.status == "completed"]
    if not completed:
        return {}
    return {
        "total_return": sum(r.total_return for r in completed) / len(completed),
        "excess_return": sum(r.excess_return for r in completed) / len(completed),
        "max_drawdown": sum(r.max_drawdown for r in completed) / len(completed),
    }


# 运行服务器
if __name__ == "__main__":
    mcp.run()
```

### 4.2 数据增强器 (`data_enricher.py`)

```python
"""
数据增强器 - 为回测结果补充诊断信息。

在回测完成后调用，生成：
- 偏离分析
- 市场状态关联
- 交易模式识别
"""

from typing import Optional
from dataclasses import dataclass

from .models import TradingRecord, DeviationPoint, MarketRegimeResult


@dataclass
class EnrichmentResult:
    """增强结果"""
    deviation_points: list[DeviationPoint]
    market_regime_results: list[MarketRegimeResult]
    trading_patterns: list[dict]
    loss_events: list[dict]
    root_causes: list[str]


def enrich_backtest_result(
    trading_records: list[TradingRecord],
    baseline_records: list[dict] = None,
) -> EnrichmentResult:
    """
    增强回测结果，添加诊断信息。

    Args:
        trading_records: 交易记录列表
        baseline_records: 基准记录（可选）

    Returns:
        EnrichmentResult - 包含所有诊断信息
    """
    # 1. 计算偏离点
    deviations = _analyze_deviations(trading_records, baseline_records)

    # 2. 分析市场状态
    regimes = _analyze_market_regimes(trading_records)

    # 3. 识别交易模式
    patterns = _identify_trading_patterns(trading_records)

    # 4. 分析亏损事件
    losses = _analyze_losses(trading_records)

    # 5. 根因分析
    causes = _analyze_root_causes(deviations, losses, patterns)

    return EnrichmentResult(
        deviation_points=deviations,
        market_regime_results=regimes,
        trading_patterns=patterns,
        loss_events=losses,
        root_causes=causes,
    )


def _analyze_deviations(records: list[TradingRecord], baseline: list[dict]) -> list[DeviationPoint]:
    """分析与基准的偏离"""
    deviations = []
    for record in records:
        if not baseline:
            continue

        baseline_asset = baseline[record.index]["asset"]
        excess = (record.asset - baseline_asset) / baseline_asset * 100

        deviations.append(DeviationPoint(
            date=record.date,
            step=record.index,
            deviation=excess,
            direction="overperform" if excess > 0 else "underperform",
            strategy_action=record.action_type,
            baseline_action="buy" if excess < 0 else "hold",
            lost_opportunity=max(0, -excess) if excess < 0 else 0,
            avoided_loss=max(0, excess) if excess > 0 else 0,
        ))

    return deviations


def _analyze_market_regimes(records: list[TradingRecord]) -> list[MarketRegimeResult]:
    """分析各市场状态的表现"""
    # 简化实现：基于价格趋势判断市场状态
    results = {}

    for i, record in enumerate(records[1:], 1):
        prev = records[i - 1]
        trend = (record.close - prev.close) / prev.close * 100
        volatility = (record.high - record.low) / prev.close * 100

        # 简化市场状态分类
        if trend > 2 and volatility < 3:
            regime = "bullish_breakout"
        elif trend < -2 and volatility < 3:
            regime = "bearish_breakdown"
        elif volatility > 5:
            regime = "choppy"
        elif trend > 0:
            regime = "trend_continuation"
        else:
            regime = "hold"

        if regime not in results:
            results[regime] = {"count": 0, "returns": [], "correct": 0}

        results[regime]["count"] += 1
        results[regime]["returns"].append(record.asset_change)
        if record.asset_change > 0:
            results[regime]["correct"] += 1

    output = []
    for regime, data in results.items():
        output.append(MarketRegimeResult(
            regime=regime,
            count=data["count"],
            avg_return=sum(data["returns"]) / data["count"],
            accuracy=data["correct"] / data["count"],
        ))

    return output


def _identify_trading_patterns(records: list[TradingRecord]) -> list[dict]:
    """识别交易模式"""
    patterns = []

    # 连续亏损模式
    consecutive_losses = 0
    for r in records:
        if r.asset_change < 0:
            consecutive_losses += 1
        else:
            if consecutive_losses >= 3:
                patterns.append({
                    "type": "consecutive_losses",
                    "count": consecutive_losses,
                    "description": f"连续{consecutive_losses}天亏损",
                })
            consecutive_losses = 0

    # 追高模式
    for i in range(1, len(records)):
        if records[i].action_type == "buy":
            if records[i].close > records[i-1].close:
                price_increase = (records[i].close - records[i-1].close) / records[i-1].close * 100
                if price_increase > 3:
                    patterns.append({
                        "type": "chase_high",
                        "date": records[i].date,
                        "description": f"追高买入，涨幅{price_increase:.1f}%",
                    })

    return patterns


def _analyze_losses(records: list[TradingRecord]) -> list[dict]:
    """分析亏损事件"""
    losses = []

    for r in records:
        if r.asset_change < 0:
            loss = -r.asset_change
            losses.append({
                "date": r.date,
                "step": r.index,
                "action": r.action_type,
                "loss": loss,
                "reason": _classify_loss_reason(r, loss),
            })

    return sorted(losses, key=lambda x: x["loss"], reverse=True)[:10]


def _analyze_root_causes(deviations: list, losses: list, patterns: list) -> list[str]:
    """根因分析"""
    causes = []

    # 基于数据生成根因
    avg_deviation = sum(abs(d.deviation) for d in deviations) / len(deviations) if deviations else 0
    if avg_deviation > 5:
        causes.append(f"与基准策略平均偏离{avg_deviation:.1f}%，建议加强基准跟随")

    large_losses = [l for l in losses if l["loss"] > 1000]
    if len(large_losses) > 3:
        causes.append(f"存在{len(large_losses)}次大幅亏损，建议加强止损规则")

    chase_highs = [p for p in patterns if p["type"] == "chase_high"]
    if len(chase_highs) > 2:
        causes.append(f"存在{len(chase_highs)}次追高行为，建议减少追涨")

    return causes
```

---

## 五、编排器集成

### 5.1 修改 `orchestrator.py`

```python
# 在回测完成后调用数据增强
async def _run_single_backtest(self, test_case: dict, system_prompt: str) -> dict:
    # ... 现有回测逻辑 ...

    # 新增：增强回测结果
    if backtest_result["success"]:
        result = BacktestCaseResult(...)
        result.trading_records = self._build_trading_records(backtest_result)
        result.deviation_analysis = enrich_backtest_result(result.trading_records)
```

### 5.2 Judge LLM 集成

```python
# judge.py - 增强的 Judge System Prompt

JUDGE_SYSTEM_PROMPT = """你是一位专精金融交易系统的提示词工程专家。

## 可用工具
你可以调用 MCP 工具来获取详细的回测分析数据：
- get_trading_summary() - 获取汇总统计
- get_step_details() - 获取单步输入输出详情
- get_deviation_analysis() - 获取基准偏差分析
- compare_rounds() - 跨轮次对比
- get_loss_analysis() - 获取亏损分析

## 分析流程
1. 首先调用 get_trading_summary() 了解整体表现
2. 对关键问题调用 get_deviation_analysis() 找出偏离点
3. 对关键偏离点调用 get_step_details() 分析原因
4. 调用 compare_rounds() 理解改进趋势
5. 基于分析生成具体改进建议

## 输出格式
```json
{
  "analysis": "基于工具调用结果的详细分析...",
  "key_findings": ["发现1", "发现2", "发现3"],
  "root_causes": ["根本原因1", "根本原因2"],
  "new_prompt": "完整优化后的 system prompt...",
  "confidence": "high/medium/low"
}
```
"""
```

---

## 六、验证方式

```bash
# 1. 启动 MCP Server
cd backend
python -m prompt_tuning.mcp_server

# 2. 测试工具调用（独立脚本）
python -c "
import asyncio
from prompt_tuning.mcp_server import get_trading_summary, get_deviation_analysis

async def test():
    result = await get_deviation_analysis('abc123', round_num=0, stock_code='600019')
    print(result)

asyncio.run(test())
"

# 3. 端到端测试
# - 启动调优会话
# - 验证 Judge 能正确调用 MCP 工具
# - 验证分析结果质量
```

---

## 七、实现优先级

| 优先级 | 工具 | 理由 |
|--------|------|------|
| P0 | get_trading_summary | 基础汇总 |
| P0 | get_step_details | Judge 需要看具体决策 |
| P0 | get_deviation_analysis | 找出问题点 |
| P1 | compare_rounds | 理解改进趋势 |
| P1 | data_enricher | 为所有工具提供数据 |
| P2 | get_market_regime_analysis | 深度诊断 |
| P2 | get_loss_analysis | 改进重点 |

---

## 八、文件清单

```
backend/prompt_tuning/
  __init__.py
  models.py                    # 已存在，扩展数据模型
  mcp_server.py                # FastMCP Server
  mcp_tools/
    __init__.py
    summary_tools.py           # 汇总分析工具
    detailed_tools.py          # 详细记录工具
    diagnostic_tools.py        # 诊断分析工具
    comparison_tools.py         # 对比分析工具
  data_enricher.py            # 数据增强器
  judge.py                    # 已存在，扩展 System Prompt
  orchestrator.py              # 已存在，集成数据增强
```

---

## 九、依赖

```txt
# backend/requirements.txt 或 pyproject.toml
fastmcp>=0.2.0
pydantic>=2.0
```

---

## 创建时间

2026-02-10
