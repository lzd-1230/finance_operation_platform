"""Benchmark 基准评测集 API 路由。"""

import os
import sys
from typing import Optional, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmark.manager import get_benchmark_manager

router = APIRouter()


class ScenarioConfig(BaseModel):
    """单个评测场景配置"""
    name: str = Field(description="场景名称")
    stock_code: str = Field(description="股票代码")
    start_date: str = Field(description="开始日期 YYYY-MM-DD")
    end_date: str = Field(description="结束日期 YYYY-MM-DD")
    regime: Optional[str] = Field(default=None, description="行情类型")
    purpose: Optional[str] = Field(default=None, description="评测目的")
    initial_balance: float = Field(default=100000, description="初始资金")
    initial_stock_owned: int = Field(default=0, description="初始持股")
    dataset: str = Field(default="raw", description="数据集")
    seq_length: Optional[int] = Field(default=None, description="序列长度")


class BenchmarkRunRequest(BaseModel):
    """创建 benchmark run 请求"""
    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(description="Run 名称")
    description: str = Field(default="", description="描述")
    agent_type: str = Field(default="llm", description="llm 或 ppo")
    model_path: Optional[str] = Field(default=None, description="PPO checkpoint 路径")
    deterministic: bool = Field(default=True, description="PPO 是否使用确定性策略")
    uncertainty_enabled: bool = Field(default=False, description="PPO 是否启用不确定性")
    dataset: str = Field(default="raw", description="默认数据集")
    seq_length: int = Field(default=60, description="默认序列长度")
    initial_balance: float = Field(default=100000, description="默认初始资金")
    initial_stock_owned: int = Field(default=0, description="默认初始持股")
    llm_profile_id: Optional[str] = Field(default=None, description="LLM 配置 ID")
    llm_model: str = Field(default="gpt-4o-mini", description="LLM 模型")
    llm_api_base: Optional[str] = Field(default=None, description="API Base URL")
    scenarios: List[ScenarioConfig] = Field(description="评测场景列表")
    system_prompt: Optional[str] = Field(default=None, description="自定义 system prompt")


COSCO_601919_REGIME_PRESET = {
    "benchmark_id": "cosco_601919_regime_v1",
    "name": "中远海控 PPO 多行情 Benchmark",
    "description": "覆盖强上涨、强下跌、宽幅震荡和近期行情，用于识别满仓硬扛、无效动作和方向头失效。",
    "stock_code": "601919",
    "stock_name": "中远海控",
    "runtime_defaults": {
        "dataset": "raw",
        "seq_length": 60,
        "initial_balance": 100000,
        "initial_stock_owned": 0,
        "deterministic": True,
        "uncertainty_enabled": False,
    },
    "scenarios": [
        {
            "name": "up_long_2020_2021",
            "stock_code": "601919",
            "regime": "strong_up",
            "purpose": "历史主升浪，检验能否吃到大趋势",
            "start_date": "2020-09-25",
            "end_date": "2021-06-28",
        },
        {
            "name": "up_mid_2024_h1",
            "stock_code": "601919",
            "regime": "strong_up",
            "purpose": "近年快速上涨，检验追涨/持仓能力",
            "start_date": "2024-01-16",
            "end_date": "2024-06-04",
        },
        {
            "name": "up_recent_2024_2025",
            "stock_code": "601919",
            "regime": "strong_up",
            "purpose": "近年波动上行，检验回撤中持有能力",
            "start_date": "2024-09-03",
            "end_date": "2025-06-06",
        },
        {
            "name": "down_crash_2021",
            "stock_code": "601919",
            "regime": "strong_down",
            "purpose": "暴跌段，检验止损/空仓防守",
            "start_date": "2021-07-12",
            "end_date": "2021-11-23",
        },
        {
            "name": "down_long_2022",
            "stock_code": "601919",
            "regime": "strong_down",
            "purpose": "长下跌段，检验持续防守",
            "start_date": "2022-01-27",
            "end_date": "2022-10-28",
        },
        {
            "name": "down_recent_2024_q3",
            "stock_code": "601919",
            "regime": "strong_down",
            "purpose": "近年快速回撤，检验不硬扛",
            "start_date": "2024-06-06",
            "end_date": "2024-08-29",
        },
        {
            "name": "range_highvol_2024",
            "stock_code": "601919",
            "regime": "range_high_vol",
            "purpose": "宽幅震荡，检验过度交易和回撤控制",
            "start_date": "2024-05-15",
            "end_date": "2024-11-08",
        },
        {
            "name": "range_2023_2024",
            "stock_code": "601919",
            "regime": "range_mid_vol",
            "purpose": "中波动横盘，检验择时质量",
            "start_date": "2023-06-02",
            "end_date": "2024-02-29",
        },
        {
            "name": "range_lowvol_2025",
            "stock_code": "601919",
            "regime": "range_low_vol",
            "purpose": "低收益横盘，检验少交易/成本控制",
            "start_date": "2025-04-11",
            "end_date": "2025-10-09",
        },
        {
            "name": "recent_live_2026",
            "stock_code": "601919",
            "regime": "recent_down",
            "purpose": "贴近当前分布的小跌段，检验近期泛化",
            "start_date": "2026-02-03",
            "end_date": "2026-05-11",
        },
    ],
}


@router.get("/presets/cosco-601919-regime-v1")
async def get_cosco_601919_regime_preset():
    """获取中远海控多行情 PPO benchmark 预设。"""
    return COSCO_601919_REGIME_PRESET


@router.post("/run")
async def create_benchmark_run(request: BenchmarkRunRequest):
    """创建并启动 benchmark run。"""
    if not request.scenarios:
        raise HTTPException(status_code=400, detail="至少需要一个评测场景")
    agent_type = (request.agent_type or "llm").lower()
    if agent_type not in ("llm", "ppo"):
        raise HTTPException(status_code=400, detail="agent_type must be llm or ppo")
    if agent_type == "ppo" and not request.model_path:
        raise HTTPException(status_code=400, detail="PPO benchmark requires model_path")

    manager = get_benchmark_manager()

    # 构建参数字典
    params = {
        "name": request.name,
        "description": request.description,
        "agent_type": agent_type,
        "model_path": request.model_path,
        "runtime_defaults": {
            "dataset": request.dataset,
            "seq_length": request.seq_length,
            "initial_balance": request.initial_balance,
            "initial_stock_owned": request.initial_stock_owned,
            "deterministic": request.deterministic,
            "uncertainty_enabled": request.uncertainty_enabled,
        },
        "llm_profile_id": request.llm_profile_id,
        "llm_model": request.llm_model,
        "llm_api_base": request.llm_api_base,
        "system_prompt": request.system_prompt,
        "scenarios": [s.model_dump() for s in request.scenarios],
    }

    run_data = manager.create_run(params)
    manager.start_run(run_data["run_id"])

    return {
        "run_id": run_data["run_id"],
        "status": run_data["status"],
        "scenario_count": len(request.scenarios),
        "message": f"Benchmark run '{request.name}' created and started",
    }


@router.get("/runs")
async def list_benchmark_runs():
    """列出所有 benchmark runs。"""
    manager = get_benchmark_manager()
    runs = manager.list_runs()
    # 返回摘要
    summaries = []
    for r in runs:
        agg = r.get("aggregated") or {}
        results = r.get("results") or []
        completed_count = agg.get("completed_count")
        if completed_count is None:
            completed_count = sum(1 for item in results if item.get("status") == "completed")
        summaries.append({
            "run_id": r.get("run_id"),
            "name": r.get("name"),
            "description": r.get("description", ""),
            "agent_type": (r.get("config") or {}).get("agent_type", "llm"),
            "status": r.get("status"),
            "scenario_count": len(r.get("scenarios", [])),
            "completed_count": completed_count,
            "current_scenario_name": r.get("current_scenario_name"),
            "avg_excess_return": agg.get("avg_excess_return"),
            "avg_max_drawdown": agg.get("avg_max_drawdown"),
            "created_at": r.get("created_at"),
            "completed_at": r.get("completed_at"),
            "error": r.get("error"),
        })
    return summaries


@router.get("/runs/{run_id}")
async def get_benchmark_run(run_id: str):
    """获取 benchmark run 详情。"""
    manager = get_benchmark_manager()
    run_data = manager.get_run(run_id)
    if not run_data:
        raise HTTPException(status_code=404, detail=f"Benchmark run not found: {run_id}")
    return run_data
