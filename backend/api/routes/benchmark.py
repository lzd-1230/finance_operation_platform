"""
Benchmark 基准评测集 API 路由。

支持批量跑多个 LLM 回测场景并聚合统计指标。
"""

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
    initial_balance: float = Field(default=100000, description="初始资金")


class BenchmarkRunRequest(BaseModel):
    """创建 benchmark run 请求"""
    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(description="Run 名称")
    description: str = Field(default="", description="描述")
    llm_profile_id: Optional[str] = Field(default=None, description="LLM 配置 ID")
    llm_model: str = Field(default="gpt-4o-mini", description="LLM 模型")
    llm_api_base: Optional[str] = Field(default=None, description="API Base URL")
    scenarios: List[ScenarioConfig] = Field(description="评测场景列表")
    system_prompt: Optional[str] = Field(default=None, description="自定义 system prompt")


@router.post("/run")
async def create_benchmark_run(request: BenchmarkRunRequest):
    """创建并启动 benchmark run。"""
    if not request.scenarios:
        raise HTTPException(status_code=400, detail="至少需要一个评测场景")

    manager = get_benchmark_manager()

    # 构建参数字典
    params = {
        "name": request.name,
        "description": request.description,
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
        summaries.append({
            "run_id": r.get("run_id"),
            "name": r.get("name"),
            "description": r.get("description", ""),
            "status": r.get("status"),
            "scenario_count": len(r.get("scenarios", [])),
            "completed_count": agg.get("completed_count"),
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
