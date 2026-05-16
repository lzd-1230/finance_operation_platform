"""规则策略回测 API 路由"""

import os
import sys

from fastapi import APIRouter, HTTPException

# 确保 backend 目录在 sys.path 中
_backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from rule_backtest.schemas import BacktestRequest, BacktestResult
from rule_backtest.backtest_engine import BacktestOrchestrator
from rule_backtest.strategy_templates import STRATEGY_TEMPLATES

router = APIRouter()

orchestrator = BacktestOrchestrator()


def _schema_to_list(param_schema):
    """Convert internal dict schema into frontend-friendly list items."""
    if isinstance(param_schema, list):
        return param_schema
    if not isinstance(param_schema, dict):
        return []
    fields = []
    for name, meta in param_schema.items():
        if isinstance(meta, dict):
            fields.append({"name": name, **meta})
        else:
            fields.append({"name": name, "type": "float", "default": meta})
    return fields


def _template_payload(template_id: str, strategy):
    schema = _schema_to_list(strategy.param_schema)
    return {
        "template_id": template_id,
        "name": strategy.name,
        "description": strategy.description,
        "param_schema": schema,
        "defaults": strategy.get_param_defaults(),
        "param_presets": getattr(strategy, "param_presets", []),
    }


@router.get("/templates", summary="获取策略模板列表")
async def list_templates():
    """返回所有可用的策略模板"""
    templates = []
    for tid, strategy in STRATEGY_TEMPLATES.items():
        templates.append(_template_payload(tid, strategy))
    return {"templates": templates}


@router.get("/templates/{template_id}", summary="获取策略模板详情")
async def get_template(template_id: str):
    """返回指定策略模板的详细信息"""
    if template_id not in STRATEGY_TEMPLATES:
        raise HTTPException(status_code=404, detail=f"模板不存在: {template_id}")

    strategy = STRATEGY_TEMPLATES[template_id]
    return _template_payload(template_id, strategy)


@router.post("/run", summary="运行规则策略回测")
async def run_backtest(request: BacktestRequest) -> BacktestResult:
    """
    运行规则策略回测。

    支持模板策略（template_id）和自定义参数。
    """
    result = orchestrator.run(request)

    if result.status == "error":
        raise HTTPException(status_code=400, detail={"warnings": result.warnings})

    return result
