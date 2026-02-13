"""
Unit tests for analysis handlers in prompt_tuning route.
"""

import asyncio
import importlib.util
import sys
import os

import pytest
from fastapi import HTTPException

# 添加项目根目录到 sys.path
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ),
)

if importlib.util.find_spec("torch") is None:
    pytest.skip(
        "torch is required to import api package in this environment",
        allow_module_level=True,
    )

from api.routes import prompt_tuning as prompt_tuning_routes


def test_analysis_case_metrics_handler(monkeypatch):
    monkeypatch.setattr(
        prompt_tuning_routes,
        "get_case_metrics",
        lambda session_id, round_num=None, stock_code=None: {
            "session_id": session_id,
            "round_num": round_num,
            "case": {"stock_code": stock_code or "600019"},
        },
    )
    result = asyncio.run(
        prompt_tuning_routes.analysis_case_metrics(
            "s1", round_num=0, stock_code="600019"
        )
    )
    assert result["session_id"] == "s1"
    assert result["case"]["stock_code"] == "600019"


def test_analysis_underperform_steps_handler(monkeypatch):
    monkeypatch.setattr(
        prompt_tuning_routes,
        "get_underperform_steps",
        lambda session_id, round_num=None, stock_code=None, min_consecutive=1: {
            "first_underperform_step": 8,
            "min_consecutive": min_consecutive,
        },
    )
    result = asyncio.run(
        prompt_tuning_routes.analysis_underperform_steps(
            "s1", round_num=0, stock_code="600019", min_consecutive=2
        )
    )
    assert result["first_underperform_step"] == 8
    assert result["min_consecutive"] == 2


def test_analysis_step_details_handler(monkeypatch):
    monkeypatch.setattr(
        prompt_tuning_routes,
        "get_step_details",
        lambda session_id,
        round_num=None,
        stock_code=None,
        step=0,
        include_prompt=True: {
            "session_id": session_id,
            "step": step,
            "llm": {"prompt": "x" if include_prompt else None},
        },
    )
    result = asyncio.run(
        prompt_tuning_routes.analysis_step_details(
            "s1", step=3, round_num=0, stock_code="600019", include_prompt=True
        )
    )
    assert result["step"] == 3
    assert result["llm"]["prompt"] == "x"


def test_analysis_compare_handler(monkeypatch):
    monkeypatch.setattr(
        prompt_tuning_routes,
        "compare_sessions_and_prompts",
        lambda session_id, round_num=None, top_k=5: {"global_rank": 1, "top_k": top_k},
    )
    result = asyncio.run(
        prompt_tuning_routes.analysis_compare("s1", round_num=0, top_k=3)
    )
    assert result["global_rank"] == 1
    assert result["top_k"] == 3


def test_analysis_error_mapping_not_found():
    with pytest.raises(HTTPException) as exc:
        prompt_tuning_routes._raise_mcp_error(ValueError("Session not found: s404"))
    assert exc.value.status_code == 404


def test_analysis_error_mapping_bad_request():
    with pytest.raises(HTTPException) as exc:
        prompt_tuning_routes._raise_mcp_error(ValueError("stock_code is required"))
    assert exc.value.status_code == 400
