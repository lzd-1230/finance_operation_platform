"""
Unit tests for prompt_tuning.mcp_server.
"""

import pytest
import sys
import os

# 添加项目根目录到 sys.path (tests/prompt_tuning -> backend/tests -> backend -> project_root)
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ),
)

from backend.prompt_tuning import mcp_server
from backend.prompt_tuning.models import BacktestCaseResult, TuningRound, TuningSession


class _MgrStub:
    def __init__(self, sessions):
        self._sessions = {s.session_id: s for s in sessions}

    def get_session(self, session_id):
        return self._sessions.get(session_id)

    def list_all_sessions(self):
        return list(self._sessions.values())


class _StateMgrStub:
    def __init__(self, sessions):
        self._sessions = {s.session_id: s for s in sessions}

    def load_session(self, session_id):
        return self._sessions.get(session_id)


def _make_case(stock_code: str, score: float = 0.3):
    return BacktestCaseResult(
        test_case={"stock_code": stock_code, "label": "test"},
        status="completed",
        total_return=12.0,
        buy_and_hold_return=10.0,
        excess_return=2.0,
        max_drawdown=4.0,
        composite_score=score,
        metrics={"total_return": 12.0, "baseline_return": 10.0},
        detailed_metrics={"detail_available": True, "steps_total": 3},
        prompt_snapshot={"sha256": "hash-a", "full_prompt": "system prompt"},
        step_records=[
            {
                "step": 0,
                "date": "2024-01-01",
                "market_data": {"open": 10.0, "close": 10.1},
                "account_state": {"asset": 100.0, "baseline_asset": 100.0},
                "action": {"type": "hold", "raw_action": 0.0},
                "output": {"reasoning": "r0"},
                "relative_performance": {
                    "asset_gap": 0.0,
                    "asset_gap_pct": 0.0,
                    "is_underperform": False,
                },
            },
            {
                "step": 1,
                "date": "2024-01-02",
                "market_data": {"open": 10.2, "close": 10.0},
                "account_state": {"asset": 99.0, "baseline_asset": 101.0},
                "action": {"type": "sell", "raw_action": -0.3},
                "output": {"reasoning": "r1"},
                "relative_performance": {
                    "asset_gap": -2.0,
                    "asset_gap_pct": -1.98,
                    "is_underperform": True,
                },
            },
            {
                "step": 2,
                "date": "2024-01-03",
                "market_data": {"open": 9.8, "close": 10.5},
                "account_state": {"asset": 102.0, "baseline_asset": 103.0},
                "action": {"type": "buy", "raw_action": 0.6},
                "output": {"reasoning": "r2"},
                "relative_performance": {
                    "asset_gap": -1.0,
                    "asset_gap_pct": -0.97,
                    "is_underperform": True,
                },
            },
        ],
    )


def _patch_managers(
    monkeypatch,
    sessions=None,
    *,
    manager_sessions=None,
    state_sessions=None,
):
    if manager_sessions is None:
        manager_sessions = sessions if sessions is not None else []
    if state_sessions is None:
        state_sessions = sessions if sessions is not None else []
    mgr = _MgrStub(manager_sessions)
    state_mgr = _StateMgrStub(state_sessions)
    monkeypatch.setattr(mcp_server, "get_tuning_session_manager", lambda: mgr)
    monkeypatch.setattr(mcp_server, "get_tuning_state_manager", lambda: state_mgr)


def test_get_case_metrics(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
        best_score=0.3,
        best_round=0,
        best_prompt="system prompt",
    )
    _patch_managers(monkeypatch, [session])

    result = mcp_server.get_case_metrics("s1", round_num=0, stock_code="600019")
    assert result["case"]["stock_code"] == "600019"
    assert result["case"]["detail_available"] is True


def test_get_underperform_steps(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    result = mcp_server.get_underperform_steps("s1", round_num=0, stock_code="600019")
    assert result["first_underperform_step"] == 1
    assert result["worst_gap_step"] == 1
    assert len(result["underperform_segments"]) == 1


def test_get_step_details(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    result = mcp_server.get_step_details(
        "s1", round_num=0, stock_code="600019", step=1, include_prompt=True
    )
    assert result["step"] == 1
    assert result["llm"]["reasoning"] == "r1"
    assert result["llm"]["prompt"] == "system prompt"
    assert result["llm_input_full"]["source"] == "reconstructed"
    assert "system prompt" in result["llm_input_full"]["text"]


def test_compare_sessions_and_prompts(monkeypatch):
    current = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                avg_composite_score=0.3,
                backtest_results=[_make_case("600019", 0.3)],
            )
        ],
        best_score=0.3,
        best_round=0,
        best_prompt="prompt-a",
        created_at="2024-01-01T00:00:00",
        updated_at="2024-01-01T00:00:00",
    )
    better = TuningSession(
        session_id="s2",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                avg_composite_score=0.5,
                backtest_results=[_make_case("000001", 0.5)],
            )
        ],
        best_score=0.5,
        best_round=0,
        best_prompt="prompt-b",
        created_at="2024-01-02T00:00:00",
        updated_at="2024-01-02T00:00:00",
    )
    _patch_managers(monkeypatch, [current, better])

    result = mcp_server.compare_sessions_and_prompts("s1", round_num=0, top_k=2)
    assert result["global_rank"] == 2
    assert result["global_best"]["session_id"] == "s2"
    assert len(result["top_sessions"]) == 2


def test_step_detail_requires_existing_step(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    with pytest.raises(ValueError):
        mcp_server.get_step_details("s1", round_num=0, stock_code="600019", step=99)


def test_duplicate_stock_code_requires_case_index(monkeypatch):
    case_a = _make_case("601919")
    case_b = _make_case("601919")
    case_b.test_case["label"] = "alt"
    case_b.step_records[1]["output"]["reasoning"] = "r1-case-b"
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[case_a, case_b],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    with pytest.raises(ValueError, match="please provide case_index"):
        mcp_server.get_step_details("s1", round_num=0, stock_code="601919", step=1)


def test_duplicate_stock_code_can_select_by_case_index(monkeypatch):
    case_a = _make_case("601919")
    case_b = _make_case("601919")
    case_b.test_case["label"] = "alt"
    case_b.step_records[1]["output"]["reasoning"] = "r1-case-b"
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[case_a, case_b],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    result = mcp_server.get_step_details("s1", round_num=0, case_index=1, step=1)
    assert result["case_index"] == 1
    assert result["llm"]["reasoning"] == "r1-case-b"


def test_case_index_out_of_range(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("601919"), _make_case("601919")],
            )
        ],
    )
    _patch_managers(monkeypatch, [session])

    with pytest.raises(ValueError, match="case_index out of range"):
        mcp_server.get_step_details("s1", round_num=0, case_index=3, step=1)


def test_round_resolution_uses_state_when_manager_is_stale(monkeypatch):
    manager_session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
        current_round=0,
        updated_at="2026-02-24T20:49:59",
    )
    state_session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            ),
            TuningRound(
                round_number=1,
                status="completed",
                backtest_results=[_make_case("600020")],
            ),
        ],
        current_round=1,
        updated_at="2026-02-24T20:50:01",
    )
    _patch_managers(
        monkeypatch,
        manager_sessions=[manager_session],
        state_sessions=[state_session],
    )

    result = mcp_server.get_case_metrics("s1", round_num=1, stock_code="600020")
    assert result["round_num"] == 1
    assert result["case"]["stock_code"] == "600020"


def test_round_out_of_range_error_contains_diagnostics(monkeypatch):
    session = TuningSession(
        session_id="s1",
        rounds=[
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[_make_case("600019")],
            )
        ],
        current_round=0,
        updated_at="2026-02-24T20:50:01",
    )
    _patch_managers(monkeypatch, [session])

    with pytest.raises(ValueError) as exc:
        mcp_server.get_case_metrics("s1", round_num=2, stock_code="600019")

    message = str(exc.value)
    assert "Round out of range: 2" in message
    assert "available_rounds_count=" in message
    assert "current_round=" in message
    assert "source=" in message
