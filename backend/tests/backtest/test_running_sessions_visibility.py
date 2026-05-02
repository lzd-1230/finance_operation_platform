"""Regression tests for running-session visibility in async backtest API."""

import asyncio
from types import SimpleNamespace

from api.routes import backtest as backtest_routes
from backtest.session import BacktestStatus


class _ManagerStub:
    def __init__(self, sessions=None):
        sessions = sessions or []
        self._sessions = {s.session_id: s for s in sessions}
        self.start_calls = []
        self.created_session = None
        self.completed = []

    def create_session(self, config):
        session = SimpleNamespace(
            session_id="sess-llm",
            total_steps=0,
            status=BacktestStatus.PENDING,
            agent_type=config.get("agent_type", "ppo"),
        )
        self._sessions[session.session_id] = session
        self.created_session = session
        return session

    def start_session(self, session_id):
        session = self._sessions[session_id]
        session.status = BacktestStatus.RUNNING
        self.start_calls.append(session_id)
        return True

    def complete_session(self, session_id, result=None, error=None):
        self.completed.append((session_id, result, error))


class _StateManagerStub:
    def __init__(self, running_states, raw_states=None):
        self._running_states = list(running_states)
        self._raw_states = dict(raw_states or {})
        self.cleanup_calls = []

    def cleanup_stale_running_states(self, max_stale_seconds=3600):
        self.cleanup_calls.append(max_stale_seconds)
        return 0

    def list_running_states(self, verify_process=False):
        return list(self._running_states)

    def load_raw_state(self, session_id):
        return self._raw_states.get(session_id)


def _make_memory_session(session_id, status):
    return SimpleNamespace(
        session_id=session_id,
        status=status,
        agent_type="llm",
        progress_percent=12.5,
        current_step=3,
        total_steps=24,
        current_date="2026-02-09",
        elapsed_time=1.2,
        step_time_ms=8.5,
        avg_step_time_ms=9.2,
        config={"stock_code": "518880"},  # 添加 config 属性
    )


def _make_persisted_state(session_id):
    return SimpleNamespace(
        session_id=session_id,
        status="running",
        agent_type="llm",
        progress_percent=20.0,
        current_step=4,
        total_steps=20,
        current_date="2026-02-09",
        elapsed_time=2.5,
        step_time_ms=11.3,
        avg_step_time_ms=10.1,
        config={"stock_code": "518880"},
        latest_step_data=None,
    )


def _make_raw_state(status="running", **kwargs):
    base = {"status": status}
    base.update(kwargs)
    return base


def test_list_running_backtests_keeps_persisted_when_memory_is_pending(monkeypatch):
    manager = _ManagerStub([_make_memory_session("s-pending", BacktestStatus.PENDING)])
    state_manager = _StateManagerStub([_make_persisted_state("s-pending")])

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)

    result = asyncio.run(backtest_routes.list_running_backtests())

    assert result["total_count"] == 1
    assert result["running"][0]["session_id"] == "s-pending"
    assert result["running"][0]["source"] == "persisted"
    assert result["running"][0]["step_time_ms"] == 11.3
    assert result["running"][0]["avg_step_time_ms"] == 10.1


def test_list_running_backtests_deduplicates_running_memory_vs_persisted(monkeypatch):
    manager = _ManagerStub([_make_memory_session("s-running", BacktestStatus.RUNNING)])
    state_manager = _StateManagerStub([_make_persisted_state("s-running")])

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)

    result = asyncio.run(backtest_routes.list_running_backtests())

    assert result["total_count"] == 1
    assert result["running"][0]["session_id"] == "s-running"
    assert result["running"][0]["source"] == "memory"
    assert result["running"][0]["step_time_ms"] == 8.5
    assert result["running"][0]["avg_step_time_ms"] == 9.2


def test_list_running_backtests_excludes_memory_when_raw_is_terminal(monkeypatch):
    manager = _ManagerStub([_make_memory_session("s-terminal", BacktestStatus.RUNNING)])
    state_manager = _StateManagerStub(
        [],
        raw_states={"s-terminal": _make_raw_state("completed", current_step=489, total_steps=489)},
    )

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)

    result = asyncio.run(backtest_routes.list_running_backtests())

    assert result["total_count"] == 0
    assert result["running"] == []
    assert manager._sessions["s-terminal"].status == BacktestStatus.COMPLETED


def test_list_running_backtests_reconciles_memory_progress_from_raw_state(monkeypatch):
    memory_session = _make_memory_session("s-stale", BacktestStatus.RUNNING)
    memory_session.current_step = 0
    memory_session.total_steps = 0
    memory_session.progress_percent = 0.0
    memory_session.current_date = ""
    memory_session.elapsed_time = 0.0
    memory_session.step_time_ms = 0.0
    memory_session.avg_step_time_ms = 0.0
    manager = _ManagerStub([memory_session])
    state_manager = _StateManagerStub(
        [],
        raw_states={
            "s-stale": _make_raw_state(
                "running",
                current_step=123,
                total_steps=489,
                progress_percent=25.2,
                current_date="2026-02-01",
                elapsed_time=87.6,
                step_time_ms=1234.5,
                avg_step_time_ms=678.9,
            )
        },
    )

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)

    result = asyncio.run(backtest_routes.list_running_backtests())

    assert result["total_count"] == 1
    running = result["running"][0]
    assert running["session_id"] == "s-stale"
    assert running["current_step"] == 123
    assert running["total_steps"] == 489
    assert running["progress_percent"] == 25.2
    assert running["current_date"] == "2026-02-01"
    assert running["step_time_ms"] == 1234.5
    assert running["avg_step_time_ms"] == 678.9


def test_start_async_llm_marks_session_running_immediately(monkeypatch):
    manager = _ManagerStub()

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(
        backtest_routes,
        "get_llm_config_dict",
        lambda profile_id=None, custom_system_prompt=None: {"api_key": "k"},
    )
    monkeypatch.setattr(backtest_routes, "start_llm_backtest_process", lambda session_id, config: True)

    request = backtest_routes.RangeBacktestRequest(
        stock_code="518880",
        agent_type="llm",
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    result = asyncio.run(backtest_routes.start_async_backtest(request))

    assert result["status"] == "started"
    assert result["session_id"] == "sess-llm"
    assert manager.start_calls == ["sess-llm"]
    assert manager.created_session.status == BacktestStatus.RUNNING
