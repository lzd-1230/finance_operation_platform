"""Regression tests for subprocess cleanup during delete/cancel-and-delete."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from starlette.requests import Request

from api.routes import backtest as backtest_routes


def _build_request() -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/backtest/session/cancel-and-delete",
        "raw_path": b"/api/backtest/session/cancel-and-delete",
        "query_string": b"",
        "headers": [
            (b"user-agent", b"pytest"),
            (b"referer", b"http://localhost/test"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "scheme": "http",
        "root_path": "",
    }
    return Request(scope)


class _ManagerStub:
    def __init__(self, session):
        self._session = session
        self.deleted = False

    def get_session(self, session_id: str):
        return self._session

    def restore_session_from_file(self, session_id: str):
        return self._session

    def delete_session(self, session_id: str):
        self.deleted = True
        return True


class _StateManagerStub:
    def __init__(self, state_file: Path, raw_state: dict):
        self._state_file = state_file
        self._raw_state = raw_state

    def load_raw_state(self, session_id: str):
        return dict(self._raw_state)

    def get_state_file_path(self, session_id: str):
        return self._state_file

    def _get_state_file_path(self, session_id: str, agent_type: str):
        return self._state_file

    def delete_state(self, session_id: str):
        if self._state_file.exists():
            self._state_file.unlink()
            return True
        return False


def test_delete_artifacts_stops_process_before_file_cleanup(tmp_path, monkeypatch):
    state_file = tmp_path / "session.json"
    state_file.write_text('{"status": "running"}', encoding="utf-8")
    session = SimpleNamespace(pid=12345, process_type="subprocess")
    manager = _ManagerStub(session)
    state_manager = _StateManagerStub(
        state_file=state_file,
        raw_state={"status": "running", "process_info": {"pid": 12345}},
    )

    stop_calls = {}

    def _fake_stop(pid, timeout_sec=6.0):
        stop_calls["pid"] = pid
        return {
            "pid": pid,
            "attempted": True,
            "terminated": True,
            "already_exited": False,
            "error": None,
        }

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)
    monkeypatch.setattr(backtest_routes, "_terminate_backtest_process_by_pid", _fake_stop)

    import backtest.llm_data_saver as llm_data_saver

    monkeypatch.setattr(llm_data_saver, "delete_llm_data", lambda session_id: True)

    result = backtest_routes._delete_backtest_artifacts("session")

    assert stop_calls["pid"] == 12345
    assert manager.deleted is True
    assert result["deleted"] is True
    assert result["process_stop"]["terminated"] is True


def test_cancel_and_delete_subprocess_skips_wait_after_force_stop(tmp_path, monkeypatch):
    state_file = tmp_path / "session.json"
    session = SimpleNamespace(
        process_type="subprocess",
        status=SimpleNamespace(value="running"),
        agent_type="llm",
        cancel_requested=False,
        pid=33333,
    )
    manager = _ManagerStub(session)
    state_manager = _StateManagerStub(
        state_file=state_file,
        raw_state={"status": "running", "agent_type": "llm", "process_info": {"pid": 33333}},
    )

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)
    monkeypatch.setattr(backtest_routes, "_resolve_backtest_pid", lambda *args, **kwargs: 33333)
    monkeypatch.setattr(
        backtest_routes,
        "_terminate_backtest_process_by_pid",
        lambda *args, **kwargs: {
            "pid": 33333,
            "attempted": True,
            "terminated": True,
            "already_exited": False,
            "error": None,
        },
    )
    monkeypatch.setattr(
        backtest_routes,
        "_delete_backtest_artifacts",
        lambda session_id: {"deleted": True},
    )

    result = asyncio.run(backtest_routes.cancel_and_delete_backtest("session", _build_request()))

    assert result["status"] == "deleted"
    assert session.cancel_requested is True
