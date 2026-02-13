"""Regression tests for subprocess cancel endpoint metadata behavior."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from starlette.requests import Request

from api.routes import backtest as backtest_routes


def _build_request() -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/backtest/session/cancel",
        "raw_path": b"/api/backtest/session/cancel",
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
        self.cancel_called = False

    def get_session(self, session_id: str):
        return self._session

    def restore_session_from_file(self, session_id: str):
        return None

    def cancel_session(self, session_id: str):
        self.cancel_called = True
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


def test_cancel_subprocess_writes_stop_metadata(tmp_path, monkeypatch):
    session = SimpleNamespace(process_type="subprocess", status=SimpleNamespace(value="running"), agent_type="llm", cancel_requested=False)
    manager = _ManagerStub(session)
    state_file = tmp_path / "session.json"
    state_manager = _StateManagerStub(
        state_file=state_file,
        raw_state={"session_id": "session", "agent_type": "llm", "status": "running"},
    )

    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_manager)

    result = asyncio.run(backtest_routes.cancel_backtest("session", _build_request()))

    assert result["status"] == "cancel_requested"
    assert result["stop_requested_source"] == "api_cancel"
    assert manager.cancel_called is False
    assert session.cancel_requested is True

    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["stop_requested"] is True
    assert saved["stop_requested_source"] == "api_cancel"
    assert saved["stop_requested_by"]["client_ip"] == "127.0.0.1"
    assert saved["stop_requested_by"]["user_agent"] == "pytest"


def test_cancel_thread_session_uses_manager_cancel(monkeypatch):
    session = SimpleNamespace(process_type="thread", status=SimpleNamespace(value="running"), agent_type="llm", cancel_requested=False)
    manager = _ManagerStub(session)
    monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: manager)

    result = asyncio.run(backtest_routes.cancel_backtest("session", _build_request()))

    # Thread模式下cancel_running_session返回"cancel_requested"（表示取消请求已发出）
    # 根据API代码注释："running 则是 cancel_requested"
    assert result["status"] == "cancel_requested"
    assert manager.cancel_called is True
