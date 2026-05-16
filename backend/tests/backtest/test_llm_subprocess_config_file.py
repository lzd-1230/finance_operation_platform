"""Tests for LLM backtest subprocess config-file launch mode."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

# Provide a lightweight stub so importing api.routes.backtest does not require
# optional runtime dependency in test environment.
if "sse_starlette" not in sys.modules:
    sse_stub = types.ModuleType("sse_starlette")

    class EventSourceResponse:  # pragma: no cover - runtime stub
        def __init__(self, *args, **kwargs):
            pass

    sse_stub.EventSourceResponse = EventSourceResponse
    sys.modules["sse_starlette"] = sse_stub

from api.routes import backtest as backtest_routes
import backtest_process


class _StateManagerStub:
    def __init__(self, root: Path):
        self.root = root

    def get_state_file_path(self, session_id: str):
        return self.root / "backtest_state" / "llm" / f"{session_id}.json"

    def _get_state_file_path(self, session_id: str, agent_type: str):
        return self.root / "backtest_state" / agent_type / f"{session_id}.json"

    def load_raw_state(self, session_id: str):
        return None


def _patch_common_dependencies(monkeypatch, tmp_path: Path):
    state_mgr = _StateManagerStub(tmp_path)
    monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: state_mgr)
    monkeypatch.setattr(
        backtest_routes,
        "get_session_manager",
        lambda: SimpleNamespace(get_session=lambda session_id: None),
    )
    monkeypatch.setattr(
        backtest_routes,
        "SystemConfig",
        lambda: SimpleNamespace(
            paths=SimpleNamespace(log_dir=str(tmp_path / "logs"))
        ),
    )


def test_start_llm_backtest_process_uses_config_file_for_non_empty_prompt(
    monkeypatch, tmp_path
):
    _patch_common_dependencies(monkeypatch, tmp_path)

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(backtest_routes.subprocess, "Popen", fake_popen)

    session_id = "sess-prompt"
    config = {"stock_code": "601919", "system_prompt": "custom prompt text"}

    ok = backtest_routes.start_llm_backtest_process(session_id, config)
    assert ok is True
    assert "--config-file" in captured["cmd"]
    assert "--config" not in captured["cmd"]

    config_file = Path(captured["cmd"][captured["cmd"].index("--config-file") + 1])
    assert config_file.exists()
    saved = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved["system_prompt"] == "custom prompt text"


def test_start_llm_backtest_process_keeps_inline_config_without_custom_prompt(
    monkeypatch, tmp_path
):
    _patch_common_dependencies(monkeypatch, tmp_path)

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(pid=12346)

    monkeypatch.setattr(backtest_routes.subprocess, "Popen", fake_popen)

    session_id = "sess-default"
    config = {"stock_code": "601919", "dataset": "raw"}

    ok = backtest_routes.start_llm_backtest_process(session_id, config)
    assert ok is True
    assert "--config" in captured["cmd"]
    assert "--config-file" not in captured["cmd"]


def test_backtest_process_main_reads_config_from_file(monkeypatch, tmp_path):
    cfg_path = tmp_path / "launch.json"
    cfg_data = {"stock_code": "600019", "dataset": "raw"}
    cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False), encoding="utf-8")

    captured = {}

    def fake_run_backtest(session_id, config_dict, resume=False):
        captured["session_id"] = session_id
        captured["config"] = config_dict
        captured["resume"] = resume

    monkeypatch.setattr(backtest_process, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest_process.py",
            "--session-id",
            "sess-file",
            "--config-file",
            str(cfg_path),
        ],
    )

    backtest_process.main()

    assert captured["session_id"] == "sess-file"
    assert captured["config"]["stock_code"] == "600019"
    assert captured["resume"] is False


def test_backtest_process_main_keeps_legacy_inline_config(monkeypatch):
    captured = {}

    def fake_run_backtest(session_id, config_dict, resume=False):
        captured["session_id"] = session_id
        captured["config"] = config_dict
        captured["resume"] = resume

    monkeypatch.setattr(backtest_process, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest_process.py",
            "--session-id",
            "sess-inline",
            "--config",
            json.dumps({"stock_code": "600000", "dataset": "raw"}),
            "--resume",
        ],
    )

    backtest_process.main()

    assert captured["session_id"] == "sess-inline"
    assert captured["config"]["stock_code"] == "600000"
    assert captured["resume"] is True
