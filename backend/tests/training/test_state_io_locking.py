import json
import time

import pytest

from training import state_io


def test_cross_process_lock_reclaims_dead_pid_lock(tmp_path, monkeypatch):
    state_file = tmp_path / "session.json"
    state_file.write_text("{}", encoding="utf-8")
    lock_file = tmp_path / "session.json.lock"
    lock_file.write_text("999999:1.0", encoding="utf-8")

    monkeypatch.setattr(state_io, "_is_pid_alive", lambda pid: False)

    with state_io.cross_process_lock(
        state_file, timeout=0.5, stale_seconds=1.0, context="test"
    ):
        assert lock_file.exists()
        lock_raw = lock_file.read_text(encoding="utf-8")
        assert ":" in lock_raw

    assert not lock_file.exists()


def test_atomic_write_json_cleans_tmp_files(tmp_path):
    state_file = tmp_path / "state.json"
    payload = {"status": "running", "step": 12, "ts": time.time()}

    state_io.atomic_write_json(state_file, payload, indent=2)

    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert loaded["status"] == "running"
    assert loaded["step"] == 12
    assert not list(tmp_path.glob("*.tmp"))


def test_read_json_with_retry_handles_invalid_json_then_returns_none(tmp_path):
    state_file = tmp_path / "broken.json"
    state_file.write_text("{", encoding="utf-8")

    value = state_io.read_json_with_retry(
        state_file, retries=1, delay_ms=1, context="broken"
    )

    assert value is None
