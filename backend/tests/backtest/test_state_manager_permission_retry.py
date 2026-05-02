"""Tests for BacktestStateManager PermissionError retry behavior."""

import builtins
import json
import os
import time
from pathlib import Path

from backtest.state_manager import get_state_manager


def test_load_from_file_retries_on_permission_error(tmp_path, monkeypatch):
    manager = get_state_manager()
    state_file = tmp_path / "session.json"
    state_file.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    real_open = builtins.open
    attempts = {"count": 0}

    def _flaky_open(file, mode="r", *args, **kwargs):
        if str(file) == str(state_file) and "r" in mode:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise PermissionError("file is locked")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _flaky_open)

    data = manager._load_from_file(state_file, max_retries=3)
    assert data is not None
    assert data["status"] == "running"
    assert attempts["count"] == 3


def test_delete_state_retries_on_permission_error(tmp_path, monkeypatch):
    manager = get_state_manager()
    state_file = tmp_path / "session.json"
    state_file.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(manager, "_find_state_file_path", lambda session_id: state_file)

    real_unlink = Path.unlink
    attempts = {"count": 0}

    def _flaky_unlink(self, *args, **kwargs):
        if self == state_file:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise PermissionError("file is locked")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _flaky_unlink)

    deleted = manager.delete_state("session", max_retries=4, retry_delay=0)
    assert deleted is True
    assert attempts["count"] == 3


def test_acquire_lock_reclaims_dead_pid_lock(tmp_path, monkeypatch):
    manager = get_state_manager()
    session_id = "dead_pid_lock"
    lock_path = tmp_path / f"{session_id}.lock"
    lock_path.write_text("999999:1.0", encoding="utf-8")

    monkeypatch.setattr(manager, "_get_lock_file_path", lambda _sid: lock_path)
    monkeypatch.setattr(manager, "_is_pid_alive", lambda pid: False)

    acquired = manager._acquire_file_lock(session_id, timeout=0.5)
    assert acquired is True

    lock_info = manager._read_lock_info(lock_path)
    assert lock_info is not None
    assert lock_info.get("pid") == os.getpid()

    released = manager._release_file_lock(session_id)
    assert released is True


def test_acquire_lock_reclaims_stale_lock(tmp_path, monkeypatch):
    manager = get_state_manager()
    session_id = "stale_lock"
    lock_path = tmp_path / f"{session_id}.lock"
    old_ts = time.time() - 300.0
    lock_path.write_text(f"12345:{old_ts}", encoding="utf-8")

    monkeypatch.setattr(manager, "_get_lock_file_path", lambda _sid: lock_path)
    monkeypatch.setattr(manager, "_is_pid_alive", lambda pid: True)

    acquired = manager._acquire_file_lock(session_id, timeout=0.5)
    assert acquired is True

    lock_info = manager._read_lock_info(lock_path)
    assert lock_info is not None
    assert lock_info.get("pid") == os.getpid()

    manager._release_file_lock(session_id)
