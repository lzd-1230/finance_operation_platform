"""
Portfolio State I/O - Robust JSON state-file I/O utilities for portfolio training.

复用 training/state_io.py 的模式，提供线程安全的文件操作和停止信号机制。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional


# Resolve absolute path to portfolio_state directory
# state_io.py is in backend/portfolio/, so we go up to backend/
BACKEND_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = BACKEND_ROOT / "portfolio_state"


def get_state_dir() -> Path:
    """Get the portfolio state directory, ensuring it exists."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return STATE_DIR


def get_state_file(session_id: str) -> Path:
    """Get state file path for a session."""
    get_state_dir()  # Ensure directory exists
    return STATE_DIR / f"{session_id}.json"


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    """Atomically write JSON content to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )

    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

        # Windows can temporarily deny replace when target file is opened by
        # another process. Retry with short backoff instead of failing fast.
        replace_attempts = 8
        for attempt in range(replace_attempts):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt >= replace_attempts - 1:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


def read_json_with_retry(
    path: Path,
    *,
    retries: int = 5,
    delay_ms: int = 40,
    context: Optional[str] = None
) -> Optional[dict]:
    """
    Read JSON from ``path`` with short retries.

    Useful when another process is writing the same state file.
    Returns None when file does not exist or remains unreadable.
    """
    if not path.exists():
        return None

    retries = max(0, int(retries))
    delay_s = max(0, int(delay_ms)) / 1000.0
    attempts = retries + 1
    last_error: Optional[Exception] = None

    for attempt in range(attempts):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
                last_error = ValueError("state root is not a JSON object")
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            last_error = exc

        if attempt < attempts - 1:
            time.sleep(delay_s)

    if context:
        print(
            f"[{context}] WARNING: State file unreadable after {attempts} attempts: {last_error}"
        )
    return None


def get_stop_signal_file(state_dir: Path, session_id: str) -> Path:
    """Return stop-signal file path for a session."""
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / f"{session_id}.stop"


def request_stop_signal(state_dir: Path, session_id: str) -> bool:
    """
    Create or refresh stop-signal file.
    Returns True on success, False on failure.
    """
    stop_file = get_stop_signal_file(state_dir, session_id)
    try:
        with open(stop_file, "w", encoding="utf-8") as f:
            f.write(str(time.time()))
            f.flush()
            os.fsync(f.fileno())
        return True
    except Exception as exc:
        print(f"[{session_id}] WARNING: Failed to write stop signal: {exc}")
        return False


def clear_stop_signal(state_dir: Path, session_id: str) -> None:
    """Best-effort remove stop-signal file."""
    stop_file = get_stop_signal_file(state_dir, session_id)
    try:
        if stop_file.exists():
            stop_file.unlink()
    except Exception:
        pass


def is_stop_requested(state_dir: Path, session_id: str) -> bool:
    """Check whether stop-signal file exists for a session."""
    stop_file = get_stop_signal_file(state_dir, session_id)
    return stop_file.exists()


def load_state(session_id: str) -> Optional[dict]:
    """Load session state from file."""
    state_file = get_state_file(session_id)
    return read_json_with_retry(
        state_file,
        retries=5,
        delay_ms=40,
        context=session_id
    )


def save_state(session_id: str, state: dict) -> None:
    """Save session state to file."""
    state_file = get_state_file(session_id)
    state['last_updated'] = time.time()
    atomic_write_json(state_file, state, indent=2)
