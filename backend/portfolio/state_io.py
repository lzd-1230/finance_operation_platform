"""
Portfolio State I/O - Robust JSON state-file I/O utilities for portfolio training.

复用 training/state_io.py 的模式，提供线程安全的文件操作和停止信号机制。

现在优先使用数据库存储，JSON 作为回退和导入源。
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

# Resolve absolute path to portfolio_state directory
# state_io.py is in backend/portfolio/, so we go up to backend/
BACKEND_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = BACKEND_ROOT / "portfolio_state"

# 导入数据库状态管理器
try:
    from backend.portfolio.db_state_manager import get_db_portfolio_state_manager
    DB_STATE_MANAGER_AVAILABLE = True
except ImportError:
    try:
        from portfolio.db_state_manager import get_db_portfolio_state_manager
        DB_STATE_MANAGER_AVAILABLE = True
    except ImportError:
        DB_STATE_MANAGER_AVAILABLE = False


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


def load_state(session_id: str, *, include_metrics: bool = True) -> Optional[dict]:
    """Load session state (优先数据库，回退到文件).

    When include_metrics=False, only metadata is loaded (fast, skips JSONL sidecars).
    """
    if DB_STATE_MANAGER_AVAILABLE:
        try:
            manager = get_db_portfolio_state_manager()
            state = manager.load_state(session_id)
            if state:
                return state
        except Exception as e:
            print(f"[{session_id}] WARNING: Failed to load state from database: {e}")

    # Fallback to JSON file + JSONL sidecars
    return load_state_with_metrics(
        STATE_DIR, session_id, include_metrics=include_metrics
    )


def save_state(session_id: str, state: dict) -> None:
    """Save session state (优先数据库，回退到文件)."""
    state['last_updated'] = time.time()

    if DB_STATE_MANAGER_AVAILABLE:
        try:
            manager = get_db_portfolio_state_manager()
            if manager.save_state(session_id, state):
                return  # Database save successful
        except Exception as e:
            print(f"[{session_id}] WARNING: Failed to save state to database: {e}, falling back to JSON")

    # Fallback to JSON file — strip metrics, they live in JSONL sidecars
    metadata = {k: v for k, v in state.items() if k not in METRICS_KEYS}
    state_file = get_state_file(session_id)
    atomic_write_json(state_file, metadata, indent=2)


def delete_state(session_id: str) -> bool:
    """Delete session state (从数据库和文件同时删除，包括JSONL sidecars)."""
    success = True

    if DB_STATE_MANAGER_AVAILABLE:
        try:
            manager = get_db_portfolio_state_manager()
            if not manager.delete_state(session_id):
                success = False
        except Exception as e:
            print(f"[{session_id}] WARNING: Failed to delete state from database: {e}")
            success = False

    # Also delete JSON file
    state_file = get_state_file(session_id)
    try:
        if state_file.exists():
            state_file.unlink()
    except Exception as e:
        print(f"[{session_id}] WARNING: Failed to delete state file: {e}")
        success = False

    # Delete JSONL sidecar files
    state_dir = get_state_dir()
    try:
        delete_metrics_sidecars(state_dir, session_id)
    except Exception:
        pass

    return success


def list_all_sessions() -> list:
    """List all sessions (优先数据库)."""
    if DB_STATE_MANAGER_AVAILABLE:
        try:
            manager = get_db_portfolio_state_manager()
            return manager.list_sessions()
        except Exception as e:
            print(f"[list_all_sessions] WARNING: Failed to list from database: {e}")

    # Fallback to JSON files
    state_dir = get_state_dir()
    sessions = []
    for state_file in state_dir.glob("*.json"):
        try:
            state = read_json_with_retry(state_file, retries=2, delay_ms=20)
            if state:
                sessions.append(state)
        except Exception:
            pass

    # Sort by last_updated descending
    sessions.sort(key=lambda s: s.get('last_updated', 0) or 0, reverse=True)
    return sessions


# ==================== Metrics Sidecar (JSONL) ====================

METRICS_KEYS = frozenset({
    'metrics_history',
    'episode_history',
})


def _metrics_file_path(state_dir: Path, session_id: str, key: str) -> Path:
    """Return JSONL sidecar path for a metrics key."""
    return state_dir / f"{session_id}_{key}.jsonl"


def append_metrics_jsonl(
    state_dir: Path, session_id: str, key: str, entries: list
) -> None:
    """Append entries to a metrics JSONL sidecar file."""
    if not entries:
        return
    path = _metrics_file_path(state_dir, session_id, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_metrics_jsonl(
    state_dir: Path, session_id: str, key: str, *, limit: Optional[int] = None
) -> list:
    """Read entries from a metrics JSONL sidecar file.

    Args:
        state_dir: Portfolio state directory.
        session_id: Session identifier.
        key: Metrics key (e.g. 'metrics_history').
        limit: If set, return only the last *limit* entries.
    """
    path = _metrics_file_path(state_dir, session_id, key)
    if not path.exists():
        return []
    bounded_results = None
    if limit is not None and limit > 0:
        bounded_results = deque(maxlen=int(limit))
    results: list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    item = json.loads(s)
                except json.JSONDecodeError:
                    pass
                else:
                    if bounded_results is not None:
                        bounded_results.append(item)
                    else:
                        results.append(item)
    if bounded_results is not None:
        return list(bounded_results)
    return results


def write_metrics_jsonl(
    state_dir: Path, session_id: str, key: str, entries: list
) -> None:
    """Overwrite a metrics JSONL sidecar with the full list."""
    path = _metrics_file_path(state_dir, session_id, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def count_metrics_jsonl(state_dir: Path, session_id: str, key: str) -> int:
    """Count lines in a metrics JSONL sidecar file (fast, no full parse)."""
    path = _metrics_file_path(state_dir, session_id, key)
    if not path.exists():
        return 0
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def delete_metrics_sidecars(state_dir: Path, session_id: str) -> list:
    """Delete all metrics JSONL sidecar files for a session."""
    deleted = []
    for key in METRICS_KEYS:
        path = _metrics_file_path(state_dir, session_id, key)
        if path.exists():
            try:
                path.unlink()
                deleted.append(str(path))
            except Exception:
                pass
    return deleted


def load_state_with_metrics(
    state_dir: Path,
    session_id: str,
    *,
    include_metrics: bool = True,
) -> Optional[dict]:
    """Load state from main JSON file, optionally merging metrics from JSONL sidecars.

    On first call for an old-format session (metrics in main file), migrates
    metrics to JSONL sidecars and rewrites the main file without them.
    """
    state_file = state_dir / f"{session_id}.json"
    state = read_json_with_retry(
        state_file, retries=5, delay_ms=40, context=session_id
    )
    if state is None:
        return None

    if not include_metrics:
        for key in METRICS_KEYS:
            state.pop(key, None)
        return state

    # Check if migration is needed (metrics in main file, no sidecars yet)
    needs_migration = False
    for key in METRICS_KEYS:
        data = state.get(key)
        if isinstance(data, list) and data:
            sidecar_path = _metrics_file_path(state_dir, session_id, key)
            if not sidecar_path.exists():
                needs_migration = True
                break

    if needs_migration:
        for key in METRICS_KEYS:
            data = state.get(key)
            if isinstance(data, list) and data:
                write_metrics_jsonl(state_dir, session_id, key, data)
        metadata = {k: v for k, v in state.items() if k not in METRICS_KEYS}
        atomic_write_json(state_file, metadata, indent=2)

    # Load metrics from sidecars
    for key in METRICS_KEYS:
        sidecar_data = read_metrics_jsonl(state_dir, session_id, key)
        if sidecar_data:
            state[key] = sidecar_data
        else:
            state.pop(key, None)

    return state

