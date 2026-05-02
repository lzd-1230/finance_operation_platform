"""
Robust JSON state-file I/O utilities.

This module provides:
- atomic_write_json: write-through tmp file then os.replace
- read_json_with_retry: tolerate transient partial writes
- stop-signal helpers for robust stop requests under concurrent state writes
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Optional


LOCK_RETRY_INTERVAL_SECONDS = 0.05
LOCK_MAX_BACKOFF_SECONDS = 0.5
LOCK_STALE_SECONDS = 30.0
LOCK_TIMEOUT_SECONDS = 3.0


def _lock_path_for(path: Path) -> Path:
    """Return sidecar lock path for a JSON state file."""
    return path.parent / f"{path.name}.lock"


def _read_lock_info(lock_path: Path) -> Optional[dict]:
    """Read lock file metadata."""
    try:
        if not lock_path.exists():
            return None
        raw = lock_path.read_text(encoding="utf-8").strip()
        if ":" in raw:
            pid_text, ts_text = raw.split(":", 1)
            pid = int(pid_text)
            timestamp = float(ts_text)
            return {"pid": pid, "timestamp": timestamp}
        if raw.isdigit():
            return {"pid": int(raw), "timestamp": 0.0}
        return None
    except Exception:
        return None


def _is_pid_alive(pid: int) -> bool:
    """Best-effort process liveness check."""
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid
            )
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        os.kill(pid, 0)
        return True
    except (OSError, PermissionError):
        return False
    except Exception:
        return False


def _release_lock_file(lock_path: Path, *, retries: int = 10) -> None:
    """Best-effort lock-file removal with short retries for Windows."""
    current_pid = os.getpid()
    last_error: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            lock_info = _read_lock_info(lock_path)
            if lock_info and int(lock_info.get("pid", 0) or 0) not in (0, current_pid):
                return
            if lock_path.exists():
                lock_path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError as exc:
            last_error = exc
            if attempt >= retries - 1:
                break
            time.sleep(min(0.02 * (attempt + 1), LOCK_MAX_BACKOFF_SECONDS))
        except OSError as exc:
            last_error = exc
            if attempt >= retries - 1:
                break
            time.sleep(min(0.02 * (attempt + 1), LOCK_MAX_BACKOFF_SECONDS))

    # Windows fallback: if delete is denied but file is writable, neutralize lock content.
    try:
        if lock_path.exists():
            lock_path.write_text("0:0", encoding="utf-8")
    except Exception:
        # Ignore on release path; periodic cleanup/reclaim will retry later.
        _ = last_error


@contextmanager
def cross_process_lock(
    path: Path,
    *,
    timeout: float = LOCK_TIMEOUT_SECONDS,
    stale_seconds: float = LOCK_STALE_SECONDS,
    context: Optional[str] = None,
):
    """
    Acquire/release a sidecar lock file for ``path``.

    The lock is reclaimed when the recorded process is dead or lock age is stale.
    """
    lock_path = _lock_path_for(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    pid = os.getpid()
    stale_seconds = max(1.0, float(stale_seconds))
    timeout = max(0.1, float(timeout))
    attempt = 0

    while True:
        try:
            with open(lock_path, "x", encoding="utf-8") as lock_file:
                lock_file.write(f"{pid}:{time.time()}")
            break
        except FileExistsError:
            lock_info = _read_lock_info(lock_path)
            should_reclaim = False
            reclaim_reason = "unknown"

            if lock_info is None:
                should_reclaim = True
                reclaim_reason = "invalid_content"
            else:
                lock_pid = int(lock_info.get("pid", 0) or 0)
                lock_ts = float(lock_info.get("timestamp", 0.0) or 0.0)
                age = max(0.0, time.time() - lock_ts) if lock_ts > 0 else 0.0
                if lock_pid == pid:
                    should_reclaim = False
                elif lock_pid <= 0:
                    should_reclaim = True
                    reclaim_reason = "invalid_pid"
                elif lock_ts > 0 and age >= stale_seconds:
                    should_reclaim = True
                    reclaim_reason = f"stale_age={age:.1f}s"
                elif lock_pid > 0 and not _is_pid_alive(lock_pid):
                    should_reclaim = True
                    reclaim_reason = f"dead_pid={lock_pid}"

            if should_reclaim:
                try:
                    lock_path.unlink()
                    continue
                except Exception as reclaim_error:
                    if context:
                        print(
                            f"[{context}] WARNING: Failed to reclaim lock {lock_path.name} ({reclaim_reason}): {reclaim_error}"
                        )
                    # Windows fallback: if stale lock cannot be deleted due handle semantics,
                    # try to claim it by overwriting metadata in place.
                    try:
                        with open(lock_path, "w", encoding="utf-8") as lock_file:
                            lock_file.write(f"{pid}:{time.time()}")
                        break
                    except Exception as claim_error:
                        if context:
                            print(
                                f"[{context}] WARNING: Failed to claim lock {lock_path.name} ({reclaim_reason}): {claim_error}"
                            )

            if time.time() - start >= timeout:
                raise TimeoutError(
                    f"Failed to acquire lock for {path.name} within {timeout}s"
                )
            backoff = min(
                LOCK_RETRY_INTERVAL_SECONDS * (1 + attempt // 5),
                LOCK_MAX_BACKOFF_SECONDS,
            )
            time.sleep(backoff)
            attempt += 1

    try:
        yield
    finally:
        _release_lock_file(lock_path)


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    """Atomically write JSON content to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with cross_process_lock(path, context=path.stem):
        tmp_path = path.parent / (
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
        )

        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=indent)
                f.flush()
                os.fsync(f.fileno())

            # Windows can temporarily deny replace even for short intervals.
            replace_attempts = 15
            replaced = False
            last_replace_error: Optional[Exception] = None
            for attempt in range(replace_attempts):
                try:
                    os.replace(tmp_path, path)
                    replaced = True
                    break
                except PermissionError as exc:
                    last_replace_error = exc
                    if attempt >= replace_attempts - 1:
                        break
                    time.sleep(min(0.02 * (attempt + 1), 0.3))
                except OSError as exc:
                    last_replace_error = exc
                    winerror = getattr(exc, "winerror", None)
                    if winerror in (5, 32) and attempt < replace_attempts - 1:
                        time.sleep(min(0.02 * (attempt + 1), 0.3))
                        continue
                    break

            # Windows fallback: replace can fail when other readers open without
            # FILE_SHARE_DELETE. Under lock, in-place write remains consistent.
            if not replaced:
                if isinstance(last_replace_error, OSError) and getattr(last_replace_error, "winerror", None) in (5, 32):
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=indent)
                        f.flush()
                        os.fsync(f.fileno())
                elif isinstance(last_replace_error, PermissionError):
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=indent)
                        f.flush()
                        os.fsync(f.fileno())
                elif last_replace_error is not None:
                    raise last_replace_error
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
            with cross_process_lock(path, context=context or path.stem):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
                    last_error = ValueError("state root is not a JSON object")
        except (json.JSONDecodeError, OSError, ValueError, TimeoutError) as exc:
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


# ==================== Metrics Sidecar (JSONL) ====================

METRICS_KEYS = frozenset({
    'metrics_history',
    'metrics_history_stage1',
    'metrics_history_stage2',
    'stage1_val_metrics_history',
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


def read_metrics_jsonl(state_dir: Path, session_id: str, key: str) -> list:
    """Read all entries from a metrics JSONL sidecar file."""
    path = _metrics_file_path(state_dir, session_id, key)
    if not path.exists():
        return []
    results: list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    results.append(json.loads(s))
                except json.JSONDecodeError:
                    pass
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
    """
    Load state from main JSON file, optionally merging metrics from JSONL sidecars.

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
