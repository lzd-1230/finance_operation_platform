"""
Backtest state persistence manager.

Handles saving and loading backtest session state to/from JSON files.
Enables recovery of running backtests after page refresh or server restart.
"""

import os
import sys
import json
import time
import asyncio
import threading
import errno
import hashlib
from pathlib import Path
from typing import Dict, Optional, List
from dataclasses import dataclass, asdict, fields
from datetime import datetime
from contextlib import contextmanager

# Get backend directory (one level up from this file)
_PROJECT_ROOT = Path(__file__).parent.parent
# Base directory for backtest state storage
BASE_STATE_DIR = _PROJECT_ROOT / "backtest_state"
_AGENT_TYPES = ("ppo", "llm")

# Lock file configuration
LOCK_FILE_MAX_AGE_SECONDS = 60.0  # Aggressive cleanup for stale/orphan lock files
LOCK_ACQUIRE_STALE_SECONDS = 30.0  # Reclaim stale lock while waiting in acquire path
LOCK_FILE_CHECK_INTERVAL = 300.0  # Check every 5 minutes during cleanup
LOCK_FILE_CLEANUP_INTERVAL = 600.0  # Periodic cleanup every 10 minutes (后台定期清理)

# Streaming chunks rolling window configuration
STREAMING_CHUNKS_MAX_STEPS = 10  # Keep only recent N steps
STREAMING_CHUNKS_MAX_SIZE = 1000  # Maximum total chunks per session

# WebSocket heartbeat configuration
WS_HEARTBEAT_INTERVAL = 30.0  # Send heartbeat every 30 seconds
WS_DEAD_TIMEOUT = 90.0  # Mark connection as dead after 90 seconds of inactivity

# PID alive check configuration
PID_CHECK_TIMEOUT = 2.0  # Timeout for PID check operations
PID_CHECK_MAX_RETRIES = 3  # Maximum retries for PID check


@dataclass
class BacktestStateInfo:
    """Information about a persisted backtest state."""
    session_id: str
    status: str  # pending, running, completed, cancelled, failed
    config: dict
    current_step: int
    total_steps: int
    progress_percent: float
    current_date: str
    agent_type: str
    start_time: str
    elapsed_time: float
    step_time_ms: float
    avg_step_time_ms: float
    last_saved: str
    created_at: str
    updated_at: str

    # Checkpoint fields for resume support
    account_state: Optional[dict] = None  # balance, stock_owned, current_price, etc.
    data_checkpoint: Optional[dict] = None  # last_data_index, last_processed_date
    process_info: Optional[dict] = None  # pid, start_time, last_heartbeat
    stop_requested: bool = False
    error_message: Optional[str] = None
    latest_step_data: Optional[dict] = None  # 最新一步的数据（用于前端实时图表更新）

    # LLM-specific fields
    system_prompt: Optional[str] = None  # LLM的system_prompt固定提示词

    # Backtest result data (新增：用于恢复已完成的回测结果)
    result: Optional[dict] = None  # 回测结果数据（包含metrics和results）
    error: Optional[str] = None  # 错误信息

    # Streaming data (for LLM real-time reasoning) - 滚动窗口限制
    streaming_chunks: Optional[List[dict]] = None  # 实时推理流数据
    logs: Optional[List[dict]] = None  # 调试日志

    # Checksum for data integrity validation
    checksum: Optional[str] = None  # CRC32 checksum for data integrity

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'BacktestStateInfo':
        # Get valid field names from dataclass
        valid_fields = {f.name for f in fields(cls)}
        # Filter to only valid fields, exclude None values
        filtered = {k: v for k, v in data.items() if k in valid_fields and v is not None}

        # 为缺失的必需字段提供默认值（兼容旧版本的状态文件）
        default_values = {
            'last_saved': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat(),
        }
        for field_name, default_value in default_values.items():
            if field_name not in filtered:
                filtered[field_name] = default_value

        return cls(**filtered)


class BacktestStateManager:
    """
    Manages backtest session state persistence.

    Features:
    - Save/load session state to JSON files
    - Automatic state directory management
    - Server startup recovery of running backtests
    - Automatic progress saving (every 10 steps or 1 second)
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._state_dir = Path(BASE_STATE_DIR)
        self._state_dir.mkdir(parents=True, exist_ok=True)
        for agent_type in _AGENT_TYPES:
            (self._state_dir / agent_type).mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._initialized = True
        self._last_save_times: Dict[str, float] = {}  # session_id -> last save time
        self._file_locks: Dict[str, threading.Lock] = {}  # Thread-safe file locks per session
        self._file_locks_lock = threading.Lock()  # Lock for managing _file_locks dict
        self._cleanup_task: Optional[threading.Thread] = None  # Background cleanup thread
        self._cleanup_running = threading.Event()  # Event to control cleanup thread

        # 清理残留的锁文件
        self._cleanup_stale_lock_files()

        # 启动后台定期清理任务
        self._start_periodic_cleanup()

        print(f"[BacktestStateManager] Initialized. State directory: {self._state_dir.absolute()}")

    # ==================== Checksum Methods ====================

    def _compute_checksum(self, data: dict) -> str:
        """
        Compute CRC32-like checksum for data integrity validation.

        Args:
            data: Dictionary to compute checksum for

        Returns:
            Hex string checksum (8 characters)
        """
        try:
            # Serialize data consistently (sorted keys)
            json_str = json.dumps(data, sort_keys=True, ensure_ascii=False)
            # Compute MD5 hash (simpler than CRC32, sufficient for this use case)
            hash_obj = hashlib.md5(json_str.encode('utf-8'))
            return hash_obj.hexdigest()[:8]
        except Exception:
            return ""

    def _verify_checksum(self, data: dict, checksum: str) -> bool:
        """
        Verify data integrity using checksum.

        Args:
            data: Data to verify
            checksum: Expected checksum string

        Returns:
            True if checksum matches, False otherwise
        """
        if not checksum:
            return False
        computed = self._compute_checksum(data)
        return computed.lower() == checksum.lower()

    def _compute_state_checksum(self, state_data: dict) -> str:
        """
        Compute checksum for state data (excluding the checksum field itself).

        Args:
            state_data: State dictionary

        Returns:
            Hex string checksum
        """
        # Create a copy without the checksum field
        data_to_hash = {k: v for k, v in state_data.items() if k != 'checksum'}
        return self._compute_checksum(data_to_hash)

    # ==================== Lock File Methods ====================

    def _validate_lock_file(self, lock_file: Path, pid: int) -> bool:
        """
        Validate lock file by checking if the PID is still alive.

        Args:
            lock_file: Path to the lock file
            pid: PID recorded in the lock file

        Returns:
            True if lock is valid (PID alive), False otherwise
        """
        # Check if PID is alive
        if not self._is_pid_alive(pid):
            return False

        # Verify lock file is still valid (hasn't been replaced)
        try:
            if lock_file.exists():
                content = lock_file.read_text().strip()
                recorded_pid = int(content) if content.isdigit() else None
                return recorded_pid == pid
        except Exception:
            pass

        return False

    def _write_lock_file(self, lock_file: Path, session_id: str) -> bool:
        """
        Write lock file with PID and timestamp.

        Args:
            lock_file: Path to the lock file
            session_id: Session identifier

        Returns:
            True if written successfully
        """
        try:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            pid = os.getpid()
            timestamp = time.time()
            lock_file.write_text(f"{pid}:{timestamp}")
            return True
        except Exception:
            return False

    def _read_lock_info(self, lock_file: Path) -> Optional[dict]:
        """
        Read lock file info (PID and timestamp).

        Args:
            lock_file: Path to the lock file

        Returns:
            Dict with 'pid' and 'timestamp', or None if invalid
        """
        try:
            if not lock_file.exists():
                return None
            content = lock_file.read_text().strip()
            if ':' in content:
                parts = content.split(':', 1)
                return {
                    'pid': int(parts[0]),
                    'timestamp': float(parts[1]) if len(parts) > 1 else 0
                }
            elif content.isdigit():
                return {'pid': int(content), 'timestamp': 0}
            return None
        except Exception:
            return None

    def _cleanup_lock_files_enhanced(self, max_age_seconds: float = None,
                                     force: bool = False) -> Dict[str, int]:
        """
        Enhanced lock file cleanup with PID validation and timestamp checking.

        Args:
            max_age_seconds: Maximum age before considering lock stale
            force: If True, ignore PID check and clean all stale by age

        Returns:
            Dict with 'cleaned' (count) and 'skipped' (count)
        """
        if max_age_seconds is None:
            max_age_seconds = LOCK_FILE_MAX_AGE_SECONDS

        result = {'cleaned': 0, 'skipped': 0}
        now = time.time()

        for agent_type in _AGENT_TYPES:
            lock_dir = self._state_dir / agent_type
            if not lock_dir.exists():
                continue

            for lock_file in lock_dir.glob("*.lock"):
                try:
                    lock_info = self._read_lock_info(lock_file)
                    if not lock_info:
                        # Invalid lock file, clean it
                        try:
                            lock_file.unlink()
                            result['cleaned'] += 1
                            print(f"[BacktestStateManager] Cleaned invalid lock: {lock_file}")
                        except Exception:
                            pass
                        continue

                    pid = lock_info.get('pid', 0)
                    timestamp = lock_info.get('timestamp', 0)
                    age = now - timestamp

                    # Check if stale by age
                    if age > max_age_seconds:
                        # Age is too old, clean it
                        try:
                            lock_file.unlink()
                            result['cleaned'] += 1
                            print(f"[BacktestStateManager] Cleaned stale lock (age={age:.0f}s): {lock_file}")
                        except Exception:
                            pass
                        continue

                    # If not forcing, validate PID
                    if not force:
                        if not self._is_pid_alive(pid):
                            # Process dead, clean lock
                            try:
                                lock_file.unlink()
                                result['cleaned'] += 1
                                print(f"[BacktestStateManager] Cleaned dead-process lock (PID={pid}): {lock_file}")
                            except Exception:
                                pass
                        else:
                            result['skipped'] += 1
                    else:
                        result['skipped'] += 1

                except Exception as e:
                    print(f"[BacktestStateManager] Error processing lock {lock_file}: {e}")

        return result

    def _normalize_agent_type(self, agent_type: Optional[str]) -> str:
        """Normalize agent type to known values (defaults to ppo)."""
        if not agent_type:
            return "ppo"
        agent_type = str(agent_type).lower()
        if agent_type == "llm":
            return "llm"
        return "ppo"

    def _get_agent_state_dir(self, agent_type: Optional[str]) -> Path:
        """Get the state directory for a specific agent type."""
        normalized = self._normalize_agent_type(agent_type)
        state_dir = self._state_dir / normalized
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    def _get_state_file_path(self, session_id: str, agent_type: Optional[str]) -> Path:
        """Get the file path for a session state by agent type."""
        return self._get_agent_state_dir(agent_type) / f"{session_id}.json"

    def _find_state_file_path(self, session_id: str) -> Optional[Path]:
        """Find state file path by searching agent subdirectories."""
        for agent_type in _AGENT_TYPES:
            candidate = self._state_dir / agent_type / f"{session_id}.json"
            if candidate.exists():
                return candidate
        return None

    def get_state_file_path(self, session_id: str) -> Optional[Path]:
        """Public accessor for state file path (searches agent subdirectories)."""
        return self._find_state_file_path(session_id)

    # ==================== Periodic Cleanup ====================

    def _start_periodic_cleanup(self) -> None:
        """Start background thread for periodic cleanup."""
        if self._cleanup_task is not None and self._cleanup_task.is_alive():
            return

        self._cleanup_running.set()
        self._cleanup_task = threading.Thread(
            target=self._periodic_cleanup_worker,
            daemon=True,
            name="BacktestStateCleanup"
        )
        self._cleanup_task.start()
        print(f"[BacktestStateManager] Started periodic cleanup thread")

    def _stop_periodic_cleanup(self) -> None:
        """Stop background cleanup thread."""
        self._cleanup_running.clear()
        if self._cleanup_task is not None:
            self._cleanup_task.join(timeout=5.0)
            print(f"[BacktestStateManager] Stopped periodic cleanup thread")

    def _periodic_cleanup_worker(self) -> None:
        """Background worker for periodic cleanup tasks."""
        while self._cleanup_running.is_set():
            try:
                # 清理过期的锁文件
                cleanup_result = self._cleanup_lock_files_enhanced(
                    max_age_seconds=LOCK_FILE_MAX_AGE_SECONDS,
                    force=False
                )
                if cleanup_result.get('cleaned', 0) > 0:
                    print(f"[BacktestStateManager] Periodic cleanup: cleaned {cleanup_result['cleaned']} stale locks")

                # 标记过期的running状态
                stale_count = self.cleanup_stale_running_states(max_stale_seconds=3600)
                if stale_count > 0:
                    print(f"[BacktestStateManager] Periodic cleanup: marked {stale_count} stale running states")

                # 清理旧的状态文件（已完成超过24小时的）
                old_deleted = self.cleanup_old_states(max_age_seconds=86400)
                if old_deleted > 0:
                    print(f"[BacktestStateManager] Periodic cleanup: deleted {old_deleted} old state files")

            except Exception as e:
                print(f"[BacktestStateManager] Periodic cleanup error: {e}")

            # Wait for the next cleanup cycle.  Do not call wait() on
            # _cleanup_running here: it is set while the worker is active, so
            # Event.wait(timeout) would return immediately and spin forever.
            sleep_until = time.time() + LOCK_FILE_CLEANUP_INTERVAL
            while self._cleanup_running.is_set():
                remaining = sleep_until - time.time()
                if remaining <= 0:
                    break
                time.sleep(min(1.0, remaining))

    # ==================== Enhanced Recovery ====================

    def _recover_from_backup(self, file_path: Path) -> Optional[dict]:
        """Attempt to recover state from backup when main file is corrupted.

        Args:
            file_path: Path to the corrupted state file

        Returns:
            Recovered state dict or None if recovery failed
        """
        try:
            corrupted_dir = file_path.parent / "corrupted"
            if not corrupted_dir.exists():
                return None

            # 查找最新的备份
            stem = file_path.stem
            backups = list(corrupted_dir.glob(f"{stem}_*.json"))
            if not backups:
                return None

            # 按文件名中的时间戳排序，取最新的
            backups.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_backup = backups[0]

            # 尝试从备份恢复
            backup_data = self._read_json_file(latest_backup)
            if backup_data:
                print(f"[BacktestStateManager] Recovered from backup: {latest_backup.name}")
                return backup_data

        except Exception as e:
            print(f"[BacktestStateManager] Recovery from backup failed: {e}")

        return None

    def _iter_state_files(self):
        """Iterate all state files across agent subdirectories."""
        for agent_type in _AGENT_TYPES:
            state_dir = self._state_dir / agent_type
            if state_dir.exists():
                yield from state_dir.glob("*.json")

    def _get_file_lock(self, session_id: str) -> threading.Lock:
        """Get or create a thread lock for a specific session file."""
        with self._file_locks_lock:
            if session_id not in self._file_locks:
                self._file_locks[session_id] = threading.Lock()
            return self._file_locks[session_id]

    def _get_lock_file_path(self, session_id: str) -> Path:
        """Get the path for the cross-process lock file."""
        # 锁文件放在状态文件同目录，使用 .lock 后缀
        state_file = self._find_state_file_path(session_id)
        if state_file:
            return state_file.parent / f"{session_id}.lock"
        # 如果找不到状态文件，默认放在 llm 目录
        return self._state_dir / "llm" / f"{session_id}.lock"

    def _cleanup_stale_lock_files(self, max_age_seconds: float = 3600.0) -> int:
        """
        Clean up stale lock files from previous processes.

        Lock files that are older than max_age_seconds are assumed to be orphaned
        from crashed processes and are removed.

        Args:
            max_age_seconds: Maximum age of lock file before it's considered stale

        Returns:
            Number of stale lock files cleaned up
        """
        cleaned = 0
        now = time.time()

        for agent_type in _AGENT_TYPES:
            lock_dir = self._state_dir / agent_type
            if not lock_dir.exists():
                continue

            for lock_file in lock_dir.glob("*.lock"):
                try:
                    # 检查锁文件年龄
                    mtime = lock_file.stat().st_mtime
                    age = now - mtime

                    if age > max_age_seconds:
                        # 锁文件太老，可能是残留的
                        try:
                            lock_file.unlink()
                            cleaned += 1
                            print(f"[BacktestStateManager] Cleaned stale lock file: {lock_file}")
                        except Exception as e:
                            print(f"[BacktestStateManager] Failed to clean lock file {lock_file}: {e}")
                except Exception:
                    # 忽略无法访问的锁文件
                    pass

        return cleaned

    def _acquire_file_lock(self, session_id: str, timeout: float = 3.0) -> bool:
        """
        Acquire cross-process file lock.

        Args:
            session_id: Session identifier
            timeout: Maximum time to wait for lock (seconds) - unified to 3 seconds

        Returns:
            True if lock acquired, False on timeout
        """
        lock_path = self._get_lock_file_path(session_id)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        start_time = time.time()
        pid = os.getpid()
        stale_seconds = max(1.0, float(LOCK_ACQUIRE_STALE_SECONDS))

        while True:
            try:
                now = time.time()
                # 尝试使用新格式创建锁文件（带时间戳）
                lock_info = self._read_lock_info(lock_path)
                if lock_info:
                    # 锁文件存在，检查是否由当前进程持有
                    if lock_info.get('pid') == pid:
                        # 已经是自己的锁，更新时间戳并返回成功
                        self._write_lock_file(lock_path, session_id)
                        return True

                    lock_pid = int(lock_info.get('pid', 0) or 0)
                    lock_ts = float(lock_info.get('timestamp', 0) or 0)
                    lock_age = (now - lock_ts) if lock_ts > 0 else 0.0

                    # 检查旧锁是否可回收（死进程或超过抢占阈值）
                    should_reclaim = False
                    reclaim_reason = "unknown"
                    if lock_pid <= 0:
                        should_reclaim = True
                        reclaim_reason = "invalid_pid"
                    elif not self._is_pid_alive(lock_pid):
                        should_reclaim = True
                        reclaim_reason = f"dead_pid={lock_pid}"
                    elif lock_ts > 0 and lock_age >= stale_seconds:
                        should_reclaim = True
                        reclaim_reason = f"stale_age={lock_age:.1f}s"

                    if should_reclaim:
                        try:
                            lock_path.unlink()
                            continue
                        except FileNotFoundError:
                            continue
                        except PermissionError as e:
                            elapsed = time.time() - start_time
                            if elapsed > timeout:
                                print(
                                    f"[BacktestStateManager] Lock reclaim timeout for {session_id} ({reclaim_reason}): {e}"
                                )
                                return False
                            time.sleep(0.05)
                            continue
                        except Exception as e:
                            elapsed = time.time() - start_time
                            if elapsed > timeout:
                                print(
                                    f"[BacktestStateManager] Lock reclaim failed for {session_id} ({reclaim_reason}): {e}"
                                )
                                return False
                            time.sleep(0.05)
                            continue
                elif lock_path.exists():
                    # 锁文件内容异常，尝试清理后重试
                    try:
                        lock_path.unlink()
                        continue
                    except Exception:
                        pass

                # 尝试排他性创建
                try:
                    with open(lock_path, 'x') as f:
                        f.write(f"{pid}:{time.time()}")
                    return True
                except FileExistsError:
                    # 锁被其他进程创建了，重试检查
                    pass
                except PermissionError as e:
                    elapsed = time.time() - start_time
                    if elapsed > timeout:
                        print(f"[BacktestStateManager] Lock permission error for {session_id}: {e}")
                        return False
                    time.sleep(0.05)
                    continue
                except OSError as e:
                    elapsed = time.time() - start_time
                    if elapsed > timeout:
                        print(f"[BacktestStateManager] Lock OS error for {session_id}: {e}")
                        return False
                    time.sleep(0.05)
                    continue

                # 检查超时
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    current_lock = self._read_lock_info(lock_path)
                    if current_lock:
                        print(
                            f"[BacktestStateManager] Lock timeout for {session_id} after {timeout}s "
                            f"(owner_pid={current_lock.get('pid')}, lock_ts={current_lock.get('timestamp')})"
                        )
                    else:
                        print(f"[BacktestStateManager] Lock timeout for {session_id} after {timeout}s")
                    return False
                time.sleep(0.1)  # 等待 100ms 后重试
                continue

            except PermissionError as e:
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    print(f"[BacktestStateManager] Lock permission error for {session_id}: {e}")
                    return False
                time.sleep(0.1)

            except Exception as e:
                elapsed = time.time() - start_time
                print(f"[BacktestStateManager] Lock error for {session_id}: {e}")
                if elapsed > timeout:
                    return False
                time.sleep(0.1)

    def _is_pid_alive(self, pid: int) -> bool:
        """Check if a process with given PID is alive.

        Args:
            pid: Process ID to check

        Returns:
            True if process is alive, False otherwise
        """
        if pid <= 0:
            return False

        for attempt in range(PID_CHECK_MAX_RETRIES):
            try:
                if sys.platform == 'win32':
                    # Windows: use os.kill with signal 0 (doesn't kill, just checks)
                    import ctypes
                    # OpenProcess with PROCESS_QUERY_LIMITED_INFORMATION
                    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                    handle = ctypes.windll.kernel32.OpenProcess(
                        PROCESS_QUERY_LIMITED_INFORMATION, False, pid
                    )
                    if handle:
                        ctypes.windll.kernel32.CloseHandle(handle)
                        return True
                    else:
                        return False
                else:
                    # Unix: use kill with signal 0
                    os.kill(pid, 0)
                    return True
            except (OSError, ProcessLookupError, PermissionError):
                # Process doesn't exist or no permission
                return False
            except Exception as e:
                # Other errors - retry or return False
                if attempt < PID_CHECK_MAX_RETRIES - 1:
                    time.sleep(0.01)  # 10ms delay between retries
                else:
                    print(f"[BacktestStateManager] PID check error for {pid}: {e}")
                    return False

        return False

    def _release_file_lock(self, session_id: str) -> bool:
        """
        Release cross-process file lock.

        Args:
            session_id: Session identifier

        Returns:
            True if lock released successfully
        """
        lock_path = self._get_lock_file_path(session_id)
        pid = os.getpid()

        # 首先检查锁文件是否由当前进程持有
        # 如果不是由当前进程持有，则不尝试删除（可能是其他进程的锁）
        lock_info = self._read_lock_info(lock_path)
        if lock_info:
            if lock_info.get('pid') != pid:
                # 锁不是由当前进程持有的，忽略
                return True

        # Windows 上文件删除可能因为句柄未关闭而失败
        # 使用指数退避重试，最多 10 次
        max_retries = 10
        base_delay = 0.05  # 50ms base delay

        for attempt in range(max_retries):
            try:
                if lock_path.exists():
                    lock_path.unlink()
                return True
            except FileNotFoundError:
                # 锁文件已被删除，正常情况
                return True
            except PermissionError as e:
                # Windows: 文件可能被其他进程或句柄占用
                # 指数退避重试
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** min(attempt, 4))  # 最多 800ms
                    time.sleep(delay)
                    continue
                # 最后一次仍失败，静默忽略
                # 锁文件会被定期清理任务清理
                print(f"[BacktestStateManager] Lock release failed after {max_retries} retries, will be cleaned later: {lock_path.name}")
                return True  # 返回 True 以避免阻塞会话
            except OSError as e:
                # 处理其他 OS 错误（如 WinError 32）
                if sys.platform == 'win32' and hasattr(e, 'winerror') and e.winerror == 32:
                    # WinError 32: 另一个进程仍在使用该文件
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** min(attempt, 4))
                        time.sleep(delay)
                        continue
                    # 最终失败，静默忽略
                    print(f"[BacktestStateManager] Lock file in use (WinError 32), will be cleaned later: {lock_path.name}")
                    return True  # 返回 True 以避免阻塞会话
                print(f"[BacktestStateManager] OS error releasing lock {session_id}: {e}")
                return False
            except Exception as e:
                print(f"[BacktestStateManager] Unexpected error releasing lock {session_id}: {e}")
                return False

        return True

    @contextmanager
    def _cross_process_lock(self, session_id: str, timeout: float = 3.0):
        """
        Context manager for cross-process file locking.

        Ensures atomic read/write operations across processes.

        Args:
            session_id: Session identifier
            timeout: Maximum time to wait for lock (seconds) - unified to 3 seconds
        """
        acquired = self._acquire_file_lock(session_id, timeout)
        if not acquired:
            raise TimeoutError(f"Failed to acquire lock for session {session_id} within {timeout}s")

        try:
            yield
        finally:
            self._release_file_lock(session_id)

    @contextmanager
    def _file_operation(self, session_id: str):
        """
        Context manager for thread-safe file operations.

        Ensures that file read/write operations are atomic per session.
        """
        lock = self._get_file_lock(session_id)
        with lock:
            yield

    def save_state(
        self,
        session_id: str,
        status: str,
        config: dict,
        current_step: int,
        total_steps: int,
        progress_percent: float,
        current_date: str,
        agent_type: str,
        start_time: float,
        elapsed_time: float,
        step_time_ms: float = 0.0,
        avg_step_time_ms: float = 0.0,
        latest_step_data: Optional[dict] = None,
        result: Optional[dict] = None,
        error: Optional[str] = None,
        streaming_chunks: Optional[List[dict]] = None,
        logs: Optional[List[dict]] = None,
        force: bool = False
    ) -> bool:
        """
        Save session state to JSON file.

        Args:
            session_id: Session identifier
            status: Session status
            config: Backtest configuration
            current_step: Current step number
            total_steps: Total number of steps
            progress_percent: Progress percentage
            current_date: Current date being processed
            agent_type: Agent type (ppo or llm)
            start_time: Unix timestamp of session start
            elapsed_time: Elapsed time in seconds
            step_time_ms: Current step decision time in milliseconds
            avg_step_time_ms: Average decision time in milliseconds
            latest_step_data: Data for the latest step (for real-time chart updates)
            result: Backtest result data (metrics and results)
            error: Error message if failed
            streaming_chunks: Streaming chunks data (with rolling window limit)
            logs: Debug logs data
            force: If True, bypass rate limiting and save immediately

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            now = datetime.now().isoformat()
            now_ts = time.time()

            # Check if we should save (rate limiting: at most once per second per session)
            # Skip rate limiting if force=True (used for final state saves)
            if not force:
                last_save = self._last_save_times.get(session_id, 0)
                if now_ts - last_save < 1.0:
                    return False

            # 提取system_prompt（仅LLM回测）
            system_prompt = None
            if agent_type == "llm" and isinstance(config, dict):
                llm_config = config.get("llm_config", {})
                if isinstance(llm_config, dict):
                    system_prompt = llm_config.get("system_prompt")

            # Apply rolling window to streaming_chunks
            processed_chunks = None
            if streaming_chunks:
                processed_chunks = self._apply_rolling_window(
                    streaming_chunks,
                    max_steps=STREAMING_CHUNKS_MAX_STEPS,
                    max_size=STREAMING_CHUNKS_MAX_SIZE
                )

            # Apply rolling window to logs
            processed_logs = None
            if logs:
                processed_logs = self._apply_rolling_window(
                    logs,
                    max_steps=STREAMING_CHUNKS_MAX_STEPS,
                    max_size=STREAMING_CHUNKS_MAX_SIZE
                )

            state_data = {
                "session_id": session_id,
                "status": status,
                "config": config,
                "current_step": current_step,
                "total_steps": total_steps,
                "progress_percent": progress_percent,
                "current_date": current_date,
                "agent_type": agent_type,
                "start_time": datetime.fromtimestamp(start_time).isoformat() if start_time else "",
                "elapsed_time": elapsed_time,
                "step_time_ms": step_time_ms,
                "avg_step_time_ms": avg_step_time_ms,
                "latest_step_data": latest_step_data,
                "system_prompt": system_prompt,
                "result": result,
                "error": error,
                "streaming_chunks": processed_chunks,
                "logs": processed_logs,
                "last_saved": now,
                "created_at": now,
                "updated_at": now
            }

            file_path = self._get_state_file_path(session_id, agent_type)

            # 使用跨进程锁确保写入原子性
            try:
                with self._cross_process_lock(session_id, timeout=5.0):
                    # If file exists, preserve created_at using raw read (no lock)
                    if file_path.exists():
                        existing = self._read_json_file(file_path)
                        if existing:
                            state_data["created_at"] = existing.get("created_at", now)

                    # Compute checksum for integrity validation
                    checksum = self._compute_state_checksum(state_data)
                    state_data["checksum"] = checksum

                    # === 原子写入：使用临时文件避免并发读取到空文件 ===
                    temp_file = file_path.with_suffix('.tmp')

                    try:
                        # 写入临时文件
                        with open(temp_file, 'w', encoding='utf-8') as f:
                            json.dump(state_data, f, ensure_ascii=False, indent=2)

                        # 原子性重命名替换（Windows和Linux都支持）
                        temp_file.replace(file_path)

                    except Exception as write_error:
                        # 清理临时文件
                        if temp_file.exists():
                            try:
                                temp_file.unlink()
                            except Exception:
                                pass
                        raise write_error

            except TimeoutError as e:
                print(f"[BacktestStateManager] Lock timeout saving state for {session_id}: {e}")
                return False

            self._last_save_times[session_id] = now_ts
            return True

        except Exception as e:
            print(f"[BacktestStateManager] Error saving state for {session_id}: {e}")
            return False

    def _apply_rolling_window(self, data: List[dict], max_steps: int = None,
                               max_size: int = None) -> List[dict]:
        """
        Apply rolling window to limit data size by step and total count.

        Args:
            data: List of data items (chunks or logs)
            max_steps: Maximum number of unique steps to keep
            max_size: Maximum total items to keep

        Returns:
            Filtered list with rolling window applied
        """
        if not data:
            return data

        if max_steps is None:
            max_steps = STREAMING_CHUNKS_MAX_STEPS
        if max_size is None:
            max_size = STREAMING_CHUNKS_MAX_SIZE

        # Group by step_id
        step_groups = {}
        for item in data:
            step_id = item.get('step_id', 0)
            if step_id not in step_groups:
                step_groups[step_id] = []
            step_groups[step_id].append(item)

        # Get sorted step IDs (most recent first)
        sorted_steps = sorted(step_groups.keys(), reverse=True)
        kept_steps = sorted_steps[:max_steps]

        # Collect items from kept steps
        kept_items = []
        for step_id in kept_steps:
            kept_items.extend(step_groups[step_id])

        # Limit total size
        if len(kept_items) > max_size:
            kept_items = kept_items[-max_size:]

        return kept_items

    def _cleanup_corrupted_file(self, file_path: Path, reason: str) -> None:
        """Move corrupted file to a backup location for debugging.

        Args:
            file_path: Path to the corrupted file
            reason: Reason for cleanup (for logging)
        """
        try:
            # 创建corrupted备份目录
            corrupted_dir = file_path.parent / "corrupted"
            corrupted_dir.mkdir(parents=True, exist_ok=True)

            # 移动到备份目录（带时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = corrupted_dir / f"{file_path.stem}_{timestamp}.json"

            file_path.rename(backup_path)
            print(f"[BacktestStateManager] Moved corrupted file to {backup_path}: {reason}")

        except Exception as e:
            # 如果移动失败，尝试直接删除
            try:
                file_path.unlink()
                print(f"[BacktestStateManager] Deleted corrupted file {file_path}: {reason}")
            except Exception as del_e:
                print(f"[BacktestStateManager] Failed to cleanup corrupted file {file_path}: {del_e}")

    def _read_json_file(self, file_path: Path) -> Optional[dict]:
        """Read JSON file content without any locking.

        Args:
            file_path: Path to the JSON file

        Returns:
            Parsed JSON dict or None if failed
        """
        try:
            if not file_path.exists():
                return None

            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            if not content.strip():
                return None

            return json.loads(content)

        except FileNotFoundError:
            return None
        except json.JSONDecodeError as e:
            print(f"[BacktestStateManager] JSON decode error from {file_path}: {e}")
            return None
        except PermissionError as e:
            print(f"[BacktestStateManager] Permission denied reading {file_path}: {e}")
            return None
        except Exception as e:
            print(f"[BacktestStateManager] Error reading from {file_path}: {e}")
            return None

    def _load_from_file(self, file_path: Path, max_retries: int = 3, auto_cleanup: bool = False) -> Optional[dict]:
        """Load state data from a JSON file with retry on empty content.

        This method uses cross-process locking to ensure atomic reads.

        Args:
            file_path: Path to the JSON file
            max_retries: Maximum number of retry attempts (default: 3)
            auto_cleanup: If True, delete corrupted files after max retries (default: False)

        Returns:
            Parsed JSON dict or None if failed
        """
        # 提取 session_id 用于跨进程锁
        session_id = file_path.stem

        for attempt in range(max_retries):
            try:
                # 使用跨进程锁确保读取时文件不被写入
                with self._cross_process_lock(session_id, timeout=3.0):
                    result = self._read_json_file(file_path)

                    # 检测到空内容，可能是并发写入中
                    if result is None:
                        if attempt < max_retries - 1:
                            time.sleep(0.01)  # 等待10ms后重试
                            continue
                        else:
                            print(f"[BacktestStateManager] File {file_path} is empty after {max_retries} retries")
                            if auto_cleanup:
                                self._cleanup_corrupted_file(file_path, "empty file")
                            return None

                    return result

            except TimeoutError:
                # 获取锁超时
                if attempt < max_retries - 1:
                    time.sleep(0.05)
                    continue
                print(f"[BacktestStateManager] Lock timeout loading {file_path}")
                return None

            except Exception as e:
                print(f"[BacktestStateManager] Error loading from {file_path}: {e}")
                return None

        return None

    def load_state(self, session_id: str) -> Optional[BacktestStateInfo]:
        """
        Load a session state from JSON file.

        Args:
            session_id: Session identifier

        Returns:
            BacktestStateInfo if found, None otherwise
        """
        file_path = self._find_state_file_path(session_id)
        if not file_path:
            return None

        data = self._load_from_file(file_path)
        if data:
            return BacktestStateInfo.from_dict(data)

        return None

    def delete_state(self, session_id: str, max_retries: int = 5, retry_delay: float = 0.05) -> bool:
        """
        Delete a session state file.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted, False otherwise
        """
        try:
            file_path = self._find_state_file_path(session_id)
            if not file_path:
                return False
            print(f"[BacktestStateManager] Attempting to delete state file: {file_path}")
            if not file_path.exists():
                print(f"[BacktestStateManager] State file does not exist: {file_path}")
                return False

            for attempt in range(max_retries):
                try:
                    file_path.unlink()
                    self._last_save_times.pop(session_id, None)
                    # Clean up file lock
                    with self._file_locks_lock:
                        self._file_locks.pop(session_id, None)
                    print(f"[BacktestStateManager] Successfully deleted state file: {file_path}")
                    return True
                except FileNotFoundError:
                    # 并发删除场景，视为已删除
                    self._last_save_times.pop(session_id, None)
                    with self._file_locks_lock:
                        self._file_locks.pop(session_id, None)
                    return True
                except PermissionError as e:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    print(
                        f"[BacktestStateManager] Permission denied deleting {file_path} "
                        f"after {max_retries} retries: {e}"
                    )
                    return False

            return False
        except Exception as e:
            print(f"[BacktestStateManager] Error deleting state for {session_id}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def list_running_states(self, verify_process: bool = False) -> List[BacktestStateInfo]:
        """
        List all running backtest states.

        Args:
            verify_process: If True, verify that the process is actually running by PID.
                          States with dead processes are marked as 'stale' and excluded.

        Returns:
            List of BacktestStateInfo for running sessions
        """
        running_states = []

        try:
            for file_path in self._iter_state_files():
                # 启用auto_cleanup自动清理损坏文件
                data = self._load_from_file(file_path, auto_cleanup=True)
                if data and data.get("status") == "running":
                    # If verify_process is enabled, check if process is alive
                    if verify_process:
                        process_info = data.get("process_info", {})
                        pid = process_info.get("pid") if isinstance(process_info, dict) else None
                        if pid and not self._is_pid_alive(pid):
                            # Process is dead but status is still "running" - mark as stale
                            data["status"] = "stale"
                            data["error_message"] = f"Process {pid} is no longer running"
                            # Atomically update the state file
                            try:
                                temp_file = file_path.with_suffix('.tmp')
                                with open(temp_file, 'w', encoding='utf-8') as f:
                                    json.dump(data, f, ensure_ascii=False, indent=2)
                                temp_file.replace(file_path)
                            except Exception:
                                pass
                            continue  # Skip this state

                    state = BacktestStateInfo.from_dict(data)
                    running_states.append(state)

            # Sort by last updated (most recent first)
            running_states.sort(key=lambda s: s.updated_at, reverse=True)

        except Exception as e:
            print(f"[BacktestStateManager] Error listing running states: {e}")

        return running_states

    def list_all_states(self) -> List[BacktestStateInfo]:
        """
        List all backtest states.

        Returns:
            List of BacktestStateInfo for all sessions
        """
        all_states = []

        try:
            for file_path in self._iter_state_files():
                # 启用auto_cleanup自动清理损坏文件
                data = self._load_from_file(file_path, auto_cleanup=True)
                if data:
                    state = BacktestStateInfo.from_dict(data)
                    all_states.append(state)

            # Sort by last updated (most recent first)
            all_states.sort(key=lambda s: s.updated_at, reverse=True)

        except Exception as e:
            print(f"[BacktestStateManager] Error listing all states: {e}")

        return all_states

    def load_raw_state(self, session_id: str) -> Optional[dict]:
        """
        Load raw state data from JSON file (including streaming_chunks).

        This method returns the raw JSON data without converting to BacktestStateInfo,
        so it includes all fields including streaming_chunks.

        Args:
            session_id: Session identifier

        Returns:
            Raw dict if found, None otherwise
        """
        file_path = self._find_state_file_path(session_id)
        if not file_path:
            return None

        return self._load_from_file(file_path)

    def get_and_clear_streaming_chunks(self, session_id: str) -> list:
        """
        Get streaming chunks from state file and clear them.

        Used by WebSocket to forward streaming data to frontend.

        Args:
            session_id: Session identifier

        Returns:
            List of streaming chunks, empty list if none
        """
        file_path = self._find_state_file_path(session_id)
        if not file_path:
            return []

        try:
            with self._file_operation(session_id):
                data = self._load_from_file(file_path)
                if not data:
                    return []

                chunks = data.get('streaming_chunks', [])

                # Clear streaming_chunks in file
                if chunks:
                    data['streaming_chunks'] = []
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)

                return chunks

        except Exception as e:
            print(f"[BacktestStateManager] Error getting streaming chunks for {session_id}: {e}")
            return []

    def get_and_clear_logs(self, session_id: str) -> list:
        """
        Get debug logs from state file and clear them.

        Used by WebSocket to forward logs to frontend.

        Args:
            session_id: Session identifier

        Returns:
            List of logs, empty list if none
        """
        file_path = self._find_state_file_path(session_id)
        if not file_path:
            return []

        try:
            with self._file_operation(session_id):
                data = self._load_from_file(file_path)
                if not data:
                    return []

                logs = data.get('logs', [])

                # Clear logs in file
                if logs:
                    data['logs'] = []
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)

            return logs

        except Exception as e:
            print(f"[BacktestStateManager] Error getting logs for {session_id}: {e}")
            return []

    def cleanup_old_states(self, max_age_seconds: int = 86400) -> int:
        """
        Clean up old state files (older than max_age_seconds).

        Only cleans up completed, cancelled, or failed states.
        Running states are preserved.

        Args:
            max_age_seconds: Maximum age in seconds (default: 24 hours)

        Returns:
            Number of files deleted
        """
        deleted_count = 0
        now = time.time()

        try:
            for file_path in self._iter_state_files():
                data = self._load_from_file(file_path)
                if data:
                    status = data.get("status", "")
                    if status in ("completed", "cancelled", "failed"):
                        updated_at = data.get("updated_at", "")
                        if updated_at:
                            try:
                                # Parse ISO format timestamp
                                dt = datetime.fromisoformat(updated_at)
                                age = now - dt.timestamp()
                                if age > max_age_seconds:
                                    file_path.unlink()
                                    deleted_count += 1
                            except Exception:
                                pass

        except Exception as e:
            print(f"[BacktestStateManager] Error cleaning up old states: {e}")

        if deleted_count > 0:
            print(f"[BacktestStateManager] Cleaned up {deleted_count} old state files")

        return deleted_count

    def _is_stale(self, updated_at: str, max_stale_seconds: int) -> bool:
        """Check if a timestamp is stale (older than max_stale_seconds).

        Args:
            updated_at: ISO format timestamp string
            max_stale_seconds: Maximum age in seconds

        Returns:
            True if stale, False otherwise
        """
        if not updated_at:
            return True

        try:
            dt = datetime.fromisoformat(updated_at)
            age = time.time() - dt.timestamp()
            return age > max_stale_seconds
        except Exception:
            return True

    def cleanup_stale_running_states(self, max_stale_seconds: int = 3600) -> int:
        """
        Clean up stale 'running' state files.

        Marks running states that haven't been updated for too long as 'stale'.
        This handles zombie processes or crashed backtests.

        Args:
            max_stale_seconds: Maximum time since last update before marking as stale (default: 1 hour)

        Returns:
            Number of files marked as stale
        """
        stale_count = 0

        try:
            for file_path in self._iter_state_files():
                session_id = file_path.stem

                # 使用跨进程锁逐个处理
                try:
                    with self._cross_process_lock(session_id, timeout=5.0):
                        data = self._read_json_file(file_path)
                        if data and data.get("status") == "running":
                            # 优先读取 last_updated，fallback 到 updated_at（向后兼容）
                            updated_at = data.get("last_updated") or data.get("updated_at", "")

                            # Check if this running state is stale
                            if self._is_stale(updated_at, max_stale_seconds):
                                # Mark as stale instead of running
                                data["status"] = "stale"
                                data["error_message"] = f"Session stale: no update for over {max_stale_seconds // 60} minutes"

                                # 原子写入
                                temp_file = file_path.with_suffix('.tmp')
                                try:
                                    with open(temp_file, 'w', encoding='utf-8') as f:
                                        json.dump(data, f, ensure_ascii=False, indent=2)
                                    temp_file.replace(file_path)
                                except Exception:
                                    if temp_file.exists():
                                        try:
                                            temp_file.unlink()
                                        except Exception:
                                            pass
                                    continue

                                stale_count += 1
                                print(f"[BacktestStateManager] Marked stale: {file_path.stem} (last update: {updated_at})")

                except TimeoutError:
                    print(f"[BacktestStateManager] Skipping stale cleanup for {session_id}: lock timeout")
                    continue

        except Exception as e:
            print(f"[BacktestStateManager] Error cleaning up stale states: {e}")

        if stale_count > 0:
            print(f"[BacktestStateManager] Marked {stale_count} running states as stale")

        return stale_count

    def restore_running_sessions(self) -> List[BacktestStateInfo]:
        """
        Restore running sessions from persisted state.

        Called on server startup to recover any running backtests.

        Returns:
            List of BacktestStateInfo for running sessions that were restored
        """
        running_states = self.list_running_states()

        if running_states:
            print(f"[BacktestStateManager] Found {len(running_states)} running backtest sessions to restore:")
            for state in running_states:
                print(f"  - {state.session_id}: {state.agent_type}, step {state.current_step}/{state.total_steps} ({state.progress_percent:.1f}%)")

        return running_states

    def get_state_summary(self) -> dict:
        """
        Get a summary of all persisted states.

        Returns:
            Dictionary with counts by status
        """
        all_states = self.list_all_states()

        summary = {
            "total": len(all_states),
            "running": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "pending": 0
        }

        for state in all_states:
            if state.status in summary:
                summary[state.status] += 1

        return summary

    def get_streaming_data_since(
        self,
        session_id: str,
        since_step: int = 0,
        since_timestamp: float = 0
    ) -> dict:
        """
        Get streaming data since a specific step or timestamp.

        Used for page recovery to fetch missed data after reconnection.

        Args:
            session_id: Session identifier
            since_step: Only return data from steps after this step (inclusive)
            since_timestamp: Only return data with timestamps after this (seconds since epoch)

        Returns:
            Dictionary with 'chunks' and 'logs' lists filtered by the criteria
        """
        from backtest.llm_data_saver import get_llm_data_saver

        result = {
            'chunks': [],
            'logs': [],
            'since_step': since_step,
            'since_timestamp': since_timestamp
        }

        try:
            # 1. 优先从持久化文件读取（Debug模式）
            try:
                saver = get_llm_data_saver(session_id)
                persistent_chunks = saver.get_streaming_chunks_since(since_step)

                # 按timestamp过滤
                for chunk in persistent_chunks:
                    chunk_ts = chunk.get('timestamp', 0)
                    if since_timestamp <= 0 or chunk_ts > since_timestamp:
                        result['chunks'].append(chunk)

            except Exception as e:
                print(f"[StateManager] Error reading persistent chunks: {e}")

            # 2. Fallback：从状态文件读取未持久化的最新数据
            file_path = self._find_state_file_path(session_id)
            if file_path:
                with self._file_operation(session_id):
                    data = self._load_from_file(file_path)
                    if data:
                        # 状态文件中可能有尚未持久化的新chunks
                        state_chunks = data.get('streaming_chunks', [])
                        for chunk in state_chunks:
                            chunk_step = chunk.get('step_id', 0)
                            chunk_ts = chunk.get('timestamp', 0)

                            if chunk_step >= since_step:
                                if since_timestamp <= 0 or chunk_ts > since_timestamp:
                                    # 去重（避免与持久化数据重复）
                                    if chunk not in result['chunks']:
                                        result['chunks'].append(chunk)

                        # Filter logs by step_id and timestamp
                        all_logs = data.get('logs', [])
                        for log in all_logs:
                            log_step = log.get('step_id', 0)
                            log_ts = log.get('timestamp', 0)

                            if log_step >= since_step:
                                if since_timestamp <= 0 or log_ts > since_timestamp:
                                    result['logs'].append(log)

            # 3. 按step_id和timestamp排序
            result['chunks'].sort(key=lambda x: (x.get('step_id', 0), x.get('timestamp', 0)))

            # 4. 获取历史action数据
            try:
                saver = get_llm_data_saver(session_id)
                actions = saver.get_actions_since(since_step)
                if actions:
                    # Convert actions to log format
                    for action in actions:
                        result['logs'].append({
                            'type': 'action',
                            'content': f"Action: {action.get('action')} ({action.get('action_type')})",
                            'step_id': action.get('step'),
                            'action_type': action.get('action_type'),
                            'timestamp': action.get('timestamp', 0)
                        })
            except Exception as e:
                print(f"[BacktestStateManager] Error getting historical actions: {e}")

        except Exception as e:
            print(f"[BacktestStateManager] Error getting streaming data since for {session_id}: {e}")

        return result


# Singleton accessor
_state_manager: Optional[BacktestStateManager] = None


def get_state_manager() -> BacktestStateManager:
    """Get the singleton state manager."""
    global _state_manager
    if _state_manager is None:
        _state_manager = BacktestStateManager()
    return _state_manager
