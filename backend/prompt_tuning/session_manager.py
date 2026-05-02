"""
Session manager for Prompt Tuning.

Manages in-memory tuning sessions and WebSocket connections.
Only allows one running session at a time.
"""

import asyncio
import json
import subprocess
import threading
import time
from datetime import datetime
from typing import Optional, Dict, List
from fastapi import WebSocket

from .models import TuningSession
from .db_state_manager import get_db_tuning_state_manager
from .state_manager import get_tuning_state_manager


class TuningSessionManager:
    """Manages active tuning sessions and WebSocket connections."""

    def __init__(self):
        self._sessions: Dict[str, TuningSession] = {}
        self._websockets: Dict[str, List[WebSocket]] = {}
        self._cancel_flags: Dict[str, bool] = {}
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._subprocesses: Dict[str, subprocess.Popen] = {}
        self._last_heartbeat: Dict[str, float] = {}
        self._async_lock = asyncio.Lock()
        self._sync_lock = threading.Lock()

        # 服务器启动时恢复中断的会话状态
        self._recover_sessions_on_startup()

    def _recover_sessions_on_startup(self):
        """服务器启动时检查并恢复running状态的会话。

        注意：不再自动将会话标记为失败，因为服务器重启后无法准确判断进程是否存活。
        保持原状态不变，由用户手动处理或等待进程心跳超时。
        """
        try:
            state_mgr = get_db_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            running_count = 0

            for s in disk_sessions:
                # 跳过空 session_id 的损坏会话
                if not s.session_id:
                    print("[SessionMgr] Skipping corrupted session with empty session_id")
                    continue
                if s.status in ("running", "pending"):
                    running_count += 1
                    print(f"[SessionMgr] Found running session on startup: {s.session_id}, status={s.status}, pid={s.pid}")

                    # 检查进程是否存活
                    if s.pid:
                        is_alive = self.check_disk_session_process_alive(s)
                        print(f"[SessionMgr]   Process {s.pid} alive: {is_alive}")

            if running_count > 0:
                print(
                    f"[SessionMgr] Startup: found {running_count} running/pending sessions. "
                    f"Call recover_running_sessions() to restore polling tasks."
                )
        except Exception as e:
            print(f"[SessionMgr] Startup recovery check failed: {e}")
            print(f"[SessionMgr] Startup recovery failed: {e}")

    def get_session(self, session_id: str) -> Optional[TuningSession]:
        """Get session from memory, falling back to database."""
        session = self._sessions.get(session_id)
        if session is None:
            session = get_db_tuning_state_manager().load_session(session_id)
            if session:
                # Repair stale "judging" round statuses from older sessions
                for r in session.rounds:
                    if r.status == "judging" and r.backtest_results:
                        r.status = "completed"
                self._sessions[session_id] = session
        return session

    @staticmethod
    def _parse_updated_at(value: Optional[str]) -> Optional[datetime]:
        """Parse ISO timestamp safely."""
        if not value:
            return None
        if isinstance(value, datetime):
            return value
        try:
            # Accept RFC3339 trailing Z.
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None

    def _is_newer_or_equal(self, candidate: TuningSession, existing: TuningSession) -> bool:
        """Return True if candidate should replace existing in memory."""
        candidate_ts = self._parse_updated_at(candidate.updated_at)
        existing_ts = self._parse_updated_at(existing.updated_at)

        if candidate_ts and existing_ts:
            return candidate_ts >= existing_ts
        if candidate_ts and not existing_ts:
            return True
        if existing_ts and not candidate_ts:
            return False
        # If both timestamps are missing/unparseable, keep latest write behavior.
        return True

    def set_session(self, session: TuningSession):
        """Store session in memory, preventing stale overwrite when possible."""
        with self._sync_lock:
            existing = self._sessions.get(session.session_id)
            if existing and not self._is_newer_or_equal(session, existing):
                print(
                    f"[SessionMgr] Skip stale in-memory overwrite: "
                    f"session={session.session_id}, "
                    f"candidate.updated_at={session.updated_at}, "
                    f"existing.updated_at={existing.updated_at}"
                )
                return
            self._sessions[session.session_id] = session

    def remove_session(self, session_id: str):
        """Remove session from memory."""
        with self._sync_lock:
            self._sessions.pop(session_id, None)
            self._cancel_flags.pop(session_id, None)
            self._running_tasks.pop(session_id, None)
            self._subprocesses.pop(session_id, None)
            self._last_heartbeat.pop(session_id, None)

    def has_running_session(self) -> bool:
        """Check if any session is currently running (memory + disk).

        For memory sessions with status in ("running", "pending"),
        check if task/subprocess is alive.
        For disk sessions, check if task/subprocess is alive to avoid false positives.
        """
        for s in self._sessions.values():
            if s.status in ("running", "pending"):
                if self.is_task_alive(s.session_id):
                    return True

        try:
            state_mgr = get_db_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            for s in disk_sessions:
                if s.session_id in self._sessions:
                    continue
                if s.status in ("running", "pending"):
                    if self.is_task_alive(s.session_id):
                        return True
        except Exception:
            pass

        return False

    def get_running_session_id(self) -> Optional[str]:
        """Get the currently running session's ID.

        For memory sessions with status in ("running", "pending"),
        check if task/subprocess is alive.
        """
        for s in self._sessions.values():
            if s.status in ("running", "pending"):
                if self.is_task_alive(s.session_id):
                    return s.session_id
        return None

    def register_task(self, session_id: str, task: asyncio.Task):
        """Register a background task for a session."""
        with self._sync_lock:
            self._running_tasks[session_id] = task
            self._last_heartbeat[session_id] = time.time()

    def register_subprocess(self, session_id: str, process: subprocess.Popen):
        """Register a subprocess for a session."""
        with self._sync_lock:
            self._subprocesses[session_id] = process
            self._last_heartbeat[session_id] = time.time()

    def update_heartbeat(self, session_id: str):
        """Update the last heartbeat timestamp for a session."""
        with self._sync_lock:
            self._last_heartbeat[session_id] = time.time()

    def get_heartbeat(self, session_id: str) -> Optional[float]:
        """Get the last heartbeat timestamp for a session."""
        return self._last_heartbeat.get(session_id)

    def is_task_alive(self, session_id: str) -> bool:
        """Check if the background task or subprocess for a session is still running."""
        task = self._running_tasks.get(session_id)
        if task is not None and not task.done():
            return True
        proc = self._subprocesses.get(session_id)
        if proc is not None and proc.poll() is None:
            return True
        return False

    def is_process_alive_by_pid(self, pid: int) -> bool:
        """Check if a process is still running by PID.

        Args:
            pid: Process ID to check

        Returns:
            True if process is running, False otherwise
        """
        import psutil
        try:
            return psutil.pid_exists(pid) and psutil.Process(pid).is_running()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return False

    def check_disk_session_process_alive(self, session: TuningSession) -> bool:
        """Check if a session from disk still has a running process.

        Args:
            session: Session to check

        Returns:
            True if process is alive, False otherwise
        """
        if session.pid is None:
            return False
        return self.is_process_alive_by_pid(session.pid)

    def list_all_sessions(self) -> List[TuningSession]:
        """List all sessions (memory + database).

        Returns:
            List of all sessions, sorted by created_at descending
        """
        state_mgr = get_db_tuning_state_manager()
        disk_sessions = state_mgr.list_sessions()

        # 不再自动标记僵尸会话为失败，避免服务器重启时误判
        # 僵尸检测由 check_zombie_sessions 方法处理

        merged: Dict[str, TuningSession] = {}
        disk_map: Dict[str, TuningSession] = {}
        memory_map: Dict[str, TuningSession] = {}

        for s in disk_sessions:
            if s.session_id:
                disk_map[s.session_id] = s
        for s in self._sessions.values():
            if s.session_id:
                memory_map[s.session_id] = s

        all_session_ids = set(disk_map.keys()) | set(memory_map.keys())
        for session_id in all_session_ids:
            disk_session = disk_map.get(session_id)
            memory_session = memory_map.get(session_id)

            if disk_session is None:
                merged[session_id] = memory_session
                continue
            if memory_session is None:
                merged[session_id] = disk_session
                continue

            disk_updated = self._parse_updated_at(disk_session.updated_at)
            memory_updated = self._parse_updated_at(memory_session.updated_at)

            chosen = None
            if disk_updated and memory_updated:
                chosen = (
                    disk_session if disk_updated >= memory_updated else memory_session
                )
            elif disk_updated and not memory_updated:
                chosen = disk_session
            elif memory_updated and not disk_updated:
                chosen = memory_session
            else:
                # No reliable timestamp: for running/pending prefer persisted state.
                chosen = disk_session

            if chosen is disk_session and memory_session is not disk_session:
                print(
                    f"[SessionMgr] list_all_sessions uses disk snapshot: "
                    f"session={session_id}, "
                    f"memory_round={memory_session.current_round}, "
                    f"disk_round={disk_session.current_round}, "
                    f"memory_updated={memory_session.updated_at}, "
                    f"disk_updated={disk_session.updated_at}"
                )
            merged[session_id] = chosen

        result = list(merged.values())
        result.sort(key=lambda s: s.created_at, reverse=True)

        return result

    def check_zombie_sessions(self, timeout_seconds: float = 300.0) -> List[str]:
        """Check for zombie sessions (running but task is dead or no heartbeat).

        Args:
            timeout_seconds: Maximum time since last heartbeat before considering a session dead

        Returns:
            List of session IDs that are zombies
        """
        zombies = []
        now = time.time()

        with self._sync_lock:
            sessions_copy = dict(self._sessions)
            heartbeats_copy = dict(self._last_heartbeat)

        for session_id, session in sessions_copy.items():
            if session.status not in ("running", "pending"):
                continue

            if not self.is_task_alive(session_id):
                zombies.append(session_id)
                continue

            last_heartbeat = heartbeats_copy.get(session_id, 0)
            if now - last_heartbeat > timeout_seconds:
                zombies.append(session_id)
                continue

        try:
            state_mgr = get_db_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            for s in disk_sessions:
                # 跳过空 session_id 的损坏会话
                if not s.session_id:
                    continue
                if s.session_id in sessions_copy:
                    continue
                if s.status not in ("running", "pending"):
                    continue
                if not self.is_task_alive(s.session_id):
                    zombies.append(s.session_id)
                    continue
                last_heartbeat = heartbeats_copy.get(s.session_id, 0)
                if now - last_heartbeat > timeout_seconds:
                    zombies.append(s.session_id)
        except Exception:
            pass

        return zombies

    async def add_websocket(self, session_id: str, websocket: WebSocket):
        """Add a WebSocket connection for a session.

        Args:
            session_id: Session identifier
            websocket: WebSocket connection to add
        """
        with self._sync_lock:
            if session_id not in self._websockets:
                self._websockets[session_id] = []
            if websocket not in self._websockets[session_id]:
                self._websockets[session_id].append(websocket)

    async def remove_websocket(self, session_id: str, websocket: WebSocket):
        """Remove a WebSocket connection for a session.

        Args:
            session_id: Session identifier
            websocket: WebSocket connection to remove
        """
        with self._sync_lock:
            if session_id in self._websockets:
                if websocket in self._websockets[session_id]:
                    self._websockets[session_id].remove(websocket)
                # Clean up empty list
                if not self._websockets[session_id]:
                    del self._websockets[session_id]

    async def broadcast(self, session_id: str, message: dict):
        """Broadcast a message via WebSocket connections.

        This method sends messages to:
        1. WebSocket connections managed by session_manager (legacy)
        2. WebSocket connections managed by tuning_ws_manager (new)

        Args:
            session_id: Session identifier
            message: Message to send (will be JSON serialized)
        """
        # Send to session_manager's own websockets (legacy support)
        if session_id in self._websockets:
            disconnected = []
            for connection in self._websockets[session_id]:
                try:
                    # Use await directly to ensure proper error handling
                    await connection.send_json(message)
                except Exception:
                    disconnected.append(connection)
            # Clean up dead connections
            for conn in disconnected:
                if conn in self._websockets.get(session_id, []):
                    self._websockets[session_id].remove(conn)

        # Also send to the new WebSocket manager
        try:
            from backend.api.routes.prompt_tuning import get_tuning_ws_manager
            ws_manager = get_tuning_ws_manager()
            await ws_manager.send_message(session_id, message)
        except Exception as e:
            # Silently ignore errors from ws_manager (may not be initialized)
            pass

    def request_cancel(self, session_id: str):
        """Request cancellation of a session.

        Args:
            session_id: Session identifier
        """
        with self._sync_lock:
            self._cancel_flags[session_id] = True

    def is_cancelled(self, session_id: str) -> bool:
        """Check if a session has been requested to cancel.

        Args:
            session_id: Session identifier

        Returns:
            True if cancel has been requested, False otherwise
        """
        return self._cancel_flags.get(session_id, False)

    def clear_cancel(self, session_id: str):
        """Clear the cancel flag for a session.

        Args:
            session_id: Session identifier
        """
        with self._sync_lock:
            self._cancel_flags.pop(session_id, None)

    def mark_session_failed(self, session_id: str, error_message: str):
        """Mark a session as failed.

        Args:
            session_id: Session identifier
            error_message: Error message describing the failure
        """
        with self._sync_lock:
            session = self._sessions.get(session_id)
            if session and session.status in ("running", "pending"):
                session.status = "failed"
                session.error_message = error_message
                session.updated_at = datetime.now().isoformat()
                # Save to database
                try:
                    state_mgr = get_db_tuning_state_manager()
                    state_mgr.save_session(session)
                except Exception as e:
                    print(f"[SessionMgr] Failed to save failed session: {e}")

    def recover_zombie_sessions(self) -> List[str]:
        """Mark all running sessions without active tasks/subprocesses as failed.

        Returns:
            List of recovered session IDs
        """
        recovered = []
        state_mgr = get_db_tuning_state_manager()
        disk_sessions = state_mgr.list_sessions()

        for s in disk_sessions:
            # 跳过空 session_id 的损坏会话
            if not s.session_id:
                continue
            if s.status in ("running", "pending") and not self.is_task_alive(
                s.session_id
            ):
                s.status = "failed"
                s.error_message = "会话在服务器重启后被自动标记为失败，请重新开始"
                s.updated_at = datetime.now().isoformat()
                state_mgr.save_session(s)
                self._sessions[s.session_id] = s
                recovered.append(s.session_id)
                print(f"[SessionMgr] Recovered zombie session: {s.session_id}")

        return recovered

    async def recover_running_sessions(self) -> List[str]:
        """恢复服务器重启后仍在运行的会话轮询任务。

        检查所有 running/pending 状态的会话，如果其子进程仍在运行，
        则重新启动轮询任务以继续接收进度更新。

        Returns:
            List of recovered session IDs
        """
        import asyncio

        recovered = []
        state_mgr = get_db_tuning_state_manager()
        disk_sessions = state_mgr.list_sessions()

        for s in disk_sessions:
            # 跳过空 session_id 的损坏会话
            if not s.session_id:
                continue
            if s.status not in ("running", "pending"):
                continue
            if s.pid is None:
                print(
                    f"[SessionMgr] Session {s.session_id} has no PID, marking as failed"
                )
                s.status = "failed"
                s.error_message = "会话缺少子进程 PID，已自动标记为失败"
                s.updated_at = datetime.now().isoformat()
                state_mgr.save_session(s)
                self.set_session(s)
                continue

            # 检查进程是否仍然存活
            is_alive = self.check_disk_session_process_alive(s)
            if not is_alive:
                print(f"[SessionMgr] Session {s.session_id} process {s.pid} is dead, marking as failed")
                s.status = "failed"
                s.error_message = f"子进程 (PID: {s.pid}) 在服务器重启后已终止"
                s.updated_at = datetime.now().isoformat()
                state_mgr.save_session(s)
                self.set_session(s)
                continue

            # 进程仍在运行，恢复轮询任务
            print(f"[SessionMgr] Recovering session {s.session_id}, process {s.pid} is alive")

            # 已有活跃 task 时跳过（幂等）
            if self.is_task_alive(s.session_id):
                print(
                    f"[SessionMgr] Session {s.session_id} already has an active task/subprocess, skipping"
                )
                continue

            # 加载完整的 session
            full_session = state_mgr.load_session(s.session_id)
            if not full_session:
                print(f"[SessionMgr] Failed to load session {s.session_id}")
                continue

            self.set_session(full_session)

            # 重新启动轮询任务
            try:
                # 延迟导入以避免循环依赖
                from backend.api.routes.prompt_tuning import (
                    _run_tuning_subprocess,
                )

                task = asyncio.create_task(
                    _run_tuning_subprocess(
                        s.session_id, full_session, recover_existing=True
                    )
                )
                self._running_tasks[s.session_id] = task
                self._last_heartbeat[s.session_id] = time.time()
                recovered.append(s.session_id)
                print(f"[SessionMgr] Recovered polling task for session {s.session_id}")
            except Exception as e:
                print(f"[SessionMgr] Failed to recover session {s.session_id}: {e}")

        return recovered


# Singleton
_session_manager: Optional[TuningSessionManager] = None


def get_tuning_session_manager() -> TuningSessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = TuningSessionManager()
    return _session_manager
