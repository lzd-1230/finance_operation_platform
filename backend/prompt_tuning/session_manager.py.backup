"""
Session manager for Prompt Tuning.

Manages in-memory tuning sessions and WebSocket connections.
Only allows one running session at a time.
"""

import asyncio
import threading
import time
from datetime import datetime
from typing import Optional, Dict, List
from fastapi import WebSocket

from .models import TuningSession
from .state_manager import get_tuning_state_manager


class TuningSessionManager:
    """Manages active tuning sessions and WebSocket connections."""

    def __init__(self):
        self._sessions: Dict[str, TuningSession] = {}
        self._websockets: Dict[str, List[WebSocket]] = {}
        self._cancel_flags: Dict[str, bool] = {}
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._last_heartbeat: Dict[str, float] = {}
        self._async_lock = asyncio.Lock()
        self._sync_lock = threading.Lock()
        
        # 服务器启动时恢复中断的会话状态
        self._recover_sessions_on_startup()

    def _recover_sessions_on_startup(self):
        """服务器启动时检查并恢复running状态的会话。
        
        当服务器重启时，后台任务已丢失，需要将所有running状态的会话标记为failed。
        """
        try:
            state_mgr = get_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            recovered_count = 0
            
            for s in disk_sessions:
                if s.status == "running":
                    # 检查是否有活着的task
                    task = self._running_tasks.get(s.session_id)
                    if task is None or task.done():
                        # 标记为failed，因为后台任务已丢失
                        s.status = "failed"
                        s.error_message = "会话在服务器重启后被自动标记为失败，请重新开始"
                        s.updated_at = datetime.now().isoformat()
                        state_mgr.save_session(s)
                        recovered_count += 1
                        print(f"[SessionMgr] Recovered zombie session: {s.session_id}")
            
            if recovered_count > 0:
                print(f"[SessionMgr] Startup recovery: marked {recovered_count} zombie sessions as failed")
        except Exception as e:
            print(f"[SessionMgr] Startup recovery failed: {e}")

    def get_session(self, session_id: str) -> Optional[TuningSession]:
        """Get session from memory, falling back to disk."""
        session = self._sessions.get(session_id)
        if session is None:
            session = get_tuning_state_manager().load_session(session_id)
            if session:
                self._sessions[session_id] = session
        return session

    def set_session(self, session: TuningSession):
        """Store session in memory."""
        with self._sync_lock:
            self._sessions[session.session_id] = session

    def remove_session(self, session_id: str):
        """Remove session from memory."""
        with self._sync_lock:
            self._sessions.pop(session_id, None)
            self._cancel_flags.pop(session_id, None)
            self._running_tasks.pop(session_id, None)
            self._last_heartbeat.pop(session_id, None)

    def has_running_session(self) -> bool:
        """Check if any session is currently running (memory + disk).

        For memory sessions with status="running", check if task is alive.
        For disk sessions, check if task is alive to avoid false positives.
        """
        # Check memory sessions first
        for s in self._sessions.values():
            if s.status == "running":
                # Check if task is actually alive
                task = self._running_tasks.get(s.session_id)
                if task is None or task.done():
                    continue  # Zombie session - task is dead
                return True

        # Also check disk sessions that might have been running before restart
        try:
            state_mgr = get_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            for s in disk_sessions:
                if s.session_id in self._sessions:
                    continue  # Already checked memory
                if s.status == "running":
                    # Check if task is alive in memory (if any)
                    task = self._running_tasks.get(s.session_id)
                    if task is None or task.done():
                        # No task or task dead - might be zombie from previous run
                        continue
                    return True
        except Exception:
            pass

        return False

    def get_running_session_id(self) -> Optional[str]:
        """Get the currently running session's ID.

        For memory sessions with status="running", check if task is alive.
        For disk sessions, check if task is alive.
        """
        for s in self._sessions.values():
            if s.status == "running":
                # Check if task is actually alive
                task = self._running_tasks.get(s.session_id)
                if task is None or task.done():
                    continue  # Zombie session - task is dead
                return s.session_id
        return None

    def register_task(self, session_id: str, task: asyncio.Task):
        """Register a background task for a session."""
        with self._sync_lock:
            self._running_tasks[session_id] = task
            self._last_heartbeat[session_id] = time.time()

    def update_heartbeat(self, session_id: str):
        """Update the last heartbeat timestamp for a session."""
        with self._sync_lock:
            self._last_heartbeat[session_id] = time.time()

    def get_heartbeat(self, session_id: str) -> Optional[float]:
        """Get the last heartbeat timestamp for a session."""
        return self._last_heartbeat.get(session_id)

    def is_task_alive(self, session_id: str) -> bool:
        """Check if the background task for a session is still running."""
        task = self._running_tasks.get(session_id)
        if task is None:
            return False
        return not task.done()

    def check_zombie_sessions(self, timeout_seconds: float = 300.0) -> List[str]:
        """Check for zombie sessions (running but task is dead or no heartbeat).

        Args:
            timeout_seconds: Maximum time since last heartbeat before considering a session dead

        Returns:
            List of session IDs that are zombies
        """
        zombies = []
        now = time.time()

        # Check memory sessions under lock
        with self._sync_lock:
            sessions_copy = dict(self._sessions)
            tasks_copy = dict(self._running_tasks)
            heartbeats_copy = dict(self._last_heartbeat)

        # Check memory sessions
        for session_id, session in sessions_copy.items():
            if session.status != "running":
                continue

            # Check if task is done
            task = tasks_copy.get(session_id)
            if task is not None and task.done():
                zombies.append(session_id)
                continue

            # Check heartbeat timeout
            last_heartbeat = heartbeats_copy.get(session_id, 0)
            if now - last_heartbeat > timeout_seconds:
                zombies.append(session_id)
                continue

        # Also check disk sessions for zombies
        try:
            state_mgr = get_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            for s in disk_sessions:
                if s.session_id in sessions_copy:
                    continue  # Already checked memory
                if s.status != "running":
                    continue
                # Disk session marked as running but not in memory task list
                # or task is dead - mark as zombie
                task = tasks_copy.get(s.session_id)
                if task is None or task.done():
                    zombies.append(s.session_id)
                    continue
                # Check heartbeat for disk session
                last_heartbeat = heartbeats_copy.get(s.session_id, 0)
                if now - last_heartbeat > timeout_seconds:
