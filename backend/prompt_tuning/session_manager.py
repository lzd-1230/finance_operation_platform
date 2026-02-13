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

        当服务器重启时，后台任务已丢失，需要将所有running状态的会话标记为failed。
        """
        try:
            state_mgr = get_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            recovered_count = 0

            for s in disk_sessions:
                if s.status in ("running", "pending"):
                    # 检查是否有活着的task或subprocess
                    if not self.is_task_alive(s.session_id):
                        # 标记为failed，因为后台任务已丢失
                        s.status = "failed"
                        s.error_message = (
                            "会话在服务器重启后被自动标记为失败，请重新开始"
                        )
                        s.updated_at = datetime.now().isoformat()
                        state_mgr.save_session(s)
                        recovered_count += 1
                        print(f"[SessionMgr] Recovered zombie session: {s.session_id}")

            if recovered_count > 0:
                print(
                    f"[SessionMgr] Startup recovery: marked {recovered_count} zombie sessions as failed"
                )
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
            state_mgr = get_tuning_state_manager()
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

    def list_all_sessions(self) -> List[TuningSession]:
        """List all sessions (memory + disk) with zombie detection and state sync.

        Returns:
            List of all sessions, sorted by created_at descending
        """
        state_mgr = get_tuning_state_manager()

        # First, perform zombie detection and mark sessions as failed
        disk_sessions = state_mgr.list_sessions()
        for s in disk_sessions:
            if s.status in ("running", "pending"):
                if not self.is_task_alive(s.session_id):
                    s.status = "failed"
                    s.error_message = "会话在服务器重启后被自动标记为失败"
                    s.updated_at = datetime.now().isoformat()
                    try:
                        state_mgr.save_session(s)
                        print(
                            f"[SessionMgr] Marked zombie session {s.session_id} as failed"
                        )
                    except Exception as e:
                        print(
                            f"[SessionMgr] Failed to save zombie session {s.session_id}: {e}"
                        )

        # Reload sessions from disk to get the latest state
        disk_sessions = state_mgr.list_sessions()

        # Merge: memory sessions take priority
        merged = {}
        for s in disk_sessions:
            merged[s.session_id] = s
        for s in self._sessions.values():
            merged[s.session_id] = s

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
            state_mgr = get_tuning_state_manager()
            disk_sessions = state_mgr.list_sessions()
            for s in disk_sessions:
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
        """Broadcast a message to all WebSocket connections for a session.

        Args:
            session_id: Session identifier
            message: Message to send (will be JSON serialized)
        """
        websockets = self._websockets.get(session_id, []).copy()
        if not websockets:
            return

        payload_size = 0
        try:
            payload_size = len(
                json.dumps(message, ensure_ascii=False, default=str).encode("utf-8")
            )
            if payload_size > 200 * 1024:
                print(
                    f"[SessionMgr] Large broadcast payload: session={session_id}, "
                    f"type={message.get('type')}, size={payload_size} bytes"
                )
        except Exception:
            pass

        started_at = time.perf_counter()

        async def _send_one(ws: WebSocket):
            try:
                await asyncio.wait_for(ws.send_json(message), timeout=2.0)
            except asyncio.TimeoutError:
                print(f"[SessionMgr] WebSocket send timeout for session {session_id}")
                await self.remove_websocket(session_id, ws)
            except Exception as e:
                print(f"[SessionMgr] Failed to send to websocket: {e}")
                await self.remove_websocket(session_id, ws)

        await asyncio.gather(
            *[_send_one(ws) for ws in websockets], return_exceptions=True
        )

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        if elapsed_ms > 500:
            print(
                f"[SessionMgr] Slow broadcast: session={session_id}, "
                f"type={message.get('type')}, ws={len(websockets)}, "
                f"size={payload_size}B, elapsed_ms={elapsed_ms:.1f}"
            )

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
                # Save to disk
                try:
                    state_mgr = get_tuning_state_manager()
                    state_mgr.save_session(session)
                except Exception as e:
                    print(f"[SessionMgr] Failed to save failed session: {e}")

    def recover_zombie_sessions(self) -> List[str]:
        """Mark all running sessions without active tasks/subprocesses as failed.

        Returns:
            List of recovered session IDs
        """
        recovered = []
        state_mgr = get_tuning_state_manager()
        disk_sessions = state_mgr.list_sessions()

        for s in disk_sessions:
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


# Singleton
_session_manager: Optional[TuningSessionManager] = None


def get_tuning_session_manager() -> TuningSessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = TuningSessionManager()
    return _session_manager
