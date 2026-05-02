"""
Backtest session management for async execution and progress tracking.
"""

import asyncio
import time
import uuid
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Any, Optional, List, Set
from fastapi import WebSocket

# Import state manager for persistence
from .state_manager import get_state_manager

# WebSocket heartbeat configuration
WS_HEARTBEAT_INTERVAL = 30.0  # Send heartbeat every 30 seconds
WS_DEAD_TIMEOUT = 90.0  # Mark connection as dead after 90 seconds of inactivity
WS_PING_INTERVAL = 15.0  # Send ping every 15 seconds (faster detection)

# Streaming chunks configuration
STREAMING_CHUNKS_MAX_STEPS = 10  # Maximum steps to keep in rolling window
STREAMING_CHUNKS_MAX_TOTAL = 1000  # Maximum total chunks per session


class BacktestStatus(str, Enum):
    """Backtest session status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class BacktestSession:
    """Backtest session data."""
    session_id: str
    status: BacktestStatus = BacktestStatus.PENDING
    config: Dict[str, Any] = field(default_factory=dict)

    # Progress tracking
    current_step: int = 0
    total_steps: int = 0
    progress_percent: float = 0.0
    current_date: str = ""
    agent_type: str = "ppo"

    # Timing
    start_time: float = 0.0
    elapsed_time: float = 0.0

    # Decision timing (for step-by-step tracking)
    step_time_ms: float = 0.0  # Current step decision time
    avg_step_time_ms: float = 0.0  # Average decision time
    total_decision_time_ms: float = 0.0  # Total decision time
    step_times: List[float] = field(default_factory=list)  # History for averaging

    # Debug logs for LLM (stored for WebSocket forwarding) - list to support multiple logs per step
    debug_logs: List[Dict[str, Any]] = field(default_factory=list)

    # Streaming queue for LLM reasoning chunks (synchronous access)
    streaming_chunks: List[Dict[str, Any]] = field(default_factory=list)

    # Results
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # Transient data for real-time updates
    latest_step_data: Optional[Dict[str, Any]] = None

    # Control
    cancel_requested: bool = False
    stop_requested: bool = False  # 同时保存stop_requested标志，用于与check_stop_requested()保持一致

    # Process management (for subprocess mode)
    pid: Optional[int] = None  # Process ID for subprocess backtests
    process_type: str = "thread"  # "thread" or "subprocess"

    # Persistence
    last_saved_time: float = 0.0  # Timestamp of last save to disk

    # LLM-specific - 精简记录（只保存关键信息）
    first_prompt: Optional[str] = None  # 第一个完整prompt
    action_records: List[Dict[str, Any]] = field(default_factory=list)  # 每步action信息

    def add_action_record(
        self,
        step_id: int,
        action: float,
        action_type: str,
        price: float,
        reasoning: str = "",
        parse_success: bool = True
    ) -> None:
        """添加action记录

        Args:
            step_id: 步骤ID
            action: 动作值
            action_type: 动作类型
            price: 价格
            reasoning: LLM推理文本（可选，保存前500字符）
            parse_success: 是否成功解析LLM响应（默认True）
        """
        record = {
            "step": step_id,
            "action": round(action, 4),
            "action_type": action_type,
            "price": round(price, 2),
            "reasoning": reasoning[:500] if reasoning else "",  # 保存前500字符
            "parse_success": parse_success  # 标记解析状态
        }
        self.action_records.append(record)

    def add_streaming_chunk(self, chunk: str, step: int = 0, is_first: bool = False) -> None:
        """Add a streaming chunk for real-time display.

        Args:
            chunk: The text chunk from LLM
            step: Current step number
            is_first: Whether this is the first chunk of the step
        """
        self.streaming_chunks.append({
            "chunk": chunk,
            "step_id": step,
            "is_first": is_first,
            "timestamp": time.time()
        })
        # Apply rolling window to limit memory usage
        self._apply_streaming_window()

    def _apply_streaming_window(self) -> None:
        """Apply rolling window to streaming_chunks to limit memory usage."""
        if not self.streaming_chunks:
            return

        # Limit by total count
        max_total = STREAMING_CHUNKS_MAX_TOTAL
        if len(self.streaming_chunks) > max_total:
            # Keep the most recent chunks
            self.streaming_chunks = self.streaming_chunks[-max_total:]

        # Limit by step count (keep only recent N steps)
        max_steps = STREAMING_CHUNKS_MAX_STEPS
        if len(self.streaming_chunks) > max_steps * 100:  # Assume ~100 chunks per step
            step_ids = set()
            kept = []
            for chunk in reversed(self.streaming_chunks):
                step_id = chunk.get('step_id', 0)
                if step_id not in step_ids:
                    step_ids.add(step_id)
                    kept.insert(0, chunk)
                if len(step_ids) >= max_steps:
                    break
            self.streaming_chunks = kept

    def get_and_clear_streaming_chunks(self) -> List[Dict[str, Any]]:
        """Get all pending streaming chunks and clear the queue."""
        chunks = self.streaming_chunks.copy()
        self.streaming_chunks = []
        return chunks

    def add_debug_log(self, log_type: str, content: str, step_id: int = 0, immediate: bool = False):
        """Add debug log message to the queue for WebSocket forwarding.

        Args:
            log_type: Type of log (input, output, action, streaming, error, etc.)
            content: Log content
            step_id: Step ID for grouping logs in frontend
            immediate: If True, will trigger immediate broadcast (for streaming)
        """
        self.debug_logs.append({
            "type": log_type,
            "content": content,
            "step_id": step_id,
            "immediate": immediate  # Flag for immediate broadcast
        })

    def clear_debug_logs(self):
        """Clear debug logs after they've been sent."""
        self.debug_logs = []

    def set_debug_log(self, log_type: str, content: str, step_id: int = 0, immediate: bool = False):
        """Set debug log message for WebSocket forwarding. (Alias for add_debug_log)"""
        self.add_debug_log(log_type, content, step_id, immediate)

    def update_progress(
        self,
        current_step: int,
        total_steps: int,
        current_date: str = "",
        step_time_ms: float = 0.0
    ) -> None:
        """Update progress state."""
        self.current_step = current_step
        self.total_steps = total_steps
        self.current_date = current_date
        self.progress_percent = (current_step / total_steps * 100) if total_steps > 0 else 0.0
        self.elapsed_time = time.time() - self.start_time if self.start_time else 0.0

        # Update decision timing
        if step_time_ms > 0:
            self.step_time_ms = step_time_ms
            self.step_times.append(step_time_ms)
            self.total_decision_time_ms = sum(self.step_times)
            self.avg_step_time_ms = self.total_decision_time_ms / len(self.step_times)

    def to_progress_dict(self) -> Dict[str, Any]:
        """Convert to progress update dict for WebSocket."""
        # Estimate remaining time
        estimated_remaining = 0.0
        if self.current_step > 0 and self.total_steps > 0:
            time_per_step = self.elapsed_time / self.current_step
            remaining_steps = self.total_steps - self.current_step
            estimated_remaining = time_per_step * remaining_steps

        result = {
            "type": "progress",
            "session_id": self.session_id,
            "status": self.status.value,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "progress_percent": round(self.progress_percent, 1),
            "current_date": self.current_date,
            "agent_type": self.agent_type,
            "elapsed_time": round(self.elapsed_time, 1),
            "estimated_remaining": round(estimated_remaining, 1),
            "step_time_ms": round(self.step_time_ms, 2),
            "avg_step_time_ms": round(self.avg_step_time_ms, 2),
            "total_decision_time_ms": round(self.total_decision_time_ms, 1),
            "latest_step_data": self.latest_step_data,
            # Always include logs and streaming_chunks (empty arrays if none)
            "logs": self.debug_logs.copy() if self.debug_logs else [],
            "streaming_chunks": []
        }

        # Clear logs after including
        if self.debug_logs:
            self.debug_logs = []

        # Include streaming chunks if present (for LLM real-time reasoning)
        if self.streaming_chunks:
            result["streaming_chunks"] = self.get_and_clear_streaming_chunks()

        return result

    def to_complete_dict(self) -> Dict[str, Any]:
        """Convert to completion dict for WebSocket."""
        return {
            "type": "completed",
            "session_id": self.session_id,
            "status": self.status.value,  # 前端检查 data.status === 'completed'
            "result": self.result,
            "error": self.error,
            "elapsed_time": round(self.elapsed_time, 1),
            "total_decision_time_ms": round(self.total_decision_time_ms, 1),
            "avg_step_time_ms": round(self.avg_step_time_ms, 2),
            # 修复：确保包含logs和streaming_chunks供前端使用
            "logs": self.debug_logs.copy() if self.debug_logs else [],
            "streaming_chunks": self.streaming_chunks.copy() if self.streaming_chunks else []
        }

    def to_serializable_dict(self) -> Dict[str, Any]:
        """Convert to a serializable dict for persistence (excludes large data)."""
        return {
            "session_id": self.session_id,
            "status": self.status.value,
            "config": self.config,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "progress_percent": self.progress_percent,
            "current_date": self.current_date,
            "agent_type": self.agent_type,
            "start_time": self.start_time,
            "elapsed_time": self.elapsed_time,
            "step_time_ms": self.step_time_ms,
            "avg_step_time_ms": self.avg_step_time_ms,
            "cancel_requested": self.cancel_requested,
            "stop_requested": self.stop_requested,  # 同时保存stop_requested
            "result": self.result,
            "error": self.error
        }

    def save_state(self, force: bool = False) -> bool:
        """Save session state to persistent storage.

        Args:
            force: If True, bypass rate limiting and save immediately

        Returns:
            True if saved, False if skipped
        """
        state_manager = get_state_manager()
        return state_manager.save_state(
            session_id=self.session_id,
            status=self.status.value,
            config=self.config,
            current_step=self.current_step,
            total_steps=self.total_steps,
            progress_percent=self.progress_percent,
            current_date=self.current_date,
            agent_type=self.agent_type,
            start_time=self.start_time,
            elapsed_time=self.elapsed_time,
            step_time_ms=self.step_time_ms,
            avg_step_time_ms=self.avg_step_time_ms,
            latest_step_data=self.latest_step_data,
            result=self.result,
            error=self.error,
            streaming_chunks=self.streaming_chunks if self.streaming_chunks else None,
            logs=self.debug_logs if self.debug_logs else None,
            force=force
        )


class BacktestSessionManager:
    """
    Singleton manager for backtest sessions.

    Handles:
    - Session creation and lifecycle
    - WebSocket connections for progress updates
    - Broadcasting progress to all connected clients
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

        self._sessions: Dict[str, BacktestSession] = {}
        self._websockets: Dict[str, Set[WebSocket]] = {}  # session_id -> set of websockets
        self._lock = asyncio.Lock()
        self._broadcast_interval = 0.5  # Broadcast progress every 0.5 seconds
        self._state_manager = get_state_manager()
        self._initialized = True

        # WebSocket heartbeat tracking
        self._ws_last_activity: Dict[str, Dict[WebSocket, float]] = {}  # session_id -> {ws: last_active_time}
        self._heartbeat_task: Optional[asyncio.Task] = None  # Background heartbeat task
        self._ping_times: Dict[str, Dict[WebSocket, float]] = {}  # session_id -> {ws: last_ping_time}
        self._connection_health: Dict[str, Dict[WebSocket, bool]] = {}  # session_id -> {ws: is_healthy}

    def create_session(self, config: Dict[str, Any]) -> BacktestSession:
        """Create a new backtest session.

        Supports both date-based indexing (start_date/end_date) and
        legacy index-based indexing (start_index/end_index).
        """
        session_id = str(uuid.uuid4())[:8]

        # Calculate total_steps - support both date and index based ranges
        start_date = config.get("start_date")
        end_date = config.get("end_date")
        start_index = config.get("start_index")
        end_index = config.get("end_index")

        if start_date and end_date:
            # Date-based indexing - total_steps will be calculated when data is loaded
            total_steps = 0  # Will be updated by backtest process
        elif start_index is not None and end_index is not None:
            # Legacy index-based indexing
            total_steps = end_index - start_index
        else:
            total_steps = 0

        session = BacktestSession(
            session_id=session_id,
            config=config,
            agent_type=config.get("agent_type", "ppo"),
            total_steps=total_steps
        )
        self._sessions[session_id] = session
        self._websockets[session_id] = set()

        # Save initial state to persistent storage
        session.save_state()

        return session

    def get_session(self, session_id: str) -> Optional[BacktestSession]:
        """Get a session by ID."""
        return self._sessions.get(session_id)

    def restore_session_from_file(self, session_id: str) -> Optional[BacktestSession]:
        """
        尝试从持久化文件恢复session到内存。

        当WebSocket连接时，如果session不在内存中（例如服务器重启后），
        但子进程仍在运行且文件存在，则恢复session以允许重新连接。

        Args:
            session_id: Session identifier

        Returns:
            恢复的BacktestSession，如果文件不存在或状态无效则返回None
        """
        # 首先检查内存中是否已有
        if session_id in self._sessions:
            return self._sessions[session_id]

        # 从文件加载状态
        state = self._state_manager.load_state(session_id)
        if not state:
            print(f"[SessionManager] No persisted state found for {session_id}")
            return None

        # 只恢复running状态的session（其他状态不需要WebSocket）
        if state.status not in ("running", "pending"):
            print(f"[SessionManager] Session {session_id} status is '{state.status}', not restoring to memory")
            # 对于completed/failed/cancelled，仍然创建session以便查询结果
            if state.status in ("completed", "failed", "cancelled"):
                pass  # 继续创建session
            else:
                return None

        # 创建session对象
        try:
            status_enum = BacktestStatus(state.status)
        except ValueError:
            status_enum = BacktestStatus.RUNNING

        session = BacktestSession(
            session_id=state.session_id,
            status=status_enum,
            config=state.config,
            agent_type=state.agent_type,
            current_step=state.current_step,
            total_steps=state.total_steps,
            progress_percent=state.progress_percent,
            current_date=state.current_date,
            start_time=datetime.fromisoformat(state.start_time).timestamp() if state.start_time else time.time(),
            elapsed_time=state.elapsed_time,
            step_time_ms=state.step_time_ms,
            avg_step_time_ms=state.avg_step_time_ms,
            process_type="subprocess"  # 关键：标记为子进程模式，WebSocket将从文件读取状态
        )

        # 恢复result和error字段（修复：确保已完成的回测能显示结果）
        if hasattr(state, 'result') and state.result is not None:
            session.result = state.result
        if hasattr(state, 'error') and state.error is not None:
            session.error = state.error

        # 添加到内存管理
        self._sessions[session.session_id] = session
        self._websockets[session.session_id] = set()

        print(f"[SessionManager] Restored session from file: {session_id}, status={state.status}, "
              f"step={state.current_step}/{state.total_steps}, has_result={session.result is not None}")

        return session

    def cancel_session(self, session_id: str) -> bool:
        """Request cancellation of a session.

        Sets both cancel_requested and stop_requested flags to ensure
        that check_stop_requested() in backtest_process.py can detect
        the cancellation request regardless of which flag it checks.
        """
        session = self._sessions.get(session_id)
        if session and session.status in (BacktestStatus.PENDING, BacktestStatus.RUNNING):
            session.cancel_requested = True
            session.stop_requested = True  # 同时设置stop_requested，确保两个检查都能工作
            # 对于PENDING状态，直接标记为CANCELLED
            if session.status == BacktestStatus.PENDING:
                session.status = BacktestStatus.CANCELLED
            return True
        return False

    def start_session(self, session_id: str) -> bool:
        """Mark session as running."""
        session = self._sessions.get(session_id)
        if session:
            session.status = BacktestStatus.RUNNING
            session.start_time = time.time()
            return True
        return False

    def complete_session(
        self,
        session_id: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None
    ) -> None:
        """Mark session as completed or failed."""
        session = self._sessions.get(session_id)
        if session:
            session.elapsed_time = time.time() - session.start_time
            if error:
                session.status = BacktestStatus.FAILED
                session.error = error
            elif session.cancel_requested:
                session.status = BacktestStatus.CANCELLED
            else:
                session.status = BacktestStatus.COMPLETED
                session.result = result

            # Save final state to persistent storage with force=True
            # to bypass rate limiting and ensure final state is saved
            session.save_state(force=True)

    def save_progress(self, session_id: str, force: bool = False) -> bool:
        """
        Save session progress to persistent storage.

        Uses rate limiting to avoid too frequent saves (at most once per second).

        Args:
            session_id: Session identifier
            force: If True, ignore rate limiting and save immediately

        Returns:
            True if saved, False if rate limited
        """
        session = self._sessions.get(session_id)
        if not session:
            return False

        # Check if session is running
        if session.status != BacktestStatus.RUNNING:
            return False

        # Rate limiting: at most once per second
        if not force:
            now = time.time()
            if now - session.last_saved_time < 1.0:
                return False

        return session.save_state()

    async def add_websocket(self, session_id: str, websocket: WebSocket) -> bool:
        """Add a WebSocket connection for a session.

        Also starts the heartbeat task if this is the first connection.
        """
        if session_id not in self._sessions:
            return False

        async with self._lock:
            if session_id not in self._websockets:
                self._websockets[session_id] = set()
            self._websockets[session_id].add(websocket)

            # Track last activity time
            if session_id not in self._ws_last_activity:
                self._ws_last_activity[session_id] = {}
            self._ws_last_activity[session_id][websocket] = time.time()

            # Start heartbeat task if first connection
            if len(self._websockets[session_id]) == 1:
                self._start_heartbeat_task(session_id)

        return True

    def _start_heartbeat_task(self, session_id: str) -> None:
        """Start the heartbeat task for a session."""
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        """Background task to send heartbeats and clean up dead connections."""
        while True:
            try:
                await asyncio.sleep(WS_PING_INTERVAL)  # Ping more frequently for faster detection
                await self._send_pings_and_check()
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[SessionManager] Heartbeat error: {e}")

    async def _send_pings_and_check(self) -> None:
        """Send ping messages and check connection health."""
        now = time.time()
        dead_connections = []

        async with self._lock:
            for session_id in list(self._websockets.keys()):
                websockets = self._websockets.get(session_id, set()).copy()
                for ws in websockets:
                    # Initialize health tracking if needed
                    if session_id not in self._connection_health:
                        self._connection_health[session_id] = {}
                    if ws not in self._connection_health[session_id]:
                        self._connection_health[session_id][ws] = True

                    # Check if connection is dead based on last activity
                    last_active = self._ws_last_activity.get(session_id, {}).get(ws, now)
                    activity_timeout = now - last_active

                    if activity_timeout > WS_DEAD_TIMEOUT:
                        dead_connections.append((session_id, ws))
                        continue

                    # Send ping for faster dead connection detection
                    try:
                        await ws.send_json({
                            "type": "ping",
                            "session_id": session_id,
                            "timestamp": now
                        })
                        if session_id not in self._ping_times:
                            self._ping_times[session_id] = {}
                        self._ping_times[session_id][ws] = now
                    except Exception:
                        dead_connections.append((session_id, ws))

        # Clean up dead connections outside the lock
        for session_id, ws in dead_connections:
            await self.remove_websocket(session_id, ws)
            print(f"[SessionManager] Removed dead connection for session {session_id}")

    def _update_activity(self, session_id: str, websocket: WebSocket) -> None:
        """Update last activity time for a WebSocket connection."""
        if session_id in self._ws_last_activity:
            self._ws_last_activity[session_id][websocket] = time.time()

    async def remove_websocket(self, session_id: str, websocket: WebSocket) -> None:
        """Remove a WebSocket connection and its activity tracking."""
        async with self._lock:
            if session_id in self._websockets:
                self._websockets[session_id].discard(websocket)

            # Clean up activity tracking
            if session_id in self._ws_last_activity:
                self._ws_last_activity[session_id].pop(websocket, None)
                # Clean up empty dict
                if not self._ws_last_activity[session_id]:
                    del self._ws_last_activity[session_id]

            # Clean up ping tracking
            if session_id in self._ping_times:
                self._ping_times[session_id].pop(websocket, None)
                if not self._ping_times[session_id]:
                    del self._ping_times[session_id]

            # Clean up health tracking
            if session_id in self._connection_health:
                self._connection_health[session_id].pop(websocket, None)
                if not self._connection_health[session_id]:
                    del self._connection_health[session_id]

    async def broadcast_progress(self, session_id: str) -> None:
        """Broadcast progress update to all connected WebSockets."""
        session = self._sessions.get(session_id)
        if not session:
            return

        websockets = self._websockets.get(session_id, set()).copy()
        if not websockets:
            return

        data = session.to_progress_dict()

        # Send to all connected clients with timeout
        dead_sockets = []
        for ws in websockets:
            try:
                await asyncio.wait_for(ws.send_json(data), timeout=5.0)
                # Update activity on successful send
                self._update_activity(session_id, ws)
            except asyncio.TimeoutError:
                print(f"[SessionManager] WebSocket send timeout for {session_id}, marking as dead")
                dead_sockets.append(ws)
            except Exception:
                dead_sockets.append(ws)

        # Clean up dead connections
        for ws in dead_sockets:
            await self.remove_websocket(session_id, ws)

    async def broadcast_immediate(self, session_id: str, data: Dict[str, Any]) -> bool:
        """
        Broadcast data immediately to all connected WebSockets.
        Used for streaming LLM reasoning in real-time.

        Args:
            session_id: Session ID
            data: Data to broadcast

        Returns:
            True if broadcast was sent, False if no connections
        """
        session = self._sessions.get(session_id)
        if not session:
            return False

        websockets = self._websockets.get(session_id, set()).copy()
        if not websockets:
            return False

        # Add session info to data
        data["session_id"] = session_id
        data["type"] = data.get("type", "streaming")

        # Send to all connected clients with timeout
        dead_sockets = []
        for ws in websockets:
            try:
                await asyncio.wait_for(ws.send_json(data), timeout=5.0)
                # Update activity on successful send
                self._update_activity(session_id, ws)
            except asyncio.TimeoutError:
                print(f"[SessionManager] WebSocket send timeout for {session_id}, marking as dead")
                dead_sockets.append(ws)
            except Exception:
                dead_sockets.append(ws)

        # Clean up dead connections
        for ws in dead_sockets:
            await self.remove_websocket(session_id, ws)

        return True

    async def broadcast_completion(self, session_id: str) -> None:
        """Broadcast completion to all connected WebSockets."""
        session = self._sessions.get(session_id)
        if not session:
            return

        websockets = self._websockets.get(session_id, set()).copy()
        if not websockets:
            return

        data = session.to_complete_dict()

        # Send to all connected clients with timeout
        dead_sockets = []
        for ws in websockets:
            try:
                await asyncio.wait_for(ws.send_json(data), timeout=5.0)
                # Update activity on successful send
                self._update_activity(session_id, ws)
            except asyncio.TimeoutError:
                print(f"[SessionManager] WebSocket completion send timeout for {session_id}")
                dead_sockets.append(ws)
            except Exception:
                dead_sockets.append(ws)

        # Clean up dead connections
        for ws in dead_sockets:
            await self.remove_websocket(session_id, ws)

    def cleanup_session(self, session_id: str, max_age_seconds: int = 3600) -> None:
        """Clean up old sessions."""
        session = self._sessions.get(session_id)
        if session and session.status in (BacktestStatus.COMPLETED, BacktestStatus.CANCELLED, BacktestStatus.FAILED):
            if time.time() - session.start_time > max_age_seconds:
                del self._sessions[session_id]
                if session_id in self._websockets:
                    del self._websockets[session_id]
                # Clean up all tracking dicts
                if session_id in self._ws_last_activity:
                    del self._ws_last_activity[session_id]
                if session_id in self._ping_times:
                    del self._ping_times[session_id]
                if session_id in self._connection_health:
                    del self._connection_health[session_id]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all associated data files.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted, False if not found
        """
        print(f"[SessionManager] Deleting session: {session_id}")

        # 删除内存中的会话
        session_existed = session_id in self._sessions
        if session_existed:
            del self._sessions[session_id]
            print(f"[SessionManager] Removed session from memory: {session_id}")
        if session_id in self._websockets:
            del self._websockets[session_id]
        # Clean up activity tracking
        if session_id in self._ws_last_activity:
            del self._ws_last_activity[session_id]

        # 删除持久化状态文件
        state_deleted = self._state_manager.delete_state(session_id)
        print(f"[SessionManager] State file deleted: {state_deleted}")

        # 删除LLM/PPO回测数据目录 (通用目录，两种agent都可能使用)
        try:
            from .llm_data_saver import delete_llm_data
            llm_deleted = delete_llm_data(session_id)
            print(f"[SessionManager] LLM data deleted: {llm_deleted}")
        except ImportError:
            # Fallback: 手动删除数据目录
            import os
            llm_data_dir = Path(os.path.dirname(os.path.abspath(__file__))) / ".." / "llm_backtest_data" / session_id
            if llm_data_dir.exists():
                shutil.rmtree(llm_data_dir)
                print(f"[SessionManager] Manually deleted LLM data dir: {llm_data_dir}")
        except Exception as e:
            print(f"[SessionManager] Error deleting LLM data: {e}")

        return True

    def list_sessions(self) -> List[Dict[str, Any]]:
        """List all active sessions."""
        return [
            {
                "session_id": s.session_id,
                "status": s.status.value,
                "agent_type": s.agent_type,
                "progress_percent": s.progress_percent
            }
            for s in self._sessions.values()
        ]

    def restore_running_sessions(self) -> List[Dict[str, Any]]:
        """
        Restore running sessions from persistent state on server startup.

        Returns:
            List of restored session info dicts
        """
        running_states = self._state_manager.list_running_states()
        restored = []

        for state in running_states:
            # Create a new session with the restored state
            session = BacktestSession(
                session_id=state.session_id,
                status=BacktestStatus.RUNNING,  # Mark as running for reconnection
                config=state.config,
                agent_type=state.agent_type,
                current_step=state.current_step,
                total_steps=state.total_steps,
                progress_percent=state.progress_percent,
                current_date=state.current_date,
                start_time=datetime.fromisoformat(state.start_time).timestamp() if state.start_time else time.time(),
                elapsed_time=state.elapsed_time,
                step_time_ms=state.step_time_ms,
                avg_step_time_ms=state.avg_step_time_ms
            )

            # 恢复result和error字段
            if hasattr(state, 'result') and state.result is not None:
                session.result = state.result
            if hasattr(state, 'error') and state.error is not None:
                session.error = state.error

            self._sessions[session.session_id] = session
            self._websockets[session.session_id] = set()

            restored.append({
                "session_id": session.session_id,
                "status": session.status.value,
                "agent_type": session.agent_type,
                "progress_percent": session.progress_percent,
                "current_step": session.current_step,
                "total_steps": session.total_steps,
                "current_date": session.current_date
            })

            print(f"[BacktestSessionManager] Restored session: {session.session_id}")

        return restored


# Singleton accessor
_manager: Optional[BacktestSessionManager] = None


def get_session_manager() -> BacktestSessionManager:
    """Get the singleton session manager."""
    global _manager
    if _manager is None:
        _manager = BacktestSessionManager()
    return _manager
