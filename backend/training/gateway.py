"""
Training Gateway - Event-driven WebSocket broadcasting for training progress.

This module provides a gateway for managing WebSocket connections and broadcasting
training progress updates to all connected clients in real-time.
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Set, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from fastapi import WebSocket
import asyncio

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.state_io import read_json_with_retry
from streaming.event_bus import get_event_bus


class TrainingGatewayStatus(Enum):
    """Training session status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TrainingGatewaySession:
    """Represents a training session for WebSocket gateway."""
    session_id: str
    status: TrainingGatewayStatus = TrainingGatewayStatus.PENDING

    # Progress tracking
    current_episode: int = 0
    current_step: int = 0
    total_steps: int = 0
    total_reward: float = 0

    # Timing
    start_time: Optional[float] = None
    elapsed_time: float = 0

    # State file tracking
    last_state_update: float = 0
    last_step: int = 0

    # Config (for reference)
    config: Dict[str, Any] = field(default_factory=dict)
    stage1_sampling: Dict[str, Any] = field(default_factory=dict)

    def update_from_state(self, state: dict) -> bool:
        """Update session from state file.

        Returns:
            True if significant update occurred (step changed, val metrics updated, etc.)
        """
        self.status = TrainingGatewayStatus(state.get('status', 'pending'))
        old_step = self.current_step
        self.current_episode = state.get('current_episode', 0)
        self.current_step = state.get('current_step', 0)
        self.total_steps = state.get('total_steps', 0)
        self.total_reward = state.get('total_reward', 0)
        self.config = state.get('config', {})
        sampling = state.get('stage1_sampling', {})
        if not isinstance(sampling, dict):
            sampling = {}
        self.stage1_sampling = sampling

        # Update timing
        start_time = state.get('start_time')
        if start_time:
            try:
                self.start_time = datetime.fromisoformat(start_time).timestamp()
                self.elapsed_time = time.time() - self.start_time
            except:
                pass

        sampling_signature = (
            sampling.get('phase'),
            sampling.get('round'),
            sampling.get('collected_batches'),
            sampling.get('target_batches'),
            sampling.get('collect_steps'),
            sampling.get('progress_percent'),
            sampling.get('last_message')
        )

        # Check for update - also check stage1_train_steps_done and val metrics
        updated = (
            self.current_step != old_step or
            state.get('stage1_train_steps_done', 0) != getattr(self, '_last_stage1_steps', 0) or
            state.get('stage1_val_last_step', 0) != getattr(self, '_last_val_step', 0) or
            len(state.get('stage1_val_metrics_history', [])) != getattr(self, '_last_val_count', 0) or
            sampling_signature != getattr(self, '_last_sampling_signature', None)
        )

        # Track last values for next comparison
        self._last_stage1_steps = state.get('stage1_train_steps_done', 0)
        self._last_val_step = state.get('stage1_val_last_step', 0)
        self._last_val_count = len(state.get('stage1_val_metrics_history', []))
        self._last_sampling_signature = sampling_signature

        self.last_step = self.current_step
        self.last_state_update = time.time()

        return updated

    def to_progress_dict(self) -> Dict[str, Any]:
        """Convert to progress update dict for WebSocket."""
        elapsed = self.elapsed_time
        if self.start_time:
            elapsed = time.time() - self.start_time

        # Estimate remaining time
        estimated_remaining = 0.0
        if self.current_step > 0 and self.total_steps > 0:
            time_per_step = elapsed / self.current_step
            remaining_steps = self.total_steps - self.current_step
            estimated_remaining = time_per_step * remaining_steps

        # Build progress dict
        progress = {
            "type": "progress",
            "session_id": self.session_id,
            "status": self.status.value,
            "current_episode": self.current_episode,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "total_reward": round(self.total_reward, 4) if self.total_reward else 0.0,
            "progress_percent": round(self.current_step / self.total_steps * 100, 1) if self.total_steps > 0 else 0.0,
            "elapsed_time": round(elapsed, 1),
            "estimated_remaining": round(estimated_remaining, 1) if estimated_remaining > 0 else None,
            "timestamp": datetime.now().isoformat()
        }

        # Include config if available
        if self.config:
            progress["config"] = self.config

        # Include Stage1 training progress if available
        if hasattr(self, '_last_stage1_steps') and self._last_stage1_steps > 0:
            progress["stage1_train_steps_done"] = self._last_stage1_steps
            progress["stage1_val_last_step"] = getattr(self, '_last_val_step', 0)

        if self.stage1_sampling:
            progress["stage1_sampling"] = self.stage1_sampling

        # Include metrics history reference
        if self.current_step > 0 or (hasattr(self, '_last_val_count') and self._last_val_count > 0):
            progress["has_updates"] = True

        return progress

    def to_complete_dict(self) -> Dict[str, Any]:
        """Convert to completion dict for WebSocket."""
        elapsed = self.elapsed_time
        if self.start_time:
            elapsed = time.time() - self.start_time

        return {
            "type": "completed",
            "session_id": self.session_id,
            "status": self.status.value,
            "current_episode": self.current_episode,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "total_reward": self.total_reward,
            "elapsed_time": round(elapsed, 1),
            "error_message": None  # Will be filled if failed
        }


class TrainingGateway:
    """
    Singleton gateway for managing training WebSocket connections.

    Features:
    - Multiple client connections per session
    - Event-driven broadcasting when state changes
    - Background file watcher for subprocess training
    - Automatic reconnection support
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

        # Session tracking
        self._sessions: Dict[str, TrainingGatewaySession] = {}

        # WebSocket connections: session_id -> set of websockets
        self._websockets: Dict[str, Set[WebSocket]] = {}

        # Event queues for SSE subscriptions: session_id -> asyncio.Queue
        self._event_queues: Dict[str, asyncio.Queue] = {}

        # Lock for thread-safe operations - lazy init in async context
        self._lock: Optional[asyncio.Lock] = None

        # File watcher task
        self._watcher_task: Optional[asyncio.Task] = None
        self._watcher_running = False

        # State directory
        self._state_dir = Path("./training_state")
        self._state_dir.mkdir(exist_ok=True)

        # Polling interval for file changes (seconds)
        self._poll_interval = 0.3

        # Event bus for SSE
        self._event_bus = get_event_bus()

        self._initialized = True
        print("[TrainingGateway] Initialized")

    async def _get_lock(self) -> asyncio.Lock:
        """Get or create lock (lazy initialization in async context)."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def start_watcher(self):
        """Start the background file watcher if not already running."""
        if self._watcher_running:
            return

        self._watcher_running = True
        self._watcher_task = asyncio.create_task(self._file_watcher())
        print("[TrainingGateway] File watcher started")

    async def stop_watcher(self):
        """Stop the background file watcher."""
        self._watcher_running = False
        if self._watcher_task:
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except asyncio.CancelledError:
                pass
        print("[TrainingGateway] File watcher stopped")

    async def _file_watcher(self):
        """Background task that watches for state file changes."""
        print("[TrainingGateway] File watcher loop started")

        # First pass: register any existing running sessions
        print("[TrainingGateway] Scanning for existing training sessions...")
        try:
            for state_file in self._state_dir.glob("*.json"):
                if state_file.name.endswith("_checkpoint.pth"):
                    continue
                try:
                    session_id = state_file.stem
                    state = read_json_with_retry(
                        state_file,
                        retries=3,
                        delay_ms=20,
                        context=session_id
                    )
                    if state and state.get('status') == 'running':
                        # This is a running session
                        session = TrainingGatewaySession(
                            session_id=session_id,
                            config=state.get('config', {})
                        )
                        session.update_from_state(state)

                        async with (await self._get_lock()):
                            self._sessions[session_id] = session
                            self._websockets[session_id] = set()

                        print(f"[TrainingGateway] Found running session: {session_id}, step={session.current_step}")
                except Exception as e:
                    print(f"[TrainingGateway] Error scanning session {state_file.stem}: {e}")
        except Exception as e:
            print(f"[TrainingGateway] Error scanning state directory: {e}")

        while self._watcher_running:
            try:
                # Check each active session for updates
                async with (await self._get_lock()):
                    session_ids = list(self._sessions.keys())

                for session_id in session_ids:
                    try:
                        state_file = self._state_dir / f"{session_id}.json"
                        if state_file.exists():
                            # Check file modification time
                            mtime = state_file.stat().st_mtime

                            session = self._sessions.get(session_id)
                            if session and mtime > session.last_state_update:
                                # File has been modified, read new state
                                state = read_json_with_retry(
                                    state_file,
                                    retries=3,
                                    delay_ms=20,
                                    context=session_id
                                )
                                if state:
                                    updated = session.update_from_state(state)

                                    # Broadcast if significant update
                                    if updated:
                                        await self._broadcast_progress(session_id)

                                    # Check for completion
                                    if session.status in (TrainingGatewayStatus.COMPLETED,
                                                          TrainingGatewayStatus.FAILED,
                                                          TrainingGatewayStatus.CANCELLED):
                                        await self._broadcast_completion(session_id)
                                        # Remove from active sessions after a delay
                                        asyncio.create_task(self._cleanup_session_delay(session_id, delay=5))
                    except Exception as e:
                        # Log but continue watching other sessions
                        print(f"[TrainingGateway] Error checking session {session_id}: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[TrainingGateway] File watcher error: {e}")

            # Wait before next poll
            await asyncio.sleep(self._poll_interval)

        print("[TrainingGateway] File watcher loop stopped")

    async def _cleanup_session_delay(self, session_id: str, delay: float = 5):
        """Cleanup session after delay (to allow final WebSocket messages to be received)."""
        await asyncio.sleep(delay)
        async with (await self._get_lock()):
            if session_id in self._sessions:
                # Only cleanup if status is terminal
                session = self._sessions[session_id]
                if session.status in (TrainingGatewayStatus.COMPLETED,
                                      TrainingGatewayStatus.FAILED,
                                      TrainingGatewayStatus.CANCELLED):
                    # Keep session but remove from active tracking
                    pass  # Keep session data for now

    def register_session(self, session_id: str, config: Dict[str, Any] = None):
        """Register a new session for WebSocket tracking."""
        async def _register():
            async with (await self._get_lock()):
                if session_id not in self._sessions:
                    self._sessions[session_id] = TrainingGatewaySession(
                        session_id=session_id,
                        config=config or {}
                    )
                    self._websockets[session_id] = set()
                    print(f"[TrainingGateway] Registered session: {session_id}")

        asyncio.create_task(_register())

    def unregister_session(self, session_id: str):
        """Unregister a session."""
        async def _unregister():
            async with (await self._get_lock()):
                if session_id in self._sessions:
                    del self._sessions[session_id]
                if session_id in self._websockets:
                    del self._websockets[session_id]
                print(f"[TrainingGateway] Unregistered session: {session_id}")

        asyncio.create_task(_unregister())

    async def add_websocket(self, session_id: str, websocket: WebSocket) -> bool:
        """Add a WebSocket connection for a session."""
        async with (await self._get_lock()):
            # Ensure session exists
            if session_id not in self._sessions:
                # Try to load from state file
                state_file = self._state_dir / f"{session_id}.json"
                if state_file.exists():
                    state = read_json_with_retry(state_file, retries=3, delay_ms=20, context=session_id)
                    if state:
                        session = TrainingGatewaySession(session_id=session_id, config=state.get('config', {}))
                        session.update_from_state(state)
                        self._sessions[session_id] = session
                        print(f"[TrainingGateway] Loaded existing session: {session_id}")
                    else:
                        return False
                else:
                    return False

            if session_id not in self._websockets:
                self._websockets[session_id] = set()
            self._websockets[session_id].add(websocket)

            # Start watcher if first connection
            if len(self._websockets[session_id]) == 1:
                await self.start_watcher()

            print(f"[TrainingGateway] WebSocket added for session {session_id}, total connections: {len(self._websockets[session_id])}")
            return True

    async def remove_websocket(self, session_id: str, websocket: WebSocket):
        """Remove a WebSocket connection."""
        async with (await self._get_lock()):
            if session_id in self._websockets:
                self._websockets[session_id].discard(websocket)
                print(f"[TrainingGateway] WebSocket removed for session {session_id}, remaining: {len(self._websockets[session_id])}")

    async def _broadcast_progress(self, session_id: str):
        """Broadcast progress update to all connected WebSockets and SSE."""
        session = self._sessions.get(session_id)
        if not session:
            return

        websockets = self._websockets.get(session_id, set()).copy()

        data = session.to_progress_dict()

        # Publish to Event Bus for SSE
        self._publish_event_to_bus(session_id, "progress", data)

        # Also push to event queues for SSE subscribers
        event_queue = self._event_queues.get(session_id)
        if event_queue:
            try:
                await event_queue.put({"type": "progress", "payload": data})
            except Exception as e:
                print(f"[TrainingGateway] Error pushing to event queue: {e}")

        if not websockets:
            return

        dead_sockets = []
        for ws in websockets:
            try:
                await ws.send_json(data)
            except Exception:
                dead_sockets.append(ws)

        # Clean up dead connections
        for ws in dead_sockets:
            await self.remove_websocket(session_id, ws)

    async def _broadcast_completion(self, session_id: str):
        """Broadcast completion message to all connected WebSockets and SSE."""
        session = self._sessions.get(session_id)
        if not session:
            return

        websockets = self._websockets.get(session_id, set()).copy()

        data = session.to_complete_dict()

        # Publish to Event Bus for SSE
        event_type = "completed" if session.status.value == "completed" else "error"
        if session.status.value == "failed":
            event_type = "error"
            data["error_message"] = data.get("error_message", "Training failed")
        self._publish_event_to_bus(session_id, event_type, data)

        # Also push to event queues for SSE subscribers
        event_queue = self._event_queues.get(session_id)
        if event_queue:
            try:
                await event_queue.put({"type": event_type, "payload": data})
            except Exception as e:
                print(f"[TrainingGateway] Error pushing to event queue: {e}")

        if not websockets:
            return

        for ws in websockets:
            try:
                await ws.send_json(data)
            except Exception:
                pass

        print(f"[TrainingGateway] Broadcast completion for session {session_id}")

    async def subscribe_to_events(self, session_id: str, event_queue: asyncio.Queue):
        """Subscribe to training events for SSE.

        Args:
            session_id: The training session ID
            event_queue: Queue to receive event notifications
        """
        async with (await self._get_lock()):
            self._event_queues[session_id] = event_queue
            # Start watcher if not running
            await self.start_watcher()
            print(f"[TrainingGateway] Subscribed to events for session {session_id}")

    async def unsubscribe_from_events(self, session_id: str):
        """Unsubscribe from training events for SSE."""
        async with (await self._get_lock()):
            if session_id in self._event_queues:
                del self._event_queues[session_id]
                print(f"[TrainingGateway] Unsubscribed from events for session {session_id}")

    def _publish_event_to_bus(self, session_id: str, event_type: str, data: Dict[str, Any]):
        """Publish training event to Event Bus for SSE."""
        try:
            # Publish to event bus
            self._event_bus.publish(session_id, event_type, data)
        except Exception as e:
            print(f"[TrainingGateway] Error publishing event to bus: {e}")

    async def broadcast_message(self, session_id: str, message: Dict[str, Any]):
        """Broadcast a custom message to all connected WebSockets."""
        websockets = self._websockets.get(session_id, set()).copy()
        if not websockets:
            return

        dead_sockets = []
        for ws in websockets:
            try:
                await ws.send_json(message)
            except Exception:
                dead_sockets.append(ws)

        for ws in dead_sockets:
            await self.remove_websocket(session_id, ws)

    def get_session(self, session_id: str) -> Optional[TrainingGatewaySession]:
        """Get session info."""
        return self._sessions.get(session_id)

    def get_connection_count(self, session_id: str) -> int:
        """Get number of WebSocket connections for a session."""
        return len(self._websockets.get(session_id, set()))

    def list_active_sessions(self) -> list:
        """List all active sessions with connection counts."""
        return [
            {
                "session_id": session_id,
                "status": session.status.value,
                "current_step": session.current_step,
                "total_steps": session.total_steps,
                "connections": self.get_connection_count(session_id)
            }
            for session_id, session in self._sessions.items()
        ]


# Singleton accessor
_gateway: Optional[TrainingGateway] = None


def get_training_gateway() -> TrainingGateway:
    """Get the singleton training gateway."""
    global _gateway
    if _gateway is None:
        _gateway = TrainingGateway()
    return _gateway
