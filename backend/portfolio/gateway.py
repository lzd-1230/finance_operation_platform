"""
Portfolio Training Gateway - Event-driven SSE/WebSocket broadcasting for portfolio training progress.

复用 training/gateway.py 的模式，为组合训练提供实时进度推送功能。
支持 SSE (Server-Sent Events) 和 Event Bus 集成。
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Set, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from fastapi import WebSocket

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio.state_io import read_json_with_retry, get_state_dir, load_state

# Import Event Bus for SSE support
try:
    from streaming.event_bus import get_event_bus, EventBus
    EVENT_BUS_AVAILABLE = True
except ImportError:
    EVENT_BUS_AVAILABLE = False
    EventBus = None


class PortfolioGatewayStatus(Enum):
    """Portfolio training session status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PortfolioGatewaySession:
    """Represents a portfolio training session for WebSocket gateway."""
    session_id: str
    status: PortfolioGatewayStatus = PortfolioGatewayStatus.PENDING

    # Progress tracking
    current_episode: int = 0
    total_episodes: int = 0
    total_reward: float = 0
    best_reward: float = 0

    # Training specifics
    curriculum_phase: str = "A"  # 'A' or 'B'
    portfolio_value: float = 0
    portfolio_return: float = 0
    cash_ratio: float = 0

    # Step-level information (for real-time display)
    current_step: int = 0
    step_reward: float = 0
    cash: float = 0
    current_holdings: Dict[str, int] = field(default_factory=dict)
    current_weights: Dict[str, float] = field(default_factory=dict)
    current_target_weights: Dict[str, float] = field(default_factory=dict)
    current_weight_delta: Dict[str, float] = field(default_factory=dict)
    current_uncertainty_exposure: float = 0.0
    current_l1_weight_change: float = 0.0
    current_turnover: float = 0.0
    current_actual_trade_step: bool = False
    action_summary: str = ""

    # Episode history (for chart updates)
    episode_history: List[Dict[str, Any]] = field(default_factory=list)

    # Timing
    start_time: Optional[float] = None
    elapsed_time: float = 0

    # State file tracking
    last_state_update: float = 0
    last_episode: int = 0

    # Config (for reference)
    config: Dict[str, Any] = field(default_factory=dict)

    def update_from_state(self, state: dict) -> bool:
        """Update session from state file.

        Returns:
            True if significant update occurred (episode changed, etc.)
        """
        old_episode = self.current_episode
        old_step = self.current_step
        old_weights = self.current_weights.copy() if self.current_weights else {}
        old_target_weights = self.current_target_weights.copy() if self.current_target_weights else {}
        old_weight_delta = self.current_weight_delta.copy() if self.current_weight_delta else {}
        old_holdings = self.current_holdings.copy() if self.current_holdings else {}
        self.status = PortfolioGatewayStatus(state.get('status', 'pending'))
        self.current_episode = state.get('episode', 0)
        self.total_episodes = state.get('total_episodes', 0)
        self.total_reward = state.get('current_reward', 0)
        self.best_reward = state.get('best_reward', 0)
        self.curriculum_phase = state.get('curriculum_phase', 'A')
        self.portfolio_value = state.get('portfolio_value', 0)
        self.portfolio_return = state.get('portfolio_return', 0)
        self.cash_ratio = state.get('cash_ratio', 0)
        self.config = state.get('config', {})

        # Update step-level information
        self.current_step = state.get('current_step', 0)
        self.step_reward = state.get('step_reward', 0)
        self.cash = state.get('cash', 0)
        self.current_holdings = state.get('current_holdings', {})
        self.current_weights = state.get('current_weights', {})
        self.current_target_weights = state.get('current_target_weights', {})
        self.current_weight_delta = state.get('current_weight_delta', {})
        self.current_uncertainty_exposure = float(state.get('current_uncertainty_exposure', 0.0))
        self.current_l1_weight_change = float(state.get('current_l1_weight_change', 0.0))
        self.current_turnover = float(state.get('current_turnover', 0.0))
        self.current_actual_trade_step = bool(state.get('current_actual_trade_step', False))
        self.action_summary = state.get('action_summary', '')

        # Update episode history (for chart updates)
        self.episode_history = state.get('episode_history', [])

        # Update timing
        start_time = state.get('start_time')
        if start_time:
            try:
                if isinstance(start_time, str):
                    self.start_time = datetime.fromisoformat(start_time).timestamp()
                else:
                    self.start_time = float(start_time)
                self.elapsed_time = time.time() - self.start_time
            except:
                pass

        # Check if weights or holdings changed (for real-time weight chart updates)
        weights_changed = self.current_weights != old_weights
        target_weights_changed = self.current_target_weights != old_target_weights
        weight_delta_changed = self.current_weight_delta != old_weight_delta
        holdings_changed = self.current_holdings != old_holdings

        # Check for update (including weight/holdings changes for real-time chart updates)
        updated = (
            self.current_episode != old_episode or
            self.current_step != old_step or
            self.total_reward != getattr(self, '_last_total_reward', 0) or
            self.status != getattr(self, '_last_status', PortfolioGatewayStatus.PENDING) or
            weights_changed or
            target_weights_changed or
            weight_delta_changed or
            holdings_changed
        )

        # Track last values for next comparison
        self._last_total_reward = self.total_reward
        self._last_status = self.status
        self.last_episode = self.current_episode
        self.last_state_update = time.time()

        return updated

    def to_progress_dict(self) -> Dict[str, Any]:
        """Convert to progress update dict for WebSocket."""
        elapsed = self.elapsed_time
        if self.start_time:
            elapsed = time.time() - self.start_time

        # Estimate remaining time
        estimated_remaining = 0.0
        if self.current_episode > 0 and self.total_episodes > 0:
            time_per_episode = elapsed / self.current_episode
            remaining_episodes = self.total_episodes - self.current_episode
            estimated_remaining = time_per_episode * remaining_episodes

        # Build progress dict
        progress = {
            "type": "progress",
            "session_id": self.session_id,
            "status": self.status.value,
            "current_episode": self.current_episode,
            "total_episodes": self.total_episodes,
            "total_reward": round(self.total_reward, 4) if self.total_reward else 0.0,
            "best_reward": round(self.best_reward, 4) if self.best_reward else 0.0,
            "curriculum_phase": self.curriculum_phase,
            "portfolio_value": round(self.portfolio_value, 2),
            "portfolio_return": round(self.portfolio_return * 100, 2) if self.portfolio_return else 0.0,
            "cash_ratio": round(self.cash_ratio * 100, 1) if self.cash_ratio else 0.0,
            "progress_percent": round(self.current_episode / self.total_episodes * 100, 1) if self.total_episodes > 0 else 0.0,
            "elapsed_time": round(elapsed, 1),
            "estimated_remaining": round(estimated_remaining, 1) if estimated_remaining > 0 else None,
            "timestamp": datetime.now().isoformat(),
            # Step-level information
            "current_step": self.current_step,
            "step_reward": round(self.step_reward, 4) if self.step_reward else 0.0,
            "cash": round(self.cash, 2) if self.cash else 0.0,
            "current_holdings": self.current_holdings,
            "current_weights": {k: round(v, 4) for k, v in self.current_weights.items()} if self.current_weights else {},
            "current_target_weights": {k: round(v, 4) for k, v in self.current_target_weights.items()} if self.current_target_weights else {},
            "current_weight_delta": {k: round(v, 4) for k, v in self.current_weight_delta.items()} if self.current_weight_delta else {},
            "current_uncertainty_exposure": round(self.current_uncertainty_exposure, 4),
            "current_l1_weight_change": round(self.current_l1_weight_change, 4),
            "current_turnover": round(self.current_turnover, 6),
            "current_actual_trade_step": self.current_actual_trade_step,
            "action_summary": self.action_summary,
        }

        # Add latest episode stats if available (for chart updates)
        if self.episode_history and len(self.episode_history) > 0:
            latest_episode = self.episode_history[-1]
            progress["episode_stats"] = {
                "episode": latest_episode.get("episode"),
                "cash_ratio": latest_episode.get("cash_ratio"),
                "max_drawdown": latest_episode.get("max_drawdown"),
                "reward_breakdown": latest_episode.get("reward_breakdown"),
                "reward_breakdown_mode": latest_episode.get("reward_breakdown_mode"),
                "has_details": latest_episode.get("has_details"),
                "trade_frequency": latest_episode.get("trade_frequency"),
                "rebalance_frequency": latest_episode.get("rebalance_frequency"),
                "actual_trade_frequency": latest_episode.get("actual_trade_frequency"),
                "avg_turnover": latest_episode.get("avg_turnover"),
                "avg_l1_weight_change": latest_episode.get("avg_l1_weight_change"),
                "portfolio_value": latest_episode.get("portfolio_value"),
                "portfolio_return": latest_episode.get("portfolio_return"),
                "total_reward": latest_episode.get("total_reward"),
            }

        # Include config if available
        if self.config:
            progress["config"] = self.config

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
            "total_episodes": self.total_episodes,
            "total_reward": self.total_reward,
            "best_reward": self.best_reward,
            "portfolio_value": self.portfolio_value,
            "portfolio_return": self.portfolio_return,
            "elapsed_time": round(elapsed, 1),
            "error_message": None  # Will be filled if failed
        }


class PortfolioTrainingGateway:
    """
    Singleton gateway for managing portfolio training SSE/WebSocket connections.

    Features:
    - Multiple client connections per session
    - Event-driven broadcasting when state changes
    - Background file watcher for subprocess training
    - Automatic reconnection support
    - SSE support via Event Bus integration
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
        self._sessions: Dict[str, PortfolioGatewaySession] = {}

        # WebSocket connections: session_id -> set of websockets
        self._websockets: Dict[str, Set[WebSocket]] = {}

        # Event queues for SSE: session_id -> asyncio.Queue
        self._event_queues: Dict[str, asyncio.Queue] = {}

        # Event Bus for SSE (optional)
        self._event_bus = None
        if EVENT_BUS_AVAILABLE:
            try:
                self._event_bus = get_event_bus()
            except Exception as e:
                print(f"[PortfolioTrainingGateway] Warning: Event Bus not available: {e}")

        # Lock for thread-safe operations - lazy init in async context
        self._lock: Optional[asyncio.Lock] = None

        # File watcher task
        self._watcher_task: Optional[asyncio.Task] = None
        self._watcher_running = False

        # State directory
        self._state_dir = get_state_dir()

        # Polling interval for file changes (seconds)
        # Keep at 1.0s for reasonable responsiveness without excessive CPU
        self._poll_interval = 1.0

        # Broadcast every poll during training (no throttling) for smooth progress updates
        # The file watcher already checks mtime to avoid unnecessary processing
        self._broadcast_interval = 1  # broadcast every poll for timely progress updates
        self._poll_counter = {}

        # Track terminal state broadcasts to ensure exactly-once delivery
        self._terminal_broadcasts: Dict[str, bool] = {}

        self._initialized = True
        print("[PortfolioTrainingGateway] Initialized")

    def register_event_queue(self, session_id: str, queue: asyncio.Queue):
        """Register an event queue for SSE subscribers."""
        self._event_queues[session_id] = queue
        print(f"[PortfolioTrainingGateway] Event queue registered for session: {session_id}")

    def unregister_event_queue(self, session_id: str):
        """Unregister an event queue for SSE subscribers."""
        if session_id in self._event_queues:
            del self._event_queues[session_id]
            print(f"[PortfolioTrainingGateway] Event queue unregistered for session: {session_id}")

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
        print("[PortfolioTrainingGateway] File watcher started")

    async def stop_watcher(self):
        """Stop the background file watcher."""
        self._watcher_running = False
        if self._watcher_task:
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except asyncio.CancelledError:
                pass
        print("[PortfolioTrainingGateway] File watcher stopped")

    async def _file_watcher(self):
        """Background task that watches for state file changes."""
        print("[PortfolioTrainingGateway] File watcher loop started")

        # First pass: register any existing running sessions
        print("[PortfolioTrainingGateway] Scanning for existing portfolio training sessions...")
        try:
            for state_file in self._state_dir.glob("*.json"):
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
                        session = PortfolioGatewaySession(
                            session_id=session_id,
                            config=state.get('config', {})
                        )
                        session.update_from_state(state)

                        async with (await self._get_lock()):
                            self._sessions[session_id] = session
                            self._websockets[session_id] = set()

                        print(f"[PortfolioTrainingGateway] Found running session: {session_id}, episode={session.current_episode}")
                except Exception as e:
                    print(f"[PortfolioTrainingGateway] Error scanning session {state_file.stem}: {e}")
        except Exception as e:
            print(f"[PortfolioTrainingGateway] Error scanning state directory: {e}")

        while self._watcher_running:
            try:
                # Check each active session for updates
                async with (await self._get_lock()):
                    session_ids = list(self._sessions.keys())

                for session_id in session_ids:
                    try:
                        # Use load_state which prefers database over JSON
                        state = load_state(session_id)
                        if not state:
                            continue

                        # Get session
                        session = self._sessions.get(session_id)
                        if not session:
                            continue

                        # Check if process is still alive
                        pid = session.config.get('pid') if session.config else None
                        if pid:
                            try:
                                import os
                                # Windows-compatible process check
                                import subprocess
                                try:
                                    # On Windows, use tasklist to check if process exists
                                    result = subprocess.run(
                                        ['tasklist', '/FI', f'PID eq {pid}'],
                                        capture_output=True,
                                        text=True,
                                        timeout=2
                                    )
                                    # If PID not in output, process is dead
                                    if pid not in result.stdout:
                                        print(f"[PortfolioTrainingGateway] Process {pid} for session {session_id} is dead, marking as failed")
                                        session.status = PortfolioGatewayStatus.FAILED
                                        session.error_message = "Training process died unexpectedly"
                                        await self._broadcast_completion(session_id)
                                        continue
                                except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
                                    # Fallback: try importing psutil or skip check
                                    pass
                            except Exception:
                                pass

                        # Check if state has been updated (use last_updated timestamp)
                        state_last_updated = state.get('last_updated', 0)
                        # Ensure both values are comparable (convert to float)
                        try:
                            # Convert state_last_updated to float
                            if state_last_updated is None:
                                state_last_updated = 0
                            elif isinstance(state_last_updated, str):
                                # Try to parse ISO datetime string
                                try:
                                    from datetime import datetime
                                    state_last_updated = datetime.fromisoformat(state_last_updated).timestamp()
                                except (ValueError, AttributeError):
                                    # If parsing fails, try direct float conversion
                                    state_last_updated = float(state_last_updated)
                            else:
                                state_last_updated = float(state_last_updated)

                            # Convert session_last_update to float
                            session_last_update = session.last_state_update if session.last_state_update is not None else 0
                            session_last_update = float(session_last_update)

                            if state_last_updated > session_last_update:
                                # State has been modified, update session
                                updated = session.update_from_state(state)

                                # Broadcast if significant update
                                if updated:
                                    await self._broadcast_progress(session_id)

                                # Check for completion
                                if session.status in (PortfolioGatewayStatus.COMPLETED,
                                                      PortfolioGatewayStatus.FAILED,
                                                      PortfolioGatewayStatus.CANCELLED):
                                    await self._broadcast_completion(session_id)
                                    # Remove from active sessions after a delay
                                    asyncio.create_task(self._cleanup_session_delay(session_id, delay=5))
                        except (TypeError, ValueError) as e:
                            # Log type conversion errors but continue watching
                            print(f"[PortfolioTrainingGateway] Warning: Type comparison error for session {session_id}: {e}")
                    except Exception as e:
                        # Log but continue watching other sessions
                        print(f"[PortfolioTrainingGateway] Error checking session {session_id}: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[PortfolioTrainingGateway] File watcher error: {e}")

            # Wait before next poll
            await asyncio.sleep(self._poll_interval)

        print("[PortfolioTrainingGateway] File watcher loop stopped")

    async def _cleanup_session_delay(self, session_id: str, delay: float = 5):
        """Cleanup session after delay (to allow final WebSocket messages to be received).

        For terminal sessions, we keep the session data for retrieval but ensure
        the WebSocket connections are cleaned up properly.
        """
        await asyncio.sleep(delay)
        async with (await self._get_lock()):
            if session_id in self._sessions:
                session = self._sessions[session_id]
                if session.status in (PortfolioGatewayStatus.COMPLETED,
                                      PortfolioGatewayStatus.FAILED,
                                      PortfolioGatewayStatus.CANCELLED):
                    # Clean up WebSocket connections for terminal session
                    # but keep session metadata for status retrieval
                    if session_id in self._websockets:
                        # Close all remaining WebSocket connections gracefully
                        websockets = self._websockets[session_id].copy()
                        for ws in websockets:
                            try:
                                await self.remove_websocket(session_id, ws)
                            except Exception:
                                pass
                        self._websockets[session_id] = set()
                    print(f"[PortfolioTrainingGateway] Cleaned up terminal session {session_id}")

    def register_session(self, session_id: str, config: Dict[str, Any] = None):
        """Register a new session for WebSocket tracking."""
        async def _register():
            async with (await self._get_lock()):
                if session_id not in self._sessions:
                    self._sessions[session_id] = PortfolioGatewaySession(
                        session_id=session_id,
                        config=config or {}
                    )
                    self._websockets[session_id] = set()
                    print(f"[PortfolioTrainingGateway] Registered session: {session_id}")

        asyncio.create_task(_register())

    def unregister_session(self, session_id: str):
        """Unregister a session."""
        async def _unregister():
            async with (await self._get_lock()):
                if session_id in self._sessions:
                    del self._sessions[session_id]
                if session_id in self._websockets:
                    del self._websockets[session_id]
                print(f"[PortfolioTrainingGateway] Unregistered session: {session_id}")

        asyncio.create_task(_unregister())

    async def add_websocket(self, session_id: str, websocket: WebSocket) -> bool:
        """Add a WebSocket connection for a session."""
        async with (await self._get_lock()):
            # Ensure session exists
            if session_id not in self._sessions:
                # Try to load from state (prefers database over JSON)
                state = load_state(session_id)
                if state:
                    session = PortfolioGatewaySession(session_id=session_id, config=state.get('config', {}))
                    session.update_from_state(state)
                    self._sessions[session_id] = session
                    print(f"[PortfolioTrainingGateway] Loaded existing session: {session_id}")
                else:
                    return False

            if session_id not in self._websockets:
                self._websockets[session_id] = set()
            self._websockets[session_id].add(websocket)

            # Start watcher if first connection
            if len(self._websockets[session_id]) == 1:
                await self.start_watcher()

            print(f"[PortfolioTrainingGateway] WebSocket added for session {session_id}, total connections: {len(self._websockets[session_id])}")
            return True

    async def remove_websocket(self, session_id: str, websocket: WebSocket):
        """Remove a WebSocket connection."""
        async with (await self._get_lock()):
            if session_id in self._websockets:
                self._websockets[session_id].discard(websocket)
                print(f"[PortfolioTrainingGateway] WebSocket removed for session {session_id}, remaining: {len(self._websockets[session_id])}")

    async def _broadcast_progress(self, session_id: str):
        """Broadcast progress update to all connected WebSockets and SSE subscribers."""
        session = self._sessions.get(session_id)
        if not session:
            return

        # Always broadcast progress updates (no throttling) for smooth real-time updates
        # The file watcher already optimizes by checking mtime before processing
        self._poll_counter[session_id] = self._poll_counter.get(session_id, 0) + 1

        data = session.to_progress_dict()

        # Publish to Event Bus for SSE subscribers
        self._publish_event_to_bus(session_id, "progress", data)

        # Push to event queues for SSE subscribers
        event_queue = self._event_queues.get(session_id)
        if event_queue:
            try:
                await event_queue.put({"type": "progress", "payload": data})
            except Exception as e:
                print(f"[PortfolioTrainingGateway] Error pushing to event queue: {e}")

        # Send to WebSocket connections (legacy support)
        websockets = self._websockets.get(session_id, set()).copy()
        if websockets:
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
        """Broadcast completion message to all connected WebSockets and SSE subscribers.

        Ensures terminal state events are sent exactly once to prevent duplicate messages.
        """
        session = self._sessions.get(session_id)
        if not session:
            return

        # Check if we've already broadcast terminal state for this session
        if self._terminal_broadcasts.get(session_id, False):
            print(f"[PortfolioTrainingGateway] Terminal state already broadcast for session {session_id}, skipping")
            return

        # Mark as broadcast to prevent duplicates
        self._terminal_broadcasts[session_id] = True

        data = session.to_complete_dict()

        # Publish to Event Bus for SSE subscribers
        self._publish_event_to_bus(session_id, "completed", data)

        # Push to event queues for SSE subscribers
        event_queue = self._event_queues.get(session_id)
        if event_queue:
            try:
                await event_queue.put({"type": "completed", "payload": data})
            except Exception as e:
                print(f"[PortfolioTrainingGateway] Error pushing to event queue: {e}")

        # Send to WebSocket connections (legacy support)
        websockets = self._websockets.get(session_id, set()).copy()
        if websockets:
            # Track dead sockets during broadcast
            dead_sockets = []
            for ws in websockets:
                try:
                    await ws.send_json(data)
                except Exception:
                    dead_sockets.append(ws)

            # Clean up dead connections
            for ws in dead_sockets:
                await self.remove_websocket(session_id, ws)

        print(f"[PortfolioTrainingGateway] Broadcast completion for session {session_id}, status={session.status.value}")

    def _publish_event_to_bus(self, session_id: str, event_type: str, data: Dict[str, Any]):
        """Publish portfolio event to Event Bus for SSE."""
        if not self._event_bus:
            return

        try:
            self._event_bus.publish(session_id, event_type, data)
        except Exception as e:
            print(f"[PortfolioTrainingGateway] Error publishing event to bus: {e}")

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

    def get_session(self, session_id: str) -> Optional[PortfolioGatewaySession]:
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
                "current_episode": session.current_episode,
                "total_episodes": session.total_episodes,
                "connections": self.get_connection_count(session_id)
            }
            for session_id, session in self._sessions.items()
        ]


# Singleton accessor
_gateway: Optional[PortfolioTrainingGateway] = None


def get_portfolio_gateway() -> PortfolioTrainingGateway:
    """Get the singleton portfolio training gateway."""
    global _gateway
    if _gateway is None:
        _gateway = PortfolioTrainingGateway()
    return _gateway
