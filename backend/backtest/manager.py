"""
LLM backtest process manager.

Manages the lifecycle of LLM backtest processes:
- Start backtest processes
- Stop backtest processes
- Query backtest status
- Recover running backtests on server startup
"""

import os
import sys
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime

# Add backend directory to path
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from backtest.state_manager import get_state_manager, BacktestStateInfo


@dataclass
class ManagedBacktest:
    """Information about a managed backtest process."""
    session_id: str
    config: dict
    process: Optional[subprocess.Popen] = None
    start_time: float = field(default_factory=time.time)
    status: str = "pending"


class BacktestProcessManager:
    """
    Manages LLM backtest processes.

    Features:
    - Start backtest as separate process
    - Stop running backtests gracefully
    - Query backtest status
    - Recover running backtests on server startup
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

        self._processes: Dict[str, ManagedBacktest] = {}
        self._state_manager = get_state_manager()
        self._initialized = True

        print("[BacktestProcessManager] Initialized")

    def start_backtest(self, session_id: str, config: dict) -> bool:
        """
        Start a new backtest process.

        Args:
            session_id: Session identifier
            config: Backtest configuration

        Returns:
            True if started successfully, False otherwise
        """
        try:
            # Check if already running
            if session_id in self._processes:
                print(f"[BacktestProcessManager] Session {session_id} already running in manager")
                return False

            # Build command
            cmd = [
                sys.executable,
                str(Path(__file__).parent / "backtest_process.py"),
                "--session-id", session_id,
                "--config", json.dumps(config, ensure_ascii=False)
            ]

            # Start process
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1  # Line buffered
            )

            # Track the process
            self._processes[session_id] = ManagedBacktest(
                session_id=session_id,
                config=config,
                process=process,
                start_time=time.time(),
                status="running"
            )

            print(f"[BacktestProcessManager] Started backtest process: {session_id} (PID: {process.pid})")
            return True

        except Exception as e:
            print(f"[BacktestProcessManager] Error starting backtest {session_id}: {e}")
            return False

    def stop_backtest(self, session_id: str, timeout: float = 30.0) -> bool:
        """
        Stop a running backtest process.

        Args:
            session_id: Session identifier
            timeout: Maximum time to wait for graceful shutdown

        Returns:
            True if stopped successfully, False otherwise
        """
        try:
            managed = self._processes.get(session_id)
            if not managed:
                # Try to stop via state file
                state = self._state_manager.load_state(session_id)
                if state:
                    # Set stop flag
                    self._set_stop_flag(session_id)
                    print(f"[BacktestProcessManager] Set stop flag for {session_id}")
                    return True
                return False

            process = managed.process
            if process is None:
                return False

            # Set stop flag first (for graceful shutdown)
            self._set_stop_flag(session_id)

            # Wait for process to exit gracefully
            try:
                process.wait(timeout=timeout)
                print(f"[BacktestProcessManager] Backtest {session_id} stopped gracefully")
            except subprocess.TimeoutExpired:
                # Force kill
                process.kill()
                print(f"[BacktestProcessManager] Backtest {session_id} force killed")

            # Remove from tracking
            self._processes.pop(session_id, None)

            # Update state
            self._state_manager.load_state(session_id)  # This will update state from file

            return True

        except Exception as e:
            print(f"[BacktestProcessManager] Error stopping backtest {session_id}: {e}")
            return False

    def _set_stop_flag(self, session_id: str) -> None:
        """Set stop flag in state file."""
        state_file = _PROJECT_ROOT / "backtest_state" / "llm" / f"{session_id}.json"
        if state_file.exists():
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                state['stop_requested'] = True
                state['updated_at'] = datetime.now().isoformat()
                with open(state_file, 'w', encoding='utf-8') as f:
                    json.dump(state, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[BacktestProcessManager] Error setting stop flag: {e}")

    def get_status(self, session_id: str) -> Optional[dict]:
        """
        Get backtest status.

        Args:
            session_id: Session identifier

        Returns:
            Status dict or None if not found
        """
        # Check if managed by this process
        managed = self._processes.get(session_id)
        if managed:
            return {
                'session_id': session_id,
                'status': managed.status,
                'managed': True,
                'pid': managed.process.pid if managed.process else None,
                'uptime': time.time() - managed.start_time
            }

        # Load from state file
        state = self._state_manager.load_state(session_id)
        if state:
            return {
                'session_id': session_id,
                'status': state.status,
                'managed': False,
                'current_step': state.current_step,
                'total_steps': state.total_steps,
                'progress_percent': state.progress_percent,
                'current_date': state.current_date
            }

        return None

    def list_running(self) -> List[dict]:
        """
        List all running backtests.

        Returns:
            List of status dicts
        """
        running = []

        # Check managed processes
        for session_id, managed in self._processes.items():
            if managed.status == "running":
                running.append({
                    'session_id': session_id,
                    'status': 'running',
                    'managed': True,
                    'pid': managed.process.pid if managed.process else None,
                    'uptime': time.time() - managed.start_time
                })

        # Check state files
        state_list = self._state_manager.list_running_states()
        for state in state_list:
            if state.session_id not in self._processes:
                running.append({
                    'session_id': state.session_id,
                    'status': 'running',
                    'managed': False,
                    'current_step': state.current_step,
                    'total_steps': state.total_steps,
                    'progress_percent': state.progress_percent,
                    'current_date': state.current_date,
                    'agent_type': state.agent_type
                })

        return running

    def on_server_startup(self) -> List[dict]:
        """
        Called on server startup to recover running backtests.

        Returns:
            List of restored backtest info dicts
        """
        restored = []

        # Get running states from persistence
        running_states = self._state_manager.list_running_states()

        for state in running_states:
            session_id = state.session_id

            # Check if already managed
            if session_id in self._processes:
                continue

            # Check if process is still running (by PID)
            process_info = state.process_info if hasattr(state, 'process_info') else {}
            pid = process_info.get('pid') if process_info else None

            if pid and self._is_process_running(pid):
                print(f"[BacktestProcessManager] Process {pid} for {session_id} is still running, will be managed")
                # TODO: Attach to existing process (complex, skip for now)
                continue

            # Restart the backtest from checkpoint
            print(f"[BacktestProcessManager] Restoring backtest: {session_id} from checkpoint")

            # Get config
            config = state.config if hasattr(state, 'config') else {}

            # Start new process
            if self.start_backtest(session_id, config):
                restored.append({
                    'session_id': session_id,
                    'status': 'running',
                    'agent_type': state.agent_type,
                    'current_step': state.current_step,
                    'total_steps': state.total_steps,
                    'progress_percent': state.progress_percent,
                    'current_date': state.current_date
                })

        if restored:
            print(f"[BacktestProcessManager] Restored {len(restored)} backtest sessions")

        return restored

    def _is_process_running(self, pid: int) -> bool:
        """Check if a process is still running."""
        try:
            import psutil
            return psutil.pid_exists(pid)
        except ImportError:
            # Fallback: try to kill with signal 0 (checks if process exists)
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False

    def cleanup(self) -> int:
        """
        Clean up finished processes.

        Returns:
            Number of processes cleaned up
        """
        cleaned = 0
        to_remove = []

        for session_id, managed in self._processes.items():
            if managed.process:
                return_code = managed.process.poll()
                if return_code is not None:
                    # Process has finished
                    to_remove.append(session_id)
                    cleaned += 1
                    print(f"[BacktestProcessManager] Process {session_id} finished with code {return_code}")

        for session_id in to_remove:
            self._processes.pop(session_id, None)

        return cleaned

    def shutdown(self) -> int:
        """
        Shutdown all managed processes.

        Returns:
            Number of processes stopped
        """
        stopped = 0
        for session_id in list(self._processes.keys()):
            if self.stop_backtest(session_id, timeout=10.0):
                stopped += 1
        return stopped


# Import json for the _set_stop_flag method
import json


# Singleton accessor
_manager: Optional[BacktestProcessManager] = None


def get_process_manager() -> BacktestProcessManager:
    """Get the singleton process manager."""
    global _manager
    if _manager is None:
        _manager = BacktestProcessManager()
    return _manager
