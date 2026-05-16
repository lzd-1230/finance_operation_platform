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
from backtest.session import get_session_manager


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

    def start_backtest(self, session_id: str, config: dict, resume: bool = False) -> bool:
        """
        Start a new backtest process.

        Args:
            session_id: Session identifier
            config: Backtest configuration
            resume: If True, resume from existing checkpoint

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

            # Add resume flag if needed
            if resume:
                cmd.append("--resume")

            # Start process independently from the API server. Writing logs to
            # disk avoids broken stdout/stderr pipes if the backend restarts.
            kwargs = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                )
            else:
                kwargs["start_new_session"] = True

            log_dir = Path(__file__).resolve().parents[2] / "logs" / "backtest_process"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{session_id}.log"
            log_fh = open(log_file, "w", encoding="utf-8")

            process = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                **kwargs,
            )
            log_fh.close()

            # Track the process
            self._processes[session_id] = ManagedBacktest(
                session_id=session_id,
                config=config,
                process=process,
                start_time=time.time(),
                status="running"
            )

            print(f"[BacktestProcessManager] Started backtest process: {session_id} (PID: {process.pid}, log={log_file})")
            return True

        except Exception as e:
            print(f"[BacktestProcessManager] Error starting backtest {session_id}: {e}")
            return False

    def resume_backtest(self, session_id: str) -> bool:
        """
        Resume a backtest from checkpoint.

        Args:
            session_id: Session identifier to resume

        Returns:
            True if resumed successfully, False otherwise
        """
        try:
            # Load state from file to get checkpoint info
            state = self._state_manager.load_state(session_id)
            if not state:
                print(f"[BacktestProcessManager] No state found for session {session_id}")
                return False

            # Get config from state
            config = state.config if hasattr(state, 'config') else {}
            if not config:
                print(f"[BacktestProcessManager] No config found for session {session_id}")
                return False

            # Add resume info to config
            account_state = state.account_state if hasattr(state, 'account_state') else {}
            config['resume_mode'] = True
            config['resume_step'] = state.current_step if hasattr(state, 'current_step') else 0
            config['resume_balance'] = account_state.get('balance', config.get('initial_balance', 100000))
            config['resume_stock_owned'] = account_state.get('stock_owned', 0)

            # Get data checkpoint info
            data_checkpoint = state.data_checkpoint if hasattr(state, 'data_checkpoint') else {}
            if data_checkpoint:
                config['resume_data_index'] = data_checkpoint.get('last_data_index')

            print(f"[BacktestProcessManager] Resuming backtest {session_id} from step {config['resume_step']}")

            # Start with resume flag
            return self.start_backtest(session_id, config, resume=True)

        except Exception as e:
            print(f"[BacktestProcessManager] Error resuming backtest {session_id}: {e}")
            return False

    def attach_process(self, session_id: str, pid: int, config: dict) -> bool:
        """
        Attach to an already running backtest process.

        Args:
            session_id: Session identifier
            pid: Process ID to attach to
            config: Backtest configuration

        Returns:
            True if attached successfully, False otherwise
        """
        try:
            # Check if already managed
            if session_id in self._processes:
                print(f"[BacktestProcessManager] Session {session_id} already managed")
                return False

            # Try to get the process object (may not work on Windows)
            try:
                process = subprocess.Popen(None)
                process.pid = pid
                process.poll = lambda: None  # Pretend it's running
            except Exception:
                process = None

            # Track the process
            self._processes[session_id] = ManagedBacktest(
                session_id=session_id,
                config=config,
                process=process,
                start_time=time.time(),
                status="running"
            )

            print(f"[BacktestProcessManager] Attached to process {pid} for session {session_id}")
            return True

        except Exception as e:
            print(f"[BacktestProcessManager] Error attaching to process {pid}: {e}")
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
        state_list = self._state_manager.list_running_states(verify_process=True)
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
        running_states = self._state_manager.list_running_states(verify_process=True)

        # Get session manager for restoring sessions to memory
        session_manager = get_session_manager()

        for state in running_states:
            session_id = state.session_id

            # Check if already managed
            if session_id in self._processes:
                continue

            # Check if process is still running (by PID)
            process_info = state.process_info if hasattr(state, 'process_info') else {}
            pid = process_info.get('pid') if process_info else None
            config = state.config if hasattr(state, 'config') else {}

            if pid and self._is_process_running(pid):
                # Process is still running - attach to it
                print(f"[BacktestProcessManager] Process {pid} for {session_id} is still running, attaching...")
                if self.attach_process(session_id, pid, config):
                    # CRITICAL: Restore session to SessionManager memory for WebSocket access
                    session = session_manager.restore_session_from_file(session_id)
                    if session:
                        print(f"[BacktestProcessManager] Restored session to memory: {session_id}")
                    restored.append({
                        'session_id': session_id,
                        'status': 'running',
                        'managed': True,
                        'agent_type': state.agent_type,
                        'current_step': state.current_step,
                        'total_steps': state.total_steps,
                        'progress_percent': state.progress_percent,
                        'current_date': state.current_date,
                        'resumed': False,  # Process was already running
                        'message': f'Attached to running process (PID: {pid})'
                    })
                else:
                    # If attach failed, try to resume from checkpoint
                    print(f"[BacktestProcessManager] Failed to attach, trying to resume from checkpoint...")
                    if self.resume_backtest(session_id):
                        restored.append({
                            'session_id': session_id,
                            'status': 'running',
                            'agent_type': state.agent_type,
                            'current_step': state.current_step,
                            'total_steps': state.total_steps,
                            'progress_percent': state.progress_percent,
                            'current_date': state.current_date,
                            'resumed': True,
                            'message': 'Resumed from checkpoint'
                        })
                continue

            # Process is not running - resume from checkpoint
            print(f"[BacktestProcessManager] Process not running, resuming backtest: {session_id} from checkpoint")

            if self.resume_backtest(session_id):
                restored.append({
                    'session_id': session_id,
                    'status': 'running',
                    'agent_type': state.agent_type,
                    'current_step': state.current_step,
                    'total_steps': state.total_steps,
                    'progress_percent': state.progress_percent,
                    'current_date': state.current_date,
                    'resumed': True,
                    'message': 'Resumed from checkpoint'
                })

        if restored:
            print(f"[BacktestProcessManager] Restored {len(restored)} backtest sessions")

        return restored

    def _is_process_running(self, pid: int) -> bool:
        """Check if a process is still running.

        Uses multiple methods for reliability:
        1. Try psutil.pid_exists() first (most reliable)
        2. Fall back to os.kill(pid, 0) signal check
        3. On Windows, also try tasklist command as fallback
        """
        if not pid or pid <= 0:
            return False

        # Method 1: Use psutil if available (most reliable)
        try:
            import psutil
            return psutil.pid_exists(pid)
        except ImportError:
            pass

        # Method 2: Use os.kill with signal 0 (checks if process exists)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            # Process doesn't exist
            return False
        except PermissionError:
            # Process exists but we don't have permission (common on Windows)
            return True

        # Method 3: Windows-specific check using tasklist
        if sys.platform == "win32":
            try:
                import subprocess
                result = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}"],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                # If the PID is in the output, process is running
                return str(pid) in result.stdout
            except Exception:
                pass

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
