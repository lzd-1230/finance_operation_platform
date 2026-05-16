"""
Portfolio Training Manager - Coordinating portfolio training sessions.

Uses subprocess for training to survive server restarts, similar to training/trainer.py.
"""

import os
import sys
import json
import subprocess
import signal
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import SystemConfig
from portfolio.state_io import (
    atomic_write_json,
    read_json_with_retry,
    request_stop_signal,
    clear_stop_signal,
    get_state_dir,
    get_state_file,
    load_state,
    save_state
)


class PortfolioTrainingStatus(Enum):
    """Portfolio training session status."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STOPPED = "stopped"
    STALE = "stale"  # Zombie session (process died but state shows running)


def is_process_running(pid: int) -> bool:
    """Check if a process is running by PID."""
    if pid is None:
        return False
    try:
        # On Windows, we can't use os.kill(pid, 0), use a different method
        if sys.platform == 'win32':
            import ctypes
            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        else:
            os.kill(pid, 0)
            return True
    except (OSError, PermissionError):
        return False


def terminate_process_by_pid(pid: int, grace_seconds: float = 1.0) -> bool:
    """Force terminate a process (and children on Windows) by PID."""
    if pid is None:
        return False

    if not is_process_running(pid):
        return True

    try:
        if sys.platform == 'win32':
            # /T: kill child process tree, /F: force
            result = subprocess.run(
                ['taskkill', '/PID', str(pid), '/T', '/F'],
                capture_output=True,
                text=True
            )
            if result.returncode != 0:
                print(
                    f"[PortfolioTrainingManager] taskkill failed for PID {pid}: "
                    f"{(result.stderr or result.stdout or '').strip()}"
                )
            # Give OS a brief moment to finalize process exit.
            time.sleep(0.2)
            return not is_process_running(pid)

        # POSIX path: TERM then KILL fallback. New portfolio processes are
        # started with start_new_session=True, so their PGID equals PID and the
        # whole process group can be terminated safely. For older/non-detached
        # children, only kill the direct PID to avoid touching the API server's
        # process group.
        try:
            pgid = os.getpgid(pid)
        except Exception:
            pgid = None
        if pgid == pid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
        deadline = time.time() + max(0.1, grace_seconds)
        while time.time() < deadline:
            if not is_process_running(pid):
                return True
            time.sleep(0.05)

        if is_process_running(pid):
            if pgid == pid:
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
            time.sleep(0.1)
        return not is_process_running(pid)
    except Exception as e:
        print(f"[PortfolioTrainingManager] Failed to terminate PID {pid}: {e}")
        return False


@dataclass
class PortfolioTrainingSession:
    """Represents a portfolio training session."""
    id: str
    config: Optional[SystemConfig] = None
    config_dict: Optional[dict] = None
    status: PortfolioTrainingStatus = PortfolioTrainingStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    current_episode: int = 0
    total_episodes: int = 0
    current_reward: float = 0
    best_reward: float = 0
    curriculum_phase: str = "A"
    portfolio_value: float = 0
    portfolio_return: float = 0
    cash_ratio: float = 0
    current_holdings: Dict[str, int] = field(default_factory=dict)
    current_weights: Dict[str, float] = field(default_factory=dict)
    current_target_weights: Dict[str, float] = field(default_factory=dict)
    current_weight_delta: Dict[str, float] = field(default_factory=dict)
    current_l1_weight_change: float = 0.0
    current_turnover: float = 0.0
    error_message: Optional[str] = None
    pid: Optional[int] = None
    model_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'id': self.id,
            'status': self.status.value,
            'config': self.config_dict,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'current_episode': self.current_episode,
            'total_episodes': self.total_episodes,
            'current_reward': self.current_reward,
            'best_reward': self.best_reward,
            'curriculum_phase': self.curriculum_phase,
            'portfolio_value': self.portfolio_value,
            'portfolio_return': self.portfolio_return,
            'cash_ratio': self.cash_ratio,
            'current_holdings': self.current_holdings,
            'current_weights': self.current_weights,
            'current_target_weights': self.current_target_weights,
            'current_weight_delta': self.current_weight_delta,
            'current_l1_weight_change': self.current_l1_weight_change,
            'current_turnover': self.current_turnover,
            'error_message': self.error_message,
            'pid': self.pid,
            'model_path': self.model_path
        }

    def update_from_state_file(self):
        """Update session from state file (metadata only, skips metrics)."""
        state = load_state(self.id, include_metrics=False)
        if state:
            self.status = PortfolioTrainingStatus(state.get('status', 'pending'))
            self.current_episode = state.get('episode', 0)
            self.total_episodes = state.get('total_episodes', 0)
            self.current_reward = state.get('current_reward', 0)
            self.best_reward = state.get('best_reward', 0)
            self.curriculum_phase = state.get('curriculum_phase', 'A')
            self.portfolio_value = state.get('portfolio_value', 0)
            self.portfolio_return = state.get('portfolio_return', 0)
            self.cash_ratio = state.get('cash_ratio', 0)
            self.current_holdings = state.get('current_holdings', {})
            self.current_weights = state.get('current_weights', {})
            self.current_target_weights = state.get('current_target_weights', {})
            self.current_weight_delta = state.get('current_weight_delta', {})
            self.current_l1_weight_change = float(state.get('current_l1_weight_change', 0.0))
            self.current_turnover = float(state.get('current_turnover', 0.0))
            self.error_message = state.get('error_message')
            self.pid = state.get('pid')
            self.model_path = state.get('model_path')

            if state.get('start_time'):
                try:
                    if isinstance(state['start_time'], str):
                        self.start_time = datetime.fromisoformat(state['start_time'])
                    else:
                        self.start_time = datetime.fromtimestamp(state['start_time'])
                except:
                    pass
            if state.get('end_time'):
                try:
                    if isinstance(state['end_time'], str):
                        self.end_time = datetime.fromisoformat(state['end_time'])
                    else:
                        self.end_time = datetime.fromtimestamp(state['end_time'])
                except:
                    pass

            # Check if process is still alive for running sessions
            if self.status == PortfolioTrainingStatus.RUNNING:
                pid = self.pid or state.get('pid')
                if pid:
                    is_alive = self._check_process_alive(pid)
                    if not is_alive:
                        # Process died unexpectedly, mark as failed
                        self.status = PortfolioTrainingStatus.FAILED
                        self.error_message = "Training process died unexpectedly"
                        # Also update the state file
                        self._update_state_status(PortfolioTrainingStatus.FAILED, "Training process died unexpectedly")
                else:
                    # No PID - check if state hasn't been updated for a long time (stale detection)
                    # If last_updated is more than 10 minutes ago, mark as stale (increased from 5 minutes)
                    import time
                    last_updated = state.get('last_updated', 0)
                    if last_updated:
                        try:
                            # Parse ISO string to timestamp for comparison with time.time()
                            if isinstance(last_updated, str):
                                last_updated_ts = datetime.fromisoformat(last_updated).timestamp()
                            else:
                                last_updated_ts = float(last_updated)
                        except (ValueError, TypeError):
                            last_updated_ts = 0
                    else:
                        last_updated_ts = 0
                    if last_updated_ts > 0 and (time.time() - last_updated_ts) > 600:  # 10 minutes
                        # State file hasn't been updated for 10+ minutes, likely a zombie session
                        self.status = PortfolioTrainingStatus.STALE
                        self.error_message = "Session appears to be stale (no updates for 10+ minutes)"
                        # Also update the state file
                        self._update_state_status(PortfolioTrainingStatus.STALE, "Session appears to be stale")
                    elif state.get('status') == 'running':
                        # Still running but recent update - keep as running
                        self.status = PortfolioTrainingStatus.RUNNING

    def _check_process_alive(self, pid: int) -> bool:
        """Check if a process is still alive."""
        try:
            os.kill(pid, 0)
            return True
        except (OSError, PermissionError):
            return False

    def _update_state_status(self, status: PortfolioTrainingStatus, error_message: str = None):
        """Update the status in the state file (database or JSON)."""
        try:
            from portfolio.db_state_manager import get_db_portfolio_state_manager
            manager = get_db_portfolio_state_manager()
            # Update in database if available
            session_state = manager.get_session(self.id)
            if session_state:
                session_state['status'] = status.value
                if error_message:
                    session_state['error_message'] = error_message
                manager.update_session(self.id, session_state)
                return
        except Exception:
            pass

        # Fallback to JSON file
        from portfolio.state_io import get_state_dir
        state_file = get_state_dir() / f"{self.id}.json"
        if state_file.exists():
            try:
                import json
                with open(state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                data['status'] = status.value
                if error_message:
                    data['error_message'] = error_message
                with open(state_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[PortfolioTrainingSession] Failed to update state file: {e}")


class PortfolioTrainingManager:
    """
    Manages portfolio training sessions using subprocesses.
    Sessions survive server restarts through state file persistence.
    """

    def __init__(self, base_path: str = "."):
        """Initialize portfolio training manager."""
        self.base_path = base_path
        self.sessions: Dict[str, PortfolioTrainingSession] = {}
        self._recover_sessions()

    def _recover_sessions(self):
        """Recover sessions from database or state files on startup."""
        # 尝试从数据库加载所有会话
        try:
            from portfolio.db_state_manager import get_db_portfolio_state_manager
            manager = get_db_portfolio_state_manager()
            sessions = manager.list_sessions()

            for state in sessions:
                session_id = state.get('session_id')
                if not session_id:
                    continue

                try:
                    session = PortfolioTrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state_file()

                    # Check if process is still running
                    if session.status == PortfolioTrainingStatus.RUNNING:
                        if session.pid and is_process_running(session.pid):
                            print(f"[Portfolio Recovery] Session {session_id} still running (PID: {session.pid})")
                        else:
                            # Process died, mark as failed
                            session.status = PortfolioTrainingStatus.FAILED
                            session.error_message = "Process terminated unexpectedly"
                            state['status'] = 'failed'
                            state['error_message'] = session.error_message
                            save_state(session_id, state)
                            print(f"[Portfolio Recovery] Session {session_id} was running but process died")

                    self.sessions[session_id] = session
                    print(f"[Portfolio Recovery] Loaded session {session_id} from database: {session.status.value}")
                except Exception as e:
                    print(f"[Portfolio Recovery] Failed to recover session {session_id}: {e}")

            if sessions:
                return  # 数据库中有数据，不再扫描文件
        except Exception as e:
            print(f"[Portfolio Recovery] Database recovery failed, falling back to files: {e}")

        # Fallback: scan JSON files
        state_dir = get_state_dir()
        state_dir.mkdir(exist_ok=True)

        for state_file in state_dir.glob("*.json"):
            try:
                session_id = state_file.stem
                if session_id in self.sessions:
                    continue  # Already loaded from database

                state = load_state(session_id, include_metrics=False)

                if state:
                    session = PortfolioTrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state_file()

                    # Check if process is still running
                    if session.status == PortfolioTrainingStatus.RUNNING:
                        if session.pid and is_process_running(session.pid):
                            print(f"[Portfolio Recovery] Session {session_id} still running (PID: {session.pid})")
                        else:
                            # Process died, mark as failed
                            session.status = PortfolioTrainingStatus.FAILED
                            session.error_message = "Process terminated unexpectedly"
                            state['status'] = 'failed'
                            state['error_message'] = session.error_message
                            save_state(session_id, state)
                            print(f"[Portfolio Recovery] Session {session_id} was running but process died")

                    self.sessions[session_id] = session
                    print(f"[Portfolio Recovery] Loaded session {session_id} from file: {session.status.value}")

            except Exception as e:
                print(f"[Portfolio Recovery] Failed to recover session from {state_file}: {e}")

    def _scan_for_new_sessions(self):
        """Scan disk and database for sessions that are not in memory."""
        # 先尝试从数据库获取
        try:
            from portfolio.db_state_manager import get_db_portfolio_state_manager
            manager = get_db_portfolio_state_manager()
            sessions = manager.list_sessions()

            for state in sessions:
                session_id = state.get('session_id')
                if not session_id:
                    continue

                # If session exists in memory, skip
                if session_id in self.sessions:
                    continue

                # Found a new/missing session
                try:
                    print(f"[Portfolio Scanner] Found session in database: {session_id}")
                    session = PortfolioTrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state_file()
                    self.sessions[session_id] = session
                except Exception as e:
                    print(f"[Portfolio Scanner] Failed to load session {session_id}: {e}")
        except Exception as e:
            print(f"[Portfolio Scanner] Database scan failed: {e}")

        # Also scan JSON files for any sessions not in database
        state_dir = get_state_dir()
        if not state_dir.exists():
            return

        for state_file in state_dir.glob("*.json"):
            session_id = state_file.stem

            # If session exists in memory, skip
            if session_id in self.sessions:
                continue

            # Found a new/missing session file
            try:
                state = load_state(session_id, include_metrics=False)
                if state:
                    print(f"[Portfolio Scanner] Found orphaned session file: {session_id}")
                    session = PortfolioTrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state_file()
                    self.sessions[session_id] = session
            except Exception as e:
                print(f"[Portfolio Scanner] Failed to load session {session_id}: {e}")

    def create_session(self, config: SystemConfig, request_data: dict) -> str:
        """Create a new portfolio training session."""
        import uuid
        session_id = f"portfolio_{str(uuid.uuid4())[:8]}"

        # Build stock_configs from stock_pool for serialization
        stock_configs = [
            {'code': code, 'dataset': dataset}
            for code, dataset in getattr(config.portfolio, 'stock_pool', [])
        ]

        # Convert config to dict for serialization
        # Priority: request_data > config.portfolio
        config_dict = {
            # Portfolio stock pool
            'stock_pool': stock_configs,

            # Portfolio config - prefer request_data for explicit parameter passing
            'min_stocks': request_data.get('min_stocks', config.portfolio.min_stocks),
            # Full-universe policy uses all stocks in pool each step.
            'max_stocks': len(stock_configs),
            'max_stocks_upper_bound': request_data.get('max_stocks_upper_bound', config.portfolio.max_stocks_upper_bound),
            'initial_cash': request_data.get('initial_cash', config.portfolio.initial_cash),
            'execution_price_type': request_data.get('execution_price_type', config.portfolio.execution_price_type),
            'rebalance_threshold': request_data.get('rebalance_threshold', config.portfolio.rebalance_threshold),
            'max_rebalance_l1_change': request_data.get('max_rebalance_l1_change', config.portfolio.max_rebalance_l1_change),
            'cash_buffer': request_data.get('cash_buffer', config.portfolio.cash_buffer),
            'use_curriculum': request_data.get('use_curriculum', config.portfolio.use_curriculum),
            'variable_context': request_data.get('variable_context', config.portfolio.variable_context),
            'weight_differential': request_data.get('weight_differential', config.portfolio.weight_differential),
            'weight_concentration': request_data.get('weight_concentration', config.portfolio.weight_concentration),
            'weight_uncertainty': request_data.get('weight_uncertainty', config.portfolio.weight_uncertainty),
            'uncertainty_threshold': request_data.get('uncertainty_threshold', config.portfolio.uncertainty_threshold),

            # Training request params
            'num_episodes': request_data.get('num_episodes', 1000),
            'num_steps_per_episode': request_data.get('num_steps_per_episode', 1000),
            'seed': request_data.get('seed'),

            # Model config
            'hidden_dim': config.model.hidden_dim,
            'dropout': config.model.dropout,
        }

        session = PortfolioTrainingSession(
            id=session_id,
            config=config,
            config_dict=config_dict,
            total_episodes=request_data.get('num_episodes', 1000)
        )
        self.sessions[session_id] = session

        return session_id

    def start_training(self, session_id: str) -> bool:
        """Start training as a subprocess."""
        if session_id not in self.sessions:
            return False

        session = self.sessions[session_id]

        if session.status == PortfolioTrainingStatus.RUNNING:
            return False

        try:
            # Clear stale stop signal before launching a fresh process.
            state_dir = get_state_dir()
            clear_stop_signal(state_dir, session_id)

            # Get Python executable path
            python_exe = sys.executable
            script_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'portfolio_train_process.py')
            script_path = os.path.abspath(script_path)

            config_json = json.dumps(session.config_dict, ensure_ascii=False)

            # Build command arguments
            cmd = [python_exe, script_path, '--session-id', session_id, '--config', config_json]

            # Start subprocess in its own process group/session so API server
            # restarts or terminal SIGHUP do not interrupt long training.
            kwargs = {}
            if sys.platform == 'win32':
                kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            else:
                kwargs['start_new_session'] = True

            # Create log directory and file for subprocess output
            log_dir = get_state_dir() / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{session_id}.log"
            log_fh = open(log_file, 'w', encoding='utf-8')

            # Fix cuDNN version conflict: remove ROS/CUDA/local lib paths from LD_LIBRARY_PATH
            _clean_env = os.environ.copy()
            _cuda_lib = _clean_env.get('LD_LIBRARY_PATH', '')
            if any(x in _cuda_lib for x in ('/usr/local/cuda', '/opt/ros', '/usr/local/lib')):
                _clean_env['LD_LIBRARY_PATH'] = ':'.join(
                    p for p in _cuda_lib.split(':')
                    if not any(x in p for x in ('/usr/local/cuda', '/opt/ros', '/usr/local/lib'))
                )

            process = subprocess.Popen(
                cmd,
                cwd=os.path.dirname(script_path),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=_clean_env,
                **kwargs
            )
            log_fh.close()

            print(f"[PortfolioTrainingManager] Training log file: {log_file}")

            session.pid = process.pid
            session.status = PortfolioTrainingStatus.RUNNING
            session.error_message = None
            session.start_time = datetime.now()

            print(f"[PortfolioTrainingManager] Started training process for session {session_id} (PID: {process.pid})")

            return True

        except Exception as e:
            session.status = PortfolioTrainingStatus.FAILED
            session.error_message = str(e)
            print(f"[PortfolioTrainingManager] Failed to start training: {e}")
            return False

    def resume_training(self, session_id: str) -> bool:
        """Resume a stopped training session."""
        if session_id not in self.sessions:
            # Try to load session from state file
            state = load_state(session_id, include_metrics=False)
            if state:
                session = PortfolioTrainingSession(
                    id=session_id,
                    config=state.get('config', {}),
                    config_dict=state.get('config', {}),
                    total_episodes=state.get('total_episodes', 1000)
                )
                self.sessions[session_id] = session
            else:
                return False

        session = self.sessions[session_id]

        if session.status == PortfolioTrainingStatus.RUNNING:
            return False

        try:
            # Clear stop signal
            state_dir = get_state_dir()
            clear_stop_signal(state_dir, session_id)

            # Get Python executable path
            python_exe = sys.executable
            script_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'portfolio_train_process.py')
            script_path = os.path.abspath(script_path)

            config_json = json.dumps(session.config_dict, ensure_ascii=False)

            # Build command arguments with --resume flag
            cmd = [
                python_exe, script_path,
                '--session-id', session_id,
                '--config', config_json,
                '--resume'
            ]

            # Start subprocess in its own process group/session so API server
            # restarts or terminal SIGHUP do not interrupt long training.
            kwargs = {}
            if sys.platform == 'win32':
                kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            else:
                kwargs['start_new_session'] = True

            # Create log directory and file for subprocess output (append mode for resume)
            log_dir = get_state_dir() / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{session_id}.log"
            log_fh = open(log_file, 'a', encoding='utf-8')

            # Fix cuDNN version conflict (same as start_training)
            _clean_env = os.environ.copy()
            _cuda_lib = _clean_env.get('LD_LIBRARY_PATH', '')
            if any(x in _cuda_lib for x in ('/usr/local/cuda', '/opt/ros', '/usr/local/lib')):
                _clean_env['LD_LIBRARY_PATH'] = ':'.join(
                    p for p in _cuda_lib.split(':')
                    if not any(x in p for x in ('/usr/local/cuda', '/opt/ros', '/usr/local/lib'))
                )

            process = subprocess.Popen(
                cmd,
                cwd=os.path.dirname(script_path),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=_clean_env,
                **kwargs
            )
            log_fh.close()

            print(f"[PortfolioTrainingManager] Resume training log file: {log_file}")

            session.pid = process.pid
            session.status = PortfolioTrainingStatus.RUNNING
            session.error_message = None
            session.start_time = datetime.now()

            print(f"[PortfolioTrainingManager] Resumed training process for session {session_id} (PID: {process.pid})")

            return True

        except Exception as e:
            session.status = PortfolioTrainingStatus.FAILED
            session.error_message = str(e)
            print(f"[PortfolioTrainingManager] Failed to resume training: {e}")
            return False

    def stop_training(self, session_id: str) -> bool:
        """Stop a training session immediately by PID kill, with stop-signal fallback."""
        state_dir = get_state_dir()
        state_exists = get_state_file(session_id).exists()
        in_memory = session_id in self.sessions
        if not in_memory and not state_exists:
            return False

        # Keep stop signal for compatibility with training loop polling.
        signal_ok = request_stop_signal(state_dir, session_id)
        if not signal_ok:
            print(f"[PortfolioTrainingManager] WARNING: Failed to write stop signal for {session_id}")

        # Try to resolve PID from memory first, then state file.
        pid = None
        session = self.sessions.get(session_id)
        if session is not None:
            pid = session.pid

        state = None
        try:
            state = load_state(session_id, include_metrics=False)
            if pid is None and state is not None:
                pid = state.get('pid')
        except Exception as exc:
            print(f"[PortfolioTrainingManager] Failed to load state for stop: {exc}")

        killed = False
        if pid:
            killed = terminate_process_by_pid(int(pid))
            if killed:
                print(f"[PortfolioTrainingManager] Process terminated for session {session_id} (PID: {pid})")
            else:
                print(f"[PortfolioTrainingManager] WARNING: Failed to terminate PID {pid} for {session_id}")

        # Best-effort state update.
        try:
            if state is not None:
                state['stop_requested'] = True
                if killed or (pid and not is_process_running(int(pid))):
                    state['status'] = 'cancelled'
                    state['end_time'] = datetime.now().isoformat()
                    state['error_message'] = None
                save_state(session_id, state)
        except Exception as exc:
            print(f"[PortfolioTrainingManager] stop state update skipped: {exc}")

        # Update in-memory session status as well.
        if session is not None and (killed or (pid and not is_process_running(int(pid)))):
            session.status = PortfolioTrainingStatus.CANCELLED
            session.end_time = datetime.now()

        print(f"[PortfolioTrainingManager] Stop requested for session {session_id}, killed={killed}")
        # Return success as long as session exists and stop intent is recorded.
        return True

    def get_session_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get current status of a session (reads from state file)."""
        if session_id not in self.sessions:
            return None

        session = self.sessions[session_id]

        # Update from state file to get latest info
        session.update_from_state_file()

        # Check if process is still running
        if session.status == PortfolioTrainingStatus.RUNNING:
            if session.pid and not is_process_running(session.pid):
                # Process may have finished, check state file
                session.update_from_state_file()

        return session.to_dict()

    def list_sessions(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """List all portfolio training sessions."""
        # First, scan for any new/orphaned files on disk
        self._scan_for_new_sessions()

        # Update all sessions from state files
        for session in self.sessions.values():
            session.update_from_state_file()

        sessions = [session.to_dict() for session in self.sessions.values()]
        sessions.sort(key=lambda item: item.get("start_time") or "", reverse=True)
        if limit is not None:
            sessions = sessions[:limit]
        return sessions


# Global portfolio training manager instance
_portfolio_training_manager: Optional[PortfolioTrainingManager] = None


def get_portfolio_training_manager() -> PortfolioTrainingManager:
    """Get or create global portfolio training manager."""
    global _portfolio_training_manager
    if _portfolio_training_manager is None:
        _portfolio_training_manager = PortfolioTrainingManager()
    return _portfolio_training_manager
