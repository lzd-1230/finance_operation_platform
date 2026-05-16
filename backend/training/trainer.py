"""
Training manager for coordinating training sessions.
Uses subprocess for training to survive server restarts.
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
from training.state_io import (
    atomic_write_json,
    read_json_with_retry,
    request_stop_signal,
    clear_stop_signal,
    METRICS_KEYS,
    read_metrics_jsonl,
    delete_metrics_sidecars,
    load_state_with_metrics,
)


class TrainingStatus(Enum):
    """Training session status."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Resolve absolute path to training_state directory relative to backend root
# trainer.py is in backend/training/, so we go up one level to backend/
BACKEND_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = BACKEND_ROOT / "training_state"


def get_state_file(session_id: str) -> Path:
    """Get state file path for a session."""
    STATE_DIR.mkdir(exist_ok=True)
    return STATE_DIR / f"{session_id}.json"


def is_training_session_state_file(path: Path) -> bool:
    """Return True only for real session state JSON files.

    Best-checkpoint metadata is stored as <session_id>_best.json next to real
    session states; it must not be recovered or listed as a trainable session.
    """
    return path.suffix == ".json" and not path.stem.endswith("_best")


def load_state_from_file(session_id: str, *, include_metrics: bool = True) -> Optional[dict]:
    """Load session state from file.

    When include_metrics=False, only metadata is loaded (fast, skips JSONL sidecars).
    When include_metrics=True, metrics from JSONL sidecars are merged in.
    """
    return load_state_with_metrics(
        STATE_DIR, session_id, include_metrics=include_metrics
    )


def save_state_to_file(session_id: str, state: dict):
    """Save session state to file (metadata only; metrics are in JSONL sidecars)."""
    state_file = get_state_file(session_id)
    state['last_updated'] = datetime.now().isoformat()
    metadata = {k: v for k, v in state.items() if k not in METRICS_KEYS}
    atomic_write_json(state_file, metadata, indent=2)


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
                    f"[TrainingManager] taskkill failed for PID {pid}: "
                    f"{(result.stderr or result.stdout or '').strip()}"
                )
            # Give OS a brief moment to finalize process exit.
            time.sleep(0.2)
            return not is_process_running(pid)

        # POSIX path: TERM then KILL fallback. New training processes are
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
        print(f"[TrainingManager] Failed to terminate PID {pid}: {e}")
        return False


@dataclass
class TrainingSession:
    """Represents a training session."""
    id: str
    config: Optional[SystemConfig] = None
    config_dict: Optional[dict] = None
    status: TrainingStatus = TrainingStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    current_episode: int = 0
    current_step: int = 0
    total_reward: float = 0
    metrics_history: List[Dict[str, float]] = field(default_factory=list)
    error_message: Optional[str] = None
    pid: Optional[int] = None
    model_path: Optional[str] = None
    partial_weight_loaded: bool = False  # 是否部分加载了权重（特征维度不匹配）
    mode: str = "single"  # 训练模式: "single" (单股票) | "portfolio" (多股票组合, Phase 2)
    current_stage: str = "stage2"  # two-stage training state
    stage1_completed: bool = False
    stage_switch_step: Optional[int] = None
    stage1_train_steps_done: int = 0
    stage1_round: int = 0
    stage1_val_last_step: int = 0

    def update_from_state(self, state: Dict[str, Any]):
        """Update session fields from already-loaded metadata."""
        if not state:
            return
        self.status = TrainingStatus(state.get('status', 'pending'))
        self.current_episode = state.get('current_episode', 0)
        self.current_step = state.get('current_step', 0)
        self.total_reward = state.get('total_reward', 0)
        self.error_message = state.get('error_message')
        self.pid = state.get('pid')
        self.model_path = state.get('model_path')
        self.partial_weight_loaded = state.get('partial_weight_loaded', False)
        self.mode = state.get('mode', 'single')  # 向后兼容：历史session默认为single
        self.current_stage = state.get('current_stage', 'stage2')
        self.stage1_completed = bool(state.get('stage1_completed', False))
        self.stage_switch_step = state.get('stage_switch_step')
        self.stage1_train_steps_done = int(state.get('stage1_train_steps_done', 0))
        self.stage1_round = int(state.get('stage1_round', 0))
        self.stage1_val_last_step = int(state.get('stage1_val_last_step', 0))

        if state.get('start_time'):
            try:
                self.start_time = datetime.fromisoformat(state['start_time'])
            except:
                pass
        if state.get('end_time'):
            try:
                self.end_time = datetime.fromisoformat(state['end_time'])
            except:
                pass

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'id': self.id,
            'status': self.status.value,
            'config': self.config_dict,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'current_episode': self.current_episode,
            'current_step': self.current_step,
            'total_reward': self.total_reward,
            'error_message': self.error_message,
            'pid': self.pid,
            'model_path': self.model_path,
            'partial_weight_loaded': self.partial_weight_loaded,
            'mode': self.mode,  # 训练模式: "single" | "portfolio"
            'current_stage': self.current_stage,
            'stage1_completed': self.stage1_completed,
            'stage_switch_step': self.stage_switch_step,
            'stage1_train_steps_done': self.stage1_train_steps_done,
            'stage1_round': self.stage1_round,
            'stage1_val_last_step': self.stage1_val_last_step
        }

    
    def update_from_state_file(self):
        """Update session from state file (metadata only, skips metrics)."""
        state = load_state_from_file(self.id, include_metrics=False)
        if state:
            self.update_from_state(state)


class TrainingManager:
    """
    Manages training sessions using subprocesses.
    Sessions survive server restarts through state file persistence.
    """
    
    def __init__(self, base_path: str = "."):
        """Initialize training manager."""
        self.base_path = base_path
        self.sessions: Dict[str, TrainingSession] = {}
        self._recover_sessions()
    
    def _recover_sessions(self):
        """Recover sessions from state files on startup."""
        STATE_DIR.mkdir(exist_ok=True)
        
        for state_file in STATE_DIR.glob("*.json"):
            if not is_training_session_state_file(state_file):
                continue
            
            try:
                session_id = state_file.stem
                state = load_state_from_file(session_id, include_metrics=False)

                if state:
                    session = TrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state(state)
                    
                    # Check if process is still running
                    if session.status == TrainingStatus.RUNNING:
                        if session.pid and is_process_running(session.pid):
                            print(f"[Recovery] Session {session_id} still running (PID: {session.pid})")
                        else:
                            # Process died, mark as failed
                            session.status = TrainingStatus.FAILED
                            session.error_message = "Process terminated unexpectedly"
                            state['status'] = 'failed'
                            state['error_message'] = session.error_message
                            save_state_to_file(session_id, state)
                            print(f"[Recovery] Session {session_id} was running but process died")
                    
                    self.sessions[session_id] = session
                    print(f"[Recovery] Loaded session {session_id}: {session.status.value}")
                    
            except Exception as e:
                print(f"[Recovery] Failed to recover session from {state_file}: {e}")
            except Exception as e:
                print(f"[Recovery] Failed to recover session from {state_file}: {e}")

    def _scan_for_new_sessions(self):
        """Scan disk for sessions that are not in memory."""
        if not STATE_DIR.exists():
            return

        for state_file in STATE_DIR.glob("*.json"):
            if not is_training_session_state_file(state_file):
                continue
            
            session_id = state_file.stem
            
            # If session exists in memory, skip
            if session_id in self.sessions:
                continue
                
            # Found a new/missing session file
            try:
                state = load_state_from_file(session_id, include_metrics=False)
                if state:
                    print(f"[Scanner] Found orphaned session file: {session_id}")
                    session = TrainingSession(
                        id=session_id,
                        config_dict=state.get('config', {})
                    )
                    session.update_from_state(state)
                    self.sessions[session_id] = session
            except Exception as e:
                print(f"[Scanner] Failed to load session {session_id}: {e}")
    def create_session(self, config: SystemConfig) -> str:
        """Create a new training session."""
        import uuid
        session_id = str(uuid.uuid4())[:8]

        # Build stock_configs from stock_list for serialization
        stock_configs = [
            {'code': code, 'dataset': dataset}
            for code, dataset in getattr(config.env, 'stock_list', [(config.env.code, 'train')])
        ]

        # Convert config to dict for serialization
        config_dict = {
            # Multi-stock configuration (new)
            'stock_configs': stock_configs,

            # Environment config (stock_code kept for backward compatibility)
            'stock_code': config.env.code,
            'seq_length': config.env.seq_length,
            'initial_balance': config.env.initial_balance,
            'initial_stock_owned': config.env.initial_stock_owned,
            'random_init': getattr(config.env, 'random_init', True),
            
            # Training config
            'K_epochs': config.training.K_epochs,
            'eps_clip': config.training.eps_clip,
            'gamma': config.training.gamma,
            'lr_actor': config.training.lr_actor,
            'lr_critic': config.training.lr_critic,
            'update_num': config.training.update_num,
            'episode_num': config.training.episode_num,
            'step_num': config.training.step_num,
            'use_per': getattr(config.training, 'use_per', False),
            'per_batch_size': getattr(config.training, 'per_batch_size', 256),
            
            # Large Buffer Mode settings
            'large_buffer_mode': getattr(config.training, 'large_buffer_mode', False),
            'buffer_size': getattr(config.training, 'buffer_size', 2048),
            'mini_batch_size': getattr(config.training, 'mini_batch_size', 64),
            'use_gae': getattr(config.training, 'use_gae', True),
            'gae_lambda': getattr(config.training, 'gae_lambda', 0.95),
            'normalize_advantage': getattr(config.training, 'normalize_advantage', True),
            'use_mhv': getattr(config.training, 'use_mhv', False),
            'entropy_coef': getattr(config.training, 'entropy_coef', 0.005),
            'entropy_coef_end': getattr(config.training, 'entropy_coef_end', 0.01),
            'entropy_decay_steps': getattr(config.training, 'entropy_decay_steps', 500000),
            
            # Model config - common
            'architecture': getattr(config.model, 'architecture', 'lstm_base'),
            'hidden_dim': config.model.hidden_dim,
            'dropout': getattr(config.model, 'dropout', config.model.dropout_lstm),
            
            # Model config - LSTM-Base specific
            'residual_num_lstm': config.model.residual_num_lstm,
            'residual_num_fc': config.model.residual_num_fc,
            'dropout_lstm': config.model.dropout_lstm,
            
            # Model config - iTransformer specific
            'n_heads': getattr(config.model, 'n_heads', 8),
            'd_ff': getattr(config.model, 'd_ff', 512),
            'e_layers': getattr(config.model, 'e_layers', 3),

            # Reward config
            'reward_mode': getattr(config.reward, 'reward_mode', 'default'),
            'default_alpha_benchmark_exposure': getattr(
                config.reward, 'default_alpha_benchmark_exposure', 0.5
            ),
            'default_drawdown_weight': getattr(config.reward, 'default_drawdown_weight', 0.4),
            'default_invalid_action_penalty': getattr(
                config.reward, 'default_invalid_action_penalty', 0.005
            ),
            'default_invalid_action_scale': getattr(
                config.reward, 'default_invalid_action_scale', 0.045
            ),
            'default_invalid_action_cap': getattr(
                config.reward, 'default_invalid_action_cap', 0.05
            ),
            'default_flat_noop_penalty_warmup': getattr(
                config.reward, 'default_flat_noop_penalty_warmup', 3
            ),
            'default_flat_noop_penalty_scale': getattr(
                config.reward, 'default_flat_noop_penalty_scale', 0.03
            ),
            'default_flat_noop_penalty_cap': getattr(
                config.reward, 'default_flat_noop_penalty_cap', 1.5
            ),
        }
        
        session = TrainingSession(
            id=session_id,
            config=config,
            config_dict=config_dict
        )
        self.sessions[session_id] = session
        
        return session_id
    
    def start_training(self, session_id: str, resume_from: str = None) -> bool:
        """Start training as a subprocess."""
        if session_id not in self.sessions:
            return False
        
        session = self.sessions[session_id]
        if not resume_from and session.config_dict:
            resume_from = session.config_dict.get('resume_from')
        
        if session.status == TrainingStatus.RUNNING:
            return False
        
        try:
            # Clear stale stop signal before launching a fresh process.
            clear_stop_signal(STATE_DIR, session_id)

            # Get Python executable path
            python_exe = sys.executable
            script_path = os.path.join(os.path.dirname(__file__), '..', 'train_process.py')
            script_path = os.path.abspath(script_path)
            
            config_json = json.dumps(session.config_dict)
            
            # Build command arguments
            cmd = [python_exe, script_path, '--session-id', session_id, '--config', config_json]
            
            # Add resume_from if specified
            if resume_from:
                cmd.extend(['--resume-from', resume_from])
            
            # Start subprocess in its own process group so API server restarts
            # or Ctrl+C in the server terminal do not interrupt training.
            kwargs = {}
            if sys.platform == 'win32':
                kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            else:
                kwargs['start_new_session'] = True

            # Create log directory and file for subprocess output
            log_dir = Path(os.path.dirname(script_path)) / "training_state" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{session_id}.log"
            log_fh = open(log_file, 'w', encoding='utf-8')

            # Fix cuDNN version conflict: remove ROS/CUDA/local lib paths from LD_LIBRARY_PATH
            # PyTorch bundles its own cuDNN; system CUDA libs cause version mismatch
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

            print(f"[TrainingManager] Training log file: {log_file}")
            
            session.pid = process.pid
            session.status = TrainingStatus.RUNNING
            session.start_time = datetime.now()
            
            print(f"[TrainingManager] Started training process for session {session_id} (PID: {process.pid})")
            if resume_from:
                print(f"[TrainingManager] Resuming from model: {resume_from}")
            
            return True
            
        except Exception as e:
            session.status = TrainingStatus.FAILED
            session.error_message = str(e)
            print(f"[TrainingManager] Failed to start training: {e}")
            return False
    
    def stop_training(self, session_id: str) -> bool:
        """Stop a training session immediately by PID kill, with stop-signal fallback."""
        state_exists = get_state_file(session_id).exists()
        in_memory = session_id in self.sessions
        if not in_memory and not state_exists:
            return False

        # Keep stop signal for compatibility with training loop polling.
        signal_ok = request_stop_signal(STATE_DIR, session_id)
        if not signal_ok:
            print(f"[TrainingManager] WARNING: Failed to write stop signal for {session_id}")

        # Try to resolve PID from memory first, then state file.
        pid = None
        session = self.sessions.get(session_id)
        if session is not None:
            pid = session.pid

        state = None
        try:
            state = load_state_from_file(session_id, include_metrics=False)
            if pid is None and state is not None:
                pid = state.get('pid')
        except Exception as exc:
            print(f"[TrainingManager] Failed to load state for stop: {exc}")

        killed = False
        if pid:
            killed = terminate_process_by_pid(int(pid))
            if killed:
                print(f"[TrainingManager] Process terminated for session {session_id} (PID: {pid})")
            else:
                print(f"[TrainingManager] WARNING: Failed to terminate PID {pid} for {session_id}")

        # Best-effort state update.
        try:
            if state is not None:
                state['stop_requested'] = True
                if killed or (pid and not is_process_running(int(pid))):
                    state['status'] = 'cancelled'
                    state['end_time'] = datetime.now().isoformat()
                    state['error_message'] = None
                save_state_to_file(session_id, state)
        except Exception as exc:
            print(f"[TrainingManager] stop state update skipped: {exc}")

        # Update in-memory session status as well.
        if session is not None and (killed or (pid and not is_process_running(int(pid)))):
            session.status = TrainingStatus.CANCELLED
            session.end_time = datetime.now()

        print(f"[TrainingManager] Stop requested for session {session_id}, killed={killed}")
        # Return success as long as session exists and stop intent is recorded.
        return True
    
    def resume_training(self, session_id: str) -> bool:
        """Resume training in an existing session (appends data)."""
        if session_id not in self.sessions:
            return False
        
        session = self.sessions[session_id]
        
        if session.status == TrainingStatus.RUNNING:
            return False
        
        try:
            # Clear stale stop signal before relaunching process.
            clear_stop_signal(STATE_DIR, session_id)

            # Get Python executable path
            python_exe = sys.executable
            script_path = os.path.join(os.path.dirname(__file__), '..', 'train_process.py')
            script_path = os.path.abspath(script_path)
            
            config_json = json.dumps(session.config_dict)
            
            # Build command with --resume flag to indicate continuation
            cmd = [python_exe, script_path, '--session-id', session_id, '--config', config_json, '--resume']
            
            # Start subprocess in its own process group so API server restarts
            # or Ctrl+C in the server terminal do not interrupt training.
            kwargs = {}
            if sys.platform == 'win32':
                kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            else:
                kwargs['start_new_session'] = True

            # Create log directory and file for subprocess output
            log_dir = Path(os.path.dirname(script_path)) / "training_state" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{session_id}.log"
            log_fh = open(log_file, 'a', encoding='utf-8')  # Append mode for resume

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

            # Update session state from state file after resuming
            session.update_from_state_file()

            session.pid = process.pid
            session.status = TrainingStatus.RUNNING

            print(f"[TrainingManager] Resumed training for session {session_id} (PID: {process.pid})")
            
            return True
            
        except Exception as e:
            session.status = TrainingStatus.FAILED
            session.error_message = str(e)
            print(f"[TrainingManager] Failed to resume training: {e}")
            return False
    
    def get_session_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get current status of a session (reads from state file)."""
        if session_id not in self.sessions:
            return None

        session = self.sessions[session_id]

        # Update from state file to get latest info
        session.update_from_state_file()

        # Check if process is still running
        if session.status == TrainingStatus.RUNNING:
            # Check for .stop file (user requested stop)
            stop_file = STATE_DIR / f"{session_id}.stop"
            if stop_file.exists():
                # Stop was requested, mark as cancelled
                session.status = TrainingStatus.CANCELLED
                session.end_time = datetime.now()
                save_state_to_file(session_id, session.to_dict())

            # Check if PID is still alive
            elif session.pid and not is_process_running(session.pid):
                # Process died without updating state, mark as failed
                session.status = TrainingStatus.FAILED
                session.error_message = "Process exited unexpectedly"
                session.end_time = datetime.now()
                save_state_to_file(session_id, session.to_dict())
        
        return session.to_dict()
    
    def list_sessions(self, refresh: bool = False, limit: Optional[int] = 50) -> List[Dict[str, Any]]:
        """List all training sessions."""
        if refresh:
            # Manual refresh is allowed to scan disk for orphaned sessions.
            self._scan_for_new_sessions()
        
        # Lightweight page loads only refresh active sessions. Full disk refresh is
        # available from the UI refresh button.
        sessions_to_refresh = self.sessions.values() if refresh else (
            session for session in self.sessions.values()
            if session.status == TrainingStatus.RUNNING
        )
        for session in sessions_to_refresh:
            session.update_from_state_file()
        
        items = [
            session.to_dict()
            for session in self.sessions.values()
            if not session.id.endswith("_best")
        ]
        items.sort(
            key=lambda s: s.get('start_time') or s.get('end_time') or '',
            reverse=True
        )
        if limit:
            items = items[:limit]
        return items
    
    def get_metrics_history(self, session_id: str) -> List[Dict[str, float]]:
        """Get metrics history for a session (reads from JSONL sidecar)."""
        if session_id not in self.sessions:
            return []
        return read_metrics_jsonl(STATE_DIR, session_id, 'metrics_history')


# Global training manager instance
_training_manager: Optional[TrainingManager] = None


def get_training_manager() -> TrainingManager:
    """Get or create global training manager."""
    global _training_manager
    if _training_manager is None:
        _training_manager = TrainingManager()
    return _training_manager
