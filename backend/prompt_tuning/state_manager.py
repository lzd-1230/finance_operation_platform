"""
State persistence manager for Prompt Tuning sessions.

Handles JSON file-based state persistence with atomic writes.
"""

import json
import os
import time
from pathlib import Path
from typing import Optional, List

from .models import TuningSession


def _get_tuning_state_dir() -> Path:
    """Get the tuning state directory path."""
    state_dir = (
        Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        / "tuning_state"
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir


class _SafeJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles inf/nan values."""

    def default(self, obj):
        # Handle NaN and Infinity values
        if isinstance(obj, float):
            if obj != obj:  # NaN
                return None
            if obj == float("inf") or obj == float("-inf"):
                return None
        return super().default(obj)

    def iterencode(self, obj, _one_shot=False):
        """Override iterencode to handle float values."""

        def _replace_inf_nan(value):
            if isinstance(value, float):
                if value != value:  # NaN
                    return None
                if value == float("inf") or value == float("-inf"):
                    return None
            return value

        # Use the parent's iterencode with our replacement logic
        for chunk in super().iterencode(obj, _one_shot):
            # This is a simplified approach - for full safety we'd need custom encoding
            yield chunk


def _atomic_write_json(file_path: Path, data: dict) -> None:
    """Atomically write JSON to avoid readers observing partial file content.

    Uses custom encoder to handle inf/nan values by converting them to None.
    """
    temp_file = file_path.with_name(
        f"{file_path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    )
    try:
        # First pass: convert any inf/nan values to None recursively
        def clean_value(value):
            if isinstance(value, float):
                if value != value or value == float("inf") or value == float("-inf"):
                    return None
                return value
            elif isinstance(value, dict):
                return {k: clean_value(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [clean_value(v) for v in value]
            return value

        cleaned_data = clean_value(data)

        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
        temp_file.replace(file_path)
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass


class TuningStateManager:
    """Manages persistent state for tuning sessions."""

    def __init__(self):
        self._state_dir = _get_tuning_state_dir()

    def save_session(self, session: TuningSession) -> bool:
        """Save session state to JSON file."""
        try:
            file_path = self._state_dir / f"{session.session_id}.json"
            # Must save full view to keep step_records for Prompt Tuning context reconstruction
            _atomic_write_json(file_path, session.to_dict(view="full"))
            return True
        except Exception as e:
            print(f"[TuningState] Error saving session {session.session_id}: {e}")
            return False
    async def async_save_session(self, session: TuningSession) -> bool:
        """Save session state to JSON file asynchronously (non-blocking)."""
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.save_session, session)

    def load_session(self, session_id: str) -> Optional[TuningSession]:
        """Load session state from JSON file."""
        try:
            file_path = self._state_dir / f"{session_id}.json"
            if not file_path.exists():
                return None
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return TuningSession.from_dict(data)
        except Exception as e:
            print(f"[TuningState] Error loading session {session_id}: {e}")
            return None

    def delete_session(self, session_id: str) -> bool:
        """Delete session state file."""
        try:
            file_path = self._state_dir / f"{session_id}.json"
            if file_path.exists():
                file_path.unlink()
            return True
        except Exception as e:
            print(f"[TuningState] Error deleting session {session_id}: {e}")
            return False

    def list_sessions(self) -> List[TuningSession]:
        """List all saved sessions."""
        sessions = []
        try:
            for f in self._state_dir.glob("*.json"):
                if f.name.startswith("__") or f.name.startswith("."):
                    continue
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    session = TuningSession.from_dict(data)
                    if not session.session_id or session.session_id.startswith("__"):
                        continue
                    sessions.append(session)
                except Exception as e:
                    print(f"[TuningState] Error loading {f.name}: {e}")
        except Exception as e:
            print(f"[TuningState] Error listing sessions: {e}")
        # Sort by created_at descending
        sessions.sort(key=lambda s: s.created_at, reverse=True)
        return sessions


# Singleton
_state_manager: Optional[TuningStateManager] = None


def get_tuning_state_manager() -> TuningStateManager:
    global _state_manager
    if _state_manager is None:
        _state_manager = TuningStateManager()
    return _state_manager
