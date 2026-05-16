"""
Test script to verify resume training config update issue
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.training.trainer import TrainingManager, TrainingSession, TrainingStatus, save_state_to_file, load_state_from_file
from backend.core.config import SystemConfig, TrainingConfig, EnvConfig, ModelConfig
import tempfile
import json
from pathlib import Path

def test_session_has_no_save_method():
    """Verify that TrainingSession doesn't have save_to_state_file method"""
    session = TrainingSession(id="test-123")
    assert hasattr(session, 'update_from_state_file'), "Should have update_from_state_file"
    assert not hasattr(session, 'save_to_state_file'), "Should NOT have save_to_state_file"
    print("✓ Confirmed: TrainingSession has no save_to_state_file method")

def test_state_persistence_pattern():
    """Verify the correct pattern for saving state"""
    session_id = "test-persist-check"
    session = TrainingSession(
        id=session_id,
        status=TrainingStatus.CANCELLED,
        current_episode=100
    )

    # Correct pattern: convert to dict and use module-level function
    state_dict = session.to_dict()
    save_state_to_file(session_id, state_dict)

    # Verify it was saved
    loaded = load_state_from_file(session_id)
    assert loaded is not None, "State should be saved"
    assert loaded['current_episode'] == 100, "Episode should match"
    assert loaded['status'] == 'cancelled', "Status should match"

    # Cleanup
    state_file = Path(f"../training_state/{session_id}.json")
    if state_file.exists():
        state_file.unlink()

    print("✓ Confirmed: Correct pattern is to_dict() + save_state_to_file()")

if __name__ == "__main__":
    test_session_has_no_save_method()
    test_state_persistence_pattern()
    print("\n✓ All hypothesis tests passed")
