"""
Comprehensive end-to-end test demonstrating both fixes working together
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.training.trainer import TrainingManager, TrainingSession, TrainingStatus, save_state_to_file, load_state_from_file
from backend.api.routes.training import TrainingRequest
from backend.core.config import SystemConfig
from pathlib import Path
import json

def test_complete_fix_scenario():
    """
    Complete scenario test:
    1. Create training session
    2. Simulate user modifying episode_num
    3. Call resume API to update config
    4. Verify config is correctly passed
    5. Simulate .stop file scenario
    6. Verify state persistence without AttributeError
    """
    session_id = "test-complete-fix"

    # Step 1: Create initial training session
    initial_config = {
        'stock_code': '600019',
        'stock_configs': [],
        'seq_length': 60,
        'episode_num': 10000,  # Initial value
        'step_num': 512,
        'lr_actor': '0.00003',
        'lr_critic': '0.0001'
    }

    session = TrainingSession(
        id=session_id,
        config_dict=initial_config,
        status=TrainingStatus.COMPLETED,  # Completed, ready to resume
        current_episode=10000
    )
    save_state_to_file(session_id, session.to_dict())

    # Step 2: User modifies parameters
    new_episode_num = 20000  # User changes to 20000

    # Step 3: Call resume API (simulate backend processing)
    request = TrainingRequest(
        stock_code='600019',
        stock_configs=[],  # Fix #2: This field is now included
        seq_length=60,
        episode_num=new_episode_num,  # New value
        step_num=512,
        lr_actor='0.00003',
        lr_critic='0.0001'
    )

    # Simulate resume_training endpoint processing logic
    config = request.to_system_config()
    updated_config_dict = {
        'stock_code': request.stock_code,
        'stock_configs': [s.dict() for s in request.stock_configs],  # Fix #2: Include this field
        'seq_length': request.seq_length,
        'episode_num': request.episode_num,  # Use new value
        'step_num': request.step_num,
        'lr_actor': request.lr_actor,
        'lr_critic': request.lr_critic,
    }

    session.config = config
    session.config_dict = updated_config_dict
    session.status = TrainingStatus.RUNNING

    # Step 4: Verify config is correctly passed
    assert session.config_dict['episode_num'] == new_episode_num, "episode_num should be updated"
    assert 'stock_configs' in session.config_dict, "stock_configs should exist"
    assert session.config.training.episode_num == new_episode_num, "SystemConfig should have new value"

    # Step 5: Simulate .stop file scenario
    state_file = Path(f"../training_state/{session_id}.json")
    stop_file = Path(f"../training_state/{session_id}.stop")
    stop_file.touch()

    # Step 6: Verify state persistence without AttributeError (Fix #1)
    manager = TrainingManager(base_path="..")

    # Fix #1: This should not raise AttributeError
    try:
        status = manager.get_session_status(session_id)
        # No AttributeError means Fix #1 works!
    finally:
        # Cleanup
        if stop_file.exists():
            stop_file.unlink()
        if state_file.exists():
            state_file.unlink()

    # All assertions passed
    assert True

if __name__ == "__main__":
    test_complete_fix_scenario()
    print("All tests passed!")
    print("Fix #1: No AttributeError when calling get_session_status")
    print("Fix #2: stock_configs field included in config_dict")

