"""
Tests for database-backed Prompt Tuning state management.

Tests cover:
1. DatabaseTuningStateManager save/load/list/delete operations
2. JSON fallback when database is unavailable
3. Import from JSON to database
4. Session serialization/deserialization
"""

import pytest
import sys
import os
from datetime import datetime
from unittest.mock import patch, MagicMock, Mock
import tempfile
import json

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.prompt_tuning.models import TuningSession, TuningRound, BacktestCaseResult
from backend.prompt_tuning.db_state_manager import DatabaseTuningStateManager


class TestDatabaseTuningStateManager:
    """Tests for DatabaseTuningStateManager class."""

    @pytest.fixture
    def temp_json_dir(self, tmp_path):
        """Create temporary JSON state directory."""
        json_dir = tmp_path / "tuning_state"
        json_dir.mkdir()
        return json_dir

    @pytest.fixture
    def sample_session(self):
        """Create a sample tuning session for testing."""
        return TuningSession(
            session_id="test-session-001",
            status="completed",
            config={"max_rounds": 5, "test_cases": []},
            rounds=[
                TuningRound(
                    round_number=1,
                    system_prompt="Test prompt",
                    status="completed",
                    avg_composite_score=0.5,
                )
            ],
            current_round=1,
            best_round=1,
            best_score=0.5,
            best_prompt="Best prompt",
            initial_prompt="Initial prompt",
            progress_detail="Completed",
            overall_progress_percent=100.0,
            created_at="2025-02-13T10:00:00",
            updated_at="2025-02-13T11:00:00",
            process_type="subprocess",
            pid=12345,
        )

    def test_init_with_database_available(self):
        """Test initialization when database is available."""
        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                mock_pool.return_value.health_check.return_value = {"healthy": True}

                manager = DatabaseTuningStateManager(fallback_to_json=False)
                assert manager._db_available is True

    def test_init_with_database_unavailable_fallback_enabled(self, temp_json_dir):
        """Test initialization when database is unavailable but fallback is enabled."""
        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            assert manager._db_available is False
            assert manager.fallback_to_json is True

    def test_init_with_database_unavailable_fallback_disabled(self):
        """Test initialization when database is unavailable and fallback is disabled."""
        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            with pytest.raises(RuntimeError, match="Database not available"):
                DatabaseTuningStateManager(fallback_to_json=False)

    def test_save_to_json_fallback(self, sample_session, temp_json_dir):
        """Test saving session to JSON when database is unavailable."""
        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            success = manager.save_session(sample_session)
            assert success is True

            # Verify file exists
            json_file = temp_json_dir / f"{sample_session.session_id}.json"
            assert json_file.exists()

            # Verify content
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            assert data["session_id"] == sample_session.session_id
            assert data["status"] == "completed"

    def test_load_from_json_fallback(self, sample_session, temp_json_dir):
        """Test loading session from JSON when database is unavailable."""
        # First save
        json_file = temp_json_dir / f"{sample_session.session_id}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(sample_session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            loaded = manager.load_session(sample_session.session_id)
            assert loaded is not None
            assert loaded.session_id == sample_session.session_id
            assert loaded.status == "completed"
            assert loaded.best_score == 0.5

    def test_list_from_json_fallback(self, sample_session, temp_json_dir):
        """Test listing sessions from JSON when database is unavailable."""
        # Save multiple sessions
        for i in range(3):
            session = TuningSession(
                session_id=f"test-session-{i:03d}",
                status="completed",
                config={},
                created_at=f"2025-02-13T10:0{i}:00",
            )
            json_file = temp_json_dir / f"{session.session_id}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            sessions = manager.list_sessions()
            assert len(sessions) == 3
            # Verify sorted by created_at descending
            assert sessions[0].session_id == "test-session-002"

    def test_delete_from_json(self, sample_session, temp_json_dir):
        """Test deleting session from JSON."""
        # First save
        json_file = temp_json_dir / f"{sample_session.session_id}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(sample_session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            success = manager.delete_session(sample_session.session_id)
            assert success is True
            assert not json_file.exists()

    def test_save_to_database_success(self, sample_session):
        """Test saving session to database."""
        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                mock_pool.return_value.execute_update.return_value = 1

                manager = DatabaseTuningStateManager(fallback_to_json=False)
                manager._db_available = True

                success = manager.save_session(sample_session)
                assert success is True
                # Verify execute_update was called
                mock_pool.return_value.execute_update.assert_called_once()

    def test_load_from_database_success(self, sample_session):
        """Test loading session from database."""
        # Mock database row
        db_row = {
            "session_id": sample_session.session_id,
            "status": "completed",
            "process_type": "subprocess",
            "pid": 12345,
            "config_json": json.dumps({"max_rounds": 5, "test_cases": []}),
            "initial_prompt": "Initial prompt",
            "current_round": 1,
            "best_round": 1,
            "best_score": 0.5,
            "best_prompt": "Best prompt",
            "rounds_json": json.dumps([r.to_dict() for r in sample_session.rounds]),
            "progress_detail": "Completed",
            "overall_progress_percent": 100.0,
            "error_message": "",
            "cancel_requested": False,
            "created_at": datetime(2025, 2, 13, 10, 0, 0),
            "updated_at": datetime(2025, 2, 13, 11, 0, 0),
            "last_heartbeat": None,
        }

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                mock_pool.return_value.execute_query.return_value = [db_row]

                manager = DatabaseTuningStateManager(fallback_to_json=False)
                manager._db_available = True

                loaded = manager.load_session(sample_session.session_id)
                assert loaded is not None
                assert loaded.session_id == sample_session.session_id
                assert loaded.status == "completed"

    def test_list_from_database_success(self, sample_session):
        """Test listing sessions from database."""
        db_rows = [
            {
                "session_id": "test-001",
                "status": "completed",
                "process_type": "subprocess",
                "pid": None,
                "config_json": "{}",
                "initial_prompt": "",
                "current_round": 0,
                "best_round": -1,
                "best_score": None,
                "best_prompt": "",
                "rounds_json": "[]",
                "progress_detail": "",
                "overall_progress_percent": 0.0,
                "error_message": "",
                "cancel_requested": False,
                "created_at": datetime(2025, 2, 13, 10, 0, 0),
                "updated_at": datetime(2025, 2, 13, 11, 0, 0),
                "last_heartbeat": None,
            }
        ]

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                mock_pool.return_value.execute_query.return_value = db_rows

                manager = DatabaseTuningStateManager(fallback_to_json=False)
                manager._db_available = True

                sessions = manager.list_sessions()
                assert len(sessions) == 1
                assert sessions[0].session_id == "test-001"

    def test_import_from_json_specific_session(self, sample_session, temp_json_dir):
        """Test importing specific session from JSON to database."""
        # Save to JSON
        json_file = temp_json_dir / f"{sample_session.session_id}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(sample_session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                # Mock database operations
                mock_pool.return_value.execute_query.return_value = []  # No existing session
                mock_pool.return_value.execute_update.return_value = 1

                manager = DatabaseTuningStateManager(fallback_to_json=True)
                manager._db_available = True
                manager._json_state_dir = temp_json_dir

                imported_count = manager.import_from_json(sample_session.session_id)
                assert imported_count == 1

    def test_import_from_json_all_sessions(self, temp_json_dir):
        """Test importing all sessions from JSON to database."""
        # Create multiple JSON sessions
        for i in range(3):
            session = TuningSession(
                session_id=f"test-session-{i:03d}",
                status="completed",
                config={},
                created_at=f"2025-02-13T10:0{i}:00",
            )
            json_file = temp_json_dir / f"{session.session_id}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                # Mock database operations
                mock_pool.return_value.execute_query.return_value = []  # No existing sessions
                mock_pool.return_value.execute_update.return_value = 1

                manager = DatabaseTuningStateManager(fallback_to_json=True)
                manager._db_available = True
                manager._json_state_dir = temp_json_dir

                imported_count = manager.import_from_json()
                assert imported_count == 3

    def test_import_skips_existing_sessions(self, sample_session, temp_json_dir):
        """Test that import skips sessions that already exist in database."""
        # Save to JSON
        json_file = temp_json_dir / f"{sample_session.session_id}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(sample_session.to_dict(), f)

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', True):
            with patch('backend.prompt_tuning.db_state_manager.get_db_pool') as mock_pool:
                # Mock database has existing session
                db_row = {
                    "session_id": sample_session.session_id,
                    "status": "completed",
                    "process_type": "subprocess",
                    "pid": None,
                    "config_json": "{}",
                    "initial_prompt": "",
                    "current_round": 0,
                    "best_round": -1,
                    "best_score": None,
                    "best_prompt": "",
                    "rounds_json": "[]",
                    "progress_detail": "",
                    "overall_progress_percent": 0.0,
                    "error_message": "",
                    "cancel_requested": False,
                    "created_at": datetime(2025, 2, 13, 10, 0, 0),
                    "updated_at": datetime(2025, 2, 13, 11, 0, 0),
                    "last_heartbeat": None,
                }
                mock_pool.return_value.execute_query.return_value = [db_row]

                manager = DatabaseTuningStateManager(fallback_to_json=True)
                manager._db_available = True
                manager._json_state_dir = temp_json_dir

                imported_count = manager.import_from_json(sample_session.session_id)
                assert imported_count == 0  # Skipped because already exists

    def test_handle_inf_score_serialization(self, temp_json_dir):
        """Test that -inf scores are handled correctly during serialization."""
        session = TuningSession(
            session_id="test-inf-score",
            status="pending",
            config={},
            best_score=float("-inf"),  # Should be serialized as None
        )

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            success = manager.save_session(session)
            assert success is True

            # Load and verify
            loaded = manager.load_session(session.session_id)
            assert loaded is not None
            assert loaded.best_score == float("-inf")  # Converted back from None


class TestDatabaseStateManagerIntegration:
    """Integration tests for DatabaseTuningStateManager with session_manager."""

    @pytest.fixture
    def temp_json_dir(self, tmp_path):
        """Create temporary JSON state directory."""
        json_dir = tmp_path / "tuning_state"
        json_dir.mkdir()
        return json_dir

    def test_session_manager_uses_database_backend(self):
        """Test that session_manager correctly uses database backend."""
        with patch('backend.prompt_tuning.session_manager.get_db_tuning_state_manager') as mock_get_db:
            mock_db_mgr = MagicMock()
            mock_get_db.return_value = mock_db_mgr

            # Import after patching
            from backend.prompt_tuning.session_manager import get_tuning_session_manager

            manager = get_tuning_session_manager()

            # Verify database manager is being used
            assert mock_get_db.called

    def test_session_persistence_flow(self, temp_json_dir):
        """Test full session persistence flow: save -> load -> delete."""
        session = TuningSession(
            session_id="integration-test-001",
            status="running",
            config={"max_rounds": 5},
            current_round=2,
        )

        with patch('backend.prompt_tuning.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabaseTuningStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_json_dir

            # Save
            assert manager.save_session(session) is True

            # Load
            loaded = manager.load_session(session.session_id)
            assert loaded is not None
            assert loaded.current_round == 2

            # Delete
            assert manager.delete_session(session.session_id) is True

            # Verify deleted
            loaded_again = manager.load_session(session.session_id)
            assert loaded_again is None
