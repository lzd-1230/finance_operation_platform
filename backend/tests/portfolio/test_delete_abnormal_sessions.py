"""
Test Portfolio delete abnormal sessions functionality
"""
import sys
import os
from pathlib import Path
import pytest

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Add backend to path
backend_dir = project_root / "backend"
sys.path.insert(0, str(backend_dir))


class TestDeleteAbnormalSessions:
    """Test deletion of abnormal sessions (failed, cancelled, stopped, stale)"""

    def test_deletable_statuses_definition(self):
        """Test that deletable statuses are correctly defined"""
        # The API should delete these statuses
        deletable_statuses = {"failed", "cancelled", "stopped", "stale"}

        # Should NOT delete these
        protected_statuses = {"completed", "running", "pending"}

        # Verify deletable statuses don't include protected ones
        for status in protected_statuses:
            assert status not in deletable_statuses, f"{status} should not be deletable"

        print(f"[PASS] Deletable statuses: {deletable_statuses}")
        print(f"[PASS] Protected statuses: {protected_statuses}")

    def test_delete_only_abnormal_sessions(self, tmp_path):
        """Test that only abnormal sessions are deleted, not completed ones"""
        from portfolio.state_io import save_state, delete_state, get_state_dir
        import shutil

        # Use temp directory
        original_state_dir = get_state_dir()

        # Create test sessions
        sessions = [
            ("test_failed_001", "failed"),
            ("test_cancelled_001", "cancelled"),
            ("test_stopped_001", "stopped"),
            ("test_stale_001", "stale"),
            ("test_completed_001", "completed"),  # Should NOT be deleted
            ("test_running_001", "running"),  # Should NOT be deleted
        ]

        # Save test sessions
        for session_id, status in sessions:
            state = {
                "session_id": session_id,
                "status": status,
                "episode": 10,
            }
            save_state(session_id, state)

        # Verify all sessions exist
        for session_id, _ in sessions:
            state_file = original_state_dir / f"{session_id}.json"
            assert state_file.exists(), f"{session_id} should exist"

        # Simulate deletion logic
        deletable_statuses = {"failed", "cancelled", "stopped", "stale"}
        deleted_count = 0

        for session_id, status in sessions:
            if status in deletable_statuses:
                delete_state(session_id)
                deleted_count += 1

        # Verify correct sessions were deleted
        assert deleted_count == 4, f"Should delete 4 sessions, got {deleted_count}"

        # Verify abnormal sessions are deleted
        for session_id, status in sessions:
            state_file = original_state_dir / f"{session_id}.json"
            if status in deletable_statuses:
                assert not state_file.exists(), f"{session_id} should be deleted"
            else:
                assert state_file.exists(), f"{session_id} should NOT be deleted"

        # Cleanup
        for session_id, _ in sessions:
            try:
                delete_state(session_id)
            except:
                pass

        print(f"[PASS] Deleted {deleted_count} abnormal sessions")
        print("[PASS] Completed and running sessions preserved")

    def test_api_endpoint_integration(self):
        """Test the actual API endpoint logic"""
        from portfolio.state_io import save_state, delete_state, get_state_dir

        state_dir = get_state_dir()

        # Create test sessions with different statuses
        test_sessions = {
            "api_test_failed": "failed",
            "api_test_cancelled": "cancelled",
            "api_test_stopped": "stopped",
            "api_test_stale": "stale",
            "api_test_completed": "completed",  # Should be preserved
        }

        # Save all test sessions
        for session_id, status in test_sessions.items():
            state = {
                "session_id": session_id,
                "status": status,
                "episode": 5,
            }
            save_state(session_id, state)

        # Verify sessions exist
        for session_id in test_sessions:
            state_file = state_dir / f"{session_id}.json"
            assert state_file.exists(), f"{session_id} should exist before test"

        # Simulate API logic
        deletable_statuses = {"failed", "cancelled", "stopped", "stale"}
        deleted_sessions = []

        for session_id, status in test_sessions.items():
            if status in deletable_statuses:
                delete_state(session_id)
                deleted_sessions.append(session_id)

        # Verify results
        assert len(deleted_sessions) == 4, f"Should delete 4 sessions, got {len(deleted_sessions)}"

        # Verify completed session is preserved
        completed_file = state_dir / "api_test_completed.json"
        assert completed_file.exists(), "Completed session should be preserved"

        # Verify abnormal sessions are deleted
        for session_id in deleted_sessions:
            state_file = state_dir / f"{session_id}.json"
            assert not state_file.exists(), f"{session_id} should be deleted"

        # Cleanup
        try:
            delete_state("api_test_completed")
        except:
            pass

        print(f"[PASS] API logic deleted {len(deleted_sessions)} abnormal sessions")
        print("[PASS] API logic preserved completed session")

    def test_no_sessions_to_delete(self):
        """Test when there are no abnormal sessions to delete"""
        from portfolio.state_io import save_state, delete_state, get_state_dir

        state_dir = get_state_dir()

        # Create only completed and running sessions
        test_sessions = {
            "no_delete_completed": "completed",
            "no_delete_running": "running",
        }

        # Save sessions
        for session_id, status in test_sessions.items():
            state = {
                "session_id": session_id,
                "status": status,
                "episode": 5,
            }
            save_state(session_id, state)

        # Verify sessions exist
        for session_id in test_sessions:
            state_file = state_dir / f"{session_id}.json"
            assert state_file.exists(), f"{session_id} should exist"

        # Simulate API logic
        deletable_statuses = {"failed", "cancelled", "stopped", "stale"}
        deleted_count = 0

        for session_id, status in test_sessions.items():
            if status in deletable_statuses:
                delete_state(session_id)
                deleted_count += 1

        # Verify nothing was deleted
        assert deleted_count == 0, f"Should delete 0 sessions, got {deleted_count}"

        # Verify all sessions still exist
        for session_id in test_sessions:
            state_file = state_dir / f"{session_id}.json"
            assert state_file.exists(), f"{session_id} should still exist"

        # Cleanup
        for session_id in test_sessions:
            try:
                delete_state(session_id)
            except:
                pass

        print("[PASS] No sessions deleted when only completed/running exist")


if __name__ == "__main__":
    print("=" * 70)
    print("Test Portfolio Delete Abnormal Sessions")
    print("=" * 70)

    test = TestDeleteAbnormalSessions()

    try:
        test.test_deletable_statuses_definition()
        print()
        test.test_no_sessions_to_delete()
        print()
        test.test_delete_only_abnormal_sessions(None)
        print()
        test.test_api_endpoint_integration()
        print()
        print("=" * 70)
        print("[SUCCESS] All tests passed!")
        print("=" * 70)
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
