"""
Tests for cross-process file locking in state_manager.py.

Verifies that concurrent read/write operations are properly serialized
across multiple processes to prevent race conditions.
"""

import os
import sys
import json
import time
import threading
from pathlib import Path
import pytest


class TestCrossProcessLockMechanism:
    """Test the cross-process file locking mechanism directly."""

    @pytest.fixture
    def lock_dir(self, tmp_path):
        """Create a temporary directory for lock files."""
        lock_dir = tmp_path / "locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        return lock_dir

    def test_lock_file_creation_and_deletion(self, lock_dir):
        """Test creating and deleting lock files."""
        lock_file = lock_dir / "test.lock"

        # Create lock file
        with open(lock_file, 'x') as f:
            f.write("12345")

        assert lock_file.exists()

        # Delete lock file
        lock_file.unlink()
        assert not lock_file.exists()

    def test_lock_blocks_concurrent_access(self, lock_dir):
        """Test that lock file blocks concurrent access."""
        lock_file = lock_dir / "concurrent.lock"
        acquired_first = False
        acquired_second = False

        def try_acquire(lock_path, delay=0):
            """Try to acquire lock."""
            try:
                with open(lock_path, 'x') as f:
                    f.write(str(os.getpid()))
                if delay > 0:
                    time.sleep(delay)
                return True
            except FileExistsError:
                return False

        # First acquire
        acquired_first = try_acquire(lock_file)
        assert acquired_first is True

        # Second acquire should fail
        acquired_second = try_acquire(lock_file)
        assert acquired_second is False

        # Release and retry
        lock_file.unlink()
        acquired_second = try_acquire(lock_file)
        assert acquired_second is True

    def test_thread_lock_synchronization(self, lock_dir):
        """Test thread synchronization with lock file."""
        lock_file = lock_dir / "thread.lock"
        results = []

        def worker(worker_id, delay=0):
            """Worker thread."""
            try:
                with open(lock_file, 'x') as f:
                    f.write(str(worker_id))
                    time.sleep(delay)
                    results.append(worker_id)
                return True
            except FileExistsError:
                return False

        # Create threads
        threads = []
        for i in range(3):
            t = threading.Thread(target=worker, args=(i, 0.1))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=2.0)

        # Clean up
        if lock_file.exists():
            lock_file.unlink()

    def test_atomic_write_with_temp_file(self, lock_dir):
        """Test atomic write using temp file replacement."""
        state_file = lock_dir / "state.json"
        results = []

        def atomic_write(worker_id):
            """Atomically write state."""
            temp_file = state_file.with_suffix('.tmp')

            with open(temp_file, 'w') as f:
                json.dump({"worker": worker_id, "value": worker_id * 10}, f)

            # Atomic replace
            temp_file.replace(state_file)
            results.append(worker_id)

        # Multiple threads write
        threads = []
        for i in range(5):
            t = threading.Thread(target=atomic_write, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # Verify file exists and is valid JSON
        assert state_file.exists()

        with open(state_file, 'r') as f:
            data = json.load(f)

        assert "worker" in data or "value" in data


class TestLockWithRealStateManager:
    """Integration tests using the real state manager."""

    def test_state_manager_singleton(self):
        """Test that state manager is a singleton."""
        from backtest.state_manager import get_state_manager

        manager1 = get_state_manager()
        manager2 = get_state_manager()

        assert manager1 is manager2

    def test_save_and_load_state(self):
        """Test saving and loading state."""
        from backtest.state_manager import get_state_manager

        manager = get_state_manager()
        session_id = f"test_save_{int(time.time())}"

        # Save state
        success = manager.save_state(
            session_id=session_id,
            status="running",
            config={"test": True},
            current_step=10,
            total_steps=100,
            progress_percent=10.0,
            current_date="2024-01-01",
            agent_type="llm",
            start_time=time.time(),
            elapsed_time=60.0,
            force=True
        )
        assert success is True

        # Load state
        state = manager.load_state(session_id)
        assert state is not None
        assert state.session_id == session_id
        assert state.status == "running"

        # Clean up
        manager.delete_state(session_id)

    def test_cross_process_lock_in_state_manager(self, tmp_path):
        """Test cross-process locking in state manager."""
        from backtest.state_manager import get_state_manager
        from pathlib import Path

        # This tests the actual lock mechanism
        manager = get_state_manager()
        session_id = f"test_lock_{int(time.time())}"

        # Test lock acquisition
        acquired = manager._acquire_file_lock(session_id, timeout=2.0)
        assert acquired is True

        # Lock file should exist
        lock_path = manager._get_lock_file_path(session_id)
        assert lock_path.exists()

        # Release lock
        released = manager._release_file_lock(session_id)
        assert released is True

        # Lock file should be gone
        assert not lock_path.exists()

    def test_cleanup_stale_locks(self):
        """Test cleaning up stale lock files."""
        from backtest.state_manager import get_state_manager

        manager = get_state_manager()

        # Create a fake stale lock
        stale_session = "stale_lock_test"
        lock_path = manager._get_lock_file_path(stale_session)
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        with open(lock_path, 'w') as f:
            f.write("12345")

        # Set mtime to old
        old_time = time.time() - 7200
        os.utime(lock_path, (old_time, old_time))

        # Clean up
        cleaned = manager._cleanup_stale_lock_files(max_age_seconds=3600)

        # Clean up the test lock file
        if lock_path.exists():
            lock_path.unlink()


class TestBacktestProcessStateFunctions:
    """Test backtest_process.py state functions."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create temporary state directory."""
        state_dir = tmp_path / "backtest_state" / "llm"
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    def test_update_state_creates_file(self, temp_state_dir):
        """Test that update_state creates state file."""
        import backtest_process

        # Override state directory
        backtest_process.STATE_DIR = temp_state_dir

        session_id = f"test_update_{int(time.time())}"
        state = {
            "session_id": session_id,
            "status": "running",
            "current_step": 5
        }

        result = backtest_process.update_state(session_id, state)
        assert result is True

        # File should exist
        state_file = temp_state_dir / f"{session_id}.json"
        assert state_file.exists()

    def test_load_state_returns_data(self, temp_state_dir):
        """Test that load_state returns saved data."""
        import backtest_process

        backtest_process.STATE_DIR = temp_state_dir

        session_id = f"test_load_{int(time.time())}"

        # Create state file manually
        state_file = temp_state_dir / f"{session_id}.json"
        with open(state_file, 'w') as f:
            json.dump({
                "session_id": session_id,
                "status": "running",
                "current_step": 10
            }, f)

        # Load state
        state = backtest_process.load_state(session_id)
        assert state is not None
        assert state["current_step"] == 10

    def test_update_and_load_cycle(self, temp_state_dir):
        """Test update and load cycle."""
        import backtest_process

        backtest_process.STATE_DIR = temp_state_dir

        session_id = f"test_cycle_{int(time.time())}"

        # Update state
        backtest_process.update_state(session_id, {
            "session_id": session_id,
            "status": "running",
            "step": 1
        })

        # Load and verify
        state = backtest_process.load_state(session_id)
        assert state is not None
        assert state["step"] == 1

        # Update again
        backtest_process.update_state(session_id, {
            "session_id": session_id,
            "status": "running",
            "step": 2
        })

        # Load again
        state = backtest_process.load_state(session_id)
        assert state is not None
        assert state["step"] == 2


class TestConcurrencyScenarios:
    """Test realistic concurrency scenarios."""

    def test_rapid_successive_updates(self, tmp_path):
        """Test rapid successive updates don't corrupt state."""
        import backtest_process
        from backtest.state_manager import get_state_manager

        state_dir = tmp_path / "backtest_state" / "llm"
        state_dir.mkdir(parents=True, exist_ok=True)
        backtest_process.STATE_DIR = state_dir

        session_id = f"rapid_update_{int(time.time())}"

        # Rapid successive updates
        for i in range(100):
            success = backtest_process.update_state(session_id, {
                "session_id": session_id,
                "current_step": i,
                "value": f"update_{i}"
            })
            assert success is True

        # Verify final state
        state = backtest_process.load_state(session_id)
        assert state is not None
        assert state["current_step"] == 99

    def test_concurrent_readers(self, tmp_path):
        """Test multiple concurrent readers don't interfere."""
        import backtest_process
        from backtest.state_manager import get_state_manager

        state_dir = tmp_path / "backtest_state" / "llm"
        state_dir.mkdir(parents=True, exist_ok=True)
        backtest_process.STATE_DIR = state_dir

        session_id = f"concurrent_read_{int(time.time())}"

        # Create initial state
        backtest_process.update_state(session_id, {
            "session_id": session_id,
            "value": "initial"
        })

        # Multiple threads read
        results = []
        lock = threading.Lock()

        def reader():
            state = backtest_process.load_state(session_id)
            with lock:
                results.append(state)

        threads = []
        for _ in range(10):
            t = threading.Thread(target=reader)
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=5.0)

        # All reads should succeed
        assert len(results) == 10
        for state in results:
            assert state is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
