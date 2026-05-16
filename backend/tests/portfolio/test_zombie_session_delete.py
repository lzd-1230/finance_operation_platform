"""
Test Portfolio Zombie Session Delete Functionality
"""
import sys
import os
import json
import tempfile
import shutil
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Add backend to path
backend_dir = project_root / "backend"
sys.path.insert(0, str(backend_dir))

def test_zombie_session_detection():
    """测试僵尸会话检测"""
    import platform
    import subprocess

    def is_process_alive(pid: int) -> bool:
        """Check if a process with given PID is still alive."""
        if pid is None or pid <= 0:
            return False
        try:
            system = platform.system()
            if system == "Windows":
                result = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                return str(pid) in result.stdout
            else:
                import psutil
                return psutil.pid_exists(pid)
        except Exception:
            return False

    # 测试不存在的进程
    fake_pid = 999999
    assert not is_process_alive(fake_pid), f"Fake PID {fake_pid} should be dead"

    # 测试当前进程
    current_pid = os.getpid()
    assert is_process_alive(current_pid), f"Current PID {current_pid} should be alive"

    print("[PASS] is_process_alive() function test passed")

def test_delete_zombie_session():
    """测试删除僵尸会话的完整流程"""
    from portfolio.state_io import save_state, load_state, delete_state, get_state_dir

    state_dir = get_state_dir()
    test_session_id = "test_zombie_delete_001"

    # 创建一个僵尸会话（状态为 running，但 pid 是假的）
    zombie_state = {
        "session_id": test_session_id,
        "status": "running",
        "episode": 10,
        "total_episodes": 100,
        "current_reward": 0.85,
        "best_reward": 0.92,
        "pid": 999999,  # 假的 PID
        "start_time": "2026-02-15T12:00:00"
    }

    # 保存状态
    save_state(test_session_id, zombie_state)

    # 验证状态已保存
    loaded_state = load_state(test_session_id)
    assert loaded_state is not None, "状态应该已保存"
    assert loaded_state["status"] == "running", "状态应该是 running"
    assert loaded_state["pid"] == 999999, "PID 应该是 999999"

    print("[PASS] Zombie session state created")

    # 模拟删除逻辑
    session_status = loaded_state.get("status")
    pid = loaded_state.get("pid")

    # 检查是否是僵尸会话
    import platform
    import subprocess

    def is_process_alive(pid: int) -> bool:
        if pid is None or pid <= 0:
            return False
        try:
            system = platform.system()
            if system == "Windows":
                result = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                return str(pid) in result.stdout
            else:
                import psutil
                return psutil.pid_exists(pid)
        except Exception:
            return False

    if session_status in {"running", "pending"}:
        actual_pid = pid
        if actual_pid and is_process_alive(actual_pid):
            print("[FAIL] Process still running, cannot delete")
        else:
            print("[PASS] Detected zombie session: process is dead")
            # 标记为 stale
            session_status = "stale"

    # 检查是否可以删除
    terminal_statuses = {"completed", "cancelled", "failed", "stopped", "stale"}
    if session_status in terminal_statuses:
        print(f"[PASS] Status {session_status} is terminal, can delete")
        # 删除
        delete_state(test_session_id)

        # 验证已删除
        state_file = state_dir / f"{test_session_id}.json"
        assert not state_file.exists(), "State file should be deleted"
        print("[PASS] Zombie session deleted successfully")
    else:
        print(f"[FAIL] Status {session_status} is not terminal, cannot delete")
        assert False, "Delete logic failed"

def test_multiple_zombie_sessions():
    """Test batch delete multiple zombie sessions"""
    from portfolio.state_io import save_state, delete_state, get_state_dir

    state_dir = get_state_dir()
    test_sessions = []

    # 创建3个僵尸会话
    for i in range(3):
        session_id = f"test_zombie_bulk_{i:03d}"
        state = {
            "session_id": session_id,
            "status": "running",
            "pid": 888000 + i,  # Fake PID
            "episode": i * 10
        }
        save_state(session_id, state)
        test_sessions.append(session_id)

    print(f"[PASS] Created {len(test_sessions)} zombie sessions")

    # 批量删除
    deleted_count = 0
    for session_id in test_sessions:
        delete_state(session_id)
        deleted_count += 1

    print(f"[PASS] Deleted {deleted_count} zombie sessions")

    # 验证都已删除
    for session_id in test_sessions:
        state_file = state_dir / f"{session_id}.json"
        assert not state_file.exists(), f"{session_id} should be deleted"

    print("[PASS] All zombie sessions cleaned up")

if __name__ == "__main__":
    print("=" * 60)
    print("Test Portfolio Zombie Session Delete Functionality")
    print("=" * 60)

    try:
        test_zombie_session_detection()
        print()
        test_delete_zombie_session()
        print()
        test_multiple_zombie_sessions()
        print()
        print("=" * 60)
        print("[SUCCESS] All tests passed!")
        print("=" * 60)
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
