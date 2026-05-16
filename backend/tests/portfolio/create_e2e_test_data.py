"""
Create test sessions with various statuses for E2E testing
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Add backend to path
backend_dir = project_root / "backend"
sys.path.insert(0, str(backend_dir))

from portfolio.state_io import save_state

# Create test sessions with different statuses
test_sessions = [
    ("e2e_test_failed_001", "failed", "测试失败会话1"),
    ("e2e_test_failed_002", "failed", "测试失败会话2"),
    ("e2e_test_cancelled_001", "cancelled", "测试取消会话1"),
    ("e2e_test_stopped_001", "stopped", "测试停止会话1"),
    ("e2e_test_stale_001", "stale", "测试僵尸会话1"),
    ("e2e_test_completed_001", "completed", "测试已完成会话1（应保留）"),
    ("e2e_test_completed_002", "completed", "测试已完成会话2（应保留）"),
]

print("Creating test sessions...")
for session_id, status, label in test_sessions:
    state = {
        "session_id": session_id,
        "status": status,
        "episode": 10,
        "total_episodes": 100,
        "current_reward": 0.5,
        "best_reward": 0.8,
        "config": {
            "stock_pool": [["000001.SZ", "raw"]],
            "initial_cash": 1000000.0,
        },
        "label": label,
    }
    save_state(session_id, state)
    print(f"  Created: {session_id} ({status}) - {label}")

print("\nTest sessions created successfully!")
print("\nSummary:")
print(f"  Abnormal sessions (should be deleted): 5")
print(f"  Completed sessions (should be preserved): 2")
print(f"  Total: {len(test_sessions)}")
