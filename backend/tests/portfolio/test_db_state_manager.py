"""
Portfolio 数据库状态管理测试

测试 DatabasePortfolioStateManager 的数据库操作：
- save_state / load_state
- delete_state
- list_sessions
- update_status
- import_from_json

测试数据库优先、JSON 回退机制。
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import json
import tempfile
import shutil
import time
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# 测试导入
try:
    from portfolio.db_state_manager import (
        DatabasePortfolioStateManager,
        get_db_portfolio_state_manager
    )
    DB_STATE_MANAGER_AVAILABLE = True
except ImportError:
    DB_STATE_MANAGER_AVAILABLE = False


@pytest.fixture
def temp_state_dir():
    """创建临时状态目录"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_state():
    """示例状态数据"""
    return {
        "session_id": "portfolio_test123",
        "status": "running",
        "pid": 12345,
        "episode": 10,
        "total_episodes": 100,
        "current_reward": 5.5,
        "best_reward": 8.2,
        "curriculum_phase": "A",
        "portfolio_value": 1050000.0,
        "portfolio_return": 0.05,
        "cash_ratio": 0.3,
        "config": {
            "stock_pool": [("600019", "raw"), ("600000", "raw")],
            "min_stocks": 1,
            "max_stocks": 2,
            "initial_cash": 1000000.0
        },
        "episode_history": [
            {"episode": 1, "reward": 1.0},
            {"episode": 2, "reward": 2.0}
        ],
        "metrics_history": [
            {"episode": 1, "value": 1000000},
            {"episode": 2, "value": 1010000}
        ],
        "start_time": time.time(),
        "end_time": None
    }


@pytest.mark.skipif(not DB_STATE_MANAGER_AVAILABLE, reason="Database state manager not available")
class TestDatabaseOperations:
    """测试数据库操作（需要 Mock）"""

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_save_to_database(self, mock_get_pool, sample_state):
        """测试保存到数据库"""
        # Mock 数据库连接池
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_update.return_value = 1
        mock_get_pool.return_value = mock_pool

        # 创建管理器
        manager = DatabasePortfolioStateManager(fallback_to_json=False)

        # 保存状态
        result = manager.save_state("test_session", sample_state)

        assert result is True
        assert mock_pool.execute_update.called

        # 验证 SQL 调用
        call_args = mock_pool.execute_update.call_args
        assert "INSERT INTO portfolio_sessions" in call_args[0][0]

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_load_from_database(self, mock_get_pool, sample_state):
        """测试从数据库加载"""
        # Mock 数据库返回
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_query.return_value = [{
            "session_id": "test_session",
            "status": "running",
            "pid": 12345,
            "episode": 10,
            "total_episodes": 100,
            "current_reward": 5.5,
            "best_reward": 8.2,
            "curriculum_phase": "A",
            "portfolio_value": 1050000.0,
            "portfolio_return": 0.05,
            "cash_ratio": 0.3,
            "config_json": json.dumps(sample_state["config"]),
            "episode_history_json": json.dumps(sample_state["episode_history"]),
            "metrics_history_json": json.dumps(sample_state["metrics_history"]),
            "error_message": None,
            "model_path": None,
            "start_time": datetime.now(),
            "end_time": None,
            "updated_at": datetime.now()
        }]
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=False)
        loaded = manager.load_state("test_session")

        assert loaded is not None
        assert loaded["session_id"] == "test_session"
        assert loaded["status"] == "running"
        assert loaded["episode"] == 10

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_delete_from_database(self, mock_get_pool):
        """测试从数据库删除"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_update.return_value = 1
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=False)
        result = manager.delete_state("test_session")

        assert result is True
        mock_pool.execute_update.assert_called()

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_list_from_database(self, mock_get_pool, sample_state):
        """测试列出所有会话"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_query.return_value = [
            {
                "session_id": "session1",
                "status": "completed",
                "config_json": "{}",
                "episode_history_json": "[]",
                "metrics_history_json": "[]",
                "start_time": datetime.now(),
                "updated_at": datetime.now()
            },
            {
                "session_id": "session2",
                "status": "running",
                "config_json": "{}",
                "episode_history_json": "[]",
                "metrics_history_json": "[]",
                "start_time": datetime.now(),
                "updated_at": datetime.now()
            }
        ]
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=False)
        sessions = manager.list_sessions()

        assert len(sessions) == 2
        assert sessions[0]["session_id"] == "session1"
        assert sessions[1]["session_id"] == "session2"

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_update_status(self, mock_get_pool):
        """测试更新状态"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_update.return_value = 1
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=False)
        result = manager.update_status(
            "test_session",
            "completed",
            episode=100,
            current_reward=10.5
        )

        assert result is True
        mock_pool.execute_update.assert_called()


class TestJsonFallback:
    """测试 JSON 回退机制"""

    def test_fallback_to_json_when_database_unavailable(self, temp_state_dir, sample_state):
        """测试数据库不可用时回退到 JSON"""
        with patch('portfolio.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabasePortfolioStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_state_dir

            # 保存状态
            result = manager.save_state("test_session", sample_state)
            assert result is True

            # 加载状态
            loaded = manager.load_state("test_session")
            assert loaded is not None
            assert loaded["session_id"] == sample_state["session_id"]

    def test_json_list_sessions(self, temp_state_dir, sample_state):
        """测试从 JSON 列出会话"""
        with patch('portfolio.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabasePortfolioStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_state_dir

            # 保存多个会话
            manager.save_state("session1", {**sample_state, "session_id": "session1"})
            manager.save_state("session2", {**sample_state, "session_id": "session2"})

            sessions = manager.list_sessions()
            assert len(sessions) == 2

    def test_json_delete_session(self, temp_state_dir, sample_state):
        """测试从 JSON 删除会话"""
        with patch('portfolio.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabasePortfolioStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_state_dir

            manager.save_state("test_session", sample_state)
            assert manager.load_state("test_session") is not None

            result = manager.delete_state("test_session")
            assert result is True
            assert manager.load_state("test_session") is None


class TestStateConversion:
    """测试状态转换"""

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_row_to_state_conversion(self, mock_get_pool, sample_state):
        """测试数据库行到状态的转换"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=False)

        # 模拟数据库行
        row = {
            "session_id": "test_session",
            "status": "running",
            "pid": 12345,
            "episode": 10,
            "total_episodes": 100,
            "current_reward": 5.5,
            "best_reward": 8.2,
            "curriculum_phase": "A",
            "portfolio_value": 1050000.0,
            "portfolio_return": 0.05,
            "cash_ratio": 0.3,
            "config_json": json.dumps(sample_state["config"]),
            "episode_history_json": json.dumps(sample_state["episode_history"]),
            "metrics_history_json": json.dumps(sample_state["metrics_history"]),
            "error_message": None,
            "model_path": None,
            "start_time": datetime.now(),
            "end_time": None,
            "updated_at": datetime.now()
        }

        state = manager._row_to_state(row)

        assert state["session_id"] == "test_session"
        assert state["status"] == "running"
        assert state["episode"] == 10
        # JSON 序列化会将 tuple 转换为 list
        assert state["config"]["stock_pool"] == [["600019", "raw"], ["600000", "raw"]]
        assert len(state["episode_history"]) == 2


class TestImportFromJson:
    """测试从 JSON 导入"""

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_import_from_json(self, mock_get_pool, temp_state_dir, sample_state):
        """测试从 JSON 文件导入到数据库"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        # 第一次查询返回空（不存在），第二次也返回空
        mock_pool.execute_query.return_value = []
        mock_pool.execute_update.return_value = 1
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=True)
        manager._json_state_dir = temp_state_dir

        # 保存到 JSON（禁用数据库）
        with patch.object(manager, '_db_available', False):
            manager.save_state("test_session", sample_state)

        # 导入到数据库
        imported_count = manager.import_from_json("test_session")

        assert imported_count == 1
        assert mock_pool.execute_update.called

    @patch('portfolio.db_state_manager.get_db_pool')
    def test_import_skips_existing(self, mock_get_pool, temp_state_dir, sample_state):
        """测试导入时跳过已存在的会话"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {"healthy": True}
        mock_pool.execute_query.return_value = [{
            "session_id": "test_session",
            "status": "completed",
            "config_json": "{}",
            "episode_history_json": "[]",
            "metrics_history_json": "[]",
            "start_time": datetime.now(),
            "updated_at": datetime.now()
        }]
        mock_get_pool.return_value = mock_pool

        manager = DatabasePortfolioStateManager(fallback_to_json=True)
        manager._json_state_dir = temp_state_dir

        # 保存到 JSON
        manager.save_state("test_session", sample_state)

        # 导入应该跳过已存在的
        imported_count = manager.import_from_json("test_session")

        assert imported_count == 0


class TestSpecialValues:
    """测试特殊值处理"""

    def test_clean_inf_nan_values(self, temp_state_dir):
        """测试清理 inf/nan 值"""
        with patch('portfolio.db_state_manager.DATABASE_AVAILABLE', False):
            manager = DatabasePortfolioStateManager(fallback_to_json=True)
            manager._json_state_dir = temp_state_dir

            # 包含特殊值的状态
            state = {
                "session_id": "test",
                "best_reward": float("inf"),
                "current_reward": float("-inf"),
                "portfolio_return": float("nan")
            }

            result = manager.save_state("test", state)
            assert result is True

            # 加载后应该被清理为 None
            loaded = manager.load_state("test")
            assert loaded["best_reward"] is None
            assert loaded["current_reward"] is None
            assert loaded["portfolio_return"] is None


class TestSingleton:
    """测试单例模式"""

    def test_singleton_returns_same_instance(self):
        """测试单例返回相同实例"""
        with patch('portfolio.db_state_manager._db_state_manager', None):
            manager1 = get_db_portfolio_state_manager()
            manager2 = get_db_portfolio_state_manager()
            assert manager1 is manager2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
