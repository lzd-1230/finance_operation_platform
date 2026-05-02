"""
Portfolio 子进程训练测试

测试子进程训练管理和进程控制。

覆盖范围：
- 子进程启动
- 进程状态检测
- 进程终止
- 信号处理
"""

import sys
import os
import time
import signal
import subprocess
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest

from portfolio.trainer import (
    is_process_running,
    terminate_process_by_pid,
    PortfolioTrainingManager,
    PortfolioTrainingSession,
    PortfolioTrainingStatus,
    get_portfolio_training_manager
)


class TestProcessRunning:
    """测试进程运行状态检测"""

    def test_is_process_running_valid_pid(self):
        """测试检测有效 PID"""
        # 当前进程应该正在运行
        current_pid = os.getpid()
        assert is_process_running(current_pid) is True

    def test_is_process_running_invalid_pid(self):
        """测试检测无效 PID"""
        # 一个非常大的 PID 应该不存在
        assert is_process_running(99999999) is False

    def test_is_process_running_none(self):
        """测试检测 None PID"""
        assert is_process_running(None) is False


class TestTerminateProcess:
    """测试进程终止"""

    def test_terminate_nonexistent_process(self):
        """测试终止不存在的进程"""
        # 应该返回 True，因为进程不存在
        result = terminate_process_by_pid(99999999)
        assert result is True


class TestPortfolioTrainingSession:
    """测试训练会话"""

    def test_session_creation(self):
        """测试会话创建"""
        session = PortfolioTrainingSession(
            id="test_session",
            total_episodes=100
        )

        assert session.id == "test_session"
        assert session.status == PortfolioTrainingStatus.PENDING
        assert session.current_episode == 0
        assert session.total_episodes == 100

    def test_session_to_dict(self):
        """测试会话转换为字典"""
        session = PortfolioTrainingSession(
            id="test_session",
            status=PortfolioTrainingStatus.RUNNING,
            current_episode=50,
            total_episodes=100,
            current_reward=0.75,
            best_reward=1.0,
            curriculum_phase="B"
        )

        result = session.to_dict()

        assert result["id"] == "test_session"
        assert result["status"] == "running"
        assert result["current_episode"] == 50
        assert result["current_reward"] == 0.75
        assert result["best_reward"] == 1.0
        assert result["curriculum_phase"] == "B"

    def test_session_update_from_state_file(self):
        """测试从状态文件更新"""
        session = PortfolioTrainingSession(
            id="test_session",
            total_episodes=100
        )

        # 注意：update_from_state_file 尝试从真实的状态文件读取
        # 这里我们测试在无状态文件时的行为（应该保持原状）
        original_status = session.status
        session.update_from_state_file()

        # 如果状态文件不存在，状态应该保持不变
        assert session.status == original_status


class TestPortfolioTrainingManager:
    """测试训练管理器"""

    @pytest.fixture
    def clean_manager(self):
        """清理训练管理器"""
        import portfolio.trainer as trainer_module
        trainer_module._portfolio_training_manager = None
        manager = get_portfolio_training_manager()
        original_sessions = manager.sessions.copy()
        manager.sessions.clear()
        yield manager
        manager.sessions.clear()
        manager.sessions.update(original_sessions)
        trainer_module._portfolio_training_manager = None

    @pytest.fixture
    def temp_state_dir(self):
        """创建临时状态目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_singleton_pattern(self):
        """测试单例模式"""
        manager1 = get_portfolio_training_manager()
        manager2 = get_portfolio_training_manager()
        assert manager1 is manager2

    def test_create_session(self, clean_manager, temp_state_dir):
        """测试创建会话"""
        with patch('portfolio.trainer.get_state_dir', return_value=temp_state_dir):
            config = Mock()
            config.portfolio.stock_pool = [("600019", "raw")]
            config.portfolio.min_stocks = 1
            config.portfolio.max_stocks = 2
            config.portfolio.initial_cash = 100000.0
            config.portfolio.use_curriculum = True
            config.portfolio.variable_context = False
            config.model.hidden_dim = 64
            config.model.dropout = 0.1

            request_data = {"num_episodes": 100}

            session_id = clean_manager.create_session(config, request_data)

            assert session_id is not None
            assert session_id.startswith("portfolio_")
            assert session_id in clean_manager.sessions

    def test_get_session_status(self, clean_manager, temp_state_dir):
        """测试获取会话状态"""
        with patch('portfolio.trainer.get_state_dir', return_value=temp_state_dir):
            config = Mock()
            config.portfolio.stock_pool = [("600019", "raw")]
            config.portfolio.min_stocks = 1
            config.portfolio.max_stocks = 2
            config.portfolio.initial_cash = 100000.0
            config.portfolio.use_curriculum = True
            config.portfolio.variable_context = False
            config.model.hidden_dim = 64
            config.model.dropout = 0.1

            request_data = {"num_episodes": 100}
            session_id = clean_manager.create_session(config, request_data)

            status = clean_manager.get_session_status(session_id)

            assert status is not None
            assert status["id"] == session_id
            assert status["total_episodes"] == 100

    def test_get_nonexistent_session_status(self, clean_manager):
        """测试获取不存在的会话状态"""
        status = clean_manager.get_session_status("nonexistent_session")
        assert status is None

    def test_list_sessions_empty(self, clean_manager):
        """测试列出空会话"""
        sessions = clean_manager.list_sessions()
        assert isinstance(sessions, list)

    def test_list_sessions_with_data(self, clean_manager, temp_state_dir):
        """测试列出有数据的会话"""
        with patch('portfolio.trainer.get_state_dir', return_value=temp_state_dir):
            config = Mock()
            config.portfolio.stock_pool = [("600019", "raw")]
            config.portfolio.min_stocks = 1
            config.portfolio.max_stocks = 2
            config.portfolio.initial_cash = 100000.0
            config.portfolio.use_curriculum = True
            config.portfolio.variable_context = False
            config.model.hidden_dim = 64
            config.model.dropout = 0.1

            request_data = {"num_episodes": 100}

            # 创建多个会话
            clean_manager.create_session(config, request_data)
            clean_manager.create_session(config, request_data)

            sessions = clean_manager.list_sessions()
            assert len(sessions) == 2

    def test_stop_training_not_found(self, clean_manager):
        """测试停止不存在的会话"""
        result = clean_manager.stop_training("nonexistent_session")
        assert result is False


class TestSubprocessTraining:
    """测试子进程训练场景"""

    @pytest.fixture
    def temp_state_dir(self):
        """创建临时状态目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def clean_manager(self):
        """清理训练管理器"""
        import portfolio.trainer as trainer_module
        trainer_module._portfolio_training_manager = None
        manager = get_portfolio_training_manager()
        original_sessions = manager.sessions.copy()
        manager.sessions.clear()
        yield manager
        manager.sessions.clear()
        manager.sessions.update(original_sessions)
        trainer_module._portfolio_training_manager = None

    def test_manager_handles_missing_state_dir(self, clean_manager):
        """测试管理器处理缺失的状态目录"""
        # 即使状态目录不存在也应该工作
        sessions = clean_manager.list_sessions()
        assert isinstance(sessions, list)


class TestSignalHandling:
    """测试信号处理"""

    def test_graceful_shutdown_with_nonexistent(self):
        """测试优雅关闭不存在的进程"""
        # 测试 terminate_process_by_pid 处理不存在的进程
        result = terminate_process_by_pid(99999999, grace_seconds=0.1)
        assert result is True  # 进程不存在，返回 True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
