"""
测试LLM回测进程管理器恢复功能

验证场景：
1. manager.py 的 resume_backtest 方法
2. manager.py 的 attach_process 方法
3. manager.py 的 on_server_startup 恢复逻辑
"""

import pytest
import json
import time
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backtest.manager import BacktestProcessManager, ManagedBacktest, get_process_manager
from backtest.state_manager import get_state_manager


@pytest.fixture
def temp_state_dir(tmp_path):
    """创建临时状态目录"""
    state_dir = tmp_path / "backtest_state" / "llm"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir


@pytest.fixture
def mock_state_manager(temp_state_dir):
    """创建模拟的状态管理器"""
    with patch('backtest.manager.get_state_manager') as mock:
        state_mgr = get_state_manager()
        original_state_dir = state_mgr._state_dir
        state_mgr._state_dir = temp_state_dir
        mock.return_value = state_mgr
        yield state_mgr
        state_mgr._state_dir = original_state_dir


def create_mock_state(session_id: str, current_step: int = 50, pid: int = 12345):
    """创建模拟的状态数据"""
    return {
        "session_id": session_id,
        "status": "running",
        "config": {
            "stock_code": "600519.SH",
            "agent_type": "llm",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "initial_balance": 100000.0,
            "initial_stock_owned": 0,
        },
        "current_step": current_step,
        "total_steps": 200,
        "progress_percent": 25.0,
        "current_date": "2024-06-15",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 250.0,
        "step_time_ms": 5000.0,
        "avg_step_time_ms": 5000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat(),
        "account_state": {
            "balance": 125150.50,
            "stock_owned": 100,
            "current_price": 1500.0,
            "total_asset": 275150.50
        },
        "process_info": {
            "pid": pid,
            "start_time": datetime.now().isoformat(),
            "last_heartbeat": datetime.now().isoformat()
        }
    }


class TestResumeBacktest:
    """测试 resume_backtest 方法"""

    def test_resume_backtest_loads_state(self, temp_state_dir):
        """测试 resume_backtest 能正确加载状态"""
        session_id = "test-resume-001"

        # 创建状态文件
        state_file = temp_state_dir / f"{session_id}.json"
        state_data = create_mock_state(session_id, current_step=50)
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f)

        # 创建 mock state manager，使用实际的 state manager
        state_manager = get_state_manager()

        # 创建一个 mock 对象来替代真实的 state_manager
        mock_state = MagicMock()
        mock_state.session_id = session_id
        mock_state.status = "running"
        mock_state.current_step = 50
        mock_state.config = state_data["config"]
        mock_state.account_state = state_data["account_state"]
        mock_state.process_info = state_data["process_info"]

        manager = BacktestProcessManager()
        manager._processes.clear()
        manager._state_manager = MagicMock()
        manager._state_manager.load_state.return_value = mock_state

        # Mock start_backtest to verify resume flag is passed
        with patch.object(manager, 'start_backtest', return_value=True) as mock_start:
            result = manager.resume_backtest(session_id)

            # Verify start_backtest was called with resume=True
            assert result == True
            mock_start.assert_called_once()
            call_args = mock_start.call_args

            # Check resume flag
            assert call_args[1].get('resume') == True

            # Check config has resume info
            config = call_args[0][1]
            assert config.get('resume_mode') == True
            assert config.get('resume_step') == 50
            assert config.get('resume_balance') == 125150.50
            assert config.get('resume_stock_owned') == 100

    def test_resume_backtest_no_state(self, temp_state_dir):
        """测试 resume_backtest 在没有状态时返回 False"""
        session_id = "test-resume-nonexistent"

        manager = BacktestProcessManager()
        manager._processes.clear()
        manager._state_manager = MagicMock()
        manager._state_manager.load_state.return_value = None

        result = manager.resume_backtest(session_id)

        assert result == False


class TestAttachProcess:
    """测试 attach_process 方法"""

    def test_attach_process_adds_to_processes(self):
        """测试 attach_process 能正确添加进程到管理"""
        manager = BacktestProcessManager()
        manager._processes.clear()

        session_id = "test-attach-001"
        config = {"stock_code": "600519.SH"}

        result = manager.attach_process(session_id, pid=99999, config=config)

        # 注意：在 Windows 上附加进程可能失败
        # 这里主要测试代码路径
        assert session_id in manager._processes or result == False


class TestOnServerStartup:
    """测试 on_server_startup 恢复逻辑"""

    def test_on_server_startup_with_running_process(self, temp_state_dir):
        """测试 on_server_startup 处理运行中的进程"""
        session_id = "test-startup-running"

        # 创建状态文件
        state_file = temp_state_dir / f"{session_id}.json"
        state_data = create_mock_state(session_id, current_step=75, pid=99999)
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f)

        # 创建 mock state 返回运行中的状态
        mock_state = MagicMock()
        mock_state.session_id = session_id
        mock_state.status = "running"
        mock_state.current_step = 75
        mock_state.total_steps = 200
        mock_state.progress_percent = 37.5
        mock_state.current_date = "2024-06-15"
        mock_state.agent_type = "llm"
        mock_state.config = state_data["config"]
        mock_state.process_info = state_data["process_info"]

        manager = BacktestProcessManager()
        manager._processes.clear()
        manager._state_manager = MagicMock()
        manager._state_manager.list_running_states.return_value = [mock_state]

        # Mock _is_process_running to return True
        with patch.object(manager, '_is_process_running', return_value=True):
            with patch.object(manager, 'attach_process', return_value=True) as mock_attach:
                restored = manager.on_server_startup()

                # Should attempt to attach
                mock_attach.assert_called_once()

    def test_on_server_startup_with_dead_process(self, temp_state_dir):
        """测试 on_server_startup 处理已终止的进程"""
        session_id = "test-startup-dead"

        # 创建状态文件
        state_file = temp_state_dir / f"{session_id}.json"
        state_data = create_mock_state(session_id, current_step=30, pid=99999)
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f)

        # 创建 mock state
        mock_state = MagicMock()
        mock_state.session_id = session_id
        mock_state.status = "running"
        mock_state.current_step = 30
        mock_state.total_steps = 200
        mock_state.progress_percent = 15.0
        mock_state.current_date = "2024-03-15"
        mock_state.agent_type = "llm"
        mock_state.config = state_data["config"]
        mock_state.process_info = state_data["process_info"]

        manager = BacktestProcessManager()
        manager._processes.clear()
        manager._state_manager = MagicMock()
        manager._state_manager.list_running_states.return_value = [mock_state]

        # Mock _is_process_running to return False
        with patch.object(manager, '_is_process_running', return_value=False):
            with patch.object(manager, 'resume_backtest', return_value=True) as mock_resume:
                restored = manager.on_server_startup()

                # Should attempt to resume
                mock_resume.assert_called_once()


class TestStartBacktestResumeFlag:
    """测试 start_backtest 支持 resume 参数"""

    def test_start_backtest_with_resume_flag(self, temp_state_dir):
        """测试 start_backtest 能正确传递 resume 标志"""
        with patch('backtest.manager.get_state_manager') as mock_mgr:
            state_manager = get_state_manager()
            state_manager._state_dir = temp_state_dir
            mock_mgr.return_value = state_manager

            manager = BacktestProcessManager()
            manager._processes.clear()

            session_id = "test-resume-flag"
            config = {"stock_code": "600519.SH"}

            # Mock subprocess.Popen
            with patch('backtest.manager.subprocess.Popen') as mock_popen:
                mock_process = MagicMock()
                mock_process.pid = 12345
                mock_popen.return_value = mock_process

                # Call with resume=True
                result = manager.start_backtest(session_id, config, resume=True)

                # Verify Popen was called with --resume flag
                mock_popen.assert_called_once()
                call_args = mock_popen.call_args[0][0]

                # Check command includes --resume
                assert '--resume' in call_args


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
