"""
Portfolio 会话管理测试

测试 PortfolioTrainingManager 的所有方法：
- create_session: 创建会话
- start_training: 启动训练
- stop_training: 停止训练
- resume_training: 恢复训练
- get_session_status: 获取状态
- list_sessions: 列出所有会话
- _recover_sessions: 会话恢复
- _scan_for_new_sessions: 扫描新会话

重点测试：
- 会话创建和配置序列化
- 进程启动和停止
- 服务器重启后的会话恢复
- 进程存活检测
- 状态文件更新
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import tempfile
import shutil
import json
import time
import signal
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from portfolio.trainer import (
    PortfolioTrainingManager,
    PortfolioTrainingSession,
    PortfolioTrainingStatus,
    is_process_running,
    terminate_process_by_pid
)
from core.config import SystemConfig, PortfolioConfig
from portfolio.state_io import (
    save_state,
    load_state,
    get_state_dir,
    get_state_file
)


@pytest.fixture
def temp_state_dir():
    """创建临时状态目录"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_state_dir(temp_state_dir, monkeypatch):
    """Mock STATE_DIR 到临时目录"""
    import portfolio.state_io as state_io_module
    monkeypatch.setattr(state_io_module, 'STATE_DIR', temp_state_dir)
    return temp_state_dir


@pytest.fixture
def clean_manager(mock_state_dir):
    """创建干净的 Manager 实例"""
    manager = PortfolioTrainingManager()
    manager.sessions.clear()
    yield manager
    manager.sessions.clear()


@pytest.fixture
def sample_config():
    """创建示例配置"""
    config = SystemConfig()
    config.portfolio.stock_pool = [
        ("600019", "raw"),
        ("600000", "raw")
    ]
    config.portfolio.min_stocks = 1
    config.portfolio.max_stocks = 2
    config.portfolio.initial_cash = 100000.0
    config.portfolio.use_curriculum = True
    config.portfolio.variable_context = False
    return config


class TestSessionCreation:
    """测试会话创建"""

    def test_create_session_basic(self, clean_manager, sample_config):
        """测试基本会话创建"""
        request_data = {
            'num_episodes': 100,
            'pretrained_model_path': None
        }

        session_id = clean_manager.create_session(sample_config, request_data)

        # 验证 session_id 格式
        assert session_id.startswith("portfolio_")
        assert len(session_id) > 10

        # 验证会话存在
        assert session_id in clean_manager.sessions

        # 验证会话配置
        session = clean_manager.sessions[session_id]
        assert session.config_dict['stock_pool'] == [
            {'code': '600019', 'dataset': 'raw'},
            {'code': '600000', 'dataset': 'raw'}
        ]
        assert session.config_dict['num_episodes'] == 100
        assert session.total_episodes == 100

    def test_create_session_config_serialization(self, clean_manager, sample_config):
        """测试配置序列化"""
        request_data = {
            'num_episodes': 50,
            'pretrained_model_path': '/path/to/model.pt'
        }

        session_id = clean_manager.create_session(sample_config, request_data)
        session = clean_manager.sessions[session_id]

        # 验证所有配置字段
        assert session.config_dict['min_stocks'] == 1
        assert session.config_dict['max_stocks'] == 2
        assert session.config_dict['initial_cash'] == 100000.0
        assert session.config_dict['use_curriculum'] is True
        assert session.config_dict['variable_context'] is False
        assert session.config_dict['pretrained_model_path'] == '/path/to/model.pt'


class TestTrainingLifecycle:
    """测试训练生命周期"""

    def test_start_training_subprocess(self, clean_manager, sample_config, mock_state_dir):
        """测试启动训练子进程"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        with patch('portfolio.trainer.subprocess.Popen') as mock_popen, \
             patch('builtins.open', create=True) as mock_open:

            # Mock 进程
            mock_process = Mock()
            mock_process.pid = 12345
            mock_popen.return_value = mock_process

            # Mock 文件打开
            mock_open.return_value = Mock()

            success = clean_manager.start_training(session_id)

            # 验证启动成功
            assert success is True

            # 验证会话状态
            session = clean_manager.sessions[session_id]
            assert session.status == PortfolioTrainingStatus.RUNNING
            assert session.pid == 12345
            assert session.start_time is not None

            # 验证 Popen 调用
            mock_popen.assert_called_once()
            call_args = mock_popen.call_args
            assert '--session-id' in call_args[0][0]
            assert session_id in call_args[0][0]
            if sys.platform == 'win32':
                assert 'creationflags' in call_args.kwargs
            else:
                assert call_args.kwargs.get('start_new_session') is True

    def test_start_training_already_running(self, clean_manager, sample_config):
        """测试重复启动运行中的训练"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 设置为运行中
        clean_manager.sessions[session_id].status = PortfolioTrainingStatus.RUNNING

        success = clean_manager.start_training(session_id)

        # 应该失败
        assert success is False

    def test_start_training_nonexistent_session(self, clean_manager):
        """测试启动不存在的会话"""
        success = clean_manager.start_training("nonexistent_session")
        assert success is False

    def test_stop_training_by_pid(self, clean_manager, sample_config, mock_state_dir):
        """测试通过 PID 停止训练"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 创建状态文件
        state = {
            'session_id': session_id,
            'status': 'running',
            'pid': 99999,  # 假的 PID
            'episode': 5,
            'total_episodes': 10
        }
        save_state(session_id, state)

        # 设置会话状态
        session = clean_manager.sessions[session_id]
        session.pid = 99999
        session.status = PortfolioTrainingStatus.RUNNING

        with patch('portfolio.trainer.terminate_process_by_pid') as mock_terminate, \
             patch('portfolio.trainer.is_process_running') as mock_running:

            mock_terminate.return_value = True
            mock_running.return_value = False

            success = clean_manager.stop_training(session_id)

            # 验证停止成功
            assert success is True
            mock_terminate.assert_called_once_with(99999)

            # 验证会话状态
            assert session.status == PortfolioTrainingStatus.CANCELLED

    def test_resume_training(self, clean_manager, sample_config, mock_state_dir):
        """测试恢复训练"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 设置为已停止
        clean_manager.sessions[session_id].status = PortfolioTrainingStatus.CANCELLED

        with patch('portfolio.trainer.subprocess.Popen') as mock_popen, \
             patch('builtins.open', create=True) as mock_open:

            mock_process = Mock()
            mock_process.pid = 54321
            mock_popen.return_value = mock_process
            mock_open.return_value = Mock()

            success = clean_manager.resume_training(session_id)

            # 验证恢复成功
            assert success is True

            # 验证 Popen 调用包含 --resume 标志
            call_args = mock_popen.call_args
            assert '--resume' in call_args[0][0]
            if sys.platform == 'win32':
                assert 'creationflags' in call_args.kwargs
            else:
                assert call_args.kwargs.get('start_new_session') is True


class TestSessionStatus:
    """测试会话状态查询"""

    def test_get_session_status(self, clean_manager, sample_config, mock_state_dir):
        """测试获取会话状态"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 创建状态文件
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'current_reward': 0.5,
            'best_reward': 0.8,
            'curriculum_phase': 'B',
            'portfolio_value': 150000.0,
            'portfolio_return': 0.5,
            'cash_ratio': 0.1,
            'pid': 12345
        }
        save_state(session_id, state)

        status = clean_manager.get_session_status(session_id)

        # 验证状态
        assert status is not None
        assert status['id'] == session_id
        assert status['current_episode'] == 5
        assert status['total_episodes'] == 10
        assert status['current_reward'] == 0.5
        assert status['status'] == 'running'

    def test_get_session_status_nonexistent(self, clean_manager):
        """测试获取不存在的会话状态"""
        status = clean_manager.get_session_status("nonexistent")
        assert status is None

    def test_list_sessions(self, clean_manager, sample_config, mock_state_dir):
        """测试列出所有会话"""
        # 创建多个会话
        session_ids = []
        for i in range(3):
            request_data = {'num_episodes': 10 * (i + 1)}
            session_id = clean_manager.create_session(sample_config, request_data)
            session_ids.append(session_id)

            # 创建状态文件
            state = {
                'session_id': session_id,
                'status': 'running',
                'episode': i,
                'total_episodes': 10 * (i + 1)
            }
            save_state(session_id, state)

        sessions = clean_manager.list_sessions()

        # 验证
        assert len(sessions) == 3
        for session in sessions:
            assert session['id'] in session_ids


class TestSessionRecovery:
    """测试会话恢复"""

    def test_recover_running_session(self, mock_state_dir):
        """测试恢复运行中的会话"""
        # 创建状态文件
        session_id = "test_recovery_session"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'pid': 99999,  # 假的 PID
            'config': {
                'stock_pool': [{'code': '600019', 'dataset': 'raw'}],
                'num_episodes': 10
            }
        }
        save_state(session_id, state)

        with patch('portfolio.trainer.is_process_running') as mock_running:
            # 模拟进程已死亡
            mock_running.return_value = False

            # 创建 Manager（会自动恢复）
            manager = PortfolioTrainingManager()

            # 验证会话已恢复
            assert session_id in manager.sessions

            # 验证状态标记为 failed（因为进程已死）
            session = manager.sessions[session_id]
            assert session.status == PortfolioTrainingStatus.FAILED

    def test_recover_completed_session(self, mock_state_dir):
        """测试恢复已完成的会话"""
        session_id = "test_completed_session"
        state = {
            'session_id': session_id,
            'status': 'completed',
            'episode': 10,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        manager = PortfolioTrainingManager()

        # 验证会话已恢复
        assert session_id in manager.sessions
        session = manager.sessions[session_id]
        assert session.status == PortfolioTrainingStatus.COMPLETED

    def test_scan_for_new_sessions(self, clean_manager, mock_state_dir):
        """测试扫描新会话"""
        # 创建状态文件（但不在 manager 中）
        session_id = "orphaned_session"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 3,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        # 扫描
        clean_manager._scan_for_new_sessions()

        # 验证会话已加载
        assert session_id in clean_manager.sessions


class TestZombieSessionDetection:
    """测试僵尸会话检测"""

    def test_zombie_session_marked_as_failed(self, mock_state_dir):
        """测试僵尸会话（running但进程已死亡）被标记为failed"""
        session_id = "zombie_session"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'pid': 99999,  # 假的 PID
            'config': {
                'stock_pool': [{'code': '600019', 'dataset': 'raw'}],
                'num_episodes': 10
            }
        }
        save_state(session_id, state)

        with patch('portfolio.trainer.is_process_running') as mock_running:
            # 模拟进程已死亡
            mock_running.return_value = False

            # 创建 Manager（会自动恢复）
            manager = PortfolioTrainingManager()

            # 验证会话已恢复
            assert session_id in manager.sessions

            # 验证状态标记为 failed（因为进程已死）
            session = manager.sessions[session_id]
            assert session.status == PortfolioTrainingStatus.FAILED
            assert session.error_message == "Process terminated unexpectedly"

    def test_running_session_still_running_when_process_alive(self, mock_state_dir):
        """测试运行中的会话（进程存活）保持running状态"""
        session_id = "alive_session"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'pid': 99999,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        with patch('portfolio.trainer.is_process_running') as mock_running:
            # 模拟进程存活
            mock_running.return_value = True

            # 创建 Manager
            manager = PortfolioTrainingManager()

            # 验证会话状态保持 running
            session = manager.sessions[session_id]
            assert session.status == PortfolioTrainingStatus.RUNNING


class TestStateFieldConsistency:
    """测试状态字段一致性"""

    def test_list_sessions_and_status_return_consistent_fields(self, clean_manager, sample_config, mock_state_dir):
        """测试 list_sessions 和 get_session_status 返回的字段一致"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 创建状态文件
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'current_reward': 0.5,
            'best_reward': 0.8,
            'curriculum_phase': 'B',
            'portfolio_value': 150000.0,
            'portfolio_return': 0.5,
            'cash_ratio': 0.1,
            'pid': 12345,
            'episode_history': [1, 2, 3, 4, 5]
        }
        save_state(session_id, state)

        # 获取 list_sessions 的结果
        sessions = clean_manager.list_sessions()
        list_result = sessions[0]

        # 获取 get_session_status 的结果
        status_result = clean_manager.get_session_status(session_id)

        # 验证关键字段一致
        assert list_result['id'] == status_result['id']
        assert list_result['status'] == status_result['status']
        assert list_result['current_episode'] == status_result['current_episode']
        assert list_result['total_episodes'] == status_result['total_episodes']
        assert list_result['current_reward'] == status_result['current_reward']
        assert list_result['best_reward'] == status_result['best_reward']

    def test_detail_has_all_status_fields(self, clean_manager, sample_config, mock_state_dir):
        """测试 detail 端点包含所有状态字段"""
        request_data = {'num_episodes': 10}
        session_id = clean_manager.create_session(sample_config, request_data)

        # 创建状态文件（模拟 detail 返回的完整内容）
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'current_reward': 0.5,
            'best_reward': 0.8,
            'curriculum_phase': 'B',
            'portfolio_value': 150000.0,
            'portfolio_return': 0.5,
            'cash_ratio': 0.1,
            'pid': 12345,
            'config': sample_config.portfolio.__dict__,
            'episode_history': [1, 2, 3, 4, 5],
            'metrics_history': [],
            'start_time': '2024-01-01T00:00:00'
        }
        save_state(session_id, state)

        # 从 manager 获取状态
        status_result = clean_manager.get_session_status(session_id)

        # 加载完整状态文件
        from portfolio.state_io import load_state
        detail_result = load_state(session_id)

        # 验证 detail 包含 status 中的所有关键字段
        assert detail_result['status'] == status_result['status']
        assert detail_result['episode'] == status_result['current_episode']
        assert detail_result['current_reward'] == status_result['current_reward']


class TestOrphanedSessionHandling:
    """测试孤儿会话处理"""

    def test_orphaned_session_scanned_on_list(self, mock_state_dir):
        """测试孤儿会话在 list_sessions 时被扫描"""
        # 先创建一个初始会话，确保 manager 已初始化
        init_session_id = "init_session"
        init_state = {
            'session_id': init_session_id,
            'status': 'completed',
            'episode': 10,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(init_session_id, init_state)

        # 创建 Manager
        manager = PortfolioTrainingManager()
        initial_session_count = len(manager.sessions)

        # 现在创建一个新的状态文件（模拟在 manager 初始化后添加的孤儿文件）
        orphan_session_id = "orphan_file_only"
        orphan_state = {
            'session_id': orphan_session_id,
            'status': 'completed',
            'episode': 10,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(orphan_session_id, orphan_state)

        # 调用 _scan_for_new_sessions 手动扫描
        manager._scan_for_new_sessions()

        # 验证会话数量增加
        assert len(manager.sessions) == initial_session_count + 1

        # 验证孤儿会话已被扫描并加入列表
        assert orphan_session_id in manager.sessions


class TestProcessManagement:
    """测试进程管理"""

    def test_is_process_running_windows_mock(self):
        """测试 Windows 进程检测（Mock）"""
        with patch('sys.platform', 'win32'), \
             patch('ctypes.windll.kernel32') as mock_kernel:

            # 模拟进程存在
            mock_kernel.OpenProcess.return_value = 12345

            result = is_process_running(99999)

            # 验证调用
            mock_kernel.OpenProcess.assert_called_once()
            mock_kernel.CloseHandle.assert_called_once_with(12345)

    def test_is_process_running_invalid_pid(self):
        """测试无效 PID"""
        result = is_process_running(None)
        assert result is False

    def test_terminate_process_invalid_pid(self):
        """测试终止无效 PID"""
        result = terminate_process_by_pid(None)
        assert result is False

    def test_terminate_process_already_dead(self):
        """测试终止已死亡的进程"""
        with patch('portfolio.trainer.is_process_running') as mock_running:
            mock_running.return_value = False

            result = terminate_process_by_pid(99999)

            # 进程不存在，视为成功
            assert result is True

    def test_terminate_process_uses_process_group_only_for_detached_child(self):
        """Detached children have pgid == pid, so killing the group is safe."""
        if sys.platform == 'win32':
            pytest.skip("POSIX process group behavior")

        with patch('portfolio.trainer.is_process_running') as mock_running, \
             patch('portfolio.trainer.os.getpgid') as mock_getpgid, \
             patch('portfolio.trainer.os.killpg') as mock_killpg, \
             patch('portfolio.trainer.os.kill') as mock_kill:
            mock_running.side_effect = [True, False]
            mock_getpgid.return_value = 12345

            result = terminate_process_by_pid(12345)

            assert result is True
            mock_killpg.assert_called_once()
            mock_kill.assert_not_called()

    def test_terminate_process_does_not_kill_parent_group_for_legacy_child(self):
        """Legacy children can share the API server pgid; kill only the PID."""
        if sys.platform == 'win32':
            pytest.skip("POSIX process group behavior")

        with patch('portfolio.trainer.is_process_running') as mock_running, \
             patch('portfolio.trainer.os.getpgid') as mock_getpgid, \
             patch('portfolio.trainer.os.killpg') as mock_killpg, \
             patch('portfolio.trainer.os.kill') as mock_kill:
            mock_running.side_effect = [True, False]
            mock_getpgid.return_value = 999

            result = terminate_process_by_pid(12345)

            assert result is True
            mock_kill.assert_called_once_with(12345, signal.SIGTERM)
            mock_killpg.assert_not_called()


class TestSessionDataClass:
    """测试 PortfolioTrainingSession 数据类"""

    def test_session_to_dict(self):
        """测试会话序列化"""
        session = PortfolioTrainingSession(
            id="test_session",
            status=PortfolioTrainingStatus.RUNNING,
            current_episode=5,
            total_episodes=10,
            current_reward=0.5,
            best_reward=0.8,
            curriculum_phase='B',
            portfolio_value=150000.0,
            portfolio_return=0.5,
            cash_ratio=0.1,
            pid=12345
        )
        session.start_time = datetime.now()

        data = session.to_dict()

        # 验证字段
        assert data['id'] == 'test_session'
        assert data['status'] == 'running'
        assert data['current_episode'] == 5
        assert data['total_episodes'] == 10
        assert data['pid'] == 12345

    def test_session_update_from_state_file(self, mock_state_dir):
        """测试从状态文件更新会话"""
        session_id = "test_update_session"
        session = PortfolioTrainingSession(
            id=session_id,
            current_episode=0
        )

        # 创建状态文件
        state = {
            'status': 'running',
            'episode': 7,
            'total_episodes': 10,
            'current_reward': 0.9,
            'best_reward': 1.2
        }
        save_state(session_id, state)

        # 更新
        session.update_from_state_file()

        # 验证更新
        assert session.status == PortfolioTrainingStatus.RUNNING
        assert session.current_episode == 7
        assert session.current_reward == 0.9


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
