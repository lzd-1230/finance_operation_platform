"""
Portfolio Gateway 测试

测试 PortfolioTrainingGateway 的所有功能：
- register_session / unregister_session: 会话注册
- add_websocket / remove_websocket: WebSocket 管理
- _file_watcher: 状态文件变更检测
- _broadcast_progress: 进度广播
- _broadcast_completion: 完成消息广播

重点测试：
- WebSocket 连接管理
- 状态文件监听和广播
- 多客户端支持
- 会话清理
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import asyncio
import tempfile
import shutil
import time
from unittest.mock import Mock, AsyncMock, patch
from fastapi import WebSocket

from portfolio.gateway import (
    PortfolioTrainingGateway,
    PortfolioGatewaySession,
    PortfolioGatewayStatus,
    get_portfolio_gateway
)
from portfolio.state_io import save_state, get_state_dir
import portfolio.gateway as gateway_module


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

    # 同时 mock gateway 的 _state_dir
    def mock_get_state_dir():
        return temp_state_dir

    monkeypatch.setattr('portfolio.gateway.get_state_dir', mock_get_state_dir)
    return temp_state_dir


@pytest.fixture
async def clean_gateway(mock_state_dir):
    """创建干净的 Gateway 实例"""
    # 清理单例
    gateway_module._gateway = None

    gateway = PortfolioTrainingGateway()
    gateway._sessions.clear()
    gateway._websockets.clear()
    gateway._state_dir = mock_state_dir

    # 确保 lock 已初始化
    if gateway._lock is None:
        gateway._lock = asyncio.Lock()

    yield gateway

    # 停止 watcher
    if gateway._watcher_running:
        await gateway.stop_watcher()

    gateway._sessions.clear()
    gateway._websockets.clear()
    gateway_module._gateway = None


class TestSessionRegistration:
    """测试会话注册"""

    @pytest.mark.asyncio
    async def test_register_session(self, clean_gateway):
        """测试注册会话"""
        gateway = clean_gateway
        session_id = "test_session_1"
        config = {
            'stock_pool': [('600019', 'raw')],
            'num_episodes': 10
        }

        # 注册会话
        gateway.register_session(session_id, config=config)
        await asyncio.sleep(0.2)  # 等待异步任务完成

        # 验证会话已注册
        assert session_id in gateway._sessions
        assert gateway._sessions[session_id].config == config

    @pytest.mark.asyncio
    async def test_register_session_none_config(self, clean_gateway):
        """测试注册会话时 config=None"""
        gateway = clean_gateway
        session_id = "test_session_none"

        gateway.register_session(session_id, config=None)
        await asyncio.sleep(0.2)

        # 验证会话已注册，config 为空字典
        assert session_id in gateway._sessions
        assert gateway._sessions[session_id].config == {}

    @pytest.mark.asyncio
    async def test_unregister_session(self, clean_gateway):
        """测试注销会话"""
        gateway = clean_gateway
        session_id = "test_unregister"

        # 先注册
        gateway.register_session(session_id, config={})
        await asyncio.sleep(0.2)
        assert session_id in gateway._sessions

        # 注销
        gateway.unregister_session(session_id)
        await asyncio.sleep(0.2)

        # 验证已注销
        assert session_id not in gateway._sessions
        assert session_id not in gateway._websockets


class TestWebSocketManagement:
    """测试 WebSocket 管理"""

    @pytest.mark.asyncio
    async def test_add_websocket_new_session(self, clean_gateway, mock_state_dir):
        """测试添加 WebSocket（新会话）"""
        gateway = clean_gateway
        session_id = "test_ws_session"

        # 创建状态文件
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 0,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        # Mock WebSocket
        mock_ws = AsyncMock(spec=WebSocket)

        # 添加 WebSocket
        success = await gateway.add_websocket(session_id, mock_ws)

        # 验证成功
        assert success is True
        assert session_id in gateway._sessions
        assert mock_ws in gateway._websockets[session_id]

    @pytest.mark.asyncio
    async def test_add_websocket_existing_session(self, clean_gateway):
        """测试添加 WebSocket（已存在的会话）"""
        gateway = clean_gateway
        session_id = "test_existing_ws"

        # 先注册会话
        gateway._sessions[session_id] = PortfolioGatewaySession(
            session_id=session_id,
            config={'num_episodes': 10}
        )

        mock_ws = AsyncMock(spec=WebSocket)

        success = await gateway.add_websocket(session_id, mock_ws)

        assert success is True
        assert mock_ws in gateway._websockets[session_id]

    @pytest.mark.asyncio
    async def test_add_websocket_no_session_no_file(self, clean_gateway):
        """测试添加 WebSocket（会话和文件都不存在）"""
        gateway = clean_gateway
        session_id = "nonexistent_session"

        mock_ws = AsyncMock(spec=WebSocket)

        success = await gateway.add_websocket(session_id, mock_ws)

        # 应该失败
        assert success is False

    @pytest.mark.asyncio
    async def test_remove_websocket(self, clean_gateway):
        """测试移除 WebSocket"""
        gateway = clean_gateway
        session_id = "test_remove_ws"

        # 准备会话和 WebSocket
        gateway._sessions[session_id] = PortfolioGatewaySession(session_id=session_id)
        gateway._websockets[session_id] = set()

        mock_ws = AsyncMock(spec=WebSocket)
        gateway._websockets[session_id].add(mock_ws)

        # 移除
        await gateway.remove_websocket(session_id, mock_ws)

        # 验证
        assert mock_ws not in gateway._websockets[session_id]

    @pytest.mark.asyncio
    async def test_multiple_websockets_per_session(self, clean_gateway):
        """测试单个会话多个 WebSocket 连接"""
        gateway = clean_gateway
        session_id = "test_multi_ws"

        gateway._sessions[session_id] = PortfolioGatewaySession(session_id=session_id)
        gateway._websockets[session_id] = set()

        # 添加多个 WebSocket
        ws_list = [AsyncMock(spec=WebSocket) for _ in range(3)]
        for ws in ws_list:
            await gateway.add_websocket(session_id, ws)

        # 验证
        assert len(gateway._websockets[session_id]) == 3
        for ws in ws_list:
            assert ws in gateway._websockets[session_id]


class TestProgressBroadcasting:
    """测试进度广播"""

    @pytest.mark.asyncio
    async def test_broadcast_progress(self, clean_gateway):
        """测试广播进度更新"""
        gateway = clean_gateway
        session_id = "test_broadcast"

        # 创建会话
        session = PortfolioGatewaySession(
            session_id=session_id,
            status=PortfolioGatewayStatus.RUNNING,
            current_episode=5,
            total_episodes=10,
            total_reward=0.5
        )
        gateway._sessions[session_id] = session

        # 添加 WebSocket
        mock_ws1 = AsyncMock(spec=WebSocket)
        mock_ws2 = AsyncMock(spec=WebSocket)
        gateway._websockets[session_id] = {mock_ws1, mock_ws2}

        # 重置广播计数器以确保触发广播
        gateway._poll_counter[session_id] = gateway._broadcast_interval - 1

        # 广播
        await gateway._broadcast_progress(session_id)

        # 验证所有 WebSocket 都收到消息
        mock_ws1.send_json.assert_called_once()
        mock_ws2.send_json.assert_called_once()

        # 验证消息内容
        call_args = mock_ws1.send_json.call_args[0][0]
        assert call_args['type'] == 'progress'
        assert call_args['current_episode'] == 5
        assert call_args['total_episodes'] == 10

    @pytest.mark.asyncio
    async def test_broadcast_progress_dead_socket(self, clean_gateway):
        """测试广播到死亡的 WebSocket"""
        gateway = clean_gateway
        session_id = "test_dead_ws"

        session = PortfolioGatewaySession(session_id=session_id)
        gateway._sessions[session_id] = session

        # 创建一个会抛异常的 WebSocket
        mock_ws_dead = AsyncMock(spec=WebSocket)
        mock_ws_dead.send_json.side_effect = Exception("Connection closed")

        mock_ws_alive = AsyncMock(spec=WebSocket)

        gateway._websockets[session_id] = {mock_ws_dead, mock_ws_alive}
        gateway._poll_counter[session_id] = gateway._broadcast_interval - 1

        # 广播
        await gateway._broadcast_progress(session_id)

        # 验证死亡的 WebSocket 被移除
        assert mock_ws_dead not in gateway._websockets[session_id]
        assert mock_ws_alive in gateway._websockets[session_id]

    @pytest.mark.asyncio
    async def test_broadcast_completion(self, clean_gateway):
        """测试广播完成消息"""
        gateway = clean_gateway
        session_id = "test_completion"

        session = PortfolioGatewaySession(
            session_id=session_id,
            status=PortfolioGatewayStatus.COMPLETED,
            current_episode=10,
            total_episodes=10
        )
        gateway._sessions[session_id] = session

        mock_ws = AsyncMock(spec=WebSocket)
        gateway._websockets[session_id] = {mock_ws}

        # 广播完成
        await gateway._broadcast_completion(session_id)

        # 验证
        mock_ws.send_json.assert_called_once()
        call_args = mock_ws.send_json.call_args[0][0]
        assert call_args['type'] == 'completed'
        assert call_args['status'] == 'completed'

    @pytest.mark.asyncio
    async def test_broadcast_message_custom(self, clean_gateway):
        """测试广播自定义消息"""
        gateway = clean_gateway
        session_id = "test_custom_msg"

        mock_ws = AsyncMock(spec=WebSocket)
        gateway._websockets[session_id] = {mock_ws}

        custom_message = {
            'type': 'custom',
            'data': 'test data'
        }

        await gateway.broadcast_message(session_id, custom_message)

        mock_ws.send_json.assert_called_once_with(custom_message)


class TestFileWatcher:
    """测试文件监听器"""

    @pytest.mark.asyncio
    async def test_start_watcher(self, clean_gateway):
        """测试启动文件监听器"""
        gateway = clean_gateway

        assert gateway._watcher_running is False

        await gateway.start_watcher()

        assert gateway._watcher_running is True
        assert gateway._watcher_task is not None

        # 停止
        await gateway.stop_watcher()

    @pytest.mark.asyncio
    async def test_stop_watcher(self, clean_gateway):
        """测试停止文件监听器"""
        gateway = clean_gateway

        await gateway.start_watcher()
        assert gateway._watcher_running is True

        await gateway.stop_watcher()
        assert gateway._watcher_running is False

    @pytest.mark.asyncio
    async def test_watcher_scans_existing_sessions(self, clean_gateway, mock_state_dir):
        """测试 watcher 扫描已存在的会话"""
        gateway = clean_gateway

        # 创建状态文件
        session_id = "existing_session"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 3,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        # 启动 watcher（会自动扫描）
        await gateway.start_watcher()
        await asyncio.sleep(0.5)  # 等待扫描完成

        # 验证会话已加载
        assert session_id in gateway._sessions

        await gateway.stop_watcher()

    @pytest.mark.asyncio
    async def test_watcher_detects_state_changes(self, clean_gateway, mock_state_dir):
        """测试 watcher 检测状态变更"""
        gateway = clean_gateway
        session_id = "test_change_detection"

        # 创建初始状态
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 0,
            'total_episodes': 10,
            'config': {'num_episodes': 10}
        }
        save_state(session_id, state)

        # 注册会话和 WebSocket
        session = PortfolioGatewaySession(session_id=session_id)
        session.update_from_state(state)
        gateway._sessions[session_id] = session

        mock_ws = AsyncMock(spec=WebSocket)
        gateway._websockets[session_id] = {mock_ws}
        gateway._poll_counter[session_id] = gateway._broadcast_interval - 1

        # 启动 watcher
        await gateway.start_watcher()

        # 更新状态文件
        await asyncio.sleep(0.3)
        state['episode'] = 5
        state['current_reward'] = 0.5
        save_state(session_id, state)

        # 等待 watcher 检测到变更
        await asyncio.sleep(gateway._poll_interval + 0.5)

        # 验证会话已更新
        assert gateway._sessions[session_id].current_episode == 5

        await gateway.stop_watcher()


class TestGatewayUtilities:
    """测试 Gateway 工具方法"""

    def test_get_session(self, clean_gateway):
        """测试获取会话"""
        gateway = clean_gateway
        session_id = "test_get"

        session = PortfolioGatewaySession(session_id=session_id)
        gateway._sessions[session_id] = session

        retrieved = gateway.get_session(session_id)

        assert retrieved is session
        assert retrieved.session_id == session_id

    def test_get_session_nonexistent(self, clean_gateway):
        """测试获取不存在的会话"""
        gateway = clean_gateway

        result = gateway.get_session("nonexistent")

        assert result is None

    def test_get_connection_count(self, clean_gateway):
        """测试获取连接数"""
        gateway = clean_gateway
        session_id = "test_conn_count"

        # 无连接
        count = gateway.get_connection_count(session_id)
        assert count == 0

        # 添加连接
        gateway._websockets[session_id] = {Mock(), Mock(), Mock()}
        count = gateway.get_connection_count(session_id)
        assert count == 3

    def test_list_active_sessions(self, clean_gateway):
        """测试列出活跃会话"""
        gateway = clean_gateway

        # 添加多个会话
        session1 = PortfolioGatewaySession(
            session_id="session1",
            status=PortfolioGatewayStatus.RUNNING,
            current_episode=5,
            total_episodes=10
        )
        session2 = PortfolioGatewaySession(
            session_id="session2",
            status=PortfolioGatewayStatus.COMPLETED,
            current_episode=10,
            total_episodes=10
        )

        gateway._sessions["session1"] = session1
        gateway._sessions["session2"] = session2
        gateway._websockets["session1"] = {Mock(), Mock()}
        gateway._websockets["session2"] = {Mock()}

        active = gateway.list_active_sessions()

        assert len(active) == 2
        assert any(s['session_id'] == 'session1' and s['connections'] == 2 for s in active)
        assert any(s['session_id'] == 'session2' and s['connections'] == 1 for s in active)


class TestGatewaySession:
    """测试 PortfolioGatewaySession 数据类"""

    def test_session_update_from_state(self):
        """测试从状态更新会话"""
        session = PortfolioGatewaySession(session_id="test")

        state = {
            'status': 'running',
            'episode': 7,
            'total_episodes': 10,
            'current_reward': 0.8,
            'best_reward': 1.0,
            'curriculum_phase': 'B',
            'portfolio_value': 120000.0,
            'portfolio_return': 0.2,
            'cash_ratio': 0.05
        }

        updated = session.update_from_state(state)

        # 验证更新
        assert updated is True  # 第一次更新
        assert session.status == PortfolioGatewayStatus.RUNNING
        assert session.current_episode == 7
        assert session.total_reward == 0.8

    def test_session_to_progress_dict(self):
        """测试转换为进度字典"""
        session = PortfolioGatewaySession(
            session_id="test_progress",
            status=PortfolioGatewayStatus.RUNNING,
            current_episode=5,
            total_episodes=10,
            total_reward=0.5,
            best_reward=0.8
        )
        session.start_time = time.time()

        progress = session.to_progress_dict()

        # 验证字段
        assert progress['type'] == 'progress'
        assert progress['session_id'] == 'test_progress'
        assert progress['current_episode'] == 5
        assert progress['total_episodes'] == 10
        assert progress['progress_percent'] == 50.0

    def test_session_to_complete_dict(self):
        """测试转换为完成字典"""
        session = PortfolioGatewaySession(
            session_id="test_complete",
            status=PortfolioGatewayStatus.COMPLETED,
            current_episode=10,
            total_episodes=10
        )
        session.start_time = time.time()

        complete = session.to_complete_dict()

        # 验证
        assert complete['type'] == 'completed'
        assert complete['status'] == 'completed'
        assert complete['current_episode'] == 10


class TestGatewaySingleton:
    """测试 Gateway 单例模式"""

    def test_get_portfolio_gateway_singleton(self):
        """测试获取单例 Gateway"""
        # 清理
        gateway_module._gateway = None

        gateway1 = get_portfolio_gateway()
        gateway2 = get_portfolio_gateway()

        # 验证是同一个实例
        assert gateway1 is gateway2

        # 清理
        gateway_module._gateway = None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
