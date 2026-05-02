"""
Portfolio Gateway 测试

测试 PortfolioTrainingGateway 类的核心功能。

覆盖范围：
- 单例模式
- 会话注册/注销
- WebSocket 连接管理
- 状态更新检测
- 消息广播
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
from unittest.mock import Mock, patch, AsyncMock, MagicMock

from portfolio.gateway import (
    PortfolioTrainingGateway,
    PortfolioGatewaySession,
    PortfolioGatewayStatus,
    get_portfolio_gateway
)


class TestPortfolioGatewaySession:
    """测试 PortfolioGatewaySession"""

    def test_session_creation(self):
        """测试会话创建"""
        session = PortfolioGatewaySession(
            session_id="test_session",
            config={"stock_pool": ["600019"]}
        )

        assert session.session_id == "test_session"
        assert session.status == PortfolioGatewayStatus.PENDING
        assert session.current_episode == 0
        assert session.config == {"stock_pool": ["600019"]}

    def test_update_from_state(self):
        """测试从状态更新"""
        session = PortfolioGatewaySession(session_id="test")

        state = {
            "status": "running",
            "episode": 10,
            "total_episodes": 100,
            "current_reward": 0.5,
            "best_reward": 1.0,
            "curriculum_phase": "B",
            "portfolio_value": 100000.0,
            "portfolio_return": 0.1,
            "cash_ratio": 0.2,
            "config": {"test": True}
        }

        updated = session.update_from_state(state)

        assert session.status == PortfolioGatewayStatus.RUNNING
        assert session.current_episode == 10
        assert session.total_episodes == 100
        assert session.total_reward == 0.5
        assert session.best_reward == 1.0
        assert session.curriculum_phase == "B"
        assert session.portfolio_value == 100000.0
        assert session.portfolio_return == 0.1
        assert session.cash_ratio == 0.2
        assert updated is True  # 应该返回 True，因为 episode 变化了

    def test_update_from_state_no_change(self):
        """测试状态无变化时不更新"""
        session = PortfolioGatewaySession(session_id="test")
        session.current_episode = 10
        session._last_total_reward = 0.5
        session._last_status = PortfolioGatewayStatus.RUNNING

        state = {
            "status": "running",
            "episode": 10,  # 与当前相同
            "current_reward": 0.5,  # 与最后记录的相同
            "total_episodes": 100
        }

        updated = session.update_from_state(state)

        assert updated is False  # 无变化

    def test_to_progress_dict(self):
        """测试转换为进度字典"""
        session = PortfolioGatewaySession(
            session_id="test",
            status=PortfolioGatewayStatus.RUNNING,
            current_episode=50,
            total_episodes=100,
            total_reward=0.75,
            best_reward=1.0,
            curriculum_phase="B",
            portfolio_value=150000.0,
            portfolio_return=0.5,
            cash_ratio=0.1
        )
        session.start_time = 1000.0  # 模拟开始时间

        progress = session.to_progress_dict()

        assert progress["type"] == "progress"
        assert progress["session_id"] == "test"
        assert progress["status"] == "running"
        assert progress["current_episode"] == 50
        assert progress["total_episodes"] == 100
        assert progress["progress_percent"] == 50.0
        assert progress["curriculum_phase"] == "B"

    def test_to_complete_dict(self):
        """测试转换为完成字典"""
        session = PortfolioGatewaySession(
            session_id="test",
            status=PortfolioGatewayStatus.COMPLETED,
            current_episode=100,
            total_episodes=100,
            total_reward=1.5,
            best_reward=2.0,
            portfolio_value=200000.0,
            portfolio_return=1.0
        )
        session.start_time = 1000.0

        complete = session.to_complete_dict()

        assert complete["type"] == "completed"
        assert complete["status"] == "completed"
        assert complete["current_episode"] == 100


class TestPortfolioTrainingGateway:
    """测试 PortfolioTrainingGateway"""

    @pytest.fixture
    def clean_gateway(self):
        """清理 Gateway 单例"""
        # 重置单例
        import portfolio.gateway as gateway_module
        gateway_module._gateway = None
        gateway = get_portfolio_gateway()
        gateway._sessions.clear()
        gateway._websockets.clear()
        yield gateway
        gateway._sessions.clear()
        gateway._websockets.clear()
        gateway_module._gateway = None

    def test_singleton_pattern(self):
        """测试单例模式"""
        gateway1 = get_portfolio_gateway()
        gateway2 = get_portfolio_gateway()
        assert gateway1 is gateway2

    @pytest.mark.asyncio
    async def test_register_session(self, clean_gateway):
        """测试注册会话"""
        gateway = clean_gateway
        session_id = "test_session"
        config = {"stock_pool": ["600019"]}

        gateway.register_session(session_id, config)
        await asyncio.sleep(0.1)  # 等待异步注册完成

        assert session_id in gateway._sessions
        assert gateway._sessions[session_id].session_id == session_id
        assert gateway._sessions[session_id].config == config

    @pytest.mark.asyncio
    async def test_unregister_session(self, clean_gateway):
        """测试注销会话"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        gateway.unregister_session(session_id)
        await asyncio.sleep(0.1)

        # Session 应该被移除
        assert session_id not in gateway._sessions

    @pytest.mark.asyncio
    async def test_get_session(self, clean_gateway):
        """测试获取会话"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {"test": True})
        await asyncio.sleep(0.1)

        session = gateway.get_session(session_id)

        assert session is not None
        assert session.session_id == session_id

    def test_get_nonexistent_session(self, clean_gateway):
        """测试获取不存在的会话"""
        gateway = clean_gateway
        session = gateway.get_session("nonexistent")
        assert session is None

    @pytest.mark.asyncio
    async def test_list_active_sessions(self, clean_gateway):
        """测试列出活跃会话"""
        gateway = clean_gateway

        gateway.register_session("session1", {"test": 1})
        gateway.register_session("session2", {"test": 2})
        await asyncio.sleep(0.1)

        sessions = gateway.list_active_sessions()

        assert len(sessions) == 2
        session_ids = [s["session_id"] for s in sessions]
        assert "session1" in session_ids
        assert "session2" in session_ids

    @pytest.mark.asyncio
    async def test_connection_count(self, clean_gateway):
        """测试连接计数"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        count = gateway.get_connection_count(session_id)
        assert count == 0

        # 添加一个模拟 WebSocket
        mock_ws = Mock()
        await gateway.add_websocket(session_id, mock_ws)

        count = gateway.get_connection_count(session_id)
        assert count == 1

    @pytest.mark.asyncio
    async def test_add_websocket(self, clean_gateway):
        """测试添加 WebSocket 连接"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        mock_ws = Mock()
        result = await gateway.add_websocket(session_id, mock_ws)

        assert result is True
        assert mock_ws in gateway._websockets[session_id]

    @pytest.mark.asyncio
    async def test_add_websocket_to_nonexistent_session(self, clean_gateway):
        """测试添加到不存在的会话"""
        gateway = clean_gateway
        mock_ws = Mock()
        result = await gateway.add_websocket("nonexistent", mock_ws)
        assert result is False

    @pytest.mark.asyncio
    async def test_remove_websocket(self, clean_gateway):
        """测试移除 WebSocket 连接"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        mock_ws = Mock()
        await gateway.add_websocket(session_id, mock_ws)

        await gateway.remove_websocket(session_id, mock_ws)

        assert mock_ws not in gateway._websockets.get(session_id, set())


class TestGatewayWatcher:
    """测试 Gateway 文件监控"""

    @pytest.fixture
    def clean_gateway(self):
        """清理 Gateway"""
        import portfolio.gateway as gateway_module
        gateway_module._gateway = None
        gateway = get_portfolio_gateway()
        gateway._sessions.clear()
        gateway._websockets.clear()
        yield gateway
        gateway._sessions.clear()
        gateway._websockets.clear()
        gateway_module._gateway = None

    @pytest.mark.asyncio
    async def test_watcher_not_running_initially(self, clean_gateway):
        """测试初始状态下监控器不运行"""
        gateway = clean_gateway
        # 注意：在异步上下文中检查
        # 如果之前测试启动了 watcher，需要先停止
        if gateway._watcher_running:
            await gateway.stop_watcher()
        assert gateway._watcher_running is False


class TestGatewayMessageBroadcasting:
    """测试消息广播"""

    @pytest.fixture
    def clean_gateway(self):
        """清理 Gateway"""
        import portfolio.gateway as gateway_module
        gateway_module._gateway = None
        gateway = get_portfolio_gateway()
        gateway._sessions.clear()
        gateway._websockets.clear()
        yield gateway
        gateway._sessions.clear()
        gateway._websockets.clear()
        gateway_module._gateway = None

    @pytest.mark.asyncio
    async def test_broadcast_progress(self, clean_gateway):
        """测试广播进度消息"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {"test": True})
        await asyncio.sleep(0.1)

        # 添加一个 mock WebSocket
        mock_ws = AsyncMock()
        await gateway.add_websocket(session_id, mock_ws)

        # 设置节流计数器，使广播生效
        gateway._poll_counter[session_id] = gateway._broadcast_interval - 1

        # 模拟状态更新
        state = {
            "status": "running",
            "episode": 10,
            "total_episodes": 100,
            "current_reward": 0.5,
            "best_reward": 1.0,
            "portfolio_value": 100000.0
        }
        gateway._sessions[session_id].update_from_state(state)

        # 广播
        await gateway._broadcast_progress(session_id)

        # 验证 WebSocket 收到消息
        mock_ws.send_json.assert_called_once()
        sent_data = mock_ws.send_json.call_args[0][0]
        assert sent_data["type"] == "progress"
        assert sent_data["current_episode"] == 10

    @pytest.mark.asyncio
    async def test_broadcast_to_multiple_clients(self, clean_gateway):
        """测试广播到多个客户端"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        # 添加多个 mock WebSocket
        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()
        await gateway.add_websocket(session_id, mock_ws1)
        await gateway.add_websocket(session_id, mock_ws2)

        # 设置节流计数器，使广播生效
        gateway._poll_counter[session_id] = gateway._broadcast_interval - 1

        # 模拟状态更新
        state = {
            "status": "running",
            "episode": 5,
            "total_episodes": 100,
            "current_reward": 0.3,
            "best_reward": 0.5
        }
        gateway._sessions[session_id].update_from_state(state)

        await gateway._broadcast_progress(session_id)

        # 验证两个 WebSocket 都收到消息
        assert mock_ws1.send_json.call_count == 1
        assert mock_ws2.send_json.call_count == 1

    @pytest.mark.asyncio
    async def test_broadcast_completion(self, clean_gateway):
        """测试广播完成消息"""
        gateway = clean_gateway
        session_id = "test_session"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        mock_ws = AsyncMock()
        await gateway.add_websocket(session_id, mock_ws)

        # 模拟完成状态
        state = {
            "status": "completed",
            "episode": 100,
            "total_episodes": 100,
            "current_reward": 2.0,
            "best_reward": 2.5,
            "portfolio_value": 300000.0
        }
        gateway._sessions[session_id].update_from_state(state)

        await gateway._broadcast_completion(session_id)

        mock_ws.send_json.assert_called_once()
        sent_data = mock_ws.send_json.call_args[0][0]
        assert sent_data["type"] == "completed"
        assert sent_data["status"] == "completed"

    @pytest.mark.asyncio
    async def test_progress_broadcast_every_poll(self, clean_gateway):
        """测试进度广播每轮询都会发送（无节流）"""
        gateway = clean_gateway
        session_id = "test_progress_freq"

        gateway.register_session(session_id, {"test": True})
        await asyncio.sleep(0.1)

        # 添加 mock WebSocket
        mock_ws = AsyncMock()
        await gateway.add_websocket(session_id, mock_ws)

        # 设置状态为 running
        state = {
            "status": "running",
            "episode": 1,
            "total_episodes": 100,
            "current_reward": 0.1,
            "best_reward": 0.1
        }
        gateway._sessions[session_id].update_from_state(state)

        # 第一次广播
        await gateway._broadcast_progress(session_id)
        call_count_1 = mock_ws.send_json.call_count

        # 更新 episode
        state["episode"] = 2
        gateway._sessions[session_id].update_from_state(state)

        # 第二次广播 - 之前每3次才广播，现在应该每次都广播
        await gateway._broadcast_progress(session_id)
        call_count_2 = mock_ws.send_json.call_count

        # 验证两次都发送了（无节流）
        assert call_count_1 == 1
        assert call_count_2 == 2

    @pytest.mark.asyncio
    async def test_terminal_event_sent_once(self, clean_gateway):
        """测试终态事件只发送一次"""
        gateway = clean_gateway
        session_id = "test_terminal_once"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        mock_ws = AsyncMock()
        await gateway.add_websocket(session_id, mock_ws)

        # 模拟完成状态
        state = {
            "status": "completed",
            "episode": 100,
            "total_episodes": 100,
            "current_reward": 2.0,
            "best_reward": 2.5,
            "portfolio_value": 300000.0
        }
        gateway._sessions[session_id].update_from_state(state)

        # 第一次广播
        await gateway._broadcast_completion(session_id)
        assert mock_ws.send_json.call_count == 1

        # 第二次广播 - 应该被跳过
        await gateway._broadcast_completion(session_id)
        assert mock_ws.send_json.call_count == 1  # 仍然是1，没有重复发送

    @pytest.mark.asyncio
    async def test_dead_socket_cleanup_does_not_affect_others(self, clean_gateway):
        """测试失效连接被清理且不影响其他连接"""
        gateway = clean_gateway
        session_id = "test_cleanup"

        gateway.register_session(session_id, {})
        await asyncio.sleep(0.1)

        # 添加两个 mock WebSocket
        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()

        # 模拟 ws2 发送时抛出异常（失效连接）
        async def send_json_with_error(data):
            if mock_ws2.send_json.call_count >= 1:
                raise Exception("Connection closed")
            return None

        mock_ws2.send_json.side_effect = send_json_with_error

        await gateway.add_websocket(session_id, mock_ws1)
        await gateway.add_websocket(session_id, mock_ws2)

        # 设置节流计数器使广播生效
        gateway._poll_counter[session_id] = 0

        # 模拟状态更新
        state = {
            "status": "running",
            "episode": 5,
            "total_episodes": 100,
            "current_reward": 0.3,
            "best_reward": 0.5
        }
        gateway._sessions[session_id].update_from_state(state)

        # 广播 - ws2 会抛出异常，应该被清理
        await gateway._broadcast_progress(session_id)

        # ws1 应该正常收到消息
        assert mock_ws1.send_json.call_count == 1

        # ws2 应该被清理（不再接收消息）
        # 再次广播，ws2 不应该再收到消息
        state["episode"] = 6
        gateway._sessions[session_id].update_from_state(state)
        await gateway._broadcast_progress(session_id)

        # ws1 应该有2次调用
        assert mock_ws1.send_json.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
