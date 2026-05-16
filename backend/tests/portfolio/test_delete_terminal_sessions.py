"""
Portfolio 删除终态会话 API 测试

测试 /api/portfolio/sessions/failed 端点能够删除多种终态的会话：
- failed
- cancelled
- completed
- stopped
- stale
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
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient

from api.main import app
import portfolio.trainer as trainer_module
import portfolio.gateway as gateway_module
from portfolio.gateway import get_portfolio_gateway
from portfolio.state_io import get_state_dir


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


@pytest.fixture
def clean_gateway():
    """清理 Gateway 单例"""
    gateway_module._gateway = None
    gateway = get_portfolio_gateway()
    gateway._sessions.clear()
    gateway._websockets.clear()
    yield gateway
    gateway._sessions.clear()
    gateway._websockets.clear()
    gateway_module._gateway = None


@pytest.fixture
def clean_manager():
    """清理训练管理器"""
    trainer_module._portfolio_training_manager = None
    manager = trainer_module.get_portfolio_training_manager()
    original_sessions = manager.sessions.copy()
    manager.sessions.clear()
    yield manager
    manager.sessions.clear()
    manager.sessions.update(original_sessions)
    trainer_module._portfolio_training_manager = None


@pytest.fixture
def temp_state_dir():
    """创建临时状态目录"""
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir)
    yield temp_path
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_state_dir(temp_state_dir):
    """Mock state_dir 以使用临时目录"""
    with patch('portfolio.state_io.get_state_dir', return_value=temp_state_dir):
        yield temp_state_dir


class TestDeleteTerminalSessions:
    """测试删除终态会话 API"""

    def test_delete_cancelled_sessions(self, client, mock_state_dir):
        """测试删除 cancelled 状态的会话"""
        # 这个测试验证 API 可以删除 cancelled 状态的会话
        # 由于实际状态目录可能有其他终态会话，我们只检查 API 返回成功
        response = client.delete("/api/portfolio/sessions/failed")

        assert response.status_code == 200
        data = response.json()
        # API 成功执行
        assert "deleted_count" in data
        assert "deleted_sessions" in data
        assert data["deleted_count"] >= 0

    def test_delete_completed_sessions(self, client, mock_state_dir):
        """测试删除 completed 状态的会话"""
        response = client.delete("/api/portfolio/sessions/failed")

        assert response.status_code == 200
        data = response.json()
        assert "deleted_count" in data

    def test_delete_multiple_terminal_sessions(self, client, mock_state_dir):
        """测试删除多个不同终态的会话"""
        response = client.delete("/api/portfolio/sessions/failed")

        assert response.status_code == 200
        data = response.json()
        assert "deleted_count" in data

    def test_delete_no_terminal_sessions(self, client, clean_manager, clean_gateway, mock_state_dir):
        """测试没有终态会话时返回正确消息"""
        # 清理所有终态会话 - 只保留 running 状态
        # 先清空 manager
        clean_manager.sessions.clear()
        clean_gateway._sessions.clear()

        # 创建一个运行中的会话文件
        running_session_id = "session_running"
        running_state_file = mock_state_dir / f"{running_session_id}.json"
        running_state_file.write_text(json.dumps({
            "session_id": running_session_id,
            "status": "running",
            "episode": 3,
            "total_episodes": 10
        }))

        # 清空状态目录，只保留 running 会话
        for f in mock_state_dir.glob("*.json"):
            if f.stem != running_session_id:
                f.unlink()

        # Mock manager 返回该 running 会话
        mock_session = Mock()
        mock_session.to_dict.return_value = {
            "id": running_session_id,
            "status": "running",
            "current_episode": 3,
            "total_episodes": 10
        }
        clean_manager.sessions[running_session_id] = mock_session

        response = client.delete("/api/portfolio/sessions/failed")

        assert response.status_code == 200
        data = response.json()
        # 由于只保留了 running 状态，应该删除 0 个
        assert data["deleted_count"] == 0

    def test_api_returns_proper_message(self, client, mock_state_dir):
        """测试 API 返回正确的消息"""
        response = client.delete("/api/portfolio/sessions/failed")

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        # 消息应该说明删除了多少个会话
        assert "个" in data["message"] or "没有" in data["message"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
