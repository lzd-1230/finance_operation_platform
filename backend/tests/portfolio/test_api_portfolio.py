"""
Portfolio API 集成测试

专门测试 API 端点与 Gateway/Manager 的集成。
重点测试：gateway.register_session 调用参数验证

覆盖范围：
- start_portfolio_training 端点完整流程
- gateway.register_session 参数验证
- manager.create_session 参数验证
- 会话生命周期管理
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
import json
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient

from api.main import app
from portfolio.gateway import get_portfolio_gateway
import portfolio.gateway as gateway_module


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
    import portfolio.trainer as trainer_module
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
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestGatewayRegisterSessionParams:
    """测试 gateway.register_session 参数"""

    @pytest.mark.asyncio
    async def test_register_session_with_config_param(self, clean_gateway):
        """测试 register_session 使用 config= 参数"""
        gateway = clean_gateway
        session_id = "test_session"
        config = {"stock_pool": ["600019"], "max_stocks": 2}

        # 调用时使用 config= 参数
        gateway.register_session(session_id, config=config)
        await asyncio.sleep(0.1)

        # 验证会话已注册
        assert session_id in gateway._sessions
        assert gateway._sessions[session_id].config == config

    @pytest.mark.asyncio
    async def test_register_session_with_none_config(self, clean_gateway):
        """测试 register_session 处理 None config"""
        gateway = clean_gateway
        session_id = "test_session"

        # 调用时 config=None
        gateway.register_session(session_id, config=None)
        await asyncio.sleep(0.1)

        # 验证会话已注册，config 为空字典
        assert session_id in gateway._sessions
        assert gateway._sessions[session_id].config == {}


class TestStartTrainingEndpoint:
    """测试 start_portfolio_training 端点"""

    @pytest.fixture
    def valid_training_request(self):
        """有效的训练请求"""
        return {
            "stock_pool": [
                {"code": "159692", "dataset": "raw"},
                {"code": "159770", "dataset": "raw"}
            ],
            "min_stocks": 2,
            "max_stocks": 2,
            "initial_cash": 100000.0,
            "num_episodes": 3,
            "pretrained_model_path": None,
            "use_curriculum": True,
            "variable_context": False
        }

    def test_start_training_creates_session(self, client, clean_manager, clean_gateway, valid_training_request):
        """测试启动训练创建会话"""
        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            # Mock environment
            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692', '159770']
            mock_env.return_value = mock_env_instance

            # Mock manager
            mock_manager = Mock()
            mock_manager.create_session.return_value = "test_session_123"
            mock_manager.start_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'test_session_123',
                'status': 'running',
                'current_episode': 0,
                'total_episodes': 3,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 0.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway with AsyncMock for async methods
            mock_gateway = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_training_request)

            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert "session_id" in data
            assert data["status"] == "running"

            # 验证 manager.create_session 被调用
            mock_manager.create_session.assert_called_once()

            # 验证 gateway.register_session 被调用，使用 config= 参数
            mock_gateway.register_session.assert_called_once()
            call_args = mock_gateway.register_session.call_args

            # 检查参数名是 config= 而不是 config_dict=
            assert call_args.kwargs.get('config') is not None or len(call_args.args) >= 2

    def test_gateway_register_receives_correct_config(self, client, clean_manager, clean_gateway, valid_training_request):
        """测试 Gateway 接收到正确的 config"""
        received_config = []

        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            # Mock environment
            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692', '159770']
            mock_env.return_value = mock_env_instance

            # Mock manager
            mock_manager = Mock()
            mock_manager.create_session.return_value = "test_session_456"
            mock_manager.start_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'test_session_456',
                'status': 'running',
                'current_episode': 0,
                'total_episodes': 3,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 0.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway - 捕获调用参数
            mock_gateway = Mock()
            def capture_call(session_id, config=None):
                received_config.append({'session_id': session_id, 'config': config})
            mock_gateway.register_session = capture_call
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_training_request)

            # 验证 Gateway 被调用
            assert len(received_config) == 1

            # 验证 config 包含必要字段
            config = received_config[0]['config']
            assert 'stock_pool' in config
            assert 'min_stocks' in config
            assert 'max_stocks' in config
            assert 'initial_cash' in config

    def test_start_training_empty_pool_error(self, client):
        """测试空股票池返回错误"""
        request = {
            "stock_pool": [],
            "min_stocks": 0,
            "max_stocks": 0,
            "initial_cash": 100000.0,
            "num_episodes": 10
        }

        response = client.post("/api/portfolio/training/start", json=request)

        assert response.status_code == 400
        assert "股票池" in response.json()["detail"]


class TestAPIIntegrationFullFlow:
    """测试 API 完整集成流程"""

    def test_session_lifecycle(self, client, clean_manager, clean_gateway):
        """测试会话完整生命周期"""
        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            # Setup mocks
            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692']
            mock_env.return_value = mock_env_instance

            mock_manager = Mock()
            session_id = "lifecycle_test_session"
            mock_manager.create_session.return_value = session_id
            mock_manager.start_training.return_value = True

            # 模拟会话状态变化
            status_responses = [
                {
                    'id': session_id, 'status': 'running', 'current_episode': 0,
                    'total_episodes': 10, 'current_reward': 0.0, 'best_reward': 0.0,
                    'curriculum_phase': 'A', 'portfolio_value': 0.0,
                    'portfolio_return': 0.0, 'cash_ratio': 0.0
                },
                {
                    'id': session_id, 'status': 'running', 'current_episode': 5,
                    'total_episodes': 10, 'current_reward': 0.5, 'best_reward': 0.8,
                    'curriculum_phase': 'B', 'portfolio_value': 150000.0,
                    'portfolio_return': 0.5, 'cash_ratio': 0.1
                }
            ]
            mock_manager.get_session_status.side_effect = status_responses
            mock_get_manager.return_value = mock_manager

            mock_gateway = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_get_gateway.return_value = mock_gateway

            # 1. 启动训练
            request = {
                "stock_pool": [{"code": "159692", "dataset": "raw"}],
                "min_stocks": 1, "max_stocks": 1,
                "initial_cash": 100000.0, "num_episodes": 10
            }
            response = client.post("/api/portfolio/training/start", json=request)
            assert response.status_code == 200

            # 2. 检查状态
            status = client.get(f"/api/portfolio/training/{session_id}/status")
            assert status.status_code == 200
            assert status.json()["status"] == "running"

            # 3. 停止训练
            stop_response = client.post(f"/api/portfolio/training/{session_id}/stop")
            assert stop_response.status_code == 200

            # 4. 验证 Gateway 注册
            mock_gateway.register_session.assert_called_once()


class TestMockingPatterns:
    """测试 Mock 模式验证"""

    def test_manager_create_session_receives_correct_args(self, client, clean_manager):
        """验证 manager.create_session 接收正确参数"""
        valid_request = {
            "stock_pool": [{"code": "159692", "dataset": "raw"}],
            "min_stocks": 1, "max_stocks": 1,
            "initial_cash": 100000.0, "num_episodes": 10
        }

        received_args = []

        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692']
            mock_env.return_value = mock_env_instance

            mock_manager = Mock()
            def capture_create(config, request_data):
                received_args.append({'config': config, 'request_data': request_data})
                return "test_session"
            mock_manager.create_session = capture_create
            mock_manager.start_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'test_session', 'status': 'running', 'current_episode': 0,
                'total_episodes': 10, 'current_reward': 0.0, 'best_reward': 0.0,
                'curriculum_phase': 'A', 'portfolio_value': 0.0,
                'portfolio_return': 0.0, 'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            mock_gateway = Mock()
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_request)

            # 验证 create_session 被调用
            assert len(received_args) == 1

            # 验证 request_data 包含 num_episodes
            assert 'request_data' in received_args[0]
            assert received_args[0]['request_data'].get('num_episodes') == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
