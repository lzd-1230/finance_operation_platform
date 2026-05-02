"""
Portfolio API 集成测试

使用新的 PortfolioTrainingManager 和 PortfolioTrainingGateway API。
测试组合交易的所有 API 端点。

覆盖范围：
- start_portfolio_training 端点
- GET /training/{session_id}/status
- GET /training/sessions
- POST /training/{session_id}/stop
- WebSocket /ws/{session_id}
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
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient

from api.main import app
from portfolio.trainer import get_portfolio_training_manager, PortfolioTrainingManager
import portfolio.trainer as trainer_module
from portfolio.gateway import get_portfolio_gateway, PortfolioTrainingGateway
import portfolio.gateway as gateway_module


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


@pytest.fixture
def clean_manager():
    """清理训练管理器单例"""
    trainer_module._portfolio_training_manager = None
    manager = get_portfolio_training_manager()
    original_sessions = manager.sessions.copy()
    manager.sessions.clear()
    yield manager
    manager.sessions.clear()
    manager.sessions.update(original_sessions)
    trainer_module._portfolio_training_manager = None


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
def temp_state_dir():
    """创建临时状态目录"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestTrainingAPI:
    """测试训练 API 端点"""

    @pytest.fixture
    def valid_request(self):
        """有效的训练请求"""
        return {
            "stock_pool": [
                {"code": "159692", "dataset": "raw"},
                {"code": "159770", "dataset": "raw"}
            ],
            "min_stocks": 2,
            "max_stocks": 2,
            "initial_cash": 1000000.0,
            "num_episodes": 100,
            "pretrained_model_path": None,
            "use_curriculum": True,
            "variable_context": False
        }

    def test_start_training_success(self, client, valid_request):
        """测试成功启动训练"""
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
                'total_episodes': 100,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 1000000.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway - register_session is sync, start_watcher is async
            mock_gateway = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_request)

            assert response.status_code == 200
            data = response.json()
            assert "session_id" in data
            assert data["status"] == "running"
            assert data["episode"] == 0
            assert data["total_episodes"] == 100

    def test_start_training_empty_pool(self, client):
        """测试空股票池返回 400"""
        request = {
            "stock_pool": [],
            "min_stocks": 0,
            "max_stocks": 0,
            "initial_cash": 1000000.0,
            "num_episodes": 10
        }

        response = client.post("/api/portfolio/training/start", json=request)

        assert response.status_code == 400
        assert "股票池" in response.json()["detail"]

    def test_get_training_status(self, client, clean_manager):
        """测试获取训练状态"""
        # 模拟一个会话
        session_id = "test_status_session"
        manager = clean_manager

        # Mock get_session_status 返回测试数据
        with patch.object(manager, 'get_session_status', return_value={
            'id': session_id,
            'status': 'running',
            'current_episode': 5,
            'total_episodes': 100,
            'current_reward': 0.5,
            'best_reward': 1.0,
            'curriculum_phase': 'B',
            'portfolio_value': 1100000.0,
            'portfolio_return': 0.1,
            'cash_ratio': 0.1
        }):
            response = client.get(f"/api/portfolio/training/{session_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == session_id
        assert data["episode"] == 5
        assert data["curriculum_phase"] == "B"

    def test_get_training_status_not_found(self, client, clean_manager):
        """测试获取不存在的会话状态返回 404"""
        manager = clean_manager

        # Mock 返回 None
        with patch.object(manager, 'get_session_status', return_value=None):
            response = client.get("/api/portfolio/training/nonexistent_session/status")

        assert response.status_code == 404

    def test_list_training_sessions(self, client, clean_manager):
        """测试列出所有会话"""
        manager = clean_manager

        # Mock 返回测试数据
        with patch.object(manager, 'list_sessions', return_value=[
            {
                'id': 'session1',
                'status': 'running',
                'current_episode': 10,
                'total_episodes': 100
            },
            {
                'id': 'session2',
                'status': 'completed',
                'current_episode': 100,
                'total_episodes': 100
            }
        ]):
            response = client.get("/api/portfolio/training/sessions")

        assert response.status_code == 200
        data = response.json()
        assert "sessions" in data
        assert len(data["sessions"]) == 2

    def test_stop_training(self, client, clean_manager):
        """测试停止训练"""
        session_id = "test_stop_session"
        manager = clean_manager

        # Mock 返回 True
        with patch.object(manager, 'stop_training', return_value=True):
            response = client.post(f"/api/portfolio/training/{session_id}/stop")

        assert response.status_code == 200
        assert response.json()["message"] == "Training stop requested"

    def test_stop_training_not_found(self, client, clean_manager):
        """测试停止不存在的会话返回 404"""
        manager = clean_manager

        # Mock 返回 False
        with patch.object(manager, 'stop_training', return_value=False):
            response = client.post("/api/portfolio/training/nonexistent_session/stop")

        assert response.status_code == 404


class TestGatewayIntegration:
    """测试 Gateway 与 API 的集成"""

    def test_gateway_receives_correct_config(self, client):
        """测试 Gateway 接收到正确的配置"""
        received = []

        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692']
            mock_env.return_value = mock_env_instance

            mock_manager = Mock()
            mock_manager.create_session.return_value = "gateway_test_session"
            mock_manager.start_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'gateway_test_session',
                'status': 'running',
                'current_episode': 0,
                'total_episodes': 50,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 1000000.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # 捕获 Gateway.register_session 的调用 - register_session is sync, start_watcher is async
            mock_gateway = Mock()
            mock_gateway.start_watcher = AsyncMock()
            def capture_register(session_id, config=None):
                received.append({'session_id': session_id, 'config': config})
            mock_gateway.register_session = capture_register
            mock_get_gateway.return_value = mock_gateway

            request = {
                "stock_pool": [{"code": "159692", "dataset": "raw"}],
                "min_stocks": 1,
                "max_stocks": 1,
                "initial_cash": 1000000.0,
                "num_episodes": 50
            }

            response = client.post("/api/portfolio/training/start", json=request)

            assert response.status_code == 200
            assert len(received) == 1
            assert received[0]['session_id'] == 'gateway_test_session'

            # 验证 config 包含必要字段
            config = received[0]['config']
            assert 'stock_pool' in config
            assert 'min_stocks' in config
            assert 'max_stocks' in config


class TestManagerIntegration:
    """测试 Manager 与 API 的集成"""

    def test_manager_create_session_called(self, client):
        """测试 manager.create_session 被正确调用"""
        received = []

        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692']
            mock_env.return_value = mock_env_instance

            mock_manager = Mock()
            def capture_create(config, request_data):
                received.append({'config': config, 'request_data': request_data})
                return "manager_test_session"
            mock_manager.create_session = capture_create
            mock_manager.start_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'manager_test_session',
                'status': 'running',
                'current_episode': 0,
                'total_episodes': 100,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 1000000.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway - register_session is sync, start_watcher is async
            mock_gateway = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_get_gateway.return_value = mock_gateway

            request = {
                "stock_pool": [{"code": "159692", "dataset": "raw"}],
                "min_stocks": 1,
                "max_stocks": 1,
                "initial_cash": 1000000.0,
                "num_episodes": 100,
                "pretrained_model_path": None,
                "use_curriculum": True,
                "variable_context": False
            }

            response = client.post("/api/portfolio/training/start", json=request)

            assert response.status_code == 200
            assert len(received) == 1

            # 验证 request_data 包含 num_episodes
            assert received[0]['request_data']['num_episodes'] == 100


class TestScoringAPI:
    """测试打分 API"""

    def test_score_stocks_with_valid_model(self, client, tmp_path):
        """测试使用有效模型打分"""
        import torch

        # 创建临时模型文件
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        model_path = model_dir / "test_model.pt"
        torch.save({"dummy": "data"}, model_path)

        with patch('api.routes.portfolio.PortfolioStockScorer') as mock_scorer_class:
            mock_scorer_instance = Mock()
            mock_scorer_instance.score_stocks = Mock(return_value=[
                {
                    'stock_code': '600019',
                    'return_prob': 0.8,
                    'uncertainty': 0.2,
                    'composite_score': 0.7
                }
            ])
            mock_scorer_class.return_value = mock_scorer_instance

            request = {
                "stock_codes": ["600019"],
                "model_path": str(model_path),
                "seq_length": 10
            }

            response = client.post("/api/portfolio/score", json=request)

            assert response.status_code == 200
            data = response.json()
            assert len(data) == 1
            assert data[0]["stock_code"] == "600019"
            assert data[0]["rank"] == 1


class TestModelListAPI:
    """测试模型列表 API"""

    def test_list_models_empty(self, client):
        """测试列出空模型目录"""
        with patch('api.routes.portfolio.os.path.exists', return_value=False):
            response = client.get("/api/portfolio/models/list")

        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert len(data["models"]) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
