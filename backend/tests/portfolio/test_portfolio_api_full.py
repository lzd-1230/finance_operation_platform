"""
Portfolio API 端点完整测试

测试所有 Portfolio API 端点：
- POST /api/portfolio/training/start
- GET /api/portfolio/training/sessions
- GET /api/portfolio/training/{id}/status
- POST /api/portfolio/training/{id}/stop
- POST /api/portfolio/training/{id}/resume
- WS /api/portfolio/training/ws/{id}

重点测试：
- 参数校验（空股票池、无效session_id等）
- 正常流程（创建、启动、停止、恢复）
- 错误处理（不存在的session、重复启动等）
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
from fastapi import WebSocket

from api.main import app
from portfolio.gateway import get_portfolio_gateway
import portfolio.gateway as gateway_module
import portfolio.trainer as trainer_module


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
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def valid_training_request():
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


class TestStartTrainingEndpoint:
    """测试 POST /api/portfolio/training/start"""

    def test_start_training_success(self, client, clean_manager, clean_gateway, valid_training_request):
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
                'total_episodes': 3,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 0.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway (需要 AsyncMock 因为有 await start_watcher())
            mock_gateway = AsyncMock()
            mock_gateway.register_session = Mock()  # 同步方法
            mock_gateway.start_watcher = AsyncMock()  # 异步方法
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_training_request)

            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert "session_id" in data
            assert data["status"] == "running"
            assert data["episode"] == 0
            assert data["total_episodes"] == 3

            # 验证 manager 调用
            mock_manager.create_session.assert_called_once()
            mock_manager.start_training.assert_called_once_with("test_session_123")

            # 验证 gateway 调用
            mock_gateway.register_session.assert_called_once()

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

    def test_start_training_env_validation_error(self, client, valid_training_request):
        """测试环境验证失败"""
        with patch('api.routes.portfolio.PortfolioEnv') as mock_env:
            # 模拟环境初始化失败
            mock_env.side_effect = ValueError("股票池中没有可用的股票数据")

            response = client.post("/api/portfolio/training/start", json=valid_training_request)

            assert response.status_code == 400
            assert "没有可用" in response.json()["detail"]

    def test_start_training_manager_failure(self, client, clean_manager, clean_gateway, valid_training_request):
        """测试 manager 启动失败"""
        with patch('api.routes.portfolio.PortfolioEnv') as mock_env, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway, \
             patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:

            mock_env_instance = Mock()
            mock_env_instance.stock_codes = ['159692']
            mock_env.return_value = mock_env_instance

            # Manager 启动失败
            mock_manager = Mock()
            mock_manager.create_session.return_value = "test_session"
            mock_manager.start_training.return_value = False  # 启动失败
            mock_get_manager.return_value = mock_manager

            # Mock gateway (需要 AsyncMock)
            mock_gateway = AsyncMock()
            mock_gateway.register_session = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_get_gateway.return_value = mock_gateway

            response = client.post("/api/portfolio/training/start", json=valid_training_request)

            assert response.status_code == 500
            assert "启动失败" in response.json()["detail"]


class TestGetStatusEndpoint:
    """测试 GET /api/portfolio/training/{id}/status"""

    def test_get_status_success(self, client, clean_manager):
        """测试获取状态成功"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.get_session_status.return_value = {
                'id': 'test_session',
                'status': 'running',
                'current_episode': 5,
                'total_episodes': 10,
                'current_reward': 0.5,
                'best_reward': 0.8,
                'curriculum_phase': 'B',
                'portfolio_value': 150000.0,
                'portfolio_return': 0.5,
                'cash_ratio': 0.1
            }
            mock_get_manager.return_value = mock_manager

            response = client.get("/api/portfolio/training/test_session/status")

            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == "test_session"
            assert data["episode"] == 5
            assert data["status"] == "running"

    def test_get_status_not_found(self, client, clean_manager):
        """测试获取不存在的session"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.get_session_status.return_value = None
            mock_get_manager.return_value = mock_manager

            response = client.get("/api/portfolio/training/nonexistent/status")

            assert response.status_code == 404


class TestListSessionsEndpoint:
    """测试 GET /api/portfolio/training/sessions"""

    def test_list_sessions_success(self, client, clean_manager):
        """测试列出所有会话"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.list_sessions.return_value = [
                {
                    'id': 'session1',
                    'status': 'running',
                    'current_episode': 5,
                    'total_episodes': 10,
                    'current_reward': 0.5,
                    'best_reward': 0.8,
                    'curriculum_phase': 'A',
                    'portfolio_value': 100000.0,
                    'portfolio_return': 0.0,
                    'cash_ratio': 0.0
                },
                {
                    'id': 'session2',
                    'status': 'completed',
                    'current_episode': 10,
                    'total_episodes': 10,
                    'current_reward': 1.2,
                    'best_reward': 1.5,
                    'curriculum_phase': 'B',
                    'portfolio_value': 120000.0,
                    'portfolio_return': 0.2,
                    'cash_ratio': 0.05
                }
            ]
            mock_get_manager.return_value = mock_manager

            response = client.get("/api/portfolio/training/sessions")

            assert response.status_code == 200
            data = response.json()
            assert "sessions" in data
            assert len(data["sessions"]) == 2
            assert data["sessions"][0]["session_id"] == "session1"
            assert data["sessions"][1]["session_id"] == "session2"

    def test_list_sessions_empty(self, client, clean_manager):
        """测试空会话列表"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.list_sessions.return_value = []
            mock_get_manager.return_value = mock_manager

            response = client.get("/api/portfolio/training/sessions")

            assert response.status_code == 200
            data = response.json()
            assert data["sessions"] == []


class TestStopTrainingEndpoint:
    """测试 POST /api/portfolio/training/{id}/stop"""

    def test_stop_training_success(self, client, clean_manager):
        """测试成功停止训练"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.stop_training.return_value = True
            mock_get_manager.return_value = mock_manager

            response = client.post("/api/portfolio/training/test_session/stop")

            assert response.status_code == 200
            assert "stop requested" in response.json()["message"].lower()
            mock_manager.stop_training.assert_called_once_with("test_session")

    def test_stop_training_not_found(self, client, clean_manager):
        """测试停止不存在的session"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.stop_training.return_value = False
            mock_get_manager.return_value = mock_manager

            response = client.post("/api/portfolio/training/nonexistent/stop")

            assert response.status_code == 404


class TestResumeTrainingEndpoint:
    """测试 POST /api/portfolio/training/{id}/resume"""

    def test_resume_training_success(self, client, clean_manager):
        """测试成功恢复训练"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.resume_training.return_value = True
            mock_manager.get_session_status.return_value = {
                'id': 'test_session',
                'status': 'running',
                'current_episode': 5,
                'total_episodes': 10,
                'current_reward': 0.5,
                'best_reward': 0.8,
                'curriculum_phase': 'B',
                'portfolio_value': 150000.0,
                'portfolio_return': 0.5,
                'cash_ratio': 0.1
            }
            mock_get_manager.return_value = mock_manager

            response = client.post("/api/portfolio/training/test_session/resume")

            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == "test_session"
            assert data["status"] == "running"
            mock_manager.resume_training.assert_called_once_with("test_session")

    def test_resume_training_failure(self, client, clean_manager):
        """测试恢复失败"""
        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager:
            mock_manager = Mock()
            mock_manager.resume_training.return_value = False
            mock_get_manager.return_value = mock_manager

            response = client.post("/api/portfolio/training/nonexistent/resume")

            assert response.status_code == 404


class TestWebSocketEndpoint:
    """测试 WebSocket /api/portfolio/training/ws/{id}"""

    @pytest.mark.asyncio
    async def test_websocket_connection_success(self, clean_gateway):
        """测试 WebSocket 连接成功"""
        gateway = clean_gateway

        # 模拟会话
        from portfolio.gateway import PortfolioGatewaySession, PortfolioGatewayStatus
        session = PortfolioGatewaySession(
            session_id="test_ws_session",
            status=PortfolioGatewayStatus.RUNNING,
            current_episode=5,
            total_episodes=10
        )
        gateway._sessions["test_ws_session"] = session

        # 模拟 WebSocket
        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.accept = AsyncMock()
        mock_ws.send_json = AsyncMock()

        # 添加 WebSocket
        success = await gateway.add_websocket("test_ws_session", mock_ws)
        assert success is True
        assert len(gateway._websockets["test_ws_session"]) == 1

    @pytest.mark.asyncio
    async def test_websocket_connection_no_session(self, clean_gateway):
        """测试连接不存在的session"""
        gateway = clean_gateway

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.accept = AsyncMock()

        # 尝试添加不存在的session
        success = await gateway.add_websocket("nonexistent", mock_ws)
        assert success is False


class TestEndpointIntegration:
    """测试端点集成流程"""

    def test_full_training_lifecycle(self, client, clean_manager, clean_gateway):
        """测试完整的训练生命周期"""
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
            mock_manager.stop_training.return_value = True
            mock_manager.resume_training.return_value = True

            # 模拟状态变化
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
                },
                {
                    'id': session_id, 'status': 'cancelled', 'current_episode': 5,
                    'total_episodes': 10, 'current_reward': 0.5, 'best_reward': 0.8,
                    'curriculum_phase': 'B', 'portfolio_value': 150000.0,
                    'portfolio_return': 0.5, 'cash_ratio': 0.1
                }
            ]
            mock_manager.get_session_status.side_effect = status_responses
            mock_get_manager.return_value = mock_manager

            # Mock gateway (需要 AsyncMock)
            mock_gateway = AsyncMock()
            mock_gateway.register_session = Mock()
            mock_gateway.start_watcher = AsyncMock()
            mock_gateway.get_session = Mock(return_value=None)
            mock_get_gateway.return_value = mock_gateway

            # 1. 启动训练
            request = {
                "stock_pool": [{"code": "159692", "dataset": "raw"}],
                "min_stocks": 1, "max_stocks": 1,
                "initial_cash": 100000.0, "num_episodes": 10
            }
            response = client.post("/api/portfolio/training/start", json=request)
            assert response.status_code == 200
            assert response.json()["session_id"] == session_id

            # 2. 检查状态
            status = client.get(f"/api/portfolio/training/{session_id}/status")
            assert status.status_code == 200
            assert status.json()["episode"] == 5

            # 3. 停止训练
            stop_response = client.post(f"/api/portfolio/training/{session_id}/stop")
            assert stop_response.status_code == 200

            # 4. 验证调用
            mock_gateway.register_session.assert_called_once()
            mock_manager.create_session.assert_called_once()
            mock_manager.start_training.assert_called_once()
            mock_manager.stop_training.assert_called_once()


class TestGetMetricsEndpoint:
    """测试 GET /api/portfolio/training/{id}/metrics"""

    def test_get_metrics_success(self, client):
        """测试获取指标历史成功"""
        session_id = "test_metrics_session"

        # 创建状态文件
        from portfolio.state_io import STATE_DIR, delete_state, save_state, write_metrics_jsonl
        state = {
            'session_id': session_id,
            'episode': 10,
            'total_episodes': 100,
            'best_reward': 1.5,
            'curriculum_phase': 'B',
            'portfolio_value': 120000.0,
            'portfolio_return': 0.2,
            'cash_ratio': 0.05,
        }
        try:
            save_state(session_id, state)
            write_metrics_jsonl(
                STATE_DIR,
                session_id,
                "metrics_history",
                [
                    {'episode': 1, 'reward': 0.1, 'value': 101000},
                    {'episode': 2, 'reward': 0.2, 'value': 102000},
                    {'episode': 3, 'reward': 0.15, 'value': 101500}
                ],
            )
            write_metrics_jsonl(
                STATE_DIR,
                session_id,
                "episode_history",
                [
                    {'episode': 1, 'total_reward': 0.1},
                    {'episode': 2, 'total_reward': 0.2}
                ],
            )

            response = client.get(f"/api/portfolio/training/{session_id}/metrics")

            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert data['session_id'] == session_id
            assert data['metrics_count'] == 3
            assert len(data['metrics']) == 3
            assert data['episode_count'] == 2
            assert data['current_episode'] == 10
            assert data['best_reward'] == 1.5
        finally:
            delete_state(session_id)

    def test_get_metrics_session_not_found(self, client):
        """测试获取不存在的会话指标"""
        response = client.get("/api/portfolio/training/nonexistent/metrics")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_get_metrics_limit_and_downsample(self, client):
        """测试大历史可按最近窗口抽样，避免前端一次加载全量 JSON。"""
        session_id = "test_metrics_limited_session"

        from portfolio.state_io import (
            STATE_DIR,
            delete_state,
            save_state,
            write_metrics_jsonl,
        )

        details_dir = STATE_DIR / "details" / session_id
        try:
            save_state(
                session_id,
                {
                    "session_id": session_id,
                    "episode": 9,
                    "total_episodes": 10,
                    "best_reward": 9.0,
                    "curriculum_phase": "B",
                    "portfolio_value": 109000.0,
                    "portfolio_return": 0.09,
                    "cash_ratio": 0.2,
                },
            )
            write_metrics_jsonl(
                STATE_DIR,
                session_id,
                "metrics_history",
                [
                    {"episode": i, "reward": float(i), "portfolio_value": 100000 + i}
                    for i in range(10)
                ],
            )
            write_metrics_jsonl(
                STATE_DIR,
                session_id,
                "episode_history",
                [
                    {"episode": i, "total_reward": float(i)}
                    for i in range(10)
                ],
            )
            details_dir.mkdir(parents=True, exist_ok=True)
            (details_dir / "ep_9.json").write_text("{}", encoding="utf-8")

            response = client.get(
                f"/api/portfolio/training/{session_id}/metrics?limit=5&max_points=3"
            )

            assert response.status_code == 200
            data = response.json()
            assert data["history_truncated"] is True
            assert data["history_limit"] == 5
            assert data["history_max_points"] == 3
            assert [row["episode"] for row in data["metrics"]] == [5, 7, 9]
            assert [row["episode"] for row in data["episode_history"]] == [5, 7, 9]
            assert data["metrics_count"] == 3
            assert data["episode_count"] == 3
            assert data["episode_history"][-1]["has_details"] is True
        finally:
            delete_state(session_id)
            if details_dir.exists():
                shutil.rmtree(details_dir, ignore_errors=True)


class TestGetDetailEndpoint:
    """测试 GET /api/portfolio/training/{id}/detail"""

    def test_get_detail_success(self, client):
        """测试获取完整详情成功"""
        session_id = "test_detail_session"

        # 创建状态文件
        from portfolio.state_io import save_state
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'config': {
                'stock_pool': [{'code': '600019', 'dataset': 'raw'}],
                'num_episodes': 10,
                'initial_cash': 100000.0
            },
            'metrics_history': [
                {'episode': 1, 'reward': 0.1}
            ]
        }
        save_state(session_id, state)

        response = client.get(f"/api/portfolio/training/{session_id}/detail")

        # 验证响应
        assert response.status_code == 200
        data = response.json()
        assert data['session_id'] == session_id
        assert data['episode'] == 5
        assert 'config' in data
        assert data['config']['num_episodes'] == 10

    def test_get_detail_session_not_found(self, client):
        """测试获取不存在的会话详情"""
        response = client.get("/api/portfolio/training/nonexistent/detail")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_get_detail_state_being_updated(self, client):
        """测试状态文件正在写入时返回 503"""
        session_id = "test_updating_session"

        # 创建空的状态文件（模拟正在写入）
        from portfolio.state_io import get_state_file
        state_file = get_state_file(session_id)
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.touch()

        # 写入无效 JSON（模拟写入中）
        with open(state_file, 'w') as f:
            f.write("{")  # 不完整的 JSON

        response = client.get(f"/api/portfolio/training/{session_id}/detail")

        # 应该返回 503
        assert response.status_code == 503
        assert "being updated" in response.json()["detail"].lower()


class TestGetEpisodeDetailEndpoint:
    """测试 GET /api/portfolio/training/{id}/episode/{num}"""

    def test_get_episode_detail_success(self, client):
        """测试获取 episode 详情成功"""
        session_id = "test_episode_detail"
        episode_num = 5

        # 创建 episode 详情文件
        from portfolio.state_io import get_state_dir
        detail_dir = get_state_dir() / "details" / session_id
        detail_dir.mkdir(parents=True, exist_ok=True)

        detail_file = detail_dir / f"ep_{episode_num}.json"
        detail_data = {
            'episode': episode_num,
            'states': [[0.1, 0.2], [0.2, 0.3]],
            'actions': [[0.5, 0.5], [0.6, 0.4]],
            'rewards': [0.1, 0.2],
            'total_reward': 0.3
        }

        import json
        with open(detail_file, 'w', encoding='utf-8') as f:
            json.dump(detail_data, f)

        response = client.get(f"/api/portfolio/training/{session_id}/episode/{episode_num}")

        # 验证响应
        assert response.status_code == 200
        data = response.json()
        assert data['episode'] == episode_num
        assert 'states' in data
        assert 'actions' in data
        assert len(data['rewards']) == 2

    def test_get_episode_detail_not_found(self, client):
        """测试获取不存在的 episode 详情"""
        response = client.get("/api/portfolio/training/nonexistent/episode/1")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


class TestDeleteSessionEndpoint:
    """测试 DELETE /api/portfolio/training/{id}"""

    def test_delete_session_success(self, client, clean_manager, clean_gateway):
        """测试删除会话成功"""
        session_id = "test_delete_session"

        # 创建状态文件
        from portfolio.state_io import save_state, get_state_dir, get_stop_signal_file
        state = {
            'session_id': session_id,
            'status': 'completed',
            'episode': 10
        }
        save_state(session_id, state)

        # 创建其他关联文件
        state_dir = get_state_dir()

        # Checkpoint
        checkpoint_file = state_dir / f"{session_id}_checkpoint.pth"
        checkpoint_file.touch()

        # Best model
        best_model_file = state_dir / f"{session_id}_best.pt"
        best_model_file.touch()

        # Log file
        log_dir = state_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"{session_id}.log"
        log_file.touch()

        # Details directory
        details_dir = state_dir / "details" / session_id
        details_dir.mkdir(parents=True, exist_ok=True)
        (details_dir / "ep_1.json").touch()

        # Stop signal
        from portfolio.state_io import request_stop_signal
        request_stop_signal(state_dir, session_id)

        # 在 manager 中注册会话
        from portfolio.trainer import PortfolioTrainingSession
        clean_manager.sessions[session_id] = PortfolioTrainingSession(id=session_id)

        # 在 gateway 中注册会话
        from portfolio.gateway import PortfolioGatewaySession
        clean_gateway._sessions[session_id] = PortfolioGatewaySession(session_id=session_id)

        response = client.delete(f"/api/portfolio/training/{session_id}")

        # 验证响应
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'deleted'
        assert len(data['files']) > 0

        # 验证所有文件已删除
        assert not (state_dir / f"{session_id}.json").exists()
        assert not checkpoint_file.exists()
        assert not best_model_file.exists()
        assert not log_file.exists()
        assert not details_dir.exists()
        assert not get_stop_signal_file(state_dir, session_id).exists()

        # 验证内存中的会话已删除
        assert session_id not in clean_manager.sessions

    def test_delete_session_not_found(self, client):
        """测试删除不存在的会话"""
        response = client.delete("/api/portfolio/training/nonexistent_delete")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_delete_session_partial_files(self, client, clean_manager):
        """测试删除只有部分文件的会话"""
        session_id = "test_partial_delete"

        # 只创建状态文件
        from portfolio.state_io import save_state
        state = {'session_id': session_id}
        save_state(session_id, state)

        response = client.delete(f"/api/portfolio/training/{session_id}")

        # 应该成功（至少删除了状态文件）
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'deleted'


class TestStartTrainingGatewayIntegration:
    """测试 start_training 的 Gateway 集成"""

    @pytest.mark.asyncio
    async def test_start_training_starts_gateway_watcher(self, client, clean_manager, clean_gateway):
        """测试启动训练时启动 Gateway watcher"""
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
                'total_episodes': 10,
                'current_reward': 0.0,
                'best_reward': 0.0,
                'curriculum_phase': 'A',
                'portfolio_value': 0.0,
                'portfolio_return': 0.0,
                'cash_ratio': 0.0
            }
            mock_get_manager.return_value = mock_manager

            # Mock gateway
            mock_gateway = AsyncMock()
            mock_gateway.register_session = Mock()
            mock_get_gateway.return_value = mock_gateway

            request = {
                "stock_pool": [{"code": "159692", "dataset": "raw"}],
                "min_stocks": 1,
                "max_stocks": 1,
                "initial_cash": 100000.0,
                "num_episodes": 10
            }

            response = client.post("/api/portfolio/training/start", json=request)

            # 验证 gateway 注册被调用
            assert response.status_code == 200
            mock_gateway.register_session.assert_called_once()


class TestStopTrainingGatewaySync:
    """测试 stop_training 的 Gateway 状态同步"""

    def test_stop_training_updates_gateway_status(self, client, clean_manager, clean_gateway):
        """测试停止训练时同步更新 Gateway 状态"""
        session_id = "stop_gateway_sync"

        # 在 gateway 中创建会话
        from portfolio.gateway import PortfolioGatewaySession, PortfolioGatewayStatus
        gateway_session = PortfolioGatewaySession(
            session_id=session_id,
            status=PortfolioGatewayStatus.RUNNING
        )
        clean_gateway._sessions[session_id] = gateway_session

        with patch('api.routes.portfolio.get_portfolio_training_manager') as mock_get_manager, \
             patch('api.routes.portfolio.get_portfolio_gateway') as mock_get_gateway:

            mock_manager = Mock()
            mock_manager.stop_training.return_value = True
            mock_get_manager.return_value = mock_manager

            mock_get_gateway.return_value = clean_gateway

            response = client.post(f"/api/portfolio/training/{session_id}/stop")

            # 验证响应
            assert response.status_code == 200

            # 验证 Gateway 状态已更新
            assert clean_gateway._sessions[session_id].status == PortfolioGatewayStatus.CANCELLED


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
