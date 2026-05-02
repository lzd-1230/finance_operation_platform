"""
测试健康检查 API 端点（不依赖真实数据库）

使用 mock 验证 API 路由的正确性
"""

import sys
import os

# 添加 backend 目录到路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# 导入 API 应用
from api.main import app


def test_health_check_api_without_db():
    """测试基础健康检查端点（不需要数据库）"""

    with TestClient(app) as client:
        # 测试根健康检查端点
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        print("✓ 基础健康检查端点正常")


def test_db_health_check_with_mock():
    """测试数据库健康检查端点（使用 mock）"""

    # Mock 数据库连接池
    with patch('api.routes.health.health_check_database') as mock_health:
        # 模拟成功的健康检查
        mock_health.return_value = {
            "healthy": True,
            "host": "localhost",
            "port": 3306,
            "database": "rl_finance",
            "message": "Database connection successful"
        }

        with TestClient(app) as client:
            response = client.get("/api/health/db")
            assert response.status_code == 200
            data = response.json()
            assert data["healthy"] is True
            assert data["database"]["healthy"] is True
            print("✓ 数据库健康检查端点正常（成功场景）")


def test_db_health_check_failure_with_mock():
    """测试数据库健康检查失败场景"""

    with patch('api.routes.health.health_check_database') as mock_health:
        # 模拟失败的健康检查
        mock_health.return_value = {
            "healthy": False,
            "error": "Connection refused"
        }

        with TestClient(app) as client:
            response = client.get("/api/health/db")
            # 即使数据库不健康，API 也应该返回 200
            assert response.status_code == 200
            data = response.json()
            assert data["healthy"] is False
            print("✓ 数据库健康检查端点正常（失败场景）")


def test_db_ping_with_mock():
    """测试数据库 ping 端点"""

    with patch('api.routes.health.health_check_database') as mock_health:
        # 测试成功场景
        mock_health.return_value = {"healthy": True}

        with TestClient(app) as client:
            response = client.get("/api/health/db/ping")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            print("✓ 数据库 ping 端点正常（成功场景）")

        # 测试失败场景
        mock_health.return_value = {"healthy": False, "error": "Connection failed"}

        with TestClient(app) as client:
            response = client.get("/api/health/db/ping")
            assert response.status_code == 503
            print("✓ 数据库 ping 端点正常（失败场景）")


if __name__ == "__main__":
    print("=" * 60)
    print("测试健康检查 API 端点")
    print("=" * 60)

    test_health_check_api_without_db()
    test_db_health_check_with_mock()
    test_db_health_check_failure_with_mock()
    test_db_ping_with_mock()

    print("\n" + "=" * 60)
    print("所有 API 测试通过！")
    print("=" * 60)
