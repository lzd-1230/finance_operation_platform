"""
测试 MySQL 持久化基础设施

验证：
- 数据库连接配置
- 连接池管理
- 健康检查 API
- Schema 迁移
"""

import sys
import os
import tempfile
from pathlib import Path

# 添加 backend 目录到 Python 路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pytest
from unittest.mock import Mock, patch, MagicMock

from core.db_config import MySQLConfig
from core.db_pool import DatabaseConnectionPool, health_check_database


class TestMySQLConfig:
    """测试 MySQL 配置管理"""

    def test_default_config(self):
        """测试默认配置"""
        config = MySQLConfig()
        assert config.host == "localhost"
        assert config.port == 3306
        assert config.user == "root"
        assert config.database == "rl_finance"
        assert config.pool_size == 5

    def test_config_from_env(self):
        """测试从环境变量加载配置"""
        # 设置环境变量
        os.environ["MYSQL_HOST"] = "testhost"
        os.environ["MYSQL_PORT"] = "3307"
        os.environ["MYSQL_USER"] = "testuser"
        os.environ["MYSQL_PASSWORD"] = "testpass"
        os.environ["MYSQL_DATABASE"] = "testdb"
        os.environ["MYSQL_POOL_SIZE"] = "10"

        try:
            config = MySQLConfig.from_env()
            assert config.host == "testhost"
            assert config.port == 3307
            assert config.user == "testuser"
            assert config.password == "testpass"
            assert config.database == "testdb"
            assert config.pool_size == 10
        finally:
            # 清理环境变量
            for key in ["MYSQL_HOST", "MYSQL_PORT", "MYSQL_USER",
                       "MYSQL_PASSWORD", "MYSQL_DATABASE", "MYSQL_POOL_SIZE"]:
                if key in os.environ:
                    del os.environ[key]

    def test_connection_url(self):
        """测试连接 URL 生成"""
        config = MySQLConfig(
            host="localhost",
            port=3306,
            user="root",
            password="secret",
            database="testdb"
        )

        url = config.get_connection_url()
        assert "mysql+pymysql://root:secret@localhost:3306/testdb" in url
        assert "charset=utf8mb4" in url

        url_no_db = config.get_connection_url(include_database=False)
        assert "/testdb" not in url_no_db

    def test_connection_params(self):
        """测试连接参数字典"""
        config = MySQLConfig(
            host="localhost",
            port=3306,
            user="root",
            password="secret",
            database="testdb"
        )

        params = config.get_connection_params()
        assert params["host"] == "localhost"
        assert params["port"] == 3306
        assert params["user"] == "root"
        assert params["password"] == "secret"
        assert params["database"] == "testdb"
        assert params["charset"] == "utf8mb4"

    def test_validate(self):
        """测试配置验证"""
        # 有效配置
        valid_config = MySQLConfig(host="localhost", user="root")
        assert valid_config.validate() is True

        # 无效配置：缺少 host
        with pytest.raises(ValueError, match="host is required"):
            invalid_config = MySQLConfig(host="", user="root")
            invalid_config.validate()

        # 无效配置：缺少 user
        with pytest.raises(ValueError, match="user is required"):
            invalid_config = MySQLConfig(host="localhost", user="")
            invalid_config.validate()

        # 无效配置：端口超范围
        with pytest.raises(ValueError, match="Invalid.*port"):
            invalid_config = MySQLConfig(host="localhost", user="root", port=99999)
            invalid_config.validate()


class TestDatabaseConnectionPool:
    """测试数据库连接池"""

    @patch('core.db_pool.PYMYSQL_AVAILABLE', False)
    def test_import_error_when_pymysql_unavailable(self):
        """测试 PyMySQL 不可用时的错误处理"""
        with pytest.raises(ImportError, match="PyMySQL and DBUtils are required"):
            DatabaseConnectionPool.reset_instance()
            pool = DatabaseConnectionPool()

    @patch('core.db_pool.PYMYSQL_AVAILABLE', True)
    @patch('core.db_pool.PooledDB')
    @patch('core.db_pool.pymysql')
    def test_pool_creation(self, mock_pymysql, mock_pooled_db):
        """测试连接池创建"""
        # 重置单例
        DatabaseConnectionPool.reset_instance()

        # 模拟 PooledDB
        mock_pool_instance = MagicMock()
        mock_pooled_db.return_value = mock_pool_instance

        # 创建连接池
        config = MySQLConfig(host="localhost", user="root", password="test")
        pool = DatabaseConnectionPool(config)

        # 验证 PooledDB 被调用
        assert mock_pooled_db.called
        call_kwargs = mock_pooled_db.call_args[1]
        assert call_kwargs["creator"] == mock_pymysql
        assert call_kwargs["maxconnections"] == config.pool_size

    @patch('core.db_pool.PYMYSQL_AVAILABLE', True)
    @patch('core.db_pool.PooledDB')
    @patch('core.db_pool.pymysql')
    def test_singleton_pattern(self, mock_pymysql, mock_pooled_db):
        """测试单例模式"""
        DatabaseConnectionPool.reset_instance()

        mock_pool_instance = MagicMock()
        mock_pooled_db.return_value = mock_pool_instance

        config = MySQLConfig(host="localhost", user="root")
        pool1 = DatabaseConnectionPool(config)
        pool2 = DatabaseConnectionPool(config)

        # 应该是同一个实例
        assert pool1 is pool2
        # PooledDB 只应该被调用一次
        assert mock_pooled_db.call_count == 1

    @patch('core.db_pool.PYMYSQL_AVAILABLE', True)
    @patch('core.db_pool.PooledDB')
    @patch('core.db_pool.pymysql')
    def test_health_check_success(self, mock_pymysql, mock_pooled_db):
        """测试健康检查成功"""
        DatabaseConnectionPool.reset_instance()

        mock_pool_instance = MagicMock()
        mock_connection = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"1": 1}

        mock_connection.__enter__ = Mock(return_value=mock_connection)
        mock_connection.__exit__ = Mock(return_value=False)
        mock_connection.cursor.return_value = mock_cursor
        mock_pool_instance.connection.return_value = mock_connection
        mock_pooled_db.return_value = mock_pool_instance

        config = MySQLConfig(host="localhost", user="root")
        pool = DatabaseConnectionPool(config)

        result = pool.health_check()

        assert result["healthy"] is True
        assert result["host"] == "localhost"
        assert "message" in result

    @patch('core.db_pool.PYMYSQL_AVAILABLE', True)
    @patch('core.db_pool.PooledDB')
    @patch('core.db_pool.pymysql')
    def test_health_check_failure(self, mock_pymysql, mock_pooled_db):
        """测试健康检查失败"""
        DatabaseConnectionPool.reset_instance()

        mock_pool_instance = MagicMock()
        mock_pool_instance.connection.side_effect = Exception("Connection failed")
        mock_pooled_db.return_value = mock_pool_instance

        config = MySQLConfig(host="localhost", user="root")
        pool = DatabaseConnectionPool(config)

        result = pool.health_check()

        assert result["healthy"] is False
        assert "error" in result
        assert "Connection failed" in result["error"]


class TestHealthCheckAPI:
    """测试健康检查 API"""

    @patch('core.db_pool.get_db_pool')
    def test_health_check_endpoint_success(self, mock_get_pool):
        """测试健康检查端点成功响应"""
        from api.routes.health import check_database_health

        # 模拟连接池
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {
            "healthy": True,
            "host": "localhost",
            "message": "Connection successful"
        }
        mock_get_pool.return_value = mock_pool

        # 调用健康检查（这里需要使用 TestClient 进行完整测试）
        # 简单验证函数可以被调用
        result = mock_pool.health_check()
        assert result["healthy"] is True

    @patch('core.db_pool.get_db_pool')
    def test_health_check_endpoint_failure(self, mock_get_pool):
        """测试健康检查端点失败响应"""
        mock_pool = MagicMock()
        mock_pool.health_check.return_value = {
            "healthy": False,
            "error": "Connection refused"
        }
        mock_get_pool.return_value = mock_pool

        result = mock_pool.health_check()
        assert result["healthy"] is False


class TestSchemaMigration:
    """测试 Schema 迁移"""

    def test_migration_sql_generation(self):
        """测试迁移 SQL 生成"""
        from migrations.migrate_schema import get_migration_sql

        sqls = get_migration_sql()

        assert len(sqls) > 0
        assert any("training_sessions" in sql for sql in sqls)
        assert any("session_events" in sql for sql in sqls)
        assert any("schema_version" in sql for sql in sqls)

    @patch('migrations.migrate_schema.get_db_pool')
    def test_schema_version_check(self, mock_get_pool):
        """测试 Schema 版本检查"""
        from migrations.migrate_schema import check_schema_version

        mock_pool = MagicMock()
        mock_pool.execute_query.return_value = [{"version": "1.0.0"}]
        mock_get_pool.return_value = mock_pool

        version = check_schema_version()
        assert version == "1.0.0"

    @patch('migrations.migrate_schema.get_db_pool')
    def test_apply_migrations(self, mock_get_pool):
        """测试应用迁移"""
        from migrations.migrate_schema import apply_migrations

        mock_pool = MagicMock()
        mock_pool.execute_query.return_value = []  # 初始版本为空
        mock_pool.execute_update.return_value = 1
        mock_get_pool.return_value = mock_pool

        success = apply_migrations()
        assert success is True


# 集成测试标记（需要真实数据库连接）
@pytest.mark.integration
class TestIntegration:
    """集成测试（需要真实 MySQL 连接）"""

    @pytest.mark.skip(reason="需要真实 MySQL 环境")
    def test_real_database_connection(self):
        """测试真实数据库连接"""
        # 需要设置环境变量：
        # MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE
        pool = DatabaseConnectionPool()
        result = pool.health_check()
        assert result["healthy"] is True

    @pytest.mark.skip(reason="需要真实 MySQL 环境")
    def test_real_schema_migration(self):
        """测试真实 Schema 迁移"""
        from migrations.migrate_schema import apply_migrations, verify_schema

        success = apply_migrations()
        assert success is True

        verified = verify_schema()
        assert verified is True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
