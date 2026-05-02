"""
MySQL 数据库连接池管理模块

提供连接池、健康检查、上下文管理等核心功能
"""

import os
import logging
from typing import Optional, Dict, Any
from contextlib import contextmanager
from threading import Lock

# 延迟导入，避免在没有安装依赖时报错
try:
    import pymysql
    from pymysql.cursors import DictCursor
    from dbutils.pooled_db import PooledDB
    PYMYSQL_AVAILABLE = True
except ImportError:
    PYMYSQL_AVAILABLE = False
    pymysql = None
    DictCursor = None
    PooledDB = None

try:
    from backend.core.db_config import MySQLConfig, default_mysql_config
except ImportError:
    from core.db_config import MySQLConfig, default_mysql_config

logger = logging.getLogger(__name__)


class DatabaseConnectionPool:
    """MySQL 数据库连接池管理器"""

    _instance: Optional["DatabaseConnectionPool"] = None
    _lock = Lock()

    def __new__(cls, config: Optional[MySQLConfig] = None):
        """单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, config: Optional[MySQLConfig] = None):
        """初始化连接池"""
        if self._initialized:
            return

        if not PYMYSQL_AVAILABLE:
            raise ImportError(
                "PyMySQL and DBUtils are required for MySQL support. "
                "Install them with: pip install pymysql dbutils"
            )

        self.config = config or default_mysql_config
        self.config.validate()

        # 创建连接池
        try:
            self._pool = PooledDB(
                creator=pymysql,
                maxconnections=self.config.pool_size,
                mincached=2,
                maxcached=5,
                maxshared=3,
                blocking=True,
                maxusage=None,
                setsession=[],
                reset=True,
                **self.config.get_connection_params()
            )
            self._initialized = True
            logger.info(
                f"MySQL connection pool created: {self.config.host}:{self.config.port}/{self.config.database}"
            )
        except Exception as e:
            logger.error(f"Failed to create MySQL connection pool: {e}")
            raise

    def get_connection(self):
        """从连接池获取连接"""
        if not self._initialized:
            raise RuntimeError("Database connection pool not initialized")
        return self._pool.connection()

    @contextmanager
    def get_db_cursor(self, cursor_class=None):
        """获取数据库游标的上下文管理器"""
        conn = None
        cursor = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor(cursor_class or DictCursor)
            yield cursor
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Database operation failed: {e}")
            raise
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def health_check(self) -> Dict[str, Any]:
        """数据库健康检查"""
        result = {
            "healthy": False,
            "host": self.config.host,
            "port": self.config.port,
            "database": self.config.database,
            "error": None,
        }

        try:
            with self.get_db_cursor() as cursor:
                cursor.execute("SELECT 1")
                row = cursor.fetchone()
                if row:
                    result["healthy"] = True
                    result["message"] = "Database connection successful"
                else:
                    result["error"] = "No response from database"
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Database health check failed: {e}")

        return result

    def execute_query(self, query: str, params: tuple = None) -> list:
        """执行查询语句"""
        with self.get_db_cursor() as cursor:
            cursor.execute(query, params)
            return cursor.fetchall()

    def execute_update(self, query: str, params: tuple = None) -> int:
        """执行更新语句"""
        with self.get_db_cursor() as cursor:
            cursor.execute(query, params)
            return cursor.rowcount

    def execute_many(self, query: str, params_list: list) -> int:
        """批量执行语句"""
        with self.get_db_cursor() as cursor:
            cursor.executemany(query, params_list)
            return cursor.rowcount

    def close(self):
        """关闭连接池"""
        if hasattr(self, "_pool") and self._pool:
            self._pool.close()
            logger.info("MySQL connection pool closed")

    @classmethod
    def reset_instance(cls):
        """重置单例实例（用于测试）"""
        with cls._lock:
            if cls._instance:
                try:
                    cls._instance.close()
                except Exception as e:
                    logger.warning(f"Error closing connection pool: {e}")
                finally:
                    cls._instance = None


def get_db_pool(config: Optional[MySQLConfig] = None) -> DatabaseConnectionPool:
    """获取数据库连接池实例"""
    return DatabaseConnectionPool(config)


def health_check_database() -> Dict[str, Any]:
    """数据库健康检查便捷函数"""
    try:
        pool = get_db_pool()
        return pool.health_check()
    except Exception as e:
        return {
            "healthy": False,
            "error": str(e),
            "message": "Failed to create database connection pool"
        }
