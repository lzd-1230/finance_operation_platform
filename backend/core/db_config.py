"""
MySQL 数据库配置管理模块

支持通过环境变量加载 MySQL 连接配置
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class MySQLConfig:
    """MySQL 连接配置"""

    # 连接参数
    host: str = "localhost"
    port: int = 3306
    user: str = "root"
    password: str = ""
    database: str = "rl_finance"

    # 连接池参数
    pool_name: str = "rl_finance_pool"
    pool_size: int = 5
    pool_reset_session: bool = True

    # 连接超时参数
    connect_timeout: int = 10
    connection_timeout: int = 10  # 别名

    # 字符集
    charset: str = "utf8mb4"
    collation: str = "utf8mb4_unicode_ci"

    @classmethod
    def from_env(cls) -> "MySQLConfig":
        """从环境变量加载配置"""
        return cls(
            host=os.getenv("MYSQL_HOST", "localhost"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "rl_finance"),
            pool_size=int(os.getenv("MYSQL_POOL_SIZE", "5")),
            connect_timeout=int(os.getenv("MYSQL_CONNECT_TIMEOUT", "10")),
        )

    def get_connection_url(self, include_database: bool = True) -> str:
        """生成数据库连接 URL (SQLAlchemy 格式)"""
        db_part = f"/{self.database}" if include_database else ""
        return (
            f"mysql+pymysql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}{db_part}"
            f"?charset={self.charset}&collation={self.collation}"
        )

    def get_connection_params(self) -> dict:
        """获取 MySQL 连接参数字典 (用于 PyMySQL)"""
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "database": self.database,
            "charset": self.charset,
            "collation": self.collation,
            "connect_timeout": self.connect_timeout,
        }

    def validate(self) -> bool:
        """验证配置是否完整"""
        if not self.host:
            raise ValueError("MySQL host is required")
        if not self.user:
            raise ValueError("MySQL user is required")
        if self.port <= 0 or self.port > 65535:
            raise ValueError(f"Invalid MySQL port: {self.port}")
        return True


# 全局默认配置实例
default_mysql_config = MySQLConfig.from_env()
