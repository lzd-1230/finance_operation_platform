"""
数据库健康检查 API 路由
"""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

from backend.core.db_pool import health_check_database

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/health", tags=["health"])


class HealthCheckResponse(BaseModel):
    """健康检查响应模型"""
    healthy: bool
    database: Dict[str, Any]
    message: str = ""


@router.get("/db", response_model=HealthCheckResponse)
async def check_database_health():
    """
    数据库健康检查端点

    Returns:
        HealthCheckResponse: 健康检查结果
    """
    try:
        result = health_check_database()

        return HealthCheckResponse(
            healthy=result.get("healthy", False),
            database=result,
            message=result.get("message", "Database health check completed")
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Database health check failed: {str(e)}"
        )


@router.get("/db/ping")
async def ping_database():
    """
    简单的数据库 ping 检查

    Returns:
        dict: {"status": "ok"} 如果成功
    """
    try:
        result = health_check_database()

        if result.get("healthy"):
            return {"status": "ok"}
        else:
            raise HTTPException(
                status_code=503,
                detail=result.get("error", "Database not available")
            )
    except Exception as e:
        logger.error(f"Database ping failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Database ping failed: {str(e)}"
        )
