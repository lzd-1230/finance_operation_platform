"""
会话注册表模块 - 管理会话生命周期与健康状态

功能:
- 会话创建、注册与注销
- 会话健康状态监控
- 心跳检测
- 会话超时处理
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum
from threading import Lock
import uuid


class SessionStatus(Enum):
    """会话状态"""
    CREATED = "created"        # 已创建
    INITIALIZING = "initializing"  # 初始化中
    RUNNING = "running"        # 运行中
    PAUSED = "paused"          # 暂停
    STOPPING = "stopping"     # 停止中
    STOPPED = "stopped"       # 已停止
    ERROR = "error"            # 错误
    EXPIRED = "expired"        # 已过期


class HealthStatus(Enum):
    """健康状态"""
    HEALTHY = "healthy"        # 健康
    DEGRADED = "degraded"     # 降级
    UNHEALTHY = "unhealthy"   # 不健康
    UNKNOWN = "unknown"       # 未知


@dataclass
class SessionMetadata:
    """会话元数据"""
    name: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)
    user_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Session:
    """会话对象"""
    session_id: str
    session_type: str  # "training", "backtest", "validation", etc.
    status: SessionStatus = SessionStatus.CREATED
    health: HealthStatus = HealthStatus.UNKNOWN
    metadata: SessionMetadata = field(default_factory=SessionMetadata)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    error_message: Optional[str] = None
    progress: float = 0.0  # 0.0 - 1.0


@dataclass
class HealthCheckConfig:
    """健康检查配置"""
    heartbeat_timeout_seconds: float = 60.0  # 心跳超时时间
    check_interval_seconds: float = 10.0  # 检查间隔
    max_consecutive_failures: int = 3  # 最大连续失败次数


class SessionRegistry:
    """
    会话注册表 - 管理会话生命周期与健康状态

    功能:
    - 会话注册与注销
    - 会话状态管理
    - 心跳检测
    - 健康状态监控
    """

    def __init__(self, config: Optional[HealthCheckConfig] = None):
        self.config = config or HealthCheckConfig()
        self._sessions: Dict[str, Session] = {}
        self._lock = Lock()
        self._health_check_callbacks: List[Callable[[Session], None]] = []
        self._status_change_callbacks: List[Callable[[str, SessionStatus, SessionStatus], None]] = []
        self._running = False
        self._health_check_thread: Optional[threading.Thread] = None
        self._consecutive_failures: Dict[str, int] = {}

    def register_callbacks(
        self,
        health_check_callback: Optional[Callable[[Session], None]] = None,
        status_change_callback: Optional[Callable[[str, SessionStatus, SessionStatus], None]] = None
    ) -> None:
        """注册回调函数"""
        if health_check_callback:
            self._health_check_callbacks.append(health_check_callback)
        if status_change_callback:
            self._status_change_callbacks.append(status_change_callback)

    def create_session(
        self,
        session_type: str,
        session_id: Optional[str] = None,
        metadata: Optional[SessionMetadata] = None
    ) -> Session:
        """
        创建会话

        Args:
            session_type: 会话类型
            session_id: 可选的会话ID
            metadata: 可选的元数据

        Returns:
            创建的会话对象
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        session = Session(
            session_id=session_id,
            session_type=session_type,
            status=SessionStatus.CREATED,
            health=HealthStatus.UNKNOWN,
            metadata=metadata or SessionMetadata(),
            created_at=time.time(),
            updated_at=time.time(),
            last_heartbeat=time.time()
        )

        with self._lock:
            self._sessions[session_id] = session

        return session

    def register(self, session: Session) -> None:
        """注册会话"""
        with self._lock:
            self._sessions[session.session_id] = session

    def unregister(self, session_id: str) -> Optional[Session]:
        """
        注销会话

        Args:
            session_id: 会话ID

        Returns:
            被注销的会话对象
        """
        with self._lock:
            return self._sessions.pop(session_id, None)

    def get(self, session_id: str) -> Optional[Session]:
        """获取会话"""
        with self._lock:
            return self._sessions.get(session_id)

    def update_status(
        self,
        session_id: str,
        status: SessionStatus,
        error_message: Optional[str] = None
    ) -> bool:
        """
        更新会话状态

        Args:
            session_id: 会话ID
            status: 新状态
            error_message: 可选的错误信息

        Returns:
            是否更新成功
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            old_status = session.status
            session.status = status
            session.updated_at = time.time()

            if error_message:
                session.error_message = error_message

            if status == SessionStatus.ERROR:
                session.health = HealthStatus.UNHEALTHY
            elif status == SessionStatus.RUNNING:
                session.health = HealthStatus.HEALTHY

        # 触发状态变更回调
        for callback in self._status_change_callbacks:
            try:
                callback(session_id, old_status, status)
            except Exception as e:
                print(f"Status change callback error: {e}")

        return True

    def update_progress(self, session_id: str, progress: float) -> bool:
        """更新会话进度"""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            session.progress = max(0.0, min(1.0, progress))
            session.updated_at = time.time()
            return True

    def heartbeat(self, session_id: str) -> bool:
        """
        发送心跳

        Args:
            session_id: 会话ID

        Returns:
            是否成功
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            session.last_heartbeat = time.time()
            session.updated_at = time.time()

            # 重置连续失败计数
            if session_id in self._consecutive_failures:
                self._consecutive_failures[session_id] = 0

            # 如果之前不健康，标记为健康
            if session.health == HealthStatus.UNHEALTHY:
                session.health = HealthStatus.DEGRADED

            return True

    def _check_health(self, session: Session) -> HealthStatus:
        """检查会话健康状态"""
        elapsed = time.time() - session.last_heartbeat

        if elapsed > self.config.heartbeat_timeout_seconds:
            # 超时，标记为不健康
            session.health = HealthStatus.UNHEALTHY
            return HealthStatus.UNHEALTHY
        elif elapsed > self.config.heartbeat_timeout_seconds / 2:
            # 半超时，标记为降级
            session.health = HealthStatus.DEGRADED
            return HealthStatus.DEGRADED
        else:
            # 正常
            if session.status == SessionStatus.RUNNING:
                session.health = HealthStatus.HEALTHY
            return session.health

    def check_all_health(self) -> Dict[str, HealthStatus]:
        """检查所有会话的健康状态"""
        results = {}
        with self._lock:
            sessions = list(self._sessions.values())

        for session in sessions:
            status = self._check_health(session)
            results[session.session_id] = status

        return results

    def get_unhealthy_sessions(self) -> List[Session]:
        """获取所有不健康的会话"""
        with self._lock:
            sessions = list(self._sessions.values())

        unhealthy = []
        for session in sessions:
            if session.health in (HealthStatus.UNHEALTHY, HealthStatus.UNKNOWN):
                unhealthy.append(session)

        return unhealthy

    def get_expired_sessions(self) -> List[Session]:
        """获取所有过期的会话（心跳超时）"""
        with self._lock:
            sessions = list(self._sessions.values())

        expired = []
        for session in sessions:
            elapsed = time.time() - session.last_heartbeat
            if elapsed > self.config.heartbeat_timeout_seconds:
                expired.append(session)

        return expired

    def start_health_check(self) -> None:
        """启动健康检查线程"""
        if self._running:
            return

        self._running = True
        self._health_check_thread = threading.Thread(
            target=self._health_check_loop,
            daemon=True
        )
        self._health_check_thread.start()

    def stop_health_check(self) -> None:
        """停止健康检查线程"""
        self._running = False
        if self._health_check_thread:
            self._health_check_thread.join(timeout=2.0)
            self._health_check_thread = None

    def _health_check_loop(self) -> None:
        """健康检查循环"""
        while self._running:
            time.sleep(self.config.check_interval_seconds)

            # 检查所有会话健康状态
            unhealthy = self.get_unhealthy_sessions()

            # 触发健康检查回调
            for session in unhealthy:
                for callback in self._health_check_callbacks:
                    try:
                        callback(session)
                    except Exception as e:
                        print(f"Health check callback error: {e}")

    def list_sessions(
        self,
        status: Optional[SessionStatus] = None,
        session_type: Optional[str] = None
    ) -> List[Session]:
        """
        列出会话

        Args:
            status: 可选的状态过滤
            session_type: 可选的类型过滤

        Returns:
            符合条件的会话列表
        """
        with self._lock:
            sessions = list(self._sessions.values())

        if status:
            sessions = [s for s in sessions if s.status == status]
        if session_type:
            sessions = [s for s in sessions if s.session_type == session_type]

        return sessions

    def get_stats(self) -> Dict[str, Any]:
        """获取注册表统计信息"""
        with self._lock:
            sessions = list(self._sessions.values())

        stats = {
            "total": len(sessions),
            "by_status": {},
            "by_type": {},
            "by_health": {}
        }

        for session in sessions:
            status_key = session.status.value
            stats["by_status"][status_key] = stats["by_status"].get(status_key, 0) + 1

            type_key = session.session_type
            stats["by_type"][type_key] = stats["by_type"].get(type_key, 0) + 1

            health_key = session.health.value
            stats["by_health"][health_key] = stats["by_health"].get(health_key, 0) + 1

        return stats


# 全局会话注册表实例
_global_registry: Optional[SessionRegistry] = None


def get_session_registry() -> SessionRegistry:
    """获取全局会话注册表实例"""
    global _global_registry
    if _global_registry is None:
        _global_registry = SessionRegistry()
    return _global_registry


def set_session_registry(registry: SessionRegistry) -> None:
    """设置全局会话注册表实例"""
    global _global_registry
    _global_registry = registry
