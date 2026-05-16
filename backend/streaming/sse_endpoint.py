"""
统一 SSE Endpoint 模块 - 提供标准化 SSE 输出层

功能:
- 统一 envelope 格式 (event_id/domain/type/session_id/ts/payload)
- 15 秒 heartbeat
- Last-Event-ID header 与 since_event_id query 参数续传
- 事件重放 (replay)
"""

import asyncio
import time
import json
import inspect
from dataclasses import dataclass, field, asdict
from typing import Any, AsyncGenerator, Dict, List, Optional, Union
from enum import Enum

from fastapi import Request, Query
from sse_starlette import EventSourceResponse

from .event_bus import EventBus, Event, get_event_bus


class EventDomain(str, Enum):
    """事件域"""
    TRAINING = "training"
    BACKTEST = "backtest"
    VALIDATION = "validation"
    PORTFOLIO = "portfolio"
    LLM = "llm"
    TUNING = "tuning"
    SYSTEM = "system"


class EventType(str, Enum):
    """事件类型"""
    # 通用事件
    STARTED = "started"
    PROGRESS = "progress"
    COMPLETED = "completed"
    ERROR = "error"
    HEARTBEAT = "heartbeat"

    # 训练相关
    EPISODE_START = "episode_start"
    EPISODE_END = "episode_end"
    METRICS_UPDATE = "metrics_update"

    # 回测相关
    STEP_ACTION = "step_action"
    STEP_RESULT = "step_result"

    # LLM 相关
    LLM_REASONING = "llm_reasoning"
    LLM_DECISION = "llm_decision"

    # Prompt Tuning 相关
    TUNING_INIT = "tuning_init"
    TUNING_PROGRESS = "tuning_progress"
    TUNING_BACKTEST_COMPLETE = "tuning_backtest_complete"
    TUNING_JUDGING = "tuning_judging"
    TUNING_JUDGE_RESULT = "tuning_judge_result"
    TUNING_ROUND_COMPLETE = "tuning_round_complete"
    TUNING_COMPLETED = "tuning_completed"

    # 系统事件
    SESSION_CREATED = "session_created"
    SESSION_CLOSED = "session_closed"


@dataclass
class SSEEnvelope:
    """
    SSE 事件信封 - 统一的事件格式

    Attributes:
        event_id: 全局唯一事件 ID (格式: {session_id}:{sequence})
        domain: 事件域 (training/backtest/validation/portfolio/llm/system)
        type: 事件类型
        session_id: 会话 ID
        ts: 时间戳 (Unix timestamp, 毫秒)
        payload: 事件负载数据
    """
    event_id: str
    domain: str
    type: str
    session_id: str
    ts: int
    payload: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_event(cls, event: Event, domain: str = "system") -> "SSEEnvelope":
        """从 EventBus.Event 创建 envelope"""
        return cls(
            event_id=f"{event.session_id}:{event.sequence}",
            domain=domain,
            type=event.event_type,
            session_id=event.session_id,
            ts=int(event.timestamp * 1000),
            payload=event.data if isinstance(event.data, dict) else {"value": event.data}
        )


@dataclass
class SSEConfig:
    """SSE 配置"""
    heartbeat_interval: int = 15  # 心跳间隔(秒)
    send_timeout: int = 30  # 发送超时(秒)
    replay_batch_size: int = 100  # 重放批次大小
    max_event_id_age: int = 3600  # 最大事件 ID 有效期(秒)


def parse_last_event_id(last_event_id: str) -> Optional[tuple]:
    """
    解析 Last-Event-ID

    Args:
        last_event_id: 格式为 "{session_id}:{sequence}"

    Returns:
        (session_id, sequence) 或 None
    """
    if not last_event_id:
        return None

    try:
        parts = last_event_id.split(":")
        if len(parts) == 2:
            return parts[0], int(parts[1])
    except (ValueError, IndexError):
        pass

    return None


class SSEEventGenerator:
    """
    SSE 事件生成器 - 管理事件流、心跳和重放
    """

    def __init__(
        self,
        session_id: str,
        domain: str,
        event_bus: Optional[EventBus] = None,
        config: Optional[SSEConfig] = None
    ):
        self.session_id = session_id
        self.domain = domain
        self.event_bus = event_bus or get_event_bus()
        self.config = config or SSEConfig()
        self._last_event_id: Optional[str] = None
        self._last_heartbeat: float = time.time()

    def create_envelope(
        self,
        event_type: str,
        payload: Dict[str, Any],
        sequence: Optional[int] = None
    ) -> SSEEnvelope:
        """
        创建事件信封

        Args:
            event_type: 事件类型
            payload: 事件负载
            sequence: 可选的序列号，不提供则自动生成

        Returns:
            SSEEnvelope 实例
        """
        if sequence is None:
            # 从 event_bus 获取下一个序列号
            info = self.event_bus.get_session_info(self.session_id)
            sequence = info.get("current_sequence", 0)

        ts = int(time.time() * 1000)
        envelope = SSEEnvelope(
            event_id=f"{self.session_id}:{sequence}",
            domain=self.domain,
            type=event_type,
            session_id=self.session_id,
            ts=ts,
            payload=payload
        )

        self._last_event_id = envelope.event_id
        return envelope

    def create_heartbeat(self) -> SSEEnvelope:
        """创建心跳事件"""
        sequence = int(time.time() * 1000)  # 使用时间戳作为心跳序列
        return SSEEnvelope(
            event_id=f"{self.session_id}:hb:{sequence}",
            domain=EventDomain.SYSTEM.value,
            type=EventType.HEARTBEAT.value,
            session_id=self.session_id,
            ts=sequence,
            payload={"interval": self.config.heartbeat_interval}
        )

    def should_send_heartbeat(self) -> bool:
        """检查是否应该发送心跳"""
        elapsed = time.time() - self._last_heartbeat
        return elapsed >= self.config.heartbeat_interval

    def mark_heartbeat_sent(self):
        """标记心跳已发送"""
        self._last_heartbeat = time.time()

    def replay_from_last_event_id(self, last_event_id: str) -> List[SSEEnvelope]:
        """
        从 Last-Event-ID 重放事件

        Args:
            last_event_id: 上次接收到的事件 ID

        Returns:
            重放的事件信封列表
        """
        parsed = parse_last_event_id(last_event_id)
        if not parsed:
            return []

        session_id, sequence = parsed

        # 获取从 sequence+1 开始的所有事件
        events = self.event_bus.replay(session_id, from_sequence=sequence + 1)

        # 转换为 envelopes
        envelopes = []
        for event in events[:self.config.replay_batch_size]:
            envelope = SSEEnvelope.from_event(event, self.domain)
            envelopes.append(envelope)

        return envelopes


async def sse_event_stream(
    session_id: str,
    domain: str,
    request: Request,
    event_bus: Optional[EventBus] = None,
    config: Optional[SSEConfig] = None,
    last_event_id: Optional[str] = None,
    event_queue: Optional[asyncio.Queue] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    SSE 事件流生成器

    Args:
        session_id: 会话 ID
        domain: 事件域
        request: FastAPI Request 对象
        event_bus: 事件总线实例
        config: SSE 配置
        last_event_id: 上次接收到的事件 ID (用于重放)
        event_queue: 可选的事件队列 (用于外部事件注入)

    Yields:
        SSE 格式的事件字典
    """
    generator = SSEEventGenerator(session_id, domain, event_bus, config)

    # 如果有 last_event_id，先重放历史事件
    if last_event_id:
        replay_envelopes = generator.replay_from_last_event_id(last_event_id)
        for envelope in replay_envelopes:
            yield {
                "id": envelope.event_id,
                "event": envelope.type,
                "data": envelope.to_json()
            }

    # 持续发送事件
    while True:
        # 检查客户端是否断开
        if await request.is_disconnected():
            break

        # 从队列获取事件 (非阻塞)
        if event_queue:
            try:
                event = event_queue.get_nowait()
                if event:
                    envelope = generator.create_envelope(
                        event.get("type", "message"),
                        event.get("payload", {})
                    )
                    yield {
                        "id": envelope.event_id,
                        "event": envelope.type,
                        "data": envelope.to_json()
                    }
            except asyncio.QueueEmpty:
                pass

        # 检查是否需要发送心跳
        if generator.should_send_heartbeat():
            heartbeat = generator.create_heartbeat()
            generator.mark_heartbeat_sent()
            yield {
                "id": heartbeat.event_id,
                "event": heartbeat.type,
                "data": heartbeat.to_json()
            }

        # 短暂休眠以避免 CPU 占用过高
        await asyncio.sleep(0.1)


async def sse_stream_with_replay(
    session_id: str,
    domain: str,
    request: Request,
    event_bus: Optional[EventBus] = None,
    config: Optional[SSEConfig] = None,
    last_event_id: Optional[str] = None,
    event_queue: Optional[asyncio.Queue] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    带重放功能的 SSE 流

    支持:
    - 从指定 event_id 开始重放
    - 自动心跳
    - 客户端断开检测
    """
    async for event in sse_event_stream(
        session_id=session_id,
        domain=domain,
        request=request,
        event_bus=event_bus,
        config=config,
        last_event_id=last_event_id,
        event_queue=event_queue
    ):
        yield event


def create_sse_response(
    session_id: str,
    domain: str,
    request: Request,
    event_bus: Optional[EventBus] = None,
    config: Optional[SSEConfig] = None,
    last_event_id: Optional[str] = None,
    event_queue: Optional[asyncio.Queue] = None
) -> EventSourceResponse:
    """
    创建 SSE Response

    Args:
        session_id: 会话 ID
        domain: 事件域
        request: FastAPI Request 对象
        event_bus: 事件总线实例
        config: SSE 配置
        last_event_id: 上次接收到的事件 ID
        event_queue: 可选的事件队列

    Returns:
        EventSourceResponse 实例
    """
    config = config or SSEConfig()

    response_kwargs = {
        "headers": {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
            "Connection": "keep-alive"
        }
    }
    if "send_timeout" in inspect.signature(EventSourceResponse.__init__).parameters:
        response_kwargs["send_timeout"] = config.send_timeout

    return EventSourceResponse(
        sse_stream_with_replay(
            session_id=session_id,
            domain=domain,
            request=request,
            event_bus=event_bus,
            config=config,
            last_event_id=last_event_id,
            event_queue=event_queue
        ),
        **response_kwargs
    )


def get_last_event_id_from_request(request: Request) -> Optional[str]:
    """
    从请求中获取 Last-Event-ID

    支持两种方式:
    1. HTTP Header: Last-Event-ID
    2. Query 参数: since_event_id

    优先级: Header > Query
    """
    # 尝试从 Header 获取
    last_event_id = request.headers.get("Last-Event-ID")
    if last_event_id:
        return last_event_id

    # 尝试从 Query 获取
    last_event_id = request.query_params.get("since_event_id")
    if last_event_id:
        return last_event_id

    return None


# FastAPI 路由装饰器
def sse_endpoint(
    domain: str,
    event_bus: Optional[EventBus] = None,
    config: Optional[SSEConfig] = None
):
    """
    SSE Endpoint 装饰器

    用法:
        @app.get("/stream/{session_id}")
        @sse_endpoint(domain="training")
        async def training_stream(request: Request, session_id: str):
            pass
    """
    def decorator(func):
        async def wrapper(request: Request, session_id: str, *args, **kwargs):
            last_event_id = get_last_event_id_from_request(request)

            # 调用原始函数获取 event_queue (如果需要)
            result = await func(request, session_id, *args, **kwargs)
            event_queue = result if isinstance(result, asyncio.Queue) else None

            return create_sse_response(
                session_id=session_id,
                domain=domain,
                request=request,
                event_bus=event_bus,
                config=config,
                last_event_id=last_event_id,
                event_queue=event_queue
            )

        return wrapper

    return decorator


# 便捷函数: 发布 SSE 事件
def publish_sse_event(
    session_id: str,
    event_type: str,
    payload: Dict[str, Any],
    domain: str = "system",
    event_bus: Optional[EventBus] = None
) -> SSEEnvelope:
    """
    发布 SSE 事件

    Args:
        session_id: 会话 ID
        event_type: 事件类型
        payload: 事件负载
        domain: 事件域
        event_bus: 事件总线实例

    Returns:
        创建的 SSEEnvelope 实例
    """
    bus = event_bus or get_event_bus()

    # 发布到 event bus
    event = bus.publish(session_id, event_type, payload)

    # 创建 envelope
    return SSEEnvelope.from_event(event, domain)
