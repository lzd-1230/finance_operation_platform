"""
Streaming 模块 - 统一事件总线基座

提供跨模块可复用的实时事件发布与缓冲能力。

模块组成:
- event_bus: 事件总线 (发布订阅、环形缓冲、事件序号、replay)
- aggregator: 数据聚合器 (平衡档批处理)
- session_registry: 会话注册表 (生命周期管理、健康状态)
- sse_endpoint: SSE 端点 (统一 envelope、heartbeat、Last-Event-ID 续传)
- ipc: 跨进程通信 (UDP 回环、文件降级、子进程事件注入)
"""

from .event_bus import (
    Event,
    EventSubscription,
    RingBuffer,
    EventBus,
    get_event_bus,
    set_event_bus
)

from .aggregator import (
    FlushTrigger,
    AggregatorConfig,
    Chunk,
    Aggregator,
    AsyncAggregator,
    get_aggregator,
    set_aggregator
)

from .session_registry import (
    SessionStatus,
    HealthStatus,
    SessionMetadata,
    Session,
    HealthCheckConfig,
    SessionRegistry,
    get_session_registry,
    set_session_registry
)

from .sse_endpoint import (
    EventDomain,
    EventType,
    SSEEnvelope,
    SSEConfig,
    SSEEventGenerator,
    sse_event_stream,
    sse_stream_with_replay,
    create_sse_response,
    get_last_event_id_from_request,
    publish_sse_event,
    parse_last_event_id,
    sse_endpoint
)

from .ipc import (
    IPCEventType,
    IPCMessage,
    IPCConfig,
    IPCError,
    UDPConnectionError,
    IPCSender,
    IPCReceiver,
    IPCBridge,
    initialize_ipc,
    shutdown_ipc,
    send_ipc_event
)

__all__ = [
    # event_bus
    "Event",
    "EventSubscription",
    "RingBuffer",
    "EventBus",
    "get_event_bus",
    "set_event_bus",
    # aggregator
    "FlushTrigger",
    "AggregatorConfig",
    "Chunk",
    "Aggregator",
    "AsyncAggregator",
    "get_aggregator",
    "set_aggregator",
    # session_registry
    "SessionStatus",
    "HealthStatus",
    "SessionMetadata",
    "Session",
    "HealthCheckConfig",
    "SessionRegistry",
    "get_session_registry",
    "set_session_registry",
    # sse_endpoint
    "EventDomain",
    "EventType",
    "SSEEnvelope",
    "SSEConfig",
    "SSEEventGenerator",
    "sse_event_stream",
    "sse_stream_with_replay",
    "create_sse_response",
    "get_last_event_id_from_request",
    "publish_sse_event",
    "parse_last_event_id",
    "sse_endpoint",
    # ipc
    "IPCEventType",
    "IPCMessage",
    "IPCConfig",
    "IPCError",
    "UDPConnectionError",
    "IPCSender",
    "IPCReceiver",
    "IPCBridge",
    "initialize_ipc",
    "shutdown_ipc",
    "send_ipc_event",
]
