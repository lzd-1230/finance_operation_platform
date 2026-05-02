"""
Training SSE 集成测试

测试目标:
1. 验证 SSE 端点 /api/training/stream/{session_id} 可以正确创建
2. 验证 Event Bus 集成
3. 验证 training gateway 可以发布事件到 Event Bus
"""

import os
import sys
import asyncio
import json
import time
from pathlib import Path

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_sse_endpoint_route_exists():
    """测试 SSE 端点路由是否存在"""
    print("\n" + "=" * 60)
    print("测试: SSE 端点路由存在")
    print("=" * 60)

    # Import the training router and check if stream endpoint exists
    from api.routes import training

    # Check if the stream endpoint is defined
    routes = [r.path for r in training.router.routes]
    stream_routes = [r for r in routes if 'stream' in r]

    print(f"Training routes with 'stream': {stream_routes}")
    assert len(stream_routes) > 0, "SSE stream endpoint not found in training router"

    # Check for the specific pattern
    expected_pattern = "/stream/{session_id}"
    has_stream_endpoint = any(expected_pattern in r for r in routes)
    assert has_stream_endpoint, f"Expected SSE endpoint {expected_pattern} not found"

    print(f"[PASS] SSE endpoint {expected_pattern} found in training router")


def test_event_domain_import():
    """测试 EventDomain 可以正确导入"""
    print("\n" + "=" * 60)
    print("测试: EventDomain 导入")
    print("=" * 60)

    from streaming.sse_endpoint import EventDomain, EventType

    # Verify training domain exists
    assert hasattr(EventDomain, 'TRAINING'), "EventDomain.TRAINING not found"
    assert EventDomain.TRAINING.value == "training", f"Expected 'training', got {EventDomain.TRAINING.value}"

    print(f"[PASS] EventDomain.TRAINING = {EventDomain.TRAINING.value}")

    # Verify event types
    assert hasattr(EventType, 'STARTED'), "EventType.STARTED not found"
    assert hasattr(EventType, 'PROGRESS'), "EventType.PROGRESS not found"
    assert hasattr(EventType, 'COMPLETED'), "EventType.COMPLETED not found"
    assert hasattr(EventType, 'ERROR'), "EventType.ERROR not found"

    print(f"[PASS] EventType 包含: STARTED, PROGRESS, COMPLETED, ERROR")


def test_gateway_event_publish():
    """测试 Gateway 可以发布事件到 Event Bus"""
    print("\n" + "=" * 60)
    print("测试: Gateway Event Bus 集成")
    print("=" * 60)

    # Save original event bus
    from streaming.event_bus import get_event_bus, set_event_bus
    original_bus = get_event_bus()

    # Reset event bus for clean test
    from streaming.event_bus import EventBus
    test_bus = EventBus(buffer_size=100)
    set_event_bus(test_bus)

    # Import gateway
    from training.gateway import TrainingGateway

    # Create a fresh gateway instance for testing
    gateway = TrainingGateway()

    # Verify event bus is set
    assert gateway._event_bus is not None, "Event bus not set in gateway"
    print(f"[PASS] Gateway 绑定到 Event Bus")

    # Test publish event
    test_session_id = "test_sse_session_001"
    test_data = {
        "session_id": test_session_id,
        "status": "running",
        "current_step": 100,
        "total_steps": 1000,
        "progress_percent": 10.0
    }

    gateway._publish_event_to_bus(test_session_id, "progress", test_data)

    # Verify event was published
    events = test_bus.get_events(test_session_id)
    assert len(events) > 0, "No events published to event bus"

    # Find the progress event
    progress_events = [e for e in events if e.event_type == "progress"]
    assert len(progress_events) > 0, "Progress event not found"

    # Verify event data
    event = progress_events[0]
    assert event.session_id == test_session_id, f"Session ID mismatch"
    assert event.data["current_step"] == 100, "Step data mismatch"

    print(f"[PASS] Gateway 成功发布 progress 事件到 Event Bus")
    print(f"  - Session: {event.session_id}")
    print(f"  - Type: {event.event_type}")
    print(f"  - Data: {event.data}")

    # Restore original event bus
    set_event_bus(original_bus)


def test_gateway_subscribe_to_events():
    """测试 Gateway 订阅功能"""
    print("\n" + "=" * 60)
    print("测试: Gateway 事件订阅")
    print("=" * 60)

    # Save original event bus
    from streaming.event_bus import get_event_bus, set_event_bus
    original_bus = get_event_bus()

    from streaming.event_bus import EventBus

    # Reset event bus for clean test
    test_bus = EventBus(buffer_size=100)
    set_event_bus(test_bus)

    from training.gateway import TrainingGateway

    # Create a fresh gateway instance
    gateway = TrainingGateway()

    # Create event queue
    session_id = "test_subscribe_session"
    event_queue = asyncio.Queue()

    # Subscribe to events
    async def test_subscribe():
        await gateway.subscribe_to_events(session_id, event_queue)
        return session_id in gateway._event_queues

    result = asyncio.run(test_subscribe())
    assert result, "Failed to subscribe to events"

    print(f"[PASS] Gateway 成功订阅事件")
    print(f"  - Session: {session_id}")

    # Restore original event bus
    set_event_bus(original_bus)


def test_publish_sse_event():
    """测试 publish_sse_event 函数"""
    print("\n" + "=" * 60)
    print("测试: publish_sse_event 函数")
    print("=" * 60)

    # Save original event bus
    from streaming.event_bus import get_event_bus, set_event_bus
    original_bus = get_event_bus()

    from streaming.event_bus import EventBus

    # Reset event bus
    test_bus = EventBus(buffer_size=100)
    set_event_bus(test_bus)

    from streaming.sse_endpoint import publish_sse_event, EventDomain

    session_id = "test_publish_session"
    payload = {
        "session_id": session_id,
        "status": "started",
        "config": {"stock_code": "600019", "env_name": "test"}
    }

    # Publish init event
    envelope = publish_sse_event(
        session_id=session_id,
        event_type="init",
        payload=payload,
        domain=EventDomain.TRAINING.value
    )

    # Verify
    assert envelope.event_id.startswith(session_id), "Event ID format incorrect"
    assert envelope.domain == "training", f"Domain incorrect: {envelope.domain}"
    assert envelope.type == "init", f"Type incorrect: {envelope.type}"

    # Verify event is in bus
    events = test_bus.get_events(session_id, event_type="init")
    assert len(events) > 0, "Event not found in event bus"

    print(f"[PASS] publish_sse_event 成功")
    print(f"  - Event ID: {envelope.event_id}")
    print(f"  - Domain: {envelope.domain}")
    print(f"  - Type: {envelope.type}")

    # Restore original event bus
    set_event_bus(original_bus)


def test_deprecated_websocket_marker():
    """测试 WebSocket 端点已移除（SSE 迁移完成）"""
    print("\n" + "=" * 60)
    print("测试: WebSocket 端点已移除")
    print("=" * 60)

    from api.routes import training

    routes = [r for r in training.router.routes]
    ws_routes = [r for r in routes if hasattr(r, 'path') and '/ws/' in r.path]

    # WebSocket 端点已移除，迁移到 SSE
    assert len(ws_routes) == 0, "WebSocket endpoint should be removed after SSE migration"

    print("[PASS] WebSocket endpoint removed (SSE migration complete)")

    # Check SSE endpoint exists
    sse_routes = [r for r in routes if hasattr(r, 'path') and '/stream/' in r.path]
    assert len(sse_routes) > 0, "SSE stream endpoint not found"

    print(f"[PASS] SSE endpoint available (recommended)")
    print(f"  - Route: {sse_routes[0].path}")


if __name__ == '__main__':
    print("=" * 60)
    print("Training SSE 集成测试")
    print("=" * 60)

    test_sse_endpoint_route_exists()
    test_event_domain_import()
    test_gateway_event_publish()
    test_gateway_subscribe_to_events()
    test_publish_sse_event()
    test_deprecated_websocket_marker()

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
