"""
Training Stream 集成测试

验证 Training SSE 功能:
1. /api/training/stream/{session_id} 端点可以正常工作
2. Event Bus 事件发布和接收
3. 训练进度事件类型: init/progress/metric/completed/error
"""

import os
import sys
import asyncio
import json

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_training_stream_endpoint_exists():
    """测试 Training Stream 端点存在"""
    print("\n" + "=" * 60)
    print("测试 1: Training Stream 端点存在")
    print("=" * 60)

    from api.routes.training import router

    # 查找 stream 端点
    stream_routes = [r for r in router.routes if hasattr(r, 'path') and '/stream/' in r.path]

    assert len(stream_routes) > 0, "Training stream endpoint not found"

    # 验证端点路径
    route = stream_routes[0]
    assert '/stream/{session_id}' in route.path, f"Unexpected path: {route.path}"

    print(f"✓ Training SSE 端点已注册: {route.path}")


def test_training_event_types():
    """测试训练事件类型"""
    print("\n" + "=" * 60)
    print("测试 2: 训练事件类型")
    print("=" * 60)

    from streaming.sse_endpoint import EventDomain, EventType

    # Training 域
    assert EventDomain.TRAINING.value == "training"
    print(f"✓ EventDomain.TRAINING = {EventDomain.TRAINING.value}")

    # 训练事件类型 - 验证存在
    event_types = ["started", "progress", "completed", "error"]
    for et in event_types:
        assert hasattr(EventType, et.upper()), f"EventType.{et.upper()} not found"

    print(f"✓ 支持的训练事件类型: {event_types}")


def test_gateway_publish_progress_event():
    """测试 Gateway 发布进度事件"""
    print("\n" + "=" * 60)
    print("测试 3: Gateway 发布进度事件")
    print("=" * 60)

    from streaming.event_bus import EventBus, get_event_bus

    # 使用全局 event bus (不是测试专用的)
    event_bus = get_event_bus()

    from training.gateway import TrainingGateway
    gateway = TrainingGateway()

    # 发布进度事件
    session_id = "test_progress_session_integration"
    progress_data = {
        "session_id": session_id,
        "status": "running",
        "current_episode": 5,
        "current_step": 1000,
        "total_steps": 10000,
        "total_reward": 125.5,
        "progress_percent": 10.0
    }

    gateway._publish_event_to_bus(session_id, "progress", progress_data)

    # 验证事件已发布
    events = event_bus.get_events(session_id, event_type="progress")
    assert len(events) > 0, "Progress event not published"

    event = events[-1]  # Get the last event
    assert event.session_id == session_id
    assert event.data["current_step"] == 1000

    print(f"✓ Gateway 成功发布 progress 事件")
    print(f"  - Session: {event.session_id}")
    print(f"  - Step: {event.data['current_step']}")

    # Cleanup
    event_bus.clear_session(session_id)


def test_gateway_publish_completed_event():
    """测试 Gateway 发布完成事件"""
    print("\n" + "=" * 60)
    print("测试 4: Gateway 发布完成事件")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    from training.gateway import TrainingGateway
    gateway = TrainingGateway()

    # 发布完成事件
    session_id = "test_completed_session_integration"
    completed_data = {
        "session_id": session_id,
        "status": "completed",
        "current_episode": 100,
        "current_step": 10000,
        "total_steps": 10000,
        "total_reward": 1580.2,
        "elapsed_time": 3600.0
    }

    gateway._publish_event_to_bus(session_id, "completed", completed_data)

    # 验证事件已发布
    events = event_bus.get_events(session_id, event_type="completed")
    assert len(events) > 0, "Completed event not published"

    print(f"✓ Gateway 成功发布 completed 事件")

    # Cleanup
    event_bus.clear_session(session_id)


def test_gateway_publish_error_event():
    """测试 Gateway 发布错误事件"""
    print("\n" + "=" * 60)
    print("测试 5: Gateway 发布错误事件")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    from training.gateway import TrainingGateway
    gateway = TrainingGateway()

    # 发布错误事件
    session_id = "test_error_session_integration"
    error_data = {
        "session_id": session_id,
        "status": "failed",
        "error_message": "Training process crashed: out of memory"
    }

    gateway._publish_event_to_bus(session_id, "error", error_data)

    # 验证事件已发布
    events = event_bus.get_events(session_id, event_type="error")
    assert len(events) > 0, "Error event not published"

    event = events[-1]
    assert "out of memory" in event.data["error_message"]

    print(f"✓ Gateway 成功发布 error 事件")
    print(f"  - Error: {event.data['error_message']}")

    # Cleanup
    event_bus.clear_session(session_id)


def test_sse_url_in_start_response():
    """测试 start_training 响应中包含 SSE URL"""
    print("\n" + "=" * 60)
    print("测试 6: SSE URL 在启动响应中")
    print("=" * 60)

    # 这个测试检查代码是否正确
    # 我们通过检查 training.py 的返回字典来验证

    import inspect
    from api.routes import training

    # 获取 start_training 函数的源代码
    source = inspect.getsource(training.start_training)

    # 验证 SSE URL 在返回中
    assert 'sse_url' in source, "SSE URL not included in response"

    print(f"✓ start_training 响应包含 sse_url 字段")


if __name__ == '__main__':
    print("=" * 60)
    print("Training Stream 集成测试")
    print("=" * 60)

    test_training_stream_endpoint_exists()
    test_training_event_types()
    test_gateway_publish_progress_event()
    test_gateway_publish_completed_event()
    test_gateway_publish_error_event()
    test_sse_url_in_start_response()

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
