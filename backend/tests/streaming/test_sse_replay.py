"""
SSE Replay 单元测试

测试目标:
1. 验证事件重放功能
2. 验证 Last-Event-ID 续传
3. 验证 since_event_id query 参数
"""

import os
import sys
import time
import asyncio
import json
from unittest.mock import Mock, MagicMock, AsyncMock

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from streaming.event_bus import EventBus, Event
from streaming.sse_endpoint import (
    SSEEnvelope,
    SSEConfig,
    SSEEventGenerator,
    parse_last_event_id,
    sse_stream_with_replay,
    create_sse_response,
    get_last_event_id_from_request,
    publish_sse_event
)


def test_replay_from_last_event_id():
    """测试从 Last-Event-ID 重放"""
    print("\n" + "=" * 60)
    print("测试: 从 Last-Event-ID 重放")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 发布一些事件
    for i in range(5):
        bus.publish("test-session", "progress", {"step": i})

    # 检查事件是否正确存储
    all_events = bus.get_events("test-session")
    print(f"存储的事件数: {len(all_events)}")
    print(f"事件序列号: {[e.sequence for e in all_events]}")

    # 模拟 Last-Event-ID 为 session:2
    envelopes = generator.replay_from_last_event_id("test-session:2")

    print(f"从序号2重放的事件数: {len(envelopes)}")
    print(f"重放的事件 ID: {[e.event_id for e in envelopes]}")

    # 应该重放序号 3, 4 的事件 (从 2+1 开始)
    assert len(envelopes) == 2, f"Expected 2 envelopes, got {len(envelopes)}"
    assert envelopes[0].event_id == "test-session:3", f"First envelope should be seq 3, got {envelopes[0].event_id}"
    assert envelopes[1].event_id == "test-session:4", f"Second envelope should be seq 4, got {envelopes[1].event_id}"

    print("[PASS] 从 Last-Event-ID 重放测试通过")
    return True


def test_replay_from_beginning():
    """测试从头开始重放"""
    print("\n" + "=" * 60)
    print("测试: 从头开始重放")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 发布一些事件
    for i in range(3):
        bus.publish("test-session", "progress", {"step": i})

    # 使用序号 -1 (或从 0 开始重放)
    envelopes = generator.replay_from_last_event_id("test-session:-1")

    print(f"从头重放的事件数: {len(envelopes)}")

    # 应该重放所有事件
    assert len(envelopes) == 3

    print("[PASS] 从头开始重放测试通过")
    return True


def test_replay_empty_session():
    """测试空会话重放"""
    print("\n" + "=" * 60)
    print("测试: 空会话重放")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="empty-session",
        domain="training",
        event_bus=bus
    )

    # 不发布任何事件
    envelopes = generator.replay_from_last_event_id("empty-session:0")

    print(f"空会话重放事件数: {len(envelopes)}")
    assert len(envelopes) == 0

    print("[PASS] 空会话重放测试通过")
    return True


def test_replay_invalid_event_id():
    """测试无效 Event ID 重放"""
    print("\n" + "=" * 60)
    print("测试: 无效 Event ID 重放")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 发布一些事件
    for i in range(3):
        bus.publish("test-session", "progress", {"step": i})

    # 使用无效格式
    envelopes = generator.replay_from_last_event_id("invalid-format")
    print(f"无效格式重放结果: {envelopes}")
    assert len(envelopes) == 0

    # 使用不存在的会话
    envelopes = generator.replay_from_last_event_id("nonexistent:0")
    print(f"不存在会话重放结果: {envelopes}")
    assert len(envelopes) == 0

    print("[PASS] 无效 Event ID 重放测试通过")
    return True


def test_replay_batch_size_limit():
    """测试重放批次大小限制"""
    print("\n" + "=" * 60)
    print("测试: 重放批次大小限制")
    print("=" * 60)

    bus = EventBus()
    config = SSEConfig(replay_batch_size=3)  # 限制为3
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus,
        config=config
    )

    # 发布10个事件
    for i in range(10):
        bus.publish("test-session", "progress", {"step": i})

    # 重放应该被限制为3个
    envelopes = generator.replay_from_last_event_id("test-session:0")

    print(f"请求数: 10, 批次限制: 3, 实际重放: {len(envelopes)}")
    assert len(envelopes) == 3

    print("[PASS] 重放批次大小限制测试通过")
    return True


def test_get_last_event_id_from_header():
    """测试从 Header 获取 Last-Event-ID"""
    print("\n" + "=" * 60)
    print("测试: 从 Header 获取 Last-Event-ID")
    print("=" * 60)

    # Mock request with header
    mock_request = Mock()
    mock_request.headers = {"Last-Event-ID": "session1:10"}
    mock_request.query_params = {}

    last_event_id = get_last_event_id_from_request(mock_request)
    print(f"从 Header 获取: {last_event_id}")
    assert last_event_id == "session1:10"

    print("[PASS] 从 Header 获取 Last-Event-ID 测试通过")
    return True


def test_get_last_event_id_from_query():
    """测试从 Query 参数获取 Last-Event-ID"""
    print("\n" + "=" * 60)
    print("测试: 从 Query 参数获取 Last-Event-ID")
    print("=" * 60)

    # Mock request with query param but no header
    mock_request = Mock()
    mock_request.headers = {}
    mock_request.query_params = {"since_event_id": "session1:5"}

    last_event_id = get_last_event_id_from_request(mock_request)
    print(f"从 Query 获取: {last_event_id}")
    assert last_event_id == "session1:5"

    print("[PASS] 从 Query 参数获取 Last-Event-ID 测试通过")
    return True


def test_header_priority_over_query():
    """测试 Header 优先级高于 Query"""
    print("\n" + "=" * 60)
    print("测试: Header 优先级高于 Query")
    print("=" * 60)

    # Mock request with both header and query
    mock_request = Mock()
    mock_request.headers = {"Last-Event-ID": "session1:10"}
    mock_request.query_params = {"since_event_id": "session1:5"}

    last_event_id = get_last_event_id_from_request(mock_request)
    print(f"Header 值: session1:10, Query 值: session1:5, 结果: {last_event_id}")
    assert last_event_id == "session1:10"  # Header 优先

    print("[PASS] Header 优先级测试通过")
    return True


def test_no_last_event_id():
    """测试无 Last-Event-ID 情况"""
    print("\n" + "=" * 60)
    print("测试: 无 Last-Event-ID 情况")
    print("=" * 60)

    # Mock request with no header or query
    mock_request = Mock()
    mock_request.headers = {}
    mock_request.query_params = {}

    last_event_id = get_last_event_id_from_request(mock_request)
    print(f"无 Last-Event-ID: {last_event_id}")
    assert last_event_id is None

    print("[PASS] 无 Last-Event-ID 测试通过")
    return True


def test_replay_preserves_event_order():
    """测试重放保持事件顺序"""
    print("\n" + "=" * 60)
    print("测试: 重放保持事件顺序")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 按顺序发布事件
    events_data = [
        {"step": 1, "phase": "init"},
        {"step": 2, "phase": "train"},
        {"step": 3, "phase": "eval"},
        {"step": 4, "phase": "done"}
    ]

    for data in events_data:
        bus.publish("test-session", "progress", data)

    # 重放所有事件
    envelopes = generator.replay_from_last_event_id("test-session:-1")

    # 验证顺序
    phases = [e.payload["phase"] for e in envelopes]
    print(f"重放顺序: {phases}")

    assert phases == ["init", "train", "eval", "done"]

    print("[PASS] 重放保持事件顺序测试通过")
    return True


def test_replay_with_different_domains():
    """测试不同域的事件重放"""
    print("\n" + "=" * 60)
    print("测试: 不同域的事件重放")
    print("=" * 60)

    bus = EventBus()

    # 创建不同域的生成器
    training_gen = SSEEventGenerator(
        session_id="session1",
        domain="training",
        event_bus=bus
    )

    backtest_gen = SSEEventGenerator(
        session_id="session1",
        domain="backtest",
        event_bus=bus
    )

    # 发布事件
    bus.publish("session1", "progress", {"source": "training"})

    # 两个生成器应该能重放相同的事件
    training_envelopes = training_gen.replay_from_last_event_id("session1:-1")
    backtest_envelopes = backtest_gen.replay_from_last_event_id("session1:-1")

    print(f"Training 域重放数: {len(training_envelopes)}")
    print(f"Backtest 域重放数: {len(backtest_envelopes)}")

    assert len(training_envelopes) == 1
    assert len(backtest_envelopes) == 1
    assert training_envelopes[0].domain == "training"
    assert backtest_envelopes[0].domain == "backtest"  # 域被生成器覆盖

    print("[PASS] 不同域的事件重放测试通过")
    return True


def test_replay_after_session_cleared():
    """测试会话清除后重放"""
    print("\n" + "=" * 60)
    print("测试: 会话清除后重放")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 发布事件
    bus.publish("test-session", "progress", {"step": 1})

    # 清除会话
    bus.clear_session("test-session")

    # 重放应该返回空
    envelopes = generator.replay_from_last_event_id("test-session:0")
    print(f"清除后重放事件数: {len(envelopes)}")
    assert len(envelopes) == 0

    print("[PASS] 会话清除后重放测试通过")
    return True


def test_concurrent_session_replay():
    """测试并发会话重放"""
    print("\n" + "=" * 60)
    print("测试: 并发会话重放")
    print("=" * 60)

    bus = EventBus()

    # 创建多个会话
    sessions = ["session1", "session2", "session3"]
    generators = {}

    for session_id in sessions:
        generators[session_id] = SSEEventGenerator(
            session_id=session_id,
            domain="training",
            event_bus=bus
        )
        # 每个会话发布不同数量的事件
        for i in range(int(session_id[-1])):
            bus.publish(session_id, "progress", {"step": i})

    # 验证每个会话独立重放
    for session_id in sessions:
        expected_count = int(session_id[-1])
        envelopes = generators[session_id].replay_from_last_event_id(f"{session_id}:-1")
        print(f"{session_id}: 预期 {expected_count}, 实际 {len(envelopes)}")
        assert len(envelopes) == expected_count

    print("[PASS] 并发会话重放测试通过")
    return True


def test_replay_event_id_format():
    """测试重放 Event ID 格式"""
    print("\n" + "=" * 60)
    print("测试: 重放 Event ID 格式")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="my-session-123",
        domain="training",
        event_bus=bus
    )

    # 发布事件
    for i in range(3):
        bus.publish("my-session-123", "progress", {"step": i})

    # 重放
    envelopes = generator.replay_from_last_event_id("my-session-123:-1")

    # 验证 ID 格式
    for i, envelope in enumerate(envelopes):
        expected_id = f"my-session-123:{i}"
        print(f"Envelope {i}: {envelope.event_id}, 预期: {expected_id}")
        assert envelope.event_id == expected_id

    print("[PASS] 重放 Event ID 格式测试通过")
    return True


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("SSE Replay 单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("从 Last-Event-ID 重放", test_replay_from_last_event_id()))
    results.append(("从头开始重放", test_replay_from_beginning()))
    results.append(("空会话重放", test_replay_empty_session()))
    results.append(("无效 Event ID 重放", test_replay_invalid_event_id()))
    results.append(("重放批次大小限制", test_replay_batch_size_limit()))
    results.append(("从 Header 获取 Last-Event-ID", test_get_last_event_id_from_header()))
    results.append(("从 Query 获取 Last-Event-ID", test_get_last_event_id_from_query()))
    results.append(("Header 优先级高于 Query", test_header_priority_over_query()))
    results.append(("无 Last-Event-ID 情况", test_no_last_event_id()))
    results.append(("重放保持事件顺序", test_replay_preserves_event_order()))
    results.append(("不同域的事件重放", test_replay_with_different_domains()))
    results.append(("会话清除后重放", test_replay_after_session_cleared()))
    results.append(("并发会话重放", test_concurrent_session_replay()))
    results.append(("重放 Event ID 格式", test_replay_event_id_format()))

    # 打印总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, result in results:
        if result:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1
        print(f"  {name}: {status}")

    print(f"\n通过率: {passed}/{passed + failed}")

    if failed > 0:
        print("\n存在失败的测试")
        return False
    else:
        print("\n所有测试通过")
        return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
