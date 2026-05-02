"""
SSE Endpoint 单元测试

测试目标:
1. 验证 SSEEnvelope 格式
2. 验证 SSEEventGenerator 功能
3. 验证 heartbeat 机制
4. 验证 Last-Event-ID 解析
"""

import os
import sys
import time
import asyncio
import json

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from streaming.event_bus import EventBus, Event
from streaming.sse_endpoint import (
    SSEEnvelope,
    SSEConfig,
    SSEEventGenerator,
    EventDomain,
    EventType,
    parse_last_event_id,
    publish_sse_event,
    get_last_event_id_from_request
)


def test_sse_envelope_creation():
    """测试 SSE Envelope 创建"""
    print("\n" + "=" * 60)
    print("测试: SSE Envelope 创建")
    print("=" * 60)

    envelope = SSEEnvelope(
        event_id="session1:1",
        domain="training",
        type="progress",
        session_id="session1",
        ts=int(time.time() * 1000),
        payload={"step": 1, "value": 0.5}
    )

    print(f"Envelope ID: {envelope.event_id}")
    print(f"Envelope Domain: {envelope.domain}")
    print(f"Envelope Type: {envelope.type}")
    print(f"Envelope Session ID: {envelope.session_id}")
    print(f"Envelope Timestamp: {envelope.ts}")
    print(f"Envelope Payload: {envelope.payload}")

    # 测试 to_dict
    env_dict = envelope.to_dict()
    assert env_dict["event_id"] == "session1:1"
    assert env_dict["domain"] == "training"
    assert env_dict["type"] == "progress"
    assert env_dict["session_id"] == "session1"
    assert env_dict["payload"]["step"] == 1

    # 测试 to_json
    env_json = envelope.to_json()
    parsed = json.loads(env_json)
    assert parsed["event_id"] == "session1:1"

    print("[PASS] SSE Envelope 创建测试通过")
    return True


def test_envelope_from_event():
    """测试从 Event 创建 Envelope"""
    print("\n" + "=" * 60)
    print("测试: 从 Event 创建 Envelope")
    print("=" * 60)

    event = Event(
        session_id="test-session",
        event_type="progress",
        data={"episode": 1, "reward": 100.0},
        timestamp=time.time(),
        sequence=5
    )

    envelope = SSEEnvelope.from_event(event, domain="training")

    print(f"原始事件序列: {event.sequence}")
    print(f"Envelope ID: {envelope.event_id}")
    print(f"Envelope Domain: {envelope.domain}")

    assert envelope.event_id == f"test-session:5"
    assert envelope.domain == "training"
    assert envelope.type == "progress"
    assert envelope.session_id == "test-session"
    assert envelope.payload["episode"] == 1

    print("[PASS] 从 Event 创建 Envelope 测试通过")
    return True


def test_sse_config():
    """测试 SSE 配置"""
    print("\n" + "=" * 60)
    print("测试: SSE 配置")
    print("=" * 60)

    # 默认配置
    default_config = SSEConfig()
    print(f"默认心跳间隔: {default_config.heartbeat_interval}秒")
    print(f"默认发送超时: {default_config.send_timeout}秒")
    print(f"默认重放批次大小: {default_config.replay_batch_size}")

    assert default_config.heartbeat_interval == 15
    assert default_config.send_timeout == 30
    assert default_config.replay_batch_size == 100

    # 自定义配置
    custom_config = SSEConfig(
        heartbeat_interval=30,
        send_timeout=60,
        replay_batch_size=50
    )
    assert custom_config.heartbeat_interval == 30
    assert custom_config.send_timeout == 60
    assert custom_config.replay_batch_size == 50

    print("[PASS] SSE 配置测试通过")
    return True


def test_sse_event_generator():
    """测试 SSE 事件生成器"""
    print("\n" + "=" * 60)
    print("测试: SSE 事件生成器")
    print("=" * 60)

    bus = EventBus()
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus
    )

    # 测试创建 envelope
    envelope = generator.create_envelope(
        event_type="progress",
        payload={"step": 1}
    )

    print(f"生成的 Envelope ID: {envelope.event_id}")
    print(f"生成的 Envelope Type: {envelope.type}")

    assert envelope.session_id == "test-session"
    assert envelope.domain == "training"
    assert envelope.type == "progress"
    assert envelope.payload["step"] == 1

    print("[PASS] SSE 事件生成器测试通过")
    return True


def test_heartbeat():
    """测试心跳机制"""
    print("\n" + "=" * 60)
    print("测试: 心跳机制")
    print("=" * 60)

    bus = EventBus()
    config = SSEConfig(heartbeat_interval=1)  # 1秒心跳
    generator = SSEEventGenerator(
        session_id="test-session",
        domain="training",
        event_bus=bus,
        config=config
    )

    # 初始状态不应该发送心跳
    assert not generator.should_send_heartbeat(), "初始状态不应该发送心跳"

    # 标记心跳已发送
    generator.mark_heartbeat_sent()

    # 立即检查不应该发送
    assert not generator.should_send_heartbeat(), "刚发送心跳后不应该再次发送"

    # 等待超过心跳间隔
    time.sleep(1.1)
    assert generator.should_send_heartbeat(), "超过心跳间隔应该发送心跳"

    # 测试心跳 envelope
    heartbeat = generator.create_heartbeat()
    print(f"心跳 Envelope ID: {heartbeat.event_id}")
    print(f"心跳 Envelope Type: {heartbeat.type}")

    assert heartbeat.type == EventType.HEARTBEAT.value
    assert heartbeat.domain == EventDomain.SYSTEM.value
    assert "interval" in heartbeat.payload

    print("[PASS] 心跳机制测试通过")
    return True


def test_parse_last_event_id():
    """测试 Last-Event-ID 解析"""
    print("\n" + "=" * 60)
    print("测试: Last-Event-ID 解析")
    print("=" * 60)

    # 有效格式
    result = parse_last_event_id("session1:5")
    print(f"解析 'session1:5': {result}")
    assert result == ("session1", 5)

    result = parse_last_event_id("test-123:100")
    print(f"解析 'test-123:100': {result}")
    assert result == ("test-123", 100)

    # 无效格式
    result = parse_last_event_id("invalid")
    print(f"解析 'invalid': {result}")
    assert result is None

    result = parse_last_event_id("")
    print(f"解析空字符串: {result}")
    assert result is None

    result = parse_last_event_id("session:abc")
    print(f"解析 'session:abc': {result}")
    assert result is None

    print("[PASS] Last-Event-ID 解析测试通过")
    return True


def test_event_domain_and_type():
    """测试事件域和类型枚举"""
    print("\n" + "=" * 60)
    print("测试: 事件域和类型枚举")
    print("=" * 60)

    # 测试域
    assert EventDomain.TRAINING.value == "training"
    assert EventDomain.BACKTEST.value == "backtest"
    assert EventDomain.LLM.value == "llm"

    # 测试类型
    assert EventType.PROGRESS.value == "progress"
    assert EventType.HEARTBEAT.value == "heartbeat"
    assert EventType.ERROR.value == "error"

    print(f"所有事件域: {[d.value for d in EventDomain]}")
    print(f"部分事件类型: {[t.value for t in [EventType.PROGRESS, EventType.HEARTBEAT, EventType.ERROR]]}")

    print("[PASS] 事件域和类型枚举测试通过")
    return True


def test_publish_sse_event():
    """测试发布 SSE 事件"""
    print("\n" + "=" * 60)
    print("测试: 发布 SSE 事件")
    print("=" * 60)

    bus = EventBus()
    envelope = publish_sse_event(
        session_id="test-session",
        event_type="progress",
        payload={"episode": 1, "reward": 50.0},
        domain="training",
        event_bus=bus
    )

    print(f"发布的 Envelope ID: {envelope.event_id}")
    print(f"发布的 Envelope Type: {envelope.type}")
    print(f"发布的 Payload: {envelope.payload}")

    assert envelope.session_id == "test-session"
    assert envelope.domain == "training"
    assert envelope.type == "progress"
    assert envelope.payload["episode"] == 1
    assert envelope.payload["reward"] == 50.0

    # 验证事件已发布到 event bus
    events = bus.get_events("test-session")
    print(f"Event Bus 中的事件数: {len(events)}")
    assert len(events) == 1

    print("[PASS] 发布 SSE 事件测试通过")
    return True


def test_envelope_with_non_dict_payload():
    """测试非字典 payload"""
    print("\n" + "=" * 60)
    print("测试: 非字典 Payload")
    print("=" * 60)

    # 字符串数据
    event = Event(
        session_id="test",
        event_type="message",
        data="hello world",
        sequence=1
    )
    envelope = SSEEnvelope.from_event(event)
    print(f"字符串 payload: {envelope.payload}")
    assert envelope.payload == {"value": "hello world"}

    # 数值数据
    event2 = Event(
        session_id="test",
        event_type="value",
        data=42.5,
        sequence=2
    )
    envelope2 = SSEEnvelope.from_event(event2)
    print(f"数值 payload: {envelope2.payload}")
    assert envelope2.payload == {"value": 42.5}

    print("[PASS] 非字典 Payload 测试通过")
    return True


def test_envelope_json_serialization():
    """测试 JSON 序列化"""
    print("\n" + "=" * 60)
    print("测试: JSON 序列化")
    print("=" * 60)

    envelope = SSEEnvelope(
        event_id="session:1",
        domain="training",
        type="progress",
        session_id="session",
        ts=1234567890000,
        payload={
            "episode": 1,
            "reward": 100.5,
            "metrics": {"loss": 0.05, "accuracy": 0.95}
        }
    )

    json_str = envelope.to_json()
    print(f"JSON 字符串: {json_str}")

    # 解析验证
    parsed = json.loads(json_str)
    assert parsed["event_id"] == "session:1"
    assert parsed["ts"] == 1234567890000
    assert parsed["payload"]["metrics"]["loss"] == 0.05

    # 验证中文支持
    envelope_cn = SSEEnvelope(
        event_id="session:2",
        domain="training",
        type="message",
        session_id="session",
        ts=1234567890000,
        payload={"message": "训练完成"}
    )
    json_cn = envelope_cn.to_json()
    print(f"中文 JSON: {json_cn}")
    assert "训练完成" in json_cn

    print("[PASS] JSON 序列化测试通过")
    return True


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("SSE Endpoint 单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("SSE Envelope 创建", test_sse_envelope_creation()))
    results.append(("从 Event 创建 Envelope", test_envelope_from_event()))
    results.append(("SSE 配置", test_sse_config()))
    results.append(("SSE 事件生成器", test_sse_event_generator()))
    results.append(("心跳机制", test_heartbeat()))
    results.append(("Last-Event-ID 解析", test_parse_last_event_id()))
    results.append(("事件域和类型枚举", test_event_domain_and_type()))
    results.append(("发布 SSE 事件", test_publish_sse_event()))
    results.append(("非字典 Payload", test_envelope_with_non_dict_payload()))
    results.append(("JSON 序列化", test_envelope_json_serialization()))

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
