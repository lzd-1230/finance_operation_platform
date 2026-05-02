"""
SSE Streaming 模块端到端验证脚本

测试内容:
1. EventBus - 会话级发布订阅、环形缓冲、事件序号与 replay
2. Aggregator - chunk 触发与时间触发批处理
3. SessionRegistry - 会话生命周期管理
4. SSE Endpoint - 统一事件格式与重放
"""

import sys
import os
import time

# Get backend directory
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

try:
    import requests
except ImportError:
    print("请安装 requests: pip install requests")
    sys.exit(1)

# Use relative imports from backend
from streaming.event_bus import EventBus, get_event_bus
from streaming.aggregator import Aggregator, AggregatorConfig, FlushTrigger
from streaming.session_registry import SessionRegistry, SessionStatus, HealthStatus
from streaming.sse_endpoint import SSEEnvelope, SSEConfig, EventDomain, EventType


def test_event_bus():
    """测试 EventBus 功能"""
    print("\n" + "="*60)
    print("测试 1: EventBus - 会话级发布订阅")
    print("="*60)

    bus = EventBus(buffer_size=100)
    received_events = []

    def callback(event):
        received_events.append(event)

    # 订阅
    bus.subscribe("test-session", ["progress", "complete"], callback)

    # 发布事件
    e1 = bus.publish("test-session", "progress", {"step": 1})
    e2 = bus.publish("test-session", "progress", {"step": 2})
    e3 = bus.publish("test-session", "complete", {"status": "done"})

    print(f"✓ 发布了 3 个事件")
    print(f"✓ 事件序号: {e1.sequence}, {e2.sequence}, {e3.sequence}")
    print(f"✓ 接收到 {len(received_events)} 个事件")

    # 测试环形缓冲
    print("\n测试 1.2: 环形缓冲与 replay")
    events = bus.replay("test-session", from_sequence=1)
    print(f"✓ 从序号 1 重放: {len(events)} 个事件")

    assert len(received_events) == 3, "应该接收到 3 个事件"
    assert len(events) == 2, "重放应该返回 2 个事件"

    print("\n[PASS] EventBus 测试通过")
    return True


def test_aggregator():
    """测试 Aggregator 功能"""
    print("\n" + "="*60)
    print("测试 2: Aggregator - 平衡档批处理")
    print("="*60)

    config = AggregatorConfig(
        chunk_size=3,
        flush_interval_ms=100,
        trigger_mode=FlushTrigger.CHUNK_COUNT
    )

    aggregator = Aggregator(config)
    flushed_data = []

    def callback(session_id, data_list):
        flushed_data.append((session_id, list(data_list)))

    aggregator.add_flush_callback(callback)

    # 添加数据
    aggregator.add("test-session", "data1")
    aggregator.add("test-session", "data2")

    print(f"✓ 添加了 2 个数据，缓冲区大小: {aggregator.get_buffer_size('test-session')}")

    # 达到阈值触发
    aggregator.add("test-session", "data3")

    print(f"✓ 添加第 3 个数据，触发刷新")
    print(f"✓ 刷新回调调用次数: {len(flushed_data)}")
    print(f"✓ 刷新数据量: {len(flushed_data[0][1])}")

    assert len(flushed_data) == 1, "应该触发一次刷新"
    assert len(flushed_data[0][1]) == 3, "应该刷新 3 条数据"

    print("\n[PASS] Aggregator 测试通过")
    return True


def test_session_registry():
    """测试 SessionRegistry 功能"""
    print("\n" + "="*60)
    print("测试 3: SessionRegistry - 会话生命周期管理")
    print("="*60)

    registry = SessionRegistry()

    # 创建会话
    session = registry.create_session(
        session_type="training",
        session_id="test-session-001"
    )

    print(f"✓ 创建会话: {session.session_id}")
    print(f"✓ 初始状态: {session.status.value}")

    # 更新状态
    registry.update_status("test-session-001", SessionStatus.RUNNING)
    session = registry.get("test-session-001")

    print(f"✓ 更新状态为: {session.status.value}")
    print(f"✓ 健康状态: {session.health.value}")

    # 发送心跳
    registry.heartbeat("test-session-001")
    session = registry.get("test-session-001")

    print(f"✓ 发送心跳，最后心跳时间: {session.last_heartbeat}")

    # 更新进度
    registry.update_progress("test-session-001", 0.5)
    session = registry.get("test-session-001")

    print(f"✓ 更新进度: {session.progress}")

    assert session.status == SessionStatus.RUNNING, "状态应该是 RUNNING"
    assert session.progress == 0.5, "进度应该是 0.5"

    print("\n[PASS] SessionRegistry 测试通过")
    return True


def test_sse_endpoint_api():
    """测试 SSE Endpoint API"""
    print("\n" + "="*60)
    print("测试 4: SSE Endpoint - API 端点测试")
    print("="*60)

    base_url = "http://localhost:8000/api/sse"

    # 测试 1: 列出会话
    try:
        response = requests.get(f"{base_url}/sessions", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ GET /api/sse/sessions - 状态: {response.status_code}")
            print(f"  会话数量: {data.get('count', 0)}")
        else:
            print(f"⚠ GET /api/sse/sessions - 状态: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ 无法连接到 API: {e}")
        return False

    # 测试 2: 发布事件
    try:
        event_data = {
            "session_id": "test-session-001",
            "event_type": "progress",
            "payload": {"step": 1, "value": 0.5},
            "domain": "test"
        }
        response = requests.post(
            f"{base_url}/publish",
            json=event_data,
            timeout=5
        )
        if response.status_code == 200:
            data = response.json()
            print(f"✓ POST /api/sse/publish - 状态: {response.status_code}")
            print(f"  事件 ID: {data.get('event_id')}")
            print(f"  时间戳: {data.get('ts')}")
        else:
            print(f"⚠ POST /api/sse/publish - 状态: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ 发布事件失败: {e}")
        return False

    # 测试 3: 获取会话事件
    try:
        response = requests.get(
            f"{base_url}/events/test-session-001",
            timeout=5
        )
        if response.status_code == 200:
            data = response.json()
            print(f"✓ GET /api/sse/events/test-session-001 - 状态: {response.status_code}")
            print(f"  事件数量: {data.get('count', 0)}")
        else:
            print(f"⚠ GET /api/sse/events/test-session-001 - 状态: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ 获取事件失败: {e}")
        return False

    print("\n[PASS] SSE Endpoint API 测试通过")
    return True


def test_sse_envelope():
    """测试 SSE Envelope 格式"""
    print("\n" + "="*60)
    print("测试 5: SSE Envelope - 统一事件格式")
    print("="*60)

    from streaming.event_bus import Event

    # 创建测试事件
    event = Event(
        session_id="test-session",
        event_type="progress",
        data={"step": 1, "value": 0.5},
        sequence=0
    )

    # 创建 envelope
    envelope = SSEEnvelope.from_event(event, domain=EventDomain.TRAINING.value)

    print(f"✓ Event ID: {envelope.event_id}")
    print(f"✓ Domain: {envelope.domain}")
    print(f"✓ Type: {envelope.type}")
    print(f"✓ Session ID: {envelope.session_id}")
    print(f"✓ Timestamp: {envelope.ts}")
    print(f"✓ Payload: {envelope.payload}")

    # 序列化
    json_str = envelope.to_json()
    print(f"✓ JSON 长度: {len(json_str)} bytes")

    assert envelope.event_id == "test-session:0", "Event ID 格式错误"
    assert envelope.domain == EventDomain.TRAINING.value, "Domain 错误"

    print("\n[PASS] SSE Envelope 测试通过")
    return True


def main():
    """运行所有测试"""
    print("="*60)
    print("SSE Streaming 模块端到端验证")
    print("="*60)

    results = []

    # 运行单元测试
    results.append(("EventBus", test_event_bus()))
    results.append(("Aggregator", test_aggregator()))
    results.append(("SessionRegistry", test_session_registry()))
    results.append(("SSE Envelope", test_sse_envelope()))

    # 运行 API 测试
    print("\n" + "="*60)
    print("API 端点测试（需要后端服务运行）")
    print("="*60)
    results.append(("SSE Endpoint API", test_sse_endpoint_api()))

    # 打印总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)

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

    print(f"\n通过率: {passed}/{len(results)}")

    if failed > 0:
        print("\n⚠ 存在失败的测试")
        return 1
    else:
        print("\n✓ 所有测试通过")
        return 0


if __name__ == "__main__":
    exit(main())
