"""
事件总线单元测试

测试目标:
1. 验证会话级发布订阅功能
2. 验证环形缓冲功能
3. 验证事件序号功能
4. 验证 replay 功能
"""

import os
import sys
import time

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from streaming.event_bus import Event, EventBus, RingBuffer


def test_ring_buffer():
    """测试环形缓冲区"""
    print("\n" + "=" * 60)
    print("测试: 环形缓冲区")
    print("=" * 60)

    # 创建小缓冲区
    buffer = RingBuffer(max_size=3)

    # 添加元素
    buffer.append(Event("s1", "type1", "data1", sequence=1))
    buffer.append(Event("s1", "type2", "data2", sequence=2))
    buffer.append(Event("s1", "type3", "data3", sequence=3))

    print(f"添加3个元素后，大小: {len(buffer)}")
    assert len(buffer) == 3, "应该有3个元素"

    # 超过容量，自动丢弃最旧的
    buffer.append(Event("s1", "type4", "data4", sequence=4))

    print(f"添加第4个元素后，大小: {len(buffer)}")
    assert len(buffer) == 3, "超过容量应该丢弃最旧的"

    # 验证保留的是最新的
    events = buffer.get_all()
    sequences = [e.sequence for e in events]
    print(f"保留的事件序号: {sequences}")
    assert 4 in sequences, "应该保留最新元素"

    # 测试从指定序号获取
    from_seq = buffer.get_from_sequence(3)
    print(f"从序号3开始的事件: {[e.sequence for e in from_seq]}")
    assert len(from_seq) == 2, "应该有2个事件"

    print("[PASS] 环形缓冲区测试通过")
    return True


def test_event_creation():
    """测试事件创建"""
    print("\n" + "=" * 60)
    print("测试: 事件创建")
    print("=" * 60)

    event = Event(
        session_id="test-session",
        event_type="progress",
        data={"step": 1, "value": 0.5}
    )

    print(f"事件会话ID: {event.session_id}")
    print(f"事件类型: {event.event_type}")
    print(f"事件数据: {event.data}")
    print(f"事件序号: {event.sequence}")
    print(f"事件时间戳: {event.timestamp}")

    assert event.session_id == "test-session"
    assert event.event_type == "progress"
    assert event.data == {"step": 1, "value": 0.5}

    print("[PASS] 事件创建测试通过")
    return True


def test_event_bus_publish_subscribe():
    """测试发布订阅"""
    print("\n" + "=" * 60)
    print("测试: 发布订阅")
    print("=" * 60)

    bus = EventBus(buffer_size=100)
    received_events = []

    def callback(event: Event):
        received_events.append(event)

    # 订阅事件
    bus.subscribe("session1", ["progress", "complete"], callback)

    # 发布事件
    bus.publish("session1", "progress", {"step": 1})
    bus.publish("session1", "progress", {"step": 2})
    bus.publish("session1", "complete", {"status": "done"})

    # 另一个会话的事件不应该被接收
    bus.publish("session2", "progress", {"step": 1})

    print(f"接收到的事件数: {len(received_events)}")
    print(f"接收到的会话ID: {[e.session_id for e in received_events]}")
    print(f"接收到的类型: {[e.event_type for e in received_events]}")

    assert len(received_events) == 3, "应该接收3个事件"
    assert all(e.session_id == "session1" for e in received_events), "应该只接收session1的事件"

    print("[PASS] 发布订阅测试通过")
    return True


def test_event_sequence():
    """测试事件序号"""
    print("\n" + "=" * 60)
    print("测试: 事件序号")
    print("=" * 60)

    bus = EventBus()

    # 发布多个事件
    bus.publish("session1", "type1", "data1")
    bus.publish("session1", "type2", "data2")
    bus.publish("session1", "type3", "data3")

    # 获取事件验证序号
    events = bus.get_events("session1")
    sequences = [e.sequence for e in events]

    print(f"事件序号: {sequences}")
    assert sequences == [0, 1, 2], "序号应该从0开始递增"

    # 不同会话应该有独立的序号
    bus.publish("session2", "type1", "data1")
    events2 = bus.get_events("session2")

    print(f"session2 第一个事件序号: {events2[0].sequence}")
    assert events2[0].sequence == 0, "新会话序号从0开始"

    print("[PASS] 事件序号测试通过")
    return True


def test_event_replay():
    """测试事件重放"""
    print("\n" + "=" * 60)
    print("测试: 事件重放")
    print("=" * 60)

    bus = EventBus()

    # 发布事件
    for i in range(5):
        bus.publish("session1", "progress", {"step": i})

    # 重放所有
    all_events = bus.replay("session1")
    print(f"重放所有事件: {len(all_events)}")

    # 从序号2重放
    from_seq2 = bus.replay("session1", from_sequence=2)
    print(f"从序号2重放: {len(from_seq2)}")
    print(f"序号: {[e.sequence for e in from_seq2]}")

    assert len(from_seq2) == 3, "应该有3个事件"
    assert from_seq2[0].sequence == 2, "应该从序号2开始"

    # 测试回调式重放
    replayed = []
    bus.replay_to_callback("session1", 1, lambda e: replayed.append(e.sequence))
    print(f"回调重放: {replayed}")

    assert len(replayed) == 4, "应该有4个事件"

    print("[PASS] 事件重放测试通过")
    return True


def test_session_management():
    """测试会话管理"""
    print("\n" + "=" * 60)
    print("测试: 会话管理")
    print("=" * 60)

    bus = EventBus()

    # 发布一些事件
    bus.publish("session1", "type1", "data1")
    bus.publish("session2", "type2", "data2")

    # 列出所有会话
    sessions = bus.list_sessions()
    print(f"所有会话: {sessions}")
    assert "session1" in sessions
    assert "session2" in sessions

    # 获取会话信息
    info1 = bus.get_session_info("session1")
    print(f"session1 信息: {info1}")
    assert info1["event_count"] == 1

    # 清除会话
    bus.clear_session("session1")
    info1_after = bus.get_session_info("session1")
    print(f"清除后 session1 信息: {info1_after}")
    assert info1_after["event_count"] == 0

    # 删除会话
    bus.delete_session("session2")
    sessions_after = bus.list_sessions()
    print(f"删除后会话: {sessions_after}")
    assert "session2" not in sessions_after

    print("[PASS] 会话管理测试通过")
    return True


def test_global_instance():
    """测试全局实例"""
    print("\n" + "=" * 60)
    print("测试: 全局实例")
    print("=" * 60)

    from streaming.event_bus import get_event_bus, set_event_bus

    # 测试获取和设置
    bus1 = get_event_bus()
    print(f"获取全局实例: {type(bus1)}")

    new_bus = EventBus(buffer_size=500)
    set_event_bus(new_bus)

    bus2 = get_event_bus()
    print(f"设置后获取: {type(bus2)}")

    assert bus2 is new_bus, "应该是新设置的实例"

    # 恢复全局实例
    set_event_bus(bus1)

    print("[PASS] 全局实例测试通过")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("事件总线单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("环形缓冲区", test_ring_buffer()))
    results.append(("事件创建", test_event_creation()))
    results.append(("发布订阅", test_event_bus_publish_subscribe()))
    results.append(("事件序号", test_event_sequence()))
    results.append(("事件重放", test_event_replay()))
    results.append(("会话管理", test_session_management()))
    results.append(("全局实例", test_global_instance()))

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
    else:
        print("\n所有测试通过")
