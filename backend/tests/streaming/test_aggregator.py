"""
数据聚合器单元测试

测试目标:
1. 验证 chunk 数量触发刷新 (16 chunk)
2. 验证时间触发刷新 (100ms)
3. 验证混合触发模式
4. 验证回调功能
"""

import os
import sys
import time

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from streaming.aggregator import (
    Aggregator, AggregatorConfig, Chunk, FlushTrigger
)


def test_chunk_trigger():
    """测试 chunk 数量触发"""
    print("\n" + "=" * 60)
    print("测试: Chunk 数量触发")
    print("=" * 60)

    config = AggregatorConfig(
        chunk_size=3,  # 小一点便于测试
        trigger_mode=FlushTrigger.CHUNK_COUNT
    )

    received = []

    def callback(session_id, data_list):
        received.append((session_id, list(data_list)))

    aggregator = Aggregator(config)
    aggregator.add_flush_callback(callback)

    # 添加数据
    aggregator.add("session1", "data1")
    aggregator.add("session1", "data2")

    print(f"添加2个数据后缓冲区大小: {aggregator.get_buffer_size('session1')}")
    assert len(received) == 0, "未达到阈值不应触发"

    # 达到阈值触发刷新
    aggregator.add("session1", "data3")

    print(f"触发后缓冲区大小: {aggregator.get_buffer_size('session1')}")
    print(f"收到回调次数: {len(received)}")

    assert len(received) == 1, "应该触发一次"
    assert len(received[0][1]) == 3, "应该有3条数据"

    print("[PASS] Chunk 数量触发测试通过")
    return True


def test_time_trigger():
    """测试时间触发"""
    print("\n" + "=" * 60)
    print("测试: 时间触发")
    print("=" * 60)

    config = AggregatorConfig(
        chunk_size=100,  # 设置很大，不会因数量触发
        flush_interval_ms=50,  # 50ms
        trigger_mode=FlushTrigger.TIME_INTERVAL
    )

    received = []

    def callback(session_id, data_list):
        received.append((session_id, list(data_list)))

    aggregator = Aggregator(config)
    aggregator.add_flush_callback(callback)

    # 添加数据
    aggregator.add("session1", "data1")

    # 等待超过刷新间隔
    time.sleep(0.06)

    # 添加更多数据触发检查
    aggregator.add("session1", "data2")

    print(f"收到回调次数: {len(received)}")
    print(f"第一次触发数据: {received[0][1] if received else '无'}")

    assert len(received) >= 1, "应该触发至少一次"

    print("[PASS] 时间触发测试通过")
    return True


def test_manual_flush():
    """测试手动刷新"""
    print("\n" + "=" * 60)
    print("测试: 手动刷新")
    print("=" * 60)

    config = AggregatorConfig(chunk_size=100)
    aggregator = Aggregator(config)

    received = []

    def callback(session_id, data_list):
        received.append((session_id, list(data_list)))

    aggregator.add_flush_callback(callback)

    # 添加一些数据
    aggregator.add("session1", "data1")
    aggregator.add("session1", "data2")

    print(f"手动刷新前缓冲区: {aggregator.get_buffer_size('session1')}")

    # 手动刷新
    flushed = aggregator.flush("session1")

    print(f"手动刷新返回: {flushed}")
    print(f"刷新后缓冲区: {aggregator.get_buffer_size('session1')}")

    assert len(flushed) == 2, "应该有2条数据"
    assert aggregator.get_buffer_size("session1") == 0, "刷新后缓冲区应该为空"

    print("[PASS] 手动刷新测试通过")
    return True


def test_multiple_sessions():
    """测试多会话"""
    print("\n" + "=" * 60)
    print("测试: 多会话")
    print("=" * 60)

    config = AggregatorConfig(chunk_size=2)
    aggregator = Aggregator(config)

    received = []

    def callback(session_id, data_list):
        received.append((session_id, list(data_list)))

    aggregator.add_flush_callback(callback)

    # 会话1添加2条数据触发
    aggregator.add("session1", "s1_d1")
    aggregator.add("session1", "s1_d2")

    # 会话2添加1条不触发
    aggregator.add("session2", "s2_d1")

    print(f"session1 缓冲区: {aggregator.get_buffer_size('session1')}")
    print(f"session2 缓冲区: {aggregator.get_buffer_size('session2')}")
    print(f"收到回调: {[(s, d) for s, d in received]}")

    assert aggregator.get_buffer_size("session1") == 0, "session1应该已刷新"
    assert aggregator.get_buffer_size("session2") == 1, "session2应该还有1条"

    print("[PASS] 多会话测试通过")
    return True


def test_buffer_overflow():
    """测试缓冲区溢出"""
    print("\n" + "=" * 60)
    print("测试: 缓冲区溢出")
    print("=" * 60)

    config = AggregatorConfig(
        chunk_size=100,
        max_buffer_size=5
    )
    aggregator = Aggregator(config)

    # 添加超过最大缓冲区的数据
    for i in range(10):
        aggregator.add("session1", f"data{i}")

    print(f"超过max_buffer_size后缓冲区: {aggregator.get_buffer_size('session1')}")

    # RingBuffer应该自动丢弃旧的
    assert aggregator.get_buffer_size("session1") == 5, "应该只保留5条"

    print("[PASS] 缓冲区溢出测试通过")
    return True


def test_stats():
    """测试统计信息"""
    print("\n" + "=" * 60)
    print("测试: 统计信息")
    print("=" * 60)

    config = AggregatorConfig(chunk_size=3)
    aggregator = Aggregator(config)

    aggregator.add("session1", "data1")
    aggregator.add("session1", "data2")

    stats = aggregator.get_stats("session1")
    print(f"统计信息: {stats}")

    assert stats["session_id"] == "session1"
    assert stats["buffer_size"] == 2
    assert stats["chunk_count"] == 2
    assert "time_since_last_flush_ms" in stats

    print("[PASS] 统计信息测试通过")
    return True


def test_config_change():
    """测试配置变更"""
    print("\n" + "=" * 60)
    print("测试: 配置变更")
    print("=" * 60)

    config = AggregatorConfig(chunk_size=3)
    aggregator = Aggregator(config)

    # 修改配置
    aggregator.set_chunk_size(5)
    aggregator.set_flush_interval(200)
    aggregator.set_trigger_mode(FlushTrigger.TIME_INTERVAL)

    stats = aggregator.get_stats("dummy")
    print(f"修改后的配置: {stats['config']}")

    assert stats["config"]["chunk_size"] == 5
    assert stats["config"]["flush_interval_ms"] == 200
    assert stats["config"]["trigger_mode"] == "time_interval"

    print("[PASS] 配置变更测试通过")
    return True


def test_list_sessions():
    """测试会话列表"""
    print("\n" + "=" * 60)
    print("测试: 会话列表")
    print("=" * 60)

    aggregator = Aggregator()

    aggregator.add("session1", "data1")
    aggregator.add("session2", "data1")
    aggregator.add("session3", "data1")

    sessions = aggregator.list_sessions()
    print(f"所有会话: {sessions}")

    assert "session1" in sessions
    assert "session2" in sessions
    assert "session3" in sessions

    print("[PASS] 会话列表测试通过")
    return True


def test_global_instance():
    """测试全局实例"""
    print("\n" + "=" * 60)
    print("测试: 全局实例")
    print("=" * 60)

    from streaming.aggregator import get_aggregator, set_aggregator

    # 测试获取和设置
    agg1 = get_aggregator()
    print(f"获取全局实例: {type(agg1)}")

    new_agg = Aggregator(AggregatorConfig(chunk_size=10))
    set_aggregator(new_agg)

    agg2 = get_aggregator()
    print(f"设置后获取: {type(agg2)}")

    assert agg2 is new_agg, "应该是新设置的实例"

    # 恢复
    set_aggregator(agg1)

    print("[PASS] 全局实例测试通过")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("数据聚合器单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("Chunk触发", test_chunk_trigger()))
    results.append(("时间触发", test_time_trigger()))
    results.append(("手动刷新", test_manual_flush()))
    results.append(("多会话", test_buffer_overflow()))
    results.append(("多会话", test_multiple_sessions()))
    results.append(("统计信息", test_stats()))
    results.append(("配置变更", test_config_change()))
    results.append(("会话列表", test_list_sessions()))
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
