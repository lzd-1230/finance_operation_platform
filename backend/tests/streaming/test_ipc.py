"""
IPC 跨进程事件注入测试

测试场景:
- UDP 发送和接收
- 文件降级
- EventBus 集成
- 并发处理
- 错误处理
"""

import pytest
import time
import json
import tempfile
import shutil
from pathlib import Path
from threading import Thread
import sys
import os

# 添加 backend 到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from streaming.ipc import (
    IPCSender,
    IPCReceiver,
    IPCBridge,
    IPCMessage,
    IPCConfig,
    IPCEventType,
    initialize_ipc,
    shutdown_ipc,
    send_ipc_event
)
from streaming.event_bus import EventBus, get_event_bus


class TestIPCMessage:
    """IPC 消息序列化测试"""

    def test_message_serialization(self):
        """测试消息序列化和反序列化"""
        msg = IPCMessage(
            session_id="test-session-001",
            event_type=IPCEventType.PROGRESS.value,
            data={"episode": 1, "step": 100, "reward": 0.95}
        )

        # 序列化
        serialized = msg.serialize()
        assert isinstance(serialized, bytes)
        assert len(serialized) > 0

        # 反序列化
        deserialized = IPCMessage.deserialize(serialized)
        assert deserialized is not None
        assert deserialized.session_id == msg.session_id
        assert deserialized.event_type == msg.event_type
        assert deserialized.data == msg.data

    def test_message_to_json(self):
        """测试 JSON 转换"""
        msg = IPCMessage(
            session_id="test-session-002",
            event_type=IPCEventType.LOG.value,
            data={"message": "Training started", "level": "info"}
        )

        json_str = msg.to_json()
        assert isinstance(json_str, str)

        # 解析并验证
        parsed = json.loads(json_str)
        assert parsed["session_id"] == "test-session-002"
        assert parsed["event_type"] == "log"
        assert parsed["data"]["message"] == "Training started"

    def test_invalid_deserialize(self):
        """测试无效数据反序列化"""
        invalid_data = b"invalid pickle data"
        result = IPCMessage.deserialize(invalid_data)
        assert result is None


class TestIPCSender:
    """IPC 发送器测试"""

    def test_sender_initialization(self):
        """测试发送器初始化"""
        config = IPCConfig(use_udp=False)
        sender = IPCSender("test-session-003", config)

        assert sender.session_id == "test-session-003"
        assert sender.config == config
        assert not sender._connected

        sender.close()

    def test_sender_file_fallback(self):
        """测试文件降级"""
        temp_dir = tempfile.mkdtemp()

        try:
            config = IPCConfig(
                use_udp=False,  # 禁用 UDP
                fallback_to_file=True,
                file_state_dir=temp_dir
            )

            sender = IPCSender("test-session-004", config)

            # 发送消息
            success = sender.send(
                IPCEventType.PROGRESS.value,
                {"episode": 1, "step": 50}
            )

            assert success

            # 验证文件创建
            ipc_files = list(Path(temp_dir).glob("*.ipc"))
            assert len(ipc_files) > 0

            # 读取并验证内容
            with open(ipc_files[0], 'r', encoding='utf-8') as f:
                content = f.read()
                msg_dict = json.loads(content)
                assert msg_dict["session_id"] == "test-session-004"
                assert msg_dict["event_type"] == "progress"
                assert msg_dict["data"]["episode"] == 1

            sender.close()

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_sender_no_fallback(self):
        """测试无降级情况"""
        config = IPCConfig(
            use_udp=False,
            fallback_to_file=False
        )

        sender = IPCSender("test-session-005", config)

        # 发送应该失败
        success = sender.send(IPCEventType.LOG.value, {"message": "test"})
        assert not success

        sender.close()


class TestIPCReceiver:
    """IPC 接收器测试"""

    def test_receiver_initialization(self):
        """测试接收器初始化"""
        config = IPCConfig(use_udp=False, fallback_to_file=False)
        receiver = IPCReceiver(config)

        assert receiver.config == config
        assert not receiver._running

    def test_receiver_file_polling(self):
        """测试文件轮询"""
        temp_dir = tempfile.mkdtemp()

        try:
            config = IPCConfig(
                use_udp=False,
                fallback_to_file=True,
                file_state_dir=temp_dir
            )

            event_bus = EventBus()
            receiver = IPCReceiver(config, event_bus)

            # 启动接收器
            port = receiver.start()
            assert port == 0  # UDP 禁用

            # 等待线程启动
            time.sleep(0.2)

            # 手动创建 IPC 文件
            msg = IPCMessage(
                session_id="test-session-006",
                event_type=IPCEventType.METRIC.value,
                data={"accuracy": 0.85}
            )

            ipc_file = Path(temp_dir) / "test-session-006_1000_0.ipc"
            with open(ipc_file, 'w', encoding='utf-8') as f:
                f.write(msg.to_json())

            # 等待轮询处理
            time.sleep(0.5)

            # 验证事件被注入到 EventBus
            events = event_bus.get_events("test-session-006")
            assert len(events) > 0
            assert events[0].event_type == IPCEventType.METRIC.value
            assert events[0].data["accuracy"] == 0.85

            # 验证文件被删除
            assert not ipc_file.exists()

            # 验证统计信息
            stats = receiver.get_stats()
            assert stats["file_received"] > 0
            assert stats["total_received"] > 0

            receiver.stop()

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_receiver_udp(self):
        """测试 UDP 接收"""
        config = IPCConfig(
            use_udp=True,
            fallback_to_file=False
        )

        event_bus = EventBus()
        receiver = IPCReceiver(config, event_bus)

        # 启动接收器
        port = receiver.start()
        assert port > 0  # UDP 启用，应该有端口

        # 创建发送器
        sender = IPCSender("test-session-007", config, port)

        # 发送消息
        success = sender.send(
            IPCEventType.DELTA.value,
            {"delta_step": 10, "delta_reward": 0.05}
        )

        assert success

        # 等待接收
        time.sleep(0.3)

        # 验证事件被注入
        events = event_bus.get_events("test-session-007")
        assert len(events) > 0
        assert events[0].event_type == IPCEventType.DELTA.value

        # 验证统计
        stats = receiver.get_stats()
        assert stats["udp_received"] > 0
        assert stats["total_received"] > 0

        sender.close()
        receiver.stop()


class TestIPCBridge:
    """IPC 桥接器测试"""

    def test_bridge_initialization(self):
        """测试桥接器初始化"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)

        port = bridge.initialize()
        assert port > 0

        # 再次初始化应该返回相同端口
        port2 = bridge.initialize()
        assert port2 == port

        bridge.shutdown()

    def test_bridge_send_event(self):
        """测试通过桥接器发送事件"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)

        port = bridge.initialize()

        # 等待接收器启动
        time.sleep(0.2)

        # 发送事件
        success = bridge.send_event(
            "test-session-008",
            IPCEventType.PROGRESS.value,
            {"episode": 5, "step": 200}
        )

        assert success

        # 等待接收
        time.sleep(0.3)

        # 验证事件
        event_bus = get_event_bus()
        events = event_bus.get_events("test-session-008")
        assert len(events) > 0
        assert events[0].data["episode"] == 5

        bridge.shutdown()

    def test_global_functions(self):
        """测试全局便捷函数"""
        port = initialize_ipc()
        assert port > 0

        time.sleep(0.2)

        # 使用全局函数发送
        success = send_ipc_event(
            "test-session-009",
            IPCEventType.LOG.value,
            {"message": "Global function test"}
        )

        assert success

        time.sleep(0.3)

        # 验证
        event_bus = get_event_bus()
        events = event_bus.get_events("test-session-009")
        assert len(events) > 0

        shutdown_ipc()


class TestConcurrency:
    """并发测试"""

    def test_concurrent_sends(self):
        """测试并发发送"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)
        port = bridge.initialize()

        time.sleep(0.2)

        # 并发发送
        def send_messages(session_id, count):
            for i in range(count):
                bridge.send_event(
                    session_id,
                    IPCEventType.PROGRESS.value,
                    {"index": i}
                )
                time.sleep(0.01)  # 小延迟

        threads = []
        for i in range(3):
            t = Thread(
                target=send_messages,
                args=(f"concurrent-session-{i}", 10)
            )
            threads.append(t)
            t.start()

        # 等待所有线程完成
        for t in threads:
            t.join(timeout=5.0)

        # 等待接收
        time.sleep(0.5)

        # 验证
        event_bus = get_event_bus()
        for i in range(3):
            events = event_bus.get_events(f"concurrent-session-{i}")
            # 应该收到部分或全部事件（UDP 可能丢包）
            assert len(events) > 0

        bridge.shutdown()


class TestErrorHandling:
    """错误处理测试"""

    def test_receiver_handles_invalid_file(self):
        """测试接收器处理无效文件"""
        temp_dir = tempfile.mkdtemp()

        try:
            config = IPCConfig(
                use_udp=False,
                fallback_to_file=True,
                file_state_dir=temp_dir
            )

            event_bus = EventBus()
            receiver = IPCReceiver(config, event_bus)
            receiver.start()

            time.sleep(0.2)

            # 创建无效的 IPC 文件
            invalid_file = Path(temp_dir) / "invalid_1000_0.ipc"
            with open(invalid_file, 'w') as f:
                f.write("invalid json content")

            # 等待处理
            time.sleep(0.5)

            # 验证文件被删除
            assert not invalid_file.exists()

            # 验证错误统计
            stats = receiver.get_stats()
            # 应该没有成功接收的事件
            assert stats["total_received"] == 0 or stats["errors"] > 0

            receiver.stop()

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_sender_retry(self):
        """测试发送器重试机制"""
        config = IPCConfig(
            use_udp=True,
            max_retries=3,
            retry_delay_ms=10,
            fallback_to_file=False
        )

        # 不提供端口，UDP 会失败
        sender = IPCSender("test-session-retry", config, port=None)

        # 发送应该失败（无 UDP 连接，无降级）
        success = sender.send(IPCEventType.LOG.value, {"test": "retry"})
        assert not success

        sender.close()


class TestEventTypes:
    """事件类型测试"""

    def test_progress_event(self):
        """测试进度事件"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)
        bridge.initialize()
        time.sleep(0.2)

        bridge.send_event(
            "test-progress",
            IPCEventType.PROGRESS.value,
            {
                "episode": 10,
                "step": 1000,
                "total_steps": 10000,
                "reward": 1.5,
                "loss": 0.05
            }
        )

        time.sleep(0.3)

        event_bus = get_event_bus()
        events = event_bus.get_events("test-progress")
        assert len(events) > 0
        assert events[0].event_type == IPCEventType.PROGRESS.value

        bridge.shutdown()

    def test_log_event(self):
        """测试日志事件"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)
        bridge.initialize()
        time.sleep(0.2)

        bridge.send_event(
            "test-log",
            IPCEventType.LOG.value,
            {
                "level": "info",
                "message": "Training started",
                "timestamp": time.time()
            }
        )

        time.sleep(0.3)

        event_bus = get_event_bus()
        events = event_bus.get_events("test-log")
        assert len(events) > 0
        assert events[0].data["level"] == "info"

        bridge.shutdown()

    def test_metric_event(self):
        """测试指标事件"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)
        bridge.initialize()
        time.sleep(0.2)

        bridge.send_event(
            "test-metric",
            IPCEventType.METRIC.value,
            {
                "train_accuracy": 0.85,
                "val_accuracy": 0.82,
                "learning_rate": 0.0003
            }
        )

        time.sleep(0.3)

        event_bus = get_event_bus()
        events = event_bus.get_events("test-metric")
        assert len(events) > 0
        assert events[0].data["train_accuracy"] == 0.85

        bridge.shutdown()

    def test_delta_event(self):
        """测试增量事件"""
        config = IPCConfig(use_udp=True)
        bridge = IPCBridge(config)
        bridge.initialize()
        time.sleep(0.2)

        bridge.send_event(
            "test-delta",
            IPCEventType.DELTA.value,
            {
                "delta_steps": 100,
                "delta_reward": 0.5,
                "delta_loss": -0.01
            }
        )

        time.sleep(0.3)

        event_bus = get_event_bus()
        events = event_bus.get_events("test-delta")
        assert len(events) > 0
        assert events[0].event_type == IPCEventType.DELTA.value

        bridge.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
