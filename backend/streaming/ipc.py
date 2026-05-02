"""
跨进程 IPC 通信模块 - 提供子进程到主进程的实时事件注入能力

功能:
- 优先使用 UDP 回环进行低延迟事件传输
- 自动降级到文件轮询作为 fallback
- 支持事件类型: progress/log/metric/delta
- 与 EventBus 无缝集成
"""

import asyncio
import json
import socket
import pickle
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from pathlib import Path
from enum import Enum
from threading import Lock, Thread
import struct

from .event_bus import EventBus, Event, get_event_bus


class IPCEventType(str, Enum):
    """IPC 事件类型"""
    PROGRESS = "progress"  # 进度更新
    LOG = "log"           # 日志消息
    METRIC = "metric"     # 指标更新
    DELTA = "delta"       # 增量状态


@dataclass
class IPCMessage:
    """
    IPC 消息格式

    Attributes:
        session_id: 会话 ID
        event_type: 事件类型
        data: 事件数据
        timestamp: 时间戳
        checksum: 可选的校验和
    """
    session_id: str
    event_type: str
    data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    checksum: Optional[int] = None

    def serialize(self) -> bytes:
        """序列化为字节流"""
        # 使用 pickle 进行序列化
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> Optional["IPCMessage"]:
        """反序列化"""
        try:
            msg = pickle.loads(data)
            if isinstance(msg, cls):
                return msg
            return None
        except Exception as e:
            print(f"[Stream] IPC deserialize error: {e}")
            return None

    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps({
            "session_id": self.session_id,
            "event_type": self.event_type,
            "data": self.data,
            "timestamp": self.timestamp,
            "checksum": self.checksum
        }, ensure_ascii=False)


@dataclass
class IPCConfig:
    """IPC 配置"""
    # UDP 配置
    use_udp: bool = True  # 是否使用 UDP
    udp_host: str = "127.0.0.1"  # 本地回环
    udp_port: int = 0  # 0 表示自动分配
    udp_buffer_size: int = 65536  # UDP 缓冲区大小

    # 文件降级配置
    fallback_to_file: bool = True  # UDP 失败时降级到文件
    file_poll_interval_ms: int = 100  # 文件轮询间隔
    file_state_dir: str = "./ipc_state"  # IPC 状态文件目录

    # 重试配置
    max_retries: int = 3  # 最大重试次数
    retry_delay_ms: int = 10  # 重试延迟


class IPCError(Exception):
    """IPC 错误基类"""
    pass


class UDPConnectionError(IPCError):
    """UDP 连接错误"""
    pass


class IPCSender:
    """
    IPC 发送器 - 子进程端使用

    功能:
    - 优先使用 UDP 发送事件
    - UDP 失败时降级到文件写入
    - 自动重试机制
    """

    def __init__(
        self,
        session_id: str,
        config: Optional[IPCConfig] = None,
        port: Optional[int] = None
    ):
        self.session_id = session_id
        self.config = config or IPCConfig()
        self.port = port  # 主进程监听的端口

        self._udp_socket: Optional[socket.socket] = None
        self._connected = False
        self._lock = Lock()
        self._message_counter = 0

        # 初始化 UDP 连接
        if self.config.use_udp and self.port:
            self._init_udp()

    def _init_udp(self) -> bool:
        """初始化 UDP socket"""
        try:
            self._udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

            # 设置为非阻塞模式
            self._udp_socket.setblocking(False)

            self._connected = True
            print(f"[Stream] IPCSender initialized for session {self.session_id}, port {self.port}")
            return True
        except Exception as e:
            print(f"[Stream] IPCSender UDP init failed: {e}, will use file fallback")
            self._connected = False
            return False

    def send(self, event_type: str, data: Dict[str, Any]) -> bool:
        """
        发送 IPC 事件

        Args:
            event_type: 事件类型
            data: 事件数据

        Returns:
            是否成功发送
        """
        message = IPCMessage(
            session_id=self.session_id,
            event_type=event_type,
            data=data
        )

        # 尝试 UDP 发送
        if self._connected and self._udp_socket and self.port:
            if self._send_udp(message):
                return True

        # 降级到文件
        if self.config.fallback_to_file:
            return self._send_file(message)

        return False

    def _send_udp(self, message: IPCMessage) -> bool:
        """通过 UDP 发送消息"""
        if not self._udp_socket or not self.port:
            return False

        for attempt in range(self.config.max_retries):
            try:
                data = message.serialize()
                self._udp_socket.sendto(
                    data,
                    (self.config.udp_host, self.port)
                )
                return True
            except socket.error as e:
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay_ms / 1000.0)
                    continue
                else:
                    print(f"[Stream] UDP send failed after {self.config.max_retries} retries: {e}")
                    self._connected = False
                    return False
            except Exception as e:
                print(f"[Stream] UDP send error: {e}")
                return False

        return False

    def _send_file(self, message: IPCMessage) -> bool:
        """降级到文件发送"""
        try:
            state_dir = Path(self.config.file_state_dir)
            state_dir.mkdir(parents=True, exist_ok=True)

            # 使用递增的序列号作为文件名
            with self._lock:
                seq = self._message_counter
                self._message_counter += 1

            file_path = state_dir / f"{self.session_id}_{int(time.time() * 1000)}_{seq}.ipc"

            # 写入文件
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(message.to_json())

            return True
        except Exception as e:
            print(f"[Stream] File fallback failed: {e}")
            return False

    def close(self):
        """关闭连接"""
        if self._udp_socket:
            try:
                self._udp_socket.close()
            except:
                pass
            self._udp_socket = None

        self._connected = False


class IPCReceiver:
    """
    IPC 接收器 - 主进程端使用

    功能:
    - UDP socket 监听
    - 接收消息并注入到 EventBus
    - 可选的文件轮询作为补充
    """

    def __init__(
        self,
        config: Optional[IPCConfig] = None,
        event_bus: Optional[EventBus] = None
    ):
        self.config = config or IPCConfig()
        self.event_bus = event_bus or get_event_bus()

        self._udp_socket: Optional[socket.socket] = None
        self._running = False
        self._receive_thread: Optional[Thread] = None
        self._lock = Lock()
        self._port: Optional[int] = None

        # 统计信息
        self._stats = {
            "total_received": 0,
            "udp_received": 0,
            "file_received": 0,
            "errors": 0
        }

    def start(self) -> int:
        """
        启动 IPC 接收器

        Returns:
            监听的端口号
        """
        if self._running:
            return self._port or 0

        # 初始化 UDP socket
        if self.config.use_udp:
            self._init_udp_socket()

        # 启动接收线程
        self._running = True
        self._receive_thread = Thread(target=self._receive_loop, daemon=True)
        self._receive_thread.start()

        print(f"[Stream] IPCReceiver started on port {self._port}")
        return self._port or 0

    def _init_udp_socket(self):
        """初始化 UDP socket"""
        try:
            self._udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

            # 绑定到指定端口或自动分配
            port = self.config.udp_port if self.config.udp_port > 0 else 0
            self._udp_socket.bind((self.config.udp_host, port))

            # 获取实际绑定的端口
            self._port = self._udp_socket.getsockname()[1]

            # 设置为非阻塞模式
            self._udp_socket.setblocking(False)

            print(f"[Stream] UDP socket bound to {self.config.udp_host}:{self._port}")
        except Exception as e:
            print(f"[Stream] UDP socket init failed: {e}")
            self._udp_socket = None
            self._port = None

    def _receive_loop(self):
        """接收循环"""
        while self._running:
            try:
                # UDP 接收
                if self._udp_socket:
                    self._receive_udp()

                # 文件轮询（如果启用）
                if self.config.fallback_to_file:
                    self._poll_files()

                # 短暂休眠
                time.sleep(0.01)  # 10ms

            except Exception as e:
                print(f"[Stream] Receive loop error: {e}")
                with self._lock:
                    self._stats["errors"] += 1

    def _receive_udp(self):
        """接收 UDP 消息"""
        try:
            while True:  # 批量接收
                try:
                    data, addr = self._udp_socket.recvfrom(self.config.udp_buffer_size)

                    # 反序列化消息
                    message = IPCMessage.deserialize(data)
                    if message:
                        # 注入到 EventBus
                        self._inject_to_event_bus(message)

                        with self._lock:
                            self._stats["udp_received"] += 1
                            self._stats["total_received"] += 1
                except BlockingIOError:
                    # 没有更多数据
                    break
                except Exception as e:
                    print(f"[Stream] UDP receive error: {e}")
                    with self._lock:
                        self._stats["errors"] += 1
                    break
        except Exception as e:
            print(f"[Stream] UDP receive loop error: {e}")

    def _poll_files(self):
        """轮询文件系统中的 IPC 消息"""
        try:
            state_dir = Path(self.config.file_state_dir)
            if not state_dir.exists():
                return

            # 查找 .ipc 文件
            ipc_files = sorted(state_dir.glob("*.ipc"))

            for ipc_file in ipc_files[:10]:  # 每次最多处理 10 个文件
                try:
                    # 读取文件
                    with open(ipc_file, 'r', encoding='utf-8') as f:
                        content = f.read()

                    # 解析 JSON
                    msg_dict = json.loads(content)
                    message = IPCMessage(
                        session_id=msg_dict["session_id"],
                        event_type=msg_dict["event_type"],
                        data=msg_dict["data"],
                        timestamp=msg_dict.get("timestamp", time.time())
                    )

                    # 注入到 EventBus
                    self._inject_to_event_bus(message)

                    # 删除已处理的文件
                    ipc_file.unlink()

                    with self._lock:
                        self._stats["file_received"] += 1
                        self._stats["total_received"] += 1

                except Exception as e:
                    print(f"[Stream] File poll error for {ipc_file}: {e}")
                    # 删除损坏的文件
                    try:
                        ipc_file.unlink()
                    except:
                        pass

        except Exception as e:
            print(f"[Stream] File poll loop error: {e}")

    def _inject_to_event_bus(self, message: IPCMessage):
        """将 IPC 消息注入到 EventBus"""
        try:
            # 发布到 EventBus
            self.event_bus.publish(
                session_id=message.session_id,
                event_type=message.event_type,
                data=message.data
            )
        except Exception as e:
            print(f"[Stream] EventBus injection error: {e}")
            with self._lock:
                self._stats["errors"] += 1

    def stop(self):
        """停止接收器"""
        self._running = False

        if self._receive_thread:
            self._receive_thread.join(timeout=2.0)
            self._receive_thread = None

        if self._udp_socket:
            try:
                self._udp_socket.close()
            except:
                pass
            self._udp_socket = None

        print(f"[Stream] IPCReceiver stopped. Stats: {self.get_stats()}")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                **self._stats,
                "port": self._port,
                "running": self._running
            }

    def get_port(self) -> Optional[int]:
        """获取监听端口"""
        return self._port


class IPCBridge:
    """
    IPC 桥接器 - 高层封装，简化使用

    功能:
    - 自动管理 Sender 和 Receiver
    - 提供便捷的事件发送接口
    - 自动端口分配和管理
    """

    _instance: Optional["IPCBridge"] = None
    _lock = Lock()

    def __init__(self, config: Optional[IPCConfig] = None):
        self.config = config or IPCConfig()
        self.receiver: Optional[IPCReceiver] = None
        self._senders: Dict[str, IPCSender] = {}
        self._initialized = False

    @classmethod
    def get_instance(cls) -> "IPCBridge":
        """获取单例实例"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def initialize(self) -> int:
        """
        初始化桥接器

        Returns:
            接收器监听的端口号
        """
        if self._initialized:
            return self.receiver.get_port() if self.receiver else 0

        # 创建并启动接收器
        self.receiver = IPCReceiver(self.config)
        port = self.receiver.start()

        self._initialized = True
        return port

    def create_sender(self, session_id: str) -> IPCSender:
        """
        创建发送器

        Args:
            session_id: 会话 ID

        Returns:
            IPCSender 实例
        """
        if session_id in self._senders:
            return self._senders[session_id]

        port = self.receiver.get_port() if self.receiver else None
        sender = IPCSender(session_id, self.config, port)
        self._senders[session_id] = sender

        return sender

    def send_event(
        self,
        session_id: str,
        event_type: str,
        data: Dict[str, Any]
    ) -> bool:
        """
        发送事件（便捷方法）

        Args:
            session_id: 会话 ID
            event_type: 事件类型
            data: 事件数据

        Returns:
            是否成功
        """
        sender = self.create_sender(session_id)
        return sender.send(event_type, data)

    def shutdown(self):
        """关闭桥接器"""
        # 关闭所有 sender
        for sender in self._senders.values():
            sender.close()
        self._senders.clear()

        # 停止 receiver
        if self.receiver:
            self.receiver.stop()
            self.receiver = None

        self._initialized = False


# 便捷函数
def send_ipc_event(
    session_id: str,
    event_type: str,
    data: Dict[str, Any]
) -> bool:
    """
    发送 IPC 事件（全局便捷函数）

    Args:
        session_id: 会话 ID
        event_type: 事件类型
        data: 事件数据

    Returns:
        是否成功
    """
    bridge = IPCBridge.get_instance()
    return bridge.send_event(session_id, event_type, data)


def initialize_ipc() -> int:
    """
    初始化 IPC 系统

    Returns:
        监听端口号
    """
    bridge = IPCBridge.get_instance()
    return bridge.initialize()


def shutdown_ipc():
    """关闭 IPC 系统"""
    bridge = IPCBridge.get_instance()
    bridge.shutdown()
