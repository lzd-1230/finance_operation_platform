"""
事件总线模块 - 提供统一的实时事件发布与缓冲能力

功能:
- 会话级发布订阅
- 环形缓冲
- 事件序号与 replay
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from collections import deque
from threading import Lock
import uuid


@dataclass
class Event:
    """事件数据类"""
    session_id: str
    event_type: str
    data: Any
    timestamp: float = field(default_factory=time.time)
    sequence: int = 0


@dataclass
class EventSubscription:
    """订阅信息"""
    session_id: str
    event_types: Set[str]
    callback: Callable[[Event], None]
    filter_fn: Optional[Callable[[Event], bool]] = None


class RingBuffer:
    """环形缓冲区 - 用于存储事件"""

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._buffer: deque = deque(maxlen=max_size)
        self._lock = Lock()

    def append(self, event: Event) -> None:
        """添加事件到缓冲区"""
        with self._lock:
            self._buffer.append(event)

    def get_all(self) -> List[Event]:
        """获取所有事件"""
        with self._lock:
            return list(self._buffer)

    def get_from_sequence(self, start_seq: int) -> List[Event]:
        """从指定序号开始获取事件"""
        with self._lock:
            return [e for e in self._buffer if e.sequence >= start_seq]

    def clear(self) -> None:
        """清空缓冲区"""
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)


class EventBus:
    """
    事件总线 - 提供会话级的发布订阅能力

    功能:
    - 支持多个会话的独立订阅
    - 环形缓冲存储历史事件
    - 事件序号递增
    - 支持事件重放 (replay)
    """

    def __init__(self, buffer_size: int = 1000):
        self.buffer_size = buffer_size
        self._sessions: Dict[str, RingBuffer] = {}
        self._subscriptions: Dict[str, List[EventSubscription]] = {}
        self._sequence_counters: Dict[str, int] = {}
        self._lock = Lock()
        self._async_queues: Dict[str, asyncio.Queue] = {}

    def _get_or_create_session(self, session_id: str) -> RingBuffer:
        """获取或创建会话的环形缓冲区"""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = RingBuffer(self.buffer_size)
                # 只有在计数器不存在时才初始化，避免覆盖已存在的计数器
                if session_id not in self._sequence_counters:
                    self._sequence_counters[session_id] = 0
            return self._sessions[session_id]

    def _get_next_sequence(self, session_id: str) -> int:
        """获取下一个事件序号"""
        with self._lock:
            # 确保会话存在，避免与 _get_or_create_session 的初始化竞争
            if session_id not in self._sequence_counters:
                self._sequence_counters[session_id] = 0
            seq = self._sequence_counters[session_id]
            self._sequence_counters[session_id] = seq + 1
            return seq

    def subscribe(
        self,
        session_id: str,
        event_types: List[str],
        callback: Callable[[Event], None],
        filter_fn: Optional[Callable[[Event], bool]] = None
    ) -> str:
        """
        订阅事件

        Args:
            session_id: 会话ID
            event_types: 感兴趣的事件类型列表
            callback: 事件回调函数
            filter_fn: 可选的事件过滤函数

        Returns:
            订阅ID
        """
        subscription_id = str(uuid.uuid4())
        subscription = EventSubscription(
            session_id=session_id,
            event_types=set(event_types),
            callback=callback,
            filter_fn=filter_fn
        )

        with self._lock:
            if session_id not in self._subscriptions:
                self._subscriptions[session_id] = []
            self._subscriptions[session_id].append(subscription)

        return subscription_id

    def unsubscribe(self, session_id: str, subscription_id: str) -> bool:
        """
        取消订阅

        Args:
            session_id: 会话ID
            subscription_id: 订阅ID

        Returns:
            是否成功取消
        """
        with self._lock:
            if session_id not in self._subscriptions:
                return False

            subs = self._subscriptions[session_id]
            for i, sub in enumerate(subs):
                # 这里需要存储subscription_id，暂时用索引
                pass

            return False

    def publish(self, session_id: str, event_type: str, data: Any) -> Event:
        """
        发布事件

        Args:
            session_id: 会话ID
            event_type: 事件类型
            data: 事件数据

        Returns:
            发布的事件对象
        """
        # 创建事件
        sequence = self._get_next_sequence(session_id)
        event = Event(
            session_id=session_id,
            event_type=event_type,
            data=data,
            sequence=sequence,
            timestamp=time.time()
        )

        # 存储到缓冲区
        buffer = self._get_or_create_session(session_id)
        buffer.append(event)

        # 触发回调
        self._dispatch_event(session_id, event)

        return event

    def _dispatch_event(self, session_id: str, event: Event) -> None:
        """分发事件到订阅者"""
        with self._lock:
            subscriptions = self._subscriptions.get(session_id, [])

        for sub in subscriptions:
            if event.event_type in sub.event_types:
                if sub.filter_fn is None or sub.filter_fn(event):
                    try:
                        sub.callback(event)
                    except Exception as e:
                        # 记录错误但继续处理其他订阅者
                        print(f"Event callback error: {e}")

    async def publish_async(self, session_id: str, event_type: str, data: Any) -> Event:
        """异步发布事件"""
        return self.publish(session_id, event_type, data)

    def get_events(self, session_id: str, event_type: Optional[str] = None) -> List[Event]:
        """
        获取会话的事件历史

        Args:
            session_id: 会话ID
            event_type: 可选的事件类型过滤

        Returns:
            事件列表
        """
        with self._lock:
            buffer = self._sessions.get(session_id)
            if buffer is None:
                return []

            events = buffer.get_all()
            if event_type:
                events = [e for e in events if e.event_type == event_type]
            return events

    def replay(self, session_id: str, from_sequence: int = 0) -> List[Event]:
        """
        重放事件 - 从指定序号开始重放所有事件

        Args:
            session_id: 会话ID
            from_sequence: 起始序号（包含）

        Returns:
            从指定序号开始的事件列表
        """
        with self._lock:
            buffer = self._sessions.get(session_id)
            if buffer is None:
                return []

            return buffer.get_from_sequence(from_sequence)

    def replay_to_callback(
        self,
        session_id: str,
        from_sequence: int,
        callback: Callable[[Event], None]
    ) -> int:
        """
        重放事件到回调函数

        Args:
            session_id: 会话ID
            from_sequence: 起始序号
            callback: 处理每个事件的回调

        Returns:
            重放的事件数量
        """
        events = self.replay(session_id, from_sequence)
        for event in events:
            callback(event)
        return len(events)

    def clear_session(self, session_id: str) -> None:
        """
        清除会话的所有事件

        Args:
            session_id: 会话ID
        """
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].clear()
            if session_id in self._sequence_counters:
                self._sequence_counters[session_id] = 0

    def delete_session(self, session_id: str) -> None:
        """
        删除会话

        Args:
            session_id: 会话ID
        """
        with self._lock:
            self._sessions.pop(session_id, None)
            self._subscriptions.pop(session_id, None)
            self._sequence_counters.pop(session_id, None)
            self._async_queues.pop(session_id, None)

    def get_session_info(self, session_id: str) -> Dict[str, Any]:
        """
        获取会话信息

        Args:
            session_id: 会话ID

        Returns:
            会话信息字典
        """
        with self._lock:
            buffer = self._sessions.get(session_id)
            subscriptions = self._subscriptions.get(session_id, [])
            sequence = self._sequence_counters.get(session_id, 0)

            return {
                "session_id": session_id,
                "event_count": len(buffer) if buffer else 0,
                "subscription_count": len(subscriptions),
                "current_sequence": sequence,
                "buffer_size": self.buffer_size
            }

    def list_sessions(self) -> List[str]:
        """列出所有会话ID"""
        with self._lock:
            return list(self._sessions.keys())


# 全局事件总线实例
_global_event_bus: Optional[EventBus] = None


def get_event_bus() -> EventBus:
    """获取全局事件总线实例"""
    global _global_event_bus
    if _global_event_bus is None:
        _global_event_bus = EventBus()
    return _global_event_bus


def set_event_bus(bus: EventBus) -> None:
    """设置全局事件总线实例"""
    global _global_event_bus
    _global_event_bus = bus
