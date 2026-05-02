"""
数据聚合器模块 - 提供平衡档批处理能力

功能:
- 支持 chunk 数量触发 (16 chunk)
- 支持时间触发 (100ms flush)
- 动态调整触发策略
"""

import asyncio
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from collections import deque
from threading import Lock
from enum import Enum


class FlushTrigger(Enum):
    """刷新触发类型"""
    CHUNK_COUNT = "chunk_count"  # chunk数量触发
    TIME_INTERVAL = "time_interval"  # 时间间隔触发
    MANUAL = "manual"  # 手动触发


@dataclass
class AggregatorConfig:
    """聚合器配置"""
    chunk_size: int = 16  # chunk数量阈值
    flush_interval_ms: int = 100  # 刷新间隔(毫秒)
    max_buffer_size: int = 10000  # 最大缓冲区大小
    trigger_mode: FlushTrigger = FlushTrigger.CHUNK_COUNT  # 默认使用chunk数量触发


@dataclass
class Chunk:
    """数据块"""
    session_id: str
    chunk_id: int
    data: Any
    timestamp: float = field(default_factory=time.time)


class Aggregator:
    """
    数据聚合器 - 支持平衡档批处理

    触发策略:
    1. Chunk数量触发: 当缓冲区中的chunk数量达到 chunk_size 时刷新
    2. 时间触发: 当距离上次刷新的时间超过 flush_interval_ms 时刷新
    3. 混合触发: 同时启用两种策略，任一满足即刷新
    """

    def __init__(self, config: Optional[AggregatorConfig] = None):
        self.config = config or AggregatorConfig()
        self._buffers: Dict[str, deque] = {}
        self._chunk_counters: Dict[str, int] = {}
        self._last_flush_time: Dict[str, float] = {}
        self._lock = Lock()
        self._flush_callbacks: List[Callable[[str, List[Any]], None]] = []
        self._running = False
        self._timer_thread: Optional[threading.Thread] = None

    def add_flush_callback(self, callback: Callable[[str, List[Any]], None]) -> None:
        """添加刷新回调函数"""
        self._flush_callbacks.append(callback)

    def _get_or_create_buffer(self, session_id: str) -> deque:
        """获取或创建会话缓冲区"""
        with self._lock:
            if session_id not in self._buffers:
                self._buffers[session_id] = deque(maxlen=self.config.max_buffer_size)
                self._chunk_counters[session_id] = 0
                self._last_flush_time[session_id] = time.time()
            return self._buffers[session_id]

    def add(self, session_id: str, data: Any) -> int:
        """
        添加数据到聚合器

        Args:
            session_id: 会话ID
            data: 要聚合的数据

        Returns:
            当前缓冲区中的chunk数量
        """
        buffer = self._get_or_create_buffer(session_id)
        chunk_id = self._chunk_counters.get(session_id, 0)

        chunk = Chunk(session_id=session_id, chunk_id=chunk_id, data=data)

        with self._lock:
            buffer.append(chunk)
            self._chunk_counters[session_id] = chunk_id + 1

        # 检查是否需要刷新
        self._check_and_flush(session_id)

        return len(buffer)

    def _check_and_flush(self, session_id: str) -> bool:
        """
        检查并执行刷新

        Returns:
            是否执行了刷新
        """
        should_flush = False

        with self._lock:
            buffer = self._buffers.get(session_id)
            if not buffer:
                return False

            # 检查chunk数量触发
            if self.config.trigger_mode == FlushTrigger.CHUNK_COUNT:
                if len(buffer) >= self.config.chunk_size:
                    should_flush = True
            elif self.config.trigger_mode == FlushTrigger.TIME_INTERVAL:
                elapsed = (time.time() - self._last_flush_time.get(session_id, 0)) * 1000
                if elapsed >= self.config.flush_interval_ms:
                    should_flush = True
            else:  # 混合模式
                if len(buffer) >= self.config.chunk_size:
                    should_flush = True
                else:
                    elapsed = (time.time() - self._last_flush_time.get(session_id, 0)) * 1000
                    if elapsed >= self.config.flush_interval_ms:
                        should_flush = True

        if should_flush:
            self.flush(session_id)
            return True

        return False

    def flush(self, session_id: str) -> List[Any]:
        """
        刷新缓冲区，将数据发送到回调

        Args:
            session_id: 会话ID

        Returns:
            被刷新的数据列表
        """
        with self._lock:
            buffer = self._buffers.get(session_id)
            if not buffer:
                return []

            # 提取所有数据
            chunks = list(buffer)
            data_list = [chunk.data for chunk in chunks]

            # 清空缓冲区
            buffer.clear()
            self._last_flush_time[session_id] = time.time()

        # 触发回调
        for callback in self._flush_callbacks:
            try:
                callback(session_id, data_list)
            except Exception as e:
                print(f"Aggregator flush callback error: {e}")

        return data_list

    def flush_all(self) -> Dict[str, List[Any]]:
        """刷新所有会话的缓冲区"""
        with self._lock:
            session_ids = list(self._buffers.keys())

        results = {}
        for session_id in session_ids:
            results[session_id] = self.flush(session_id)

        return results

    def get_buffer_size(self, session_id: str) -> int:
        """获取会话缓冲区大小"""
        with self._lock:
            buffer = self._buffers.get(session_id)
            return len(buffer) if buffer else 0

    def clear_buffer(self, session_id: str) -> None:
        """清除会话缓冲区"""
        with self._lock:
            if session_id in self._buffers:
                self._buffers[session_id].clear()
                self._chunk_counters[session_id] = 0
                self._last_flush_time[session_id] = time.time()

    def start_timer(self) -> None:
        """启动定时刷新线程"""
        if self._running:
            return

        self._running = True
        self._timer_thread = threading.Thread(target=self._timer_loop, daemon=True)
        self._timer_thread.start()

    def stop_timer(self) -> None:
        """停止定时刷新线程"""
        self._running = False
        if self._timer_thread:
            self._timer_thread.join(timeout=1.0)
            self._timer_thread = None

    def _timer_loop(self) -> None:
        """定时刷新循环"""
        while self._running:
            time.sleep(self.config.flush_interval_ms / 1000.0)

            with self._lock:
                session_ids = list(self._buffers.keys())

            for session_id in session_ids:
                if self._check_and_flush(session_id):
                    pass  # 刷新已在 _check_and_flush 中处理

    def get_stats(self, session_id: str) -> Dict[str, Any]:
        """获取会话统计信息"""
        with self._lock:
            buffer = self._buffers.get(session_id)
            last_flush = self._last_flush_time.get(session_id, 0)

            return {
                "session_id": session_id,
                "buffer_size": len(buffer) if buffer else 0,
                "chunk_count": self._chunk_counters.get(session_id, 0),
                "last_flush_time": last_flush,
                "time_since_last_flush_ms": (time.time() - last_flush) * 1000,
                "config": {
                    "chunk_size": self.config.chunk_size,
                    "flush_interval_ms": self.config.flush_interval_ms,
                    "trigger_mode": self.config.trigger_mode.value
                }
            }

    def list_sessions(self) -> List[str]:
        """列出所有会话ID"""
        with self._lock:
            return list(self._buffers.keys())

    def set_trigger_mode(self, mode: FlushTrigger) -> None:
        """设置触发模式"""
        self.config.trigger_mode = mode

    def set_chunk_size(self, size: int) -> None:
        """设置chunk大小阈值"""
        self.config.chunk_size = size

    def set_flush_interval(self, interval_ms: int) -> None:
        """设置刷新间隔"""
        self.config.flush_interval_ms = interval_ms


class AsyncAggregator(Aggregator):
    """异步版本的聚合器"""

    def __init__(self, config: Optional[AggregatorConfig] = None):
        super().__init__(config)
        self._async_queues: Dict[str, asyncio.Queue] = {}

    async def add_async(self, session_id: str, data: Any) -> int:
        """异步添加数据"""
        return self.add(session_id, data)

    async def get_async(self, session_id: str, timeout: Optional[float] = None) -> Optional[Any]:
        """异步获取数据（从内部队列）"""
        if session_id not in self._async_queues:
            self._async_queues[session_id] = asyncio.Queue()

        queue = self._async_queues[session_id]
        try:
            return await asyncio.wait_for(queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    def _dispatch_to_async_queue(self, session_id: str, data_list: List[Any]) -> None:
        """分发数据到异步队列"""
        if session_id in self._async_queues:
            queue = self._async_queues[session_id]
            for data in data_list:
                try:
                    queue.put_nowait(data)
                except asyncio.QueueFull:
                    pass


# 全局聚合器实例
_global_aggregator: Optional[Aggregator] = None


def get_aggregator() -> Aggregator:
    """获取全局聚合器实例"""
    global _global_aggregator
    if _global_aggregator is None:
        _global_aggregator = Aggregator()
    return _global_aggregator


def set_aggregator(aggregator: Aggregator) -> None:
    """设置全局聚合器实例"""
    global _global_aggregator
    _global_aggregator = aggregator
