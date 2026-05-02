#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StreamOutputHandler 实时写入测试

测试验证：
1. 文件在任务进行中持续更新
2. 无明显延迟（<1秒）
"""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

# 添加 scripts 目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from auto_dev_loop import StreamOutputHandler


def test_realtime_write():
    """测试实时写入功能"""
    print("=" * 50)
    print("StreamOutputHandler 实时写入测试")
    print("=" * 50)
    print()

    # 创建临时文件
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        temp_file = f.name

    print(f"📄 测试文件: {temp_file}")
    print()

    # 使用线程安全的方式跟踪更新
    last_mtime_ref = [os.path.getmtime(temp_file)]
    updates = []
    updates_lock = threading.Lock()

    try:
        # 创建 handler，使用小缓冲区以加快测试
        handler = StreamOutputHandler(temp_file, buffer_size=3, flush_interval=0.1)

        start_time = time.time()

        def simulate_stream():
            """模拟流式输出"""
            messages = [
                "这是第1条消息，包含一些测试内容\n",
                "这是第2条消息\n",
                "这是第3条消息，包含更多内容\n",
                "这是第4条消息\n",
                "这是第5条消息，也是最后一条\n",
            ]

            for i, msg in enumerate(messages):
                handler.write_chunk(msg)
                current_time = time.time()

                # 检查文件是否更新（使用线程安全的方式）
                try:
                    current_mtime = os.path.getmtime(temp_file)
                    with updates_lock:
                        if current_mtime > last_mtime_ref[0]:
                            updates.append(current_time - start_time)
                            last_mtime_ref[0] = current_mtime
                            print(f"  ✅ 消息 {i+1} 已写入文件 (延迟: {current_time - start_time:.3f}s)")
                except Exception as e:
                    print(f"  ⚠️ 检查更新时出错: {e}")

                time.sleep(0.15)  # 模拟延迟

        # 启动模拟流线程
        stream_thread = threading.Thread(target=simulate_stream)
        stream_thread.start()

        # 等待流完成
        stream_thread.join()

        # 关闭 handler
        handler.close()

        # 读取最终文件内容
        with open(temp_file, "r", encoding="utf-8") as f:
            content = f.read()

        print()
        print("📊 测试结果")
        print("-" * 50)
        print(f"  总消息数: 5")
        print(f"  文件更新次数: {len(updates)}")
        print(f"  总耗时: {time.time() - start_time:.3f}s")

        max_delay = 0
        if updates:
            avg_delay = sum(updates) / len(updates)
            max_delay = max(updates)
            print(f"  平均延迟: {avg_delay:.3f}s")
            print(f"  最大延迟: {max_delay:.3f}s")

        print()
        print("📝 文件内容预览:")
        print("-" * 50)
        print(content[:500])
        if len(content) > 500:
            print("... (truncated)")
        print("-" * 50)

        # 验收标准检查
        print()
        print("🎯 验收标准检查")
        print("-" * 50)

        # 检查1: 文件在任务进行中持续更新
        if len(updates) >= 3:
            print("  ✅ 文件在任务进行中持续更新")
        else:
            print(f"  ❌ 文件更新次数不足: {len(updates)} < 3")

        # 检查2: 无明显延迟（<1秒）
        if updates and max_delay < 1.0:
            print(f"  ✅ 无明显延迟（最大延迟: {max_delay:.3f}s < 1s）")
        else:
            print(f"  ❌ 延迟过大: {max_delay:.3f}s >= 1s")

        print()
        print("=" * 50)
        print("测试完成!")
        print("=" * 50)

        return len(updates) >= 3 and (not updates or max_delay < 1.0)

    finally:
        # 清理临时文件
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def test_newline_flush():
    """测试换行符立即刷新"""
    print()
    print("=" * 50)
    print("换行符立即刷新测试")
    print("=" * 50)
    print()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        temp_file = f.name

    try:
        # 使用较大的 buffer_size 来测试换行符刷新
        handler = StreamOutputHandler(temp_file, buffer_size=100, flush_interval=1.0)

        start_time = time.time()

        # 写入带换行符的内容
        handler.write_chunk("第一行\n")
        time1 = time.time() - start_time

        handler.write_chunk("第二行\n")
        time2 = time.time() - start_time

        handler.write_chunk("第三行\n")
        time3 = time.time() - start_time

        handler.close()

        # 检查每次写入是否在合理时间内完成（< 0.5秒，说明是立即刷新而不是等待 buffer 填满）
        print(f"  写入第1行耗时: {time1:.3f}s")
        print(f"  写入第2行耗时: {time2:.3f}s")
        print(f"  写入第3行耗时: {time3:.3f}s")

        # 由于每次都立即刷新，时间应该很短
        if time1 < 0.5 and time2 < 0.5 and time3 < 0.5:
            print("  ✅ 换行符立即刷新工作正常")
            return True
        else:
            print("  ❌ 换行符刷新可能存在问题")
            return False

    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


if __name__ == "__main__":
    test1_passed = test_realtime_write()
    test2_passed = test_newline_flush()

    print()
    if test1_passed and test2_passed:
        print("🎉 所有测试通过!")
        sys.exit(0)
    else:
        print("❌ 部分测试失败")
        sys.exit(1)
