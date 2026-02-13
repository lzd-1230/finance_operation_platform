#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto Dev Loop - Python Version

Real-time output with buffered file writes.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

# Force unbuffered stdout/stderr at module load time
if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="replace",
        write_through=True,
        line_buffering=True,
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer,
        encoding="utf-8",
        errors="replace",
        write_through=True,
        line_buffering=True,
    )


def find_project_root() -> Path:
    """查找项目根目录（包含 .claude/long-running 的目录）"""
    current = Path.cwd()
    while current != current.parent:
        if (current / ".claude" / "long-running").exists():
            return current
        current = current.parent
    raise FileNotFoundError("未找到 .claude/long-running 目录")


def find_claude_cli() -> Tuple[str, str]:
    """
    查找 node.exe 和 cli.js 路径

    Returns:
        Tuple[str, str]: (node_exe_path, cli_js_path)
    """
    # 尝试通过 which/where 找 claude 命令
    claude_cmd = shutil.which("claude")

    if claude_cmd:
        claude_dir = Path(claude_cmd).parent
        cli_js = (
            claude_dir / "node_modules" / "@anthropic-ai" / "claude-code" / "cli.js"
        )

        if cli_js.exists():
            # 找 node.exe：优先 claude 同目录
            node_exe = claude_dir / "node.exe"
            if node_exe.exists():
                return str(node_exe), str(cli_js)

            # 否则使用 PATH 中的 node
            node_cmd = shutil.which("node")
            if node_cmd:
                return node_cmd, str(cli_js)

    # 回退到硬编码路径
    node_exe = r"C:\nvm4w\nodejs\node.exe"
    cli_js = r"D:\software\conda\node_modules\@anthropic-ai\claude-code\cli.js"

    if not Path(node_exe).exists():
        raise FileNotFoundError(f"未找到 node.exe: {node_exe}")
    if not Path(cli_js).exists():
        raise FileNotFoundError(f"未找到 cli.js: {cli_js}")

    return node_exe, cli_js


def load_feature_list(path: Path) -> Dict[str, Any]:
    """加载 feature_list.json"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_feature_list(path: Path, data: Dict[str, Any]) -> None:
    """保存 feature_list.json（使用 ensure_ascii=False）"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_next_task(
    feature_list: Dict[str, Any], task_id: str = None
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Get next pending task or specific task by ID

    Args:
        feature_list: Feature list dict
        task_id: Optional specific task ID to run

    Returns:
        Optional[Tuple[Dict, str]]: (task_dict, category_id) or None
    """
    for category in feature_list.get("categories", []):
        category_id = category.get("id", "")
        for feature in category.get("features", []):
            # If task_id specified, find that specific task
            if task_id:
                if feature.get("id") == task_id:
                    feature["status"] = "in_progress"
                    return feature, category_id
            else:
                # Otherwise get first pending task
                if feature.get("status") == "pending":
                    feature["status"] = "in_progress"
                    return feature, category_id
    return None


def update_task_status(feature_list: Dict[str, Any], task_id: str, status: str) -> bool:
    """
    更新任务状态

    Returns:
        bool: 是否成功更新
    """
    for category in feature_list.get("categories", []):
        for feature in category.get("features", []):
            if feature.get("id") == task_id:
                feature["status"] = status
                return True
    return False


def build_prompt(task: Dict[str, Any]) -> str:
    """构建发送给 Claude 的 prompt"""
    task_id = task.get("id", "")
    title = task.get("title", "")
    description = task.get("description", "")
    criteria = task.get("acceptance_criteria", [])
    steps = task.get("verification_steps", [])

    criteria_text = "\n  - ".join(criteria) if criteria else "无"
    steps_text = "\n  - ".join(steps) if steps else "无"

    prompt = f"""你是一个专业的软件开发助手。请完成以下任务：

任务 ID: {task_id}
任务标题: {title}
任务描述: {description}

验收标准:
  - {criteria_text}

验证步骤:
  - {steps_text}

重要要求：
1. 你需要自己完成所有工作，包括：
   - 分析代码结构
   - 实现或修改功能
   - 编写或更新测试
   - 运行测试确保通过

2. 对于后端任务（涉及 backend/ 目录）：
   - 在 backend/ 目录下工作
   - 使用 pytest 运行相关测试
   - 确保测试全部通过

3. 对于前端任务（涉及 frontend/ 目录）：
   - 在 frontend/ 目录下工作
   - 运行 npm run lint 检查代码质量
   - 修复所有 lint 错误
   - 【重要】完成前端功能实现后，必须使用 Chrome DevTools MCP 进行真实浏览器功能测试：
     a. 先确保后端和前端服务已启动（后端 8000 端口，前端 5000 端口）
     b. 使用 chrome-devtools 的 navigate_page 导航到相关页面
     c. 使用 take_snapshot 获取页面快照，确认页面正常加载、无白屏
     d. 使用 list_console_messages(types=["error"]) 检查控制台无报错
     e. 如果涉及表单/按钮交互，使用 fill、click、wait_for 测试关键用户流程
     f. 使用 list_network_requests 验证 API 调用正常
     g. 使用 take_screenshot 保存关键页面截图作为验证证据
     h. 详细测试指南参考: .claude/long-running/CHROME_MCP_TESTING.md

4. 对于 git 操作：
   - 在项目根目录执行
   - git add . 添加所有更改
   - git commit -m "xxx" 提交代码
   - 提交信息格式: "feat(auto): {task_id} - {title}"

5. 每完成一个重要步骤后：
   - 在回复中明确说明你完成了什么
   - 展示关键代码片段（如果有）

工作流程：
1. 仔细阅读验收标准和验证步骤，参考 ".claude/long-running" 目录下的文档
2. 查看相关文件
3. 实现功能
4. 编写/更新测试
5. 运行测试（pytest 或 npm run lint）
6. 修复所有测试错误
7. 如果涉及前端改动，使用 Chrome DevTools MCP 在真实浏览器中验证功能（导航页面、检查控制台错误、验证交互流程、截图留证）
8. 提交代码

请现在开始工作，完成后在回复末尾包含"任务已完成"这四个字。"""

    return prompt


class StreamOutputHandler:
    """File-only output handler with buffered writes - optimized for real-time output."""

    def __init__(
        self,
        file_path: str,
        buffer_size: int = 5,
        flush_interval: float = 0.1,
        enable_terminal: bool = False,
    ):
        r"""
        Args:
            file_path: 输出文件路径
            buffer_size: 缓冲区大小，达到此数量立即刷新（默认5，改为更小值提高实时性）
            flush_interval: 强制刷新间隔秒数（默认0.1，改为更小值提高实时性）
            enable_terminal: 是否启用终端实时输出（默认False）
        """
        self.file_path = file_path
        self.lock = threading.Lock()
        self.buffer = []
        self.file_buffer = []
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval
        self.last_flush = time.time()
        self.char_count = 0
        self.enable_terminal = enable_terminal
        self.output_count = 0
        self.file_handle = open(file_path, "w", encoding="utf-8")

    def write_chunk(self, text: str) -> None:
        """写入文本块到 buffer，定期 flush 到文件 - 优化为实时输出"""
        with self.lock:
            self.buffer.append(text)
            self.file_buffer.append(text)
            self.char_count += len(text)

            # 检查是否需要 flush（达到 buffer 大小或时间间隔）
            now = time.time()

            # 优化：遇到换行符或达到 buffer 大小立即刷新，提高实时性
            has_newline = "\n" in text
            should_flush = (
                has_newline  # 有换行符立即刷新
                or len(self.file_buffer) >= self.buffer_size
                or (now - self.last_flush) >= self.flush_interval
            )

            if should_flush:
                self._flush_to_file()
                # 终端实时输出
                if self.enable_terminal and text.strip():
                    self.output_count += 1
                    # 根据内容类型选择图标
                    if "开始" in text or "启动" in text:
                        prefix = "🔄"
                    elif "完成" in text or "结束" in text:
                        prefix = "✅"
                    elif "错误" in text or "失败" in text:
                        prefix = "❌"
                    elif "正在" in text or "执行" in text:
                        prefix = "⏳"
                    else:
                        prefix = "📝"
                    print(f"{prefix} {text.strip()[:60]}")

    def _flush_to_file(self) -> None:
        """将 buffer 内容写入文件"""
        if self.file_buffer:
            self.file_handle.write("".join(self.file_buffer))
            self.file_handle.flush()
            self.file_buffer = []
            self.last_flush = time.time()

    def write_line(self, line: str) -> None:
        """写入一行（用于错误信息）"""
        with self.lock:
            self.buffer.append(line)
            self._flush_to_file()
            self.file_handle.write(line + "\n")
            self.file_handle.flush()

    def close(self) -> None:
        """关闭文件句柄"""
        with self.lock:
            self._flush_to_file()
            self.file_handle.close()

    def get_output(self) -> str:
        """获取所有输出内容"""
        with self.lock:
            return "".join(self.buffer)

    def get_progress_info(self) -> str:
        """获取进度信息"""
        return f"已接收 {self.char_count} 字符"


def read_stream(stream, handler: StreamOutputHandler, prefix: str = "") -> None:
    """
    读取流并写入 handler（线程函数）

    Args:
        stream: stdout 或 stderr 流
        handler: StreamOutputHandler 实例
        prefix: 每行前缀（用于区分 stdout/stderr）
    """
    try:
        for line in iter(stream.readline, ""):
            if line:
                line = line.rstrip("\n\r")
                if prefix:
                    handler.write_line(f"{prefix}{line}")
                else:
                    handler.write_line(line)
    except Exception as e:
        handler.write_line(f"[ERROR] 读取流异常: {e}")


def check_task_completed(output: str) -> bool:
    """
    检查任务完成标记

    Returns:
        bool: 是否检测到完成标记
    """
    patterns = ["任务已完成", "任务完成", "已完成所有", "TASK_COMPLETED"]
    return any(pattern in output for pattern in patterns)


def run_claude_task(
    node_exe: str,
    cli_js: str,
    prompt: str,
    output_file: str,
    working_dir: str,
    enable_terminal: bool = False,
) -> Tuple[int, str]:
    """
    使用 subprocess.Popen 调用 Claude，使用 stream-json 格式

    Args:
        node_exe: node.exe 路径
        cli_js: cli.js 路径
        prompt: 发送给 Claude 的 prompt
        output_file: 输出文件路径
        working_dir: 工作目录
        enable_terminal: 是否启用终端实时输出

    Returns:
        Tuple[int, str]: (exit_code, output_text)
    """
    handler = StreamOutputHandler(output_file, enable_terminal=enable_terminal)

    env = os.environ.copy()
    env["NODE_NO_WARNINGS"] = "1"
    env["FORCE_COLOR"] = "0"

    process = subprocess.Popen(
        [
            node_exe,
            cli_js,
            "-p",
            "-",
            "--dangerously-skip-permissions",
            "--output-format",
            "stream-json",
            "--include-partial-messages",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=working_dir,
        bufsize=0,
        env=env,
    )

    process.stdin.write(prompt.encode("utf-8"))
    process.stdin.close()

    full_output = []

    def read_stdout():
        try:
            for line in iter(process.stdout.readline, b""):
                if not line:
                    break
                line = line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    msg_type = data.get("type", "")

                    if msg_type == "stream_event":
                        event = data.get("event", {})
                        event_type = event.get("type", "")
                        if event_type == "content_block_delta":
                            delta = event.get("delta", {})
                            text = delta.get("text", "")
                            if text:
                                handler.write_chunk(text)
                                full_output.append(text)
                    elif msg_type == "assistant":
                        for block in data.get("message", {}).get("content", []):
                            if block.get("type") == "text":
                                text = block.get("text", "")
                                if text and text not in "".join(full_output):
                                    handler.write_chunk(text)
                                    full_output.append(text)
                    elif msg_type == "result":
                        result_text = data.get("result", "")
                        if result_text and result_text not in "".join(full_output):
                            handler.write_chunk(result_text)
                            full_output.append(result_text)
                except json.JSONDecodeError:
                    handler.write_line(line)
                    full_output.append(line)
        except Exception as e:
            handler.write_line(f"[ERROR] {e}")

    def read_stderr():
        try:
            for line in iter(process.stderr.readline, b""):
                if not line:
                    break
                line = line.decode("utf-8", errors="replace").strip()
                if line:
                    handler.write_line(f"[STDERR] {line}")
        except Exception as e:
            handler.write_line(f"[ERROR stderr] {e}")

    stdout_thread = threading.Thread(target=read_stdout, daemon=True)
    stderr_thread = threading.Thread(target=read_stderr, daemon=True)

    stdout_thread.start()
    stderr_thread.start()

    process.wait()
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)

    handler.close()

    return process.returncode, "".join(full_output)


def print_banner() -> None:
    """打印启动横幅"""
    print("========================================")
    print("  自动开发循环脚本 (Python)")
    print("========================================")
    print()


def print_stats(feature_list: Dict[str, Any]) -> None:
    """打印特性统计"""
    all_features = []
    for cat in feature_list.get("categories", []):
        all_features.extend(cat.get("features", []))

    total = len(all_features)
    completed = sum(1 for f in all_features if f.get("status") == "completed")
    pending = sum(1 for f in all_features if f.get("status") == "pending")
    in_progress = sum(1 for f in all_features if f.get("status") == "in_progress")

    print("📊 特性统计")
    print(f"  总计: {total}")
    print(f"  ✅ 已完成: {completed}")
    print(f"  🔄 进行中: {in_progress}")
    print(f"  ⏸️  待办: {pending}")

    if total > 0:
        rate = (completed / total) * 100
        print(f"  📈 完成率: {rate:.1f}%")
    print()


def archive_output(output_file: str, task_id: str, log_dir: Path) -> Optional[str]:
    """
    归档输出文件

    Returns:
        Optional[str]: 归档文件路径，如果失败返回 None
    """
    if not Path(output_file).exists():
        return None

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive_file = log_dir / f"claude-output-{task_id}-{timestamp}.txt"

    try:
        shutil.copy(output_file, archive_file)
        Path(output_file).unlink()
        return str(archive_file)
    except Exception as e:
        print(f"⚠️  归档失败: {e}")
        return None


def main() -> int:
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Auto dev loop script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/auto_dev_loop.py              # Run 1 task
  python scripts/auto_dev_loop.py -n 5         # Run 5 tasks
  python scripts/auto_dev_loop.py -t task-001  # Run specific task
  python scripts/auto_dev_loop.py -f feature_list_test.json -t test-001
  python scripts/auto_dev_loop.py -n 10 --delay 5
        """,
    )
    parser.add_argument(
        "-n", "--loop-count", type=int, default=1, help="Loop count (default: 1)"
    )
    parser.add_argument(
        "--delay", type=int, default=3, help="Delay between loops (default: 3)"
    )
    parser.add_argument(
        "-t", "--task-id", type=str, default=None, help="Specific task ID to run"
    )
    parser.add_argument(
        "-f",
        "--feature-list",
        type=str,
        default=None,
        help="Feature list file path (default: .claude/long-running/feature_list.json)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable terminal real-time output"
    )

    args = parser.parse_args()

    print_banner()

    # 查找项目根目录
    try:
        project_root = find_project_root()
        print(f"📂 项目: {project_root}")
        print()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return 1

    # 检查 feature_list.json
    if args.feature_list:
        feature_list_path = Path(args.feature_list)
        if not feature_list_path.is_absolute():
            feature_list_path = project_root / feature_list_path
    else:
        feature_list_path = (
            project_root / ".claude" / "long-running" / "feature_list.json"
        )

    if not feature_list_path.exists():
        print(f"❌ 未找到 {feature_list_path}")
        print("   请先创建配置文件")
        return 1

    print(f"📄 任务文件: {feature_list_path}")
    print()

    # 加载并显示统计
    feature_list = load_feature_list(feature_list_path)
    print_stats(feature_list)

    print("🔄 循环配置")
    print(f"  循环次数: {args.loop_count}")
    print(f"  延迟: {args.delay} 秒")
    print()

    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("按 Ctrl+C 随时退出")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print()

    # 查找 Claude CLI
    try:
        node_exe, cli_js = find_claude_cli()
        print(f"🔧 Node: {node_exe}")
        print(f"🔧 CLI:  {cli_js}")
        print()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return 1

    # 创建日志目录
    log_dir = project_root / ".claude" / "long-running" / "session_history"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"auto-loop-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"

    # 统计
    success_count = 0
    fail_count = 0
    completed_count = 0

    # 开始循环
    # If specific task ID is provided, only run that task once
    actual_loop_count = 1 if args.task_id else args.loop_count

    for i in range(1, actual_loop_count + 1):
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(
            f"📋 循环 {i} / {actual_loop_count}"
            + (f" (task: {args.task_id})" if args.task_id else "")
        )
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print()

        try:
            # 重新加载 feature_list（可能有外部更新）
            feature_list = load_feature_list(feature_list_path)

            # 获取下一个任务
            result = get_next_task(feature_list, args.task_id)
            if not result:
                if args.task_id:
                    print(f"❌ 未找到任务: {args.task_id}")
                else:
                    print("✅ 没有更多 pending 任务")
                break

            task, category_id = result
            task_id = task.get("id", "")
            task_title = task.get("title", "")

            # 保存状态更新（in_progress）
            feature_list["metadata"]["in_progress_features"] = 1
            feature_list["metadata"]["last_updated"] = datetime.now().isoformat()
            save_feature_list(feature_list_path, feature_list)

            print("📌 获取任务")
            print(f"  ID: {task_id}")
            print(f"  标题: {task_title}")
            print()

            # 构建 prompt
            prompt = build_prompt(task)

            # 实时输出文件
            temp_dir = os.environ.get("TEMP", "/tmp")
            output_file = os.path.join(temp_dir, f"claude-output-{task_id}.txt")

            print("📤 调用 Claude Code...")
            print(f"📄 输出文件: {output_file}")
            print(f"   (可在另一个终端查看: Get-Content '{output_file}' -Wait)")
            print()
            print("⏳ Claude 正在执行任务...")
            print("   (详细输出写入文件，终端只显示进度)")
            print()

            # 运行任务
            exit_code, output = run_claude_task(
                node_exe=node_exe,
                cli_js=cli_js,
                prompt=prompt,
                output_file=output_file,
                working_dir=str(project_root),
                enable_terminal=args.verbose,
            )

            print()
            print(
                f"✅ Claude 执行完成 | 输出: {len(output)} 字符 | 退出码: {exit_code}"
            )
            print()

            # 检查完成
            success = check_task_completed(output)

            if success:
                print("✅ 任务完成")
                completed_count += 1
                success_count += 1

                # 记录日志
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"\n### [{i}] {task_id} - {task_title}\n")
                    f.write(f"完成时间: {datetime.now().strftime('%H:%M:%S')}\n")
                    f.write(f"Claude 输出: {len(output)} 字符\n")
                    f.write("\n---\n")

                # 更新状态为 completed
                feature_list = load_feature_list(feature_list_path)
                update_task_status(feature_list, task_id, "completed")
                feature_list["metadata"]["last_updated"] = datetime.now().isoformat()
                save_feature_list(feature_list_path, feature_list)

                print(f"✅ 已完成 {completed_count} 个任务")
            else:
                print("❌ 任务未完成")
                fail_count += 1

                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"\n### [{i}] {task_id} - {task_title}\n")
                    f.write(f"尝试时间: {datetime.now().strftime('%H:%M:%S')}\n")
                    f.write(f"Claude 输出: {len(output)} 字符\n")
                    f.write("\n---\n")

                print("  Task status remains in_progress")

            # 归档输出
            archive_path = archive_output(output_file, task_id, log_dir)
            if archive_path:
                print(f"📄 完整输出已归档: {archive_path}")

        except KeyboardInterrupt:
            print("\n用户中断")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")
            fail_count += 1

            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n### [{i}] 错误\n")
                f.write(f"时间: {datetime.now().strftime('%H:%M:%S')}\n")
                f.write(f"错误: {e}\n")
                f.write("\n---\n")

        print()

        # 循环间隔
        if i < args.loop_count:
            print(f"⏳ 等待 {args.delay} 秒...")
            print()
            time.sleep(args.delay)

    # 最终总结
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("📊 循环完成统计")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print()
    print(f"  总循环: {args.loop_count}")
    print(f"  ✅ 成功: {success_count}")
    print(f"  ❌ 失败: {fail_count}")

    total_run = success_count + fail_count
    if total_run > 0:
        rate = (success_count / total_run) * 100
        print(f"  📈 成功率: {rate:.1f}%")

    print()
    print("📝 日志文件:")
    print(f"  {log_file}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
