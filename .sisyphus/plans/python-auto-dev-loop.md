# 工作计划：用 Python 脚本替代 PowerShell 自动开发循环脚本

## TL;DR

> **目标**: 创建 Python 版本的 `auto_dev_loop.py` 脚本，替代现有的 PowerShell 版本，解决实时流式输出问题
> 
> **交付物**:
> - `scripts/auto_dev_loop.py` — Python 自动开发循环脚本
> - 支持实时输出到临时文件
> - 通过 subprocess 调用 Claude Code CLI
> 
> **预计工作量**: Medium
> **并行执行**: NO (单文件任务)

---

## 背景

### 原始问题
PowerShell 版本的 `auto-dev-loop.ps1` 脚本存在以下问题：
1. `-p "long_prompt"` 方式在长/复杂 prompt 下会卡住无输出
2. `cmd /c type pipe` 方式会缓冲 stdout，无实时输出
3. PowerShell 5.x 的编码和语法问题复杂

### 解决方案
用 Python 重写，利用 `subprocess.Popen` 的成熟管道支持：
- 通过 `stdin=PIPE` 传入 prompt
- 使用多线程实时读取 `stdout` 和 `stderr`
- 同时写入临时文件和控制台
- Python 处理 UTF-8 编码更简单可靠

### 用户要求
- 使用 `quant` conda 环境
- 测试流式输出到临时文件的功能

---

## 工作目标

### 核心目标
创建 `scripts/auto_dev_loop.py` 脚本，实现：
1. 读取 `feature_list.json`，获取 pending 任务
2. 调用 Claude Code CLI 执行任务
3. **实时流式输出到临时文件和控制台**
4. 检测任务完成，更新任务状态

### 具体交付物
- `scripts/auto_dev_loop.py` — 完整的 Python 脚本

### 完成定义
- [ ] 脚本能在 `quant` conda 环境运行
- [ ] 能成功调用 Claude Code CLI
- [ ] 实时输出同时写入临时文件和控制台
- [ ] 用户可以在另一个终端用 `Get-Content $file -Wait` 实时监控
- [ ] 任务完成后正确更新 `feature_list.json`

---

## 验证策略

### 测试决策
- **测试框架**: pytest (如果需要)
- **自动化测试**: 无 (手动功能测试)
- **代理执行 QA**: YES

### Agent-Executed QA Scenarios

**Scenario 1: 短 prompt 执行与实时输出**
```
Tool: Bash (运行 Python 脚本)
Preconditions: quant conda 环境已激活, Claude CLI 可用
Steps:
  1. conda activate quant
  2. python scripts/auto_dev_loop.py --loop-count 1 --delay 1
  3. 脚本应该：获取 pending 任务 → 调用 Claude → 实时显示输出 → 检测完成
  4. 检查临时文件: %TEMP%\claude-output-{task_id}.txt 应该有内容
Expected Result: 任务执行成功，临时文件有实时输出
Evidence: 终端输出截图, 临时文件内容
```

**Scenario 2: 长复杂 prompt 执行**
```
Tool: Bash
Preconditions: test-004 或后续 pending 任务存在
Steps:
  1. 运行 python scripts/auto_dev_loop.py --loop-count 1
  2. 在另一个终端运行: Get-Content $env:TEMP\claude-output-*.txt -Wait
  3. 验证输出是实时逐行出现，不是最后一次性出现
Expected Result: 长 prompt 正常执行，实时输出正常
Evidence: 两个终端的截图对比
```

**Scenario 3: 2 次循环完整测试**
```
Tool: Bash
Preconditions: 至少有 2 个 pending 任务
Steps:
  1. 运行 python scripts/auto_dev_loop.py --loop-count 2 --delay 3
  2. 两次任务都应该成功完成
  3. feature_list.json 应该更新两个任务状态为 completed
Expected Result: 2 个任务完成，状态正确更新
Evidence: feature_list.json 最终状态
```

---

## 执行策略

### 依赖关系
单文件任务，顺序执行即可。

### 推荐代理配置
- **Category**: `quick` 或 `unspecified-low`
- **Skills**: 无特殊技能需求
- **理由**: 这是一个单一 Python 脚本创建任务，逻辑清晰

---

## TODOs

- [x] 1. 创建 `scripts/auto_dev_loop.py` Python 脚本

  **要做什么**:
  - 创建完整的 Python 脚本，包含以下功能模块：
    1. `find_project_root()` — 查找项目根目录
    2. `find_claude_cli()` — 查找 node.exe 和 cli.js 路径
    3. `load_feature_list()` / `save_feature_list()` — JSON 读写
    4. `get_next_task()` — 获取下一个 pending 任务
    5. `update_task_status()` — 更新任务状态
    6. `build_prompt()` — 构建发送给 Claude 的 prompt
    7. `StreamOutputHandler` — 实时输出处理类（写入文件+控制台）
    8. `run_claude_task()` — 使用 subprocess.Popen 调用 Claude
    9. `check_task_completed()` — 检查任务完成标记
    10. `main()` — 主函数，处理命令行参数和循环逻辑

  **关键技术点**:
  - 使用 `subprocess.Popen(stdin=PIPE, stdout=PIPE, stderr=PIPE)`
  - prompt 通过 `process.stdin.write()` 写入，然后 `process.stdin.close()`
  - 使用 `threading.Thread` 分别读取 stdout 和 stderr
  - 使用 `for line in iter(process.stdout.readline, "")` 逐行读取
  - 文件写入使用 `"a"` 模式 + `flush()` 确保实时写入
  - JSON 使用 `ensure_ascii=False` 保留中文字符

  **命令行参数**:
  - `-n/--loop-count`: 循环次数，默认 1
  - `--delay`: 循环间隔秒数，默认 3

  **不要做**:
  - 不要使用 asyncio（subprocess + threading 足够简单）
  - 不要过度复杂的错误处理

  **Acceptance Criteria**:
  - [ ] 脚本语法正确，可以 `python scripts/auto_dev_loop.py --help` 运行
  - [ ] 能找到项目根目录和 Claude CLI
  - [ ] 能读取和更新 feature_list.json
  - [ ] subprocess 能正确调用 Claude 并传入 prompt
  - [ ] 输出实时写入临时文件和控制台

  **Commit**: YES
  - Message: `feat(scripts): add Python auto-dev-loop.py for real-time streaming`
  - Files: `scripts/auto_dev_loop.py`

- [x] 2. 测试脚本功能

  **要做什么**:
  1. 激活 quant conda 环境
  2. 运行单次循环测试：`python scripts/auto_dev_loop.py --loop-count 1`
  3. 验证实时输出（在另一个终端监控临时文件）
  4. 验证 feature_list.json 状态更新

  **测试命令**:
  ```bash
  # Terminal 1: 运行脚本
  conda activate quant
  python scripts/auto_dev_loop.py --loop-count 1
  
  # Terminal 2: 实时监控输出文件
  Get-Content $env:TEMP\claude-output-*.txt -Wait
  ```

  **Acceptance Criteria**:
  - [ ] 任务成功执行
  - [ ] 临时文件有实时输出（不是最后一次性写入）
  - [ ] feature_list.json 状态正确更新

  **Commit**: NO (测试验证)

- [x] 3. 重置 test-004 为 pending，运行完整 2 次循环测试

  **要做什么**:
  1. 将 feature_list.json 中 test-004 的状态从 `in_progress` 改为 `pending`
  2. 运行 `python scripts/auto_dev_loop.py --loop-count 2 --delay 3`
  3. 验证 2 个任务都成功完成

  **Acceptance Criteria**:
  - [ ] 2 个任务成功执行并完成
  - [ ] feature_list.json 中两个任务状态变为 `completed`
  - [ ] 两次循环的输出都归档到 session_history/

  **Commit**: YES (如果修改了 feature_list.json)
  - Message: `test: reset test-004 for auto-dev-loop testing`
  - Files: `.claude/long-running/feature_list.json`

---

## 成功标准

### 验证命令
```bash
# 检查脚本存在且可运行
conda activate quant
python scripts/auto_dev_loop.py --help

# 运行测试
python scripts/auto_dev_loop.py --loop-count 2 --delay 3
```

### 最终检查清单
- [x] `scripts/auto_dev_loop.py` 存在且可运行
- [x] 实时输出到临时文件功能正常
- [x] 2 次循环测试通过
- [x] feature_list.json 状态更新正确
- [x] 旧测试脚本清理（可选）
