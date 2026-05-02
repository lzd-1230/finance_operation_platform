# 长运行 Agent 自动化脚本使用说明

用于自动循环处理长运行 Agent 任务，自动执行开发、测试流程。

## 📋 目录

1. [脚本功能](#脚本功能)
2. [快速开始](#快速开始)
3. [使用场景](#使用场景)
4. [完整工作流](#完整工作流)
5. [自动化循环](#自动化循环)

---

## 脚本功能

### start-agent.sh (Linux/macOS/Git Bash)

```bash
scripts/start-agent.sh [选项]
```

**功能**：
- 自动读取 feature_list.json
- 显示特性统计和下一个任务
- 运行初始化脚本
- 提供任务完成标记功能
- 记录会话日志
- 可选自动启动 Claude Code

### start-agent.ps1 (Windows PowerShell)

```powershell
.\scripts\start-agent.ps1 [选项]
```

**功能**：同上，适配 Windows PowerShell 环境

---

## 快速开始

### 1. 准备环境

确保项目已配置长运行框架：

```bash
# 检查配置文件
ls .claude/long-running/feature_list.json
ls .claude/long-running/progress.md
```

### 2. 查看所有任务

```bash
# Linux/macOS
./scripts/start-agent.sh --list

# Windows PowerShell
.\scripts\start-agent.ps1 -ListTasks
```

**输出示例**：
```
========================================
  长运行 Agent 自动化工作流
========================================

📊 特性统计
  总计: 5
  ✅ 已完成: 2
  🔄 进行中: 0
  ⏸️  待办: 3
  🚫 被阻塞: 0
  📈 完成率: 40.0%

📁 核心功能
  ⏸️  core-001: LLM Agent 基础实现 [critical]
  ✅  core-002: 回测会话管理 [critical]
  ⏸️  core-003: 状态持久化 [high]
```

### 3. 开始下一个任务

```bash
# Linux/macOS
./scripts/start-agent.sh

# Windows PowerShell
.\scripts\start-agent.ps1
```

**输出示例**：
```
========================================
  长运行 Agent 自动化工作流
========================================

📊 特性统计
  总计: 5
  ✅ 已完成: 2
  🔄 进行中: 0
  ⏸️  待办: 3
  📈 完成率: 40.0%

🎯 下一个任务

  ID: core-001
  标题: LLM Agent 基础实现
  优先级: critical
  预计会话: 2 个

📝 描述
  实现基于GPT-4o-mini的LLM交易智能体

✅ 验收标准
  - 能够接收市场状态输入
  - 能够输出交易动作 (-1.0 到 1.0)
  - 包含推理过程输出
  - 通过单元测试

🧪 验证步骤
  - 运行 tests/llm/test_llm_agent.py
  - 验证输出格式符合JSON schema
  - 检查推理过程日志

📁 相关文件
  - backend/agents/llm_agent.py
  - backend/agents/llm/client.py

🚀 运行初始化脚本...
[运行初始化...]

📋 下一步操作:

1. 在 Claude Code 中完成当前任务
2. 运行测试验证:
   cd backend && pytest tests/<模块>/ -v
   cd frontend && npm run lint
3. 提交代码:
   git add .
   git commit -m 'feat(scope): description'
4. 标记任务完成:
   ./scripts/start-agent.sh --complete=core-001
5. 运行脚本处理下一个任务:
   ./scripts/start-agent.sh --continue
```

---

## 使用场景

### 场景1: 标准开发流程

```bash
# 1. 启动任务
./scripts/start-agent.sh

# 2. 在 Claude Code 中完成开发

# 3. 运行测试
cd backend
pytest tests/llm/test_llm_agent.py -v
cd ../frontend
npm run lint

# 4. 提交代码
git add .
git commit -m "feat(llm): 实现LLM Agent基础功能"

# 5. 标记任务完成
./scripts/start-agent.sh --complete=core-001

# 6. 处理下一个任务
./scripts/start-agent.sh --continue
```

### 场景2: 跳过初始化

```bash
# 如果已经运行过初始化，跳过
./scripts/start-agent.sh --skip-init

# 或 PowerShell
.\scripts\start-agent.ps1 -SkipInit
```

### 场景3: 自动启动 Claude Code

```bash
# 完成初始化后自动启动 Claude Code
./scripts/start-agent.sh --continue

# Windows PowerShell
.\scripts\start-agent.ps1 -Continue
```

**注意**：需要 `claude` 命令在 PATH 中可用。

---

## 完整工作流

### 单个任务的标准流程

```
┌─────────────────────────────────────┐
│ 1. 运行脚本显示任务            │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 2. 运行初始化（可选）         │
│    - 检查环境                  │
│    - 安装依赖                  │
│    - 运行基础测试                │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 3. 在 Claude Code 中开发         │
│    - 实现功能                  │
│    - 编写测试                  │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 4. 运行测试验证                │
│    - pytest tests/...           │
│    - npm run lint              │
│    - Chrome MCP 测试           │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 5. Git 提交                   │
│    - git add .                 │
│    - git commit                │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 6. 标记任务完成                │
│    --complete=task-id            │
└──────────────┬───────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│ 7. 记录会话日志                │
│    - 保存到 session_history/     │
└──────────────┬───────────────────┘
               │
               ▼
         返回步骤1处理下一个任务
```

---

## 自动化循环

### 方法1: 使用 while 循环

创建 `scripts/auto-loop.sh`:

```bash
#!/bin/bash
# 自动循环处理所有待办任务

while true; do
    # 运行脚本获取下一个任务
    ./scripts/start-agent.sh

    # 检查是否还有任务
    if ! ./scripts/start-agent.sh --list | grep -q "⏸️"; then
        echo "✅ 所有任务已完成！"
        break
    fi

    # 等待用户确认继续
    read -p "按 Enter 继续下一个任务，或 Ctrl+C 退出..."
done
```

### 方法2: 递归自动化

创建 `scripts/auto-continue.sh`:

```bash
#!/bin/bash
# 自动递归处理任务，每个任务完成后暂停确认

./scripts/start-agent.sh "$@"

# 读取当前进度
current_feature=$(python3 .claude/long-running/feature_manager.py next)

if [[ -n "$current_feature" ]]; then
    echo ""
    echo "========================================"
    echo "当前任务完成后，将自动继续下一个任务"
    echo "========================================"
    echo ""
    read -p "按 Enter 标记当前任务完成并继续，或 Ctrl+C 退出..."

    # 标记当前任务完成
    ./scripts/start-agent.sh --complete="$current_feature"

    # 递归处理下一个任务
    exec $0 "$@"
else
    echo ""
    echo "✅ 所有任务已完成！"
fi
```

### 方法3: Makefile 集成

在项目根目录创建 `Makefile`:

```makefile
.PHONY: task next complete loop

# 显示下一个任务
task:
	@./scripts/start-agent.sh

# 标记任务完成
complete:
	@read -p "输入要完成的任务ID: " task_id; \
	./scripts/start-agent.sh --complete=$$task_id

# 继续下一个任务
next: complete
	@./scripts/start-agent.sh --continue

# 循环处理所有任务
loop:
	@while ./scripts/start-agent.sh --list | grep -q "⏸️"; do \
		./scripts/start-agent.sh --continue; \
		read -p "按 Enter 继续..."; \
	done
	@echo "✅ 所有任务已完成！"
```

**使用**：
```bash
make task        # 查看下一个任务
make complete    # 标记完成
make next       # 完成并继续
make loop       # 循环处理所有
```

---

## 命令参考

### Linux/macOS (start-agent.sh)

| 命令 | 说明 |
|-----|------|
| `./scripts/start-agent.sh` | 显示下一个任务并运行初始化 |
| `./scripts/start-agent.sh --list` | 列出所有任务 |
| `./scripts/start-agent.sh --skip-init` | 跳过初始化脚本 |
| `./scripts/start-agent.sh --continue` | 完成初始化后启动 Claude Code |
| `./scripts/start-agent.sh --complete=ID` | 标记指定任务完成 |
| `./scripts/start-agent.sh -h` | 显示帮助 |

### Windows PowerShell (start-agent.ps1)

| 命令 | 说明 |
|-----|------|
| `.\scripts\start-agent.ps1` | 显示下一个任务并运行初始化 |
| `.\scripts\start-agent.ps1 -ListTasks` | 列出所有任务 |
| `.\scripts\start-agent.ps1 -SkipInit` | 跳过初始化脚本 |
| `.\scripts\start-agent.ps1 -Continue` | 完成初始化后启动 Claude Code |
| `.\scripts\start-agent.ps1 -CompleteTask ID` | 标记指定任务完成 |

---

## 会话日志

脚本会自动记录会话到 `.claude/long-running/session_history/`：

**文件命名**：`session_YYYYMMDD.md`

**内容格式**：

```markdown
### Session 2025-02-12 - 时间记录

**🎯 任务**: core-001

**[10:00:00]** 会话开始

开始处理特性: LLM Agent 基础实现

---

**[12:30:00]** 任务完成

特性已标记为完成状态

---
```

---

## 故障排查

### 问题1: 找不到 feature_list.json

**错误**：
```
❌ 特性列表文件不存在
```

**解决**：
```bash
# 确保在项目根目录
cd /path/to/project

# 或创建 feature_list.json
cp .claude/long-running/feature_list.template.json \
   .claude/long-running/feature_list.json
```

### 问题2: 权限错误

**错误**：
```
bash: ./scripts/start-agent.sh: Permission denied
```

**解决**：
```bash
chmod +x scripts/start-agent.sh
```

### 问题3: Python 依赖错误

**错误**：
```
ModuleNotFoundError: No module named 'json'
```

**解决**：
```bash
# 安装 Python 3
sudo apt install python3  # Ubuntu/Debian
brew install python3         # macOS
```

---

## 最佳实践

### 1. 每个会话开始前

```bash
# 运行脚本查看任务
./scripts/start-agent.sh

# 记录当前任务ID
# 例如: core-001
```

### 2. 开发过程中

- 在 Claude Code 中完成功能实现
- 频繁运行测试验证
- 保持代码提交

### 3. 每个会话结束时

```bash
# 标记任务完成
./scripts/start-agent.sh --complete=core-001

# 查看会话日志
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
```

### 4. 自动化建议

- 使用别名简化命令
- 集成到 Makefile
- 创建快捷脚本

**示例别名**（添加到 `~/.bashrc`）：

```bash
alias agent-next='cd $(git rev-parse --show-toplevel) && ./scripts/start-agent.sh'
alias agent-done='cd $(git rev-parse --show-toplevel) && ./scripts/start-agent.sh --complete'
alias agent-continue='cd $(git rev-parse --show-toplevel) && ./scripts/start-agent.sh --continue'
```

---

## 相关文档

- [长运行框架 README](../.claude/long-running/README.md)
- [快速参考](../.claude/long-running/QUICK_REFERENCE.md)
- [项目 CLAUDE.md](../CLAUDE.md)
