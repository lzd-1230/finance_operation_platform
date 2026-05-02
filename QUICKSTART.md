# 长运行 Agent - 快速启动指南

一分钟上手长运行 Agent 自动化工作流。

## 🚀 三步开始

### 1️⃣ 查看下一个任务

```bash
# 使用 Makefile（推荐）
make agent

# 或使用脚本
./scripts/start-agent.sh --list
```

### 2️⃣ 开始开发

```bash
# 运行初始化
make init

# 或
./scripts/start-agent.sh
```

### 3️⃣ 完成并继续

```bash
# 完成当前任务并继续下一个
make agent-next ID=core-001

# 或
./scripts/start-agent.sh --complete=core-001
./scripts/start-agent.sh --continue
```

---

## 📋 常用命令速查

| 任务 | Makefile | 脚本命令 |
|-----|-----------|-----------|
| 查看任务 | `make agent` | `./scripts/start-agent.sh` |
| 列出所有 | `make agent-list` | `./scripts/start-agent.sh --list` |
| 标记完成 | `make agent-next ID=xxx` | `./scripts/start-agent.sh --complete=xxx` |
| 继续下一个 | `make agent-next` | `./scripts/start-agent.sh --continue` |
| 循环处理 | `make agent-loop` | 自定义循环脚本 |

---

## 🔄 完整工作流示例

```bash
# 每日开发循环

# 早上开始：查看任务
make agent

# 显示输出：
# 🎯 下一个任务: core-001
# 标题: LLM Agent 基础实现
# 优先级: critical

# 开发：在 Claude Code 中完成
# （打开 Claude Code，实现功能）

# 测试：运行验证
make test-unit      # 单元测试
make lint          # 前端检查
make type-check    # 类型检查

# 提交：保存代码
make commit
# 输入: feat(llm): 实现LLM Agent基础功能

# 完成：标记任务
make agent-next ID=core-001

# 继续下一个任务
make agent

# 重复...
```

---

## ⚡ 快捷别名（可选）

添加到 `~/.bashrc` 或 `~/.zshrc`：

```bash
# Agent 工作流别名
alias ag='make agent'
alias agl='make agent-list'
alias agn='make agent-next'
alias agg='make agent-loop'

# 测试别名
alias ut='make test-unit'
alias it='make test-integration'
alias lt='make lint'

# Git 别名
alias gs='make status'
alias gc='make commit'
alias gp='make push'
```

**使用**：
```bash
ag       # 查看下一个任务
agl      # 列出所有
ut       # 运行单元测试
lt       # Lint 检查
gc       # Git 提交
agn      # 完成并继续
```

---

## 🔄 循环模式

自动处理所有待办任务：

```bash
make agent-loop
```

**工作流程**：
1. 显示下一个任务
2. 提示按 Enter 开始
3. 等待完成
4. 提示按 Enter 标记完成
5. 自动继续下一个
6. 重复直到所有任务完成

**随时按 Ctrl+C 退出**

---

## 📱 每日工作流模板

### 开始工作日

```bash
# 1. 拉取最新代码
git pull
make init

# 2. 查看今日任务
make agent
# 记录: 今日任务 core-001, core-002

# 3. 开始第一个任务
# 在 Claude Code 中打开项目
```

### 开发中

```bash
# 频繁测试
ut                    # 单元测试
make test              # 全部测试

# 前端检查
lt                    # Lint

# 随时保存
git add .
git commit -m "wip: working on xxx"
```

### 结束工作日

```bash
# 1. 完成当前任务
make agent-next ID=core-001
gc
# 输入: feat(llm): 实现LLM Agent基础功能

# 2. 推送代码
git push

# 3. 记录今日进度
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
```

---

## 🎯 典型使用场景

### 场景1: 新功能开发

```bash
# 1. 查看任务
make agent

# 2. 运行初始化
make init

# 3. Claude Code 中开发
# （实现功能）

# 4. 测试验证
cd backend && pytest tests/llm/ -v
cd ../frontend && npm run lint

# 5. 提交代码
make commit

# 6. 标记完成
make agent-next ID=core-001
```

### 场景2: Bug 修复

```bash
# 1. 查看相关任务
make agent-list | grep "fix"

# 2. 创建修复分支
git checkout -b fix/issue-123

# 3. 修复 Bug
# （在 Claude Code 中修复）

# 4. 验证修复
make test

# 5. 提交
make commit
# 输入: fix(llm): 修复WebSocket连接问题

# 6. 合并主分支
git checkout main
git merge fix/issue-123
git push
```

### 场景3: 代码审查准备

```bash
# 1. 确保所有测试通过
make test

# 2. 确保 Lint 通过
make lint
make type-check

# 3. 构建前端
make build-frontend

# 4. 检查 Git 状态
make status

# 5. 推送审查分支
git push origin feature-branch
```

---

## 📊 进度跟踪

### 查看完成进度

```bash
# 显示特性统计
make agent

# 或直接使用 Python 工具
python3 .claude/long-running/feature_manager.py status
```

### 查看会话历史

```bash
# 今日会话
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md

# 所有会话
ls -la .claude/long-running/session_history/
```

### Git 日志

```bash
# 最近提交
make status

# 或
git log --oneline -10 --graph
```

---

## 🆘 快速修复

### 测试失败

```bash
# 快速修复循环
while ! make test-unit; do
    echo "测试失败，修复中..."
    # 在 Claude Code 中修复
    read -p "修复后按 Enter 重试..."
done
```

### Lint 错误

```bash
# 自动修复
make lint-fix

# 手动修复后验证
make lint
```

### 环境问题

```bash
# 完全重新初始化
make clean
make init
```

---

## 💡 高效技巧

### 1. 并行测试

```bash
# 后端和前端测试并行运行
make test & make lint &
wait
```

### 2. 后台服务

```bash
# 启动服务并继续工作
cd backend && uvicorn api.main:app --port 8000 &
cd frontend && npm run dev &

# 继续开发
make agent
```

### 3. 快速切换任务

```bash
# 创建快速切换脚本
cat > switch-task.sh << 'EOF'
#!/bin/bash
make agent
read -p "切换到任务ID: " task_id
make init
echo "切换到任务: $task_id"
EOF

chmod +x switch-task.sh
./switch-task.sh
```

---

## 📞 获取帮助

```bash
# Makefile 帮助
make help

# 脚本帮助
./scripts/start-agent.sh -h

# 查看完整文档
cat scripts/README.md
```

---

## 相关文档

- [脚本使用说明](scripts/README.md)
- [长运行框架 README](.claude/long-running/README.md)
- [项目 CLAUDE.md](CLAUDE.md)
