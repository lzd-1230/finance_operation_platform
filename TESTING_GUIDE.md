# 🧪 测试脚本快速指南

已创建 8 个测试任务，用于验证自动化脚本功能。

---

## 🚀 快速测试步骤

### 测试 1: 列出所有任务

```bash
# Linux/macOS/Git Bash
./scripts/start-agent.sh --list

# Windows PowerShell
.\scripts\start-agent.ps1 -ListTasks

# Makefile
make agent-list
```

**预期输出**：显示所有 8 个测试任务的列表

---

### 测试 2: 显示下一个任务

```bash
./scripts/start-agent.sh
```

**预期输出**：
- 显示项目统计
- 显示下一个任务 (test-001)
- 显示任务详情、验收标准、验证步骤

---

### 测试 3: Python 工具测试

```bash
# 查看状态
python3 .claude/long-running/feature_manager.py status

# 获取下一个任务ID
python3 .claude/long-running/feature_manager.py next
```

**预期输出**：
- 显示特性统计（8个任务，0%完成）
- 输出: `test-001`

---

### 测试 4: 初始化脚本测试

```bash
bash .claude/long-running/init.sh
```

**预期输出**：
- 运行 9 个步骤
- 检查 Python/Node 环境
- 运行基础测试（如果配置）
- 前端 lint 检查（如果配置）

---

### 测试 5: 循环模式测试（1个任务）

```bash
# Bash
./scripts/start-agent.sh --task-count=1

# PowerShell
.\scripts\start-agent.ps1 -TaskCount 1

# Makefile
make agent-loop-n N=1
```

**预期流程**：
1. 显示 "任务 1/1 : test-001"
2. 显示任务详情
3. 运行初始化（如果未跳过）
4. 提示完成操作
5. 等待按任意键
6. 按键后标记完成
7. 显示 "循环完成！已处理 1 个任务"

**手动测试**：
- 不做任何实际开发
- 直接按任意键继续
- 验证状态更新

---

### 测试 6: 循环模式测试（2个任务）

```bash
./scripts/start-agent.sh --task-count=2
```

**预期流程**：
1. 显示任务 1/2
2. 等待按键 → 标记完成
3. 显示任务 2/2
4. 等待按键 → 标记完成
5. 显示总结：已完成 2 个任务

---

### 测试 7: 手动完成任务测试

```bash
./scripts/start-agent.sh --complete=test-001
```

**预期结果**：
- test-001 状态更新为 "completed"
- 创建会话日志文件
- 元数据统计更新

---

### 测试 8: Makefile 命令测试

```bash
# 测试帮助
make help

# 测试查看任务
make agent

# 如果有 npm，测试 lint
cd frontend && npm run lint
```

---

## 📋 测试任务说明

### test-001: 验证脚本基本功能

**目的**: 测试脚本读取和显示功能

**验证步骤**：
```bash
# 1. 列出任务
./scripts/start-agent.sh --list

# 2. 检查输出包含
# - test-001 到 test-008
# - 所有任务状态为 pending
# - 统计总数为 8
```

**成功标准**：
- ✅ 能够显示所有任务
- ✅ 格式正确（ID、标题、优先级）
- ✅ 统计信息准确

---

### test-002: 验证环境初始化

**目的**: 测试 init.sh 脚本

**验证步骤**：
```bash
# 1. 运行初始化
bash .claude/long-running/init.sh

# 2. 检查步骤执行
# - 步骤1-2: 检查 Python/Node
# - 步骤3-4: 检查依赖
# - 步骤5: 检查数据目录
# - 步骤6: 运行测试（可能失败）
# - 步骤7: 前端 lint（可能失败）
# - 步骤8-9: Git 检查和状态摘要
```

**成功标准**：
- ✅ 所有步骤显示
- ✅ 环境检查正常
- ✅ 最终状态摘要显示

---

### test-003: 验证 Makefile 命令

**目的**: 测试 Makefile 快捷命令

**验证步骤**：
```bash
# 1. 显示帮助
make help

# 2. 查看任务
make agent

# 3. 测试不存在的目标（预期报错）
make nonexistent
```

**成功标准**：
- ✅ make help 显示帮助信息
- ✅ make agent 显示任务
- ✅ 错误目标显示错误

---

### test-004: 验证状态更新

**目的**: 测试任务状态更新功能

**验证步骤**：
```bash
# 1. 查看初始状态
python3 .claude/long-running/feature_manager.py status
# 预期: 8 pending, 0 completed

# 2. 完成一个任务
./scripts/start-agent.sh --complete=test-001

# 3. 查看更新后状态
python3 .claude/long-running/feature_manager.py status
# 预期: 7 pending, 1 completed

# 4. 检查日志文件
cat .claude/long-running/session_history/session_*.md
```

**成功标准**：
- ✅ completed_features 增加 1
- ✅ 会话日志创建
- ✅ 日志内容正确

---

### test-005: 验证会话日志

**目的**: 测试会话日志记录

**验证步骤**：
```bash
# 1. 完成任务
./scripts/start-agent.sh --complete=test-001

# 2. 检查日志文件
ls -la .claude/long-running/session_history/

# 3. 查看日志内容
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
```

**成功标准**：
- ✅ 日志文件存在
- ✅ 包含任务 ID
- ✅ 包含时间戳
- ✅ 包含操作描述

---

### test-006: 验证循环模式

**目的**: 测试自动循环处理

**验证步骤**：
```bash
# 1. 启动循环（2个任务）
./scripts/start-agent.sh --task-count=2

# 2. 观察流程
# - 应显示 "任务 1/2 : test-001"
# - 等待按键
# - 标记完成
# - 自动显示 "任务 2/2 : test-002"

# 3. 第二个任务完成后
# - 显示总结
# - 列出已完成的 2 个任务
```

**成功标准**：
- ✅ 显示实时进度（1/2, 2/2）
- ✅ 自动继续下一个任务
- ✅ 最终显示总结

---

### test-007: 验证 Python 工具

**目的**: 测试 feature_manager.py

**验证步骤**：
```bash
# 1. 运行 status 命令
python3 .claude/long-running/feature_manager.py status

# 2. 运行 next 命令
python3 .claude/long-running/feature_manager.py next

# 3. 运行 update-status 命令
python3 .claude/long-running/feature_manager.py update-status test-001 completed
```

**成功标准**：
- ✅ status 命令正常输出
- ✅ next 命令返回任务ID
- ✅ update-status 无错误

---

### test-008: 验证前端 Lint 集成

**目的**: 测试 init.sh 中的 lint 检查

**验证步骤**：
```bash
# 1. 运行初始化脚本
bash .claude/long-running/init.sh

# 2. 观察步骤 7
# 应该看到 "[7/9] 检查前端代码质量..."
```

**成功标准**：
- ✅ 显示前端代码检查步骤
- ✅ 尝试运行 npm run lint
- ✅ 处理错误（无前端时）

---

## 🎯 快速验证流程

### 5 分钟快速验证

```bash
# 1. 列出任务（30秒）
./scripts/start-agent.sh --list

# 2. 查看统计（30秒）
python3 .claude/long-running/feature_manager.py status

# 3. 测试循环（2分钟）
./scripts/start-agent.sh --task-count=1
# 直接按任意键，不做任何开发

# 4. 检查结果（1分钟）
python3 .claude/long-running/feature_manager.py status
# 应该显示: 7 pending, 1 completed

# 5. 查看日志（1分钟）
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
```

### 完整测试（10分钟）

```bash
# 测试循环模式（2个任务）
./scripts/start-agent.sh --task-count=2

# 第一个任务：按任意键跳过
# 第二个任务：按任意键跳过

# 检查最终状态
python3 .claude/long-running/feature_manager.py status
# 应该显示: 6 pending, 2 completed
```

---

## ✅ 成功标准

### 所有测试通过标准

- [ ] 脚本能够读取 feature_list.json
- [ ] 能够显示任务列表
- [ ] 能够显示任务详情
- [ ] 统计信息准确
- [ ] 状态更新功能正常
- [ ] 会话日志正常创建
- [ ] 循环模式正常工作
- [ ] Python 工具正常执行

### 预期问题

**可能遇到的问题**：
1. **没有 jq**
   - 症状：JSON 解析失败
   - 解决：安装 jq `sudo apt install jq`

2. **没有 Python 3**
   - 症状：Python 命令失败
   - 解决：使用 `python3` 或安装 Python 3

3. **Windows 路径问题**
   - 症状：路径找不到
   - 解决：使用 `.\` 而非 `./`

---

## 🔄 重置测试状态

### 如果需要重新测试

```bash
# 1. 重置 feature_list.json
cp .claude/long-running/feature_list.template.json \
   .claude/long-running/feature_list.json

# 2. 清空会话历史
rm -f .claude/long-running/session_history/*

# 3. 重新填充测试任务
# （重新创建测试任务）
```

---

## 📞 常用命令

```bash
# 查看当前状态
python3 .claude/long-running/feature_manager.py status

# 列出所有任务
./scripts/start-agent.sh --list

# 快速循环测试（1个任务）
./scripts/start-agent.sh --task-count=1 --skip-init

# 完整循环测试（2个任务）
./scripts/start-agent.sh --task-count=2

# Makefile 测试
make help
make agent

# 清理测试状态
# 手动重置 feature_list.json
```

---

**测试时间**: 约 5-15 分钟
**测试任务数**: 8 个
**建议**: 先快速验证（5分钟），再完整测试
