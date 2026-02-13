# 长运行 Agent 循环模式使用说明

循环模式允许自动处理指定数量的任务，每个任务完成后自动继续下一个。

## 🎯 功能说明

### 核心特性

- ✅ **自动循环**：指定要完成的任务数量，脚本自动处理
- ✅ **任务追踪**：显示当前进度（例如：任务 2/5）
- ✅ **会话记录**：自动记录每个任务到 session_history
- ✅ **状态更新**：自动更新 feature_list.json 状态
- ✅ **手动确认**：每个任务完成后按任意键继续

### 使用场景

**适合**：
- 📋 每日批量处理任务（例如：今天完成 3 个任务）
- 🔄 连续开发流程（不需要频繁重新运行脚本）
- 📊 进度追踪（清晰的完成进度显示）
- 🎯 目标驱动（设定每日/每周目标）

**不适合**：
- 单个紧急 Bug 修复
- 需要长时间调研的任务
- 需要外部依赖的任务

---

## 🚀 快速开始

### PowerShell (Windows)

```powershell
# 循环处理 3 个任务
.\scripts\start-agent.ps1 -TaskCount 3

# 跳过初始化
.\scripts\start-agent.ps1 -TaskCount 3 -SkipInit
```

### Bash (Linux/macOS/Git Bash)

```bash
# 循环处理 3 个任务
./scripts/start-agent.sh --task-count=3

# 跳过初始化
./scripts/start-agent.sh --task-count=3 --skip-init
```

---

## 📋 执行流程

### 步骤1: 启动循环

```bash
./scripts/start-agent.sh --task-count=3
```

**输出示例**：

```
========================================
  长运行 Agent 自动化工作流
========================================

📂 项目根目录: /path/to/project

📊 特性统计
  总计: 10
  ✅ 已完成: 5
  🔄 进行中: 0
  ⏸️  待办: 5
  📈 完成率: 50.0%

🔄 循环模式: 将处理 3 个任务
```

### 步骤2: 任务 1/3

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 任务 1/3 : core-001
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🎯 下一个任务

  ID: core-001
  标题: LLM Agent 基础实现
  优先级: critical
  预计会话: 2 个

📝 描述
  实现基于GPT-4o-mini的LLM交易智能体

✅ 验收标准
  - 能够接收市场状态输入
  - ...

🚀 运行初始化脚本...
[运行初始化...]

📋 完成以下操作后按任意键继续:
1. 在 Claude Code 中完成任务: core-001
2. 运行测试验证:
   cd backend && pytest tests/<模块>/ -v
   cd frontend && npm run lint
3. 提交代码:
   git add .
   git commit -m 'feat(scope): description'

⏳ 等待任务完成...
   按 Ctrl+C 随时退出
   完成后按任意键继续下一个任务...
```

**你在 Claude Code 中完成开发**：
1. 实现功能
2. 运行测试
3. 提交代码
4. 按任意键

### 步骤3: 标记完成并继续

按任意键后：

```
✅ 标记任务完成: core-001

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 任务 2/3 : core-002
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[显示下一个任务...]
```

### 步骤4: 完成所有任务

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ 循环完成！已处理 3 个任务
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 已完成的任务:
  ✅ core-001
  ✅ core-002
  ✅ core-003
```

---

## 🎮 交互示例

### 场景1: 正常完成流程

```
用户: ./scripts/start-agent.sh --task-count=3

脚本: 显示任务 1/3 : core-001
用户: [在 Claude Code 中完成开发]
用户: [按任意键]
脚本: ✅ 标记完成
脚本: 显示任务 2/3 : core-002
用户: [在 Claude Code 中完成开发]
用户: [按任意键]
脚本: ✅ 标记完成
脚本: 显示任务 3/3 : core-003
用户: [在 Claude Code 中完成开发]
用户: [按任意键]
脚本: ✅ 标记完成
脚本: ✅ 循环完成！
```

### 场景2: 任务不足

```
用户: ./scripts/start-agent.sh --task-count=5

脚本: 🔄 循环模式: 将处理 5 个任务
脚本: 任务 1/5 : core-001
[用户完成]
脚本: 任务 2/5 : core-002
[用户完成]
脚本: 任务 3/5 : core-003
[用户完成]
脚本: ✅ 没有更多待办任务！
脚本: ✅ 循环完成！已处理 3 个任务
[实际只完成了 3 个，因为只有这些待办任务]
```

### 场景3: 中途退出

```
脚本: 任务 1/3 : core-001
用户: [按 Ctrl+C]
[脚本终止，保存已完成状态]
```

---

## 📊 会话记录

循环模式会自动记录每个任务到 `.claude/long-running/session_history/session_YYYYMMDD.md`：

```markdown
### Session 2025-02-12 - 时间记录

**🎯 任务**: core-001

**[10:00:00]** 任务开始

开始处理特性

---

**[12:30:00]** 任务完成

特性已标记为完成状态

---

**🎯 任务**: core-002

**[13:00:00]** 任务开始

开始处理特性

---

**[15:30:00]** 任务完成

特性已标记为完成状态

---
```

---

## 💡 最佳实践

### ✅ DO

1. **合理设置任务数**
   ```bash
   # 每日建议：2-4 个任务
   ./scripts/start-agent.sh --task-count=3

   # 根据任务复杂度调整
   # 简单任务：5-10 个
   # 复杂任务：1-2 个
   ```

2. **每个任务完整完成**
   - ✅ 实现所有功能
   - ✅ 运行所有测试
   - ✅ 提交代码
   - ✅ 验收标准全部满足

3. **记录任务时间**
   ```bash
   # 会话日志会记录时间戳
   # 方便后续回顾和分析
   cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
   ```

4. **中途休息**
   - 完成几个任务后休息
   - 或按 Ctrl+C 退出，稍后继续

### ❌ DON'T

1. **不要设置过高任务数**
   ```bash
   # ❌ 不推荐
   ./scripts/start-agent.sh --task-count=20

   # 导致：匆忙、质量下降、疲劳
   ```

2. **不要跳过测试**
   - 每个任务必须运行测试
   - 确保代码质量

3. **不要忽略验收标准**
   - 确保所有验收标准满足
   - 不要半途标记完成

---

## 🔄 与其他模式对比

| 模式 | 命令 | 适用场景 |
|-----|------|---------|
| **单个任务** | `./scripts/start-agent.sh` | 需要手动控制，灵活 |
| **循环模式** | `--task-count=N` | 批量处理，目标驱动 |
| **手动完成** | `--complete=ID` | 精确控制，特定任务 |
| **列表查看** | `--list` | 了解所有任务 |

---

## 🎯 使用建议

### 每日工作流

```bash
# 早上开始：设置今日目标
./scripts/start-agent.sh --task-count=3

# 循环处理 3 个任务
# 每个任务完成后休息一下

# 下午继续：如果还有任务
./scripts/start-agent.sh --task-count=2

# 结束工作日：查看会话日志
cat .claude/long-running/session_history/session_$(date +%Y%m%d).md
```

### 周目标

```bash
# 周一：查看本周任务
./scripts/start-agent.sh --list

# 设定每日目标（例如每天 3 个）
# 周一：./scripts/start-agent.sh --task-count=3
# 周二：./scripts/start-agent.sh --task-count=3
# ...

# 周五：检查完成情况
python3 .claude/long-running/feature_manager.py status
```

---

## 🚀 推荐执行命令

### Phase 执行命令

以下命令用于按阶段批量执行任务：

```bash
# 执行 Phase 1 所有任务 (10个任务)
python scripts/auto_dev_loop.py --phase=phase1 --auto-complete

# 执行 Phase 2 所有任务 (5个任务)
python scripts/auto_dev_loop.py --phase=phase2 --auto-complete

# 执行 Phase 2.5 SSE 改造 (12个任务)
python scripts/auto_dev_loop.py --phase=sse --auto-complete

# 执行 Phase 3 所有任务 (6个任务)
python scripts/auto_dev_loop.py --phase=phase3 --auto-complete
```

### 单任务执行命令

```bash
# 执行单个任务
python scripts/auto_dev_loop.py --task=phase1-001

# 指定会话数
python scripts/auto_dev_loop.py --task=phase1-001 --sessions=2
```

### 循环模式命令

```bash
# 循环处理 3 个任务
python scripts/auto_dev_loop.py --loop --count=3

# 跳过初始化
python scripts/auto_dev_loop.py --loop --count=3 --skip-init
```

### 快速参考

| 场景 | 推荐命令 |
|------|---------|
| 完整阶段执行 | `python scripts/auto_dev_loop.py --phase=phase1 --auto-complete` |
| 每日任务循环 | `python scripts/auto_dev_loop.py --loop --count=3` |
| 单任务调试 | `python scripts/auto_dev_loop.py --task=phase1-001` |
| 查看任务列表 | `python scripts/auto_dev_loop.py --list` |
| 查看帮助 | `python scripts/auto_dev_loop.py --help` |

---

## 🛠️ 故障排查

### 问题1: 没有可执行权限

**错误**：
```
bash: ./scripts/start-agent.sh: Permission denied
```

**解决**：
```bash
chmod +x scripts/start-agent.sh
```

### 问题2: 任务数量不生效

**错误**：脚本没有进入循环模式

**解决**：
```bash
# 确保参数格式正确
./scripts/start-agent.sh --task-count=3  # 正确
./scripts/start-agent.sh -task-count 3      # 错误
```

### 问题3: 中途退出后状态丢失

**问题**：按 Ctrl+C 后任务状态未保存

**检查**：
```bash
# 查看当前状态
python3 .claude/long-running/feature_manager.py status

# 手动恢复（如果需要）
./scripts/start-agent.sh --complete=core-001
```

---

## 📖 相关文档

- [脚本使用说明](scripts/README.md)
- [自动化系统总结](AUTOMATION_SUMMARY.md)
- [长运行框架 README](.claude/long-running/README.md)

---

**版本**: v1.2
**更新**: 2025-02-12
**新增功能**: 循环模式支持
