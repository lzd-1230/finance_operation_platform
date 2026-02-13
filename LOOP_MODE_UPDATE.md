# 循环模式功能更新说明

为长运行 Agent 自动化脚本添加了 `-TaskCount` / `--task-count` 参数，支持自动循环处理指定数量的任务。

---

## 🎯 新功能

### 循环模式

**PowerShell**:
```powershell
.\scripts\start-agent.ps1 -TaskCount 3
```

**Bash**:
```bash
./scripts/start-agent.sh --task-count=3
```

**Makefile**:
```bash
make agent-loop-n N=3
```

---

## 📋 执行流程

### 1. 启动循环

```bash
./scripts/start-agent.sh --task-count=3
```

### 2. 自动循环

脚本会自动：

1. **显示任务 1/3**
   ```
   📋 任务 1/3 : core-001
   🎯 任务详情...
   ```

2. **等待你完成**
   ```
   📋 完成以下操作后按任意键继续:
   1. 在 Claude Code 中完成任务
   2. 运行测试
   3. 提交代码
   ```

3. **标记完成**
   - 你按任意键
   - 脚本自动标记任务完成
   - 记录会话日志

4. **继续下一个**
   ```
   📋 任务 2/3 : core-002
   [重复...]
   ```

5. **所有任务完成**
   ```
   ✅ 循环完成！已处理 3 个任务
   📊 已完成的任务:
     ✅ core-001
     ✅ core-002
     ✅ core-003
   ```

---

## 🎮 使用示例

### 每日目标（3个任务）

```bash
# 早上启动
./scripts/start-agent.sh --task-count=3

# 输出：
🔄 循环模式: 将处理 3 个任务

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 任务 1/3 : core-001
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[显示任务详情...]

# 你完成 core-001，按任意键

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 任务 2/3 : core-002
[显示任务详情...]

# 你完成 core-002，按任意键

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 任务 3/3 : core-003
[显示任务详情...]

# 你完成 core-003，按任意键

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ 循环完成！已处理 3 个任务
```

### 下午继续（2个任务）

```bash
./scripts/start-agent.sh --task-count=2 --skip-init
```

### 周目标（拆分执行）

```bash
# 周一：3个任务
make agent-loop-n N=3

# 周二：3个任务
make agent-loop-n N=3

# 周三：2个任务（会议日）
make agent-loop-n N=2

# 周四：3个任务
make agent-loop-n N=3

# 周五：4个任务
make agent-loop-n N=4
```

---

## 💡 建议任务数量

| 场景 | 建议数量 | 说明 |
|-----|----------|-----|
| **轻度开发日** | 2-3 个 | 有其他会议/任务 |
| **专注开发日** | 4-5 个 | 整日可专注 |
| **学习/研究** | 1-2 个 | 需要深入思考 |
| **简单任务** | 5-10 个 | 小改动、文档 |
| **复杂任务** | 1 个 | 大型重构 |

---

## 🔄 与原有模式对比

### 单个任务模式（原有）

```bash
./scripts/start-agent.sh
```

**特点**：
- 手动控制每个步骤
- 适合单个任务
- 需要手动启动下次

### 交互式循环（原有）

```bash
make agent-loop
```

**特点**：
- 每个任务手动确认
- 适合不确定任务数量时

### 自动循环（新增）

```bash
./scripts/start-agent.sh --task-count=3
```

**特点**：
- 自动处理指定数量
- 目标驱动
- 减少重复操作

---

## 📖 更新的文件

| 文件 | 更新内容 |
|-----|---------|
| `scripts/start-agent.ps1` | 添加 `-TaskCount` 参数和循环逻辑 |
| `scripts/start-agent.sh` | 添加 `--task-count` 参数和循环逻辑 |
| `Makefile` | 添加 `agent-loop-n` 目标 |
| `LOOP_MODE_GUIDE.md` | 完整循环模式使用指南（新增） |

---

## 🚀 立即使用

```bash
# 快速测试（处理1个任务）
./scripts/start-agent.sh --task-count=1

# 每日目标（3个任务）
./scripts/start-agent.sh --task-count=3

# 使用 Makefile
make agent-loop-n N=3

# 查看完整文档
cat LOOP_MODE_GUIDE.md
```

---

**版本**: v1.2
**更新**: 2025-02-12
**新增**: 循环模式支持 (`-TaskCount` / `--task-count`)
