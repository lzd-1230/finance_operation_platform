# 长运行 Agent 框架 - 快速参考卡片

## 🚀 快速开始

### 1. 判断是否需要长运行框架

✅ **需要**，如果任务满足以下任一条件：
- 需要实现 2+ 个关联功能
- 预计需要 2+ 个会话完成
- 涉及多个子系统（前端/后端/算法）
- 需要持续的进度追踪

❌ **不需要**，如果任务满足：
- 单个简单功能的实现
- 单个 Bug 修复
- 文档更新

### 2. 启动初始化代理

```bash
# 检查是否存在长运行框架
ls .claude/long-running/

# 如果不存在，触发初始化代理
# 创建 feature_list.json、init.sh、progress.md
```

### 3. 编码会话流程

每个会话的标准流程（15-30分钟）：

```bash
# 1. 读取状态 (5分钟)
cat .claude/long-running/progress.md
cat .claude/long-running/feature_list.json
git log --oneline -20

# 2. 初始化环境 (5分钟)
bash .claude/long-running/init.sh

# 3. 实现特性 (主要时间)
# - 编写代码
# - 编写测试
# - 运行测试

# 4. 验证提交 (10分钟)
# 后端测试
cd backend && pytest tests/<模块>/ -v

# 前端代码检查
cd frontend && npm run lint

# 如有前端特性，使用 Chrome MCP 测试
# 在 Claude Code 中调用 Chrome MCP 工具

git add .
git commit -m "feat(scope): description"

# 5. 更新状态 (5分钟)
# - 更新 feature_list.json (status: "completed")
# - 更新 progress.md
# - 确定下一个特性
```

---

## 📁 关键文件

| 文件 | 用途 | 更新时机 |
|-----|------|---------|
| `feature_list.json` | 特性列表 | 开始时创建，每次特性完成时更新 status |
| `progress.md` | 进度日志 | 每个会话结束时更新 |
| `init.sh` | 初始化脚本 | 项目创建时编写，后期按需修改 |
| `session_history/` | 会话历史 | 每个会话结束时保存详细记录 |

---

## 🔄 状态流转

```
pending → in_progress → completed
            ↓
         blocked (可选)
```

---

## 📝 Git 提交格式

```
<type>(<scope>): <subject>

类型:
- feat: 新功能
- fix: Bug 修复
- refactor: 重构
- test: 测试
- docs: 文档
- chore: 构建/工具
- perf: 性能优化

范围:
- llm, backtest, training, env, agent, api, frontend, core

示例:
feat(llm): 实现流式输出支持
fix(backtest): 修复状态序列化错误
```

---

## ✅ 会话检查清单

### 开始会话

- [ ] 读取 `progress.md`
- [ ] 读取 `feature_list.json`
- [ ] 运行 `init.sh`
- [ ] 运行基础测试

### 实现特性

- [ ] 更新特性状态为 `in_progress`
- [ ] 实现功能
- [ ] 编写测试
- [ ] 运行测试

### 结束会话

- [ ] Git 提交
- [ ] 更新特性状态为 `completed`
- [ ] 更新 `progress.md`
- [ ] 清理临时文件

---

## 🎯 特性ID命名规范

| 前缀 | 用途 | 示例 |
|-----|------|-----|
| `core-` | 核心功能 | core-001 |
| `frontend-` | 前端功能 | frontend-001 |
| `backend-` | 后端功能 | backend-001 |
| `test-` | 测试相关 | test-001 |
| `docs-` | 文档相关 | docs-001 |

---

## 🚨 常见问题

| 问题 | 解决方案 |
|-----|---------|
| 端口被占用 | `lsof -ti:8000 \| xargs kill -9` |
| 依赖冲突 | 重新创建虚拟环境 |
| 测试失败 | 检查环境配置和依赖 |
| 会话中断 | 查看 `progress.md` 恢复 |

---

## 📚 相关文档

- [完整文档](./README.md)
- [项目 CLAUDE.md](../../CLAUDE.md)
- [特性列表模板](./feature_list.template.json)
- [进度日志模板](./progress.template.md)
- [会话模板](./session_template.md)

---

## 🔗 快速链接

```bash
# 跳转到目录
cd .claude/long-running/

# 查看文件
cat feature_list.json
cat progress.md
cat init.sh

# 运行初始化
bash init.sh
```
