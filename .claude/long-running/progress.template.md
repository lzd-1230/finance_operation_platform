# 长运行任务进度日志

**项目**: {{PROJECT_NAME}}
**开始时间**: {{START_TIME}}
**最后更新**: {{LAST_UPDATE}}
**当前会话**: Session {{SESSION_ID}}

---

## 📊 当前状态

🟢 **进行中**: {{CURRENT_FEATURE_ID}} - {{CURRENT_FEATURE_TITLE}}

### 完成进度

| 指标 | 数值 |
|-----|------|
| 总特性数 | {{TOTAL_FEATURES}} |
| ✅ 已完成 | {{COMPLETED_COUNT}} |
| 🔄 进行中 | {{IN_PROGRESS_COUNT}} |
| ⏸️ 待办 | {{PENDING_COUNT}} |
| 🚫 被阻塞 | {{BLOCKED_COUNT}} |
| 完成率 | {{COMPLETION_PERCENTAGE}}% |

### 特性列表

**已完成** ✅:
- {{COMPLETED_FEATURES}}

**进行中** 🔄:
- {{IN_PROGRESS_FEATURE}}

**待办** ⏸️:
- {{PENDING_FEATURES}}

**被阻塞** 🚫:
- {{BLOCKED_FEATURES}}

---

## 📜 会话历史

### Session {{SESSION_ID}} - {{DATE}} {{TIME_RANGE}}

**🎯 目标**: {{GOAL}}

**✅ 完成内容**:
{{CONTENT}}

**🐛 遇到的问题**:
{{PROBLEMS}}

**💡 经验教训**:
{{LESSONS}}

**📝 Git 提交**:
```
{{GIT_COMMITS}}
```

**➡️ 下次计划**:
{{NEXT_PLAN}}

---

## 🔧 待解决问题

{{OPEN_ISSUES}}

---

## 📅 下一步计划

**Session {{NEXT_SESSION_ID}} 计划**:
{{NEXT_STEPS}}

**预计时间**: {{ESTIMATED_TIME}}
**预计完成的特性**: {{NEXT_FEATURE_ID}}

---

## 🔗 相关文档

- [实施计划](../../docs/plan/)
- [功能文档](../../docs/feature/)
- [调试经验](../../docs/debug/)
- [测试验证](../../docs/test_verification/)
- [特性列表](./feature_list.json)

---

## ⚡ 快速命令

```bash
# 环境初始化
bash .claude/long-running/init.sh

# 运行测试
cd backend && pytest tests/ -v

# 启动服务
cd backend && uvicorn api.main:app --reload --port 8000
cd frontend && npm run dev

# 查看状态
git status
git log --oneline -20
```

---

## 📌 会话检查清单

### 开始会话时

- [ ] 读取 `progress.md` 了解当前状态
- [ ] 读取 `feature_list.json` 确认下一个特性
- [ ] 运行 `init.sh` 初始化环境
- [ ] 运行基础测试验证环境

### 实现特性时

- [ ] 更新特性状态为 `in_progress`
- [ ] 实现功能代码
- [ ] 编写单元测试
- [ ] 运行测试确保通过

### 结束会话时

- [ ] 运行所有相关测试
- [ ] Git 提交代码
- [ ] 更新特性状态为 `completed`
- [ ] 更新 `progress.md`
- [ ] 清理临时文件
- [ ] 确定下一个特性
