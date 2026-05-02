# 会话模板

用于记录每个会话的详细内容。

## 模板结构

```markdown
### Session {{SESSION_ID}} - {{DATE}} {{TIME_RANGE}}

**🎯 目标**: {{GOAL}}

**⏱️ 时间统计**:
- 开始时间: {{START_TIME}}
- 结束时间: {{END_TIME}}
- 实际用时: {{DURATION}}

**✅ 完成内容**:
{{CONTENT_BULLETS}}

**📝 代码变更**:
- **新增文件**:
  - `path/to/file1`: 描述
  - `path/to/file2`: 描述

- **修改文件**:
  - `path/to/file3`: 修改内容描述
  - `path/to/file4`: 修改内容描述

- **删除文件**:
  - `path/to/file5`: 删除原因

**🧪 测试情况**:
```bash
# 运行的测试命令
pytest tests/xxx/test_yyy.py -v

# 测试结果
✅ tests/xxx/test_yyy.py::test_xxx PASSED
✅ tests/xxx/test_yyy.py::test_yyy PASSED
```

**🐛 遇到的问题**:
1. **问题描述**
   - 症状: 具体表现
   - 原因: 根本原因分析
   - 解决: 解决方案
   - 耗时: 解决耗时

2. **问题描述**
   - ...

**💡 经验教训**:
- {{LESSON_1}}
- {{LESSON_2}}

**📝 Git 提交**:
```
commit {{COMMIT_HASH}}
Author: AI Agent <ai@example.com>
Date: {{DATE}}

    {{COMMIT_MESSAGE}}

    {{CHANGES_SUMMARY}}
```

**➡️ 下次计划**:
- [ ] {{NEXT_TASK_1}}
- [ ] {{NEXT_TASK_2}}

**🔗 相关资源**:
- 文档: [链接或路径]
- Issue/PR: #[编号]
- 参考资料: [链接]
```

## 使用说明

1. **创建新会话记录**：
   ```bash
   # 复制模板
   cp .claude/long-running/session_template.md \
      .claude/long-running/session_history/session_$(date +%Y%m%d).md
   ```

2. **填写会话内容**：
   - 替换所有 `{{变量}}` 为实际内容
   - 记录所有代码变更
   - 记录遇到的问题和解决方案
   - 记录 Git 提交信息

3. **更新主进度文件**：
   - 将会话摘要添加到 `progress.md`
   - 更新统计数据

## 示例

### Session 001 - 2025-02-12 10:00-12:30

**🎯 目标**: 实现 LLM Agent 基础功能

**⏱️ 时间统计**:
- 开始时间: 2025-02-12 10:00
- 结束时间: 2025-02-12 12:30
- 实际用时: 2.5 小时

**✅ 完成内容**:
- 创建 `backend/agents/llm_agent.py` 实现 LLMAgent 类
- 创建 `backend/agents/llm/client.py` 实现 LLMClient
- 实现 `select_action_streaming()` 方法支持流式输出
- 添加 OpenAI API 调用集成
- 创建单元测试 `tests/llm/test_llm_agent.py`

**📝 代码变更**:
- **新增文件**:
  - `backend/agents/llm_agent.py`: LLM Agent 主类实现
  - `backend/agents/llm/client.py`: LLM API 客户端
  - `backend/agents/llm/prompt_builder.py`: Prompt 构建器
  - `tests/llm/test_llm_agent.py`: 单元测试

- **修改文件**:
  - `backend/agents/__init__.py`: 添加 LLMAgent 导出

**🧪 测试情况**:
```bash
pytest tests/llm/test_llm_agent.py -v

✅ tests/llm/test_llm_agent.py::test_llm_agent_init PASSED
✅ tests/llm/test_llm_agent.py::test_select_action_streaming PASSED
✅ tests/llm/test_llm_agent.py::test_output_format PASSED

3 passed in 2.34s
```

**🐛 遇到的问题**:
1. **WebSocket 连接中断**
   - 症状: 流式输出过程中连接意外断开
   - 原因: API 超时设置过短
   - 解决: 增加超时时间到 120 秒
   - 耗时: 30 分钟

**💡 经验教训**:
- LLM API 调用需要设置合理的超时时间
- 流式输出需要处理连接中断的异常情况
- 前端需要添加连接状态指示器

**📝 Git 提交**:
```
commit 5e6f7g8h
Author: AI Agent
Date: 2025-02-12 12:30:00

    feat(llm): 实现LLM Agent基础功能

    - 添加 select_action_streaming() 方法
    - 实现 LLMClient 流式 API 调用
    - 添加单元测试覆盖
    - 修复 WebSocket 连接超时问题
```

**➡️ 下次计划**:
- [ ] 实现回测会话持久化
- [ ] 添加会话恢复逻辑
- [ ] 测试并发回测场景

**🔗 相关资源**:
- 文档: `.claude/long-running/feature_list.json`
- OpenAI API: https://platform.openai.com/docs/api-reference
