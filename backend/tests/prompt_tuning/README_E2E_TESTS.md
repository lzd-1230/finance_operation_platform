# Judge Function Call 端到端集成测试

## 概述

本文档描述了 `backend/tests/prompt_tuning/test_judge_e2e.py` 中实现的端到端（E2E）集成测试，用于验证 Judge Function Call 完整流程的正确性。

## 测试目标

验证以下功能正常工作：
1. **筛选算法** - FailureAnalyzer 正确识别关键失败点
2. **工具函数** - 4个工具函数返回正确的结构化数据
3. **JudgeLLMClient** - 正确处理工具调用循环
4. **整体流程** - Judge 能主动获取信息并生成优化 Prompt

## 测试场景

### 场景 1: 单个工具调用 (Single Tool Call)

**测试用例：**
- `test_get_key_failure_steps_flow` - 失败分析工具流程
- `test_get_underperform_dates_flow` - 跑输日期分析流程
- `test_judge_llm_single_tool_call` - LLM 单次工具调用

**验证点：**
- FailureAnalyzer 识别正确的失败模式
- 工具返回结构化数据（包含 severity, description, context）
- JudgeLLMClient 处理工具调用并生成最终响应
- API 调用次数符合预期

### 场景 2: 多工具连续调用 (Multiple Tool Calls)

**测试用例：**
- `test_judge_llm_multiple_tool_calls` - 并行调用多个工具
- `test_tool_call_chain_with_compare` - 链式调用（compare + failures）

**验证点：**
- LLM 能在一次响应中请求多个工具
- 工具结果按正确顺序返回给 LLM
- LLM 能基于多个工具结果生成综合分析
- 多轮对话上下文正确维护

### 场景 3: 混合模式 (Hybrid Mode)

**测试用例：**
- `test_preinjected_context_with_tool_call` - 预注入上下文 + 工具调用
- `test_context_aware_token_efficiency` - Token 效率验证

**验证点：**
- MCP 预注入的上下文正确包含在初始 Prompt 中
- LLM 在有上下文的情况下仍能主动调用工具
- 工具响应使用上下文感知采样（Context-Aware Sampling）
- Token 使用量在合理范围内（< 5KB per tool）

### 场景 4: 错误处理 (Error Handling)

**测试用例：**
- `test_tool_execution_error_recovery` - 工具执行错误恢复
- `test_max_iterations_handling` - 最大迭代次数处理

**验证点：**
- 工具执行失败时返回错误信息给 LLM
- LLM 能基于错误信息生成降级响应
- 工具调用循环在达到最大迭代次数时正确终止
- 错误消息清晰且有助于调试

### 场景 5: Token 效率验证 (Token Efficiency)

**测试用例：**
- `test_tool_response_size_limits` - 响应大小限制
- `test_llm_reasoning_truncation` - LLM 推理截断

**验证点：**
- `get_underperform_dates` 返回最多 `top_n` 个日期
- `get_key_failure_steps` 返回最多 `max_steps` 个失败点
- LLM 推理预览截断至 ~100 字符
- `include_detailed=False` 时不返回详细指标

### 场景 6: 完整工作流 (Complete Workflow)

**测试用例：**
- `test_full_tuning_round_workflow` - 完整调优轮次模拟

**验证点：**
- 从 Session 加载数据
- 预注入 MCP 上下文
- LLM 调用多个工具（get_full_metrics → get_key_failure_steps）
- 生成最终优化 Prompt
- 所有步骤正确协同工作

## 测试数据

测试使用了模拟的回测数据，包含：

### step_records 特征
- 30 个交易日的 step 数据
- 包含连续跑输区间（steps 10-14, 5天）
- 包含最大偏离点（step 20, -8.0%）
- 包含错误决策点（steps 5, 15, 25）

### 多测试用例
- 000001: 震荡市测试（excess return: 3.3%, drawdown: -12.5%）
- 600000: 熊市测试（excess return: 2.9%, drawdown: -18.5%）

## 运行测试

```bash
# 运行所有 E2E 测试
cd backend
python -m pytest tests/prompt_tuning/test_judge_e2e.py -v

# 运行特定场景
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestSingleToolCallE2E -v
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestMultipleToolCallsE2E -v
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestHybridModeE2E -v
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestErrorHandlingE2E -v
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestTokenEfficiencyE2E -v
python -m pytest tests/prompt_tuning/test_judge_e2e.py::TestCompleteWorkflowE2E -v

# 运行所有 Judge 相关测试
python -m pytest tests/prompt_tuning/ -k "judge" -v
```

## 验收标准

✅ 所有 12 个 E2E 测试通过
✅ 覆盖所有主要使用场景
✅ 验证 token 使用效率
✅ 验证错误处理和恢复能力
✅ 验证多工具协同工作

## 测试结果

```
tests/prompt_tuning/test_judge_e2e.py::TestSingleToolCallE2E::test_get_key_failure_steps_flow PASSED
tests/prompt_tuning/test_judge_e2e.py::TestSingleToolCallE2E::test_get_underperform_dates_flow PASSED
tests/prompt_tuning/test_judge_e2e.py::TestSingleToolCallE2E::test_judge_llm_single_tool_call PASSED
tests/prompt_tuning/test_judge_e2e.py::TestMultipleToolCallsE2E::test_judge_llm_multiple_tool_calls PASSED
tests/prompt_tuning/test_judge_e2e.py::TestMultipleToolCallsE2E::test_tool_call_chain_with_compare PASSED
tests/prompt_tuning/test_judge_e2e.py::TestHybridModeE2E::test_preinjected_context_with_tool_call PASSED
tests/prompt_tuning/test_judge_e2e.py::TestHybridModeE2E::test_context_aware_token_efficiency PASSED
tests/prompt_tuning/test_judge_e2e.py::TestErrorHandlingE2E::test_tool_execution_error_recovery PASSED
tests/prompt_tuning/test_judge_e2e.py::TestErrorHandlingE2E::test_max_iterations_handling PASSED
tests/prompt_tuning/test_judge_e2e.py::TestTokenEfficiencyE2E::test_tool_response_size_limits PASSED
tests/prompt_tuning/test_judge_e2e.py::TestTokenEfficiencyE2E::test_llm_reasoning_truncation PASSED
tests/prompt_tuning/test_judge_e2e.py::TestCompleteWorkflowE2E::test_full_tuning_round_workflow PASSED

========================= 12 passed in ~5s =========================
```

## 相关文件

- **实现文件**
  - `backend/prompt_tuning/judge.py` - JudgeLLMClient 实现
  - `backend/prompt_tuning/judge_tools.py` - 4个工具函数
  - `backend/prompt_tuning/failure_analyzer.py` - 失败分析算法

- **测试文件**
  - `backend/tests/prompt_tuning/test_judge_e2e.py` - E2E 集成测试（本文件）
  - `backend/tests/prompt_tuning/test_judge_tools.py` - 工具函数单元测试
  - `backend/tests/prompt_tuning/test_judge_function_call.py` - Function Call 集成测试

- **设计文档**
  - `docs/plans/Judge_Function_Call_Tools_Design.md` - Function Call 设计文档

## 技术亮点

### 1. Context-Aware Sampling
工具函数使用智能采样算法，只返回最关键的信息：
- 最大偏离点
- 首次跑输点
- 连续跑输区间的起止点
- 显著偏离点

### 2. 混合模式支持
同时支持：
- MCP 预注入的静态上下文
- LLM 主动调用工具获取动态信息
- 两者结合提供全面的分析能力

### 3. Token 效率优化
- LLM 推理截断至 100 字符
- 工具响应限制在 5KB 以内
- 可选的详细指标（`include_detailed` 参数）
- 自定义结果数量限制（`top_n`, `max_steps`）

### 4. 错误恢复能力
- 工具执行失败时返回错误信息
- LLM 能基于部分信息生成降级响应
- 最大迭代次数防止无限循环
- 清晰的错误消息和调试信息

## 未来扩展

- [ ] 添加性能基准测试
- [ ] 添加真实 LLM API 集成测试
- [ ] 添加并发工具调用压力测试
- [ ] 添加更多失败模式测试用例
- [ ] 添加跨会话对比的边界情况测试
