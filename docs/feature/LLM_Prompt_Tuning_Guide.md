# LLM System Prompt 自动调优功能指南

## 功能概述

LLM System Prompt 自动调优功能通过多轮 **回测-评估-优化** 循环，自动寻找最优的交易提示词。系统使用 Judge LLM 分析回测结果并生成改进的 System Prompt。

### 核心原理

```
┌─────────────────────────────────────────────────────────────────┐
│                    Prompt 调优循环                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    │
│  │ 初始    │ -> │ 回测    │ -> │ 评分    │ -> │ Judge  │    │
│  │ Prompt │    │ 执行    │    │ 计算    │    │ 分析    │    │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘    │
│       ^                                              │         │
│       └──────────────────────────────────────────────┘         │
│                    优化后的 Prompt                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 评分公式

```
综合评分 = 超额收益 × w1 + 绝对收益 × w2 + (1 - |最大回撤|) × w3
```

其中：
- **超额收益** = 策略收益 - 买入持有收益
- **绝对收益** = 策略总收益
- **最大回撤** = 最大回撤百分比
- w1, w2, w3 为归一化权重

---

## 快速开始

### 快速测试模式

最简单的验证方式，使用预设配置：

1. 在前端 **PromptTuning** 页面选择：
   - **回测 Profile**：被调优的 LLM 配置
   - **Judge Profile**：用于分析的 Judge LLM（可使用 vLLM）

2. 点击 **启动快速测试**（2用例×4轮）

3. 实时查看：
   - 轮次评分趋势
   - 每轮的回测结果
   - Judge 分析建议
   - 优化后的 Prompt

### 完整调优配置

1. **添加测试用例**：
   - 手动添加股票、日期区间、标签
   - 或从回测预设快速导入

2. **选择 Profile**：选择要调优的 LLM Profile

3. **配置 Judge LLM**：
   - **复用 Profile**：选择已有的 Judge Profile
   - **自定义配置**：直接输入 API 地址、密钥、模型

4. **设置调优参数**：
   - 最大轮数（1-20）
   - 序列长度
   - 初始资金
   - 评分权重（w1, w2, w3）

5. **开始调优**：系统自动运行多轮优化

---

## vLLM Judge 配置

### 部署 vLLM 服务

```bash
# 单 GPU 示例
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "your-secret-key"

# 多 GPU 示例（70B 模型）
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.9
```

### 创建 Judge Profile

在 `backend/config/llm_profiles/` 目录创建配置文件：

```json
{
    "id": "vllm-judge",
    "name": "vLLM 本地 Judge",
    "description": "本地 vLLM 部署的 Judge LLM",
    "api_base_url": "http://localhost:8000/v1",
    "api_key": "your-secret-key",
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "temperature": 0.3,
    "include_history_days": 30
}
```

### Profile 配置优先级

系统支持三种配置方式，优先级从高到低：

1. **内联字段覆盖**：前端直接输入的配置最高优先级
2. **Profile ID**：从 `llm_profiles/` 加载配置
3. **默认值**：OpenAI 默认配置

---

## API 参考

### REST API 端点

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/tuning/start` | POST | 启动调优会话 |
| `/api/tuning/quick-test` | POST | 快速测试模式 |
| `/api/tuning/sessions` | GET | 列出所有会话 |
| `/api/tuning/sessions/{id}` | GET | 获取会话详情 |
| `/api/tuning/sessions/{id}/stop` | POST | 停止会话 |
| `/api/tuning/sessions/{id}` | DELETE | 删除会话 |
| `/api/tuning/sessions/{id}/best-prompt` | GET | 获取最佳 Prompt |
| `/api/tuning/sessions/{id}/apply-best` | POST | 应用到 Profile |
| `/api/tuning/sessions/{id}/analysis/case-metrics` | GET | 用例指标 |
| `/api/tuning/sessions/{id}/analysis/underperform-steps` | GET | 跑输步骤 |
| `/api/tuning/sessions/{id}/analysis/step-details` | GET | 步骤详情 |
| `/api/tuning/sessions/{id}/analysis/compare` | GET | 会话对比 |

### WebSocket

```
ws://localhost:8000/api/tuning/ws/{session_id}
```

**消息类型**：
- `init` - 初始会话状态
- `progress` - 进度更新
- `round_complete` - 轮次完成
- `round_detail` - 轮次详细结果（快速测试）
- `judging` - Judge 分析中
- `judge_result` - Judge 分析结果
- `complete` - 调优完成
- `error` - 错误信息

---

## 配置说明

### TuningRequest 结构

```python
{
    "test_cases": [
        {
            "stock_code": "600019",
            "start_date": "2024-01-01",
            "end_date": "2024-06-30",
            "label": "牛市"
        }
    ],
    "backtest_profile_id": "llm-trader",
    "initial_system_prompt": "You are a trader...",  # 可选
    "max_rounds": 5,
    "seq_length": 10,
    "initial_balance": 100000,
    "scoring_weights": {
        "w_excess_return": 0.4,
        "w_absolute_return": 0.3,
        "w_max_drawdown": 0.3
    },
    "judge_config": {
        "profile_id": "vllm-judge"  # 或使用内联配置
    }
}
```

### 评分权重配置

| 权重 | 说明 | 建议值 |
|------|------|--------|
| w_excess_return | 超额收益权重 | 0.4 - 0.5 |
| w_absolute_return | 绝对收益权重 | 0.2 - 0.4 |
| w_max_drawdown | 最大回撤权重 | 0.1 - 0.3 |

权重会自动归一化，无需手动计算总和。

---

## 测试验证

### 运行测试

```bash
cd backend
pytest tests/prompt_tuning/ -v
```

### 测试覆盖

| 测试模块 | 测试内容 | 用例数 |
|---------|----------|--------|
| test_models.py | Pydantic 模型验证 | 20 |
| test_scoring.py | 评分函数 | 9 |
| test_judge.py | Judge Prompt 解析 | 12 |
| test_judge_config.py | Judge 配置解析 | 7 |
| test_resolve_judge_config.py | 统一配置解析 | 4 |
| test_mcp_server.py | MCP 分析工具 | 5 |
| test_analysis_api.py | 分析 API | 6 |
| test_api.py | API 端点和会话 | 13 |

**总计：76 个测试用例**

### 前端编译

```bash
cd frontend
npm run build
```

---

## 故障排查

### 问题 1：Judge LLM 调用失败

**症状**：轮次显示 "Judge 分析中" 但无结果

**解决方案**：
1. 检查 vLLM 服务是否运行：`curl http://localhost:8000/v1/models`
2. 验证 Profile 中的 `api_base_url` 和 `api_key`
3. 查看后端日志中的 `[Judge]` 标记错误信息

### 问题 2：测试收集失败

**症状**：`pytest` 报告 `ModuleNotFoundError`

**解决方案**：
- 确保 `backend/api/routes/prompt_tuning.py` 使用绝对导入：
  ```python
  from backend.prompt_tuning.models import ...
  ```

### 问题 3：评分异常

**症状**：评分为 0 或负数

**解决方案**：
1. 检查回测是否成功完成（status = "completed"）
2. 验证评分权重配置
3. 确认测试用例的日期区间有效

### 问题 4：WebSocket 断开

**症状**：前端无法接收实时进度

**解决方案**：
1. 检查后端服务是否运行
2. 验证 WebSocket URL：`ws://localhost:8000/api/tuning/ws/{id}`
3. 确认会话 ID 正确

---

## 目录结构

```
backend/
├── prompt_tuning/
│   ├── __init__.py
│   ├── models.py              # Pydantic 数据模型
│   ├── judge.py               # Judge LLM 客户端
│   ├── orchestrator.py        # 调优流程编排
│   ├── scoring.py             # 评分计算
│   ├── session_manager.py     # 会话管理
│   ├── state_manager.py       # 状态持久化
│   └── mcp_server.py          # 回测分析工具
├── api/routes/
│   ├── prompt_tuning.py       # API 路由
│   └── llm_config.py          # LLM 配置 (resolve_judge_config)
├── tuning_state/              # 会话状态存储
└── tests/prompt_tuning/       # 测试套件

frontend/
├── src/views/
│   └── PromptTuning.vue       # 调优页面
└── src/api/
    └── tuning.js              # API 封装

docs/feature/
└── LLM_Prompt_Tuning_Guide.md # 本文档
```

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2025-02-11 | 初始版本，完整功能实现 |
