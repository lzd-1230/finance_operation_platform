# Pro Prompt 自动调优功能完整指南

## 功能概述

Pro Prompt 自动调优是面向生产环境的 LLM System Prompt 优化系统，通过多轮 **回测-评估-优化** 循环，自动寻找最优的交易提示词。

### 核心特性

- ✅ **多轮迭代优化** - 自动运行多轮回测和 Judge 分析
- ✅ **实时进度跟踪** - WebSocket 实时推送调优进度
- ✅ **灵活配置** - 支持多种评分权重、测试用例配置
- ✅ **vLLM 集成** - 支持本地 vLLM 作为 Judge LLM
- ✅ **会话管理** - 完整的会话持久化和历史记录
- ✅ **快速测试** - 预设配置的快速验证模式

---

## 快速开始

### 前提条件

1. **后端服务运行**
   ```bash
   cd backend
   uvicorn api.main:app --reload --port 8000
   ```

2. **前端服务运行**
   ```bash
   cd frontend
   npm run dev
   ```

3. **vLLM Judge 可用** (可选)
   - 确保已配置 vLLM Profile 或使用远程 LLM

### 快速测试模式

最快的验证方式，使用预设配置：

1. 打开前端 **PromptTuning** 页面

2. 配置快速测试：
   - **回测 Profile**：选择被调优的 LLM 配置
   - **Judge Profile**：选择 Judge LLM（如 Qwen-Coder-Next）

3. 点击 **启动快速测试**

4. 实时查看：
   - 进度条和当前状态
   - 每轮回测结果
   - Judge 分析建议
   - 优化后的 Prompt

### 完整调优配置

1. **添加测试用例**
   - 手动添加：股票代码、日期区间、标签
   - 从回测预设导入：快速选择已有预设

2. **配置调优参数**
   - 最大轮数 (1-20)
   - 序列长度
   - 初始资金
   - 评分权重 (w1, w2, w3)

3. **配置 Judge LLM**
   - **复用 Profile**：选择已有的 LLM Profile
   - **自定义配置**：输入 API 地址、密钥、模型

4. **启动调优**：系统自动运行多轮优化

---

## vLLM Judge 配置

### 使用现有 Profile

项目中已配置好 Qwen-Coder-Next Profile：

```json
{
  "id": "5169d286",
  "name": "Qwen3-Coder-Next",
  "api_base_url": "http://gpu-new.myslab.site:8000/v1",
  "model": "Qwen3-Coder-Next",
  "api_key": "Token-123!!",
  "temperature": 0.0
}
```

### 创建专用 Judge Profile

在 `backend/config/llm_profiles/` 创建配置文件：

```json
{
    "id": "vllm-judge",
    "name": "vLLM 本地 Judge",
    "description": "本地 vLLM 部署的 Judge LLM",
    "api_base_url": "http://localhost:8000/v1",
    "api_key": "your-secret-key",
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "temperature": 0.2,
    "include_history_days": 30,
    "max_tokens": 16384
}
```

### vLLM 部署

```bash
# 单 GPU 示例
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "your-secret-key"

# 多 GPU 示例
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.9
```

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

### 请求示例

#### 启动完整调优

```bash
curl -X POST "http://localhost:8000/api/tuning/start" \
  -H "Content-Type: application/json" \
  -d '{
    "test_cases": [
      {
        "stock_code": "600019",
        "start_date": "2024-01-01",
        "end_date": "2024-06-30",
        "label": "牛市"
      }
    ],
    "backtest_profile_id": "5169d286",
    "judge_config": {
      "profile_id": "vllm-judge"
    },
    "max_rounds": 5,
    "seq_length": 10,
    "initial_balance": 100000,
    "scoring_weights": {
      "w_excess_return": 0.4,
      "w_absolute_return": 0.3,
      "w_max_drawdown": 0.3
    }
  }'
```

#### 快速测试

```bash
curl -X POST "http://localhost:8000/api/tuning/quick-test" \
  -H "Content-Type: application/json" \
  -d '{
    "backtest_profile_id": "5169d286",
    "judge_profile_id": "vllm-judge"
  }'
```

### WebSocket

```
ws://localhost:8000/api/tuning/ws/{session_id}
```

**消息类型**：

| 类型 | 说明 |
|------|------|
| `init` | 初始会话状态 |
| `progress` | 进度更新 |
| `round_complete` | 轮次完成 |
| `round_detail` | 轮次详细结果 |
| `judging` | Judge 分析中 |
| `judge_result` | Judge 分析结果 |
| `complete` | 调优完成 |
| `error` | 错误信息 |

---

## 配置说明

### TuningRequest 结构

```python
{
    # 测试用例 (1-10个)
    "test_cases": [
        {
            "stock_code": "600019",      # 股票代码
            "start_date": "2024-01-01",   # 起始日期
            "end_date": "2024-06-30",     # 结束日期
            "label": "牛市"               # 标签
        }
    ],

    # 被调优的 Profile ID
    "backtest_profile_id": "5169d286",

    # 初始 System Prompt (可选，留空使用 Profile 中的)
    "initial_system_prompt": "You are a trader...",

    # 调优参数
    "max_rounds": 5,                   # 最大轮数 (1-20)
    "seq_length": 10,                  # 序列长度
    "initial_balance": 100000,         # 初始资金
    "initial_stock_owned": 0,          # 初始持仓

    # 评分权重
    "scoring_weights": {
        "w_excess_return": 0.4,        # 超额收益权重
        "w_absolute_return": 0.3,      # 绝对收益权重
        "w_max_drawdown": 0.3          # 最大回撤权重
    },

    # Judge LLM 配置
    "judge_config": {
        "profile_id": "vllm-judge"     # 使用 Profile
        # 或内联配置：
        # "api_base_url": "http://localhost:8000/v1",
        # "api_key": "your-key",
        # "model": "gpt-4o",
        # "temperature": 0.3
    },

    # 详细捕获配置 (可选)
    "detail_capture": {
        "capture_inputs": true,         # 捕获输入
        "capture_actions": true,        # 捕获动作
        "capture_rewards": true,        # 捕获奖励
        "max_captured_steps": 5         # 最多捕获步数
    },

    # 其他选项
    "deterministic": false,             # 是否确定性执行
    "verbose": true                     # 详细日志
}
```

### 评分权重配置

| 权重 | 说明 | 建议值 |
|------|------|--------|
| w_excess_return | 超额收益权重 | 0.4 - 0.5 |
| w_absolute_return | 绝对收益权重 | 0.2 - 0.4 |
| w_max_drawdown | 最大回撤权重 | 0.1 - 0.3 |

**评分公式**：
```
综合评分 = 超额收益 × w1 + 绝对收益 × w2 + (1 - |最大回撤|) × w3
```

权重会自动归一化，无需手动计算总和。

---

## 测试验证

### 运行所有测试

```bash
cd backend

# 运行所有 prompt_tuning 测试
pytest tests/prompt_tuning/ -v

# 运行特定测试类型
pytest tests/prompt_tuning/test_integration.py -v    # 集成测试
pytest tests/prompt_tuning/test_websocket.py -v      # WebSocket 测试
pytest tests/prompt_tuning/test_e2e.py -v            # 端到端测试
```

### 测试覆盖

| 测试类型 | 测试文件 | 用例数 |
|---------|---------|-------|
| 单元测试 | test_models.py, test_scoring.py, 等 | 76 |
| 集成测试 | test_integration.py | 19 |
| WebSocket测试 | test_websocket.py | 18 |
| 端到端测试 | test_e2e.py | 11 |
| **总计** | | **124** |

### 前端编译

```bash
cd frontend
npm run build
```

---

## 故障排查

### 问题 1：后端启动失败

**症状**：`ModuleNotFoundError: No module named 'backend'`

**解决方案**：
- 确保 `backend/api/routes/` 下的文件使用相对导入
- 检查 `validation.py` 和 `prompt_tuning.py` 的导入语句

### 问题 2：Judge LLM 调用失败

**症状**：轮次显示 "Judge 分析中" 但无结果

**解决方案**：
1. 检查 vLLM 服务是否运行：`curl http://localhost:8000/v1/models`
2. 验证 Profile 中的 `api_base_url` 和 `api_key`
3. 查看后端日志中的 `[Judge]` 标记错误信息

### 问题 3：WebSocket 断开

**症状**：前端无法接收实时进度

**解决方案**：
1. 检查后端服务是否运行
2. 验证 WebSocket URL：`ws://localhost:8000/api/tuning/ws/{id}`
3. 确认会话 ID 正确

### 问题 4：评分异常

**症状**：评分为 0 或负数

**解决方案**：
1. 检查回测是否成功完成（status = "completed"）
2. 验证评分权重配置
3. 确认测试用例的日期区间有效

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
│   ├── validation.py          # 验证 API
│   └── llm_config.py          # LLM 配置管理
├── config/llm_profiles/       # LLM Profile 配置
│   ├── 5169d286.json         # Qwen-Coder-Next
│   └── vllm-judge.json       # vLLM Judge
├── tuning_state/              # 会话状态存储
└── tests/prompt_tuning/       # 测试套件
    ├── test_models.py         # 单元测试 (76)
    ├── test_integration.py    # 集成测试 (19)
    ├── test_websocket.py      # WebSocket 测试 (18)
    └── test_e2e.py            # 端到端测试 (11)

frontend/
├── src/views/
│   └── PromptTuning.vue       # 调优页面
├── src/api/
│   └── tuning.js              # API 封装
└── src/utils/
    └── websocket-manager.js   # WebSocket 管理

docs/feature/
└── Pro_Prompt_Tuning_Guide.md # 本文档
```

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2025-02-11 | 初始版本，完整功能实现 |
| 1.1 | 2025-02-11 | 补充端到端集成测试，共 124 个测试 |
| 1.2 | 2025-02-11 | 修复 vLLM 连接配置，验证 Qwen3-Coder-Next Judge 调用，共 132 个测试 |
