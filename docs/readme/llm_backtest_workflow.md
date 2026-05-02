# LLM 回测交互流程详解

本文档详细介绍当用户在前端选取时间范围并点击开始回测后，后端与 vLLM/OpenAI API 服务交互的完整逻辑。

## 目录

1. [整体架构](#1-整体架构)
2. [前端触发流程](#2-前端触发流程)
3. [后端 API 处理](#3-后端-api-处理)
4. [LLMAgent 核心逻辑](#4-llmagent-核心逻辑)
5. [Prompt 构建](#5-prompt-构建)
6. [LLM Client 与 vLLM 交互](#6-llm-client-与-vllm-交互)
7. [动作解析与执行](#7-动作解析与执行)
8. [完整时序图](#8-完整时序图)
9. [配置说明](#9-配置说明)

---

## 1. 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              前端 (Vue.js)                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Backtest.vue                                                        │   │
│  │  - 选择时间范围 (start_index, end_index)                              │   │
│  │  - 选择 Agent 类型: "llm"                                             │   │
│  │  - 选择 LLM Profile (api_base, model, temperature)                   │   │
│  │  - 点击 "开始回测" 按钮                                                │   │
│  └────────────────────────────────────────┬────────────────────────────┘   │
└───────────────────────────────────────────┼─────────────────────────────────┘
                                            │ POST /api/backtest/run-range
                                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           后端 (FastAPI)                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  backtest.py - run_range_backtest()                                  │   │
│  │  - 加载 LLM 配置 (Profile 或 Legacy)                                  │   │
│  │  - 创建 LLMAgent 实例                                                 │   │
│  │  - 循环执行回测步骤                                                    │   │
│  └────────────────────────────────────────┬────────────────────────────┘   │
│                                           │                                  │
│  ┌────────────────────────────────────────▼────────────────────────────┐   │
│  │  LLMAgent                                                            │   │
│  │  - set_env_context(): 设置市场数据上下文                              │   │
│  │  - select_action(): 调用 LLM 获取交易决策                             │   │
│  └────────────────────────────────────────┬────────────────────────────┘   │
│                                           │                                  │
│  ┌────────────────────────────────────────▼────────────────────────────┐   │
│  │  PromptBuilder                                                       │   │
│  │  - build_prompt(): 构建包含账户状态、市场数据、技术指标的 Prompt       │   │
│  └────────────────────────────────────────┬────────────────────────────┘   │
│                                           │                                  │
│  ┌────────────────────────────────────────▼────────────────────────────┐   │
│  │  LLMClient                                                           │   │
│  │  - chat_completion(): 发送 HTTP 请求到 LLM API                        │   │
│  │  - get_trading_action(): 解析 JSON 响应提取 action                    │   │
│  └────────────────────────────────────────┬────────────────────────────┘   │
└───────────────────────────────────────────┼─────────────────────────────────┘
                                            │ HTTP POST /chat/completions
                                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        vLLM / OpenAI API 服务                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  OpenAI-Compatible API                                               │   │
│  │  - 接收 messages (system + user prompt)                              │   │
│  │  - 返回 JSON: {"action": float, "reasoning": str}                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 前端触发流程

### 2.1 用户操作

1. 进入回测页面 (`/backtest`)
2. 选择股票代码和数据集
3. **拖动时间范围滑块**选择 `start_index` 和 `end_index`
4. 选择 Agent 类型为 **"LLM"**
5. 选择或配置 LLM Profile（API 地址、模型、温度等）
6. 点击 **"开始回测"** 按钮

### 2.2 前端请求构造

```javascript
// frontend/src/api/index.js
export function runRangeBacktest(params) {
  return request({
    url: '/backtest/run-range',
    method: 'post',
    data: params
  })
}

// 调用示例
const params = {
  stock_code: "600019",
  start_index: 100,
  end_index: 500,
  seq_length: 10,
  initial_balance: 100000,
  initial_stock_owned: 5000,
  dataset: "raw",
  agent_type: "llm",                    // 关键：指定使用 LLM Agent
  llm_profile_id: "profile_abc123",     // LLM 配置 Profile ID
  // 或者使用 Legacy 方式：
  // llm_api_base: "http://localhost:8080/v1",
  // llm_model: "qwen2.5-7b-instruct",
  // llm_temperature: 0.1
}
```

---

## 3. 后端 API 处理

### 3.1 请求模型

```python
# backend/api/routes/backtest.py

class RangeBacktestRequest(BaseModel):
    model_path: Optional[str] = None      # PPO only
    stock_code: str
    start_index: int
    end_index: int
    seq_length: int = 10
    initial_balance: float = 100000
    initial_stock_owned: int = 5000
    dataset: str = "raw"
    deterministic: bool = True
    agent_type: str = "ppo"               # "ppo" 或 "llm"

    # LLM 专用选项
    llm_profile_id: Optional[str] = None  # Profile ID（推荐）
    llm_api_base: Optional[str] = None    # Legacy: API 地址
    llm_model: Optional[str] = None       # Legacy: 模型名称
    llm_temperature: Optional[float] = None
```

### 3.2 核心处理逻辑

```python
@router.post("/run-range")
async def run_range_backtest(request: RangeBacktestRequest):
    is_llm_agent = request.agent_type.lower() == "llm"

    if is_llm_agent:
        # ========== Step 1: 加载 LLM 配置 ==========
        if request.llm_profile_id:
            # 从 Profile 加载（推荐方式）
            saved_llm_config = get_llm_config_dict(profile_id=request.llm_profile_id)
        else:
            # Legacy: 从默认配置文件加载
            saved_llm_config = get_llm_config_dict()

        # 验证 API Key
        if not saved_llm_config.get('api_key'):
            raise HTTPException(status_code=400,
                detail="LLM API key not configured")

        # ========== Step 2: 构建 LLMConfig ==========
        llm_config = LLMConfig(
            api_base_url=request.llm_api_base or saved_llm_config.get('api_base_url'),
            api_key=saved_llm_config.get('api_key'),
            model=request.llm_model or saved_llm_config.get('model'),
            temperature=request.llm_temperature or saved_llm_config.get('temperature'),
            max_tokens=saved_llm_config.get('max_tokens', 256),
            include_history_days=saved_llm_config.get('include_history_days', 30)
        )

        # ========== Step 3: 创建 LLMAgent ==========
        agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)

    # ========== Step 4: 回测主循环 ==========
    for i in range(actual_start, request.end_index):
        # 准备状态数据
        window_df = df.iloc[i - backtest_seq_len:i][feature_cols].copy()
        state = normalizer.normalize_array(window_df)

        # 设置 LLM 上下文（仅 LLM Agent）
        if is_llm_agent:
            agent.set_env_context(
                market_data=df,
                current_idx=i,
                stock_code=request.stock_code,
                info={
                    'balance': balance,
                    'stock_owned': stock_owned,
                    'current_price': current_price
                }
            )

        # 获取动作
        action = agent.select_action(state, deterministic=True)

        # 执行交易逻辑...
```

---

## 4. LLMAgent 核心逻辑

### 4.1 类结构

```python
# backend/agents/llm_agent.py

class LLMAgent:
    """与 PPOAgent 接口兼容的 LLM 交易代理"""

    def __init__(self, state_dim, llm_config):
        self.config = llm_config
        self.client = LLMClient(llm_config)           # HTTP 客户端
        self.prompt_builder = PromptBuilder(          # Prompt 构建器
            history_days=llm_config.include_history_days
        )

        # 环境上下文
        self._market_data = None
        self._current_idx = 0
        self._stock_code = ""
        self._balance = 0
        self._stock_owned = 0
        self._current_price = 0
```

### 4.2 set_env_context() - 设置上下文

每个回测步骤前调用，提供 LLM 需要的市场信息：

```python
def set_env_context(self, market_data, current_idx, stock_code, info):
    """设置环境上下文，用于构建 Prompt"""
    self._market_data = market_data      # 完整的 DataFrame
    self._current_idx = current_idx      # 当前行索引
    self._stock_code = stock_code        # 股票代码
    self._balance = info.get('balance')
    self._stock_owned = info.get('stock_owned')
    self._current_price = info.get('current_price')
```

### 4.3 select_action() - 核心决策流程

```python
def select_action(self, state, deterministic=True):
    """调用 LLM 获取交易决策"""

    # 1. 构建账户状态
    account = AccountState(
        stock_code=self._stock_code,
        stock_owned=self._stock_owned,
        balance=self._balance,
        cost_price=self._cost_price,
        current_price=self._current_price
    )

    # 2. 提取技术指标
    indicators = self._extract_indicators(state)

    # 3. 构建 Prompt
    prompt = self.prompt_builder.build_prompt(
        account=account,
        market_data=self._market_data,
        current_idx=self._current_idx,
        indicators=indicators
    )

    # 4. 调用 LLM 获取决策
    action, reasoning = self.client.get_trading_action(prompt)

    # 5. 记录历史
    self._action_history.append({
        "step": self.total_steps,
        "action": action,
        "reasoning": reasoning,
        ...
    })

    return action  # float in [-1, 1]
```

---

## 5. Prompt 构建

### 5.1 Prompt 结构

PromptBuilder 构建的 Prompt 包含四个部分：

```
=== 600019 账户状态 ===

当前持仓: 5000 股 | 成本价 15.20 | 当前价 16.50
持仓市值: 82500.00 元 | 浮动盈亏: +8.55%
可用资金: 17500.00 元 | 总资产: 100000.00 元
仓位比例: 82.5%

=== 600019 市场数据 ===

当前价格 = 16.50, 当前MACD = 0.0234

=== 日线周期 (最近30个交易日) ===

日期           开盘      最高      最低      收盘      成交量
2024-01-15    15.80     16.20     15.60     16.00     1234567
2024-01-16    16.00     16.50     15.90     16.30     1345678
...
2024-01-22    16.20     16.80     16.10     16.50     1456789 <- 当前

MACD: [0.0123, 0.0156, 0.0189, 0.0212, 0.0234]
RSI: [45.2, 48.3, 52.1, 55.8, 58.2]

=== 量化数据 ===

价格变化: 5日: +3.12% | 10日: +5.45% | 20日: +8.20%
成交量变化: 今日/5日均量: 1.25x
布林带位置: 65.3% (0=下轨, 100=上轨)
RSI(30): 58.2 (中性偏多)
MACD信号: 多头趋势

请根据以上数据分析当前市场状况，给出你的交易决策。
```

### 5.2 核心构建代码

```python
# backend/agents/llm/prompt_builder.py

class PromptBuilder:
    def build_prompt(self, account, market_data, current_idx, indicators):
        sections = []

        # 1. 账户状态
        sections.append(self._build_account_section(account))

        # 2. 市场数据（OHLCV 历史）
        sections.append(self._build_market_section(
            account.stock_code, market_data, current_idx, indicators
        ))

        # 3. 量化指标
        sections.append(self._build_quant_section(
            market_data, current_idx, indicators
        ))

        # 4. 决策请求
        sections.append("请根据以上数据分析当前市场状况，给出你的交易决策。")

        return "\n\n".join(sections)
```

---

## 6. LLM Client 与 vLLM 交互

### 6.1 HTTP 请求构造

```python
# backend/agents/llm/client.py

class LLMClient:
    def chat_completion(self, messages, temperature=None, max_tokens=None):
        """发送 OpenAI 兼容的 Chat Completion 请求"""

        payload = {
            "model": self.config.model,           # e.g., "qwen2.5-7b-instruct"
            "messages": messages,
            "temperature": temperature or 0.1,
            "max_tokens": max_tokens or 256
        }

        response = self.client.post(
            f"{self.config.api_base_url}/chat/completions",  # e.g., http://localhost:8080/v1/chat/completions
            json=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        )

        return response.json()
```

### 6.2 System Prompt (LLMConfig 默认)

```python
system_prompt = """你是一个专业的量化交易分析师。根据提供的市场数据和账户状态，分析当前市场情况并给出交易建议。

你的回复必须是一个JSON对象，格式如下：
{"action": 0.0, "reasoning": "分析理由"}

action取值范围：
- 正数(0.0 到 1.0): 买入，数值表示使用可用资金的百分比
- 负数(-1.0 到 0.0): 卖出，数值的绝对值表示卖出持仓的百分比
- 0.0: 持有不动

示例：
- {"action": 0.5, "reasoning": "MACD金叉，RSI处于中性区间，建议半仓买入"}
- {"action": -0.3, "reasoning": "价格触及布林带上轨，RSI超买，建议减仓30%"}
- {"action": 0.0, "reasoning": "市场震荡，信号不明确，建议观望"}

请基于技术分析和风险管理给出你的决策。"""
```

### 6.3 请求与响应示例

**请求体**:
```json
{
  "model": "qwen2.5-7b-instruct",
  "messages": [
    {
      "role": "system",
      "content": "你是一个专业的量化交易分析师..."
    },
    {
      "role": "user",
      "content": "=== 600019 账户状态 ===\n\n当前持仓: 5000 股..."
    }
  ],
  "temperature": 0.1,
  "max_tokens": 256
}
```

**响应体**:
```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "{\"action\": 0.3, \"reasoning\": \"MACD处于多头趋势，RSI中性偏多(58.2)，布林带位置65%显示上涨空间仍存在。建议加仓30%。\"}"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 450,
    "completion_tokens": 85,
    "total_tokens": 535
  }
}
```

### 6.4 响应解析

```python
def get_trading_action(self, prompt):
    """获取交易动作"""
    messages = [
        {"role": "system", "content": self.config.system_prompt},
        {"role": "user", "content": prompt}
    ]

    response = self.chat_completion(messages)
    content = response["choices"][0]["message"]["content"]

    # 解析 JSON
    action, reasoning = self._parse_action_response(content)
    return action, reasoning

def _parse_action_response(self, content):
    """解析 LLM 响应，提取 action 和 reasoning"""
    try:
        # 尝试直接 JSON 解析
        data = json.loads(content)
    except json.JSONDecodeError:
        # 尝试从文本中提取 JSON
        json_match = re.search(r'\{[^{}]*"action"[^{}]*\}', content)
        if json_match:
            data = json.loads(json_match.group())
        else:
            data = {}

    action = data.get("action", 0.0)
    action = max(-1.0, min(1.0, float(action)))  # Clamp to [-1, 1]

    reasoning = data.get("reasoning", content[:200])

    return action, reasoning
```

---

## 7. 动作解析与执行

### 7.1 动作含义

| 动作值 | 含义 | 执行逻辑 |
|--------|------|----------|
| `+0.5` | 买入 50% | 使用 50% 可用资金买入 |
| `+1.0` | 全仓买入 | 使用 100% 可用资金买入 |
| `-0.3` | 卖出 30% | 卖出 30% 持仓 |
| `-1.0` | 清仓 | 卖出全部持仓 |
| `0.0` | 持有 | 不进行交易 |

### 7.2 执行代码

```python
# backend/api/routes/backtest.py - run_range_backtest()

if ActionSpaceConfig.is_hold_action(action):
    action_type = "hold"

elif ActionSpaceConfig.is_buy_action(action):  # action > HOLD_THRESHOLD
    buy_pct = float(action)
    max_buyable = int(balance / (current_price * (1 + TRANSACTION_FEE)))
    trade_shares = round(max_buyable * buy_pct)

    if trade_shares > 0:
        action_type = "buy"
        trade_value = trade_shares * current_price * (1 + TRANSACTION_FEE)
        balance -= trade_value
        stock_owned += trade_shares

else:  # Sell action
    sell_pct = abs(float(action))
    trade_shares = round(stock_owned * sell_pct)

    if trade_shares > 0:
        action_type = "sell"
        trade_value = trade_shares * current_price * (1 - TRANSACTION_FEE)
        balance += trade_value
        stock_owned -= trade_shares
```

---

## 8. 完整时序图

```
┌──────────┐     ┌───────────┐     ┌───────────┐     ┌──────────────┐     ┌──────────┐
│  前端    │     │ FastAPI   │     │ LLMAgent  │     │ PromptBuilder│     │ LLMClient│
└────┬─────┘     └─────┬─────┘     └─────┬─────┘     └──────┬───────┘     └────┬─────┘
     │                 │                 │                  │                  │
     │ POST /run-range │                 │                  │                  │
     │ agent_type=llm  │                 │                  │                  │
     │────────────────>│                 │                  │                  │
     │                 │                 │                  │                  │
     │                 │ 加载 LLM 配置    │                  │                  │
     │                 │ 创建 LLMAgent    │                  │                  │
     │                 │────────────────>│                  │                  │
     │                 │                 │                  │                  │
     │                 │                 │                  │                  │
     │                 │ ═══════ 回测循环开始 (for i in range) ════════        │
     │                 │                 │                  │                  │
     │                 │ set_env_context │                  │                  │
     │                 │────────────────>│                  │                  │
     │                 │                 │ 保存市场数据上下文 │                  │
     │                 │                 │                  │                  │
     │                 │ select_action   │                  │                  │
     │                 │────────────────>│                  │                  │
     │                 │                 │                  │                  │
     │                 │                 │ build_prompt     │                  │
     │                 │                 │─────────────────>│                  │
     │                 │                 │                  │                  │
     │                 │                 │   构建账户状态    │                  │
     │                 │                 │   构建市场数据    │                  │
     │                 │                 │   构建量化指标    │                  │
     │                 │                 │                  │                  │
     │                 │                 │ <─────────────────│                  │
     │                 │                 │   prompt 字符串   │                  │
     │                 │                 │                  │                  │
     │                 │                 │ get_trading_action                  │
     │                 │                 │─────────────────────────────────────>│
     │                 │                 │                  │                  │
     │                 │                 │                  │   ┌──────────────┴───┐
     │                 │                 │                  │   │   vLLM Server    │
     │                 │                 │                  │   │                  │
     │                 │                 │                  │   │ POST /chat/      │
     │                 │                 │                  │   │   completions    │
     │                 │                 │                  │   │                  │
     │                 │                 │                  │   │ 返回 JSON:       │
     │                 │                 │                  │   │ {action, reason} │
     │                 │                 │                  │   └──────────────┬───┘
     │                 │                 │                  │                  │
     │                 │                 │ <─────────────────────────────────────│
     │                 │                 │  (action, reasoning)                │
     │                 │                 │                  │                  │
     │                 │ <────────────────│                  │                  │
     │                 │   action: float │                  │                  │
     │                 │                 │                  │                  │
     │                 │ 执行交易逻辑     │                  │                  │
     │                 │ 更新 balance,   │                  │                  │
     │                 │ stock_owned     │                  │                  │
     │                 │                 │                  │                  │
     │                 │ ═══════ 回测循环结束 ═════════════════                 │
     │                 │                 │                  │                  │
     │                 │ 计算回测指标     │                  │                  │
     │                 │                 │                  │                  │
     │ <───────────────│                 │                  │                  │
     │  返回结果 JSON   │                 │                  │                  │
     │  (metrics,      │                 │                  │                  │
     │   results,      │                 │                  │                  │
     │   llm_stats,    │                 │                  │                  │
     │   llm_reasoning)│                 │                  │                  │
     │                 │                 │                  │                  │
```

---

## 9. 配置说明

### 9.1 LLMConfig 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `api_base_url` | `https://api.openai.com/v1` | LLM API 地址 |
| `api_key` | `""` | API 密钥 |
| `model` | `gpt-4o-mini` | 模型名称 |
| `temperature` | `0.1` | 采样温度（越低越确定性） |
| `max_tokens` | `256` | 最大生成 token 数 |
| `timeout` | `30.0` | 请求超时时间（秒） |
| `max_retries` | `3` | 最大重试次数 |
| `include_history_days` | `30` | Prompt 中包含的历史天数 |

### 9.2 vLLM 服务配置示例

```bash
# 启动 vLLM 服务
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --host 0.0.0.0 \
    --port 8080 \
    --served-model-name qwen2.5-7b-instruct
```

对应前端配置：
```
API Base URL: http://localhost:8080/v1
Model: qwen2.5-7b-instruct
Temperature: 0.1
```

### 9.3 回测响应结构

```json
{
  "status": "success",
  "stock_code": "600019",
  "agent_type": "llm",
  "range": {"start": 100, "end": 500},
  "metrics": {
    "initial_asset": 182500.00,
    "final_asset": 195000.00,
    "total_return": 6.85,
    "max_drawdown": 3.21,
    "buy_count": 15,
    "sell_count": 12,
    "baseline_return": 4.50,
    "excess_return": 2.35
  },
  "results": [
    {
      "index": 100,
      "date": "2024-01-15",
      "close": 16.50,
      "action": 0.3,
      "action_type": "buy",
      "trade_shares": 500,
      "balance": 75250.00,
      "stock_owned": 5500,
      "asset": 166000.00
    },
    ...
  ],
  "llm_stats": {
    "total_requests": 400,
    "total_tokens": 214000,
    "failed_requests": 2,
    "success_rate": 0.995
  },
  "llm_reasoning_sample": [
    {
      "step": 395,
      "action": -0.2,
      "reasoning": "RSI达到68接近超买区，MACD出现顶背离迹象，建议适当减仓20%"
    },
    ...
  ]
}
```

---

## 总结

### 关键流程

1. **前端** → 选择时间范围 + agent_type="llm" → POST `/api/backtest/run-range`
2. **后端** → 加载 LLM Profile 配置 → 创建 `LLMAgent`
3. **回测循环**：
   - `set_env_context()` 设置当前市场状态
   - `select_action()` → `PromptBuilder` 构建 Prompt
   - `LLMClient` → HTTP POST 到 vLLM API
   - 解析 JSON 响应 `{action, reasoning}`
   - 执行交易逻辑
4. **返回** → 回测指标 + 每步结果 + LLM 统计信息

### 与 PPO 回测的差异

| 方面 | PPO Agent | LLM Agent |
|------|-----------|-----------|
| **模型加载** | 加载 .pth 权重文件 | 无需加载，调用 API |
| **决策方式** | 神经网络前向传播 | HTTP 请求 + JSON 解析 |
| **输入格式** | 归一化状态向量 | 结构化文本 Prompt |
| **延迟** | ~1ms | ~500ms-2000ms |
| **成本** | 仅计算资源 | API 调用费用 / GPU 推理成本 |
| **可解释性** | 无（黑盒） | 有（reasoning 字段） |

---

*文档创建时间: 2024*
*基于项目源码: backend/api/routes/backtest.py, backend/agents/llm_agent.py, backend/agents/llm/client.py, backend/agents/llm/prompt_builder.py*
