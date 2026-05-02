# Portfolio 市场训练功能文档

## 概述

Portfolio 市场训练模块为组合交易提供完整的强化学习训练框架，支持多股票持仓管理、课程学习、实时进度监控和服务器重启后训练恢复。

## 核心功能

### 1. 会话管理

基于子进程的会话管理机制，确保训练过程稳定可靠。

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| `PortfolioTrainingManager` | `portfolio/trainer.py` | 会话生命周期管理 |
| `PortfolioTrainingSession` | `portfolio/trainer.py` | 会话状态数据类 |
| `PortfolioTrainingGateway` | `portfolio/gateway.py` | WebSocket 实时通信 |
| `PortfolioStateIO` | `portfolio/state_io.py` | 状态持久化 |

#### 会话状态

```python
class PortfolioTrainingStatus(Enum):
    PENDING = "pending"      # 等待启动
    RUNNING = "running"     # 训练中
    PAUSED = "paused"       # 已暂停
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"       # 失败
    CANCELLED = "cancelled" # 已取消
```

### 2. 状态持久化

训练状态自动保存到 `backend/portfolio_state/` 目录，支持服务器重启后恢复。

#### 状态文件结构

```
backend/portfolio_state/
├── {session_id}.json           # 训练状态文件
├── {session_id}.stop          # 停止信号文件
└── logs/
    └── {session_id}.log       # 训练日志
```

#### 状态文件格式

```json
{
  "session_id": "portfolio_abc123",
  "status": "running",
  "episode": 100,
  "total_episodes": 1000,
  "current_reward": 1234.5,
  "best_reward": 5678.9,
  "curriculum_phase": "A",
  "portfolio_value": 1500000.0,
  "portfolio_return": 0.5,
  "cash_ratio": 0.2,
  "start_time": "2024-01-15T10:00:00",
  "config": {...}
}
```

### 3. WebSocket 实时通信

通过 WebSocket 实时推送训练进度，支持前端实时展示。

#### WebSocket 端点

```
ws://localhost:8000/api/portfolio/ws/{session_id}
```

#### 消息格式

**进度更新**
```json
{
  "type": "progress",
  "session_id": "portfolio_abc123",
  "status": "running",
  "current_episode": 100,
  "total_episodes": 1000,
  "total_reward": 1234.5,
  "best_reward": 5678.9,
  "curriculum_phase": "A",
  "portfolio_value": 1500000.0,
  "portfolio_return": 50.0,
  "cash_ratio": 20.0,
  "progress_percent": 10.0,
  "elapsed_time": 120.5,
  "estimated_remaining": 1080.0,
  "timestamp": "2024-01-15T10:02:00"
}
```

**训练完成**
```json
{
  "type": "completed",
  "session_id": "portfolio_abc123",
  "status": "completed",
  "current_episode": 1000,
  "total_episodes": 1000,
  "total_reward": 9999.9,
  "best_reward": 9999.9,
  "elapsed_time": 1200.0
}
```

### 4. 子进程训练

训练在独立子进程中运行，服务器重启后训练继续。

#### 进程管理

- 自动创建子进程
- PID 跟踪和监控
- 优雅停止信号
- 强制终止机制（Windows: taskkill, Linux: kill）

### 5. 课程学习

支持 Phase A/B 两阶段课程学习策略。

#### Phase A（冻结 Backbone）
- 冻结 Backbone 特征提取器
- 仅训练 Cross-Attention 和 Heads
- 快速适应任务特定特征

#### Phase B（解冻 Backbone）
- 解冻 Backbone 进行微调
- 学习率降低为原来的 0.1 倍
- 精细调整整体表示

## API 接口

### 启动训练

```http
POST /api/portfolio/training/start
Content-Type: application/json

{
  "stock_pool": [
    {"code": "600019", "dataset": "raw"},
    {"code": "600000", "dataset": "raw"}
  ],
  "min_stocks": 1,
  "max_stocks": 5,
  "initial_cash": 1000000.0,
  "num_episodes": 1000,
  "pretrained_model_path": null,
  "use_curriculum": true,
  "variable_context": false
}
```

**响应**
```json
{
  "session_id": "portfolio_abc123",
  "status": "running",
  "episode": 0,
  "total_episodes": 1000,
  "current_reward": 0,
  "best_reward": 0,
  "curriculum_phase": "A",
  "portfolio_value": 1000000.0,
  "portfolio_return": 0,
  "cash_ratio": 0
}
```

### 获取训练状态

```http
GET /api/portfolio/training/{session_id}/status
```

### 列出所有会话

```http
GET /api/portfolio/training/sessions
```

**响应**
```json
{
  "sessions": [
    {
      "id": "portfolio_abc123",
      "status": "running",
      "current_episode": 100,
      "total_episodes": 1000,
      "curriculum_phase": "A"
    }
  ]
}
```

### 停止训练

```http
POST /api/portfolio/training/{session_id}/stop
```

### WebSocket 连接

```javascript
const ws = new WebSocket('ws://localhost:8000/api/portfolio/ws/portfolio_abc123');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'progress') {
    // 更新进度条
    updateProgressBar(data.progress_percent);
    // 更新指标
    updateMetrics(data);
  } else if (data.type === 'completed') {
    // 训练完成
    showCompletion(data);
  }
};

// 心跳保活
setInterval(() => {
  ws.send('ping');
}, 30000);
```

## 使用流程

### 1. 准备工作

确保股票数据已下载：
```bash
# 通过前端下载股票数据
# 或使用 API
POST /api/data/download
{"stock_codes": ["600019", "600000"]}
```

### 2. 启动训练

**通过前端**
1. 打开 Portfolio 训练页面
2. 配置股票池和参数
3. 点击"开始训练"

**通过 API**
```bash
curl -X POST http://localhost:8000/api/portfolio/training/start \
  -H "Content-Type: application/json" \
  -d '{
    "stock_pool": [
      {"code": "600019", "dataset": "raw"},
      {"code": "600000", "dataset": "raw"}
    ],
    "num_episodes": 1000,
    "initial_cash": 1000000.0,
    "use_curriculum": true
  }'
```

### 3. 监控进度

- **WebSocket 实时监控**：连接 `ws://localhost:8000/api/portfolio/ws/{session_id}`
- **HTTP 轮询**：`GET /api/portfolio/training/{session_id}/status`

### 4. 停止训练

```bash
curl -X POST http://localhost:8000/api/portfolio/training/{session_id}/stop
```

### 5. 恢复训练

服务器重启后，训练自动恢复：
```bash
# 启动服务器
uvicorn api.main:app --reload --port 8000

# 检查恢复的会话
curl http://localhost:8000/api/portfolio/training/sessions
```

## 配置参数

### PortfolioConfig

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `stock_pool` | [] | 股票池 [(code, dataset), ...] |
| `min_stocks` | 0 | 最小持仓数量 (0=允许空仓) |
| `max_stocks` | 5 | 最大持仓数量 |
| `initial_cash` | 1000000.0 | 初始资金 |
| `use_curriculum` | true | 启用课程学习 |
| `curriculum_phase_a_episodes` | 100 | Phase A 持续 episodes |
| `variable_context` | false | 动态上下文 |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_episodes` | 1000 | 训练 episodes 总数 |
| `pretrained_model_path` | null | 预训练模型路径 |
| `hidden_dim` | 256 | 隐藏层维度 |
| `dropout` | 0.1 | Dropout 比率 |

## 奖励函数

Portfolio 奖励由多个组件组成：

```
reward = w1 * return + w2 * downside_risk + w3 * differential
```

| 组件 | 权重 | 说明 |
|------|------|------|
| `return` | 1.0 | 投资组合收益率 |
| `downside_risk` | 0.1 | 下行风险惩罚 |
| `differential` | 1.5 | 相对基准超额收益 |

## 文件结构

```
backend/
├── portfolio/
│   ├── __init__.py
│   ├── env_portfolio.py       # 组合交易环境
│   ├── networks.py            # Actor-Critic 网络
│   ├── train_portfolio.py     # 训练器实现
│   ├── reward.py              # 奖励函数
│   ├── stock_scorer.py        # 股票评分
│   ├── visualizer.py          # 可视化工具
│   ├── state_io.py           # 状态持久化 ⭐
│   ├── gateway.py            # WebSocket Gateway ⭐
│   ├── trainer.py            # 会话管理 ⭐
│   └── portfolio_state.py    # 持仓状态
├── portfolio_train_process.py # 子进程训练脚本 ⭐
├── api/
│   └── routes/
│       └── portfolio.py       # API 端点 ⭐
└── tests/portfolio/
    ├── test_state_io.py       # ⭐
    ├── test_gateway.py        # ⭐
    ├── test_trainer.py        # ⭐
    └── test_subprocess.py     # ⭐

backend/portfolio_state/        # 状态文件目录
└── {session_id}.json
```

## 测试覆盖

| 测试模块 | 测试数量 | 覆盖率 |
|---------|---------|--------|
| state_io.py | 23 | 90%+ |
| gateway.py | 19 | 85%+ |
| trainer.py | 13 | 85%+ |
| subprocess.py | 16 | 80%+ |
| **总计** | **71** | - |

运行测试：
```bash
cd backend
pytest tests/portfolio/test_state_io.py tests/portfolio/test_gateway.py tests/portfolio/test_trainer.py tests/portfolio/test_subprocess.py -v
```

## 常见问题

### 1. 训练启动失败

**错误**: "股票池中没有可用的股票数据"
**解决**: 确保已下载股票数据
```bash
# 检查数据
ls database/stockData/

# 下载数据
POST /api/data/download {"stock_codes": ["600019", "600000"]}
```

### 2. WebSocket 连接失败

**错误**: 前端显示 "连接失败，回退到轮询"
**检查**:
1. 服务器是否运行
2. session_id 是否正确
3. 训练是否已开始

### 3. 训练进度不更新

**解决**: 检查日志文件
```
backend/portfolio_state/logs/{session_id}.log
```

### 4. 无法停止训练

**手动停止**: 删除停止信号文件
```bash
del backend/portfolio_state\{session_id}.stop
```

## 后续优化方向

1. **TensorBoard 集成**：统一训练日志
2. **模型检查点**：定期保存中间模型
3. **超参数调优**：自动搜索最优配置
4. **多 GPU 训练**：支持分布式训练

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2024-01 | 初始版本 |
| v1.1 | 2024-02 | 添加会话管理、WebSocket、子进程训练 |
