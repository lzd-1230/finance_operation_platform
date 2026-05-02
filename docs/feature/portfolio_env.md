# 多股票组合交易 RL 环境 - 完整功能文档

> **版本**: 1.1.0
> **状态**: ✅ 已完成并通过测试
> **测试覆盖**: 131/131 测试通过
> **更新日期**: 2026-02-11

## 更新日志 (v1.1.0)

### 2026-02-11 前后端集成修复

**修复内容:**
1. **前端股票加载修复** - `Portfolio.vue` 改用 `dataApi.listFiles()` 获取已下载股票
2. **后端 API 格式统一** - `/api/data/stocks` 返回 `{stocks: [...]}` 格式，支持分页
3. **导入路径统一** - 所有 Portfolio 模块使用绝对导入 `from backend.xxx import ...`
4. **测试验证** - 131 个测试全部通过

**修复的文件:**
- `frontend/src/views/Portfolio.vue`
- `backend/api/routes/data.py`
- `backend/api/routes/portfolio.py`
- `backend/portfolio/*.py` (导入路径)

---

## 概述

多股票组合交易强化学习环境 (`PortfolioEnv`) 是一个生产级的组合交易系统，支持：

- 多股票动态组合权重分配
- 课程学习 (Curriculum Learning)
- MHV (Multi-Head Value) 多头价值估计
- 可变上下文长度训练
- 完整的前后端界面

---

## 目录

- [架构概览](#架构概览)
- [前端使用](#前端使用)
- [后端 API](#后端-api)
- [核心模块](#核心模块)
- [测试验证](#测试验证)
- [配置说明](#配置说明)
- [使用示例](#使用示例)
- [已知问题与修复](#已知问题与修复)

---

## 架构概览

```
┌─────────────────────────────────────────────────────────────────┐
│                        前端 (Vue.js)                            │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  Portfolio.vue - 5 个功能 Tab                           │    │
│  │  • 训练  • 股票打分  • 权重推荐  • 回测  • 模型管理      │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                              ↓ HTTP/WebSocket
┌─────────────────────────────────────────────────────────────────┐
│                        后端 API (FastAPI)                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  /api/portfolio/* - 7 个端点                            │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        共享层 (backend/core/)                   │
│  DataManager  │  StateBuilder  │  RiskMetrics  │  Transaction  │
│  ────────────│───────────────│──────────────│─────────────  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     组合模块 (backend/portfolio/)                │
│  ┌──────────────┐ ┌──────────────┐ ┌────────────────────────┐  │
│  │ PortfolioEnv │ │  Networks    │ │ PortfolioTrainer       │  │
│  │ (环境)        │ │  (Actor-Crit)│ │ (课程学习训练)          │  │
│  └──────────────┘ └──────────────┘ └────────────────────────┘  │
│  ┌──────────────┐ ┌──────────────┐ ┌────────────────────────┐  │
│  │ PortfolioRew │ │ StockScorer  │ │ PortfolioState         │  │
│  │ (奖励函数)    │ │ (批量打分)    │ │ (状态管理)              │  │
│  └──────────────┘ └──────────────┘ └────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 前端使用

### 访问入口

1. 启动前端服务：`cd frontend && npm run dev`
2. 访问：`http://localhost:5000`
3. 点击导航菜单：**组合交易**

### 功能 Tabs

| Tab | 功能说明 |
|-----|----------|
| **训练** | 股票池管理、训练配置、进度监控、奖励曲线 |
| **股票打分** | 批量打分多只股票，显示收益概率和不确定性 |
| **权重推荐** | 根据风险偏好生成目标权重分配 |
| **回测** | 组合回测，显示资产曲线和交易记录 |
| **模型管理** | 列出已保存的组合模型 |

### 训练流程示例

1. **添加股票到股票池**：
   - 输入股票代码（如 600019）
   - 选择数据集（train/test/raw）
   - 点击"添加"

2. **配置训练参数**：
   - 最少/最多股票数：3/10
   - 初始资金：1000000
   - 训练回合数：1000
   - 启用课程学习：是
   - （可选）预训练模型路径

3. **启动训练**：
   - 点击"启动训练"
   - 实时查看进度、当前奖励、课程阶段
   - 查看奖励曲线图表

4. **停止训练**：
   - 点击"停止训练"按钮

---

## 后端 API

### 启动服务

```bash
cd backend
uvicorn api.main:app --reload --port 8000
```

### API 端点

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/portfolio/training/start` | POST | 启动组合训练 |
| `/api/portfolio/training/{id}/status` | GET | 获取训练状态 |
| `/api/portfolio/training/{id}/stop` | POST | 停止训练 |
| `/api/portfolio/score` | POST | 批量打分股票 |
| `/api/portfolio/recommend` | POST | 获取组合推荐 |
| `/api/portfolio/backtest/start` | POST | 启动组合回测 |
| `/api/portfolio/models/list` | GET | 列出可用模型 |

### 请求示例

**启动训练**：
```json
POST /api/portfolio/training/start
{
  "stock_pool": [
    {"code": "600019", "dataset": "train"},
    {"code": "600000", "dataset": "train"}
  ],
  "min_stocks": 2,
  "max_stocks": 5,
  "initial_cash": 1000000.0,
  "num_episodes": 1000,
  "use_curriculum": true,
  "variable_context": false,
  "pretrained_model_path": null
}
```

**批量打分**：
```json
POST /api/portfolio/score
{
  "stock_codes": ["600019", "600000", "000001"],
  "model_path": "./model/portfolio/best_model.pt",
  "seq_length": 10
}
```

**权重推荐**：
```json
POST /api/portfolio/recommend
{
  "stock_codes": ["600019", "600000", "000001"],
  "model_path": "./model/portfolio/best_model.pt",
  "initial_cash": 1000000.0,
  "risk_tolerance": "medium"
}
```

---

## 核心模块

### PortfolioEnv (`env_portfolio.py`)

组合交易环境，支持多股票动态组合。

**状态空间**: `(N, seq_len, features + 3)`
- N: 当前活跃股票数（动态变化）
- seq_len: 序列长度（支持可变）
- features: 技术指标特征
- +3: position_weight, cash_ratio, total_value_scaled

**动作空间**: `(N + 1,)` - N 只股票 + 1 个现金

**关键方法**:
- `reset()`: 重置环境，采样活跃股票
- `step(action)`: 执行动作，返回 (state, reward, terminated, truncated, info)
- `_build_state()`: 构建状态表示

### PortfolioActorCritic (`networks.py`)

组合 Actor-Critic 网络架构。

```
Input: (B, N, seq_len, features+3)
  ↓
LSTM-ResNet Backbone (per-stock features)
  ↓
Cross-Stock Attention (Transformer Encoder)
  ↓
┌─────────────┬─────────────┬─────────────────┐
↓             ↓             ↓
Actor Head   Critic Head   Return Pred Head
(N+1 logits) (5-head MHV)  (N × horizons)
```

**关键方法**:
- `forward(state)`: 返回 (weight_logits, value_values, return_preds)
- `freeze_backbone()`: 冻结 backbone（课程学习 Phase A）
- `unfreeze_backbone()`: 解冻 backbone（课程学习 Phase B）

### PortfolioReward (`reward.py`)

组合奖励函数，支持 MHV 多头价值分解。

**奖励组件**:
```python
reward = w1 * portfolio_return
       - w2 * downside_risk
       + w3 * differential_return
       - w4 * turnover
       - w5 * concentration
```

**MHV 分解** (5 个头):
- Head 0: portfolio_return + terminal_reward
- Head 1: -(downside_risk + drawdown_penalty)
- Head 2: differential_return
- Head 3: -turnover
- Head 4: -concentration

### PortfolioTrainer (`train_portfolio.py`)

组合训练器，支持课程学习。

**课程学习**:
- **Phase A** (~100 episodes): 冻结 backbone，只训练 attention + heads
- **Phase B**: 解冻 backbone，降低学习率全参数训练

**关键方法**:
- `collect_episode()`: 收集一个 episode 的数据
- `update_policy()`: PPO 策略更新
- `_start_curriculum_phase_b()`: 从 Phase A 切换到 Phase B

### PortfolioStockScorer (`stock_scorer.py`)

批量股票评分器。

**输入**: 股票代码列表
**输出**: 每只股票的 {return_prob, uncertainty, composite_score}

---

## 测试验证

### 测试覆盖

| 测试文件 | 测试数 | 状态 |
|---------|--------|------|
| `test_reward.py` | 11 | ✅ 全部通过 |
| `test_networks.py` | 16 | ✅ 全部通过 |
| `test_env_portfolio.py` | 8 | ✅ 全部通过 |
| `test_env_complete.py` | 27 | ✅ 全部通过 |
| `test_e2e.py` | 14 | ✅ 全部通过 |
| `test_api_integration.py` | 14 | ✅ 全部通过 |
| `test_mhv_integration.py` | 6 | ✅ 全部通过 |
| `test_prediction_features.py` | 7 | ✅ 全部通过 |
| `test_reward_simplified.py` | 8 | ✅ 全部通过 |
| `test_smoke.py` | 13 | ✅ 全部通过 |
| `test_visualizer.py` | 7 | ✅ 全部通过 |

**总计**: 131/131 测试通过 ✅

### 运行测试

```bash
# 运行所有 Portfolio 测试
cd backend
pytest tests/portfolio/ -v

# 生成覆盖率报告
pytest tests/portfolio/ --cov=portfolio --cov-report=html

# 运行特定测试
pytest tests/portfolio/test_e2e.py -v
```

---

## 配置说明

### PortfolioConfig

```python
@dataclass
class PortfolioConfig:
    # 股票池配置
    stock_pool: List[Tuple[str, str]]  # [(code, dataset), ...]
    min_stocks: int = 3
    max_stocks: int = 10
    initial_cash: float = 1000000.0

    # 可变上下文长度
    variable_context: bool = False
    min_seq_length: int = 5
    max_seq_length: int = 30
    base_seq_length: int = 10

    # 奖励权重
    weight_return: float = 1.0
    weight_downside: float = 0.5
    weight_differential: float = 2.0
    weight_turnover: float = 0.5
    weight_concentration: float = 0.3

    # 课程学习
    use_curriculum: bool = True
    curriculum_phase_a_episodes: int = 100

    # 网络架构
    n_attention_heads: int = 4
    n_attention_layers: int = 2

    # 预测特征
    use_prediction_features: bool = False
```

---

## 使用示例

### Python 代码训练

```python
from core.config import SystemConfig
from portfolio.train_portfolio import PortfolioTrainer

# 配置
config = SystemConfig()
config.portfolio.stock_pool = [
    ("600019", "train"),
    ("600000", "train"),
    ("000001", "train"),
]
config.portfolio.min_stocks = 2
config.portfolio.max_stocks = 3

# 创建训练器
trainer = PortfolioTrainer(
    config=config,
    checkpoint_dir="./model/portfolio/session1",
    log_dir="./logs/portfolio/session1"
)

# 训练
for episode in range(1000):
    episode_data = trainer.collect_episode()
    if len(episode_data['states']) > 0:
        stats = trainer.update_policy(episode_data)
        print(f"Episode {episode}: Reward={episode_data['episode_reward']:.4f}")

    # 课程学习切换
    if episode == 100:
        trainer._start_curriculum_phase_b()
```

### 推理示例

```python
from portfolio.stock_scorer import PortfolioStockScorer

scorer = PortfolioStockScorer(
    model_path="./model/portfolio/best_model.pt",
    seq_length=10
)

results = scorer.score_stocks(["600019", "600000", "000001"])

for r in results:
    print(f"{r['stock_code']}: Score={r['composite_score']:.4f}, "
          f"ReturnProb={r['return_prob']:.4f}, "
          f"Uncertainty={r['uncertainty']:.4f}")
```

---

## 已知问题与修复

### 已修复的问题

| 问题 | 修复方案 | 状态 | 修复日期 |
|------|----------|------|----------|
| 动作采样使用 Categorical → one-hot | 改用确定性 Softmax | ✅ 已修复 | - |
| 策略损失计算错误 | 改用 MSE loss | ✅ 已修复 | - |
| 路由前缀重复 | 移除重复前缀 | ✅ 已修复 | - |
| 变量名冲突 (log_probs) | 重命名避免覆盖 | ✅ 已修复 | - |
| **前端股票列表加载失败** | **改用 `dataApi.listFiles()`** | ✅ 已修复 | 2026-02-11 |
| **后端 `/api/data/stocks` 返回格式不匹配** | **返回 `{stocks: [...]}` + 支持分页** | ✅ 已修复 | 2026-02-11 |
| **Portfolio 模块导入路径问题** | **统一使用绝对导入 `from backend.xxx`** | ✅ 已修复 | 2026-02-11 |

### 动作采样修复详情

**修复前**:
```python
dist = torch.distributions.Categorical(logits=weight_logits)
action_idx = dist.sample()
action = torch.zeros_like(weight_logits)
action[0, action_idx] = 1.0  # one-hot - 只能全仓一只股票
```

**修复后**（方案 A - 确定性 Softmax）:
```python
import torch.nn.functional as F

weights = F.softmax(weight_logits, dim=-1)
action = weights
log_prob = torch.log(weights + 1e-8).mean()
```

**效果**: Agent 现在可以学习细粒度权重分配，如 `[0.3, 0.4, 0.2, 0.1]`

---

## 与单股票环境的关系

```
┌─────────────────────────────────────────────────────────────┐
│                        共享层                                │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐   │
│  │ DataManager │ │ StateBuilder│ │  RiskMetrics        │   │
│  └─────────────┘ └─────────────┘ └─────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
         ↑                           ↑
         │                           │
┌─────────────────┐         ┌─────────────────┐
│  SingleStockEnv │         │  PortfolioEnv   │
│  (单股票交易)    │         │  (组合交易)      │
│  Action: [-1,1] │         │  Action: weights │
└─────────────────┘         └─────────────────┘
```

---

## 文件清单

### 前端
- `frontend/src/views/Portfolio.vue` - 主页面
- `frontend/src/api/index.js` - API 集成

### 后端核心
- `backend/portfolio/env_portfolio.py` - 组合环境
- `backend/portfolio/networks.py` - 网络架构
- `backend/portfolio/reward.py` - 奖励函数
- `backend/portfolio/train_portfolio.py` - 训练器
- `backend/portfolio/stock_scorer.py` - 评分器
- `backend/portfolio/portfolio_state.py` - 状态管理

### API
- `backend/api/routes/portfolio.py` - API 路由

### 测试
- `backend/tests/portfolio/test_reward.py`
- `backend/tests/portfolio/test_networks.py`
- `backend/tests/portfolio/test_env_complete.py`
- `backend/tests/portfolio/test_api_integration.py`
- `backend/tests/portfolio/test_e2e.py`
- `backend/tests/portfolio/run_all_tests.py`
- `backend/tests/portfolio/README.md`

---

## 快速开始

### 1. 准备数据

```bash
# 下载数据（使用项目的数据管理功能）
# 或将 CSV 文件放到 database/stockData/ 目录
```

### 2. 启动后端

```bash
cd backend
uvicorn api.main:app --reload --port 8000
```

### 3. 启动前端

```bash
cd frontend
npm run dev
```

### 4. 访问界面

打开浏览器访问 `http://localhost:5000`，点击"组合交易"

---

## 未来扩展

1. **WebSocket 实时训练进度**: 添加训练进度推送
2. **训练历史记录**: 保存和恢复训练会话
3. **更详细的回测图表**: 净值曲线、回撤分析
4. **多因子模型集成**: 基本面因子
5. **风险预算策略**: 风险平价
6. **动态股票池**: 根据市场状态调整
7. **多时间尺度**: 日频+周频+月频

---

**文档结束**
