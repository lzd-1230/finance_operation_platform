# iTransformer MHV + 价格预测辅助分支设计

## 1. 目标

在当前 **iTransformer + MHV** 的 RL 训练中新增一个 **价格预测分支**（多步预测可选），使用 **L2/MSE 损失** 作为辅助任务，与 PPO 训练共同更新骨干网络（backbone）参数，以提升时序表示能力与训练稳定性。

核心思路：
- 将 “未来价格预测” 作为 **辅助监督信号**；
- 与策略/价值损失联训；
- 不改变现有动作空间与回测逻辑。

## 2. 总体架构

```
ContinuousActorCritic (iTransformer + MHV)
├── Actor Backbone (iTransformer)
│   ├── Policy Head (mean + log_std)
│   └── Price Forecast Head (aux)  ← L2/MSE loss
│
└── Critic Backbone (iTransformer)
    ├── MHV Value Heads (5 heads)
    └── (可选) Price Forecast Head (aux)
```

推荐默认：**只挂在 Actor Backbone**（降低与 value heads 的梯度耦合）。
如需更强监督，可配置为 **actor / critic / both**。

## 3. 预测目标设计

### 3.1 预测目标
- **默认目标**：未来 **收盘价 close**（或 `收盘`）
- 可选目标：
  - **log return**（更稳定）：`log(P_{t+h}) - log(P_t)`
  - **price delta**：`P_{t+h} - P_t`

建议默认使用 **normalized close**（与状态特征同尺度）。

### 3.2 多步预测
- 使用 `price_pred_horizons = (1, 5, 10)` 等形式
- 输出向量维度 = `len(horizons)`
- 若需要连续预测：可用 `pred_len = H` 表示 `t+1..t+H`

### 3.3 归一化与偏移
- 复用 `StateNormalizer` 的价格缩放逻辑
- 同时应用 `price_offset`（与环境保持一致）

### 3.4 边界处理
当剩余数据不足以覆盖 horizon 时：
- 使用 `mask` 过滤 loss
- 或者只对有效 horizon 计算 loss

## 4. 模型结构与接口

### 4.1 预测头 (PricePredictionHead)
```python
class PricePredictionHead(nn.Module):
    def __init__(self, in_dim, pred_len, hidden_dim=None):
        hidden_dim = hidden_dim or in_dim // 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pred_len)
        )

    def forward(self, features):
        # features: [B, hidden_dim]
        return self.net(features)  # [B, pred_len]
```

### 4.2 ContinuousActorCritic 扩展
新增：
- `actor_price_head`（默认启用）
- `critic_price_head`（可选）
- `predict_price(state, branch='actor')`

输出：`pred_prices` shape = `[B, pred_len]`

## 5. 损失函数集成

### 5.1 L2/MSE 公式
```
L_pred = mean( mask * (pred - target)^2 )
```

### 5.2 与 PPO 损失融合
推荐默认：
- `L_actor = L_policy + λ_pred * L_pred`
- `L_critic = L_value + L_entropy`（不变）

若选择 `apply_to = both`：
- `L_actor += λ_pred * L_pred_actor`
- `L_critic += λ_pred * L_pred_critic`

### 5.3 权重调度
提供可选 warmup：
- 训练前 `N` 步 `λ_pred=0`
- 之后线性/余弦提升到目标值

## 6. 数据流与集成点

```
Env.step() → info 中包含 future_price_targets (可选)
            ↓
RolloutBuffer 存储 targets / mask
            ↓
PPO.update() 计算 L_pred
            ↓
actor/critic 优化器更新 backbone
```

### 6.1 Env 侧生成 target（推荐）
在 `SingleStockDayEnv` 增加：
- `get_future_price_targets(date_idx, horizons)`
- 在 `step()` 的 `info` 中返回

注意：当前 state 对应的时间点是 `self.date - 1`。

### 6.2 Buffer 扩展
`RolloutBuffer` 追加字段：
- `price_targets: List[np.ndarray]`
- `price_target_masks: List[np.ndarray]`

### 6.3 PPOAgent.update() 扩展
- 从 buffer 取 targets/mask
- 前向计算预测
- 计算 `L_pred`
- 加到 actor/critic loss

## 7. 配置参数建议

### TrainingConfig
```python
use_price_pred: bool = True
price_pred_horizons: tuple = (1, 5, 10)
price_pred_loss_weight: float = 0.1
price_pred_apply_to: str = "actor"   # "actor" | "critic" | "both"
price_pred_target: str = "close"     # "close" | "log_return" | "delta"
price_pred_warmup_steps: int = 0
```

### ModelConfig
```python
price_pred_hidden_dim: int = 128  # 可选，默认 hidden_dim//2
```

## 8. 文件修改清单（设计方案）

| 文件 | 修改 | 说明 |
|------|------|------|
| `backend/models/networks.py` | 修改 | ContinuousActorCritic 加入预测 head 和 forward 接口 |
| `backend/models/aux_heads.py` | 新建 | PricePredictionHead |
| `backend/agents/buffer.py` | 修改 | 存储 price_targets / mask |
| `backend/agents/ppo.py` | 修改 | update() 中加入 L2 loss |
| `backend/envs/stock_day_env.py` | 修改 | 提供 future price targets |
| `backend/core/config.py` | 修改 | 新增配置字段 |
| `backend/train_process.py` | 修改 | 在训练循环中传递 targets |

## 9. 验证与指标

### 9.1 训练指标
- `price_pred_loss`
- `price_pred_mae`
- 可按 horizon 分拆统计

### 9.2 运行时检查
- 预测输出维度 = `len(horizons)`
- mask 生效：尾部 horizon 无数据时 loss 应忽略

## 10. 预期收益与风险

**收益**
- 更稳的时序表征
- 收敛更快 / 更鲁棒
- 提供可解释的“预测能力”监控指标

**风险**
- 预测任务过强 → 干扰策略学习
  - 通过 `λ_pred` 控制
- 目标尺度不一致 → loss 失衡
  - 统一归一化并可选 log-return

## 11. 使用示例

```python
config.training.use_price_pred = True
config.training.price_pred_horizons = (1, 5, 10)
config.training.price_pred_loss_weight = 0.05
config.training.price_pred_apply_to = "actor"
config.training.price_pred_target = "close"
```

---

> 备注：该分支仅训练期使用；回测/推理阶段可不启用预测 head（或仅记录预测以做诊断）。
