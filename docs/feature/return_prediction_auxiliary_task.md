# 收益率预测辅助任务设计文档

## 1. 概述

收益率预测辅助任务是一种多任务学习方法，通过在强化学习（RL）训练过程中加入监督学习信号，帮助 Actor 网络学习更好的状态表征。

### 核心思想

```
┌─────────────────────────────────────────────────────────────┐
│                    Actor Backbone                           │
│              (LSTM-ResNet / iTransformer)                   │
│                         │                                   │
│         ┌───────────────┼───────────────┐                   │
│         ▼               ▼               ▼                   │
│   ┌──────────┐   ┌──────────────┐   ┌──────────────┐       │
│   │ Policy   │   │ Return Pred  │   │ (Phase 2)    │       │
│   │ Head     │   │ Head         │   │ Portfolio    │       │
│   │ (RL)     │   │ (Supervised) │   │ Head         │       │
│   └──────────┘   └──────────────┘   └──────────────┘       │
│         │               │                                   │
│    Action [-1,1]   Prob(收益>阈值)                           │
│                    [1d, 5d, 10d]                            │
└─────────────────────────────────────────────────────────────┘
```

**设计目的**：
- 辅助任务使用 Actor backbone 特征（共享表示学习）
- 不是自回归：每步独立预测，无误差累积
- 目的是学习更好的状态表征，而非精确预测未来
- 动态权重 λ 平衡 RL 和监督信号（前期高、后期低）

---

## 2. 预测目标

### 2.1 预测什么

**二分类标签（收益率是否超过阈值）**：

```python
log_return = log(P_{t+h} / P_t)
label_h = 1 if log_return > log(1 + threshold_return) else 0
```

其中：
- `P_t`：当前时刻的收盘价
- `P_{t+h}`：未来第 h 天的收盘价
- `threshold_return`：简单收益率阈值（默认 0.05）
- `h`：预测周期 (horizon)

### 2.2 为什么使用对数阈值

我们在内部计算 **对数收益率** 来判断是否超过阈值：
- 对数收益率数值更稳定，便于跨窗口比较
- 阈值由用户输入的简单收益率转换而来：`log(1 + threshold_return)`

### 2.3 预测周期 (Horizons)

默认配置：`horizons = (1, 5, 10)` 天

```python
# 每个 horizon 的含义
1天:  明日收益预测（短期趋势）
5天:  一周收益预测（中期趋势）
10天: 两周收益预测（长期趋势）
```

**Horizon 权重**：`horizon_weights = (0.5, 0.3, 0.2)`
- 近期预测权重更高（更重要，也更容易预测）
- 权重会被归一化

---

## 3. 预测时机与数据流

### 3.1 状态与预测目标的关系

```
时间轴:
Day:  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
      ├───────────────────────────────────┤
      └────────── seq_length=10 ──────────┘
                                          ↑
                                       Step t (date=10)
                                          │
    ┌─────────────────────────────────────┴─────────────────────────────────────┐
    │                                                                           │
    │  状态 s_t: Day 0-9 的市场数据 (过去10天)                                   │
    │  ════════════════════════════════════                                     │
    │  这是 Agent 能"看到"的信息，送入 Actor backbone 提取特征                   │
    │                                                                           │
    │  预测目标 (基于 Day 9 的收盘价 P_9):                                       │
    │  ════════════════════════════════════                                     │
    │  ├── label_1d  = 1 if log(P_10 / P_9)  > log(1+thr) else 0               │
    │  ├── label_5d  = 1 if log(P_14 / P_9)  > log(1+thr) else 0               │
    │  └── label_10d = 1 if log(P_19 / P_9)  > log(1+thr) else 0               │
    │                                                                           │
    │  注意: 预测目标是相对于状态窗口最后一天(Day 9)的收盘价                      │
    └───────────────────────────────────────────────────────────────────────────┘
```

### 3.2 训练时的处理流程

**关键区分: 标签生成 vs 损失计算**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Step 循环阶段                                     │
│                                                                             │
│  每个 Step 做什么:                                                          │
│  ├── 1. Agent 用 policy_old 选择 action (forward, no grad)                 │
│  ├── 2. 环境执行 step(action)，计算 reward                                  │
│  ├── 3. 环境生成预测标签 (只是查表读取未来价格，O(1) 操作)                   │
│  └── 4. 存入 Buffer: [state, action, reward, targets, masks]               │
│                                                                             │
│  注意: 这里 **不做预测，不计算损失，不更新网络**                              │
│        标签生成只是从数据集里读取未来价格，几乎无计算开销                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ 累积 100 步 (update_num)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PPO Update 阶段                                    │
│                                                                             │
│  批量处理 Buffer 中的 100 个样本:                                            │
│  ├── 1. 取出数据:                                                           │
│  │       states:         [100, seq_len, features]                          │
│  │       return_targets: [100, 3]  ← 100个样本 × 3个horizon                 │
│  │       return_masks:   [100, 3]                                          │
│  │                                                                          │
│  ├── 2. 批量预测 (一次 forward):                                            │
│  │       pred_logits = policy.predict_returns(states)  → [100, 3]          │
│  │                                                                          │
│  ├── 3. 计算损失:                                                           │
│  │       return_pred_loss = BCEWithLogits(pred_logits, return_targets, masks)│
│  │                                                                          │
│  └── 4. 更新网络 (一次 backward):                                           │
│          actor_loss = policy_loss + λ * return_pred_loss                   │
│          actor_loss.backward()                                              │
│          optimizer.step()                                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

**为什么这样设计？**
- **效率**: 批量处理比逐步处理快 10-100 倍
- **稳定性**: 与 PPO 更新同步，梯度更新频率一致
- **简洁性**: 复用现有的 Buffer 和更新机制

### 3.3 推理/回测时

```
回测时:
├── 只使用 Policy head 输出 action
├── Return Prediction head 不使用
└── 辅助任务只在训练时起作用，不影响推理速度
```

### 3.4 数据生成详解：环境 Step

```
Episode 内的每一步:

Step t:
├── 环境状态 s_t (包含过去 seq_length 天的市场数据)
├── Agent 选择 action
├── 环境执行 step(action)
│   ├── 计算 reward
│   ├── 计算分类标签 _compute_return_targets()
│   │   ├── label_1d = 1 if log(P_{t+1} / P_t)  > log(1+thr) else 0
│   │   ├── label_5d = 1 if log(P_{t+5} / P_t)  > log(1+thr) else 0
│   │   └── label_10d = 1 if log(P_{t+10} / P_t) > log(1+thr) else 0
│   └── 生成 mask (未来数据不可用时 mask=0)
└── 返回 info['return_targets'], info['return_masks']
```

**关键代码** (`stock_day_env.py:_compute_return_targets`):

```python
def _compute_return_targets(self) -> Tuple[np.ndarray, np.ndarray]:
    """计算收益率分类标签"""
    price_idx = self.date - 1 if self.date > 0 else 0
    current_close = self._get_price_value(price_idx, "close")

    targets = []
    masks = []

    log_threshold = np.log(1.0 + threshold_return)
    for h in self.return_pred_horizons:  # (1, 5, 10)
        future_idx = price_idx + h
        if future_idx < len(self.df) and current_close > 0:
            future_close = self._get_price_value(future_idx, "close")
            if future_close > 0:
                log_return = np.log(future_close / current_close)
                targets.append(1.0 if log_return > log_threshold else 0.0)
                masks.append(1.0)
            else:
                targets.append(0.0)
                masks.append(0.0)
        else:
            # 未来数据不可用（episode 末尾）
            targets.append(0.0)
            masks.append(0.0)

    return np.array(targets), np.array(masks)
```

### 3.2 数据存储：RolloutBuffer

```python
# store_reward() 时存储标签
buffer.add(
    state, action, logprob, reward, state_value, is_terminal,
    return_targets=info['return_targets'],   # [num_horizons]
    return_masks=info['return_masks']        # [num_horizons]
)
```

### 3.3 预测与损失计算：PPO Update

**更新触发时机**：与 PPO 更新完全同步

```
PPO update 触发时机:
├── Normal Mode: buffer 积累 update_num (默认100步)
└── Large Buffer Mode: buffer 积累 buffer_size (默认2048步)

每次 update() 内部:
for _ in range(K_epochs):  # 默认20次
    ├── 1. 计算 policy_loss (PPO-clip)
    ├── 2. 计算 value_loss (MHV或单头)
    ├── 3. 计算 return_pred_loss (辅助任务)  ← 同步计算
    ├── 4. actor_loss = policy_loss + λ * return_pred_loss
    └── 5. 同一个 backward() 更新 actor backbone
```

**关键代码** (`ppo.py:update`):

```python
# 在 PPO update 的 K_epochs 循环中
for _ in range(self.K_epochs):
    # ... 计算 policy_loss, value_loss ...

    # ========== Return Prediction Auxiliary Loss ==========
    return_pred_loss = torch.tensor(0.0, device=self.device)
    if self.use_return_prediction and return_pred_targets is not None:
        # 使用 actor backbone 预测收益率超过阈值的 logits
        pred_logits = self.policy.predict_returns(old_states)

        if pred_logits is not None:
            # 计算加权 BCEWithLogits 损失
            return_pred_loss = self.return_pred_loss_fn(
                pred_logits, return_pred_targets, return_pred_masks
            )

            # 动态权重调度
            lambda_pred = ReturnPredictionLoss.get_weight_schedule(
                self.total_steps,
                self.training_config.step_num * self.training_config.episode_num,
                initial_weight=self.return_pred_initial_weight,  # 0.5
                final_weight=self.return_pred_final_weight       # 0.01
            )

            return_pred_loss = lambda_pred * return_pred_loss

    # 合并到 actor loss
    actor_loss = policy_loss.mean() + return_pred_loss
```

---

## 4. 动态权重调度

### 4.1 调度策略

```
权重 λ
  ↑
0.5│━━━━━━━╲
   │        ╲
0.25│        ━━━━━━━━━━━━━━━━━╲
   │                          ╲
0.01│                          ━━━
   └──────────────────────────────→ 训练进度
      0%    20%              80%  100%

   [Warmup]  [Middle Phase]  [Decay]
```

**三阶段设计**：

| 阶段 | 进度 | 权重变化 | 目的 |
|------|------|----------|------|
| Warmup | 0-20% | 0.5 → 0.25 | 辅助任务主导，学习表征 |
| Middle | 20-80% | 保持 0.25 | 平衡 RL 和辅助任务 |
| Decay | 80-100% | 0.25 → 0.01 | RL 主导，微调策略 |

### 4.2 代码实现

```python
@staticmethod
def get_weight_schedule(
    step: int,
    total_steps: int,
    initial_weight: float = 0.5,
    final_weight: float = 0.01,
    warmup_ratio: float = 0.2,
    decay_start_ratio: float = 0.8
) -> float:
    """动态权重调度"""
    if total_steps <= 0:
        return initial_weight

    progress = step / total_steps
    middle_weight = (initial_weight + final_weight) / 2

    if progress < warmup_ratio:
        # Warmup阶段
        t = progress / warmup_ratio
        return initial_weight - (initial_weight - middle_weight) * t
    elif progress < decay_start_ratio:
        # Middle阶段
        return middle_weight
    else:
        # Decay阶段
        t = (progress - decay_start_ratio) / (1.0 - decay_start_ratio)
        return middle_weight - (middle_weight - final_weight) * t
```

---

## 5. 损失函数

### 5.1 加权 BCEWithLogits 损失

```python
Loss = Σ_h (w_h * BCEWithLogits(pred_logit_h, target_h) * mask_h) / Σ mask_h
```

其中：
- `w_h`：第 h 个 horizon 的权重（归一化后）
- `mask_h`：有效性掩码（1=有效，0=无效）

## 6. 网络结构

### 6.1 ReturnPredictionHead

```python
class ReturnPredictionHead(nn.Module):
    def __init__(self, hidden_dim, horizons=(1,5,10), dropout=0.1):
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),  # 256 -> 128
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_horizons)  # 128 -> 3
        )
    def forward(self, features):
        # features: [batch, hidden_dim] 来自 actor backbone
        return self.predictor(features)  # logits
```

### 6.2 ContinuousActorCritic 集成

```python
class ContinuousActorCritic(nn.Module):
    def __init__(self, ..., use_return_prediction=False, return_pred_horizons=(1,5,10)):
        # Actor backbone (共享)
        self.actor_backbone = LSTMResNet(...) or iTransformerBackbone(...)

        # Policy head
        self.actor_mean_head = nn.Linear(hidden_dim, 1)

        # Return prediction head (可选)
        if use_return_prediction:
            self.return_pred_head = ReturnPredictionHead(
                hidden_dim=hidden_dim,
                horizons=return_pred_horizons
            )

    def predict_returns(self, state):
        """预测未来收益率（使用 actor backbone 特征）"""
        if self.return_pred_head is None:
            return None
        features = self.actor_backbone(state)
        return self.return_pred_head(features)
```

---

## 7. 配置说明

### 7.1 ReturnPredictionConfig

```python
@dataclass
class ReturnPredictionConfig:
    enabled: bool = False                    # 是否启用
    horizons: Tuple[int, ...] = (1, 5, 10)   # 预测周期
    horizon_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)  # 各horizon权重
    loss_weight_initial: float = 0.5         # 初始辅助任务权重
    loss_weight_final: float = 0.01          # 最终辅助任务权重
    apply_to: str = "actor"                  # 应用到哪个网络
    threshold_return: float = 0.05           # 简单收益率阈值 (默认 5%)
```

### 7.2 启用方式

```python
config = SystemConfig(
    return_prediction=ReturnPredictionConfig(
        enabled=True,
        horizons=(1, 5, 10),
        loss_weight_initial=0.5,
        loss_weight_final=0.01
    )
)
```

---

## 8. 前端显示

### 8.1 Loss 图表

`Training.vue` 的 lossChartOption 包含 `return_pred_loss` 曲线：

```javascript
legend: {
  data: ['Total Loss', 'Policy Loss', 'Value Loss', 'Entropy Loss', 'Return Pred Loss']
},
series: [
  // ... 其他 loss ...
  {
    name: 'Return Pred Loss',
    type: 'line',
    data: metricsHistory.value.map(m => m.return_pred_loss || 0),
    smooth: true,
    lineStyle: { width: 1, opacity: 0.7 },
    itemStyle: { color: '#ec4899' }  // 粉色
  }
]
```

---

## 9. 关键设计决策

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 预测目标 | 对数收益率 | 可加性、对称性、数值稳定 |
| 使用 Actor backbone | 是 | 辅助任务帮助 Actor 学习更好的表征 |
| 自回归 | 否 | 每步独立预测，避免误差累积 |
| 动态权重 | 前高后低 | 初期学表征，后期专注策略 |
| 更新周期 | 与 PPO 同步 | 简化实现，共享梯度更新 |

---

## 10. 文件清单

| 文件 | 功能 |
|------|------|
| `backend/models/aux_heads.py` | ReturnPredictionHead 实现 |
| `backend/models/losses.py` | ReturnPredictionLoss + 权重调度 |
| `backend/models/networks.py` | ContinuousActorCritic 集成 |
| `backend/envs/stock_day_env.py` | `_compute_return_targets()` 生成标签 |
| `backend/agents/buffer.py` | RolloutBuffer 存储标签 |
| `backend/agents/ppo.py` | PPOAgent 集成辅助损失 |
| `backend/core/config.py` | ReturnPredictionConfig 配置类 |
| `backend/tests/test_return_prediction.py` | 单元测试 |
| `frontend/src/views/Training.vue` | 前端 Loss 图表显示 |

---

## 11. 后续扩展 (Phase 2)

- **多股票组合**：预测头支持 `(B, N, hidden_dim)` 输入
- **权重迁移**：`get_pretrained_components()` 返回可迁移组件
- **波动率预测**：可扩展 MultiTaskHead 添加更多辅助任务
