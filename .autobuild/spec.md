# 单股 RL P0 优化 — Spec v2

> 日期: 2026-05-05
> 版本: v2（Codex 审查修正后）
> 来源: RL 策略迭代优化框架 + Codex 对抗审查

---

## 0. Codex 审查修正记录

| 问题 | 修正 |
|------|------|
| 奖励权重放错 TrainingConfig | 移到 RewardConfig，保持命名一致 |
| Entropy 退火无 episode 传入 | 改用 `total_steps` 退火（PPOAgent 内部已有） |
| Phase 1/2 并行矛盾 | 改为纯顺序 Phase 0→1→2→3 |
| 验证集定义不足 | 使用 test split，独立 eval env |
| 验证污染训练状态 | 创建独立 env，torch.no_grad + deterministic |
| Inaction penalty 行为模糊 | 用实际成交/持仓变化判断，非 raw action |
| Portfolio entropy 不在 PPOAgent | 拆为 Phase 0 独立处理 portfolio |
| Checkpoint 兼容性 | 用 total_steps 退火，不依赖 checkpoint 新字段 |
| 术语不一致 | 统一用 RewardConfig 现有命名 |

---

## 1. 产品定位

### 问题
单股 RL 模型 (session 1a9b5155) 本质是"买入并持有"：
- 收益 +312.98% vs B&H +320.91%（跑输 7.9%）
- 胜率 5.2%，买入 70/卖出 7/持有 423

根因：entropy 探索不足 + 无 inaction 惩罚 + 奖励权重失衡 + 无验证

### 目标
超额收益 > 0%，胜率 > 30%，动作均值 < 0.6

---

## 2. 开发阶段拆分（纯顺序）

### Phase 0: Config 基础设施 + Portfolio Entropy

**目标**: 在 config 层添加所有新字段，同时处理 portfolio entropy

**涉及文件**:
- `backend/core/config.py` — 添加 entropy + inaction + eval + 权重配置
- `backend/portfolio_train_process.py` — portfolio entropy 配置化

**验收条件**:
1. `TrainingConfig` 新增:
   - `entropy_coef: float = 0.05`（初始值）
   - `entropy_coef_end: float = 0.01`（退火终点）
   - `entropy_decay_steps: int = 500000`（基于 total_steps）
   - `eval_interval: int = 50`（episode 间隔）
   - `inaction_penalty_strength: float = 0.01`
   - `inaction_penalty_warmup: int = 50`
   - `inaction_penalty_max: float = 0.5`
2. `RewardConfig` 新增（保持现有命名风格）:
   - `default_weight_return: float = 0.3`（原 1.0）
   - `default_weight_differential: float = 10.0`（原 5.0）
3. `portfolio_train_process.py:598` 的 `entropy_coef = 0.01` 改为从 `training_config.entropy_coef` 读取
4. `train_process.py` 构造 TrainingConfig 时映射新增字段（从 config_dict）
5. 所有新字段有合理默认值，旧 checkpoint 无需修改

**接口签名**:
```python
# core/config.py — TrainingConfig 新增字段
entropy_coef: float = 0.05
entropy_coef_end: float = 0.01
entropy_decay_steps: int = 500000
eval_interval: int = 50
inaction_penalty_strength: float = 0.01
inaction_penalty_warmup: int = 0.01
inaction_penalty_max: float = 0.5

# core/config.py — RewardConfig 修改默认值
default_weight_return: float = 0.3     # 原 1.0
default_weight_differential: float = 10.0  # 原 5.0
```

### Phase 1: Entropy 系数动态退火（PPOAgent）

**目标**: PPOAgent 内部用 total_steps 计算 entropy 系数

**涉及文件**:
- `backend/agents/ppo.py` — 替换 3 处硬编码 (:575, :1144, :1398)

**验收条件**:
1. `PPOAgent.__init__` 从 `training_config.entropy_coef` 读取初始值，fallback 0.05
2. `PPOAgent.__init__` 读取 `entropy_coef_end` 和 `entropy_decay_steps`
3. 新方法 `_get_current_entropy_coef(self) -> float`:
   ```python
   def _get_current_entropy_coef(self) -> float:
       if self.entropy_decay_steps <= 0:
           return self.entropy_coef
       progress = min(1.0, self.total_updates / self.entropy_decay_steps)
       return self.entropy_coef_end + (self.entropy_coef - self.entropy_coef_end) * (1.0 - progress)
   ```
4. 3 处硬编码 `0.01 * entropy_loss` 全部替换为 `self._get_current_entropy_coef() * entropy_loss`
5. 不改变 PPOAgent 的公开方法签名
6. 旧 checkpoint 加载后 entropy_coef 使用默认值（不影响已有模型推理）

**关键**: 使用 `self.total_updates`（PPOAgent 内部已有），不需要外部传入 episode

### Phase 2: Inaction Penalty（stock_day_env）

**目标**: 对连续不成交（非 raw action，而是实际持仓无变化）施加递增惩罚

**涉及文件**:
- `backend/envs/stock_day_env.py` — 添加 inaction tracking + penalty

**验收条件**:
1. `__init__` 中初始化 `self._flat_inaction_steps = 0` 和 `self._position_hold_steps = 0`
2. 在 `step()` 中，动作执行后判断:
   - 如果**实际成交**（持仓变化）→ 重置两个计数器
   - 如果**有持仓且持有** → `_position_hold_steps += 1`（不惩罚，持股合理）
   - 如果**无持仓且不交易** → `_flat_inaction_steps += 1`
3. 在 `_calculate_reward()` 末尾:
   ```python
   if self._flat_inaction_steps > self.inaction_penalty_warmup:
       excess = self._flat_inaction_steps - self.inaction_penalty_warmup
       penalty = min(self.inaction_penalty_strength * math.log(1 + excess),
                     self.inaction_penalty_max)
       reward -= penalty
       info['reward_components']['inaction_penalty'] = -penalty
   ```
4. `reset()` 中重置两个计数器
5. `info['reward_components']` 中包含 `inaction_penalty` 字段（负值）
6. **default 模式和 swing 模式都生效**，swing 模式下 `swing_inaction_bonus` 与 penalty 独立计算
7. 阈值判断使用 `HOLD_THRESHOLD` 和 `_filter_continuous_action()` 的结果（即过滤后的动作），非 raw action

**关键区分**: 惩罚的是"空仓不动"，不是"持股不动"

### Phase 3: 奖励权重应用 + Episode 级验证

**目标**: 应用 RewardConfig 新权重；添加验证集评估

**涉及文件**:
- `backend/envs/stock_day_env.py` — 权重从 config 读取
- `backend/train_process.py` — 验证逻辑

**验收条件**:
1. `_calculate_reward()` 中 `w1, w2, w3, w4` 从 `self.config.reward` 读取，不再硬编码
2. 验证逻辑:
   - 每 `eval_interval` episodes 触发一次
   - 创建**独立 eval env**: `StockDayEnv(stock_list=[(code, "test")], train_mode=False)`
   - 在 `torch.no_grad()` 下运行 eval，使用 deterministic action (mean, 无噪声)
   - 运行 `min(eval_window, len(eval_data))` 步
   - 如果 eval 数据不足 `seq_length + 10`，跳过并记录 `eval_skipped_reason`
3. Eval metrics: `eval_return`, `eval_excess`, `eval_action_mean`, `eval_action_std`, `eval_skipped_reason`
4. Eval results 写入 episode_history JSONL（在对应 episode 的记录中嵌入 eval_summary 字段）
5. 训练 env 不受 eval 影响（独立 env 实例）
6. `eval_interval <= 0` 时完全跳过验证

---

## 3. Phase 依赖矩阵

| Phase | 文件 | depends_on | parallel_with |
|-------|------|------------|---------------|
| Phase 0 | config.py, portfolio_train_process.py, train_process.py | [] | [] |
| Phase 1 | ppo.py | [Phase 0] | [] |
| Phase 2 | stock_day_env.py | [Phase 0] | [] |
| Phase 3 | stock_day_env.py, train_process.py | [Phase 0, Phase 2] | [] |

**顺序**: Phase 0 → (Phase 1 ∥ Phase 2) → Phase 3

Phase 1 和 Phase 2 文件无交集（ppo.py vs stock_day_env.py），可并行。

---

## 4. 边缘情况

1. 旧 checkpoint 无新字段 → 默认值兜底
2. `entropy_coef_end > entropy_coef_start` → 线性升温（不报错，log warning）
3. `entropy_decay_steps <= 0` → 不退火，使用 `entropy_coef`
4. `inaction_penalty_warmup = 0` → 从第一步就惩罚空仓
5. `eval_interval <= 0` → 不验证
6. `eval_window > 数据长度` → `min(eval_window, len(data))`，不足 seq_length+10 则跳过
7. 奖励权重 = 0 → 该组件完全禁用
8. portfolio_train_process.py 的 entropy 不受 PPOAgent 改动影响（独立训练循环）

---

## 5. Checkpoint 兼容性

- entropy 退火基于 `total_updates`（PPOAgent 内部计数），resume 后从 checkpoint 的 `total_updates` 恢复，无跳变
- 旧 checkpoint 无 `entropy_coef` → PPOAgent 用默认值 0.05
- TrainingConfig 新字段全有默认值，旧 JSON 反序列化不会失败
