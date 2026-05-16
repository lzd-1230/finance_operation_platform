# 大趋势方向头设计

日期：2026-05-16
仓库：`/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation`

## 背景

当前单股 RL 的辅助收益预测路径使用 `target_mode=direction_value` 作为方向头。在这个模式下：

- `backend/models/aux_heads.py` 输出一个经过 `tanh` 约束的 `direction_value` 标量。
- `backend/training/stage1_dataset_builder.py` 将标签构造成 `tanh(future_log_return / direction_value_scale)`。
- `backend/agents/ppo.py` 为该模式选择 `ReturnPredictionValueLoss`，也就是 SmoothL1 回归损失。
- 配置中虽然读取了 `threshold_return`，但它没有参与 `direction_value` 标签定义。

对 `hstech_fresh_40608bfd` 的 stage1 观察显示，这个连续回归目标容易学成弱均值或多数方向基线：验证集 `sign_acc` 接近多数负样本基线，但相关性长期接近 0。这不符合“用方向预测过滤噪声决策”的目标。

## 目标

保留一个清晰的方向头，但将它重新定义为“中期大趋势预测器”：

- 预测未来中期是否出现有交易意义的上涨或下跌趋势。
- 对方向头监督损失忽略短期小波动和噪声样本。
- 对 UI 和 RL 逻辑继续暴露一个标量方向分数。
- 保留现有股票池、episode 长度和训练架构边界。

## 已确认方向

使用一个大趋势二分类 logit：

- 模型输出：一个原始 logit。
- 概率：`p_up_trend = sigmoid(logit)`。
- 展示或策略侧分数：`direction_score = 2 * p_up_trend - 1`。
- 正样本标签：未来中期收益达到或超过正阈值。
- 负样本标签：未来中期收益达到或低于负阈值。
- 中性区间：未来收益落在正负阈值之间时，从方向头 loss 中 mask 掉；如果样本过少，再考虑给极低权重，而不是直接当成某一类。

这样仍然保持“一个方向头”的使用心智，但训练目标从嘈杂的连续收益回归，变成更适合过滤噪声的大趋势事件预测。

## 标签语义

对一个前瞻周期 `H`，计算当前价格到 `t + H` 的未来收益。

推荐默认定义：

- 当 `future_return >= +large_trend_threshold` 时，`up_label = 1`。
- 当 `future_return <= -large_trend_threshold` 时，`down_label = 0`。
- 当 `abs(future_return) < large_trend_threshold` 时，`mask = 0`。

阈值应保持可配置：

- 兼容现有 `threshold_return`。
- 可以新增或别名一个更清楚的配置名，例如 `large_trend_threshold`。
- 对普通股票或高波动个股，`0.20` 仍可以作为大事件默认值。
- 对恒生科技 ETF 这类 ETF 标的，如果 `0.20` 导致有效样本太少，允许配置为 `0.08` 到 `0.12`。

实现时必须在 stage1 训练前和训练中输出标签支持度，让阈值过稀疏的问题能被直接看到。

## 备选方案

1. 单个“大涨趋势”二分类头。
   只预测是否存在大幅上涨事件。实现简单，但对卖出或回避决策较弱，因为负侧很容易混入大跌和中性噪声，除非额外精细 mask。

2. 单个“有符号大趋势”方向头。
   这是已确认方案。一个 logit 区分大上涨和大下跌，中性波动不主导 loss。它同时保持 UI 和模型契约简单。

3. 内部两个事件头：`big_up` 和 `big_down`，再压缩成一个 UI 分数。
   表达力更强，但重新引入多输出语义。除非单 logit 方案无法处理涨跌非对称，否则暂时不需要。

## 代码级设计

### Target Mode

新增一个目标模式，例如 `large_trend_binary`，不要静默复用旧的连续 `direction_value` 行为。

推荐配置：

```yaml
return_prediction:
  enabled: true
  target_mode: large_trend_binary
  horizons: [20]
  threshold_return: 0.10
  aux_loss_type: bce
```

`direction_value` 保留为旧模式，用于 checkpoint 兼容；新的恒生科技 fresh session 应使用 `large_trend_binary`。

### Head 输出

在 `backend/models/aux_heads.py` 中：

- 对 `large_trend_binary`，保持 `num_horizons = 1`。
- 返回原始 logit，不再返回 `tanh` 后的值。
- 只在指标、UI 或 detail 输出边界处转换为概率或方向分数。

### 标签构造

在 `backend/training/stage1_dataset_builder.py` 中：

- 使用正向中期 horizon 计算未来收益。
- 大上涨样本生成 target `1.0`。
- 大下跌样本生成 target `0.0`。
- 中性样本设置 mask `0.0`。
- 跟踪并输出 `large_up`、`large_down`、`neutral` 的样本数。

builder 不应让短期 imitation/event 过采样定义方向头验证质量。如果 imitation/event sampling 继续启用，方向头验证 batch 应使用自然分布的固定 batch，或使用单独的大趋势均衡 batch，并报告其分布。

### Loss

在 `backend/agents/ppo.py` 中：

- `large_trend_binary` 使用 BCE 或 focal BCE。
- 该模式不再使用 `ReturnPredictionValueLoss`。
- 如果有效正负样本不均衡，可以使用已有 focal loss 或显式 class weighting，但必须同时报告多数类 baseline。

### 指标

新模式需要替换或补充当前回归指标：

- `return_pred_large_trend_valid_count`
- `return_pred_large_trend_pos_rate`
- `return_pred_large_trend_majority_baseline_acc`
- `return_pred_large_trend_acc`
- `return_pred_large_trend_balanced_acc`
- `return_pred_large_trend_precision`
- `return_pred_large_trend_recall`
- `return_pred_large_trend_f1`
- `return_pred_large_trend_prob_mean`
- `return_pred_large_trend_prob_std`

为了 UI 连续性，仍然输出方向分数：

- `direction_score = 2 * sigmoid(logit) - 1`

不要再只用原始 `sign_acc` 判断成功，因为采样分布偏斜时，常量基线也能得到看似不错的准确率。

## 数据流

1. Stage1 dataset 读取价格窗口并构建中期大趋势标签。
2. 中性样本仍可保留 state/imitation 数据，但不贡献方向头 BCE loss。
3. actor backbone 输出特征，送入单 logit 方向头。
4. Stage1 使用固定验证集记录监督 loss 和分类指标。
5. Stage2 使用衰减后的辅助头权重，并在 detail episode JSON 中记录概率或方向分数，方便后续行为分析。

## 错误处理与保护

- 如果阈值导致有效趋势样本过少，日志必须输出支持度告警，保持训练可观测，不要静默学成常量基线。
- 如果某个 batch 没有有效方向标签，只跳过该 batch 的方向 loss，并报告 valid count 为 0。
- 如果 checkpoint 来自旧 `direction_value` 语义，切换到 `large_trend_binary` 时必须要求 `reset_return_prediction_head=true` 或启动 fresh session。
- 不要把旧方向头权重恢复到新的输出语义上。

## 测试计划

启动新的恒生科技 session 前至少覆盖：

- 大上涨、大下跌、中性样本的标签构造单元测试。
- `large_trend_binary` 头输出一个原始 logit，且不被 `tanh` 裁剪的单元测试。
- 含中性样本时 BCE/focal loss mask 行为测试。
- 指标测试：在偏斜标签上，多数类 baseline 和 balanced accuracy 必须能区分。
- 使用恒生科技数据做 stage1 batch 构造 smoke test，并确认正样本、负样本、中性样本支持度被输出。

## 验收标准

- 新恒生科技 fresh stage1 不再只报告连续回归式 `direction_mae/sign_acc/corr`。
- 验证指标包含类别支持度和多数类 baseline。
- 常量负预测器会被明确识别为 baseline 水平，而不是被误判为有效模型。
- UI 和 RL 行为解释仍然使用单个方向分数。
- 旧 checkpoint 不会在新 target 语义下被误恢复。

