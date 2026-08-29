# 单股 RL 训练语义指南

本文件只记录会影响后续实现判断的稳定经验，不记录单次巡检日志、训练状态或
临时调参过程。

## Stage 语义

- Stage 1：rule-based 长线拐点策略模仿 + 方向/事件头监督训练。
- Stage 2：PPO 强化学习，并保留辅助方向头监督与模仿锚点，避免策略完全漂离
  长线拐点交易风格。

## 方向头损失经验

近期方向头问题的关键诊断是：Stage 2 rollout 中三分类标签高度偏中性，
plain CE 和整体 accuracy 会掩盖上涨/下跌极端类 F1 接近 0 的问题；同时
`return_pred_raw_loss` 即使存在，乘以过小的辅助权重后会被 PPO 训练中的
value/policy 更新影响淹没，导致方向预测退化为单一类别或可视化失真。

当前实现原则：

- 三分类方向头不要默认使用无权重 plain CE；优先使用 focal loss + batch
  balanced class weights，必要时限制最大 class weight，避免中性样本主导。
- 普通 `event_triclass` / `threshold_triclass` 在 Stage 2 的
  `stage2_aux_update_mode=auto` 仍解析为 `frozen`：Stage 1 负责把事件头训好，
  Stage 2 默认只观测和记录方向头，避免在线 rollout 的高度不均衡小 batch 拉塌
  事件分类。
- `pivot_event_triclass` 的 `auto` 例外解析为 `online`，但默认保持
  `stage2_aux_backbone_grad=false` 与 `stage2_aux_max_policy_ratio` 限幅。原因是
  pivot 事件头的 Stage 1 监督状态分布和 Stage 2 PPO rollout 状态分布可能不一致；
  如果完全冻结，刚进入 Stage 2 后可能退化为全中性且没有恢复通道。该在线更新只应
  轻量校准方向头，不应反传扰动 actor backbone。
- 如需在 Stage 2 显式微调方向头，应设置 `stage2_aux_update_mode=online`，并保留
  `stage2_aux_backbone_grad=false` 与 `stage2_aux_max_policy_ratio` 限幅，使方向头
  辅助损失相对 PPO policy loss 保持小比例约束，避免把策略训练拉向单一类别。
- 判断方向头是否改善时，不只看 accuracy；必须同时看 up/down/neutral 分布、
  极端类 precision/recall/F1、预测分布是否塌缩，以及可视化是否与未来区间
  收益方向一致。
- 运行中的训练不会热加载 loss/config 改动；验证修复效果需要启动新的单股训练
  session，并对 Stage 1 ckpt 与 Stage 2 最近 episode 分别评估。

相关验证测试：

- `backend/tests/test_return_prediction.py` 覆盖 tri-class focal/balanced loss、
  配置默认值，以及 PPO 是否尊重三分类 loss 配置。
