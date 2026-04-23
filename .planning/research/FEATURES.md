# Features Research — RL Finance Trading System

**Researched:** 2026-04-23

## Table Stakes (毕业答辩必备)

1. **PPO 训练流程** — 完整的训练、保存、加载、继续训练 ✓ existing
2. **回测引擎** — 在测试集上评估策略表现 ✓ existing
3. **标准指标** — Sharpe ratio, max drawdown, annualized return, win rate ✓ existing
4. **K 线图 + 买卖信号** — 交易动作可视化 ✓ existing
5. **资产曲线** — 净值变化展示 ✓ existing
6. **基准对比** — 与买入持有策略比较 (partially existing)
7. **技术指标展示** — MA/RSI/MACD 等 (partially existing)
8. **训练参数配置** — 学习率、网络结构等可调 ✓ existing
9. **实时训练监控** — 损失曲线、奖励曲线实时更新 ✓ existing
10. **数据管理** — 搜索/下载/拆分股票数据 ✓ existing
11. **模型管理** — 保存/加载/删除模型 ✓ existing
12. **iTransformer 集成** — 作为时间序列预测骨干网络 (in progress)

## Differentiators (创新亮点)

1. **iTransformer 预测模块** — 多变量时间序列预测，与 PPO 决策结合
2. **LLM 辅助交易** — 大模型分析市场情绪和交易决策 ✓ existing
3. **多模型对比** — LSTM-ResNet vs iTransformer vs LLM 性能对比
4. **注意力热图可视化** — iTransformer 的注意力权重展示
5. **自然语言交易解释** — LLM 生成交易决策的理由说明

## Anti-Features (明确不做)

1. **实盘交易接口** — 仅模拟回测，不接入券商
2. **高频交易** — 日线级别足够
3. **多资产组合优化** — 组合管理已有但非核心
4. **用户认证系统** — 单用户毕业设计
5. **移动端适配** — Web 即可
6. **生产级部署** — 本地运行
7. **量化回测框架对标** — 不对标 Zipline/VnPy 等专业框架
8. **实时行情** — 仅历史数据回测

## Feature Dependencies

```
iTransformer 集成 → 多模型对比 → 注意力热图
PPO 核心 → 回测引擎 → 标准指标 → 基准对比
数据管理 → PPO 训练 → 回测引擎
```

## MVP Layers (答辩优先级)

**Tier 1 — 最低可行答辩:** PPO 训练 + 回测 + 基本可视化 + 数据管理
**Tier 2 — 理想答辩:** + iTransformer + 多模型对比 + 安全修复 + 代码重构
**Tier 3 — 延伸目标:** + LLM 交易解释优化 + 注意力热图

---
*Features research: 2026-04-23*
