# Research Summary — RL Finance Trading System

**Synthesized:** 2026-04-23

## Key Findings

### Stack
- Upgrade PyTorch >= 2.6 for `weights_only=True` safety
- Add `pyproject.toml` to eliminate `sys.path.insert` hacks
- Use `structlog` for incremental logging migration
- Remove unused `stable-baselines3` dependency
- iTransformer (ICLR 2024) integration is the main innovation point

### Table Stakes (答辩必备)
- PPO 训练/回测/可视化 — 大部分已完成 ✓
- iTransformer 集成 — 待完成
- 标准回测指标 — 已有 ✓
- 多模型对比展示 — 待完成

### Watch Out For
- **torch.load 安全漏洞** — 必须优先修复
- **数据泄漏** — iTransformer 集成时需验证时间序列分割
- **iTransformer 张量维度** — variate-as-token 与 time-step-as-token 差异
- **重构导入循环** — 路由文件拆分时注意
- **范围蔓延** — 聚焦 Tier 1 + Tier 2 功能

### Recommended Build Order
1. 安全修复 + 项目结构规范化
2. 共享状态管理去重
3. 路由文件拆分
4. iTransformer 集成
5. 结构化日志替换

---
*Research summary: 2026-04-23*
