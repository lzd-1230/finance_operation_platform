# RL Finance Trading System (强化学习金融交易系统)

## What This Is

基于 PPO 算法的 A 股强化学习交易系统（毕业设计项目）。后端 FastAPI + PyTorch，前端 Vue 3 + ECharts，支持训练可视化（SSE 实时推送）、回测分析、数据管理（AKShare 数据源）、LLM 辅助交易决策。

项目已有较完整的后端框架（训练/回测/Prompt 调优/组合管理/验证五大模块）和前端界面，但存在大量技术债务和安全隐患需要清理，部分功能待完善。

## Core Value

PPO 强化学习交易策略的训练和回测能够完整运行，并通过 Web 界面直观展示训练过程和回测结果。

## Requirements

### Validated

<!-- 从代码库推断的已有能力 -->

- ✓ FastAPI REST API 后端（训练/回测/数据管理/模型管理等路由） — existing
- ✓ PPO 强化学习 Agent（Actor-Critic 网络、经验回放、K-epochs 更新） — existing
- ✓ A 股数据获取与预处理（AKShare 适配器、CSV 缓存、训练/测试集拆分） — existing
- ✓ 训练管理（子进程隔离、状态持久化、会话恢复） — existing
- ✓ 回测分析（资产曲线、K 线图、夏普比率、最大回撤等指标） — existing
- ✓ 实时训练监控（SSE 推送、IPC UDP 传输、EventBus） — existing
- ✓ Vue 3 前端面板（ECharts 可视化、Element Plus 组件库） — existing
- ✓ LSTM-ResNet 骨干网络（可插拔模型架构） — existing
- ✓ LLM 辅助交易决策（OpenAI 兼容 API、Prompt 构建） — existing
- ✓ Prompt Tuning 模块（LLM 提示词优化、Judge 评估） — existing
- ✓ 组合管理模块（多股票组合训练、PortfolioEnv） — existing
- ✓ MySQL 持久化支持（可选数据库后端） — existing

### Active

<!-- 当前需要完成/修复的功能 -->

- [ ] iTransformer 模型集成到训练和回测流程
- [ ] 修复 API 密钥泄露和 .env 安全问题
- [ ] 重构超大路由文件（backtest.py 4489 行等）
- [ ] 消除重复代码（5 个 db_state_manager.py 副本）
- [ ] 替换 print() 为结构化 logging
- [ ] torch.load 添加 weights_only=True 安全参数
- [ ] 修复 sys.path.insert 路径 hack（添加 pyproject.toml）
- [ ] 前端缺失页面/功能补全

### Out of Scope

<!-- 明确排除的范围 -->

- 用户认证系统 — 毕业设计单用户场景，无需多用户认证
- 生产部署运维 — 本地开发环境即可满足答辩需求
- 移动端适配 — Web 前端足够
- 实盘交易接口 — 仅模拟回测
- API 速率限制 — 单用户无需限流

## Context

### 技术栈
- **后端**: Python 3 + FastAPI + PyTorch + MySQL（可选）
- **前端**: Vue 3 + ECharts + Element Plus + Vite
- **ML**: PPO 算法 + LSTM-ResNet / iTransformer 骨干网络
- **数据**: AKShare（A 股数据）+ CSV 缓存
- **实时通信**: SSE + UDP IPC 子进程通信

### 项目状态
- 代码量：后端 30+ 目录，5 大业务模块（training/backtest/validation/portfolio/prompt_tuning）
- 路由层膨胀严重：backtest.py 4489 行、prompt_tuning.py 1813 行
- 5 个近乎相同的 db_state_manager.py 副本
- 30+ 文件使用 sys.path.insert 路径 hack
- 缺少 pyproject.toml，无正式包管理
- 安全问题：API 密钥硬编码、.env 已提交到 git、torch.load 不安全

### 毕业设计约束
- 需要完整可运行的演示系统
- 核心论文内容：PPO 强化学习在金融交易中的应用
- iTransformer 作为时间序列预测的创新点
- 答辩需要展示训练过程和回测结果的可视化

## Constraints

- **时间**: 毕业设计有截止日期，优先核心功能
- **技术栈**: 已锁定 FastAPI + PyTorch + Vue 3，不更换
- **单用户**: 无需认证、多租户等生产级特性
- **A股数据**: 仅支持 AKShare 数据源
- **GPU**: 训练需要 CUDA（自动检测），无 GPU 时使用 CPU

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| 子进程隔离训练/回测 | 长时间运行的 ML 任务不影响 API 服务器稳定性 | ✓ Good |
| SSE 替代 WebSocket | 简化前端对接，服务端推送足够 | ✓ Good |
| JSON 文件 + MySQL 双持久化 | 开发阶段用文件，生产可切数据库 | ✓ Good |
| 5 个模块各自独立 db_state_manager | 快速迭代各模块，但导致大量重复 | ⚠️ Revisit |
| print() 替代 logging | 开发初期快速调试，现已成为技术债务 | ⚠️ Revisit |
| iTransformer 作为独立子目录 | 独立开发和测试，但集成到主流程需额外工作 | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-04-23 after initialization*
