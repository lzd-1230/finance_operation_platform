# Roadmap: RL Finance Trading System (强化学习金融交易系统)

## Overview

将现有代码库从「可运行但积累大量债务」的状态，改造为「安全、结构清晰、核心创新点完整」的毕业设计系统。从安全修复和结构规范化开始，经过代码质量提升，完成 iTransformer 模型集成这一核心创新点，最后完善前端可视化展示。

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3, 4): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

- [ ] **Phase 1: Security & Structure** — 消除安全隐患，规范化项目打包
- [ ] **Phase 2: Code Quality** — 去重、拆分、结构化日志
- [ ] **Phase 3: iTransformer Integration** — 核心创新点：集成 iTransformer 骨干网络
- [ ] **Phase 4: Visualization** — 多模型对比、基准线、前端补全

## Phase Details

### Phase 1: Security & Structure
**Goal**: 代码库可以安全分享（无密钥泄露），项目可通过 `pip install -e .` 正常安装，所有导入无需 `sys.path.insert`。
**Depends on**: Nothing (first phase)
**Requirements**: SEC-01, SEC-02, SEC-03, SEC-04, STR-01, STR-02, STR-03
**Success Criteria**:
  1. `git log` 中不再包含 API 密钥和 .env 文件（`git rm --cached` 后提交）
  2. `pip install -e .` 成功，所有 Python 导入在无 `sys.path.insert` 的情况下正常解析
  3. `grep -r "torch.load(" backend/` 所有结果均包含 `weights_only=True`
  4. `grep -r "pickle.loads" backend/streaming/` 无结果（IPC 已改用 JSON）
  5. `pip install -r backend/requirements.txt` 无前导空格解析错误
**Plans**: TBD

### Phase 2: Code Quality
**Goal**: 代码可维护——共享状态逻辑集中管理，路由文件可导航，核心模块使用结构化日志，异常被正确捕获。
**Depends on**: Phase 1（需要 pyproject.toml 先就位）
**Requirements**: QUAL-01, QUAL-02, QUAL-03, QUAL-04, QUAL-05
**Success Criteria**:
  1. `backend/core/state_management/` 存在且被所有 5 个业务模块引用（不再有各自的 `db_state_manager.py`）
  2. `backtest.py` 路由拆为子包，单文件不超过 600 行
  3. `prompt_tuning.py` 路由拆为子包，单文件不超过 600 行
  4. `grep -r "print(" backend/training/ backend/backtest/ backend/agents/` 无结果（核心模块使用 logging）
  5. `grep -rn "except:" backend/ --include="*.py"` 无裸 except 子句
**Plans**: TBD

### Phase 3: iTransformer Integration
**Goal**: 用户可在前端选择 iTransformer 作为骨干网络，完成端到端的训练和回测，与 LSTM-ResNet 形成对比。
**Depends on**: Phase 2（需要干净的结构来集成）
**Requirements**: TRANS-01, TRANS-02, TRANS-03, TRANS-04, TRANS-05
**Success Criteria**:
  1. `backend/models/model_registry.py` 包含 `"itransformer"` 注册项，可通过 `BaseBackbone.from_config()` 实例化
  2. 传入 `ModelConfig(architecture="itransformer")` 后 PPO 训练可端到端完成（不报错）
  3. 训练产出的 iTransformer 模型 `.pt` 文件可正确加载，权重维度匹配
  4. iTransformer 的 `(batch, n_vars, seq_len)` 输入维度与 `SingleStockDayEnv` 状态空间对齐，无 shape 报错
  5. 前端训练和回测页面的骨干网络下拉框包含 "iTransformer" 选项
**Plans**: TBD
**UI hint**: yes

### Phase 4: Visualization
**Goal**: 答辩展示效果完整——多模型对比面板、买入持有基准、所有前端页面可用。
**Depends on**: Phase 3（需要 iTransformer 回测结果来对比）
**Requirements**: VIS-01, VIS-02, VIS-03
**Success Criteria**:
  1. 存在对比面板页面，同时展示 LSTM-ResNet 和 iTransformer 回测的资产曲线和关键指标
  2. 回测结果资产曲线图中包含买入持有策略的虚线基准线
  3. 访问前端所有路由（/training、/backtest、/models、/data、/portfolio、/validation、/tuning）均无 404
**Plans**: TBD
**UI hint**: yes

## Progress

**Execution Order:**
Phases execute in numeric order: 1 -> 2 -> 3 -> 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Security & Structure | 0/? | Not started | - |
| 2. Code Quality | 0/? | Not started | - |
| 3. iTransformer Integration | 0/? | Not started | - |
| 4. Visualization | 0/? | Not started | - |
