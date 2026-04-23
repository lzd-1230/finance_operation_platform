# Requirements: RL Finance Trading System (强化学习金融交易系统)

**Defined:** 2026-04-23
**Core Value:** PPO 强化学习交易策略训练和回测完整运行，Web 界面直观展示训练过程和回测结果

## v1 Requirements

### Security (安全修复 — Phase 1)

- [ ] **SEC-01**: `backend/config/llm_profiles/` 目录从 git 追踪中移除，添加到 `.gitignore`
- [ ] **SEC-02**: `backend/.env` 从 git 追踪中移除，添加到 `.gitignore`，轮换已泄露密码
- [ ] **SEC-03**: 所有 `torch.load()` 调用添加 `weights_only=True`（涉及 `backend/agents/ppo.py:1467,1480` 及测试文件）
- [ ] **SEC-04**: `backend/streaming/ipc.py:62` 的 `pickle.loads()` 替换为 JSON 反序列化（`IPCMessage.to_json()` 已存在）

### Project Structure (项目结构 — Phase 1)

- [ ] **STR-01**: 创建 `pyproject.toml`，配置 `[project]` 和 `[tool.pytest.ini_options]`，支持 `pip install -e .`
- [ ] **STR-02**: 移除全部 `sys.path.insert()` 调用（30+ 文件），改用包内相对导入
- [ ] **STR-03**: 修复 `backend/requirements.txt` 第 27 行 ` akshare` 前导空格；移除未使用的 `stable-baselines3` 依赖

### Code Quality — Dedup (代码去重 — Phase 2)

- [ ] **QUAL-01**: 提取 `backend/core/state_management/` 共享模块，统一替代 5 个重复的 `db_state_manager.py`（training/backtest/portfolio/validation/prompt_tuning 各一份）
- [ ] **QUAL-02**: 拆分 `backend/api/routes/backtest.py`（4489 行）为 `routes/backtest/` 子包：`ppo.py`、`llm.py`、`session.py`、`results.py`
- [ ] **QUAL-03**: 拆分 `backend/api/routes/prompt_tuning.py`（1813 行）为 `routes/tuning/` 子包：`session.py`、`judge.py`、`prompts.py`

### Code Quality — Cleanup (代码清理 — Phase 2)

- [ ] **QUAL-04**: 核心模块（training/、backtest/、agents/）的 `print()` 替换为 `logging`，保留子进程 stdout 输出兼容
- [ ] **QUAL-05**: 修复裸 `except:` / `except Exception:` 子句（`backend/training/trainer.py:203,208`、`gateway.py:119`、`db_state_manager.py:333` 等），改为捕获具体异常类型

### iTransformer Integration (模型集成 — Phase 3)

- [ ] **TRANS-01**: 确认 `backend/models/itransformer.py` 已正确继承 `BaseBackbone`，在 `model_registry.py` 中注册
- [ ] **TRANS-02**: `backend/core/config.py` 的 `ModelConfig.architecture` 支持 `"itransformer"` 值，训练流程端到端可用
- [ ] **TRANS-03**: iTransformer 模型可正确保存（`torch.save`）和加载（`torch.load` + `weights_only`），维度匹配
- [ ] **TRANS-04**: 验证 iTransformer 的 variate-as-token 张量维度与 `stock_day_env.py` 状态空间对齐
- [ ] **TRANS-05**: 前端训练/回测表单增加 iTransformer 骨干网络选项（`frontend/src/views/Training.vue`、`Backtest.vue`）

### Visualization (可视化 — Phase 4)

- [ ] **VIS-01**: 新增多模型对比面板，支持 LSTM-ResNet vs iTransformer 回测结果并排展示
- [ ] **VIS-02**: 回测资产曲线图添加买入持有基准线（利用已有 `backend/core/benchmark.py`）
- [ ] **VIS-03**: 检查并修复前端所有路由对应页面（确保无 404 或空白页）

## v2 Requirements

### Enhanced Visualization

- **EVS-01**: iTransformer 注意力权重热图可视化
- **EVS-02**: 技术指标叠加（MA/RSI/MACD）在 K 线图上
- **EVS-03**: LLM 交易决策自然语言解释面板

### Deeper Code Quality

- **EQU-01**: 全局 singleton（`_training_manager`、`_gateway`、`_global_aggregator` 等）改为 FastAPI 依赖注入
- **EQU-02**: 统一 MySQL 连接池管理，所有模块走 `backend/core/db_pool.py`
- **EQU-03**: API 路由集成测试（FastAPI TestClient）

## Out of Scope

| Feature | Reason |
|---------|--------|
| 用户认证/授权 | 毕业设计单用户场景 |
| 实盘交易接口 | 仅模拟回测 |
| 生产部署/CI/CD | 本地开发足够 |
| 移动端适配 | Web 前端足够 |
| API 速率限制 | 单用户无需 |
| 高频交易支持 | 日线级别满足需求 |
| 任务队列（Celery/RQ） | 子进程模型足够 |
| 数据库迁移工具（Alembic） | MySQL 为可选后端 |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| SEC-01 | Phase 1 | Pending |
| SEC-02 | Phase 1 | Pending |
| SEC-03 | Phase 1 | Pending |
| SEC-04 | Phase 1 | Pending |
| STR-01 | Phase 1 | Pending |
| STR-02 | Phase 1 | Pending |
| STR-03 | Phase 1 | Pending |
| QUAL-01 | Phase 2 | Pending |
| QUAL-02 | Phase 2 | Pending |
| QUAL-03 | Phase 2 | Pending |
| QUAL-04 | Phase 2 | Pending |
| QUAL-05 | Phase 2 | Pending |
| TRANS-01 | Phase 3 | Pending |
| TRANS-02 | Phase 3 | Pending |
| TRANS-03 | Phase 3 | Pending |
| TRANS-04 | Phase 3 | Pending |
| TRANS-05 | Phase 3 | Pending |
| VIS-01 | Phase 4 | Pending |
| VIS-02 | Phase 4 | Pending |
| VIS-03 | Phase 4 | Pending |

**Coverage:**
- v1 requirements: 20 total
- Mapped to phases: 20
- Unmapped: 0 ✓

---
*Requirements defined: 2026-04-23*
*Last updated: 2026-04-23 after codebase map analysis*
