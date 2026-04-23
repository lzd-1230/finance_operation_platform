# Requirements: RL Finance Trading System

**Defined:** 2026-04-23
**Core Value:** PPO 强化学习交易策略训练和回测完整运行，Web 界面展示过程和结果

## v1 Requirements

### Security (安全修复)

- [ ] **SEC-01**: 移除 git 追踪中的 API 密钥文件 (`backend/config/llm_profiles/`)，添加到 `.gitignore`
- [ ] **SEC-02**: 移除 git 追踪中的 `.env` 文件 (`backend/.env`)，添加到 `.gitignore`
- [ ] **SEC-03**: 所有 `torch.load()` 调用添加 `weights_only=True` 或使用安全反序列化
- [ ] **SEC-04**: IPC 模块的 `pickle.loads()` 替换为 JSON 反序列化

### Project Structure (项目结构)

- [ ] **STR-01**: 添加 `pyproject.toml`，配置为可安装包 (`pip install -e .`)
- [ ] **STR-02**: 移除所有 `sys.path.insert()` 路径 hack（30+ 文件）
- [ ] **STR-03**: 修复 `requirements.txt` 中的前导空格问题 (` akshare`)

### Code Quality (代码质量)

- [ ] **QUAL-01**: 提取共享状态管理模块，替代 5 个重复的 `db_state_manager.py`
- [ ] **QUAL-02**: 拆分 `backtest.py` 路由文件 (4489 行) 为子模块 (ppo/llm/session/results)
- [ ] **QUAL-03**: 拆分 `prompt_tuning.py` 路由文件 (1813 行) 为子模块
- [ ] **QUAL-04**: 替换 `print()` 为 `logging` 模块（至少覆盖核心训练和回测模块）
- [ ] **QUAL-05**: 修复裸 `except:` 子句，改为捕获具体异常

### iTransformer Integration (模型集成)

- [ ] **TRANS-01**: 将 `iTransformer/` 模块集成到骨干网络注册系统（`BaseBackbone`）
- [ ] **TRANS-02**: 在训练配置中支持选择 iTransformer 作为骨干网络
- [ ] **TRANS-03**: iTransformer 模型的保存和加载
- [ ] **TRANS-04**: 验证 iTransformer 输入输出张量维度正确性
- [ ] **TRANS-05**: 前端支持选择 iTransformer 模型进行训练和回测

### Visualization (可视化)

- [ ] **VIS-01**: 多模型对比面板（LSTM-ResNet vs iTransformer 回测结果对比）
- [ ] **VIS-02**: 回测结果中展示基准对比（买入持有策略）
- [ ] **VIS-03**: 补全前端缺失的页面和路由

## v2 Requirements

### Enhanced Visualization

- **EVS-01**: iTransformer 注意力热图可视化
- **EVS-02**: 技术指标叠加展示（MA/RSI/MACD）
- **EVS-03**: LLM 交易决策自然语言解释展示

### Code Quality (Deeper)

- **EQU-01**: 全局 singleton 改为 FastAPI 依赖注入
- **EQU-02**: 连接池统一管理
- **EQU-03**: 添加 API 集成测试

## Out of Scope

| Feature | Reason |
|---------|--------|
| 用户认证系统 | 毕业设计单用户，无需多用户 |
| 实盘交易 | 仅模拟回测 |
| 生产部署 | 本地开发环境足够 |
| 移动端适配 | Web 前端足够 |
| API 速率限制 | 单用户无需 |
| 高频交易支持 | 日线级别足够 |
| Celery/RQ 任务队列 | 子进程模型足够 |
| 数据库迁移工具 (Alembic) | MySQL 为可选 |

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
*Last updated: 2026-04-23 after initial definition*
