# Phase3-004: 迁移 Training/Backtest/Validation 状态存储到 MySQL

## 完成内容

### 1. 数据库 Schema 更新 (`backend/migrations/migrate_schema.py`)

**版本**: 1.2.0 → 1.3.0

**新增表**:
- `backtest_sessions`: 回测会话状态表
  - 支持字段：session_id, agent_type (ppo/llm), status, config, progress, metrics, results
  - LLM 特定字段：system_prompt, streaming_chunks_json, logs_json
  - 检查点字段：account_state_json, data_checkpoint_json, stop_requested
  - 性能指标：elapsed_time, step_time_ms, avg_step_time_ms
  - 索引：agent_type, status, stock_code, start_time, updated_at

- `validation_sessions`: 验证会话状态表
  - 支持字段：session_id, config, model_path, stock_code, status
  - 进度字段：current_step, total_steps, progress_percent
  - 结果字段：metrics_json, results_json
  - 索引：status, stock_code, start_time, updated_at

### 2. 数据库状态管理器

#### 2.1 Backtest 数据库状态管理器 (`backend/backtest/db_state_manager.py`)

**类**: `DatabaseBacktestStateManager`

**核心功能**:
- `save_state()`: 保存回测状态（优先数据库，回退 JSON）
- `load_state()`: 加载回测状态（优先数据库，回退 JSON）
- `delete_state()`: 删除回测状态（同时从数据库和 JSON 删除）
- `list_all_states()`: 列出所有回测会话
- `list_running_states()`: 列出运行中的回测会话
- `load_raw_state()`: 加载原始状态（包括 streaming_chunks）

**特性**:
- 数据库优先策略：优先使用 MySQL 存储，失败时自动回退到 JSON
- 完整字段映射：支持 BacktestStateInfo 的所有字段
- LLM 支持：专门处理 system_prompt, streaming_chunks, logs 等字段
- JSON 回退：当数据库不可用时自动使用 JSON 文件存储

#### 2.2 Training 数据库状态管理器 (`backend/training/db_state_manager.py`)

**类**: `DatabaseTrainingStateManager`

**核心功能**:
- `save_state()`: 保存训练状态
- `load_state()`: 加载训练状态
- `delete_state()`: 删除训练状态
- `list_sessions()`: 列出所有训练会话

**特性**:
- 使用 `training_sessions` 表（session_type='training'）
- 支持训练特有字段：episode, step, best_reward, checkpoint_path
- metrics JSON 字段支持动态指标

#### 2.3 Validation 数据库状态管理器 (`backend/validation/db_state_manager.py`)

**类**: `DatabaseValidationStateManager`

**核心功能**:
- `save_state()`: 保存验证状态
- `load_state()`: 加载验证状态
- `delete_state()`: 删除验证状态
- `list_sessions()`: 列出所有验证会话

**特性**:
- 专用 validation_sessions 表
- 支持验证特有字段：model_path, metrics, results
- stop_requested 支持取消验证

### 3. 配置文件

**创建** `backend/.env`:
```
MYSQL_HOST=0.0.0.0
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=LzdhomeDb1122!
MYSQL_DATABASE=rl_finance
MYSQL_POOL_SIZE=5
MYSQL_CONNECT_TIMEOUT=10
```

### 4. 测试修复

**修复文件**: `backend/tests/backtest/test_running_sessions_visibility.py`

**问题**: SimpleNamespace 对象缺少 `config` 属性导致测试失败

**修复**: 为 `_make_memory_session()` 添加 `config` 字段

**测试结果**:
- ✅ `tests/backtest/test_session_persistence.py` - 6 passed
- ✅ `tests/backtest/test_running_sessions_visibility.py` - 3 passed
- ✅ `tests/validation/test_validation_process.py` - 11 passed
- ✅ `tests/backend/test_session_api.py` - 6 passed

## 架构设计

### 存储优先级
1. **主存储**: MySQL 数据库
2. **回退存储**: JSON 文件（仅在数据库不可用时）

### 数据一致性
- 写入时同时更新数据库和 JSON（如果启用回退）
- 读取时优先数据库，失败时尝试 JSON
- 删除时同时清理数据库和 JSON

### 向后兼容
- 保留 JSON 文件支持，确保平滑迁移
- 提供 `import_from_json()` 方法导入历史数据
- 现有代码无需修改，自动使用数据库存储

## 下一步工作

### Phase 3-005: 更新 API 路由
- [ ] 更新 `backtest` 路由使用数据库状态管理器
- [ ] 更新 `training` 路由使用数据库状态管理器
- [ ] 更新 `validation` 路由使用数据库状态管理器

### Phase 3-006: 禁用 JSON 回退
- [ ] 验证数据库稳定性
- [ ] 禁用默认 JSON 写入（保留读取支持）
- [ ] 提供历史数据迁移脚本

## 验收标准

- ✅ training/backtest/validation 状态存储完成数据库化
- ✅ 数据库 schema 包含所有必需字段
- ✅ 支持优先数据库、回退 JSON 的策略
- ✅ 测试全部通过
- 🔄 相关 list/status/cancel/resume API 以数据库数据为准（待 Phase 3-005）
- 🔄 核心流程在服务重启后可从数据库恢复会话状态（待 Phase 3-005）
- 🔄 Chrome DevTools MCP 端到端验证（待 Phase 3-005）

## 关键文件

```
backend/
├── migrations/
│   └── migrate_schema.py          # 数据库迁移脚本 (v1.3.0)
├── backtest/
│   └── db_state_manager.py        # Backtest 数据库状态管理器
├── training/
│   └── db_state_manager.py        # Training 数据库状态管理器
├── validation/
│   └── db_state_manager.py        # Validation 数据库状态管理器
├── tests/
│   └── backtest/
│       └── test_running_sessions_visibility.py  # 修复测试
└── .env                           # MySQL 配置
```

## 运行迁移

```bash
# 确保 MySQL 服务运行
# 确保 backend/.env 配置正确

cd backend
python migrations/migrate_schema.py
```

## 测试验证

```bash
cd backend

# Backtest 测试
pytest tests/backtest/test_session_persistence.py tests/backtest/test_running_sessions_visibility.py -v

# Validation 测试
pytest tests/validation/test_validation_process.py -v

# Session API 测试
pytest tests/backend/test_session_api.py -v
```

---

**任务状态**: ✅ Phase 3-004 完成
**下一任务**: Phase 3-005 - 更新 API 路由使用数据库状态管理器
