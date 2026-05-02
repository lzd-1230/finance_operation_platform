# 状态存储迁移指南

本文档说明如何将本地 JSON 状态文件迁移到 MySQL 数据库。

## 背景

从 Phase 3 开始，项目已将状态存储从本地 JSON 文件迁移到 MySQL 数据库。迁移带来以下好处：

- **数据持久性**: 数据库提供更可靠的数据持久化
- **查询能力**: 支持复杂查询和数据分析
- **并发控制**: 数据库级别的锁和事务支持
- **可扩展性**: 更容易支持分布式部署

## 迁移前准备

### 1. 确认数据库配置

确保数据库连接配置正确（环境变量或配置文件）：

```bash
export DB_HOST=localhost
export DB_PORT=3306
export DB_USER=your_username
export DB_PASSWORD=your_password
export DB_NAME=rl_finance
```

### 2. 运行数据库迁移

确保数据库表结构已创建：

```bash
cd backend
python migrations/migrate_schema.py
```

### 3. 备份现有数据

**强烈建议**在迁移前备份现有 JSON 文件：

```bash
# 备份所有状态目录
cp -r backend/tuning_state backend/tuning_state.backup
cp -r backend/portfolio_state backend/portfolio_state.backup
cp -r backend/training_state backend/training_state.backup
cp -r backend/backtest_state backend/backtest_state.backup
cp -r backend/validation_state backend/validation_state.backup
```

## 执行迁移

### 方式 1: 使用迁移脚本（推荐）

项目提供了自动化迁移脚本 `scripts/migrate_state_to_db.py`。

#### 预览模式（推荐先执行）

预览将导入的数据，不实际写入：

```bash
python scripts/migrate_state_to_db.py --module all --dry-run
```

#### 迁移所有模块

```bash
python scripts/migrate_state_to_db.py --module all
```

#### 迁移特定模块

```bash
# 仅迁移 Prompt Tuning
python scripts/migrate_state_to_db.py --module prompt_tuning

# 仅迁移 Portfolio
python scripts/migrate_state_to_db.py --module portfolio

# 仅迁移 Training
python scripts/migrate_state_to_db.py --module training

# 仅迁移 Backtest
python scripts/migrate_state_to_db.py --module backtest

# 仅迁移 Validation
python scripts/migrate_state_to_db.py --module validation
```

### 方式 2: 手动迁移（高级用户）

如果需要更精细的控制，可以手动调用各模块的 `import_from_json()` 方法：

```python
# 示例：手动迁移 Prompt Tuning
from backend.prompt_tuning.db_state_manager import get_db_tuning_state_manager

state_mgr = get_db_tuning_state_manager()
state_mgr.fallback_to_json = True
imported_count = state_mgr.import_from_json()
print(f"导入 {imported_count} 个会话")
```

## 迁移后验证

### 1. 检查数据完整性

验证数据库中的数据是否与原 JSON 文件一致：

```bash
# 查询数据库记录数
mysql -u your_user -p -e "SELECT COUNT(*) FROM prompt_tuning_sessions;" rl_finance
mysql -u your_user -p -e "SELECT COUNT(*) FROM portfolio_sessions;" rl_finance
mysql -u your_user -p -e "SELECT COUNT(*) FROM training_sessions;" rl_finance
mysql -u your_user -p -e "SELECT COUNT(*) FROM backtest_sessions;" rl_finance
mysql -u your_user -p -e "SELECT COUNT(*) FROM validation_sessions;" rl_finance

# 对比 JSON 文件数量
ls -1 backend/tuning_state/*.json | wc -l
ls -1 backend/portfolio_state/*.json | wc -l
ls -1 backend/training_state/*.json | wc -l
ls -1 backend/backtest_state/*.json | wc -l
ls -1 backend/validation_state/*.json | wc -l
```

### 2. 测试应用功能

启动应用并测试关键功能：

```bash
# 启动后端
cd backend && uvicorn api.main:app --reload --port 8000

# 启动前端
cd frontend && npm run dev
```

测试以下功能：
- [ ] Prompt Tuning: 创建、列表、详情、取消
- [ ] Portfolio: 训练、列表、详情
- [ ] Training: 启动、监控、恢复
- [ ] Backtest: LLM 回测、PPO 回测
- [ ] Validation: 预测、结果查看

### 3. 运行测试套件

运行相关测试确保功能正常：

```bash
cd backend

# Prompt Tuning 测试
pytest tests/prompt_tuning/ -v

# Portfolio 测试
pytest tests/portfolio/ -v

# Training 测试
pytest tests/training/ -v

# Backtest 测试
pytest tests/backtest/ -v

# 状态一致性测试
pytest tests/test_state_consistency.py -v
```

## 禁用 JSON 回退

迁移完成并验证后，应禁用 JSON 回退以确保应用完全使用数据库：

### 方式 1: 环境变量（推荐）

```bash
# 禁用 JSON 回退（默认行为）
export ENABLE_JSON_STATE_FALLBACK=false

# 或者在启动命令中设置
ENABLE_JSON_STATE_FALLBACK=false uvicorn api.main:app --port 8000
```

### 方式 2: 代码配置

```python
# 在初始化时显式禁用回退
from backend.prompt_tuning.db_state_manager import DatabaseTuningStateManager

state_mgr = DatabaseTuningStateManager(fallback_to_json=False)
```

### 紧急回退

如果遇到数据库问题，可以临时启用 JSON 回退：

```bash
export ENABLE_JSON_STATE_FALLBACK=true
```

## 清理旧文件

确认迁移成功且应用稳定运行一段时间后，可以清理旧的 JSON 文件：

```bash
# 删除备份（谨慎操作！）
rm -rf backend/tuning_state.backup
rm -rf backend/portfolio_state.backup
rm -rf backend/training_state.backup
rm -rf backend/backtest_state.backup
rm -rf backend/validation_state.backup

# 可选：保留目录但清空文件
# rm -f backend/tuning_state/*.json
# rm -f backend/portfolio_state/*.json
# rm -f backend/training_state/*.json
# rm -f backend/backtest_state/*.json
# rm -f backend/validation_state/*.json
```

**注意**: 子进程（train_process.py, portfolio_train_process.py 等）可能仍需要写入 JSON 文件进行进程间通信。请仅在确认不影响运行的情况下清理。

## 故障排除

### 问题 1: 数据库连接失败

**症状**: `Database not available and JSON fallback disabled`

**解决**:
1. 检查数据库服务是否运行: `systemctl status mysql`
2. 检查连接配置: 环境变量或 `backend/core/db_config.py`
3. 测试连接: `python -c "from backend.core.db_pool import get_db_pool; print(get_db_pool().health_check())"`

### 问题 2: 迁移脚本报错

**症状**: `ImportError: cannot import name 'get_db_xxx_state_manager'`

**解决**:
1. 确保 `sys.path` 包含项目根目录
2. 检查 `backend/xxx/db_state_manager.py` 是否存在
3. 运行 `python -m backend.migrations.migrate_schema` 确保表结构已创建

### 问题 3: 数据不完整

**症状**: 迁移后某些会话缺失

**解决**:
1. 检查 JSON 文件格式是否正确
2. 查看迁移脚本日志中的警告信息
3. 手动导入特定会话: `state_mgr.import_from_json(session_id="xxx")`

### 问题 4: 应用无法读取数据

**症状**: 启动后看不到历史会话

**解决**:
1. 检查 `ENABLE_JSON_STATE_FALLBACK` 环境变量
2. 验证数据库查询: `SELECT * FROM prompt_tuning_sessions LIMIT 10;`
3. 查看应用日志: `grep -i "DatabaseTuningStateManager" logs/app.log`

## 回滚计划

如果迁移后出现严重问题，可以回滚到 JSON 存储：

```bash
# 1. 恢复备份文件
cp -r backend/tuning_state.backup/* backend/tuning_state/
cp -r backend/portfolio_state.backup/* backend/portfolio_state/
cp -r backend/training_state.backup/* backend/training_state/
cp -r backend/backtest_state.backup/* backend/backtest_state/
cp -r backend/validation_state.backup/* backend/validation_state/

# 2. 启用 JSON 回退
export ENABLE_JSON_STATE_FALLBACK=true

# 3. 重启应用
cd backend && uvicorn api.main:app --reload --port 8000
```

## 参考资料

- [Phase 3 迁移计划](../.claude/long-running/feature_list.json)
- [数据库表结构](../backend/migrations/migrate_schema.py)
- [状态管理器 API](../backend/core/db_pool.py)

## 联系支持

如有问题，请：
1. 查看应用日志: `backend/logs/`
2. 提交 Issue: 项目 GitHub 仓库
3. 参考测试用例: `backend/tests/test_state_consistency.py`
