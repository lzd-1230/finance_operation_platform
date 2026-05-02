# 长运行任务执行手册

本文档提供基于 AI Agent 的长运行任务执行完整指南，包括任务执行顺序、依赖关系、MySQL 配置、回滚策略与验收清单。

## 文档版本

- **版本**: 2.0
- **更新日期**: 2026-02-13
- **项目**: 强化学习金融系统三阶段稳定性与持久化改造

---

## 1. 项目概述

### 1.1 项目目标

本项目包含三个主要阶段的开发任务：

| 阶段 | 名称 | 目标 |
|------|------|------|
| Phase 1 | LLM调优稳定性修复 | 解决 Prompt Tuning 卡死问题，统一 LLM 为 Qwen3-Coder-Next |
| Phase 2 | Portfolio流程打通 | 实现 Portfolio 训练完整流程 (start/stop/resume/delete) |
| Phase 3 | 状态持久化迁移MySQL | 将本地 JSON 状态文件迁移至 MySQL 数据库 |

### 1.2 技术栈

- **后端**: FastAPI + Python 3.13
- **前端**: Vue 3 + Vite
- **数据库**: MySQL 8.0
- **AI Agent**: Claude Code + 长运行任务框架

---

## 2. 任务执行顺序与依赖关系

### 2.1 完整执行流程图

```
Phase 1: LLM调优稳定性修复 (10个任务)
    │
    ├── phase1-001: 前端 lint 脚本补齐 ✅
    ├── phase1-002: 复现定位卡死根因 ✅
    ├── phase1-003: 修复非阻塞执行 ✅
    ├── phase1-004: 修复 WebSocket 推送协议 ✅
    ├── phase1-005: 修复前端启动无反馈 ✅
    ├── phase1-005a: 修复 async_generator 迭代异常 ✅
    ├── phase1-006: 统一 LLM 为 Qwen3-Coder-Next ✅
    ├── phase1-007: 修复异步会话卡死与锁文件 ✅
    ├── phase1-008: 修复交互式回测取消功能 ✅
    ├── phase1-009: 紧急修复 422 与锁冲突 ✅
    └── phase1-010: 修复僵尸会话删除 ✅
            │
            ▼
Phase 2: Portfolio流程打通 (5个任务)
    │
    ├── phase2-001: 统一状态源与恢复逻辑 ✅
    ├── phase2-002: 打通训练控制流 ✅
    ├── phase2-003: 修复 WebSocket 推送 ✅
    ├── phase2-004: 前端会话管理 ✅
    └── phase2-005: 阶段回归验证 ✅
            │
            ▼
Phase 2.5: SSE统一实时流改造 (12个任务)
    │
    ├── sse-001: 建立统一事件总线基座 ✅
    ├── sse-002: 实现 SSE Endpoint ✅
    ├── sse-003: 实现 IPC 通道 ✅
    ├── sse-004: Training 模块 SSE 改造 ✅
    ├── sse-005: Backtest 模块 SSE 改造 ✅
    ├── sse-006: Validation 模块 SSE 改造 ✅
    ├── sse-007: PromptTuning 模块 SSE 改造 ✅
    ├── sse-008: Portfolio 模块 SSE 改造 ✅
    ├── sse-009: 前端 SSE 客户端实现 ✅
    ├── sse-010: 五大页面接入 SSE ✅
    ├── sse-011: 清理后端 WS 路由 ✅
    └── sse-012: SSE 全链路验收 ✅
            │
            ▼
Phase 3: 状态持久化迁移 (6个任务)
    │
    ├── phase3-001: 建立 MySQL 基础设施 ✅
    ├── phase3-002: 迁移 Prompt Tuning 到 MySQL ✅
    ├── phase3-003: 迁移 Portfolio 到 MySQL ✅
    ├── phase3-004: 迁移 Training/Backtest/Validation ✅
    ├── phase3-005: 清理本地写入并提供回退开关 ✅
    └── phase3-006: DB迁移回归与一致性验证 ✅
            │
            ▼
Docs: 文档交付 (1个任务)
    │
    └── docs-001: 更新运维文档与执行手册 🔄 (当前)
```

### 2.2 任务依赖矩阵

| 任务ID | 依赖项 | 被依赖项 |
|--------|--------|----------|
| phase1-002 | phase1-001 | phase1-003 |
| phase1-003 | phase1-002 | phase1-004 |
| phase1-004 | phase1-003 | phase1-005 |
| phase1-005 | phase1-004 | phase1-006 |
| phase1-006 | phase1-005 | phase1-007 |
| phase1-007 | phase1-006 | phase1-008 |
| phase1-008 | phase1-007 | phase1-009 |
| phase1-009 | phase1-008 | phase1-010 |
| phase1-010 | phase1-009 | phase2-001 |
| phase2-001 | phase1-010 | phase2-002 |
| phase2-002 | phase2-001 | phase2-003 |
| phase2-003 | phase2-002 | phase2-004 |
| phase2-004 | phase2-003 | phase2-005 |
| phase2-005 | phase2-004 | sse-001 |
| sse-001 | phase2-005 | sse-002 |
| sse-002 | sse-001 | sse-003 |
| sse-003 | sse-002 | sse-004, sse-005, sse-006, sse-007, sse-008 |
| sse-004 | sse-003 | sse-011 |
| sse-005 | sse-003 | sse-011 |
| sse-006 | sse-003 | sse-011 |
| sse-007 | sse-003 | sse-011 |
| sse-008 | sse-003 | sse-011 |
| sse-009 | sse-002 | sse-010 |
| sse-010 | sse-009, sse-011 | sse-012 |
| sse-011 | sse-010 | sse-012 |
| sse-012 | sse-011 | phase3-001 |
| phase3-001 | sse-012 | phase3-002 |
| phase3-002 | phase3-001 | phase3-003 |
| phase3-003 | phase3-002 | phase3-004 |
| phase3-004 | phase3-003 | phase3-005 |
| phase3-005 | phase3-004 | phase3-006 |
| phase3-006 | phase3-005 | docs-001 |

---

## 3. MySQL 配置参数

### 3.1 环境变量配置

在 `backend/.env` 文件中配置以下 MySQL 连接参数：

```bash
# ============================================
# MySQL 数据库连接配置
# ============================================

# MySQL 服务器地址
MYSQL_HOST=0.0.0.0

# MySQL 端口
MYSQL_PORT=3306

# MySQL 用户名
MYSQL_USER=root

# MySQL 密码
MYSQL_PASSWORD=pLzdhomeDb1122!

# 数据库名称
MYSQL_DATABASE=rl_finance

# ============================================
# 连接池配置（可选）
# ============================================

# 连接池大小
MYSQL_POOL_SIZE=5

# 连接超时（秒）
MYSQL_CONNECT_TIMEOUT=10

# ============================================
# 状态存储回退开关
# ============================================

# 启用 JSON 状态回退（MySQL 不可用时使用本地文件）
# true: 启用回退，false: 禁用回退，强制使用 MySQL
ENABLE_JSON_STATE_FALLBACK=true
```

### 3.2 MySQL 连接参数表

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| MYSQL_HOST | localhost | MySQL 服务器地址 |
| MYSQL_PORT | 3306 | MySQL 端口 |
| MYSQL_USER | root | MySQL 用户名 |
| MYSQL_PASSWORD | (空) | MySQL 密码 |
| MYSQL_DATABASE | rl_finance | 数据库名称 |
| MYSQL_POOL_SIZE | 5 | 连接池大小 |
| MYSQL_CONNECT_TIMEOUT | 10 | 连接超时（秒） |
| ENABLE_JSON_STATE_FALLBACK | true | JSON 状态回退开关 |

### 3.3 Qwen3-Coder-Next 配置

**配置文件位置**: `backend/config/llm_profiles/vllm-judge.json`

```json
{
  "id": "vllm-judge",
  "name": "vLLM Judge (Qwen-Coder-Next)",
  "description": "vLLM 本地部署的 Judge LLM，用于 Prompt Tuning 评分和优化建议",
  "api_base_url": "http://gpu-new.myslab.site:8000/v1",
  "model": "Qwen3-Coder-Next",
  "temperature": 0.2,
  "include_history_days": 30,
  "api_key": "Token-123!!",
  "max_tokens": 16384,
  "notes": "用于 Prompt Tuning 的 Judge LLM，需要高 token 输出以生成完整的优化 prompt"
}
```

---

## 4. 迁移脚本与回滚策略

### 4.1 数据库迁移脚本

#### 4.1.1 Schema 迁移

```bash
# 进入后端目录
cd backend

# 运行 Schema 迁移脚本
python migrations/migrate_schema.py
```

#### 4.1.2 状态数据迁移

```bash
# 预览迁移（不实际写入）
python scripts/migrate_state_to_db.py --module all --dry-run

# 执行迁移
python scripts/migrate_state_to_db.py --module all

# 迁移特定模块
python scripts/migrate_state_to_db.py --module prompt_tuning
python scripts/migrate_state_to_db.py --module portfolio
python scripts/migrate_state_to_db.py --module training
python scripts/migrate_state_to_db.py --module backtest
python scripts/migrate_state_to_db.py --module validation
```

### 4.2 回滚策略

#### 4.2.1 紧急回退到 JSON 文件

```bash
# 方式1: 环境变量
export ENABLE_JSON_STATE_FALLBACK=true

# 方式2: 命令行
ENABLE_JSON_STATE_FALLBACK=true uvicorn api.main:app --port 8000
```

#### 4.2.2 完全回滚到 JSON 存储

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

### 4.3 故障处理步骤

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| 数据库连接失败 | `Database not available` | 检查 MYSQL_* 环境变量，确认 MySQL 服务运行 |
| 迁移脚本报错 | `ImportError` | 确认 sys.path 包含项目根目录 |
| 数据不完整 | 迁移后会话缺失 | 使用 `--dry-run` 预览，手动导入特定会话 |
| 应用无法读取 | 看不到历史会话 | 检查 ENABLE_JSON_STATE_FALLBACK 设置 |

---

## 5. auto_dev_loop 执行命令

### 5.1 推荐执行命令

#### 5.1.1 完整阶段执行

```bash
# 执行 Phase 1 所有任务 (10个)
python scripts/auto_dev_loop.py --phase=phase1 --auto-complete

# 执行 Phase 2 所有任务 (5个)
python scripts/auto_dev_loop.py --phase=phase2 --auto-complete

# 执行 Phase 2.5 SSE 改造 (12个)
python scripts/auto_dev_loop.py --phase=sse --auto-complete

# 执行 Phase 3 所有任务 (6个)
python scripts/auto_dev_loop.py --phase=phase3 --auto-complete
```

#### 5.1.2 单任务执行

```bash
# 执行单个任务
python scripts/auto_dev_loop.py --task=phase1-001

# 指定会话数
python scripts/auto_dev_loop.py --task=phase1-001 --sessions=2
```

#### 5.1.3 循环模式执行

```bash
# 循环处理 3 个任务
python scripts/auto_dev_loop.py --loop --count=3

# 跳过初始化
python scripts/auto_dev_loop.py --loop --count=3 --skip-init
```

### 5.2 脚本参数说明

| 参数 | 简写 | 说明 | 示例 |
|------|------|------|------|
| --phase | -p | 指定执行阶段 | --phase=phase1 |
| --task | -t | 指定任务ID | --task=phase1-001 |
| --loop | -l | 循环模式 | --loop --count=3 |
| --count | -c | 循环次数 | --count=5 |
| --auto-complete | -a | 自动完成标记 | --auto-complete |
| --skip-init | -s | 跳过初始化 | --skip-init |

### 5.3 PowerShell 执行 (Windows)

```powershell
# 单任务执行
.\scripts\auto_dev_loop.ps1 -Task phase1-001

# 循环模式
.\scripts\auto_dev_loop.ps1 -Loop -Count 3

# 指定阶段
.\scripts\auto_dev_loop.ps1 -Phase phase1
```

### 5.4 Bash 执行 (Linux/macOS)

```bash
# 单任务执行
./scripts/auto_dev_loop.sh --task=phase1-001

# 循环模式
./scripts/auto_dev_loop.sh --loop --count=3

# 指定阶段
./scripts/auto_dev_loop.sh --phase=phase1
```

---

## 6. 验收清单

### 6.1 功能验收

#### Phase 1 验收项

- [ ] 前端 lint 脚本可执行 (`npm run lint`)
- [ ] LLM 调优启动不再卡死
- [ ] WebSocket/SSE 实时推送正常
- [ ] 前端启动后立即显示状态
- [ ] LLM 配置统一为 Qwen3-Coder-Next
- [ ] 回测取消功能正常
- [ ] 会话删除功能正常（含僵尸会话）

#### Phase 2 验收项

- [ ] Portfolio 训练可启动/停止/恢复/删除
- [ ] WebSocket/SSE 进度推送正常
- [ ] 前端会话管理完整

#### Phase 2.5 SSE 改造验收项

- [ ] 五大页面使用 SSE 实时流
- [ ] 旧 WebSocket 路由已清理
- [ ] 重连/续传功能正常

#### Phase 3 验收项

- [ ] MySQL 数据库连接正常
- [ ] Schema 迁移成功
- [ ] 状态数据迁移到 MySQL
- [ ] JSON 回退开关可用
- [ ] 迁移前后数据一致

### 6.2 测试验收

#### 后端测试

```bash
# 运行所有测试
cd backend && pytest tests/ -v

# 关键测试
cd backend && pytest tests/prompt_tuning/test_e2e.py -v
cd backend && pytest tests/portfolio/test_e2e.py -v
cd backend && pytest tests/test_state_consistency.py -v
```

#### 前端测试

```bash
# Lint 检查
cd frontend && npm run lint

# 构建验证
cd frontend && npm run build
```

#### Chrome DevTools MCP 端到端测试

- [ ] Training 页面加载正常
- [ ] Backtest 页面加载正常
- [ ] Validation 页面加载正常
- [ ] Portfolio 页面加载正常
- [ ] Prompt Tuning 页面加载正常
- [ ] 无控制台错误

---

## 7. 验证步骤

### 7.1 验证命令

```bash
# 1. 检查 feature 状态
python .claude/long-running/feature_manager.py status

# 2. 查看任务列表
python .claude/long-running/feature_manager.py list

# 3. 检查 MySQL 连接
mysql -uroot -h 0.0.0.0 -P3306 -pLzdhomeDb1122! -e "SELECT 1;"

# 4. 健康检查 API
curl http://localhost:8000/api/health/db
```

### 7.2 端到端验证流程

1. **启动后端服务**
   ```bash
   cd backend && uvicorn api.main:app --reload --port 8000
   ```

2. **启动前端服务**
   ```bash
   cd frontend && npm run dev
   ```

3. **使用 Chrome DevTools MCP 验证**
   - 导航到各页面
   - 检查控制台错误
   - 测试关键交互流程

---

## 8. 附录

### 8.1 相关文档

| 文档 | 路径 | 说明 |
|------|------|------|
| 特性列表 | `.claude/long-running/feature_list.json` | 所有任务定义 |
| 进度日志 | `.claude/long-running/progress.md` | 当前进度追踪 |
| 框架说明 | `.claude/long-running/README.md` | 长运行框架文档 |
| 循环模式指南 | `LOOP_MODE_GUIDE.md` | 循环执行说明 |
| MySQL 基础设施 | `backend/docs/MYSQL_INFRASTRUCTURE.md` | 数据库配置说明 |
| 状态迁移指南 | `docs/migration/STATE_MIGRATION.md` | 迁移执行说明 |

### 8.2 快速参考命令

```bash
# 环境初始化
bash .claude/long-running/init.sh

# 查看状态
python .claude/long-running/feature_manager.py status

# 启动循环
python scripts/auto_dev_loop.py --loop --count=3

# 后端测试
cd backend && pytest tests/ -v

# 前端检查
cd frontend && npm run lint
```

---

**文档维护**: 本文档随项目演进持续更新
**最后更新**: 2026-02-13
