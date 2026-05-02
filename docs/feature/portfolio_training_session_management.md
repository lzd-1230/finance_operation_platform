# Portfolio 市场训练 - 会话管理功能文档

## 概述

本次完善了 Portfolio（组合交易）市场训练的会话管理功能，对标单股训练（Training）的完整功能链路，实现了从训练启动、实时监控、停止/恢复、历史查看到会话删除的全流程闭环。

## 功能清单

### 后端 API 端点

| 端点 | 方法 | 功能 | 状态 |
|------|------|------|------|
| `/api/portfolio/training/start` | POST | 启动 Portfolio 训练 | 已有 |
| `/api/portfolio/training/sessions` | GET | 列出所有训练会话 | 已有 |
| `/api/portfolio/training/{id}/status` | GET | 获取会话状态 | 已有 |
| `/api/portfolio/training/{id}/stop` | POST | 停止训练 | 已有 |
| `/api/portfolio/training/{id}/resume` | POST | 恢复已停止的训练 | 已有 |
| `/api/portfolio/ws/{id}` | WebSocket | 实时训练进度推送 | 已有 |
| `/api/portfolio/training/{id}/metrics` | GET | 获取训练指标历史 | **新增** |
| `/api/portfolio/training/{id}/detail` | GET | 获取会话完整详情 | **新增** |
| `/api/portfolio/training/{id}/episode/{num}` | GET | 获取单 Episode 详情 | **新增** |
| `DELETE /api/portfolio/training/{id}` | DELETE | 删除会话及所有关联文件 | **新增** |

### 新增 API 详细说明

#### GET /api/portfolio/training/{id}/metrics

获取训练指标历史数据，用于绘制奖励曲线图表。

**响应格式：**
```json
{
  "session_id": "portfolio_xxx",
  "metrics_count": 100,
  "metrics": [
    {"episode": 1, "reward": 0.1, "value": 101000, ...},
    ...
  ],
  "episode_history": [...],
  "episode_count": 100,
  "current_episode": 100,
  "total_episodes": 1000,
  "best_reward": 1.5,
  "curriculum_phase": "B",
  "portfolio_value": 120000.0,
  "portfolio_return": 0.2,
  "cash_ratio": 0.05
}
```

#### GET /api/portfolio/training/{id}/detail

获取会话完整状态文件内容（包含配置、指标、历史等所有数据）。

**响应：** 返回完整的状态 JSON 对象。

**错误码：**
- `404` - 会话不存在
- `503` - 状态文件正在写入中（建议客户端重试）

#### GET /api/portfolio/training/{id}/episode/{num}

获取单个 Episode 的详细轨迹数据。

**响应格式：**
```json
{
  "episode": 5,
  "states": [[...], ...],
  "actions": [[...], ...],
  "rewards": [0.1, 0.2, ...],
  "total_reward": 0.3
}
```

#### DELETE /api/portfolio/training/{id}

删除训练会话及所有关联文件：
- 状态文件 (`{id}.json`)
- 检查点文件 (`{id}_checkpoint.pth`)
- 最佳模型文件 (`{id}_best.pt`)
- 停止信号文件 (`{id}.stop`)
- 日志文件 (`logs/{id}.log`)
- Episode 详情目录 (`details/{id}/`)

同时清理内存中的 Manager 和 Gateway 注册。

**响应格式：**
```json
{
  "status": "deleted",
  "files": ["path/to/file1", "path/to/file2", ...]
}
```

### 前端功能

| 功能 | 说明 | 状态 |
|------|------|------|
| 训练配置面板 | 股票池管理、参数配置、预训练模型选择 | 已有 |
| 训练启动/停止 | 启动新训练、停止运行中的训练 | 已有 |
| WebSocket 实时进度 | 实时显示 Episode 进度、奖励、组合价值 | 已有 |
| 会话历史列表 | 显示所有历史会话，包含状态、时间、奖励 | **新增** |
| 会话切换查看 | 点击历史会话加载其详情和指标 | **新增** |
| 删除会话 | 删除历史会话（含二次确认） | **新增** |
| 恢复训练 | 从已停止的会话恢复训练 | **新增** |
| 训练指标图表 | ECharts 绘制奖励曲线 | **新增** |
| WebSocket 断线重连 | 断线自动重连机制 | **完善** |

### 算法（训练子进程）

| 功能 | 说明 | 状态 |
|------|------|------|
| 状态文件写入 | 完整字段：status, episode, metrics_history, config 等 | **完善** |
| metrics_history 记录 | 每 episode 追加训练指标到数组 | **完善** |
| Episode 详情保存 | 保存每个 episode 的轨迹数据到 details/ 目录 | **完善** |
| 异常处理 | 训练异常时正确写入 failed 状态和 error_message | **完善** |
| 恢复训练支持 | --resume 模式保留已有的 metrics_history | 已有 |

## 架构

### 数据流

```
[前端 Portfolio.vue]
    │
    ├── REST API ──────→ [FastAPI portfolio.py]
    │   ├── POST /training/start
    │   ├── GET /training/sessions
    │   ├── GET /training/{id}/status
    │   ├── GET /training/{id}/metrics    ← 新增
    │   ├── GET /training/{id}/detail     ← 新增
    │   ├── DELETE /training/{id}         ← 新增
    │   ├── POST /training/{id}/stop
    │   └── POST /training/{id}/resume
    │
    └── WebSocket ─────→ [PortfolioTrainingGateway]
                              │
                              ├── 文件监听 → portfolio_state/*.json
                              │
                              └── 广播进度 → 所有连接的 WebSocket 客户端

[PortfolioTrainingManager]
    │
    └── subprocess ────→ [portfolio_train_process.py]
                              │
                              ├── 写入状态文件 → portfolio_state/{id}.json
                              ├── 写入指标历史 → metrics_history[]
                              ├── 写入 Episode 详情 → portfolio_state/details/{id}/ep_{n}.json
                              └── 保存模型 → model/portfolio/
```

### 关键文件

| 文件 | 用途 |
|------|------|
| `backend/api/routes/portfolio.py` | Portfolio API 路由（含新增端点） |
| `backend/portfolio/trainer.py` | PortfolioTrainingManager（会话管理） |
| `backend/portfolio/gateway.py` | PortfolioTrainingGateway（WebSocket 网关） |
| `backend/portfolio/state_io.py` | 状态文件原子读写工具 |
| `backend/portfolio_train_process.py` | 训练子进程（独立进程，服务器重启不受影响） |
| `backend/portfolio/portfolio_state.py` | 多股票持仓状态管理 |
| `frontend/src/views/Portfolio.vue` | 前端组合交易页面 |

### 会话生命周期

```
创建 (PENDING)
   │
   ▼
启动 (RUNNING) ◄────── 恢复 (从 PAUSED/CANCELLED/FAILED)
   │
   ├── 正常完成 → COMPLETED
   ├── 用户停止 → CANCELLED
   └── 异常退出 → FAILED

任意终态 → 可删除 (DELETE)
```

## 测试覆盖

### 测试文件

| 测试文件 | 用例数 | 覆盖范围 |
|----------|--------|----------|
| `test_portfolio_api_full.py` | 27 | API 全部端点（含新增 metrics/detail/delete/episode） |
| `test_portfolio_session.py` | 19 | 会话管理器（创建/启动/停止/恢复/列表/恢复/进程管理） |
| `test_portfolio_gateway.py` | 24 | WebSocket 网关（注册/广播/文件监听/连接管理） |
| `test_portfolio_state_io.py` | 27 | 状态 IO（原子写入/重试读取/停止信号/并发安全） |
| **合计** | **97** | **100% 通过** |

### 运行测试

```bash
cd backend

# 运行全部 Portfolio 会话管理测试
pytest tests/portfolio/test_portfolio_api_full.py \
       tests/portfolio/test_portfolio_session.py \
       tests/portfolio/test_portfolio_gateway.py \
       tests/portfolio/test_portfolio_state_io.py -v

# 运行单个测试模块
pytest tests/portfolio/test_portfolio_api_full.py -v
```

### 测试分类明细

#### API 端点测试 (27 用例)
- 启动训练：成功/空股票池/环境验证失败/管理器失败
- 获取状态：成功/不存在
- 列出会话：有会话/空列表
- 停止训练：成功/不存在
- 恢复训练：成功/失败
- WebSocket：连接成功/无会话
- 获取指标：成功/不存在
- 获取详情：成功/不存在/写入中503
- Episode详情：成功/不存在
- 删除会话：成功/不存在/部分文件
- Gateway集成：启动watcher/停止同步状态
- 端到端生命周期：启动→监控→停止完整流程

#### 会话管理测试 (19 用例)
- 创建会话：基础创建/配置序列化
- 训练生命周期：启动子进程/重复启动/不存在会话/PID停止/恢复
- 状态查询：获取状态/不存在/列表
- 会话恢复：运行中会话/已完成会话/扫描孤立文件
- 进程管理：Windows进程检测/无效PID/终止已死进程
- 数据类：序列化/状态文件更新

#### Gateway 测试 (24 用例)
- 会话注册/注销/空配置
- WebSocket 添加/移除/多连接
- 进度广播/死连接清理/完成广播/自定义消息
- 文件监听启动/停止/扫描/变更检测
- 工具方法：获取会话/连接计数/活跃列表
- 会话状态更新/进度字典/完成字典
- 单例模式验证

#### 状态 IO 测试 (27 用例)
- 原子写入：基础/创建目录/覆盖/清理临时文件/Unicode/并发
- 重试读取：基础/不存在/无效JSON/重试逻辑/上下文日志
- 停止信号：创建/检测/清除/不存在清除/文件内容
- 状态存取：保存/加载/不存在/往返一致性
- 目录文件：创建目录/状态文件/停止信号文件
- 边界情况：并发读写/权限错误/空字典/大对象

## 使用指南

### 启动后端
```bash
cd backend
uvicorn api.main:app --reload --port 8000
```

### 启动前端
```bash
cd frontend
npm run dev
```

### 使用 Portfolio 训练
1. 打开浏览器访问 `http://localhost:5000`
2. 进入"组合交易 (Portfolio)"页面
3. 在"训练"选项卡中：
   - 从下拉列表选择股票添加到股票池
   - 配置训练参数（回合数、初始资金等）
   - 可选择预训练模型进行迁移学习
   - 点击"开始训练"
4. 训练过程中：
   - 实时查看 Episode 进度、奖励、组合价值
   - WebSocket 自动推送训练状态
   - 可随时点击"停止训练"
5. 训练完成后：
   - 在会话历史列表中查看所有训练记录
   - 点击某个会话查看详细指标和图表
   - 支持从已停止的会话恢复训练
   - 支持删除不需要的历史会话
