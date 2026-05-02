# STATE.md — 项目当前开发状态

> 更新时间: 2026-05-01

## 已完成的核心模块

### 1. 数据管理 (`backend/data_sources/`, `backend/api/routes/data.py`)
- AKShare 数据源适配器，支持 A 股/ETF 数据下载、更新
- 数据预处理：技术指标添加（MACD, Bollinger, RSI-30, CCI-30, DX-30, SMA-30/60/120, KDJ, ATR）
- 训练/测试集分割（按比例切分）
- ETF NAV 回退数据检测与防护
- 价格偏移缓存（处理前复权负价格问题）
- **API 端点**: `/api/data/stocks/*`, `/api/data/files`, `/api/data/indicators`

### 2. RL 训练系统 (`backend/training/`, `backend/agents/`, `backend/models/`, `backend/envs/`)
- PPO 训练器，支持子进程模式（服务器重启后可恢复）
- 两种网络架构: LSTM-ResNet（默认）、iTransformer
- 连续动作空间 [-1, 1]，Actor-Critic 结构
- 多股训练：episode 级别股票轮换
- 高级特性: MHV 多头价值估计、Return Prediction 辅助任务、不确定性感知动作调整
- PPO-LBM 大缓冲区模式、GAE、PER 优先经验回放
- 双层奖励函数（Dual-Layer Reward）
- 两阶段训练（Stage1/Stage2）+ 验证指标
- 状态持久化: JSON 文件 + JSONL 指标 sidecar
- **API 端点**: `/api/training/start`, `/api/training/{id}/stop`, `/api/training/{id}/status`, `/api/training/stream/{id}` (SSE)

### 3. 回测系统 (`backend/backtest/`, `backend/api/routes/backtest.py`)
- PPO 模型回测 + LLM Agent 回测
- 日期范围回测（create_backtest_env）
- 回测指标: 总收益、年化收益、最大回撤、夏普比率、胜率、超额收益
- 子进程模式，服务器重启后自动恢复
- SSE 实时进度推送
- **API 端点**: `/api/backtest/start`, `/api/backtest/{id}/status`, `/api/backtest/stream/{id}` (SSE)

### 4. LLM Agent 系统 (`backend/agents/llm/`, `backend/agents/llm_agent.py`)
- OpenAI 兼容 API 客户端（流式输出 + 取消支持）
- 量化趋势狙击手角色 prompt，6 种市场状态定义
- Profile 系统: 多 LLM 配置管理（CRUD + 连接测试）
- 系统提示词管理
- Judge LLM 配置解析器（prompt tuning 使用）
- **API 端点**: `/api/llm/config`, `/api/llm/profiles`, `/api/llm/system-prompt`, `/api/llm/test`

### 5. Prompt Tuning 系统 (`backend/prompt_tuning/`)
- LLM prompt 迭代优化（多轮、多测试用例）
- Judge LLM 评估
- MCP 分析接口: case-metrics, underperform-steps, step-details, session-compare
- 子进程执行 + SSE 实时进度
- 僵尸会话检测与清理
- **API 端点**: `/api/tuning/start`, `/api/tuning/sessions`, `/api/tuning/stream/{id}` (SSE)

### 6. 组合交易系统 (`backend/portfolio/`)
- 多股组合训练（PortfolioEnv + PortfolioActorCritic）
- 课程学习（Curriculum Learning）
- 不确定性加权
- 股票评分与推荐
- 组合回测
- **API 端点**: `/api/portfolio/training/*`, `/api/portfolio/score`, `/api/portfolio/recommend`, `/api/portfolio/backtest/*`

### 7. 模型管理 (`backend/api/routes/models.py`)
- 模型文件列表、上传、删除、复制
- 训练 checkpoint 扫描
- **API 端点**: `/api/models/list`, `/api/models/upload`, `/api/models/{name}/copy`

### 8. 验证系统 (`backend/api/routes/validation.py`)
- 历史预测验证（方向准确率）
- 明日预测（支持实时 AKShare 数据）
- LLM Agent 验证回测（子进程）
- 不确定性估计 + 置信度报告
- **API 端点**: `/api/validation/predict-history`, `/api/validation/predict-next`, `/api/validation/start`

### 9. Benchmark 基准评测 (`backend/benchmark/`, `backend/api/routes/benchmark.py`)
- **已实现**: LLM 多场景批量回测 + 聚合统计
- 单例 BenchmarkManager，JSON 文件持久化
- 场景指标: 收益、风控、信号质量、LLM 专属指标
- **API 端点**: `/api/benchmark/run`, `/api/benchmark/runs`, `/api/benchmark/runs/{id}`

### 10. 实时通信 (`backend/streaming/`)
- EventBus（发布/订阅 + 环形缓冲区 + 事件重放）
- IPC: UDP loopback + 文件轮询回退
- SSE Endpoint: 心跳、Last-Event-ID 续传
- Session Registry + Aggregator

### 11. 前端 (`frontend/`)
- Vue 3 SPA + Element Plus + ECharts
- Dashboard / Training / Backtest / Validation / Portfolio / Tuning / Data Management 页面
- SSE 实时数据流客户端
- 响应缓存 + 请求去重

---

## 当前 Benchmark 模块的不足（Phase 1 需要解决的）

| 问题 | 现状 | Phase 1 目标 |
|------|------|-------------|
| 仅支持 LLM 回测 | BenchmarkManager 只调用 LLMAgent | 支持基准策略（买入持有、随机、均线等）|
| 无策略抽象层 | 策略逻辑硬编码在 manager 中 | 策略注册器 + 统一接口 |
| 不支持 PPO 模型评测 | 仅 LLM | 同时跑 PPO 和基准策略对比 |
| 无批量跨股票回测 | 场景需手动逐个配置 | 支持股票列表 + 时间段自动展开 |
| 聚合统计简单 | 只有平均/最大值 | 增加夏普比率、Sortino、对比排名表 |
| 无前端界面 | 仅 API | Phase 1 先专注后端，后续做前端 |

---

## 技术债务

1. **backtest.py 过大** (~1400 行): 路由 + 业务逻辑混合，需要拆分
2. **CORS 全开**: `allow_origins=["*"]`，单用户项目可接受，但需注意
3. **无 Python linter/formatter**: 无 black/ruff/flake8 配置
4. **全局 mutable 状态**: `_data_sources`, `_scorer_instances`, `_manager` 等单例
5. **错误处理不一致**: 部分路由有完善的 HTTPException，部分直接 500
6. **日志**: 大量 print() 而非 logging 模块
7. **测试覆盖**: 核心算法测试较全，API 路由层测试缺失
8. **sys.path.insert 散布**: 几乎每个路由文件都手动 insert path

---

## 路由注册汇总

| 前缀 | 模块 | 描述 |
|------|------|------|
| `/api/data` | `data.py` | 数据管理 |
| `/api/training` | `training.py` | RL 训练 |
| `/api/backtest` | `backtest.py` | 回测 |
| `/api/models` | `models.py` | 模型管理 |
| `/api/validation` | `validation.py` | 验证与预测 |
| `/api/llm` | `llm_config.py` | LLM 配置 |
| `/api/portfolio` | `portfolio.py` | 组合交易 |
| `/api/tuning` | `prompt_tuning.py` | Prompt 调优 |
| `/api/benchmark` | `benchmark.py` | 基准评测 |
| `/api/sse` | `sse_test.py` | SSE 测试 |
| `/api/health` | `health.py` | 健康检查 |
