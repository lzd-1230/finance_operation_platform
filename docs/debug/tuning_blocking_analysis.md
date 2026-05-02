# LLM 自动调优启动后无响应与后端卡死根因分析

**分析日期**: 2026-02-13
**任务 ID**: phase1-002

## 问题描述

用户报告：启动 Prompt Tuning 后，前端长时间无反应，后端似乎卡住。

## 复现步骤

### 环境要求
1. 后端服务运行在 `http://localhost:8000`
2. 前端服务运行在 `http://localhost:5000`
3. 至少有一个有效的 LLM Profile 配置

### 复现方法

**方法 1: 通过 API 调用**
```bash
# 1. 检查事件循环状态（基准）
curl http://localhost:8000/api/tuning/diagnostics/event-loop-status

# 2. 启动调优会话
curl -X POST http://localhost:8000/api/tuning/start \
  -H "Content-Type: application/json" \
  -d '{
    "test_cases": [{
      "stock_code": "600019",
      "start_date": "2023-01-01",
      "end_date": "2023-06-30",
      "label": "测试用例"
    }],
    "backtest_profile_id": "your-profile-id",
    "judge_config": {"profile_id": "your-judge-profile-id"},
    "max_rounds": 1
  }'

# 3. 立即检查事件循环状态（验证非阻塞）
curl http://localhost:8000/api/tuning/diagnostics/event-loop-status

# 4. 检查会话状态
curl http://localhost:8000/api/tuning/sessions/{session_id}/status
```

**方法 2: 通过前端操作**
1. 打开 `http://localhost:5000/prompt-tuning`
2. 配置调优参数
3. 点击"开始调优"按钮
4. 观察前端是否收到进度更新

## 代码路径分析

### 1. 启动流程 (非阻塞)

```
POST /api/tuning/start
  └─> start_tuning() [async]
        ├─> session_mgr.has_running_session() [同步检查]
        ├─> _load_profile() [同步读取]
        ├─> TuningSession() [内存创建]
        ├─> await state_mgr.async_save_session() [异步写入，run_in_executor]
        ├─> session_mgr.set_session() [内存存储]
        └─> asyncio.create_task(_run_tuning_subprocess()) [创建后台任务]
              └─> 立即返回 {"status": "started", "session_id": "xxx"}
```

**结论**: 启动流程本身是非阻塞的，使用 `asyncio.create_task()` 在后台运行。

### 2. 子进程轮询流程

```
_run_tuning_subprocess() [async 后台任务]
  ├─> 准备配置文件 [run_in_executor]
  ├─> subprocess.Popen() [run_in_executor]
  └─> while True:
        ├─> await asyncio.sleep(1.0) [非阻塞]
        ├─> process.poll() [检查进程状态]
        ├─> read_json_with_retry() [run_in_executor]
        ├─> 更新内存会话状态
        └─> await session_mgr.broadcast() [WebSocket 广播]
```

**结论**: 轮询流程也使用 `run_in_executor` 包装文件 I/O，不会阻塞事件循环。

### 3. 子进程执行流程 (同步，隔离的)

```
tune_process.py [独立进程]
  └─> run_tuning()
        ├─> update_tuning_state() [同步文件写入]
        └─> for round in rounds:
              ├─> _run_backtests_sync()
              │     └─> for case in cases:
              │           ├─> update_tuning_state() [同步写入]
              │           └─> orchestrator._run_single_backtest()
              │                 └─> run_backtest_with_env()
              │                       └─> agent.select_action()
              │                             └─> client.stream_trading_action()
              │                                   └─> [同步 LLM API 调用，10-30秒]
              └─> judge_client.call_judge()
                    └─> [同步 LLM API 调用，5-15秒]
```

**结论**: 子进程完全同步执行，与主进程事件循环隔离。

## 根因定位

### 主要根因: 子进程内状态更新不及时

**位置**: `backend/tune_process.py:318-319`

```python
# 问题代码
session.progress_detail = f"第 {round_state.round_number + 1}/{max_rounds} 轮 - ..."
_update_progress(session, max_rounds, test_cases)
update_tuning_state(session_id, session)  # 在每个回测开始前写入

# 但问题在于：
backtest_result = orchestrator._run_single_backtest(tc, system_prompt)  # 这里会阻塞 10-30 秒
# 在此期间，没有任何状态更新！
```

**问题链**:
1. `_run_single_backtest()` 内部调用 LLM Agent
2. LLM Agent 每步调用 `stream_trading_action()` (10-30秒/步)
3. 一个回测可能包含 100+ 步
4. **整个回测期间（可能 30+ 分钟），子进程不写入任何状态更新**

### 次要因素: 前端感知延迟

1. 轮询间隔 1 秒
2. WebSocket 广播只在状态变化时触发
3. 如果状态文件无变化，前端看不到进度

## 诊断验证

### 事件循环非阻塞验证

```bash
# 启动调优后立即运行
curl http://localhost:8000/api/tuning/diagnostics/event-loop-status

# 预期结果:
# {
#   "responsive": true,
#   "loop_latency_ms": < 10,
#   "tuning_session_running": true,
#   "running_session_id": "xxx"
# }
```

如果 `responsive: true` 且 `loop_latency_ms < 100`，说明事件循环未被阻塞。

### 子进程健康检查

```bash
# 检查子进程状态
curl http://localhost:8000/api/tuning/sessions/{session_id}/status

# 预期结果:
# {
#   "session": {...},
#   "task_alive": true,
#   "last_heartbeat": 1707849600.123,
#   "is_zombie": false
# }
```

如果 `task_alive: true` 但 `last_heartbeat` 很久没更新，说明子进程在运行但状态未同步。

## 解决方案

### 短期修复 (已实现)

1. **诊断端点**: `/api/tuning/diagnostics/event-loop-status` 提供事件循环和任务健康信息
2. **会话状态端点增强**: `/api/tuning/sessions/{id}/status` 包含 `task_alive` 和 `last_heartbeat`

### 长期优化 (建议)

1. **子进程内增加心跳更新**: 在 LLM 调用间隙写入简化的心跳状态
2. **中间状态同步**: 每完成一个回测步骤就更新状态
3. **WebSocket 心跳**: 前端定期发送心跳以检测连接状态

## 结论

**问题不是后端"卡死"，而是"感知延迟"**：

1. 后端事件循环**没有阻塞** - 诊断端点快速响应
2. 子进程**正常运行** - 在独立进程中执行 LLM 调用
3. 问题是**状态同步不及时** - 子进程只在回测完成时才写入状态

**前端看到的"无响应"是因为**：
- 子进程在执行长时间的 LLM 调用
- 期间没有中间状态更新
- 轮询发现状态未变化，不触发 WebSocket 广播
