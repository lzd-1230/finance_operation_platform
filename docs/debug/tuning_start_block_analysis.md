# LLM 自动调优启动后无响应与后端卡死问题分析

## 问题描述

用户报告 `/api/tuning/start` 端点在启动 LLM 自动调优后，前端无反应且后端卡住。

## 代码架构分析

### 数据流

```
[前端 POST /api/tuning/start]
    ↓
[prompt_tuning.py: start_tuning()]  ← FastAPI 端点
    ↓
[asyncio.create_task(_run_tuning_subprocess())]  ← 后台任务
    ↓
[subprocess.Popen(tune_process.py)]  ← 独立子进程
    ↓
[tune_process.py: run_tuning()]  ← 同步执行
    ↓
[状态写入: tuning_state/{session_id}.json]
    ↓
[轮询循环读取状态文件]  ← 父进程
    ↓
[WebSocket 广播进度]
```

### 关键文件

| 文件 | 作用 |
|------|------|
| `backend/api/routes/prompt_tuning.py` | API 端点，启动子进程，轮询状态 |
| `backend/tune_process.py` | 独立子进程，执行调优逻辑 |
| `backend/prompt_tuning/orchestrator.py` | 调优编排器 |
| `backend/prompt_tuning/session_manager.py` | 会话管理，WebSocket 广播 |
| `backend/prompt_tuning/state_manager.py` | 状态持久化 |
| `backend/training/state_io.py` | 原子 JSON 写入 |

## 潜在阻塞点分析

### 1. `/api/tuning/start` 端点 (prompt_tuning.py:385-457)

**分析**: 端点使用 `asyncio.create_task()` 启动后台任务，正常情况下应该立即返回。

**潜在问题**:
- 行 407: `_load_profile()` - 同步文件读取，但应该很快
- 行 444: `state_mgr.save_session()` - 同步 JSON 写入，可能阻塞

**阻塞风险**: 低
- `atomic_write_json` 使用原子写入，但包含 `os.fsync()`
- 如果磁盘 I/O 缓慢，可能造成短暂延迟

### 2. 子进程轮询循环 (_run_tuning_subprocess, 行 172-380)

**分析**: 这是后台任务，不会阻塞主事件循环。

**潜在问题**:
- 行 200: `atomic_write_json(config_path, launch_config)` - 同步写入
- 行 267-269: `read_json_with_retry()` - 同步读取，带重试
- 行 290-294: `await session_mgr.broadcast()` - 异步广播

**阻塞风险**: 中
- 轮询循环中的文件 I/O 使用同步方法
- 如果文件锁定或 I/O 缓慢，可能影响广播时机

### 3. 状态文件写入 (state_io.py: atomic_write_json)

**分析**:
```python
def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    # 行 29: json.dump() - CPU 密集
    # 行 30: f.flush()
    # 行 31: os.fsync(f.fileno())  ← 阻塞点！
    # 行 38: os.replace(tmp_path, path) - 可能重试 8 次
```

**阻塞风险**: 高
- `os.fsync()` 强制刷新到磁盘，可能阻塞数十毫秒到数百毫秒
- Windows 上的 `os.replace()` 可能因文件锁定而重试

### 4. 子进程中的同步操作 (tune_process.py)

**分析**: 子进程是同步执行的，与 FastAPI 事件循环隔离。

**潜在问题**:
- 行 52-55: `update_tuning_state()` - 每轮调用多次
- LLM API 调用 - 网络延迟
- 回测执行 - CPU 密集

**阻塞风险**: 无 (子进程隔离)
- 子进程完全独立，不会阻塞主事件循环

### 5. WebSocket 广播 (session_manager.py:277-323)

**分析**:
```python
async def broadcast(self, session_id: str, message: dict):
    # 行 305: await asyncio.wait_for(ws.send_json(message), timeout=2.0)
    # 行 313-315: await asyncio.gather(*[_send_one(ws) for ws in websockets])
```

**潜在问题**:
- 超时设置为 2 秒
- 如果客户端慢速，可能累积延迟

**阻塞风险**: 低
- 有超时保护
- `return_exceptions=True` 不会阻塞其他发送

## 根因假设

### 假设 1: 启动时的同步文件操作阻塞事件循环

**场景**: 启动时 `state_mgr.save_session()` 调用 `atomic_write_json()`，
其中 `os.fsync()` 在慢速磁盘上可能阻塞数十毫秒。

**证据**:
- 现有测试 `test_non_blocking.py` 只测试了 `async_save_session()`
- 端点中的 `save_session()` 是同步调用

### 假设 2: 子进程启动失败但状态未更新

**场景**: 子进程启动失败（例如配置错误），但错误处理不完整，
导致前端永远等待。

**证据**:
- `_run_tuning_subprocess` 有 try-except，但错误传播可能有问题

### 假设 3: 状态文件竞争导致读取失败

**场景**: 子进程和父进程同时读写状态文件，
`read_json_with_retry` 在某些情况下反复失败。

**证据**:
- Windows 上 `os.replace()` 可能因文件锁定重试
- 如果写入时间超过重试窗口，读取可能失败

## 诊断信息需求

为了定位问题，需要添加以下诊断：

1. **事件循环延迟监控**
   - 端点: `/api/tuning/diagnostics/event-loop-status` (已存在)
   - 记录事件循环响应延迟

2. **任务健康状态**
   - 记录后台任务创建时间
   - 记录最后一次心跳时间
   - 记录子进程 PID 和状态

3. **文件 I/O 耗时**
   - 记录 `atomic_write_json` 耗时
   - 记录 `read_json_with_retry` 耗时和重试次数

## 复现步骤

### 步骤 1: 准备环境

```bash
# 确保有股票数据
ls backend/database/stockData/600019.csv

# 启动后端
cd backend && uvicorn api.main:app --reload --port 8000

# 启动前端
cd frontend && npm run dev
```

### 步骤 2: 触发问题

1. 打开前端调优页面
2. 配置调优参数
3. 点击"开始调优"
4. 观察:
   - 前端是否收到响应
   - 后端日志是否有输出
   - 状态文件是否更新

### 步骤 3: 诊断

```bash
# 检查事件循环状态
curl http://localhost:8000/api/tuning/diagnostics/event-loop-status

# 检查会话列表
curl http://localhost:8000/api/tuning/sessions

# 检查子进程日志
cat backend/tuning_state/logs/*.log
```

## 修复方案

### 修复 1: 将启动时的同步文件操作改为异步

```python
# prompt_tuning.py: start_tuning()
# 改前:
state_mgr.save_session(session)

# 改后:
await state_mgr.async_save_session(session)
```

### 修复 2: 添加启动超时保护

```python
# 添加子进程启动超时
process = subprocess.Popen(cmd, ...)
try:
    await asyncio.wait_for(
        _wait_for_first_state_update(session_id),
        timeout=30.0
    )
except asyncio.TimeoutError:
    # 标记会话失败
    ...
```

### 修复 3: 增强状态文件读取重试逻辑

```python
# 增加重试次数和延迟
session_data = read_json_with_retry(
    state_file,
    retries=10,  # 从 3 增加到 10
    delay_ms=100,  # 从 50ms 增加到 100ms
    ...
)
```

## 验证测试

需要添加以下测试：

1. `test_start_endpoint_returns_quickly` - 验证启动端点快速返回
2. `test_start_endpoint_during_slow_io` - 验证慢速 I/O 时不阻塞
3. `test_subprocess_spawn_updates_state` - 验证子进程状态更新
4. `test_concurrent_file_access` - 验证并发文件访问
