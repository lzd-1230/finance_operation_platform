# IPC 跨进程通信集成指南

本文档展示如何在子进程（训练进程、回测进程）和主进程（API 服务器）之间使用 IPC 进行实时事件传输。

## 架构概述

```
┌─────────────────────┐
│   子进程 (训练)      │
│                     │
│  IPCSender          │
│    ↓ send()         │
│    UDP Socket ────────┐
└─────────────────────┘   │
                          │  UDP 回环
                          │  127.0.0.1:PORT
                          │
┌─────────────────────┐   │
│   主进程 (API)       │   │
│                     │   │
│  IPCReceiver ◄──────┘
│    ↓ inject
│  EventBus
│    ↓ subscribe
│  SSE Endpoint
│    ↓ push
│  WebSocket/SSE
└─────────────────────┘
```

## 1. 主进程初始化 IPC

在 FastAPI 应用启动时初始化 IPC 接收器:

```python
# backend/api/main.py
from streaming.ipc import initialize_ipc, shutdown_ipc
from streaming.event_bus import get_event_bus

@app.on_event("startup")
async def startup_event():
    # 初始化 IPC 接收器
    ipc_port = initialize_ipc()
    print(f"[Stream] IPC initialized on port {ipc_port}")

    # 可选：订阅特定事件类型
    event_bus = get_event_bus()

    def handle_progress_event(event):
        print(f"[Progress] {event.session_id}: {event.data}")

    event_bus.subscribe(
        session_id="*",  # 通配符，所有会话
        event_types=["progress"],
        callback=handle_progress_event
    )

@app.on_event("shutdown")
async def shutdown_event():
    shutdown_ipc()
```

## 2. 子进程集成

### 方式 1: 使用 IPCSender（推荐）

```python
# backend/train_process.py
from streaming.ipc import IPCSender, IPCEventType, IPCConfig

def run_training(session_id: str, ipc_port: int, config: dict):
    # 创建 IPC 发送器
    ipc_config = IPCConfig(
        use_udp=True,
        fallback_to_file=True,  # UDP 失败时降级到文件
        file_state_dir="./ipc_state"
    )

    sender = IPCSender(session_id, ipc_config, port=ipc_port)

    # 训练循环
    for episode in range(total_episodes):
        # ... 训练逻辑 ...

        # 发送进度事件
        sender.send(
            IPCEventType.PROGRESS.value,
            {
                "episode": episode,
                "step": current_step,
                "total_steps": total_steps,
                "reward": episode_reward,
                "loss": current_loss
            }
        )

        # 发送日志事件
        sender.send(
            IPCEventType.LOG.value,
            {
                "level": "info",
                "message": f"Episode {episode} completed",
                "timestamp": time.time()
            }
        )

        # 发送指标事件
        sender.send(
            IPCEventType.METRIC.value,
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": current_lr
            }
        )

    # 清理
    sender.close()
```

### 方式 2: 使用全局便捷函数

```python
# backend/portfolio_train_process.py
from streaming.ipc import send_ipc_event, IPCEventType

def run_portfolio_training(session_id: str, ipc_port: int):
    # IPC 已在主进程初始化，子进程只需发送
    for episode in range(total_episodes):
        # ... 训练逻辑 ...

        # 直接使用全局函数
        send_ipc_event(
            session_id,
            IPCEventType.PROGRESS.value,
            {
                "episode": episode,
                "portfolio_return": portfolio_return,
                "sharpe_ratio": sharpe
            }
        )
```

## 3. 端口传递方式

### 方式 1: 环境变量（推荐）

```python
# backend/api/routes/training.py
import os
from streaming.ipc import initialize_ipc

@router.post("/training/start")
async def start_training(config: TrainingConfig):
    # 初始化 IPC（如果尚未初始化）
    ipc_port = initialize_ipc()

    # 将端口传递给子进程
    env = os.environ.copy()
    env["IPC_PORT"] = str(ipc_port)

    # 启动子进程
    subprocess.Popen(
        [sys.executable, "train_process.py", "--session-id", session_id],
        env=env
    )

# backend/train_process.py
import os

def main():
    ipc_port = int(os.environ.get("IPC_PORT", 0))
    if ipc_port == 0:
        print("[Warning] IPC_PORT not set, IPC disabled")
        # 降级到文件轮询
    else:
        sender = IPCSender(session_id, port=ipc_port)
```

### 方式 2: 配置文件

```python
# backend/api/routes/training.py
import json
from pathlib import Path

@router.post("/training/start")
async def start_training(config: TrainingConfig):
    ipc_port = initialize_ipc()

    # 写入配置文件
    config_file = Path(f"./training_state/{session_id}_ipc.json")
    with open(config_file, 'w') as f:
        json.dump({"ipc_port": ipc_port}, f)

    # 启动子进程
    subprocess.Popen([...])

# backend/train_process.py
def main():
    config_file = Path(f"./training_state/{session_id}_ipc.json")
    if config_file.exists():
        with open(config_file) as f:
            ipc_config = json.load(f)
            ipc_port = ipc_config["ipc_port"]
```

## 4. EventBus 集成示例

```python
# backend/api/routes/training.py
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import publish_sse_event, EventDomain, EventType

# 方式 1: 直接订阅 IPC 事件
event_bus = get_event_bus()

def forward_to_sse(event):
    """将 IPC 事件转发到 SSE"""
    publish_sse_event(
        session_id=event.session_id,
        event_type=EventType.PROGRESS.value,
        payload=event.data,
        domain=EventDomain.TRAINING.value
    )

# 订阅所有会话的 progress 事件
event_bus.subscribe(
    session_id="*",
    event_types=[IPCEventType.PROGRESS.value],
    callback=forward_to_sse
)

# 方式 2: 在 SSE endpoint 中自动转发
# SSE endpoint 会自动订阅 EventBus，无需额外代码
```

## 5. 错误处理与降级

```python
# backend/train_process.py
from streaming.ipc import IPCSender, IPCConfig

def run_training(session_id: str, ipc_port: int):
    # 配置降级策略
    config = IPCConfig(
        use_udp=True,
        fallback_to_file=True,  # 启用文件降级
        file_state_dir="./ipc_state",
        max_retries=3,
        retry_delay_ms=10
    )

    sender = IPCSender(session_id, config, port=ipc_port)

    try:
        # 尝试发送
        success = sender.send(
            IPCEventType.PROGRESS.value,
            {"episode": 1, "step": 100}
        )

        if not success:
            # UDP 和文件都失败，记录错误
            print(f"[Stream] IPC send failed, event lost")

    except Exception as e:
        print(f"[Stream] IPC error: {e}")
        # 降级到传统文件轮询（保留状态文件）
        update_state_file(session_id, state)
```

## 6. 性能优化建议

### 批量发送

```python
# 使用 Aggregator 批量发送
from streaming.aggregator import Aggregator, AggregatorConfig

aggregator = Aggregator(AggregatorConfig(
    chunk_size=16,  # 16 个事件一批
    flush_interval_ms=100
))

aggregator.add_flush_callback(
    lambda session_id, data_list: [
        sender.send(IPCEventType.DELTA.value, data)
        for data in data_list
    ]
)

# 在训练循环中添加数据
aggregator.add(session_id, {"step": step, "reward": reward})
```

### 事件过滤

```python
# 只发送重要事件
if episode % 10 == 0:  # 每 10 个 episode 发送一次
    sender.send(
        IPCEventType.METRIC.value,
        metrics_data
    )
```

## 7. 调试与监控

### 查看 IPC 统计信息

```python
# 主进程中
from streaming.ipc import IPCBridge

bridge = IPCBridge.get_instance()
stats = bridge.receiver.get_stats()

print(f"Total received: {stats['total_received']}")
print(f"UDP received: {stats['udp_received']}")
print(f"File received: {stats['file_received']}")
print(f"Errors: {stats['errors']}")
```

### 日志前缀

所有 IPC 相关日志都带有 `[Stream]` 前缀：

```
[Stream] IPCSender initialized for session xxx, port 12345
[Stream] UDP send failed: [Errno 111] Connection refused
[Stream] File fallback failed: Permission denied
[Stream] IPCReceiver started on port 12345
[Stream] IPCReceiver stopped. Stats: {...}
```

## 8. 完整示例

参考 `backend/tests/streaming/test_ipc.py` 中的完整测试用例。

## 9. 状态文件保留说明

**重要**: IPC 用于实时事件传输，状态文件（`training_state/*.json`）仍需保留用于：

1. **进程恢复**: 训练进程重启后恢复状态
2. **历史查询**: 查询过去的训练进度
3. **持久化**: 长期保存训练结果

**不要**删除状态文件，IPC 只是补充了实时传输通道。

## 10. 迁移指南

从旧的文件轮询迁移到 IPC：

### 步骤 1: 初始化 IPC

```python
# backend/api/main.py
from streaming.ipc import initialize_ipc

@app.on_event("startup")
async def startup():
    ipc_port = initialize_ipc()
    app.state.ipc_port = ipc_port
```

### 步骤 2: 传递端口

```python
# backend/api/routes/training.py
@router.post("/training/start")
async def start_training(request: Request):
    ipc_port = request.app.state.ipc_port
    env = {"IPC_PORT": str(ipc_port)}
    # ... 启动子进程
```

### 步骤 3: 子进程使用 IPC

```python
# backend/train_process.py
ipc_port = int(os.environ.get("IPC_PORT", 0))
if ipc_port > 0:
    sender = IPCSender(session_id, port=ipc_port)
    # 使用 sender.send() 发送实时事件
```

### 步骤 4: 保留状态文件

```python
# 仍然定期保存状态文件
update_state(session_id, state)  # 每 10 个 episode
```

完成！现在训练进程可以通过 UDP 实时推送事件，同时保留状态文件用于恢复。
