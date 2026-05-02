# LLM 回测 Session 管理功能文档

## 概述

本文档描述了 LLM 回测 Session 管理功能的完整实现，包括 Session 生命周期管理、状态持久化、僵尸 Session 清理、WebSocket 通信优化等。

## 功能特性

### 1. Session 生命周期管理

#### 1.1 状态定义

```python
class BacktestStatus(str, Enum):
    PENDING = "pending"      # 等待开始
    RUNNING = "running"      # 运行中
    COMPLETED = "completed"  # 已完成
    CANCELLED = "cancelled"  # 已取消
    FAILED = "failed"        # 失败
    STALE = "stale"          # 过时（超过1小时无更新）
```

#### 1.2 状态转换

```
PENDING → RUNNING → COMPLETED/FAILED/CANCELLED
                    ↑
                    └── STALE (超时后自动标记)
```

### 2. 僵尸 Session 清理

#### 2.1 锁文件清理

```python
# 配置参数
LOCK_FILE_MAX_AGE_SECONDS = 3600.0  # 1小时
LOCK_FILE_CHECK_INTERVAL = 300.0    # 检查间隔5分钟
LOCK_FILE_CLEANUP_INTERVAL = 600.0   # 清理间隔10分钟
```

**清理逻辑**：
1. 检查锁文件的修改时间（mtime）
2. 超过最大年龄的锁文件被视为残留
3. 尝试删除残留的锁文件
4. 记录清理数量

#### 2.2 增强版锁文件清理

```python
def _cleanup_lock_files_enhanced(
    self,
    max_age_seconds: float = 3600.0,
    force: bool = False
) -> Dict[str, Any]:
    """
    增强版锁文件清理，包含 PID 存活校验。

    Returns:
        {
            'cleaned': int,   # 清理数量
            'skipped': int,   # 跳过数量（进程存活）
            'errors': int     # 错误数量
        }
    """
```

**增强特性**：
- PID 存活检测：检查锁文件中记录的进程是否仍在运行
- 时间戳验证：确保锁文件时间戳有效
- 错误处理：记录清理过程中的错误

#### 2.3 定期清理任务

```python
def _periodic_cleanup_worker(self) -> None:
    """后台定期清理任务"""
    while self._cleanup_running.is_set():
        # 1. 清理过期锁文件
        self._cleanup_lock_files_enhanced()

        # 2. 标记过期 running 状态
        self.cleanup_stale_running_states(max_stale_seconds=3600)

        # 3. 清理旧状态文件（已完成超过24小时）
        self.cleanup_old_states(max_age_seconds=86400)

        # 等待下一次清理
        self._cleanup_running.wait(timeout=LOCK_FILE_CLEANUP_INTERVAL)
```

### 3. 状态持久化

#### 3.1 数据结构

```python
@dataclass
class BacktestStateInfo:
    session_id: str
    status: str
    config: dict
    current_step: int
    total_steps: int
    progress_percent: float
    current_date: str
    agent_type: str
    start_time: str
    elapsed_time: float
    step_time_ms: float
    avg_step_time_ms: float
    last_saved: str
    created_at: str
    updated_at: str

    # 检查点字段
    account_state: Optional[dict] = None
    data_checkpoint: Optional[dict] = None
    process_info: Optional[dict] = None
    stop_requested: bool = False
    error_message: Optional[str] = None

    # LLM 特有字段
    system_prompt: Optional[str] = None
    streaming_chunks: Optional[List[dict]] = None
    logs: Optional[List[dict]] = None

    # 校验和
    checksum: Optional[str] = None
```

#### 3.2 校验和验证

```python
def _compute_checksum(self, data: dict) -> str:
    """计算数据校验和（MD5）"""
    json_str = json.dumps(data, sort_keys=True, ensure_ascii=False)
    hash_obj = hashlib.md5(json_str.encode('utf-8'))
    return hash_obj.hexdigest()[:8]

def _verify_checksum(self, data: dict, checksum: str) -> bool:
    """验证数据完整性"""
    computed = self._compute_checksum(data)
    return computed.lower() == checksum.lower()
```

#### 3.3 原子写入

```python
def save_state(self, session_id: str, status: str, ..., force: bool = False) -> bool:
    """状态保存（原子操作）"""
    # 1. 速率限制：每秒最多保存一次
    if not force and now_ts - last_save < 1.0:
        return False

    # 2. 跨进程锁
    with self._cross_process_lock(session_id, timeout=5.0):
        # 3. 原子写入：临时文件 + replace
        temp_file = file_path.with_suffix('.tmp')
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)
        temp_file.replace(file_path)

    return True
```

### 4. WebSocket 通信优化

#### 4.1 心跳检测

```python
# 配置
WS_HEARTBEAT_INTERVAL = 30.0   # 30秒心跳
WS_DEAD_TIMEOUT = 90.0          # 90秒超时
WS_PING_INTERVAL = 15.0         # 15秒 Ping

async def _heartbeat_loop(self) -> None:
    """心跳循环"""
    while True:
        await asyncio.sleep(WS_PING_INTERVAL)

        for session_id, connections in self._websockets.items():
            for ws in connections:
                # 发送 Ping
                await ws.send_json({"type": "ping", "timestamp": now()})

                # 检查是否死连接
                if last_activity + WS_DEAD_TIMEOUT < now():
                    dead_connections.append((session_id, ws))
```

#### 4.2 死连接清理

```python
async def broadcast_progress(self, session_id: str) -> None:
    """广播进度，清理死连接"""
    dead_sockets = []

    for ws in connections:
        try:
            await asyncio.wait_for(ws.send_json(data), timeout=5.0)
        except asyncio.TimeoutError:
            dead_sockets.append(ws)  # 超时视为死连接

    # 清理死连接
    for ws in dead_sockets:
        await self.remove_websocket(session_id, ws)
```

#### 4.3 Streaming 数据滚动窗口

```python
# 配置
STREAMING_CHUNKS_MAX_STEPS = 10   # 最近10步
STREAMING_CHUNKS_MAX_TOTAL = 1000 # 最多1000条

def add_streaming_chunk(self, chunk: str, step: int = 0, is_first: bool = False) -> None:
    """添加 streaming 数据，限制大小"""
    # 限制总数量
    if len(self.streaming_chunks) > STREAMING_CHUNKS_MAX_TOTAL:
        self.streaming_chunks = self.streaming_chunks[-STREAMING_CHUNKS_MAX_TOTAL:]

    # 限制步数范围
    if len(self.streaming_chunks) > STREAMING_CHUNKS_MAX_STEPS * 100:
        # 只保留最近10步的数据
        kept = []
        seen_steps = set()
        for c in reversed(self.streaming_chunks):
            if c['step'] not in seen_steps and len(seen_steps) < STREAMING_CHUNKS_MAX_STEPS:
                kept.insert(0, c)
                seen_steps.add(c['step'])
        self.streaming_chunks = kept
```

### 5. 前端增强功能

#### 5.1 三级状态检测

```javascript
// 配置
const STALE_TIMEOUT_MS = 60000     // 60秒无更新 = stale
const ACTIVE_TIMEOUT_MS = 30000   // 30秒 = active
const UNCERTAIN_TIMEOUT_MS = 60000 // 30-60秒 = uncertain

function getSessionStatus(lastUpdateTime) {
    const elapsed = Date.now() - lastUpdateTime

    if (elapsed < ACTIVE_TIMEOUT_MS) {
        return 'ACTIVE'  // 正常运行
    } else if (elapsed < UNCERTAIN_TIMEOUT_MS) {
        return 'UNCERTAIN'  // 需要关注
    } else {
        return 'STALE'  // 可能已断开
    }
}
```

#### 5.2 localStorage 持久化

```javascript
// 游标持久化
const CURSOR_STORAGE_KEY = 'backtest_cursor_v1'

function saveCursorState(sessionId, stepId, timestamp) {
    const state = {
        sessionId,
        stepId,
        timestamp,
        savedAt: Date.now()
    }
    localStorage.setItem(CURSOR_STORAGE_KEY, JSON.stringify(state))
}

function loadCursorState() {
    const raw = localStorage.getItem(CURSOR_STORAGE_KEY)
    if (!raw) return null

    const state = JSON.parse(raw)
    // 24小时有效期
    if (Date.now() - state.savedAt > 24 * 60 * 60 * 1000) {
        localStorage.removeItem(CURSOR_STORAGE_KEY)
        return null
    }

    return state
}
```

#### 5.3 动态轮询

```javascript
function adjustPollingInterval() {
    const status = getSessionStatus(lastUpdateTime)

    if (!document.hidden) {
        // 前台运行
        if (status === 'ACTIVE') {
            pollingInterval = 2000  // 2秒
        } else {
            pollingInterval = 3000  // 3秒（不稳定状态）
        }
    } else {
        // 后台运行
        pollingInterval = 5000  // 5秒
    }
}
```

## API 接口

### 1. 创建 Session

```http
POST /api/backtest/start
Content-Type: application/json

{
    "stock_code": "600519.SH",
    "agent_type": "llm",
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "llm_config": {...}
}
```

### 2. 获取 Running Sessions

```http
GET /api/backtest/running
```

响应：
```json
{
    "running": [
        {
            "session_id": "abc12345",
            "status": "running",
            "current_step": 150,
            "total_steps": 500,
            "progress_percent": 30.0,
            "current_date": "2024-03-15",
            "agent_type": "llm"
        }
    ]
}
```

### 3. WebSocket 连接

```javascript
const ws = new WebSocket('ws://localhost:8000/api/backtest/ws/abc12345')

ws.onmessage = (event) => {
    const data = JSON.parse(event.data)

    switch (data.type) {
        case 'progress':
            // 进度更新
            break
        case 'streaming':
            // LLM streaming 输出
            break
        case 'completed':
            // 回测完成
            break
        case 'stale_warning':
            // Stale 警告
            break
    }
}
```

## 测试覆盖

### 测试文件

- `backend/tests/backtest/test_llm_backtest_session.py` - Session 管理测试（37个测试）

### 测试场景

| 测试类 | 测试数量 | 覆盖内容 |
|--------|---------|----------|
| TestSessionLifecycle | 10 | 创建、启动、完成、取消、删除 |
| TestSessionPersistence | 5 | 持久化、恢复、向后兼容 |
| TestSessionConcurrency | 3 | 并发创建、并发更新、并发读写 |
| TestWebSocketIntegration | 5 | 添加/移除连接、广播 |
| TestStateFileIntegrity | 5 | 损坏文件、空文件、字段验证 |
| TestLLMSpecificFields | 4 | action_records、streaming_chunks、logs |
| TestEdgeCases | 5 | 边界情况、幂等性 |

### 运行测试

```bash
cd backend
pytest tests/backtest/test_llm_backtest_session.py -v
```

## 使用建议

### 1. 定期清理

后端会自动每10分钟清理一次过期资源，无需手动干预。

### 2. Session 恢复

如果页面刷新或连接断开：
1. 前端会从 localStorage 恢复游标位置
2. 通过 `sinceStep` 和 `sinceTimestamp` 请求增量数据
3. WebSocket 会自动重连

### 3. Stale Session 处理

当 Session 被标记为 STALE 时：
1. 前端会显示警告
2. 用户可以选择：
   - 继续等待（如果后端仍在运行）
   - 强制结束
   - 清理残留

## 故障排除

### 1. 锁文件残留

症状：无法创建新 Session

解决方案：
```bash
# 手动清理锁文件
rm -rf backend/backtest_state/*/*.lock

# 或者重启后端服务器（会自动清理）
```

### 2. Session 无法恢复

症状：Running 列表中找不到之前的 Session

解决方案：
1. 检查 `backend/backtest_state/` 目录中的状态文件
2. 确认状态文件格式正确
3. 检查后端日志中的错误信息

### 3. WebSocket 连接断开

症状：前端显示连接断开

解决方案：
1. 检查网络连接
2. 确认后端服务器正在运行
3. 查看浏览器控制台错误信息

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2024-01 | 初始实现 |
| v1.1 | 2024-02 | 添加校验和、增强清理、Stale 检测 |
