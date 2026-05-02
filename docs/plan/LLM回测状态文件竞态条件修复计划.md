# LLM回测状态文件竞态条件修复计划

## 问题概述

LLM回测会话在运行过程中突然从前端页面消失，原因是 Windows 文件系统竞态条件导致状态文件读写冲突。

## 修复目标

确保跨进程状态文件读写的原子性和一致性，防止：
- 状态文件被并发读写损坏
- 回测进程写入失败导致状态不更新
- 被 `cleanup_stale_running_states()` 误标记为 stale

## 技术方案

### 核心思路

在 `state_manager.py` 中添加跨进程文件锁机制，确保读写操作的串行化。

### 实现步骤

#### 步骤 1: 添加文件锁机制

在 `state_manager.py` 中添加：

```python
def _acquire_file_lock(self, session_id: str, timeout: float = 10.0) -> bool:
    """获取跨进程文件锁"""
    lock_file = self._get_lock_file_path(session_id)
    for _ in range(int(timeout * 10)):
        try:
            with open(lock_file, 'x') as f:
                f.write(str(os.getpid()))
            return True
        except FileExistsError:
            time.sleep(0.1)
    return False

def _release_file_lock(self, session_id: str) -> bool:
    """释放跨进程文件锁"""
    lock_file = self._get_lock_file_path(session_id)
    try:
        lock_file.unlink()
        return True
    except FileNotFoundError:
        return True
```

#### 步骤 2: 修改关键方法

修改以下方法使用跨进程锁：

1. **`save_state()`**: 写入前获取锁，写入后释放锁
2. **`_load_from_file()`**: 读取前获取锁，读取后释放锁
3. **`cleanup_stale_running_states()`**: 逐个处理时加锁

#### 步骤 3: 修改 `backtest_process.py`

统一使用 `state_manager` 的锁机制：

```python
from backtest.state_manager import get_state_manager

def update_state(session_id: str, state: dict) -> bool:
    state_manager = get_state_manager()
    with state_manager._cross_process_lock(session_id, timeout=10.0):
        # 原子写入
        ...
```

#### 步骤 4: 添加锁文件清理机制

```python
def _cleanup_stale_lock_files(self, max_age_seconds: float = 3600.0) -> int:
    """清理残留的锁文件"""
    cleaned = 0
    for lock_file in lock_dir.glob("*.lock"):
        if time.time() - lock_file.stat().st_mtime > max_age_seconds:
            lock_file.unlink()
            cleaned += 1
    return cleaned
```

## 修改文件清单

| 文件 | 修改内容 | 优先级 |
|------|---------|--------|
| `backend/backtest/state_manager.py` | 添加跨进程锁机制 | P0 |
| `backend/backtest_process.py` | 使用 state_manager 锁 | P0 |
| `backend/tests/backtest/test_state_lock.py` | 单元测试 | P1 |

## 测试计划

### 单元测试

```python
def test_lock_acquisition_and_release()
def test_concurrent_lock_blocks()
def test_atomic_write_under_lock()
def test_save_and_load_state()
def test_rapid_successive_updates()
def test_concurrent_readers()
```

### 手动测试

1. 启动回测
2. 并发查询 `/api/backtest/running`
3. 检查状态文件更新时间戳

## 风险评估

| 风险 | 等级 | 缓解措施 |
|------|------|---------|
| 锁文件残留 | 中 | 启动时清理残留锁 |
| 死锁 | 低 | 设置超时时间 |
| 性能影响 | 低 | 仅在读写时加锁 |

## 验证标准

- [ ] 13 个单元测试全部通过
- [ ] 竞态条件模拟测试无错误
- [ ] 回测进程和 API 服务器并发访问正常
