"""
Portfolio State I/O 测试

测试 portfolio/state_io.py 的所有功能：
- atomic_write_json: 原子写入 JSON
- read_json_with_retry: 重试读取 JSON
- get_stop_signal_file: 停止信号文件
- request_stop_signal: 创建停止信号
- clear_stop_signal: 清除停止信号
- is_stop_requested: 检查停止信号
- load_state / save_state: 状态加载和保存

重点测试：
- 原子写入的正确性
- 并发读写安全性
- 停止信号机制
- 文件系统错误处理
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import tempfile
import shutil
import json
import time
import threading
from unittest.mock import patch, mock_open

from portfolio.state_io import (
    atomic_write_json,
    read_json_with_retry,
    get_stop_signal_file,
    request_stop_signal,
    clear_stop_signal,
    is_stop_requested,
    load_state,
    save_state,
    get_state_dir,
    get_state_file
)


@pytest.fixture
def temp_state_dir():
    """创建临时状态目录"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_state_dir(temp_state_dir, monkeypatch):
    """Mock STATE_DIR 到临时目录"""
    import portfolio.state_io as state_io_module
    monkeypatch.setattr(state_io_module, 'STATE_DIR', temp_state_dir)
    return temp_state_dir


class TestAtomicWriteJson:
    """测试原子写入 JSON"""

    def test_atomic_write_basic(self, temp_state_dir):
        """测试基本原子写入"""
        file_path = temp_state_dir / "test.json"
        data = {
            'key1': 'value1',
            'key2': 123,
            'key3': [1, 2, 3]
        }

        atomic_write_json(file_path, data)

        # 验证文件存在且内容正确
        assert file_path.exists()
        with open(file_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == data

    def test_atomic_write_creates_parent_dir(self, temp_state_dir):
        """测试自动创建父目录"""
        file_path = temp_state_dir / "subdir" / "nested" / "test.json"
        data = {'test': 'data'}

        atomic_write_json(file_path, data)

        # 验证父目录已创建
        assert file_path.parent.exists()
        assert file_path.exists()

    def test_atomic_write_overwrites_existing(self, temp_state_dir):
        """测试覆盖已存在的文件"""
        file_path = temp_state_dir / "overwrite.json"

        # 写入第一次
        data1 = {'version': 1}
        atomic_write_json(file_path, data1)

        # 写入第二次（覆盖）
        data2 = {'version': 2}
        atomic_write_json(file_path, data2)

        # 验证内容已更新
        with open(file_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == data2

    def test_atomic_write_cleanup_temp_file(self, temp_state_dir):
        """测试临时文件清理"""
        file_path = temp_state_dir / "cleanup.json"
        data = {'test': 'cleanup'}

        atomic_write_json(file_path, data)

        # 验证没有残留的 .tmp 文件
        tmp_files = list(temp_state_dir.glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_atomic_write_unicode(self, temp_state_dir):
        """测试 Unicode 字符处理"""
        file_path = temp_state_dir / "unicode.json"
        data = {
            'chinese': '测试数据',
            'emoji': '🚀💰',
            'symbols': '¥€£'
        }

        atomic_write_json(file_path, data)

        with open(file_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == data

    def test_atomic_write_concurrent(self, temp_state_dir):
        """测试并发写入安全性"""
        file_path = temp_state_dir / "concurrent.json"
        errors = []

        def write_worker(thread_id):
            try:
                for i in range(10):
                    data = {'thread': thread_id, 'iteration': i}
                    atomic_write_json(file_path, data)
                    time.sleep(0.01)
            except Exception as e:
                errors.append(e)

        # 启动多个线程同时写入
        threads = [threading.Thread(target=write_worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 验证没有错误
        assert len(errors) == 0
        # 验证文件存在且格式正确
        assert file_path.exists()
        with open(file_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert 'thread' in loaded


class TestReadJsonWithRetry:
    """测试重试读取 JSON"""

    def test_read_json_basic(self, temp_state_dir):
        """测试基本读取"""
        file_path = temp_state_dir / "read.json"
        data = {'key': 'value', 'num': 42}

        # 先写入
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

        # 读取
        loaded = read_json_with_retry(file_path)

        assert loaded == data

    def test_read_json_nonexistent_file(self, temp_state_dir):
        """测试读取不存在的文件"""
        file_path = temp_state_dir / "nonexistent.json"

        result = read_json_with_retry(file_path)

        assert result is None

    def test_read_json_invalid_json(self, temp_state_dir):
        """测试读取无效 JSON"""
        file_path = temp_state_dir / "invalid.json"

        # 写入无效 JSON
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("{ invalid json }")

        result = read_json_with_retry(file_path, retries=2, delay_ms=10)

        # 应该返回 None
        assert result is None

    def test_read_json_retry_logic(self, temp_state_dir):
        """测试重试逻辑"""
        file_path = temp_state_dir / "retry.json"
        call_count = [0]

        original_open = open

        def mock_open_with_retry(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] < 3:
                # 前两次失败
                raise OSError("Temporary file lock")
            else:
                # 第三次成功
                return original_open(*args, **kwargs)

        # 先创建有效文件
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump({'success': True}, f)

        # Mock open 来模拟失败
        with patch('builtins.open', side_effect=mock_open_with_retry):
            result = read_json_with_retry(file_path, retries=5, delay_ms=10)

        # 验证重试了3次
        assert call_count[0] == 3
        assert result == {'success': True}

    def test_read_json_context_logging(self, temp_state_dir, capsys):
        """测试带上下文的错误日志"""
        file_path = temp_state_dir / "invalid_log.json"

        # 写入无效 JSON
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("not json")

        result = read_json_with_retry(
            file_path,
            retries=2,
            delay_ms=10,
            context="test_session_123"
        )

        # 验证返回 None
        assert result is None

        # 验证日志包含上下文
        captured = capsys.readouterr()
        assert "test_session_123" in captured.out


class TestStopSignalMechanism:
    """测试停止信号机制"""

    def test_request_stop_signal(self, mock_state_dir):
        """测试创建停止信号"""
        session_id = "test_stop_session"

        success = request_stop_signal(mock_state_dir, session_id)

        # 验证成功
        assert success is True

        # 验证文件存在
        stop_file = get_stop_signal_file(mock_state_dir, session_id)
        assert stop_file.exists()

    def test_is_stop_requested(self, mock_state_dir):
        """测试检查停止信号"""
        session_id = "test_check_stop"

        # 初始状态：无信号
        assert is_stop_requested(mock_state_dir, session_id) is False

        # 创建信号
        request_stop_signal(mock_state_dir, session_id)

        # 检查信号存在
        assert is_stop_requested(mock_state_dir, session_id) is True

    def test_clear_stop_signal(self, mock_state_dir):
        """测试清除停止信号"""
        session_id = "test_clear_stop"

        # 先创建信号
        request_stop_signal(mock_state_dir, session_id)
        assert is_stop_requested(mock_state_dir, session_id) is True

        # 清除信号
        clear_stop_signal(mock_state_dir, session_id)

        # 验证信号已清除
        assert is_stop_requested(mock_state_dir, session_id) is False

    def test_clear_stop_signal_nonexistent(self, mock_state_dir):
        """测试清除不存在的停止信号（应该不报错）"""
        session_id = "nonexistent_stop"

        # 不应该抛出异常
        clear_stop_signal(mock_state_dir, session_id)

        # 验证仍然没有信号
        assert is_stop_requested(mock_state_dir, session_id) is False

    def test_stop_signal_file_content(self, mock_state_dir):
        """测试停止信号文件内容"""
        session_id = "test_content"

        request_stop_signal(mock_state_dir, session_id)

        stop_file = get_stop_signal_file(mock_state_dir, session_id)
        with open(stop_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # 验证内容是时间戳（可转换为浮点数）
        timestamp = float(content)
        assert timestamp > 0


class TestLoadSaveState:
    """测试状态加载和保存"""

    def test_save_state(self, mock_state_dir):
        """测试保存状态"""
        session_id = "test_save"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 5,
            'total_episodes': 10,
            'current_reward': 0.5
        }

        save_state(session_id, state)

        # 验证文件存在
        state_file = get_state_file(session_id)
        assert state_file.exists()

        # 验证内容
        with open(state_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded['session_id'] == session_id
        assert loaded['episode'] == 5
        assert 'last_updated' in loaded  # 自动添加的时间戳

    def test_load_state(self, mock_state_dir):
        """测试加载状态"""
        session_id = "test_load"
        state = {
            'session_id': session_id,
            'status': 'running',
            'episode': 3
        }

        # 先保存
        save_state(session_id, state)

        # 加载
        loaded = load_state(session_id)

        assert loaded is not None
        assert loaded['session_id'] == session_id
        assert loaded['episode'] == 3

    def test_load_state_nonexistent(self, mock_state_dir):
        """测试加载不存在的状态"""
        result = load_state("nonexistent_session")

        assert result is None

    def test_save_load_roundtrip(self, mock_state_dir):
        """测试保存-加载往返"""
        session_id = "test_roundtrip"
        original_state = {
            'session_id': session_id,
            'status': 'completed',
            'episode': 10,
            'total_episodes': 10,
            'current_reward': 1.5,
            'best_reward': 2.0,
            'portfolio_value': 150000.0,
            'config': {
                'stock_pool': ['600019', '600000'],
                'num_episodes': 10
            }
        }

        # 保存
        save_state(session_id, original_state)

        # 加载
        loaded_state = load_state(session_id)

        # 验证（忽略自动添加的 last_updated 字段）
        assert loaded_state['session_id'] == original_state['session_id']
        assert loaded_state['status'] == original_state['status']
        assert loaded_state['episode'] == original_state['episode']
        assert loaded_state['config'] == original_state['config']


class TestGetStateDirAndFile:
    """测试状态目录和文件路径"""

    def test_get_state_dir_creates_dir(self, mock_state_dir):
        """测试 get_state_dir 创建目录"""
        # 删除目录
        if mock_state_dir.exists():
            shutil.rmtree(mock_state_dir)

        # 调用 get_state_dir
        state_dir = get_state_dir()

        # 验证目录已创建
        assert state_dir.exists()
        assert state_dir.is_dir()

    def test_get_state_file(self, mock_state_dir):
        """测试获取状态文件路径"""
        session_id = "test_file_path"

        file_path = get_state_file(session_id)

        # 验证路径格式
        assert file_path.name == f"{session_id}.json"
        assert file_path.parent == mock_state_dir

    def test_get_stop_signal_file(self, mock_state_dir):
        """测试获取停止信号文件路径"""
        session_id = "test_stop_path"

        stop_file = get_stop_signal_file(mock_state_dir, session_id)

        # 验证路径格式
        assert stop_file.name == f"{session_id}.stop"
        assert stop_file.parent == mock_state_dir


class TestConcurrencyAndEdgeCases:
    """测试并发和边界情况"""

    def test_concurrent_save_load(self, mock_state_dir):
        """测试并发保存和加载"""
        session_id = "concurrent_test"
        errors = []

        def writer():
            try:
                for i in range(20):
                    state = {'iteration': i, 'status': 'running'}
                    save_state(session_id, state)
                    time.sleep(0.01)
            except Exception as e:
                errors.append(('write', e))

        def reader():
            try:
                for i in range(20):
                    loaded = load_state(session_id)
                    if loaded:
                        assert 'iteration' in loaded
                    time.sleep(0.01)
            except Exception as e:
                errors.append(('read', e))

        # 启动读写线程
        writer_thread = threading.Thread(target=writer)
        reader_thread = threading.Thread(target=reader)

        writer_thread.start()
        reader_thread.start()

        writer_thread.join()
        reader_thread.join()

        # 验证没有错误
        if errors:
            print(f"Errors occurred: {errors}")
        assert len(errors) == 0

    def test_state_file_permission_error(self, mock_state_dir):
        """测试文件权限错误处理"""
        session_id = "perm_error"
        state_file = get_state_file(session_id)

        # 创建只读文件
        state_file.touch()
        state_file.chmod(0o444)

        try:
            # 尝试写入（应该处理错误）
            state = {'test': 'data'}
            # atomic_write_json 会创建临时文件，可能不会直接失败
            # 但 replace 时可能失败
            with pytest.raises(PermissionError):
                atomic_write_json(state_file, state)
        finally:
            # 恢复权限以便清理
            state_file.chmod(0o666)

    def test_empty_state_dict(self, mock_state_dir):
        """测试保存空状态字典"""
        session_id = "empty_state"
        state = {}

        save_state(session_id, state)

        loaded = load_state(session_id)

        # 应该至少包含 last_updated
        assert loaded is not None
        assert 'last_updated' in loaded

    def test_large_state_object(self, mock_state_dir):
        """测试大型状态对象"""
        session_id = "large_state"
        state = {
            'session_id': session_id,
            'large_list': list(range(10000)),
            'large_dict': {f'key_{i}': f'value_{i}' for i in range(1000)}
        }

        save_state(session_id, state)
        loaded = load_state(session_id)

        # 验证数据完整性
        assert loaded['session_id'] == session_id
        assert len(loaded['large_list']) == 10000
        assert len(loaded['large_dict']) == 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
