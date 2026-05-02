"""
Portfolio State I/O 测试

测试状态持久化功能，复用 training/state_io.py 的模式。

覆盖范围：
- atomic_write_json - 原子写入
- read_json_with_retry - 重试读取
- stop_signal 机制
- load_state / save_state
"""

import sys
from pathlib import Path

# 添加 backend 到路径
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
import json
import time
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, mock_open

from portfolio.state_io import (
    get_state_dir,
    get_state_file,
    atomic_write_json,
    read_json_with_retry,
    get_stop_signal_file,
    request_stop_signal,
    clear_stop_signal,
    is_stop_requested,
    load_state,
    save_state,
    STATE_DIR,
    BACKEND_ROOT
)


class TestStateDirFunctions:
    """测试状态目录相关函数"""

    def test_get_state_dir_creates_directory(self):
        """测试 get_state_dir 确保目录存在"""
        # 获取状态目录
        state_dir = get_state_dir()

        # 验证目录存在
        assert state_dir.exists()
        assert state_dir.is_dir()
        assert state_dir.name == "portfolio_state"

    def test_get_state_file_path(self):
        """测试 get_state_file 返回正确的路径"""
        session_id = "test_session_123"
        state_file = get_state_file(session_id)

        # 验证路径
        assert state_file.name == f"{session_id}.json"
        assert state_file.parent.name == "portfolio_state"


class TestAtomicWriteJson:
    """测试原子写入 JSON"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_atomic_write_creates_file(self, temp_dir):
        """测试原子写入创建文件"""
        test_file = temp_dir / "test.json"
        test_data = {"key": "value", "number": 42}

        atomic_write_json(test_file, test_data)

        # 验证文件存在
        assert test_file.exists()

        # 验证内容
        with open(test_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == test_data

    def test_atomic_write_overwrites_existing(self, temp_dir):
        """测试原子写入覆盖现有文件"""
        test_file = temp_dir / "test.json"

        # 写入初始数据
        atomic_write_json(test_file, {"old": "data"})

        # 覆盖写入
        new_data = {"new": "data", "number": 123}
        atomic_write_json(test_file, new_data)

        # 验证新内容
        with open(test_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == new_data
        assert "old" not in loaded

    def test_atomic_write_creates_parent_directories(self, temp_dir):
        """测试原子写入创建父目录"""
        nested_file = temp_dir / "nested" / "dir" / "test.json"
        test_data = {"nested": True}

        atomic_write_json(nested_file, test_data)

        assert nested_file.exists()
        assert nested_file.parent.exists()

    def test_atomic_write_special_characters(self, temp_dir):
        """测试原子写入处理特殊字符"""
        test_file = temp_dir / "special.json"
        test_data = {
            "chinese": "中文测试",
            "emoji": "😀🎉",
            "newlines": "line1\nline2",
            "quotes": 'He said "hello"'
        }

        atomic_write_json(test_file, test_data)

        with open(test_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded == test_data


class TestReadJsonWithRetry:
    """测试重试读取 JSON"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_read_existing_file(self, temp_dir):
        """测试读取现有文件"""
        test_file = temp_dir / "test.json"
        test_data = {"key": "value"}

        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        result = read_json_with_retry(test_file)

        assert result == test_data

    def test_read_nonexistent_file(self, temp_dir):
        """测试读取不存在的文件返回 None"""
        result = read_json_with_retry(temp_dir / "nonexistent.json")
        assert result is None

    def test_read_invalid_json(self, temp_dir):
        """测试读取无效 JSON 返回 None"""
        test_file = temp_dir / "invalid.json"
        with open(test_file, 'w') as f:
            f.write("{invalid json")

        result = read_json_with_retry(test_file, retries=2)
        assert result is None

    def test_read_with_retry_context_message(self, temp_dir, capsys):
        """测试重试时的上下文消息"""
        test_file = temp_dir / "nonexistent.json"
        result = read_json_with_retry(
            test_file,
            retries=1,
            context="test_context"
        )

        captured = capsys.readouterr()
        # 不应打印警告，因为文件不存在时不打印
        assert result is None


class TestStopSignal:
    """测试停止信号机制"""

    @pytest.fixture
    def temp_state_dir(self):
        """创建临时状态目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_get_stop_signal_file(self, temp_state_dir):
        """测试获取停止信号文件路径"""
        session_id = "test_session"
        stop_file = get_stop_signal_file(temp_state_dir, session_id)

        assert stop_file.name == f"{session_id}.stop"
        assert stop_file.parent == temp_state_dir

    def test_request_stop_signal(self, temp_state_dir):
        """测试请求停止信号"""
        session_id = "test_session"

        result = request_stop_signal(temp_state_dir, session_id)

        assert result is True
        stop_file = get_stop_signal_file(temp_state_dir, session_id)
        assert stop_file.exists()

    def test_is_stop_requested(self, temp_state_dir):
        """测试检查停止信号"""
        session_id = "test_session"

        # 初始状态：无停止信号
        assert is_stop_requested(temp_state_dir, session_id) is False

        # 请求停止
        request_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is True

    def test_clear_stop_signal(self, temp_state_dir):
        """测试清除停止信号"""
        session_id = "test_session"

        # 创建停止信号
        request_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is True

        # 清除停止信号
        clear_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is False

    def test_clear_stop_signal_nonexistent(self, temp_state_dir):
        """测试清除不存在的停止信号（不报错）"""
        session_id = "nonexistent_session"
        # 不应抛出异常
        clear_stop_signal(temp_state_dir, session_id)


class TestLoadSaveState:
    """测试状态加载和保存"""

    @pytest.fixture
    def temp_state_dir(self):
        """创建临时状态目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def sample_state(self):
        """示例状态数据"""
        return {
            "session_id": "test_123",
            "status": "running",
            "episode": 10,
            "total_steps": 1000,
            "best_reward": 5.5,
            "curriculum_phase": "A",
            "config": {"stock_pool": [("600019", "raw")]}
        }

    def test_save_and_load_state(self, temp_state_dir, sample_state):
        """测试保存和加载状态"""
        session_id = "test_session"

        # 使用临时目录替换 STATE_DIR
        with patch('portfolio.state_io.STATE_DIR', temp_state_dir):
            # 保存状态
            save_state(session_id, sample_state)

            # 加载状态
            loaded = load_state(session_id)

            assert loaded is not None
            assert loaded["session_id"] == sample_state["session_id"]
            assert loaded["status"] == sample_state["status"]
            assert loaded["episode"] == sample_state["episode"]
            assert loaded["best_reward"] == sample_state["best_reward"]

    def test_save_state_adds_timestamp(self, temp_state_dir, sample_state):
        """测试保存状态添加时间戳"""
        session_id = "test_session"

        with patch('portfolio.state_io.STATE_DIR', temp_state_dir):
            before_save = time.time()
            save_state(session_id, sample_state)
            after_save = time.time()

            loaded = load_state(session_id)
            assert loaded is not None
            assert "last_updated" in loaded

            # 验证时间戳在合理范围内
            last_updated = loaded["last_updated"]
            assert before_save <= last_updated <= after_save

    def test_load_nonexistent_state(self, temp_state_dir):
        """测试加载不存在的状态"""
        with patch('portfolio.state_io.STATE_DIR', temp_state_dir):
            result = load_state("nonexistent_session")
            assert result is None


class TestConcurrentAccess:
    """测试并发访问场景"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_atomic_write_thread_safety(self, temp_dir):
        """测试原子写入的线程安全性"""
        import threading

        test_file = temp_dir / "concurrent.json"
        results = []
        errors = []

        def write_worker(value):
            try:
                atomic_write_json(test_file, {"value": value})
                results.append(value)
            except Exception as e:
                errors.append(e)

        threads = []
        for i in range(10):
            t = threading.Thread(target=write_worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # 所有写入都应该成功
        assert len(errors) == 0
        assert len(results) == 10

        # 最终文件应该是有效的 JSON
        with open(test_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        assert "value" in data
        assert isinstance(data["value"], int)


class TestEdgeCases:
    """测试边界情况"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_write_empty_dict(self, temp_dir):
        """测试写入空字典"""
        test_file = temp_dir / "empty.json"
        atomic_write_json(test_file, {})

        with open(test_file, 'r') as f:
            assert json.load(f) == {}

    def test_write_large_data(self, temp_dir):
        """测试写入大数据"""
        test_file = temp_dir / "large.json"
        large_data = {f"key_{i}": f"value_{i}" * 100 for i in range(1000)}

        atomic_write_json(test_file, large_data)

        with open(test_file, 'r') as f:
            loaded = json.load(f)
        assert len(loaded) == 1000

    def test_write_numeric_values(self, temp_dir):
        """测试写入各种数值类型"""
        test_file = temp_dir / "numeric.json"
        data = {
            "int": 42,
            "float": 3.14159,
            "negative": -100,
            "zero": 0,
            "scientific": 1.23e-4
        }

        atomic_write_json(test_file, data)

        with open(test_file, 'r') as f:
            loaded = json.load(f)
        assert loaded == data

    def test_read_corrupted_file(self, temp_dir):
        """测试读取损坏的文件"""
        test_file = temp_dir / "corrupted.json"
        with open(test_file, 'wb') as f:
            f.write(b'\x00\x01\x02\x03')

        result = read_json_with_retry(test_file, retries=2)
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
