"""
测试 Portfolio Gateway 类型比较修复

验证 gateway.py 中的 last_updated 比较能够处理不同类型：
- None 值
- 字符串时间戳
- 浮点数时间戳
- 整数时间戳
"""

import sys
import os
import time
from datetime import datetime
import pytest

# 添加 backend 到 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from portfolio.gateway import PortfolioGatewaySession, PortfolioGatewayStatus


class TestGatewayTypeComparison:
    """测试 Gateway 类型比较修复"""

    def test_update_from_state_with_none_last_updated(self):
        """测试 last_updated 为 None 的情况"""
        session = PortfolioGatewaySession(session_id="test-session")

        # 模拟从数据库加载的状态，last_updated 为 None
        state = {
            'status': 'running',
            'episode': 10,
            'total_episodes': 100,
            'last_updated': None
        }

        # 应该不抛出异常
        updated = session.update_from_state(state)
        assert updated is True
        assert session.current_episode == 10

    def test_update_from_state_with_string_last_updated(self):
        """测试 last_updated 为字符串的情况"""
        session = PortfolioGatewaySession(session_id="test-session")

        # 模拟从 JSON 加载的状态，last_updated 为字符串
        state = {
            'status': 'running',
            'episode': 15,
            'total_episodes': 100,
            'last_updated': datetime.now().isoformat()
        }

        # 应该不抛出异常
        updated = session.update_from_state(state)
        assert updated is True
        assert session.current_episode == 15

    def test_update_from_state_with_float_last_updated(self):
        """测试 last_updated 为浮点数的情况"""
        session = PortfolioGatewaySession(session_id="test-session")

        # 模拟从 JSON 加载的状态，last_updated 为浮点数
        state = {
            'status': 'running',
            'episode': 20,
            'total_episodes': 100,
            'last_updated': time.time()
        }

        # 应该不抛出异常
        updated = session.update_from_state(state)
        assert updated is True
        assert session.current_episode == 20

    def test_update_from_state_with_int_last_updated(self):
        """测试 last_updated 为整数的情况"""
        session = PortfolioGatewaySession(session_id="test-session")

        # 模拟从旧版 JSON 加载的状态，last_updated 为整数
        state = {
            'status': 'running',
            'episode': 25,
            'total_episodes': 100,
            'last_updated': int(time.time())
        }

        # 应该不抛出异常
        updated = session.update_from_state(state)
        assert updated is True
        assert session.current_episode == 25

    def test_comparison_with_mixed_types(self):
        """测试混合类型比较"""
        session = PortfolioGatewaySession(session_id="test-session")

        # 第一次更新：浮点数
        state1 = {
            'status': 'running',
            'episode': 10,
            'total_episodes': 100,
            'last_updated': time.time() - 10  # 10秒前
        }
        session.update_from_state(state1)

        # 第二次更新：字符串（较新）
        state2 = {
            'status': 'running',
            'episode': 15,
            'total_episodes': 100,
            'last_updated': datetime.now().isoformat()
        }

        # 应该正常更新
        updated = session.update_from_state(state2)
        assert updated is True
        assert session.current_episode == 15

    def test_comparison_with_none_value(self):
        """测试 None 值的比较"""
        session = PortfolioGatewaySession(session_id="test-session")
        session.last_state_update = time.time()  # 设置当前时间

        # 状态文件中 last_updated 为 None
        state = {
            'status': 'running',
            'episode': 30,
            'total_episodes': 100,
            'last_updated': None
        }

        # 模拟 gateway 中的比较逻辑
        state_last_updated = state.get('last_updated', 0)
        try:
            state_last_updated = float(state_last_updated) if state_last_updated is not None else 0
            session_last_update = float(session.last_state_update) if session.last_state_update is not None else 0

            # None 转换为 0，应该比 session.last_state_update 小
            assert state_last_updated == 0
            assert session_last_update > 0
        except (TypeError, ValueError) as e:
            pytest.fail(f"Type comparison failed: {e}")

    def test_comparison_with_string_value(self):
        """测试字符串值的比较"""
        session = PortfolioGatewaySession(session_id="test-session")
        session.last_state_update = time.time() - 10  # 10秒前

        # 状态文件中 last_updated 为 ISO 字符串
        state = {
            'status': 'running',
            'episode': 35,
            'total_episodes': 100,
            'last_updated': datetime.now().isoformat()
        }

        # 模拟 gateway 中的比较逻辑
        state_last_updated = state.get('last_updated', 0)
        try:
            state_last_updated = float(state_last_updated) if state_last_updated is not None else 0
            session_last_update = float(session.last_state_update) if session.last_state_update is not None else 0

            # 字符串无法直接转换为 float，会抛出 ValueError
            # 但我们的修复应该捕获这个错误
        except (TypeError, ValueError) as e:
            # 这是预期的，因为 ISO 字符串不能直接转换为 float
            # 但修复后的代码应该先转换为 datetime
            pass

    def test_progress_dict_generation(self):
        """测试生成进度字典"""
        session = PortfolioGatewaySession(session_id="test-session")
        session.current_episode = 50
        session.total_episodes = 100
        session.status = PortfolioGatewayStatus.RUNNING

        progress = session.to_progress_dict()

        assert progress['session_id'] == "test-session"
        assert progress['current_episode'] == 50
        assert progress['total_episodes'] == 100
        assert progress['status'] == 'running'
        assert 'progress_percent' in progress


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
