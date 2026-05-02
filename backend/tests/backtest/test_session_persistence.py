"""
测试回测session的result字段持久化和恢复功能

验证修复：LLM回测Session恢复时收益率未加载问题
"""
import pytest
import time
from pathlib import Path
from backend.backtest.session import BacktestSessionManager, BacktestStatus
from backend.backtest.state_manager import get_state_manager


@pytest.fixture
def manager():
    """创建session manager实例"""
    return BacktestSessionManager()


@pytest.fixture
def state_manager():
    """创建state manager实例"""
    return get_state_manager()


def test_result_persistence_ppo(manager, state_manager):
    """测试PPO回测的result字段是否被正确持久化和恢复"""
    # 创建session
    config = {
        "stock_code": "000001.SZ",
        "agent_type": "ppo",
        "start_date": "2023-01-01",
        "end_date": "2023-12-31"
    }
    session = manager.create_session(config)
    session_id = session.session_id

    # 模拟回测完成，设置result
    test_result = {
        "session_id": session_id,
        "status": "completed",
        "agent_type": "ppo",
        "stock_code": "000001.SZ",
        "metrics": {
            "initial_asset": 100000.0,
            "final_asset": 115600.0,
            "total_return": 15.6,
            "max_drawdown": -8.2,
            "sharpe_ratio": 1.35,
            "win_rate": 0.62
        },
        "results": [
            {"date": "2023-01-03", "asset": 100500.0},
            {"date": "2023-01-04", "asset": 101200.0}
        ]
    }
    manager.complete_session(session_id, result=test_result)

    # 验证内存中的result已设置
    assert session.result is not None
    assert session.result["metrics"]["total_return"] == 15.6
    assert session.status == BacktestStatus.COMPLETED

    # 验证状态文件已保存
    state_file = state_manager.get_state_file_path(session_id)
    assert state_file is not None
    assert state_file.exists()

    # 清空内存中的session（模拟服务器重启）
    manager._sessions.clear()

    # 从文件恢复
    restored = manager.restore_session_from_file(session_id)

    # 验证result被正确恢复
    assert restored is not None, "Session应该被成功恢复"
    assert restored.result is not None, "Result字段应该被恢复"
    assert restored.result["metrics"]["total_return"] == 15.6, "收益率数据应该正确"
    assert restored.result["metrics"]["max_drawdown"] == -8.2, "最大回撤数据应该正确"
    assert restored.result["metrics"]["sharpe_ratio"] == 1.35, "夏普比率数据应该正确"
    assert len(restored.result["results"]) == 2, "回测步骤结果应该被保存"
    assert restored.status == BacktestStatus.COMPLETED, "状态应该是completed"

    # 清理
    manager.delete_session(session_id)


def test_result_persistence_llm(manager, state_manager):
    """测试LLM回测的result字段是否被正确持久化和恢复"""
    # 创建LLM回测session
    config = {
        "stock_code": "600519.SH",
        "agent_type": "llm",
        "start_date": "2023-06-01",
        "end_date": "2023-12-31",
        "llm_config": {
            "model": "gpt-4o-mini",
            "api_key": "test_key"
        }
    }
    session = manager.create_session(config)
    session_id = session.session_id

    # 模拟LLM回测完成
    test_result = {
        "session_id": session_id,
        "status": "completed",
        "agent_type": "llm",
        "stock_code": "600519.SH",
        "metrics": {
            "initial_asset": 100000.0,
            "final_asset": 92300.0,
            "total_return": -7.7,
            "max_drawdown": -15.3,
            "sharpe_ratio": -0.45,
            "win_rate": 0.38,
            "total_api_calls": 120,
            "total_tokens": 45600
        },
        "results": [
            {"date": "2023-06-01", "asset": 99500.0, "action": 0.5},
            {"date": "2023-06-02", "asset": 98200.0, "action": -0.3}
        ]
    }
    manager.complete_session(session_id, result=test_result)

    # 验证内存中的result
    assert session.result is not None
    assert session.result["metrics"]["total_return"] == -7.7

    # 清空内存
    manager._sessions.clear()

    # 从文件恢复
    restored = manager.restore_session_from_file(session_id)

    # 验证LLM特有字段
    assert restored is not None
    assert restored.result is not None
    assert restored.result["agent_type"] == "llm"
    assert restored.result["metrics"]["total_api_calls"] == 120
    assert restored.result["metrics"]["total_tokens"] == 45600
    assert restored.result["metrics"]["total_return"] == -7.7

    # 清理
    manager.delete_session(session_id)


def test_error_persistence(manager, state_manager):
    """测试error字段的持久化和恢复"""
    config = {"stock_code": "000001.SZ", "agent_type": "ppo"}
    session = manager.create_session(config)
    session_id = session.session_id

    # 模拟回测失败
    error_msg = "数据加载失败: 文件不存在"
    manager.complete_session(session_id, error=error_msg)

    # 验证内存中的error
    assert session.error == error_msg
    assert session.status == BacktestStatus.FAILED

    # 清空内存
    manager._sessions.clear()

    # 从文件恢复
    restored = manager.restore_session_from_file(session_id)

    # 验证error被正确恢复
    assert restored is not None
    assert restored.error == error_msg
    assert restored.status == BacktestStatus.FAILED

    # 清理
    manager.delete_session(session_id)


def test_result_in_state_file(manager, state_manager):
    """验证状态文件中确实包含result字段"""
    import json

    config = {"stock_code": "000001.SZ", "agent_type": "ppo"}
    session = manager.create_session(config)
    session_id = session.session_id

    test_result = {
        "metrics": {"total_return": 25.8},
        "results": []
    }
    manager.complete_session(session_id, result=test_result)

    # 读取状态文件
    state_file = state_manager.get_state_file_path(session_id)
    with open(state_file, 'r', encoding='utf-8') as f:
        state_data = json.load(f)

    # 验证文件内容
    assert "result" in state_data, "状态文件应该包含result字段"
    assert state_data["result"] is not None
    assert state_data["result"]["metrics"]["total_return"] == 25.8

    # 清理
    manager.delete_session(session_id)


def test_backward_compatibility(manager, state_manager):
    """测试向后兼容性：旧状态文件（没有result字段）仍可正常加载"""
    import json

    config = {"stock_code": "000001.SZ", "agent_type": "ppo"}
    session = manager.create_session(config)
    session_id = session.session_id

    # 手动创建一个不包含result的旧格式状态文件
    state_file = state_manager.get_state_file_path(session_id)
    old_state_data = {
        "session_id": session_id,
        "status": "completed",
        "config": config,
        "current_step": 100,
        "total_steps": 100,
        "progress_percent": 100.0,
        "current_date": "2023-12-31",
        "agent_type": "ppo",
        "start_time": "2023-01-01T00:00:00",
        "elapsed_time": 120.5,
        "step_time_ms": 10.0,
        "avg_step_time_ms": 10.0,
        "last_saved": "2023-12-31T12:00:00",
        "created_at": "2023-01-01T00:00:00",
        "updated_at": "2023-12-31T12:00:00"
        # 注意：没有 result 和 error 字段
    }

    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(old_state_data, f, ensure_ascii=False, indent=2)

    # 清空内存
    manager._sessions.clear()

    # 尝试恢复（应该不会报错）
    restored = manager.restore_session_from_file(session_id)

    # 验证：可以正常恢复，但result为None
    assert restored is not None, "应该能恢复旧格式的状态文件"
    assert restored.result is None, "旧状态文件的result应该为None"
    assert restored.error is None, "旧状态文件的error应该为None"
    assert restored.status == BacktestStatus.COMPLETED

    # 清理
    manager.delete_session(session_id)


def test_partial_result_update(manager):
    """测试result的增量更新不会丢失数据"""
    config = {"stock_code": "000001.SZ", "agent_type": "ppo"}
    session = manager.create_session(config)
    session_id = session.session_id

    # 第一次保存：只有部分result
    partial_result = {"metrics": {"total_return": 10.5}}
    session.result = partial_result
    session.save_state(force=True)

    # 第二次保存：更新result
    full_result = {
        "metrics": {
            "total_return": 12.8,
            "max_drawdown": -5.6
        },
        "results": [{"date": "2023-12-31", "asset": 112800.0}]
    }
    session.result = full_result
    session.save_state(force=True)

    # 清空内存并恢复
    manager._sessions.clear()
    restored = manager.restore_session_from_file(session_id)

    # 验证：应该恢复最新的完整result
    assert restored.result is not None
    assert restored.result["metrics"]["total_return"] == 12.8
    assert restored.result["metrics"]["max_drawdown"] == -5.6
    assert len(restored.result["results"]) == 1

    # 清理
    manager.delete_session(session_id)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
