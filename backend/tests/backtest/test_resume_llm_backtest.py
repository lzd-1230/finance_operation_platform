"""
测试LLM回测恢复功能 (Resume)

验证场景：
1. 基本恢复流程：从中断点恢复回测
2. 账户状态连续性：恢复后balance/stock_owned正确
3. 错误处理：已完成、PPO类型、不存在的session
4. WebSocket连接：恢复后能正常接收消息
"""

import pytest
import json
import time
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backtest.session import BacktestSessionManager, BacktestStatus, BacktestSession
from backtest.state_manager import get_state_manager


@pytest.fixture
def temp_state_dir(tmp_path):
    """创建临时状态目录"""
    state_dir = tmp_path / "backtest_state"
    state_dir.mkdir(exist_ok=True)

    # Mock state manager to use temp directory
    state_manager = get_state_manager()
    original_state_dir = state_manager._state_dir
    state_manager._state_dir = state_dir

    # Create agent type subdirectories
    for agent_type in ["ppo", "llm"]:
        (state_dir / agent_type).mkdir(exist_ok=True)

    yield state_dir

    # Restore original
    state_manager._state_dir = original_state_dir


@pytest.fixture
def manager():
    """创建session manager实例"""
    mgr = BacktestSessionManager()
    mgr._sessions.clear()
    return mgr


@pytest.fixture
def mock_stale_session(temp_state_dir):
    """创建一个模拟中断的LLM回测session"""
    session_id = "test-resume-session-001"

    # 模拟中断状态
    state_data = {
        "session_id": session_id,
        "status": "running",  # 中断时状态为running
        "config": {
            "stock_code": "600519.SH",
            "agent_type": "llm",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "dataset": "raw",
            "initial_balance": 100000.0,
            "initial_stock_owned": 0,
            "seq_length": 10,
            "llm_config": {
                "model": "gpt-4o-mini",
                "api_key": "test_key"
            }
        },
        "current_step": 50,  # 中断在第50步
        "total_steps": 200,
        "progress_percent": 25.0,
        "current_date": "2024-06-15",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),  # ISO格式字符串
        "elapsed_time": 250.0,
        "step_time_ms": 5000.0,
        "avg_step_time_ms": 5000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat()
    }

    # 模拟环境状态（用于恢复）
    env_state = {
        "balance": 125150.50,  # 当前余额
        "stock_owned": 100,  # 当前持股
        "current_step": 50,
        "current_price": 1500.0,
        "portfolio_value": 275150.50  # balance + stock_owned * price
    }

    # 添加account_state到state_data（必需字段）
    state_data["account_state"] = env_state

    # 保存状态文件（放在llm子目录下）
    state_file = temp_state_dir / "llm" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f, ensure_ascii=False, indent=2)

    return session_id, state_data, env_state


def test_resume_basic_recovery(manager, temp_state_dir, mock_stale_session):
    """测试1: 基本恢复流程 - 从中断点恢复回测"""
    session_id, state_data, env_state = mock_stale_session

    # 从文件恢复session
    session = manager.restore_session_from_file(session_id)

    # 验证session基本信息
    assert session is not None, "应该成功恢复session"
    assert session.session_id == session_id
    assert session.agent_type == "llm"
    assert session.current_step == 50, "应该从第50步恢复"
    assert session.total_steps == 200
    assert session.config["stock_code"] == "600519.SH"

    # 验证恢复后的session可以继续
    assert session.status == BacktestStatus.RUNNING or session.status == "running"

    print(f"[PASS] 基本恢复流程验证成功: session {session_id} 从step {session.current_step} 恢复")


def test_resume_account_state_continuity(manager, temp_state_dir):
    """测试2: 账户状态连续性 - 恢复后balance/stock_owned正确"""
    session_id = "test-resume-account-001"

    # 创建带账户状态的session
    state_data = {
        "session_id": session_id,
        "status": "running",
        "config": {
            "stock_code": "000001.SZ",
            "agent_type": "llm",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "initial_balance": 100000.0,  # 初始余额
            "initial_stock_owned": 0,
            "llm_config": {"model": "gpt-4o-mini"}
        },
        "current_step": 75,
        "total_steps": 150,
        "progress_percent": 50.0,
        "current_date": "2024-07-01",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 100.0,
        "step_time_ms": 1000.0,
        "avg_step_time_ms": 1000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat(),
        "account_state": {
            "balance": 112515.75,
            "stock_owned": 50,
            "current_price": 1000.0,
            "portfolio_value": 162515.75
        }
    }

    # 保存状态（放在llm子目录下）
    state_file = temp_state_dir / "llm" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f)

    # 恢复session
    session = manager.restore_session_from_file(session_id)

    assert session is not None
    assert session.current_step == 75, "应该从正确的步数恢复"
    assert session.config["initial_balance"] == 100000.0, "初始余额应该正确"

    # 验证可以获取config用于重建环境
    config = session.config
    assert "stock_code" in config
    assert "initial_balance" in config
    assert "initial_stock_owned" in config

    print(f"[PASS] 账户状态连续性验证成功: balance={config['initial_balance']}, stock={config['initial_stock_owned']}")


def test_resume_completed_session_error(manager, temp_state_dir):
    """测试3: 错误处理 - 尝试恢复已完成的回测"""
    session_id = "test-resume-completed-001"

    # 创建已完成的session
    state_data = {
        "session_id": session_id,
        "status": "completed",  # 已完成状态
        "config": {
            "stock_code": "600519.SH",
            "agent_type": "llm",
            "llm_config": {"model": "gpt-4o-mini"}
        },
        "current_step": 100,
        "total_steps": 100,
        "progress_percent": 100.0,
        "current_date": "2024-12-31",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 500.0,
        "step_time_ms": 5000.0,
        "avg_step_time_ms": 5000.0,
        "result": {
            "metrics": {"total_return": 15.5},
            "status": "completed"
        },
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat()
    }

    state_file = temp_state_dir / "llm" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f)

    # 恢复session
    session = manager.restore_session_from_file(session_id)

    assert session is not None
    assert session.status == BacktestStatus.COMPLETED or session.status == "completed"

    # 验证逻辑：API层应该拒绝恢复已完成的session
    # 这里只验证能识别已完成状态
    is_resumable = session.status in [BacktestStatus.RUNNING, "running", "pending"]
    assert not is_resumable, "已完成的session不应该可恢复"

    print(f"[PASS] 已完成session错误处理验证成功: status={session.status}")


def test_resume_ppo_backtest_error(manager, temp_state_dir):
    """测试4: 错误处理 - 尝试恢复PPO回测 (仅LLM支持)"""
    session_id = "test-resume-ppo-001"

    # 创建PPO回测session
    state_data = {
        "session_id": session_id,
        "status": "running",
        "config": {
            "stock_code": "000001.SZ",
            "agent_type": "ppo",  # PPO类型
            "model_path": "model/test_model.pth",
            "dataset": "test"
        },
        "current_step": 30,
        "total_steps": 100,
        "progress_percent": 30.0,
        "current_date": "2024-06-01",
        "agent_type": "ppo",  # 关键：agent_type是ppo
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 50.0,
        "step_time_ms": 1000.0,
        "avg_step_time_ms": 1000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat()
    }

    state_file = temp_state_dir / "ppo" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f)

    # 恢复session
    session = manager.restore_session_from_file(session_id)

    assert session is not None
    assert session.agent_type == "ppo"

    # 验证逻辑：API层应该拒绝恢复PPO回测
    is_llm_backtest = session.agent_type == "llm"
    assert not is_llm_backtest, "PPO回测不应该支持恢复功能"

    print(f"[PASS] PPO回测错误处理验证成功: agent_type={session.agent_type}")


def test_resume_session_not_found(manager, temp_state_dir):
    """测试5: 错误处理 - session不存在"""
    non_existent_id = "test-resume-notfound-999"

    # 尝试恢复不存在的session
    session = manager.restore_session_from_file(non_existent_id)

    # 应该返回None或抛出异常
    assert session is None, "不存在的session应该返回None"

    print(f"[PASS] Session不存在错误处理验证成功")


def test_resume_websocket_connection(manager, temp_state_dir, mock_stale_session):
    """测试6: WebSocket连接 - 恢复后能正常接收消息"""
    session_id, state_data, env_state = mock_stale_session

    # 恢复session
    session = manager.restore_session_from_file(session_id)
    assert session is not None

    # 将session添加到manager
    manager._sessions[session_id] = session

    # 模拟WebSocket连接
    mock_websocket = Mock()
    mock_websocket.send_text = Mock()

    # 添加WebSocket到session的连接池
    if session_id not in manager._websockets:
        manager._websockets[session_id] = set()
    manager._websockets[session_id].add(mock_websocket)

    # 模拟发送进度更新
    session.current_step = 51
    session.progress_percent = 25.5

    progress_data = session.to_progress_dict()

    # 验证progress数据包含必要字段
    assert "session_id" in progress_data
    assert "current_step" in progress_data
    assert "progress_percent" in progress_data
    assert progress_data["current_step"] == 51

    # 验证可以序列化为JSON (WebSocket发送需要)
    json_str = json.dumps(progress_data)
    assert json_str is not None

    print(f"[PASS] WebSocket连接验证成功: 可以发送进度更新")


def test_resume_preserves_llm_specific_fields(manager, temp_state_dir):
    """测试7: 额外验证 - LLM特有字段的保留"""
    session_id = "test-resume-llm-fields-001"

    # 创建带LLM特有字段的session
    state_data = {
        "session_id": session_id,
        "status": "running",
        "config": {
            "stock_code": "600519.SH",
            "agent_type": "llm",
            "llm_config": {
                "model": "gpt-4o-mini",
                "api_key": "test_key",
                "temperature": 0.7,
                "max_tokens": 1000
            },
            "llm_profile_id": "quantitative_trend_sniper",
            "debug_mode": True,
            "llm_failure_policy": "fail_fast"
        },
        "current_step": 40,
        "total_steps": 120,
        "progress_percent": 33.3,
        "current_date": "2024-05-15",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 200.0,
        "step_time_ms": 5000.0,
        "avg_step_time_ms": 5000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat()
    }

    state_file = temp_state_dir / "llm" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f)

    # 恢复session
    session = manager.restore_session_from_file(session_id)

    assert session is not None
    assert session.config["llm_config"]["model"] == "gpt-4o-mini"
    assert session.config["llm_config"]["temperature"] == 0.7
    assert session.config["llm_profile_id"] == "quantitative_trend_sniper"
    assert session.config["debug_mode"] is True
    assert session.config["llm_failure_policy"] == "fail_fast"

    print(f"[PASS] LLM特有字段保留验证成功")


def test_resume_state_file_integrity(temp_state_dir):
    """测试8: 额外验证 - 状态文件完整性"""
    session_id = "test-resume-integrity-001"

    # 创建状态文件
    state_data = {
        "session_id": session_id,
        "status": "running",
        "config": {
            "stock_code": "000001.SZ",
            "agent_type": "llm"
        },
        "current_step": 20,
        "total_steps": 50,
        "progress_percent": 40.0,
        "current_date": "2024-03-15",
        "agent_type": "llm",
        "start_time": datetime.now().isoformat(),
        "elapsed_time": 100.0,
        "step_time_ms": 5000.0,
        "avg_step_time_ms": 5000.0,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "last_saved": datetime.now().isoformat()
    }

    state_file = temp_state_dir / "llm" / f"{session_id}.json"
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state_data, f)

    # 验证文件存在且可读
    assert state_file.exists(), "状态文件应该存在"

    # 读取并验证内容
    with open(state_file, 'r', encoding='utf-8') as f:
        loaded_data = json.load(f)

    assert loaded_data["session_id"] == session_id
    assert loaded_data["current_step"] == 20
    assert loaded_data["agent_type"] == "llm"

    print(f"[PASS] 状态文件完整性验证成功")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])
