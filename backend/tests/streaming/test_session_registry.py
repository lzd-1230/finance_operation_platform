"""
会话注册表单元测试

测试目标:
1. 验证会话创建、注册、注销
2. 验证会话状态管理
3. 验证心跳检测
4. 验证健康状态监控
"""

import os
import sys
import time

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from streaming.session_registry import (
    SessionRegistry, Session, SessionStatus, HealthStatus,
    SessionMetadata, HealthCheckConfig
)


def test_create_session():
    """测试创建会话"""
    print("\n" + "=" * 60)
    print("测试: 创建会话")
    print("=" * 60)

    registry = SessionRegistry()

    # 创建会话
    session = registry.create_session(
        session_type="training",
        session_id="train-001"
    )

    print(f"会话ID: {session.session_id}")
    print(f"会话类型: {session.session_type}")
    print(f"会话状态: {session.status}")
    print(f"创建时间: {session.created_at}")

    assert session.session_id == "train-001"
    assert session.session_type == "training"
    assert session.status == SessionStatus.CREATED

    print("[PASS] 创建会话测试通过")
    return True


def test_session_lifecycle():
    """测试会话生命周期"""
    print("\n" + "=" * 60)
    print("测试: 会话生命周期")
    print("=" * 60)

    registry = SessionRegistry()

    # 创建会话
    session = registry.create_session("training", "train-001")

    # 注册
    registry.register(session)

    # 获取
    retrieved = registry.get("train-001")
    assert retrieved is not None
    assert retrieved.session_id == "train-001"

    # 注销
    removed = registry.unregister("train-001")
    assert removed is not None

    # 再次获取应该为None
    assert registry.get("train-001") is None

    print("[PASS] 会话生命周期测试通过")
    return True


def test_status_update():
    """测试状态更新"""
    print("\n" + "=" * 60)
    print("测试: 状态更新")
    print("=" * 60)

    registry = SessionRegistry()

    # 创建会话
    registry.create_session("training", "train-001")

    # 更新状态
    success = registry.update_status("train-001", SessionStatus.RUNNING)
    assert success, "状态更新应该成功"

    session = registry.get("train-001")
    print(f"更新后状态: {session.status}")
    print(f"健康状态: {session.health}")

    assert session.status == SessionStatus.RUNNING
    assert session.health == HealthStatus.HEALTHY

    # 更新为错误状态
    registry.update_status(
        "train-001",
        SessionStatus.ERROR,
        error_message="Test error"
    )

    session = registry.get("train-001")
    print(f"错误状态: {session.status}")
    print(f"错误信息: {session.error_message}")

    assert session.status == SessionStatus.ERROR
    assert session.error_message == "Test error"
    assert session.health == HealthStatus.UNHEALTHY

    print("[PASS] 状态更新测试通过")
    return True


def test_heartbeat():
    """测试心跳"""
    print("\n" + "=" * 60)
    print("测试: 心跳")
    print("=" * 60)

    registry = SessionRegistry()
    registry.create_session("training", "train-001")

    # 初始心跳
    initial_time = registry.get("train-001").last_heartbeat
    print(f"初始心跳时间: {initial_time}")

    # 发送心跳
    success = registry.heartbeat("train-001")
    assert success

    updated_time = registry.get("train-001").last_heartbeat
    print(f"更新后心跳时间: {updated_time}")

    assert updated_time >= initial_time

    # 测试不存在会话的心跳
    success = registry.heartbeat("non-existent")
    assert not success

    print("[PASS] 心跳测试通过")
    return True


def test_health_check():
    """测试健康检查"""
    print("\n" + "=" * 60)
    print("测试: 健康检查")
    print("=" * 60)

    # 使用较短的超时时间便于测试
    config = HealthCheckConfig(heartbeat_timeout_seconds=0.5)
    registry = SessionRegistry(config)

    # 创建并运行会话
    session = registry.create_session("training", "train-001")
    registry.update_status("train-001", SessionStatus.RUNNING)
    registry.heartbeat("train-001")

    # 检查健康状态 - 刚发送心跳，应该健康
    health = registry.check_all_health()
    print(f"当前健康状态: {health}")
    assert health["train-001"] == HealthStatus.HEALTHY

    # 等待超时
    time.sleep(0.6)

    # 再次检查
    health = registry.check_all_health()
    print(f"超时后健康状态: {health}")
    assert health["train-001"] == HealthStatus.UNHEALTHY

    print("[PASS] 健康检查测试通过")
    return True


def test_progress_update():
    """测试进度更新"""
    print("\n" + "=" * 60)
    print("测试: 进度更新")
    print("=" * 60)

    registry = SessionRegistry()
    registry.create_session("training", "train-001")

    # 更新进度
    registry.update_progress("train-001", 0.5)

    session = registry.get("train-001")
    print(f"进度: {session.progress}")
    assert session.progress == 0.5

    # 边界值测试
    registry.update_progress("train-001", 1.5)  # 应该限制在1.0
    assert registry.get("train-001").progress == 1.0

    registry.update_progress("train-001", -0.5)  # 应该限制在0.0
    assert registry.get("train-001").progress == 0.0

    print("[PASS] 进度更新测试通过")
    return True


def test_list_sessions():
    """测试列出会话"""
    print("\n" + "=" * 60)
    print("测试: 列出会话")
    print("=" * 60)

    registry = SessionRegistry()

    # 创建多个会话
    registry.create_session("training", "train-001")
    registry.create_session("training", "train-002")
    registry.create_session("backtest", "backtest-001")

    registry.update_status("train-001", SessionStatus.RUNNING)
    registry.update_status("train-002", SessionStatus.STOPPED)
    registry.update_status("backtest-001", SessionStatus.RUNNING)

    # 列出所有
    all_sessions = registry.list_sessions()
    print(f"所有会话: {len(all_sessions)}")
    assert len(all_sessions) == 3

    # 按状态过滤
    running = registry.list_sessions(status=SessionStatus.RUNNING)
    print(f"运行中: {len(running)}")
    assert len(running) == 2

    # 按类型过滤
    training = registry.list_sessions(session_type="training")
    print(f"训练: {len(training)}")
    assert len(training) == 2

    print("[PASS] 列出会话测试通过")
    return True


def test_stats():
    """测试统计信息"""
    print("\n" + "=" * 60)
    print("测试: 统计信息")
    print("=" * 60)

    registry = SessionRegistry()

    # 创建会话
    registry.create_session("training", "train-001")
    registry.create_session("training", "train-002")
    registry.create_session("backtest", "backtest-001")

    registry.update_status("train-001", SessionStatus.RUNNING)
    registry.update_status("train-002", SessionStatus.STOPPED)
    registry.update_status("backtest-001", SessionStatus.RUNNING)

    stats = registry.get_stats()
    print(f"统计信息: {stats}")

    assert stats["total"] == 3
    assert stats["by_status"]["running"] == 2
    assert stats["by_status"]["stopped"] == 1
    assert stats["by_type"]["training"] == 2
    assert stats["by_type"]["backtest"] == 1

    print("[PASS] 统计信息测试通过")
    return True


def test_callbacks():
    """测试回调函数"""
    print("\n" + "==" * 60)
    print("测试: 回调函数")
    print("=" * 60)

    registry = SessionRegistry()

    status_changes = []

    def status_callback(session_id, old_status, new_status):
        status_changes.append((session_id, old_status.value, new_status.value))

    # 注册回调
    registry.register_callbacks(status_change_callback=status_callback)

    # 创建并更新会话触发回调
    registry.create_session("training", "train-001")
    registry.update_status("train-001", SessionStatus.RUNNING)

    print(f"状态变更: {status_changes}")
    assert len(status_changes) >= 1

    print("[PASS] 回调函数测试通过")
    return True


def test_metadata():
    """测试元数据"""
    print("\n" + "=" * 60)
    print("测试: 元数据")
    print("=" * 60)

    metadata = SessionMetadata(
        name="Test Session",
        description="A test session",
        tags=["test", "debug"],
        user_data={"key": "value"}
    )

    print(f"名称: {metadata.name}")
    print(f"描述: {metadata.description}")
    print(f"标签: {metadata.tags}")
    print(f"用户数据: {metadata.user_data}")

    assert metadata.name == "Test Session"
    assert "test" in metadata.tags

    print("[PASS] 元数据测试通过")
    return True


def test_global_instance():
    """测试全局实例"""
    print("\n" + "=" * 60)
    print("测试: 全局实例")
    print("=" * 60)

    from streaming.session_registry import get_session_registry, set_session_registry

    # 测试获取和设置
    reg1 = get_session_registry()
    print(f"获取全局实例: {type(reg1)}")

    new_reg = SessionRegistry(HealthCheckConfig(heartbeat_timeout_seconds=30))
    set_session_registry(new_reg)

    reg2 = get_session_registry()
    print(f"设置后获取: {type(reg2)}")

    assert reg2 is new_reg, "应该是新设置的实例"

    # 恢复
    set_session_registry(reg1)

    print("[PASS] 全局实例测试通过")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("会话注册表单元测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("创建会话", test_create_session()))
    results.append(("会话生命周期", test_session_lifecycle()))
    results.append(("状态更新", test_status_update()))
    results.append(("心跳", test_heartbeat()))
    results.append(("健康检查", test_health_check()))
    results.append(("进度更新", test_progress_update()))
    results.append(("列出会话", test_list_sessions()))
    results.append(("统计信息", test_stats()))
    results.append(("回调函数", test_callbacks()))
    results.append(("元数据", test_metadata()))
    results.append(("全局实例", test_global_instance()))

    # 打印总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, result in results:
        if result:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1
        print(f"  {name}: {status}")

    print(f"\n通过率: {passed}/{passed + failed}")

    if failed > 0:
        print("\n存在失败的测试")
    else:
        print("\n所有测试通过")
