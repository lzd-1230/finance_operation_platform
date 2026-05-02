"""
Tuning Stream 集成测试

验证 Prompt Tuning SSE 功能:
1. /api/tuning/stream/{session_id} 端点可以正常工作
2. Event Bus 事件发布和接收
3. 调优进度事件类型: init/progress/backtest_complete/judging/judge_result/round_complete/completed/error
"""

import os
import sys
import asyncio
import json

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_tuning_stream_endpoint_exists():
    """测试 Tuning Stream 端点存在"""
    print("\n" + "=" * 60)
    print("测试 1: Tuning Stream 端点存在")
    print("=" * 60)

    from api.routes.prompt_tuning import router

    # 查找 stream 端点
    stream_routes = [r for r in router.routes if hasattr(r, 'path') and '/stream/' in r.path]

    assert len(stream_routes) > 0, "Tuning stream endpoint not found"

    # 验证端点路径
    route = stream_routes[0]
    assert '/stream/{session_id}' in route.path, f"Unexpected path: {route.path}"

    print(f"[PASS] Tuning SSE 端点已注册: {route.path}")


def test_tuning_event_domain():
    """测试 Tuning 事件域"""
    print("\n" + "=" * 60)
    print("测试 2: Tuning 事件域")
    print("=" * 60)

    from streaming.sse_endpoint import EventDomain, EventType

    # Tuning 域
    assert EventDomain.TUNING.value == "tuning"
    print(f"[PASS] EventDomain.TUNING = {EventDomain.TUNING.value}")

    # Tuning 事件类型 - 验证存在
    tuning_event_types = [
        "tuning_init",
        "tuning_progress",
        "tuning_backtest_complete",
        "tuning_judging",
        "tuning_judge_result",
        "tuning_round_complete",
        "tuning_completed",
    ]
    for et in tuning_event_types:
        assert hasattr(EventType, et.upper()), f"EventType.{et.upper()} not found"

    print(f"[PASS] 支持的 Tuning 事件类型: {tuning_event_types}")


def test_orchestrator_publish_event():
    """测试 Orchestrator 发布事件"""
    print("\n" + "=" * 60)
    print("测试 3: Orchestrator 发布事件")
    print("=" * 60)

    from streaming.event_bus import EventBus, get_event_bus
    from unittest.mock import patch, MagicMock

    # Mock event_bus
    mock_event_bus = MagicMock()
    mock_event_bus.publish = MagicMock()

    with patch("backend.prompt_tuning.orchestrator.get_event_bus", return_value=mock_event_bus):
        from backend.prompt_tuning.orchestrator import TuningOrchestrator
        from backend.prompt_tuning.models import TuningSession

        # Create test session
        session = TuningSession(
            session_id="test_orchestrator_event",
            status="pending",
            config={"max_rounds": 1},
            rounds=[],
            current_round=0,
            best_round=0,
            best_score=-999.0,
            best_prompt="",
            initial_prompt="Test prompt",
            progress_detail="",
            overall_progress_percent=0.0,
        )

        # Mock other dependencies
        with patch("backend.prompt_tuning.orchestrator.create_backtest_env"):
            with patch("backend.prompt_tuning.orchestrator.LLMAgent"):
                with patch("api.routes.backtest.run_backtest_with_env"):
                    with patch("backend.prompt_tuning.orchestrator.JudgeLLMClient"):
                        orchestrator = TuningOrchestrator(
                            session=session,
                            backtest_profile={"test": "profile"},
                            judge_config={},
                        )

                        # Call _broadcast to test event publishing
                        import asyncio
                        asyncio.run(orchestrator._broadcast("progress", {"test": "data"}))

                        # Verify event_bus.publish was called
                        assert mock_event_bus.publish.called, "Event bus publish not called"

                        print(f"[PASS] Orchestrator 成功发布 progress 事件")
                        print(f"  - 调用次数: {mock_event_bus.publish.call_count}")


def test_event_bus_publish_and_subscribe():
    """测试 Event Bus 发布订阅功能"""
    print("\n" + "=" * 60)
    print("测试 4: Event Bus 发布订阅")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    session_id = "test_tuning_events"

    # 发布测试事件
    event_bus.publish(session_id, "tuning_progress", {"round": 1, "phase": "backtest"})
    event_bus.publish(session_id, "tuning_judging", {"round": 1})
    event_bus.publish(session_id, "tuning_completed", {"best_score": 0.85})

    # 获取事件
    events = event_bus.get_events(session_id)

    assert len(events) >= 3, f"Expected at least 3 events, got {len(events)}"

    # 验证事件内容
    progress_events = event_bus.get_events(session_id, "tuning_progress")
    assert len(progress_events) > 0, "Progress event not found"

    print(f"[PASS] Event Bus 发布订阅功能正常")
    print(f"  - 已发布事件数: {len(events)}")
    print(f"  - Progress 事件数: {len(progress_events)}")


def test_deprecated_websocket_still_works():
    """测试 WebSocket 端点已移除（SSE 迁移完成）"""
    print("\n" + "=" * 60)
    print("测试 5: WebSocket 端点已移除")
    print("=" * 60)

    from api.routes.prompt_tuning import router

    # 查找 ws 端点
    ws_routes = [r for r in router.routes if hasattr(r, 'path') and '/ws/' in r.path]

    # WebSocket 端点已移除，迁移到 SSE
    assert len(ws_routes) == 0, "Tuning WebSocket endpoint should be removed after SSE migration"

    print("[PASS] Tuning WebSocket endpoint removed (SSE migration complete)")

    # Check SSE endpoint exists
    sse_routes = [r for r in router.routes if hasattr(r, 'path') and '/stream/' in r.path]
    assert len(sse_routes) > 0, "Tuning SSE stream endpoint not found"

    print(f"[PASS] Tuning SSE endpoint available: {sse_routes[0].path}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Tuning Stream 集成测试")
    print("=" * 60)

    test_tuning_stream_endpoint_exists()
    test_tuning_event_domain()
    test_orchestrator_publish_event()
    test_event_bus_publish_and_subscribe()
    test_deprecated_websocket_still_works()

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
