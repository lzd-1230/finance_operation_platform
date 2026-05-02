"""
Backtest SSE Integration Tests

Verifies Backtest SSE functionality:
1. /api/backtest/stream/{session_id} endpoint exists
2. Event Bus event publishing and receiving
3. Backtest event types: init/progress/step_action/step_result/completed/error
"""

import os
import sys
import asyncio

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_backtest_stream_endpoint_exists():
    """Test Backtest Stream endpoint exists"""
    print("\n" + "=" * 60)
    print("Test 1: Backtest Stream endpoint exists")
    print("=" * 60)

    from api.routes.backtest import router

    # Find stream endpoint
    stream_routes = [r for r in router.routes if hasattr(r, 'path') and '/stream/' in r.path]

    assert len(stream_routes) > 0, "Backtest stream endpoint not found"

    # Verify endpoint path
    route = stream_routes[0]
    assert '/stream/{session_id}' in route.path, f"Unexpected path: {route.path}"

    print(f"[OK] Backtest SSE endpoint registered: {route.path}")


def test_backtest_event_domain():
    """Test Backtest event domain"""
    print("\n" + "=" * 60)
    print("Test 2: Backtest event domain")
    print("=" * 60)

    from streaming.sse_endpoint import EventDomain

    # Backtest domain
    assert EventDomain.BACKTEST.value == "backtest"
    print(f"[OK] EventDomain.BACKTEST = {EventDomain.BACKTEST.value}")


def test_backtest_event_types():
    """Test backtest event types"""
    print("\n" + "=" * 60)
    print("Test 3: Backtest event types")
    print("=" * 60)

    from streaming.sse_endpoint import EventType

    # Verify backtest-related event types exist
    event_types = ["started", "progress", "completed", "error"]
    for et in event_types:
        assert hasattr(EventType, et.upper()), f"EventType.{et.upper()} not found"

    # Verify backtest-specific event types
    assert hasattr(EventType, "STEP_ACTION"), "EventType.STEP_ACTION not found"
    assert hasattr(EventType, "STEP_RESULT"), "EventType.STEP_RESULT not found"

    print(f"[OK] Supported backtest event types: {event_types + ['step_action', 'step_result']}")


def test_publish_backtest_event():
    """Test publishing backtest event"""
    print("\n" + "=" * 60)
    print("Test 4: Publish backtest event")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    # Publish progress event
    session_id = "test_backtest_progress_event"
    progress_data = {
        "session_id": session_id,
        "status": "running",
        "current_step": 10,
        "total_steps": 100,
        "progress_percent": 10.0,
        "current_date": "2024-01-10",
    }

    event_bus.publish(session_id, "progress", progress_data)

    # Verify event was published
    events = event_bus.get_events(session_id, event_type="progress")
    assert len(events) > 0, "Progress event not published"

    event = events[-1]
    assert event.session_id == session_id
    assert event.data["current_step"] == 10

    print(f"[OK] Published progress event")
    print(f"  - Session: {event.session_id}")
    print(f"  - Step: {event.data['current_step']}")

    # Cleanup
    event_bus.clear_session(session_id)


def test_publish_backtest_step_action():
    """Test publishing backtest step action event"""
    print("\n" + "=" * 60)
    print("Test 5: Publish step action event")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    # Publish step action event
    session_id = "test_backtest_step_action"
    step_data = {
        "session_id": session_id,
        "step_id": 5,
        "action": 0.8,
        "reasoning": "Bullish trend detected",
    }

    event_bus.publish(session_id, "step_action", step_data)

    # Verify event was published
    events = event_bus.get_events(session_id, event_type="step_action")
    assert len(events) > 0, "Step action event not published"

    event = events[-1]
    assert event.session_id == session_id
    assert event.data["action"] == 0.8

    print(f"[OK] Published step_action event")
    print(f"  - Session: {event.session_id}")
    print(f"  - Action: {event.data['action']}")

    # Cleanup
    event_bus.clear_session(session_id)


def test_publish_backtest_completed():
    """Test publishing backtest completed event"""
    print("\n" + "=" * 60)
    print("Test 6: Publish backtest completed event")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    # Publish completed event
    session_id = "test_backtest_completed"
    completed_data = {
        "session_id": session_id,
        "status": "completed",
        "current_step": 100,
        "total_steps": 100,
        "progress_percent": 100.0,
        "metrics": {
            "total_return": 0.15,
            "sharpe_ratio": 1.2,
        }
    }

    event_bus.publish(session_id, "completed", completed_data)

    # Verify event was published
    events = event_bus.get_events(session_id, event_type="completed")
    assert len(events) > 0, "Completed event not published"

    event = events[-1]
    assert event.session_id == session_id
    assert event.data["status"] == "completed"

    print(f"[OK] Published completed event")

    # Cleanup
    event_bus.clear_session(session_id)


def test_sse_url_in_start_response():
    """Test start-async response contains SSE URL"""
    print("\n" + "=" * 60)
    print("Test 7: SSE URL in start response")
    print("=" * 60)

    import inspect
    from api.routes import backtest

    # Get start_async_backtest function source
    source = inspect.getsource(backtest.start_async_backtest)

    # Verify SSE URL is in response
    assert 'sse_url' in source, "SSE URL not included in response"

    print(f"[OK] start_async_backtest response contains sse_url field")


if __name__ == '__main__':
    print("=" * 60)
    print("Backtest SSE Integration Tests")
    print("=" * 60)

    test_backtest_stream_endpoint_exists()
    test_backtest_event_domain()
    test_backtest_event_types()
    test_publish_backtest_event()
    test_publish_backtest_step_action()
    test_publish_backtest_completed()
    test_sse_url_in_start_response()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
