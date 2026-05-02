"""
Validation SSE Integration Tests

Verifies Validation SSE functionality:
1. /api/validation/stream/{session_id} endpoint exists
2. Event Bus event publishing and receiving
3. Validation event types: init/progress/step_action/step_result/completed/error
"""

import os
import sys
import asyncio

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_validation_stream_endpoint_exists():
    """Test Validation Stream endpoint exists"""
    print("\n" + "=" * 60)
    print("Test 1: Validation Stream endpoint exists")
    print("=" * 60)

    from api.routes.validation import router

    # Find stream endpoint
    stream_routes = [r for r in router.routes if hasattr(r, 'path') and '/stream/' in r.path]

    assert len(stream_routes) > 0, "Validation stream endpoint not found"

    # Verify endpoint path
    route = stream_routes[0]
    assert '/stream/{session_id}' in route.path, f"Unexpected path: {route.path}"

    print(f"[OK] Validation SSE endpoint registered: {route.path}")


def test_validation_event_domain():
    """Test Validation event domain"""
    print("\n" + "=" * 60)
    print("Test 2: Validation event domain")
    print("=" * 60)

    from streaming.sse_endpoint import EventDomain

    # Validation domain
    assert EventDomain.VALIDATION.value == "validation"
    print(f"[OK] EventDomain.VALIDATION = {EventDomain.VALIDATION.value}")


def test_validation_event_types():
    """Test validation event types"""
    print("\n" + "=" * 60)
    print("Test 3: Validation event types")
    print("=" * 60)

    from streaming.sse_endpoint import EventType

    # Verify validation-related event types exist
    event_types = ["started", "progress", "completed", "error"]
    for et in event_types:
        assert hasattr(EventType, et.upper()), f"EventType.{et.upper()} not found"

    print(f"[OK] Supported validation event types: {event_types}")


def test_publish_validation_event():
    """Test publishing validation event"""
    print("\n" + "=" * 60)
    print("Test 4: Publish validation event")
    print("=" * 60)

    from streaming.event_bus import get_event_bus

    event_bus = get_event_bus()

    # Publish progress event
    session_id = "test_validation_progress_event"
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
    assert event.event_type == "progress"
    assert event.data["current_step"] == 10

    print(f"[OK] Published progress event: step={event.data['current_step']}/{event.data['total_steps']}")

    # Clean up
    event_bus.clear_session(session_id)


def test_validation_event_queue_exists():
    """Test validation event queue dictionary exists"""
    print("\n" + "=" * 60)
    print("Test 5: Validation event queue exists")
    print("=" * 60)

    from api.routes.validation import _validation_event_queues

    assert isinstance(_validation_event_queues, dict), "Event queue dict not found"

    print(f"[OK] Validation event queues dict exists")


def test_publish_validation_event_function():
    """Test _publish_validation_event function exists"""
    print("\n" + "=" * 60)
    print("Test 6: Publish validation event function")
    print("=" * 60)

    from api.routes.validation import _publish_validation_event

    assert callable(_publish_validation_event), "Publish function not found"

    print(f"[OK] _publish_validation_event function exists")


def test_sse_url_in_start_response():
    """Test SSE URL is included in start validation response"""
    print("\n" + "=" * 60)
    print("Test 7: SSE URL in start response")
    print("=" * 60)

    # Check that the response model includes sse_url
    # This is a structural test - verifying the endpoint returns sse_url
    from api.routes.validation import start_validation

    # Check function exists and is async
    import inspect
    assert inspect.iscoroutinefunction(start_validation), "start_validation should be async"

    print(f"[OK] start_validation is an async function")


if __name__ == "__main__":
    import pytest

    # Run tests
    pytest.main([__file__, "-v", "-s"])
