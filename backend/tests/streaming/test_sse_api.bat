@echo off
echo Testing SSE Streaming Module E2E
echo ==================================

echo.
echo Test 1: Health Check
curl -s http://localhost:8000/api/health
echo.

echo.
echo Test 2: List Sessions
curl -s http://localhost:8000/api/sse/sessions
echo.

echo.
echo Test 3: Publish Event
curl -s -X POST http://localhost:8000/api/sse/publish -H "Content-Type: application/json" -d "{\"session_id\":\"test-001\",\"event_type\":\"progress\",\"payload\":{\"step\":1},\"domain\":\"test\"}"
echo.

echo.
echo Test 4: Get Events
curl -s http://localhost:8000/api/sse/events/test-001
echo.

echo.
echo ==================================
echo All tests completed
