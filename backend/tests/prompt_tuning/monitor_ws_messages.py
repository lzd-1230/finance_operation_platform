"""
Real-time WebSocket monitoring for Prompt Tuning Judge Function Call.

This script uses Playwright to:
1. Navigate to Prompt Tuning page
2. Create a new tuning session
3. Monitor all WebSocket messages in real-time
4. Capture judge tool call events
"""

import json
import time
import sys
import os
from datetime import datetime
from playwright.sync_api import sync_playwright

# Configuration
BACKEND_URL = "http://localhost:8000"
FRONTEND_URL = "http://localhost:5000"
TUNING_ENDPOINT = f"{BACKEND_URL}/api/tuning"

def log_message(msg_type, data):
    """Log message with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"\n[{timestamp}] {msg_type}")
    if msg_type in ["JUDGE_TOOL_CALL", "JUDGE_TOOL_COMPLETE", "JUDGE_RESULT"]:
        print(f"  {json.dumps(data, ensure_ascii=False, indent=2)}")
    else:
        print(f"  {data}")


def main():
    print("=" * 80)
    print("Prompt Tuning Judge Function Call - Real-time Monitor")
    print("=" * 80)

    with sync_playwright() as p:
        # Launch browser
        browser = p.chromium.launch(headless=False, devtools=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080}
        )
        page = context.new_page()

        # Collect all WebSocket messages
        ws_messages = []
        judge_tool_calls = []
        session_id = None

        def handle_websocket(ws):
            print(f"\n[WS] WebSocket connected: {ws.url}")

            def on_message(msg):
                try:
                    data = json.loads(msg)
                    ws_messages.append(data)

                    msg_type = data.get("type", "unknown")
                    session_id_match = data.get("session_id") == session_id if session_id else True

                    # Capture judge tool calls
                    if msg_type == "judge_tool_call" and session_id_match:
                        tool_info = {
                            "tool": data.get("tool"),
                            "arguments": data.get("arguments"),
                            "timestamp": datetime.now().isoformat()
                        }
                        judge_tool_calls.append(tool_info)
                        log_message("JUDGE_TOOL_CALL", tool_info)

                    elif msg_type == "judge_tool_calls_complete" and session_id_match:
                        log_message("JUDGE_TOOLS_COMPLETE", {
                            "total_calls": data.get("total_calls"),
                            "round": data.get("round")
                        })

                    elif msg_type == "judging" and session_id_match:
                        log_message("JUDGING", f"Round {data.get('round')}")

                    elif msg_type == "judge_result" and session_id_match:
                        log_message("JUDGE_RESULT", {
                            "round": data.get("round"),
                            "new_prompt_length": data.get("new_prompt_length"),
                            "has_analysis": bool(data.get("analysis"))
                        })

                    elif msg_type == "status":
                        status = data.get("status")
                        if status == "running":
                            session_id = data.get("session_id")
                            log_message("SESSION_STARTED", f"Session: {session_id[:20]}...")

                except json.JSONDecodeError:
                    pass

            ws.on("framesreceived", on_message)

        page.on("websocket", handle_websocket)

        # Navigate to Prompt Tuning page
        print(f"\n[1] Navigating to {FRONTEND_URL}/prompt-tuning...")
        page.goto(f"{FRONTEND_URL}/prompt-tuning")
        page.wait_for_load_state("networkidle")

        # Wait for user to manually start a tuning session
        print("\n" + "=" * 80)
        print("INSTRUCTIONS:")
        print("1. A browser window has opened with DevTools")
        print("2. Navigate to the Prompt Tuning page")
        print("3. Create or start a tuning session")
        print("4. This script will monitor all WebSocket messages")
        print("5. Press Ctrl+C in this terminal to stop")
        print("=" * 80)

        # Keep script running and monitoring
        try:
            while True:
                time.sleep(1)

                # Print periodic summary
                if len(ws_messages) > 0 and len(ws_messages) % 10 == 0:
                    print(f"\n--- Summary: {len(ws_messages)} messages, {len(judge_tool_calls)} tool calls ---")

        except KeyboardInterrupt:
            print("\n\n" + "=" * 80)
            print("MONITORING COMPLETE")
            print("=" * 80)

            # Print summary
            print(f"\nTotal WebSocket messages: {len(ws_messages)}")
            print(f"Total judge tool calls: {len(judge_tool_calls)}")

            if judge_tool_calls:
                print("\nJudge Tool Calls:")
                for i, tc in enumerate(judge_tool_calls, 1):
                    print(f"  {i}. {tc['tool']}")
                    print(f"     Args: {json.dumps(tc['arguments'], ensure_ascii=False)}")

            # Check for errors
            errors = [m for m in ws_messages if m.get("type") == "error"]
            if errors:
                print(f"\nErrors found: {len(errors)}")
                for err in errors[:5]:
                    print(f"  - {err}")

        browser.close()


if __name__ == "__main__":
    main()
