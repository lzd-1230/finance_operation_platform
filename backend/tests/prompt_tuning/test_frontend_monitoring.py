"""
Test Prompt Tuning frontend with Playwright.

This script monitors the Prompt Tuning page to debug judge function call issues.
"""

import time
import json
from playwright.sync_api import sync_playwright

def test_prompt_tuning_frontend():
    """Test prompt tuning page and monitor judge function calls."""

    with sync_playwright() as p:
        # Launch browser (headless=False for debugging)
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()

        # Collect console logs
        console_messages = []
        page.on("console", lambda msg: console_messages.append({
            "type": msg.type,
            "text": msg.text,
        }))

        # Collect WebSocket messages
        ws_messages = []

        def handle_websocket(ws):
            print(f"[WS] WebSocket connected: {ws.url}")

            def on_message(msg):
                try:
                    data = json.loads(msg)
                    ws_messages.append(data)
                    print(f"[WS] Received: {data.get('type', 'unknown')}")

                    # Log judge tool calls
                    if data.get('type') == 'judge_tool_call':
                        print(f"\n[Judge Tool Call]")
                        print(f"  Tool: {data.get('tool')}")
                        print(f"  Round: {data.get('round')}")
                        print(f"  Arguments: {json.dumps(data.get('arguments', {}), indent=2)}")

                    elif data.get('type') == 'judge_tool_calls_complete':
                        print(f"\n[Judge Tool Calls Complete]")
                        print(f"  Total calls: {data.get('total_calls')}")

                    elif data.get('type') == 'judging':
                        print(f"\n[Judging] Round {data.get('round')}")

                    elif data.get('type') == 'judge_result':
                        print(f"\n[Judge Result]")
                        print(f"  Round: {data.get('round')}")
                        print(f"  New prompt length: {data.get('new_prompt_length')}")

                except json.JSONDecodeError:
                    pass

            ws.on("framesreceived", on_message)

        page.on("websocket", handle_websocket)

        print("=" * 80)
        print("Navigating to Prompt Tuning page...")
        print("=" * 80)

        # Navigate to prompt tuning page
        page.goto('http://localhost:5000/prompt-tuning')
        page.wait_for_load_state('networkidle')

        print("\n[1] Page loaded, taking screenshot...")
        page.screenshot(path='/tmp/prompt_tuning_page.png', full_page=True)

        # Check if there's an active tuning session
        print("\n[2] Checking for active sessions...")

        try:
            # Look for session list or create button
            session_cards = page.locator('.session-card, .tuning-session').all()
            print(f"Found {len(session_cards)} session cards")

            if len(session_cards) > 0:
                print("\n[3] Found existing session, clicking to view...")
                session_cards[0].click()
                time.sleep(2)

                # Take screenshot of session detail
                page.screenshot(path='/tmp/session_detail.png', full_page=True)
                print("Screenshot saved: /tmp/session_detail.png")

                # Wait for judge activity
                print("\n[4] Monitoring for judge activity...")
                print("Waiting up to 60 seconds for judge events...")
                time.sleep(60)

            else:
                print("\n[3] No active sessions found")
                print("Looking for 'Create Session' button...")

                create_btn = page.locator('button:has-text("创建"), button:has-text("Create")')
                if create_btn.count() > 0:
                    print("Found create button, but skipping creation in this test")
                else:
                    print("Create button not found")

        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

        print("\n" + "=" * 80)
        print("Test Complete")
        print("=" * 80)

        # Print summary
        print(f"\nConsole messages: {len(console_messages)}")
        print(f"WebSocket messages: {len(ws_messages)}")

        # Print console errors
        errors = [m for m in console_messages if m['type'] == 'error']
        if errors:
            print(f"\nConsole errors ({len(errors)}):")
            for err in errors:
                print(f"  - {err['text']}")

        # Print WebSocket message types
        if ws_messages:
            print(f"\nWebSocket message types:")
            types = {}
            for msg in ws_messages:
                msg_type = msg.get('type', 'unknown')
                types[msg_type] = types.get(msg_type, 0) + 1
            for msg_type, count in sorted(types.items()):
                print(f"  - {msg_type}: {count}")

        # Keep browser open for manual inspection
        print("\nPress Ctrl+C to close browser...")
        try:
            time.sleep(300)  # Wait 5 minutes
        except KeyboardInterrupt:
            print("\nClosing browser...")

        browser.close()


if __name__ == "__main__":
    test_prompt_tuning_frontend()
