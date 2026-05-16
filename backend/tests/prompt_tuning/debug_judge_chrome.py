"""
Chrome DevTools Debug Script for Prompt Tuning Judge Function Call.

This script opens Chrome with debugging enabled and monitors WebSocket messages.
"""

import json
import time
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    print("=" * 80)
    print("Chrome DevTools Debug for Prompt Tuning Judge Function Call")
    print("=" * 80)

    print("\n[Step 1] Starting backend server...")
    print("  Run: cd backend && python -m uvicorn api.main:app --reload --port 8000")

    print("\n[Step 2] Starting frontend server...")
    print("  Run: cd frontend && npm run dev")

    print("\n[Step 3] Opening Chrome with debugging...")
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    debug_port = 9222
    user_data_dir = os.path.join(os.environ['LOCALAPPDATA'], 'Google', 'Chrome', 'DebugProfile')

    if os.path.exists(chrome_path):
        cmd = f'"{chrome_path}" --remote-debugging-port={debug_port} --user-data-dir="{user_data_dir}" --no-first-run "http://localhost:5000/prompt-tuning"'
        print(f"  Command: {cmd}")
        os.system(cmd)
    else:
        print(f"  Chrome not found at: {chrome_path}")
        print("  Please manually open Chrome and navigate to http://localhost:5000/prompt-tuning")
        print("  Then open DevTools (F12) and go to Network tab")

    print("\n[Step 4] To debug WebSocket messages:")
    print("  1. Open Chrome DevTools (F12)")
    print("  2. Go to Network tab")
    print("  3. Filter by 'ws' or 'SSE'")
    print("  4. Look for WS connections to '/api/tuning/ws/'")
    print("  5. Click on the WS connection and check 'Messages' tab")

    print("\n[Step 5] Key WebSocket message types to monitor:")
    print("  - 'judge_tool_call': When judge calls a tool")
    print("  - 'judge_tool_calls_complete': When all tools completed")
    print("  - 'judging': When judge analysis starts")
    print("  - 'judge_result': When judge returns result")

    print("\n[Step 6] If function call is failing, check:")
    print("  - Console errors (red messages)")
    print("  - Network tab for API errors")
    print("  - Backend logs in terminal")

    print("\n" + "=" * 80)
    print("Debug session ready!")
    print("=" * 80)


if __name__ == "__main__":
    main()
