"""
Manual test to verify ETF 513130 download with allow_nav_fallback parameter.
"""
import requests
import json

BASE_URL = "http://localhost:8000/api"

# Test 1: Download without allow_nav_fallback (should fail with 422)
print("=" * 60)
print("Test 1: Download ETF 513130 WITHOUT allow_nav_fallback")
print("=" * 60)
response = requests.post(f"{BASE_URL}/data/stocks/download", json={
    "symbol": "513130",
    "start_date": "20200101",
    "end_date": "20260305",
    "adjust": "qfq",
    "allow_nav_fallback": False
})
print(f"Status: {response.status_code}")
print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")

# Test 2: Download with allow_nav_fallback (should succeed with warning)
print("\n" + "=" * 60)
print("Test 2: Download ETF 513130 WITH allow_nav_fallback=True")
print("=" * 60)
response = requests.post(f"{BASE_URL}/data/stocks/download", json={
    "symbol": "513130",
    "start_date": "20200101",
    "end_date": "20260305",
    "adjust": "qfq",
    "allow_nav_fallback": True
})
print(f"Status: {response.status_code}")
print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
