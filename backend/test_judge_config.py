"""
Test script to verify judge config resolution.
"""
import os
import sys
import json

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.routes.llm_config import resolve_judge_config, _load_profile

def test_profile_loading():
    """Test that vllm-judge profile is loaded correctly."""
    print("=" * 60)
    print("TEST: Profile Loading")
    print("=" * 60)

    profile_id = "vllm-judge"
    print(f"\n1. Loading profile '{profile_id}'...")

    profile = _load_profile(profile_id)
    if profile:
        print(f"   Profile loaded successfully!")
        print(f"   Profile keys: {list(profile.keys())}")
        print(f"   Model: '{profile.get('model', 'NOT FOUND')}'")
        print(f"   API Base URL: '{profile.get('api_base_url', 'NOT FOUND')}'")
    else:
        print(f"   ERROR: Profile not found!")
        return False

    return True

def test_resolve_judge_config():
    """Test that resolve_judge_config produces correct config."""
    print("\n" + "=" * 60)
    print("TEST: resolve_judge_config")
    print("=" * 60)

    # Test with profile_id only
    judge_config_input = {
        "profile_id": "vllm-judge",
    }

    print(f"\n2. Input config: {judge_config_input}")

    resolved = resolve_judge_config(judge_config_input)
    print(f"\n3. Resolved config:")
    for key, value in resolved.items():
        if key == "api_key":
            print(f"   {key}: {'*' * len(value) if value else '(empty)'}")
        else:
            print(f"   {key}: {value}")

    # Check model
    if resolved.get("model") == "Qwen3-Coder-Next":
        print(f"\n   ✓ Model is correct: {resolved.get('model')}")
        return True
    else:
        print(f"\n   ✗ Model is WRONG! Expected 'Qwen3-Coder-Next', got '{resolved.get('model')}'")
        return False

def test_simple_config():
    """Test SimpleConfig creation in orchestrator."""
    print("\n" + "=" * 60)
    print("TEST: SimpleConfig (Orchestrator)")
    print("=" * 60)

    judge_config_input = {
        "profile_id": "vllm-judge",
    }

    resolved = resolve_judge_config(judge_config_input)

    # Simulate SimpleConfig creation
    class SimpleConfig:
        def __init__(self, config_dict):
            print(f"\n4. SimpleConfig.__init__ received:")
            print(f"   config_dict keys: {list(config_dict.keys())}")
            print(f"   config_dict['model']: '{config_dict.get('model', 'MISSING')}'")

            self.profile_id = config_dict.get("profile_id")
            self.api_base_url = config_dict.get("api_base_url", "")
            self.api_key = config_dict.get("api_key", "")

            raw_model = config_dict.get("model")
            self.model = raw_model if raw_model else "gpt-4o"

            print(f"\n5. SimpleConfig attributes:")
            print(f"   self.model: '{self.model}'")

    simple_config = SimpleConfig(resolved)

    if simple_config.model == "Qwen3-Coder-Next":
        print(f"\n   ✓ SimpleConfig.model is correct!")
        return True
    else:
        print(f"\n   ✗ SimpleConfig.model is WRONG! Expected 'Qwen3-Coder-Next', got '{simple_config.model}'")
        return False

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("JUDGE CONFIGURATION DEBUG TEST")
    print("=" * 60)

    results = []

    results.append(("Profile Loading", test_profile_loading()))
    results.append(("resolve_judge_config", test_resolve_judge_config()))
    results.append(("SimpleConfig", test_simple_config()))

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        symbol = "✓" if passed else "✗"
        print(f"{symbol} {name}: {status}")

    all_passed = all(passed for _, passed in results)
    print("\n" + ("=" * 60))
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED - CHECK LOGS ABOVE")
    print("=" * 60)
