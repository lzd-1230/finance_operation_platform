"""
Test script to verify Judge LLM config is correctly loaded and initialized.

This test verifies the fix for the issue where judge_config was not properly
passed to JudgeLLMClient, resulting in empty API configuration.
"""

import os
import sys

# Add backend to path
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

# Add project root to path
project_root = os.path.dirname(backend_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def test_judge_config_resolution():
    """Test that judge_config is properly resolved from profile_id."""
    from backend.api.routes.llm_config import resolve_judge_config, _load_profile

    # Load vllm-judge profile
    profile = _load_profile("vllm-judge")
    print(f"[Test] vllm-judge profile loaded: {profile is not None}")
    if profile:
        print(f"[Test] Profile: id={profile.get('id')}, name={profile.get('name')}")
        print(f"[Test] API Base URL: {profile.get('api_base_url')}")
        print(f"[Test] Model: {profile.get('model')}")
        print(f"[Test] Has API Key: {bool(profile.get('api_key'))}")

    # Test resolve_judge_config
    judge_config_input = {"profile_id": "vllm-judge"}
    resolved = resolve_judge_config(judge_config_input)
    print(f"\n[Test] Resolved config:")
    print(f"[Test]   api_base_url: {resolved.get('api_base_url')}")
    print(f"[Test]   model: {resolved.get('model')}")
    print(f"[Test]   temperature: {resolved.get('temperature')}")
    print(f"[Test]   max_tokens: {resolved.get('max_tokens')}")
    print(f"[Test]   has_api_key: {bool(resolved.get('api_key'))}")

    # Verify critical fields
    assert resolved.get("api_base_url"), "api_base_url should not be empty"
    assert resolved.get("model"), "model should not be empty"
    assert resolved.get("api_key"), "api_key should not be empty"

    print("\n[Test] Configuration resolution: PASSED")


def test_judge_client_initialization():
    """Test that JudgeLLMClient can be initialized with resolved config."""
    from backend.api.routes.llm_config import resolve_judge_config
    from backend.prompt_tuning.judge import JudgeLLMClient

    # Resolve config
    judge_config_input = {"profile_id": "vllm-judge"}
    resolved_config = resolve_judge_config(judge_config_input)

    # Create SimpleConfig wrapper (same as in orchestrator.py)
    class SimpleConfig:
        def __init__(self, config_dict):
            self.profile_id = config_dict.get("profile_id")
            self.api_base_url = config_dict.get("api_base_url", "")
            self.api_key = config_dict.get("api_key", "")
            self.model = config_dict.get("model", "gpt-4o")
            self.temperature = config_dict.get("temperature", 0.3)
            self.max_tokens = config_dict.get("max_tokens", 8192)

        def resolve_to_dict(self, profile_loader=None):
            return self._config_dict

        @property
        def _config_dict(self):
            return {
                "profile_id": self.profile_id,
                "api_base_url": self.api_base_url,
                "api_key": self.api_key,
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }

    simple_config = SimpleConfig(resolved_config)

    # Initialize client
    print("\n[Test] Initializing JudgeLLMClient...")
    client = JudgeLLMClient(simple_config)

    print(f"[Test] Client initialized:")
    print(f"[Test]   api_base_url: {client.api_base_url}")
    print(f"[Test]   model: {client.model}")
    print(f"[Test]   temperature: {client.temperature}")
    print(f"[Test]   max_tokens: {client.max_tokens}")
    print(f"[Test]   has_api_key: {bool(client.api_key)}")

    # Verify client has correct config
    assert client.api_base_url == resolved_config.get("api_base_url")
    assert client.model == resolved_config.get("model")
    assert client.api_key == resolved_config.get("api_key")

    print("\n[Test] JudgeLLMClient initialization: PASSED")


def test_openai_client_creation():
    """Test that OpenAI client can be created with the config."""
    from backend.api.routes.llm_config import resolve_judge_config
    from backend.prompt_tuning.judge import JudgeLLMClient

    # Resolve config
    judge_config_input = {"profile_id": "vllm-judge"}
    resolved_config = resolve_judge_config(judge_config_input)

    class SimpleConfig:
        def __init__(self, config_dict):
            self.profile_id = config_dict.get("profile_id")
            self.api_base_url = config_dict.get("api_base_url", "")
            self.api_key = config_dict.get("api_key", "")
            self.model = config_dict.get("model", "gpt-4o")
            self.temperature = config_dict.get("temperature", 0.3)
            self.max_tokens = config_dict.get("max_tokens", 8192)

        def resolve_to_dict(self, profile_loader=None):
            return self._config_dict

        @property
        def _config_dict(self):
            return {
                "profile_id": self.profile_id,
                "api_base_url": self.api_base_url,
                "api_key": self.api_key,
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }

    simple_config = SimpleConfig(resolved_config)
    client = JudgeLLMClient(simple_config)

    # Get OpenAI client
    print("\n[Test] Creating OpenAI client...")
    openai_client = client._get_client()
    print(f"[Test] OpenAI client created: {openai_client is not None}")
    print(f"[Test] Base URL: {openai_client.base_url}")

    assert openai_client is not None
    # Note: OpenAI client base_url is a URL object
    actual_base_str = str(openai_client.base_url).rstrip("/")
    expected_base = resolved_config.get("api_base_url", "").rstrip("/")
    assert actual_base_str == expected_base, f"Base URL mismatch: {actual_base_str} != {expected_base}"

    print("\n[Test] OpenAI client creation: PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("Judge LLM Config Fix Verification Test")
    print("=" * 60)

    try:
        test_judge_config_resolution()
        test_judge_client_initialization()
        test_openai_client_creation()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
    except AssertionError as e:
        print(f"\n[TEST FAILED] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
