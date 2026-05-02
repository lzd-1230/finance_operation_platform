"""
Unit tests for JudgeLLMConfig configuration resolution.

Tests the profile loading and config merging functionality.
"""

import pytest
import sys
import os
import importlib.util

# Add backend to path
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _import_judge_llm_config():
    """
    Import JudgeLLMConfig directly from the module file
    to avoid triggering import chain issues.
    """
    models_path = os.path.join(backend_dir, "prompt_tuning", "models.py")
    spec = importlib.util.spec_from_file_location("prompt_tuning_models", models_path)
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    return models.JudgeLLMConfig


class TestJudgeLLMConfigResolution:
    """Tests for JudgeLLMConfig configuration resolution."""

    def test_resolve_config_with_profile_id(self):
        """Test resolving config with profile_id using profile_loader."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(profile_id="test-profile")

        def mock_profile_loader(profile_id):
            return {
                "api_base_url": "https://api.example.com/v1",
                "api_key": "test-key-123",
                "model": "gpt-4o",
                "temperature": 0.3,
                "include_history_days": 30,
            }

        resolved = config.resolve_to_dict(profile_loader=mock_profile_loader)

        assert resolved["api_base_url"] == "https://api.example.com/v1"
        assert resolved["api_key"] == "test-key-123"
        assert resolved["model"] == "gpt-4o"
        assert resolved["temperature"] == 0.3
        assert resolved["max_tokens"] == 262144
        assert resolved["profile_id"] == "test-profile"

    def test_resolve_config_with_inline_params(self):
        """Test resolving config with inline parameters."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(
            api_base_url="https://custom.api.com/v1",
            api_key="custom-key",
            model="claude-3-5-sonnet",
            temperature=0.5,
            max_tokens=16384,
        )

        resolved = config.resolve_to_dict(profile_loader=None)

        assert resolved["api_base_url"] == "https://custom.api.com/v1"
        assert resolved["api_key"] == "custom-key"
        assert resolved["model"] == "claude-3-5-sonnet"
        assert resolved["temperature"] == 0.5
        assert resolved["max_tokens"] == 16384

    def test_resolve_config_with_profile_and_inline_override(self):
        """Test that when profile_id is set, profile values are used (inline fields are ignored)."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(
            profile_id="test-profile",
            model="gpt-4o-turbo",  # This will be ignored since profile_id is set
            temperature=0.7,  # This will be ignored since profile_id is set
        )

        def mock_profile_loader(profile_id):
            return {
                "api_base_url": "https://api.example.com/v1",
                "api_key": "profile-key",
                "model": "gpt-4o",
                "temperature": 0.3,
                "include_history_days": 30,
            }

        resolved = config.resolve_to_dict(profile_loader=mock_profile_loader)

        # When profile_id is set, all values come from profile (inline fields are ignored)
        assert resolved["model"] == "gpt-4o"
        assert resolved["temperature"] == 0.3
        assert resolved["api_base_url"] == "https://api.example.com/v1"
        assert resolved["api_key"] == "profile-key"

    def test_resolve_config_no_profile_no_inline(self):
        """Test using defaults when no profile_id and no inline params."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig()

        resolved = config.resolve_to_dict(profile_loader=None)

        assert resolved["api_base_url"] == "https://api.openai.com/v1"
        assert resolved["api_key"] == ""
        assert resolved["model"] == "Qwen3-Coder-Next"
        assert resolved["temperature"] == 0.3
        assert resolved["max_tokens"] == 262144

    def test_resolve_config_preserves_api_key(self):
        """Test that when profile_id is set, profile api_key is used (inline is ignored)."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(
            profile_id="test-profile",
            api_key="inline-key",  # This will be ignored since profile_id is set
        )

        def mock_profile_loader(profile_id):
            return {
                "api_base_url": "https://api.example.com/v1",
                "api_key": "profile-key",
                "model": "gpt-4o",
                "temperature": 0.3,
                "include_history_days": 30,
            }

        resolved = config.resolve_to_dict(profile_loader=mock_profile_loader)

        # When profile_id is set, profile api_key is used (inline is ignored)
        assert resolved["api_key"] == "profile-key"

    def test_resolve_config_with_none_profile_loader(self):
        """Test that None profile_loader returns inline values."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(
            api_base_url="https://custom.api.com",
            api_key="my-key",
            model="deepseek-chat",
        )

        resolved = config.resolve_to_dict(profile_loader=None)

        assert resolved["api_base_url"] == "https://custom.api.com"
        assert resolved["api_key"] == "my-key"
        assert resolved["model"] == "deepseek-chat"

    def test_resolve_config_with_empty_profile(self):
        """Test handling when profile_loader returns None - uses defaults."""
        JudgeLLMConfig = _import_judge_llm_config()
        config = JudgeLLMConfig(
            profile_id="nonexistent-profile",
            model="fallback-model",  # This will be ignored since profile_id is set
        )

        def mock_profile_loader(profile_id):
            # Profile not found
            return None

        resolved = config.resolve_to_dict(profile_loader=mock_profile_loader)

        # When profile_id is set but profile not found, uses defaults
        # (inline fields are ignored when profile_id is set)
        assert resolved["model"] == "Qwen3-Coder-Next"  # Default model
        assert resolved["api_base_url"] == "https://api.openai.com/v1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
