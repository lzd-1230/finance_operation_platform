"""
Unit tests for resolve_judge_config function.

Tests the unified config resolution for Judge LLM across profiles.
"""

import pytest
import sys
import os
import importlib.util

# Add backend to path
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, backend_dir)


def _import_resolve_judge_config():
    """
    Import resolve_judge_config function directly from the module file
    to avoid triggering api.main import chain.
    """
    llm_config_path = os.path.join(backend_dir, "api", "routes", "llm_config.py")
    spec = importlib.util.spec_from_file_location("llm_config_module", llm_config_path)
    llm_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(llm_config)
    return llm_config.resolve_judge_config


class TestResolveJudgeConfig:
    """Tests for resolve_judge_config function."""

    def test_resolve_judge_config_without_profile(self):
        """Test resolve_judge_config without profile_id."""
        resolve_judge_config = _import_resolve_judge_config()

        judge_config = {
            "model": "custom-model",
            "temperature": 0.5,
            "max_tokens": 4096,
        }
        resolved = resolve_judge_config(judge_config)

        assert resolved["api_base_url"] == "https://api.openai.com/v1"
        assert resolved["api_key"] == ""
        assert resolved["model"] == "custom-model"
        assert resolved["temperature"] == 0.5
        assert resolved["max_tokens"] == 4096

    def test_resolve_judge_config_with_all_inline_params(self):
        """Test resolve_judge_config with all inline parameters."""
        resolve_judge_config = _import_resolve_judge_config()

        judge_config = {
            "api_base_url": "https://custom.api.com/v1",
            "api_key": "my-key",
            "model": "deepseek-chat",
            "temperature": 0.7,
            "max_tokens": 16384,
        }
        resolved = resolve_judge_config(judge_config)

        assert resolved["api_base_url"] == "https://custom.api.com/v1"
        assert resolved["api_key"] == "my-key"
        assert resolved["model"] == "deepseek-chat"
        assert resolved["temperature"] == 0.7
        assert resolved["max_tokens"] == 16384

    def test_resolve_judge_config_default_values(self):
        """Test resolve_judge_config with minimal config."""
        resolve_judge_config = _import_resolve_judge_config()

        judge_config = {}
        resolved = resolve_judge_config(judge_config)

        assert resolved["api_base_url"] == "https://api.openai.com/v1"
        assert resolved["api_key"] == ""
        assert resolved["model"] == "Qwen3-Coder-Next"
        assert resolved["temperature"] == 0.3
        assert resolved["max_tokens"] == 262144
        assert "profile_id" not in resolved

    def test_resolve_judge_config_with_model_only(self):
        """Test resolve_judge_config with only model specified."""
        resolve_judge_config = _import_resolve_judge_config()

        judge_config = {"model": "claude-3-5-sonnet"}
        resolved = resolve_judge_config(judge_config)

        assert resolved["api_base_url"] == "https://api.openai.com/v1"
        assert resolved["api_key"] == ""
        assert resolved["model"] == "claude-3-5-sonnet"
        assert resolved["temperature"] == 0.3
        assert resolved["max_tokens"] == 262144


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
