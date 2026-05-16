"""Tests for get_llm_config_dict custom system prompt behavior."""

from api.routes import llm_config as llm_config_routes


def test_get_llm_config_dict_uses_loaded_prompt_when_no_custom(monkeypatch):
    monkeypatch.setattr(
        llm_config_routes,
        "_load_profile",
        lambda profile_id: {
            "api_base_url": "https://profile.example/v1",
            "api_key": "profile-key",
            "model": "profile-model",
            "temperature": 0.2,
            "include_history_days": 45,
        },
    )
    monkeypatch.setattr(
        llm_config_routes, "_load_system_prompt", lambda profile_id=None: "profile prompt"
    )

    result = llm_config_routes.get_llm_config_dict(profile_id="profile-1")

    assert result["model"] == "profile-model"
    assert result["system_prompt"] == "profile prompt"


def test_get_llm_config_dict_custom_prompt_overrides(monkeypatch):
    monkeypatch.setattr(
        llm_config_routes,
        "_load_profile",
        lambda profile_id: {
            "api_base_url": "https://profile.example/v1",
            "api_key": "profile-key",
            "model": "profile-model",
            "temperature": 0.2,
            "include_history_days": 45,
        },
    )
    monkeypatch.setattr(
        llm_config_routes, "_load_system_prompt", lambda profile_id=None: "profile prompt"
    )

    result = llm_config_routes.get_llm_config_dict(
        profile_id="profile-1", custom_system_prompt="custom prompt"
    )

    assert result["system_prompt"] == "custom prompt"


def test_get_llm_config_dict_blank_custom_prompt_does_not_override(monkeypatch):
    monkeypatch.setattr(
        llm_config_routes,
        "_load_config",
        lambda: {
            "api_base_url": "https://legacy.example/v1",
            "api_key": "legacy-key",
            "model": "legacy-model",
            "temperature": 0.1,
            "include_history_days": 30,
        },
    )
    monkeypatch.setattr(
        llm_config_routes, "_load_system_prompt", lambda profile_id=None: "fallback prompt"
    )

    result = llm_config_routes.get_llm_config_dict(custom_system_prompt="   ")

    assert result["system_prompt"] == "fallback prompt"
