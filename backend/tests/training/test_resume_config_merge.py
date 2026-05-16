"""
Unit tests for resume config merge behavior.
"""

from api.routes.training import (
    TrainingRequest,
    _request_to_explicit_dict,
    _build_effective_resume_config,
)


def test_request_to_explicit_dict_empty_body_has_no_overrides():
    req = TrainingRequest()
    overrides = _request_to_explicit_dict(req)
    assert overrides == {}


def test_request_to_explicit_dict_only_contains_explicit_fields():
    req = TrainingRequest(episode_num=30000, lr_actor=0.0002)
    overrides = _request_to_explicit_dict(req)
    assert overrides.get("episode_num") == 30000
    assert overrides.get("lr_actor") == 0.0002
    assert "large_buffer_mode" not in overrides
    assert "buffer_size" not in overrides
    assert "mini_batch_size" not in overrides


def test_build_effective_resume_config_preserves_unspecified_large_buffer_fields():
    base = {
        "episode_num": 20000,
        "large_buffer_mode": True,
        "buffer_size": 4096,
        "mini_batch_size": 512,
    }
    overrides = {"episode_num": 25000}
    effective = _build_effective_resume_config(base, overrides)

    assert effective["episode_num"] == 25000
    assert effective["large_buffer_mode"] is True
    assert effective["buffer_size"] == 4096
    assert effective["mini_batch_size"] == 512


def test_build_effective_resume_config_deep_merges_return_prediction():
    base = {
        "return_prediction": {
            "enabled": True,
            "horizons": [1, 5, 10],
            "threshold_return": 0.05,
            "training_stage": "two_stage",
        }
    }
    overrides = {"return_prediction": {"threshold_return": 0.1}}
    effective = _build_effective_resume_config(base, overrides)

    assert effective["return_prediction"]["enabled"] is True
    assert effective["return_prediction"]["horizons"] == [1, 5, 10]
    assert effective["return_prediction"]["training_stage"] == "two_stage"
    assert effective["return_prediction"]["threshold_return"] == 0.1


def test_build_effective_resume_config_normalizes_stock_configs():
    base = {"stock_code": "600019", "stock_configs": []}
    overrides = {
        "stock_configs": [
            {"code": "300750", "dataset": "raw"},
            {"code": "", "dataset": "raw"},
            {"code": "601919"},
        ]
    }
    effective = _build_effective_resume_config(base, overrides)

    assert effective["stock_configs"] == [
        {"code": "300750", "dataset": "raw"},
        {"code": "601919", "dataset": "raw"},
    ]
