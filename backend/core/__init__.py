"""Core package exports.

Expose commonly used symbols while avoiding eager imports of optional heavy
dependencies (e.g. torch-backed uncertainty components) at package import time.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "SystemConfig",
    "TrainingConfig",
    "ModelConfig",
    "EnvConfig",
    "UncertaintyConfig",
    "UncertaintyEstimator",
    "create_uncertainty_estimator",
]


def __getattr__(name: str) -> Any:
    if name in {"SystemConfig", "TrainingConfig", "ModelConfig", "EnvConfig"}:
        from .config import EnvConfig, ModelConfig, SystemConfig, TrainingConfig

        mapping = {
            "SystemConfig": SystemConfig,
            "TrainingConfig": TrainingConfig,
            "ModelConfig": ModelConfig,
            "EnvConfig": EnvConfig,
        }
        return mapping[name]

    if name in {
        "UncertaintyConfig",
        "UncertaintyEstimator",
        "create_uncertainty_estimator",
    }:
        from .uncertainty import (
            UncertaintyConfig,
            UncertaintyEstimator,
            create_uncertainty_estimator,
        )

        mapping = {
            "UncertaintyConfig": UncertaintyConfig,
            "UncertaintyEstimator": UncertaintyEstimator,
            "create_uncertainty_estimator": create_uncertainty_estimator,
        }
        return mapping[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
