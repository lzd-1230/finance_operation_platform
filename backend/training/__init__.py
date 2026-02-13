"""Training package exports with lazy loading."""

from __future__ import annotations

from typing import Any

__all__ = [
    "TrainingManager",
    "TrainingSession",
    "TrainingCallback",
    "LoggingCallback",
    "WebSocketCallback",
]


def __getattr__(name: str) -> Any:
    if name in {"TrainingManager", "TrainingSession"}:
        from .trainer import TrainingManager, TrainingSession

        return {
            "TrainingManager": TrainingManager,
            "TrainingSession": TrainingSession,
        }[name]

    if name in {"TrainingCallback", "LoggingCallback", "WebSocketCallback"}:
        from .callbacks import LoggingCallback, TrainingCallback, WebSocketCallback

        return {
            "TrainingCallback": TrainingCallback,
            "LoggingCallback": LoggingCallback,
            "WebSocketCallback": WebSocketCallback,
        }[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
