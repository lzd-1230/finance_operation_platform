"""Small normalization helpers shared by PPO trainers."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch


class RunningMeanStd:
    """Online mean/variance tracker for scalar return targets."""

    def __init__(self, epsilon: float = 1e-8):
        self.mean = 0.0
        self.var = 1.0
        self.count = 0.0
        self.epsilon = float(epsilon)

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, self.epsilon)))

    def update(self, values: Any) -> None:
        arr = self._to_numpy(values)
        if arr.size == 0:
            return

        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)

        if self.count <= 0:
            self.mean = batch_mean
            self.var = max(batch_var, self.epsilon)
            self.count = batch_count
            return

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * self.count * batch_count / total_count

        self.mean = self.mean + delta * batch_count / total_count
        self.var = max(m2 / total_count, self.epsilon)
        self.count = total_count

    def normalize_tensor(
        self,
        values: torch.Tensor,
        mode: str = "std",
        clip: float = 10.0,
    ) -> torch.Tensor:
        mode = str(mode or "std").lower()
        std = max(self.std, self.epsilon)
        if mode == "zscore":
            normalized = (values - float(self.mean)) / std
        elif mode == "std":
            normalized = values / std
        else:
            normalized = values

        if clip and clip > 0:
            normalized = torch.clamp(normalized, -float(clip), float(clip))
        return normalized

    def state_dict(self) -> Dict[str, float]:
        return {
            "mean": float(self.mean),
            "var": float(self.var),
            "count": float(self.count),
            "epsilon": float(self.epsilon),
        }

    def load_state_dict(self, state: Dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        self.mean = float(state.get("mean", 0.0))
        self.var = max(float(state.get("var", 1.0)), self.epsilon)
        self.count = max(float(state.get("count", 0.0)), 0.0)
        self.epsilon = float(state.get("epsilon", self.epsilon))

    @staticmethod
    def _to_numpy(values: Any) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().float().numpy()
        arr = np.asarray(values, dtype=np.float64)
        return arr[np.isfinite(arr)]


def normalize_returns_for_value_loss(
    returns: torch.Tensor,
    *,
    enabled: bool,
    rms: RunningMeanStd,
    mode: str = "std",
    clip: float = 10.0,
    update: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Normalize cumulative returns before they are used as critic targets."""

    raw = returns.float().reshape(-1)
    if update:
        rms.update(raw)

    raw_std = float(raw.detach().std(unbiased=False).item()) if raw.numel() > 1 else 0.0
    stats = {
        "return_norm_enabled": 1.0 if enabled else 0.0,
        "return_rms_mean": float(rms.mean),
        "return_rms_std": float(rms.std),
        "return_rms_count": float(rms.count),
        "raw_return_mean": float(raw.detach().mean().item()) if raw.numel() else 0.0,
        "raw_return_std": raw_std,
    }

    if not enabled:
        return raw, stats
    return rms.normalize_tensor(raw, mode=mode, clip=clip), stats
