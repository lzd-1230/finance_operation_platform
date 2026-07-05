"""Shared return-prediction target builders."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


TRICLASS_TARGET_MODES = {"event_triclass", "threshold_triclass", "pivot_event_triclass"}


def _first_positive_horizon(horizons: Sequence[int]) -> int:
    positive = [int(h) for h in horizons if int(h) > 0]
    if positive:
        return positive[0]
    return abs(int(horizons[0])) if horizons else 0


def compute_pivot_event_triclass_targets(
    closes: Sequence[float],
    base_idx: int,
    horizons: Sequence[int],
    threshold_return: float,
    *,
    pivot_tolerance: float = 0.03,
    event_radius: int = 3,
    event_merge_gap: int | None = None,
    lookback: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label one index from the sparse turning-point event series.

    The label describes whether ``base_idx`` is near a local high before a
    large future drawdown, or near a local low before a large future rally.
    Tail rows without enough future data are masked out instead of being
    interpreted as down.
    """
    targets_series, masks_series = compute_pivot_event_triclass_series(
        closes,
        horizons,
        threshold_return,
        pivot_tolerance=pivot_tolerance,
        event_radius=event_radius,
        event_merge_gap=event_merge_gap,
        lookback=lookback,
    )
    if base_idx < 0 or base_idx >= len(targets_series):
        return np.zeros((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32)
    return targets_series[base_idx].copy(), masks_series[base_idx].copy()


def compute_pivot_event_triclass_series(
    closes: Sequence[float],
    horizons: Sequence[int],
    threshold_return: float,
    *,
    pivot_tolerance: float = 0.03,
    event_radius: int = 3,
    event_merge_gap: int | None = None,
    lookback: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build sparse down/neutral/up labels for a full close-price sequence."""
    prices = np.asarray(closes, dtype=np.float64)
    targets = np.zeros((prices.size, 3), dtype=np.float32)
    masks = np.zeros((prices.size, 3), dtype=np.float32)

    if prices.size == 0:
        return targets, masks

    horizon = _first_positive_horizon(horizons)
    if horizon <= 0:
        return targets, masks

    threshold = min(max(float(threshold_return), 0.0), 0.95)
    log_up_threshold = float(np.log(1.0 + threshold))
    log_down_threshold = float(np.log(1.0 - threshold))
    radius = max(0, int(event_radius))
    merge_gap = max(0, int(event_merge_gap if event_merge_gap is not None else horizon // 3))
    local_lookback = max(1, int(lookback if lookback is not None else min(40, horizon)))
    tolerance = min(max(float(pivot_tolerance), 0.0), 0.50)

    down_candidates = np.zeros(prices.size, dtype=bool)
    up_candidates = np.zeros(prices.size, dtype=bool)
    down_scores = np.zeros(prices.size, dtype=np.float64)
    up_scores = np.zeros(prices.size, dtype=np.float64)

    last_valid_idx = prices.size - horizon
    for idx in range(0, max(0, last_valid_idx)):
        current = float(prices[idx])
        if current <= 0.0 or not np.isfinite(current):
            continue

        past = prices[max(0, idx - local_lookback):idx + 1]
        future = prices[idx + 1:idx + horizon + 1]
        if past.size == 0 or future.size < horizon:
            continue
        if np.any(~np.isfinite(future)) or np.any(future <= 0.0):
            continue

        near_high = current >= float(np.nanmax(past)) * (1.0 - tolerance)
        near_low = current <= float(np.nanmin(past)) * (1.0 + tolerance)
        future_min = float(np.nanmin(future))
        future_max = float(np.nanmax(future))
        log_drawdown = float(np.log(future_min / current))
        log_rally = float(np.log(future_max / current))

        if near_high and log_drawdown <= log_down_threshold:
            down_candidates[idx] = True
            down_scores[idx] = abs(log_drawdown / log_down_threshold)
        if near_low and log_rally >= log_up_threshold:
            up_candidates[idx] = True
            up_scores[idx] = abs(log_rally / log_up_threshold)

    def mark_events(candidates: np.ndarray, scores: np.ndarray, cls_idx: int, choose_peak: bool) -> None:
        start = None
        last_active = None
        for idx in range(prices.size + 1):
            active = idx < prices.size and bool(candidates[idx])
            if active and start is None:
                start = idx
                last_active = idx
                continue
            if active:
                last_active = idx
                continue
            if start is None:
                continue
            if idx < prices.size and last_active is not None and idx - last_active <= merge_gap:
                continue

            end = int(last_active if last_active is not None else idx - 1)
            segment = np.arange(start, end + 1)
            if segment.size == 0:
                start = None
                continue
            if choose_peak:
                center = int(segment[np.argmax(prices[segment])])
            else:
                center = int(segment[np.argmin(prices[segment])])
            if scores[center] <= 0.0:
                center = int(segment[np.argmax(scores[segment])])
            left = max(0, center - radius)
            right = min(prices.size - horizon, center + radius + 1)
            targets[left:right] = 0.0
            targets[left:right, cls_idx] = 1.0
            masks[left:right] = 1.0
            start = None
            last_active = None

    mark_events(down_candidates, down_scores, 0, choose_peak=True)
    mark_events(up_candidates, up_scores, 2, choose_peak=False)

    for idx in range(0, max(0, prices.size - horizon)):
        if masks[idx].sum() > 0.0:
            continue
        current = float(prices[idx])
        future = prices[idx + 1:idx + horizon + 1]
        if current <= 0.0 or not np.isfinite(current):
            continue
        if future.size < horizon or np.any(~np.isfinite(future)) or np.any(future <= 0.0):
            continue
        targets[idx, 1] = 1.0
        masks[idx] = 1.0

    return targets, masks
