"""
Lightweight candlestick summary utilities for LLM prompt context.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


COL_MAPPINGS = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
}


@dataclass
class PatternCandidate:
    """Single detected candlestick pattern candidate."""

    name: str
    tier: str
    direction: str
    confidence: float
    needs_confirmation: bool
    invalidation_level: Optional[float]


def _get_column(df: pd.DataFrame, col_name: str) -> Optional[str]:
    if col_name in df.columns:
        return col_name
    for cn, en in COL_MAPPINGS.items():
        if en == col_name and cn in df.columns:
            return cn
    cap = col_name.capitalize()
    if cap in df.columns:
        return cap
    return None


def _float_latest(indicators: Optional[Dict[str, np.ndarray]], key: str) -> Optional[float]:
    if not indicators or key not in indicators:
        return None
    arr = np.asarray(indicators[key])
    if arr.ndim == 0 or arr.size == 0:
        return None
    return float(arr[-1])


def _safe_metrics(candle: pd.Series) -> Dict[str, float]:
    o = float(candle["open"])
    h = float(candle["high"])
    l = float(candle["low"])
    c = float(candle["close"])
    rng = max(1e-8, h - l)
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "range": rng,
        "body": body,
        "body_ratio": body / rng,
        "upper": upper,
        "lower": lower,
        "upper_ratio": upper / rng,
        "lower_ratio": lower / rng,
        "bullish": c > o,
        "bearish": c < o,
    }


def _trend_context(closes: np.ndarray, sma30: Optional[float], sma60: Optional[float]) -> str:
    if closes.size < 3:
        return "数据不足"

    window = closes[-min(10, closes.size) :]
    x = np.arange(window.size, dtype=np.float64)
    slope = np.polyfit(x, window, 1)[0] / max(1e-8, float(np.mean(window)))

    if sma30 is not None and sma60 is not None:
        last_close = float(closes[-1])
        if last_close > sma30 > sma60 and slope > 0:
            return "上升趋势"
        if last_close < sma30 < sma60 and slope < 0:
            return "下降趋势"

    if slope > 0.001:
        return "上升趋势"
    if slope < -0.001:
        return "下降趋势"
    return "震荡整理"


def _detect_single_line(latest: Dict[str, float], trend: str) -> List[PatternCandidate]:
    out: List[PatternCandidate] = []
    body = latest["body"]
    lower = latest["lower"]
    upper = latest["upper"]
    body_ratio = latest["body_ratio"]

    # Hammer / Hanging Man: same shape, different trend context.
    hammer_shape = body_ratio <= 0.35 and lower >= max(1e-8, 2.0 * body) and upper <= max(1e-8, 0.6 * body)
    if hammer_shape and trend == "下降趋势":
        out.append(
            PatternCandidate("锤子线", "L2", "bullish", 0.80, False, latest["low"])
        )
    if hammer_shape and trend == "上升趋势":
        out.append(
            PatternCandidate("吊颈线", "L3", "bearish", 0.72, True, latest["high"])
        )

    # Shooting star / Inverted hammer: mirror shape.
    inv_shape = body_ratio <= 0.35 and upper >= max(1e-8, 2.0 * body) and lower <= max(1e-8, 0.6 * body)
    if inv_shape and trend == "上升趋势":
        out.append(
            PatternCandidate("流星线", "L3", "bearish", 0.72, True, latest["high"])
        )
    if inv_shape and trend == "下降趋势":
        out.append(
            PatternCandidate("倒锤子线", "L3", "bullish", 0.70, True, latest["low"])
        )

    # Doji as weak warning.
    if body_ratio <= 0.1:
        out.append(
            PatternCandidate("十字星", "L4", "neutral", 0.55, True, None)
        )

    return out


def _detect_double_line(prev: Dict[str, float], curr: Dict[str, float]) -> List[PatternCandidate]:
    out: List[PatternCandidate] = []

    # Engulfing
    if prev["bearish"] and curr["bullish"]:
        if curr["open"] <= prev["close"] and curr["close"] >= prev["open"]:
            out.append(
                PatternCandidate("看涨吞没", "L1", "bullish", 0.95, False, min(prev["low"], curr["low"]))
            )
    if prev["bullish"] and curr["bearish"]:
        if curr["open"] >= prev["close"] and curr["close"] <= prev["open"]:
            out.append(
                PatternCandidate("看跌吞没", "L1", "bearish", 0.95, False, max(prev["high"], curr["high"]))
            )

    # Harami
    prev_body_low = min(prev["open"], prev["close"])
    prev_body_high = max(prev["open"], prev["close"])
    curr_body_low = min(curr["open"], curr["close"])
    curr_body_high = max(curr["open"], curr["close"])
    inside = curr_body_low >= prev_body_low and curr_body_high <= prev_body_high

    if inside and prev["bearish"] and curr["bullish"]:
        out.append(
            PatternCandidate("看涨孕线", "L4", "bullish", 0.62, True, min(prev["low"], curr["low"]))
        )
    if inside and prev["bullish"] and curr["bearish"]:
        out.append(
            PatternCandidate("看跌孕线", "L4", "bearish", 0.62, True, max(prev["high"], curr["high"]))
        )

    return out


def _detect_triple_line(c1: Dict[str, float], c2: Dict[str, float], c3: Dict[str, float]) -> List[PatternCandidate]:
    out: List[PatternCandidate] = []

    c1_mid = (c1["open"] + c1["close"]) / 2.0
    c2_small = c2["body_ratio"] <= 0.35

    # Morning Star
    if c1["bearish"] and c1["body_ratio"] >= 0.45 and c2_small and c3["bullish"] and c3["close"] >= c1_mid:
        out.append(
            PatternCandidate("启明星", "L1", "bullish", 0.92, False, min(c1["low"], c2["low"], c3["low"]))
        )

    # Evening Star
    if c1["bullish"] and c1["body_ratio"] >= 0.45 and c2_small and c3["bearish"] and c3["close"] <= c1_mid:
        out.append(
            PatternCandidate("黄昏星", "L1", "bearish", 0.92, False, max(c1["high"], c2["high"], c3["high"]))
        )

    return out


def _volume_ratio(df: pd.DataFrame, current_idx: int) -> Optional[float]:
    volume_col = _get_column(df, "volume")
    if not volume_col or current_idx < 5:
        return None
    values = df[volume_col].values
    current = float(values[current_idx])
    baseline = float(np.mean(values[current_idx - 5 : current_idx]))
    if baseline <= 0:
        return None
    return current / baseline


def _confluence_signals(
    direction: str,
    close_price: float,
    indicators: Optional[Dict[str, np.ndarray]],
    volume_ratio: Optional[float],
) -> List[str]:
    signals: List[str] = []
    sma30 = _float_latest(indicators, "close_30_sma")
    macd = _float_latest(indicators, "macd")
    macd_signal = _float_latest(indicators, "macd_signal")
    dx = _float_latest(indicators, "dx")
    rsi = _float_latest(indicators, "rsi")

    if direction == "bullish":
        if macd is not None and macd_signal is not None and macd > macd_signal:
            signals.append("MACD多头")
        if sma30 is not None and close_price >= sma30:
            signals.append("价格在SMA30上方")
        if dx is not None and dx >= 20:
            signals.append("趋势强度(DX)有效")
        if rsi is not None and 35 <= rsi <= 75:
            signals.append("RSI区间支持")
        if volume_ratio is not None and volume_ratio >= 1.1:
            signals.append("量能配合")
    elif direction == "bearish":
        if macd is not None and macd_signal is not None and macd < macd_signal:
            signals.append("MACD空头")
        if sma30 is not None and close_price <= sma30:
            signals.append("价格在SMA30下方")
        if dx is not None and dx >= 20:
            signals.append("趋势强度(DX)有效")
        if rsi is not None and (rsi >= 55 or rsi <= 25):
            signals.append("RSI偏离支持")
        if volume_ratio is not None and volume_ratio >= 1.1:
            signals.append("量能配合")

    return signals


def summarize_candlestick_context(
    df: pd.DataFrame,
    current_idx: int,
    indicators: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Summarize recent candlestick patterns from historical visible data only.
    """
    close_col = _get_column(df, "close")
    open_col = _get_column(df, "open")
    high_col = _get_column(df, "high")
    low_col = _get_column(df, "low")

    empty_result = {
        "primary_pattern": "无显著形态",
        "tier": "L4",
        "direction": "neutral",
        "needs_confirmation": True,
        "confirmed": False,
        "invalidation_level": None,
        "invalidation_rule": "",
        "confluence_count": 0,
        "confluence_signals": [],
        "secondary_patterns": [],
        "trend_context": "数据不足",
        "data_cutoff_index": int(current_idx),
    }

    if (
        df is None
        or len(df) == 0
        or current_idx < 0
        or current_idx >= len(df)
        or not close_col
        or not open_col
        or not high_col
        or not low_col
    ):
        return empty_result

    window_start = max(0, current_idx - 4)
    hist = df.iloc[window_start : current_idx + 1].copy()
    hist = hist[[open_col, high_col, low_col, close_col]]
    hist.columns = ["open", "high", "low", "close"]

    candles = [_safe_metrics(row) for _, row in hist.iterrows()]
    if not candles:
        return empty_result

    close_prices = hist["close"].values.astype(np.float64)
    sma30 = _float_latest(indicators, "close_30_sma")
    sma60 = _float_latest(indicators, "close_60_sma")
    trend = _trend_context(close_prices, sma30=sma30, sma60=sma60)

    candidates: List[PatternCandidate] = []
    latest = candles[-1]
    candidates.extend(_detect_single_line(latest, trend=trend))

    if len(candles) >= 2:
        candidates.extend(_detect_double_line(candles[-2], candles[-1]))
    if len(candles) >= 3:
        candidates.extend(_detect_triple_line(candles[-3], candles[-2], candles[-1]))

    if not candidates:
        out = dict(empty_result)
        out["trend_context"] = trend
        return out

    tier_rank = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}
    candidates.sort(key=lambda x: (tier_rank.get(x.tier, 9), -x.confidence))
    primary = candidates[0]

    current_close = float(candles[-1]["close"])
    vol_ratio = _volume_ratio(df, current_idx=current_idx)
    confluence = _confluence_signals(primary.direction, current_close, indicators, vol_ratio)

    required_confirmations = 0
    if primary.needs_confirmation:
        required_confirmations = 1 if primary.tier == "L2" else 2
    confirmed = len(confluence) >= required_confirmations

    invalidation_rule = ""
    if primary.invalidation_level is not None:
        if primary.direction == "bullish":
            invalidation_rule = f"收盘价跌破 {primary.invalidation_level:.4f} 视为形态失效"
        elif primary.direction == "bearish":
            invalidation_rule = f"收盘价突破 {primary.invalidation_level:.4f} 视为形态失效"
        else:
            invalidation_rule = f"偏离 {primary.invalidation_level:.4f} 后需重新评估"

    secondary = [c.name for c in candidates[1:4]]

    return {
        "primary_pattern": primary.name,
        "tier": primary.tier,
        "direction": primary.direction,
        "needs_confirmation": primary.needs_confirmation,
        "confirmed": confirmed,
        "invalidation_level": primary.invalidation_level,
        "invalidation_rule": invalidation_rule,
        "confluence_count": len(confluence),
        "confluence_signals": confluence,
        "secondary_patterns": secondary,
        "trend_context": trend,
        "data_cutoff_index": int(current_idx),
    }

