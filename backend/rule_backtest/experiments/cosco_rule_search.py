#!/usr/bin/env python3
"""Search non-neural rule strategies for 601919 over sliding windows.

The experiment is intentionally standalone so it can iterate fast without
touching the production rule-backtest page. Signals are generated at T close
using only history up to T; trades execute at T+1 open.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "backend" / "database" / "stockData" / "601919.csv"
OUT_ROOT = ROOT / "backend" / "rule_backtest" / "experiments"
METABOT_OUT = Path("/tmp/metabot-outputs-lzd-wsl/oc_3c9e7ccbaff1565c583b07a4de866569")


@dataclass
class Window:
    label: str
    start: int
    end: int
    start_date: str
    end_date: str


@dataclass
class Trade:
    buy_date: str
    sell_date: str
    buy_price: float
    sell_price: float
    ret_pct: float
    holding_days: int


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)
    for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["开盘", "收盘", "最高", "最低"]).reset_index(drop=True)

    close = df["收盘"]
    high = df["最高"]
    low = df["最低"]
    vol = df["成交量"].fillna(0.0)
    for w in [5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200]:
        df[f"ma{w}"] = close.rolling(w).mean()
        df[f"vol_ma{w}"] = vol.rolling(w).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"] = (100 - 100 / (1 + gain / loss)).replace([np.inf, -np.inf], np.nan)
    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    macd = ema12 - ema26
    df["macd_hist"] = macd - _ema(macd, 9)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr_sum = tr.rolling(14).sum()
    plus_di = 100 * plus_dm.rolling(14).sum() / tr_sum
    minus_di = 100 * minus_dm.rolling(14).sum() / tr_sum
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
    df["adx14"] = dx.rolling(14).mean()

    df["ret5"] = close / close.shift(5) - 1.0
    df["ret20"] = close / close.shift(20) - 1.0
    return df


def make_windows(df: pd.DataFrame) -> List[Window]:
    # Approximate trading-day windows. Step is half the horizon for dense
    # coverage without making each experiment too slow.
    specs = [("half_year", 126, 63), ("one_year", 252, 126), ("three_year", 756, 252)]
    start_min = int(df.index[df["日期"] >= pd.Timestamp("2020-01-01")][0])
    last = len(df) - 1
    windows: List[Window] = []
    for label, size, step in specs:
        s = start_min
        while s + size - 1 <= last:
            e = s + size - 1
            windows.append(Window(label, s, e, str(df.at[s, "日期"].date()), str(df.at[e, "日期"].date())))
            s += step
        if windows and windows[-1].label == label and windows[-1].end != last and last - size + 1 > start_min:
            s = last - size + 1
            if not any(w.label == label and w.start == s for w in windows):
                windows.append(Window(label, s, last, str(df.at[s, "日期"].date()), str(df.at[last, "日期"].date())))
    return windows


def pct(x: float) -> float:
    return round(100.0 * x, 4)


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    return pct(abs(float(np.min(dd))))


def annual_return(total_return_pct: float, days: int) -> float:
    if days <= 1:
        return total_return_pct
    return round(((1.0 + total_return_pct / 100.0) ** (252.0 / days) - 1.0) * 100.0, 4)


def window_metrics(equity: np.ndarray, benchmark: np.ndarray, trades: List[Trade], initial: float) -> Dict[str, Any]:
    total_ret = pct(float(equity[-1] / initial - 1.0))
    bench_ret = pct(float(benchmark[-1] / initial - 1.0))
    dd = max_drawdown(equity)
    daily = pd.Series(equity).pct_change().dropna()
    sharpe = 0.0
    if len(daily) > 2 and daily.std() > 1e-12:
        sharpe = round(float(daily.mean() / daily.std() * math.sqrt(252)), 4)
    wins = [t for t in trades if t.ret_pct > 0]
    losses = [t for t in trades if t.ret_pct <= 0]
    win_rate = round(len(wins) / len(trades) * 100.0, 2) if trades else 0.0
    profit = sum(t.ret_pct for t in wins)
    loss = abs(sum(t.ret_pct for t in losses))
    pl = round(profit / loss, 4) if loss > 1e-9 else (round(profit, 4) if profit > 0 else 0.0)
    return {
        "total_return": total_ret,
        "benchmark_return": bench_ret,
        "excess_return": round(total_ret - bench_ret, 4),
        "annual_return": annual_return(total_ret, len(equity)),
        "max_drawdown": dd,
        "sharpe": sharpe,
        "trade_count": len(trades),
        "win_rate": win_rate,
        "profit_loss_ratio": pl,
        "final_value": round(float(equity[-1]), 2),
    }


def score_window(m: Dict[str, Any]) -> float:
    # Prefer robust excess and drawdown control. Underperforming cash-like
    # behavior is penalized through low total return and low trade count.
    return (
        0.95 * m["total_return"]
        + 0.55 * m["excess_return"]
        - 1.35 * m["max_drawdown"]
        + 2.0 * m["sharpe"]
        + min(m["trade_count"], 8) * 0.35
    )


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {}
    scores = [score_window(r) for r in results]
    total = [r["total_return"] for r in results]
    excess = [r["excess_return"] for r in results]
    dd = [r["max_drawdown"] for r in results]
    trades = [r["trade_count"] for r in results]
    by_label: Dict[str, Dict[str, float]] = {}
    for label in sorted({r["window_label"] for r in results}):
        sub = [r for r in results if r["window_label"] == label]
        by_label[label] = {
            "score_mean": round(float(np.mean([score_window(r) for r in sub])), 4),
            "return_mean": round(float(np.mean([r["total_return"] for r in sub])), 4),
            "excess_mean": round(float(np.mean([r["excess_return"] for r in sub])), 4),
            "max_drawdown_mean": round(float(np.mean([r["max_drawdown"] for r in sub])), 4),
            "win_windows_pct": round(float(np.mean([r["total_return"] > 0 for r in sub]) * 100), 2),
            "beat_benchmark_pct": round(float(np.mean([r["excess_return"] > 0 for r in sub]) * 100), 2),
        }
    mean_score = float(np.mean(scores))
    # Robustness penalties: avoid a strategy that wins one regime and fails badly elsewhere.
    score = (
        mean_score
        - 0.30 * float(np.std(scores))
        + 0.12 * float(np.percentile(scores, 25))
        - 0.55 * max(0.0, float(np.percentile(dd, 90)) - 35.0)
        - 0.40 * max(0.0, 35.0 - float(np.mean(excess)))
    )
    return {
        "score": round(score, 4),
        "score_mean": round(mean_score, 4),
        "score_p25": round(float(np.percentile(scores, 25)), 4),
        "return_mean": round(float(np.mean(total)), 4),
        "return_median": round(float(np.median(total)), 4),
        "excess_mean": round(float(np.mean(excess)), 4),
        "excess_median": round(float(np.median(excess)), 4),
        "max_drawdown_mean": round(float(np.mean(dd)), 4),
        "max_drawdown_p90": round(float(np.percentile(dd, 90)), 4),
        "trade_count_mean": round(float(np.mean(trades)), 2),
        "positive_windows_pct": round(float(np.mean([x > 0 for x in total]) * 100), 2),
        "beat_benchmark_pct": round(float(np.mean([x > 0 for x in excess]) * 100), 2),
        "by_window_label": by_label,
    }


def simulate(df: pd.DataFrame, win: Window, params: Dict[str, Any], initial: float = 100000.0) -> Dict[str, Any]:
    close = df["收盘"].to_numpy(float)
    openp = df["开盘"].to_numpy(float)
    high = df["最高"].to_numpy(float)
    dates = df["日期"].dt.date.astype(str).tolist()

    cash = initial
    shares = 0
    entry_price = 0.0
    entry_idx = -1
    high_since = 0.0
    last_exit = -10**9
    pending = None
    equity: List[float] = []
    benchmark: List[float] = []
    trades: List[Trade] = []
    risk_block_until = -1

    bench_shares = int(initial / openp[win.start])
    fee = params.get("fee", 0.0003)
    tax = params.get("tax", 0.001)
    slip = params.get("slip", 0.001)
    lot = 100

    def ma(idx: int, window: int) -> float:
        v = df.at[idx, f"ma{window}"] if f"ma{window}" in df.columns else np.nan
        return float(v) if not pd.isna(v) else np.nan

    def vol_ma(idx: int, window: int) -> float:
        col = f"vol_ma{window}"
        v = df.at[idx, col] if col in df.columns else np.nan
        return float(v) if not pd.isna(v) else np.nan

    for idx in range(win.start, win.end + 1):
        if pending == "BUY" and shares == 0:
            px = openp[idx] * (1 + slip)
            max_shares = int(cash / (px * (1 + fee)))
            max_shares = (max_shares // lot) * lot
            if max_shares >= lot:
                cash -= max_shares * px * (1 + fee)
                shares = max_shares
                entry_price = px
                entry_idx = idx
                high_since = close[idx]
        elif pending == "SELL" and shares > 0:
            px = openp[idx] * (1 - slip)
            gross = shares * px
            cash += gross * (1 - fee - tax)
            trades.append(
                Trade(
                    buy_date=dates[entry_idx],
                    sell_date=dates[idx],
                    buy_price=round(entry_price, 4),
                    sell_price=round(px, 4),
                    ret_pct=round((gross * (1 - fee - tax) / (shares * entry_price) - 1.0) * 100.0, 4),
                    holding_days=max(idx - entry_idx, 0),
                )
            )
            shares = 0
            entry_price = 0.0
            entry_idx = -1
            high_since = 0.0
            last_exit = idx
        pending = None

        price = close[idx]
        asset = cash + shares * price
        equity.append(asset)
        benchmark.append(bench_shares * price + (initial - bench_shares * openp[win.start]))

        # Do not issue a signal on the final day, because it cannot execute at T+1.
        if idx >= win.end:
            continue

        risk_ma = ma(idx, params["risk_ma"])
        risk_ma_prev = ma(max(win.start, idx - params["risk_slope_window"]), params["risk_ma"])
        slope = 0.0 if pd.isna(risk_ma) or pd.isna(risk_ma_prev) or risk_ma_prev <= 0 else risk_ma / risk_ma_prev - 1.0
        trend_ok = (not pd.isna(risk_ma)) and price >= risk_ma * (1 + params["risk_buffer"]) and slope >= params["risk_slope_min"]
        risk_exit = (not pd.isna(risk_ma)) and price < risk_ma * (1 - params["risk_exit_buffer"])
        roll_high = np.max(high[max(win.start, idx - params["risk_drawdown_window"] + 1) : idx + 1])
        rolling_dd_bad = roll_high > 0 and price / roll_high - 1.0 <= -params["risk_drawdown_limit"]
        if risk_exit or rolling_dd_bad:
            risk_block_until = max(risk_block_until, idx + params["risk_cooldown"])

        fast = ma(idx, params["fast_ma"])
        mid = ma(idx, params["mid_ma"])
        slow = ma(idx, params["slow_ma"])
        fast_mid = (not pd.isna(fast)) and (not pd.isna(mid)) and fast >= mid * (1 + params["fast_mid_min"])
        mid_slow = (not pd.isna(mid)) and (not pd.isna(slow)) and mid >= slow * (1 + params["mid_slow_min"])
        rsi = float(df.at[idx, "rsi14"]) if not pd.isna(df.at[idx, "rsi14"]) else 50.0
        adx = float(df.at[idx, "adx14"]) if not pd.isna(df.at[idx, "adx14"]) else 0.0
        macd_hist = float(df.at[idx, "macd_hist"]) if not pd.isna(df.at[idx, "macd_hist"]) else 0.0
        atr = float(df.at[idx, "atr14"]) if not pd.isna(df.at[idx, "atr14"]) else 0.0
        atr_pct = atr / price if price > 0 else 0.0

        if shares > 0:
            high_since = max(high_since, price)
            ret = price / entry_price - 1.0 if entry_price > 0 else 0.0
            dd_high = price / high_since - 1.0 if high_since > 0 else 0.0
            hold_days = max(idx - entry_idx, 0)
            trail = max(params["trailing_stop"], params["atr_trail_mult"] * atr_pct)
            if hold_days >= params["min_hold"] and (
                risk_exit
                or rolling_dd_bad
                or ret <= -params["stop_loss"]
                or dd_high <= -trail
                or (params["take_profit"] > 0 and ret >= params["take_profit"])
                or (not fast_mid and price < mid * (1 - params["exit_mid_buffer"]) if not pd.isna(mid) else False)
            ):
                pending = "SELL"
            continue

        if idx < risk_block_until or idx - last_exit < params["cooldown"] or not trend_ok or rolling_dd_bad:
            continue

        prior_hi = np.max(high[max(win.start, idx - params["breakout_window"]) : idx]) if idx - win.start >= params["breakout_window"] else np.nan
        volume_now = float(df.at[idx, "成交量"]) if not pd.isna(df.at[idx, "成交量"]) else 0.0
        vma = vol_ma(idx, params["volume_ma"])
        volume_ok = pd.isna(vma) or params["volume_ratio"] <= 0 or volume_now >= vma * params["volume_ratio"]
        breakout = (
            not pd.isna(prior_hi)
            and prior_hi > 0
            and price >= prior_hi * (1 + params["breakout_buffer"])
            and volume_ok
            and rsi >= params["rsi_entry_min"]
            and rsi <= params["rsi_entry_max"]
            and adx >= params["adx_min"]
            and macd_hist >= params["macd_hist_min"]
        )

        pb_start = max(win.start, idx - params["pullback_lookback"])
        pb_hi = np.max(high[pb_start:idx]) if idx > pb_start else np.nan
        depth = price / pb_hi - 1.0 if not pd.isna(pb_hi) and pb_hi > 0 else 0.0
        rebound_ref_idx = max(win.start, idx - params["rebound_window"])
        rebound = price / close[rebound_ref_idx] - 1.0 if close[rebound_ref_idx] > 0 else 0.0
        pullback = (
            fast_mid
            and mid_slow
            and not pd.isna(fast)
            and price >= fast * (1 + params["pullback_ma_buffer"])
            and depth <= -params["pullback_min_depth"]
            and depth >= -params["pullback_max_depth"]
            and rebound >= params["rebound_min"]
            and rsi <= params["pullback_rsi_max"]
        )

        momentum = (
            fast_mid
            and mid_slow
            and price >= slow * (1 + params["slow_price_buffer"])
            and df.at[idx, "ret20"] >= params["ret20_min"]
            and rsi >= params["momentum_rsi_min"]
            and rsi <= params["momentum_rsi_max"]
            and macd_hist >= params["momentum_macd_min"]
            and adx >= params["momentum_adx_min"]
        )

        if breakout or pullback or momentum:
            pending = "BUY"

    if shares > 0:
        px = close[win.end] * (1 - slip)
        gross = shares * px
        cash += gross * (1 - fee - tax)
        trades.append(
            Trade(
                buy_date=dates[entry_idx],
                sell_date=dates[win.end],
                buy_price=round(entry_price, 4),
                sell_price=round(px, 4),
                ret_pct=round((gross * (1 - fee - tax) / (shares * entry_price) - 1.0) * 100.0, 4),
                holding_days=max(win.end - entry_idx, 0),
            )
        )
        equity[-1] = cash

    m = window_metrics(np.array(equity), np.array(benchmark), trades, initial)
    m.update(
        {
            "window_label": win.label,
            "start_date": win.start_date,
            "end_date": win.end_date,
            "trades": [asdict(t) for t in trades[:12]],
        }
    )
    return m


def default_params() -> Dict[str, Any]:
    return {
        "fast_ma": 20,
        "mid_ma": 60,
        "slow_ma": 120,
        "risk_ma": 80,
        "risk_buffer": 0.0,
        "risk_exit_buffer": 0.003,
        "risk_slope_window": 10,
        "risk_slope_min": 0.004,
        "risk_drawdown_window": 80,
        "risk_drawdown_limit": 0.13,
        "risk_cooldown": 30,
        "breakout_window": 45,
        "breakout_buffer": 0.004,
        "volume_ma": 10,
        "volume_ratio": 0.9,
        "rsi_entry_min": 52.0,
        "rsi_entry_max": 80.0,
        "adx_min": 18.0,
        "macd_hist_min": 0.0,
        "pullback_lookback": 24,
        "pullback_min_depth": 0.04,
        "pullback_max_depth": 0.16,
        "rebound_window": 3,
        "rebound_min": 0.006,
        "pullback_ma_buffer": -0.005,
        "pullback_rsi_max": 72.0,
        "fast_mid_min": -0.01,
        "mid_slow_min": -0.02,
        "slow_price_buffer": -0.02,
        "ret20_min": 0.02,
        "momentum_rsi_min": 55.0,
        "momentum_rsi_max": 82.0,
        "momentum_macd_min": -0.02,
        "momentum_adx_min": 16.0,
        "stop_loss": 0.105,
        "trailing_stop": 0.105,
        "exit_mid_buffer": 0.015,
        "atr_trail_mult": 2.0,
        "take_profit": 0.0,
        "min_hold": 2,
        "cooldown": 5,
        "fee": 0.0003,
        "tax": 0.001,
        "slip": 0.001,
    }


def random_params(rng: random.Random, base: Dict[str, Any] | None = None, scale: float = 1.0) -> Dict[str, Any]:
    p = dict(base or default_params())
    fast_choices = [10, 15, 20, 30, 40]
    mid_choices = [40, 50, 60, 80, 100]
    slow_choices = [80, 100, 120, 160, 200]
    p["fast_ma"] = rng.choice(fast_choices)
    p["mid_ma"] = rng.choice([x for x in mid_choices if x >= p["fast_ma"] + 20])
    p["slow_ma"] = rng.choice([x for x in slow_choices if x >= p["mid_ma"] + 20])
    p["risk_ma"] = rng.choice([60, 80, 100, 120, 160])
    p["risk_buffer"] = rng.uniform(-0.015, 0.02) * scale
    p["risk_exit_buffer"] = rng.uniform(0.0, 0.02) * scale
    p["risk_slope_window"] = rng.choice([5, 10, 15, 20, 30])
    p["risk_slope_min"] = rng.uniform(-0.006, 0.012) * scale
    p["risk_drawdown_window"] = rng.choice([40, 60, 80, 100, 120])
    p["risk_drawdown_limit"] = rng.uniform(0.08, 0.22)
    p["risk_cooldown"] = rng.choice([5, 10, 20, 30, 40, 60])
    p["breakout_window"] = rng.choice([20, 30, 40, 55, 70, 90])
    p["breakout_buffer"] = rng.uniform(0.0, 0.025)
    p["volume_ma"] = rng.choice([5, 10, 20, 30])
    p["volume_ratio"] = rng.uniform(0.0, 1.8)
    p["rsi_entry_min"] = rng.uniform(45, 62)
    p["rsi_entry_max"] = rng.uniform(68, 88)
    p["adx_min"] = rng.uniform(0, 32)
    p["macd_hist_min"] = rng.uniform(-0.06, 0.12)
    p["pullback_lookback"] = rng.choice([12, 16, 20, 24, 30, 40])
    p["pullback_min_depth"] = rng.uniform(0.025, 0.10)
    p["pullback_max_depth"] = rng.uniform(max(p["pullback_min_depth"] + 0.02, 0.06), 0.24)
    p["rebound_window"] = rng.choice([2, 3, 4, 5, 8])
    p["rebound_min"] = rng.uniform(0.0, 0.035)
    p["pullback_ma_buffer"] = rng.uniform(-0.02, 0.02)
    p["pullback_rsi_max"] = rng.uniform(60, 82)
    p["fast_mid_min"] = rng.uniform(-0.03, 0.025)
    p["mid_slow_min"] = rng.uniform(-0.04, 0.025)
    p["slow_price_buffer"] = rng.uniform(-0.06, 0.025)
    p["ret20_min"] = rng.uniform(-0.02, 0.12)
    p["momentum_rsi_min"] = rng.uniform(48, 65)
    p["momentum_rsi_max"] = rng.uniform(70, 90)
    p["momentum_macd_min"] = rng.uniform(-0.08, 0.10)
    p["momentum_adx_min"] = rng.uniform(0, 30)
    p["stop_loss"] = rng.uniform(0.06, 0.18)
    p["trailing_stop"] = rng.uniform(0.05, 0.20)
    p["atr_trail_mult"] = rng.uniform(0.0, 5.0)
    p["take_profit"] = rng.choice([0.0, rng.uniform(0.22, 0.80)])
    p["min_hold"] = rng.choice([0, 1, 2, 3, 5, 8, 12, 15])
    p["cooldown"] = rng.choice([0, 2, 3, 5, 8, 12, 20])
    return p


def mutate(rng: random.Random, base: Dict[str, Any], strength: float) -> Dict[str, Any]:
    p = dict(base)
    numeric_ranges = {
        "risk_buffer": (-0.02, 0.03),
        "risk_exit_buffer": (0.0, 0.03),
        "risk_slope_min": (-0.01, 0.02),
        "risk_drawdown_limit": (0.06, 0.25),
        "breakout_buffer": (0.0, 0.035),
        "volume_ratio": (0.0, 2.2),
        "rsi_entry_min": (42, 65),
        "rsi_entry_max": (64, 92),
        "adx_min": (0, 38),
        "macd_hist_min": (-0.10, 0.16),
        "pullback_min_depth": (0.015, 0.12),
        "pullback_max_depth": (0.05, 0.28),
        "rebound_min": (0.0, 0.05),
        "pullback_ma_buffer": (-0.035, 0.035),
        "pullback_rsi_max": (56, 86),
        "fast_mid_min": (-0.05, 0.04),
        "mid_slow_min": (-0.06, 0.04),
        "slow_price_buffer": (-0.08, 0.04),
        "ret20_min": (-0.04, 0.16),
        "momentum_rsi_min": (45, 68),
        "momentum_rsi_max": (66, 92),
        "momentum_macd_min": (-0.12, 0.14),
        "momentum_adx_min": (0, 35),
        "stop_loss": (0.04, 0.22),
        "trailing_stop": (0.04, 0.24),
        "exit_mid_buffer": (0.0, 0.05),
        "atr_trail_mult": (0.0, 6.0),
    }
    int_choices = {
        "fast_ma": [10, 15, 20, 30, 40],
        "mid_ma": [40, 50, 60, 80, 100],
        "slow_ma": [80, 100, 120, 160, 200],
        "risk_ma": [60, 80, 100, 120, 160],
        "risk_slope_window": [5, 10, 15, 20, 30],
        "risk_drawdown_window": [40, 60, 80, 100, 120],
        "risk_cooldown": [5, 10, 20, 30, 40, 60],
        "breakout_window": [20, 30, 40, 55, 70, 90],
        "volume_ma": [5, 10, 20, 30],
        "pullback_lookback": [12, 16, 20, 24, 30, 40],
        "rebound_window": [2, 3, 4, 5, 8],
        "min_hold": [0, 1, 2, 3, 5, 8, 12, 15],
        "cooldown": [0, 2, 3, 5, 8, 12, 20],
    }
    for k, (lo, hi) in numeric_ranges.items():
        if rng.random() < 0.75:
            span = hi - lo
            p[k] = min(hi, max(lo, float(p[k]) + rng.gauss(0, span * 0.12 * strength)))
    for k, choices in int_choices.items():
        if rng.random() < 0.20 * strength:
            p[k] = rng.choice(choices)
    if p["mid_ma"] < p["fast_ma"] + 20:
        p["mid_ma"] = min([x for x in int_choices["mid_ma"] if x >= p["fast_ma"] + 20] or [100])
    if p["slow_ma"] < p["mid_ma"] + 20:
        p["slow_ma"] = min([x for x in int_choices["slow_ma"] if x >= p["mid_ma"] + 20] or [200])
    if p["pullback_max_depth"] <= p["pullback_min_depth"]:
        p["pullback_max_depth"] = min(0.30, p["pullback_min_depth"] + 0.04)
    if rng.random() < 0.15:
        p["take_profit"] = 0.0 if p.get("take_profit", 0.0) else rng.uniform(0.25, 0.75)
    return p


def evaluate(df: pd.DataFrame, windows: List[Window], params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    results = [simulate(df, w, params) for w in windows]
    return aggregate(results), results


def experiment_stream(rng: random.Random, total: int) -> Iterable[Tuple[str, Dict[str, Any]]]:
    presets = [
        ("seed_default", default_params()),
        ("seed_more_defensive", {**default_params(), "risk_drawdown_limit": 0.10, "risk_cooldown": 40, "trailing_stop": 0.08, "stop_loss": 0.08}),
        ("seed_more_swing", {**default_params(), "risk_drawdown_limit": 0.16, "breakout_buffer": 0.0, "volume_ratio": 0.5, "pullback_min_depth": 0.03, "ret20_min": 0.0}),
    ]
    for item in presets:
        yield item
    for _ in range(max(0, total - len(presets))):
        yield "random", random_params(rng)


def run_search(total: int, seed: int, out_dir: Path) -> Dict[str, Any]:
    rng = random.Random(seed)
    df = load_data()
    windows = make_windows(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_path = out_dir / "experiments.jsonl"
    best: List[Dict[str, Any]] = []
    done = 0

    with exp_path.open("w", encoding="utf-8") as f:
        for source, params in experiment_stream(rng, int(total * 0.70)):
            agg, window_results = evaluate(df, windows, params)
            done += 1
            rec = {"experiment": done, "phase": "random", "source": source, "params": params, "aggregate": agg}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:40]
            if done % 100 == 0:
                print(f"[random] {done}/{total}, best={best[0]['aggregate']['score']:.4f}", flush=True)

        while done < total:
            parent = rng.choice(best[: min(12, len(best))])
            params = mutate(rng, parent["params"], strength=max(0.25, 1.0 - done / total))
            agg, _ = evaluate(df, windows, params)
            done += 1
            rec = {
                "experiment": done,
                "phase": "refine",
                "source": f"mutate_{parent['experiment']}",
                "params": params,
                "aggregate": agg,
            }
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:40]
            if done % 100 == 0:
                print(f"[refine] {done}/{total}, best={best[0]['aggregate']['score']:.4f}", flush=True)

    winner = best[0]
    winner_agg, winner_windows = evaluate(df, windows, winner["params"])
    winner["aggregate"] = winner_agg
    full_summary = {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "stock_code": "601919",
        "data_start": str(df["日期"].iloc[0].date()),
        "data_end": str(df["日期"].iloc[-1].date()),
        "window_count": len(windows),
        "window_plan": {
            "half_year": "126 trading days, step 63",
            "one_year": "252 trading days, step 126",
            "three_year": "756 trading days, step 252",
        },
        "experiment_count": total,
        "anti_leakage": "All signals use T close/history and execute at T+1 open. No future bars are referenced in signal conditions.",
        "winner": winner,
        "top10": best[:10],
        "winner_windows": sorted(winner_windows, key=lambda r: (r["window_label"], r["start_date"])),
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_markdown(full_summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    try:
        METABOT_OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "summary.md", METABOT_OUT / "cosco_rule_search_summary.md")
        shutil.copy2(out_dir / "summary.json", METABOT_OUT / "cosco_rule_search_summary.json")
        shutil.copy2(exp_path, METABOT_OUT / "cosco_rule_search_experiments.jsonl")
    except Exception as exc:
        print(f"[WARN] copy to metabot output failed: {exc}")
    return full_summary


def render_markdown(summary: Dict[str, Any]) -> str:
    winner = summary["winner"]
    agg = winner["aggregate"]
    p = winner["params"]
    lines = [
        "# COSCO 601919 Rule Search Summary",
        "",
        f"- Data: {summary['data_start']} ~ {summary['data_end']}",
        f"- Experiments: {summary['experiment_count']}",
        f"- Windows: {summary['window_count']} sliding episodes (half-year / one-year / three-year)",
        f"- Anti-leakage: {summary['anti_leakage']}",
        "",
        "## Best Aggregate",
        "",
        f"- Score: {agg['score']}",
        f"- Mean return: {agg['return_mean']}%",
        f"- Mean excess: {agg['excess_mean']}%",
        f"- Mean max drawdown: {agg['max_drawdown_mean']}%",
        f"- P90 max drawdown: {agg['max_drawdown_p90']}%",
        f"- Positive windows: {agg['positive_windows_pct']}%",
        f"- Beat benchmark windows: {agg['beat_benchmark_pct']}%",
        f"- Mean trades/window: {agg['trade_count_mean']}",
        "",
        "## Best Params",
        "",
        "```json",
        json.dumps(p, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Window Group Metrics",
        "",
        "| group | score_mean | return_mean | excess_mean | dd_mean | positive% | beat_benchmark% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in agg["by_window_label"].items():
        lines.append(
            f"| {k} | {v['score_mean']} | {v['return_mean']} | {v['excess_mean']} | {v['max_drawdown_mean']} | {v['win_windows_pct']} | {v['beat_benchmark_pct']} |"
        )
    lines.extend(["", "## Top 10", ""])
    for row in summary["top10"]:
        a = row["aggregate"]
        lines.append(
            f"{row['experiment']}. score={a['score']}, return_mean={a['return_mean']}%, excess_mean={a['excess_mean']}%, dd_mean={a['max_drawdown_mean']}%, source={row['source']}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20260509)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or OUT_ROOT / f"cosco_rule_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    summary = run_search(args.experiments, args.seed, out_dir)
    print(json.dumps({
        "out_dir": str(out_dir),
        "winner_experiment": summary["winner"]["experiment"],
        "winner_score": summary["winner"]["aggregate"]["score"],
        "winner_return_mean": summary["winner"]["aggregate"]["return_mean"],
        "winner_dd_mean": summary["winner"]["aggregate"]["max_drawdown_mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
