#!/usr/bin/env python3
"""Round 2: Focused refinement for 恒生科技ETF (513180).

Based on Round 1 findings:
- Top strategy converged to: fast_ma=30, mid_ma=100, slow_ma=120, risk_ma=160
- Key characteristics: tight trailing_stop (~0.045), take_profit (~0.335),
  short cooldown (2), min_hold (2)
- Weakness: half_year windows only 15.79% profitable
- Strength: three_year windows 100% beat benchmark, 66.67% profitable

Round 2 strategy:
- Seed with top-3 from Round 1
- Narrow parameter ranges around the winning region
- Add defensive seed strategies to improve half_year performance
- Increase mutation focus on stop_loss, trailing_stop, risk parameters
- Explore nearby MA configurations (fast=20-40, mid=80-120, slow=100-160)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

# Import core functions from v1
from hstech_rule_search import (
    Window, Trade, load_data, make_windows, pct, max_drawdown,
    annual_return, window_metrics, score_window, aggregate, simulate,
    default_params,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "backend" / "database" / "stockData" / "513180.csv"
OUT_ROOT = ROOT / "backend" / "rule_backtest" / "experiments"
METABOT_OUT = Path("/tmp/metabot-outputs-lzd-wsl/oc_3c9e7ccbaff1565c583b07a4de866569")


# === Round 1 Top-3 parameter sets (exact copies) ===
def round1_top_params() -> List[Dict[str, Any]]:
    """Top-3 parameter sets from Round 1."""
    p1 = default_params()
    p1.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.01228, "risk_exit_buffer": 0.0,
        "risk_slope_window": 30, "risk_slope_min": -0.00206,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.205,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.00351,
        "volume_ma": 30, "volume_ratio": 1.54,
        "rsi_entry_min": 47.63, "rsi_entry_max": 73.59,
        "adx_min": 5.15, "macd_hist_min": -0.00362,
        "pullback_lookback": 24, "pullback_min_depth": 0.0844,
        "pullback_max_depth": 0.2246, "rebound_window": 3, "rebound_min": 0.00964,
        "pullback_ma_buffer": 0.01705, "pullback_rsi_max": 78.61,
        "fast_mid_min": 0.01356, "mid_slow_min": 0.02607,
        "slow_price_buffer": 0.00231, "ret20_min": -0.01121,
        "momentum_rsi_min": 50.77, "momentum_rsi_max": 86.84,
        "momentum_macd_min": -0.01289, "momentum_adx_min": 26.03,
        "stop_loss": 0.1174, "trailing_stop": 0.0450,
        "exit_mid_buffer": 0.01582, "atr_trail_mult": 0.653,
        "take_profit": 0.335, "min_hold": 2, "cooldown": 2,
    })

    p2 = default_params()
    p2.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.01242, "risk_exit_buffer": 0.00115,
        "risk_slope_window": 10, "risk_slope_min": -0.00292,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.1964,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.00354,
        "volume_ma": 30, "volume_ratio": 1.54,
        "rsi_entry_min": 47.46, "rsi_entry_max": 73.59,
        "adx_min": 3.55, "macd_hist_min": -0.00362,
        "pullback_lookback": 24, "pullback_min_depth": 0.0844,
        "pullback_max_depth": 0.2209, "rebound_window": 3, "rebound_min": 0.01141,
        "pullback_ma_buffer": 0.01925, "pullback_rsi_max": 78.84,
        "fast_mid_min": 0.01184, "mid_slow_min": 0.02499,
        "slow_price_buffer": -0.00168, "ret20_min": -0.01006,
        "momentum_rsi_min": 50.77, "momentum_rsi_max": 86.84,
        "momentum_macd_min": -0.01450, "momentum_adx_min": 27.44,
        "stop_loss": 0.1255, "trailing_stop": 0.0440,
        "exit_mid_buffer": 0.01427, "atr_trail_mult": 0.653,
        "take_profit": 0.335, "min_hold": 2, "cooldown": 2,
    })

    p3 = default_params()
    p3.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.01128, "risk_exit_buffer": 0.0,
        "risk_slope_window": 30, "risk_slope_min": -0.00206,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.205,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.00316,
        "volume_ma": 30, "volume_ratio": 1.54,
        "rsi_entry_min": 48.52, "rsi_entry_max": 73.82,
        "adx_min": 4.72, "macd_hist_min": -0.00912,
        "pullback_lookback": 24, "pullback_min_depth": 0.0867,
        "pullback_max_depth": 0.2311, "rebound_window": 3, "rebound_min": 0.00964,
        "pullback_ma_buffer": 0.01411, "pullback_rsi_max": 77.98,
        "fast_mid_min": 0.01149, "mid_slow_min": 0.02607,
        "slow_price_buffer": 0.00610, "ret20_min": -0.02194,
        "momentum_rsi_min": 50.16, "momentum_rsi_max": 87.58,
        "momentum_macd_min": -0.01837, "momentum_adx_min": 25.56,
        "stop_loss": 0.1231, "trailing_stop": 0.0469,
        "exit_mid_buffer": 0.01582, "atr_trail_mult": 0.363,
        "take_profit": 0.335, "min_hold": 2, "cooldown": 2,
    })

    return [p1, p2, p3]


def defensive_seeds() -> List[Tuple[str, Dict[str, Any]]]:
    """Seeds targeting half_year window weakness (only 15.79% profitable).

    These seeds focus on:
    - Tighter stop losses to limit damage in short windows
    - Lower entry RSI to catch more opportunities
    - Higher volume requirements for better signal quality
    - Shorter MAs to be more responsive in half-year windows
    """
    seeds = []

    # Defensive 1: Tighter risk control for half_year windows
    p = default_params()
    p.update({
        "fast_ma": 20, "mid_ma": 80, "slow_ma": 120, "risk_ma": 120,
        "risk_buffer": 0.005, "risk_exit_buffer": 0.005,
        "risk_slope_window": 10, "risk_slope_min": 0.0,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.12,
        "risk_cooldown": 15,
        "breakout_window": 20, "breakout_buffer": 0.002,
        "volume_ma": 20, "volume_ratio": 1.2,
        "rsi_entry_min": 45.0, "rsi_entry_max": 72.0,
        "adx_min": 10.0, "macd_hist_min": -0.01,
        "pullback_lookback": 16, "pullback_min_depth": 0.05,
        "pullback_max_depth": 0.18, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.01, "pullback_rsi_max": 70.0,
        "fast_mid_min": 0.01, "mid_slow_min": 0.02,
        "slow_price_buffer": 0.0, "ret20_min": -0.01,
        "momentum_rsi_min": 48.0, "momentum_rsi_max": 80.0,
        "momentum_macd_min": -0.01, "momentum_adx_min": 20.0,
        "stop_loss": 0.08, "trailing_stop": 0.04,
        "exit_mid_buffer": 0.01, "atr_trail_mult": 1.0,
        "take_profit": 0.25, "min_hold": 1, "cooldown": 3,
    })
    seeds.append(("defensive_tight", p))

    # Defensive 2: More aggressive entries with very tight trailing
    p = default_params()
    p.update({
        "fast_ma": 15, "mid_ma": 60, "slow_ma": 100, "risk_ma": 80,
        "risk_buffer": 0.01, "risk_exit_buffer": 0.003,
        "risk_slope_window": 5, "risk_slope_min": -0.005,
        "risk_drawdown_window": 30, "risk_drawdown_limit": 0.10,
        "risk_cooldown": 20,
        "breakout_window": 15, "breakout_buffer": 0.005,
        "volume_ma": 10, "volume_ratio": 0.8,
        "rsi_entry_min": 50.0, "rsi_entry_max": 75.0,
        "adx_min": 15.0, "macd_hist_min": 0.0,
        "pullback_lookback": 12, "pullback_min_depth": 0.04,
        "pullback_max_depth": 0.15, "rebound_window": 2, "rebound_min": 0.015,
        "pullback_ma_buffer": 0.005, "pullback_rsi_max": 68.0,
        "fast_mid_min": 0.0, "mid_slow_min": 0.01,
        "slow_price_buffer": -0.01, "ret20_min": 0.0,
        "momentum_rsi_min": 52.0, "momentum_rsi_max": 78.0,
        "momentum_macd_min": 0.0, "momentum_adx_min": 22.0,
        "stop_loss": 0.06, "trailing_stop": 0.03,
        "exit_mid_buffer": 0.008, "atr_trail_mult": 0.5,
        "take_profit": 0.20, "min_hold": 1, "cooldown": 2,
    })
    seeds.append(("defensive_responsive", p))

    # Defensive 3: Hybrid - winning structure with tighter stops
    p = default_params()
    p.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.015, "risk_exit_buffer": 0.003,
        "risk_slope_window": 20, "risk_slope_min": -0.003,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.18,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.004,
        "volume_ma": 30, "volume_ratio": 1.4,
        "rsi_entry_min": 48.0, "rsi_entry_max": 75.0,
        "adx_min": 8.0, "macd_hist_min": -0.005,
        "pullback_lookback": 20, "pullback_min_depth": 0.07,
        "pullback_max_depth": 0.20, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.015, "pullback_rsi_max": 75.0,
        "fast_mid_min": 0.01, "mid_slow_min": 0.025,
        "slow_price_buffer": 0.005, "ret20_min": -0.015,
        "momentum_rsi_min": 50.0, "momentum_rsi_max": 85.0,
        "momentum_macd_min": -0.015, "momentum_adx_min": 25.0,
        "stop_loss": 0.09, "trailing_stop": 0.04,
        "exit_mid_buffer": 0.012, "atr_trail_mult": 0.5,
        "take_profit": 0.30, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("defensive_hybrid", p))

    # Aggressive 1: Try to capture more upside with wider stops
    p = default_params()
    p.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.01, "risk_exit_buffer": 0.0,
        "risk_slope_window": 30, "risk_slope_min": -0.003,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.22,
        "risk_cooldown": 5,
        "breakout_window": 30, "breakout_buffer": 0.003,
        "volume_ma": 30, "volume_ratio": 1.5,
        "rsi_entry_min": 46.0, "rsi_entry_max": 74.0,
        "adx_min": 3.0, "macd_hist_min": -0.005,
        "pullback_lookback": 24, "pullback_min_depth": 0.08,
        "pullback_max_depth": 0.23, "rebound_window": 3, "rebound_min": 0.008,
        "pullback_ma_buffer": 0.015, "pullback_rsi_max": 78.0,
        "fast_mid_min": 0.012, "mid_slow_min": 0.025,
        "slow_price_buffer": 0.003, "ret20_min": -0.015,
        "momentum_rsi_min": 50.0, "momentum_rsi_max": 88.0,
        "momentum_macd_min": -0.02, "momentum_adx_min": 25.0,
        "stop_loss": 0.15, "trailing_stop": 0.05,
        "exit_mid_buffer": 0.016, "atr_trail_mult": 0.7,
        "take_profit": 0.40, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("aggressive_wider_tp", p))

    # Explore nearby MA: fast=20, mid=80
    p = default_params()
    p.update({
        "fast_ma": 20, "mid_ma": 80, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.012, "risk_exit_buffer": 0.001,
        "risk_slope_window": 20, "risk_slope_min": -0.002,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.20,
        "risk_cooldown": 10,
        "breakout_window": 25, "breakout_buffer": 0.003,
        "volume_ma": 20, "volume_ratio": 1.4,
        "rsi_entry_min": 47.0, "rsi_entry_max": 74.0,
        "adx_min": 5.0, "macd_hist_min": -0.005,
        "pullback_lookback": 20, "pullback_min_depth": 0.08,
        "pullback_max_depth": 0.22, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.015, "pullback_rsi_max": 78.0,
        "fast_mid_min": 0.012, "mid_slow_min": 0.025,
        "slow_price_buffer": 0.003, "ret20_min": -0.01,
        "momentum_rsi_min": 50.0, "momentum_rsi_max": 87.0,
        "momentum_macd_min": -0.015, "momentum_adx_min": 25.0,
        "stop_loss": 0.12, "trailing_stop": 0.045,
        "exit_mid_buffer": 0.015, "atr_trail_mult": 0.6,
        "take_profit": 0.335, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("explore_ma_20_80", p))

    # Explore: risk_ma=120 (lower risk MA)
    p = default_params()
    p.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 120,
        "risk_buffer": 0.012, "risk_exit_buffer": 0.001,
        "risk_slope_window": 20, "risk_slope_min": -0.002,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.20,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.004,
        "volume_ma": 30, "volume_ratio": 1.5,
        "rsi_entry_min": 47.0, "rsi_entry_max": 74.0,
        "adx_min": 5.0, "macd_hist_min": -0.004,
        "pullback_lookback": 24, "pullback_min_depth": 0.08,
        "pullback_max_depth": 0.22, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.015, "pullback_rsi_max": 78.0,
        "fast_mid_min": 0.013, "mid_slow_min": 0.025,
        "slow_price_buffer": 0.003, "ret20_min": -0.01,
        "momentum_rsi_min": 50.0, "momentum_rsi_max": 87.0,
        "momentum_macd_min": -0.013, "momentum_adx_min": 26.0,
        "stop_loss": 0.12, "trailing_stop": 0.045,
        "exit_mid_buffer": 0.015, "atr_trail_mult": 0.65,
        "take_profit": 0.335, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("explore_risk_ma_120", p))

    # Explore: take_profit=0 (no take profit, ride trends longer)
    p = default_params()
    p.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.012, "risk_exit_buffer": 0.0,
        "risk_slope_window": 30, "risk_slope_min": -0.002,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.20,
        "risk_cooldown": 10,
        "breakout_window": 30, "breakout_buffer": 0.003,
        "volume_ma": 30, "volume_ratio": 1.5,
        "rsi_entry_min": 48.0, "rsi_entry_max": 74.0,
        "adx_min": 5.0, "macd_hist_min": -0.004,
        "pullback_lookback": 24, "pullback_min_depth": 0.085,
        "pullback_max_depth": 0.22, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.017, "pullback_rsi_max": 78.0,
        "fast_mid_min": 0.013, "mid_slow_min": 0.026,
        "slow_price_buffer": 0.003, "ret20_min": -0.01,
        "momentum_rsi_min": 51.0, "momentum_rsi_max": 87.0,
        "momentum_macd_min": -0.013, "momentum_adx_min": 26.0,
        "stop_loss": 0.12, "trailing_stop": 0.045,
        "exit_mid_buffer": 0.016, "atr_trail_mult": 0.65,
        "take_profit": 0.0, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("explore_no_take_profit", p))

    # Explore: higher volume_ratio + tighter breakout
    p = default_params()
    p.update({
        "fast_ma": 30, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.013, "risk_exit_buffer": 0.001,
        "risk_slope_window": 30, "risk_slope_min": -0.002,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.20,
        "risk_cooldown": 10,
        "breakout_window": 25, "breakout_buffer": 0.005,
        "volume_ma": 20, "volume_ratio": 2.0,
        "rsi_entry_min": 48.0, "rsi_entry_max": 73.0,
        "adx_min": 8.0, "macd_hist_min": -0.003,
        "pullback_lookback": 24, "pullback_min_depth": 0.085,
        "pullback_max_depth": 0.22, "rebound_window": 3, "rebound_min": 0.01,
        "pullback_ma_buffer": 0.015, "pullback_rsi_max": 76.0,
        "fast_mid_min": 0.014, "mid_slow_min": 0.027,
        "slow_price_buffer": 0.003, "ret20_min": -0.01,
        "momentum_rsi_min": 51.0, "momentum_rsi_max": 86.0,
        "momentum_macd_min": -0.012, "momentum_adx_min": 27.0,
        "stop_loss": 0.12, "trailing_stop": 0.045,
        "exit_mid_buffer": 0.015, "atr_trail_mult": 0.65,
        "take_profit": 0.35, "min_hold": 2, "cooldown": 2,
    })
    seeds.append(("explore_high_volume", p))

    return seeds


def random_params_v2(rng: random.Random) -> Dict[str, Any]:
    """Generate random params narrowed around the winning region."""
    p = default_params()

    # Narrowed MA choices around the winning region
    p["fast_ma"] = rng.choice([15, 20, 25, 30, 40])
    p["mid_ma"] = rng.choice([60, 80, 100, 120])
    # Enforce mid >= fast + 20
    valid_mid = [x for x in [60, 80, 100, 120] if x >= p["fast_ma"] + 20]
    if not valid_mid:
        valid_mid = [max(p["fast_ma"] + 20, 100)]
    p["mid_ma"] = rng.choice(valid_mid)
    p["slow_ma"] = rng.choice([x for x in [80, 100, 120, 160, 200] if x >= p["mid_ma"] + 20] or [120])
    p["risk_ma"] = rng.choice([80, 100, 120, 160])

    # Narrowed around winning values
    p["risk_buffer"] = rng.uniform(0.005, 0.02)
    p["risk_exit_buffer"] = rng.uniform(0.0, 0.005)
    p["risk_slope_window"] = rng.choice([5, 10, 15, 20, 30])
    p["risk_slope_min"] = rng.uniform(-0.005, 0.005)
    p["risk_drawdown_window"] = rng.choice([30, 40, 60])
    p["risk_drawdown_limit"] = rng.uniform(0.10, 0.25)
    p["risk_cooldown"] = rng.choice([5, 10, 15, 20, 30, 40])

    p["breakout_window"] = rng.choice([20, 25, 30, 40])
    p["breakout_buffer"] = rng.uniform(0.001, 0.006)
    p["volume_ma"] = rng.choice([10, 20, 30])
    p["volume_ratio"] = rng.uniform(0.8, 2.0)
    p["rsi_entry_min"] = rng.uniform(44, 52)
    p["rsi_entry_max"] = rng.uniform(70, 78)
    p["adx_min"] = rng.uniform(2, 15)
    p["macd_hist_min"] = rng.uniform(-0.01, 0.005)

    p["pullback_lookback"] = rng.choice([16, 20, 24, 30])
    p["pullback_min_depth"] = rng.uniform(0.05, 0.10)
    p["pullback_max_depth"] = rng.uniform(max(p["pullback_min_depth"] + 0.03, 0.10), 0.25)
    p["rebound_window"] = rng.choice([2, 3, 4, 5])
    p["rebound_min"] = rng.uniform(0.005, 0.02)
    p["pullback_ma_buffer"] = rng.uniform(0.005, 0.025)
    p["pullback_rsi_max"] = rng.uniform(72, 82)

    p["fast_mid_min"] = rng.uniform(0.005, 0.02)
    p["mid_slow_min"] = rng.uniform(0.015, 0.035)
    p["slow_price_buffer"] = rng.uniform(-0.01, 0.01)
    p["ret20_min"] = rng.uniform(-0.03, 0.02)

    p["momentum_rsi_min"] = rng.uniform(48, 54)
    p["momentum_rsi_max"] = rng.uniform(82, 90)
    p["momentum_macd_min"] = rng.uniform(-0.02, 0.0)
    p["momentum_adx_min"] = rng.uniform(20, 32)

    # Most impactful parameters - wider range
    p["stop_loss"] = rng.uniform(0.06, 0.18)
    p["trailing_stop"] = rng.uniform(0.03, 0.07)
    p["atr_trail_mult"] = rng.uniform(0.0, 1.5)
    p["exit_mid_buffer"] = rng.uniform(0.008, 0.02)

    p["take_profit"] = rng.choice([0.0, 0.0, rng.uniform(0.20, 0.50)])
    p["min_hold"] = rng.choice([1, 2, 2, 3])
    p["cooldown"] = rng.choice([0, 2, 2, 3, 5])

    return p


def mutate_v2(rng: random.Random, base: Dict[str, Any], strength: float) -> Dict[str, Any]:
    """Mutate with focus on the most impactful parameters."""
    p = dict(base)

    # High-impact parameters: mutate with higher probability
    high_impact = {
        "trailing_stop": (0.025, 0.08),
        "stop_loss": (0.05, 0.20),
        "risk_drawdown_limit": (0.08, 0.25),
        "risk_buffer": (0.003, 0.025),
        "take_profit": (-0.01, 0.50),  # allow 0.0
        "risk_exit_buffer": (0.0, 0.008),
    }
    for k, (lo, hi) in high_impact.items():
        if rng.random() < 0.85:
            span = hi - lo
            val = float(p[k]) + rng.gauss(0, span * 0.10 * strength)
            if k == "take_profit":
                # Allow 0.0 explicitly
                p[k] = 0.0 if val < 0.01 else min(hi, max(0.15, val))
            else:
                p[k] = min(hi, max(lo, val))

    # Medium impact parameters
    medium_impact = {
        "breakout_buffer": (0.0, 0.008),
        "volume_ratio": (0.5, 2.5),
        "rsi_entry_min": (42, 55),
        "rsi_entry_max": (68, 80),
        "adx_min": (0, 18),
        "macd_hist_min": (-0.015, 0.01),
        "fast_mid_min": (0.0, 0.025),
        "mid_slow_min": (0.01, 0.04),
        "exit_mid_buffer": (0.005, 0.025),
        "atr_trail_mult": (0.0, 2.0),
        "risk_slope_min": (-0.008, 0.008),
        "pullback_min_depth": (0.04, 0.12),
        "pullback_max_depth": (0.08, 0.28),
    }
    for k, (lo, hi) in medium_impact.items():
        if rng.random() < 0.60:
            span = hi - lo
            p[k] = min(hi, max(lo, float(p[k]) + rng.gauss(0, span * 0.08 * strength)))

    # Low impact parameters
    low_impact_ranges = {
        "slow_price_buffer": (-0.02, 0.015),
        "ret20_min": (-0.04, 0.03),
        "momentum_rsi_min": (46, 56),
        "momentum_rsi_max": (80, 92),
        "momentum_macd_min": (-0.025, 0.005),
        "momentum_adx_min": (18, 35),
        "rebound_min": (0.0, 0.025),
        "pullback_ma_buffer": (0.0, 0.03),
        "pullback_rsi_max": (70, 84),
    }
    for k, (lo, hi) in low_impact_ranges.items():
        if rng.random() < 0.35:
            span = hi - lo
            p[k] = min(hi, max(lo, float(p[k]) + rng.gauss(0, span * 0.06 * strength)))

    # Integer parameters
    int_choices = {
        "fast_ma": [15, 20, 25, 30, 40],
        "mid_ma": [60, 80, 100, 120],
        "slow_ma": [80, 100, 120, 160, 200],
        "risk_ma": [80, 100, 120, 160],
        "risk_slope_window": [5, 10, 15, 20, 30],
        "risk_drawdown_window": [30, 40, 60],
        "risk_cooldown": [5, 10, 15, 20, 30, 40],
        "breakout_window": [20, 25, 30, 40],
        "volume_ma": [10, 20, 30],
        "pullback_lookback": [16, 20, 24, 30],
        "rebound_window": [2, 3, 4, 5],
        "min_hold": [1, 2, 3],
        "cooldown": [0, 2, 3, 5],
    }
    for k, choices in int_choices.items():
        if rng.random() < 0.15 * strength:
            p[k] = rng.choice(choices)

    # Enforce MA ordering
    if p["mid_ma"] < p["fast_ma"] + 20:
        valid = [x for x in int_choices["mid_ma"] if x >= p["fast_ma"] + 20]
        p["mid_ma"] = min(valid) if valid else 100
    if p["slow_ma"] < p["mid_ma"] + 20:
        valid = [x for x in int_choices["slow_ma"] if x >= p["mid_ma"] + 20]
        p["slow_ma"] = min(valid) if valid else 120
    if p["pullback_max_depth"] <= p["pullback_min_depth"]:
        p["pullback_max_depth"] = min(0.30, p["pullback_min_depth"] + 0.04)

    return p


def experiment_stream_v2(rng: random.Random, total: int) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Generate experiments: seeds from Round 1 top results + defensive seeds + random."""
    # Round 1 top-3 as seeds
    for i, params in enumerate(round1_top_params()):
        yield f"r1_top{i+1}", params

    # Defensive/explore seeds
    for name, params in defensive_seeds():
        yield name, params

    # Random in narrowed ranges
    remaining = max(0, total - 3 - len(defensive_seeds()))
    for _ in range(int(remaining * 0.65)):
        yield "random_v2", random_params_v2(rng)

    # Last ~35% will be filled by refinement phase
    return


def evaluate(df: pd.DataFrame, windows: List[Window], params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    results = [simulate(df, w, params) for w in windows]
    return aggregate(results), results


def run_search(total: int, seed: int, out_dir: Path) -> Dict[str, Any]:
    rng = random.Random(seed)
    df = load_data()
    windows = make_windows(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_path = out_dir / "experiments.jsonl"
    best: List[Dict[str, Any]] = []
    done = 0

    print(f"[INFO] Data: {len(df)} rows, {len(windows)} windows", flush=True)
    print(f"[INFO] Running {total} experiments (Round 2 - Focused)...", flush=True)

    random_count = int(total * 0.65)
    seed_count = 3 + len(defensive_seeds())  # 3 top + 8 defensive = 11

    with exp_path.open("w", encoding="utf-8") as f:
        # Phase 1: Seeds + Random exploration
        for source, params in experiment_stream_v2(rng, total):
            agg, window_results = evaluate(df, windows, params)
            done += 1
            rec = {"experiment": done, "phase": "seed_random", "source": source, "params": params, "aggregate": agg}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:50]
            if done % 200 == 0:
                print(f"[seed/random] {done}/{total}, best_score={best[0]['aggregate']['score']:.4f}, "
                      f"best_return={best[0]['aggregate']['return_mean']:.2f}%, "
                      f"best_dd={best[0]['aggregate']['max_drawdown_mean']:.2f}%", flush=True)

        # Phase 2: Intensive refinement around top results
        while done < total:
            # Pick from top-20 with bias toward top
            idx = min(int(rng.expovariate(1.0 / 5.0)), min(19, len(best) - 1))
            parent = best[idx]
            params = mutate_v2(rng, parent["params"], strength=max(0.2, 1.0 - done / total * 0.8))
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
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:50]
            if done % 200 == 0:
                print(f"[refine] {done}/{total}, best_score={best[0]['aggregate']['score']:.4f}, "
                      f"best_return={best[0]['aggregate']['return_mean']:.2f}%, "
                      f"best_dd={best[0]['aggregate']['max_drawdown_mean']:.2f}%", flush=True)

    # Write final report
    top10 = best[:10]
    report = {
        "round": 2,
        "timestamp": datetime.now().isoformat(),
        "total_experiments": done,
        "windows_count": len(windows),
        "seed_strategy": "r1_top3 + 8 defensive/explore seeds + narrowed random + refined mutation",
        "top10": [
            {
                "rank": i + 1,
                "experiment": r["experiment"],
                "source": r.get("source", ""),
                "score": r["aggregate"]["score"],
                "return_mean": r["aggregate"]["return_mean"],
                "excess_mean": r["aggregate"]["excess_mean"],
                "max_drawdown_mean": r["aggregate"]["max_drawdown_mean"],
                "max_drawdown_p90": r["aggregate"]["max_drawdown_p90"],
                "positive_windows_pct": r["aggregate"]["positive_windows_pct"],
                "beat_benchmark_pct": r["aggregate"]["beat_benchmark_pct"],
                "by_window_label": r["aggregate"]["by_window_label"],
                "params": r["params"],
            }
            for i, r in enumerate(top10)
        ],
    }

    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] {done} experiments completed.")
    print(f"[RESULT] Top score: {top10[0]['aggregate']['score']:.4f}")
    print(f"[RESULT] Top return_mean: {top10[0]['aggregate']['return_mean']:.2f}%")
    print(f"[RESULT] Top excess_mean: {top10[0]['aggregate']['excess_mean']:.2f}%")
    print(f"[RESULT] Top max_drawdown_mean: {top10[0]['aggregate']['max_drawdown_mean']:.2f}%")
    print(f"[RESULT] Report saved to: {report_path}")

    try:
        METABOT_OUT.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(report_path, METABOT_OUT / "hstech_report_v2.json")
        print(f"[RESULT] Report copied to metabot outputs")
    except Exception as e:
        print(f"[WARN] Could not copy to metabot outputs: {e}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Round 2: Focused search for 恒生科技ETF")
    parser.add_argument("-n", "--total", type=int, default=5000, help="Total experiments")
    parser.add_argument("-s", "--seed", type=int, default=123, help="Random seed")
    parser.add_argument("-o", "--out", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else OUT_ROOT / f"hstech_search_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report = run_search(args.total, args.seed, out_dir)

    print(f"\n=== Top 3 Strategies (Round 2) ===")
    for i, s in enumerate(report["top10"][:3]):
        print(f"\n#{i+1} score={s['score']:.4f} return={s['return_mean']:.2f}% "
              f"excess={s['excess_mean']:.2f}% dd={s['max_drawdown_mean']:.2f}% "
              f"beat_bench={s['beat_benchmark_pct']:.0f}%")
        print(f"  params: fast_ma={s['params']['fast_ma']} mid_ma={s['params']['mid_ma']} "
              f"slow_ma={s['params']['slow_ma']} risk_ma={s['params']['risk_ma']}")
        print(f"  stop_loss={s['params']['stop_loss']:.3f} trailing={s['params']['trailing_stop']:.3f} "
              f"cooldown={s['params']['cooldown']} take_profit={s['params'].get('take_profit', 0):.3f}")
        print(f"  source: {s.get('source', 'unknown')}")


if __name__ == "__main__":
    main()
