#!/usr/bin/env python3
"""Round 3: Ultra-focused refinement for 恒生科技ETF (513180).

Round 2 improvements over Round 1:
- Score: -1.63 -> -1.15 (improved)
- Return: 9.30% -> 9.84%
- Beat benchmark: 74% -> 77%
- half_year win%: 15.79% -> 21.05%
- Key change: fast_ma 30->20, breakout_window 30->20, min_hold 2->3

Round 3 strategy:
- Seed with Round 2 top result (fast_ma=20 variant)
- Explore even narrower ranges around the winning configuration
- Try fast_ma in [15, 20, 25] range (did 20 win because it's faster?)
- Push half_year performance harder
- Increase mutation intensity on stop_loss/trailing_stop
- Try slight variations in take_profit around 0.32
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from hstech_rule_search import (
    Window, load_data, make_windows, aggregate, simulate, default_params,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "backend" / "database" / "stockData" / "513180.csv"
OUT_ROOT = ROOT / "backend" / "rule_backtest" / "experiments"
METABOT_OUT = Path("/tmp/metabot-outputs-lzd-wsl/oc_3c9e7ccbaff1565c583b07a4de866569")


def round2_top_params() -> List[Dict[str, Any]]:
    """Round 2 top result as seed."""
    p = default_params()
    p.update({
        "fast_ma": 20, "mid_ma": 100, "slow_ma": 120, "risk_ma": 160,
        "risk_buffer": 0.01395, "risk_exit_buffer": 0.0006,
        "risk_slope_window": 30, "risk_slope_min": -0.00195,
        "risk_drawdown_window": 40, "risk_drawdown_limit": 0.2309,
        "risk_cooldown": 10,
        "breakout_window": 20, "breakout_buffer": 0.00345,
        "volume_ma": 30, "volume_ratio": 1.565,
        "rsi_entry_min": 47.42, "rsi_entry_max": 73.63,
        "adx_min": 4.97, "macd_hist_min": -0.00389,
        "pullback_lookback": 24, "pullback_min_depth": 0.0815,
        "pullback_max_depth": 0.2110, "rebound_window": 2, "rebound_min": 0.01105,
        "pullback_ma_buffer": 0.01520, "pullback_rsi_max": 79.24,
        "fast_mid_min": 0.01457, "mid_slow_min": 0.02654,
        "slow_price_buffer": 0.00388, "ret20_min": -0.01037,
        "momentum_rsi_min": 50.69, "momentum_rsi_max": 86.84,
        "momentum_macd_min": -0.01264, "momentum_adx_min": 26.14,
        "stop_loss": 0.1008, "trailing_stop": 0.04283,
        "exit_mid_buffer": 0.01554, "atr_trail_mult": 0.589,
        "take_profit": 0.3206, "min_hold": 3, "cooldown": 2,
    })
    return [p]


def explore_seeds() -> List[Tuple[str, Dict[str, Any]]]:
    """Seeds exploring variations around Round 2 best."""
    seeds = []
    base = round2_top_params()[0]

    # Variant 1: Try fast_ma=15 (even faster)
    p = dict(base)
    p["fast_ma"] = 15
    p["fast_mid_min"] = 0.012
    p["breakout_window"] = 15
    seeds.append(("explore_fast15", p))

    # Variant 2: Try fast_ma=25
    p = dict(base)
    p["fast_ma"] = 25
    p["fast_mid_min"] = 0.013
    seeds.append(("explore_fast25", p))

    # Variant 3: Tighter trailing (0.035)
    p = dict(base)
    p["trailing_stop"] = 0.035
    p["stop_loss"] = 0.09
    p["atr_trail_mult"] = 0.4
    seeds.append(("explore_tight_trail", p))

    # Variant 4: Wider trailing (0.055)
    p = dict(base)
    p["trailing_stop"] = 0.055
    p["stop_loss"] = 0.12
    p["atr_trail_mult"] = 0.8
    seeds.append(("explore_wide_trail", p))

    # Variant 5: Higher take_profit
    p = dict(base)
    p["take_profit"] = 0.45
    p["stop_loss"] = 0.11
    seeds.append(("explore_higher_tp", p))

    # Variant 6: No take_profit, ride longer
    p = dict(base)
    p["take_profit"] = 0.0
    p["trailing_stop"] = 0.05
    seeds.append(("explore_no_tp", p))

    # Variant 7: Lower risk_ma=120
    p = dict(base)
    p["risk_ma"] = 120
    p["risk_buffer"] = 0.01
    p["risk_drawdown_limit"] = 0.18
    seeds.append(("explore_risk120", p))

    # Variant 8: Higher volume filter
    p = dict(base)
    p["volume_ratio"] = 2.0
    p["volume_ma"] = 20
    p["breakout_buffer"] = 0.005
    seeds.append(("explore_high_vol", p))

    # Variant 9: Lower cooldown, more trades
    p = dict(base)
    p["cooldown"] = 0
    p["min_hold"] = 2
    p["risk_cooldown"] = 5
    seeds.append(("explore_more_trades", p))

    # Variant 10: Higher cooldown, fewer but better trades
    p = dict(base)
    p["cooldown"] = 5
    p["min_hold"] = 5
    p["risk_cooldown"] = 20
    p["rsi_entry_min"] = 50
    p["adx_min"] = 10
    seeds.append(("explore_fewer_trades", p))

    # Variant 11: mid_ma=80
    p = dict(base)
    p["mid_ma"] = 80
    p["slow_ma"] = 120
    p["mid_slow_min"] = 0.02
    seeds.append(("explore_mid80", p))

    # Variant 12: slow_ma=160
    p = dict(base)
    p["slow_ma"] = 160
    p["mid_slow_min"] = 0.025
    p["slow_price_buffer"] = 0.0
    seeds.append(("explore_slow160", p))

    # Variant 13: Slightly relaxed entry (more opportunities)
    p = dict(base)
    p["rsi_entry_min"] = 44.0
    p["adx_min"] = 2.0
    p["macd_hist_min"] = -0.008
    p["breakout_buffer"] = 0.002
    seeds.append(("explore_relaxed_entry", p))

    # Variant 14: Stricter entry (fewer but higher quality)
    p = dict(base)
    p["rsi_entry_min"] = 52.0
    p["adx_min"] = 10.0
    p["macd_hist_min"] = 0.0
    p["volume_ratio"] = 1.8
    seeds.append(("explore_strict_entry", p))

    return seeds


def random_params_v3(rng: random.Random) -> Dict[str, Any]:
    """Generate random params in ultra-narrow range around the winning region."""
    p = default_params()

    # Very narrow MA choices
    p["fast_ma"] = rng.choice([15, 20, 25, 30])
    p["mid_ma"] = rng.choice([80, 100, 120])
    valid_mid = [x for x in [80, 100, 120] if x >= p["fast_ma"] + 20]
    if not valid_mid:
        valid_mid = [max(p["fast_ma"] + 20, 80)]
    p["mid_ma"] = rng.choice(valid_mid)
    p["slow_ma"] = rng.choice([x for x in [100, 120, 160] if x >= p["mid_ma"] + 20] or [120])
    p["risk_ma"] = rng.choice([100, 120, 160])

    # Ultra-narrow around winning values
    p["risk_buffer"] = rng.uniform(0.008, 0.020)
    p["risk_exit_buffer"] = rng.uniform(0.0, 0.003)
    p["risk_slope_window"] = rng.choice([15, 20, 30])
    p["risk_slope_min"] = rng.uniform(-0.004, 0.002)
    p["risk_drawdown_window"] = rng.choice([30, 40, 60])
    p["risk_drawdown_limit"] = rng.uniform(0.15, 0.28)
    p["risk_cooldown"] = rng.choice([5, 10, 15, 20])

    p["breakout_window"] = rng.choice([15, 20, 25, 30])
    p["breakout_buffer"] = rng.uniform(0.001, 0.006)
    p["volume_ma"] = rng.choice([20, 30])
    p["volume_ratio"] = rng.uniform(1.0, 2.2)
    p["rsi_entry_min"] = rng.uniform(44, 52)
    p["rsi_entry_max"] = rng.uniform(70, 77)
    p["adx_min"] = rng.uniform(2, 12)
    p["macd_hist_min"] = rng.uniform(-0.008, 0.002)

    p["pullback_lookback"] = rng.choice([20, 24, 30])
    p["pullback_min_depth"] = rng.uniform(0.06, 0.10)
    p["pullback_max_depth"] = rng.uniform(max(p["pullback_min_depth"] + 0.03, 0.12), 0.25)
    p["rebound_window"] = rng.choice([2, 3, 4])
    p["rebound_min"] = rng.uniform(0.006, 0.018)
    p["pullback_ma_buffer"] = rng.uniform(0.010, 0.022)
    p["pullback_rsi_max"] = rng.uniform(75, 82)

    p["fast_mid_min"] = rng.uniform(0.010, 0.020)
    p["mid_slow_min"] = rng.uniform(0.020, 0.035)
    p["slow_price_buffer"] = rng.uniform(-0.005, 0.010)
    p["ret20_min"] = rng.uniform(-0.02, 0.005)

    p["momentum_rsi_min"] = rng.uniform(48, 54)
    p["momentum_rsi_max"] = rng.uniform(84, 90)
    p["momentum_macd_min"] = rng.uniform(-0.018, -0.005)
    p["momentum_adx_min"] = rng.uniform(22, 30)

    # Core parameters - most impact
    p["stop_loss"] = rng.uniform(0.07, 0.14)
    p["trailing_stop"] = rng.uniform(0.030, 0.055)
    p["atr_trail_mult"] = rng.uniform(0.2, 1.0)
    p["exit_mid_buffer"] = rng.uniform(0.010, 0.020)
    p["take_profit"] = rng.choice([0.0, rng.uniform(0.25, 0.45)])
    p["min_hold"] = rng.choice([2, 3, 3, 4])
    p["cooldown"] = rng.choice([0, 2, 3])

    return p


def mutate_v3(rng: random.Random, base: Dict[str, Any], strength: float) -> Dict[str, Any]:
    """Ultra-focused mutation."""
    p = dict(base)

    # Core parameters - highest mutation rate
    core = {
        "trailing_stop": (0.025, 0.065),
        "stop_loss": (0.06, 0.16),
        "risk_drawdown_limit": (0.12, 0.28),
        "risk_buffer": (0.005, 0.025),
        "take_profit": (-0.01, 0.50),
        "risk_exit_buffer": (0.0, 0.005),
        "atr_trail_mult": (0.1, 1.2),
        "exit_mid_buffer": (0.008, 0.022),
    }
    for k, (lo, hi) in core.items():
        if rng.random() < 0.80:
            span = hi - lo
            val = float(p[k]) + rng.gauss(0, span * 0.08 * strength)
            if k == "take_profit":
                p[k] = 0.0 if val < 0.01 else min(hi, max(0.20, val))
            else:
                p[k] = min(hi, max(lo, val))

    # Entry parameters
    entry = {
        "breakout_buffer": (0.0, 0.008),
        "volume_ratio": (0.8, 2.5),
        "rsi_entry_min": (42, 55),
        "rsi_entry_max": (68, 78),
        "adx_min": (0, 15),
        "macd_hist_min": (-0.01, 0.005),
        "fast_mid_min": (0.005, 0.025),
        "mid_slow_min": (0.015, 0.04),
    }
    for k, (lo, hi) in entry.items():
        if rng.random() < 0.50:
            span = hi - lo
            p[k] = min(hi, max(lo, float(p[k]) + rng.gauss(0, span * 0.06 * strength)))

    # Secondary parameters
    secondary = {
        "risk_slope_min": (-0.006, 0.004),
        "pullback_min_depth": (0.04, 0.12),
        "pullback_max_depth": (0.10, 0.28),
        "pullback_ma_buffer": (0.005, 0.025),
        "pullback_rsi_max": (72, 84),
        "rebound_min": (0.0, 0.02),
        "slow_price_buffer": (-0.01, 0.015),
        "ret20_min": (-0.03, 0.01),
        "momentum_rsi_min": (46, 56),
        "momentum_rsi_max": (82, 92),
        "momentum_macd_min": (-0.025, 0.0),
        "momentum_adx_min": (18, 32),
    }
    for k, (lo, hi) in secondary.items():
        if rng.random() < 0.30:
            span = hi - lo
            p[k] = min(hi, max(lo, float(p[k]) + rng.gauss(0, span * 0.05 * strength)))

    # Integer parameters - low mutation rate
    int_choices = {
        "fast_ma": [15, 20, 25, 30],
        "mid_ma": [80, 100, 120],
        "slow_ma": [100, 120, 160],
        "risk_ma": [100, 120, 160],
        "risk_slope_window": [15, 20, 30],
        "risk_drawdown_window": [30, 40, 60],
        "risk_cooldown": [5, 10, 15, 20],
        "breakout_window": [15, 20, 25, 30],
        "volume_ma": [20, 30],
        "pullback_lookback": [20, 24, 30],
        "rebound_window": [2, 3, 4],
        "min_hold": [2, 3, 4],
        "cooldown": [0, 2, 3],
    }
    for k, choices in int_choices.items():
        if rng.random() < 0.10 * strength:
            p[k] = rng.choice(choices)

    # Enforce ordering
    if p["mid_ma"] < p["fast_ma"] + 20:
        valid = [x for x in int_choices["mid_ma"] if x >= p["fast_ma"] + 20]
        p["mid_ma"] = min(valid) if valid else 100
    if p["slow_ma"] < p["mid_ma"] + 20:
        valid = [x for x in int_choices["slow_ma"] if x >= p["mid_ma"] + 20]
        p["slow_ma"] = min(valid) if valid else 120
    if p["pullback_max_depth"] <= p["pullback_min_depth"]:
        p["pullback_max_depth"] = min(0.30, p["pullback_min_depth"] + 0.04)

    return p


def run_search(total: int, seed: int, out_dir: Path) -> Dict[str, Any]:
    rng = random.Random(seed)
    df = load_data()
    windows = make_windows(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_path = out_dir / "experiments.jsonl"
    best: List[Dict[str, Any]] = []
    done = 0

    print(f"[INFO] Data: {len(df)} rows, {len(windows)} windows", flush=True)
    print(f"[INFO] Running {total} experiments (Round 3 - Ultra-focused)...", flush=True)

    with exp_path.open("w", encoding="utf-8") as f:
        # Phase 1: Seeds
        for name, params in explore_seeds():
            agg, _ = simulate_all(df, windows, params)
            done += 1
            rec = {"experiment": done, "phase": "seed", "source": name, "params": params, "aggregate": agg}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:60]

        # Phase 2: Random in narrow ranges (60%)
        random_count = int(total * 0.60)
        for _ in range(random_count):
            params = random_params_v3(rng)
            agg, _ = simulate_all(df, windows, params)
            done += 1
            rec = {"experiment": done, "phase": "random", "source": "random_v3", "params": params, "aggregate": agg}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:60]
            if done % 200 == 0:
                print(f"[random] {done}/{total}, best_score={best[0]['aggregate']['score']:.4f}, "
                      f"best_return={best[0]['aggregate']['return_mean']:.2f}%, "
                      f"best_dd={best[0]['aggregate']['max_drawdown_mean']:.2f}%", flush=True)

        # Phase 3: Refinement (remaining)
        while done < total:
            idx = min(int(rng.expovariate(1.0 / 4.0)), min(25, len(best) - 1))
            parent = best[idx]
            params = mutate_v3(rng, parent["params"], strength=max(0.15, 0.8 - done / total * 0.7))
            agg, _ = simulate_all(df, windows, params)
            done += 1
            rec = {
                "experiment": done, "phase": "refine",
                "source": f"mutate_{parent['experiment']}",
                "params": params, "aggregate": agg,
            }
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            best.append(rec)
            best = sorted(best, key=lambda r: r["aggregate"].get("score", -1e9), reverse=True)[:60]
            if done % 200 == 0:
                print(f"[refine] {done}/{total}, best_score={best[0]['aggregate']['score']:.4f}, "
                      f"best_return={best[0]['aggregate']['return_mean']:.2f}%, "
                      f"best_dd={best[0]['aggregate']['max_drawdown_mean']:.2f}%", flush=True)

    # Write report
    top10 = best[:10]
    report = {
        "round": 3,
        "timestamp": datetime.now().isoformat(),
        "total_experiments": done,
        "windows_count": len(windows),
        "seed_strategy": "r2_top1 + 14 explore seeds + ultra-narrow random + focused mutation",
        "top10": [
            {
                "rank": i + 1, "experiment": r["experiment"], "source": r.get("source", ""),
                "score": r["aggregate"]["score"], "return_mean": r["aggregate"]["return_mean"],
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
        shutil.copy2(report_path, METABOT_OUT / "hstech_report_v3.json")
    except Exception:
        pass

    return report


def simulate_all(df, windows, params):
    results = [simulate(df, w, params) for w in windows]
    return aggregate(results), results


def main():
    parser = argparse.ArgumentParser(description="Round 3: Ultra-focused search for 恒生科技ETF")
    parser.add_argument("-n", "--total", type=int, default=5000)
    parser.add_argument("-s", "--seed", type=int, default=777)
    parser.add_argument("-o", "--out", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else OUT_ROOT / f"hstech_search_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report = run_search(args.total, args.seed, out_dir)

    print(f"\n=== Top 3 Strategies (Round 3) ===")
    for i, s in enumerate(report["top10"][:3]):
        print(f"\n#{i+1} score={s['score']:.4f} return={s['return_mean']:.2f}% "
              f"excess={s['excess_mean']:.2f}% dd={s['max_drawdown_mean']:.2f}% "
              f"beat_bench={s['beat_benchmark_pct']:.0f}%")
        print(f"  params: fast_ma={s['params']['fast_ma']} mid_ma={s['params']['mid_ma']} "
              f"slow_ma={s['params']['slow_ma']} risk_ma={s['params']['risk_ma']}")
        print(f"  stop_loss={s['params']['stop_loss']:.3f} trailing={s['params']['trailing_stop']:.3f} "
              f"cooldown={s['params']['cooldown']} take_profit={s['params'].get('take_profit', 0):.3f}")
        print(f"  min_hold={s['params']['min_hold']} source={s.get('source', 'unknown')}")


if __name__ == "__main__":
    main()
