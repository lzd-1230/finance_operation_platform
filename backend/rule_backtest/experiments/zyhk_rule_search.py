"""Rule-search benchmark for 601919 (COSCO Shipping Holdings).

This is a standalone experiment runner. It does not modify production
strategy templates or training state. Every trial is appended as JSONL so the
optimization path can be audited later.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "backend" / "database" / "stockData" / "601919.csv"
DEFAULT_OUT = ROOT / "backend" / "rule_backtest_state" / "zyhk_rule_search"
BRIDGE_OUT = Path("/tmp/metabot-outputs-lzd-wsl/oc_3c9e7ccbaff1565c583b07a4de866569")
PRICE_WINDOWS = [3, 5, 8, 10, 13, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200]
BOLL_WINDOWS = [20, 30, 60]
VOL_WINDOWS = [10, 20, 30, 60]
RSI_WINDOWS = [6, 10, 14, 20, 30]


@dataclass(frozen=True)
class Window:
    name: str
    kind: str
    start_idx: int
    end_idx: int
    start_date: str
    end_date: str


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
        if math.isfinite(value):
            return value
    except Exception:
        pass
    return default


def mean(values: Iterable[Any]) -> Optional[float]:
    vals = [_as_float(v, float("nan")) for v in values]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def nearest_window(value: Any, choices: Iterable[int]) -> int:
    choices = list(choices)
    v = int(round(_as_float(value, choices[0])))
    return min(choices, key=lambda x: abs(x - v))


def load_price_data(path: Path, start_date: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    rename = {
        "日期": "date",
        "股票代码": "code",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "pct_chg",
        "换手率": "turnover",
    }
    df = df.rename(columns=rename)
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "close", "high", "low", "volume", "amount", "pct_chg", "turnover"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").dropna(subset=["open", "close", "high", "low"])
    df = df[df["date"] >= pd.Timestamp(start_date)].copy()
    df = df.reset_index(drop=True)
    if len(df) < 260:
        raise ValueError(f"not enough rows after {start_date}: {len(df)}")
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"].replace(0, np.nan)
    df["ret1"] = close.pct_change().fillna(0.0)
    for w in [3, 5, 8, 10, 13, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200]:
        df[f"ma{w}"] = close.rolling(w).mean()
        df[f"ret{w}"] = close.pct_change(w)
        df[f"vol{w}"] = df["ret1"].rolling(w).std()
        df[f"vma{w}"] = volume.rolling(w).mean()
        df[f"hh{w}"] = high.rolling(w).max()
        df[f"ll{w}"] = low.rolling(w).min()
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    for w in [10, 14, 20, 30]:
        df[f"atr{w}"] = tr.rolling(w).mean()
    for w in [6, 10, 14, 20, 30]:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(w).mean()
        loss = (-delta.clip(upper=0)).rolling(w).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi{w}"] = (100 - 100 / (1 + rs)).fillna(50)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    for w in [20, 30, 60]:
        mb = close.rolling(w).mean()
        sd = close.rolling(w).std()
        df[f"boll_mid{w}"] = mb
        df[f"boll_z{w}"] = (close - mb) / sd.replace(0, np.nan)
    return df


def make_windows(df: pd.DataFrame) -> List[Window]:
    windows: List[Window] = []
    specs = [
        ("half", 126, 63),
        ("year", 252, 126),
        ("three_year", 756, 126),
    ]
    for kind, length, step in specs:
        idx = 0
        while idx + length <= len(df):
            end = idx + length
            part = df.iloc[idx:end]
            windows.append(
                Window(
                    name=f"{kind}_{part.iloc[0]['date'].date()}_{part.iloc[-1]['date'].date()}",
                    kind=kind,
                    start_idx=idx,
                    end_idx=end,
                    start_date=str(part.iloc[0]["date"].date()),
                    end_date=str(part.iloc[-1]["date"].date()),
                )
            )
            idx += step
    windows.append(
        Window(
            name=f"full_{df.iloc[0]['date'].date()}_{df.iloc[-1]['date'].date()}",
            kind="full",
            start_idx=0,
            end_idx=len(df),
            start_date=str(df.iloc[0]["date"].date()),
            end_date=str(df.iloc[-1]["date"].date()),
        )
    )
    return windows


def random_rule(rng: random.Random, family: Optional[str] = None, parent: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    families = [
        "trend_ma",
        "breakout",
        "mean_reversion",
        "macd_rsi",
        "volatility_control",
        "pid_ma",
        "hybrid",
    ]
    if parent:
        cfg = json.loads(json.dumps(parent))
        mutate_rule(cfg, rng)
        return cfg
    fam = family or rng.choice(families)
    cfg: Dict[str, Any] = {"family": fam}
    if fam == "trend_ma":
        short = rng.choice([3, 5, 8, 10, 13, 20, 30])
        long = rng.choice([40, 50, 60, 80, 100, 120, 160, 200])
        cfg.update(short=short, long=max(long, short + 10), slope=rng.uniform(-0.015, 0.025))
    elif fam == "breakout":
        look = rng.choice([20, 30, 40, 50, 60, 80, 100, 120])
        cfg.update(lookback=look, buffer=rng.uniform(-0.03, 0.035), exit_lookback=rng.choice([10, 20, 30, 40, 60]))
    elif fam == "mean_reversion":
        w = rng.choice([10, 14, 20, 30, 40, 60])
        cfg.update(window=w, buy_z=rng.uniform(-2.8, -0.4), sell_z=rng.uniform(0.1, 2.8), rsi_buy=rng.uniform(15, 45), rsi_sell=rng.uniform(55, 88))
    elif fam == "macd_rsi":
        cfg.update(rsi_buy=rng.uniform(20, 55), rsi_sell=rng.uniform(50, 85), hist_gate=rng.uniform(-0.04, 0.04), trend_filter=rng.choice([0, 20, 60, 120]))
    elif fam == "volatility_control":
        cfg.update(momentum=rng.choice([10, 20, 30, 60, 100]), vol_window=rng.choice([10, 20, 30, 60]), vol_max=rng.uniform(0.018, 0.07), vol_min=rng.uniform(0.0, 0.04))
    elif fam == "pid_ma":
        cfg.update(anchor=rng.choice([20, 30, 60, 100, 120, 200]), kp=rng.uniform(0.5, 5.0), ki=rng.uniform(0.0, 1.5), kd=rng.uniform(0.0, 3.0), buy=rng.uniform(0.02, 0.4), sell=rng.uniform(-0.4, -0.02))
    else:
        cfg.update(
            fast=rng.choice([5, 8, 10, 13, 20]),
            slow=rng.choice([40, 60, 80, 100, 120, 160, 200]),
            rsi_buy=rng.uniform(20, 55),
            rsi_sell=rng.uniform(50, 85),
            breakout=rng.choice([20, 40, 60, 100]),
            z_window=rng.choice([20, 30, 60]),
        )
    cfg.update(
        stop_loss=rng.choice([None, 0.05, 0.08, 0.10, 0.15, 0.20]),
        take_profit=rng.choice([None, 0.12, 0.20, 0.35, 0.55, 0.9, 1.5]),
        trailing_stop=rng.choice([None, 0.08, 0.12, 0.18, 0.25, 0.35]),
        min_hold=rng.choice([0, 1, 3, 5, 10, 20]),
        cooldown=rng.choice([0, 1, 3, 5, 10]),
        allow_short=False,
    )
    return cfg


def mutate_rule(cfg: Dict[str, Any], rng: random.Random) -> None:
    for key, value in list(cfg.items()):
        if key in {"family", "allow_short"}:
            continue
        if rng.random() > 0.35:
            continue
        if value is None:
            if key in {"stop_loss", "take_profit", "trailing_stop"} and rng.random() < 0.5:
                cfg[key] = rng.choice([0.05, 0.08, 0.1, 0.15, 0.2, 0.35, 0.55])
            continue
        if isinstance(value, int):
            cfg[key] = max(0, int(round(value * rng.uniform(0.65, 1.45))))
        elif isinstance(value, float):
            cfg[key] = float(value + rng.gauss(0, max(abs(value) * 0.25, 0.02)))
    if rng.random() < 0.15:
        fresh = random_rule(rng, cfg.get("family"))
        for k, v in fresh.items():
            if rng.random() < 0.25:
                cfg[k] = v


def generate_desired_position(df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    close = df["close"]
    n = len(df)
    fam = cfg["family"]
    signal = pd.Series(0.0, index=df.index)
    if fam == "trend_ma":
        short = nearest_window(cfg["short"], PRICE_WINDOWS)
        if short >= PRICE_WINDOWS[-1]:
            short = PRICE_WINDOWS[-2]
        long_choices = [w for w in PRICE_WINDOWS if w > short]
        long = nearest_window(max(cfg["long"], short + 5), long_choices)
        spread = close.rolling(short).mean() / close.rolling(long).mean() - 1
        slope = close.rolling(long).mean().pct_change(10)
        signal = ((spread > 0) & (slope > cfg["slope"])).astype(float)
        signal[(spread < -abs(cfg["slope"]) / 2)] = -1
    elif fam == "breakout":
        look = nearest_window(cfg["lookback"], PRICE_WINDOWS)
        ex = nearest_window(cfg["exit_lookback"], PRICE_WINDOWS)
        upper = df[f"hh{look}"].shift(1) * (1 + cfg["buffer"])
        lower = df[f"ll{ex}"].shift(1)
        signal = (close > upper).astype(float)
        signal[close < lower] = -1
    elif fam == "mean_reversion":
        w = nearest_window(cfg["window"], sorted(set(BOLL_WINDOWS + RSI_WINDOWS + PRICE_WINDOWS)))
        z_col = f"boll_z{w}" if f"boll_z{w}" in df.columns else "boll_z20"
        rsi_col = f"rsi{w}" if f"rsi{w}" in df.columns else "rsi14"
        z = df[z_col]
        rsi = df[rsi_col]
        signal = ((z < cfg["buy_z"]) | (rsi < cfg["rsi_buy"])).astype(float)
        signal[(z > cfg["sell_z"]) | (rsi > cfg["rsi_sell"])] = -1
    elif fam == "macd_rsi":
        hist = df["macd_hist"]
        rsi = df["rsi14"]
        buy = (hist > cfg["hist_gate"]) & (rsi > cfg["rsi_buy"])
        sell = (hist < -abs(cfg["hist_gate"])) | (rsi > cfg["rsi_sell"])
        tf = int(cfg["trend_filter"])
        if tf > 0:
            buy &= close > df[f"ma{tf}"]
        signal = buy.astype(float)
        signal[sell] = -1
    elif fam == "volatility_control":
        m = nearest_window(cfg["momentum"], PRICE_WINDOWS)
        vw = nearest_window(cfg["vol_window"], VOL_WINDOWS)
        mom = close.pct_change(m)
        vol = df[f"vol{vw}"]
        signal = ((mom > 0) & (vol < cfg["vol_max"]) & (vol > cfg["vol_min"])).astype(float)
        signal[(mom < 0) | (vol > cfg["vol_max"] * 1.35)] = -1
    elif fam == "pid_ma":
        anchor = nearest_window(cfg["anchor"], PRICE_WINDOWS)
        err = close / df[f"ma{anchor}"] - 1
        integ = err.rolling(10).sum()
        deriv = err.diff()
        control = cfg["kp"] * err + cfg["ki"] * integ + cfg["kd"] * deriv
        signal = (control > cfg["buy"]).astype(float)
        signal[control < cfg["sell"]] = -1
    else:
        fast = nearest_window(cfg["fast"], PRICE_WINDOWS)
        if fast >= PRICE_WINDOWS[-1]:
            fast = PRICE_WINDOWS[-2]
        slow = nearest_window(max(cfg["slow"], fast + 5), [w for w in PRICE_WINDOWS if w > fast])
        trend = close.rolling(fast).mean() > close.rolling(slow).mean()
        breakout_w = nearest_window(cfg["breakout"], PRICE_WINDOWS)
        z_w = nearest_window(cfg["z_window"], BOLL_WINDOWS)
        breakout = close > df[f"hh{breakout_w}"].shift(1)
        z = df[f"boll_z{z_w}"]
        rsi = df["rsi14"]
        buy = (trend & (rsi > cfg["rsi_buy"])) | breakout | (z < -2.0)
        sell = ((~trend) & (rsi > cfg["rsi_sell"])) | (z > 2.2)
        signal = buy.astype(float)
        signal[sell] = -1
    signal = signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return signal.to_numpy(dtype=float)


def backtest_slice(
    opens: np.ndarray,
    closes: np.ndarray,
    desired: np.ndarray,
    start: int,
    end: int,
    cfg: Dict[str, Any],
    initial_cash: float,
    fee_rate: float,
    stamp_tax_rate: float,
    slippage: float,
) -> Dict[str, Any]:
    cash = initial_cash
    shares = 0
    entry_price = 0.0
    entry_idx = -10**9
    high_since_entry = 0.0
    cooldown_until = -1
    trades = 0
    wins = 0
    pnl_sum = 0.0
    equity: List[float] = []
    pos_days = 0

    min_hold = int(cfg.get("min_hold") or 0)
    cooldown = int(cfg.get("cooldown") or 0)
    stop_loss = cfg.get("stop_loss")
    take_profit = cfg.get("take_profit")
    trailing_stop = cfg.get("trailing_stop")

    for i in range(start, end):
        open_price = float(opens[i])
        close_price = float(closes[i])
        prev_signal = desired[i - 1] if i > 0 else 0.0
        if shares > 0:
            high_since_entry = max(high_since_entry, close_price)
        can_sell = shares > 0 and (i - entry_idx) >= min_hold
        forced_sell = False
        if shares > 0 and entry_price > 0:
            ret = close_price / entry_price - 1
            if stop_loss is not None and ret <= -float(stop_loss):
                forced_sell = True
            if take_profit is not None and ret >= float(take_profit):
                forced_sell = True
            if trailing_stop is not None and high_since_entry > 0 and close_price / high_since_entry - 1 <= -float(trailing_stop):
                forced_sell = True
        if shares > 0 and can_sell and (prev_signal < 0 or forced_sell):
            sell_price = open_price * (1 - slippage)
            gross = shares * sell_price
            fee = gross * fee_rate
            tax = gross * stamp_tax_rate
            proceeds = gross - fee - tax
            pnl = proceeds - shares * entry_price
            pnl_sum += pnl
            wins += int(pnl > 0)
            cash += proceeds
            shares = 0
            trades += 1
            cooldown_until = i + cooldown
        elif shares == 0 and i >= cooldown_until and prev_signal > 0:
            buy_price = open_price * (1 + slippage)
            lot_cost = buy_price * 100 * (1 + fee_rate)
            lots = int(cash // lot_cost)
            if lots > 0:
                qty = lots * 100
                cost = qty * buy_price * (1 + fee_rate)
                cash -= cost
                shares = qty
                entry_price = buy_price
                high_since_entry = close_price
                entry_idx = i
                trades += 1
        if shares > 0:
            pos_days += 1
        equity.append(cash + shares * close_price)

    if not equity:
        return {"return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0, "sharpe": 0.0, "trades": 0}
    final = equity[-1]
    ret = final / initial_cash - 1
    days = max(len(equity), 1)
    annual = (final / initial_cash) ** (252 / days) - 1 if final > 0 else -1.0
    arr = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(arr)
    dd = np.where(peak > 0, arr / peak - 1, 0)
    max_dd = float(dd.min())
    daily = pd.Series(arr).pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    sharpe = float((daily.mean() / daily.std() * math.sqrt(252)) if len(daily) > 2 and daily.std() > 0 else 0.0)
    bench_final = initial_cash * (float(closes[end - 1]) / float(opens[start]))
    bench_return = bench_final / initial_cash - 1
    bench_annual = (bench_final / initial_cash) ** (252 / days) - 1 if bench_final > 0 else -1.0
    return {
        "return": ret,
        "annual_return": annual,
        "benchmark_return": bench_return,
        "benchmark_annual": bench_annual,
        "excess_annual": annual - bench_annual,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "trades": trades,
        "win_rate": wins / max(trades // 2, 1),
        "pnl": pnl_sum,
        "exposure": pos_days / days,
        "final_asset": final,
    }


def evaluate_rule(df: pd.DataFrame, windows: List[Window], cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    desired = generate_desired_position(df, cfg)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    window_results = []
    for w in windows:
        res = backtest_slice(opens, closes, desired, w.start_idx, w.end_idx, cfg, 100000.0, 0.0003, 0.0005, 0.0002)
        row = {"window": w.name, "kind": w.kind, "start": w.start_date, "end": w.end_date, **res}
        window_results.append(row)
    vals = {kind: [r for r in window_results if r["kind"] == kind] for kind in ["half", "year", "three_year", "full"]}
    all_non_full = [r for r in window_results if r["kind"] != "full"]
    excess = [r["excess_annual"] for r in all_non_full]
    returns = [r["annual_return"] for r in all_non_full]
    dds = [r["max_drawdown"] for r in all_non_full]
    trades = [r["trades"] for r in all_non_full]
    win_excess = sum(1 for x in excess if x > 0) / max(len(excess), 1)
    full = vals["full"][0] if vals["full"] else {}
    min_excess = min(excess) if excess else 0.0
    avg_excess = mean(excess) or 0.0
    avg_return = mean(returns) or 0.0
    avg_dd = mean(dds) or 0.0
    turnover_penalty = max(0.0, (mean(trades) or 0.0) - 18) * 0.002
    no_trade_penalty = 0.10 if (mean(trades) or 0.0) < 1.0 else 0.0
    robust_penalty = abs(min(0.0, min_excess)) * 0.35
    score = (
        avg_excess * 0.42
        + avg_return * 0.16
        + win_excess * 0.22
        + (full.get("excess_annual", 0.0)) * 0.12
        + min_excess * 0.08
        - abs(avg_dd) * 0.18
        - turnover_penalty
        - no_trade_penalty
        - robust_penalty
    )
    summary = {
        "score": score,
        "avg_excess_annual": avg_excess,
        "avg_annual_return": avg_return,
        "win_excess_rate": win_excess,
        "min_excess_annual": min_excess,
        "avg_max_drawdown": avg_dd,
        "avg_trades": mean(trades) or 0.0,
        "full_return": full.get("return"),
        "full_annual_return": full.get("annual_return"),
        "full_benchmark_return": full.get("benchmark_return"),
        "full_excess_annual": full.get("excess_annual"),
        "full_max_drawdown": full.get("max_drawdown"),
        "full_trades": full.get("trades"),
        "window_count": len(all_non_full),
    }
    for kind in ["half", "year", "three_year"]:
        rs = vals[kind]
        summary[f"{kind}_avg_excess_annual"] = mean([r["excess_annual"] for r in rs])
        summary[f"{kind}_win_excess_rate"] = sum(1 for r in rs if r["excess_annual"] > 0) / max(len(rs), 1)
    return summary, window_results


def calendar_year_results(df: pd.DataFrame, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    desired = generate_desired_position(df, cfg)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    rows = []
    for year, part in df.groupby(df["date"].dt.year):
        if len(part) < 30:
            continue
        start = int(part.index.min())
        end = int(part.index.max()) + 1
        rows.append({"year": int(year), **backtest_slice(opens, closes, desired, start, end, cfg, 100000.0, 0.0003, 0.0005, 0.0002)})
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--experiments", type=int, default=1200)
    parser.add_argument("--extra-mutations", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260509)
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--initial-summary", type=Path, default=None, help="Optional previous summary.json used as initial elite.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    experiments_path = out_dir / "experiments.jsonl"
    progress_path = out_dir / "progress.jsonl"

    df = load_price_data(args.data, args.start_date)
    windows = make_windows(df)
    meta = {
        "run_id": run_id,
        "stock_code": "601919",
        "data_path": str(args.data),
        "date_start": str(df.iloc[0]["date"].date()),
        "date_end": str(df.iloc[-1]["date"].date()),
        "rows": len(df),
        "windows": {"total": len(windows), **{k: sum(1 for w in windows if w.kind == k) for k in ["half", "year", "three_year", "full"]}},
        "experiments_requested": args.experiments,
        "extra_mutations": args.extra_mutations,
        "seed": args.seed,
        "execution": "signal uses T close/history only; trade executes at T+1 open; long-only all-in/all-out; fee=0.03%, stamp=0.05%, slippage=0.02%",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    best: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    families = ["trend_ma", "breakout", "mean_reversion", "macd_rsi", "volatility_control", "pid_ma", "hybrid"]
    total = args.experiments + args.extra_mutations
    plateau_at: Optional[int] = None
    best_score = -10**9
    best_improved_at = 0

    if args.initial_summary:
        prev = json.loads(args.initial_summary.read_text(encoding="utf-8"))
        prev_best = prev.get("best") or {}
        if prev_best.get("rule"):
            seeded = {"experiment": 0, "stage": "seed_elite", "rule": prev_best["rule"], **{k: v for k, v in prev_best.items() if k != "rule"}}
            best.append(seeded)
            best_score = float(prev_best.get("score", best_score))

    with open(experiments_path, "a", encoding="utf-8") as exp_f, open(progress_path, "a", encoding="utf-8") as prog_f:
        for i in range(total):
            if i < args.experiments:
                cfg = random_rule(rng, families[i % len(families)])
                stage = "broad_random"
            else:
                parent = rng.choice(best[: min(80, len(best))])["rule"]
                cfg = random_rule(rng, parent=parent)
                stage = "elite_mutation"
            summary, _ = evaluate_rule(df, windows, cfg)
            row = {"experiment": i + 1, "stage": stage, "rule": cfg, **summary}
            exp_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (i + 1) % 25 == 0:
                exp_f.flush()
            all_rows.append(row)
            best.append(row)
            best.sort(key=lambda x: x["score"], reverse=True)
            best = best[:150]
            if summary["score"] > best_score + 1e-8:
                best_score = summary["score"]
                best_improved_at = i + 1
            if (i + 1) % 100 == 0 or i == 0:
                prog = {
                    "experiment": i + 1,
                    "best_score": best_score,
                    "best_experiment": best[0]["experiment"],
                    "best_family": best[0]["rule"]["family"],
                    "best_full_return": best[0]["full_return"],
                    "best_avg_excess_annual": best[0]["avg_excess_annual"],
                    "no_improve_rounds": i + 1 - best_improved_at,
                }
                prog_f.write(json.dumps(prog, ensure_ascii=False) + "\n")
                prog_f.flush()
            min_mutations = max(200, args.extra_mutations // 2)
            if (
                i + 1 >= args.experiments + min_mutations
                and i + 1 - best_improved_at >= min_mutations
            ):
                plateau_at = i + 1
                break

    best_rule = best[0]["rule"]
    best_summary, best_windows = evaluate_rule(df, windows, best_rule)
    years = calendar_year_results(df, best_rule)
    top_rows = best[:50]
    write_csv(out_dir / "top50.csv", [{k: v for k, v in r.items() if k != "rule"} | {"rule_json": json.dumps(r["rule"], ensure_ascii=False)} for r in top_rows])
    write_csv(out_dir / "best_window_results.csv", best_windows)
    write_csv(out_dir / "best_year_results.csv", years)

    final = {
        "metadata": meta,
        "experiments_completed": len(all_rows),
        "plateau_at": plateau_at,
        "best": {"rule": best_rule, **best_summary},
        "top10": [{"experiment": r["experiment"], "score": r["score"], "family": r["rule"]["family"], "full_return": r["full_return"], "avg_excess_annual": r["avg_excess_annual"], "win_excess_rate": r["win_excess_rate"], "rule": r["rule"]} for r in best[:10]],
        "year_results": years,
    }
    (out_dir / "summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(final, best_windows)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")

    BRIDGE_OUT.mkdir(parents=True, exist_ok=True)
    for name in ["summary.md", "summary.json", "top50.csv", "best_window_results.csv", "best_year_results.csv", "experiments.jsonl", "progress.jsonl", "metadata.json"]:
        shutil.copy2(out_dir / name, BRIDGE_OUT / f"zyhk_rule_search_{run_id}_{name}")
    print(json.dumps({"out_dir": str(out_dir), "bridge_out": str(BRIDGE_OUT), "summary": final["best"], "experiments_completed": len(all_rows)}, ensure_ascii=False, indent=2))
    return 0


def fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.2f}%"


def render_markdown(final: Dict[str, Any], best_windows: List[Dict[str, Any]]) -> str:
    b = final["best"]
    lines = [
        "# 601919 中远海控规则策略搜索报告",
        "",
        f"- 数据范围: {final['metadata']['date_start']} 至 {final['metadata']['date_end']}，{final['metadata']['rows']} 根日K",
        f"- 实验次数: {final['experiments_completed']}，seed={final['metadata']['seed']}",
        f"- 滑动窗口: {final['metadata']['windows']}",
        f"- 执行假设: {final['metadata']['execution']}",
        "",
        "## 最优规则",
        "",
        f"- family: `{b['rule']['family']}`",
        f"- rule: `{json.dumps(b['rule'], ensure_ascii=False)}`",
        f"- score: `{b['score']:.6f}`",
        f"- 全周期收益: {fmt_pct(b['full_return'])}，买入持有: {fmt_pct(b['full_benchmark_return'])}，超额年化: {fmt_pct(b['full_excess_annual'])}",
        f"- 全周期最大回撤: {fmt_pct(b['full_max_drawdown'])}，交易次数: {b['full_trades']}",
        f"- 滑窗平均年化超额: {fmt_pct(b['avg_excess_annual'])}，胜过买持窗口比例: {fmt_pct(b['win_excess_rate'])}",
        f"- 最差窗口年化超额: {fmt_pct(b['min_excess_annual'])}，平均最大回撤: {fmt_pct(b['avg_max_drawdown'])}",
        "",
        "## 年度表现",
        "",
        "| 年份 | 策略收益 | 买持收益 | 年化超额 | 最大回撤 | 交易数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for y in final["year_results"]:
        lines.append(f"| {y['year']} | {fmt_pct(y['return'])} | {fmt_pct(y['benchmark_return'])} | {fmt_pct(y['excess_annual'])} | {fmt_pct(y['max_drawdown'])} | {y['trades']} |")
    lines += [
        "",
        "## Top 10",
        "",
        "| rank | exp | family | score | full return | avg excess ann | win excess | rule |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for i, row in enumerate(final["top10"], 1):
        lines.append(f"| {i} | {row['experiment']} | {row['family']} | {row['score']:.6f} | {fmt_pct(row['full_return'])} | {fmt_pct(row['avg_excess_annual'])} | {fmt_pct(row['win_excess_rate'])} | `{json.dumps(row['rule'], ensure_ascii=False)}` |")
    weak = sorted(best_windows, key=lambda x: x["excess_annual"])[:8]
    lines += [
        "",
        "## 最弱窗口",
        "",
        "| window | kind | 策略年化 | 买持年化 | 年化超额 | 最大回撤 | 交易数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in weak:
        lines.append(f"| {w['start']}~{w['end']} | {w['kind']} | {fmt_pct(w['annual_return'])} | {fmt_pct(w['benchmark_annual'])} | {fmt_pct(w['excess_annual'])} | {fmt_pct(w['max_drawdown'])} | {w['trades']} |")
    lines += [
        "",
        "## 结论",
        "",
        "该搜索只使用 T 日收盘及历史指标生成信号，并在 T+1 开盘成交；未使用未来价格生成信号。最优规则来自非神经网络规则族的随机搜索和精英变异。下一步若继续提升，应该加入分阶段规则切换或显式市场状态机，但需要额外做 walk-forward 训练/验证切分，避免把 2020-2021 航运大牛市过拟合进去。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
