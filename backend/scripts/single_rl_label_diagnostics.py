#!/usr/bin/env python3
"""Offline label diagnostics for single-stock return-prediction targets."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.return_targets import compute_pivot_event_triclass_series


CLASS_NAMES = {0: "down", 1: "neutral", 2: "up"}
CLOSE_COLUMN_CANDIDATES = ("close", "收盘")


@dataclass(frozen=True)
class LabelDiagnosticConfig:
    stock_code: str = "601919"
    thresholds: Tuple[float, ...] = (0.1, 0.15, 0.2)
    horizon_pairs: Tuple[Tuple[int, int], ...] = ((20, -20), (30, -30), (60, -60))


def _round_rate(value: float) -> float:
    return round(float(value), 6)


def read_stock_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    column_by_lower = {str(col).lower(): col for col in df.columns}
    close_col = None
    for candidate in CLOSE_COLUMN_CANDIDATES:
        if candidate in df.columns:
            close_col = candidate
            break
        if candidate.lower() in column_by_lower:
            close_col = column_by_lower[candidate.lower()]
            break
    if close_col is None and len(df.columns) >= 4:
        close_col = df.columns[3]
    if close_col is None:
        raise ValueError(f"missing close column: {path}")
    if close_col != "close":
        df = df.rename(columns={close_col: "close"})
    return df


def _valid_labels_from_targets(targets, masks) -> np.ndarray:
    target_arr = np.asarray(targets)
    mask_arr = np.asarray(masks)

    if target_arr.ndim == 1:
        valid = np.asarray(mask_arr).reshape(-1).astype(float) > 0
        return target_arr.reshape(-1)[valid].astype(int)

    if target_arr.ndim != 2 or target_arr.shape[1] != 3:
        raise ValueError(f"expected one-hot targets with shape (N, 3), got {target_arr.shape}")

    if mask_arr.ndim == 2:
        valid = mask_arr.astype(float).sum(axis=1) > 0
    else:
        valid = mask_arr.reshape(-1).astype(float) > 0
    return target_arr[valid].argmax(axis=1).astype(int)


def summarize_targets(targets, masks) -> Dict[str, object]:
    valid_labels = _valid_labels_from_targets(targets, masks)
    counts = {
        name: int((valid_labels == value).sum())
        for value, name in CLASS_NAMES.items()
    }
    valid = int(sum(counts.values()))
    rates = {
        name: _round_rate(count / valid) if valid else 0.0
        for name, count in counts.items()
    }
    majority_class = max(counts.items(), key=lambda item: item[1])[0] if valid else None
    majority_rate = rates[majority_class] if majority_class else 0.0
    return {
        "valid": valid,
        "class_counts": counts,
        "class_rates": rates,
        "majority_class": majority_class,
        "majority_rate": majority_rate,
    }


def diagnose_frame(df: pd.DataFrame, config: LabelDiagnosticConfig) -> Dict[str, object]:
    close = pd.to_numeric(df["close"], errors="coerce").astype(float).to_numpy()
    runs = []
    for threshold in config.thresholds:
        for horizons in config.horizon_pairs:
            targets, masks = compute_pivot_event_triclass_series(
                close,
                horizons,
                threshold,
                pivot_tolerance=0.03,
                event_radius=3,
                event_merge_gap=None,
                lookback=None,
            )
            summary = summarize_targets(targets, masks)
            summary.update(
                {
                    "threshold_return": float(threshold),
                    "horizons": list(horizons),
                }
            )
            runs.append(summary)
    return {"rows": int(len(df)), "runs": runs}


def diagnose_file(path: Path, config: LabelDiagnosticConfig) -> Dict[str, object]:
    df = read_stock_csv(path)
    result = diagnose_frame(df, config)
    result["path"] = str(path)
    return result


def default_paths(repo_root: Path, stock_code: str) -> Dict[str, Path]:
    return {
        "stockData": repo_root / "backend" / "database" / "stockData" / f"{stock_code}.csv",
        "trainDataset": repo_root / "backend" / "database" / "trainDataset" / f"{stock_code}.csv",
        "testDataset": repo_root / "backend" / "database" / "testDataset" / f"{stock_code}.csv",
    }


def run_diagnostics(repo_root: Path, config: LabelDiagnosticConfig) -> Dict[str, object]:
    datasets = {}
    for name, path in default_paths(repo_root, config.stock_code).items():
        if not path.exists():
            continue
        datasets[name] = diagnose_file(path, config)
        if name == "stockData":
            df = read_stock_csv(path)
            split_idx = int(len(df) * 0.8)
            datasets["stockData_train80"] = diagnose_frame(df.iloc[:split_idx].copy(), config)
            datasets["stockData_test20"] = diagnose_frame(df.iloc[split_idx:].copy(), config)
    return {"stock_code": config.stock_code, "datasets": datasets}


def parse_float_tuple(raw: str) -> Tuple[float, ...]:
    return tuple(float(item.strip()) for item in raw.split(",") if item.strip())


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--stock-code", default="601919")
    parser.add_argument("--thresholds", default="0.1,0.15,0.2")
    parser.add_argument("--output")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = LabelDiagnosticConfig(
        stock_code=str(args.stock_code),
        thresholds=parse_float_tuple(args.thresholds),
    )
    result = run_diagnostics(Path(args.repo_root), config)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
