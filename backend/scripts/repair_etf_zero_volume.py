"""
Repair ETF rows that were polluted by NAV-fallback OHLCV data.

Usage:
  python backend/scripts/repair_etf_zero_volume.py --dry-run
  python backend/scripts/repair_etf_zero_volume.py --apply
  python backend/scripts/repair_etf_zero_volume.py --codes 513130,510300 --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

# Make `python scripts/repair_etf_zero_volume.py` work from any cwd.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from data_sources.akshare_source import AKShareDataSource
from data_sources.preprocessor import read_stock_csv


ETF_PREFIXES = ("51", "52", "15", "16", "11", "56")


@dataclass
class RepairReport:
    code: str
    file_path: str
    suspicious_ranges: List[Tuple[str, str]]
    repaired_rows: int
    status: str
    message: str


def is_etf_code(code: str) -> bool:
    return len(code) == 6 and code.startswith(ETF_PREFIXES)


def _pick_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _style_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    cn_to_en = {
        "日期": "date",
        "股票代码": "code",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_change",
        "涨跌额": "change",
        "换手率": "turnover",
    }
    en_to_cn = {v: k for k, v in cn_to_en.items()}
    return cn_to_en, en_to_cn


def normalize_to_style(df: pd.DataFrame, target_columns: Sequence[str]) -> pd.DataFrame:
    cn_to_en, en_to_cn = _style_maps()
    cn_hits = sum(1 for c in ("日期", "开盘", "收盘") if c in target_columns)
    en_hits = sum(1 for c in ("date", "open", "close") if c in target_columns)
    style = "cn" if cn_hits >= en_hits else "en"
    if style == "cn":
        return df.rename(columns=en_to_cn)
    return df.rename(columns=cn_to_en)


def suspicious_row_mask(df: pd.DataFrame) -> pd.Series:
    """
    Row-level suspicion mask for NAV-derived fallback:
    - zero volume/amount/turnover;
    - high/low exactly envelope open/close;
    - open equals previous close.
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=bool)

    open_col = _pick_col(df, ("开盘", "open", "Open"))
    close_col = _pick_col(df, ("收盘", "close", "Close"))
    high_col = _pick_col(df, ("最高", "high", "High"))
    low_col = _pick_col(df, ("最低", "low", "Low"))
    vol_col = _pick_col(df, ("成交量", "volume", "Volume", "vol"))
    amt_col = _pick_col(df, ("成交额", "amount", "Amount"))
    turn_col = _pick_col(df, ("换手率", "turnover", "Turnover"))

    if not all([open_col, close_col, high_col, low_col]) or not (vol_col or amt_col or turn_col):
        return pd.Series([False] * n, index=df.index)

    o = pd.to_numeric(df[open_col], errors="coerce")
    c = pd.to_numeric(df[close_col], errors="coerce")
    h = pd.to_numeric(df[high_col], errors="coerce")
    l = pd.to_numeric(df[low_col], errors="coerce")

    eps = 1e-8
    shape_ok = ((h - pd.concat([o, c], axis=1).max(axis=1)).abs() <= eps) & (
        (l - pd.concat([o, c], axis=1).min(axis=1)).abs() <= eps
    )

    zero_masks = []
    if vol_col:
        zero_masks.append(pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0).abs() <= eps)
    if amt_col:
        zero_masks.append(pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).abs() <= eps)
    if turn_col:
        zero_masks.append(pd.to_numeric(df[turn_col], errors="coerce").fillna(0.0).abs() <= eps)
    zero_all = zero_masks[0]
    for m in zero_masks[1:]:
        zero_all = zero_all & m

    prev_close_match = pd.Series([False] * n, index=df.index)
    if n > 1:
        prev_close_match.iloc[1:] = (
            (o.iloc[1:].reset_index(drop=True) - c.iloc[:-1].reset_index(drop=True)).abs() <= eps
        ).to_numpy()

    return shape_ok & zero_all & prev_close_match


def suspicious_ranges(df: pd.DataFrame, min_len: int = 3) -> List[Tuple[int, int]]:
    mask = suspicious_row_mask(df)
    idx = [int(i) for i, v in enumerate(mask.to_list()) if v]
    if not idx:
        return []
    ranges: List[Tuple[int, int]] = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        if prev - start + 1 >= min_len:
            ranges.append((start, prev))
        start = prev = i
    if prev - start + 1 >= min_len:
        ranges.append((start, prev))
    return ranges


def _date_col(df: pd.DataFrame) -> Optional[str]:
    return _pick_col(df, ("日期", "date", "Date"))


def _format_dates_inplace(df: pd.DataFrame, col: str) -> None:
    dates = pd.to_datetime(df[col], errors="coerce")
    df[col] = dates.dt.strftime("%Y-%m-%d")


def repair_file(file_path: str, source: AKShareDataSource, dry_run: bool = True) -> RepairReport:
    code = os.path.splitext(os.path.basename(file_path))[0]
    df = read_stock_csv(file_path)
    date_col = _date_col(df)
    if date_col is None:
        return RepairReport(code, file_path, [], 0, "skipped", "date column not found")

    _format_dates_inplace(df, date_col)
    ranges = suspicious_ranges(df, min_len=3)
    if not ranges:
        return RepairReport(code, file_path, [], 0, "ok", "no suspicious ranges")

    repaired_rows = 0
    range_labels: List[Tuple[str, str]] = []
    for s, e in ranges:
        start = str(df.iloc[s][date_col])
        end = str(df.iloc[e][date_col])
        range_labels.append((start, end))

        try:
            fetched = source.fetch_stock_data(
                symbol=code,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="qfq",
            )
        except Exception as exc:
            return RepairReport(code, file_path, range_labels, repaired_rows, "failed", f"fetch failed: {exc}")

        if fetched is None or fetched.empty:
            return RepairReport(code, file_path, range_labels, repaired_rows, "failed", "fetched dataframe is empty")

        fetched = normalize_to_style(fetched.copy(), df.columns)
        f_date_col = _date_col(fetched)
        if f_date_col is None:
            return RepairReport(code, file_path, range_labels, repaired_rows, "failed", "fetched date column missing")
        _format_dates_inplace(fetched, f_date_col)

        f_vol = _pick_col(fetched, ("成交量", "volume", "Volume", "vol"))
        f_amt = _pick_col(fetched, ("成交额", "amount", "Amount"))
        f_turn = _pick_col(fetched, ("换手率", "turnover", "Turnover"))
        if f_vol is None and f_amt is None and f_turn is None:
            return RepairReport(code, file_path, range_labels, repaired_rows, "failed", "fetched market columns missing")

        patch_map = fetched.set_index(f_date_col)
        target_idx = (df[date_col] >= start) & (df[date_col] <= end)
        dates = df.loc[target_idx, date_col]
        for idx, dt in dates.items():
            if dt not in patch_map.index:
                continue
            if f_vol is not None:
                t_vol = _pick_col(df, ("成交量", "volume", "Volume", "vol"))
                if t_vol is not None:
                    df.at[idx, t_vol] = patch_map.at[dt, f_vol]
            if f_amt is not None:
                t_amt = _pick_col(df, ("成交额", "amount", "Amount"))
                if t_amt is not None:
                    df.at[idx, t_amt] = patch_map.at[dt, f_amt]
            if f_turn is not None:
                t_turn = _pick_col(df, ("换手率", "turnover", "Turnover"))
                if t_turn is not None:
                    df.at[idx, t_turn] = patch_map.at[dt, f_turn]
            repaired_rows += 1

    if not dry_run and repaired_rows > 0:
        df.to_csv(file_path, index=False, encoding="utf-8-sig")

    status = "dry-run" if dry_run else "repaired"
    return RepairReport(code, file_path, range_labels, repaired_rows, status, "completed")


def list_etf_files(stock_dir: str, codes: Optional[Sequence[str]] = None) -> List[str]:
    selected = set(codes or [])
    files: List[str] = []
    for name in sorted(os.listdir(stock_dir)):
        if not name.lower().endswith(".csv"):
            continue
        code = os.path.splitext(name)[0]
        if not is_etf_code(code):
            continue
        if selected and code not in selected:
            continue
        files.append(os.path.join(stock_dir, name))
    return files


def repair_directory(stock_dir: str, dry_run: bool = True, codes: Optional[Sequence[str]] = None) -> List[RepairReport]:
    source = AKShareDataSource()
    reports: List[RepairReport] = []
    for path in list_etf_files(stock_dir, codes=codes):
        reports.append(repair_file(path, source=source, dry_run=dry_run))
    return reports


def _default_stock_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "database", "stockData"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair ETF zero-volume pollution in stockData CSV files.")
    parser.add_argument("--stock-dir", default=_default_stock_dir(), help="Path to stockData directory")
    parser.add_argument("--codes", default="", help="Comma-separated ETF codes, e.g. 513130,510300")
    parser.add_argument("--dry-run", action="store_true", help="Analyze only, do not write files")
    parser.add_argument("--apply", action="store_true", help="Write repaired values into CSV files")
    args = parser.parse_args()

    if args.dry_run and args.apply:
        raise SystemExit("Use either --dry-run or --apply, not both")
    dry_run = not args.apply

    codes = [c.strip() for c in args.codes.split(",") if c.strip()] or None
    reports = repair_directory(stock_dir=args.stock_dir, dry_run=dry_run, codes=codes)

    total_repaired = sum(r.repaired_rows for r in reports)
    failed = [r for r in reports if r.status == "failed"]
    suspicious = [r for r in reports if r.suspicious_ranges]

    for r in reports:
        print(
            f"[{r.status}] {r.code} suspicious={len(r.suspicious_ranges)} "
            f"repaired_rows={r.repaired_rows} msg={r.message}"
        )
        for s, e in r.suspicious_ranges:
            print(f"  - range: {s} -> {e}")

    print(
        f"\nSummary: files={len(reports)} suspicious_files={len(suspicious)} "
        f"repaired_rows={total_repaired} failed={len(failed)} dry_run={dry_run}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
