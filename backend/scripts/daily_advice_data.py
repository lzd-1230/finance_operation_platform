"""Data freshness guard for the daily investment advice job."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, Iterable

import pandas as pd

from data_sources.akshare_source import AKShareDataSource
from data_sources.preprocessor import read_stock_csv

WIDE_REFRESH_START = "20200101"

# China A-share market holidays (maintain yearly).
# previous_weekday must skip these in addition to weekends,
# otherwise a Monday after a Friday holiday (e.g. Dragon Boat
# 2026-06-19) wrongly treats the holiday as the latest trading day.
CN_MARKET_HOLIDAYS = {
    date(2026, 1, 1),
    date(2026, 1, 26), date(2026, 1, 27), date(2026, 1, 28),
    date(2026, 1, 29), date(2026, 1, 30), date(2026, 2, 2),
    date(2026, 4, 6),
    date(2026, 5, 1),
    date(2026, 6, 19),
    date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 5),
    date(2026, 10, 6), date(2026, 10, 7), date(2026, 10, 8),
}


class DataFreshnessError(RuntimeError):
    """Raised when required advice input data cannot reach the target date."""


@dataclass
class FreshnessReport:
    code: str
    status: str
    latest_before: str | None
    latest_after: str | None
    target_date: str
    rows_added: int
    message: str

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "status": self.status,
            "latest_before": self.latest_before,
            "latest_after": self.latest_after,
            "target_date": self.target_date,
            "rows_added": self.rows_added,
            "message": self.message,
        }


def previous_weekday(today: date | None = None) -> date:
    today = today or datetime.now().date()
    candidate = today - timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in CN_MARKET_HOLIDAYS:
        candidate -= timedelta(days=1)
    return candidate


def _date_column(df: pd.DataFrame) -> str:
    for col in ("日期", "date"):
        if col in df.columns:
            return col
    if df.empty:
        return "日期"
    return str(df.columns[0])


def _format_date(value) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _latest_date(df: pd.DataFrame) -> date | None:
    if df.empty:
        return None
    col = _date_column(df)
    parsed = pd.to_datetime(df[col], errors="coerce").dropna()
    if parsed.empty:
        return None
    return parsed.max().date()


def _align_and_merge(existing: pd.DataFrame, fetched: pd.DataFrame, code: str, target: date) -> tuple[pd.DataFrame, int]:
    if fetched.empty:
        return existing.copy(), 0

    fetched = fetched.copy()
    date_col = _date_column(fetched)
    fetched[date_col] = pd.to_datetime(fetched[date_col], errors="coerce")
    fetched = fetched.dropna(subset=[date_col])
    fetched = fetched[fetched[date_col].dt.date <= target]

    latest_existing = _latest_date(existing)
    if latest_existing is not None:
        fetched = fetched[fetched[date_col].dt.date > latest_existing]

    if fetched.empty:
        return existing.copy(), 0

    fetched[date_col] = fetched[date_col].dt.strftime("%Y-%m-%d")

    if "股票代码" in existing.columns and "股票代码" not in fetched.columns:
        fetched.insert(1, "股票代码", code)

    if existing.empty:
        merged = fetched
    else:
        for col in existing.columns:
            if col not in fetched.columns:
                fetched[col] = None
        merged = pd.concat([existing, fetched[existing.columns]], ignore_index=True)

    merged_date_col = _date_column(merged)
    merged[merged_date_col] = pd.to_datetime(merged[merged_date_col], errors="coerce")
    merged = merged.dropna(subset=[merged_date_col])
    merged = merged.drop_duplicates(subset=[merged_date_col], keep="last")
    merged = merged.sort_values(merged_date_col)
    merged[merged_date_col] = merged[merged_date_col].dt.strftime("%Y-%m-%d")
    return merged, len(fetched)


def _fetch_stock_data(source, code: str, start_date: str, end_date: str) -> pd.DataFrame:
    fetched = source.fetch_stock_data(
        symbol=code,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    if fetched is None:
        return pd.DataFrame()
    return fetched


def ensure_daily_advice_data_fresh(
    stock_codes: Iterable[str],
    stock_data_path: str,
    target_date: date | None = None,
    data_source=None,
    logger: Callable[[str], None] | None = None,
) -> list[dict]:
    target = target_date or previous_weekday()
    source = data_source or AKShareDataSource()
    reports: list[FreshnessReport] = []

    for code in stock_codes:
        csv_path = os.path.join(stock_data_path, f"{code}.csv")
        existing = read_stock_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
        latest_before = _latest_date(existing)

        if latest_before is not None and latest_before >= target:
            report = FreshnessReport(
                code=code,
                status="up_to_date",
                latest_before=latest_before.isoformat(),
                latest_after=latest_before.isoformat(),
                target_date=target.isoformat(),
                rows_added=0,
                message="local data already satisfies T-1 requirement",
            )
            reports.append(report)
            if logger:
                logger(f"  {code}: 数据已到 {report.latest_after}，满足 T-1={report.target_date}")
            continue

        start = latest_before.strftime("%Y%m%d") if latest_before else WIDE_REFRESH_START
        end = target.strftime("%Y%m%d")
        if logger:
            before_text = latest_before.isoformat() if latest_before else "missing"
            logger(f"  {code}: 本地最新 {before_text}，更新到 T-1={target.isoformat()}")

        try:
            fetched = _fetch_stock_data(source, code, start, end)
        except Exception as exc:
            if start == WIDE_REFRESH_START:
                raise DataFreshnessError(f"daily advice data update failed for {code}: {exc}") from exc
            if logger:
                logger(f"  {code}: 增量更新失败，改用宽区间 {WIDE_REFRESH_START}~{end} 重试: {exc}")
            try:
                fetched = _fetch_stock_data(source, code, WIDE_REFRESH_START, end)
            except Exception as retry_exc:
                raise DataFreshnessError(f"daily advice data update failed for {code}: {retry_exc}") from retry_exc

        merged, added = _align_and_merge(existing, fetched, code, target)
        latest_after = _latest_date(merged)
        total_added = added

        if (latest_after is None or latest_after < target) and start != WIDE_REFRESH_START:
            if logger:
                stale_text = latest_after.isoformat() if latest_after else "missing"
                logger(f"  {code}: 增量更新后仍停在 {stale_text}，改用宽区间 {WIDE_REFRESH_START}~{end} 重试")
            try:
                fetched = _fetch_stock_data(source, code, WIDE_REFRESH_START, end)
            except Exception as retry_exc:
                raise DataFreshnessError(f"daily advice data update failed for {code}: {retry_exc}") from retry_exc
            merged, retry_added = _align_and_merge(merged, fetched, code, target)
            latest_after = _latest_date(merged)
            total_added += retry_added

        if total_added > 0:
            os.makedirs(stock_data_path, exist_ok=True)
            merged.to_csv(csv_path, index=False, encoding="utf-8-sig")

        status = "updated" if total_added > 0 else "stale"
        message = f"added {total_added} rows" if total_added > 0 else "no newer rows returned by data source"
        report = FreshnessReport(
            code=code,
            status=status,
            latest_before=latest_before.isoformat() if latest_before else None,
            latest_after=latest_after.isoformat() if latest_after else None,
            target_date=target.isoformat(),
            rows_added=total_added,
            message=message,
        )
        reports.append(report)
        if logger:
            logger(f"  {code}: {status}, latest={report.latest_after}, +{total_added} rows")

    stale = [r for r in reports if r.latest_after is None or r.latest_after < r.target_date]
    if stale:
        details = ", ".join(f"{r.code} latest={r.latest_after} target={r.target_date}" for r in stale)
        raise DataFreshnessError(f"daily advice data stale after update: {details}")

    return [r.as_dict() for r in reports]
