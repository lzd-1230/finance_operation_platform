import types

import pandas as pd
import pytest

from data_sources import akshare_source as akm
from data_sources.akshare_source import AKShareDataSource


def _dummy_ak():
    return types.SimpleNamespace(
        fund_etf_hist_em=lambda **kwargs: pd.DataFrame(),
        stock_zh_a_hist=lambda **kwargs: pd.DataFrame(),
    )


def test_etf_fetch_does_not_use_nav_fallback(monkeypatch):
    source = AKShareDataSource()

    monkeypatch.setattr(akm, "AKSHARE_AVAILABLE", True)
    monkeypatch.setattr(akm, "ak", _dummy_ak())

    called = {"nav": False}

    def _nav(*args, **kwargs):
        called["nav"] = True
        return pd.DataFrame([{"日期": "2026-02-01"}])

    result_df = pd.DataFrame(
        [{"日期": "2026-02-03", "开盘": 1.0, "收盘": 1.1, "最高": 1.1, "最低": 1.0, "成交量": 100, "成交额": 1000}]
    )

    monkeypatch.setattr(source, "fetch_etf_nav_direct", _nav)
    monkeypatch.setattr(source, "_fetch_with_retry", lambda *args, **kwargs: result_df.copy())

    out = source.fetch_stock_data("513130", "20260201", "20260210", adjust="qfq")
    assert len(out) == 1
    assert not called["nav"], "strict mode should not call NAV fallback path"


def test_etf_fetch_raises_when_real_market_data_unavailable(monkeypatch):
    source = AKShareDataSource()

    monkeypatch.setattr(akm, "AKSHARE_AVAILABLE", True)
    monkeypatch.setattr(akm, "ak", _dummy_ak())
    monkeypatch.setattr(source, "_fetch_with_retry", lambda *args, **kwargs: pd.DataFrame())

    with pytest.raises(RuntimeError, match="strict mode blocks NAV fallback"):
        source.fetch_stock_data("513130", "20260201", "20260210", adjust="qfq")
