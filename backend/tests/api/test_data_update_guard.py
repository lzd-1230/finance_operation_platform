from types import SimpleNamespace

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import data as data_route


class _MockSource:
    def __init__(self, new_df: pd.DataFrame):
        self._new_df = new_df

    def fetch_stock_data(self, **kwargs):
        return self._new_df.copy()


def _build_nav_like_rows(start_date: str = "2026-02-03", n: int = 5) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=n, freq="B")
    closes = [1.00, 1.02, 1.01, 1.03, 1.04]
    opens = [0.99] + closes[:-1]
    return pd.DataFrame(
        {
            "日期": [d.strftime("%Y-%m-%d") for d in dates],
            "开盘": opens,
            "收盘": closes,
            "最高": [max(o, c) for o, c in zip(opens, closes)],
            "最低": [min(o, c) for o, c in zip(opens, closes)],
            "成交量": [0] * n,
            "成交额": [0] * n,
            "换手率": [0] * n,
        }
    )


def test_update_blocks_nav_like_etf_payload(monkeypatch, tmp_path):
    stock_dir = tmp_path / "stockData"
    stock_dir.mkdir(parents=True)
    csv_path = stock_dir / "513130.csv"

    existing = pd.DataFrame(
        [
            {
                "日期": "2026-02-02",
                "开盘": 1.0,
                "收盘": 0.99,
                "最高": 1.0,
                "最低": 0.99,
                "成交量": 1000,
                "成交额": 100000,
                "换手率": 1.0,
            }
        ]
    )
    existing.to_csv(csv_path, index=False, encoding="utf-8-sig")

    mock_source = _MockSource(_build_nav_like_rows())
    monkeypatch.setitem(data_route._data_sources, data_route._current_source, mock_source)

    class _Cfg:
        def __init__(self):
            self.paths = SimpleNamespace(
                stock_data_path=str(stock_dir),
                train_dataset_path=str(tmp_path / "train"),
                test_dataset_path=str(tmp_path / "test"),
            )

    monkeypatch.setattr(data_route, "SystemConfig", _Cfg)

    app = FastAPI()
    app.include_router(data_route.router, prefix="/api/data")
    client = TestClient(app)

    before = pd.read_csv(csv_path, encoding="utf-8-sig")
    resp = client.post("/api/data/stocks/513130/update", params={"adjust": "qfq"})
    after = pd.read_csv(csv_path, encoding="utf-8-sig")

    assert resp.status_code == 422
    assert "blocked" in resp.json()["detail"]
    pd.testing.assert_frame_equal(before, after)
