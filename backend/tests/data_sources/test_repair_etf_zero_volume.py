from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd


def _load_script_module():
    backend_dir = Path(__file__).resolve().parents[2]
    script_path = backend_dir / "scripts" / "repair_etf_zero_volume.py"
    spec = spec_from_file_location("repair_etf_zero_volume", script_path)
    mod = module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeSource:
    def fetch_stock_data(self, **kwargs):
        return pd.DataFrame(
            {
                "日期": ["2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06"],
                "开盘": [1.00, 1.02, 1.01, 1.03],
                "收盘": [1.02, 1.01, 1.03, 1.04],
                "最高": [1.02, 1.02, 1.03, 1.04],
                "最低": [1.00, 1.01, 1.01, 1.03],
                "成交量": [1000, 1200, 1300, 1400],
                "成交额": [100000, 120000, 130000, 140000],
                "换手率": [1.0, 1.1, 1.2, 1.3],
            }
        )


def test_repair_file_updates_only_market_fields(tmp_path):
    mod = _load_script_module()

    csv_path = tmp_path / "513130.csv"
    df = pd.DataFrame(
        {
            "日期": ["2026-02-02", "2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06", "2026-02-09"],
            "开盘": [0.99, 1.00, 1.02, 1.01, 1.03, 1.05],
            "收盘": [1.00, 1.02, 1.01, 1.03, 1.04, 1.06],
            "最高": [1.00, 1.02, 1.02, 1.03, 1.04, 1.06],
            "最低": [0.99, 1.00, 1.01, 1.01, 1.03, 1.05],
            "成交量": [500, 0, 0, 0, 0, 800],
            "成交额": [50000, 0, 0, 0, 0, 90000],
            "换手率": [0.5, 0, 0, 0, 0, 0.9],
        }
    )
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report = mod.repair_file(str(csv_path), source=_FakeSource(), dry_run=False)
    repaired = pd.read_csv(csv_path, encoding="utf-8-sig")

    assert report.status == "repaired"
    assert report.repaired_rows >= 4
    assert len(report.suspicious_ranges) == 1

    mask = repaired["日期"].isin(["2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06"])
    assert (repaired.loc[mask, "成交量"] > 0).all()
    assert (repaired.loc[mask, "成交额"] > 0).all()
    assert (repaired.loc[mask, "换手率"] > 0).all()

    # OHLC fields must remain unchanged.
    for col in ["开盘", "收盘", "最高", "最低"]:
        assert repaired[col].tolist() == df[col].tolist()
