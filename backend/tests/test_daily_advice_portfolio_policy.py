import importlib
import json
import os
import sys
from unittest.mock import Mock


def _load_daily_advice_module():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, repo_root)
    old_cwd = os.getcwd()
    try:
        module = importlib.import_module("daily_advice")
    finally:
        os.chdir(old_cwd)
    return module


def test_find_matching_portfolio_session_prefers_running_exact_stock_pool(tmp_path):
    daily_advice = _load_daily_advice_module()
    state_dir = tmp_path / "portfolio_state"
    state_dir.mkdir()
    (state_dir / "portfolio_old.json").write_text(json.dumps({
        "session_id": "portfolio_old",
        "status": "completed",
        "config": {"stock_pool": [
            {"code": "601919", "dataset": "raw"},
            {"code": "513130", "dataset": "raw"},
            {"code": "518880", "dataset": "raw"},
        ]},
    }), encoding="utf-8")
    (state_dir / "portfolio_run.json").write_text(json.dumps({
        "session_id": "portfolio_run",
        "status": "running",
        "config": {"stock_pool": [
            {"code": "518880", "dataset": "raw"},
            {"code": "601919", "dataset": "raw"},
            {"code": "513130", "dataset": "raw"},
        ]},
    }), encoding="utf-8")

    match = daily_advice.find_matching_portfolio_session(
        ["601919", "513130", "518880"],
        state_dir=str(state_dir),
    )

    assert match["session_id"] == "portfolio_run"


def test_apply_portfolio_policy_advice_adds_weight_and_signal_to_stock_rows():
    daily_advice = _load_daily_advice_module()
    all_data = [
        {"code": "601919", "name": "中远海控"},
        {"code": "513130", "name": "恒生科技ETF"},
        {"code": "518880", "name": "黄金ETF"},
    ]
    policy = {
        "target_weights": {"601919": 0.50, "513130": 0.20, "518880": 0.22},
        "cash_weight": 0.08,
        "reference_weights": {"601919": 0.3067, "513130": 0.3067, "518880": 0.3067},
    }

    daily_advice.apply_portfolio_policy_advice(all_data, policy)

    by_code = {row["code"]: row for row in all_data}
    assert by_code["601919"]["portfolio_signal"] == "加仓"
    assert by_code["513130"]["portfolio_signal"] == "减仓"
    assert by_code["518880"]["portfolio_target_weight"] == 0.22


def test_resolve_ppo_model_for_stock_does_not_fall_back_to_other_stock(tmp_path):
    daily_advice = _load_daily_advice_module()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    wrong = model_dir / "PPO_10d600019_demo.pth"
    right = model_dir / "PPO_10d601919_demo.pth"
    wrong.write_bytes(b"wrong")
    right.write_bytes(b"right")

    assert daily_advice.resolve_ppo_model_for_stock(
        "601919",
        training_state_dir=str(tmp_path / "missing_state"),
        model_dir=str(model_dir),
    ) == str(right)
    assert daily_advice.resolve_ppo_model_for_stock(
        "518880",
        training_state_dir=str(tmp_path / "missing_state"),
        model_dir=str(model_dir),
    ) is None


def test_get_ppo_signal_includes_latest_direction_strength(monkeypatch):
    daily_advice = _load_daily_advice_module()
    monkeypatch.setattr(daily_advice, "resolve_ppo_model_for_stock", lambda code: "/tmp/ppo.pth")

    response = Mock()
    response.json.return_value = {
        "metrics": {
            "total_return": 1.2,
            "baseline_return": 0.4,
            "excess_return": 0.8,
            "buy_count": 1,
            "sell_count": 0,
        },
        "results": [
            {
                "date": "2026-05-12",
                "return_pred": [0.10],
                "return_pred_horizons": [20],
                "return_masks": [1.0],
            },
            {
                "date": "2026-05-13",
                "return_pred": [0.42],
                "return_pred_horizons": [20],
                "return_masks": [1.0],
            },
        ],
    }
    post = Mock(return_value=response)
    monkeypatch.setitem(sys.modules, "requests", Mock(post=post))

    signal = daily_advice.get_ppo_signal("601919")

    assert signal["ppo_direction_score"] == 0.42
    assert signal["ppo_direction_label"] == "看涨"
    assert signal["ppo_direction_horizon"] == 20


def test_get_ppo_signal_preserves_bearish_direction_strength(monkeypatch):
    daily_advice = _load_daily_advice_module()
    monkeypatch.setattr(daily_advice, "resolve_ppo_model_for_stock", lambda code: "/tmp/ppo.pth")

    response = Mock()
    response.json.return_value = {
        "metrics": {"total_return": -1.2, "baseline_return": 0.0, "excess_return": -1.2},
        "results": [
            {
                "date": "2026-05-13",
                "return_pred": [-0.37],
                "return_pred_horizons": [20],
                "return_masks": [1.0],
            },
        ],
    }
    monkeypatch.setitem(sys.modules, "requests", Mock(post=Mock(return_value=response)))

    signal = daily_advice.get_ppo_signal("518880")

    assert signal["ppo_direction_score"] == -0.37
    assert signal["ppo_direction_label"] == "看跌"
