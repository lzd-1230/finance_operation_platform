from rule_backtest.strategy_templates import STRATEGY_TEMPLATES


def test_gold_518880_defensive_trend_preset_is_available():
    strategy = STRATEGY_TEMPLATES["pid_ma_control"]

    preset = next(
        item
        for item in strategy.param_presets
        if item["id"] == "gold_518880_defensive_trend"
    )

    assert preset["stock_code"] == "518880"
    assert preset["params"]["risk_ma"] >= 100
    assert preset["params"]["cooldown"] >= 5
