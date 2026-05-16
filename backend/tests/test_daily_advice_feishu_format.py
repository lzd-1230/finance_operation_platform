import importlib
import os
import sys


def _load_daily_advice_module():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, repo_root)
    old_cwd = os.getcwd()
    try:
        module = importlib.import_module("daily_advice")
    finally:
        os.chdir(old_cwd)
    return module


def test_daily_advice_builds_feishu_post_instead_of_raw_markdown_table():
    daily_advice = _load_daily_advice_module()
    all_data = [
        {
            "code": "601919",
            "name": "中远海控",
            "close": 14.09,
            "chg_5d": -0.2,
            "trend": "空头↘",
            "macd": "死叉",
            "rsi": 32.2,
            "ppo_excess": 3.5,
            "ppo_direction_label": "看涨",
            "ppo_direction_score": 0.42,
            "ppo_direction_horizon": 20,
            "llm_signal": "买入",
            "rule_signal": "HOLD",
            "rule_return": -2.91,
        }
    ]
    advice = "1. 中远海控：建议**观望**，暂不抄底。\n2. 风险：控制仓位。"

    payload = daily_advice.build_feishu_post_content(all_data, advice, timestamp_text="2026-05-13 23:08")

    assert payload["zh_cn"]["title"] == "每日投资建议 | 2026-05-13 23:08"
    flattened = "\n".join(
        item.get("text", "")
        for line in payload["zh_cn"]["content"]
        for item in line
        if item.get("tag") == "text"
    )
    assert "| 标的 |" not in flattened
    assert "**" not in flattened
    assert "601919 中远海控" in flattened
    assert "PPO超额 3.5%" in flattened
    assert "RL方向 看涨(+0.42/20日)" in flattened
    assert "MACD状态 死叉" in flattened
    assert "建议观望" in flattened


def test_classify_macd_signal_distinguishes_cross_from_continuation():
    daily_advice = _load_daily_advice_module()

    assert daily_advice.classify_macd_signal(0.013, -0.010)["macd"] == "今日金叉"
    assert daily_advice.classify_macd_signal(0.002, 0.003)["macd"] == "多头延续"
    assert daily_advice.classify_macd_signal(-0.004, 0.001)["macd"] == "今日死叉"
    assert daily_advice.classify_macd_signal(-0.004, -0.006)["macd"] == "空头延续"
