import numpy as np
import pandas as pd

from agents.llm.candlestick_summary import summarize_candlestick_context
from agents.llm.prompt_builder import AccountState, PromptBuilder


def _sample_df_for_engulfing() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "open": [10.8, 10.6, 10.4, 10.1, 10.2, 9.7],
            "high": [10.9, 10.7, 10.5, 10.2, 10.3, 10.5],
            "low": [10.5, 10.3, 10.0, 9.9, 9.7, 9.6],
            "close": [10.6, 10.4, 10.1, 10.0, 9.8, 10.4],
            "volume": [1000, 980, 960, 940, 920, 1350],
        }
    )


def test_bullish_engulfing_summary_detected():
    df = _sample_df_for_engulfing()
    indicators = {
        "macd": np.array([-0.5, -0.4, -0.3, -0.2, -0.1, 0.1]),
        "macd_signal": np.array([-0.4, -0.35, -0.28, -0.2, -0.15, -0.05]),
        "dx": np.array([18, 18, 19, 20, 21, 23]),
        "rsi": np.array([35, 34, 33, 36, 39, 46]),
        "close_30_sma": np.array([10.4, 10.35, 10.3, 10.2, 10.1, 10.0]),
        "close_60_sma": np.array([10.5, 10.45, 10.4, 10.35, 10.3, 10.2]),
    }

    summary = summarize_candlestick_context(df, current_idx=5, indicators=indicators)

    assert summary["primary_pattern"] == "看涨吞没"
    assert summary["tier"] == "L1"
    assert summary["direction"] == "bullish"
    assert summary["needs_confirmation"] is False
    assert summary["confluence_count"] >= 2


def test_prompt_contains_candlestick_section_and_json_constraint():
    df = _sample_df_for_engulfing()
    indicators = {
        "macd": np.array([-0.5, -0.4, -0.3, -0.2, -0.1, 0.1]),
        "macd_signal": np.array([-0.4, -0.35, -0.28, -0.2, -0.15, -0.05]),
        "dx": np.array([18, 18, 19, 20, 21, 23]),
        "rsi": np.array([35, 34, 33, 36, 39, 46]),
        "close_30_sma": np.array([10.4, 10.35, 10.3, 10.2, 10.1, 10.0]),
        "close_60_sma": np.array([10.5, 10.45, 10.4, 10.35, 10.3, 10.2]),
    }
    account = AccountState(
        stock_code="000001",
        stock_owned=1000,
        balance=50000.0,
        cost_price=10.0,
        current_price=10.4,
        today_open_price=10.45,
        yesterday_close_price=10.4,
        last_executed_action=0.35,
    )
    builder = PromptBuilder(history_days=30)

    prompt = builder.build_prompt(
        account=account,
        market_data=df,
        current_idx=5,
        indicators=indicators,
        index_market_data_list=None,
        dates=df["date"].astype(str).tolist(),
    )

    assert "=== 蜡烛图形态摘要 ===" in prompt
    assert "上次已执行动作: +0.350" in prompt
    assert "输出要求（必须严格遵守）" in prompt
    assert '"action": float' in prompt
    assert "只输出一个JSON对象" in prompt
