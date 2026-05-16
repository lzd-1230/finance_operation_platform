import pandas as pd

from rule_backtest.execution_engine import ExecutionEngine
from rule_backtest.schemas import ExecutionConfig, Signal, SignalRecord
from rule_backtest.signal_engine import SignalEngine
from rule_backtest.strategy_base import RuleStrategy
from rule_backtest.strategy_templates import (
    BollingerBreakoutStrategy,
    PIDMovingAverageControlStrategy,
    STRATEGY_TEMPLATES,
)


class SequenceStrategy(RuleStrategy):
    name = "sequence"

    def __init__(self, signals):
        self.signals = signals

    def generate_signal(self, ctx):
        return self.signals[ctx.current_index]


def make_df(closes):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    return pd.DataFrame(
        {
            "日期": [d.strftime("%Y-%m-%d") for d in dates],
            "开盘": closes,
            "收盘": closes,
            "最高": [v + 1 for v in closes],
            "最低": [v - 1 for v in closes],
            "成交量": [1000] * len(closes),
        }
    )


def test_generate_all_signals_keeps_only_executable_transitions():
    df = make_df([10, 11, 12, 13])
    strategy = SequenceStrategy(["BUY", "BUY", "SELL", "SELL"])

    signals = SignalEngine().generate_all_signals(df, "TEST", strategy)

    assert [s.signal for s in signals] == [Signal.BUY, Signal.HOLD, Signal.SELL, Signal.HOLD]


def test_next_open_execution_dates_and_equity_are_aligned():
    df = make_df([10, 20, 30])
    signals = [
        SignalRecord(date="2024-01-01", signal=Signal.BUY, price=10),
        SignalRecord(date="2024-01-02", signal=Signal.SELL, price=20),
        SignalRecord(date="2024-01-03", signal=Signal.HOLD, price=30),
    ]
    engine = ExecutionEngine(
        ExecutionConfig(
            price_mode="next_open",
            fee_rate=0,
            stamp_tax_rate=0,
            slippage_rate=0,
            lot_size=1,
        ),
        initial_balance=100,
    )

    trades, equity = engine.run(df, signals)

    assert equity[0].date == "2024-01-01"
    assert equity[0].asset == 100
    assert trades[0].buy_date == "2024-01-02"
    assert trades[0].sell_date == "2024-01-03"
    assert trades[0].buy_price == 20
    assert trades[0].sell_price == 30
    assert equity[1].asset == 100
    assert equity[2].asset == 150


def test_bollinger_breakout_buys_upper_band_and_sells_lower_band():
    df = make_df([12, 8])
    df["boll_lb"] = [9, 9]
    df["boll_ub"] = [11, 11]
    strategy = BollingerBreakoutStrategy()

    buy = SignalEngine().generate_signal_at(df.iloc[:1], "TEST", strategy, params={"window": 0})
    sell = SignalEngine().generate_signal_at(df, "TEST", strategy, params={"window": 0})

    assert buy.signal == Signal.BUY
    assert sell.signal == Signal.SELL


def test_pid_ma_control_template_defaults_are_registered():
    strategy = STRATEGY_TEMPLATES["pid_ma_control"]
    defaults = strategy.get_param_defaults()
    presets = {preset["id"]: preset for preset in strategy.param_presets}

    assert isinstance(strategy, PIDMovingAverageControlStrategy)
    assert defaults["anchor"] == 60
    assert defaults["min_hold"] == 0
    assert defaults["cooldown"] == 8
    assert defaults["take_profit"] == 0.55
    assert defaults["risk_ma"] == 80
    assert defaults["risk_slope_min"] == 0.005
    assert defaults["aux_entry"] == 0
    assert defaults["recovery_entry"] == 0
    assert presets["cosco_601919_robust"]["stock_code"] == "601919"
    assert presets["cosco_601919_defensive"]["stock_code"] == "601919"
    assert presets["cosco_601919_defensive"]["params"]["risk_ma"] == 80
    assert presets["cosco_601919_recent_balanced"]["stock_code"] == "601919"
    assert presets["cosco_601919_recent_balanced"]["params"]["risk_slope_min"] == 0.005
    assert presets["cosco_601919_defensive_swing"]["stock_code"] == "601919"
    assert presets["cosco_601919_defensive_swing"]["params"]["aux_entry"] == 3
    assert presets["cosco_601919_defensive_trend_plus"]["stock_code"] == "601919"
    assert presets["cosco_601919_defensive_trend_plus"]["params"]["recovery_entry"] == 1
    assert presets["hstech_513130_adaptive"]["stock_code"] == "513130"
    assert presets["hstech_513130_adaptive"]["params"]["anchor"] == 30


def test_pid_ma_control_generates_executable_t_plus_one_signals():
    df = make_df([10, 10, 11, 12, 11, 10])
    strategy = PIDMovingAverageControlStrategy()
    params = {
        "anchor": 2,
        "kp": 1.0,
        "ki": 0.0,
        "kd": 0.0,
        "buy": 0.01,
        "sell": -0.01,
        "stop_loss": 0.0,
        "take_profit": 0.0,
        "trailing_stop": 0.0,
        "min_hold": 0,
        "cooldown": 0,
    }

    signals = SignalEngine().generate_all_signals(df, "TEST", strategy, params=params)

    assert [s.signal for s in signals] == [
        Signal.HOLD,
        Signal.HOLD,
        Signal.BUY,
        Signal.HOLD,
        Signal.SELL,
        Signal.HOLD,
    ]
