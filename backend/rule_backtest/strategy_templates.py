"""预置策略模板"""

from typing import Any, Dict

import numpy as np
import pandas as pd

from .strategy_base import RuleStrategy, StrategyContext


class MovingAverageCrossStrategy(RuleStrategy):
    """均线交叉策略 - 短期均线上穿长期均线买入，下穿卖出"""

    template_id = "ma_cross"
    name = "均线交叉"
    description = "短期均线上穿长期均线买入，下穿卖出"
    param_schema = {
        "short_window": {"type": "int", "default": 5, "min": 2, "max": 60, "label": "短期均线天数"},
        "long_window": {"type": "int", "default": 20, "min": 5, "max": 120, "label": "长期均线天数"},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        short_w = ctx.params.get("short_window", 5)
        long_w = ctx.params.get("long_window", 20)
        idx = ctx.current_index

        if idx < long_w:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values

        short_ma = np.mean(closes[idx - short_w + 1 : idx + 1])
        long_ma = np.mean(closes[idx - long_w + 1 : idx + 1])

        if idx >= 1:
            prev_short_ma = np.mean(closes[idx - short_w : idx])
            prev_long_ma = np.mean(closes[idx - long_w : idx])

            # 金叉：短期均线上穿长期均线
            if prev_short_ma <= prev_long_ma and short_ma > long_ma:
                return "BUY"
            # 死叉：短期均线下穿长期均线
            if prev_short_ma >= prev_long_ma and short_ma < long_ma:
                return "SELL"

        return "HOLD"


class RSIReversalStrategy(RuleStrategy):
    """RSI超买超卖策略 - RSI低于阈值买入，高于阈值卖出"""

    template_id = "rsi_reversal"
    name = "RSI超买超卖"
    description = "RSI低于阈值买入(超卖)，高于阈值卖出(超买)"
    param_schema = {
        "period": {"type": "int", "default": 14, "min": 5, "max": 30, "label": "RSI周期"},
        "oversold": {"type": "float", "default": 30.0, "min": 10.0, "max": 40.0, "label": "超卖阈值"},
        "overbought": {"type": "float", "default": 70.0, "min": 60.0, "max": 90.0, "label": "超买阈值"},
    }

    def _compute_rsi(self, closes: np.ndarray, period: int) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1) :])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def generate_signal(self, ctx: StrategyContext) -> str:
        period = ctx.params.get("period", 14)
        oversold = ctx.params.get("oversold", 30.0)
        overbought = ctx.params.get("overbought", 70.0)

        # 优先使用预计算的 rsi_14 列
        rsi_col = f"rsi_{period}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            close_col = "收盘" if "收盘" in ctx.history.columns else "close"
            closes = ctx.history[close_col].values[: ctx.current_index + 1]
            rsi = self._compute_rsi(closes, period)

        if rsi < oversold:
            return "BUY"
        if rsi > overbought:
            return "SELL"
        return "HOLD"


class BollingerBreakoutStrategy(RuleStrategy):
    """布林带突破策略 - 价格突破下轨买入，突破上轨卖出"""

    template_id = "boll_breakout"
    name = "布林带突破"
    description = "价格突破布林带下轨买入，突破上轨卖出"
    param_schema = {
        "window": {"type": "int", "default": 20, "min": 10, "max": 60, "label": "布林带周期"},
        "num_std": {"type": "float", "default": 2.0, "min": 1.0, "max": 3.0, "label": "标准差倍数"},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        window = ctx.params.get("window", 20)
        num_std = ctx.params.get("num_std", 2.0)
        idx = ctx.current_index

        if idx < window:
            return "HOLD"

        # 优先使用预计算的布林带列
        if "boll_lb" in ctx.row.index and "boll_ub" in ctx.row.index:
            lb = float(ctx.row["boll_lb"]) if not pd.isna(ctx.row["boll_lb"]) else None
            ub = float(ctx.row["boll_ub"]) if not pd.isna(ctx.row["boll_ub"]) else None
        else:
            close_col = "收盘" if "收盘" in ctx.history.columns else "close"
            closes = ctx.history[close_col].values[idx - window + 1 : idx + 1]
            ma = np.mean(closes)
            std = np.std(closes)
            lb = ma - num_std * std
            ub = ma + num_std * std

        if lb is None or ub is None:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        price = float(ctx.row[close_col])

        if price <= lb:
            return "BUY"
        if price >= ub:
            return "SELL"
        return "HOLD"


class VolumeBreakoutStrategy(RuleStrategy):
    """放量突破策略 - 成交量放大且价格突破均线买入"""

    template_id = "volume_breakout"
    name = "放量突破"
    description = "成交量放大且收盘价突破均线时买入，跌破均线卖出"
    param_schema = {
        "ma_window": {"type": "int", "default": 20, "min": 5, "max": 60, "label": "均线周期"},
        "volume_ratio": {"type": "float", "default": 2.0, "min": 1.5, "max": 5.0, "label": "放量倍数"},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        ma_window = ctx.params.get("ma_window", 20)
        volume_ratio = ctx.params.get("volume_ratio", 2.0)
        idx = ctx.current_index

        if idx < ma_window:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        volume_col = "成交量" if "成交量" in ctx.history.columns else "volume"

        closes = ctx.history[close_col].values
        volumes = ctx.history[volume_col].values

        ma = np.mean(closes[idx - ma_window + 1 : idx + 1])
        avg_vol = np.mean(volumes[idx - ma_window + 1 : idx])
        current_vol = volumes[idx]
        price = closes[idx]

        # 放量且价格站上均线 → 买入
        if current_vol >= avg_vol * volume_ratio and price > ma:
            return "BUY"
        # 跌破均线 → 卖出
        if price < ma:
            return "SELL"
        return "HOLD"


class MACDCrossStrategy(RuleStrategy):
    """MACD金叉死叉策略"""

    template_id = "macd_cross"
    name = "MACD金叉死叉"
    description = "MACD线上穿信号线(金叉)买入，下穿(死叉)卖出"
    param_schema = {
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30, "label": "快线周期"},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60, "label": "慢线周期"},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20, "label": "信号线周期"},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        idx = ctx.current_index

        # 优先使用预计算的 MACD 列
        if "macd" in ctx.row.index and "macd_signal" in ctx.row.index:
            if pd.isna(ctx.row["macd"]) or pd.isna(ctx.row["macd_signal"]):
                return "HOLD"
            macd_val = float(ctx.row["macd"])
            signal_val = float(ctx.row["macd_signal"])

            if idx < 1:
                return "HOLD"
            prev_row = ctx.history.iloc[idx - 1]
            if pd.isna(prev_row.get("macd")) or pd.isna(prev_row.get("macd_signal")):
                return "HOLD"
            prev_macd = float(prev_row["macd"])
            prev_signal = float(prev_row["macd_signal"])

            # 金叉
            if prev_macd <= prev_signal and macd_val > signal_val:
                return "BUY"
            # 死叉
            if prev_macd >= prev_signal and macd_val < signal_val:
                return "SELL"
            return "HOLD"

        # 手动计算 MACD
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig = ctx.params.get("signal_period", 9)

        if idx < slow + sig:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values[: idx + 1]

        ema_fast = pd.Series(closes).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=sig, adjust=False).mean()

        if macd_line.iloc[-1] > signal_line.iloc[-1] and macd_line.iloc[-2] <= signal_line.iloc[-2]:
            return "BUY"
        if macd_line.iloc[-1] < signal_line.iloc[-1] and macd_line.iloc[-2] >= signal_line.iloc[-2]:
            return "SELL"

        return "HOLD"


# 策略模板注册表
STRATEGY_TEMPLATES: Dict[str, RuleStrategy] = {
    "ma_cross": MovingAverageCrossStrategy(),
    "rsi_reversal": RSIReversalStrategy(),
    "boll_breakout": BollingerBreakoutStrategy(),
    "volume_breakout": VolumeBreakoutStrategy(),
    "macd_cross": MACDCrossStrategy(),
}
