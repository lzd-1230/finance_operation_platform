"""预置策略模板"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .strategy_base import RuleStrategy, StrategyContext
from .schemas import Signal, SignalRecord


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
    """布林带突破策略 - 价格突破上轨买入，跌破下轨卖出"""

    template_id = "boll_breakout"
    name = "布林带突破"
    description = "价格向上突破布林带上轨买入，跌破下轨卖出"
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

        if price >= ub:
            return "BUY"
        if price <= lb:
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


class PIDMovingAverageControlStrategy(RuleStrategy):
    """PID均线控制策略 - 基于控制论的均线偏离交易系统

    计算价格相对锚定均线的比例(P)、积分(I)、微分(D)控制值，
    当综合控制值超过买入阈值时买入，低于卖出阈值时卖出。
    内置止损、移动止盈、趋势风控（长均线斜率+滚动回撤）、冷却期等多重保护。
    支持辅助入场模式（突破/回踩）和强趋势修复入场。
    """

    template_id = "pid_ma_control"
    name = "PID均线控制"
    description = "基于控制论的均线偏离策略：计算价格相对锚定均线的PID控制值，超过阈值买入/卖出。含止损、移动止盈、趋势风控、冷却期等多重保护机制"
    param_schema = {
        "anchor": {"type": "int", "default": 60, "min": 20, "max": 200, "label": "锚定均线周期"},
        "kp": {"type": "float", "default": 8.250397305388427, "min": 0.0, "max": 10.0, "step": 0.001, "precision": 6, "label": "比例项 Kp"},
        "ki": {"type": "float", "default": 12.0, "min": 0.0, "max": 12.0, "step": 0.001, "precision": 6, "label": "积分项 Ki"},
        "kd": {"type": "float", "default": 3.3532771321090493, "min": 0.0, "max": 10.0, "step": 0.001, "precision": 6, "label": "微分项 Kd"},
        "buy": {"type": "float", "default": 0.32299896679651197, "min": -1.0, "max": 1.0, "step": 0.001, "precision": 6, "label": "买入控制阈值"},
        "sell": {"type": "float", "default": -0.32899066393668486, "min": -1.0, "max": 1.0, "step": 0.001, "precision": 6, "label": "卖出控制阈值"},
        "stop_loss": {"type": "float", "default": 0.12, "min": 0.0, "max": 0.5, "step": 0.001, "precision": 6, "label": "止损比例"},
        "take_profit": {"type": "float", "default": 0.55, "min": 0.0, "max": 5.0, "step": 0.001, "precision": 6, "label": "止盈比例(0=关闭)"},
        "trailing_stop": {"type": "float", "default": 0.06, "min": 0.0, "max": 0.5, "step": 0.001, "precision": 6, "label": "移动止损比例"},
        "min_hold": {"type": "int", "default": 0, "min": 0, "max": 60, "label": "最短持有天数"},
        "cooldown": {"type": "int", "default": 8, "min": 0, "max": 30, "label": "卖出后冷却天数"},
        "risk_ma": {"type": "int", "default": 80, "min": 0, "max": 250, "label": "风控均线周期(0关闭)"},
        "risk_buffer": {"type": "float", "default": 0.0, "min": -0.1, "max": 0.1, "step": 0.001, "precision": 6, "label": "买入风控缓冲"},
        "risk_exit_buffer": {"type": "float", "default": 0.001954673813055791, "min": 0.0, "max": 0.2, "step": 0.001, "precision": 6, "label": "退出风控缓冲"},
        "risk_slope_window": {"type": "int", "default": 10, "min": 1, "max": 120, "label": "风控斜率窗口"},
        "risk_slope_min": {"type": "float", "default": 0.005, "min": -1.0, "max": 0.2, "step": 0.001, "precision": 6, "label": "最小风控斜率"},
        "risk_drawdown_window": {"type": "int", "default": 80, "min": 0, "max": 250, "label": "滚动回撤窗口(0关闭)"},
        "risk_drawdown_limit": {"type": "float", "default": 0.12, "min": 0.0, "max": 0.5, "step": 0.001, "precision": 6, "label": "滚动回撤限制"},
        "risk_cooldown": {"type": "int", "default": 40, "min": 0, "max": 120, "label": "风控冷却天数"},
        "aux_entry": {"type": "int", "default": 0, "min": 0, "max": 3, "label": "辅助入场模式(0关/1突破/2回踩/3双开)"},
        "breakout_window": {"type": "int", "default": 40, "min": 5, "max": 120, "label": "突破窗口"},
        "breakout_buffer": {"type": "float", "default": 0.005, "min": 0.0, "max": 0.1, "step": 0.001, "precision": 6, "label": "突破缓冲"},
        "volume_ma": {"type": "int", "default": 10, "min": 5, "max": 120, "label": "量能均线窗口"},
        "breakout_volume_ratio": {"type": "float", "default": 1.05, "min": 0.0, "max": 5.0, "step": 0.001, "precision": 6, "label": "突破量能倍数"},
        "pullback_ma": {"type": "int", "default": 30, "min": 5, "max": 120, "label": "回踩确认均线"},
        "pullback_lookback": {"type": "int", "default": 20, "min": 5, "max": 120, "label": "回踩观察窗口"},
        "pullback_min_depth": {"type": "float", "default": 0.05, "min": 0.0, "max": 0.5, "step": 0.001, "precision": 6, "label": "最小回踩幅度"},
        "pullback_max_depth": {"type": "float", "default": 0.10, "min": 0.0, "max": 0.8, "step": 0.001, "precision": 6, "label": "最大回踩幅度"},
        "rebound_window": {"type": "int", "default": 3, "min": 1, "max": 30, "label": "反弹确认窗口"},
        "rebound_min": {"type": "float", "default": 0.008, "min": 0.0, "max": 0.3, "step": 0.001, "precision": 6, "label": "最小反弹幅度"},
        "pullback_ma_buffer": {"type": "float", "default": 0.005, "min": -0.1, "max": 0.1, "step": 0.001, "precision": 6, "label": "回踩均线缓冲"},
        "ma_spread_min": {"type": "float", "default": 0.0, "min": -0.2, "max": 0.2, "step": 0.001, "precision": 6, "label": "短均线相对风控线最小强度"},
        "aux_control_min": {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.001, "precision": 6, "label": "辅助入场最小控制值"},
        "recovery_entry": {"type": "int", "default": 0, "min": 0, "max": 1, "label": "强趋势修复入场(0关/1开)"},
        "recovery_breakout_window": {"type": "int", "default": 55, "min": 10, "max": 160, "label": "修复入场突破窗口"},
        "recovery_buffer": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.1, "step": 0.001, "precision": 6, "label": "修复突破缓冲"},
        "recovery_volume_ratio": {"type": "float", "default": 1.0, "min": 0.0, "max": 5.0, "step": 0.001, "precision": 6, "label": "修复入场量能倍数"},
        "recovery_fast_ma": {"type": "int", "default": 20, "min": 5, "max": 120, "label": "修复快均线"},
        "recovery_slow_ma": {"type": "int", "default": 60, "min": 10, "max": 200, "label": "修复慢均线"},
        "recovery_long_ma": {"type": "int", "default": 120, "min": 20, "max": 260, "label": "修复长均线"},
        "recovery_fast_slow_min": {"type": "float", "default": -0.03, "min": -0.2, "max": 0.2, "step": 0.001, "precision": 6, "label": "快慢均线最小强度"},
        "recovery_slow_long_min": {"type": "float", "default": 0.0, "min": -0.2, "max": 0.2, "step": 0.001, "precision": 6, "label": "慢长均线最小强度"},
        "recovery_control_min": {"type": "float", "default": 0.0, "min": -1.0, "max": 20.0, "step": 0.001, "precision": 6, "label": "修复入场最小控制值"},
        "recovery_rsi_min": {"type": "float", "default": 55.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 2, "label": "修复入场最小RSI"},
        "recovery_rsi_max": {"type": "float", "default": 78.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 2, "label": "修复入场最大RSI"},
        "recovery_adx_min": {"type": "float", "default": 18.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 2, "label": "修复入场最小ADX"},
        "recovery_macd_hist_min": {"type": "float", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.001, "precision": 6, "label": "修复入场最小MACD柱"},
        "recovery_cooldown": {"type": "int", "default": 5, "min": 0, "max": 60, "label": "修复入场最短冷却"},
    }
    param_presets = [
        {
            "id": "cosco_601919_robust",
            "name": "中远海控稳健版",
            "description": "601919 无前视搜索默认参数，T日收盘信号，T+1开盘执行。",
            "stock_code": "601919",
            "params": {
                "anchor": 32,
                "kp": 1.0135330548737471,
                "ki": 8.403868673515673,
                "kd": 6.760201592785449,
                "buy": 0.6780222472290323,
                "sell": -0.6785960805900585,
                "stop_loss": 0.13057741858242686,
                "take_profit": 0.0,
                "trailing_stop": 0.09998573668142278,
                "min_hold": 20,
                "cooldown": 3,
            },
        },
        {
            "id": "cosco_601919_defensive",
            "name": "中远海控防守版",
            "description": "601919 强防守默认参数，要求长均线斜率转正，跳过2024年初假突破，优先降低持续下跌中继亏损。",
            "stock_code": "601919",
            "params": {
                "anchor": 60,
                "kp": 8.250397305388427,
                "ki": 12.0,
                "kd": 3.3532771321090493,
                "buy": 0.32299896679651197,
                "sell": -0.32899066393668486,
                "stop_loss": 0.12,
                "take_profit": 0.55,
                "trailing_stop": 0.06,
                "min_hold": 0,
                "cooldown": 8,
                "risk_ma": 80,
                "risk_buffer": 0.0,
                "risk_exit_buffer": 0.001954673813055791,
                "risk_slope_window": 10,
                "risk_slope_min": 0.005,
                "risk_drawdown_window": 80,
                "risk_drawdown_limit": 0.12,
                "risk_cooldown": 40,
            },
        },
        {
            "id": "cosco_601919_recent_balanced",
            "name": "中远海控近期均衡版",
            "description": "601919 近期窗口增强参数，比防守版多捕捉2025年7月反弹，但2021全段回撤略高。",
            "stock_code": "601919",
            "params": {
                "anchor": 80,
                "kp": 1.6582516116785728,
                "ki": 0.0831487743257924,
                "kd": 7.819669727797407,
                "buy": 0.10864638503991493,
                "sell": -0.10862775430414917,
                "stop_loss": 0.08,
                "take_profit": 0.55,
                "trailing_stop": 0.08,
                "min_hold": 15,
                "cooldown": 15,
                "risk_ma": 80,
                "risk_buffer": 0.0,
                "risk_exit_buffer": 0.00045897765601512694,
                "risk_slope_window": 10,
                "risk_slope_min": 0.005,
                "risk_drawdown_window": 60,
                "risk_drawdown_limit": 0.12,
                "risk_cooldown": 40,
            },
        },
        {
            "id": "cosco_601919_defensive_swing",
            "name": "中远海控防守波段增强版",
            "description": "在防守版大风控不变的前提下，加入突破/回踩反弹辅助入场，并放宽移动止损以多保留波段。",
            "stock_code": "601919",
            "params": {
                "anchor": 60,
                "kp": 8.250397305388427,
                "ki": 12.0,
                "kd": 3.3532771321090493,
                "buy": 0.32299896679651197,
                "sell": -0.32899066393668486,
                "stop_loss": 0.12,
                "take_profit": 0.55,
                "trailing_stop": 0.08,
                "min_hold": 0,
                "cooldown": 5,
                "risk_ma": 80,
                "risk_buffer": 0.0,
                "risk_exit_buffer": 0.001954673813055791,
                "risk_slope_window": 10,
                "risk_slope_min": 0.005,
                "risk_drawdown_window": 80,
                "risk_drawdown_limit": 0.12,
                "risk_cooldown": 40,
                "aux_entry": 3,
                "breakout_window": 40,
                "breakout_buffer": 0.005,
                "volume_ma": 10,
                "breakout_volume_ratio": 1.05,
                "pullback_ma": 30,
                "pullback_lookback": 20,
                "pullback_min_depth": 0.05,
                "pullback_max_depth": 0.10,
                "rebound_window": 3,
                "rebound_min": 0.008,
                "pullback_ma_buffer": 0.005,
                "ma_spread_min": 0.0,
                "aux_control_min": 0.0,
            },
        },
        {
            "id": "cosco_601919_defensive_trend_plus",
            "name": "中远海控防守趋势增强版",
            "description": "保留防守版长均线/滚动回撤风控，在当前回撤解除后的强趋势突破中允许修复入场，用于补主升浪但避免下跌中继频繁试错。",
            "stock_code": "601919",
            "params": {
                "anchor": 60,
                "kp": 8.250397305388427,
                "ki": 12.0,
                "kd": 3.3532771321090493,
                "buy": 0.32299896679651197,
                "sell": -0.32899066393668486,
                "stop_loss": 0.12,
                "take_profit": 0.55,
                "trailing_stop": 0.10,
                "min_hold": 0,
                "cooldown": 3,
                "risk_ma": 80,
                "risk_buffer": 0.0,
                "risk_exit_buffer": 0.001954673813055791,
                "risk_slope_window": 10,
                "risk_slope_min": 0.005,
                "risk_drawdown_window": 80,
                "risk_drawdown_limit": 0.12,
                "risk_cooldown": 40,
                "aux_entry": 3,
                "breakout_window": 40,
                "breakout_buffer": 0.005,
                "volume_ma": 10,
                "breakout_volume_ratio": 1.05,
                "pullback_ma": 30,
                "pullback_lookback": 20,
                "pullback_min_depth": 0.05,
                "pullback_max_depth": 0.10,
                "rebound_window": 3,
                "rebound_min": 0.008,
                "pullback_ma_buffer": 0.005,
                "ma_spread_min": 0.0,
                "aux_control_min": 0.0,
                "recovery_entry": 1,
                "recovery_breakout_window": 70,
                "recovery_buffer": 0.0,
                "recovery_volume_ratio": 0.9,
                "recovery_fast_ma": 20,
                "recovery_slow_ma": 60,
                "recovery_long_ma": 120,
                "recovery_fast_slow_min": 0.0,
                "recovery_slow_long_min": 0.0,
                "recovery_control_min": 1.0,
                "recovery_rsi_min": 60.0,
                "recovery_rsi_max": 78.0,
                "recovery_adx_min": 26.0,
                "recovery_macd_hist_min": 0.08,
                "recovery_cooldown": 8,
            },
        },
        {
            "id": "hstech_513130_adaptive",
            "name": "恒生科技适配版",
            "description": "513130 正式DataLoader无前视滑窗适配参数，偏中期趋势与止盈控制。",
            "stock_code": "513130",
            "params": {
                "anchor": 30,
                "kp": 7.874476203072833,
                "ki": 0.040291246699029115,
                "kd": 7.434151644745587,
                "buy": 0.357798257249023,
                "sell": -0.2101909936860565,
                "stop_loss": 0.16,
                "take_profit": 0.35,
                "trailing_stop": 0.0,
                "min_hold": 15,
                "cooldown": 3,
            },
        },
        {
            "id": "gold_518880_defensive_trend",
            "name": "黄金ETF防守趋势版",
            "description": "518880 黄金ETF中低波动趋势适配参数，偏防守趋势跟随，降低频繁交易和下跌中继试错。",
            "stock_code": "518880",
            "params": {
                "anchor": 60,
                "kp": 3.0,
                "ki": 1.0,
                "kd": 4.0,
                "buy": 0.18,
                "sell": -0.18,
                "stop_loss": 0.08,
                "take_profit": 0.25,
                "trailing_stop": 0.06,
                "min_hold": 10,
                "cooldown": 5,
                "risk_ma": 120,
                "risk_buffer": -0.005,
                "risk_exit_buffer": 0.002,
                "risk_slope_window": 20,
                "risk_slope_min": -0.001,
                "risk_drawdown_window": 80,
                "risk_drawdown_limit": 0.10,
                "risk_cooldown": 20,
                "aux_entry": 2,
                "pullback_ma": 60,
                "pullback_lookback": 30,
                "pullback_min_depth": 0.025,
                "pullback_max_depth": 0.09,
                "rebound_window": 3,
                "rebound_min": 0.004,
                "pullback_ma_buffer": 0.004,
                "aux_control_min": -0.05,
            },
        },
    ]

    @staticmethod
    def _param_float(params: Dict[str, Any], key: str, default: float) -> float:
        value = params.get(key, default)
        if value is None:
            return default
        return float(value)

    def _control_value(self, ctx: StrategyContext) -> float:
        anchor = int(ctx.params.get("anchor", 80))
        idx = ctx.current_index
        if anchor < 2 or idx < anchor + 10:
            return 0.0

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = pd.to_numeric(ctx.history[close_col], errors="coerce")
        ma = closes.rolling(anchor).mean()
        err = closes / ma - 1.0
        current_err = float(err.iloc[-1]) if not pd.isna(err.iloc[-1]) else 0.0
        integral = float(err.rolling(10).sum().iloc[-1]) if not pd.isna(err.rolling(10).sum().iloc[-1]) else 0.0
        derivative = float(err.diff().iloc[-1]) if not pd.isna(err.diff().iloc[-1]) else 0.0

        kp = self._param_float(ctx.params, "kp", 1.0135330548737471)
        ki = self._param_float(ctx.params, "ki", 8.403868673515673)
        kd = self._param_float(ctx.params, "kd", 6.760201592785449)
        return kp * current_err + ki * integral + kd * derivative

    def _risk_state(self, ctx: StrategyContext, price: float) -> tuple[bool, bool, bool]:
        risk_ma_window = int(ctx.params.get("risk_ma", 0) or 0)
        risk_drawdown_window = int(ctx.params.get("risk_drawdown_window", 0) or 0)
        if risk_ma_window <= 1 and risk_drawdown_window <= 1:
            return True, False, False

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = pd.to_numeric(ctx.history[close_col], errors="coerce")
        trend_ok = True
        risk_exit = False

        if risk_ma_window > 1 and len(closes) >= risk_ma_window:
            risk_ma = closes.rolling(risk_ma_window).mean()
            ma_now = risk_ma.iloc[-1]
            if not pd.isna(ma_now) and ma_now > 0:
                risk_buffer = self._param_float(ctx.params, "risk_buffer", 0.0)
                risk_exit_buffer = self._param_float(ctx.params, "risk_exit_buffer", 0.0)
                slope_window = max(int(ctx.params.get("risk_slope_window", 20) or 20), 1)
                slope_min = self._param_float(ctx.params, "risk_slope_min", -1.0)
                if len(risk_ma) > slope_window and not pd.isna(risk_ma.iloc[-1 - slope_window]) and risk_ma.iloc[-1 - slope_window] > 0:
                    slope = float(ma_now / risk_ma.iloc[-1 - slope_window] - 1.0)
                else:
                    slope = 0.0
                trend_ok = price >= float(ma_now) * (1.0 + risk_buffer) and slope >= slope_min
                risk_exit = price < float(ma_now) * (1.0 - risk_exit_buffer)

        drawdown_bad = False
        if risk_drawdown_window > 1 and len(closes) >= risk_drawdown_window:
            rolling_high = closes.rolling(risk_drawdown_window).max().iloc[-1]
            drawdown_limit = self._param_float(ctx.params, "risk_drawdown_limit", 0.0)
            if drawdown_limit > 0 and not pd.isna(rolling_high) and rolling_high > 0:
                drawdown_bad = price / float(rolling_high) - 1.0 <= -abs(drawdown_limit)

        return trend_ok, risk_exit, drawdown_bad

    def _aux_entry_reason(self, ctx: StrategyContext, price: float, control: float) -> str:
        aux_entry = int(ctx.params.get("aux_entry", 0) or 0)
        if aux_entry <= 0:
            return ""

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        high_col = "最高" if "最高" in ctx.history.columns else "high"
        volume_col = "成交量" if "成交量" in ctx.history.columns else "volume"

        history = ctx.history
        prior = history.iloc[:-1]
        if prior.empty or high_col not in history.columns:
            return ""

        if control < self._param_float(ctx.params, "aux_control_min", 0.0):
            return ""

        if aux_entry in (1, 3):
            breakout_window = int(ctx.params.get("breakout_window", 40) or 40)
            if breakout_window > 1 and len(prior) >= breakout_window:
                prev_high = pd.to_numeric(prior[high_col], errors="coerce").rolling(breakout_window).max().iloc[-1]
                volume_ok = True
                volume_ratio = self._param_float(ctx.params, "breakout_volume_ratio", 0.0)
                volume_ma_window = int(ctx.params.get("volume_ma", 10) or 10)
                if volume_ratio > 0 and volume_col in history.columns and len(prior) >= volume_ma_window:
                    volume_now = float(ctx.row.get(volume_col, 0.0) or 0.0)
                    volume_ma = pd.to_numeric(prior[volume_col], errors="coerce").rolling(volume_ma_window).mean().iloc[-1]
                    volume_ok = not pd.isna(volume_ma) and volume_ma > 0 and volume_now >= float(volume_ma) * volume_ratio
                if not pd.isna(prev_high) and prev_high > 0:
                    breakout_buffer = self._param_float(ctx.params, "breakout_buffer", 0.0)
                    if price >= float(prev_high) * (1.0 + breakout_buffer) and volume_ok:
                        return "突破辅助入场"

        if aux_entry in (2, 3):
            pullback_ma_window = int(ctx.params.get("pullback_ma", 30) or 30)
            pullback_lookback = int(ctx.params.get("pullback_lookback", 20) or 20)
            rebound_window = max(int(ctx.params.get("rebound_window", 3) or 3), 1)
            if len(history) >= max(pullback_ma_window, pullback_lookback, rebound_window + 1) and pullback_ma_window > 1:
                closes = pd.to_numeric(history[close_col], errors="coerce")
                highs = pd.to_numeric(history[high_col], errors="coerce")
                short_ma = closes.rolling(pullback_ma_window).mean().iloc[-1]
                prior_high = highs.shift(1).rolling(pullback_lookback).max()
                pullback_depth = (closes / prior_high - 1.0).replace([np.inf, -np.inf], np.nan)
                recent_depth = pullback_depth.rolling(rebound_window).min().iloc[-1]
                prev_close = closes.iloc[-1 - rebound_window]
                rebound = price / float(prev_close) - 1.0 if not pd.isna(prev_close) and prev_close > 0 else 0.0
                if not pd.isna(short_ma) and short_ma > 0 and not pd.isna(recent_depth):
                    risk_ma_window = int(ctx.params.get("risk_ma", 0) or 0)
                    ma_spread_ok = True
                    if risk_ma_window > 1 and len(closes) >= risk_ma_window:
                        risk_ma = closes.rolling(risk_ma_window).mean().iloc[-1]
                        if not pd.isna(risk_ma) and risk_ma > 0:
                            ma_spread_min = self._param_float(ctx.params, "ma_spread_min", 0.0)
                            ma_spread_ok = float(short_ma) >= float(risk_ma) * (1.0 + ma_spread_min)
                    min_depth = abs(self._param_float(ctx.params, "pullback_min_depth", 0.05))
                    max_depth = abs(self._param_float(ctx.params, "pullback_max_depth", 0.10))
                    ma_buffer = self._param_float(ctx.params, "pullback_ma_buffer", 0.0)
                    rebound_min = self._param_float(ctx.params, "rebound_min", 0.008)
                    if (
                        ma_spread_ok
                        and price >= float(short_ma) * (1.0 + ma_buffer)
                        and float(recent_depth) <= -min_depth
                        and float(recent_depth) >= -max_depth
                        and rebound >= rebound_min
                    ):
                        return "回踩反弹辅助入场"

        return ""

    def _recovery_entry_reason(self, ctx: StrategyContext, price: float, control: float, drawdown_bad: bool) -> str:
        if int(ctx.params.get("recovery_entry", 0) or 0) <= 0 or drawdown_bad:
            return ""
        if control < self._param_float(ctx.params, "recovery_control_min", 0.0):
            return ""

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        high_col = "最高" if "最高" in ctx.history.columns else "high"
        low_col = "最低" if "最低" in ctx.history.columns else "low"
        volume_col = "成交量" if "成交量" in ctx.history.columns else "volume"
        history = ctx.history
        prior = history.iloc[:-1]
        if prior.empty or high_col not in history.columns:
            return ""

        closes = pd.to_numeric(history[close_col], errors="coerce")
        highs = pd.to_numeric(history[high_col], errors="coerce")
        lows = pd.to_numeric(history[low_col], errors="coerce") if low_col in history.columns else closes
        volumes = pd.to_numeric(history[volume_col], errors="coerce") if volume_col in history.columns else pd.Series(0.0, index=history.index)

        risk_ma_window = int(ctx.params.get("risk_ma", 0) or 0)
        if risk_ma_window > 1 and len(closes) >= risk_ma_window:
            risk_ma = closes.rolling(risk_ma_window).mean().iloc[-1]
            if pd.isna(risk_ma) or risk_ma <= 0 or price < float(risk_ma) * (1.0 + self._param_float(ctx.params, "risk_buffer", 0.0)):
                return ""

        breakout_window = int(ctx.params.get("recovery_breakout_window", 55) or 55)
        if breakout_window <= 1 or len(prior) < breakout_window:
            return ""
        prev_high = highs.iloc[:-1].rolling(breakout_window).max().iloc[-1]
        if pd.isna(prev_high) or prev_high <= 0:
            return ""
        if price < float(prev_high) * (1.0 + self._param_float(ctx.params, "recovery_buffer", 0.0)):
            return ""

        volume_ratio = self._param_float(ctx.params, "recovery_volume_ratio", 0.0)
        volume_ma_window = int(ctx.params.get("volume_ma", 10) or 10)
        if volume_ratio > 0 and len(prior) >= volume_ma_window:
            volume_ma = volumes.iloc[:-1].rolling(volume_ma_window).mean().iloc[-1]
            volume_now = float(ctx.row.get(volume_col, 0.0) or 0.0)
            if pd.isna(volume_ma) or volume_ma <= 0 or volume_now < float(volume_ma) * volume_ratio:
                return ""

        fast_window = int(ctx.params.get("recovery_fast_ma", 20) or 20)
        slow_window = int(ctx.params.get("recovery_slow_ma", 60) or 60)
        long_window = int(ctx.params.get("recovery_long_ma", 120) or 120)
        if len(closes) < max(fast_window, slow_window, long_window) or fast_window <= 1 or slow_window <= 1 or long_window <= 1:
            return ""
        fast_ma = closes.rolling(fast_window).mean().iloc[-1]
        slow_ma = closes.rolling(slow_window).mean().iloc[-1]
        long_ma = closes.rolling(long_window).mean().iloc[-1]
        if pd.isna(fast_ma) or pd.isna(slow_ma) or pd.isna(long_ma) or slow_ma <= 0 or long_ma <= 0:
            return ""
        if float(fast_ma) < float(slow_ma) * (1.0 + self._param_float(ctx.params, "recovery_fast_slow_min", -0.03)):
            return ""
        if float(slow_ma) < float(long_ma) * (1.0 + self._param_float(ctx.params, "recovery_slow_long_min", 0.0)):
            return ""

        delta = closes.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = (100 - 100 / (1 + gain / loss)).replace([np.inf, -np.inf], np.nan).iloc[-1]
        if pd.isna(rsi) or float(rsi) < self._param_float(ctx.params, "recovery_rsi_min", 55.0):
            return ""
        rsi_max = self._param_float(ctx.params, "recovery_rsi_max", 78.0)
        if rsi_max > 0 and float(rsi) > rsi_max:
            return ""

        ema_fast = closes.ewm(span=12, adjust=False).mean()
        ema_slow = closes.ewm(span=26, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        macd_hist = (macd - macd_signal).iloc[-1]
        if pd.isna(macd_hist) or float(macd_hist) < self._param_float(ctx.params, "recovery_macd_hist_min", 0.0):
            return ""

        adx_min = self._param_float(ctx.params, "recovery_adx_min", 18.0)
        if adx_min > 0 and len(closes) >= 30:
            prev_close = closes.shift(1)
            tr = pd.concat([(highs - lows), (highs - prev_close).abs(), (lows - prev_close).abs()], axis=1).max(axis=1)
            up_move = highs.diff()
            down_move = -lows.diff()
            plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=history.index)
            minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=history.index)
            tr_sum = tr.rolling(14).sum()
            plus_di = 100 * plus_dm.rolling(14).sum() / tr_sum
            minus_di = 100 * minus_dm.rolling(14).sum() / tr_sum
            dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
            adx = dx.rolling(14).mean().iloc[-1]
            if pd.isna(adx) or float(adx) < adx_min:
                return ""

        return "强趋势修复入场"

    def generate_signal(self, ctx: StrategyContext) -> str:
        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        price = float(ctx.row[close_col])
        control = self._control_value(ctx)
        buy_threshold = self._param_float(ctx.params, "buy", 0.6780222472290323)
        sell_threshold = self._param_float(ctx.params, "sell", -0.6785960805900585)
        min_hold = int(ctx.params.get("min_hold", 0))
        cooldown = int(ctx.params.get("cooldown", 1))

        if ctx.position.has_stock:
            holding_days = max(ctx.current_index - ctx.position.entry_index, 0)
            if holding_days < min_hold:
                return "HOLD"

            _, risk_exit, drawdown_bad = self._risk_state(ctx, price)
            avg_cost = ctx.position.avg_cost or price
            ret = price / avg_cost - 1.0 if avg_cost > 0 else 0.0
            high_since_entry = max(ctx.position.high_since_entry or price, price)
            drawdown_from_high = price / high_since_entry - 1.0 if high_since_entry > 0 else 0.0

            stop_loss = self._param_float(ctx.params, "stop_loss", 0.13057741858242686)
            take_profit = self._param_float(ctx.params, "take_profit", 0.0)
            trailing_stop = self._param_float(ctx.params, "trailing_stop", 0.09998573668142278)

            if risk_exit or drawdown_bad:
                return "SELL"
            if stop_loss > 0 and ret <= -stop_loss:
                return "SELL"
            if take_profit > 0 and ret >= take_profit:
                return "SELL"
            if trailing_stop > 0 and drawdown_from_high <= -trailing_stop:
                return "SELL"
            if control < sell_threshold:
                return "SELL"
            return "HOLD"

        trend_ok, _, drawdown_bad = self._risk_state(ctx, price)
        recovery_cooldown = int(ctx.params.get("recovery_cooldown", cooldown) or 0)
        normal_entry_ok = ctx.current_index - ctx.position.last_exit_index >= cooldown
        recovery_reason = ""
        if ctx.current_index - ctx.position.last_exit_index >= recovery_cooldown:
            recovery_reason = self._recovery_entry_reason(ctx, price, control, drawdown_bad)
        if (normal_entry_ok and trend_ok and not drawdown_bad and (control > buy_threshold or self._aux_entry_reason(ctx, price, control))) or recovery_reason:
            return "BUY"
        return "HOLD"

    def generate_signals(self, df: pd.DataFrame, stock_code: str, params: Dict[str, Any], start_index: int = 0) -> List[SignalRecord]:
        """
        Generate signals with an internal T+1 execution state.

        The generic signal engine only knows signal-day close prices. This
        strategy needs actual next-open entry prices for stop/trailing-stop
        logic, so it simulates pending execution timing while still returning
        normal SignalRecord objects for the shared ExecutionEngine.
        """
        close_col = "收盘" if "收盘" in df.columns else "close"
        open_col = "开盘" if "开盘" in df.columns else "open"
        date_col = "日期" if "日期" in df.columns else "date"
        high_col = "最高" if "最高" in df.columns else "high"
        volume_col = "成交量" if "成交量" in df.columns else "volume"

        anchor = int(params.get("anchor", 80))
        closes = pd.to_numeric(df[close_col], errors="coerce")
        highs = pd.to_numeric(df[high_col], errors="coerce") if high_col in df.columns else closes
        volumes = pd.to_numeric(df[volume_col], errors="coerce") if volume_col in df.columns else pd.Series(0.0, index=df.index)
        ma = closes.rolling(anchor).mean()
        err = (closes / ma - 1.0).replace([np.inf, -np.inf], np.nan)
        integral = err.rolling(10).sum().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        derivative = err.diff().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        control = (
            self._param_float(params, "kp", 1.0135330548737471) * err.fillna(0.0)
            + self._param_float(params, "ki", 8.403868673515673) * integral
            + self._param_float(params, "kd", 6.760201592785449) * derivative
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        risk_ma_window = int(params.get("risk_ma", 0) or 0)
        if risk_ma_window > 1:
            risk_ma = closes.rolling(risk_ma_window).mean()
            slope_window = max(int(params.get("risk_slope_window", 20) or 20), 1)
            risk_slope = (risk_ma / risk_ma.shift(slope_window) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            risk_ma = pd.Series(np.nan, index=df.index)
            risk_slope = pd.Series(0.0, index=df.index)

        risk_drawdown_window = int(params.get("risk_drawdown_window", 0) or 0)
        if risk_drawdown_window > 1:
            rolling_high = closes.rolling(risk_drawdown_window).max()
            rolling_drawdown = (closes / rolling_high - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            rolling_drawdown = pd.Series(0.0, index=df.index)

        breakout_window = int(params.get("breakout_window", 40) or 40)
        if breakout_window > 1:
            prior_high = highs.shift(1).rolling(breakout_window).max()
        else:
            prior_high = pd.Series(np.nan, index=df.index)
        volume_ma_window = int(params.get("volume_ma", 10) or 10)
        if volume_ma_window > 1:
            volume_ma = volumes.shift(1).rolling(volume_ma_window).mean()
        else:
            volume_ma = pd.Series(np.nan, index=df.index)

        pullback_ma_window = int(params.get("pullback_ma", 30) or 30)
        if pullback_ma_window > 1:
            pullback_ma = closes.rolling(pullback_ma_window).mean()
        else:
            pullback_ma = pd.Series(np.nan, index=df.index)
        pullback_lookback = int(params.get("pullback_lookback", 20) or 20)
        if pullback_lookback > 1:
            pullback_high = highs.shift(1).rolling(pullback_lookback).max()
            pullback_depth = (closes / pullback_high - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            pullback_depth = pd.Series(0.0, index=df.index)
        rebound_window = max(int(params.get("rebound_window", 3) or 3), 1)
        recent_pullback_depth = pullback_depth.rolling(rebound_window).min().fillna(0.0)
        rebound_return = (closes / closes.shift(rebound_window) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        recovery_breakout_window = int(params.get("recovery_breakout_window", 55) or 55)
        if recovery_breakout_window > 1:
            recovery_prior_high = highs.shift(1).rolling(recovery_breakout_window).max()
        else:
            recovery_prior_high = pd.Series(np.nan, index=df.index)
        recovery_fast_window = int(params.get("recovery_fast_ma", 20) or 20)
        recovery_slow_window = int(params.get("recovery_slow_ma", 60) or 60)
        recovery_long_window = int(params.get("recovery_long_ma", 120) or 120)
        recovery_fast_ma = closes.rolling(recovery_fast_window).mean() if recovery_fast_window > 1 else pd.Series(np.nan, index=df.index)
        recovery_slow_ma = closes.rolling(recovery_slow_window).mean() if recovery_slow_window > 1 else pd.Series(np.nan, index=df.index)
        recovery_long_ma = closes.rolling(recovery_long_window).mean() if recovery_long_window > 1 else pd.Series(np.nan, index=df.index)
        delta = closes.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        recovery_rsi = (100 - 100 / (1 + gain / loss)).replace([np.inf, -np.inf], np.nan)
        ema_fast = closes.ewm(span=12, adjust=False).mean()
        ema_slow = closes.ewm(span=26, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        recovery_macd_hist = (macd_line - macd_line.ewm(span=9, adjust=False).mean()).replace([np.inf, -np.inf], np.nan)
        low_col = "最低" if "最低" in df.columns else "low"
        lows = pd.to_numeric(df[low_col], errors="coerce") if low_col in df.columns else closes
        prev_close = closes.shift(1)
        tr = pd.concat([(highs - lows), (highs - prev_close).abs(), (lows - prev_close).abs()], axis=1).max(axis=1)
        up_move = highs.diff()
        down_move = -lows.diff()
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
        tr_sum = tr.rolling(14).sum()
        plus_di = 100 * plus_dm.rolling(14).sum() / tr_sum
        minus_di = 100 * minus_dm.rolling(14).sum() / tr_sum
        dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
        recovery_adx = dx.rolling(14).mean()

        buy_threshold = self._param_float(params, "buy", 0.6780222472290323)
        sell_threshold = self._param_float(params, "sell", -0.6785960805900585)
        stop_loss = self._param_float(params, "stop_loss", 0.13057741858242686)
        take_profit = self._param_float(params, "take_profit", 0.0)
        trailing_stop = self._param_float(params, "trailing_stop", 0.09998573668142278)
        min_hold = int(params.get("min_hold", 0))
        cooldown = int(params.get("cooldown", 1))
        risk_buffer = self._param_float(params, "risk_buffer", 0.0)
        risk_exit_buffer = self._param_float(params, "risk_exit_buffer", 0.0)
        risk_slope_min = self._param_float(params, "risk_slope_min", -1.0)
        risk_drawdown_limit = self._param_float(params, "risk_drawdown_limit", 0.0)
        risk_cooldown = int(params.get("risk_cooldown", 0) or 0)
        aux_entry = int(params.get("aux_entry", 0) or 0)
        aux_control_min = self._param_float(params, "aux_control_min", 0.0)
        breakout_buffer = self._param_float(params, "breakout_buffer", 0.0)
        breakout_volume_ratio = self._param_float(params, "breakout_volume_ratio", 0.0)
        pullback_min_depth = abs(self._param_float(params, "pullback_min_depth", 0.05))
        pullback_max_depth = abs(self._param_float(params, "pullback_max_depth", 0.10))
        pullback_ma_buffer = self._param_float(params, "pullback_ma_buffer", 0.0)
        ma_spread_min = self._param_float(params, "ma_spread_min", 0.0)
        rebound_min = self._param_float(params, "rebound_min", 0.008)
        recovery_entry_enabled = int(params.get("recovery_entry", 0) or 0) > 0
        recovery_buffer = self._param_float(params, "recovery_buffer", 0.0)
        recovery_volume_ratio = self._param_float(params, "recovery_volume_ratio", 0.0)
        recovery_fast_slow_min = self._param_float(params, "recovery_fast_slow_min", -0.03)
        recovery_slow_long_min = self._param_float(params, "recovery_slow_long_min", 0.0)
        recovery_control_min = self._param_float(params, "recovery_control_min", 0.0)
        recovery_rsi_min = self._param_float(params, "recovery_rsi_min", 55.0)
        recovery_rsi_max = self._param_float(params, "recovery_rsi_max", 78.0)
        recovery_adx_min = self._param_float(params, "recovery_adx_min", 18.0)
        recovery_macd_hist_min = self._param_float(params, "recovery_macd_hist_min", 0.0)
        recovery_cooldown = int(params.get("recovery_cooldown", cooldown) or 0)

        signals: List[SignalRecord] = []
        has_stock = False
        entry_price = 0.0
        entry_index = -1
        high_since_entry = 0.0
        last_exit_index = -10**9
        risk_block_until = -1
        pending_signal: Signal = Signal.HOLD

        for idx in range(len(df)):
            row = df.iloc[idx]
            date_val = str(row.get(date_col, f"Day-{idx}"))
            close_price = float(row[close_col])
            open_price = float(row[open_col])
            if idx < start_index:
                signals.append(SignalRecord(date=date_val, signal=Signal.HOLD, price=close_price, reason=""))
                continue

            if pending_signal == Signal.BUY and not has_stock:
                has_stock = True
                entry_price = open_price
                entry_index = idx
                high_since_entry = close_price
            elif pending_signal == Signal.SELL and has_stock:
                has_stock = False
                entry_price = 0.0
                entry_index = -1
                high_since_entry = 0.0
                last_exit_index = idx
            pending_signal = Signal.HOLD

            signal = Signal.HOLD
            reason = ""
            trend_ok = True
            risk_exit = False
            ma_now = risk_ma.iloc[idx]
            if risk_ma_window > 1 and not pd.isna(ma_now) and float(ma_now) > 0:
                trend_ok = close_price >= float(ma_now) * (1.0 + risk_buffer) and float(risk_slope.iloc[idx]) >= risk_slope_min
                risk_exit = close_price < float(ma_now) * (1.0 - risk_exit_buffer)
            drawdown_bad = False
            if risk_drawdown_window > 1 and risk_drawdown_limit > 0:
                drawdown_bad = float(rolling_drawdown.iloc[idx]) <= -abs(risk_drawdown_limit)
            if risk_exit or drawdown_bad:
                risk_block_until = max(risk_block_until, idx + risk_cooldown)

            if has_stock:
                high_since_entry = max(high_since_entry, close_price)
                holding_days = max(idx - entry_index, 0)
                ret = close_price / entry_price - 1.0 if entry_price > 0 else 0.0
                drawdown_from_high = close_price / high_since_entry - 1.0 if high_since_entry > 0 else 0.0
                can_sell = holding_days >= min_hold
                if can_sell and (risk_exit or drawdown_bad):
                    signal = Signal.SELL
                    reason = f"{self.name}: 弱势风控触发 @{close_price:.2f}"
                elif can_sell and stop_loss > 0 and ret <= -stop_loss:
                    signal = Signal.SELL
                    reason = f"{self.name}: 止损触发 @{close_price:.2f}"
                elif can_sell and take_profit > 0 and ret >= take_profit:
                    signal = Signal.SELL
                    reason = f"{self.name}: 止盈触发 @{close_price:.2f}"
                elif can_sell and trailing_stop > 0 and drawdown_from_high <= -trailing_stop:
                    signal = Signal.SELL
                    reason = f"{self.name}: 移动止损触发 @{close_price:.2f}"
                elif can_sell and float(control.iloc[idx]) < sell_threshold:
                    signal = Signal.SELL
                    reason = f"{self.name}: 控制值跌破卖出阈值 @{close_price:.2f}"
            else:
                pid_entry = float(control.iloc[idx]) > buy_threshold
                breakout_entry = False
                pullback_entry = False
                recovery_entry = False
                if aux_entry in (1, 3) and float(control.iloc[idx]) >= aux_control_min:
                    prev_high = prior_high.iloc[idx]
                    volume_ok = True
                    if breakout_volume_ratio > 0:
                        vol_ma = volume_ma.iloc[idx]
                        volume_ok = not pd.isna(vol_ma) and vol_ma > 0 and float(volumes.iloc[idx]) >= float(vol_ma) * breakout_volume_ratio
                    if not pd.isna(prev_high) and float(prev_high) > 0:
                        breakout_entry = close_price >= float(prev_high) * (1.0 + breakout_buffer) and volume_ok
                if aux_entry in (2, 3) and float(control.iloc[idx]) >= aux_control_min:
                    short_ma = pullback_ma.iloc[idx]
                    if not pd.isna(short_ma) and float(short_ma) > 0:
                        ma_spread_ok = True
                        if risk_ma_window > 1 and not pd.isna(ma_now) and float(ma_now) > 0:
                            ma_spread_ok = float(short_ma) >= float(ma_now) * (1.0 + ma_spread_min)
                        depth = float(recent_pullback_depth.iloc[idx])
                        pullback_entry = (
                            ma_spread_ok
                            and close_price >= float(short_ma) * (1.0 + pullback_ma_buffer)
                            and depth <= -pullback_min_depth
                            and depth >= -pullback_max_depth
                            and float(rebound_return.iloc[idx]) >= rebound_min
                        )

                if recovery_entry_enabled and idx - last_exit_index >= recovery_cooldown and not drawdown_bad:
                    prev_high = recovery_prior_high.iloc[idx]
                    fast_ma = recovery_fast_ma.iloc[idx]
                    slow_ma = recovery_slow_ma.iloc[idx]
                    long_ma = recovery_long_ma.iloc[idx]
                    risk_price_ok = True
                    if risk_ma_window > 1 and not pd.isna(ma_now) and float(ma_now) > 0:
                        risk_price_ok = close_price >= float(ma_now) * (1.0 + risk_buffer)
                    volume_ok = True
                    if recovery_volume_ratio > 0:
                        vol_ma = volume_ma.iloc[idx]
                        volume_ok = not pd.isna(vol_ma) and vol_ma > 0 and float(volumes.iloc[idx]) >= float(vol_ma) * recovery_volume_ratio
                    ma_structure_ok = (
                        not pd.isna(fast_ma)
                        and not pd.isna(slow_ma)
                        and not pd.isna(long_ma)
                        and float(slow_ma) > 0
                        and float(long_ma) > 0
                        and float(fast_ma) >= float(slow_ma) * (1.0 + recovery_fast_slow_min)
                        and float(slow_ma) >= float(long_ma) * (1.0 + recovery_slow_long_min)
                    )
                    recovery_entry = (
                        risk_price_ok
                        and volume_ok
                        and ma_structure_ok
                        and not pd.isna(prev_high)
                        and float(prev_high) > 0
                        and close_price >= float(prev_high) * (1.0 + recovery_buffer)
                        and float(control.iloc[idx]) >= recovery_control_min
                        and not pd.isna(recovery_rsi.iloc[idx])
                        and float(recovery_rsi.iloc[idx]) >= recovery_rsi_min
                        and (recovery_rsi_max <= 0 or float(recovery_rsi.iloc[idx]) <= recovery_rsi_max)
                        and not pd.isna(recovery_macd_hist.iloc[idx])
                        and float(recovery_macd_hist.iloc[idx]) >= recovery_macd_hist_min
                        and (
                            recovery_adx_min <= 0
                            or (not pd.isna(recovery_adx.iloc[idx]) and float(recovery_adx.iloc[idx]) >= recovery_adx_min)
                        )
                    )

                normal_entry = idx >= risk_block_until and idx - last_exit_index >= cooldown and trend_ok and not drawdown_bad and (pid_entry or breakout_entry or pullback_entry)
                if normal_entry or recovery_entry:
                    signal = Signal.BUY
                    if pid_entry:
                        reason = f"{self.name}: 控制值突破买入阈值 @{close_price:.2f}"
                    elif breakout_entry:
                        reason = f"{self.name}: 突破辅助入场 @{close_price:.2f}"
                    elif recovery_entry:
                        reason = f"{self.name}: 强趋势修复入场 @{close_price:.2f}"
                    else:
                        reason = f"{self.name}: 回踩反弹辅助入场 @{close_price:.2f}"

            if idx + 1 >= len(df):
                signal = Signal.HOLD
                reason = ""
            signals.append(SignalRecord(date=date_val, signal=signal, price=close_price, reason=reason))
            if signal in (Signal.BUY, Signal.SELL):
                pending_signal = signal

        return signals


class TrendTrackerStrategy(RuleStrategy):
    """趋势追踪策略 - 多模式入场 + 严格风控

    三种入场模式：
    1. 突破入场：价格突破前N日高点+放量+RSI/ADX/MACD确认
    2. 回踩入场：均线多头排列中价格回踩后反弹确认
    3. 动量入场：均线多头+价格站上慢均线+20日涨幅+指标确认

    风控：趋势风控线(长均线斜率)、滚动回撤监控、止损/移动止损/止盈
    """

    template_id = "trend_tracker"
    name = "趋势追踪"
    description = "多模式趋势策略：突破/回踩/动量三种入场，长均线风控线过滤下跌，紧密移动止损保护利润"
    param_schema = {
        "fast_ma": {"type": "int", "default": 15, "min": 5, "max": 60, "label": "快均线"},
        "mid_ma": {"type": "int", "default": 60, "min": 20, "max": 120, "label": "中均线"},
        "slow_ma": {"type": "int", "default": 120, "min": 40, "max": 250, "label": "慢均线"},
        "risk_ma": {"type": "int", "default": 160, "min": 0, "max": 250, "label": "风控均线(0关)"},
        "risk_buffer": {"type": "float", "default": 0.009, "min": -0.02, "max": 0.05, "step": 0.001, "precision": 4, "label": "风控缓冲"},
        "risk_exit_buffer": {"type": "float", "default": 0.002, "min": 0.0, "max": 0.03, "step": 0.001, "precision": 4, "label": "风控退出缓冲"},
        "risk_slope_window": {"type": "int", "default": 15, "min": 5, "max": 40, "label": "风控斜率窗口"},
        "risk_slope_min": {"type": "float", "default": 0.001, "min": -0.01, "max": 0.02, "step": 0.001, "precision": 4, "label": "最小风控斜率"},
        "risk_drawdown_window": {"type": "int", "default": 40, "min": 0, "max": 120, "label": "滚动回撤窗口(0关)"},
        "risk_drawdown_limit": {"type": "float", "default": 0.25, "min": 0.05, "max": 0.5, "step": 0.01, "precision": 2, "label": "滚动回撤限制"},
        "risk_cooldown": {"type": "int", "default": 5, "min": 0, "max": 60, "label": "风控冷却天数"},
        "breakout_window": {"type": "int", "default": 30, "min": 10, "max": 90, "label": "突破窗口"},
        "breakout_buffer": {"type": "float", "default": 0.001, "min": 0.0, "max": 0.03, "step": 0.001, "precision": 4, "label": "突破缓冲"},
        "volume_ma": {"type": "int", "default": 10, "min": 5, "max": 30, "label": "量能均线"},
        "volume_ratio": {"type": "float", "default": 2.1, "min": 0.0, "max": 5.0, "step": 0.1, "precision": 2, "label": "放量倍数"},
        "rsi_entry_min": {"type": "float", "default": 49.0, "min": 30.0, "max": 70.0, "step": 1, "precision": 1, "label": "RSI入场下限"},
        "rsi_entry_max": {"type": "float", "default": 78.0, "min": 60.0, "max": 95.0, "step": 1, "precision": 1, "label": "RSI入场上限"},
        "adx_min": {"type": "float", "default": 8.0, "min": 0.0, "max": 40.0, "step": 1, "precision": 1, "label": "ADX最低"},
        "fast_mid_min": {"type": "float", "default": -0.01, "min": -0.05, "max": 0.05, "step": 0.001, "precision": 4, "label": "快>中均线最小差"},
        "mid_slow_min": {"type": "float", "default": -0.02, "min": -0.05, "max": 0.05, "step": 0.001, "precision": 4, "label": "中>慢均线最小差"},
        "stop_loss": {"type": "float", "default": 0.108, "min": 0.03, "max": 0.25, "step": 0.01, "precision": 3, "label": "止损比例"},
        "trailing_stop": {"type": "float", "default": 0.027, "min": 0.01, "max": 0.20, "step": 0.005, "precision": 3, "label": "移动止损"},
        "take_profit": {"type": "float", "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05, "precision": 2, "label": "止盈(0关闭)"},
        "min_hold": {"type": "int", "default": 2, "min": 0, "max": 20, "label": "最短持有天数"},
        "cooldown": {"type": "int", "default": 0, "min": 0, "max": 30, "label": "冷却天数"},
    }
    param_presets = [
        {
            "id": "hstech_513180_champion",
            "name": "恒生科技ETF版",
            "description": "513180 经过15000次参数搜索优化+手动调优。全期收益+60%，Sharpe 0.57。10/40/80均线趋势判断，10%止损+10%移动止盈+30%止盈，兼顾趋势捕捉与风险控制。",
            "stock_code": "513180",
            "params": {
                "fast_ma": 10, "mid_ma": 40, "slow_ma": 80,
                "risk_ma": 0, "risk_buffer": 0.0, "risk_exit_buffer": 0.0,
                "risk_slope_window": 10, "risk_slope_min": -1.0,
                "risk_drawdown_window": 0, "risk_drawdown_limit": 0.25, "risk_cooldown": 0,
                "breakout_window": 30, "breakout_buffer": 0.001,
                "volume_ma": 10, "volume_ratio": 0.0,
                "rsi_entry_min": 48.0, "rsi_entry_max": 80.0, "adx_min": 0.0,
                "fast_mid_min": -0.02, "mid_slow_min": -0.03,
                "stop_loss": 0.10, "trailing_stop": 0.10, "take_profit": 0.30,
                "min_hold": 2, "cooldown": 3,
            },
        },
        {
            "id": "general_moderate",
            "name": "通用稳健版",
            "description": "适合大部分A股和ETF的通用参数。均线20/60/120+80日风控线+适度止损止盈。",
            "stock_code": "",
            "params": {
                "fast_ma": 20, "mid_ma": 60, "slow_ma": 120,
                "risk_ma": 80, "risk_buffer": 0.0, "risk_exit_buffer": 0.003,
                "risk_slope_window": 10, "risk_slope_min": 0.004,
                "risk_drawdown_window": 80, "risk_drawdown_limit": 0.13, "risk_cooldown": 30,
                "breakout_window": 45, "breakout_buffer": 0.004,
                "volume_ma": 10, "volume_ratio": 0.9,
                "rsi_entry_min": 52.0, "rsi_entry_max": 80.0, "adx_min": 18.0,
                "fast_mid_min": -0.01, "mid_slow_min": -0.02,
                "stop_loss": 0.105, "trailing_stop": 0.105, "take_profit": 0.0,
                "min_hold": 2, "cooldown": 5,
            },
        },
    ]

    @staticmethod
    def _p(params: Dict[str, Any], key: str, default: float) -> float:
        v = params.get(key, default)
        return float(v) if v is not None else default

    def generate_signal(self, ctx: StrategyContext) -> str:
        idx = ctx.current_index
        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        high_col = "最高" if "最高" in ctx.history.columns else "high"
        low_col = "最低" if "最低" in ctx.history.columns else "low"
        volume_col = "成交量" if "成交量" in ctx.history.columns else "volume"

        price = float(ctx.row[close_col])
        closes = ctx.history[close_col].astype(float).values
        highs = ctx.history[high_col].astype(float).values
        volumes = ctx.history[volume_col].astype(float).values if volume_col in ctx.history.columns else np.zeros(idx + 1)

        fast_w = int(ctx.params.get("fast_ma", 15))
        mid_w = int(ctx.params.get("mid_ma", 60))
        slow_w = int(ctx.params.get("slow_ma", 120))
        risk_ma_w = int(ctx.params.get("risk_ma", 0) or 0)
        min_lookback = max(fast_w, mid_w, slow_w, risk_ma_w, 30)
        if idx < min_lookback:
            return "HOLD"

        fast_ma = float(np.mean(closes[idx - fast_w + 1: idx + 1]))
        mid_ma = float(np.mean(closes[idx - mid_w + 1: idx + 1]))
        slow_ma = float(np.mean(closes[idx - slow_w + 1: idx + 1]))

        # RSI
        rsi = 50.0
        rsi_col = "rsi_14"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            # Fallback: compute from history
            rsi_period = 14
            if idx >= rsi_period + 1:
                deltas = np.diff(closes[idx - rsi_period: idx + 1])
                g = np.where(deltas > 0, deltas, 0.0)
                l = np.where(deltas < 0, -deltas, 0.0)
                ag = np.mean(g)
                al = np.mean(l)
                if al > 0:
                    rsi = 100.0 - (100.0 / (1.0 + ag / al))
                else:
                    rsi = 100.0

        # MACD hist
        macd_hist = 0.0
        if "macd" in ctx.row.index and "macd_signal" in ctx.row.index:
            if not pd.isna(ctx.row.get("macd")) and not pd.isna(ctx.row.get("macd_signal")):
                macd_hist = float(ctx.row["macd"]) - float(ctx.row["macd_signal"])

        # ADX
        adx = 20.0
        adx_col = "adx_14" if "adx_14" in ctx.row.index else "dx_30"
        if adx_col in ctx.row.index and not pd.isna(ctx.row[adx_col]):
            adx = float(ctx.row[adx_col])

        # Risk state
        risk_buffer = self._p(ctx.params, "risk_buffer", 0.009)
        risk_exit_buffer = self._p(ctx.params, "risk_exit_buffer", 0.002)
        risk_slope_min = self._p(ctx.params, "risk_slope_min", 0.001)
        risk_slope_w = int(ctx.params.get("risk_slope_window", 15))
        risk_dd_w = int(ctx.params.get("risk_drawdown_window", 0) or 0)
        risk_dd_limit = self._p(ctx.params, "risk_drawdown_limit", 0.25)
        stop_loss = self._p(ctx.params, "stop_loss", 0.108)
        trailing_stop = self._p(ctx.params, "trailing_stop", 0.027)
        take_profit = self._p(ctx.params, "take_profit", 0.20)
        min_hold = int(ctx.params.get("min_hold", 2))
        cooldown = int(ctx.params.get("cooldown", 0))

        trend_ok = True
        risk_exit = False
        drawdown_bad = False

        if risk_ma_w > 1 and idx >= risk_ma_w:
            risk_ma = float(np.mean(closes[idx - risk_ma_w + 1: idx + 1]))
            if risk_ma > 0:
                slope_ref_end = idx - risk_slope_w
                if slope_ref_end >= risk_ma_w:
                    risk_ma_prev = float(np.mean(closes[slope_ref_end - risk_ma_w + 1: slope_ref_end + 1]))
                else:
                    risk_ma_prev = risk_ma
                slope = risk_ma / risk_ma_prev - 1.0 if risk_ma_prev > 0 else 0.0
                trend_ok = price >= risk_ma * (1 + risk_buffer) and slope >= risk_slope_min
                risk_exit = price < risk_ma * (1 - risk_exit_buffer)

        if risk_dd_w > 1 and idx >= risk_dd_w:
            roll_high = float(np.max(highs[idx - risk_dd_w + 1: idx + 1]))
            if roll_high > 0 and price / roll_high - 1.0 <= -abs(risk_dd_limit):
                drawdown_bad = True

        # Position management
        if ctx.position.has_stock:
            holding_days = idx - ctx.position.entry_index
            if holding_days < min_hold:
                return "HOLD"
            avg_cost = ctx.position.avg_cost or price
            ret = price / avg_cost - 1.0 if avg_cost > 0 else 0.0
            high_since = max(ctx.position.high_since_entry or price, price)
            dd_from_high = price / high_since - 1.0 if high_since > 0 else 0.0

            if risk_exit or drawdown_bad:
                return "SELL"
            if stop_loss > 0 and ret <= -stop_loss:
                return "SELL"
            if take_profit > 0 and ret >= take_profit:
                return "SELL"
            if trailing_stop > 0 and dd_from_high <= -trailing_stop:
                return "SELL"
            # Exit if trend breaks (fast < mid)
            fast_mid_min_exit = self._p(ctx.params, "fast_mid_min", 0.014) * 0.5
            if fast_ma < mid_ma * (1 + fast_mid_min_exit) and price < mid_ma:
                return "SELL"
            return "HOLD"

        # Entry logic
        normal_cooldown_ok = idx - ctx.position.last_exit_index >= cooldown
        if not normal_cooldown_ok or not trend_ok or drawdown_bad:
            return "HOLD"

        fast_mid_min = self._p(ctx.params, "fast_mid_min", 0.014)
        mid_slow_min = self._p(ctx.params, "mid_slow_min", 0.027)
        fast_mid = fast_ma >= mid_ma * (1 + fast_mid_min)
        mid_slow = mid_ma >= slow_ma * (1 + mid_slow_min)

        # Mode 1: Breakout
        breakout_w = int(ctx.params.get("breakout_window", 30))
        breakout_buf = self._p(ctx.params, "breakout_buffer", 0.001)
        vol_ma_w = int(ctx.params.get("volume_ma", 10))
        vol_ratio = self._p(ctx.params, "volume_ratio", 2.1)
        rsi_min = self._p(ctx.params, "rsi_entry_min", 49.0)
        rsi_max = self._p(ctx.params, "rsi_entry_max", 78.0)
        adx_min_v = self._p(ctx.params, "adx_min", 8.0)

        breakout = False
        if idx >= breakout_w:
            prior_high = float(np.max(highs[idx - breakout_w: idx]))
            vol_ok = True
            if vol_ratio > 0 and idx >= vol_ma_w:
                vol_ma_val = float(np.mean(volumes[idx - vol_ma_w + 1: idx + 1]))
                vol_ok = vol_ma_val > 0 and volumes[idx] >= vol_ma_val * vol_ratio
            breakout = (
                prior_high > 0
                and price >= prior_high * (1 + breakout_buf)
                and vol_ok
                and rsi >= rsi_min and rsi <= rsi_max
                and adx >= adx_min_v
                and macd_hist >= -0.005
            )

        # Mode 2: Pullback bounce - relaxed for ETF
        pullback = False
        if fast_mid:
            pullback_lb = 20
            if idx >= pullback_lb:
                pb_high = float(np.max(highs[idx - pullback_lb: idx]))
                if pb_high > 0:
                    depth = price / pb_high - 1.0
                    rebound_w = 3
                    if idx >= rebound_w:
                        rebound = price / closes[idx - rebound_w] - 1.0
                        pullback = (
                            price >= fast_ma * 0.998
                            and depth <= -0.03
                            and depth >= -0.25
                            and rebound >= 0.005
                            and rsi <= 80
                        )

        # Mode 3: Momentum - primary mode for ETF
        momentum = False
        if fast_mid:
            ret20 = (price / closes[idx - 20] - 1.0) if idx >= 20 else 0.0
            ret5 = (price / closes[idx - 5] - 1.0) if idx >= 5 else 0.0
            momentum = (
                price >= slow_ma * 0.995
                and ret20 >= -0.01
                and rsi >= 45 and rsi <= 85
                and macd_hist >= -0.01
                and adx >= adx_min_v * 0.5
            )

        # Mode 4: Simple trend entry (fast_ma rising + above risk line)
        simple_trend = False
        if trend_ok and idx >= fast_w + 1:
            fast_ma_prev = float(np.mean(closes[idx - fast_w: idx]))
            simple_trend = (
                fast_ma > fast_ma_prev
                and price >= fast_ma
                and rsi >= rsi_min
                and rsi <= rsi_max
                and macd_hist >= -0.01
            )

        if breakout or pullback or momentum or simple_trend:
            return "BUY"

        if breakout or pullback or momentum:
            return "BUY"
        return "HOLD"


# 策略模板注册表
STRATEGY_TEMPLATES: Dict[str, RuleStrategy] = {
    "ma_cross": MovingAverageCrossStrategy(),
    "rsi_reversal": RSIReversalStrategy(),
    "boll_breakout": BollingerBreakoutStrategy(),
    "volume_breakout": VolumeBreakoutStrategy(),
    "macd_cross": MACDCrossStrategy(),
    "pid_ma_control": PIDMovingAverageControlStrategy(),
    "trend_tracker": TrendTrackerStrategy(),
}
