"""策略回测实验框架 - 滑动窗口多策略参数搜索

用法:
    cd backend
    python -m rule_backtest.experiments.run_experiment

输出:
    rule_backtest/experiments/results/experiment_log.csv   - 全部实验记录
    rule_backtest/experiments/results/top_strategies.txt    - Top 20 综合排名
"""

import os
import sys
import json
import csv
import time
import itertools
import traceback
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

# 确保可以导入 rule_backtest 模块
_backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from rule_backtest.strategy_base import RuleStrategy, StrategyContext, PositionState
from rule_backtest.signal_engine import SignalEngine
from rule_backtest.execution_engine import ExecutionEngine
from rule_backtest.metrics_adapter import MetricsAdapter
from rule_backtest.schemas import ExecutionConfig, Signal, SignalRecord, EquityPoint
from data_sources.preprocessor import read_stock_csv, DataPreprocessor, TRAINING_INDICATORS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 新增策略定义 - 在此基础上由 Codex 迭代优化
# ============================================================

class RSI_MACD_Strategy(RuleStrategy):
    """RSI + MACD 双重确认策略 - RSI超卖+MACD金叉买入, RSI超买+MACD死叉卖出"""
    template_id = "rsi_macd"
    name = "RSI+MACD双重确认"
    description = "RSI超卖区域且MACD金叉时买入, RSI超买区域且MACD死叉时卖出"
    param_schema = {
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "oversold": {"type": "float", "default": 35.0, "min": 15.0, "max": 45.0},
        "overbought": {"type": "float", "default": 65.0, "min": 55.0, "max": 85.0},
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        idx = ctx.current_index
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig_p = ctx.params.get("signal_period", 9)
        if idx < slow + sig_p:
            return "HOLD"

        # RSI
        period = ctx.params.get("rsi_period", 14)
        oversold = ctx.params.get("oversold", 35.0)
        overbought = ctx.params.get("overbought", 65.0)
        rsi_col = f"rsi_{period}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            close_col = "收盘" if "收盘" in ctx.history.columns else "close"
            closes = ctx.history[close_col].values[:idx + 1]
            if len(closes) < period + 1:
                return "HOLD"
            deltas = np.diff(closes[-(period + 1):])
            gains = np.where(deltas > 0, deltas, 0.0)
            losses = np.where(deltas < 0, -deltas, 0.0)
            avg_gain, avg_loss = np.mean(gains), np.mean(losses)
            rsi = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss)) if avg_loss > 0 else 100.0

        # MACD
        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values[:idx + 1]
        ema_fast = pd.Series(closes).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=sig_p, adjust=False).mean()

        macd_above = macd_line.iloc[-1] > signal_line.iloc[-1]
        prev_macd_above = macd_line.iloc[-2] > signal_line.iloc[-2]
        golden_cross = not prev_macd_above and macd_above
        death_cross = prev_macd_above and not macd_above

        if rsi < oversold and golden_cross:
            return "BUY"
        if rsi > overbought and death_cross:
            return "SELL"
        return "HOLD"


class MA_Volume_Strategy(RuleStrategy):
    """均线交叉 + 放量确认策略"""
    template_id = "ma_volume"
    name = "均线+放量确认"
    description = "均线金叉且放量时买入, 死叉卖出"
    param_schema = {
        "short_window": {"type": "int", "default": 5, "min": 2, "max": 30},
        "long_window": {"type": "int", "default": 20, "min": 5, "max": 60},
        "volume_ratio": {"type": "float", "default": 1.2, "min": 1.0, "max": 3.0},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        short_w = ctx.params.get("short_window", 5)
        long_w = ctx.params.get("long_window", 20)
        vol_ratio = ctx.params.get("volume_ratio", 1.2)
        idx = ctx.current_index
        if idx < long_w:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        volume_col = "成交量" if "成交量" in ctx.history.columns else "volume"
        closes = ctx.history[close_col].values
        volumes = ctx.history[volume_col].values

        short_ma = np.mean(closes[idx - short_w + 1:idx + 1])
        long_ma = np.mean(closes[idx - long_w + 1:idx + 1])
        prev_short_ma = np.mean(closes[idx - short_w:idx])
        prev_long_ma = np.mean(closes[idx - long_w:idx])

        avg_vol = np.mean(volumes[idx - long_w + 1:idx]) if idx >= long_w else 1.0
        cur_vol = volumes[idx]
        is_volume_up = cur_vol >= avg_vol * vol_ratio

        golden = prev_short_ma <= prev_long_ma and short_ma > long_ma
        death = prev_short_ma >= prev_long_ma and short_ma < long_ma

        if golden and is_volume_up:
            return "BUY"
        if death:
            return "SELL"
        return "HOLD"


class Boll_RSI_Strategy(RuleStrategy):
    """布林带 + RSI 过滤策略"""
    template_id = "boll_rsi"
    name = "布林+RSI过滤"
    description = "布林下轨+RSI超卖买入, 布林上轨+RSI超买卖出"
    param_schema = {
        "boll_window": {"type": "int", "default": 20, "min": 10, "max": 60},
        "num_std": {"type": "float", "default": 2.0, "min": 1.0, "max": 3.0},
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "rsi_lower": {"type": "float", "default": 40.0, "min": 15.0, "max": 50.0},
        "rsi_upper": {"type": "float", "default": 60.0, "min": 50.0, "max": 85.0},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        window = ctx.params.get("boll_window", 20)
        num_std = ctx.params.get("num_std", 2.0)
        idx = ctx.current_index
        if idx < window:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        price = float(ctx.row[close_col])

        # Bollinger
        if "boll_lb" in ctx.row.index and "boll_ub" in ctx.row.index:
            lb = float(ctx.row["boll_lb"]) if not pd.isna(ctx.row["boll_lb"]) else None
            ub = float(ctx.row["boll_ub"]) if not pd.isna(ctx.row["boll_ub"]) else None
        else:
            closes = ctx.history[close_col].values[idx - window + 1:idx + 1]
            ma, std = np.mean(closes), np.std(closes)
            lb, ub = ma - num_std * std, ma + num_std * std

        if lb is None or ub is None:
            return "HOLD"

        # RSI
        period = ctx.params.get("rsi_period", 14)
        rsi_col = f"rsi_{period}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            return "HOLD"

        rsi_lower = ctx.params.get("rsi_lower", 40.0)
        rsi_upper = ctx.params.get("rsi_upper", 60.0)

        if price <= lb and rsi < rsi_lower:
            return "BUY"
        if price >= ub and rsi > rsi_upper:
            return "SELL"
        return "HOLD"


class KDJ_MACD_Strategy(RuleStrategy):
    """KDJ + MACD 组合策略"""
    template_id = "kdj_macd"
    name = "KDJ+MACD组合"
    description = "KDJ金叉+MACD金叉买入, KDJ死叉+MACD死叉卖出"
    param_schema = {
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20},
        "kdj_k_low": {"type": "float", "default": 30.0, "min": 10.0, "max": 40.0},
        "kdj_k_high": {"type": "float", "default": 70.0, "min": 60.0, "max": 90.0},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        idx = ctx.current_index
        if idx < 2:
            return "HOLD"

        # KDJ check
        k_col, d_col = "kdj_k", "kdj_d"
        if k_col not in ctx.row.index or d_col not in ctx.row.index:
            return "HOLD"
        if pd.isna(ctx.row[k_col]) or pd.isna(ctx.row[d_col]):
            return "HOLD"

        k_now, d_now = float(ctx.row[k_col]), float(ctx.row[d_col])
        prev = ctx.history.iloc[idx - 1]
        k_prev = float(prev[k_col]) if not pd.isna(prev[k_col]) else 50.0
        d_prev = float(prev[d_col]) if not pd.isna(prev[d_col]) else 50.0

        kdj_golden = k_prev <= d_prev and k_now > d_now
        kdj_death = k_prev >= d_prev and k_now < d_now

        k_low = ctx.params.get("kdj_k_low", 30.0)
        k_high = ctx.params.get("kdj_k_high", 70.0)

        # MACD
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig_p = ctx.params.get("signal_period", 9)
        if idx < slow + sig_p:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values[:idx + 1]
        ema_fast = pd.Series(closes).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=sig_p, adjust=False).mean()

        macd_golden = macd_line.iloc[-2] <= signal_line.iloc[-2] and macd_line.iloc[-1] > signal_line.iloc[-1]
        macd_death = macd_line.iloc[-2] >= signal_line.iloc[-2] and macd_line.iloc[-1] < signal_line.iloc[-1]

        if kdj_golden and k_now < k_low and macd_golden:
            return "BUY"
        if kdj_death and k_now > k_high and macd_death:
            return "SELL"
        return "HOLD"


class MultiMA_Strategy(RuleStrategy):
    """多均线排列策略 - 短中长均线多头排列买入, 空头排列卖出"""
    template_id = "multi_ma"
    name = "多均线排列"
    description = "短中长均线多头排列买入, 空头排列卖出"
    param_schema = {
        "w1": {"type": "int", "default": 5, "min": 2, "max": 10},
        "w2": {"type": "int", "default": 10, "min": 5, "max": 30},
        "w3": {"type": "int", "default": 20, "min": 10, "max": 60},
        "w4": {"type": "int", "default": 60, "min": 20, "max": 120},
        "confirm_days": {"type": "int", "default": 2, "min": 1, "max": 5},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        w1 = ctx.params.get("w1", 5)
        w2 = ctx.params.get("w2", 10)
        w3 = ctx.params.get("w3", 20)
        w4 = ctx.params.get("w4", 60)
        confirm = ctx.params.get("confirm_days", 2)
        idx = ctx.current_index

        if idx < w4 + confirm:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values

        def ma_at(i, w):
            return np.mean(closes[i - w + 1:i + 1])

        # Check if bullish alignment persisted for confirm_days
        bullish_count = 0
        bearish_count = 0
        for offset in range(confirm):
            i = idx - offset
            ma1 = ma_at(i, w1)
            ma2 = ma_at(i, w2)
            ma3 = ma_at(i, w3)
            ma4 = ma_at(i, w4)
            if ma1 > ma2 > ma3 > ma4:
                bullish_count += 1
            if ma1 < ma2 < ma3 < ma4:
                bearish_count += 1

        # Check previous state to detect transition
        prev_bullish = False
        prev_bearish = False
        i = idx - confirm
        if i >= w4:
            ma1 = ma_at(i, w1)
            ma2 = ma_at(i, w2)
            ma3 = ma_at(i, w3)
            ma4 = ma_at(i, w4)
            prev_bullish = ma1 > ma2 > ma3 > ma4
            prev_bearish = ma1 < ma2 < ma3 < ma4

        if bullish_count >= confirm and not prev_bullish:
            return "BUY"
        if bearish_count >= confirm and not prev_bearish:
            return "SELL"
        return "HOLD"


class ATR_Breakout_Strategy(RuleStrategy):
    """ATR通道突破策略"""
    template_id = "atr_breakout"
    name = "ATR通道突破"
    description = "价格突破ATR通道上轨买入, 跌破下轨卖出"
    param_schema = {
        "atr_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "atr_mult": {"type": "float", "default": 2.0, "min": 1.0, "max": 4.0},
        "ma_period": {"type": "int", "default": 20, "min": 5, "max": 60},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        atr_p = ctx.params.get("atr_period", 14)
        mult = ctx.params.get("atr_mult", 2.0)
        ma_p = ctx.params.get("ma_period", 20)
        idx = ctx.current_index
        if idx < max(atr_p, ma_p):
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        price = float(ctx.row[close_col])

        # ATR
        if "atr" in ctx.row.index and not pd.isna(ctx.row["atr"]):
            atr = float(ctx.row["atr"])
        else:
            high_col = "最高" if "最高" in ctx.history.columns else "high"
            low_col = "最低" if "最低" in ctx.history.columns else "low"
            highs = ctx.history[high_col].values[idx - atr_p:idx + 1]
            lows = ctx.history[low_col].values[idx - atr_p:idx + 1]
            closes = ctx.history[close_col].values[idx - atr_p:idx + 1]
            tr = np.maximum(highs[1:] - lows[1:],
                           np.maximum(np.abs(highs[1:] - closes[:-1]),
                                     np.abs(lows[1:] - closes[:-1])))
            atr = np.mean(tr) if len(tr) > 0 else 0.0

        # MA as center line
        closes = ctx.history[close_col].values
        ma = np.mean(closes[idx - ma_p + 1:idx + 1])

        upper = ma + mult * atr
        lower = ma - mult * atr

        if price > upper:
            return "BUY"
        if price < lower:
            return "SELL"
        return "HOLD"


class TrendStrength_Filter_Strategy(RuleStrategy):
    """趋势强度过滤的均线策略 - 仅在ADX确认趋势时交易"""
    template_id = "trend_ma"
    name = "趋势过滤均线"
    description = "ADX确认趋势强度后再执行均线交叉"
    param_schema = {
        "short_window": {"type": "int", "default": 5, "min": 2, "max": 30},
        "long_window": {"type": "int", "default": 20, "min": 5, "max": 60},
        "adx_threshold": {"type": "float", "default": 20.0, "min": 10.0, "max": 40.0},
        "adx_period": {"type": "int", "default": 14, "min": 5, "max": 30},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        short_w = ctx.params.get("short_window", 5)
        long_w = ctx.params.get("long_window", 20)
        adx_thresh = ctx.params.get("adx_threshold", 20.0)
        idx = ctx.current_index

        if idx < long_w:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values

        # MA cross
        short_ma = np.mean(closes[idx - short_w + 1:idx + 1])
        long_ma = np.mean(closes[idx - long_w + 1:idx + 1])
        prev_short = np.mean(closes[idx - short_w:idx])
        prev_long = np.mean(closes[idx - long_w:idx])

        golden = prev_short <= prev_long and short_ma > long_ma
        death = prev_short >= prev_long and short_ma < long_ma

        # DX as trend strength proxy (pre-computed)
        dx_col = "dx_30"
        if dx_col in ctx.row.index and not pd.isna(ctx.row[dx_col]):
            trend_strength = float(ctx.row[dx_col])
        else:
            # Fallback: use price range ratio as trend proxy
            recent = closes[idx - long_w + 1:idx + 1]
            trend_strength = abs(recent[-1] - recent[0]) / recent[0] * 100 if recent[0] > 0 else 0

        if trend_strength < adx_thresh:
            return "HOLD"

        if golden:
            return "BUY"
        if death:
            return "SELL"
        return "HOLD"


class RSI_Divergence_Strategy(RuleStrategy):
    """RSI 背离策略 - 价格新低但RSI不创新低时买入(底背离)"""
    template_id = "rsi_divergence"
    name = "RSI背离"
    description = "价格创新低但RSI未创新低(底背离)买入, 反向卖出"
    param_schema = {
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "lookback": {"type": "int", "default": 20, "min": 10, "max": 60},
        "oversold": {"type": "float", "default": 35.0, "min": 15.0, "max": 45.0},
        "overbought": {"type": "float", "default": 65.0, "min": 55.0, "max": 85.0},
    }

    def _get_rsi(self, ctx: StrategyContext, idx: int) -> float:
        period = ctx.params.get("rsi_period", 14)
        rsi_col = f"rsi_{period}"
        if idx >= 0 and idx < len(ctx.history):
            row = ctx.history.iloc[idx]
            if rsi_col in row.index and not pd.isna(row[rsi_col]):
                return float(row[rsi_col])
        return 50.0

    def generate_signal(self, ctx: StrategyContext) -> str:
        lookback = ctx.params.get("lookback", 20)
        oversold = ctx.params.get("oversold", 35.0)
        overbought = ctx.params.get("overbought", 65.0)
        idx = ctx.current_index
        if idx < lookback:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values

        # Find recent local minimum
        window_closes = closes[idx - lookback + 1:idx + 1]
        window_rsis = [self._get_rsi(ctx, i) for i in range(idx - lookback + 1, idx + 1)]

        cur_price = closes[idx]
        cur_rsi = window_rsis[-1]

        # Find previous local low point
        prev_min_idx = np.argmin(window_closes[:-1])
        prev_low_price = window_closes[prev_min_idx]
        prev_low_rsi = window_rsis[prev_min_idx]

        # Bottom divergence: price makes new low but RSI doesn't
        if cur_price < prev_low_price and cur_rsi > prev_low_rsi and cur_rsi < oversold:
            return "BUY"

        # Top divergence: price makes new high but RSI doesn't
        prev_max_idx = np.argmax(window_closes[:-1])
        prev_high_price = window_closes[prev_max_idx]
        prev_high_rsi = window_rsis[prev_max_idx]

        if cur_price > prev_high_price and cur_rsi < prev_high_rsi and cur_rsi > overbought:
            return "SELL"

        return "HOLD"


class MACD_Zero_Strategy(RuleStrategy):
    """MACD零轴策略 - MACD在零轴上方金叉做多, 零轴下方死叉做空"""
    template_id = "macd_zero"
    name = "MACD零轴"
    description = "MACD零轴上方金叉买入, 零轴下方死叉卖出"
    param_schema = {
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        idx = ctx.current_index
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig_p = ctx.params.get("signal_period", 9)

        if idx < slow + sig_p:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values[:idx + 1]
        ema_fast = pd.Series(closes).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=sig_p, adjust=False).mean()

        cur_macd = macd_line.iloc[-1]
        cur_signal = signal_line.iloc[-1]
        prev_macd = macd_line.iloc[-2]
        prev_signal = signal_line.iloc[-2]

        golden = prev_macd <= prev_signal and cur_macd > cur_signal
        death = prev_macd >= prev_signal and cur_macd < cur_signal

        # Zero axis filter
        if golden and cur_macd > 0:
            return "BUY"
        if death and cur_macd < 0:
            return "SELL"
        return "HOLD"


# ============================================================
# 参数搜索空间定义
# ============================================================

PARAM_GRIDS = {
    "ma_cross": {
        "short_window": [3, 5, 7, 10, 15],
        "long_window": [10, 15, 20, 30, 40, 60],
    },
    "rsi_reversal": {
        "period": [6, 9, 14, 21],
        "oversold": [20, 25, 30, 35],
        "overbought": [65, 70, 75, 80],
    },
    "boll_breakout": {
        "window": [10, 15, 20, 30],
        "num_std": [1.5, 2.0, 2.5, 3.0],
    },
    "volume_breakout": {
        "ma_window": [5, 10, 15, 20, 30],
        "volume_ratio": [1.5, 2.0, 2.5, 3.0],
    },
    "macd_cross": {
        "fast_period": [8, 10, 12],
        "slow_period": [20, 26, 30],
        "signal_period": [7, 9, 12],
    },
    "rsi_macd": {
        "rsi_period": [9, 14],
        "oversold": [25, 30, 35, 40],
        "overbought": [60, 65, 70, 75],
        "fast_period": [10, 12],
        "slow_period": [20, 26],
        "signal_period": [7, 9],
    },
    "ma_volume": {
        "short_window": [3, 5, 7, 10],
        "long_window": [15, 20, 30, 40],
        "volume_ratio": [1.0, 1.2, 1.5, 2.0],
    },
    "boll_rsi": {
        "boll_window": [15, 20, 25],
        "num_std": [1.5, 2.0, 2.5],
        "rsi_period": [9, 14],
        "rsi_lower": [25, 30, 35, 40],
        "rsi_upper": [60, 65, 70, 75],
    },
    "kdj_macd": {
        "fast_period": [10, 12],
        "slow_period": [20, 26],
        "signal_period": [7, 9],
        "kdj_k_low": [20, 30, 40],
        "kdj_k_high": [60, 70, 80],
    },
    "multi_ma": {
        "w1": [3, 5],
        "w2": [8, 10],
        "w3": [15, 20],
        "w4": [40, 60],
        "confirm_days": [1, 2, 3],
    },
    "atr_breakout": {
        "atr_period": [10, 14, 20],
        "atr_mult": [1.5, 2.0, 2.5, 3.0],
        "ma_period": [10, 15, 20],
    },
    "trend_ma": {
        "short_window": [3, 5, 7],
        "long_window": [15, 20, 30],
        "adx_threshold": [15, 20, 25, 30],
    },
    "rsi_divergence": {
        "rsi_period": [9, 14],
        "lookback": [15, 20, 30],
        "oversold": [25, 30, 35],
        "overbought": [65, 70, 75],
    },
    "macd_zero": {
        "fast_period": [8, 10, 12],
        "slow_period": [20, 26, 30],
        "signal_period": [7, 9, 12],
    },
}

# 策略实例注册
ALL_STRATEGIES = {
    "ma_cross": None,  # 从 STRATEGY_TEMPLATES 加载
    "rsi_reversal": None,
    "boll_breakout": None,
    "volume_breakout": None,
    "macd_cross": None,
    "rsi_macd": RSI_MACD_Strategy(),
    "ma_volume": MA_Volume_Strategy(),
    "boll_rsi": Boll_RSI_Strategy(),
    "kdj_macd": KDJ_MACD_Strategy(),
    "multi_ma": MultiMA_Strategy(),
    "atr_breakout": ATR_Breakout_Strategy(),
    "trend_ma": TrendStrength_Filter_Strategy(),
    "rsi_divergence": RSI_Divergence_Strategy(),
    "macd_zero": MACD_Zero_Strategy(),
}


# ============================================================
# 滑动窗口定义
# ============================================================

def generate_windows() -> List[Dict[str, str]]:
    """生成半年/1年/3年滑动窗口"""
    windows = []

    # 半年窗口 (6个月)
    half_years = [
        ("2020-01-01", "2020-06-30"), ("2020-07-01", "2020-12-31"),
        ("2021-01-01", "2021-06-30"), ("2021-07-01", "2021-12-31"),
        ("2022-01-01", "2022-06-30"), ("2022-07-01", "2022-12-31"),
        ("2023-01-01", "2023-06-30"), ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"), ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-05-08"),
    ]
    for s, e in half_years:
        windows.append({"label": f"半年_{s[:7]}", "start": s, "end": e, "type": "half_year"})

    # 1年窗口
    for year in range(2020, 2025):
        windows.append({"label": f"1年_{year}", "start": f"{year}-01-01", "end": f"{year}-12-31", "type": "year"})
    windows.append({"label": "1年_2025YTD", "start": "2025-01-01", "end": "2025-05-08", "type": "year"})

    # 3年滑动窗口 (1年步长)
    for start_year in range(2020, 2023):
        end_year = start_year + 2
        windows.append({
            "label": f"3年_{start_year}-{end_year}",
            "start": f"{start_year}-01-01",
            "end": f"{end_year}-12-31",
            "type": "three_year",
        })
    windows.append({"label": "3年_2023-now", "start": "2023-01-01", "end": "2025-05-08", "type": "three_year"})

    return windows


# ============================================================
# 核心实验运行器
# ============================================================

@dataclass
class ExperimentResult:
    experiment_id: int = 0
    strategy_id: str = ""
    strategy_name: str = ""
    params: str = ""
    window_label: str = ""
    window_type: str = ""
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    win_rate: float = 0.0
    profit_loss_ratio: float = 0.0
    trade_count: int = 0
    avg_holding_days: float = 0.0
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    error: str = ""


def load_full_data(stock_code: str) -> pd.DataFrame:
    """加载完整数据(含技术指标)"""
    csv_path = os.path.join(_backend_dir, "database", "stockData", f"{stock_code}.csv")
    df = read_stock_csv(csv_path)
    if "date" in df.columns and "日期" not in df.columns:
        df = df.rename(columns={"date": "日期"})
    if "日期" in df.columns:
        df["日期"] = pd.to_datetime(df["日期"]).astype(str)
    preprocessor = DataPreprocessor()
    df = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)
    df = df.dropna().reset_index(drop=True)
    return df


def slice_data(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """按日期切片(保留足够的指标预热期)"""
    mask = (df["日期"] >= start) & (df["日期"] <= end)
    return df[mask].reset_index(drop=True)


def run_single_backtest(
    strategy: RuleStrategy,
    params: Dict[str, Any],
    df: pd.DataFrame,
    initial_balance: float = 100000.0,
) -> Optional[Dict]:
    """运行单次回测, 返回指标字典"""
    if len(df) < 30:
        return None

    signal_engine = SignalEngine()
    execution_engine = ExecutionEngine(
        config=ExecutionConfig(
            price_mode="next_open",
            fee_rate=0.0003,
            stamp_tax_rate=0.001,
            slippage_rate=0.0005,
            lot_size=100,
        ),
        initial_balance=initial_balance,
    )
    metrics_adapter = MetricsAdapter()

    try:
        signals = signal_engine.generate_all_signals(
            df=df,
            stock_code="601919",
            strategy=strategy,
            params=params,
        )
        trades, equity_curve = execution_engine.run(df, signals)

        # Benchmark
        close_col = "收盘" if "收盘" in df.columns else "close"
        first_close = float(df.iloc[0][close_col])
        benchmark_shares = int(initial_balance / first_close)
        if benchmark_shares > 0:
            for i, ep in enumerate(equity_curve):
                bench_close = float(df.iloc[i][close_col])
                equity_curve[i] = EquityPoint(
                    date=ep.date,
                    asset=ep.asset,
                    benchmark_asset=round(benchmark_shares * bench_close, 2),
                )

        metrics = metrics_adapter.calculate(
            equity_curve=equity_curve,
            trades=trades,
            initial_balance=initial_balance,
        )

        return {
            "total_return": metrics.total_return,
            "annual_return": metrics.annual_return,
            "max_drawdown": metrics.max_drawdown,
            "sharpe_ratio": metrics.sharpe_ratio,
            "sortino_ratio": metrics.sortino_ratio,
            "win_rate": metrics.win_rate,
            "profit_loss_ratio": metrics.profit_loss_ratio,
            "trade_count": metrics.trade_count,
            "avg_holding_days": metrics.avg_holding_days,
            "benchmark_return": metrics.benchmark_return,
            "excess_return": metrics.excess_return,
        }
    except Exception as e:
        return {"error": str(e)}


def grid_search_params(grid: Dict[str, list]) -> List[Dict[str, Any]]:
    """生成参数组合"""
    keys = list(grid.keys())
    values = list(grid.values())
    combos = []
    for combo in itertools.product(*values):
        combos.append(dict(zip(keys, combo)))
    return combos


def compute_composite_score(window_results: List[Dict]) -> float:
    """
    计算综合评分 - 考虑收益、风险、稳定性
    评分 = 平均超额收益 * 0.3 + 平均夏普 * 30 + 最差窗口超额收益 * 0.2 + 正收益窗口比例 * 20
    """
    if not window_results:
        return -999.0

    excess_returns = [r.get("excess_return", 0) for r in window_results if "error" not in r]
    sharpes = [r.get("sharpe_ratio", 0) for r in window_results if "error" not in r]

    if not excess_returns:
        return -999.0

    avg_excess = np.mean(excess_returns)
    worst_excess = min(excess_returns)
    avg_sharpe = np.mean(sharpes)
    positive_ratio = sum(1 for e in excess_returns if e > 0) / len(excess_returns)

    score = avg_excess * 0.3 + avg_sharpe * 30 + worst_excess * 0.2 + positive_ratio * 20
    return round(score, 4)


def run_all_experiments(
    stock_code: str = "601919",
    max_experiments: int = 2000,
):
    """主实验循环"""
    from rule_backtest.strategy_templates import STRATEGY_TEMPLATES

    # 合并内置策略
    for k in list(ALL_STRATEGIES.keys()):
        if ALL_STRATEGIES[k] is None and k in STRATEGY_TEMPLATES:
            ALL_STRATEGIES[k] = STRATEGY_TEMPLATES[k]

    print(f"[Experiment] 加载 {stock_code} 数据...")
    df_full = load_full_data(stock_code)
    print(f"[Experiment] 数据加载完成: {len(df_full)} 行, 日期范围 {df_full['日期'].iloc[0]} ~ {df_full['日期'].iloc[-1]}")

    windows = generate_windows()
    print(f"[Experiment] 生成 {len(windows)} 个滑动窗口")

    # 预生成所有实验参数组合
    all_combos: List[Tuple[str, Dict]] = []
    for sid, grid in PARAM_GRIDS.items():
        if sid not in ALL_STRATEGIES or ALL_STRATEGIES[sid] is None:
            continue
        for params in grid_search_params(grid):
            all_combos.append((sid, params))

    total_experiments = len(all_combos) * len(windows)
    print(f"[Experiment] 策略参数组合: {len(all_combos)}, × {len(windows)} 窗口 = {total_experiments} 次回测")
    print(f"[Experiment] 独立策略配置: {len(all_combos)}")
    print()

    # 运行实验
    csv_path = os.path.join(RESULTS_DIR, "experiment_log.csv")
    fieldnames = [
        "experiment_id", "strategy_id", "strategy_name", "params",
        "window_label", "window_type",
        "total_return", "annual_return", "max_drawdown",
        "sharpe_ratio", "sortino_ratio", "win_rate", "profit_loss_ratio",
        "trade_count", "avg_holding_days", "benchmark_return", "excess_return",
        "error",
    ]

    # 聚合结果: strategy_id + params -> list of window results
    aggregated: Dict[str, List[Dict]] = {}

    start_time = time.time()
    exp_id = 0
    processed = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for sid, params in all_combos:
            strategy = ALL_STRATEGIES[sid]
            param_key = json.dumps(params, sort_keys=True)
            agg_key = f"{sid}||{param_key}"

            for win in windows:
                exp_id += 1
                df_slice = slice_data(df_full, win["start"], win["end"])

                result = run_single_backtest(strategy, params, df_slice)
                processed += 1

                row = {
                    "experiment_id": exp_id,
                    "strategy_id": sid,
                    "strategy_name": strategy.name,
                    "params": param_key,
                    "window_label": win["label"],
                    "window_type": win["type"],
                    "error": "",
                }

                if result and "error" not in result:
                    row.update(result)
                    if agg_key not in aggregated:
                        aggregated[agg_key] = {"strategy_id": sid, "strategy_name": strategy.name, "params": params, "windows": []}
                    aggregated[agg_key]["windows"].append(result)
                elif result:
                    row["error"] = result.get("error", "unknown")
                else:
                    row["error"] = "data_too_short"

                writer.writerow(row)

                # Progress
                if processed % 500 == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed
                    eta = (total_experiments - processed) / rate if rate > 0 else 0
                    print(f"  [{processed}/{total_experiments}] {rate:.0f} exp/s, ETA {eta:.0f}s")

    elapsed = time.time() - start_time
    print(f"\n[Experiment] 完成! {processed} 次回测, 耗时 {elapsed:.1f}s")
    print(f"[Experiment] 结果已保存: {csv_path}")

    # 计算综合评分并排序
    scored = []
    for agg_key, data in aggregated.items():
        score = compute_composite_score(data["windows"])
        excess_returns = [w.get("excess_return", 0) for w in data["windows"]]
        sharpes = [w.get("sharpe_ratio", 0) for w in data["windows"]]
        returns = [w.get("total_return", 0) for w in data["windows"]]
        drawdowns = [w.get("max_drawdown", 0) for w in data["windows"]]

        scored.append({
            "strategy_id": data["strategy_id"],
            "strategy_name": data["strategy_name"],
            "params": data["params"],
            "composite_score": score,
            "avg_return": round(np.mean(returns), 2),
            "avg_sharpe": round(np.mean(sharpes), 4),
            "avg_excess": round(np.mean(excess_returns), 2),
            "worst_excess": round(min(excess_returns), 2),
            "best_return": round(max(returns), 2),
            "worst_drawdown": round(max(drawdowns), 2),
            "positive_window_ratio": round(sum(1 for e in excess_returns if e > 0) / len(excess_returns), 2),
            "window_count": len(data["windows"]),
        })

    scored.sort(key=lambda x: x["composite_score"], reverse=True)

    # 保存 Top 结果
    top_path = os.path.join(RESULTS_DIR, "top_strategies.txt")
    with open(top_path, "w", encoding="utf-8") as f:
        f.write(f"策略回测实验结果 - {stock_code} - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"总实验次数: {processed}, 独立策略配置: {len(scored)}\n")
        f.write(f"评分公式: 平均超额收益*0.3 + 平均夏普*30 + 最差窗口超额*0.2 + 正收益窗口比*20\n\n")
        f.write("=" * 120 + "\n")
        f.write(f"{'排名':<4} {'策略':<16} {'参数':<55} {'综合分':>8} {'均收益':>8} {'均夏普':>8} {'均超额':>8} {'最差超额':>8} {'正收益比':>8} {'最大回撤':>8}\n")
        f.write("-" * 120 + "\n")
        for i, s in enumerate(scored[:50]):
            param_str = json.dumps(s["params"], ensure_ascii=False, separators=(',', ':'))
            f.write(f"{i+1:<4} {s['strategy_name']:<16} {param_str:<55} {s['composite_score']:>8.2f} "
                    f"{s['avg_return']:>8.2f} {s['avg_sharpe']:>8.4f} {s['avg_excess']:>8.2f} "
                    f"{s['worst_excess']:>8.2f} {s['positive_window_ratio']:>8.2f} {s['worst_drawdown']:>8.2f}\n")

    # 同步保存为 JSON 方便程序读取
    json_path = os.path.join(RESULTS_DIR, "scored_strategies.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scored, f, ensure_ascii=False, indent=2)

    print(f"\n[Experiment] Top 50 策略排名已保存: {top_path}")
    print(f"[Experiment] JSON 结果: {json_path}")

    # 打印 Top 10
    print("\n" + "=" * 100)
    print(f"Top 10 综合排名 (共 {len(scored)} 个策略配置)")
    print("=" * 100)
    for i, s in enumerate(scored[:10]):
        param_str = json.dumps(s["params"], ensure_ascii=False, separators=(',', ':'))
        print(f"  #{i+1} {s['strategy_name']:<16} score={s['composite_score']:.2f} "
              f"avg_ret={s['avg_return']:.1f}% avg_sharpe={s['avg_sharpe']:.3f} "
              f"avg_excess={s['avg_excess']:.1f}% worst_excess={s['worst_excess']:.1f}% "
              f"pos_ratio={s['positive_window_ratio']:.2f}")
        print(f"       params: {param_str}")

    return scored


if __name__ == "__main__":
    run_all_experiments()
