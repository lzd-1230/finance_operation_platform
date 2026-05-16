"""策略回测实验框架 - Round 2: 精细调参 + 混合策略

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
# Round 1 Top strategies (kept with refined grids)
# ============================================================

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
            if len(highs) < 2:
                return "HOLD"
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


# ============================================================
# Round 2 NEW hybrid strategies
# ============================================================

class ATR_RSI_Strategy(RuleStrategy):
    """ATR通道突破 + RSI过滤策略
    买入: 价格突破ATR上轨 且 RSI < rsi_upper_buy (未超买)
    卖出: 价格跌破ATR下轨 且 RSI > rsi_lower_sell (未超卖)
    """
    template_id = "atr_rsi"
    name = "ATR+RSI混合"
    description = "ATR通道突破配合RSI过滤, 避免在极端区域追涨杀跌"
    param_schema = {
        "atr_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "atr_mult": {"type": "float", "default": 2.0, "min": 1.0, "max": 4.0},
        "ma_period": {"type": "int", "default": 20, "min": 5, "max": 60},
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "rsi_upper_buy": {"type": "float", "default": 60.0, "min": 50.0, "max": 80.0},
        "rsi_lower_sell": {"type": "float", "default": 40.0, "min": 20.0, "max": 50.0},
    }

    def _compute_rsi(self, closes: np.ndarray, period: int) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def generate_signal(self, ctx: StrategyContext) -> str:
        atr_p = ctx.params.get("atr_period", 14)
        mult = ctx.params.get("atr_mult", 2.0)
        ma_p = ctx.params.get("ma_period", 20)
        rsi_p = ctx.params.get("rsi_period", 14)
        rsi_upper_buy = ctx.params.get("rsi_upper_buy", 60.0)
        rsi_lower_sell = ctx.params.get("rsi_lower_sell", 40.0)
        idx = ctx.current_index

        min_period = max(atr_p, ma_p, rsi_p + 1)
        if idx < min_period:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        price = float(ctx.row[close_col])

        # ATR calculation
        if "atr" in ctx.row.index and not pd.isna(ctx.row["atr"]):
            atr = float(ctx.row["atr"])
        else:
            high_col = "最高" if "最高" in ctx.history.columns else "high"
            low_col = "最低" if "最低" in ctx.history.columns else "low"
            highs = ctx.history[high_col].values[idx - atr_p:idx + 1]
            lows = ctx.history[low_col].values[idx - atr_p:idx + 1]
            closes_atr = ctx.history[close_col].values[idx - atr_p:idx + 1]
            if len(highs) < 2:
                return "HOLD"
            tr = np.maximum(highs[1:] - lows[1:],
                           np.maximum(np.abs(highs[1:] - closes_atr[:-1]),
                                     np.abs(lows[1:] - closes_atr[:-1])))
            atr = np.mean(tr) if len(tr) > 0 else 0.0

        # MA center line
        closes = ctx.history[close_col].values
        ma = np.mean(closes[idx - ma_p + 1:idx + 1])
        upper = ma + mult * atr
        lower = ma - mult * atr

        # RSI
        rsi_col = f"rsi_{rsi_p}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            rsi = self._compute_rsi(closes[:idx + 1], rsi_p)

        # Buy: price above ATR upper AND RSI not overbought
        if price > upper and rsi < rsi_upper_buy:
            return "BUY"
        # Sell: price below ATR lower AND RSI not oversold
        if price < lower and rsi > rsi_lower_sell:
            return "SELL"
        return "HOLD"


class ATR_MACD_Strategy(RuleStrategy):
    """ATR通道突破 + MACD零轴确认策略
    买入: 价格突破ATR上轨 且 MACD > 0 (零轴上方确认趋势)
    卖出: 价格跌破ATR下轨 且 MACD < 0 (零轴下方确认趋势)
    """
    template_id = "atr_macd"
    name = "ATR+MACD混合"
    description = "ATR通道突破配合MACD零轴确认, 只在趋势方向突破时交易"
    param_schema = {
        "atr_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "atr_mult": {"type": "float", "default": 2.0, "min": 1.0, "max": 4.0},
        "ma_period": {"type": "int", "default": 20, "min": 5, "max": 60},
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        atr_p = ctx.params.get("atr_period", 14)
        mult = ctx.params.get("atr_mult", 2.0)
        ma_p = ctx.params.get("ma_period", 20)
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig_p = ctx.params.get("signal_period", 9)
        idx = ctx.current_index

        min_period = max(atr_p, ma_p, slow + sig_p)
        if idx < min_period:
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
            closes_atr = ctx.history[close_col].values[idx - atr_p:idx + 1]
            if len(highs) < 2:
                return "HOLD"
            tr = np.maximum(highs[1:] - lows[1:],
                           np.maximum(np.abs(highs[1:] - closes_atr[:-1]),
                                     np.abs(lows[1:] - closes_atr[:-1])))
            atr = np.mean(tr) if len(tr) > 0 else 0.0

        # MA center line
        closes = ctx.history[close_col].values
        ma = np.mean(closes[idx - ma_p + 1:idx + 1])
        upper = ma + mult * atr
        lower = ma - mult * atr

        # MACD
        closes_for_macd = closes[:idx + 1]
        ema_fast = pd.Series(closes_for_macd).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes_for_macd).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_val = float(macd_line.iloc[-1])

        if np.isnan(macd_val):
            return "HOLD"

        # Buy: price above ATR upper AND MACD > 0
        if price > upper and macd_val > 0:
            return "BUY"
        # Sell: price below ATR lower AND MACD < 0
        if price < lower and macd_val < 0:
            return "SELL"
        return "HOLD"


class RSI_MACD_Zero_Strategy(RuleStrategy):
    """RSI反转 + MACD零轴过滤策略
    买入: RSI < oversold 且 MACD > 0 (只在上升趋势中抄底)
    卖出: RSI > overbought 且 MACD < 0 (只在下降趋势中逃顶)
    """
    template_id = "rsi_macd_zero"
    name = "RSI+MACD零轴"
    description = "RSI超卖反转配合MACD零轴过滤, 只在趋势方向交易"
    param_schema = {
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "oversold": {"type": "float", "default": 30.0, "min": 15.0, "max": 45.0},
        "overbought": {"type": "float", "default": 70.0, "min": 55.0, "max": 85.0},
        "fast_period": {"type": "int", "default": 12, "min": 5, "max": 30},
        "slow_period": {"type": "int", "default": 26, "min": 10, "max": 60},
        "signal_period": {"type": "int", "default": 9, "min": 3, "max": 20},
    }

    def _compute_rsi(self, closes: np.ndarray, period: int) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def generate_signal(self, ctx: StrategyContext) -> str:
        rsi_p = ctx.params.get("rsi_period", 14)
        oversold = ctx.params.get("oversold", 30.0)
        overbought = ctx.params.get("overbought", 70.0)
        fast = ctx.params.get("fast_period", 12)
        slow = ctx.params.get("slow_period", 26)
        sig_p = ctx.params.get("signal_period", 9)
        idx = ctx.current_index

        min_period = max(rsi_p + 1, slow + sig_p)
        if idx < min_period:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.history.columns else "close"
        closes = ctx.history[close_col].values

        # RSI
        rsi_col = f"rsi_{rsi_p}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            rsi = self._compute_rsi(closes[:idx + 1], rsi_p)

        # MACD
        closes_for_macd = closes[:idx + 1]
        ema_fast = pd.Series(closes_for_macd).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(closes_for_macd).ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_val = float(macd_line.iloc[-1])

        if np.isnan(macd_val):
            return "HOLD"

        # Buy: RSI oversold AND MACD above zero (buy dips in uptrend)
        if rsi < oversold and macd_val > 0:
            return "BUY"
        # Sell: RSI overbought AND MACD below zero (sell rallies in downtrend)
        if rsi > overbought and macd_val < 0:
            return "SELL"
        return "HOLD"


class ATR_Trend_Strategy(RuleStrategy):
    """ATR通道 + 均线趋势过滤策略
    买入: 价格突破ATR上轨 且 短期均线 > 长期均线 (趋势确认)
    卖出: 价格跌破ATR下轨 且 短期均线 < 长期均线 (趋势确认)
    """
    template_id = "atr_trend"
    name = "ATR+趋势过滤"
    description = "ATR通道突破配合均线趋势确认, 只在趋势方向突破时交易"
    param_schema = {
        "atr_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "atr_mult": {"type": "float", "default": 2.0, "min": 1.0, "max": 4.0},
        "short_window": {"type": "int", "default": 5, "min": 2, "max": 15},
        "long_window": {"type": "int", "default": 20, "min": 10, "max": 60},
    }

    def generate_signal(self, ctx: StrategyContext) -> str:
        atr_p = ctx.params.get("atr_period", 14)
        mult = ctx.params.get("atr_mult", 2.0)
        short_w = ctx.params.get("short_window", 5)
        long_w = ctx.params.get("long_window", 20)
        idx = ctx.current_index

        min_period = max(atr_p, long_w)
        if idx < min_period:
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
            closes_atr = ctx.history[close_col].values[idx - atr_p:idx + 1]
            if len(highs) < 2:
                return "HOLD"
            tr = np.maximum(highs[1:] - lows[1:],
                           np.maximum(np.abs(highs[1:] - closes_atr[:-1]),
                                     np.abs(lows[1:] - closes_atr[:-1])))
            atr = np.mean(tr) if len(tr) > 0 else 0.0

        # ATR channel (use short_window MA as center for faster response)
        closes = ctx.history[close_col].values
        center_ma = np.mean(closes[idx - short_w + 1:idx + 1])
        upper = center_ma + mult * atr
        lower = center_ma - mult * atr

        # Trend filter: short MA vs long MA
        short_ma = np.mean(closes[idx - short_w + 1:idx + 1])
        long_ma = np.mean(closes[idx - long_w + 1:idx + 1])

        # Buy: price above ATR upper AND uptrend confirmed
        if price > upper and short_ma > long_ma:
            return "BUY"
        # Sell: price below ATR lower AND downtrend confirmed
        if price < lower and short_ma < long_ma:
            return "SELL"
        return "HOLD"


class Adaptive_RSI_Strategy(RuleStrategy):
    """自适应RSI策略 - 根据ATR波动率动态调整RSI阈值
    高波动(ATR > vol_threshold): 放宽阈值 oversold=20, overbought=80
    低波动(ATR <= vol_threshold): 收紧阈值 oversold=35, overbought=65
    """
    template_id = "adaptive_rsi"
    name = "自适应RSI"
    description = "根据ATR波动率动态调整RSI超买超卖阈值"
    param_schema = {
        "rsi_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "atr_period": {"type": "int", "default": 14, "min": 5, "max": 30},
        "vol_threshold": {"type": "float", "default": 0.03, "min": 0.01, "max": 0.10},
    }

    def _compute_rsi(self, closes: np.ndarray, period: int) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def generate_signal(self, ctx: StrategyContext) -> str:
        rsi_p = ctx.params.get("rsi_period", 14)
        atr_p = ctx.params.get("atr_period", 14)
        vol_thresh = ctx.params.get("vol_threshold", 0.03)
        idx = ctx.current_index

        min_period = max(rsi_p + 1, atr_p)
        if idx < min_period:
            return "HOLD"

        close_col = "收盘" if "收盘" in ctx.row.index else "close"
        closes = ctx.history[close_col].values
        price = float(closes[idx])

        # ATR (normalized as ratio of price)
        if "atr" in ctx.row.index and not pd.isna(ctx.row["atr"]):
            atr = float(ctx.row["atr"])
        else:
            high_col = "最高" if "最高" in ctx.history.columns else "high"
            low_col = "最低" if "最低" in ctx.history.columns else "low"
            highs = ctx.history[high_col].values[idx - atr_p:idx + 1]
            lows = ctx.history[low_col].values[idx - atr_p:idx + 1]
            closes_atr = ctx.history[close_col].values[idx - atr_p:idx + 1]
            if len(highs) < 2:
                return "HOLD"
            tr = np.maximum(highs[1:] - lows[1:],
                           np.maximum(np.abs(highs[1:] - closes_atr[:-1]),
                                     np.abs(lows[1:] - closes_atr[:-1])))
            atr = np.mean(tr) if len(tr) > 0 else 0.0

        # Normalize ATR as percentage of price
        if price <= 0:
            return "HOLD"
        atr_pct = atr / price

        # Adaptive thresholds based on volatility
        if atr_pct > vol_thresh:
            # High volatility: widen thresholds
            oversold = 20.0
            overbought = 80.0
        else:
            # Low volatility: tighten thresholds
            oversold = 35.0
            overbought = 65.0

        # RSI
        rsi_col = f"rsi_{rsi_p}"
        if rsi_col in ctx.row.index and not pd.isna(ctx.row[rsi_col]):
            rsi = float(ctx.row[rsi_col])
        else:
            rsi = self._compute_rsi(closes[:idx + 1], rsi_p)

        if rsi < oversold:
            return "BUY"
        if rsi > overbought:
            return "SELL"
        return "HOLD"


# ============================================================
# 参数搜索空间定义 - Round 2 精细调参
# ============================================================

PARAM_GRIDS = {
    # --- Round 1 winners: refined grids ---
    "atr_breakout": {
        "atr_period": [5, 7, 8, 9, 10, 12, 14, 16, 18, 20],
        "atr_mult": [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5],
        "ma_period": [5, 7, 8, 10, 12, 15, 18, 20],
    },
    "rsi_reversal": {
        "period": [10, 12, 14, 16, 18],
        "oversold": [18, 20, 22, 25, 28, 30],
        "overbought": [60, 63, 65, 68, 70, 72, 75],
    },
    "macd_zero": {
        "fast_period": [6, 7, 8, 9, 10, 12],
        "slow_period": [18, 20, 22, 24, 26, 28, 30],
        "signal_period": [5, 6, 7, 8, 9, 10, 12],
    },
    # --- ma_cross baseline (reduced) ---
    "ma_cross": {
        "short_window": [5, 10],
        "long_window": [20, 30],
    },
    # --- Round 2 new hybrid strategies ---
    "atr_rsi": {
        "atr_period": [7, 10, 14],
        "atr_mult": [1.5, 2.0, 2.5],
        "ma_period": [8, 10, 15],
        "rsi_period": [10, 14],
        "rsi_upper_buy": [55, 60, 65],
        "rsi_lower_sell": [35, 40, 45],
    },
    "atr_macd": {
        "atr_period": [7, 10, 14],
        "atr_mult": [1.5, 2.0, 2.5],
        "ma_period": [8, 10, 15],
        "fast_period": [8, 12],
        "slow_period": [20, 26],
        "signal_period": [7, 9],
    },
    "rsi_macd_zero": {
        "rsi_period": [10, 14],
        "oversold": [20, 25, 30, 35],
        "overbought": [65, 70, 75],
        "fast_period": [8, 12],
        "slow_period": [20, 26],
        "signal_period": [7, 9],
    },
    "atr_trend": {
        "atr_period": [7, 10, 14],
        "atr_mult": [1.5, 2.0, 2.5, 3.0],
        "short_window": [3, 5, 7],
        "long_window": [15, 20, 30],
    },
    "adaptive_rsi": {
        "rsi_period": [10, 14, 18],
        "atr_period": [10, 14],
        "vol_threshold": [0.02, 0.03, 0.04, 0.05],
    },
}

# 策略实例注册
ALL_STRATEGIES = {
    "ma_cross": None,  # 从 STRATEGY_TEMPLATES 加载
    "rsi_reversal": None,  # 从 STRATEGY_TEMPLATES 加载
    "atr_breakout": ATR_Breakout_Strategy(),
    "macd_zero": MACD_Zero_Strategy(),
    "atr_rsi": ATR_RSI_Strategy(),
    "atr_macd": ATR_MACD_Strategy(),
    "rsi_macd_zero": RSI_MACD_Zero_Strategy(),
    "atr_trend": ATR_Trend_Strategy(),
    "adaptive_rsi": Adaptive_RSI_Strategy(),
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
    print(f"[Experiment] 策略参数组合: {len(all_combos)}, x {len(windows)} 窗口 = {total_experiments} 次回测")
    print(f"[Experiment] 独立策略配置: {len(all_combos)}")

    # Print strategy breakdown
    strategy_counts = {}
    for sid, _ in all_combos:
        strategy_counts[sid] = strategy_counts.get(sid, 0) + 1
    for sid, count in sorted(strategy_counts.items()):
        sname = ALL_STRATEGIES[sid].name if ALL_STRATEGIES[sid] else sid
        print(f"  {sid:<20} ({sname}): {count} combos")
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
        f.write(f"策略回测实验结果 Round 2 - {stock_code} - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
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
