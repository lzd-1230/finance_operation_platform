"""指标字段映射"""

from typing import Dict, List

# 可用指标列表 (与 DataPreprocessor 生成的列名对应)
AVAILABLE_INDICATORS: Dict[str, str] = {
    "macd": "MACD",
    "macd_signal": "MACD信号线",
    "macd_hist": "MACD柱",
    "boll_ub": "布林带上轨",
    "boll_lb": "布林带下轨",
    "boll_mb": "布林带中轨",
    "rsi_14": "RSI(14)",
    "rsi_30": "RSI(30)",
    "kdj_k": "KDJ-K",
    "kdj_d": "KDJ-D",
    "kdj_j": "KDJ-J",
    "wr": "威廉指标",
    "cci_30": "CCI(30)",
    "dx_30": "DX(30)",
    "atr": "ATR",
    "ma5": "MA5",
    "ma10": "MA10",
    "ma20": "MA20",
    "close_30_sma": "30日均线",
    "close_60_sma": "60日均线",
    "close_120_sma": "120日均线",
    "obv": "OBV",
}

# 可用字段 (原始行情 + 派生)
AVAILABLE_FIELDS: Dict[str, str] = {
    "日期": "日期",
    "开盘": "开盘价",
    "收盘": "收盘价",
    "最高": "最高价",
    "最低": "最低价",
    "成交量": "成交量",
    "成交额": "成交额",
    "振幅": "振幅",
    "涨跌幅": "涨跌幅",
    "涨跌额": "涨跌额",
    "换手率": "换手率",
    **AVAILABLE_INDICATORS,
}
