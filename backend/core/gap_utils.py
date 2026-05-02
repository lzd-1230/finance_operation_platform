"""
Gap (开盘缺口) 计算工具函数。

供训练环境、回测系统、验证系统共用，确保计算逻辑完全一致。

核心设计：
- Gap定义：(当日开盘价 - 前日收盘价) / 前日收盘价
- 使用tanh压缩到[-0.1, 0.1]范围
- 支持价格偏移处理（前复权后的负价格）
"""

import numpy as np
import pandas as pd
from typing import Optional


def calculate_gap(
    df: pd.DataFrame,
    current_index: int,
    price_offset: float = 0.0
) -> float:
    """
    计算开盘缺口（Gap）特征。

    Gap定义：(当日开盘价 - 前日收盘价) / 前日收盘价

    使用tanh压缩到合理范围，避免极端值影响。

    Args:
        df: 数据DataFrame（必须包含 'open'/'开盘' 和 'close'/'收盘' 列）
        current_index: 当前日期索引（在df中的行索引）
        price_offset: 价格偏移量（用于处理前复权后的负价格）

    Returns:
        归一化的gap值，范围约为[-0.1, 0.1]
        - 0.0: 无gap或数据异常
        - 正值: 高开
        - 负值: 低开

    Examples:
        >>> df = pd.DataFrame({'open': [10.5, 11.0], 'close': [10.0, 10.8]})
        >>> gap = calculate_gap(df, 1)  # 第2天的gap
        >>> # gap = (11.0 - 10.0) / 10.0 = 0.1 → tanh(0.1*10)/10 ≈ 0.076
    """
    # 边界检查
    if current_index <= 0 or current_index >= len(df):
        return 0.0

    try:
        # 识别开盘价和收盘价列（支持中英文列名）
        close_col = 'close' if 'close' in df.columns else '收盘'
        open_col = 'open' if 'open' in df.columns else '开盘'

        if close_col not in df.columns or open_col not in df.columns:
            return 0.0

        # 获取前日收盘价
        prev_close = float(df.iloc[current_index - 1][close_col])

        # 应用价格偏移（如果有）
        if price_offset > 0:
            prev_close += price_offset

        # 获取当日开盘价（决策时已知）
        current_open = float(df.iloc[current_index][open_col])

        # 应用价格偏移（如果有）
        if price_offset > 0:
            current_open += price_offset

        # 防止除零
        if prev_close <= 0:
            return 0.0

        # 计算百分比gap
        gap_pct = (current_open - prev_close) / prev_close

        # 归一化：tanh压缩到[-1, 1]，再缩小到[-0.1, 0.1]
        # 典型gap范围 [-10%, +10%] → tanh压缩 → [-0.1, 0.1]
        gap_scaled = np.tanh(gap_pct * 10) / 10

        return float(gap_scaled)

    except (IndexError, KeyError, ValueError, ZeroDivisionError) as e:
        # 异常情况返回0（无gap）
        # 注意：这里不打印日志，避免在回测时产生大量输出
        return 0.0


def calculate_gap_from_prices(
    prev_close: float,
    current_open: float
) -> float:
    """
    从价格直接计算gap（简化版本）。

    Args:
        prev_close: 前日收盘价
        current_open: 当日开盘价

    Returns:
        归一化的gap值
    """
    if prev_close <= 0:
        return 0.0

    try:
        gap_pct = (current_open - prev_close) / prev_close
        gap_scaled = np.tanh(gap_pct * 10) / 10
        return float(gap_scaled)
    except (ValueError, ZeroDivisionError):
        return 0.0
