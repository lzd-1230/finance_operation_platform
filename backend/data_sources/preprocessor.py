"""
Data preprocessing module.
Handles data splitting, normalization, and feature engineering.
"""

import os
from typing import Tuple, Optional, List
import pandas as pd
import numpy as np
try:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
except ImportError:
    MinMaxScaler = None
    StandardScaler = None


# =============================================================================
# 训练指标的单一数据源 (Single Source of Truth)
# =============================================================================
# 这些常量定义了训练、预测和回测中使用的统一指标列表
# 修改这些常量将同时影响所有使用它们的模块

TRAINING_INDICATORS = [
    'macd',           # MACD + Signal + Histogram
    'boll',           # Bollinger Bands (Upper/Lower/Middle)
    'rsi_14',         # 14-day RSI (最常用)
    'rsi_30',         # 30-day RSI
    'kdj',            # Stochastic KDJ
    'wr',             # Williams %R
    'cci_30',         # 30-day CCI
    'dx_30',          # 30-day Directional Index
    'atr',            # Average True Range
    'ma5',            # 5-day SMA
    'ma10',           # 10-day SMA
    'ma20',           # 20-day SMA
    'close_30_sma',   # 30-day SMA
    'close_60_sma',   # 60-day SMA
    'close_120_sma',  # 120-day SMA
    'obv',            # On Balance Volume
]

# =============================================================================
# 多时间帧指标 (Multi-Timeframe Indicators)
# =============================================================================
# 周线指标：用于周K特征（13列：macd=3, boll=3, rsi_14=1, rsi_30=1, kdj=3, ma10=1, ma20=1）
WEEKLY_INDICATORS = ['macd', 'rsi_14', 'rsi_30', 'boll', 'kdj', 'ma10', 'ma20']
# 月线指标：用于月K特征（10列：macd=3, boll=3, rsi_14=1, rsi_30=1, ma10=1, ma20=1）
MONTHLY_INDICATORS = ['macd', 'rsi_14', 'rsi_30', 'boll', 'ma10', 'ma20']

# 非数值列（需要在训练/预测时删除）
NON_NUMERIC_COLUMNS = ['\u65e5\u671f', '\u80a1\u7968\u4ee3\u7801', 'date', 'code']


# Some datasets are stored as GBK but read as UTF-8, producing mojibake column names.
# Normalize those column names so OHLC matching is consistent across the pipeline.
_MOJIBAKE_COL_MAP = {
    '\u00c8\u00d5\u00c6\u00da': '\u65e5\u671f',     # ÈÕÆÚ -> 日期
    '\u00bf\u00aa\u00c5\u00cc': '\u5f00\u76d8',     # ¿ªÅÌ -> 开盘
    '\u00ca\u00d5\u00c5\u00cc': '\u6536\u76d8',     # ÊÕÅÌ -> 收盘
    '\u00d7\u00ee\u00b8\u00df': '\u6700\u9ad8',     # ×î¸ß -> 最高
    '\u00d7\u00ee\u00b5\u00cd': '\u6700\u4f4e',     # ×îµÍ -> 最低
    '\u00b3\u00c9\u00bd\u00bb\u00c1\u00bf': '\u6210\u4ea4\u91cf',  # ³É½»Á¿ -> 成交量
    '\u00b3\u00c9\u00bd\u00bb\u00b6\u00ee': '\u6210\u4ea4\u989d',  # ³É½»¶î -> 成交额
    '\u00d5\u00f1\u00b7\u00f9': '\u632f\u5e45',     # Õñ·ù -> 振幅
    '\u00d5\u00c7\u00b5\u00f8\u00b7\u00f9': '\u6da8\u8dcc\u5e45',  # ÕÇµø·ù -> 涨跌幅
    '\u00d5\u00c7\u00b5\u00f8\u00b6\u00ee': '\u6da8\u8dcc\u989d',  # ÕÇµø¶î -> 涨跌额
    '\u00bb\u00bb\u00ca\u00d6\u00c2\u00ca': '\u6362\u624b\u7387',  # »»ÊÖÂÊ -> 换手率
}

_EXPECTED_PRICE_COLS = {
    '\u65e5\u671f', '\u5f00\u76d8', '\u6536\u76d8', '\u6700\u9ad8', '\u6700\u4f4e',
    '\u6210\u4ea4\u91cf', '\u6210\u4ea4\u989d', '\u632f\u5e45', '\u6da8\u8dcc\u5e45', '\u6da8\u8dcc\u989d', '\u6362\u624b\u7387',
    'date', 'open', 'close', 'high', 'low', 'volume', 'amount'
}

ETF_PREFIXES = ("51", "52", "15", "16", "11", "56")


def _normalize_stock_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize stock CSV column names (strip + mojibake fix)."""
    df = df.copy()
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    rename_map = {c: _MOJIBAKE_COL_MAP[c] for c in df.columns if c in _MOJIBAKE_COL_MAP}
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _has_expected_columns(columns: List[str]) -> bool:
    return any(c in _EXPECTED_PRICE_COLS for c in columns)


def _pick_col(df: pd.DataFrame, candidates: Tuple[str, ...]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _is_etf_code(stock_code: Optional[str]) -> bool:
    code = str(stock_code or "").strip()
    return len(code) == 6 and code.startswith(ETF_PREFIXES)


def repair_market_data_quality(df: pd.DataFrame, stock_code: Optional[str] = None) -> pd.DataFrame:
    """Repair deterministic OHLCV quality defects before feature engineering.

    ETF fallback data can contain valid OHLC/volume but zero-dominated amount.
    A zero amount column is worse than an approximation because it creates a
    symbol-specific constant feature and breaks amount-derived scale checks.
    """
    if df is None or df.empty:
        return df

    result = df.copy()
    close_col = _pick_col(result, ("收盘", "close", "Close"))
    volume_col = _pick_col(result, ("成交量", "volume", "Volume", "vol"))
    amount_col = _pick_col(result, ("成交额", "amount", "Amount"))

    if close_col is None or volume_col is None or amount_col is None:
        return result

    close = pd.to_numeric(result[close_col], errors="coerce")
    volume = pd.to_numeric(result[volume_col], errors="coerce")
    amount = pd.to_numeric(result[amount_col], errors="coerce")
    valid_estimate = (close > 0) & (volume > 0)
    zero_or_missing = amount.isna() | (amount.abs() <= 1e-12)

    if len(result) == 0:
        return result

    zero_ratio = float(zero_or_missing.mean())
    should_repair = zero_ratio >= 0.95 and bool(valid_estimate.any())
    if not should_repair:
        return result

    # Restrict the automatic repair to ETFs by default; allow non-ETF repair
    # only when amount is entirely absent/zero, which is also unambiguously bad.
    if not _is_etf_code(stock_code) and zero_ratio < 0.999:
        return result

    repaired = amount.copy()
    repaired.loc[zero_or_missing & valid_estimate] = (
        volume.loc[zero_or_missing & valid_estimate] * close.loc[zero_or_missing & valid_estimate]
    )
    result[amount_col] = repaired
    return result


def read_stock_csv(path: str) -> pd.DataFrame:
    """Read stock CSV with encoding fallback and normalized column names."""
    last_err = None
    # Try default/utf-8 first
    for encoding in (None, 'utf-8', 'gbk', 'gb2312'):
        try:
            df = pd.read_csv(path, encoding=encoding) if encoding else pd.read_csv(path)
        except Exception as e:
            last_err = e
            continue
        df = _normalize_stock_columns(df)
        # If still no recognizable columns, fall back to positional rename (common for GBK mojibake).
        if not _has_expected_columns(list(df.columns)) and len(df.columns) >= 5:
            positional = [
                '\u65e5\u671f', '\u5f00\u76d8', '\u6536\u76d8', '\u6700\u9ad8', '\u6700\u4f4e',
                '\u6210\u4ea4\u91cf', '\u6210\u4ea4\u989d', '\u632f\u5e45', '\u6da8\u8dcc\u5e45', '\u6da8\u8dcc\u989d', '\u6362\u624b\u7387'
            ]
            rename_pos = {}
            for i, name in enumerate(positional):
                if i < len(df.columns):
                    rename_pos[df.columns[i]] = name
            df = df.rename(columns=rename_pos)
        # If columns look sane (or mojibake fixed), return
        if _has_expected_columns(list(df.columns)) or any(c in _MOJIBAKE_COL_MAP.values() for c in df.columns):
            return df
        # Otherwise keep trying other encodings
        if encoding is None:
            # fall through to try explicit encodings
            continue
        return df
    if last_err:
        raise last_err
    raise FileNotFoundError(f"Failed to read CSV: {path}")


# =============================================================================
# 多时间帧 (Multi-Timeframe) 功能
# =============================================================================

def _get_date_column(df: pd.DataFrame) -> Optional[str]:
    """Return the name of the date column in the DataFrame."""
    for col in ['日期', 'date']:
        if col in df.columns:
            return col
    return None


def resample_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    将日K数据重采样为周K线（以周一为锚点）。

    聚合规则：
        open  → first
        close → last
        high  → max
        low   → min
        volume/amount → sum

    Args:
        daily_df: 日K DataFrame，需包含日期列('日期'或'date')和OHLCV列

    Returns:
        周 K DataFrame，DatetimeIndex，行数约为日线/5
    """
    if daily_df is None or len(daily_df) == 0:
        return daily_df.copy() if daily_df is not None else pd.DataFrame()

    df = daily_df.copy()
    date_col = _get_date_column(df)
    if date_col is None:
        raise ValueError("DataFrame must have a date column ('日期' or 'date')")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    # Define aggregation rules for known OHLCV columns
    agg_rules = {}
    ohlcv_map = {
        '开盘': 'first', 'open': 'first',
        '收盘': 'last', 'close': 'last',
        '最高': 'max', 'high': 'max',
        '最低': 'min', 'low': 'min',
        '成交量': 'sum', 'volume': 'sum',
        '成交额': 'sum', 'amount': 'sum',
    }
    for col in df.columns:
        agg_rules[col] = ohlcv_map.get(col, 'last')

    weekly = df.resample('W-MON').agg(agg_rules)
    weekly = weekly.dropna(how='all')
    return weekly


def resample_to_monthly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    将日K数据重采样为月K线（以自然月为周期）。

    聚合规则同 resample_to_weekly。

    Args:
        daily_df: 日K DataFrame

    Returns:
        月 K DataFrame，DatetimeIndex，行数约为日线/21
    """
    if daily_df is None or len(daily_df) == 0:
        return daily_df.copy() if daily_df is not None else pd.DataFrame()

    df = daily_df.copy()
    date_col = _get_date_column(df)
    if date_col is None:
        raise ValueError("DataFrame must have a date column ('日期' or 'date')")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    agg_rules = {}
    ohlcv_map = {
        '开盘': 'first', 'open': 'first',
        '收盘': 'last', 'close': 'last',
        '最高': 'max', 'high': 'max',
        '最低': 'min', 'low': 'min',
        '成交量': 'sum', 'volume': 'sum',
        '成交额': 'sum', 'amount': 'sum',
    }
    for col in df.columns:
        agg_rules[col] = ohlcv_map.get(col, 'last')

    monthly = df.resample('ME').agg(agg_rules)
    monthly = monthly.dropna(how='all')
    return monthly


def compute_multi_timeframe_features(
    daily_df: pd.DataFrame,
    use_multi_timeframe: bool = False
) -> pd.DataFrame:
    """
    计算多时间帧（周线/月线）技术指标并拼接到日K DataFrame。

    当 use_multi_timeframe=False 时，直接返回原 DataFrame 的拷贝（零开销）。
    当 use_multi_timeframe=True 时：
        1. 将日K重采样为周K/月K
        2. 在周K/月K上计算技术指标
        3. 用 ffill 对齐回日K每一行
        4. 拼接为 fused DataFrame（原列 + 13周线 + 10月线 = +23列）

    Args:
        daily_df: 日K DataFrame（从 read_stock_csv 获取）
        use_multi_timeframe: 是否启用多时间帧特征

    Returns:
        拼接后的 DataFrame
    """
    if not use_multi_timeframe:
        return daily_df.copy()

    result = daily_df.copy()
    date_col = _get_date_column(daily_df)
    if date_col is None:
        return result

    # Daily dates as datetime for alignment
    daily_dates = pd.to_datetime(daily_df[date_col])
    # Only exclude raw OHLCV columns from "original" — indicator columns
    # may overlap in name between daily and weekly/monthly
    raw_cols = set(_EXPECTED_PRICE_COLS) | set(NON_NUMERIC_COLUMNS)
    preprocessor = DataPreprocessor()

    # ---- Weekly features ----
    weekly_bars = resample_to_weekly(daily_df)
    if len(weekly_bars) > 0:
        weekly_bars = weekly_bars.reset_index()
        # The index column gets renamed to the date_col name by reset_index
        if 'index' in weekly_bars.columns and date_col not in weekly_bars.columns:
            weekly_bars = weekly_bars.rename(columns={'index': date_col})

        # Compute indicators on weekly bars (fresh — only raw OHLCV columns present)
        weekly_bars = preprocessor.add_technical_indicators(weekly_bars, WEEKLY_INDICATORS)

        # Identify indicator columns (those computed by add_technical_indicators)
        weekly_indicator_names = ['macd', 'macd_signal', 'macd_hist',
                                  'boll_ub', 'boll_lb', 'boll_mb',
                                  'rsi_30', 'rsi_14', 'kdj_k', 'kdj_d', 'kdj_j',
                                  'ma10', 'ma20']
        indicator_cols = [c for c in weekly_indicator_names if c in weekly_bars.columns]

        # Rename with weekly_ prefix
        rename_map = {c: f'weekly_{c}' for c in indicator_cols}
        weekly_features = weekly_bars[indicator_cols].rename(columns=rename_map)

        # Align to daily dates using ffill
        weekly_features.index = pd.to_datetime(weekly_bars[date_col])
        # First ffill within weekly data to fill indicator warmup NaNs,
        # then reindex to daily dates (filling gaps between weekly bars)
        weekly_features = weekly_features.ffill()
        weekly_features = weekly_features.reindex(daily_dates.values, method='ffill')
        weekly_features = weekly_features.reset_index(drop=True)

        result = pd.concat([result, weekly_features], axis=1)

    # ---- Monthly features ----
    monthly_bars = resample_to_monthly(daily_df)
    if len(monthly_bars) > 0:
        monthly_bars = monthly_bars.reset_index()
        if 'index' in monthly_bars.columns and date_col not in monthly_bars.columns:
            monthly_bars = monthly_bars.rename(columns={'index': date_col})

        monthly_bars = preprocessor.add_technical_indicators(monthly_bars, MONTHLY_INDICATORS)

        # Identify indicator columns (those computed by add_technical_indicators)
        monthly_indicator_names = ['macd', 'macd_signal', 'macd_hist',
                                   'boll_ub', 'boll_lb', 'boll_mb',
                                   'rsi_30', 'rsi_14', 'ma10', 'ma20']
        indicator_cols = [c for c in monthly_indicator_names if c in monthly_bars.columns]

        rename_map = {c: f'monthly_{c}' for c in indicator_cols}
        monthly_features = monthly_bars[indicator_cols].rename(columns=rename_map)

        monthly_features.index = pd.to_datetime(monthly_bars[date_col])
        # First ffill within monthly data to fill indicator warmup NaNs
        monthly_features = monthly_features.ffill()
        monthly_features = monthly_features.reindex(daily_dates.values, method='ffill')
        monthly_features = monthly_features.reset_index(drop=True)

        result = pd.concat([result, monthly_features], axis=1)

    return result


def load_stock_data(
    stock_code: str,
    dataset: str,
    stock_data_path: str,
    feature_names: List[str] = None,
    train_ratio: float = 0.8,
    return_dates: bool = False,
    use_multi_timeframe: bool = False
) -> Tuple[pd.DataFrame, int] | Tuple[pd.DataFrame, List[str], int]:
    """
    统一的股票数据加载函数，用于训练和回测。

    始终从原始数据(stockData)加载并动态计算技术指标，确保特征一致性。
    这是训练和回测模块的数据加载单一数据源(Single Source of Truth)。

    Args:
        stock_code: 股票代码 (如 "600019")
        dataset: 数据集类型 ("raw"=全量, "train"=前80%, "test"=后20%)
        stock_data_path: stockData目录的路径
        feature_names: 指定的特征列顺序（用于对齐训练时的特征），若提供则按此顺序选择列
        train_ratio: 训练/测试切分比例 (默认0.8)
        return_dates: 是否返回日期列表

    Returns:
        如果 return_dates=False: (df, dropped_rows)
        如果 return_dates=True: (df, dates, dropped_rows)

    Raises:
        FileNotFoundError: 如果原始数据文件不存在

    Example:
        >>> df, dropped = load_stock_data("600019", "train", "/path/to/stockData")
        >>> df, dates, dropped = load_stock_data("600019", "test", "/path/to/stockData", return_dates=True)
    """
    # 1. 从stockData加载原始数据
    raw_path = os.path.join(stock_data_path, f"{stock_code}.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw stock data not found: {raw_path}")

    df = read_stock_csv(raw_path)
    df = repair_market_data_quality(df, stock_code=stock_code)

    # 2. 提取日期列
    dates = []
    if 'date' in df.columns:
        dates = df['date'].astype(str).tolist()
    elif '日期' in df.columns:
        dates = df['日期'].astype(str).tolist()
    else:
        dates = [f"Step-{i}" for i in range(len(df))]

    # 3. 动态添加技术指标（含可选多时间帧）
    preprocessor = DataPreprocessor()
    df = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)
    if use_multi_timeframe:
        df = compute_multi_timeframe_features(df, use_multi_timeframe=True)

    # 4. 删除NaN行（warmup期）
    initial_rows = len(df)
    # 记录dropna前的索引，用于同步dates
    df_with_nan = df.copy()
    df = df.dropna()
    dropped_rows = initial_rows - len(df)

    # 使用 df 保留的索引来同步 dates（而非简单切片）
    # 这样可以正确处理中间或末尾存在NaN的情况
    if dropped_rows > 0:
        kept_indices = df.index.tolist()
        dates = [dates[i] for i in kept_indices if i < len(dates)]

    df = df.reset_index(drop=True)

    # 5. 根据dataset类型切分
    if dataset == "train":
        split_idx = int(len(df) * train_ratio)
        df = df.iloc[:split_idx].reset_index(drop=True)
        dates = dates[:split_idx]
    elif dataset == "test":
        split_idx = int(len(df) * train_ratio)
        df = df.iloc[split_idx:].reset_index(drop=True)
        dates = dates[split_idx:]
    # raw: 使用全量数据，不切分

    # 6. 删除非数值列
    for col in NON_NUMERIC_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 7. 按feature_names对齐列顺序（如果指定）
    if feature_names:
        available_cols = [c for c in feature_names if c in df.columns]
        missing_cols = [c for c in feature_names if c not in df.columns]
        if missing_cols:
            print(f"[load_stock_data] Warning: Missing columns: {missing_cols}")
        df = df[available_cols]

    if return_dates:
        return df, dates, dropped_rows
    return df, dropped_rows


def prepare_data_for_prediction(
    df: pd.DataFrame,
    feature_names: List[str] = None,
    add_indicators: bool = True,
    use_multi_timeframe: bool = False
) -> Tuple[pd.DataFrame, int]:
    """
    为预测/回测准备数据。

    此函数处理从AKShare获取的原始数据，添加技术指标并清理数据，
    使其与训练时使用的数据格式一致。

    注意：此函数适用于预测和回测场景，训练环境有更复杂的逻辑需要单独处理。

    Args:
        df: 原始DataFrame（含OHLCV数据）
        feature_names: 模型期望的特征列名（从checkpoint加载），若提供则按此顺序选择列
        add_indicators: 是否添加技术指标（默认True）

    Returns:
        Tuple[处理后的DataFrame, 因warmup删除的行数]

    Example:
        >>> df = akshare.stock_zh_a_hist(...)
        >>> processed_df, dropped = prepare_data_for_prediction(df, feature_names)
        >>> state = processed_df.iloc[-seq_length:].values
    """
    result_df = repair_market_data_quality(df)

    # 添加技术指标
    if add_indicators:
        preprocessor = DataPreprocessor()
        result_df = preprocessor.add_technical_indicators(result_df, TRAINING_INDICATORS)
        if use_multi_timeframe:
            result_df = compute_multi_timeframe_features(result_df, use_multi_timeframe=True)

    # 记录初始行数
    initial_rows = len(result_df)

    # 删除NaN行（技术指标计算的warmup期）
    result_df = result_df.dropna()
    dropped_rows = initial_rows - len(result_df)

    # 如果提供了feature_names，按顺序选择列（确保与模型训练时一致）
    if feature_names:
        available_cols = [c for c in feature_names if c in result_df.columns]
        if len(available_cols) != len(feature_names):
            missing = [c for c in feature_names if c not in result_df.columns]
            print(f"[prepare_data_for_prediction] Warning: Missing columns: {missing}")
        result_df = result_df[available_cols]
    else:
        # 删除非数值列
        for col in NON_NUMERIC_COLUMNS:
            if col in result_df.columns:
                result_df = result_df.drop(columns=[col])

    return result_df.reset_index(drop=True), dropped_rows


class DataPreprocessor:
    """Data preprocessing utilities for stock data."""
    
    def __init__(self, train_ratio: float = 0.8):
        """
        Initialize preprocessor.
        
        Args:
            train_ratio: Ratio of data to use for training (default 0.8)
        """
        self.train_ratio = train_ratio
        self.scalers = {}
    
    def split_train_test(
        self,
        df: pd.DataFrame,
        train_ratio: Optional[float] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and test sets.
        
        Args:
            df: Input DataFrame
            train_ratio: Override default train ratio
            
        Returns:
            Tuple of (train_df, test_df)
        """
        ratio = train_ratio or self.train_ratio
        split_idx = int(len(df) * ratio)
        
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        return train_df, test_df
    
    def save_split_data(
        self,
        source_path: str,
        train_path: str,
        test_path: str,
        code: str
    ) -> bool:
        """
        Load, split, and save train/test datasets.
        
        Args:
            source_path: Path to source data directory
            train_path: Path to save training data
            test_path: Path to save test data
            code: Stock code
            
        Returns:
            True if successful
        """
        source_file = os.path.join(source_path, f"{code}.csv")
        
        if not os.path.exists(source_file):
            print(f"Source file not found: {source_file}")
            return False
        
        df = pd.read_csv(source_file)
        train_df, test_df = self.split_train_test(df)
        
        os.makedirs(train_path, exist_ok=True)
        os.makedirs(test_path, exist_ok=True)
        
        train_df.to_csv(os.path.join(train_path, f"{code}.csv"), index=False)
        test_df.to_csv(os.path.join(test_path, f"{code}.csv"), index=False)
        
        print(f"Split {code}: {len(train_df)} train, {len(test_df)} test samples")
        return True
    
    def normalize_state(
        self,
        state_df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        offset: float = 0.1
    ) -> np.ndarray:
        """
        Normalize state data using MinMaxScaler.
        
        Args:
            state_df: DataFrame containing state data
            columns: Columns to normalize (default: all numeric columns)
            offset: Offset to add after normalization
            
        Returns:
            Normalized numpy array
        """
        df = state_df.copy()
        
        if columns is None:
            # Default columns for stock data (Chinese column names)
            columns = ['成交额', '成交量', '收盘', '开盘', '最高', '最低']
            # Filter to only existing columns
            columns = [c for c in columns if c in df.columns]
        
        if MinMaxScaler is None:
            raise ImportError("scikit-learn not installed. Cannot use normalize_state.")
        
        scaler = MinMaxScaler()
        
        for col in columns:
            if col in df.columns:
                df[[col]] = scaler.fit_transform(df[[col]]) + offset
        
        return df.to_numpy()
    
    def add_technical_indicators(
        self,
        df: pd.DataFrame,
        indicators: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Add technical indicators to the DataFrame.

        Args:
            df: Input DataFrame with OHLCV data
            indicators: List of indicators to add

        Returns:
            DataFrame with added indicators
        """
        df = df.copy()
        close_col = 'close' if 'close' in df.columns else '收盘'
        high_col = 'high' if 'high' in df.columns else '最高'
        low_col = 'low' if 'low' in df.columns else '最低'
        volume_col = 'volume' if 'volume' in df.columns else '成交量'

        if indicators is None:
            # Default indicators for RL trading
            indicators = ['macd', 'boll', 'rsi_30', 'cci_30', 'dx_30', 'close_30_sma', 'close_60_sma']

        # ========== MACD ==========
        # Moving Average Convergence Divergence
        if 'macd' in indicators and close_col in df.columns:
            exp12 = df[close_col].ewm(span=12, adjust=False).mean()
            exp26 = df[close_col].ewm(span=26, adjust=False).mean()
            df['macd'] = exp12 - exp26
            df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
            df['macd_hist'] = df['macd'] - df['macd_signal']  # MACD Histogram

        # ========== Bollinger Bands ==========
        if 'boll' in indicators and close_col in df.columns:
            sma20 = df[close_col].rolling(window=20).mean()
            std20 = df[close_col].rolling(window=20).std()
            df['boll_ub'] = sma20 + (std20 * 2)  # Upper Band
            df['boll_lb'] = sma20 - (std20 * 2)  # Lower Band
            df['boll_mb'] = sma20  # Middle Band (optional)

        # ========== RSI 30-day ==========
        if 'rsi_30' in indicators and close_col in df.columns:
            delta = df[close_col].diff()
            gain = delta.where(delta > 0, 0).rolling(window=30).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=30).mean()
            rs = gain / loss.replace(0, np.nan)
            df['rsi_30'] = 100 - (100 / (1 + rs))
            df['rsi_30'] = df['rsi_30'].fillna(50)  # Neutral value for NaN

        # ========== CCI 30-day (Commodity Channel Index) ==========
        if 'cci_30' in indicators and all(col in df.columns for col in [high_col, low_col, close_col]):
            typical_price = (df[high_col] + df[low_col] + df[close_col]) / 3
            sma_tp = typical_price.rolling(window=30).mean()
            mean_deviation = typical_price.rolling(window=30).apply(
                lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
            )
            df['cci_30'] = (typical_price - sma_tp) / (0.015 * mean_deviation)
            df['cci_30'] = df['cci_30'].fillna(0)

        # ========== DX 30-day (Directional Movement Index) ==========
        if 'dx_30' in indicators and all(col in df.columns for col in [high_col, low_col, close_col]):
            # True Range
            high_low = df[high_col] - df[low_col]
            high_close = np.abs(df[high_col] - df[close_col].shift(1))
            low_close = np.abs(df[low_col] - df[close_col].shift(1))
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_30 = tr.rolling(window=30).mean()

            # Directional Movement
            up_move = df[high_col] - df[high_col].shift(1)
            down_move = df[low_col].shift(1) - df[low_col]

            plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
            minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)

            plus_di = 100 * (plus_dm.rolling(window=30).mean() / atr_30)
            minus_di = 100 * (minus_dm.rolling(window=30).mean() / atr_30)

            # DX = |+DI - -DI| / (+DI + -DI) * 100
            dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
            df['dx_30'] = dx.fillna(0)

        # ========== Simple Moving Averages ==========
        if 'close_30_sma' in indicators and close_col in df.columns:
            df['close_30_sma'] = df[close_col].rolling(window=30).mean()

        if 'close_60_sma' in indicators and close_col in df.columns:
            df['close_60_sma'] = df[close_col].rolling(window=60).mean()

        if 'close_120_sma' in indicators and close_col in df.columns:
            df['close_120_sma'] = df[close_col].rolling(window=120).mean()

        # ========== RSI 14-day (most commonly used) ==========
        if 'rsi_14' in indicators and close_col in df.columns:
            delta = df[close_col].diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss.replace(0, np.nan)
            df['rsi_14'] = 100 - (100 / (1 + rs))
            df['rsi_14'] = df['rsi_14'].fillna(50)

        # ========== KDJ Stochastic Indicator ==========
        if 'kdj' in indicators and all(col in df.columns for col in [high_col, low_col, close_col]):
            lowest_low = df[low_col].rolling(window=9).min()
            highest_high = df[high_col].rolling(window=9).max()
            rsv = (df[close_col] - lowest_low) / (highest_high - lowest_low).replace(0, np.nan) * 100
            rsv = rsv.fillna(50)  # Fill NaN RSV with neutral value (50)
            df['kdj_k'] = rsv.ewm(alpha=1/3, adjust=False).mean()
            df['kdj_d'] = df['kdj_k'].ewm(alpha=1/3, adjust=False).mean()
            df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']
            # Clip to valid range [0, 100] to handle any edge cases
            df['kdj_k'] = df['kdj_k'].clip(0, 100)
            df['kdj_d'] = df['kdj_d'].clip(0, 100)
            df['kdj_j'] = df['kdj_j'].clip(0, 100)

        # ========== Williams %R ==========
        if 'wr' in indicators and all(col in df.columns for col in [high_col, low_col]):
            highest_high = df[high_col].rolling(window=14).max()
            lowest_low = df[low_col].rolling(window=14).min()
            wr_values = -100 * (highest_high - df[close_col]) / (highest_high - lowest_low).replace(0, np.nan)
            wr_values = wr_values.fillna(-50)  # Fill NaN with neutral value (-50)
            df['wr'] = wr_values.clip(-100, 0)  # Clip to valid range [-100, 0]

        # ========== ATR (Average True Range) ==========
        if 'atr' in indicators and all(col in df.columns for col in [high_col, low_col, close_col]):
            high_low = df[high_col] - df[low_col]
            high_close = np.abs(df[high_col] - df[close_col].shift(1))
            low_close = np.abs(df[low_col] - df[close_col].shift(1))
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df['atr'] = tr.rolling(window=14).mean()

        # ========== OBV (On Balance Volume) ==========
        if 'obv' in indicators and close_col in df.columns and volume_col in df.columns:
            close_diff = df[close_col].diff()
            obv = np.where(close_diff > 0, df[volume_col],
                           np.where(close_diff < 0, -df[volume_col], 0)).cumsum()
            df['obv'] = obv

        # ========== Legacy indicators (for backward compatibility) ==========

        # Moving Averages (short-term)
        if 'ma5' in indicators and close_col in df.columns:
            df['ma5'] = df[close_col].rolling(window=5).mean()

        if 'ma10' in indicators and close_col in df.columns:
            df['ma10'] = df[close_col].rolling(window=10).mean()

        if 'ma20' in indicators and close_col in df.columns:
            df['ma20'] = df[close_col].rolling(window=20).mean()

        # RSI 14-day (legacy)
        if 'rsi' in indicators and close_col in df.columns:
            delta = df[close_col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))

        # MFI (Money Flow Index) - 14 period
        if 'mfi' in indicators and all(col in df.columns for col in [high_col, low_col, close_col, volume_col]):
            # Typical Price
            typical_price = (df[high_col] + df[low_col] + df[close_col]) / 3
            # Money Flow
            money_flow = typical_price * df[volume_col]
            # Positive/Negative Flow
            tp_diff = typical_price.diff()
            positive_flow = money_flow.where(tp_diff > 0, 0)
            negative_flow = money_flow.where(tp_diff < 0, 0)
            # Rolling sums (14 period)
            positive_mf_sum = positive_flow.rolling(window=14).sum()
            negative_mf_sum = negative_flow.rolling(window=14).sum()
            # Money Flow Ratio and MFI
            money_ratio = positive_mf_sum / negative_mf_sum.replace(0, np.nan)
            df['mfi'] = 100 - (100 / (1 + money_ratio))
            df['mfi'] = df['mfi'].fillna(50)  # Neutral value for NaN

        # Bollinger Bands (legacy name)
        if 'bollinger' in indicators and close_col in df.columns:
            sma = df[close_col].rolling(window=20).mean()
            std = df[close_col].rolling(window=20).std()
            df['bb_upper'] = sma + (std * 2)
            df['bb_lower'] = sma - (std * 2)

        return df
    
    def calculate_future_avg_price(
        self,
        df: pd.DataFrame,
        days: int = 2,
        close_col: str = '收盘'
    ) -> pd.DataFrame:
        """
        Calculate future average price for reward/analysis.
        
        Args:
            df: Input DataFrame
            days: Number of days to look ahead
            close_col: Name of close price column
            
        Returns:
            DataFrame with 'futureAvgPrice' column added
        """
        df = df.copy()
        df['futureAvgPrice'] = df[close_col].shift(-days).rolling(window=days).mean()
        return df


if __name__ == "__main__":
    # Test preprocessor
    preprocessor = DataPreprocessor()
    
    # Create sample data
    dates = pd.date_range('2024-01-01', periods=100)
    sample_df = pd.DataFrame({
        'date': dates,
        '开盘': np.random.randn(100).cumsum() + 100,
        '收盘': np.random.randn(100).cumsum() + 100,
        '最高': np.random.randn(100).cumsum() + 102,
        '最低': np.random.randn(100).cumsum() + 98,
        '成交量': np.random.randint(1000, 10000, 100),
        '成交额': np.random.randint(100000, 1000000, 100)
    })
    
    # Test split
    train, test = preprocessor.split_train_test(sample_df)
    print(f"Train: {len(train)}, Test: {len(test)}")
    
    # Test normalization
    state = sample_df.iloc[:10].drop(columns=['date'])
    normalized = preprocessor.normalize_state(state)
    print(f"Normalized state shape: {normalized.shape}")
    
    # Test technical indicators
    with_indicators = preprocessor.add_technical_indicators(sample_df, ['ma5', 'ma10', 'rsi'])
    print(f"Columns with indicators: {with_indicators.columns.tolist()}")
