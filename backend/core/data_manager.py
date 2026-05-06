"""
DataManager - 股票数据加载与管理（共享层）

从 stock_day_env.py 提取的数据管理功能，供 SingleStockEnv 和 PortfolioEnv 共用。
"""

import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd

from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS, NON_NUMERIC_COLUMNS, read_stock_csv
from core.price_offset_cache import get_price_offset_cache


@dataclass
class StockDataCache:
    """单只股票的缓存数据"""
    df: pd.DataFrame              # 主数据
    dates: np.ndarray             # 日期数组
    history_df: Optional[pd.DataFrame] = None  # 历史缓冲区（test 数据集用）
    history_dates: Optional[List[str]] = None
    price_offset: float = 0.0     # 价格偏移量
    stock_code: str = ""
    dataset_type: str = "raw"     # "raw" / "train" / "test"
    columns: Optional[List[str]] = None


class DataManager:
    """
    股票数据加载与管理（共享层）

    两个 Env 都通过此类获取数据，但各自独立管理交易状态。
    """

    def __init__(self, stock_data_path: str, train_ratio: float = 0.7):
        """
        初始化 DataManager

        Args:
            stock_data_path: 股票数据目录路径
            train_ratio: 训练集比例（默认 0.7）
        """
        self.stock_data_path = stock_data_path
        self.train_ratio = train_ratio
        self._cache: Dict[str, StockDataCache] = {}
        self._preprocessor = DataPreprocessor()

    def preload(self, stock_list: List[Tuple[str, str]],
                seq_length: int, indicators: Optional[List[str]] = None) -> None:
        """
        预加载多只股票数据

        Args:
            stock_list: [(stock_code, dataset_type), ...]
                       dataset_type: "raw", "train", "test"
            seq_length: 序列长度（用于 test 数据集的历史缓冲区）
            indicators: 技术指标列表（默认使用 TRAINING_INDICATORS）
        """
        if indicators is None:
            indicators = TRAINING_INDICATORS

        feature_counts = {}  # Track feature count for each stock

        for code, dataset in stock_list:
            # 始终使用 "raw" 作为缓存键（与单股票训练流程一致）
            cache_key = f"{code}_raw"

            # Always load from raw data path for consistent feature engineering
            raw_path = os.path.join(self.stock_data_path, f"{code}.csv")

            if not os.path.exists(raw_path):
                print(f"[DataManager] WARNING: Raw stock data not found: {raw_path}")
                continue

            try:
                df = read_stock_csv(raw_path)
                print(f"[DataManager] Loading {code} from raw data ({len(df)} rows)...")

                # Store dates before any processing
                dates = []
                if 'date' in df.columns:
                    dates = df['date'].astype(str).tolist()
                elif '日期' in df.columns:
                    dates = df['日期'].astype(str).tolist()
                else:
                    dates = [f"Step-{i}" for i in range(len(df))]

                # Always add technical indicators dynamically
                print(f"[DataManager] Adding technical indicators to {code}...")
                df = self._preprocessor.add_technical_indicators(df, indicators)

                # Drop rows with NaN (warmup period for indicators)
                initial_rows = len(df)
                df = df.dropna()
                dropped_rows = initial_rows - len(df)
                if dropped_rows > 0:
                    dates = dates[dropped_rows:]
                print(f"[DataManager] Dropped {dropped_rows} warmup rows, {len(df)} rows remaining")

                # Calculate price offset for stocks with negative prices
                price_offset = self._get_or_calculate_price_offset(code, df)

                # Handle different dataset types
                # 注意：dataset 参数可能不是 "raw"（可能是 API 层传入的任意值）
                # 但我们始终使用原始数据，然后根据 dataset 参数决定如何分割
                if dataset == "train":
                    df, dates = self._split_train_data(df, dates)
                elif dataset == "test":
                    result = self._split_test_data(df, dates, seq_length)
                    self._cache[cache_key] = StockDataCache(
                        df=result['df'],
                        dates=np.array(result['dates']),
                        history_df=result['history_df'],
                        history_dates=result['history_dates'],
                        price_offset=price_offset,
                        stock_code=code,
                        dataset_type=dataset,
                        columns=result['columns']
                    )
                    feature_counts[code] = result['df'].shape[1]
                    print(f"[DataManager] Loaded stock {code} ({dataset}): {len(result['df'])} rows (test), {len(result['history_df'])} rows (history buffer)")
                    continue

                # Drop non-numeric columns for raw/train datasets
                for col in NON_NUMERIC_COLUMNS:
                    if col in df.columns:
                        df = df.drop(columns=[col])

                self._cache[cache_key] = StockDataCache(
                    df=df,
                    dates=np.array(dates),
                    price_offset=price_offset,
                    stock_code=code,
                    dataset_type=dataset,
                    columns=list(df.columns)
                )
                feature_counts[code] = df.shape[1]
                print(f"[DataManager] Loaded stock {code} ({dataset}): {len(df)} rows, {df.shape[1]} features")

            except Exception as e:
                print(f"[DataManager] WARNING: Failed to load stock {code}: {e}")
                import traceback
                traceback.print_exc()

        if not self._cache:
            # 增强错误日志: 诊断数据加载失败原因
            error_msg = "No stock data could be loaded!\n\n"
            error_msg += f"=== Diagnostics ===\n"
            error_msg += f"Stock list requested ({len(stock_list)} stocks):\n"
            for code, dataset in stock_list:
                raw_path = os.path.join(self.stock_data_path, f"{code}.csv")
                exists = os.path.exists(raw_path)
                error_msg += f"  - {code} ({dataset}): {'✓ Found' if exists else '✗ Not found'}\n"
                if exists:
                    size = os.path.getsize(raw_path) if os.path.isfile(raw_path) else 0
                    error_msg += f"    Path: {raw_path} ({size} bytes)\n"
                else:
                    error_msg += f"    Path: {raw_path}\n"
            
            error_msg += f"\nStock data path: {self.stock_data_path}\n"
            error_msg += f"Path exists: {os.path.exists(self.stock_data_path)}\n"
            
            if os.path.exists(self.stock_data_path):
                import glob
                csv_files = glob.glob(os.path.join(self.stock_data_path, "*.csv"))
                error_msg += f"Available CSV files in directory: {len(csv_files)}\n"
                if csv_files:
                    error_msg += f"Examples: {', '.join([os.path.basename(f) for f in csv_files[:5]])}\n"
            
            raise ValueError(error_msg)

        # Validate that all stocks have the same feature count
        if len(set(feature_counts.values())) > 1:
            error_msg = "Feature count mismatch between stocks! All stocks must have the same features.\n"
            error_msg += "Feature counts:\n"
            for code, count in feature_counts.items():
                cols = self._cache[f"{code}_train" if f"{code}_train" in self._cache else f"{code}_test"].columns
                error_msg += f"  - {code}: {count} features ({cols[:5] if cols else 'N/A'}...)\n"
            error_msg += "\nPlease re-process (split) all stocks to ensure they have the same technical indicators."
            raise ValueError(error_msg)

    def _get_or_calculate_price_offset(self, code: str, df: pd.DataFrame) -> float:
        """获取或计算价格偏移量"""
        offset_cache = get_price_offset_cache()
        if offset_cache.has(code):
            price_offset = offset_cache.get(code)
            print(f"[DataManager] Using cached price offset for {code}: {price_offset}")
        else:
            price_offset = self._calculate_price_offset(df)
            offset_cache.set(code, price_offset)
            if price_offset > 0:
                print(f"[DataManager] Calculated and cached price offset for {code}: {price_offset}")
        return price_offset

    def _calculate_price_offset(self, df: pd.DataFrame) -> float:
        """
        计算价格偏移量以处理负价格（前复权导致）

        Args:
            df: DataFrame with stock data

        Returns:
            Offset value (>= 0)
        """
        price_cols = [
            '收盘', '开盘', '最高', '最低',
            'close', 'open', 'high', 'low',
            'boll_ub', 'boll_lb', 'boll_mb',
            'close_30_sma', 'close_60_sma'
        ]

        min_price = float('inf')
        for col in price_cols:
            if col in df.columns:
                col_min = df[col].min()
                if pd.notna(col_min) and col_min < min_price:
                    min_price = col_min

        if min_price < 0:
            return abs(min_price) + 0.01
        return 0.0

    def _split_train_data(self, df: pd.DataFrame, dates: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """分割训练数据"""
        split_idx = int(len(df) * self.train_ratio)
        df = df.iloc[:split_idx].reset_index(drop=True)
        dates = dates[:split_idx]
        print(f"[DataManager] Using train portion: {len(df)} rows (first {int(self.train_ratio*100)}%)")
        return df, dates

    def _split_test_data(self, df: pd.DataFrame, dates: List[str], seq_length: int) -> Dict:
        """分割测试数据，保留历史缓冲区"""
        split_idx = int(len(df) * self.train_ratio)

        # Save seq_length days of history from the end of train portion
        history_start = max(0, split_idx - seq_length)
        history_df = df.iloc[history_start:split_idx].copy()
        history_dates = dates[history_start:split_idx]

        # Test portion: last portion
        test_df = df.iloc[split_idx:].reset_index(drop=True)
        test_dates = dates[split_idx:]

        # Drop non-numeric columns
        for col in NON_NUMERIC_COLUMNS:
            if col in test_df.columns:
                test_df = test_df.drop(columns=[col])
            if col in history_df.columns:
                history_df = history_df.drop(columns=[col])

        print(f"[DataManager]   History buffer: rows {history_start} to {split_idx-1}")

        return {
            'df': test_df,
            'dates': test_dates,
            'history_df': history_df,
            'history_dates': history_dates,
            'columns': list(test_df.columns)
        }

    def get_stock_data(self, stock_code: str, dataset_type: str = "train") -> StockDataCache:
        """
        获取某只股票的缓存数据

        Args:
            stock_code: 股票代码
            dataset_type: 数据集类型 ("raw", "train", "test")

        Returns:
            StockDataCache 对象
        """
        cache_key = f"{stock_code}_{dataset_type}"
        if cache_key not in self._cache:
            raise ValueError(f"Stock {stock_code} ({dataset_type}) not in cache. Call preload() first.")
        return self._cache[cache_key]

    def get_price_offset(self, stock_code: str, dataset_type: str = "train") -> float:
        """获取价格偏移量"""
        cache = self.get_stock_data(stock_code, dataset_type)
        return cache.price_offset

    def get_aligned_dates(self, stock_codes: List[str], dataset_type: str = "train") -> np.ndarray:
        """
        获取多只股票的公共交易日期（PortfolioEnv 用）

        Args:
            stock_codes: 股票代码列表
            dataset_type: 数据集类型

        Returns:
            公共日期数组
        """
        # Handle empty stock codes (for empty position training)
        if not stock_codes:
            # Return dates from first available cached stock, or empty array
            if self._cache:
                first_key = next(iter(self._cache.keys()))
                cache = self._cache[first_key]
                return cache.dates
            return np.array([])

        all_dates = []
        for code in stock_codes:
            cache_key = f"{code}_{dataset_type}"
            if cache_key not in self._cache:
                print(f"[DataManager] Warning: Stock {code} not in cache, skipping...")
                continue
            cache = self.get_stock_data(code, dataset_type)
            all_dates.append(set(cache.dates))

        if not all_dates:
            # No valid stocks loaded
            raise ValueError(f"No valid stock data found for: {stock_codes}")

        # Find intersection
        common_dates = all_dates[0]
        for dates in all_dates[1:]:
            common_dates = common_dates.intersection(dates)

        return np.array(sorted(list(common_dates)))

    def get_data_window(self, stock_code: str, date_idx: int, seq_length: int,
                        dataset_type: str = "train") -> Tuple[pd.DataFrame, int]:
        """
        获取指定股票在指定日期的历史窗口数据

        Args:
            stock_code: 股票代码
            date_idx: 当前日期索引
            seq_length: 序列长度
            dataset_type: 数据集类型

        Returns:
            Tuple of (DataFrame, effective_start_index)
        """
        cache = self.get_stock_data(stock_code, dataset_type)
        df = cache.df
        history_df = cache.history_df

        start_idx = date_idx - seq_length

        if start_idx >= 0:
            # Normal case: df has enough data
            return df.iloc[start_idx:date_idx].copy(), start_idx

        # Need to supplement from history data
        need_from_history = -start_idx
        history_len = len(history_df) if history_df is not None else 0

        if history_len > 0 and need_from_history <= history_len:
            # Get needed days from the end of history_df
            history_part = history_df.iloc[-need_from_history:].copy()
            # Get remaining days from the start of df
            normal_part = df.iloc[:date_idx].copy()
            # Combine data
            combined_df = pd.concat([history_part, normal_part], ignore_index=True)
            return combined_df, -need_from_history

        # If history data is also insufficient, return available data
        return df.iloc[:date_idx].copy(), start_idx

    def resolve_price_columns(self, columns: List[str]) -> Dict[str, int]:
        """
        解析 OHLC 列索引

        Args:
            columns: 列名列表

        Returns:
            Dict mapping price type to column index
        """
        col_map: Dict[str, int] = {}
        name_candidates = {
            "close": ["收盘", "close"],
            "open": ["开盘", "open"],
            "high": ["最高", "high"],
            "low": ["最低", "low"],
            "volume": ["成交量", "volume", "vol"],
        }

        for key, names in name_candidates.items():
            for name in names:
                if name in columns:
                    col_map[key] = columns.index(name)
                    break

        # Fallback to positional indices if any are missing
        if len(col_map) < 4:
            fallback = {"close": 0, "open": 1, "high": 2, "low": 3}
            for key, idx in fallback.items():
                if key not in col_map and idx < len(columns):
                    col_map[key] = idx
            print(
                f"[DataManager] WARNING: Price column mapping incomplete, fallback to positional indices. "
                f"Resolved={col_map}"
            )

        return col_map

    def get_cache_keys(self) -> List[str]:
        """获取所有缓存键"""
        return list(self._cache.keys())

    def clear_cache(self) -> None:
        """清空缓存"""
        self._cache.clear()
