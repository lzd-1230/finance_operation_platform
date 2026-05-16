"""数据加载器 - 复用 read_stock_csv 和 DataPreprocessor"""

import os
import sys
from typing import List, Optional, Tuple

import pandas as pd

# 确保可以导入 data_sources 模块
_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from data_sources.preprocessor import read_stock_csv, DataPreprocessor, TRAINING_INDICATORS


class RuleBacktestDataLoader:
    """规则回测专用数据加载器"""

    def __init__(self, stock_data_dir: Optional[str] = None):
        if stock_data_dir is None:
            stock_data_dir = os.path.join(_backend_dir, "database", "stockData")
        self.stock_data_dir = stock_data_dir
        self._preprocessor = DataPreprocessor()

    def load(
        self,
        stock_code: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        加载股票数据并添加技术指标。

        Args:
            stock_code: 股票代码，如 "600019"
            start_date: 开始日期 "YYYY-MM-DD" (可选)
            end_date: 结束日期 "YYYY-MM-DD" (可选)

        Returns:
            含日期列和所有指标的 DataFrame
        """
        csv_path = os.path.join(self.stock_data_dir, f"{stock_code}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到股票数据: {csv_path}")

        df = read_stock_csv(csv_path)

        # 确保有日期列（统一命名为 "日期"）
        if "date" in df.columns and "日期" not in df.columns:
            df = df.rename(columns={"date": "日期"})
        if "日期" in df.columns:
            df["日期"] = pd.to_datetime(df["日期"]).astype(str)
        else:
            df["日期"] = [f"Step-{i}" for i in range(len(df))]

        # 日期过滤
        if start_date:
            df = df[df["日期"] >= start_date].reset_index(drop=True)
        if end_date:
            df = df[df["日期"] <= end_date].reset_index(drop=True)

        if len(df) == 0:
            raise ValueError(f"日期范围内无数据: {start_date} ~ {end_date}")

        # 添加技术指标
        df = self._preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)

        # 删除全 NaN 行（warmup 期）
        df = df.dropna().reset_index(drop=True)

        return df

    def load_signal_window(
        self,
        stock_code: str,
        end_date: Optional[str] = None,
        lookback_rows: int = 260,
    ) -> Tuple[pd.DataFrame, int]:
        """
        加载策略雷达信号扫描所需的轻量K线窗口。

        返回值中的 total_rows 是扫描日前可用历史K线总数，用于“最少历史K线数”
        过滤；df 只保留尾部窗口，用于判断扫描日最新一根K线是否触发模板条件。
        """
        csv_path = os.path.join(self.stock_data_dir, f"{stock_code}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到股票数据: {csv_path}")

        df = read_stock_csv(csv_path)
        if "date" in df.columns and "日期" not in df.columns:
            df = df.rename(columns={"date": "日期"})
        if "日期" in df.columns:
            df["日期"] = pd.to_datetime(df["日期"]).astype(str)
        else:
            df["日期"] = [f"Step-{i}" for i in range(len(df))]

        if end_date:
            df = df[df["日期"] <= end_date].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"日期范围内无数据: ~ {end_date}")

        total_rows = len(df)
        if lookback_rows > 0 and len(df) > lookback_rows:
            df = df.tail(lookback_rows).reset_index(drop=True)
        return df.reset_index(drop=True), total_rows

    def list_available_stocks(self) -> List[str]:
        """列出可用的股票代码"""
        if not os.path.isdir(self.stock_data_dir):
            return []
        stocks = []
        for f in os.listdir(self.stock_data_dir):
            if f.endswith(".csv"):
                stocks.append(f.replace(".csv", ""))
        return sorted(stocks)
