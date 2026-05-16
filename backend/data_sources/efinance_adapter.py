"""
efinance适配器 - 在efinance失败时自动fallback到新浪财经

efinance底层使用push2his.eastmoney.com，在WSL2环境下可能不可用。
此适配器在efinance失败时自动切换到新浪财经数据源。
"""

import json
import logging
from typing import Optional

import pandas as pd
import efinance as ef

from data_sources.sina_source import SinaDataSource

logger = logging.getLogger(__name__)


class EfinanceAdapter:
    """efinance适配器，失败时fallback到新浪财经"""

    def __init__(self):
        self.is_active = True
        self.is_available = True
        self.name = "efinance (with Sina fallback)"
        self.id = "efinance_adapter"

    def fetch_stock_data(
        self,
        symbol: str,
        start_date: str = "",
        end_date: str = "",
        adjust: str = "",
    ) -> Optional[pd.DataFrame]:
        """
        获取股票数据，efinance失败时自动fallback到新浪财经

        Args:
            symbol: 股票代码
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期 YYYY-MM-DD
            adjust: 复权类型

        Returns:
            DataFrame，列名与efinance兼容
        """
        try:
            # 尝试efinance
            logger.info(f"[efinance] 尝试获取 {symbol} 数据")
            df = ef.stock.get_quote_history(symbol, beg=start_date, end=end_date)
            
            if df is not None and not df.empty:
                logger.info(f"[efinance] 成功获取 {symbol} 数据：{len(df)} 条")
                return df
            else:
                logger.warning(f"[efinance] {symbol} 返回空数据，尝试新浪财经")

        except Exception as e:
            logger.warning(f"[efinance] {symbol} 失败: {e}，尝试新浪财经")

        # efinance失败，fallback到新浪财经
        try:
            logger.info(f"[Sina] 尝试获取 {symbol} 数据")
            sina = SinaDataSource()
            df = sina.fetch_stock_data(symbol, start_date, end_date, adjust)
            
            if df is not None and not df.empty:
                logger.info(f"[Sina] 成功获取 {symbol} 数据：{len(df)} 条")
                return df
            else:
                logger.warning(f"[Sina] {symbol} 也返回空数据")
                
        except Exception as sina_e:
            logger.error(f"[Sina] {symbol} 也失败: {sina_e}")

        return None


# 全局单例
_efinance_adapter: Optional[EfinanceAdapter] = None


def get_efinance_adapter() -> EfinanceAdapter:
    global _efinance_adapter
    if _efinance_adapter is None:
        _efinance_adapter = EfinanceAdapter()
    return _efinance_adapter