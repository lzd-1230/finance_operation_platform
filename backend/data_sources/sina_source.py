"""
新浪财经数据源 - 替代东方财富push2his API

适用于WSL2等环境下push2his.eastmoney.com不可用的情况。
"""

import json
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def _code_to_sina_symbol(code: str) -> str:
    """将6位股票代码转换为新浪格式（sh/sz前缀）"""
    code = str(code).strip()
    if code.startswith(("sh", "sz", "SH", "SZ")):
        return code.lower()
    # 6开头=上海，0/3开头=深圳
    if code.startswith("6"):
        return f"sh{code}"
    elif code.startswith(("0", "3")):
        return f"sz{code}"
    else:
        return f"sh{code}"


class SinaDataSource:
    """新浪财经数据源"""

    BASE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

    def __init__(self):
        self.is_active = True
        self.is_available = True
        self.name = "新浪财经"
        self.id = "sina"

    def is_available_check(self) -> bool:
        """检查数据源是否可用"""
        try:
            r = requests.get(
                self.BASE_URL,
                params={"symbol": "sh000001", "scale": "240", "ma": "no", "datalen": "1"},
                timeout=10,
            )
            return r.status_code == 200 and len(r.text) > 10
        except Exception:
            return False

    def fetch_stock_data(
        self,
        symbol: str,
        start_date: str = "",
        end_date: str = "",
        adjust: str = "",
        datalen: int = 1500,
    ) -> Optional[pd.DataFrame]:
        """
        获取股票日K线数据

        Args:
            symbol: 6位股票代码（如 600050）
            start_date: 开始日期 YYYY-MM-DD（可选，用于过滤）
            end_date: 结束日期 YYYY-MM-DD（可选，用于过滤）
            adjust: 复权类型（新浪不直接支持，保留接口兼容）
            datalen: 拉取的K线条数（默认1500条约6年）

        Returns:
            DataFrame，列名与AKShare兼容：日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率
        """
        try:
            sina_symbol = _code_to_sina_symbol(symbol)
            logger.info(f"[Sina] 获取 {sina_symbol} 数据，datalen={datalen}")

            r = requests.get(
                self.BASE_URL,
                params={
                    "symbol": sina_symbol,
                    "scale": "240",  # 日线
                    "ma": "no",
                    "datalen": str(datalen),
                },
                timeout=15,
            )
            r.raise_for_status()

            raw_data = json.loads(r.text)
            if not raw_data:
                logger.warning(f"[Sina] {symbol} 返回空数据")
                return None

            # 转换为DataFrame
            df = pd.DataFrame(raw_data)

            # 重命名列（新浪 -> AKShare兼容格式）
            df = df.rename(columns={
                "day": "日期",
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
                "volume": "成交量",
            })

            # 类型转换
            for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # 计算派生指标（与AKShare兼容）
            if "收盘" in df.columns:
                df["涨跌额"] = df["收盘"].diff()
                df["涨跌幅"] = df["收盘"].pct_change() * 100

            if all(c in df.columns for c in ["最高", "最低", "收盘"]):
                df["振幅"] = (df["最高"] - df["最低"]) / df["收盘"].clip(lower=0.01) * 100

            # 成交额 = 成交量 * 收盘价（近似）
            if "成交量" in df.columns and "收盘" in df.columns:
                df["成交额"] = df["成交量"] * df["收盘"]

            # 换手率（无流通股本数据，设为0占位）
            df["换手率"] = 0.0

            # 日期过滤
            if start_date:
                df = df[df["日期"] >= start_date]
            if end_date:
                df = df[df["日期"] <= end_date]

            df = df.reset_index(drop=True)

            # 统一列顺序
            if '股票代码' not in df.columns:
                df['股票代码'] = symbol
            _std_cols = ['日期', '股票代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']
            _existing = [c for c in _std_cols if c in df.columns]
            _extra = [c for c in df.columns if c not in _std_cols]
            df = df[_existing + _extra]

            logger.info(f"[Sina] 成功获取 {symbol} 数据：{len(df)} 条")
            return df

        except Exception as e:
            logger.error(f"[Sina] 获取 {symbol} 数据失败: {e}")
            return None


# 全局单例
_sina_source: Optional[SinaDataSource] = None


def get_sina_source() -> SinaDataSource:
    global _sina_source
    if _sina_source is None:
        _sina_source = SinaDataSource()
    return _sina_source
