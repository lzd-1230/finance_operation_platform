"""
交易日日历工具类
从 CSV 文件加载交易日数据，提供日期查询功能
"""
import pandas as pd
from typing import List
from datetime import datetime


class TradingDayCalendar:
    """交易日日历类，用于根据偏移量计算交易日日期"""

    def __init__(self, csv_path: str, date_column: str = '日期'):
        """
        初始化交易日日历

        Args:
            csv_path: CSV 文件路径（包含交易日数据）
            date_column: 日期列名
        """
        print(f"[INFO] 加载交易日日历: {csv_path}")

        # 读取 CSV 文件
        df = pd.read_csv(csv_path, encoding='utf-8')

        # 检查日期列是否存在
        if date_column not in df.columns:
            raise ValueError(f"CSV 文件中未找到日期列: {date_column}")

        # 提取并排序交易日列表
        self.trading_days = sorted(df[date_column].unique())

        # 验证日期格式（应为 YYYY-MM-DD）
        self._validate_date_format()

        print(f"[INFO] 找到 {len(self.trading_days)} 个交易日 ({self.trading_days[0]} 至 {self.trading_days[-1]})")

    def _validate_date_format(self):
        """验证日期格式是否为 YYYY-MM-DD"""
        if not self.trading_days:
            raise ValueError("交易日列表为空")

        # 检查第一个日期格式
        try:
            datetime.strptime(self.trading_days[0], '%Y-%m-%d')
        except ValueError:
            raise ValueError(f"日期格式错误，应为 YYYY-MM-DD，实际为: {self.trading_days[0]}")

    def validate_start_date(self, start_date: str) -> bool:
        """
        验证起始日期是否在交易日列表中

        Args:
            start_date: 起始日期（YYYY-MM-DD）

        Returns:
            是否为有效交易日
        """
        return start_date in self.trading_days

    def find_nearest_trading_day(self, date: str) -> str:
        """
        查找最近的交易日（用于起始日期不是交易日的情况）

        Args:
            date: 目标日期（YYYY-MM-DD）

        Returns:
            最近的交易日
        """
        # 找到第一个大于等于目标日期的交易日
        for trading_day in self.trading_days:
            if trading_day >= date:
                return trading_day

        # 如果没找到，返回最后一个交易日
        return self.trading_days[-1]

    def get_date_by_offset(self, start_date: str, offset: int) -> str:
        """
        根据起始日期和偏移量计算目标日期

        Args:
            start_date: 起始日期（YYYY-MM-DD）
            offset: 交易日偏移量（0 表示起始日期本身）

        Returns:
            计算后的日期（YYYY-MM-DD）

        Raises:
            ValueError: 起始日期不在交易日列表中
            IndexError: 偏移量超出范围
        """
        # 检查起始日期是否有效
        if start_date not in self.trading_days:
            nearest = self.find_nearest_trading_day(start_date)
            raise ValueError(
                f"起始日期 {start_date} 不是交易日，最近的交易日为: {nearest}"
            )

        # 获取起始日期索引
        start_idx = self.trading_days.index(start_date)

        # 计算目标索引
        target_idx = start_idx + offset

        # 检查索引是否越界
        if target_idx < 0:
            raise IndexError(
                f"偏移量 {offset} 导致日期早于第一个交易日 ({self.trading_days[0]})"
            )

        if target_idx >= len(self.trading_days):
            raise IndexError(
                f"偏移量 {offset} 导致日期晚于最后一个交易日 ({self.trading_days[-1]})"
            )

        return self.trading_days[target_idx]

    def get_date_range(self, start_date: str, end_offset: int) -> List[str]:
        """
        获取从起始日期到指定偏移量的所有交易日

        Args:
            start_date: 起始日期（YYYY-MM-DD）
            end_offset: 结束偏移量

        Returns:
            交易日列表
        """
        start_idx = self.trading_days.index(start_date)
        end_idx = start_idx + end_offset + 1

        return self.trading_days[start_idx:end_idx]

    def get_max_offset(self, start_date: str) -> int:
        """
        获取从起始日期开始的最大可用偏移量

        Args:
            start_date: 起始日期（YYYY-MM-DD）

        Returns:
            最大偏移量
        """
        if start_date not in self.trading_days:
            return 0

        start_idx = self.trading_days.index(start_date)
        return len(self.trading_days) - start_idx - 1
