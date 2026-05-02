"""
Validation API 辅助函数

提供股票代码验证、可用数据列表等辅助功能。
"""
import os
from typing import List, Tuple, Optional
from difflib import get_close_matches

from core.config import SystemConfig


def list_available_stocks(stock_data_path: str = None) -> List[str]:
    """
    列出所有可用的股票代码

    Args:
        stock_data_path: 股票数据路径，默认使用配置文件中的路径

    Returns:
        排序后的股票代码列表
    """
    if stock_data_path is None:
        config = SystemConfig()
        stock_data_path = config.paths.stock_data_path

    if not os.path.exists(stock_data_path):
        return []

    available = []
    for filename in os.listdir(stock_data_path):
        if filename.endswith('.csv'):
            available.append(filename[:-4])  # 移除 .csv 后缀

    return sorted(available)


def find_similar_codes(requested_code: str, available_codes: List[str], n: int = 3) -> List[str]:
    """
    查找相似的股票代码（用于错误提示）

    Args:
        requested_code: 用户请求的代码
        available_codes: 可用的代码列表
        n: 返回的最大相似数量

    Returns:
        相似代码列表（最多n个）
    """
    return get_close_matches(requested_code, available_codes, n=n, cutoff=0.6)


def validate_stock_code(stock_code: str) -> Tuple[bool, Optional[str], List[str]]:
    """
    验证股票代码是否存在

    Args:
        stock_code: 股票代码

    Returns:
        (is_valid, error_message, available_codes)
        - is_valid: True if code exists
        - error_message: 错误信息（如果无效）
        - available_codes: 所有可用代码列表
    """
    config = SystemConfig()
    stock_path = os.path.join(config.paths.stock_data_path, f"{stock_code}.csv")

    if os.path.exists(stock_path):
        return True, None, []

    # 代码不存在，收集信息
    available = list_available_stocks(config.paths.stock_data_path)
    similar = find_similar_codes(stock_code, available)

    # 构建友好错误消息
    error_msg = f"股票代码 '{stock_code}' 的数据不存在"
    if similar:
        error_msg += f"，您是否要找：{', '.join(similar)}？"

    return False, error_msg, available
