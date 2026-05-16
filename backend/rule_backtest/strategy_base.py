"""策略基类和上下文定义"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class PositionState:
    """持仓状态"""
    has_stock: bool = False
    shares: int = 0
    avg_cost: float = 0.0
    entry_index: int = -1
    high_since_entry: float = 0.0
    last_exit_index: int = -10**9


@dataclass
class StrategyContext:
    """策略执行上下文"""
    stock_code: str
    current_index: int
    row: pd.Series  # 当前行数据
    history: pd.DataFrame  # 截至当前行的历史数据
    position: PositionState
    params: Dict[str, Any] = field(default_factory=dict)


class RuleStrategy(ABC):
    """规则策略抽象基类"""

    template_id: str = ""
    name: str = ""
    description: str = ""
    param_schema: Dict[str, Any] = {}

    @abstractmethod
    def generate_signal(self, ctx: StrategyContext) -> str:
        """
        根据上下文生成交易信号。

        Args:
            ctx: 策略上下文

        Returns:
            "BUY" / "SELL" / "HOLD"
        """
        ...

    def get_param_defaults(self) -> Dict[str, Any]:
        """获取参数默认值"""
        defaults = {}
        for key, schema in self.param_schema.items():
            if "default" in schema:
                defaults[key] = schema["default"]
        return defaults
