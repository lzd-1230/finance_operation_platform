"""信号生成引擎"""

from typing import Dict, Any, List

import pandas as pd

from .schemas import Signal, SignalRecord
from .strategy_base import PositionState, StrategyContext, RuleStrategy
from .strategy_templates import STRATEGY_TEMPLATES


class SignalEngine:
    """信号生成引擎 - 逐行遍历数据生成交易信号"""

    def generate_all_signals(
        self,
        df: pd.DataFrame,
        stock_code: str,
        strategy: RuleStrategy,
        params: Dict[str, Any] = None,
    ) -> List[SignalRecord]:
        """
        对整个 DataFrame 逐行生成信号。

        Args:
            df: 含技术指标的 DataFrame
            stock_code: 股票代码
            strategy: 策略实例
            params: 策略参数

        Returns:
            信号记录列表
        """
        if params is None:
            params = strategy.get_param_defaults()

        signals: List[SignalRecord] = []
        position = PositionState()
        close_col = "收盘" if "收盘" in df.columns else "close"

        for idx in range(len(df)):
            row = df.iloc[idx]
            history = df.iloc[: idx + 1]

            # 获取日期
            date_val = str(row.get("日期", row.get("date", f"Day-{idx}")))
            price = float(row[close_col])

            ctx = StrategyContext(
                stock_code=stock_code,
                current_index=idx,
                row=row,
                history=history,
                position=position,
                params=params,
            )

            try:
                raw_signal = strategy.generate_signal(ctx)
            except Exception:
                raw_signal = "HOLD"

            signal_enum = Signal(raw_signal) if raw_signal in ("BUY", "SELL", "HOLD") else Signal.HOLD

            # 更新持仓状态以辅助后续判断
            if signal_enum == Signal.BUY and not position.has_stock:
                position.has_stock = True
                position.avg_cost = price
            elif signal_enum == Signal.SELL and position.has_stock:
                position.has_stock = False
                position.avg_cost = 0.0

            reason = ""
            if signal_enum == Signal.BUY:
                reason = f"{strategy.name}: 买入信号 @{price:.2f}"
            elif signal_enum == Signal.SELL:
                reason = f"{strategy.name}: 卖出信号 @{price:.2f}"

            signals.append(
                SignalRecord(
                    date=date_val,
                    signal=signal_enum,
                    price=price,
                    reason=reason,
                )
            )

        return signals
