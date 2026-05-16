"""信号生成引擎"""

from typing import Dict, Any, List, Optional

import pandas as pd

from .schemas import Signal, SignalRecord
from .strategy_base import PositionState, StrategyContext, RuleStrategy
from .strategy_templates import STRATEGY_TEMPLATES


class SignalEngine:
    """信号生成引擎 - 逐行遍历数据生成交易信号"""

    def generate_signal_at(
        self,
        df: pd.DataFrame,
        stock_code: str,
        strategy: RuleStrategy,
        params: Dict[str, Any] = None,
        index: Optional[int] = None,
    ) -> SignalRecord:
        """
        只生成指定K线的信号。

        策略雷达用于判断“扫描日是否触发模板条件”，不需要回放完整历史持仓。
        df 仍需包含足够 warmup 行，以便均线/MACD/RSI 等模板计算当前信号。
        """
        if params is None:
            params = strategy.get_param_defaults()
        if len(df) == 0:
            raise ValueError("empty dataframe")

        idx = len(df) - 1 if index is None else index
        if idx < 0 or idx >= len(df):
            raise IndexError(f"signal index out of range: {idx}")

        row = df.iloc[idx]
        history = df.iloc[: idx + 1]
        close_col = "收盘" if "收盘" in df.columns else "close"
        price = float(row[close_col])
        date_val = str(row.get("日期", row.get("date", f"Day-{idx}")))

        ctx = StrategyContext(
            stock_code=stock_code,
            current_index=idx,
            row=row,
            history=history,
            position=PositionState(),
            params=params,
        )

        try:
            raw_signal = strategy.generate_signal(ctx)
        except Exception:
            raw_signal = "HOLD"

        signal_enum = Signal(raw_signal) if raw_signal in ("BUY", "SELL", "HOLD") else Signal.HOLD
        reason = ""
        if signal_enum == Signal.BUY:
            reason = f"{strategy.name}: 扫描日买入条件触发 @{price:.2f}"
        elif signal_enum == Signal.SELL:
            reason = f"{strategy.name}: 扫描日卖出条件触发 @{price:.2f}"

        return SignalRecord(
            date=date_val,
            signal=signal_enum,
            price=price,
            reason=reason,
        )

    def generate_all_signals(
        self,
        df: pd.DataFrame,
        stock_code: str,
        strategy: RuleStrategy,
        params: Dict[str, Any] = None,
        start_index: int = 0,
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
        custom_generator = getattr(strategy, "generate_signals", None)
        if callable(custom_generator):
            try:
                return custom_generator(df=df, stock_code=stock_code, params=params, start_index=start_index)
            except TypeError:
                return custom_generator(df=df, stock_code=stock_code, params=params)

        signals: List[SignalRecord] = []
        position = PositionState()
        close_col = "收盘" if "收盘" in df.columns else "close"

        for idx in range(len(df)):
            row = df.iloc[idx]
            history = df.iloc[: idx + 1]

            # 获取日期
            date_val = str(row.get("日期", row.get("date", f"Day-{idx}")))
            price = float(row[close_col])
            if idx < start_index:
                signals.append(
                    SignalRecord(
                        date=date_val,
                        signal=Signal.HOLD,
                        price=price,
                        reason="",
                    )
                )
                continue
            if position.has_stock:
                position.high_since_entry = max(position.high_since_entry or price, price)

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

            raw_signal_enum = Signal(raw_signal) if raw_signal in ("BUY", "SELL", "HOLD") else Signal.HOLD
            signal_enum = raw_signal_enum
            if raw_signal_enum == Signal.BUY and position.has_stock:
                signal_enum = Signal.HOLD
            elif raw_signal_enum == Signal.SELL and not position.has_stock:
                signal_enum = Signal.HOLD

            # 更新持仓状态以辅助后续判断。回测信号只保留可执行信号，
            # 避免 K 线图把重复买入/空仓卖出误展示为实际交易机会。
            if signal_enum == Signal.BUY and not position.has_stock:
                position.has_stock = True
                position.avg_cost = price
                position.entry_index = idx
                position.high_since_entry = price
            elif signal_enum == Signal.SELL and position.has_stock:
                position.has_stock = False
                position.avg_cost = 0.0
                position.entry_index = -1
                position.high_since_entry = 0.0
                position.last_exit_index = idx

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
