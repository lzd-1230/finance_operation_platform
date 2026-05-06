"""成交模拟引擎 - T+1、手续费、印花税、滑点"""

import math
from typing import List, Tuple

import pandas as pd

from .schemas import ExecutionConfig, TradeRecord, EquityPoint, Signal, SignalRecord


class ExecutionEngine:
    """成交模拟引擎"""

    def __init__(self, config: ExecutionConfig = None, initial_balance: float = 100000.0):
        self.config = config or ExecutionConfig()
        self.initial_balance = initial_balance

    def run(
        self,
        df: pd.DataFrame,
        signals: List[SignalRecord],
    ) -> Tuple[List[TradeRecord], List[EquityPoint]]:
        """
        执行模拟交易。

        Args:
            df: 行情数据 DataFrame
            signals: 信号列表 (与 df 行对齐)

        Returns:
            (交易记录列表, 净值曲线列表)
        """
        cfg = self.config
        balance = self.initial_balance
        shares_held = 0
        avg_cost = 0.0
        trade_id = 0

        trades: List[TradeRecord] = []
        open_trade: TradeRecord = None
        equity_curve: List[EquityPoint] = []

        close_col = "收盘" if "收盘" in df.columns else "close"
        open_col = "开盘" if "开盘" in df.columns else "open"

        for idx in range(len(df)):
            row = df.iloc[idx]
            sig = signals[idx]
            date_val = str(row.get("日期", row.get("date", f"Day-{idx}")))
            close_price = float(row[close_col])

            # 成交价 = T+1 开盘价 或 当日收盘价
            if cfg.price_mode == "next_open" and idx + 1 < len(df):
                next_row = df.iloc[idx + 1]
                exec_price = float(next_row[open_col])
            else:
                exec_price = close_price

            # 执行信号
            if sig.signal == Signal.BUY and shares_held == 0 and open_trade is None:
                # 计算可买股数（全仓模式）
                buy_price = exec_price * (1 + cfg.slippage_rate)  # 滑点加价
                fee = buy_price * cfg.fee_rate  # 佣金
                max_shares = int(balance / (buy_price + fee))
                # 取整到手数
                max_shares = (max_shares // cfg.lot_size) * cfg.lot_size

                if max_shares >= cfg.lot_size:
                    total_cost = max_shares * buy_price + max_shares * buy_price * cfg.fee_rate
                    balance -= total_cost
                    shares_held = max_shares
                    avg_cost = buy_price

                    trade_id += 1
                    open_trade = TradeRecord(
                        trade_id=trade_id,
                        buy_date=date_val,
                        buy_price=round(buy_price, 4),
                        shares=max_shares,
                        status="open",
                    )

            elif sig.signal == Signal.SELL and shares_held > 0 and open_trade is not None:
                sell_price = exec_price * (1 - cfg.slippage_rate)  # 滑点减价
                gross = shares_held * sell_price
                fee = gross * cfg.fee_rate
                stamp_tax = gross * cfg.stamp_tax_rate  # 印花税(仅卖出)
                net_proceeds = gross - fee - stamp_tax

                pnl = net_proceeds - shares_held * avg_cost
                cost_basis = shares_held * avg_cost
                return_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

                # 持仓天数
                try:
                    buy_dt = pd.Timestamp(open_trade.buy_date)
                    sell_dt = pd.Timestamp(date_val)
                    holding_days = max((sell_dt - buy_dt).days, 0)
                except Exception:
                    holding_days = 0

                open_trade.sell_date = date_val
                open_trade.sell_price = round(sell_price, 4)
                open_trade.pnl = round(pnl, 2)
                open_trade.return_pct = round(return_pct, 2)
                open_trade.holding_days = holding_days
                open_trade.status = "closed"

                trades.append(open_trade)
                balance += net_proceeds
                shares_held = 0
                avg_cost = 0.0
                open_trade = None

            # 计算当日净值
            asset_value = balance + shares_held * close_price
            equity_curve.append(
                EquityPoint(
                    date=date_val,
                    asset=round(asset_value, 2),
                    benchmark_asset=0.0,  # 由编排层填充
                )
            )

        # 末尾强制平仓
        if shares_held > 0 and open_trade is not None:
            last_row = df.iloc[-1]
            last_date = str(last_row.get("日期", last_row.get("date", "last")))
            last_close = float(last_row[close_col])

            sell_price = last_close * (1 - cfg.slippage_rate)
            gross = shares_held * sell_price
            fee = gross * cfg.fee_rate
            stamp_tax = gross * cfg.stamp_tax_rate
            net_proceeds = gross - fee - stamp_tax
            pnl = net_proceeds - shares_held * avg_cost
            cost_basis = shares_held * avg_cost
            return_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

            try:
                buy_dt = pd.Timestamp(open_trade.buy_date)
                sell_dt = pd.Timestamp(last_date)
                holding_days = max((sell_dt - buy_dt).days, 0)
            except Exception:
                holding_days = 0

            open_trade.sell_date = last_date
            open_trade.sell_price = round(sell_price, 4)
            open_trade.pnl = round(pnl, 2)
            open_trade.return_pct = round(return_pct, 2)
            open_trade.holding_days = holding_days
            open_trade.status = "closed"

            trades.append(open_trade)
            balance += net_proceeds
            shares_held = 0

            # 更新最后一天净值
            asset_value = balance
            if equity_curve:
                equity_curve[-1] = EquityPoint(
                    date=last_date,
                    asset=round(asset_value, 2),
                    benchmark_asset=0.0,
                )

        return trades, equity_curve
