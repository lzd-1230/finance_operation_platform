"""指标计算适配器"""

import math
from typing import List

import numpy as np

from .schemas import BacktestMetrics, EquityPoint, TradeRecord


class MetricsAdapter:
    """回测指标计算"""

    @staticmethod
    def calculate(
        equity_curve: List[EquityPoint],
        trades: List[TradeRecord],
        initial_balance: float,
        trading_days_per_year: int = 242,
    ) -> BacktestMetrics:
        """
        计算回测指标。

        Args:
            equity_curve: 净值曲线
            trades: 交易记录
            initial_balance: 初始资金
            trading_days_per_year: 年交易日数

        Returns:
            BacktestMetrics
        """
        if not equity_curve:
            return BacktestMetrics(
                total_return=0.0,
                annual_return=0.0,
                max_drawdown=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                win_rate=0.0,
                profit_loss_ratio=0.0,
                trade_count=0,
                avg_holding_days=0.0,
                final_value=initial_balance,
                benchmark_return=0.0,
                excess_return=0.0,
            )

        final_value = equity_curve[-1].asset
        total_return = (final_value - initial_balance) / initial_balance * 100.0

        # 年化收益率
        n_days = len(equity_curve)
        if n_days > 1 and final_value > 0:
            annual_return = ((final_value / initial_balance) ** (trading_days_per_year / n_days) - 1) * 100.0
        else:
            annual_return = 0.0

        # 日收益率序列
        assets = np.array([p.asset for p in equity_curve])
        daily_returns = np.diff(assets) / assets[:-1]
        daily_returns = daily_returns[~np.isnan(daily_returns)]

        # 最大回撤
        peak = assets[0]
        max_dd = 0.0
        for a in assets:
            if a > peak:
                peak = a
            dd = (peak - a) / peak * 100.0
            if dd > max_dd:
                max_dd = dd

        # Sharpe ratio (无风险利率简化为 0)
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = np.mean(daily_returns) / np.std(daily_returns) * math.sqrt(trading_days_per_year)
        else:
            sharpe = 0.0

        # Sortino ratio
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 1 and np.std(downside) > 0:
            sortino = np.mean(daily_returns) / np.std(downside) * math.sqrt(trading_days_per_year)
        else:
            sortino = 0.0

        # 交易统计
        closed_trades = [t for t in trades if t.status == "closed"]
        trade_count = len(closed_trades)

        wins = [t for t in closed_trades if (t.pnl or 0) > 0]
        losses = [t for t in closed_trades if (t.pnl or 0) <= 0]
        win_rate = (len(wins) / trade_count * 100.0) if trade_count > 0 else 0.0

        total_profit = sum(t.pnl for t in wins) if wins else 0.0
        total_loss = abs(sum(t.pnl for t in losses)) if losses else 0.0
        profit_loss_ratio = (total_profit / total_loss) if total_loss > 0 else (float("inf") if total_profit > 0 else 0.0)

        avg_holding_days = 0.0
        if closed_trades:
            avg_holding_days = sum(t.holding_days or 0 for t in closed_trades) / len(closed_trades)

        # 基准指标（由编排层填充）
        benchmark_return = 0.0
        if equity_curve[0].benchmark_asset > 0:
            benchmark_final = equity_curve[-1].benchmark_asset
            benchmark_return = (benchmark_final - initial_balance) / initial_balance * 100.0

        excess_return = total_return - benchmark_return

        return BacktestMetrics(
            total_return=round(total_return, 2),
            annual_return=round(annual_return, 2),
            max_drawdown=round(max_dd, 2),
            sharpe_ratio=round(sharpe, 3),
            sortino_ratio=round(sortino, 3),
            win_rate=round(win_rate, 2),
            profit_loss_ratio=round(profit_loss_ratio, 2) if profit_loss_ratio != float("inf") else 999.99,
            trade_count=trade_count,
            avg_holding_days=round(avg_holding_days, 1),
            final_value=round(final_value, 2),
            benchmark_return=round(benchmark_return, 2),
            excess_return=round(excess_return, 2),
        )
