"""回测编排引擎 - 串联数据加载、信号生成、成交模拟、指标计算"""

from typing import List

import pandas as pd

from .schemas import (
    BacktestRequest,
    BacktestResult,
    BacktestMetrics,
    EquityPoint,
    KlinePoint,
    SignalRecord,
    Signal,
)
from .data_loader import RuleBacktestDataLoader
from .signal_engine import SignalEngine
from .execution_engine import ExecutionEngine
from .metrics_adapter import MetricsAdapter
from .strategy_templates import STRATEGY_TEMPLATES


class BacktestOrchestrator:
    """回测编排器"""

    def __init__(self):
        self.data_loader = RuleBacktestDataLoader()
        self.signal_engine = SignalEngine()
        self.metrics_adapter = MetricsAdapter()

    def run(self, request: BacktestRequest) -> BacktestResult:
        """
        执行完整回测流程。

        流程: 解析策略 → 加载数据 → 生成信号 → 执行成交 → 添加基准 → 计算指标
        """
        warnings: List[str] = []

        # ── 1. 解析策略 ──
        strategy_source = request.strategy

        if strategy_source.source_type == "template":
            template_id = strategy_source.template_id
            if template_id not in STRATEGY_TEMPLATES:
                return BacktestResult(
                    status="error",
                    stock_code=request.stock_code,
                    warnings=[f"未知模板: {template_id}"],
                )
            strategy = STRATEGY_TEMPLATES[template_id]
            params = strategy_source.params or strategy.get_param_defaults()
            strategy_name = strategy.name
        else:
            return BacktestResult(
                status="error",
                stock_code=request.stock_code,
                warnings=[f"暂不支持的策略来源类型: {strategy_source.source_type}"],
            )

        # ── 2. 加载数据 ──
        try:
            # Load pre-start history as warmup so technical indicators and
            # strategy rolling windows can use information available before
            # the requested backtest period. Trading and reporting still start
            # at request.start_date below.
            df_full = self.data_loader.load(
                stock_code=request.stock_code,
                start_date=None,
                end_date=request.end_date,
            )
        except FileNotFoundError as e:
            return BacktestResult(
                status="error",
                stock_code=request.stock_code,
                strategy_name=strategy_name,
                warnings=[str(e)],
            )
        except ValueError as e:
            return BacktestResult(
                status="error",
                stock_code=request.stock_code,
                strategy_name=strategy_name,
                warnings=[str(e)],
            )

        start_index = 0
        if request.start_date:
            date_series = pd.to_datetime(df_full["日期"], errors="coerce")
            start_ts = pd.Timestamp(request.start_date)
            matched = date_series[date_series >= start_ts]
            if matched.empty:
                return BacktestResult(
                    status="error",
                    stock_code=request.stock_code,
                    strategy_name=strategy_name,
                    warnings=[f"日期范围内无数据: {request.start_date} ~ {request.end_date}"],
                )
            start_index = int(matched.index[0])

        df = df_full.iloc[start_index:].reset_index(drop=True)

        if len(df) < 30:
            warnings.append(f"数据量较少({len(df)}行)，回测结果可能不可靠")

        # ── 3. 生成信号 ──
        all_signals: List[SignalRecord] = self.signal_engine.generate_all_signals(
            df=df_full,
            stock_code=request.stock_code,
            strategy=strategy,
            params=params,
            start_index=start_index,
        )
        signals = all_signals[start_index:]

        buy_count = sum(1 for s in signals if s.signal == Signal.BUY)
        sell_count = sum(1 for s in signals if s.signal == Signal.SELL)
        if buy_count == 0:
            warnings.append("策略未产生任何买入信号")

        # ── 4. 执行成交模拟 ──
        exec_engine = ExecutionEngine(
            config=request.execution,
            initial_balance=request.initial_balance,
        )
        trades, equity_curve = exec_engine.run(df, signals)

        # ── 5. 添加基准 (买入持有) ──
        close_col = "收盘" if "收盘" in df.columns else "close"
        first_close = float(df.iloc[0][close_col])
        benchmark_shares = int(request.initial_balance / first_close)
        # 简化基准：不扣费用
        if benchmark_shares > 0:
            for i, ep in enumerate(equity_curve):
                bench_close = float(df.iloc[i][close_col])
                equity_curve[i] = EquityPoint(
                    date=ep.date,
                    asset=ep.asset,
                    benchmark_asset=round(benchmark_shares * bench_close, 2),
                )

        # ── 6. 计算指标 ──
        metrics: BacktestMetrics = self.metrics_adapter.calculate(
            equity_curve=equity_curve,
            trades=trades,
            initial_balance=request.initial_balance,
        )

        # ── 7. 提取 K 线数据 ──
        open_col = "开盘" if "开盘" in df.columns else "open"
        high_col = "最高" if "最高" in df.columns else "high"
        low_col = "最低" if "最低" in df.columns else "low"
        volume_col = "成交量" if "成交量" in df.columns else "volume"

        kline: List[KlinePoint] = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            kline.append(
                KlinePoint(
                    date=str(row.get("日期", row.get("date", f"Day-{idx}"))),
                    open=float(row[open_col]),
                    close=float(row[close_col]),
                    high=float(row[high_col]),
                    low=float(row[low_col]),
                    volume=float(row[volume_col]),
                )
            )

        return BacktestResult(
            status="success",
            stock_code=request.stock_code,
            strategy_name=strategy_name,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
            signals=signals,
            kline=kline,
            warnings=warnings,
        )
