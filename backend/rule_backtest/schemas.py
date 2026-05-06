"""规则策略回测 - Pydantic 请求/响应模型"""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Signal(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class ExecutionConfig(BaseModel):
    """成交配置"""
    price_mode: str = Field(default="next_open", description="成交价格模式: next_open / close")
    fee_rate: float = Field(default=0.0003, description="佣金费率 (万分之三)")
    stamp_tax_rate: float = Field(default=0.001, description="印花税率 (卖出千分之一)")
    slippage_rate: float = Field(default=0.001, description="滑点比率")
    position_mode: str = Field(default="full", description="仓位模式: full=全仓")
    lot_size: int = Field(default=100, description="每手股数 (A股100股)")


class StrategySource(BaseModel):
    """策略来源"""
    source_type: str = Field(description="来源类型: template / dsl / strategy_id")
    template_id: Optional[str] = Field(default=None, description="模板ID")
    params: Optional[Dict[str, Any]] = Field(default=None, description="策略参数")
    dsl: Optional[str] = Field(default=None, description="DSL 表达式 (预留)")
    strategy_id: Optional[str] = Field(default=None, description="已保存策略ID (预留)")


class BacktestRequest(BaseModel):
    """回测请求"""
    stock_code: str = Field(description="股票代码，如 600019")
    start_date: Optional[str] = Field(default=None, description="开始日期 YYYY-MM-DD")
    end_date: Optional[str] = Field(default=None, description="结束日期 YYYY-MM-DD")
    dataset: str = Field(default="raw", description="数据集: raw / train / test")
    initial_balance: float = Field(default=100000.0, description="初始资金")
    initial_stock_owned: int = Field(default=0, description="初始持仓股数")
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    strategy: StrategySource


class TradeRecord(BaseModel):
    """交易记录"""
    trade_id: int
    buy_date: str
    buy_price: float
    sell_date: Optional[str] = None
    sell_price: Optional[float] = None
    shares: int
    pnl: Optional[float] = None
    return_pct: Optional[float] = None
    holding_days: Optional[int] = None
    status: str = Field(description="open / closed")


class BacktestMetrics(BaseModel):
    """回测指标"""
    total_return: float = Field(description="总收益率 %")
    annual_return: float = Field(description="年化收益率 %")
    max_drawdown: float = Field(description="最大回撤 %")
    sharpe_ratio: float = Field(description="夏普比率")
    sortino_ratio: float = Field(default=0.0, description="索提诺比率")
    win_rate: float = Field(description="胜率 %")
    profit_loss_ratio: float = Field(description="盈亏比")
    trade_count: int = Field(description="交易次数")
    avg_holding_days: float = Field(default=0.0, description="平均持仓天数")
    final_value: float = Field(description="最终资产总值")
    benchmark_return: float = Field(default=0.0, description="基准收益率 %")
    excess_return: float = Field(default=0.0, description="超额收益 %")


class EquityPoint(BaseModel):
    """净值曲线数据点"""
    date: str
    asset: float
    benchmark_asset: float = 0.0


class SignalRecord(BaseModel):
    """信号记录"""
    date: str
    signal: Signal
    price: float
    reason: str = ""


class KlinePoint(BaseModel):
    """K线数据点"""
    date: str
    open: float
    close: float
    high: float
    low: float
    volume: float


class BacktestResult(BaseModel):
    """回测结果"""
    status: str = Field(description="success / error")
    stock_code: str
    strategy_name: str = ""
    metrics: Optional[BacktestMetrics] = None
    trades: List[TradeRecord] = Field(default_factory=list)
    equity_curve: List[EquityPoint] = Field(default_factory=list)
    signals: List[SignalRecord] = Field(default_factory=list)
    kline: List[KlinePoint] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
