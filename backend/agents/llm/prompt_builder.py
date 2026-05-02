"""
Prompt builder for LLM trading agent.
Constructs structured market data prompts for LLM decision making.
Supports value investing with fundamental data integration.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from agents.llm.candlestick_summary import summarize_candlestick_context


@dataclass
class FundamentalData:
    """Fundamental data for value investing prompts."""
    stock_code: str
    # Static data (quarterly)
    roe: Optional[float] = None
    roe_period: Optional[str] = None
    gross_margin: Optional[float] = None
    net_margin: Optional[float] = None
    revenue_growth: Optional[float] = None
    profit_growth: Optional[float] = None
    debt_ratio: Optional[float] = None
    # Dynamic data (daily)
    pe_ttm: Optional[float] = None
    pe_percentile: Optional[float] = None
    pb: Optional[float] = None
    dividend_yield: Optional[float] = None
    # Data age info
    report_date: Optional[str] = None
    publish_date: Optional[str] = None
    update_time: Optional[str] = None


@dataclass
class AccountState:
    """Account state for prompt building."""
    stock_code: str
    stock_owned: int
    balance: float
    cost_price: float = 0.0
    current_price: float = 0.0
    today_open_price: Optional[float] = None  # T日开盘价（决策参考价）
    yesterday_close_price: Optional[float] = None  # T-1收盘价（用于市场数据显示）
    last_executed_action: Optional[float] = None  # 上次已执行动作（反抖动约束）

    @property
    def position_value(self) -> float:
        return self.stock_owned * self.current_price

    @property
    def total_asset(self) -> float:
        return self.balance + self.position_value

    @property
    def position_ratio(self) -> float:
        if self.total_asset <= 0:
            return 0.0
        return (self.position_value / self.total_asset) * 100

    @property
    def pnl_percent(self) -> float:
        if self.cost_price <= 0 or self.stock_owned <= 0:
            return 0.0
        return ((self.current_price - self.cost_price) / self.cost_price) * 100


@dataclass
class IndexMarketData:
    """Data structure for index market information."""
    code: str  # Index code (e.g., '000001', '399006', '000300')
    name: str  # Index name (e.g., '上证指数', '创业板指', '沪深300')
    df: pd.DataFrame  # OHLCV data with indicators
    current_idx: int  # Current index in the data
    indicators: Optional[Dict[str, np.ndarray]] = None  # Technical indicators

    @property
    def current_price(self) -> float:
        """Get current close price."""
        close_col = self._get_column('close')
        if close_col and self.current_idx < len(self.df):
            return float(self.df.iloc[self.current_idx][close_col])
        return 0.0

    def _get_column(self, col_name: str) -> Optional[str]:
        """Get the actual column name from dataframe."""
        COL_MAPPINGS = {
            '日期': 'date', '开盘': 'open', '收盘': 'close',
            '最高': 'high', '最低': 'low', '成交量': 'volume',
            '成交额': 'amount',
        }
        # Check English name
        if col_name in self.df.columns:
            return col_name
        # Check Chinese name
        for cn, en in COL_MAPPINGS.items():
            if en == col_name and cn in self.df.columns:
                return cn
        # Check capitalized
        if col_name.capitalize() in self.df.columns:
            return col_name.capitalize()
        return None

    def get_change_pct(self, days: int) -> float:
        """Get price change percentage over specified days."""
        # 边界检查：确保索引在有效范围内
        if self.current_idx >= len(self.df):
            return 0.0
        if self.current_idx < days:
            return 0.0
        close_col = self._get_column('close')
        if close_col:
            current = self.df.iloc[self.current_idx][close_col]
            past = self.df.iloc[self.current_idx - days][close_col]
            if past != 0:
                return ((current - past) / past) * 100
        return 0.0


class PromptBuilder:
    """
    Builds structured prompts for LLM trading decisions.

    Creates prompts that include:
    - Account status (holdings, balance, P&L)
    - Market data (OHLCV history)
    - Technical indicators (MACD, RSI, Bollinger Bands)
    - Quantitative metrics (price changes, volume ratios)
    """

    # Column name mappings (Chinese to English)
    COL_MAPPINGS = {
        '日期': 'date',
        '开盘': 'open',
        '收盘': 'close',
        '最高': 'high',
        '最低': 'low',
        '成交量': 'volume',
        '成交额': 'amount',
    }

    def __init__(self, history_days: int = 30):
        """
        Initialize the prompt builder.

        Args:
            history_days: Number of historical days to include
        """
        self.history_days = history_days

    def _get_column(self, df: pd.DataFrame, col_name: str) -> Optional[str]:
        """Get the actual column name from dataframe."""
        # Check English name
        if col_name in df.columns:
            return col_name
        # Check Chinese name
        for cn, en in self.COL_MAPPINGS.items():
            if en == col_name and cn in df.columns:
                return cn
        # Check capitalized
        if col_name.capitalize() in df.columns:
            return col_name.capitalize()
        return None

    def build_prompt(
        self,
        account: AccountState,
        market_data: pd.DataFrame,
        current_idx: int,
        indicators: Optional[Dict[str, np.ndarray]] = None,
        index_market_data_list: Optional[List[IndexMarketData]] = None,
        dates: Optional[List[str]] = None,
        fundamental_data: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Build a complete trading prompt.

        Args:
            account: Current account state
            market_data: DataFrame with OHLCV data
            current_idx: Current row index in market_data
            indicators: Optional dict of indicator arrays (MACD, RSI, etc.)
            index_market_data_list: Optional list of index market data for market overview
            dates: Optional list of date strings
            fundamental_data: Optional dict containing fundamental data (value investing)

        Returns:
            Formatted prompt string
        """
        sections = []

        # 1. Account Status Section
        sections.append(self._build_account_section(account))

        # 2. Market Data Section (表格形式，便于阅读)
        sections.append(self._build_market_section(
            account.stock_code,
            market_data,
            current_idx,
            indicators,
            dates,
            account  # 新增：传递account
        ))

        # 3. Candlestick Summary Section
        sections.append(self._build_candlestick_summary_section(
            market_data,
            current_idx,
            indicators
        ))

        # 4. 【新增】原始市场数据数组（供LLM自主分析）
        sections.append(self._build_raw_market_data_section(
            market_data,
            current_idx,
            dates=dates,
            account=account
        ))

        # 5. 【新增】原始技术指标数组（供LLM自主分析）
        if indicators:
            sections.append(self._build_raw_indicator_section(indicators))

        # 6. Market Overview Section (optional - major indices)
        if index_market_data_list:
            sections.append(self._build_market_overview_section(index_market_data_list))

        # 7. 【新增】大盘原始数据数组（供LLM自主分析）
        if index_market_data_list:
            sections.append(self._build_raw_index_section(index_market_data_list))

        # 8. Relative Strength Section (optional - stock vs indices)
        if index_market_data_list and market_data is not None:
            rs_section = self._build_relative_strength_section(
                market_data, current_idx, index_market_data_list
            )
            if rs_section:
                sections.append(rs_section)

        # 9. Quantitative Metrics Section (简化版，移除信号解读)
        sections.append(self._build_quant_section_simplified(
            market_data,
            current_idx,
            indicators
        ))

        # 10. Value Investing Fundamental Sections (optional - 价值投资基本面)
        if fundamental_data:
            sections.append(self._build_fundamental_quality_section(fundamental_data))
            sections.append(self._build_fundamental_valuation_section(fundamental_data))

        # 11. Decision Request
        sections.append(self._build_decision_request())

        return "\n\n".join(sections)

    def _build_account_section(self, account: AccountState) -> str:
        """Build the account status section."""
        lines = [
            f"=== {account.stock_code} 账户状态 ===",
            "",
            f"当前持仓: {account.stock_owned} 股 | 成本价 {account.cost_price:.4f}"
        ]
        # 优先显示今日开盘价（决策参考价）
        if hasattr(account, 'today_open_price') and account.today_open_price is not None:
            lines.append(f"今日开盘价: {account.today_open_price:.4f}  (决策参考价)")
        else:
            lines.append(f"决策参考价: {account.current_price:.4f}")
        lines.extend([
            f"持仓市值: {account.position_value:.2f} 元 | 浮动盈亏: {account.pnl_percent:+.2f}%",
            f"可用资金: {account.balance:.2f} 元 | 总资产: {account.total_asset:.2f} 元",
            f"仓位比例: {account.position_ratio:.1f}%"
        ])
        if account.last_executed_action is not None:
            lines.append(f"上次已执行动作: {account.last_executed_action:+.3f}")
        return "\n".join(lines)

    def _build_market_section(
        self,
        stock_code: str,
        df: pd.DataFrame,
        current_idx: int,
        indicators: Optional[Dict[str, np.ndarray]] = None,
        dates: Optional[List[str]] = None,
        account: Optional[AccountState] = None  # 新增参数
    ) -> str:
        """Build the market data section with OHLCV history and technical indicators."""
        lines = [f"=== {stock_code} 市场数据 ===", ""]

        # Get column names
        date_col = self._get_column(df, 'date')
        open_col = self._get_column(df, 'open')
        high_col = self._get_column(df, 'high')
        low_col = self._get_column(df, 'low')
        close_col = self._get_column(df, 'close')
        volume_col = self._get_column(df, 'volume')

        # 使用传入的价格（避免current_idx=T-1导致的索引错误）
        today_open_note = "可用于决策"
        if account and hasattr(account, 'today_open_price') and account.today_open_price is not None:
            today_open = account.today_open_price  # ✅ T日开盘价（从info传入）
            yesterday_close = account.yesterday_close_price if hasattr(account, 'yesterday_close_price') and account.yesterday_close_price is not None else today_open
        else:
            # 回退方案：默认current_idx为T-1，优先取T日开盘与T-1日收盘
            open_col = self._get_column(df, 'open')
            if open_col and current_idx + 1 < len(df):
                today_open = df.iloc[current_idx + 1][open_col]
            else:
                today_open = df.iloc[current_idx][open_col] if open_col and current_idx < len(df) else 0.0
                today_open_note = "缺少T日数据，回退为最近开盘价(仅供参考)"

            if close_col and current_idx < len(df):
                yesterday_close = df.iloc[current_idx][close_col]
            else:
                yesterday_close = df.iloc[current_idx - 1][close_col] if close_col and current_idx > 0 else 0.0

        lines.append(f"今日开盘价 = {today_open:.4f}  ({today_open_note})")
        lines.append(f"昨日收盘价 = {yesterday_close:.4f}")
        lines.append("")

        # Historical data table with indicators - 包含到T-1日
        # 注意：current_idx指向T-1日，所以切片需要到current_idx+1才能包含T-1日
        start_idx = max(0, current_idx - self.history_days + 1)
        history_df = df.iloc[start_idx:current_idx + 1]  # ✅ 包含current_idx（T-1日）

        # Determine which indicators to include as columns (only those with history_days data)
        indicator_cols = {}
        if indicators:
            for name, values in indicators.items():
                if len(values) >= self.history_days:
                    indicator_cols[name.lower()] = values[-self.history_days:]

        # Build header with indicator columns
        header = "日期           开盘      最高      最低      收盘      成交量"
        indicator_names_cn = {
            'macd': 'MACD', 'macd_signal': 'MACD信号', 'macd_hist': 'MACD柱',
            'boll_upper': 'BOLL_U', 'boll_lower': 'BOLL_L',
            'rsi': 'RSI', 'cci': 'CCI', 'dx': 'DX',
            'close_30_sma': 'SMA30', 'close_60_sma': 'SMA60'
        }
        for ind_name, values in indicator_cols.items():
            col_name = indicator_names_cn.get(ind_name, ind_name.upper())
            header += f" {col_name:>8}"
        lines.append(header)
        lines.append("")

        # Build data rows
        num_rows = len(history_df)
        for i, (idx, row) in enumerate(history_df.iterrows()):
            # 优先使用传入的dates列表，否则使用date列，最后回退到索引
            if dates and start_idx + i < len(dates):
                date_str = str(dates[start_idx + i])[:10]  # 只取日期部分
            elif date_col:
                date_str = str(row[date_col])[:10]
            else:
                date_str = str(idx)
            open_val = row[open_col] if open_col else 0.0
            high_val = row[high_col] if high_col else 0.0
            low_val = row[low_col] if low_col else 0.0
            close_val = row[close_col] if close_col else 0.0
            volume_val = int(row[volume_col]) if volume_col else 0

            marker = " <- 昨日" if i == num_rows - 1 else ""  # ✅ 明确标注是昨日数据
            row_str = f"{date_str}    {open_val:8.4f}  {high_val:8.4f}  {low_val:8.4f}  {close_val:8.4f}  {volume_val:10d}{marker}"

            # Add indicator values for this row
            for ind_name, values in indicator_cols.items():
                if i < len(values):
                    row_str += f" {values[i]:8.4f}"
                else:
                    row_str += "      N/A"

            lines.append(row_str)

        # Add indicator summary if available (latest values with signals)
        if indicators:
            lines.append("")
            lines.append("=== 技术指标 (最新值) ===")
            lines.append("")

            # MACD summary
            if 'macd' in indicators and 'macd_signal' in indicators:
                macd = indicators['macd'][-1]
                signal = indicators['macd_signal'][-1]
                hist = indicators.get('macd_hist', [0])[-1]
                trend = "↑" if macd > signal else "↓"
                lines.append(f"MACD: {macd:.4f}, 信号线: {signal:.4f}, 柱: {hist:+.4f} ({trend})")

            # RSI with signal
            if 'rsi' in indicators:
                rsi = indicators['rsi'][-1]
                if rsi > 70:
                    signal_text = "超买"
                elif rsi < 30:
                    signal_text = "超卖"
                elif rsi > 50:
                    signal_text = "偏多"
                else:
                    signal_text = "偏空"
                lines.append(f"RSI(30): {rsi:.1f} ({signal_text})")

            # CCI with signal
            if 'cci' in indicators:
                cci = indicators['cci'][-1]
                if cci > 100:
                    signal_text = "超买"
                elif cci < -100:
                    signal_text = "超卖"
                else:
                    signal_text = "震荡"
                lines.append(f"CCI(30): {cci:.1f} ({signal_text})")

            # SMA comparison - 使用昨日收盘价对比
            if 'close_30_sma' in indicators and close_col:
                sma_30 = indicators['close_30_sma'][-1]
                if account and hasattr(account, 'yesterday_close_price') and account.yesterday_close_price is not None:
                    yesterday_close = account.yesterday_close_price
                else:
                    yesterday_close = df.iloc[current_idx][close_col] if current_idx < len(df) else 0.0
                diff = ((yesterday_close - sma_30) / sma_30) * 100 if sma_30 > 0 else 0.0
                lines.append(f"SMA-30: {sma_30:.4f} (昨日价格{'高' if diff > 0 else '低'}{abs(diff):.2f}%)")

            if 'close_60_sma' in indicators and close_col:
                sma_60 = indicators['close_60_sma'][-1]
                if account and hasattr(account, 'yesterday_close_price') and account.yesterday_close_price is not None:
                    yesterday_close = account.yesterday_close_price
                else:
                    yesterday_close = df.iloc[current_idx][close_col] if current_idx < len(df) else 0.0
                diff = ((yesterday_close - sma_60) / sma_60) * 100 if sma_60 > 0 else 0.0
                lines.append(f"SMA-60: {sma_60:.4f} (昨日价格{'高' if diff > 0 else '低'}{abs(diff):.2f}%)")

        return "\n".join(lines)

    def _build_quant_section(
        self,
        df: pd.DataFrame,
        current_idx: int,
        indicators: Optional[Dict[str, np.ndarray]] = None
    ) -> str:
        """Build the quantitative metrics section."""
        lines = ["=== 量化数据 ===", ""]

        close_col = self._get_column(df, 'close')
        volume_col = self._get_column(df, 'volume')

        if close_col:
            close_prices = df[close_col].values
            current_price = close_prices[current_idx]

            # Price changes
            changes = []
            for days, label in [(5, "5日"), (10, "10日"), (20, "20日")]:
                if current_idx >= days:
                    past_price = close_prices[current_idx - days]
                    pct_change = ((current_price - past_price) / past_price) * 100
                    changes.append(f"{label}: {pct_change:+.2f}%")

            if changes:
                lines.append(f"价格变化: {' | '.join(changes)}")

        # Volume analysis
        if volume_col and current_idx >= 5:
            volumes = df[volume_col].values
            current_vol = volumes[current_idx]
            avg_vol_5d = np.mean(volumes[current_idx-5:current_idx])
            if avg_vol_5d > 0:
                vol_ratio = current_vol / avg_vol_5d
                lines.append(f"成交量变化: 今日/5日均量: {vol_ratio:.2f}x")

        # Bollinger Band position
        if indicators and 'boll_upper' in indicators and 'boll_lower' in indicators:
            upper = indicators['boll_upper'][-1]
            lower = indicators['boll_lower'][-1]
            if close_col and upper > lower:
                current_price = df.iloc[current_idx][close_col]
                bb_position = ((current_price - lower) / (upper - lower)) * 100
                lines.append(f"布林带位置: {bb_position:.1f}% (0=下轨, 100=上轨)")

        # RSI analysis
        if indicators and 'rsi' in indicators:
            rsi = indicators['rsi'][-1]
            if rsi > 70:
                rsi_signal = "超买"
            elif rsi < 30:
                rsi_signal = "超卖"
            elif rsi > 50:
                rsi_signal = "中性偏多"
            else:
                rsi_signal = "中性偏空"
            lines.append(f"RSI(30): {rsi:.1f} ({rsi_signal})")

        # MACD signal
        if indicators and 'macd' in indicators and 'macd_signal' in indicators:
            macd = indicators['macd']
            signal = indicators['macd_signal']
            if len(macd) >= 2 and len(signal) >= 2:
                if macd[-1] > signal[-1] and macd[-2] <= signal[-2]:
                    macd_signal = "金叉向上"
                elif macd[-1] < signal[-1] and macd[-2] >= signal[-2]:
                    macd_signal = "死叉向下"
                elif macd[-1] > signal[-1]:
                    macd_signal = "多头趋势"
                else:
                    macd_signal = "空头趋势"
                lines.append(f"MACD信号: {macd_signal}")

        # CCI analysis
        if indicators and 'cci' in indicators:
            cci = indicators['cci'][-1]
            if cci > 100:
                cci_signal = "超买区域"
            elif cci < -100:
                cci_signal = "超卖区域"
            else:
                cci_signal = "震荡区间"
            lines.append(f"CCI(30): {cci:.1f} ({cci_signal})")

        # DX analysis (Directional Index)
        if indicators and 'dx' in indicators:
            dx = indicators['dx'][-1]
            lines.append(f"DX(30): {dx:.1f} (趋势强度)")

        # SMA analysis
        if indicators and 'close_30_sma' in indicators:
            sma_30 = indicators['close_30_sma'][-1]
            if close_col:
                current_price = df.iloc[current_idx][close_col]
                sma_position = ((current_price - sma_30) / sma_30) * 100
                lines.append(f"SMA-30: {sma_30:.4f} (价格{'高于' if sma_position > 0 else '低于'}均线{abs(sma_position):.2f}%)")

        if indicators and 'close_60_sma' in indicators:
            sma_60 = indicators['close_60_sma'][-1]
            if close_col:
                current_price = df.iloc[current_idx][close_col]
                sma_position = ((current_price - sma_60) / sma_60) * 100
                lines.append(f"SMA-60: {sma_60:.4f} (价格{'高于' if sma_position > 0 else '低于'}均线{abs(sma_position):.2f}%)")

        return "\n".join(lines)

    def _build_candlestick_summary_section(
        self,
        df: pd.DataFrame,
        current_idx: int,
        indicators: Optional[Dict[str, np.ndarray]] = None
    ) -> str:
        """Build a compact candlestick pattern summary section."""
        summary = summarize_candlestick_context(df, current_idx, indicators=indicators)

        dir_map = {
            "bullish": "看涨",
            "bearish": "看跌",
            "neutral": "中性"
        }
        tier_map = {
            "L1": "L1 强信号",
            "L2": "L2 次强信号",
            "L3": "L3 警告信号",
            "L4": "L4 弱信号"
        }

        lines = ["=== 蜡烛图形态摘要 ===", ""]
        lines.append(f"主形态: {summary['primary_pattern']}")
        lines.append(f"形态级别: {tier_map.get(summary['tier'], summary['tier'])}")
        lines.append(f"方向: {dir_map.get(summary['direction'], summary['direction'])}")
        lines.append(f"趋势背景: {summary['trend_context']}")
        lines.append(f"需要确认: {'是' if summary['needs_confirmation'] else '否'}")
        lines.append(f"确认状态: {'已确认' if summary['confirmed'] else '待确认'}")

        if summary['invalidation_rule']:
            lines.append(f"失效条件: {summary['invalidation_rule']}")
        if summary['confluence_signals']:
            lines.append(f"信号汇聚({summary['confluence_count']}): {', '.join(summary['confluence_signals'])}")
        else:
            lines.append("信号汇聚(0): 无明显指标共振")

        secondary = summary.get("secondary_patterns", [])
        if secondary:
            lines.append(f"次级形态: {', '.join(secondary)}")

        lines.append(f"计算窗口终点索引: {summary['data_cutoff_index']} (仅使用历史可见数据)")
        return "\n".join(lines)

    def _build_raw_market_data_section(
        self,
        df: pd.DataFrame,
        current_idx: int,
        history_days: int = 30,
        dates: Optional[List[str]] = None,
        account: Optional[AccountState] = None
    ) -> str:
        """构建原始市场数据部分（数组格式，供LLM自主分析）"""
        lines = ["=== 市场原始数据 (供自主分析) ===", ""]

        # ✅ current_idx在LLM回测中即T-1，原始数组需要包含到current_idx
        end_idx = min(current_idx + 1, len(df))
        start_idx = max(0, end_idx - history_days)
        history_df = df.iloc[start_idx:end_idx]

        # 输出各项数据数组
        for col_en, col_cn in [('open', '开盘价'), ('high', '最高价'),
                                ('low', '最低价'), ('close', '收盘价'),
                                ('volume', '成交量')]:
            col = self._get_column(df, col_en)
            if col:
                values = history_df[col].values
                if col_en == 'volume':
                    formatted = [str(int(v)) for v in values]
                else:
                    formatted = [f"{v:.4f}" for v in values]
                lines.append(f"{col_cn}(历史): [{', '.join(formatted)}]")

        # 单独添加今日开盘价（决策时已知）
        if account and hasattr(account, 'today_open_price') and account.today_open_price is not None:
            lines.append(f"今日开盘价: {account.today_open_price:.4f}")
        else:
            open_col = self._get_column(df, 'open')
            if open_col and current_idx + 1 < len(df):
                today_open = df.iloc[current_idx + 1][open_col]
                lines.append(f"今日开盘价: {today_open:.4f}")
            elif open_col and current_idx < len(df):
                fallback_open = df.iloc[current_idx][open_col]
                lines.append(
                    f"今日开盘价: N/A (缺少T日数据，最近开盘价={fallback_open:.4f}，对应昨日)"
                )

        # 添加日期范围信息（如果有dates列表）
        if dates and start_idx < len(dates):
            start_date = str(dates[start_idx])[:10]
            end_date = str(dates[min(current_idx, len(dates) - 1)])[:10]
            lines.append(f"数据日期范围: {start_date} 至 {end_date}")

        return "\n".join(lines)

    def _build_raw_indicator_section(
        self,
        indicators: Dict[str, np.ndarray],
        history_days: int = 30
    ) -> str:
        """构建原始技术指标数据部分（数组格式，供LLM自主分析）"""
        lines = ["=== 技术指标原始数据 (供自主分析) ===", ""]

        # 完整的指标显示名称映射（与TRAINING_INDICATORS对齐）
        indicator_display_names = {
            # MACD系列
            'macd': 'MACD',
            'macd_signal': 'MACD信号线',
            'macd_hist': 'MACD柱状图',
            # 布林带
            'boll_ub': '布林上轨',
            'boll_lb': '布林下轨',
            'boll_mb': '布林中轨',
            'boll_upper': '布林上轨',
            'boll_lower': '布林下轨',
            'boll_middle': '布林中轨',
            # RSI系列
            'rsi_14': 'RSI(14)',
            'rsi_30': 'RSI(30)',
            'rsi': 'RSI',
            # KDJ系列
            'kdj_k': 'KDJ_K',
            'kdj_d': 'KDJ_D',
            'kdj_j': 'KDJ_J',
            # 其他振荡指标
            'wr': 'Williams%R',
            'cci_30': 'CCI(30)',
            'cci': 'CCI',
            'dx_30': 'DX(30)',
            'dx': 'DX',
            'atr': 'ATR',
            # 均线系列（完整）
            'ma5': 'MA5',
            'ma10': 'MA10',
            'ma20': 'MA20',
            'close_30_sma': 'SMA30',
            'close_60_sma': 'SMA60',
            'close_120_sma': 'SMA120',
            # 成交量指标
            'obv': 'OBV',
        }

        for key, values in indicators.items():
            display_name = indicator_display_names.get(key, key.upper())
            # 取最近 history_days 天的数据
            recent_values = values[-history_days:] if len(values) >= history_days else values
            # 格式化为数组字符串，保留4位小数
            formatted = [f"{v:.4f}" for v in recent_values]
            lines.append(f"{display_name}: [{', '.join(formatted)}]")

        return "\n".join(lines)

    def _build_raw_index_section(
        self,
        index_market_data_list: List[IndexMarketData],
        history_days: int = 30
    ) -> str:
        """构建大盘指数原始数据部分（数组格式，供LLM自主分析）"""
        lines = ["=== 大盘指数原始数据 (供自主分析) ===", ""]

        index_names = {
            '000001': '上证指数',
            '399006': '创业板指',
            '000300': '沪深300'
        }

        for index_data in index_market_data_list:
            name = index_names.get(index_data.code, index_data.code)
            lines.append(f"【{name}】")

            # 获取历史数据
            start_idx = max(0, index_data.current_idx - history_days + 1)
            history_df = index_data.df.iloc[start_idx:index_data.current_idx + 1]

            close_col = index_data._get_column('close')
            if close_col:
                values = history_df[close_col].values
                formatted = [f"{v:.2f}" for v in values]
                lines.append(f"收盘价: [{', '.join(formatted)}]")

            # 添加指标数组
            if index_data.indicators:
                for key, values in index_data.indicators.items():
                    arr = np.asarray(values)
                    if arr.ndim == 0 or arr.size == 0:
                        continue
                    slice_end = min(index_data.current_idx + 1, arr.shape[0])
                    slice_start = max(0, slice_end - history_days)
                    recent = arr[slice_start:slice_end]
                    formatted = [f"{v:.4f}" for v in recent]
                    lines.append(f"{key.upper()}: [{', '.join(formatted)}]")

            lines.append("")

        return "\n".join(lines)

    def _build_quant_section_simplified(
        self,
        df: pd.DataFrame,
        current_idx: int,
        indicators: Optional[Dict[str, np.ndarray]] = None
    ) -> str:
        """构建简化版量化数据部分（只显示数值，不含信号解读）"""
        lines = ["=== 量化数据 ===", ""]

        close_col = self._get_column(df, 'close')
        volume_col = self._get_column(df, 'volume')

        # ✅ 使用昨日收盘价计算价格变化
        if close_col and current_idx >= 0:
            close_prices = df[close_col].values
            yesterday_price = close_prices[current_idx]

            # Price changes
            changes = []
            for days, label in [(5, "5日"), (10, "10日"), (20, "20日")]:
                if current_idx >= days:
                    past_price = close_prices[current_idx - days]
                    pct_change = ((yesterday_price - past_price) / past_price) * 100
                    changes.append(f"{label}: {pct_change:+.2f}%")

            if changes:
                lines.append(f"价格变化(至昨日): {' | '.join(changes)}")

        # Volume analysis - 使用昨日成交量
        if volume_col and current_idx >= 5:
            volumes = df[volume_col].values
            yesterday_vol = volumes[current_idx]
            avg_vol_5d = np.mean(volumes[current_idx-5:current_idx])  # 昨日之前5天
            if avg_vol_5d > 0:
                vol_ratio = yesterday_vol / avg_vol_5d
                lines.append(f"成交量变化: 昨日/5日均量: {vol_ratio:.2f}x")

        # Bollinger Band position (只显示数值) - 使用昨日收盘价
        if indicators and 'boll_upper' in indicators and 'boll_lower' in indicators:
            upper = indicators['boll_upper'][-1]
            lower = indicators['boll_lower'][-1]
            if close_col and upper > lower and current_idx >= 0:
                yesterday_price = df.iloc[current_idx][close_col]
                bb_position = ((yesterday_price - lower) / (upper - lower)) * 100
                lines.append(f"布林带位置: {bb_position:.1f}%")

        # RSI (只显示数值，不含信号解读)
        if indicators and 'rsi' in indicators:
            rsi = indicators['rsi'][-1]
            lines.append(f"RSI: {rsi:.1f}")

        # CCI (只显示数值)
        if indicators and 'cci' in indicators:
            cci = indicators['cci'][-1]
            lines.append(f"CCI: {cci:.1f}")

        # DX (只显示数值)
        if indicators and 'dx' in indicators:
            dx = indicators['dx'][-1]
            lines.append(f"DX: {dx:.1f}")

        # SMA (只显示数值和偏离度) - 使用昨日收盘价
        if indicators and 'close_30_sma' in indicators:
            sma_30 = indicators['close_30_sma'][-1]
            if close_col and current_idx >= 0:
                yesterday_price = df.iloc[current_idx][close_col]
                sma_position = ((yesterday_price - sma_30) / sma_30) * 100
                lines.append(f"SMA-30: {sma_30:.4f} (偏离: {sma_position:+.2f}%)")

        if indicators and 'close_60_sma' in indicators:
            sma_60 = indicators['close_60_sma'][-1]
            if close_col and current_idx >= 0:
                yesterday_price = df.iloc[current_idx][close_col]
                sma_position = ((yesterday_price - sma_60) / sma_60) * 100
                lines.append(f"SMA-60: {sma_60:.4f} (偏离: {sma_position:+.2f}%)")

        return "\n".join(lines)

    def _build_market_overview_section(
        self,
        index_market_data_list: List[IndexMarketData]
    ) -> str:
        """
        Build the market overview section with major index data.

        Args:
            index_market_data_list: List of index market data (Shanghai, ChiNext, CSI 300)

        Returns:
            Formatted market overview section string
        """
        lines = ["=== 大盘指数概览 ===", ""]

        # Index name mapping
        index_names = {
            '000001': '上证指数',
            '399006': '创业板指',
            '000300': '沪深300'
        }

        # Index trend descriptions based on recent performance
        def get_index_trend(index_data: IndexMarketData) -> str:
            """Determine short-term trend based on price movement."""
            change_5d = index_data.get_change_pct(5)
            change_10d = index_data.get_change_pct(10)

            if change_10d > 3:
                return "上升趋势"
            elif change_10d > 1:
                return "温和上涨"
            elif change_10d > -1:
                return "震荡整理"
            elif change_10d > -3:
                return "温和下跌"
            else:
                return "下降趋势"

        for index_data in index_market_data_list:
            code = index_data.code
            name = index_names.get(code, code)
            current_price = index_data.current_price
            change_5d = index_data.get_change_pct(5)
            change_10d = index_data.get_change_pct(10)

            trend = get_index_trend(index_data)

            lines.append(f"【{name}】当前: {current_price:.2f} | 5日: {change_5d:+.2f}% | 10日: {change_10d:+.2f}% | {trend}")

            # Add key indicators if available
            if index_data.indicators:
                ind_lines = []
                if 'rsi' in index_data.indicators:
                    rsi_values = np.asarray(index_data.indicators['rsi'])
                    if rsi_values.ndim > 0 and rsi_values.size > 0:
                        rsi_idx = min(max(0, index_data.current_idx), rsi_values.shape[0] - 1)
                        rsi = float(rsi_values[rsi_idx])
                        if rsi > 70:
                            rsi_status = "超买"
                        elif rsi < 30:
                            rsi_status = "超卖"
                        else:
                            rsi_status = "中性"
                        ind_lines.append(f"RSI: {rsi:.0f}({rsi_status})")

                if 'macd' in index_data.indicators and 'macd_signal' in index_data.indicators:
                    macd_values = np.asarray(index_data.indicators['macd'])
                    signal_values = np.asarray(index_data.indicators['macd_signal'])
                    if (macd_values.ndim > 0 and signal_values.ndim > 0 and
                            macd_values.size > 0 and signal_values.size > 0):
                        macd_idx = min(max(0, index_data.current_idx), macd_values.shape[0] - 1)
                        signal_idx = min(max(0, index_data.current_idx), signal_values.shape[0] - 1)
                        macd = float(macd_values[macd_idx])
                        signal = float(signal_values[signal_idx])
                        if macd > signal:
                            ind_lines.append("MACD: 多头")
                        else:
                            ind_lines.append("MACD: 空头")

                if ind_lines:
                    lines.append(f"    指标: {' | '.join(ind_lines)}")

        lines.append("")
        lines.append("注: 参考大盘走势判断市场整体情绪，优先配合大盘方向操作")

        return "\n".join(lines)

    def _build_relative_strength_section(
        self,
        stock_df: pd.DataFrame,
        current_idx: int,
        index_market_data_list: List[IndexMarketData]
    ) -> Optional[str]:
        """
        Build the relative strength section comparing stock vs major indices.

        Args:
            stock_df: Stock DataFrame
            current_idx: Current index in stock data
            index_market_data_list: List of index market data

        Returns:
            Formatted relative strength section or None if insufficient data
        """
        close_col = self._get_column(stock_df, 'close')
        if not close_col or current_idx < 20:
            return None

        lines = ["=== 个股与大盘对比 ===", ""]

        stock_prices = stock_df[close_col].values
        stock_current = stock_prices[current_idx]

        # Calculate stock returns
        stock_returns = {}
        for days in [5, 10, 20]:
            if current_idx >= days:
                past_price = stock_prices[current_idx - days]
                stock_returns[days] = ((stock_current - past_price) / past_price) * 100

        # Calculate index returns and relative strength
        index_names = {'000001': '上证', '399006': '创业', '000300': '300'}

        rs_results = []

        for index_data in index_market_data_list:
            code = index_data.code
            name = index_names.get(code, code)

            for days, stock_ret in stock_returns.items():
                index_ret = index_data.get_change_pct(days)
                rs = stock_ret - index_ret
                rs_results.append((days, name, stock_ret, index_ret, rs))

        # Build comparison table header
        lines.append("            5日涨幅    10日涨幅    20日涨幅")
        lines.append("-" * 45)

        # Stock row
        stock_5d = stock_returns.get(5, 0)
        stock_10d = stock_returns.get(10, 0)
        stock_20d = stock_returns.get(20, 0)
        lines.append(f"【{close_col.upper() if close_col in ['close', 'CLOSE'] else '个股'}】     {stock_5d:+.2f}%     {stock_10d:+.2f}%     {stock_20d:+.2f}%")

        # Index rows
        for index_data in index_market_data_list:
            code = index_data.code
            name = index_names.get(code, code)

            idx_5d = index_data.get_change_pct(5)
            idx_10d = index_data.get_change_pct(10)
            idx_20d = index_data.get_change_pct(20)

            lines.append(f"【{name}】      {idx_5d:+.2f}%     {idx_10d:+.2f}%     {idx_20d:+.2f}%")

        # Determine relative strength rating
        rs_5d = stock_returns.get(5, 0) - sum(i.get_change_pct(5) for i in index_market_data_list) / len(index_market_data_list)
        rs_10d = stock_returns.get(10, 0) - sum(i.get_change_pct(10) for i in index_market_data_list) / len(index_market_data_list)
        rs_20d = stock_returns.get(20, 0) - sum(i.get_change_pct(20) for i in index_market_data_list) / len(index_market_data_list)

        avg_rs = (rs_5d + rs_10d + rs_20d) / 3

        lines.append("")
        if avg_rs > 2:
            rs_rating = "显著强于大盘"
        elif avg_rs > 0.5:
            rs_rating = "略强于大盘"
        elif avg_rs > -0.5:
            rs_rating = "与大盘同步"
        elif avg_rs > -2:
            rs_rating = "略弱于大盘"
        else:
            rs_rating = "显著弱于大盘"

        lines.append(f"强弱评级: {rs_rating} (相对收益: {avg_rs:+.2f}%)")
        lines.append("")
        lines.append("提示: 强于大盘时可适当加仓，弱于大盘时应谨慎或减仓")

        return "\n".join(lines)

    def _build_fundamental_quality_section(self, fundamental_data: Dict[str, Any]) -> str:
        """
        Build the fundamental quality section (static data - quarterly).

        Based on Duan Yongping's value investing philosophy:
        - ROE > 15% for good companies
        - Gross margin > 40% indicates moat
        - Low debt ratio for financial health
        """
        lines = ["=== 企业质量锚点（季度更新）===", ""]

        # Extract data from dict (handle both dict and object formats)
        static = fundamental_data.get('static', fundamental_data)

        if not static:
            lines.append("基本面数据不可用")
            return "\n".join(lines)

        # ROE
        roe = static.get('roe')
        if roe:
            if isinstance(roe, dict):
                roe_value = roe.get('value', 0) * 100 if roe.get('value') else 0
                roe_period = roe.get('period', '')
            else:
                roe_value = roe * 100
                roe_period = ''

            lines.append("【护城河评估】")

            if roe_value > 20:
                lines.append(f"  ROE > 20%: ✓ ({roe_value:.1f}%) - 优秀资本效率")
            elif roe_value > 15:
                lines.append(f"  ROE: {roe_value:.1f}% - 良好")
            else:
                lines.append(f"  ROE: {roe_value:.1f}% - 一般")

        # Gross Margin
        gross_margin = static.get('gross_margin')
        if gross_margin:
            if isinstance(gross_margin, dict):
                margin_value = gross_margin.get('value', 0) * 100 if gross_margin.get('value') else 0
            else:
                margin_value = gross_margin * 100

            lines.append("")
            if margin_value > 60:
                lines.append(f"  毛利率 > 60%: ✓ ({margin_value:.1f}%) - 强定价权")
            elif margin_value > 40:
                lines.append(f"  毛利率: {margin_value:.1f}% - 有一定竞争优势")
            else:
                lines.append(f"  毛利率: {margin_value:.1f}% - 竞争较激烈")

        # Dividend history
        dividend_history = static.get('dividend_history', [])
        if dividend_history:
            years = [d.get('year', 0) for d in dividend_history]
            max_year = max(years) if years else 0
            if max_year >= 2020:
                lines.append(f"  连续分红: ✓ ({datetime.now().year - max_year}年+)")

        # Debt ratio
        debt_ratio = static.get('debt_ratio')
        if debt_ratio:
            if isinstance(debt_ratio, dict):
                debt_value = debt_ratio.get('value', 0) * 100 if debt_ratio.get('value') else 0
            else:
                debt_value = debt_ratio * 100

            lines.append("")
            if debt_value < 30:
                lines.append(f"  资产负债率: {debt_value:.1f}% - 优秀财务结构")
            elif debt_value < 50:
                lines.append(f"  资产负债率: {debt_value:.1f}% - 良好")
            else:
                lines.append(f"  资产负债率: {debt_value:.1f}% - 需关注财务风险")

        # Latest financial report
        lines.append("")
        lines.append("【最新财报】")
        report_date = static.get('report_date', '')
        publish_date = static.get('publish_date', '')

        if report_date:
            lines.append(f"  报告期: {report_date}")
        if publish_date:
            lines.append(f"  发布日: {publish_date}")

        # Revenue and profit growth
        revenue_growth = static.get('revenue_growth')
        if revenue_growth:
            if isinstance(revenue_growth, dict):
                rev_value = revenue_growth.get('value', 0) * 100 if revenue_growth.get('value') else 0
            else:
                rev_value = revenue_growth * 100
            lines.append(f"  营收增长: {rev_value:+.1f}% YoY")

        profit_growth = static.get('profit_growth')
        if profit_growth:
            if isinstance(profit_growth, dict):
                profit_value = profit_growth.get('value', 0) * 100 if profit_growth.get('value') else 0
            else:
                profit_value = profit_growth * 100
            lines.append(f"  净利润增长: {profit_value:+.1f}% YoY")

        # Data age note
        lines.append("")
        lines.append("【数据时效提示】")
        lines.append("  财务数据更新频率: 季度（约90天延迟）")
        lines.append("  下次财报预计: 财报季结束后约60-90天")

        return "\n".join(lines)

    def _build_fundamental_valuation_section(self, fundamental_data: Dict[str, Any]) -> str:
        """
        Build the fundamental valuation section (dynamic data - daily updates).

        Based on Duan Yongping's value investing philosophy:
        - PE valuation relative to historical percentiles
        - PB valuation
        - Dividend yield
        - Safety margin assessment
        """
        lines = ["=== 估值动态（日度更新）===", ""]

        # Extract data from dict (handle both dict and object formats)
        dynamic = fundamental_data.get('dynamic', fundamental_data)

        if not dynamic:
            lines.append("估值数据不可用")
            return "\n".join(lines)

        # Current valuation
        lines.append("【当前估值】")

        # PE TTM
        pe_ttm = dynamic.get('pe_ttm')
        if pe_ttm:
            if isinstance(pe_ttm, dict):
                pe_value = pe_ttm.get('value', 0)
            else:
                pe_value = pe_ttm
            if pe_value:
                lines.append(f"  PE(TTM): {pe_value:.1f}倍")

        # PE percentile
        pe_percentile = dynamic.get('pe_ttm_percentile')
        if pe_percentile:
            if isinstance(pe_percentile, dict):
                pct_value = pe_percentile.get('value', 0)
                period = pe_percentile.get('period', '历史')
            else:
                pct_value = pe_percentile
                period = '历史'
            if pct_value is not None:
                if pct_value < 20:
                    lines.append(f"  PE历史分位: {pct_value:.0f}% ({period}) - 极低")
                elif pct_value < 40:
                    lines.append(f"  PE历史分位: {pct_value:.0f}% ({period}) - 偏低")
                elif pct_value < 60:
                    lines.append(f"  PE历史分位: {pct_value:.0f}% ({period}) - 中位数附近")
                else:
                    lines.append(f"  PE历史分位: {pct_value:.0f}% ({period}) - 偏高")

        # PB
        pb = dynamic.get('pb')
        if pb:
            if isinstance(pb, dict):
                pb_value = pb.get('value', 0)
            else:
                pb_value = pb
            if pb_value:
                lines.append(f"  PB: {pb_value:.2f}倍")

        # Dividend yield
        dividend_yield = dynamic.get('dividend_yield')
        if dividend_yield:
            if isinstance(dividend_yield, dict):
                dy_value = dividend_yield.get('value', 0) * 100 if dividend_yield.get('value') else 0
            else:
                dy_value = dividend_yield * 100
            if dy_value:
                lines.append(f"  股息率: {dy_value:.2f}%")

        # Safety margin assessment
        lines.append("")
        lines.append("【安全边际评估】")

        if pe_percentile:
            if isinstance(pe_percentile, dict):
                pct_value = pe_percentile.get('value', 50)
            else:
                pct_value = pe_percentile

            if pct_value < 20:
                lines.append("  买入区间: PE处于历史低位，安全边际充足")
                lines.append("  当前状态: 建议关注")
            elif pct_value < 40:
                lines.append("  买入区间: PE低于历史中位数")
                lines.append("  当前状态: 合理偏便宜")
            elif pct_value < 60:
                lines.append("  买入区间: PE接近历史中位数")
                lines.append("  当前状态: 合理区间")
            else:
                lines.append("  买入区间: PE高于历史中位数")
                lines.append("  当前状态: 估值偏贵，建议观望")

        # Data update time
        update_time = dynamic.get('update_time', '')
        if update_time:
            lines.append("")
            lines.append(f"【数据更新】估值数据更新时间: {update_time}")

        return "\n".join(lines)

    def _build_decision_request(self) -> str:
        """Build the decision request section with action description."""
        return """=== 交易决策 ===

请根据以上数据分析当前市场状况，给出你的交易决策。

**Action说明**:
- Action值范围: [-1, 1]
  - action > 0: 买入 (买入金额比例 = action × 当前可用资金)
  - action < 0: 卖出 (卖出数量比例 = |action| × 当前持仓数量)
  - action = 0: 持有不动
- 执行层中 `|action| < 0.20` 会按持有处理，用于抑制噪音交易
- 若账户状态中有`上次已执行动作`，必须据此执行同向增量与反向切换约束

**输出要求（必须严格遵守）**:
- 只输出一个JSON对象，不得输出Markdown代码块或额外文本
- JSON必须包含以下字段:
{
  "action": float,
  "reasoning": "string"
}"""

    def build_simple_prompt(
        self,
        stock_code: str,
        current_price: float,
        balance: float,
        stock_owned: int,
        recent_prices: List[float],
        indicators: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Build a simplified prompt with minimal data.

        Useful when full market data is not available.

        Args:
            stock_code: Stock code
            current_price: Current stock price
            balance: Available cash balance
            stock_owned: Number of shares held
            recent_prices: List of recent close prices (newest last)
            indicators: Optional dict of current indicator values

        Returns:
            Simplified prompt string
        """
        lines = [
            f"股票: {stock_code}",
            f"当前价格: {current_price:.4f}",
            f"持仓: {stock_owned} 股",
            f"可用资金: {balance:.2f}",
            f"总资产: {balance + stock_owned * current_price:.2f}",
            ""
        ]

        # Price trend
        if len(recent_prices) >= 5:
            change_5d = ((recent_prices[-1] - recent_prices[-5]) / recent_prices[-5]) * 100
            lines.append(f"5日涨跌: {change_5d:+.2f}%")

        if len(recent_prices) >= 10:
            change_10d = ((recent_prices[-1] - recent_prices[-10]) / recent_prices[-10]) * 100
            lines.append(f"10日涨跌: {change_10d:+.2f}%")

        # Indicators
        if indicators:
            lines.append("")
            for name, value in indicators.items():
                lines.append(f"{name}: {value:.4f}")

        lines.append("")
        lines.append("请给出交易决策。")

        return "\n".join(lines)
