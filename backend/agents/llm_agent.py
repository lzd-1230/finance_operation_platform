"""
LLM Agent for API-based trading decisions.

This agent is interface-compatible with PPOAgent, allowing it to be used
as a drop-in replacement for backtesting and evaluation.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List, Callable

from core.config import LLMConfig, SystemConfig
from .llm.client import LLMClient, CancelledException
from .llm.prompt_builder import PromptBuilder, AccountState, IndexMarketData


class LLMAgent:
    """
    LLM-based trading agent compatible with PPOAgent interface.

    Uses an OpenAI-compatible API to make trading decisions based on
    market data and account state. Designed for backtesting and evaluation,
    not training (LLMs are not trained through this interface).

    Interface compatibility with PPOAgent:
    - select_action(state, deterministic) -> float
    - store_reward(reward, done) -> None (no-op)
    - should_update() -> bool (always False)
    - perform_update() -> dict (empty)
    - save(path) / load(path) -> config persistence
    - set_env_context(env, info) -> for prompt building
    """

    def __init__(
        self,
        state_dim: int = 0,
        action_dim: int = 1,
        llm_config: Optional[LLMConfig] = None,
        continuous: bool = True,
        **kwargs,  # Accept extra kwargs for compatibility
    ):
        """
        Initialize the LLM Agent.

        Args:
            state_dim: State dimension (for interface compatibility)
            action_dim: Action dimension (for interface compatibility)
            llm_config: LLM configuration. If None, uses defaults.
            continuous: Whether to use continuous actions (always True for LLM)
            **kwargs: Additional arguments (ignored, for compatibility)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.continuous = True  # LLM always uses continuous actions

        # LLM components
        self.config = llm_config or LLMConfig()
        self.client = LLMClient(self.config, log_callback=self._forward_log_to_client)
        self.prompt_builder = PromptBuilder(
            history_days=self.config.include_history_days
        )

        # Environment context (set via set_env_context)
        self._env = None
        self._env_info: Dict[str, Any] = {}
        self._market_data: Optional[pd.DataFrame] = None
        self._current_idx: int = 0
        self._stock_code: str = "000000"

        # Index market data (major indices for market overview)
        self._index_market_data_list: List[IndexMarketData] = []
        self._index_indicators_list: List[Dict[str, np.ndarray]] = []

        # Account tracking
        self._balance: float = 100000.0
        self._stock_owned: int = 0
        self._cost_price: float = 0.0
        self._current_price: float = 0.0
        self._today_open_price: float = 0.0  # T日开盘价（决策参考价）
        self._yesterday_close_price: float = 0.0  # T-1收盘价（用于市场数据显示）

        # Dates list for market data display
        self._dates: List[str] = []

        # Action history for analysis
        self._action_history: List[Dict[str, Any]] = []

        # Cache the exact prompt sent to LLM (for deterministic first_prompt persistence)
        self._last_prompt: Optional[str] = None

        # Debug logging callback (set by backtest runner)
        self._log_callback: Optional[Callable[[str, str, int], None]] = None

        # Debug数据收集器（set by backtest runner）
        self._debug_data_callback: Optional[Callable[[int, Dict], None]] = None

        # Statistics
        self.total_steps = 0
        self.total_updates = 0  # Always 0 for LLM

    def _forward_log_to_client(self, log_type: str, content: str) -> None:
        """Forward LLMAgent 3-arg log callback to LLMClient 2-arg format.

        Args:
            log_type: Type of log (e.g., "parsing", "input", "output", "action")
            content: Log content
        """
        if self._log_callback:
            try:
                # LLMAgent uses (log_type, content, step_id)
                # LLMClient expects (log_type, content, step_id=0)
                self._log_callback(log_type, content, 0)
            except Exception:
                pass

        # Fundamental data provider (value investing)
        self._fundamental_data: Optional[Dict[str, Any]] = None
        self._fundamental_provider = None

    def set_log_callback(self, log_callback: Callable[[str, str, int], None]):
        """Set a callback for logging LLM input/output for debugging."""
        self._log_callback = log_callback

    def set_debug_callback(self, callback: Callable[[int, Dict], None]):
        """设置debug数据回调函数

        Args:
            callback: 接收(step_idx, debug_data)的回调函数
        """
        self._debug_data_callback = callback

    def _log(self, log_type: str, content: str, step_id: int = None):
        """Send log message via callback if set."""
        if self._log_callback:
            try:
                # 使用传入的step_id或agent自己的total_steps
                actual_step = step_id if step_id is not None else self.total_steps
                self._log_callback(log_type, content, actual_step)
            except Exception:
                pass  # Silently ignore logging errors

    def set_cancel_check(self, cancel_check):
        """Set a callback to check if operation should be cancelled."""
        self.client.set_cancel_check(cancel_check)

    def set_env_context(
        self,
        env: Any = None,
        info: Optional[Dict[str, Any]] = None,
        market_data: Optional[pd.DataFrame] = None,
        current_idx: int = 0,
        stock_code: str = "000000",
        index_market_data_list: Optional[List[IndexMarketData]] = None,
        dates: Optional[List[str]] = None,
        fundamental_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Set environment context for prompt building.

        This method should be called before select_action to provide
        the market data context needed for LLM prompts.

        Args:
            env: The trading environment (SingleStockDayEnv)
            info: Info dict from env.step() or env.reset()
            market_data: DataFrame with full market data
            current_idx: Current row index in market_data
            stock_code: Stock code for display
            index_market_data_list: Optional list of index market data for market overview
            dates: Optional list of dates for market data display
            fundamental_data: Optional dict containing fundamental data for value investing
        """
        self._env = env
        self._env_info = info or {}
        self._current_idx = current_idx
        self._stock_code = stock_code

        # Set fundamental data for value investing
        self._fundamental_data = fundamental_data

        if market_data is not None:
            self._market_data = market_data

        # Set dates list for prompt building
        if dates is not None:
            self._dates = dates
        elif env is not None and hasattr(env, "dates"):
            self._dates = env.dates

        # Set index market data
        if index_market_data_list is not None:
            self._index_market_data_list = index_market_data_list
            # Extract indicators for each index
            self._index_indicators_list = []
            for index_data in index_market_data_list:
                indicators = self._extract_indicators_from_df(
                    index_data.df, index_data.current_idx, index_data.indicators
                )
                self._index_indicators_list.append(indicators)

        # Update account state from info
        if info:
            self._balance = info.get("balance", self._balance)
            self._stock_owned = info.get("stock_owned", self._stock_owned)
            self._current_price = info.get(
                "current_price", self._current_price
            )  # T日开盘价
            self._today_open_price = info.get(
                "today_open_price", self._current_price
            )  # T日开盘价
            self._yesterday_close_price = info.get(
                "yesterday_close_price", self._current_price
            )  # T-1收盘价
            self._cost_price = info.get(
                "cost_price", self._cost_price
            )  # 读取持仓成本价

        # Try to get market data from env
        if env is not None and hasattr(env, "df"):
            self._market_data = env.df
            if hasattr(env, "current_step"):
                self._current_idx = env.current_step
            if hasattr(env, "stock_code"):
                self._stock_code = env.stock_code

    def _extract_indicators(self, state: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract indicator values from state array.

        Args:
            state: State array of shape (seq_len, features)

        Returns:
            Dict mapping indicator names to value arrays
        """
        if self._market_data is not None:
            return self._extract_indicators_from_df(
                self._market_data, self._current_idx
            )
        return {}

    def _extract_indicators_from_df(
        self,
        df: pd.DataFrame,
        current_idx: int,
        existing_indicators: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Extract indicator values from a DataFrame.

        Args:
            df: DataFrame with OHLCV data and indicators
            current_idx: Current row index
            existing_indicators: Optional pre-extracted indicators

        Returns:
            Dict mapping indicator names to value arrays
        """
        indicators = {}

        # Use existing indicators if provided
        if existing_indicators:
            sliced_indicators: Dict[str, np.ndarray] = {}
            end_idx = max(0, current_idx + 1)  # include current_idx (T-1 context)
            if df is not None:
                end_idx = min(end_idx, len(df))

            for key, values in existing_indicators.items():
                # Keep non-array values as-is.
                if not isinstance(values, (np.ndarray, list, tuple, pd.Series)):
                    sliced_indicators[key] = values
                    continue

                arr = np.asarray(values)
                # Scalar-like value fallback
                if arr.ndim == 0:
                    sliced_indicators[key] = arr
                    continue

                slice_end = min(end_idx, arr.shape[0])
                sliced_indicators[key] = arr[:slice_end]

            return sliced_indicators

        # Extract from DataFrame columns
        if df is not None:
            cols = df.columns.tolist()
            end_idx = min(current_idx + 1, len(df))  # include current_idx (T-1 context)
            start_idx = max(0, end_idx - 30)  # keep <=30 history window

            # MACD - 支持多种命名格式
            for col in cols:
                col_lower = col.lower()
                # MACD主线: MACD_12_26_9, macd
                if col == "MACD_12_26_9" or col_lower == "macd":
                    indicators["macd"] = df[col].iloc[start_idx:end_idx].values
                # MACD信号线: macd_signal, MACDs_12_26_9
                if col_lower == "macd_signal" or "macds" in col_lower:
                    indicators["macd_signal"] = df[col].iloc[start_idx:end_idx].values
                # MACD柱状图: macd_hist, MACDh_12_26_9
                if col_lower == "macd_hist" or "macdh" in col_lower:
                    indicators["macd_hist"] = df[col].iloc[start_idx:end_idx].values

            # RSI - 支持多种格式
            for col in cols:
                col_lower = col.lower()
                if "rsi_30" in col_lower:
                    indicators["rsi"] = df[col].iloc[start_idx:end_idx].values
                elif "rsi_14" in col_lower:
                    indicators["rsi_14"] = df[col].iloc[start_idx:end_idx].values
                elif "rsi" in col_lower and "rsi" not in indicators:
                    indicators["rsi"] = df[col].iloc[start_idx:end_idx].values

            # Bollinger Bands - 支持多种命名格式
            for col in cols:
                col_lower = col.lower()
                # Upper Band: BBU, boll_upper, boll_ub
                if "BBU" in col or "boll_upper" in col_lower or col_lower == "boll_ub":
                    indicators["boll_upper"] = df[col].iloc[start_idx:end_idx].values
                # Lower Band: BBL, boll_lower, boll_lb
                if "BBL" in col or "boll_lower" in col_lower or col_lower == "boll_lb":
                    indicators["boll_lower"] = df[col].iloc[start_idx:end_idx].values
                # Middle Band: BBM, boll_middle, boll_mb
                if "BBM" in col or "boll_middle" in col_lower or col_lower == "boll_mb":
                    indicators["boll_middle"] = df[col].iloc[start_idx:end_idx].values

            # CCI
            for col in cols:
                if "CCI" in col.upper():
                    indicators["cci"] = df[col].iloc[start_idx:end_idx].values
                    break

            # DX (Directional Index)
            for col in cols:
                if "DX" in col.upper():
                    indicators["dx"] = df[col].iloc[start_idx:end_idx].values
                    break

            # SMA-30
            for col in cols:
                if "SMA_30" in col.upper() or "close_30_sma" in col.lower():
                    indicators["close_30_sma"] = df[col].iloc[start_idx:end_idx].values
                    break

            # SMA-60
            for col in cols:
                if "SMA_60" in col.upper() or "close_60_sma" in col.lower():
                    indicators["close_60_sma"] = df[col].iloc[start_idx:end_idx].values
                    break

            # === 新增：均线系列 ===
            # MA5
            for col in cols:
                col_lower = col.lower()
                if col_lower == "ma5" or "ma_5" in col_lower:
                    indicators["ma5"] = df[col].iloc[start_idx:end_idx].values
                    break

            # MA10
            for col in cols:
                col_lower = col.lower()
                if col_lower == "ma10" or "ma_10" in col_lower:
                    indicators["ma10"] = df[col].iloc[start_idx:end_idx].values
                    break

            # MA20
            for col in cols:
                col_lower = col.lower()
                if col_lower == "ma20" or "ma_20" in col_lower:
                    indicators["ma20"] = df[col].iloc[start_idx:end_idx].values
                    break

            # SMA-120
            for col in cols:
                if "SMA_120" in col.upper() or "close_120_sma" in col.lower():
                    indicators["close_120_sma"] = df[col].iloc[start_idx:end_idx].values
                    break

            # === 新增：KDJ ===
            for col in cols:
                col_lower = col.lower()
                if col_lower == "kdj_k" or col_lower == "k":
                    indicators["kdj_k"] = df[col].iloc[start_idx:end_idx].values
                elif col_lower == "kdj_d" or col_lower == "d":
                    indicators["kdj_d"] = df[col].iloc[start_idx:end_idx].values
                elif col_lower == "kdj_j" or col_lower == "j":
                    indicators["kdj_j"] = df[col].iloc[start_idx:end_idx].values

            # === 新增：Williams %R ===
            for col in cols:
                col_lower = col.lower()
                if col_lower == "wr" or ("williams" in col_lower and "r" in col_lower):
                    indicators["wr"] = df[col].iloc[start_idx:end_idx].values
                    break

            # === 新增：ATR ===
            for col in cols:
                col_lower = col.lower()
                if col_lower == "atr" or col_lower.startswith("atr_"):
                    indicators["atr"] = df[col].iloc[start_idx:end_idx].values
                    break

            # === 新增：OBV ===
            for col in cols:
                if col.lower() == "obv":
                    indicators["obv"] = df[col].iloc[start_idx:end_idx].values
                    break

        return indicators

    def _get_date_for_idx(self, df: pd.DataFrame, idx: int):
        """获取指定索引对应的日期"""
        if df is None or "date" not in df.columns:
            return None
        dates = pd.to_datetime(df["date"])
        if 0 <= idx < len(dates):
            return dates.iloc[idx]
        return None

    @property
    def last_prompt(self) -> Optional[str]:
        """Get the exact latest prompt sent to LLM."""
        return self._last_prompt

    def _get_last_executed_action(self) -> Optional[float]:
        """Get the latest executed action for anti-churn prompt context."""
        if not self._action_history:
            return None
        try:
            return float(self._action_history[-1].get("action"))
        except (TypeError, ValueError):
            return None

    def select_action(
        self, state: np.ndarray, deterministic: bool = True, return_dist: bool = False
    ) -> float:
        """
        Select action using LLM.

        Args:
            state: Current state array of shape (seq_len, features)
            deterministic: Ignored for LLM (always deterministic)
            return_dist: If True, returns (action, {"reasoning": str})

        Returns:
            Action as float in [-1, 1]
            If return_dist is True, returns (action, dist_params_dict)
        """
        self.total_steps += 1

        # Build prompt
        try:
            # Create account state
            last_action = self._get_last_executed_action()
            account = AccountState(
                stock_code=self._stock_code,
                stock_owned=self._stock_owned,
                balance=self._balance,
                cost_price=self._cost_price,
                current_price=self._current_price,
                today_open_price=self._today_open_price,  # T日开盘价（决策参考价）
                yesterday_close_price=self._yesterday_close_price,  # T-1收盘价
                last_executed_action=last_action,
            )

            # Extract indicators from state
            indicators = self._extract_indicators(state)

            # Build IndexMarketData objects if we have index data
            index_market_data_list = []
            if self._index_market_data_list:
                for index_data in self._index_market_data_list:
                    if index_data.df is None or index_data.df.empty:
                        continue

                    # 基于日期对齐：找到大盘数据中对应股票当前日期的索引
                    aligned_idx = index_data.current_idx
                    if (
                        self._market_data is not None
                        and "date" in self._market_data.columns
                    ):
                        stock_date = self._get_date_for_idx(
                            self._market_data, self._current_idx
                        )
                        if stock_date is not None and "date" in index_data.df.columns:
                            index_dates = pd.to_datetime(index_data.df["date"])
                            # Use <= stock_date to avoid future leakage when index has missing trading dates.
                            idx = int(
                                index_dates.searchsorted(stock_date, side="right") - 1
                            )
                            aligned_idx = min(max(0, idx), len(index_data.df) - 1)

                    index_indicators = self._extract_indicators_from_df(
                        index_data.df, aligned_idx, index_data.indicators
                    )

                    index_market_data_list.append(
                        IndexMarketData(
                            code=index_data.code,
                            name=index_data.name,
                            df=index_data.df,
                            current_idx=aligned_idx,
                            indicators=index_indicators,
                        )
                    )

            # Build prompt
            if self._market_data is not None:
                prompt = self.prompt_builder.build_prompt(
                    account=account,
                    market_data=self._market_data,
                    current_idx=self._current_idx,
                    indicators=indicators if indicators else None,
                    index_market_data_list=index_market_data_list
                    if index_market_data_list
                    else None,
                    dates=self._dates,
                    fundamental_data=self._fundamental_data,
                )
            else:
                # Fallback to simple prompt
                # Get close prices from last column of state (assuming normalized)
                recent_prices = (
                    state[:, -1].tolist()
                    if state.shape[1] > 0
                    else [self._current_price]
                )
                prompt = self.prompt_builder.build_simple_prompt(
                    stock_code=self._stock_code,
                    current_price=self._current_price,
                    balance=self._balance,
                    stock_owned=self._stock_owned,
                    recent_prices=recent_prices,
                )

            self._last_prompt = prompt

            # Log input prompt (truncate if too long for display)
            if self.total_steps == 1:
                # 第一个step完整显示
                display_prompt = prompt
            else:
                # 其他steps显示头尾，限定500字符
                if len(prompt) > 500:
                    display_prompt = (
                        prompt[:250]
                        + "...\n... (省略中间"
                        + str(len(prompt) - 500)
                        + "字符) ...\n..."
                        + prompt[-250:]
                    )
                else:
                    display_prompt = prompt
            self._log(
                "input", f"[Step {self.total_steps}] {display_prompt}", self.total_steps
            )

            # Get action from LLM
            action, reasoning = self.client.get_trading_action(prompt)
            output_meta = (
                self.client.get_last_output_meta()
                if hasattr(self.client, "get_last_output_meta")
                else {}
            )

            # Log output action and reasoning
            self._log(
                "output",
                f"Reasoning: {reasoning[:300]}"
                + ("..." if len(reasoning) > 300 else ""),
                self.total_steps,
            )
            self._log(
                "action",
                f"Action: {action} ({'买入' if action > 0.01 else '卖出' if action < -0.01 else '持有'})",
                self.total_steps,
            )

            # Record action history
            self._action_history.append(
                {
                    "step": self.total_steps,
                    "action": action,
                    "reasoning": reasoning,
                    "raw_output": output_meta.get("raw_text", reasoning),
                    "parse_status": output_meta.get("parse_status", "unknown"),
                    "parse_note": output_meta.get("parse_note", ""),
                    "parsed_action": float(action) if isinstance(action, (int, float, np.floating, np.integer)) else None,
                    "parsed_reasoning": reasoning,
                    "stock_code": self._stock_code,
                    "price": self._current_price,
                    "balance": self._balance,
                    "stock_owned": self._stock_owned,
                }
            )

            if return_dist:
                return action, {"reasoning": reasoning}
            return action

        except CancelledException:
            raise
        except Exception as e:
            error_msg = f"LLM调用失败: {str(e)}"
            print(f"[LLMAgent] Error in select_action: {e}")
            self._log("error", error_msg, self.total_steps)
            # 抛出异常，让上层处理
            raise Exception(error_msg) from e

    def select_action_streaming(
        self,
        state: np.ndarray,
        on_token: Optional[Callable[[str], None]] = None,
        deterministic: bool = True,
        return_dist: bool = False,
    ) -> Tuple[float, str]:
        """
        Select action with streaming reasoning output.

        Args:
            state: Current state array of shape (seq_len, features)
            on_token: Callback for each token received from LLM
            deterministic: Ignored for LLM (always deterministic)
            return_dist: If True, returns (action, {"reasoning": str})

        Returns:
            Tuple of (action, full_reasoning)
        """
        self.total_steps += 1

        # Build prompt
        try:
            # Create account state
            last_action = self._get_last_executed_action()
            account = AccountState(
                stock_code=self._stock_code,
                stock_owned=self._stock_owned,
                balance=self._balance,
                cost_price=self._cost_price,
                current_price=self._current_price,
                today_open_price=self._today_open_price,  # T日开盘价（决策参考价）
                yesterday_close_price=self._yesterday_close_price,  # T-1收盘价
                last_executed_action=last_action,
            )

            # Extract indicators from state
            indicators = self._extract_indicators(state)

            # Build IndexMarketData objects if we have index data
            index_market_data_list = []
            if self._index_market_data_list:
                for index_data in self._index_market_data_list:
                    if index_data.df is None or index_data.df.empty:
                        continue

                    # 基于日期对齐：找到大盘数据中对应股票当前日期的索引
                    aligned_idx = index_data.current_idx
                    if (
                        self._market_data is not None
                        and "date" in self._market_data.columns
                    ):
                        stock_date = self._get_date_for_idx(
                            self._market_data, self._current_idx
                        )
                        if stock_date is not None and "date" in index_data.df.columns:
                            index_dates = pd.to_datetime(index_data.df["date"])
                            # Use <= stock_date to avoid future leakage when index has missing trading dates.
                            idx = int(
                                index_dates.searchsorted(stock_date, side="right") - 1
                            )
                            aligned_idx = min(max(0, idx), len(index_data.df) - 1)

                    index_indicators = self._extract_indicators_from_df(
                        index_data.df, aligned_idx, index_data.indicators
                    )

                    index_market_data_list.append(
                        IndexMarketData(
                            code=index_data.code,
                            name=index_data.name,
                            df=index_data.df,
                            current_idx=aligned_idx,
                            indicators=index_indicators,
                        )
                    )

            # Build prompt
            if self._market_data is not None:
                prompt = self.prompt_builder.build_prompt(
                    account=account,
                    market_data=self._market_data,
                    current_idx=self._current_idx,
                    indicators=indicators if indicators else None,
                    index_market_data_list=index_market_data_list
                    if index_market_data_list
                    else None,
                    dates=self._dates,
                    fundamental_data=self._fundamental_data,
                )
            else:
                # Fallback to simple prompt
                recent_prices = (
                    state[:, -1].tolist()
                    if state.shape[1] > 0
                    else [self._current_price]
                )
                prompt = self.prompt_builder.build_simple_prompt(
                    stock_code=self._stock_code,
                    current_price=self._current_price,
                    balance=self._balance,
                    stock_owned=self._stock_owned,
                    recent_prices=recent_prices,
                )

            self._last_prompt = prompt

            # === Debug数据收集 - 收集输入数据 ===
            debug_data = {}
            if self._debug_data_callback:
                # 1. 收集账户状态
                debug_data["account_state"] = {
                    "balance": float(self._balance),
                    "stock_owned": int(self._stock_owned),
                    "cost_price": float(self._cost_price),
                    "current_price": float(self._current_price),
                    "position_value": float(self._stock_owned * self._current_price),
                    "total_asset": float(
                        self._balance + self._stock_owned * self._current_price
                    ),
                }

                # 2. 收集技术指标
                if indicators:
                    debug_data["indicators"] = {}
                    for k, v in indicators.items():
                        if isinstance(v, np.ndarray) and len(v) > 0:
                            debug_data["indicators"][k] = float(v[-1])
                        elif isinstance(v, (np.floating, np.integer)):
                            debug_data["indicators"][k] = float(v)
                        else:
                            debug_data["indicators"][k] = v

                # 3. 收集市场数据快照（最近5天）
                if self._market_data is not None and self._current_idx >= 0:
                    start_idx = max(0, self._current_idx - 4)
                    end_idx = self._current_idx + 1
                    recent_df = self._market_data.iloc[start_idx:end_idx]

                    debug_data["market_data"] = {
                        "dates": recent_df["date"].tolist()
                        if "date" in recent_df.columns
                        else [],
                        "close": recent_df["close"].tolist()
                        if "close" in recent_df.columns
                        else [],
                        "volume": recent_df["volume"].tolist()
                        if "volume" in recent_df.columns
                        else [],
                    }

                # 4. 保存完整prompt
                debug_data["full_prompt"] = prompt

            # Log input prompt (truncate if too long for display)
            if self.total_steps == 1:
                # 第一个step完整显示
                display_prompt = prompt
            else:
                # 其他steps显示头尾，限定500字符
                if len(prompt) > 500:
                    display_prompt = (
                        prompt[:250]
                        + "...\n... (省略中间"
                        + str(len(prompt) - 500)
                        + "字符) ...\n..."
                        + prompt[-250:]
                    )
                else:
                    display_prompt = prompt
            self._log(
                "input", f"[Step {self.total_steps}] {display_prompt}", self.total_steps
            )

            # Stream completion with real-time output
            reasoning_parts = []

            def on_chunk(content: str):
                reasoning_parts.append(content)
                # Log each chunk for streaming display
                self._log("streaming", content, self.total_steps)
                if on_token:
                    on_token(content)

            # Use streaming client
            action, client_reasoning = self.client.stream_trading_action(
                prompt=prompt, on_chunk=on_chunk
            )
            output_meta = (
                self.client.get_last_output_meta()
                if hasattr(self.client, "get_last_output_meta")
                else {}
            )
            streamed_reasoning = "".join(reasoning_parts)
            # Keep explicit client fallback message (e.g. "Error: ...") when no chunks were streamed.
            full_reasoning = (
                streamed_reasoning if streamed_reasoning else (client_reasoning or "")
            )

            # === Debug数据收集 - 补充输出数据 ===
            if self._debug_data_callback:
                debug_data["full_reasoning"] = full_reasoning
                debug_data["action"] = float(action)
                debug_data["action_type"] = (
                    "买入" if action > 0.01 else "卖出" if action < -0.01 else "持有"
                )

                # 调用回调保存debug数据
                self._debug_data_callback(self.total_steps, debug_data)

            # Log output action and reasoning
            self._log(
                "output",
                f"Reasoning: {full_reasoning[:300]}"
                + ("..." if len(full_reasoning) > 300 else ""),
                self.total_steps,
            )
            self._log(
                "action",
                f"Action: {action} ({'买入' if action > 0.01 else '卖出' if action < -0.01 else '持有'})",
                self.total_steps,
            )

            # Record action history
            self._action_history.append(
                {
                    "step": self.total_steps,
                    "action": action,
                    "reasoning": full_reasoning,
                    "raw_output": output_meta.get("raw_text", full_reasoning),
                    "parse_status": output_meta.get("parse_status", "unknown"),
                    "parse_note": output_meta.get("parse_note", ""),
                    "parsed_action": float(action) if isinstance(action, (int, float, np.floating, np.integer)) else None,
                    "parsed_reasoning": full_reasoning,
                    "stock_code": self._stock_code,
                    "price": self._current_price,
                    "balance": self._balance,
                    "stock_owned": self._stock_owned,
                }
            )

            if return_dist:
                return action, {"reasoning": full_reasoning}
            return action, full_reasoning

        except CancelledException:
            raise
        except Exception as e:
            error_msg = f"LLM调用失败: {str(e)}"
            print(f"[LLMAgent] Error in select_action_streaming: {e}")
            self._log("error", error_msg, self.total_steps)
            # 重新抛出异常，让上层处理
            raise Exception(error_msg) from e

    def store_reward(self, reward: float, done: bool) -> None:
        """
        Store reward (no-op for LLM agent).

        Args:
            reward: Reward received
            done: Whether episode ended
        """
        # LLM agents don't learn from rewards
        pass

    def should_update(self) -> bool:
        """
        Check if agent should update (always False for LLM).

        Returns:
            False
        """
        return False

    def perform_update(self) -> Dict[str, float]:
        """
        Perform update (no-op for LLM agent).

        Returns:
            Empty dict
        """
        return {}

    def save(self, checkpoint_path: str) -> None:
        """
        Save agent configuration.

        Args:
            checkpoint_path: Path to save config
        """
        save_data = {
            "agent_type": "llm",
            "config": {
                "api_base_url": self.config.api_base_url,
                "model": self.config.model,
                "temperature": self.config.temperature,
                "include_history_days": self.config.include_history_days,
                "system_prompt": self.config.system_prompt,
            },
            "state_dim": self.state_dim,
            "total_steps": self.total_steps,
            "client_stats": self.client.get_stats(),
        }

        # Ensure directory exists
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        print(f"[LLMAgent] Config saved to {checkpoint_path}")

    def load(self, checkpoint_path: str, load_actor_only: bool = False) -> None:
        """
        Load agent configuration.

        Args:
            checkpoint_path: Path to load config from
            load_actor_only: Ignored for LLM agent
        """
        if not os.path.exists(checkpoint_path):
            print(f"[LLMAgent] Config not found: {checkpoint_path}")
            return

        with open(checkpoint_path, "r", encoding="utf-8") as f:
            save_data = json.load(f)

        if save_data.get("agent_type") != "llm":
            print(f"[LLMAgent] Warning: Loading non-LLM checkpoint")
            return

        config_data = save_data.get("config", {})

        # Update config (preserve API key from environment)
        api_key = self.config.api_key
        self.config = LLMConfig(
            api_base_url=config_data.get("api_base_url", self.config.api_base_url),
            api_key=api_key,  # Keep existing API key
            model=config_data.get("model", self.config.model),
            temperature=config_data.get("temperature", self.config.temperature),
            include_history_days=config_data.get(
                "include_history_days", self.config.include_history_days
            ),
            system_prompt=config_data.get("system_prompt", self.config.system_prompt),
        )

        # Recreate client with new config
        self.client = LLMClient(self.config)
        self.prompt_builder = PromptBuilder(self.config.include_history_days)

        self.state_dim = save_data.get("state_dim", self.state_dim)
        self.total_steps = save_data.get("total_steps", 0)

        print(f"[LLMAgent] Config loaded from {checkpoint_path}")

    @staticmethod
    def load_config_from_checkpoint(checkpoint_path: str) -> Optional[Dict]:
        """
        Load config from checkpoint without creating agent.

        Args:
            checkpoint_path: Path to checkpoint

        Returns:
            Dict with config or None
        """
        if not os.path.exists(checkpoint_path):
            return None

        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                save_data = json.load(f)

            if save_data.get("agent_type") == "llm":
                return save_data.get("config", {})
            return None
        except Exception:
            return None

    def get_action_history(self) -> List[Dict[str, Any]]:
        """
        Get the action history with reasoning.

        Returns:
            List of action records with reasoning
        """
        return self._action_history.copy()

    def get_last_output_meta(self) -> Dict[str, Any]:
        """Get metadata for the latest raw LLM output and parse attempt."""
        if hasattr(self.client, "get_last_output_meta"):
            return self.client.get_last_output_meta()
        return {}

    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.

        Returns:
            Dict with statistics
        """
        return {
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
            "client_stats": self.client.get_stats(),
            "action_history_length": len(self._action_history),
        }

    def close(self) -> None:
        """Clean up resources."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_agent(
    agent_type: str, state_dim: int, config: Optional[SystemConfig] = None, **kwargs
):
    """
    Factory function to create an agent by type.

    Args:
        agent_type: "ppo" or "llm"
        state_dim: State dimension
        config: System configuration
        **kwargs: Additional agent-specific arguments

    Returns:
        Agent instance (PPOAgent or LLMAgent)
    """
    if agent_type.lower() == "llm":
        llm_config = config.llm if config else None
        return LLMAgent(state_dim=state_dim, llm_config=llm_config, **kwargs)
    else:
        # Default to PPO
        from .ppo import PPOAgent

        model_config = config.model if config else None
        training_config = config.training if config else None
        return PPOAgent(
            state_dim=state_dim,
            model_config=model_config,
            training_config=training_config,
            **kwargs,
        )
