"""
Stock trading environment for daily trading simulation.
"""

import os
import sys
import math
from typing import Tuple, Dict, Any, Optional, List
from collections import deque
import numpy as np
import pandas as pd
# Fixed scaling constants (replacing MinMaxScaler)
# Removed: from sklearn.preprocessing import MinMaxScaler

DD_PENALTY_SCALE = 1.0

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import SystemConfig, EnvConfig
from core.state_space import StateNormalizer, get_state_normalizer, ActionSpaceConfig
from core.price_offset_cache import get_price_offset_cache, calculate_price_offset
from core.uncertainty import UncertaintyConfig, UncertaintyEstimator
from core.gap_utils import calculate_gap
from core.return_targets import compute_pivot_event_triclass_series
from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS, NON_NUMERIC_COLUMNS, read_stock_csv


class SingleStockDayEnv:
    """
    Single stock daily trading environment.
    Supports multi-stock training via episode-level rotation.

    Simulates daily trading of a single stock with discrete actions:
    - Action 0: Hold
    - Action 1-10: Buy with percentage (10% to 100%)
    - Action 11-20: Sell with percentage (10% to 100%)

    Return Prediction Auxiliary Task:
    When return_pred_horizons is set, computes return classification labels for
    each horizon at each step. These targets can be used to train
    an auxiliary prediction head alongside the RL objective.
    """

    def __init__(self, config: SystemConfig):
        """
        Initialize environment.

        Args:
            config: System configuration
        """
        self.config = config
        self.env_config = config.env

        # Return prediction auxiliary task configuration
        return_pred_config = getattr(config, 'return_prediction', None)
        if return_pred_config and return_pred_config.enabled:
            self.return_pred_horizons = return_pred_config.horizons
            self.return_pred_threshold = getattr(return_pred_config, 'threshold_return', 0.05)
            self.return_pred_target_mode = str(
                getattr(return_pred_config, 'target_mode', 'direction_value')
            ).lower()
            self.return_pred_direction_value_scale = max(
                float(getattr(return_pred_config, 'direction_value_scale', np.log(1.2))),
                1e-6,
            )
            self.return_pred_pivot_event_tolerance = float(
                getattr(return_pred_config, 'pivot_event_tolerance', 0.03)
            )
            self.return_pred_pivot_event_radius = int(
                getattr(return_pred_config, 'pivot_event_radius', 3)
            )
            self.return_pred_pivot_event_merge_gap = getattr(
                return_pred_config, 'pivot_event_merge_gap', None
            )
            self.return_pred_pivot_event_lookback = getattr(
                return_pred_config, 'pivot_event_lookback', None
            )
        else:
            self.return_pred_horizons = ()  # Empty tuple = disabled
            self.return_pred_threshold = 0.05
            self.return_pred_target_mode = 'threshold_binary'
            self.return_pred_direction_value_scale = float(np.log(1.2))
            self.return_pred_pivot_event_tolerance = 0.03
            self.return_pred_pivot_event_radius = 3
            self.return_pred_pivot_event_merge_gap = None
            self.return_pred_pivot_event_lookback = None

        # 调试日志：确认环境接收到的 Return Prediction 配置
        # 注意：此日志在子进程中输出，可通过终端或训练状态查看
        print(f"[ENV] Return Prediction: enabled={return_pred_config.enabled if return_pred_config else 'None'}, "
              f"horizons={self.return_pred_horizons}, threshold={self.return_pred_threshold}, "
              f"target_mode={self.return_pred_target_mode}", flush=True)

        # Multi-stock support: get stock_list from config
        self.stock_list = getattr(self.env_config, 'stock_list', None)
        if not self.stock_list:
            # Backward compatibility: use single code with appropriate dataset
            dataset = "train" if config.train_mode else "test"
            self.stock_list = [(self.env_config.code, dataset)]

        self.current_stock_idx = 0
        self.current_stock_code = self.stock_list[0][0]
        self.current_dataset = self.stock_list[0][1]

        # Pre-load all stock data into cache
        # Initialize sequence length before loading data/switching stock
        self.seq_length = self.env_config.seq_length

        # Pre-load all stock data into cache
        self.stock_data_cache = {}
        self._preload_all_stocks()

        # Initialize with first stock
        self._switch_to_stock(0)

        # Environment state
        self.date = self.seq_length
        self.initial_balance = self.env_config.initial_balance
        self.initial_stock_owned = self.env_config.initial_stock_owned
        self.balance = self.initial_balance
        self.stock_owned = self.initial_stock_owned

        # Get initial price
        initial_price = self._get_price_value(self.date - 1, "close")  # Close price
        self.asset = self.balance + self.stock_owned * initial_price
        self.initial_asset = self.asset

        self.transaction_fee = self.env_config.transaction_fee
        self.end_date = len(self.df) - 1

        # Define action and observation spaces (Gymnasium-compatible interface)
        self.action_space = ActionSpace(n=21)
        # +6 for stock_owned, balance, gap, and position-cost columns
        self.observation_space = ObservationSpace(
            shape=(self.seq_length, self.df.shape[1] + 6)
        )

        self.fixed_quantity = self.env_config.fixed_quantity
        self.punishment = self.env_config.punishment

        # Trading frequency tracking (for frequency penalty)
        self.recent_trades = []  # Track last 20 days of trading activity
        self._last_executed_continuous_action = 0.0  # Anti-churn anchor for continuous mode

        # Turnover tracking for default mode frequency penalty
        self._trade_history = deque(maxlen=120)  # Track step indices where trades occurred
        self._position_entry_step = -1  # Step index when current long position was opened

        # ========== Reward calculation history (for paper-compliant implementation) ==========
        self.portfolio_returns_history = []  # Track portfolio daily returns
        self.market_returns_history = []     # Track market daily returns
        self.reward_window = 20  # Window size for rolling statistics

        # Reward config reference (for multi-mode reward support)
        self.reward_config = config.reward

        # Risk-free rate: 3% annualized = 0.03/252 daily (approx)
        self.risk_free_rate_daily = self.reward_config.default_risk_free_rate_annual / 252  # ~0.000119

        # Episode tracking for cumulative differential return (Formula 4 compliance)
        self.episode_excess_returns = []

        # Inaction penalty tracking
        self._flat_inaction_steps = 0  # empty position, no trading
        self._position_hold_steps = 0  # holding position (not penalized)
        self._flat_steps = 0  # flat position penalty tracker (Phase 2)
        self.avg_cost_price = 0.0
        self._random_initial_position = self.env_config.get('random_initial_position', False) if isinstance(self.env_config, dict) else getattr(self.env_config, 'random_initial_position', False)

        # Inaction penalty config
        self.inaction_penalty_strength = self.config.training.inaction_penalty_strength
        self.inaction_penalty_warmup = self.config.training.inaction_penalty_warmup
        self.inaction_penalty_max = self.config.training.inaction_penalty_max

        # Uncertainty estimation (initialized via set_policy_for_uncertainty)
        self.uncertainty_estimator: Optional['UncertaintyEstimator'] = None
        self.uncertainty_enabled = getattr(self.env_config, 'uncertainty_enabled', True)

        # Reward denominator basis and value (synced on each reset)
        self.reward_denominator_basis = getattr(self.env_config, 'reward_denominator_basis', 'initial_asset')
        self.reward_denominator = max(float(self.initial_balance), 1e-8)
        self._sync_reward_denominator()

    def _sync_reward_denominator(self) -> None:
        """Sync reward denominator from configured basis and current baseline assets."""
        basis = getattr(self.env_config, 'reward_denominator_basis', 'initial_asset')
        if basis not in ('initial_asset', 'initial_balance'):
            basis = 'initial_asset'

        self.reward_denominator_basis = basis
        if basis == 'initial_asset':
            denominator = float(getattr(self, 'initial_asset', 0.0))
        else:
            denominator = float(getattr(self, 'initial_balance', 0.0))

        if denominator <= 0:
            fallback = float(getattr(self, 'initial_balance', 0.0))
            denominator = fallback if fallback > 0 else 1e-8
            print(
                f"[Env] WARNING: Invalid reward denominator ({basis}). "
                f"Fallback to {denominator:.8f}"
            )

        self.reward_denominator = denominator

    def _get_reward_denominator(self) -> float:
        """Get a safe positive denominator for percentage-based reward terms."""
        denominator = float(getattr(self, 'reward_denominator', 0.0))
        if denominator > 0:
            return denominator
        fallback = float(getattr(self, 'initial_balance', 0.0))
        return fallback if fallback > 0 else 1e-8

    def set_policy_for_uncertainty(self, policy, device) -> None:
        """
        Set the policy network for uncertainty estimation.

        This method should be called after creating the environment and agent,
        typically in train_process.py or backtest routes.

        Args:
            policy: The policy network (typically agent.policy_old)
            device: Torch device for inference
        """
        if not self.uncertainty_enabled:
            print("[Env] Uncertainty estimation disabled by config")
            return

        # Create UncertaintyConfig from EnvConfig
        config = UncertaintyConfig(
            enabled=self.uncertainty_enabled,
            perturbation_ratio=getattr(self.env_config, 'uncertainty_perturbation_ratio', 0.02),
            shrink_factor=getattr(self.env_config, 'uncertainty_shrink_factor', 1.0),
            num_perturbations=getattr(self.env_config, 'uncertainty_num_perturbations', 10)
        )

        # Create estimator and inject policy
        self.uncertainty_estimator = UncertaintyEstimator(config, device)
        self.uncertainty_estimator.set_policy(policy)

        print(f"[Env] Uncertainty estimation enabled: "
              f"perturbation={config.perturbation_ratio}, "
              f"shrink_factor={config.shrink_factor}, "
              f"num_perturbations={config.num_perturbations}")

    def _calculate_price_offset(self, df: pd.DataFrame) -> float:
        """
        Calculate the price offset needed to make all price columns non-negative.

        After forward adjustment (前复权), some stocks may have negative historical
        prices. This method finds the minimum price across all price columns and
        returns an offset that will make all prices >= 0.

        Args:
            df: DataFrame with stock data (should be the full raw data)

        Returns:
            Offset value (>= 0). If all prices are non-negative, returns 0.0.
        """
        price_cols = [
            '收盘', '开盘', '最高', '最低',
            'close', 'open', 'high', 'low',
            'boll_ub', 'boll_lb', 'boll_mb',
            'close_30_sma', 'close_60_sma'
        ]

        min_price = float('inf')

        for col in price_cols:
            if col in df.columns:
                col_min = df[col].min()
                if pd.notna(col_min) and col_min < min_price:
                    min_price = col_min

        if min_price < 0:
            # Add small epsilon to ensure strictly positive
            return abs(min_price) + 0.01

        return 0.0

    def _resolve_price_columns(self, columns: List[str]) -> Dict[str, int]:
        """Resolve OHLC column indices by name for robust price access."""
        col_map: Dict[str, int] = {}
        name_candidates = {
            "close": ["\u6536\u76d8", "close"],
            "open": ["\u5f00\u76d8", "open"],
            "high": ["\u6700\u9ad8", "high"],
            "low": ["\u6700\u4f4e", "low"],
            "volume": ["\u6210\u4ea4\u91cf", "volume", "vol"],
        }

        for key, names in name_candidates.items():
            for name in names:
                if name in columns:
                    col_map[key] = columns.index(name)
                    break

        # Fallback to positional indices if any are missing
        if len(col_map) < 4:  # Only OHLC required, volume is optional
            fallback = {"close": 0, "open": 1, "high": 2, "low": 3}
            for key, idx in fallback.items():
                if key not in col_map and idx < len(columns):
                    col_map[key] = idx
            print(
                f"[Env] WARNING: Price column mapping incomplete, fallback to positional indices. "
                f"Resolved={col_map}"
            )

        return col_map

    def _preload_all_stocks(self):
        """Pre-load all stock data into cache for multi-stock training.

        Always loads from raw data and adds technical indicators dynamically.
        This ensures all stocks have exactly the same features regardless of
        whether user selects "raw" or "train" dataset.

        - raw: Uses all data (100%)
        - train: Uses first 80% of data (training portion)
        """
        feature_counts = {}  # Track feature count for each stock
        preprocessor = DataPreprocessor()  # For adding technical indicators
        train_ratio = getattr(self.config, 'train_ratio', 0.8)  # Default 0.8 consistent with config comments

        for code, dataset in self.stock_list:
            # Always load from raw data path for consistent feature engineering
            raw_path = os.path.join(self.config.paths.stock_data_path, f"{code}.csv")

            if os.path.exists(raw_path):
                try:
                    df = read_stock_csv(raw_path)
                    print(f"[Env] Loading {code} from raw data ({len(df)} rows)...")

                    # Store dates before any processing
                    dates = []
                    if 'date' in df.columns:
                        dates = df['date'].astype(str).tolist()
                    elif '日期' in df.columns:
                        dates = df['日期'].astype(str).tolist()
                    else:
                        dates = [f"Step-{i}" for i in range(len(df))]

                    # Always add technical indicators dynamically
                    print(f"[Env] Adding technical indicators to {code}...")
                    df = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)

                    # Multi-timeframe feature fusion (weekly/monthly indicators)
                    if getattr(self.env_config, 'use_multi_timeframe', False):
                        print(f"[Env] Computing multi-timeframe features for {code}...")
                        from data_sources.preprocessor import compute_multi_timeframe_features
                        df = compute_multi_timeframe_features(df, use_multi_timeframe=True)

                    # Drop rows with NaN (warmup period for indicators)
                    initial_rows = len(df)
                    df = df.dropna()
                    dropped_rows = initial_rows - len(df)
                    # Update dates to match
                    if dropped_rows > 0:
                        dates = dates[dropped_rows:]
                    print(f"[Env] Dropped {dropped_rows} warmup rows, {len(df)} rows remaining")

                    # Calculate price offset for stocks with negative prices (from forward adjustment)
                    # Use cache to avoid recalculating on every load
                    offset_cache = get_price_offset_cache()
                    if offset_cache.has(code):
                        price_offset = offset_cache.get(code)
                        print(f"[Env] Using cached price offset for {code}: {price_offset}")
                    else:
                        # Calculate offset based on full data (before train/test split)
                        price_offset = self._calculate_price_offset(df)
                        offset_cache.set(code, price_offset)
                        if price_offset > 0:
                            print(f"[Env] Calculated and cached price offset for {code}: {price_offset}")

                    # Handle different dataset types
                    if dataset == "train":
                        # Train: use first 80% of data
                        split_idx = int(len(df) * train_ratio)
                        df = df.iloc[:split_idx].reset_index(drop=True)
                        dates = dates[:split_idx]
                        print(f"[Env] Using train portion: {len(df)} rows (first {int(train_ratio*100)}%)")

                    elif dataset == "test":
                        # Test: use last 20% of data, with seq_length days of history from train portion
                        split_idx = int(len(df) * train_ratio)

                        # Save seq_length days of history from the end of train portion
                        history_start = max(0, split_idx - self.seq_length)
                        history_df = df.iloc[history_start:split_idx].copy()
                        history_dates = dates[history_start:split_idx]

                        # Test portion: last 20%
                        test_df = df.iloc[split_idx:].reset_index(drop=True)
                        test_dates = dates[split_idx:]

                        # Store in cache with history buffer
                        self.stock_data_cache[code] = {
                            'df': test_df,
                            'dates': test_dates,
                            'history_df': history_df,  # Historical buffer for state reconstruction
                            'history_dates': history_dates,
                            'dataset': dataset,
                            'columns': list(test_df.columns),
                            'price_offset': price_offset  # For negative price handling
                        }
                        feature_counts[code] = test_df.shape[1]
                        print(f"[Env] Loaded stock {code} ({dataset}): {len(test_df)} rows (test), {len(history_df)} rows (history buffer), {test_df.shape[1]} features")
                        print(f"[Env]   History buffer: rows {history_start} to {split_idx-1}")
                        continue  # Skip the generic cache assignment below

                    # Drop non-numeric columns
                    for col in NON_NUMERIC_COLUMNS:
                        if col in df.columns:
                            df = df.drop(columns=[col])

                    self.stock_data_cache[code] = {
                        'df': df,
                        'dates': dates,
                        'dataset': dataset,
                        'columns': list(df.columns),  # Store column names for validation
                        'price_offset': price_offset  # For negative price handling
                    }
                    feature_counts[code] = df.shape[1]
                    print(f"[Env] Loaded stock {code} ({dataset}): {len(df)} rows, {df.shape[1]} features")
                    print(f"[Env]   Columns: {list(df.columns)}")
                except Exception as e:
                    print(f"[Env] WARNING: Failed to load stock {code}: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"[Env] WARNING: Raw stock data not found: {raw_path}")

        if not self.stock_data_cache:
            # 增强错误日志: 诊断数据加载失败原因
            error_msg = "No stock data could be loaded!\n\n"
            error_msg += f"=== Diagnostics ===\n"
            error_msg += f"Stock list requested ({len(self.stock_list)} stocks):\n"
            for code, dataset in self.stock_list:
                raw_path = os.path.join(self.config.paths.stock_data_path, f"{code}.csv")
                exists = os.path.exists(raw_path)
                error_msg += f"  - {code} ({dataset}): {'✓ Found' if exists else '✗ Not found'}\n"
                if exists:
                    size = os.path.getsize(raw_path) if os.path.isfile(raw_path) else 0
                    error_msg += f"    Path: {raw_path} ({size} bytes)\n"
                else:
                    error_msg += f"    Path: {raw_path}\n"
            
            error_msg += f"\nStock data path: {self.config.paths.stock_data_path}\n"
            error_msg += f"Path exists: {os.path.exists(self.config.paths.stock_data_path)}\n"
            
            if os.path.exists(self.config.paths.stock_data_path):
                import glob
                csv_files = glob.glob(os.path.join(self.config.paths.stock_data_path, "*.csv"))
                error_msg += f"Available CSV files in directory: {len(csv_files)}\n"
                if csv_files:
                    error_msg += f"Examples: {', '.join([os.path.basename(f) for f in csv_files[:5]])}\n"
            
            raise ValueError(error_msg)

        # Validate that all stocks have the same feature count
        if len(set(feature_counts.values())) > 1:
            error_msg = "Feature count mismatch between stocks! All stocks must have the same features.\n"
            error_msg += "Feature counts:\n"
            for code, count in feature_counts.items():
                cols = self.stock_data_cache[code]['columns']
                error_msg += f"  - {code}: {count} features ({cols[:5]}...)\n"
            error_msg += "\nPlease re-process (split) all stocks to ensure they have the same technical indicators."
            raise ValueError(error_msg)

    def _switch_to_stock(self, idx: int):
        """Switch to a specific stock by index."""
        if idx < 0 or idx >= len(self.stock_list):
            idx = 0

        code, dataset = self.stock_list[idx]

        if code not in self.stock_data_cache:
            raise ValueError(f"Stock {code} not in cache")

        self.current_stock_idx = idx
        self.current_stock_code = code
        self.current_dataset = dataset

        cache = self.stock_data_cache[code]
        self.df = cache['df']
        self.dates = cache['dates']
        self.end_date = len(self.df) - 1

        # Load history data if available (for test dataset)
        if 'history_df' in cache:
            self.history_df = cache['history_df']
            self.history_dates = cache['history_dates']
        else:
            self.history_df = pd.DataFrame()
            self.history_dates = []

        # Load price offset for negative price handling
        self.current_price_offset = cache.get('price_offset', 0.0)
        self.price_col_map = self._resolve_price_columns(cache.get('columns', list(self.df.columns)))

        # Update observation_space if feature count differs
        self.observation_space = ObservationSpace(
            shape=(self.seq_length, self.df.shape[1] + 6)
        )
    
    def _load_data(self) -> pd.DataFrame:
        """Load and preprocess data from CSV."""
        df = pd.read_csv(self.csv_path)
        
        # Store dates before dropping
        self.dates = []
        if 'date' in df.columns:
            self.dates = df['date'].astype(str).tolist()
        elif '日期' in df.columns:
            self.dates = df['日期'].astype(str).tolist()
        else:
            # Generate dummy dates if missing
            self.dates = [f"Step-{i}" for i in range(len(df))]
        
        # Drop non-numeric columns
        for col in NON_NUMERIC_COLUMNS:
            if col in df.columns:
                df = df.drop(columns=[col])
        return df
    
    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment to initial state.

        In multi-stock mode, randomly selects a stock for this episode.
        If random_init is enabled:
        - Start date is randomly selected
        - Balance is randomized around initial_balance
        - Stock position is randomized

        For test dataset with history buffer, start from position 0 (history
        data will be used to supplement if needed for state reconstruction).

        Returns:
            Tuple of (initial_state, info)
        """
        env_cfg = self.env_config

        # Multi-stock mode: randomly select a stock for this episode
        if len(self.stock_list) > 1:
            new_idx = np.random.randint(0, len(self.stock_list))
            self._switch_to_stock(new_idx)

        # Check if test dataset with history buffer
        has_history = hasattr(self, 'history_df') and not self.history_df.empty

        if env_cfg.random_init:
            if has_history:
                # For test dataset with history buffer, start from 0
                # History data will be used to supplement if needed
                min_start = 0
            else:
                min_start = self.seq_length
            max_start = max(min_start + 1, self.end_date - env_cfg.min_episode_length)
            self.date = np.random.randint(min_start, max_start + 1)

            # Fixed balance and stock (same as non-random)
            self.balance = self.initial_balance
            self.stock_owned = self.initial_stock_owned
        else:
            if has_history:
                # For test dataset, start from position 0
                # History data provides the necessary context
                self.date = 0
            else:
                # Original fixed initialization
                self.date = self.seq_length
            self.balance = self.initial_balance
            self.stock_owned = self.initial_stock_owned

        self.avg_cost_price = 0.0

        # Get initial price (handle edge case when date=0)
        if self.date > 0:
            initial_price = self._get_price_value(self.date - 1, "close")
        else:
            # For test dataset starting at position 0, use first available price
            initial_price = self._get_price_value(0, "close") if self.end_date >= 0 else 0.01
        self.asset = self.balance + self.stock_owned * initial_price

        # 随机初始仓位（训练探索）
        if self._random_initial_position:
            import random
            rand_pct = random.uniform(0.0, 0.8)
            init_close = self._get_price_value(self.date if self.date > 0 else 0, "close")
            if init_close > 0:
                target_value = self.initial_balance * rand_pct
                init_shares = int(target_value / (init_close * (1 + self.transaction_fee)))
                if init_shares > 0:
                    cost = init_shares * init_close * (1 + self.transaction_fee)
                    self.balance = self.initial_balance - cost
                    self.stock_owned = init_shares
                    self.avg_cost_price = init_close * (1 + self.transaction_fee)
                    self.asset = self.balance + self.stock_owned * init_close

        # avg_cost_price: 有初始持仓时保持，无持仓时清零
        if self.stock_owned == 0:
            self.avg_cost_price = 0.0
        elif self.avg_cost_price <= 0:
            self.avg_cost_price = initial_price * (1 + self.transaction_fee)

        self.initial_asset = self.asset  # Store for terminal reward calculation
        self._sync_reward_denominator()

        state = self._get_state(self.date)
        info = {
            "asset": self.asset,
            "initial_asset": self.initial_asset,
            "balance": self.balance,
            "stock_owned": self.stock_owned,
            "start_date": self.date,
            "random_init": env_cfg.random_init,
            "current_stock": self.current_stock_code,     # New: current stock code
            "current_dataset": self.current_dataset,       # New: current dataset type
            "has_history_buffer": has_history              # New: whether history buffer is available
        }

        # Reset trading frequency tracker
        self.recent_trades = []
        self._last_executed_continuous_action = 0.0

        # Reset turnover tracking for default mode frequency penalty
        self._trade_history.clear()
        self._position_entry_step = -1

        # Reset reward history for new episode
        self.portfolio_returns_history = []
        self.market_returns_history = []

        # Reset cumulative differential return tracking
        self.episode_excess_returns = []
        self.episode_peak_asset = self.asset
        self.max_drawdown_pct = 0.0

        # Reset inaction penalty tracking
        self._flat_inaction_steps = 0
        self._position_hold_steps = 0

        # 新增：记录收盘价资产用于差分收益计算（与市场基准保持一致）
        # 使用收盘价计算策略收益，确保与市场基准使用相同的价格类型
        if self.date > 0:
            initial_close = self._get_price_value(self.date - 1, "close")  # 收盘价
        else:
            initial_close = self._get_price_value(0, "close") if self.end_date >= 0 else 0.01
        self.prev_asset_at_close = self.balance + self.stock_owned * initial_close
        self.initial_close_price = initial_close  # 记录初始收盘价用于第一步市场收益计算

        # ========== 虚拟Buy&Hold基准初始化 ==========
        # 假设初始资金全部买入股票，一直持有到episode结束
        # 这样可以直接比较策略资产与Buy&Hold资产的变化
        self.benchmark_shares = self.initial_asset / initial_close  # 虚拟持仓股数（允许分数股）
        self.benchmark_asset = self.initial_asset  # Buy&Hold初始资产
        self.prev_benchmark_asset = self.benchmark_asset  # 用于计算每步变化

        # Phase 2: flat position penalty tracker
        self._flat_steps = 0

        return state, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one trading step with improved reward function.
        
        Reward components:
        1. Normalized return: (asset - prev_asset) / prev_asset * 100
        2. Holding bonus: Small reward for holding (reducing trading frequency)
        3. Transaction penalty: Explicit fee penalty for trades
        4. Risk penalty: Volatility-based penalty
        
        Args:
            action: Trading action 
                   - int (0-20) for discrete mode
                   - float (-1 to 1) for continuous mode
            
        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        # T日开盘成交：使用当前索引的价格执行交易（状态窗口已截止到T-1）
        price_idx = self.date if self.date > 0 else 0
        if len(self.dates) > 0:
            date_idx = min(max(price_idx, 0), len(self.dates) - 1)
        else:
            date_idx = -1
        current_price = self._get_price_value(price_idx, "open")  # Open price
        curr_close = self._get_price_value(price_idx, "close")  # Close price
        prev_asset = self.asset
        punishment = 0
        trade_cost = 0  # Explicit transaction cost tracking
        
        # Track if trade occurred
        prev_stock = self.stock_owned
        prev_balance = self.balance

        # ========== UNCERTAINTY-AWARE ACTION ADJUSTMENT ==========
        # Apply uncertainty estimation to continuous actions before execution
        # This shrinks action magnitude when policy output is uncertain
        original_action = action
        raw_action = float(np.asarray(action).squeeze()) if np.asarray(action).size == 1 else action
        uncertainty = 0.0

        # Detect continuous vs discrete action
        is_continuous = isinstance(action, float) or (isinstance(action, (int, np.integer)) and -1.0 <= action <= 1.0 and action != int(action))

        if is_continuous and self.uncertainty_estimator is not None:
            # Get current state for uncertainty estimation
            current_state = self._get_state(self.date)

            # Estimate uncertainty and adjust action
            uncertainty, adjusted_action = self.uncertainty_estimator.estimate_and_adjust(
                current_state, float(action)
            )
            action = adjusted_action

        if is_continuous or (isinstance(action, float) and -1.0 <= action <= 1.0):
            # Continuous action mode: action in [-1, 1]
            punishment, trade_cost = self._execute_continuous_action(float(action), current_price)
            # For reward calculation, treat as trade if action is far from 0
            action_is_trade = abs(action) > ActionSpaceConfig.HOLD_THRESHOLD  # Expanded hold zone
        else:
            # Discrete action mode: action in [0, 20]
            action = int(action)
            assert 0 <= action < 21, "Invalid action. Action must be in range [0, 20]."
            
            if self.fixed_quantity:
                punishment = self._execute_fixed_action(action, current_price)
            else:
                punishment = self._execute_proportional_action(action, current_price)
            
            # Calculate actual transaction cost incurred
            action_is_trade = (action != 0)
            if action_is_trade:
                if action <= 10:  # Buy
                    shares_bought = self.stock_owned - prev_stock
                    trade_cost = shares_bought * current_price * self.transaction_fee
                else:  # Sell
                    shares_sold = prev_stock - self.stock_owned
                    trade_cost = shares_sold * current_price * self.transaction_fee
        
        # Safeguard: ensure price is positive
        # With price_offset applied in _get_price(), this should rarely trigger
        # If it does, log a warning as it indicates an issue with offset calculation
        if current_price <= 0:
            print(f"WARNING: Price still non-positive after offset! price={current_price}, offset={self.current_price_offset}")
            current_price = 0.01  # Minimum price as last resort
        
        # Update asset value using close price (consistent with benchmark and reward calculation)
        self.asset = self.balance + curr_close * self.stock_owned
        
        # Safeguard: asset should never be negative
        # If balance and stock are both non-negative with positive price, this shouldn't happen
        # But as a last defense, clamp to minimum value
        if self.asset < 0:
            # This indicates a bug - log it but prevent crash
            print(f"WARNING: Negative asset detected! balance={self.balance}, stock={self.stock_owned}, price={current_price}")
            self.asset = max(0, self.balance)  # At minimum, asset = cash balance
        
        # Track inaction for penalty: use actual position change (not raw action)
        # _filter_continuous_action() may suppress the action, so check stock_owned delta
        action_taken = (self.stock_owned != prev_stock)
        invalid_action_intent = bool(action_is_trade and not action_taken)
        if action_taken:  # position changed (buy/sell executed)
            self._flat_inaction_steps = 0
            self._position_hold_steps = 0
        elif self.stock_owned > 0:  # holding position
            self._position_hold_steps += 1
        elif action_is_trade:  # flat and non-hold action had no trade effect
            self._flat_inaction_steps += 1
        else:  # explicit hold while flat
            self._flat_inaction_steps = 0
        
        # ========== COMPOSITE REWARD FUNCTION (Based on Risk-Aware RL Paper) ==========
        # R = w1 * R_ann - w2 * σ_down + w3 * D_ret + w4 * T_ry
        #
        # Components (per paper formulas):
        # 1. R_ann: Annualized return - Formula (2)
        # 2. σ_down: Downside risk - Formula (3) with sliding window
        # 3. D_ret: Differential return - Formula (4)
        # 4. T_ry: Treynor ratio - Formula (5)
        #
        # 获取 reward config
        rc = self.reward_config

        # 公用变量：收盘价资产、reward denominator
        asset_at_close = self.balance + self.stock_owned * curr_close
        reward_denominator = self._get_reward_denominator()
        position_loss_penalty = 0.0
        position_profit_bonus = 0.0
        alpha_lock_bonus = 0.0
        if curr_close <= 0:
            print(
                f"WARNING: Close price non-positive during reward calculation! "
                f"close={curr_close}, offset={self.current_price_offset}, idx={price_idx}"
            )

        if rc.reward_mode == "swing":
            # ===== SWING TRADING REWARD =====
            # 1. Simple PnL change (每步资产变化率)
            pnl_change = 0.0
            if prev_asset > 0:
                pnl_change = (self.asset - prev_asset) / prev_asset * 100  # 百分比
            swing_pnl = np.clip(pnl_change, -10.0, 10.0)

            # 2. Buy&Hold benchmark update and alpha calculation
            self.benchmark_asset = self.benchmark_shares * curr_close

            benchmark_return_pct = 0.0
            if self.prev_benchmark_asset > 0:
                benchmark_return_pct = (
                    (self.benchmark_asset - self.prev_benchmark_asset)
                    / self.prev_benchmark_asset
                    * 100
                )

            strategy_return_pct = 0.0
            if self.prev_asset_at_close > 0:
                strategy_return_pct = (
                    (asset_at_close - self.prev_asset_at_close)
                    / self.prev_asset_at_close
                    * 100
                )

            excess_asset = (
                asset_at_close
                - self.prev_asset_at_close
                - (self.benchmark_asset - self.prev_benchmark_asset)
            )
            excess_pct = excess_asset / reward_denominator * 100
            swing_alpha = np.clip(excess_pct, -10.0, 10.0)

            # 3. Inaction bonus (不交易时给小正奖励，鼓励耐心持有)
            inaction_bonus = 0.0
            if abs(action) < ActionSpaceConfig.HOLD_THRESHOLD:
                inaction_bonus = rc.swing_inaction_bonus

            # 4. Transaction penalty
            transaction_penalty = 0.0
            if trade_cost > 0 and prev_asset > 0:
                fee_percentage = (trade_cost / prev_asset) * 100
                transaction_penalty = fee_percentage * rc.swing_transaction_multiplier
                transaction_penalty = min(rc.swing_transaction_cap, transaction_penalty)

            # 5. Drawdown penalty — only penalize the breach beyond threshold
            drawdown_penalty = 0.0
            if reward_denominator > 0:
                asset_ratio = self.asset / reward_denominator
                if asset_ratio < rc.swing_drawdown_threshold:
                    drawdown_breach = rc.swing_drawdown_threshold - asset_ratio
                    drawdown_penalty = drawdown_breach * rc.swing_drawdown_penalty_scale

            # Step reward = PnL + alpha + inaction - transaction - drawdown - flat_penalty
            flat_penalty = 0.0
            if self.stock_owned == 0 and abs(action) >= ActionSpaceConfig.HOLD_THRESHOLD:
                self._flat_steps += 1
                flat_penalty = rc.swing_flat_penalty_per_step * self._flat_steps
            elif self.stock_owned > 0:
                self._flat_steps = 0

            reward = (
                swing_pnl
                + rc.swing_alpha_weight * swing_alpha
                + inaction_bonus
                - transaction_penalty
                - drawdown_penalty
                - flat_penalty
            )

            # 6. Terminal reward (episode 结束时)
            terminal_reward = 0.0
            terminal_diff_reward = 0.0

            # Advance date
            self.date += 1

            # Check termination
            terminated = self.date >= self.end_date
            truncated = False

            if terminated:
                episode_return = (self.asset - reward_denominator) / reward_denominator * 100
                terminal_reward = rc.swing_terminal_scale * np.tanh(
                    episode_return / rc.swing_terminal_scale
                )
                reward += terminal_reward

                final_excess_asset = self.asset - self.benchmark_asset
                final_excess_pct = final_excess_asset / reward_denominator * 100
                terminal_diff_reward = rc.swing_terminal_alpha_scale * np.tanh(
                    final_excess_pct / rc.swing_terminal_alpha_scale
                )
                reward += terminal_diff_reward

            # Update rolling state before next step
            self.prev_benchmark_asset = self.benchmark_asset
            self.prev_asset_at_close = asset_at_close
            self.episode_excess_returns.append(excess_pct)

            # Swing mode logging (compatible with info dict)
            w1 = 1.0
            w2 = 1.0
            w3 = rc.swing_alpha_weight
            w4 = 0.0

            normalized_return = swing_pnl
            downside_penalty = 0.0
            differential_return = swing_alpha
            treynor_component = 0.0

            invalid_penalty = 0.0
            frequency_penalty = 0.0
            holding_bonus = inaction_bonus
            risk_penalty = drawdown_penalty
            market_log_return = benchmark_return_pct

        else:
            # ===== BASELINE PPO REWARD =====
            # Keep only four bounded terms:
            # absolute return + alpha return - transaction cost - max drawdown.
            # All return-like values are percent log/simple returns compressed
            # with tanh to keep critic targets numerically stable.
            w_return = rc.default_weight_return
            w_alpha = rc.default_weight_differential

            # 1. Absolute strategy return based on close-to-close asset change.
            if self.prev_asset_at_close > 0 and asset_at_close > 0:
                daily_log_return = np.log(asset_at_close / self.prev_asset_at_close) * 100
                self.portfolio_returns_history.append(
                    (asset_at_close - self.prev_asset_at_close) / self.prev_asset_at_close
                )
                normalized_return = rc.default_return_scale * np.tanh(
                    daily_log_return / rc.default_return_scale
                )
            else:
                daily_log_return = 0.0
                self.portfolio_returns_history.append(0.0)
                normalized_return = 0.0
            absolute_return = w_return * normalized_return

            # 2. Market benchmark and alpha return.
            if price_idx > 0:
                prev_close = self._get_price_value(price_idx - 1, "close")
            else:
                prev_close = getattr(self, "initial_close_price", curr_close)

            if prev_close > 0 and curr_close > 0:
                market_return = (curr_close - prev_close) / prev_close
                market_log_return = np.log(curr_close / prev_close) * 100
            else:
                market_return = 0.0
                market_log_return = 0.0
            self.market_returns_history.append(market_return)

            self.benchmark_asset = self.benchmark_shares * curr_close
            benchmark_exposure = float(
                np.clip(getattr(rc, "default_alpha_benchmark_exposure", 0.5), 0.0, 1.0)
            )
            benchmark_asset_change = (
                self.benchmark_asset - self.prev_benchmark_asset
            ) * benchmark_exposure
            excess_asset = (
                asset_at_close - self.prev_asset_at_close - benchmark_asset_change
            )
            excess_pct = excess_asset / reward_denominator * 100
            differential_return = rc.default_diff_scale * np.tanh(
                excess_pct / rc.default_diff_scale
            )
            alpha_return = w_alpha * differential_return
            self.episode_excess_returns.append(excess_pct)

            # 3. Transaction cost penalty.
            transaction_penalty = 0.0
            if trade_cost > 0 and prev_asset > 0:
                fee_percentage = (trade_cost / prev_asset) * 100
                transaction_penalty = fee_percentage * rc.default_transaction_multiplier
                transaction_penalty = min(rc.default_transaction_cap, transaction_penalty)

            # 3b. Auxiliary invalid/no-op action penalty.
            # This only penalizes trade intents that did not change position
            # (e.g. full-position BUY or empty-position SELL). Repeated flat
            # trade no-ops get an escalating bounded term so cash-only SELL
            # collapse cannot harvest down-market benchmark alpha.
            invalid_penalty = 0.0
            flat_noop_penalty = 0.0
            if invalid_action_intent:
                invalid_penalty = self._compute_default_invalid_action_penalty(action)
                if self.stock_owned == 0:
                    flat_noop_penalty = self._compute_default_flat_trade_noop_penalty(action)

            # 4. Max drawdown penalty from the episode peak asset.
            # Penalize only new max-drawdown expansion. Re-penalizing the full
            # current drawdown every step makes episode rewards dominated by a
            # repeated risk term and destabilizes the critic target.
            self.episode_peak_asset = max(
                float(getattr(self, "episode_peak_asset", reward_denominator)),
                float(asset_at_close),
            )
            current_drawdown_pct = 0.0
            if self.episode_peak_asset > 0:
                current_drawdown_pct = max(
                    0.0,
                    (self.episode_peak_asset - asset_at_close) / self.episode_peak_asset * 100,
                )
            previous_max_drawdown_pct = float(getattr(self, "max_drawdown_pct", 0.0))
            self.max_drawdown_pct = max(previous_max_drawdown_pct, current_drawdown_pct)
            drawdown_increase_pct = max(0.0, self.max_drawdown_pct - previous_max_drawdown_pct)
            raw_drawdown_penalty = rc.default_drawdown_penalty_scale * np.tanh(
                drawdown_increase_pct / rc.default_drawdown_penalty_scale
            )
            drawdown_penalty = rc.default_drawdown_weight * raw_drawdown_penalty

            reward = (
                absolute_return
                + alpha_return
                - transaction_penalty
                - drawdown_penalty
                - invalid_penalty
                - flat_noop_penalty
            )

            # 5. Turnover/frequency penalty (low-frequency swing bias).
            # Penalizes excessive trading within a rolling window and
            # selling too quickly after opening a position.
            turnover_penalty = 0.0
            early_exit_penalty = 0.0

            if getattr(rc, "default_turnover_penalty_enabled", True) and action_taken:
                # Track this trade
                self._trade_history.append(self.date)

                # Rolling window frequency check
                window = int(getattr(rc, "default_turnover_window", 20))
                threshold = int(getattr(rc, "default_turnover_threshold", 3))
                cutoff = self.date - window
                recent_trades = sum(1 for t in self._trade_history if t > cutoff)

                if recent_trades > threshold:
                    excess = recent_trades - threshold
                    scale = float(getattr(rc, "default_turnover_penalty_scale", 0.3))
                    cap = float(getattr(rc, "default_turnover_penalty_cap", 1.5))
                    turnover_penalty = min(excess * scale, cap)

                # Minimum holding period check
                min_hold = int(getattr(rc, "default_min_hold_steps", 5))
                if prev_stock > 0 and self.stock_owned < prev_stock:
                    # Selling — check if held long enough
                    if self._position_entry_step >= 0:
                        hold_duration = self.date - self._position_entry_step
                        if hold_duration < min_hold:
                            ratio = 1.0 - (hold_duration / min_hold)
                            early_exit_scale = float(
                                getattr(rc, "default_early_exit_penalty_scale", 0.4)
                            )
                            early_exit_penalty = early_exit_scale * ratio

                # Update position entry tracking
                if self.stock_owned > 0 and prev_stock == 0:
                    # New position opened
                    self._position_entry_step = self.date
                elif self.stock_owned == 0:
                    # Position fully closed
                    self._position_entry_step = -1

            reward -= turnover_penalty
            reward -= early_exit_penalty

            # Compatibility/debug placeholders. They are not part of baseline reward.
            downside_penalty = 0.0
            treynor_component = 0.0
            holding_bonus = 0.0
            flat_penalty = flat_noop_penalty
            terminal_reward = 0.0
            terminal_diff_reward = 0.0
            risk_penalty = drawdown_penalty
            frequency_penalty = 0.0

            # Advance date
            self.date += 1

            # Check termination
            terminated = self.date >= self.end_date
            truncated = False

            self.prev_benchmark_asset = self.benchmark_asset
            self.prev_asset_at_close = asset_at_close
        
        # Inaction penalty is only used by swing mode; baseline PPO handles
        # ineffective trade intents with the bounded invalid/no-op terms above.
        inaction_penalty = 0.0
        if rc.reward_mode == "swing" and action_is_trade and self._flat_inaction_steps > self.inaction_penalty_warmup:
            excess = self._flat_inaction_steps - self.inaction_penalty_warmup
            inaction_penalty = min(
                self.inaction_penalty_strength * math.log(1 + excess),
                self.inaction_penalty_max
            )
            reward -= inaction_penalty
        
        # Get next state
        if terminated:
            next_state = np.zeros((self.seq_length, self.df.shape[1] + 6))
        else:
            next_state = self._get_state(self.date)

        if rc.reward_mode == "swing":
            reward_components_info = {
                "absolute_return": normalized_return + terminal_reward,
                "differential_return": (w3 * differential_return) + terminal_diff_reward,
                "transaction_penalty": -transaction_penalty,
                "drawdown_penalty": -drawdown_penalty,
            }
        else:
            reward_components_info = {
                "absolute_return": absolute_return,
                "differential_return": alpha_return,
                "transaction_penalty": -transaction_penalty,
                "drawdown_penalty": -drawdown_penalty,
                "invalid_penalty": -invalid_penalty,
                "flat_noop_penalty": -flat_noop_penalty,
                "turnover_penalty": -turnover_penalty,
                "early_exit_penalty": -early_exit_penalty,
            }
        
        info = {
            "asset": self.asset,
            "balance": self.balance,
            "stock_owned": self.stock_owned,
            "current_price": current_price,  # Open price (T日开盘价，决策时已知)
            "open_price": current_price,
            "close_price": curr_close,
            "action": action,
            "original_action": original_action,  # Action before uncertainty adjustment
            "uncertainty": uncertainty,  # Uncertainty level [0, 1]
            "reward_denominator": reward_denominator,
            "reward_denominator_basis": self.reward_denominator_basis,
            "reward": reward,
            "reward_components": reward_components_info,
            "date": self.dates[date_idx] if date_idx >= 0 else "Unknown",
            "trade_amount": sum(t['amount'] for t in self.recent_trades) if hasattr(self, 'recent_trades') else 0,
            "flat_steps": self._flat_steps,
            "flat_penalty": flat_penalty,
            "flat_inaction_steps": self._flat_inaction_steps,
            "inaction_penalty": inaction_penalty,
            "invalid_action_intent": invalid_action_intent,
        }

        # 添加收益率预测标签 (辅助任务)
        if self.return_pred_horizons:
            return_targets, return_masks = self._compute_return_targets()
            info['return_targets'] = return_targets
            info['return_masks'] = return_masks

        return next_state, reward, terminated, truncated, info

    def _compute_default_invalid_action_penalty(self, action: Any) -> float:
        """Small capped auxiliary penalty for ineffective trade intents."""
        rc = self.reward_config
        try:
            action_magnitude = abs(float(np.asarray(action).squeeze()))
        except Exception:
            action_magnitude = 1.0
        action_magnitude = float(np.clip(action_magnitude, 0.0, 1.0))
        return min(
            float(getattr(rc, "default_invalid_action_cap", 0.02)),
            float(getattr(rc, "default_invalid_action_penalty", 0.002))
            + float(getattr(rc, "default_invalid_action_scale", 0.018)) * action_magnitude,
        )

    def _compute_default_flat_trade_noop_penalty(self, action: Any) -> float:
        """Escalating bounded penalty for repeated empty-position trade no-ops."""
        rc = self.reward_config
        try:
            action_magnitude = abs(float(np.asarray(action).squeeze()))
        except Exception:
            action_magnitude = 1.0
        action_magnitude = float(np.clip(action_magnitude, 0.0, 1.0))
        warmup = max(0, int(getattr(rc, "default_flat_noop_penalty_warmup", 3)))
        streak = max(0, int(getattr(self, "_flat_inaction_steps", 0)) - warmup)
        if streak <= 0 or action_magnitude <= 0.0:
            return 0.0
        return min(
            float(getattr(rc, "default_flat_noop_penalty_cap", 1.5)),
            float(getattr(rc, "default_flat_noop_penalty_scale", 0.03))
            * streak
            * action_magnitude,
        )
    
    def _execute_fixed_action(self, action: int, current_price: float) -> float:
        """Execute action with fixed quantity trading."""
        punishment = 0
        fixed_quantity = 10000
        is_invalid = False  # Track if action is invalid

        # Prevent division by zero or negative price
        if current_price <= 0:
            is_invalid = True
        elif action == 0:
            pass  # Hold
        elif 1 <= action <= 10:
            # Buy
            if self.balance <= 0:
                is_invalid = True
            else:
                buy_percentage = action * 0.1
                cost_per_share = current_price * (1 + self.transaction_fee)
                max_buyable = int(self.balance / cost_per_share)
                buy_amount = int(fixed_quantity * buy_percentage)
                actual_buy = min(max(0, max_buyable), buy_amount)  # Ensure non-negative

                if actual_buy > 0:
                    actual_cost = current_price * actual_buy * (1 + self.transaction_fee)
                    if actual_cost <= self.balance:
                        self.stock_owned += actual_buy
                        self.balance -= actual_cost
                        # 更新 avg_cost_price（买入时）
                        if self.stock_owned > 0:
                            old_shares = self.stock_owned - actual_buy
                            old_cost = self.avg_cost_price * old_shares
                            new_cost = actual_buy * current_price * (1 + self.transaction_fee)
                            self.avg_cost_price = (old_cost + new_cost) / self.stock_owned
                    else:
                        is_invalid = True
                else:
                    is_invalid = True
        elif 11 <= action <= 20:
            # Sell
            if self.stock_owned <= 0:
                is_invalid = True
            else:
                sell_percentage = (action - 10) * 0.1
                sell_amount = int(fixed_quantity * sell_percentage)
                actual_sell = min(self.stock_owned, max(0, sell_amount))  # Ensure non-negative

                if actual_sell > 0:
                    self.stock_owned -= actual_sell
                    self.balance += current_price * actual_sell * (1 - self.transaction_fee)
                    # 全部卖出时重置 avg_cost_price
                    if self.stock_owned == 0:
                        self.avg_cost_price = 0.0
                else:
                    is_invalid = True

        # Apply capped invalid action penalty
        if is_invalid:
            punishment = 0.0

        return punishment
    
    def _execute_proportional_action(self, action: int, current_price: float) -> float:
        """Execute action with proportional quantity trading."""
        punishment = 0
        is_invalid = False  # Track if action is invalid

        # Prevent division by zero
        if current_price <= 0:
            is_invalid = True
        elif action == 0:
            pass  # Hold
        elif 1 <= action <= 10:
            # Buy
            buy_percentage = action * 0.1
            cost_per_share = current_price * (1 + self.transaction_fee)
            if cost_per_share > 0 and self.balance > 0:
                max_buyable = int(self.balance / cost_per_share)  # Use division not //
                buy_amount = int(max_buyable * buy_percentage)

                # Double-check we won't overspend
                total_cost = buy_amount * cost_per_share
                if total_cost > self.balance:
                    buy_amount = int(self.balance / cost_per_share)
            else:
                buy_amount = 0

            if buy_amount > 0:
                self.stock_owned += buy_amount
                actual_cost = current_price * buy_amount * (1 + self.transaction_fee)
                self.balance -= actual_cost
                # 更新 avg_cost_price（买入时）
                if self.stock_owned > 0:
                    old_shares = self.stock_owned - buy_amount
                    old_cost = self.avg_cost_price * old_shares
                    new_cost = buy_amount * current_price * (1 + self.transaction_fee)
                    self.avg_cost_price = (old_cost + new_cost) / self.stock_owned
                # Ensure balance never goes negative
                if self.balance < 0:
                    self.balance = 0
            else:
                is_invalid = True
        elif 11 <= action <= 20:
            # Sell
            sell_percentage = (action - 10) * 0.1
            sell_amount = int(self.stock_owned * sell_percentage)

            if sell_amount > 0:
                self.stock_owned -= sell_amount
                self.balance += current_price * sell_amount * (1 - self.transaction_fee)
                # 全部卖出时重置 avg_cost_price
                if self.stock_owned == 0:
                    self.avg_cost_price = 0.0
            else:
                is_invalid = True

        # Apply capped invalid action penalty
        if is_invalid:
            punishment = 0.0

        return punishment

    def _filter_continuous_action(self, action: float) -> float:
        """
        Suppress noisy action oscillations before trade execution.

        Rules:
        1. Ignore tiny same-direction changes.
        2. Ignore weak direction flips.
        """
        last_action = float(getattr(self, "_last_executed_continuous_action", 0.0))
        if abs(last_action) < ActionSpaceConfig.HOLD_THRESHOLD:
            return action

        # Same direction but change too small -> hold.
        if last_action * action > 0:
            if abs(action - last_action) < ActionSpaceConfig.MIN_EFFECTIVE_DELTA:
                return 0.0

        # Direction flip but not strong enough -> hold.
        if last_action * action < 0:
            if abs(action) < ActionSpaceConfig.MIN_REVERSAL_ACTION:
                return 0.0

        return action
    
    def _execute_continuous_action(self, action: float, current_price: float) -> Tuple[float, float]:
        """
        Execute continuous action.

        Args:
            action: Float in [-1, 1] where:
                   -1 = sell 100% of holdings
                    0 = hold
                   +1 = buy with 100% of available cash
            current_price: Current stock price

        Returns:
            Tuple of (punishment, trade_cost)
        """
        punishment = 0.0
        trade_cost = 0.0

        # Clamp action to valid range
        action = max(-1.0, min(1.0, action))
        action = self._filter_continuous_action(action)

        # Dead zone: actions near zero are treated as hold
        if abs(action) < ActionSpaceConfig.HOLD_THRESHOLD:
            return punishment, trade_cost

        # Prevent division by zero
        if current_price <= 0:
            # Fixed penalty for invalid price (rare edge case)
            punishment = 0.0
            return punishment, trade_cost

        if action > 0:
            # BUY: action > 0 means buy with action% of available cash
            buy_percentage = action  # 0 to 1
            cost_per_share = current_price * (1 + self.transaction_fee)

            if cost_per_share > 0 and self.balance > 0:
                max_buyable = int(self.balance / cost_per_share)
                # Use round() instead of int() to fix edge case where max_buyable=1 and pct<1
                buy_amount = round(max_buyable * buy_percentage)
                # Ensure at least 1 share if model wants to buy and has enough cash
                if buy_amount == 0 and max_buyable >= 1 and buy_percentage > ActionSpaceConfig.HOLD_THRESHOLD:
                    buy_amount = 1

                # Double-check we won't overspend
                total_cost = buy_amount * cost_per_share
                if total_cost > self.balance:
                    buy_amount = int(self.balance / cost_per_share)

                if buy_amount > 0:
                    actual_cost = current_price * buy_amount * (1 + self.transaction_fee)
                    trade_cost = buy_amount * current_price * self.transaction_fee
                    self.stock_owned += buy_amount
                    self.balance -= actual_cost
                    # 更新 avg_cost_price（买入时）
                    if self.stock_owned > 0:
                        old_shares = self.stock_owned - buy_amount
                        old_cost = getattr(self, "avg_cost_price", 0.0) * old_shares
                        new_cost = buy_amount * current_price * (1 + self.transaction_fee)
                        self.avg_cost_price = (old_cost + new_cost) / self.stock_owned
                    self._last_executed_continuous_action = action

                    if hasattr(self, 'recent_trades'):
                        self.recent_trades.append({
                            'type': 'buy',
                            'amount': buy_amount,
                            'price': current_price,
                            'cost': actual_cost
                        })

                    # Ensure balance never goes negative
                    if self.balance < 0:
                        self.balance = 0
                else:
                    # === GRADIENT-FRIENDLY PENALTY: Buy with no affordable shares ===
                    punishment = -self.reward_config.swing_invalid_buy_scale * action
            else:
                # === GRADIENT-FRIENDLY PENALTY: No cash available ===
                punishment = -self.reward_config.swing_invalid_buy_scale * action

        else:  # action < 0
            # SELL: action < 0 means sell |action|% of holdings
            sell_percentage = abs(action)  # 0 to 1

            if self.stock_owned > 0:
                # Use round() instead of int() for consistency with buy logic
                sell_amount = round(self.stock_owned * sell_percentage)
                # Ensure at least 1 share if model wants to sell and has holdings
                if sell_amount == 0 and self.stock_owned >= 1 and sell_percentage > ActionSpaceConfig.HOLD_THRESHOLD:
                    sell_amount = 1

                if sell_amount > 0:
                    trade_cost = sell_amount * current_price * self.transaction_fee
                    self.stock_owned -= sell_amount
                    self.balance += current_price * sell_amount * (1 - self.transaction_fee)
                    # 全部卖出时重置 avg_cost_price
                    if self.stock_owned == 0:
                        self.avg_cost_price = 0.0
                    self._last_executed_continuous_action = action

                    if hasattr(self, 'recent_trades'):
                        self.recent_trades.append({
                            'type': 'sell',
                            'amount': sell_amount,
                            'price': current_price,
                            'revenue': current_price * sell_amount * (1 - self.transaction_fee)
                        })
                else:
                    # === GRADIENT-FRIENDLY PENALTY: Sell amount too small ===
                    punishment = -self.reward_config.swing_invalid_sell_scale * abs(action)
            else:
                # === GRADIENT-FRIENDLY PENALTY: No stock to sell ===
                punishment = -self.reward_config.swing_invalid_sell_scale * abs(action)

        return punishment, trade_cost

    def _get_state(self, n: int) -> np.ndarray:
        """
        Get normalized state using centralized StateNormalizer.

        Uses the unified scaling configuration from core.state_space
        to ensure consistency with backtesting and prediction.

        Automatically supplements historical data from history_df when
        the current dataset doesn't have enough preceding data (e.g., when
        backtesting test dataset starting from early positions).

        Now includes opening gap feature as the last column.

        Args:
            n: Current date index

        Returns:
            Normalized state array with shape (seq_length, num_features + 6)
        """
        def get_data_with_fallback(n: int, seq_len: int):
            """Try to get seq_length days of data, supplement from history if needed.

            Args:
                n: Current date index
                seq_len: Required sequence length

            Returns:
                (DataFrame, effective_start): Combined data and effective start index
            """
            total_df = self.df

            # Try to get seq_length days of data from df
            start_idx = n - seq_len

            if start_idx >= 0:
                # Normal case: df has enough data
                return total_df.iloc[start_idx:n].copy(), start_idx

            # Need to supplement from history data
            need_from_history = -start_idx  # Days needed from history
            history_len = len(self.history_df) if hasattr(self, 'history_df') and not self.history_df.empty else 0

            if history_len > 0 and need_from_history <= history_len:
                # Get needed days from the end of history_df
                history_part = self.history_df.iloc[-need_from_history:].copy()
                # Get remaining days from the start of df
                normal_part = total_df.iloc[:n].copy()
                # Combine data
                combined_df = pd.concat([history_part, normal_part], ignore_index=True)
                return combined_df, -need_from_history

            # If history data is also insufficient (e.g., stock just listed)
            # Return available data from the start of df
            if start_idx < 0:
                return total_df.iloc[:n].copy(), start_idx

            return total_df.iloc[start_idx:n].copy(), start_idx

        # Get data with automatic fallback
        state_df, effective_start = get_data_with_fallback(n, self.seq_length)

        # Check if data is sufficient
        actual_len = len(state_df)
        if actual_len < self.seq_length:
            # Data insufficient (e.g., stock just listed)
            # Pad with the first row
            if actual_len > 0:
                first_row = state_df.iloc[0:1]
                padding_needed = self.seq_length - actual_len
                padding = pd.concat([first_row] * padding_needed, ignore_index=True)
                state_df = pd.concat([padding, state_df], ignore_index=True)

        # Use centralized normalizer
        normalizer = get_state_normalizer()

        # Set price offset for stocks with negative prices (from forward adjustment)
        normalizer.set_price_offset(self.current_price_offset)

        # Calculate opening gap feature using shared utility function
        # Skip gap if disabled (e.g. model trained without gap)
        if getattr(self, '_disable_gap', False):
            gap = None
        else:
            gap = calculate_gap(
                self.df,
                n,
                price_offset=self.current_price_offset
            )

        curr_price = self._get_price_value(n, "close")
        return normalizer.normalize_with_account(
            state_df,
            self.stock_owned,
            self.balance,
            gap=gap,
            avg_cost_price=self.avg_cost_price,
            current_price=curr_price,
            asset=self.asset
        )

    def get_state(self, n: int) -> np.ndarray:
        """
        Public method to get normalized state.

        This method is exposed for use by validation API and other components
        that need to prepare states without running the full environment.

        Args:
            n: Current date index in the dataset

        Returns:
            Normalized state array with shape (seq_length, num_features + 2)
        """
        return self._get_state(n)

    def get_data(self) -> pd.DataFrame:
        """
        Get the preprocessed DataFrame with all technical indicators.

        Returns:
            DataFrame with stock data and technical indicators
        """
        return self.df

    def get_dates(self) -> list:
        """
        Get the list of dates corresponding to each row in the dataset.

        Returns:
            List of date strings
        """
        return self.dates

    def get_price_offset(self) -> float:
        """
        Get the price offset for stocks with negative prices.

        Returns:
            Price offset value
        """
        return self.current_price_offset

    def inject_realtime_data(self, df: pd.DataFrame) -> None:
        """
        注入外部实时数据替换当前环境数据（用于实时预测）。

        此方法用于将从AKShare实时获取的数据注入到环境中，
        替换原有的本地CSV数据，以便进行基于最新行情的预测。

        Args:
            df: 包含技术指标的DataFrame（已处理过，无NaN）

        Note:
            - DataFrame应已包含技术指标
            - 非数值列应已被删除
            - 调用此方法后，环境将使用注入的数据进行状态计算
        """
        code = self.current_stock_code

        # 提取日期（如果有的话）
        dates = []
        date_col = None
        for col in ['日期', 'date', 'Date']:
            if col in df.columns:
                date_col = col
                break

        if date_col:
            dates = df[date_col].astype(str).tolist()
            # 删除日期列（如果存在）
            df = df.drop(columns=[date_col])
        else:
            dates = [f"Step-{i}" for i in range(len(df))]

        # 删除其他非数值列
        for col in ['股票代码', 'code']:
            if col in df.columns:
                df = df.drop(columns=[col])

        # 计算价格偏移量（处理前复权导致的负价格）
        price_offset = self._calculate_price_offset(df)

        # 更新缓存
        self.stock_data_cache[code] = {
            'df': df,
            'dates': dates,
            'dataset': 'realtime',
            'columns': list(df.columns),
            'price_offset': price_offset
        }

        # 更新当前环境状态
        self.df = df
        self.dates = dates
        self.end_date = len(df) - 1
        self.current_price_offset = price_offset
        self.price_col_map = self._resolve_price_columns(list(df.columns))

        # 更新观察空间
        self.observation_space = ObservationSpace(
            shape=(self.seq_length, df.shape[1] + 6)
        )

        print(f"[Env] 已注入实时数据: {len(df)} 行, {df.shape[1]} 特征, price_offset={price_offset}")
    
    def _calculate_beta(self) -> float:
        """
        Calculate portfolio beta using rolling window.
        
        Formula: β_p = Cov(R_p, R_m) / Var(R_m)
        
        Returns:
            Portfolio beta (default 1.0 if insufficient data)
        """
        if len(self.portfolio_returns_history) < self.reward_window:
            return 1.0  # Default beta when insufficient history
        
        # Get recent returns
        p_returns = np.array(self.portfolio_returns_history[-self.reward_window:])
        m_returns = np.array(self.market_returns_history[-self.reward_window:])
        
        # Calculate variance of market returns
        market_variance = np.var(m_returns)
        if market_variance < 1e-10:  # Avoid division by near-zero
            return 1.0
        
        # Calculate covariance
        covariance = np.cov(p_returns, m_returns)[0, 1]
        
        # Beta
        beta = covariance / market_variance
        
        # Clamp beta to reasonable range [0.3, 3.0] as per paper
        beta = max(0.3, min(3.0, beta))
        
        return beta
    
    def _calculate_downside_risk(self) -> float:
        """
        Calculate downside risk using paper formula (3).

        σ_down = sqrt(1/T * Σ max(0, -R_t)^2) / scale

        简化版本：直接使用简单收益率，无 tanh 压缩和 clamp。

        Returns:
            Scaled downside deviation
        """
        if len(self.portfolio_returns_history) < 2:
            return 0.0

        # 使用滑动窗口
        window_size = min(self.reward_window, len(self.portfolio_returns_history))
        recent_returns = self.portfolio_returns_history[-window_size:]

        # 直接使用简单收益率（百分比形式）
        # portfolio_returns_history 存储的是简单收益率 (asset_t - asset_{t-1}) / asset_{t-1}
        squared_negatives = []
        for r in recent_returns:
            r_pct = r * 100  # 转为百分比 (如 -0.02 → -2%)
            if r_pct < 0:
                squared_negatives.append(r_pct ** 2)
            else:
                squared_negatives.append(0.0)

        if not squared_negatives or sum(squared_negatives) == 0:
            return 0.0

        # Formula (3): sqrt(1/T * Σ max(0, -R_t)4ef6ffb8^2)
        mean_squared = sum(squared_negatives) / len(squared_negatives)
        downside_risk = mean_squared ** 0.5

        # 单一缩放因子（可调参数）
        DOWNSIDE_SCALE = 2.0  # 调整这个值来控制惩罚强度

        return downside_risk / DOWNSIDE_SCALE

    def _compute_return_targets(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算收益率分类标签 (辅助任务)

        对于每个horizon h，使用 abs(h) 计算对数收益率：
        log_return = log(P_{t+abs(h)} / P_t)

        标签规则：
        h > 0: label_h = 1 if log_return >= log(1 + threshold_return) else 0
        h < 0: label_h = 1 if log_return <= log(1 - threshold_return) else 0

        如果未来数据不可用（如episode末尾），则mask为0。

        Returns:
            Tuple of (targets, masks):
                - targets: 各horizon的分类标签 [num_horizons]
                - masks: 有效性掩码，1=有效，0=无效 [num_horizons]
        """
        if not self.return_pred_horizons:
            # 未启用收益率预测
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        # 获取当前价格（使用收盘价）
        # Backtest mode should use current date index so the last day is tradable.
        if hasattr(self, 'backtest_mode') and self.backtest_mode:
            price_idx = self.date
        else:
            price_idx = self.date - 1 if self.date > 0 else 0
        current_close = self._get_price_value(price_idx, "close")

        threshold = min(max(float(self.return_pred_threshold), 0.0), 0.95)

        if self.return_pred_target_mode == "pivot_event_triclass":
            cache_key = (
                id(self.df),
                len(self.df),
                tuple(int(h) for h in self.return_pred_horizons),
                threshold,
                self.return_pred_pivot_event_tolerance,
                self.return_pred_pivot_event_radius,
                self.return_pred_pivot_event_merge_gap,
                self.return_pred_pivot_event_lookback,
            )
            cache = getattr(self, "_return_pred_pivot_cache", None)
            if not cache or cache.get("key") != cache_key:
                close_col_idx = self.price_col_map.get("close")
                if close_col_idx is None:
                    return np.zeros((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32)
                closes = pd.to_numeric(
                    self.df.iloc[:, close_col_idx],
                    errors="coerce",
                ).to_numpy(dtype=np.float64)
                if self.current_price_offset > 0:
                    closes = closes + float(self.current_price_offset)
                targets_series, masks_series = compute_pivot_event_triclass_series(
                    closes,
                    self.return_pred_horizons,
                    threshold_return=threshold,
                    pivot_tolerance=self.return_pred_pivot_event_tolerance,
                    event_radius=self.return_pred_pivot_event_radius,
                    event_merge_gap=self.return_pred_pivot_event_merge_gap,
                    lookback=self.return_pred_pivot_event_lookback,
                )
                cache = {
                    "key": cache_key,
                    "targets": targets_series,
                    "masks": masks_series,
                }
                self._return_pred_pivot_cache = cache
            if price_idx < 0 or price_idx >= len(cache["targets"]):
                return np.zeros((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32)
            return cache["targets"][price_idx].copy(), cache["masks"][price_idx].copy()

        if self.return_pred_target_mode in {"event_triclass", "threshold_triclass"}:
            targets = np.zeros((3,), dtype=np.float32)
            masks = np.zeros((3,), dtype=np.float32)
            if current_close <= 0.0:
                return targets, masks
            positive_horizons = [int(h) for h in self.return_pred_horizons if int(h) > 0]
            horizon = positive_horizons[0] if positive_horizons else (
                abs(int(self.return_pred_horizons[0])) if self.return_pred_horizons else 0
            )
            future_idx = price_idx + horizon
            if horizon > 0 and future_idx < len(self.df):
                future_close = self._get_price_value(future_idx, "close")
                if future_close > 0:
                    log_return = np.log(future_close / current_close)
                    log_up_threshold = np.log(1.0 + threshold)
                    log_down_threshold = np.log(1.0 - threshold)
                    if log_return <= log_down_threshold:
                        targets[0] = 1.0
                    elif log_return >= log_up_threshold:
                        targets[2] = 1.0
                    else:
                        targets[1] = 1.0
                    masks[:] = 1.0
            return targets, masks

        if self.return_pred_target_mode == "direction_value":
            targets = np.zeros((1,), dtype=np.float32)
            masks = np.zeros((1,), dtype=np.float32)
            if current_close <= 0.0:
                return targets, masks
            horizon = abs(int(self.return_pred_horizons[0])) if self.return_pred_horizons else 0
            future_idx = price_idx + horizon
            if horizon > 0 and future_idx < len(self.df):
                future_close = self._get_price_value(future_idx, "close")
                if future_close > 0:
                    log_return = np.log(future_close / current_close)
                    targets[0] = np.tanh(log_return / self.return_pred_direction_value_scale)
                    masks[0] = 1.0
            return targets, masks

        if self.return_pred_target_mode == "large_trend_binary":
            targets = np.zeros((1,), dtype=np.float32)
            masks = np.zeros((1,), dtype=np.float32)
            if current_close <= 0.0:
                return targets, masks
            positive_horizons = [int(h) for h in self.return_pred_horizons if int(h) > 0]
            horizon = positive_horizons[0] if positive_horizons else (
                abs(int(self.return_pred_horizons[0])) if self.return_pred_horizons else 0
            )
            future_idx = price_idx + horizon
            if horizon > 0 and future_idx < len(self.df):
                future_close = self._get_price_value(future_idx, "close")
                if future_close > 0:
                    log_return = np.log(future_close / current_close)
                    if log_return >= np.log(1.0 + threshold):
                        targets[0] = 1.0
                        masks[0] = 1.0
                    elif log_return <= np.log(1.0 - threshold):
                        targets[0] = 0.0
                        masks[0] = 1.0
            return targets, masks

        targets = []
        masks = []
        log_up_threshold = np.log(1.0 + threshold)
        log_down_threshold = np.log(1.0 - threshold)

        for h in self.return_pred_horizons:
            horizon = abs(int(h))
            if horizon <= 0:
                targets.append(0.0)
                masks.append(0.0)
                continue
            future_idx = price_idx + horizon
            if future_idx < len(self.df) and current_close > 0:
                future_close = self._get_price_value(future_idx, "close")
                if future_close > 0:
                    # 对数收益率
                    log_return = np.log(future_close / current_close)
                    if int(h) < 0:
                        label = 1.0 if log_return <= log_down_threshold else 0.0
                    else:
                        label = 1.0 if log_return >= log_up_threshold else 0.0
                    targets.append(label)
                    masks.append(1.0)
                else:
                    targets.append(0.0)
                    masks.append(0.0)
            else:
                # 未来数据不可用
                targets.append(0.0)
                masks.append(0.0)

        return np.array(targets, dtype=np.float32), np.array(masks, dtype=np.float32)

    def _get_price_value(self, n: int, kind: str) -> float:
        """Get a single OHLC price value with offset applied.

        For 'volume', returns 0 if the column is not available (volume is optional).
        """
        if n < 0:
            n = 0
        if n >= len(self.df):
            n = len(self.df) - 1

        idx = self.price_col_map.get(kind)
        if idx is None:
            # Volume is optional - return 0 if not available
            if kind == "volume":
                return 0.0
            raise KeyError(f"Price column not resolved for kind={kind}")

        value = float(self.df.iloc[n, idx])
        if self.current_price_offset > 0 and kind != "volume":  # Don't apply offset to volume
            value += self.current_price_offset
        return value

    def _get_price(self, n: int) -> np.ndarray:
        """Get full row data with price offset applied to OHLC columns."""
        if n < 0:
            n = 0
        if n >= len(self.df):
            n = len(self.df) - 1

        row = self.df.iloc[n].to_numpy().copy()

        if self.current_price_offset > 0:
            for key in ("close", "open", "high", "low"):
                idx = self.price_col_map.get(key)
                if idx is not None and idx < len(row):
                    row[idx] += self.current_price_offset

        return row
    
    def render(self) -> None:
        """Render environment state (for debugging)."""
        print(f"Date: {self.date}")
        print(f"Balance: {self.balance:.2f}")
        print(f"Stock Owned: {self.stock_owned}")
        print(f"Asset: {self.asset:.2f}")
    
    def close(self) -> None:
        """Clean up environment resources."""
        pass

    # ==================== 回测支持扩展 ====================

    def set_backtest_range(self, start_idx: int, end_idx: int):
        """
        设置回测范围（替代 reset() 用于回测）。

        Args:
            start_idx: 起始索引（已考虑 seq_length）
            end_idx: 结束索引
        """
        self.backtest_mode = True
        self.backtest_start = start_idx
        self.backtest_end = end_idx
        self.backtest_current = start_idx

        # 重置账户状态
        self.balance = self.initial_balance
        self.stock_owned = self.initial_stock_owned or 0
        self.avg_cost_price = 0.0

        # 计算初始资产
        if start_idx > 0:
            initial_price = self._get_price_value(start_idx - 1, "close")
        else:
            initial_price = self._get_price_value(0, "close")
        self.asset = self.balance + self.stock_owned * initial_price
        if self.stock_owned > 0:
            self.avg_cost_price = initial_price * (1 + self.transaction_fee)
        self.initial_asset = self.asset
        self.max_total_asset = self.asset
        self.min_total_asset = self.asset
        self._sync_reward_denominator()

        # 重置交易频率追踪
        self.recent_trades = []
        self._last_executed_continuous_action = 0.0

        # 重置收益历史
        self.portfolio_returns_history = []
        self.market_returns_history = []
        self.episode_excess_returns = []
        self.episode_peak_asset = self.asset
        self.max_drawdown_pct = 0.0

        # 初始化Buy&Hold基准
        initial_close = self._get_price_value(start_idx - 1, "close") if start_idx > 0 else self._get_price_value(0, "close")
        self.benchmark_shares = self.initial_asset / initial_close
        self.benchmark_asset = self.initial_asset
        self.prev_benchmark_asset = self.benchmark_asset
        self.prev_asset_at_close = self.asset
        self.initial_close_price = initial_close

    def reset_for_backtest(self, index: int) -> np.ndarray:
        """
        回测专用 reset：跳到指定索引开始。

        Args:
            index: 起始索引

        Returns:
            归一化状态
        """
        self.date = index
        self.balance = self.initial_balance
        self.stock_owned = self.initial_stock_owned or 0
        self.avg_cost_price = 0.0

        # 重置收益相关变量
        self.recent_trades = []
        self._last_executed_continuous_action = 0.0
        self.portfolio_returns_history = []
        self.market_returns_history = []
        self.episode_excess_returns = []
        self.max_drawdown_pct = 0.0
        self._flat_steps = 0  # Reset flat position tracker

        # 初始化Buy&Hold基准
        initial_price = self._get_price_value(index - 1, "close") if index > 0 else self._get_price_value(0, "close")
        self.asset = self.balance + self.stock_owned * initial_price
        if self.stock_owned > 0:
            self.avg_cost_price = initial_price * (1 + self.transaction_fee)
        self.initial_asset = self.asset
        self.episode_peak_asset = self.asset
        self._sync_reward_denominator()
        self.benchmark_shares = self.initial_asset / initial_price
        self.benchmark_asset = self.initial_asset
        self.prev_benchmark_asset = self.benchmark_asset
        self.prev_asset_at_close = self.asset
        self.initial_close_price = initial_price

        return self._get_state(index)

    def step_for_backtest(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        回测专用 step：支持指定范围。

        Returns:
            (next_state, reward, terminated, truncated, info)
        """
        # 保存当前回测进度
        if hasattr(self, 'backtest_mode') and self.backtest_mode:
            self.backtest_current = self.date

        next_state, reward, terminated, truncated, info = self.step(action)

        # 检查是否到达回测终点
        if hasattr(self, 'backtest_mode') and self.backtest_mode:
            # 强制回测范围内不终止，范围外终止
            terminated = self.date > self.backtest_end

        return next_state, reward, terminated, truncated, info

    def get_backtest_progress(self) -> dict:
        """获取回测进度信息"""
        if not hasattr(self, 'backtest_mode') or not self.backtest_mode:
            return {'current': 0, 'total': 0, 'percent': 0.0}

        current = self.backtest_current if hasattr(self, 'backtest_current') else self.date
        total = self.backtest_end - self.backtest_start + 1 if hasattr(self, 'backtest_end') else 1
        percent = (current - self.backtest_start) / max(1, total) * 100 if total > 0 else 100.0

        return {
            'current': current,
            'start': self.backtest_start,
            'end': self.backtest_end,
            'total': total,
            'percent': percent
        }

    def expects_account_features(self) -> bool:
        """检查环境是否附加账户特征"""
        # SingleStockDayEnv 始终附加 stock_owned 和 balance
        return True


class ActionSpace:
    """Simple discrete action space (Gymnasium-compatible interface)."""
    
    def __init__(self, n: int):
        self.n = n
        self.shape = (n,)
    
    def sample(self) -> int:
        return np.random.randint(0, self.n)
    
    def contains(self, x: int) -> bool:
        return 0 <= x < self.n


class ObservationSpace:
    """Simple observation space (Gymnasium-compatible interface)."""
    
    def __init__(self, shape: Tuple[int, ...]):
        self.shape = shape
    
    def contains(self, x: np.ndarray) -> bool:
        return x.shape == self.shape


if __name__ == "__main__":
    # Test environment
    from ..core.config import SystemConfig
    
    config = SystemConfig()
    config.train_mode = True
    
    try:
        env = SingleStockDayEnv(config)
        state, info = env.reset()
        
        print(f"Initial State Shape: {state.shape}")
        print(f"Initial Info: {info}")
        
        # Run a few steps
        for step in range(10):
            action = env.action_space.sample()
            next_state, reward, done, truncated, info = env.step(action)
            
            print(f"Step {step}: Action={action}, Reward={reward:.2f}, Done={done}")
            print(f"  Info: {info}")
            
            if done:
                break
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure training data exists in the database directory.")
