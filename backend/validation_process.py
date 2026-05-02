"""
Standalone LLM validation prediction script that runs as a separate process.
This allows validation to continue even if the web server restarts.
Supports checkpoint resume for long-running validations.

Features:
- Independent subprocess execution (survives server restart)
- Complete data persistence for chart rendering
- Checkpoint-based recovery
- Real-time state updates for WebSocket polling
- Records only predicted actions without executing trades
- Compares predicted actions vs actual returns at each step
- Final comparison: strategy returns vs buy-and-hold returns
"""

import os
import sys
import json
import time
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
from json import JSONEncoder

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class NumpyEncoder(JSONEncoder):
    """处理numpy类型的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


from core.config import SystemConfig, EnvConfig, LLMConfig
from core.state_space import get_state_normalizer, ActionSpaceConfig
from core.price_offset_cache import get_price_offset_cache, calculate_price_offset
from data_sources.preprocessor import load_stock_data
from agents.llm_agent import LLMAgent
from agents.llm.client import CancelledException
from agents.llm.prompt_builder import IndexMarketData
from backtest.llm_data_saver import get_llm_data_saver


# State directory for validation checkpoints - use absolute paths based on script location
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
STATE_DIR = SCRIPT_DIR / "backtest_state" / "validation"
VALIDATION_DATA_DIR = SCRIPT_DIR / "validation_data"


def update_state(session_id: str, state: dict) -> bool:
    """Update validation state file.

    Directly writes to target file to avoid Windows file locking issues.
    Uses NumpyEncoder to handle numpy types.

    Args:
        session_id: Unique session identifier
        state: State dictionary to save

    Returns:
        True if write succeeded, False otherwise
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"

    try:
        # Preserve existing fields from file if it exists
        if state_file.exists():
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    existing_state = json.load(f)
                if existing_state.get('stop_requested'):
                    state['stop_requested'] = True
                for field in ('stop_requested_at', 'stop_requested_source', 'stop_requested_by'):
                    if field in existing_state:
                        state[field] = existing_state.get(field)
                if existing_state.get('created_at'):
                    state['created_at'] = existing_state['created_at']
            except (json.JSONDecodeError, Exception):
                # 文件损坏或无法读取，忽略并使用新状态
                # 清理损坏的文件以避免后续问题
                try:
                    state_file.unlink()
                except Exception:
                    pass

        state['last_updated'] = datetime.now().isoformat()

        # 原子写入，避免并发读取时看到半写入文件
        temp_file = state_file.with_name(
            f"{state_file.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
        )
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
            temp_file.replace(state_file)
        finally:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass

        return True

    except Exception as e:
        print(f"[{session_id}] Error saving state: {e}")
        return False


def load_state(session_id: str) -> Optional[dict]:
    """Load validation state from file."""
    state_file = STATE_DIR / f"{session_id}.json"
    if state_file.exists():
        try:
            with open(state_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"[{session_id}] WARNING: State file corrupted, skipping")
            return None
        except Exception:
            return None
    return None


def check_stop_requested(session_id: str) -> bool:
    """
    Check if stop was requested.

    Checks both cancel_requested and stop_requested flags for safety.
    This ensures that cancellation works regardless of which flag is set:
    - cancel_requested: Set by cancel_session() in the main process
    - stop_requested: Set by API for subprocess mode

    Args:
        session_id: The session identifier

    Returns:
        True if stop is requested, False otherwise
    """
    state = load_state(session_id)
    if state:
        # Check both flags for safety - either one indicates cancellation
        if state.get('cancel_requested'):
            return True
        if state.get('stop_requested'):
            return True
    return False


def load_index_data(symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """
    Load index data using AKShare.

    Args:
        symbol: Index symbol (sh000001, sz399006, sh000300)
        start_date: Start date YYYYMMDD
        end_date: End date YYYYMMDD

    Returns:
        DataFrame with OHLCV data or None if failed
    """
    try:
        import akshare as ak
        df = ak.stock_zh_index_daily(symbol=symbol)
        if df is not None and not df.empty:
            # Filter by date range
            df['date'] = pd.to_datetime(df['date'])
            df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
            # Keep positional index aligned with iloc usage in prompt builder.
            df = df.sort_values('date').reset_index(drop=True)
            return df
    except Exception as e:
        print(f"[INDEX] Failed to load index {symbol}: {e}")
    return None


def calculate_index_indicators(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Calculate technical indicators for index data.

    Args:
        df: DataFrame with OHLCV data

    Returns:
        Dict mapping indicator names to value arrays
    """
    indicators = {}
    close = df['close'].values

    # SMA calculations
    for period in [5, 10, 20]:
        sma = pd.Series(close).rolling(window=period, min_periods=1).mean().values
        indicators[f'close_{period}_sma'] = sma

    # RSI (14-day)
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-10)
    indicators['rsi'] = (100 - (100 / (rs + 1))).values

    # MACD (12, 26, 9)
    ema_12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    ema_26 = pd.Series(close).ewm(span=26, adjust=False).mean().values
    indicators['macd'] = ema_12 - ema_26
    indicators['macd_signal'] = pd.Series(indicators['macd']).ewm(span=9, adjust=False).mean().values
    indicators['macd_hist'] = indicators['macd'] - indicators['macd_signal']

    # Bollinger Bands
    sma_20 = pd.Series(close).rolling(window=20, min_periods=1).mean()
    std_20 = pd.Series(close).rolling(window=20, min_periods=1).std()
    indicators['boll_upper'] = (sma_20 + (std_20 * 2)).values
    indicators['boll_lower'] = (sma_20 - (std_20 * 2)).values

    return indicators


def load_major_indices(
    start_date: str,
    end_date: str,
    indices: Optional[List[Tuple[str, str, str]]] = None
) -> List[IndexMarketData]:
    """
    Load major Chinese indices for market overview.

    Args:
        start_date: Start date YYYYMMDD
        end_date: End date YYYYMMDD
        indices: Optional list of (code, name, akshare_symbol) tuples.
                 If None, uses default indices from LLMConfig.

    Returns:
        List of IndexMarketData objects
    """
    # 使用传入的indices或默认配置
    if indices is None:
        from core.config import LLMConfig
        default_config = LLMConfig()
        indices = default_config.market_indices

    print(f"[INDEX] Loading {len(indices)} indices from {start_date} to {end_date}...")

    index_market_data_list = []

    for code, name, symbol in indices:
        df = load_index_data(symbol, start_date, end_date)
        if df is not None and not df.empty:
            print(f"[INDEX] Loaded {name} ({symbol}): {len(df)} rows")
            indicators = calculate_index_indicators(df)

            # Create IndexMarketData for the last row (current)
            current_idx = len(df) - 1

            index_market_data_list.append(IndexMarketData(
                code=code,
                name=name,
                df=df,
                current_idx=current_idx,
                indicators=indicators
            ))
        else:
            print(f"[INDEX] Failed to load {name} ({symbol})")

    print(f"[INDEX] Loaded {len(index_market_data_list)} major indices")
    return index_market_data_list


def _convert_dates_to_indices(
    dates: List[str],
    start_date: Optional[str],
    end_date: Optional[str],
    seq_length: int
) -> tuple:
    """
    将日期范围转换为行号索引。

    Args:
        dates: 日期字符串列表
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)
        seq_length: 序列长度（用于确保有足够的历史数据）

    Returns:
        (start_idx, end_idx): 起始和结束索引，如果无法转换则返回 (None, None)
    """
    if not start_date or not end_date or not dates:
        return None, None

    try:
        # 解析日期
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        # 解析dates列表为pandas Series（保留索引）
        df_dates = pd.Series(list(dates))
        df_dates = pd.to_datetime(df_dates)

        # 找到第一个大于等于 start_date 的索引
        start_mask = df_dates >= start_dt
        if not start_mask.any():
            print(f"[Validation] Warning: No data found for start_date {start_date}")
            return None, None
        start_idx = int(start_mask.idxmax())

        # 找到最后一个小于等于 end_date 的索引
        end_mask = df_dates <= end_dt
        if not end_mask.any():
            print(f"[Validation] Warning: No data found for end_date {end_date}")
            return None, None
        # 反转mask，然后找到第一个True的位置
        # (len - 1) - 位置 = 原始索引
        reversed_positions = end_mask.values[::-1]
        first_true_pos = np.where(reversed_positions)[0][0]
        end_idx = len(end_mask) - 1 - first_true_pos

        # ⚠️ 不再强制调整start_idx，允许从用户选择的日期开始
        # 如果历史数据不足，会在主循环中动态处理
        if start_idx < seq_length:
            print(f"[Validation] Warning: Start date {start_date} has only {start_idx} days history "
                  f"(less than seq_length={seq_length}). Using available history.")

        # 确保 end_idx 在有效范围内（不能超过数据长度-1）
        max_valid_idx = len(dates) - 1
        end_idx = min(end_idx, max_valid_idx)

        # 确保范围有效
        if start_idx >= end_idx:
            print(f"[Validation] Warning: Invalid date range after adjustment: {start_idx} >= {end_idx}, max_valid_idx={max_valid_idx}")
            return None, None

        print(f"[Validation] Date range converted: {start_date} -> {end_date} => indices [{start_idx}, {end_idx}] (max_valid_idx={max_valid_idx})")
        return start_idx, end_idx

    except Exception as e:
        print(f"[Validation] Error converting dates to indices: {e}")
        return None, None


def save_validation_data(session_id: str, data: dict) -> None:
    """
    Save validation data to JSON file.

    Args:
        session_id: Session identifier
        data: Validation data to save
    """
    VALIDATION_DATA_DIR.mkdir(parents=True, exist_ok=True)
    data_file = VALIDATION_DATA_DIR / f"{session_id}.json"

    with open(data_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)


def run_validation(session_id: str, config_dict: dict, resume: bool = False) -> None:
    """
    Run LLM validation prediction in this process with full data persistence.

    与 run_backtest() 的区别：
    - 不执行实际交易，只记录LLM预测的动作
    - 额外记录：预测动作 vs 实际收益的关系
    - 计算：LLM策略最终收益 vs 买入持有收益

    Supports both date-based indexing (YYYY-MM-DD) and legacy index-based access.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary
        resume: If True, resume from existing checkpoint
    """
    print(f"[{session_id}] Starting LLM validation process (PID: {os.getpid()})...")

    # Initialize validation data saver
    validation_saver = {
        'session_id': session_id,
        'metadata': None,
        'predictions': [],
        'metrics': None
    }

    # ⭐ 启用Debug模式（从配置读取）
    debug_mode = config_dict.get('debug_mode', False)
    print(f"[{session_id}] Validation debug_mode: {debug_mode}")

    # Extract configuration
    stock_code = config_dict.get('stock_code', '600019')
    dataset = config_dict.get('dataset', 'raw')

    # 支持日期索引或行号索引
    start_date = config_dict.get('start_date')
    end_date = config_dict.get('end_date')

    # 如果提供了日期，使用日期；否则使用行号索引（兼容旧版本）
    use_date_index = bool(start_date and end_date)
    if use_date_index:
        start_index = None  # 稍后从日期转换
        end_index = None
    else:
        start_index = int(config_dict.get('start_index', 0))
        end_index = int(config_dict.get('end_index', 100))

    # seq_length 处理：支持 None 值
    seq_length_raw = config_dict.get('seq_length')
    seq_length = int(seq_length_raw) if seq_length_raw is not None else 10

    initial_balance = float(config_dict.get('initial_balance', 100000))
    deterministic = config_dict.get('deterministic', True)
    llm_failure_policy = str(config_dict.get('llm_failure_policy', 'fail_fast')).strip().lower()
    if llm_failure_policy not in ('continue', 'fail_fast'):
        llm_failure_policy = 'fail_fast'
    try:
        llm_failure_consecutive_threshold = int(config_dict.get('llm_failure_consecutive_threshold', 3))
    except Exception:
        llm_failure_consecutive_threshold = 3
    llm_failure_consecutive_threshold = max(1, llm_failure_consecutive_threshold)
    try:
        llm_retry_per_step = int(config_dict.get('llm_retry_per_step', 0))
    except Exception:
        llm_retry_per_step = 0
    llm_retry_per_step = max(0, llm_retry_per_step)

    # Load existing checkpoint if resuming
    start_step = 0
    if resume:
        state = load_state(session_id)
        if state and state.get('current_step'):
            start_step = state.get('current_step', 0)
            print(f"[{session_id}] Resuming from checkpoint: step {start_step}")
        else:
            print(f"[{session_id}] No checkpoint found, starting fresh...")
            resume = False

    # Initialize state
    state = {
        'session_id': session_id,
        'status': 'running',
        'pid': os.getpid(),
        'start_time': datetime.now().isoformat(),
        'agent_type': 'llm_validation',
        'config': config_dict,
        'current_step': start_step,
        'total_steps': 0,
        'progress_percent': 0.0,
        'current_date': '',
        'elapsed_time': 0.0,
        'step_time_ms': 0.0,
        'avg_step_time_ms': 0.0,
        'validation_info': {
            'predicted_action': 0.0,
            'actual_return': 0.0,
            'action_return_correlation': 0.0
        },
        'process_info': {
            'pid': os.getpid(),
            'start_time': datetime.now().isoformat(),
            'last_heartbeat': datetime.now().isoformat()
        },
        'created_at': datetime.now().isoformat(),
        'stop_requested': False,
        'stop_requested_at': None,
        'stop_requested_source': None,
        'stop_requested_by': None,
    }
    state['llm_failure_total'] = 0
    state['llm_failure_consecutive'] = 0
    state['llm_fallback_hold_count'] = 0
    state['llm_last_error'] = ""

    update_state(session_id, state)

    # Save metadata
    validation_saver['metadata'] = {
        'session_id': session_id,
        'created_at': datetime.now().isoformat(),
        'config': config_dict,
        'process_info': {
            'pid': os.getpid(),
            'started_at': datetime.now().isoformat()
        }
    }
    save_validation_data(session_id, validation_saver)

    try:
        # 使用统一的数据加载函数（与训练模块一致）
        config = SystemConfig()

        try:
            # 强制使用全量数据，确保有足够的历史窗口用于构建状态
            df, dates, dropped_rows = load_stock_data(
                stock_code=stock_code,
                dataset="raw",
                stock_data_path=config.paths.stock_data_path,
                feature_names=None,  # LLM不需要特定特征顺序
                return_dates=True
            )
            print(f"[{session_id}] Loaded full data via unified loader: {len(df)} rows, {dropped_rows} warmup rows dropped")
        except FileNotFoundError as e:
            raise e

        # 从df中识别OHLCV列（使用英文列名，因为原始列在处理后被删除了）
        ohlcv_cols = {}
        col_mappings = [
            ('close', '收盘', 'close'),
            ('open', '开盘', 'open'),
            ('high', '最高', 'high'),
            ('low', '最低', 'low'),
            ('volume', '成交量', 'volume'),
            ('amount', '成交额', 'amount')
        ]
        for en, cn, fallback in col_mappings:
            if en in df.columns:
                ohlcv_cols[en] = en
            elif cn in df.columns:
                ohlcv_cols[en] = cn
            else:
                ohlcv_cols[en] = fallback

        # 验证df长度与dates列表一致
        if len(dates) != len(df):
            print(f"[{session_id}] WARNING: dates length ({len(dates)}) != df length ({len(df)}), adjusting...")
            min_len = min(len(dates), len(df))
            df = df.iloc[:min_len].reset_index(drop=True)
            dates = dates[:min_len]

        # 处理日期索引或行号索引
        df_max_idx = len(df) - 1

        # 使用 dates 列表判断是否可以使用日期索引
        if use_date_index and dates:
            # 使用日期索引：转换为行号
            date_indices = _convert_dates_to_indices(
                dates, start_date, end_date, seq_length
            )
            if date_indices[0] is None:
                raise ValueError(f"无法将日期范围 [{start_date}, {end_date}] 转换为有效索引")
            start_idx, end_idx = date_indices
        else:
            # 使用行号索引（兼容旧版本）
            if start_index is None or end_index is None:
                raise ValueError(
                    f"无法使用日期索引模式：数据文件中没有日期列。"
                    f"请使用行号索引（设置 start_index 和 end_index），"
                    f"或确保数据文件包含日期列。"
                )
            valid_start = max(start_index, seq_length)
            valid_end = min(end_index, df_max_idx)

            if start_index > df_max_idx:
                raise ValueError(f"start_index {start_index} 超出数据范围 (最大索引: {df_max_idx})")

            if end_index > df_max_idx:
                valid_end = df_max_idx
                print(f"[{session_id}] 警告: end_index {end_index} 超出范围，已裁剪到 {valid_end}")

            if valid_start >= valid_end:
                raise ValueError(f"Invalid range: {valid_start} >= {valid_end}, df_max_idx={df_max_idx}")

            start_idx = valid_start
            end_idx = valid_end

        # 使用已识别的 ohlcv_cols 获取列名
        close_col = ohlcv_cols.get('close', 'close')

        # Load major indices for market overview
        if dates and len(dates) > 0:
            try:
                first_date = pd.to_datetime(str(dates[0]))
                last_date = pd.to_datetime(str(dates[-1]))
                min_date = first_date.strftime('%Y%m%d')
                max_date = last_date.strftime('%Y%m%d')
            except (ValueError, TypeError):
                min_date = "20200101"
                max_date = "20251231"
        else:
            min_date = "20200101"
            max_date = "20251231"

        index_market_data_list = load_major_indices(min_date, max_date)

        # Feature columns are now directly from the unified loader
        feature_cols = list(df.columns)

        total_steps = end_idx - start_idx + 1
        state['total_steps'] = total_steps
        update_state(session_id, state)

        # Initialize LLM agent
        llm_config_dict = config_dict.get('llm_config', {})

        # Try to load LLM config from profile
        if config_dict.get('llm_profile_id'):
            try:
                from api.routes.llm_config import get_llm_config_dict
                saved_config = get_llm_config_dict(profile_id=config_dict['llm_profile_id'])
                llm_config_dict.update(saved_config)
            except Exception as e:
                print(f"[{session_id}] Failed to load LLM profile: {e}")

        if not llm_config_dict.get('api_key'):
            raise ValueError("LLM API key not configured")

        llm_config = LLMConfig(
            api_base_url=llm_config_dict.get('api_base_url', 'https://api.openai.com/v1'),
            api_key=llm_config_dict.get('api_key', ''),
            model=llm_config_dict.get('model', 'gpt-4o-mini'),
            temperature=llm_config_dict.get('temperature', 0.1),
            include_history_days=llm_config_dict.get('include_history_days', 30)
        )

        state_dim = len(feature_cols)
        agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)

        # Set cancellation callback
        agent.set_cancel_check(lambda: check_stop_requested(session_id))

        # Set log callback for streaming chunks and logs
        def log_callback(log_type: str, content: str, step_id: int):
            current_state = load_state(session_id)
            if not current_state:
                return

            # Add timestamp for recovery filtering
            timestamp = time.time()

            if log_type == 'streaming' and content:
                # Streaming chunks - temporary buffer for WebSocket
                if 'streaming_chunks' not in current_state:
                    current_state['streaming_chunks'] = []
                current_state['streaming_chunks'].append({
                    'chunk': content,
                    'step_id': step_id,
                    'timestamp': timestamp
                })
                MAX_STREAMING_CHUNKS = 200
                STREAMING_CHUNKS_TRIM_TO = 100
                if len(current_state['streaming_chunks']) > MAX_STREAMING_CHUNKS:
                    current_state['streaming_chunks'] = current_state['streaming_chunks'][-STREAMING_CHUNKS_TRIM_TO:]
            else:
                # Other log types (input, output, action) - for frontend debug display
                if 'logs' not in current_state:
                    current_state['logs'] = []
                current_state['logs'].append({
                    'type': log_type,
                    'content': content,
                    'step_id': step_id,
                    'timestamp': timestamp
                })
                MAX_LOGS = 100
                LOGS_TRIM_TO = 50
                if len(current_state['logs']) > MAX_LOGS:
                    current_state['logs'] = current_state['logs'][-LOGS_TRIM_TO:]

            update_state(session_id, current_state)

        agent.set_log_callback(log_callback)

        # Get price offset for normalization
        offset_cache = get_price_offset_cache()
        if offset_cache.has(stock_code):
            price_offset = offset_cache.get(stock_code)
        else:
            price_offset = calculate_price_offset(df)
            offset_cache.set(stock_code, price_offset)

        normalizer = get_state_normalizer()
        normalizer.set_price_offset(price_offset)

        # Buy and Hold baseline for comparison
        first_price = float(df.iloc[start_idx][ohlcv_cols['close']])

        print(f"[{session_id}] Starting validation: {stock_code}, steps {start_idx} to {end_idx}, total {total_steps}")

        # Main validation loop - only records predictions, no trading
        validation_start_time = time.time()
        step_times = []
        predictions = []  # List of (step_idx, action, reasoning, price, next_return)
        llm_failure_total = 0
        llm_failure_consecutive = 0
        llm_fallback_hold_count = 0
        llm_last_error = ""

        # 初始化持仓状态（用于计算 hypothetical return）
        balance = initial_balance
        stock_owned = 0  # 初始不持仓

        for step_idx, i in enumerate(range(start_idx, end_idx + 1)):
            # Skip already completed steps when resuming
            if step_idx < start_step:
                continue

            # Check stop flag
            if check_stop_requested(session_id):
                stop_meta = load_state(session_id) or {}
                print(
                    f"[{session_id}] Stop requested (source={stop_meta.get('stop_requested_source', 'unknown')}, "
                    f"at={stop_meta.get('stop_requested_at')}), saving checkpoint and exiting..."
                )
                state['status'] = 'cancelled'
                state['end_time'] = datetime.now().isoformat()
                update_state(session_id, state)
                return

            step_start_time = time.time()

            # Prepare state window with boundary check (<= T-1)
            window_start = max(0, i - seq_length)
            window_df = df.iloc[window_start:i][feature_cols].copy()
            actual_seq_length = i - window_start  # 实际可用的序列长度

            # 警告历史数据不足（仅在第一次出现时）
            if actual_seq_length < seq_length and step_idx == 0:
                print(f"[{session_id}] Warning: First step has only {actual_seq_length} days history "
                      f"(less than seq_length={seq_length}). Technical indicators may be incomplete.")

            obs = normalizer.normalize_with_account(window_df, stock_owned, balance)

            open_col = ohlcv_cols.get('open', close_col)
            close_col = ohlcv_cols.get('close', 'close')

            open_price = float(df.iloc[i][open_col]) if open_col in df.columns else float(df.iloc[i][close_col])
            close_price = float(df.iloc[i][close_col]) if close_col in df.columns else open_price

            # ctx_idx 使用 T-1 确保技术指标历史数据不包含 T 日
            ctx_idx = max(i - 1, 0)
            ctx_price = float(df.iloc[i][open_col]) if open_col in df.columns else float(df.iloc[i][close_col])

            # 获取当前个股的上下文日期(T-1)，用于同步大盘指数
            ctx_date = None
            if dates and ctx_idx < len(dates):
                try:
                    ctx_date = pd.to_datetime(str(dates[ctx_idx]))
                except (ValueError, TypeError):
                    pass

            # 更新大盘指数的current_idx，使其与个股T-1日期对应
            if index_market_data_list and ctx_date is not None:
                for idx_data in index_market_data_list:
                    idx_df = idx_data.df
                    if 'date' in idx_df.columns:
                        idx_df_dates = pd.to_datetime(idx_df['date'])
                        matching_positions = np.where(idx_df_dates <= ctx_date)[0]
                        if len(matching_positions) > 0:
                            idx_data.current_idx = int(matching_positions[-1])
                        else:
                            idx_data.current_idx = 0

            # 获取T-1日收盘价
            yesterday_close = float(df.iloc[ctx_idx][close_col]) if ctx_idx > 0 and close_col in df.columns else ctx_price

            agent.set_env_context(
                market_data=df,
                current_idx=ctx_idx,
                stock_code=stock_code,
                dates=dates,
                info={
                    'balance': balance,
                    'stock_owned': stock_owned,
                    'current_price': ctx_price,
                    'today_open_price': ctx_price,
                    'yesterday_close_price': yesterday_close,
                    'cost_price': 0.0
                },
                index_market_data_list=index_market_data_list if index_market_data_list else None
            )

            # Get action from LLM with configurable retry/failure policy
            action = 0.0
            reasoning = ""
            step_failed = False
            step_error_msg = ""
            max_attempts = llm_retry_per_step + 1
            for attempt_idx in range(max_attempts):
                try:
                    action, reasoning = agent.select_action_streaming(obs, deterministic=deterministic)
                except CancelledException:
                    stop_meta = load_state(session_id) or {}
                    print(
                        f"[{session_id}] Cancelled at step {step_idx} "
                        f"(source={stop_meta.get('stop_requested_source', 'unknown')}, "
                        f"at={stop_meta.get('stop_requested_at')})"
                    )
                    state['status'] = 'cancelled'
                    state['end_time'] = datetime.now().isoformat()
                    update_state(session_id, state)
                    return
                except Exception as e:
                    step_error_msg = f"LLM调用失败: {str(e)}"
                    if attempt_idx < llm_retry_per_step:
                        print(f"[{session_id}] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} failed: {step_error_msg}")
                        continue
                    step_failed = True
                    break

                if isinstance(reasoning, str) and reasoning.strip().lower().startswith("error:"):
                    step_error_msg = reasoning.strip()
                    if attempt_idx < llm_retry_per_step:
                        print(f"[{session_id}] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} got fallback error")
                        continue
                    step_failed = True
                    break

                step_failed = False
                break

            if step_failed:
                llm_failure_total += 1
                llm_failure_consecutive += 1
                llm_last_error = step_error_msg or "LLM调用失败"

                if llm_failure_policy == "fail_fast" and llm_failure_consecutive >= llm_failure_consecutive_threshold:
                    final_error = (
                        f"LLM连续失败达到阈值({llm_failure_consecutive_threshold})，已终止验证。"
                        f" last_error={llm_last_error}"
                    )
                    print(f"[{session_id}] {final_error}")
                    state['status'] = 'failed'
                    state['error_message'] = final_error
                    state['llm_failure_total'] = llm_failure_total
                    state['llm_failure_consecutive'] = llm_failure_consecutive
                    state['llm_fallback_hold_count'] = llm_fallback_hold_count
                    state['llm_last_error'] = llm_last_error
                    state['end_time'] = datetime.now().isoformat()
                    update_state(session_id, state)
                    return

                # Continue mode or fail_fast before reaching threshold: fallback to hold.
                action = 0.0
                reasoning = llm_last_error
                llm_fallback_hold_count += 1
            else:
                llm_failure_consecutive = 0

            step_time_ms = (time.time() - step_start_time) * 1000
            step_times.append(step_time_ms)
            avg_step_time_ms = sum(step_times) / len(step_times)

            current_date = str(dates[i]) if dates and i < len(dates) else str(i)

            # 计算下一天的实际收益（用于action-return相关性分析）
            next_return = 0.0
            if i + 1 < len(df):
                next_close = float(df.iloc[i + 1][close_col])
                next_return = (next_close - close_price) / close_price * 100  # 百分比收益

            # 记录预测结果
            predictions.append({
                'step': step_idx,
                'index': i,
                'date': current_date,
                'action': round(float(action), 4),
                'reasoning': reasoning[:500] if reasoning else "",
                'open_price': round(open_price, 2),
                'close_price': round(close_price, 2),
                'next_day_return': round(next_return, 4),  # T+1日收益
                'parse_success': not step_failed
            })

            # 更新持仓状态（基于预测的action更新，用于下一步计算）
            # 注意：这里只是模拟更新状态，不执行实际交易
            action_valid = isinstance(action, (int, float, np.floating, np.integer)) or (
                hasattr(action, '__float__') and -1.0 <= float(action) <= 1.0
            )

            if action_valid:
                if ActionSpaceConfig.is_hold_action(action):
                    pass  # 持仓不变
                elif ActionSpaceConfig.is_buy_action(action):
                    buy_pct = float(action)
                    if open_price > 0 and balance > 0:
                        max_buyable = int(balance / (open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)))
                        trade_shares = round(max_buyable * buy_pct)
                        if trade_shares == 0 and max_buyable >= 1 and buy_pct > ActionSpaceConfig.HOLD_THRESHOLD:
                            trade_shares = 1
                        if trade_shares > 0:
                            balance -= trade_shares * open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                            stock_owned += trade_shares
                else:
                    sell_pct = abs(float(action))
                    trade_shares = round(stock_owned * sell_pct)
                    if trade_shares == 0 and stock_owned >= 1 and sell_pct > ActionSpaceConfig.HOLD_THRESHOLD:
                        trade_shares = 1
                    if trade_shares > 0:
                        balance += trade_shares * open_price * (1 - ActionSpaceConfig.TRANSACTION_FEE)
                        stock_owned -= trade_shares

            # Update state
            elapsed_time = time.time() - validation_start_time
            progress_percent = ((step_idx + 1) / total_steps * 100) if total_steps > 0 else 0

            # 计算action与return的相关性
            actions_array = np.array([p['action'] for p in predictions])
            returns_array = np.array([p['next_day_return'] for p in predictions])
            action_return_corr = 0.0
            if len(predictions) > 1:
                if np.std(actions_array) > 0 and np.std(returns_array) > 0:
                    action_return_corr = np.corrcoef(actions_array, returns_array)[0, 1]

            # 计算hypothetical portfolio return
            hypothetical_asset = balance + stock_owned * close_price

            state.update({
                'current_step': step_idx + 1,
                'progress_percent': round(progress_percent, 2),
                'current_date': current_date,
                'elapsed_time': round(elapsed_time, 1),
                'step_time_ms': round(step_time_ms, 2),
                'avg_step_time_ms': round(avg_step_time_ms, 2),
                'latest_prediction': predictions[-1] if predictions else None,
                'validation_info': {
                    'predicted_action': round(float(action), 4),
                    'actual_return': round(next_return, 4),
                    'action_return_correlation': round(action_return_corr, 4),
                    'hypothetical_asset': round(hypothetical_asset, 2),
                    'balance': round(balance, 2),
                    'stock_owned': stock_owned
                },
                'process_info': {
                    'pid': os.getpid(),
                    'start_time': state.get('process_info', {}).get('start_time', datetime.now().isoformat()),
                    'last_heartbeat': datetime.now().isoformat()
                },
                'llm_failure_total': llm_failure_total,
                'llm_failure_consecutive': llm_failure_consecutive,
                'llm_fallback_hold_count': llm_fallback_hold_count,
                'llm_last_error': llm_last_error,
                'streaming_chunks': []  # Clear after each step
            })

            # Save state periodically
            update_state(session_id, state)

            # Save predictions periodically (every 5 steps)
            if (step_idx + 1) % 5 == 0:
                validation_saver['predictions'] = predictions
                save_validation_data(session_id, validation_saver)

            # Progress logging every 20 steps
            if (step_idx + 1) % 20 == 0 or step_idx == 0:
                print(f"[{session_id}] Step {step_idx + 1}/{total_steps} ({progress_percent:.1f}%), "
                      f"Action: {action:.4f}, Corr: {action_return_corr:.4f}")

        # Calculate final metrics
        if predictions:
            # Buy and Hold baseline
            first_price = float(df.iloc[start_idx][close_col])
            last_price = float(df.iloc[end_idx][close_col])
            bh_return = ((last_price - first_price) / first_price) * 100

            # Hypothetical portfolio return (if followed LLM predictions exactly)
            initial_asset = initial_balance
            final_hypothetical_asset = hypothetical_asset
            hypothetical_return = ((final_hypothetical_asset - initial_asset) / initial_asset) * 100

            # Action-Return correlation analysis
            actions_array = np.array([p['action'] for p in predictions])
            returns_array = np.array([p['next_day_return'] for p in predictions])

            if len(predictions) > 1:
                if np.std(actions_array) > 0 and np.std(returns_array) > 0:
                    action_return_corr = float(np.corrcoef(actions_array, returns_array)[0, 1])
                else:
                    action_return_corr = 0.0
            else:
                action_return_corr = 0.0

            # Direction accuracy (correct direction prediction)
            correct_direction = 0
            total_directional = 0
            for p in predictions:
                if p['next_day_return'] > 0.1:  # Positive return day
                    if p['action'] > ActionSpaceConfig.HOLD_THRESHOLD:
                        correct_direction += 1
                    total_directional += 1
                elif p['next_day_return'] < -0.1:  # Negative return day
                    if p['action'] < -ActionSpaceConfig.HOLD_THRESHOLD:
                        correct_direction += 1
                    total_directional += 1

            directional_accuracy = (correct_direction / total_directional * 100) if total_directional > 0 else 0.0

            # Count actions
            buy_count = sum(1 for p in predictions if p['action'] > ActionSpaceConfig.HOLD_THRESHOLD)
            sell_count = sum(1 for p in predictions if p['action'] < -ActionSpaceConfig.HOLD_THRESHOLD)
            hold_count = sum(1 for p in predictions if abs(p['action']) <= ActionSpaceConfig.HOLD_THRESHOLD)

            metrics = {
                'initial_asset': initial_asset,
                'final_hypothetical_asset': round(final_hypothetical_asset, 2),
                'hypothetical_return': round(hypothetical_return, 2),
                'buy_hold_return': round(bh_return, 2),
                'excess_return': round(hypothetical_return - bh_return, 2),
                'trading_days': len(predictions),
                'buy_count': buy_count,
                'sell_count': sell_count,
                'hold_count': hold_count,
                'action_return_correlation': round(action_return_corr, 4),
                'directional_accuracy': round(directional_accuracy, 2),
                'correct_direction': correct_direction,
                'total_directional': total_directional,
                'fallback_hold_count': llm_fallback_hold_count,
                'llm_failure_total': llm_failure_total,
                'llm_degraded': llm_failure_total > 0
            }

            # Save prediction-return pairs for detailed analysis
            prediction_analysis = {
                'predictions': predictions,
                'metrics': metrics
            }
            save_validation_data(session_id, prediction_analysis)
        else:
            metrics = {}

        # Save final validation result
        config_to_save = {
            'start_index': start_index,
            'end_index': end_index,
            'seq_length': seq_length,
            'initial_balance': initial_balance,
            'dataset': dataset,
            'llm_profile_id': config_dict.get('llm_profile_id'),
            'debug_mode': config_dict.get('debug_mode', False)
        }
        if use_date_index:
            config_to_save['start_date'] = start_date
            config_to_save['end_date'] = end_date
            config_to_save['stock_code'] = stock_code

        validation_result = {
            'session_id': session_id,
            'status': 'completed',
            'agent_type': 'llm_validation',
            'stock_code': stock_code,
            'start_time': state.get('start_time', ''),
            'end_time': datetime.now().isoformat(),
            'config': config_to_save,
            'metrics': metrics,
            'llm_stats': agent.get_stats() if hasattr(agent, 'get_stats') else {}
        }

        # Update final state
        state['status'] = 'completed'
        state['end_time'] = datetime.now().isoformat()
        state['progress_percent'] = 100.0
        state['metrics'] = metrics
        update_state(session_id, state)

        elapsed = time.time() - validation_start_time
        if metrics:
            print(f"[{session_id}] Validation completed! Hypothetical return: {metrics.get('hypothetical_return', 0):.2f}%, "
                  f"BH return: {metrics.get('buy_hold_return', 0):.2f}%, "
                  f"Correlation: {metrics.get('action_return_correlation', 0):.4f}, "
                  f"Time: {elapsed:.1f}s")
        else:
            print(f"[{session_id}] Validation completed with no predictions! Time: {elapsed:.1f}s")

    except Exception as e:
        import traceback
        error_msg = str(e)
        full_traceback = traceback.format_exc()
        print(f"[{session_id}] Validation failed: {error_msg}")
        print(full_traceback)

        state['status'] = 'failed'
        state['error_message'] = f"{error_msg}\n\nTraceback:\n{full_traceback}"
        state['end_time'] = datetime.now().isoformat()
        update_state(session_id, state)


def main():
    parser = argparse.ArgumentParser(description='Run LLM validation process')
    parser.add_argument('--session-id', required=True, help='Session ID')
    parser.add_argument('--config', required=True, help='JSON config string')
    parser.add_argument('--resume', action='store_true', help='Resume from existing checkpoint')

    args = parser.parse_args()

    config_dict = json.loads(args.config)
    run_validation(args.session_id, config_dict, resume=args.resume)


if __name__ == '__main__':
    main()
