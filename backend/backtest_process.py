"""
Standalone LLM backtest script that runs as a separate process.
This allows backtesting to continue even if the web server restarts.
Supports checkpoint resume for long-running backtests.

Features:
- Independent subprocess execution (survives server restart)
- Complete data persistence for chart rendering
- Checkpoint-based recovery
- Real-time state updates for WebSocket polling
"""

import os
import sys
import json
import time
import asyncio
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
from core.gap_utils import calculate_gap
from data_sources.preprocessor import load_stock_data
from data_sources.fundamental import get_fundamental_provider, FundamentalSummary
from agents.llm_agent import LLMAgent
from agents.llm.client import CancelledException
from agents.llm.prompt_builder import IndexMarketData
from backtest.llm_data_saver import get_llm_data_saver
from backtest.state_manager import get_state_manager


# State directory for backtest checkpoints - use absolute paths based on script location
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
STATE_DIR = SCRIPT_DIR / "backtest_state" / "llm"
LLM_DATA_DIR = SCRIPT_DIR / "llm_backtest_data"

# 状态更新频率：每N步更新一次状态文件（减少I/O）
UPDATE_STATE_FREQUENCY = 5

_LLM_PARSE_FAILURE_STATUSES = {"fallback_default", "action_only_regex", "error"}


def _llm_parse_failure_message(agent: LLMAgent) -> Optional[str]:
    """Classify strict LLM output parse failures for retry/fail-fast policy."""
    if not hasattr(agent, "get_last_output_meta"):
        return None
    meta = agent.get_last_output_meta()
    status = meta.get("parse_status")
    if status in _LLM_PARSE_FAILURE_STATUSES:
        note = meta.get("parse_note") or "invalid LLM action format"
        return f"LLM响应解析失败: parse_status={status}, parse_note={note}"
    return None


def update_state(session_id: str, state: dict) -> bool:
    """Update backtest state file.

    Uses state_manager's cross-process locking mechanism to avoid race conditions.
    This ensures atomic reads/writes when the API server is also reading the state.

    Args:
        session_id: Unique session identifier
        state: State dictionary to save

    Returns:
        True if write succeeded, False otherwise
    """
    # 不再无条件创建目录，若目录已被删除则视为清理信号，跳过写入
    if not STATE_DIR.exists():
        print(f"[{session_id}] update_state: STATE_DIR 不存在，跳过写入")
        return False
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
                # 修复：保留logs和streaming_chunks（追加而不是覆盖）
                if 'logs' in existing_state:
                    existing_logs = existing_state.get('logs', [])
                    if 'logs' in state and state['logs']:
                        # 合并：现有logs + 新logs（去重）
                        new_logs = state['logs']
                        # 简单的去重：基于timestamp和step_id
                        seen = set()
                        merged_logs = []
                        for log in (existing_logs + new_logs):
                            key = (log.get('timestamp'), log.get('step_id'))
                            if key not in seen:
                                seen.add(key)
                                merged_logs.append(log)
                        state['logs'] = merged_logs
                    else:
                        state['logs'] = existing_logs if existing_logs else []
                if 'streaming_chunks' in existing_state:
                    existing_chunks = existing_state.get('streaming_chunks', [])
                    if 'streaming_chunks' in state and state['streaming_chunks']:
                        # 合并：现有chunks + 新chunks（去重）
                        new_chunks = state['streaming_chunks']
                        seen = set()
                        merged_chunks = []
                        for chunk in (existing_chunks + new_chunks):
                            key = (chunk.get('timestamp'), chunk.get('step_id'))
                            if key not in seen:
                                seen.add(key)
                                merged_chunks.append(chunk)
                        state['streaming_chunks'] = merged_chunks
                    else:
                        state['streaming_chunks'] = existing_chunks if existing_chunks else []
            except (json.JSONDecodeError, Exception):
                # 文件损坏或无法读取，忽略并使用新状态
                # 清理损坏的文件以避免后续问题
                try:
                    state_file.unlink()
                except Exception:
                    pass

        state['last_updated'] = datetime.now().isoformat()

        # 使用 state_manager 的跨进程锁确保原子写入
        state_manager = get_state_manager()

        # 使用跨进程锁
        with state_manager._cross_process_lock(session_id, timeout=10.0):
            # 原子写入：使用临时文件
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

    except TimeoutError as e:
        print(f"[{session_id}] Lock timeout saving state: {e}")
        return False
    except Exception as e:
        print(f"[{session_id}] Error saving state: {e}")
        return False


def load_state(session_id: str) -> Optional[dict]:
    """Load backtest state from file.

    Uses state_manager's cross-process locking to ensure atomic reads.

    Args:
        session_id: Unique session identifier

    Returns:
        State dict if found, None otherwise
    """
    state_file = STATE_DIR / f"{session_id}.json"
    if state_file.exists():
        try:
            state_manager = get_state_manager()
            # 使用跨进程锁确保读取时不被写入
            with state_manager._cross_process_lock(session_id, timeout=3.0):
                with open(state_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except json.JSONDecodeError:
            print(f"[{session_id}] WARNING: State file corrupted, skipping")
            return None
        except TimeoutError:
            print(f"[{session_id}] WARNING: Lock timeout when loading state")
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


def check_session_directories_exist(session_id: str) -> tuple:
    """
    检查 session 相关目录是否存在。

    用于检测用户是否手动删除了 session 目录作为清理信号。
    这种情况下进程应该自动退出而不是重新创建目录。

    Args:
        session_id: Session 标识符

    Returns:
        (exists, reason): 元组，第一个元素表示目录是否存在，
                         第二个元素是不存在的原因（如果存在则为空字符串）
    """
    # 检查状态文件
    state_file = STATE_DIR / f"{session_id}.json"
    if not state_file.exists():
        return False, f"状态文件已删除: {state_file}"

    # 检查 LLM 数据目录
    llm_data_dir = LLM_DATA_DIR / session_id
    if not llm_data_dir.exists():
        return False, f"LLM 数据目录已删除: {llm_data_dir}"

    return True, ""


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
            print(f"[Backtest] Warning: No data found for start_date {start_date}")
            return None, None
        start_idx = int(start_mask.idxmax())

        # 找到最后一个小于等于 end_date 的索引
        end_mask = df_dates <= end_dt
        if not end_mask.any():
            print(f"[Backtest] Warning: No data found for end_date {end_date}")
            return None, None
        # 反转mask，然后找到第一个True的位置
        # (len - 1) - 位置 = 原始索引
        reversed_positions = end_mask.values[::-1]
        first_true_pos = np.where(reversed_positions)[0][0]
        end_idx = len(end_mask) - 1 - first_true_pos

        # ⚠️ 不再强制调整start_idx，允许从用户选择的日期开始
        # 如果历史数据不足，会在主循环中动态处理
        if start_idx < seq_length:
            print(f"[Backtest] Warning: Start date {start_date} has only {start_idx} days history "
                  f"(less than seq_length={seq_length}). Using available history.")
        # start_idx = max(start_idx, seq_length)  # ❌ 注释掉强制调整，允许从用户选择的日期开始

        # 确保 end_idx 在有效范围内（不能超过数据长度-1）
        max_valid_idx = len(dates) - 1
        end_idx = min(end_idx, max_valid_idx)

        # 确保范围有效
        if start_idx >= end_idx:
            print(f"[Backtest] Warning: Invalid date range after adjustment: {start_idx} >= {end_idx}, max_valid_idx={max_valid_idx}")
            return None, None

        print(f"[Backtest] Date range converted: {start_date} -> {end_date} => indices [{start_idx}, {end_idx}] (max_valid_idx={max_valid_idx})")
        return start_idx, end_idx

    except Exception as e:
        print(f"[Backtest] Error converting dates to indices: {e}")
        return None, None


def run_backtest(session_id: str, config_dict: dict, resume: bool = False):
    """
    Run LLM backtest in this process with full data persistence.

    Supports both date-based indexing (YYYY-MM-DD) and legacy index-based access.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary
        resume: If True, resume from existing checkpoint
    """
    print(f"[{session_id}] Starting LLM backtest process (PID: {os.getpid()})...")

    # Initialize LLM data saver
    llm_saver = get_llm_data_saver(session_id)

    # ⭐ 启用Debug模式（从配置读取）
    debug_mode = config_dict.get('debug_mode', False)
    llm_saver.set_debug_mode(debug_mode)
    print(f"[{session_id}] LLM DataSaver debug_mode: {debug_mode}")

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
    initial_stock_owned = int(config_dict.get('initial_stock_owned', 0))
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

    # Check for resume mode from API
    resume_mode = config_dict.get('resume_mode', False)

    # Load existing checkpoint if resuming
    start_step = 0
    balance = initial_balance
    stock_owned = initial_stock_owned
    cost_price = 0.0  # 持仓成本价

    if resume_mode:
        # Resume mode from API: use parameters from config
        start_step = int(config_dict.get('resume_step', 0))
        balance = float(config_dict.get('resume_balance', initial_balance))
        stock_owned = int(config_dict.get('resume_stock_owned', initial_stock_owned))
        # start_index already set to resume_step + 1 in API
        print(f"[{session_id}] Resume mode: continuing from step {start_step}, balance={balance}, stock={stock_owned}")
        # Override initial values so environment uses correct starting state
        initial_balance = balance
        initial_stock_owned = stock_owned
    elif resume:
        # Legacy checkpoint resume (for backward compatibility)
        checkpoint = llm_saver.load_checkpoint()
        if checkpoint:
            start_step = checkpoint.get('current_step', 0)
            account = checkpoint.get('account_state', {})
            balance = account.get('balance', initial_balance)
            stock_owned = account.get('stock_owned', initial_stock_owned)
            print(f"[{session_id}] Resuming from checkpoint: step {start_step}, balance {balance}, stock {stock_owned}")
        else:
            print(f"[{session_id}] No checkpoint found, starting fresh...")
            resume = False

    # Initialize state
    state = {
        'session_id': session_id,
        'status': 'running',
        'pid': os.getpid(),
        'start_time': datetime.now().isoformat(),
        'agent_type': 'llm',
        'config': config_dict,
        'current_step': start_step,
        'total_steps': 0,
        'progress_percent': 0.0,
        'current_date': '',
        'elapsed_time': 0.0,
        'step_time_ms': 0.0,
        'avg_step_time_ms': 0.0,
        'account_state': {
            'balance': balance,
            'stock_owned': stock_owned,
            'current_price': 0.0,
            'total_asset': balance,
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

    # 注意：延迟 update_state 调用直到 total_steps 计算完毕
    # 原因：在数据加载之前，start_idx 和 end_idx 尚未计算，无法得知 total_steps
    # 这确保前端在会话启动后立即能看到正确的 total_steps，而不是先显示 0/0
    # update_state(session_id, state)  # 注释掉，稍后在 total_steps 计算后调用

    # Save metadata
    llm_saver.save_metadata({
        'session_id': session_id,
        'created_at': datetime.now().isoformat(),
        'config': config_dict,
        'process_info': {
            'pid': os.getpid(),
            'started_at': datetime.now().isoformat()
        }
    })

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
        # load_stock_data保留了原始的OHLCV列（只是删除了日期列）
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

        # Find date column for date-based indexing (仅用于索引，不用于访问)
        date_col = None
        for cn, en in [('日期', 'date'), ('date', 'date')]:
            if cn in df.columns:
                date_col = cn
                break
            elif en in df.columns:
                date_col = en
                break

        # 处理日期索引或行号索引
        df_max_idx = len(df) - 1

        # 使用 dates 列表判断是否可以使用日期索引（日期列已被 load_stock_data 删除）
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
            # 检查 start_index 和 end_index 是否为 None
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
        # Get date range from stock data for index loading
        # 从dates列表获取日期范围（df中可能没有日期列）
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

        # 保存system_prompt到文件供前端读取
        llm_saver.save_system_prompt(llm_config.system_prompt)

        state_dim = len(feature_cols)
        agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)

        # Load fundamental data for value investing
        fundamental_data = None
        include_fundamental = llm_config_dict.get('include_fundamental_data', False)
        if include_fundamental:
            try:
                provider_type = llm_config_dict.get('fundamental_provider_type', 'mock')
                provider = get_fundamental_provider(provider_type)
                summary = provider.get_fundamental_summary(stock_code)
                if summary:
                    # Convert to dict format for prompt builder
                    fundamental_data = {
                        'stock_code': stock_code,
                        'static': {},
                        'dynamic': {},
                        'data_age_info': summary.data_age_info
                    }

                    # Static data
                    if summary.static:
                        s = summary.static
                        if s.roe:
                            fundamental_data['static']['roe'] = {'value': s.roe.get('value') if isinstance(s.roe, dict) else s.roe, 'period': s.roe.get('period') if isinstance(s.roe, dict) else None}
                        if s.gross_margin:
                            fundamental_data['static']['gross_margin'] = {'value': s.gross_margin.get('value') if isinstance(s.gross_margin, dict) else s.gross_margin}
                        if s.net_margin:
                            fundamental_data['static']['net_margin'] = {'value': s.net_margin.get('value') if isinstance(s.net_margin, dict) else s.net_margin}
                        if s.revenue_growth:
                            fundamental_data['static']['revenue_growth'] = {'value': s.revenue_growth.get('value') if isinstance(s.revenue_growth, dict) else s.revenue_growth}
                        if s.profit_growth:
                            fundamental_data['static']['profit_growth'] = {'value': s.profit_growth.get('value') if isinstance(s.profit_growth, dict) else s.profit_growth}
                        if s.debt_ratio:
                            fundamental_data['static']['debt_ratio'] = {'value': s.debt_ratio.get('value') if isinstance(s.debt_ratio, dict) else s.debt_ratio}
                        if s.dividend_history:
                            fundamental_data['static']['dividend_history'] = s.dividend_history
                        if s.report_date:
                            fundamental_data['static']['report_date'] = s.report_date
                        if s.publish_date:
                            fundamental_data['static']['publish_date'] = s.publish_date

                    # Dynamic data
                    if summary.dynamic:
                        d = summary.dynamic
                        if d.pe_ttm:
                            fundamental_data['dynamic']['pe_ttm'] = {'value': d.pe_ttm.get('value') if isinstance(d.pe_ttm, dict) else d.pe_ttm}
                        if d.pe_ttm_percentile:
                            fundamental_data['dynamic']['pe_ttm_percentile'] = {'value': d.pe_ttm_percentile.get('value') if isinstance(d.pe_ttm_percentile, dict) else d.pe_ttm_percentile}
                        if d.pb:
                            fundamental_data['dynamic']['pb'] = {'value': d.pb.get('value') if isinstance(d.pb, dict) else d.pb}
                        if d.dividend_yield:
                            fundamental_data['dynamic']['dividend_yield'] = {'value': d.dividend_yield.get('value') if isinstance(d.dividend_yield, dict) else d.dividend_yield}
                        if d.update_time:
                            fundamental_data['dynamic']['update_time'] = d.update_time

                    print(f"[{session_id}] Loaded fundamental data for {stock_code}")
                else:
                    print(f"[{session_id}] No fundamental data available for {stock_code}")
            except Exception as e:
                print(f"[{session_id}] Failed to load fundamental data: {e}")

        # Set cancellation callback
        agent.set_cancel_check(lambda: check_stop_requested(session_id))

        # 内存缓冲区：累积streaming chunks和logs，定期批量写入
        _streaming_chunks_buffer = []  # 当前步的streaming chunks
        _logs_buffer = []              # 当前步的logs
        _last_state_update_step = 0    # 上次更新状态的步数

        # 缓冲区配置
        MAX_STREAMING_CHUNKS = 200
        STREAMING_CHUNKS_TRIM_TO = 100
        MAX_LOGS = 100
        LOGS_TRIM_TO = 50

        def log_callback(log_type: str, content: str, step_id: int):
            # Add timestamp for recovery filtering
            timestamp = time.time()

            if log_type == 'streaming' and content:
                # 累积到内存缓冲区
                _streaming_chunks_buffer.append({
                    'chunk': content,
                    'step_id': step_id,
                    'timestamp': timestamp
                })
                # 持久化到debug/streaming.jsonl（仅Debug模式）
                llm_saver.add_streaming_chunk(
                    step_id=step_id,
                    chunk=content,
                    timestamp=timestamp
                )
                # 保持缓冲区大小限制（仅trim旧数据）
                if len(_streaming_chunks_buffer) > MAX_STREAMING_CHUNKS:
                    _streaming_chunks_buffer[:] = _streaming_chunks_buffer[-STREAMING_CHUNKS_TRIM_TO:]
            else:
                # 累积到logs缓冲区
                _logs_buffer.append({
                    'type': log_type,
                    'content': content,
                    'step_id': step_id,
                    'timestamp': timestamp
                })
                # 保持缓冲区大小限制
                if len(_logs_buffer) > MAX_LOGS:
                    _logs_buffer[:] = _logs_buffer[-LOGS_TRIM_TO:]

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

        # Buy and Hold baseline
        first_price = float(df.iloc[start_idx][ohlcv_cols['close']])
        bh_shares = int(initial_balance // (first_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)))
        bh_remaining_cash = initial_balance - bh_shares * first_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)

        print(f"[{session_id}] Starting backtest: {stock_code}, steps {start_idx} to {end_idx}, total {total_steps}")

        # Main backtest loop
        backtest_start_time = time.time()
        step_times = []
        results = []
        llm_failure_total = 0
        llm_failure_consecutive = 0
        llm_fallback_hold_count = 0
        llm_last_error = ""

        for step_idx, i in enumerate(range(start_idx, end_idx + 1)):
            # Skip already completed steps when resuming
            if step_idx < start_step:
                continue

            # 1. 先检查目录是否被删除（优先级最高）
            dir_exists, reason = check_session_directories_exist(session_id)
            if not dir_exists:
                print(f"[{session_id}] ⚠️  {reason}")
                print(f"[{session_id}] 检测到目录已被手动删除，视为清理信号，进程自动退出")
                print(f"[{session_id}] 不保存状态以避免重新创建目录")
                # 直接退出，不保存任何状态（避免重新创建目录）
                sys.exit(0)

            # 2. 再检查正常的停止请求
            if check_stop_requested(session_id):
                stop_meta = load_state(session_id) or {}
                print(
                    f"[{session_id}] Stop requested (source={stop_meta.get('stop_requested_source', 'unknown')}, "
                    f"at={stop_meta.get('stop_requested_at')}), saving checkpoint and exiting..."
                )
                llm_saver.save_checkpoint(step_idx, balance, stock_owned, close_price, total_steps)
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

            # 强制计算gap特征（使用共用工具函数）
            gap = calculate_gap(df, i, price_offset=price_offset)

            # 必须传递gap参数
            obs = normalizer.normalize_with_account(window_df, stock_owned, balance, gap=gap)

            close_col = ohlcv_cols.get('close', 'close')
            open_col = ohlcv_cols.get('open', close_col)

            open_price = float(df.iloc[i][open_col]) if open_col in df.columns else float(df.iloc[i][close_col])
            close_price = float(df.iloc[i][close_col]) if close_col in df.columns else open_price

            prev_close_price = close_price
            if i > 0 and close_col in df.columns:
                prev_close_price = float(df.iloc[i - 1][close_col])

            prev_asset = balance + stock_owned * prev_close_price

            # Set LLM context - 使用T日开盘价作为决策价格
            # 注意：current_idx使用T-1确保技术指标历史数据不包含T日（避免数据泄漏）
            ctx_idx = max(i - 1, 0)  # 保持T-1，确保技术指标历史截止到T-1
            ctx_price = float(df.iloc[i][open_col]) if open_col in df.columns else float(df.iloc[i][close_col])  # ✅ 使用T日开盘价

            # 获取当前个股的上下文日期(T-1)，用于同步大盘指数
            ctx_date = None
            if dates and ctx_idx < len(dates):
                try:
                    ctx_date = pd.to_datetime(str(dates[ctx_idx]))
                except (ValueError, TypeError):
                    pass

            # 更新大盘指数的current_idx，使其与个股T-1日期对应（避免T日泄漏）
            if index_market_data_list and ctx_date is not None:
                for idx_data in index_market_data_list:
                    # 在大盘数据中找到 <= ctx_date 的最后一个位置索引
                    idx_df = idx_data.df
                    if 'date' in idx_df.columns:
                        idx_df_dates = pd.to_datetime(idx_df['date'])
                        matching_positions = np.where(idx_df_dates <= ctx_date)[0]
                        if len(matching_positions) > 0:
                            idx_data.current_idx = int(matching_positions[-1])
                        else:
                            idx_data.current_idx = 0

            # 获取T-1日收盘价（用于市场数据显示）
            yesterday_close = float(df.iloc[ctx_idx][close_col]) if ctx_idx > 0 and close_col in df.columns else ctx_price

            agent.set_env_context(
                market_data=df,
                current_idx=ctx_idx,
                stock_code=stock_code,
                dates=dates,
                info={
                    'balance': balance,
                    'stock_owned': stock_owned,
                    'current_price': ctx_price,  # ✅ T日开盘价（决策价格）
                    'today_open_price': ctx_price,  # ✅ T日开盘价（决策参考价）
                    'yesterday_close_price': yesterday_close,  # ✅ T-1收盘价（用于市场数据显示）
                    'cost_price': cost_price  # 传递持仓成本价
                },
                index_market_data_list=index_market_data_list if index_market_data_list else None,
                fundamental_data=fundamental_data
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
                    llm_saver.save_checkpoint(step_idx, balance, stock_owned, close_price, total_steps)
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

                parse_failure = _llm_parse_failure_message(agent)
                if parse_failure:
                    step_error_msg = parse_failure
                    if attempt_idx < llm_retry_per_step:
                        print(f"[{session_id}] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} parse failed: {step_error_msg}")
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
                        f"LLM连续失败达到阈值({llm_failure_consecutive_threshold})，已终止回测。"
                        f" last_error={llm_last_error}"
                    )
                    print(f"[{session_id}] {final_error}")
                    llm_saver.save_checkpoint(step_idx, balance, stock_owned, close_price, total_steps)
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

            # Execute action
            action_type = "hold"
            trade_shares = 0
            trade_value = 0

            action_valid = isinstance(action, (int, float, np.floating, np.integer)) or (
                hasattr(action, '__float__') and -1.0 <= float(action) <= 1.0
            )

            if action_valid:
                if ActionSpaceConfig.is_hold_action(action):
                    action_type = "hold"
                elif ActionSpaceConfig.is_buy_action(action):
                    buy_pct = float(action)
                    if open_price > 0 and balance > 0:
                        max_buyable = int(balance / (open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)))
                        trade_shares = round(max_buyable * buy_pct)
                        if trade_shares == 0 and max_buyable >= 1 and buy_pct > ActionSpaceConfig.HOLD_THRESHOLD:
                            trade_shares = 1
                        if trade_shares > 0:
                            action_type = "buy"
                            trade_value = trade_shares * open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                            # 买入时更新加权平均成本
                            prev_shares = stock_owned  # 买入前持仓
                            if prev_shares > 0:
                                # 加权平均: (原成本*原数量 + 新成本*新数量) / 总数量
                                cost_price = (cost_price * prev_shares + open_price * trade_shares) / (prev_shares + trade_shares)
                            else:
                                # 首次买入，成本即为当前价
                                cost_price = open_price
                            balance -= trade_value
                            stock_owned += trade_shares
                else:
                    sell_pct = abs(float(action))
                    trade_shares = round(stock_owned * sell_pct)
                    if trade_shares == 0 and stock_owned >= 1 and sell_pct > ActionSpaceConfig.HOLD_THRESHOLD:
                        trade_shares = 1
                    if trade_shares > 0:
                        action_type = "sell"
                        trade_value = trade_shares * open_price * (1 - ActionSpaceConfig.TRANSACTION_FEE)
                        balance += trade_value
                        stock_owned -= trade_shares
                        # 全部卖出后清零成本
                        if stock_owned == 0:
                            cost_price = 0.0

            asset = balance + stock_owned * close_price
            current_date = str(dates[i]) if dates and i < len(dates) else str(i)
            baseline_asset = bh_shares * close_price + bh_remaining_cash

            # Build step data for chart rendering
            step_data = {
                "step": step_idx,
                "index": i,
                "date": current_date,
                "open": float(df.iloc[i][ohlcv_cols['open']]) if 'open' in ohlcv_cols else open_price,
                "close": close_price,
                "high": float(df.iloc[i][ohlcv_cols['high']]) if 'high' in ohlcv_cols else close_price,
                "low": float(df.iloc[i][ohlcv_cols['low']]) if 'low' in ohlcv_cols else close_price,
                "volume": int(df.iloc[i][ohlcv_cols['volume']]) if 'volume' in ohlcv_cols else 0,
                "action": round(float(action), 4),
                "action_type": action_type,
                "trade_shares": trade_shares,
                "trade_value": round(trade_value, 2),
                "balance": round(balance, 2),
                "stock_owned": stock_owned,
                "asset": round(asset, 2),
                "baseline_asset": round(baseline_asset, 2),
                "asset_change": round(asset - prev_asset, 2)
            }

            # LLM调用完成后、文件写入前，再次检查目录是否被删除
            dir_exists_post, reason_post = check_session_directories_exist(session_id)
            if not dir_exists_post:
                print(f"[{session_id}] ⚠️  LLM调用期间目录被删除: {reason_post}")
                print(f"[{session_id}] 检测到目录已被手动删除，视为清理信号，进程自动退出")
                sys.exit(0)

            results.append(step_data)

            # Save step data to file (包含reasoning用于前端显示)
            if reasoning:
                step_data["reasoning"] = reasoning
            llm_saver.save_step_data(step_data)

            # Save action record (包含reasoning)
            parse_meta = agent.get_last_output_meta() if hasattr(agent, "get_last_output_meta") else {}
            llm_saver.save_action(
                step_idx,
                float(action),
                action_type,
                open_price,
                reasoning,
                date=current_date,
                parse_status=parse_meta.get("parse_status"),
                parse_note=parse_meta.get("parse_note"),
            )

            # Save the exact prompt sent by LLMAgent for audit/replay.
            try:
                prompt = getattr(agent, "last_prompt", None)
                if prompt:
                    if step_idx == 0:
                        llm_saver.save_first_prompt(prompt)
                    llm_saver.save_step_prompt(step_idx, prompt)
            except Exception as e:
                print(f"[{session_id}] Failed to save prompt for step {step_idx}: {e}")
                import traceback
                traceback.print_exc()

            # Update state
            elapsed_time = time.time() - backtest_start_time
            progress_percent = ((step_idx + 1) / total_steps * 100) if total_steps > 0 else 0

            state.update({
                'current_step': step_idx + 1,
                'progress_percent': round(progress_percent, 2),
                'current_date': current_date,
                'elapsed_time': round(elapsed_time, 1),
                'step_time_ms': round(step_time_ms, 2),
                'avg_step_time_ms': round(avg_step_time_ms, 2),
                'latest_step_data': step_data,
                'account_state': {
                    'balance': round(balance, 2),
                    'stock_owned': stock_owned,
                    'current_price': round(close_price, 2),
                    'total_asset': round(asset, 2),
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
                # 持久化logs和streaming_chunks（修复：添加到状态文件）
                'logs': _logs_buffer.copy(),
                'streaming_chunks': _streaming_chunks_buffer.copy()
            })

            # Save state periodically (every step for real-time updates)
            update_state(session_id, state)

            # Save checkpoint periodically (every 5 steps)
            if (step_idx + 1) % 5 == 0:
                llm_saver.save_checkpoint(step_idx + 1, balance, stock_owned, close_price, total_steps)

            # Progress logging every 20 steps
            if (step_idx + 1) % 20 == 0 or step_idx == 0:
                print(f"[{session_id}] Step {step_idx + 1}/{total_steps} ({progress_percent:.1f}%), "
                      f"Asset: {asset:.2f}, Action: {action:.4f} ({action_type})")

        # Calculate final metrics
        if results:
            initial_asset = initial_balance + initial_stock_owned * results[0]["close"]
            final_asset = results[-1]["asset"]
            total_return = ((final_asset - initial_asset) / initial_asset) * 100

            assets = [r["asset"] for r in results]
            peak = assets[0]
            max_dd = 0
            for a in assets:
                if a > peak:
                    peak = a
                dd = (peak - a) / peak * 100
                if dd > max_dd:
                    max_dd = dd

            buy_count = sum(1 for r in results if r["action_type"] == "buy")
            sell_count = sum(1 for r in results if r["action_type"] == "sell")

            baseline_final = results[-1]["baseline_asset"]
            bh_initial_asset = bh_shares * first_price + bh_remaining_cash
            baseline_return = ((baseline_final - bh_initial_asset) / bh_initial_asset) * 100

            metrics = {
                "initial_asset": round(initial_asset, 2),
                "final_asset": round(final_asset, 2),
                "total_return": round(total_return, 2),
                "max_drawdown": round(max_dd, 2),
                "trading_days": len(results),
                "buy_count": buy_count,
                "sell_count": sell_count,
                "fallback_hold_count": llm_fallback_hold_count,
                "llm_failure_total": llm_failure_total,
                "llm_degraded": llm_failure_total > 0,
                "baseline_initial": round(bh_initial_asset, 2),
                "baseline_final": round(baseline_final, 2),
                "baseline_return": round(baseline_return, 2),
                "excess_return": round(total_return - baseline_return, 2)
            }
        else:
            metrics = {}

        # Save complete backtest result
        # 保存日期索引信息（如果使用日期索引）
        config_to_save = {
            "start_index": start_index,
            "end_index": end_index,
            "seq_length": seq_length,
            "initial_balance": initial_balance,
            "initial_stock_owned": initial_stock_owned,
            "dataset": dataset,
            "llm_profile_id": config_dict.get('llm_profile_id'),
            "debug_mode": config_dict.get('debug_mode', False),
            "llm_failure_policy": llm_failure_policy,
            "llm_failure_consecutive_threshold": llm_failure_consecutive_threshold,
            "llm_retry_per_step": llm_retry_per_step
        }
        # 保存日期信息（如果使用日期索引）
        if use_date_index:
            config_to_save["start_date"] = start_date
            config_to_save["end_date"] = end_date
            config_to_save["stock_code"] = stock_code

        backtest_result = {
            "session_id": session_id,
            "status": "completed",
            "agent_type": "llm",
            "stock_code": stock_code,
            "start_time": state.get('start_time', ''),
            "end_time": datetime.now().isoformat(),
            "config": config_to_save,
            "metrics": metrics,
            "llm_stats": agent.get_stats() if hasattr(agent, 'get_stats') else {}
        }

        llm_saver.save_backtest_result(backtest_result)

        # Update final state
        state['status'] = 'completed'
        state['end_time'] = datetime.now().isoformat()
        state['progress_percent'] = 100.0
        state['metrics'] = metrics
        update_state(session_id, state)

        elapsed = time.time() - backtest_start_time
        print(f"[{session_id}] Backtest completed! Final asset: {final_asset:.2f}, "
              f"Return: {total_return:.2f}%, Time: {elapsed:.1f}s, Avg step: {avg_step_time_ms:.1f}ms")

    except Exception as e:
        import traceback
        error_msg = str(e)
        full_traceback = traceback.format_exc()
        print(f"[{session_id}] Backtest failed: {error_msg}")
        print(full_traceback)

        # 保存错误状态前先检查目录是否存在，避免重建已删除的目录
        dir_exists_err, reason_err = check_session_directories_exist(session_id)
        if not dir_exists_err:
            print(f"[{session_id}] ⚠️  {reason_err}")
            print(f"[{session_id}] 目录已被删除，跳过错误状态保存，进程退出")
            sys.exit(0)

        state['status'] = 'failed'
        state['error_message'] = f"{error_msg}\n\nTraceback:\n{full_traceback}"
        state['end_time'] = datetime.now().isoformat()
        update_state(session_id, state)


def main():
    parser = argparse.ArgumentParser(description='Run LLM backtest process')
    parser.add_argument('--session-id', required=True, help='Session ID')
    parser.add_argument('--config', help='JSON config string')
    parser.add_argument('--config-file', help='Path to config JSON file')
    parser.add_argument('--resume', action='store_true', help='Resume from existing checkpoint')

    args = parser.parse_args()

    if args.config_file:
        with open(args.config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
    elif args.config:
        config_dict = json.loads(args.config)
    else:
        parser.error("one of --config-file or --config is required")

    run_backtest(args.session_id, config_dict, resume=args.resume)


if __name__ == '__main__':
    main()
