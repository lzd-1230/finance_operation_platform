"""
Backtesting and analysis API routes.
"""

import os
import sys
import json
import asyncio
import time
import signal
import subprocess
import concurrent.futures
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal
from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    Request,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
import pandas as pd
import numpy as np
import torch

# Thread pool for running synchronous backtest operations
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

# Add parent directory to path for imports
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from core.config import SystemConfig, TrainingConfig, ModelConfig, EnvConfig
from core.state_space import get_state_normalizer, ActionSpaceConfig
from core.inference_helper import get_action_description
from data_sources.preprocessor import load_stock_data, read_stock_csv
from core.price_offset_cache import get_price_offset_cache, calculate_price_offset
from core.gap_utils import calculate_gap
from agents.ppo import PPOAgent
from agents.llm_agent import LLMAgent, create_agent
from agents.llm.client import CancelledException
from envs.stock_day_env import SingleStockDayEnv
from envs.backtest_env_factory import create_backtest_env
from analysis.metrics import MetricsCalculator, WinRateAnalyzer
from analysis.visualizer import ChartGenerator
from .llm_config import get_llm_config_dict

# Import backtest session manager
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from backtest.session import get_session_manager, BacktestStatus
from backtest.state_manager import get_state_manager

# Import SSE streaming modules
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import (
    create_sse_response,
    SSEConfig,
    EventDomain,
    EventType,
    get_last_event_id_from_request,
    sse_endpoint,
)

router = APIRouter()


def _format_return_prediction_outputs(pred_logits, return_prediction_config) -> List[float]:
    """Format auxiliary return head output for API consumers.

    direction_value models already emit a signed tanh score in [-1, 1].
    Binary heads emit logits and need sigmoid conversion to probabilities.
    """
    target_mode = str(getattr(return_prediction_config, "target_mode", "threshold_binary")).lower()
    if target_mode == "direction_value":
        values = pred_logits
    elif target_mode in {"event_triclass", "threshold_triclass", "pivot_event_triclass"}:
        values = torch.softmax(pred_logits, dim=-1)
    else:
        values = torch.sigmoid(pred_logits)
    return [round(float(x), 6) for x in values.squeeze(0).detach().cpu().numpy().tolist()]


def _resolve_model_path(model_path: Optional[str]) -> Optional[str]:
    """Resolve model paths returned by the model API under common backend roots."""
    if not model_path:
        return model_path

    raw_path = Path(model_path).expanduser()
    if raw_path.is_absolute():
        return str(raw_path)

    backend_root = Path(__file__).resolve().parents[2]
    repo_root = backend_root.parent
    stripped_path = Path(str(model_path)[2:] if str(model_path).startswith("./") else str(model_path))
    candidates = [
        Path.cwd() / raw_path,
        backend_root / stripped_path,
        repo_root / stripped_path,
        backend_root / raw_path,
        repo_root / raw_path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return model_path


def _ensure_ppo_model_path(request: BaseModel) -> None:
    if not getattr(request, "model_path", None):
        raise HTTPException(
            status_code=400, detail="model_path is required for PPO agent"
        )

    resolved_path = _resolve_model_path(request.model_path)
    if not resolved_path or not os.path.exists(resolved_path):
        raise HTTPException(
            status_code=404, detail=f"Model not found: {request.model_path}"
        )
    request.model_path = resolved_path


_LLM_PARSE_FAILURE_STATUSES = {"fallback_default", "action_only_regex", "error"}


def _safe_float_from_df(
    df: pd.DataFrame,
    row_idx: int,
    col_name: Optional[str],
    fallback: Optional[float] = None,
) -> float:
    """Read a numeric value from a dataframe with an explicit fallback."""
    if (
        df is not None
        and col_name
        and col_name in df.columns
        and 0 <= row_idx < len(df)
    ):
        try:
            return float(df.iloc[row_idx][col_name])
        except Exception:
            pass
    if fallback is not None:
        return float(fallback)
    return 0.0


def _set_llm_context_for_trade_day(
    agent: LLMAgent,
    *,
    market_data: pd.DataFrame,
    price_data: pd.DataFrame,
    trade_idx: int,
    stock_code: str,
    balance: float,
    stock_owned: int,
    close_col: str,
    open_col: Optional[str],
    dates: Optional[List[str]] = None,
    cost_price: Optional[float] = None,
    index_market_data_list: Optional[list] = None,
    fundamental_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Set LLM context with the canonical backtest timing semantics.

    trade_idx is T day. The LLM may see history up to T-1 plus T-day open price
    because execution happens at T-day open. It must not receive T-day close,
    high, low, or volume as decision context.
    """
    ctx_idx = max(trade_idx - 1, 0)
    today_open = _safe_float_from_df(
        price_data,
        trade_idx,
        open_col,
        fallback=_safe_float_from_df(price_data, trade_idx, close_col),
    )
    yesterday_close = _safe_float_from_df(
        price_data,
        ctx_idx,
        close_col,
        fallback=today_open,
    )

    info: Dict[str, Any] = {
        "balance": balance,
        "stock_owned": stock_owned,
        "current_price": today_open,
        "today_open_price": today_open,
        "yesterday_close_price": yesterday_close,
    }
    if cost_price is not None:
        info["cost_price"] = cost_price

    agent.set_env_context(
        market_data=market_data,
        current_idx=ctx_idx,
        stock_code=stock_code,
        dates=dates,
        info=info,
        index_market_data_list=index_market_data_list,
        fundamental_data=fundamental_data,
    )
    return {
        "ctx_idx": ctx_idx,
        "today_open_price": today_open,
        "yesterday_close_price": yesterday_close,
    }


def _get_llm_parse_meta(agent: Any) -> Dict[str, Any]:
    """Return latest LLM parse metadata from an agent if available."""
    if hasattr(agent, "get_last_output_meta"):
        try:
            return agent.get_last_output_meta()
        except Exception:
            return {}
    client = getattr(agent, "client", None)
    if client is not None and hasattr(client, "get_last_output_meta"):
        try:
            return client.get_last_output_meta()
        except Exception:
            return {}
    return {}


def _llm_parse_failure_message(agent: Any) -> Optional[str]:
    """Classify strict LLM output parse failures for retry/fail-fast policy."""
    meta = _get_llm_parse_meta(agent)
    status = meta.get("parse_status")
    if status in _LLM_PARSE_FAILURE_STATUSES:
        note = meta.get("parse_note") or "invalid LLM action format"
        return f"LLM响应解析失败: parse_status={status}, parse_note={note}"
    return None


def _atomic_write_json(file_path: Path, data: dict) -> None:
    """Atomically write JSON to avoid readers observing partial file content."""
    temp_file = file_path.with_name(
        f"{file_path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    )
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        temp_file.replace(file_path)
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass


def _normalize_pid(pid_value: Any) -> Optional[int]:
    """Normalize a pid value from session/raw state."""
    try:
        pid = int(pid_value)
        return pid if pid > 0 else None
    except Exception:
        return None


def _resolve_backtest_pid(
    session_id: str,
    manager=None,
    state_manager=None,
    session=None,
    raw_state: Optional[dict] = None,
) -> Optional[int]:
    """
    Resolve subprocess PID for a backtest session from memory session + persisted state.
    """
    manager = manager or get_session_manager()
    state_manager = state_manager or get_state_manager()

    if session is None:
        session = manager.get_session(session_id) or manager.restore_session_from_file(
            session_id
        )
    if session is not None:
        pid = _normalize_pid(getattr(session, "pid", None))
        if pid is not None:
            return pid

    if raw_state is None:
        raw_state = state_manager.load_raw_state(session_id) or {}
    process_info = raw_state.get("process_info") if isinstance(raw_state, dict) else {}
    if isinstance(process_info, dict):
        pid = _normalize_pid(process_info.get("pid"))
        if pid is not None:
            return pid

    if isinstance(raw_state, dict):
        pid = _normalize_pid(raw_state.get("pid"))
        if pid is not None:
            return pid

    return None


def _is_pid_running(pid: int) -> bool:
    """Best-effort process existence check."""
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _terminate_backtest_process_by_pid(
    pid: Optional[int], timeout_sec: float = 6.0
) -> Dict[str, Any]:
    """
    Terminate a backtest subprocess by PID.
    Returns summary: attempted/terminated/already_exited/pid/error.
    """
    result = {
        "pid": pid,
        "attempted": False,
        "terminated": False,
        "already_exited": False,
        "error": None,
    }

    if not pid:
        return result

    result["attempted"] = True

    if not _is_pid_running(pid):
        result["already_exited"] = True
        result["terminated"] = True
        return result

    try:
        if sys.platform == "win32":
            cmd = ["taskkill", "/PID", str(pid), "/T", "/F"]
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(2.0, timeout_sec),
                check=False,
            )
            if completed.returncode != 0 and _is_pid_running(pid):
                stderr = (completed.stderr or completed.stdout or "").strip()
                result["error"] = (
                    stderr or f"taskkill failed with code {completed.returncode}"
                )
        else:
            try:
                pgid = os.getpgid(pid)
            except Exception:
                pgid = None

            if pgid == pid:
                os.killpg(pgid, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
            deadline = time.time() + max(0.5, timeout_sec / 2.0)
            while time.time() < deadline:
                if not _is_pid_running(pid):
                    break
                time.sleep(0.1)

            if _is_pid_running(pid):
                if pgid == pid:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
    except Exception as e:
        result["error"] = str(e)

    result["terminated"] = not _is_pid_running(pid)
    return result


def _convert_dates_to_indices(
    df: pd.DataFrame,
    date_col: str,
    start_date: Optional[str],
    end_date: Optional[str],
    seq_length: int,
) -> tuple:
    """
    将日期范围转换为行号索引。

    Args:
        df: 数据 DataFrame
        date_col: 日期列名
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)
        seq_length: 序列长度（用于确保有足够的历史数据）

    Returns:
        (start_idx, end_idx): 起始和结束索引，如果无法转换则返回 (None, None)
    """
    if not start_date or not end_date or date_col not in df.columns:
        return None, None

    try:
        # 解析日期
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        # 确保日期列是 datetime 类型
        df_dates = pd.to_datetime(df[date_col])

        # 找到第一个大于等于 start_date 的索引
        start_mask = df_dates >= start_dt
        if not start_mask.any():
            print(f"[Backtest] Warning: No data found for start_date {start_date}")
            return None, None
        start_idx = start_mask.idxmax()

        # 找到最后一个小于等于 end_date 的索引
        end_mask = df_dates <= end_dt
        if not end_mask.any():
            print(f"[Backtest] Warning: No data found for end_date {end_date}")
            return None, None
        # 使用 last_valid_index 获取最后一个有效索引
        end_idx = df_dates[end_mask].index[-1]

        # 确保有足够的历史数据
        start_idx = max(start_idx, seq_length)

        # 确保范围有效
        if start_idx >= end_idx:
            print(
                f"[Backtest] Warning: Invalid date range after adjustment: {start_idx} >= {end_idx}"
            )
            return None, None

        print(
            f"[Backtest] Date range converted: {start_date} -> {end_date} => indices [{start_idx}, {end_idx}]"
        )
        return int(start_idx), int(end_idx)

    except Exception as e:
        print(f"[Backtest] Error converting dates to indices: {e}")
        return None, None


def _convert_dates_using_list(
    dates: List[str], start_date: str, end_date: str, seq_length: int
) -> tuple:
    """
    使用日期列表将日期范围转换为行号索引。

    Args:
        dates: 日期字符串列表（与 DataFrame 对齐）
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)
        seq_length: 序列长度（用于确保有足够的历史数据）

    Returns:
        (start_idx, end_idx): 起始和结束索引，如果无法转换则返回 (None, None)
    """
    if not dates or not start_date or not end_date:
        return None, None

    try:
        # 解析目标日期
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        # 将日期列表转换为 datetime（仅解析一次以提高效率）
        date_indices = []
        for i, d in enumerate(dates):
            try:
                dt = pd.to_datetime(d)
                date_indices.append((i, dt))
            except (ValueError, TypeError):
                # 跳过无法解析的日期
                pass

        if not date_indices:
            print(f"[Backtest] Warning: No valid dates found in the list")
            return None, None

        # 找到第一个大于等于 start_date 的索引
        start_items = [(i, dt) for i, dt in date_indices if dt >= start_dt]
        if not start_items:
            print(f"[Backtest] Warning: No data found for start_date {start_date}")
            return None, None
        start_idx = start_items[0][0]

        # 找到最后一个小于等于 end_date 的索引
        end_items = [(i, dt) for i, dt in date_indices if dt <= end_dt]
        if not end_items:
            print(f"[Backtest] Warning: No data found for end_date {end_date}")
            return None, None
        end_idx = end_items[-1][0]

        # 确保有足够的历史数据
        start_idx = max(start_idx, seq_length)

        # 确保范围有效
        if start_idx >= end_idx:
            print(
                f"[Backtest] Warning: Invalid date range after adjustment: {start_idx} >= {end_idx}"
            )
            return None, None

        print(
            f"[Backtest] Date range converted: {start_date} -> {end_date} => indices [{start_idx}, {end_idx}]"
        )
        return int(start_idx), int(end_idx)

    except Exception as e:
        print(f"[Backtest] Error converting dates using list: {e}")
        return None, None


def run_backtest_with_env(
    env: SingleStockDayEnv,
    agent,
    is_llm_agent: bool,
    checkpoint_input_dim: Optional[int],
    start_idx: int,
    end_idx: int,
    request,
) -> dict:
    """
    使用环境类运行回测（复用训练逻辑）。

    公共函数，可被 validation.py 复用。

    Args:
        env: SingleStockDayEnv 实例
        agent: PPOAgent 或 LLMAgent 实例
        is_llm_agent: 是否为 LLM agent
        checkpoint_input_dim: 模型期望的输入维度（用于判断是否包含账户特征）
        start_idx: 起始索引
        end_idx: 结束索引
        request: 原始请求对象

    Returns:
        回测结果字典，包含:
        - status: 状态
        - stock_code: 股票代码
        - range: 范围
        - metrics: 指标
        - results: 原始交易记录列表
    """
    # 设置回测范围
    env.set_backtest_range(start_idx, end_idx)

    # Build raw OHLC lookup for accurate candle rendering
    raw_ohlc_map: Dict[str, Dict[str, float]] = {}
    try:
        stock_code = env.current_stock_code or getattr(env, "stock_code", None)
        if stock_code:
            raw_path = os.path.join(
                SystemConfig().paths.stock_data_path, f"{stock_code}.csv"
            )
            if os.path.exists(raw_path):
                raw_df = read_stock_csv(raw_path)
                col_map = {}
                for cn, en in [
                    ("\u65e5\u671f", "date"),
                    ("\u5f00\u76d8", "open"),
                    ("\u6536\u76d8", "close"),
                    ("\u6700\u9ad8", "high"),
                    ("\u6700\u4f4e", "low"),
                    ("\u6210\u4ea4\u91cf", "volume"),
                ]:
                    if cn in raw_df.columns:
                        col_map[en] = cn
                    elif en in raw_df.columns:
                        col_map[en] = en
                    elif en.capitalize() in raw_df.columns:
                        col_map[en] = en.capitalize()

                if "date" in col_map:
                    for _, row in raw_df.iterrows():
                        raw_date = row[col_map["date"]]
                        if pd.notna(raw_date):
                            try:
                                dt = pd.to_datetime(raw_date).strftime("%Y-%m-%d")
                            except Exception:
                                dt = str(raw_date)
                        else:
                            dt = str(raw_date)
                        raw_ohlc_map[dt] = {
                            "open": float(row[col_map["open"]])
                            if "open" in col_map
                            else None,
                            "close": float(row[col_map["close"]])
                            if "close" in col_map
                            else None,
                            "high": float(row[col_map["high"]])
                            if "high" in col_map
                            else None,
                            "low": float(row[col_map["low"]])
                            if "low" in col_map
                            else None,
                            "volume": float(row[col_map["volume"]])
                            if "volume" in col_map
                            else 0.0,
                        }
    except Exception as e:
        print(
            f"[Backtest] Warning: Failed to build raw OHLC map in run_backtest_with_env: {e}"
        )

    # 重置环境到起始状态
    state = env.reset_for_backtest(start_idx)

    # Buy & Hold 基准初始化
    first_price = (
        env._get_price_value(start_idx - 1, "close")
        if start_idx > 0
        else env._get_price_value(0, "close")
    )
    bh_shares = int(
        env.initial_balance // (first_price * (1 + ActionSpaceConfig.TRANSACTION_FEE))
    )
    bh_remaining_cash = env.initial_balance - bh_shares * first_price * (
        1 + ActionSpaceConfig.TRANSACTION_FEE
    )
    bh_initial_asset = bh_shares * first_price + bh_remaining_cash

    results = []

    # 回测循环
    for i in range(start_idx, end_idx + 1):
        # 设置 LLM agent 上下文
        if is_llm_agent and hasattr(agent, "set_env_context"):
            # LLM使用<=T-1的数据决策，T日开盘成交
            ctx_idx = max(i - 1, 0)
            today_open_price = env._get_price_value(i, "open")
            yesterday_close_price = env._get_price_value(ctx_idx, "close")
            agent.set_env_context(
                market_data=env.df,
                current_idx=ctx_idx,
                stock_code=env.current_stock_code,
                info={
                    "balance": env.balance,
                    "stock_owned": env.stock_owned,
                    "current_price": today_open_price,
                    "today_open_price": today_open_price,
                    "yesterday_close_price": yesterday_close_price,
                },
            )

        # 获取动作
        action = agent.select_action(state, deterministic=request.deterministic)

        # 记录执行前持仓，用于计算成交
        prev_stock = env.stock_owned

        # 执行 step（使用环境类的交易逻辑）
        next_state, reward, terminated, truncated, info = env.step_for_backtest(action)

        # 资产/基准估值价格使用环境口径（含offset），图表展示可使用原始CSV价格
        close_price_for_asset = info.get(
            "close_price", env._get_price_value(i, "close")
        )
        trade_price = info.get("open_price", close_price_for_asset)

        # 优先使用原始CSV OHLC（与K线展示一致）
        date_key = env.dates[i] if i < len(env.dates) else str(i)
        ohlc_raw = raw_ohlc_map.get(date_key)
        if ohlc_raw:
            open_price = ohlc_raw.get("open", trade_price)
            close_price_for_chart = ohlc_raw.get("close", close_price_for_asset)
            high_price = ohlc_raw.get("high", close_price_for_chart)
            low_price = ohlc_raw.get("low", close_price_for_chart)
            volume = ohlc_raw.get("volume", 0.0)
            trade_price = open_price
        else:
            try:
                open_price = env._get_price_value(i, "open")
                high_price = env._get_price_value(i, "high")
                low_price = env._get_price_value(i, "low")
                volume = (
                    env._get_price_value(i, "volume")
                    if hasattr(env, "_get_price_value")
                    else 0
                )
            except Exception:
                open_price = close_price_for_asset
                high_price = close_price_for_asset
                low_price = close_price_for_asset
                volume = 0
            close_price_for_chart = close_price_for_asset

        # 记录结果
        stock_change = env.stock_owned - prev_stock
        if stock_change > 0:
            action_type = "buy"
            trade_shares = stock_change
        elif stock_change < 0:
            action_type = "sell"
            trade_shares = -stock_change
        else:
            action_type = "hold"
            trade_shares = 0

        action_info = get_action_description(action)
        uncertainty = info.get("uncertainty", None)
        confidence_level, confidence_note = _get_confidence_info(
            uncertainty, action_info.get("type", action_type)
        )

        prev_asset_for_change = results[-1]["asset"] if results else env.initial_asset

        result_row = {
            "index": i,
            "date": env.dates[i] if i < len(env.dates) else str(i),
            "open": open_price,
            "close": close_price_for_chart,
            "high": high_price,
            "low": low_price,
            "volume": volume,
            "price": close_price_for_chart,
            "action": float(action),
            "action_type": action_type,
            "action_description": action_info.get("description"),
            "action_percentage": action_info.get("percentage"),
            "original_action": info.get("original_action", None),
            "uncertainty": float(uncertainty) if uncertainty is not None else None,
            "confidence_level": confidence_level,
            "confidence_note": confidence_note,
            "trade_shares": trade_shares,
            "trade_value": 0,
            "balance": env.balance,
            "stock_owned": env.stock_owned,
            "asset": env.asset,
            "baseline_asset": bh_shares * close_price_for_asset + bh_remaining_cash,
            "asset_change": env.asset - prev_asset_for_change,
            "close_asset_basis": close_price_for_asset,
            "close_chart_basis": close_price_for_chart,
        }

        # 计算交易金额
        if result_row["trade_shares"] > 0:
            result_row["trade_value"] = result_row["trade_shares"] * trade_price

        results.append(result_row)

        # 更新状态
        state = next_state

        if terminated:
            break

    # 计算指标
    metrics = {}
    if results:
        initial_asset = env.initial_asset
        final_asset = results[-1]["asset"]
        total_return = ((final_asset - initial_asset) / initial_asset) * 100

        # 最大回撤
        assets = [r["asset"] for r in results]
        peak = assets[0]
        max_dd = 0
        for a in assets:
            if a > peak:
                peak = a
            dd = (peak - a) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # 交易统计
        buy_count = sum(1 for r in results if r["action_type"] == "buy")
        sell_count = sum(1 for r in results if r["action_type"] == "sell")

        # 基准指标
        baseline_final = results[-1]["baseline_asset"]
        baseline_return = ((baseline_final - bh_initial_asset) / bh_initial_asset) * 100

        metrics = {
            "initial_asset": round(initial_asset, 2),
            "final_asset": round(final_asset, 2),
            "total_return": round(total_return, 2),
            "max_drawdown": round(max_dd, 2),
            "trading_days": len(results),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "baseline_initial": round(bh_initial_asset, 2),
            "baseline_final": round(baseline_final, 2),
            "baseline_return": round(baseline_return, 2),
            "excess_return": round(total_return - baseline_return, 2),
        }

    return {
        "status": "success",
        "stock_code": env.current_stock_code,
        "range": {"start": start_idx, "end": end_idx},
        "metrics": metrics,
        "results": results,
    }


class BacktestRequest(BaseModel):
    """Backtest configuration request."""
    model_config = ConfigDict(protected_namespaces=())

    model_path: str
    stock_code: str = "600019"
    seq_length: int = 10
    initial_balance: float = 100000
    initial_stock_owned: int = 5000
    dataset: str = "test"  # train or test
    deterministic: bool = True  # Use deterministic policy by default


class RangeBacktestRequest(BaseModel):
    """Flexible date range backtest request."""
    model_config = ConfigDict(protected_namespaces=())

    model_path: Optional[str] = None  # PPO only - optional for LLM agent
    stock_code: str
    # 使用日期索引替代行号索引 (YYYY-MM-DD格式)
    start_date: Optional[str] = None  # YYYY-MM-DD 格式，例如 "2024-01-15"
    end_date: Optional[str] = None  # YYYY-MM-DD 格式，例如 "2024-03-15"
    # 兼容旧版本：仍然支持行号索引（如果日期未提供）
    start_index: Optional[int] = None
    end_index: Optional[int] = None
    seq_length: int = 10
    initial_balance: float = 100000
    initial_stock_owned: int = 5000
    dataset: str = "raw"  # raw, train, or test
    deterministic: bool = True  # Use deterministic policy by default (PPO only)
    agent_type: str = "ppo"  # "ppo" or "llm"
    # LLM-specific options
    llm_profile_id: Optional[str] = None  # NEW: LLM profile ID
    llm_api_base: Optional[str] = None  # Legacy: direct API base override
    llm_model: Optional[str] = None  # Legacy: direct model override
    llm_temperature: Optional[float] = None  # Legacy: direct temperature override
    debug_mode: bool = False  # NEW: Debug mode for LLM backtest
    llm_failure_policy: Literal["continue", "fail_fast"] = "fail_fast"  # LLM失败策略
    llm_failure_consecutive_threshold: int = 3  # 连续失败达到阈值则失败退出
    llm_retry_per_step: int = 0  # 每步额外重试次数

    # 自定义 System Prompt（用于覆盖默认 prompt）
    system_prompt: Optional[str] = None  # 自定义 system prompt，如果提供则覆盖默认值

    # Uncertainty estimation parameters (for PPO agent)
    uncertainty_enabled: Optional[bool] = True
    uncertainty_shrink_factor: Optional[float] = 1.5
    uncertainty_perturbation_ratio: Optional[float] = 0.01
    uncertainty_num_perturbations: Optional[int] = 10

    def get_effective_range(self, max_index: int, seq_length: int) -> tuple:
        """
        获取有效的回测范围（日期或行号）。

        Returns:
            (start_idx, end_idx): 有效的起始和结束索引
        """
        # 如果提供了日期范围，尝试转换为行号
        if self.start_date and self.end_date:
            # 日期范围需要在调用者处转换为行号
            # 这里返回 None 让调用者处理
            return None, None

        # 使用旧版行号索引
        if self.start_index is not None and self.end_index is not None:
            start_idx = max(self.start_index, seq_length)
            end_idx = min(self.end_index, max_index)
            return start_idx, end_idx

        # 默认返回完整范围
        return seq_length, max_index


def _get_confidence_info(uncertainty: Optional[float], action_type: str) -> tuple:
    """Return (confidence_level, confidence_note) based on uncertainty."""
    if uncertainty is None:
        return None, None
    try:
        uncertainty_val = float(uncertainty)
    except Exception:
        return None, None

    if uncertainty_val < 0.2:
        level = "high"
        note = "模型对此决策具有高置信度"
    elif uncertainty_val < 0.5:
        level = "medium"
        note = "模型置信度中等，建议谨慎"
    else:
        level = "low"
        note = "模型置信度较低，不确定性较高，建议观望"

    if action_type == "hold":
        if uncertainty_val > 0.3:
            note += "。由于不确定性，动作已被调整为观望"
    elif uncertainty_val > 0.5:
        note += f"。原始{action_type}信号因不确定性已被削弱"

    return level, note


def _normalize_llm_failure_policy(policy: Optional[str]) -> str:
    normalized = (policy or "fail_fast").strip().lower()
    if normalized not in ("continue", "fail_fast"):
        return "fail_fast"
    return normalized


def _normalize_non_negative_int(value: Any, default: int, min_value: int = 0) -> int:
    try:
        parsed = int(value)
    except Exception:
        parsed = default
    return max(min_value, parsed)


class BacktestResult(BaseModel):
    """Backtest result summary."""

    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    final_asset: float
    trading_days: int
    win_rate: Optional[float] = None


@router.post("/run")
async def run_backtest(request: BacktestRequest):
    """Run backtest with specified model."""
    from datetime import datetime

    # Check model exists
    _ensure_ppo_model_path(request)

    try:
        # Create config
        config = SystemConfig(
            env=EnvConfig(
                code=request.stock_code,
                seq_length=request.seq_length,
                initial_balance=request.initial_balance,
                initial_stock_owned=request.initial_stock_owned,
            ),
            train_mode=(request.dataset == "train"),
        )

        # Initialize environment
        env = SingleStockDayEnv(config)

        # Initialize agent and load model with correct architecture
        state_dim = env.observation_space.shape[1]

        # Try to load model config from checkpoint
        model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
        if model_config_dict:
            from core.config import ModelConfig

            model_config = ModelConfig(
                architecture=model_config_dict.get("architecture", "lstm_base"),
                hidden_dim=model_config_dict.get("hidden_dim", 256),
                dropout=model_config_dict.get(
                    "dropout", model_config_dict.get("dropout_lstm", 0.2)
                ),
                residual_num_lstm=model_config_dict.get("residual_num_lstm", 3),
                residual_num_fc=model_config_dict.get("residual_num_fc", 3),
                n_heads=model_config_dict.get("n_heads", 8),
                d_ff=model_config_dict.get("d_ff", 512),
                e_layers=model_config_dict.get("e_layers", 3),
            )
            model_config.seq_len = request.seq_length
            agent = PPOAgent(
                state_dim=state_dim,
                model_config=model_config,
                continuous=True,
                return_prediction_config=PPOAgent.return_prediction_config_from_checkpoint(
                    model_config_dict
                ),
            )
        else:
            agent = PPOAgent(state_dim=state_dim, continuous=True)
        agent.load(request.model_path, load_actor_only=True)  # 只加载 actor 用于回测

        # Set policy for uncertainty estimation (enables uncertainty-aware action adjustment during backtest)
        env.set_policy_for_uncertainty(agent.policy_old, agent.device)

        # Validation: Check if env features match model features
        model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
        if model_config_dict and model_config_dict.get("feature_names"):
            train_feature_names = model_config_dict.get("feature_names")
            env_features = env.df.columns.tolist()

            if train_feature_names != env_features:
                print(f"[Backtest] Feature mismatch detected!")
                print(f"  Model expects: {train_feature_names}")
                print(f"  Env provides:  {env_features}")

                # Check for missing columns
                missing = [c for c in train_feature_names if c not in env_features]
                if missing:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Backtest data missing columns: {missing}",
                    )

                # Attempt to reorder env.df to match model
                print(
                    f"[Backtest] Reordering environment data to match model features..."
                )
                env.df = env.df[train_feature_names]
                print(f"[Backtest] Reorder successful.")

                # Update observation space shape if needed
                if env.observation_space.shape[1] != len(train_feature_names) + 2:
                    from gymnasium.spaces import Box

                    env.observation_space = Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(
                            env.seq_length,
                            len(train_feature_names) + 2,
                        ),  # +2 for stock_owned, balance
                        dtype=np.float32,
                    )

        # Run backtest
        state, info = env.reset()
        results = []

        done = False
        step = 0

        while not done:
            action = agent.select_action(state, deterministic=True)
            prev_stock = (
                step_info.get("stock_owned", 0)
                if step > 0
                else info.get("stock_owned", 0)
            )
            next_state, reward, done, truncated, step_info = env.step(action)

            # Determine action type from continuous action and actual trade
            stock_change = step_info["stock_owned"] - prev_stock
            if stock_change > 0:
                action_type = "buy"
                trade_shares = stock_change
            elif stock_change < 0:
                action_type = "sell"
                trade_shares = abs(stock_change)
            else:
                action_type = "hold"
                trade_shares = 0

            results.append(
                {
                    "step": step,
                    "action": float(action)
                    if hasattr(action, "__float__")
                    else action,  # 转换numpy类型
                    "action_type": action_type,
                    "trade_shares": trade_shares,
                    "reward": float(reward)
                    if hasattr(reward, "__float__")
                    else reward,  # 转换numpy类型
                    "asset": step_info["asset"],
                    "balance": step_info["balance"],
                    "stock_owned": step_info["stock_owned"],
                    "price": step_info.get("current_price", 0),
                }
            )

            state = next_state
            step += 1

            if step > 10000:  # Safety limit
                break

        # Calculate metrics
        results_df = pd.DataFrame(results)
        asset_series = results_df["asset"]

        metrics = MetricsCalculator.calculate_all_metrics(
            asset_series, request.initial_balance
        )

        # Save results to log directory
        model_name = os.path.splitext(os.path.basename(request.model_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir_name = f"backtest_{model_name}_{request.stock_code}_{timestamp}"
        log_path = os.path.join("log", log_dir_name)
        os.makedirs(log_path, exist_ok=True)

        # Save CSV with all data
        csv_path = os.path.join(log_path, f"Backtest_{request.stock_code}_results.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"Backtest results saved to {csv_path}")

        return {
            "status": "completed",
            "metrics": metrics,
            "total_steps": len(results),
            "log_dir": log_dir_name,
            "result_summary": {
                "total_return": f"{metrics['total_return']:.2f}%",
                "sharpe_ratio": f"{metrics['sharpe_ratio']:.3f}",
                "max_drawdown": f"{metrics['max_drawdown']:.2f}%",
                "final_asset": f"{metrics['final_value']:.2f}",
            },
        }

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results/{log_dir}")
async def get_backtest_results(
    log_dir: str, episode: int = Query(0, description="Episode number")
):
    """Get saved backtest results from log directory."""

    # Find result file
    results_path = os.path.join("log", log_dir)

    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="Log directory not found")

    # Find CSV file
    csv_files = [f for f in os.listdir(results_path) if f.endswith(".csv")]

    if not csv_files:
        raise HTTPException(status_code=404, detail="No result files found")

    # Load the requested or first file
    target_file = None
    for f in csv_files:
        if f"episode{episode}" in f or f"Eval_episode{episode}" in f:
            target_file = f
            break

    if target_file is None:
        target_file = csv_files[0]

    try:
        df = pd.read_csv(os.path.join(results_path, target_file))

        # Calculate metrics if asset column exists
        metrics = None
        if "asset" in df.columns:
            asset_series = df["asset"].dropna()
            if len(asset_series) > 0:
                metrics = MetricsCalculator.calculate_all_metrics(
                    asset_series, asset_series.iloc[0]
                )

        return {
            "file": target_file,
            "total_rows": len(df),
            "columns": df.columns.tolist(),
            "metrics": metrics,
            "data_sample": df.head(100).to_dict(orient="records"),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chart/asset/{log_dir}")
async def get_asset_chart(log_dir: str, episode: int = Query(0)):
    """Get asset curve chart data."""
    results_path = os.path.join("log", log_dir)

    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="Log directory not found")

    try:
        # Find CSV file
        csv_files = [f for f in os.listdir(results_path) if f.endswith(".csv")]
        if not csv_files:
            raise HTTPException(status_code=404, detail="No result files found")

        df = pd.read_csv(os.path.join(results_path, csv_files[0]))

        generator = ChartGenerator()
        chart_data = generator.generate_asset_chart_data(df)

        return chart_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chart/actions/{log_dir}")
async def get_actions_chart(log_dir: str, episode: int = Query(0)):
    """Get candlestick chart with action markers."""
    results_path = os.path.join("log", log_dir)

    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="Log directory not found")

    try:
        csv_files = [f for f in os.listdir(results_path) if f.endswith(".csv")]
        if not csv_files:
            raise HTTPException(status_code=404, detail="No result files found")

        df = pd.read_csv(os.path.join(results_path, csv_files[0]))

        generator = ChartGenerator()
        chart_data = generator.generate_candlestick_chart_data(df)

        return chart_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chart/reward/{log_dir}")
async def get_reward_chart(log_dir: str, episode: int = Query(0)):
    """Get reward curve chart data."""
    results_path = os.path.join("log", log_dir)

    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="Log directory not found")

    try:
        csv_files = [f for f in os.listdir(results_path) if f.endswith(".csv")]
        if not csv_files:
            raise HTTPException(status_code=404, detail="No result files found")

        df = pd.read_csv(os.path.join(results_path, csv_files[0]))

        generator = ChartGenerator()
        chart_data = generator.generate_reward_chart_data(df)

        return chart_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chart/winrate/{log_dir}")
async def get_winrate_chart(
    log_dir: str,
    segments: int = Query(100, description="Number of segments"),
    seq_length: int = Query(10),
    reward_day: int = Query(2),
):
    """Get win rate analysis chart data."""
    results_path = os.path.join("log", log_dir)

    if not os.path.exists(results_path):
        raise HTTPException(status_code=404, detail="Log directory not found")

    try:
        csv_files = [f for f in os.listdir(results_path) if f.endswith(".csv")]
        if not csv_files:
            raise HTTPException(status_code=404, detail="No result files found")

        df = pd.read_csv(os.path.join(results_path, csv_files[0]))

        # Analyze win rates
        analyzer = WinRateAnalyzer(future_days=reward_day)
        win_rate_df = analyzer.analyze_segments(
            df, n_segments=segments, seq_length=seq_length, reward_day=reward_day
        )

        generator = ChartGenerator()
        chart_data = generator.generate_win_rate_chart_data(win_rate_df)

        return chart_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/logs")
async def list_log_directories():
    """List all available log directories."""
    log_base = "log"

    if not os.path.exists(log_base):
        return {"logs": []}

    logs = []
    for dir_name in os.listdir(log_base):
        dir_path = os.path.join(log_base, dir_name)
        if os.path.isdir(dir_path):
            csv_files = [f for f in os.listdir(dir_path) if f.endswith(".csv")]
            logs.append({"name": dir_name, "path": dir_path, "files": len(csv_files)})

    return {"logs": logs}


@router.get("/kline/{stock_code}")
async def get_kline_data(
    stock_code: str,
    dataset: str = Query("raw", description="raw, train, or test"),
    start_date: Optional[str] = Query(None, description="Filter start date YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="Filter end date YYYY-MM-DD"),
):
    """Get K-line data for a stock for visualization.

    Supports both index-based access (default) and date-based filtering.
    Returns dates in ISO format (YYYY-MM-DD) for consistent frontend handling.
    """
    config = SystemConfig()

    # Determine data path
    if dataset == "train":
        data_path = os.path.join(config.paths.train_dataset_path, f"{stock_code}.csv")
    elif dataset == "test":
        data_path = os.path.join(config.paths.test_dataset_path, f"{stock_code}.csv")
    else:
        data_path = os.path.join(config.paths.stock_data_path, f"{stock_code}.csv")

    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail=f"Data not found: {data_path}")

    try:
        df = read_stock_csv(data_path)

        # Find column names (Chinese or English)
        col_map = {}
        for cn, en in [
            ("\u65e5\u671f", "date"),
            ("\u5f00\u76d8", "open"),
            ("\u6536\u76d8", "close"),
            ("\u6700\u9ad8", "high"),
            ("\u6700\u4f4e", "low"),
            ("\u6210\u4ea4\u91cf", "volume"),
        ]:
            if cn in df.columns:
                col_map[en] = cn
            elif en in df.columns:
                col_map[en] = en
            elif en.capitalize() in df.columns:
                col_map[en] = en.capitalize()

        # Fallback: support common alternative date column names.
        if "date" not in col_map:
            for alt in ["trade_date", "datetime", "timestamp", "time", "day", "Date"]:
                if alt in df.columns:
                    col_map["date"] = alt
                    break

        # Parse date column to datetime for filtering
        date_col = col_map.get("date", "date")
        if date_col in df.columns:
            # Try to parse dates
            try:
                df["parsed_date"] = pd.to_datetime(df[date_col])
            except Exception:
                # If parsing fails, use string comparison
                df["parsed_date"] = df[date_col]

        # Apply date filter if provided
        if start_date and end_date and "parsed_date" in df.columns:
            try:
                start_dt = pd.to_datetime(start_date)
                end_dt = pd.to_datetime(end_date)
                mask = (df["parsed_date"] >= start_dt) & (df["parsed_date"] <= end_dt)
                df = df[mask].reset_index(drop=True)
            except Exception as e:
                print(f"[Backtest] Date filter error: {e}")

        # Build K-line data with standardized date format
        kline_data = []
        for i, row in df.iterrows():
            item = {"index": i}

            # Standardize date format to YYYY-MM-DD
            if "date" in col_map:
                raw_date = row[col_map["date"]]
                if pd.notna(raw_date):
                    try:
                        # Try parsing and formatting
                        dt = pd.to_datetime(raw_date)
                        item["date"] = dt.strftime("%Y-%m-%d")
                    except Exception:
                        # Fallback to string
                        item["date"] = str(raw_date)
                else:
                    item["date"] = str(raw_date)
            else:
                # Keep a stable x-axis key for frontend charts when source has no date column.
                item["date"] = str(i)

            if "open" in col_map:
                item["open"] = float(row[col_map["open"]])
            if "close" in col_map:
                item["close"] = float(row[col_map["close"]])
            if "high" in col_map:
                item["high"] = float(row[col_map["high"]])
            if "low" in col_map:
                item["low"] = float(row[col_map["low"]])
            if "volume" in col_map:
                item["volume"] = float(row[col_map["volume"]])

            kline_data.append(item)

        # Clean up temp column
        if "parsed_date" in df.columns:
            df.drop(columns=["parsed_date"], inplace=True)

        return {
            "stock_code": stock_code,
            "dataset": dataset,
            "total_rows": len(df),
            "date_range": {
                "start": kline_data[0].get("date") if kline_data else None,
                "end": kline_data[-1].get("date") if kline_data else None,
            },
            "columns": list(df.columns),
            "data": kline_data,
        }

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


async def _run_range_backtest_with_env(
    session_id: str, request: RangeBacktestRequest
) -> dict:
    """
    使用 SingleStockDayEnv 环境类运行回测。

    这是推荐的回测方式，确保与训练模块使用完全相同的：
    - 数据加载逻辑
    - 状态归一化
    - 交易执行逻辑
    - 奖励计算

    Args:
        session_id: 回测会话ID
        request: RangeBacktestRequest

    Returns:
        回测结果字典
    """
    from datetime import datetime

    # 获取 session 管理器（仅在 session_id 提供时使用）
    manager = get_session_manager()
    if session_id:
        session = manager.get_session(session_id)
        if not session:
            raise HTTPException(
                status_code=404, detail=f"Session {session_id} not found"
            )
        # 开始 session
        manager.start_session(session_id)

    _ensure_ppo_model_path(request)

    try:
        print(f"[Backtest Range] 使用 SingleStockDayEnv 环境类运行回测...")
        print(f"[Backtest Range] model_path={request.model_path}")
        print(f"[Backtest Range] stock_code={request.stock_code}")
        print(
            f"[Backtest Range] start_date={request.start_date}, end_date={request.end_date}"
        )

        # Load checkpoint config first so env seq_length matches training for iTransformer
        model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
        if not model_config_dict:
            raise HTTPException(
                status_code=400, detail="Failed to load model config from checkpoint"
            )

        architecture = model_config_dict.get("architecture", "lstm_base")
        checkpoint_seq_len = model_config_dict.get("seq_len", request.seq_length)
        return_prediction_config = PPOAgent.return_prediction_config_from_checkpoint(
            model_config_dict
        )
        if architecture == "itransformer" and checkpoint_seq_len != request.seq_length:
            print(
                f"[Backtest Range] Warning: iTransformer checkpoint seq_len={checkpoint_seq_len}, "
                f"but request seq_length={request.seq_length}. Using checkpoint seq_len."
            )
        effective_seq_len = (
            checkpoint_seq_len if architecture == "itransformer" else request.seq_length
        )

        # 使用工厂函数创建环境（自动处理日期范围）
        env = create_backtest_env(
            stock_code=request.stock_code,
            seq_length=effective_seq_len,
            initial_balance=request.initial_balance,
            initial_stock_owned=request.initial_stock_owned,
            dataset=request.dataset,
            start_date=request.start_date,
            end_date=request.end_date,
        )
        if return_prediction_config is not None:
            env.return_pred_horizons = tuple(return_prediction_config.horizons)
            env.return_pred_threshold = float(
                getattr(return_prediction_config, "threshold_return", 0.20)
            )

        # 创建 agent
        from core.config import ModelConfig

        model_config = ModelConfig(
            architecture=architecture,
            hidden_dim=model_config_dict.get("hidden_dim", 256),
            dropout=model_config_dict.get(
                "dropout", model_config_dict.get("dropout_lstm", 0.2)
            ),
            residual_num_lstm=model_config_dict.get("residual_num_lstm", 3),
            residual_num_fc=model_config_dict.get("residual_num_fc", 3),
            n_heads=model_config_dict.get("n_heads", 8),
            d_ff=model_config_dict.get("d_ff", 512),
            e_layers=model_config_dict.get("e_layers", 3),
        )
        model_config.seq_len = effective_seq_len

        # Validate / align env features with checkpoint feature order
        train_feature_names = model_config_dict.get("feature_names")
        if train_feature_names:
            env_features = env.df.columns.tolist()
            missing = [c for c in train_feature_names if c not in env_features]
            if missing:
                raise HTTPException(
                    status_code=400,
                    detail=f"Backtest data missing columns required by model: {missing}",
                )

            if env_features != train_feature_names:
                print(f"[Backtest Range] Reordering env features to match checkpoint.")
                env.df = env.df[train_feature_names]
                env.price_col_map = env._resolve_price_columns(list(env.df.columns))
                env.observation_space.shape = (
                    env.seq_length,
                    len(train_feature_names) + 3,  # +3 for stock_owned, balance, and gap
                )

        # 环境输出维度（包含账户特征）
        state_dim = env.observation_space.shape[1]
        checkpoint_input_dim = model_config_dict.get("input_dim")
        if checkpoint_input_dim and checkpoint_input_dim != state_dim:
            # Try to adapt: if checkpoint expects fewer dims, disable gap feature
            if checkpoint_input_dim == state_dim - 1:
                # Model trained without gap feature — disable gap in env
                print(f"[Backtest Range] Model has no gap feature (dim={checkpoint_input_dim}), disabling gap in env (current={state_dim})")
                env._disable_gap = True
                env.observation_space.shape = (
                    env.seq_length,
                    checkpoint_input_dim,
                )
                state_dim = checkpoint_input_dim
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Checkpoint input_dim={checkpoint_input_dim} does not match "
                        f"backtest state_dim={state_dim}. "
                        f"Feature set or seq_length is inconsistent with training."
                    ),
                )

        agent = PPOAgent(
            state_dim=state_dim,
            model_config=model_config,
            continuous=True,
            return_prediction_config=return_prediction_config,
        )
        agent.load(request.model_path, load_actor_only=True)

        # 设置不确定性估计
        env.set_policy_for_uncertainty(agent.policy_old, agent.device)

        # 获取有效的回测范围
        backtest_start = (
            env.backtest_start if hasattr(env, "backtest_start") else effective_seq_len
        )
        backtest_end = (
            env.backtest_end if hasattr(env, "backtest_end") else len(env.df) - 1
        )

        # Build raw OHLC lookup for accurate candle rendering (avoid feature/column issues)
        raw_ohlc_map = {}
        try:
            raw_df = read_stock_csv(
                os.path.join(
                    SystemConfig().paths.stock_data_path, f"{request.stock_code}.csv"
                )
            )
            col_map = {}
            for cn, en in [
                ("\u65e5\u671f", "date"),
                ("\u5f00\u76d8", "open"),
                ("\u6536\u76d8", "close"),
                ("\u6700\u9ad8", "high"),
                ("\u6700\u4f4e", "low"),
                ("\u6210\u4ea4\u91cf", "volume"),
            ]:
                if cn in raw_df.columns:
                    col_map[en] = cn
                elif en in raw_df.columns:
                    col_map[en] = en
                elif en.capitalize() in raw_df.columns:
                    col_map[en] = en.capitalize()

            if "date" in col_map:
                for _, row in raw_df.iterrows():
                    raw_date = row[col_map["date"]]
                    if pd.notna(raw_date):
                        try:
                            dt = pd.to_datetime(raw_date).strftime("%Y-%m-%d")
                        except Exception:
                            dt = str(raw_date)
                    else:
                        dt = str(raw_date)
                    raw_ohlc_map[dt] = {
                        "open": float(row[col_map["open"]])
                        if "open" in col_map
                        else None,
                        "close": float(row[col_map["close"]])
                        if "close" in col_map
                        else None,
                        "high": float(row[col_map["high"]])
                        if "high" in col_map
                        else None,
                        "low": float(row[col_map["low"]]) if "low" in col_map else None,
                        "volume": float(row[col_map["volume"]])
                        if "volume" in col_map
                        else 0.0,
                    }
        except Exception as e:
            print(f"[Backtest] Warning: Failed to build raw OHLC map: {e}")

        # 2. 重置环境到起始状态
        state = env.reset_for_backtest(backtest_start)

        # Buy & Hold 基准初始化（与环境类中的计算方式一致）
        first_price = (
            env._get_price_value(backtest_start - 1, "close")
            if backtest_start > 0
            else env._get_price_value(0, "close")
        )
        # 使用与环境类相同的方式：允许分数股，初始资产全仓买入
        bh_shares = env.benchmark_shares  # 使用环境类的计算值
        bh_remaining_cash = 0  # 环境类假设全仓买入，无剩余现金
        bh_initial_asset = bh_shares * first_price

        results = []

        # 3. 回测循环
        for i in range(backtest_start, backtest_end + 1):
            step_start_time = time.time()
            # 获取动作
            action = agent.select_action(state, deterministic=request.deterministic)
            return_pred_probs = None
            if getattr(agent, "use_return_prediction", False):
                try:
                    with torch.no_grad():
                        state_tensor = torch.as_tensor(
                            state, dtype=torch.float32, device=agent.device
                        )
                        if state_tensor.dim() == 2:
                            state_tensor = state_tensor.unsqueeze(0)
                        pred_logits = agent.policy_old.predict_returns(state_tensor)
                        if pred_logits is not None:
                            return_pred_probs = _format_return_prediction_outputs(
                                pred_logits,
                                return_prediction_config,
                            )
                except Exception as e:
                    print(f"[Backtest Range] Return prediction failed at step {i}: {e}")

            # 记录执行前持仓，用于计算成交
            prev_stock = env.stock_owned

            # 执行 step（使用环境类的交易逻辑）
            next_state, reward, terminated, truncated, info = env.step_for_backtest(
                action
            )

            # [调试日志] 验证 asset 更新
            print(
                f"[Backtest Env] Step {i}: action={action:.4f}, balance={env.balance:.2f}, "
                f"stock={env.stock_owned}, asset={env.asset:.2f}, reward={reward:.4f}"
            )
            print(f"[Backtest Env]   info['asset']={info.get('asset', 'N/A')}")

            # 资产/基准估值价格使用环境口径（含offset），图表展示使用原始CSV价格
            close_price_for_asset = info.get(
                "close_price", env._get_price_value(i, "close")
            )

            # 优先使用原始CSV OHLC（与K线展示一致）
            date_key = env.dates[i] if i < len(env.dates) else str(i)
            ohlc_raw = raw_ohlc_map.get(date_key)
            if ohlc_raw:
                open_price = ohlc_raw.get("open", close_price_for_asset)
                close_price_for_chart = ohlc_raw.get("close", close_price_for_asset)
                high_price = ohlc_raw.get("high", close_price_for_chart)
                low_price = ohlc_raw.get("low", close_price_for_chart)
                volume = ohlc_raw.get("volume", 0.0)
            else:
                # fallback to env prices
                try:
                    open_price = env._get_price_value(i, "open")
                    high_price = env._get_price_value(i, "high")
                    low_price = env._get_price_value(i, "low")
                    volume = (
                        env._get_price_value(i, "volume")
                        if hasattr(env, "_get_price_value")
                        else 0
                    )
                except Exception as e:
                    print(
                        f"[Backtest] Warning: Failed to get OHLC data for step {i}: {e}"
                    )
                    open_price = high_price = low_price = close_price_for_asset
                    volume = 0
                close_price_for_chart = close_price_for_asset

            # 确定操作类型（基于实际成交）
            stock_change = env.stock_owned - prev_stock
            if stock_change > 0:
                action_type = "buy"
                trade_shares = stock_change
            elif stock_change < 0:
                action_type = "sell"
                trade_shares = -stock_change
            else:
                action_type = "hold"
                trade_shares = 0

            # 记录结果
            prev_asset_for_change = (
                results[-1]["asset"] if results else env.initial_asset
            )
            result_row = {
                "index": i,
                "date": env.dates[i] if i < len(env.dates) else str(i),
                "open": open_price,  # 修复：使用原始开盘价
                "close": close_price_for_chart,
                "high": high_price,  # 修复：使用原始最高价
                "low": low_price,  # 修复：使用原始最低价
                "volume": volume,  # 修复：使用原始成交量
                "action": float(action),
                "action_type": action_type,
                "trade_shares": trade_shares,
                "trade_value": trade_shares * open_price if trade_shares > 0 else 0,
                "balance": env.balance,
                "stock_owned": env.stock_owned,
                "asset": env.asset,
                "baseline_asset": bh_shares * close_price_for_asset + bh_remaining_cash,
                "asset_change": env.asset - prev_asset_for_change,
                "close_asset_basis": close_price_for_asset,
                "close_chart_basis": close_price_for_chart,
            }
            if return_pred_probs is not None:
                result_row["return_pred"] = [float(x) for x in return_pred_probs]
                result_row["return_pred_horizons"] = list(
                    getattr(agent, "return_pred_horizons", ())
                )
                result_row["return_pred_threshold"] = float(
                    getattr(env, "return_pred_threshold", 0.20)
                )
            if "return_targets" in info:
                result_row["return_targets"] = [
                    float(x) for x in info.get("return_targets", [])
                ]
            if "return_masks" in info:
                result_row["return_masks"] = [
                    float(x) for x in info.get("return_masks", [])
                ]
            results.append(result_row)

            step_time_ms = (time.time() - step_start_time) * 1000

            # 更新 session 状态（实时进度）
            if session_id:
                # 检查是否取消
                if session.cancel_requested:
                    print(f"[Backtest Range] Cancelled by user at step {i}")
                    break

                # 更新进度
                step_count = i - backtest_start + 1
                total_steps = backtest_end - backtest_start + 1

                session.latest_step_data = result_row
                session.update_progress(
                    current_step=step_count,
                    total_steps=total_steps,
                    current_date=result_row["date"],
                    step_time_ms=step_time_ms,
                )

                # 保存状态（内部有频率限制）
                manager.save_progress(session_id)

                # 【修复】推送进度事件到 SSE
                _publish_backtest_event(
                    session_id,
                    "progress",
                    session.to_progress_dict()
                )

                # 【关键修复】让出事件循环，允许WebSocket轮询执行
                # 每10步yield一次，平衡性能和实时性
                if step_count % 10 == 0:
                    await asyncio.sleep(0)

            # 更新状态
            state = next_state

            if terminated:
                break

        # 4. 计算指标
        if results:
            initial_asset = env.initial_asset
            final_asset = results[-1]["asset"]
            total_return = ((final_asset - initial_asset) / initial_asset) * 100

            # 最大回撤
            assets = [r["asset"] for r in results]
            peak = assets[0]
            max_dd = 0
            for a in assets:
                if a > peak:
                    peak = a
                dd = (peak - a) / peak * 100
                if dd > max_dd:
                    max_dd = dd

            # 交易统计
            buy_count = sum(1 for r in results if r["action_type"] == "buy")
            sell_count = sum(1 for r in results if r["action_type"] == "sell")

            # 基准指标
            baseline_final = results[-1]["baseline_asset"]
            baseline_return = (
                (baseline_final - bh_initial_asset) / bh_initial_asset
            ) * 100

            metrics = {
                "initial_asset": round(initial_asset, 2),
                "final_asset": round(final_asset, 2),
                "total_return": round(total_return, 2),
                "max_drawdown": round(max_dd, 2),
                "trading_days": len(results),
                "buy_count": buy_count,
                "sell_count": sell_count,
                "baseline_initial": round(bh_initial_asset, 2),
                "baseline_final": round(baseline_final, 2),
                "baseline_return": round(baseline_return, 2),
                "excess_return": round(total_return - baseline_return, 2),
            }
        else:
            metrics = {}

        # 5. 保存结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir_name = f"backtest_{request.stock_code}_{timestamp}"
        log_path = os.path.join("log", log_dir_name)
        os.makedirs(log_path, exist_ok=True)

        results_df = pd.DataFrame(results)
        csv_path = os.path.join(log_path, f"Backtest_{request.stock_code}_results.csv")
        results_df.to_csv(csv_path, index=False)

        result = {
            "status": "success",
            "stock_code": request.stock_code,
            "agent_type": "ppo",
            "use_env_class": True,
            "range": {"start": backtest_start, "end": backtest_end},
            "metrics": metrics,
            "results": results,
            "log_dir": log_dir_name,
        }

        # 更新 session 状态（仅当 session_id 提供时）
        if session_id:
            manager.complete_session(session_id, result=result)

            # 【修复】推送完成事件到 SSE
            _publish_backtest_event(
                session_id,
                "completed",
                session.to_complete_dict()
            )

            print(
                f"[Backtest Range] Completed: session={session_id}, use_env_class=True, total_return={metrics.get('total_return', 'N/A')}%"
            )

        return result

    except Exception as e:
        import traceback

        traceback.print_exc()
        if session_id:
            manager.complete_session(session_id, error=str(e))

            # 【修复】推送错误事件到 SSE
            _publish_backtest_event(
                session_id,
                "error",
                {
                    "type": "error",
                    "session_id": session_id,
                    "status": "failed",
                    "error": str(e)
                }
            )

        raise HTTPException(status_code=500, detail=str(e))


@router.post("/run-range")
async def run_range_backtest(request: RangeBacktestRequest):
    """
    Run backtest on a specific data range.
    Returns detailed step-by-step results for visualization.

    PPO agent 使用 SingleStockDayEnv 环境类确保与训练一致。
    LLM agent 使用旧实现。
    """
    import numpy as np

    is_llm_agent = request.agent_type.lower() == "llm"

    # PPO agent 强制使用环境类，LLM agent 使用旧实现
    if not is_llm_agent:
        return await _run_range_backtest_with_env(None, request)

    # Validation based on agent type
    if is_llm_agent:
        # LLM agent doesn't need model_path
        pass
    else:
        # PPO agent requires model_path
        _ensure_ppo_model_path(request)

    try:
        config = SystemConfig()

        # 使用统一的数据加载函数（与训练模块一致）
        # 获取模型训练时的特征顺序（如果是PPO且有checkpoint）
        train_feature_names = None
        if not is_llm_agent and request.model_path:
            model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
            if model_config_dict:
                train_feature_names = model_config_dict.get("feature_names")

        try:
            # 强制使用 "raw" 数据以确保与前端K线显示的日期范围一致
            # 避免使用 request.dataset（可能是 "test"）导致数据源不一致
            df, dates, dropped_rows = load_stock_data(
                stock_code=request.stock_code,
                dataset="raw",  # 强制使用全量数据
                stock_data_path=config.paths.stock_data_path,
                feature_names=train_feature_names,
                return_dates=True,
            )
            print(
                f"[Backtest] 使用全量数据: {len(df)} 行, warmup删除 {dropped_rows} 行"
            )
            print(
                f"[Backtest] 数据日期范围: {dates[0]} ~ {dates[-1] if dates else 'N/A'}"
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

        # Validate range (adjust for dropped warmup rows)
        if request.start_index is not None and request.start_index < request.seq_length:
            request.start_index = request.seq_length
        if request.end_index is not None and request.end_index > len(df):
            request.end_index = len(df)
        if request.start_index is not None and request.end_index is not None and request.start_index >= request.end_index:
            raise HTTPException(status_code=400, detail="Invalid range")

        # 为了保持K线图渲染，我们需要从原始数据中提取OHLCV
        raw_df = read_stock_csv(
            os.path.join(config.paths.stock_data_path, f"{request.stock_code}.csv")
        )
        # 跳过warmup行以对齐
        raw_df = raw_df.iloc[dropped_rows:].reset_index(drop=True)
        print(f"[Backtest] 原始数据行数(跳过warmup后): {len(raw_df)} 行")

        col_map = {}
        for cn, en in [
            ("\u65e5\u671f", "date"),
            ("\u5f00\u76d8", "open"),
            ("\u6536\u76d8", "close"),
            ("\u6700\u9ad8", "high"),
            ("\u6700\u4f4e", "low"),
            ("\u6210\u4ea4\u91cf", "volume"),
            ("\u6210\u4ea4\u989d", "amount"),
            ("\u632f\u5e45", "amplitude"),
            ("\u6da8\u8dcc\u5e45", "pct_change"),
            ("\u6da8\u8dcc\u989d", "change"),
            ("\u6362\u624b\u7387", "turnover"),
        ]:
            if cn in raw_df.columns:
                col_map[en] = cn
            elif en in raw_df.columns:
                col_map[en] = en

        close_col = col_map.get("close", "close")
        open_col = col_map.get("open", close_col)  # Use open price, fallback to close

        # Feature columns are now directly from the unified loader
        feature_cols = list(df.columns)

        print(
            f"[Backtest] Feature columns ({len(feature_cols)}): {feature_cols[:10]}..."
        )

        # Initialize agent based on agent_type
        is_llm_agent = request.agent_type.lower() == "llm"

        # Get state_dim from checkpoint (training时的input_dim)，而不是dataframe列数
        checkpoint_input_dim = None
        if not is_llm_agent and request.model_path:
            model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
            if model_config_dict:
                checkpoint_input_dim = model_config_dict.get("input_dim")
                print(
                    f"[Backtest] Checkpoint input_dim from training: {checkpoint_input_dim}"
                )
                print(f"[Backtest] Feature cols count from data: {len(feature_cols)}")

        if checkpoint_input_dim and checkpoint_input_dim > len(feature_cols):
            # 模型训练时使用了account features（stock_owned + balance）
            state_dim = checkpoint_input_dim
            print(
                f"[Backtest] Using checkpoint input_dim={state_dim} (includes account features)"
            )
        else:
            # 没有account features 或 没有checkpoint
            state_dim = len(feature_cols)
            print(f"[Backtest] Using feature_cols count as state_dim={state_dim}")

        if is_llm_agent:
            # LLM Agent initialization
            from core.config import LLMConfig

            # Load config: prefer profile_id, fallback to legacy method
            # 支持自定义 system_prompt 覆盖默认值
            if request.llm_profile_id:
                saved_llm_config = get_llm_config_dict(
                    profile_id=request.llm_profile_id,
                    custom_system_prompt=request.system_prompt
                )
                print(
                    f"[Backtest] Loading LLM config from profile: {request.llm_profile_id}"
                )
            else:
                saved_llm_config = get_llm_config_dict(
                    custom_system_prompt=request.system_prompt
                )
                print(f"[Backtest] Loading LLM config from legacy config file")

            # Validate API key
            if not saved_llm_config.get("api_key"):
                raise HTTPException(
                    status_code=400,
                    detail="LLM API key not configured. Please configure LLM settings first.",
                )

            llm_config = LLMConfig(
                api_base_url=request.llm_api_base
                or saved_llm_config.get("api_base_url", "https://api.openai.com/v1"),
                api_key=saved_llm_config.get("api_key", ""),  # Always use saved API key
                model=request.llm_model or saved_llm_config.get("model", "gpt-4o-mini"),
                temperature=request.llm_temperature
                if request.llm_temperature is not None
                else saved_llm_config.get("temperature", 0.1),
                include_history_days=saved_llm_config.get("include_history_days", 30),
                system_prompt=saved_llm_config.get("system_prompt", LLMConfig.system_prompt),
            )

            agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)
            actual_seq_len = request.seq_length
            uncertainty_estimator = None  # LLM agent不使用不确定性估计

            print(
                f"[Backtest] Using LLM Agent: model={llm_config.model}, api_base={llm_config.api_base_url}"
            )
        else:
            # PPO Agent initialization (original logic)
            # Try to load model config from checkpoint
            model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
            if model_config_dict:
                from core.config import ModelConfig

                architecture = model_config_dict.get("architecture", "lstm_base")
                checkpoint_seq_len = model_config_dict.get(
                    "seq_len", request.seq_length
                )

                # For iTransformer, seq_len must match training seq_len (due to nn.Linear(seq_len, d_model))
                if architecture == "itransformer":
                    if checkpoint_seq_len != request.seq_length:
                        print(
                            f"[Backtest] Warning: iTransformer model was trained with seq_len={checkpoint_seq_len}, "
                            f"but request has seq_length={request.seq_length}. Using checkpoint's seq_len."
                        )
                    actual_seq_len = checkpoint_seq_len
                else:
                    actual_seq_len = request.seq_length

                model_config = ModelConfig(
                    architecture=architecture,
                    hidden_dim=model_config_dict.get("hidden_dim", 256),
                    dropout=model_config_dict.get(
                        "dropout", model_config_dict.get("dropout_lstm", 0.2)
                    ),
                    residual_num_lstm=model_config_dict.get("residual_num_lstm", 3),
                    residual_num_fc=model_config_dict.get("residual_num_fc", 3),
                    n_heads=model_config_dict.get("n_heads", 8),
                    d_ff=model_config_dict.get("d_ff", 512),
                    e_layers=model_config_dict.get("e_layers", 3),
                )
                model_config.seq_len = actual_seq_len

                # Feature Validation & Alignment
                train_feature_names = model_config_dict.get("feature_names")
                train_input_dim = model_config_dict.get("input_dim")

                print(
                    f"[Backtest] Loading model: architecture={architecture}, seq_len={actual_seq_len}, "
                    f"state_dim={state_dim}, hidden_dim={model_config.hidden_dim}"
                )

                if train_feature_names:
                    print(
                        f"[Backtest] Validating features against training requirements..."
                    )
                    missing_cols = [
                        col for col in train_feature_names if col not in df.columns
                    ]
                    if missing_cols:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Backtest data missing columns required by model: {missing_cols}",
                        )

                    # Check for extra columns that might confuse the model if we don't filter
                    # But more importantly, we MUST preserve the order
                    if feature_cols != train_feature_names:
                        print(
                            f"[Backtest] Reordering features to match training order."
                        )
                        print(f"  Training: {train_feature_names}")
                        print(f"  Backtest: {feature_cols}")

                        # Update feature_cols to match training order exacty
                        feature_cols = train_feature_names

                        # Re-verify state_dim - only update if original didn't include account features
                        # checkpoint_input_dim > len(feature_cols) means account features are included
                        if checkpoint_input_dim and checkpoint_input_dim > len(
                            feature_cols
                        ):
                            # 保留 checkpoint 中的 input_dim（包含account features）
                            if len(feature_cols) != state_dim - 2:
                                print(
                                    f"[Backtest] Feature count mismatch but keeping state_dim={state_dim} (includes account features)"
                                )
                        elif len(feature_cols) != state_dim:
                            print(
                                f"[Backtest] Warning: feature count {len(feature_cols)} != state_dim {state_dim} from checkpoint."
                            )
                            state_dim = len(feature_cols)

                elif train_input_dim and train_input_dim != len(feature_cols):
                    print(
                        f"[Backtest] WARNING: Input dimension mismatch! Model expects {train_input_dim}, got {len(feature_cols)}."
                    )
                    if architecture == "itransformer":
                        print(
                            "[Backtest] CRITICAL Warning: iTransformer will consume incorrect features without erroring!"
                        )

                agent = PPOAgent(
                    state_dim=state_dim,
                    model_config=model_config,
                    continuous=True,
                    return_prediction_config=PPOAgent.return_prediction_config_from_checkpoint(
                        model_config_dict
                    ),
                )
            else:
                # Fallback to default config for legacy models
                actual_seq_len = (
                    request.seq_length
                )  # No checkpoint config, use request value
                agent = PPOAgent(state_dim=state_dim, continuous=True)

            agent.load(
                request.model_path, load_actor_only=True
            )  # 只加载 actor 用于回测

            # === 不确定性建模 (仅PPO) ===
            from core.uncertainty import UncertaintyEstimator, UncertaintyConfig

            uncertainty_config = UncertaintyConfig(
                enabled=request.uncertainty_enabled
                if request.uncertainty_enabled is not None
                else True,
                perturbation_ratio=request.uncertainty_perturbation_ratio
                if request.uncertainty_perturbation_ratio is not None
                else 0.01,
                shrink_factor=request.uncertainty_shrink_factor
                if request.uncertainty_shrink_factor is not None
                else 1.5,
                num_perturbations=request.uncertainty_num_perturbations
                if request.uncertainty_num_perturbations is not None
                else 10,
            )
            uncertainty_estimator = UncertaintyEstimator(
                uncertainty_config, agent.device
            )
            uncertainty_estimator.set_policy(agent.policy_old)
            print(
                f"[Backtest] Uncertainty estimation enabled={uncertainty_config.enabled}, shrink_factor={uncertainty_config.shrink_factor}"
            )

        # Run backtest
        balance = request.initial_balance
        stock_owned = request.initial_stock_owned

        results = []

        # Use seq_len from checkpoint (for iTransformer compatibility) or request
        backtest_seq_len = actual_seq_len

        # Calculate price offset for stocks with negative prices (from forward adjustment)
        # Use cache to avoid recalculating on every backtest
        offset_cache = get_price_offset_cache()
        if offset_cache.has(request.stock_code):
            price_offset = offset_cache.get(request.stock_code)
            if price_offset > 0:
                print(
                    f"[Backtest] Using cached price offset for {request.stock_code}: {price_offset}"
                )
        else:
            # Calculate offset based on full data
            price_offset = calculate_price_offset(df)
            offset_cache.set(request.stock_code, price_offset)
            if price_offset > 0:
                print(
                    f"[Backtest] Calculated and cached price offset for {request.stock_code}: {price_offset}"
                )

        # Boundary protection: ensure start_index >= seq_length
        if request.start_index is None:
            request.start_index = backtest_seq_len
        if request.end_index is None:
            request.end_index = len(df)
        actual_start = max(request.start_index, backtest_seq_len)
        if actual_start != request.start_index:
            print(
                f"[Backtest] Adjusted start_index from {request.start_index} to {actual_start} (seq_length={backtest_seq_len})"
            )

        # Buy and Hold baseline: 在回测开始时全仓买入
        first_price = float(raw_df.iloc[actual_start][close_col])
        bh_shares = int(
            request.initial_balance
            // (first_price * (1 + ActionSpaceConfig.TRANSACTION_FEE))
        )
        bh_remaining_cash = request.initial_balance - bh_shares * first_price * (
            1 + ActionSpaceConfig.TRANSACTION_FEE
        )
        bh_initial_asset = bh_shares * first_price + bh_remaining_cash

        for i in range(actual_start, request.end_index):
            # Prepare state with correct seq_len
            window_df = df.iloc[i - backtest_seq_len : i][feature_cols].copy()

            # Use centralized StateNormalizer for consistent scaling with training
            normalizer = get_state_normalizer()

            # Set price offset for stocks with negative prices (from forward adjustment)
            normalizer.set_price_offset(price_offset)

            # Check if model expects account features
            # 关键修复：通过 checkpoint 的 input_dim 直接判断，而不是通过 diff 推断
            if checkpoint_input_dim and checkpoint_input_dim == len(feature_cols) + 2:
                # 模型训练时使用了account features，状态包含：市场特征 + stock_owned + balance
                model_expects_account_features = True
            else:
                model_expects_account_features = False

            if model_expects_account_features:
                # 强制计算gap特征（使用共用工具函数）
                gap = calculate_gap(raw_df, i, price_offset=price_offset)

                # Normalize with account features and gap
                state = normalizer.normalize_with_account(
                    window_df, stock_owned, balance, gap=gap
                )
                if i == actual_start:
                    print(
                        f"[Backtest] Using normalize_with_account: features={len(feature_cols)}, account=2, gap=1, total={len(feature_cols) + 3}"
                    )
            else:
                # Normalize without account features
                state = normalizer.normalize_array(window_df)
                if i == actual_start:
                    print(
                        f"[Backtest] Using normalize_array: features={len(feature_cols)}"
                    )

            # T日开盘成交：交易用open，结算用close
            open_price = (
                float(raw_df.iloc[i][open_col])
                if open_col in raw_df.columns
                else float(raw_df.iloc[i][close_col])
            )
            close_price = (
                float(raw_df.iloc[i][close_col])
                if close_col in raw_df.columns
                else open_price
            )
            prev_close_price = close_price
            if i > 0 and close_col in raw_df.columns:
                prev_close_price = float(raw_df.iloc[i - 1][close_col])

            # Set LLM agent context for prompt building
            if is_llm_agent:
                _set_llm_context_for_trade_day(
                    agent,
                    market_data=raw_df,
                    price_data=raw_df,
                    trade_idx=i,
                    stock_code=request.stock_code,
                    balance=balance,
                    stock_owned=stock_owned,
                    close_col=close_col,
                    open_col=open_col,
                    dates=dates,
                )

            # Get action
            action = agent.select_action(state, deterministic=request.deterministic)
            if is_llm_agent:
                parse_failure = _llm_parse_failure_message(agent)
                if parse_failure:
                    raise Exception(parse_failure)

            # Apply uncertainty adjustment for PPO agent
            if uncertainty_estimator is not None and isinstance(
                action, (int, float, np.floating, np.integer)
            ):
                original_action = action
                uncertainty, action = uncertainty_estimator.estimate_and_adjust(
                    state, float(action)
                )
                if i < actual_start + 3:  # Debug first few steps
                    print(
                        f"[Backtest Debug] Uncertainty adjustment: original={original_action:.4f}, adjusted={action:.4f}, uncertainty={uncertainty:.4f}"
                    )

            # Debug: log first few actions and state info
            if i < actual_start + 3:
                print(
                    f"[Backtest Debug] Step {i}: state.shape={state.shape}, action={action}, type={type(action)}"
                )
                # Enhanced diagnostics: check for NaN, print value ranges
                nan_count = np.isnan(state).sum()
                print(
                    f"[Backtest Debug] Step {i}: NaN count={nan_count}, min={state.min():.4f}, max={state.max():.4f}, mean={state.mean():.4f}"
                )
                # Print column-wise ranges for first step only
                if i == actual_start:
                    print(f"[Backtest Debug] Feature column order: {feature_cols}")
                    if hasattr(agent, "state_dim"):
                        print(
                            f"[Backtest Debug] agent.state_dim={agent.state_dim}, actual state cols={state.shape[1]}"
                        )
                    for col_idx in range(min(5, state.shape[1])):  # First 5 columns
                        col_data = state[:, col_idx]
                        print(
                            f"[Backtest Debug]   Col {col_idx}: min={col_data.min():.4f}, max={col_data.max():.4f}"
                        )

            prev_asset = balance + stock_owned * prev_close_price

            # Execute action - now handles continuous actions [-1, 1]
            # Use centralized ActionSpaceConfig for consistent thresholds
            action_type = "hold"
            trade_shares = 0
            trade_value = 0

            # Continuous action: action is a float in [-1, 1]
            # Positive = buy, Negative = sell, Near zero = hold

            # Debug: Log action details
            print(f"[Backtest-Debug] action={action}, type={type(action).__name__}")

            # Fixed: Support numpy types and any numeric type
            action_valid = isinstance(
                action, (int, float, np.floating, np.integer)
            ) or (hasattr(action, "__float__") and -1.0 <= float(action) <= 1.0)
            print(
                f"[Backtest-Debug] action_valid={action_valid}, is_hold={ActionSpaceConfig.is_hold_action(action) if action_valid else 'N/A'}"
            )

            if action_valid:
                if ActionSpaceConfig.is_hold_action(action):
                    action_type = "hold"
                    print(
                        f"[Backtest-Debug] Action identified as HOLD (abs(action)={abs(float(action)):.4f} < {ActionSpaceConfig.HOLD_THRESHOLD})"
                    )
                elif ActionSpaceConfig.is_buy_action(action):
                    # Buy: use action% of available balance
                    buy_pct = float(action)
                    if open_price > 0 and balance > 0:
                        max_buyable = int(
                            balance
                            / (open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE))
                        )
                        # Use round() instead of int() to fix edge case where max_buyable=1 and pct<1
                        trade_shares = round(max_buyable * buy_pct)
                        # Ensure at least 1 share if model wants to buy and has enough cash
                        if (
                            trade_shares == 0
                            and max_buyable >= 1
                            and buy_pct > ActionSpaceConfig.HOLD_THRESHOLD
                        ):
                            trade_shares = 1
                        if trade_shares > 0:
                            action_type = "buy"
                            trade_value = (
                                trade_shares
                                * open_price
                                * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                            )
                            balance -= trade_value
                            stock_owned += trade_shares
                            print(
                                f"[Backtest-Debug] BUY executed: shares={trade_shares}, value={trade_value:.2f}, balance={balance:.2f}"
                            )
                        else:
                            print(
                                f"[Backtest-Debug] BUY skipped: trade_shares=0, max_buyable={max_buyable}, buy_pct={buy_pct:.4f}"
                            )
                            # Debug: want to buy but can't
                            if i < actual_start + 10:
                                print(
                                    f"[Backtest Debug] Step {i}: action={action:.4f} wants buy, but max_buyable={max_buyable}, trade_shares=0"
                                )
                    else:
                        print(
                            f"[Backtest-Debug] BUY skipped: current_price={open_price}, balance={balance}"
                        )
                else:  # Sell action
                    # Sell: sell |action|% of holdings
                    sell_pct = abs(float(action))
                    # Use round() instead of int() for consistency with buy logic
                    trade_shares = round(stock_owned * sell_pct)
                    # Ensure at least 1 share if model wants to sell and has holdings
                    if (
                        trade_shares == 0
                        and stock_owned >= 1
                        and sell_pct > ActionSpaceConfig.HOLD_THRESHOLD
                    ):
                        trade_shares = 1
                    if trade_shares > 0:
                        action_type = "sell"
                        trade_value = (
                            trade_shares
                            * open_price
                            * (1 - ActionSpaceConfig.TRANSACTION_FEE)
                        )
                        balance += trade_value
                        stock_owned -= trade_shares
                        print(
                            f"[Backtest-Debug] SELL executed: shares={trade_shares}, value={trade_value:.2f}, balance={balance:.2f}"
                        )
                    else:
                        print(
                            f"[Backtest-Debug] SELL skipped: trade_shares=0, stock_owned={stock_owned}, sell_pct={sell_pct:.4f}"
                        )
                        # Debug: want to sell but can't
                        if i < actual_start + 10:
                            print(
                                f"[Backtest Debug] Step {i}: action={action:.4f} wants sell, but stock_owned={stock_owned}, trade_shares=0"
                            )
            else:
                # Fallback for discrete actions (legacy support)
                action = int(action)
                if action == 0:
                    action_type = "hold"
                elif 1 <= action <= 10:
                    buy_pct = action * 0.1
                    if open_price > 0:
                        max_buyable = balance // (
                            open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                        )
                        trade_shares = int(max_buyable * buy_pct)
                        if trade_shares > 0:
                            action_type = "buy"
                            trade_value = (
                                trade_shares
                                * open_price
                                * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                            )
                            balance -= trade_value
                            stock_owned += trade_shares
                elif 11 <= action <= 20:
                    sell_pct = (action - 10) * 0.1
                    trade_shares = int(stock_owned * sell_pct)
                    if trade_shares > 0:
                        action_type = "sell"
                        trade_value = (
                            trade_shares
                            * open_price
                            * (1 - ActionSpaceConfig.TRANSACTION_FEE)
                        )
                        balance += trade_value
                        stock_owned -= trade_shares

            asset = balance + stock_owned * close_price

            # Get OHLC for this row
            result_row = {
                "index": i,
                "date": dates[i] if i < len(dates) else str(i),
                "open": float(raw_df.iloc[i][col_map.get("open", close_col)])
                if "open" in col_map
                else open_price,
                "close": close_price,
                "high": float(raw_df.iloc[i][col_map.get("high", close_col)])
                if "high" in col_map
                else close_price,
                "low": float(raw_df.iloc[i][col_map.get("low", close_col)])
                if "low" in col_map
                else close_price,
                "volume": float(raw_df.iloc[i][col_map.get("volume", "volume")])
                if "volume" in col_map
                else 0,
                "action": float(action)
                if hasattr(action, "__float__")
                else action,  # 转换numpy类型为Python float
                "action_type": action_type,
                "trade_shares": trade_shares,
                "trade_value": round(trade_value, 2),
                "balance": round(balance, 2),
                "stock_owned": stock_owned,
                "asset": round(asset, 2),
                "baseline_asset": round(bh_shares * close_price + bh_remaining_cash, 2),
                "asset_change": round(asset - prev_asset, 2),
            }
            results.append(result_row)

        # Calculate metrics
        if results:
            initial_asset = (
                request.initial_balance
                + request.initial_stock_owned * results[0]["close"]
            )
            final_asset = results[-1]["asset"]
            total_return = ((final_asset - initial_asset) / initial_asset) * 100

            # Calculate max drawdown
            assets = [r["asset"] for r in results]
            peak = assets[0]
            max_dd = 0
            for a in assets:
                if a > peak:
                    peak = a
                dd = (peak - a) / peak * 100
                if dd > max_dd:
                    max_dd = dd

            # Count trades
            buy_count = sum(1 for r in results if r["action_type"] == "buy")
            sell_count = sum(1 for r in results if r["action_type"] == "sell")

            # Baseline metrics
            baseline_final = results[-1]["baseline_asset"]
            baseline_return = (
                (baseline_final - bh_initial_asset) / bh_initial_asset
            ) * 100

            metrics = {
                "initial_asset": round(initial_asset, 2),
                "final_asset": round(final_asset, 2),
                "total_return": round(total_return, 2),
                "max_drawdown": round(max_dd, 2),
                "trading_days": len(results),
                "buy_count": buy_count,
                "sell_count": sell_count,
                "baseline_initial": round(bh_initial_asset, 2),
                "baseline_final": round(baseline_final, 2),
                "baseline_return": round(baseline_return, 2),
                "excess_return": round(total_return - baseline_return, 2),
            }
        else:
            metrics = {}

        # Build response
        response = {
            "status": "success",
            "stock_code": request.stock_code,
            "agent_type": request.agent_type,
            "range": {"start": request.start_index, "end": request.end_index},
            "metrics": metrics,
            "results": results,
        }

        # Add LLM agent stats if applicable
        if is_llm_agent:
            response["llm_stats"] = agent.get_stats()
            # Include action history with reasoning (last 10 for brevity)
            action_history = agent.get_action_history()
            if action_history:
                response["llm_reasoning_sample"] = action_history[-10:]

        return response

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Async Backtest with Progress ====================


def start_llm_backtest_process(session_id: str, config_dict: dict) -> bool:
    """Start LLM backtest as a separate subprocess.

    This allows the backtest to survive server restarts.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary

    Returns:
        True if process started successfully
    """
    try:
        python_exe = sys.executable
        script_path = os.path.join(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            ),
            "backtest_process.py",
        )
        script_path = os.path.abspath(script_path)

        if not os.path.exists(script_path):
            print(f"[Backtest] ERROR: backtest_process.py not found at {script_path}")
            return False

        config_file_path: Optional[Path] = None
        custom_prompt = config_dict.get("system_prompt")
        use_config_file = (
            isinstance(custom_prompt, str) and custom_prompt.strip() != ""
        )

        if use_config_file:
            state_manager = get_state_manager()
            state_file_path = state_manager.get_state_file_path(session_id)
            if not state_file_path:
                state_file_path = state_manager._get_state_file_path(
                    session_id, config_dict.get("agent_type", "llm")
                )

            launch_dir = (
                Path(state_file_path).parent
                if state_file_path
                else Path("backtest_state") / "llm"
            )
            launch_dir.mkdir(parents=True, exist_ok=True)
            config_file_path = launch_dir / f"{session_id}_launch.json"
            _atomic_write_json(config_file_path, config_dict)
            cmd = [
                python_exe,
                script_path,
                "--session-id",
                session_id,
                "--config-file",
                str(config_file_path),
            ]
        else:
            config_json = json.dumps(config_dict, ensure_ascii=False)
            cmd = [
                python_exe,
                script_path,
                "--session-id",
                session_id,
                "--config",
                config_json,
            ]

        # Windows: Make process independent of server
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            )
        else:
            kwargs["start_new_session"] = True

        # Create log file for subprocess output (to debug issues like index out of range)
        from core.config import SystemConfig

        config = SystemConfig()
        LOG_DIR = Path(config.paths.log_dir) / "backtest_subprocess"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOG_DIR / f"{session_id}.log"

        # Open log file for writing subprocess output
        log_fh = open(log_file, "w", encoding="utf-8")

        process = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(script_path),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **kwargs,
        )

        # Close log file handle - process has inherited it
        log_fh.close()

        # Save PID, process_type, and log_file to session manager
        manager = get_session_manager()
        session = manager.get_session(session_id)
        if session:
            session.pid = process.pid
            session.process_type = (
                "subprocess"  # Critical: enables file-based state reading in WebSocket
            )
            # Note: log_file is stored in the session's state via state_manager

        # Save log_file path to state file for API access
        state_manager = get_state_manager()
        raw_state = state_manager.load_raw_state(session_id)
        if raw_state:
            raw_state["log_file"] = str(log_file)
            if config_file_path:
                raw_state["launch_config_file"] = str(config_file_path)
            # Directly write to state file (state_manager doesn't have a simple save method)
            state_file_path = state_manager.get_state_file_path(session_id)
            if not state_file_path:
                state_file_path = state_manager._get_state_file_path(
                    session_id, raw_state.get("agent_type")
                )
            if state_file_path:
                _atomic_write_json(state_file_path, raw_state)

        print(
            f"[Backtest] Started LLM subprocess: session={session_id}, pid={process.pid}, log={log_file}"
        )
        return True

    except Exception as e:
        print(f"[Backtest] Failed to start LLM subprocess: {e}")
        import traceback

        traceback.print_exc()
        return False


@router.post("/resume/{session_id}")
async def resume_backtest(session_id: str):
    """
    Resume a paused/failed LLM backtest from its last checkpoint.

    This endpoint:
    1. Loads the session state from disk
    2. Validates that the session can be resumed (must be LLM, not completed)
    3. Extracts checkpoint data (current_step, account_state)
    4. Constructs resume config and starts subprocess from checkpoint
    5. Reuses the original session_id

    Returns:
        session_id, status, resume_step, total_steps

    Raises:
        404: State file not found
        400: Session cannot be resumed (already completed, not LLM, etc.)
    """
    print(f"[Backtest API] Resume request for session: {session_id}")

    # Load state from file
    state_manager = get_state_manager()
    state_file_path = state_manager.get_state_file_path(session_id)

    if not state_file_path or not state_file_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Session state not found: {session_id}"
        )

    # Load state
    try:
        with open(state_file_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load state: {e}")

    # Validate resumability
    if state.get("status") == "completed":
        raise HTTPException(status_code=400, detail="Cannot resume completed session")

    if state.get("agent_type") != "llm":
        raise HTTPException(
            status_code=400,
            detail="Resume only supported for LLM agent (PPO not supported yet)",
        )

    # Extract resume information
    current_step = state.get("current_step", 0)
    account_state = state.get("account_state", {})
    config = state.get("config", {})
    total_steps = state.get("total_steps", 0)

    resume_balance = account_state.get("balance", 100000)
    resume_stock_owned = account_state.get("stock_owned", 0)

    print(
        f"[Backtest API] Resuming from step {current_step}/{total_steps}, balance={resume_balance}, stock={resume_stock_owned}"
    )

    # Construct resume config
    resume_config = config.copy()
    resume_config["resume_mode"] = True
    resume_config["resume_step"] = current_step
    resume_config["resume_balance"] = resume_balance
    resume_config["resume_stock_owned"] = resume_stock_owned
    resume_config["start_index"] = current_step + 1  # Continue from next step

    # Load LLM config
    if resume_config.get("llm_profile_id"):
        llm_config = get_llm_config_dict(profile_id=resume_config["llm_profile_id"])
    else:
        llm_config = get_llm_config_dict()

    if not llm_config.get("api_key"):
        raise HTTPException(status_code=400, detail="LLM API key not configured")

    resume_config["llm_config"] = llm_config
    resume_config["llm_failure_policy"] = _normalize_llm_failure_policy(
        resume_config.get("llm_failure_policy")
    )
    resume_config["llm_failure_consecutive_threshold"] = _normalize_non_negative_int(
        resume_config.get("llm_failure_consecutive_threshold"), default=3, min_value=1
    )
    resume_config["llm_retry_per_step"] = _normalize_non_negative_int(
        resume_config.get("llm_retry_per_step"), default=0, min_value=0
    )

    # Update state to running
    state["status"] = "running"
    state["error_message"] = ""
    state["stop_requested"] = False

    # Save updated state
    try:
        with open(state_file_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update state: {e}")

    # Start subprocess with resume config (reuse session_id)
    success = start_llm_backtest_process(session_id, resume_config)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to start resume process")

    return {
        "session_id": session_id,
        "status": "resuming",
        "resume_step": current_step,
        "total_steps": total_steps,
        "message": f"Backtest resumed from step {current_step}/{total_steps}",
    }


@router.post("/start-async")
async def start_async_backtest(request: RangeBacktestRequest):
    """
    Start an async backtest with progress tracking.
    Returns immediately with session_id for WebSocket connection.

    For LLM agent: Runs as independent subprocess (survives server restart)
    For PPO agent: Runs in thread pool (faster for short backtests)
    """
    print(
        f"[Backtest API] Received start-async request: stock={request.stock_code}, range={request.start_index}-{request.end_index}"
    )

    # Validation
    is_llm_agent = request.agent_type.lower() == "llm"

    if not is_llm_agent:
        _ensure_ppo_model_path(request)

    # Create session
    manager = get_session_manager()
    session = manager.create_session(request.dict())
    print(
        f"[Backtest API] Created session: {session.session_id}, total_steps={session.total_steps}"
    )

    if is_llm_agent:
        # LLM backtest: Run as independent subprocess (survives server restart)
        # First, load LLM config and include it in the request
        config_dict = request.dict()
        config_dict["llm_failure_policy"] = _normalize_llm_failure_policy(
            config_dict.get("llm_failure_policy")
        )
        config_dict["llm_failure_consecutive_threshold"] = _normalize_non_negative_int(
            config_dict.get("llm_failure_consecutive_threshold"), default=3, min_value=1
        )
        config_dict["llm_retry_per_step"] = _normalize_non_negative_int(
            config_dict.get("llm_retry_per_step"), default=0, min_value=0
        )

        # Load LLM config from profile or legacy config
        # 支持自定义 system_prompt 覆盖默认值
        if request.llm_profile_id:
            llm_config = get_llm_config_dict(
                profile_id=request.llm_profile_id,
                custom_system_prompt=request.system_prompt
            )
        else:
            llm_config = get_llm_config_dict(
                custom_system_prompt=request.system_prompt
            )

        if not llm_config.get("api_key"):
            manager.complete_session(
                session.session_id, error="LLM API key not configured"
            )
            raise HTTPException(status_code=400, detail="LLM API key not configured")

        config_dict["llm_config"] = llm_config
        # Mark LLM session as running immediately so UI can see it right after start.
        manager.start_session(session.session_id)

        success = start_llm_backtest_process(session.session_id, config_dict)
        if not success:
            manager.complete_session(
                session.session_id, error="Failed to start LLM backtest process"
            )
            raise HTTPException(
                status_code=500, detail="Failed to start LLM backtest process"
            )

        return {
            "status": "started",
            "session_id": session.session_id,
            "process_type": "subprocess",
            "message": "LLM Backtest started as independent process. Connect to SSE for progress updates.",
            "sse_url": f"/api/backtest/stream/{session.session_id}",
        }
    else:
        # PPO backtest: 使用环境类运行回测（与训练一致）
        # _run_range_backtest_with_env 是 async 函数，使用 create_task 调度
        asyncio.create_task(_run_range_backtest_with_env(session.session_id, request))

        return {
            "status": "started",
            "session_id": session.session_id,
            "process_type": "thread",
            "sse_url": f"/api/backtest/stream/{session.session_id}",
            "message": "Backtest started. Connect to SSE for progress updates.",
        }


# SSE Endpoint for backtest real-time progress
_backtest_event_queues: Dict[str, asyncio.Queue] = {}


def _publish_backtest_event(session_id: str, event_type: str, data: dict):
    """Publish backtest event to SSE subscribers."""
    queue = _backtest_event_queues.get(session_id)
    if queue:
        try:
            queue.put_nowait({"type": event_type, "payload": data})
        except asyncio.QueueFull:
            pass


@router.get("/stream/{session_id}")
async def backtest_stream(request: Request, session_id: str):
    """
    SSE endpoint for backtest real-time updates.

    Features:
    - Real-time progress updates (step, action, reasoning)
    - Event types: init, progress, step_action, step_result, completed, error
    - Last-Event-ID header for reconnection recovery
    - 15-second heartbeat
    - Automatic event replay on reconnection
    """
    # Get session
    manager = get_session_manager()
    session = manager.get_session(session_id)

    # If session not in memory, try to restore from file
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

    # Get event bus
    event_bus = get_event_bus()

    # Get last event id for replay
    last_event_id = get_last_event_id_from_request(request)

    # Create event queue for this connection
    event_queue = asyncio.Queue()
    _backtest_event_queues[session_id] = event_queue

    # Create SSE response
    response = create_sse_response(
        session_id=session_id,
        domain=EventDomain.BACKTEST.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(heartbeat_interval=15),
        last_event_id=last_event_id,
        event_queue=event_queue
    )

    # Clean up queue when done
    def cleanup():
        _backtest_event_queues.pop(session_id, None)

    # Return response with cleanup
    return response


@router.post("/{session_id}/cancel")
async def cancel_backtest(session_id: str, request: Request):
    """Cancel a running backtest."""
    manager = get_session_manager()
    terminal_statuses = {"completed", "cancelled", "failed"}

    # 尝试获取/恢复会话
    session = manager.get_session(session_id)
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # 终态幂等：直接返回成功，不抛错
    session_status = (
        session.status.value
        if hasattr(session.status, "value")
        else str(session.status)
    )
    if session_status in terminal_statuses:
        return {
            "status": "noop",
            "session_id": session_id,
            "lifecycle_status": session_status,
            "message": f"Session already {session_status}",
        }

    # 非subprocess模式直接走内存取消逻辑
    if session.process_type != "subprocess":
        if manager.cancel_session(session_id):
            # pending 可能被立即标记 cancelled，running 则是 cancel_requested
            latest_status = (
                session.status.value
                if hasattr(session.status, "value")
                else str(session.status)
            )
            return {
                "status": "cancel_requested"
                if latest_status not in terminal_statuses
                else "noop",
                "session_id": session_id,
                "lifecycle_status": latest_status,
            }

        # 再次检查，避免并发条件下误报 400
        latest_status = (
            session.status.value
            if hasattr(session.status, "value")
            else str(session.status)
        )
        if latest_status in terminal_statuses:
            return {
                "status": "noop",
                "session_id": session_id,
                "lifecycle_status": latest_status,
                "message": f"Session already {latest_status}",
            }
        raise HTTPException(
            status_code=400, detail=f"Cannot cancel session in status: {latest_status}"
        )

    # subprocess模式通过状态文件设置stop_requested，并记录审计信息
    state_manager = get_state_manager()
    raw_state = state_manager.load_raw_state(session_id)
    if not raw_state:
        # 状态文件缺失时，对终态保持幂等
        latest_status = (
            session.status.value
            if hasattr(session.status, "value")
            else str(session.status)
        )
        if latest_status in terminal_statuses:
            return {
                "status": "noop",
                "session_id": session_id,
                "lifecycle_status": latest_status,
                "message": f"Session already {latest_status}",
            }
        raise HTTPException(
            status_code=400,
            detail="Cannot cancel subprocess session: state file not found",
        )

    raw_status = str(raw_state.get("status", "")).lower()
    if raw_status in terminal_statuses:
        return {
            "status": "noop",
            "session_id": session_id,
            "lifecycle_status": raw_status,
            "message": f"Session already {raw_status}",
        }

    requested_at = datetime.now().isoformat()
    raw_state["stop_requested"] = True
    raw_state["cancel_requested"] = (
        True  # 同时设置cancel_requested，确保check_stop_requested能检测到
    )
    raw_state["stop_requested_at"] = requested_at
    raw_state["stop_requested_source"] = "api_cancel"
    raw_state["stop_requested_by"] = {
        "client_ip": request.client.host if request.client else None,
        "user_agent": request.headers.get("user-agent"),
        "referer": request.headers.get("referer"),
    }

    file_path = state_manager.get_state_file_path(session_id)
    if not file_path:
        file_path = state_manager._get_state_file_path(
            session_id, raw_state.get("agent_type") or session.agent_type
        )
    if not file_path:
        raise HTTPException(
            status_code=500,
            detail="Cannot resolve state file path for subprocess cancel",
        )

    stop_write_error = None
    try:
        _atomic_write_json(file_path, raw_state)
    except PermissionError as e:
        # 状态文件被子进程短暂占用时，降级为直接按PID终止，确保取消生效
        stop_write_error = str(e)
        print(f"[Cancel] Permission denied writing stop flags for {session_id}: {e}")
    session.cancel_requested = True

    process_stop = {"attempted": False, "terminated": False}
    if stop_write_error:
        pid = _resolve_backtest_pid(
            session_id,
            manager=manager,
            state_manager=state_manager,
            session=session,
            raw_state=raw_state,
        )
        process_stop = _terminate_backtest_process_by_pid(pid)
        if process_stop.get("terminated"):
            print(
                f"[Cancel] Fallback terminated subprocess for {session_id}: pid={pid}"
            )

    return {
        "status": "cancel_requested",
        "session_id": session_id,
        "lifecycle_status": raw_status or session_status,
        "message": "Cancel signal sent to subprocess"
        if not stop_write_error
        else "State file locked; subprocess termination fallback executed",
        "stop_requested_at": requested_at,
        "stop_requested_source": "api_cancel",
        "stop_write_error": stop_write_error,
        "process_stop": process_stop,
    }


def _delete_backtest_artifacts(session_id: str) -> Dict[str, Any]:
    """
    Delete memory session + state file + llm data directory.
    Returns a summary dict.
    """
    manager = get_session_manager()
    state_manager = get_state_manager()

    session = manager.get_session(session_id) or manager.restore_session_from_file(
        session_id
    )
    raw_state = state_manager.load_raw_state(session_id)

    # 删除前先尝试停止子进程，避免并发写状态文件导致 Permission denied
    pid = _resolve_backtest_pid(
        session_id,
        manager=manager,
        state_manager=state_manager,
        session=session,
        raw_state=raw_state,
    )
    process_stop = _terminate_backtest_process_by_pid(pid)
    if process_stop.get("attempted"):
        print(
            f"[Delete] Process stop for {session_id}: pid={pid}, "
            f"terminated={process_stop.get('terminated')}, error={process_stop.get('error')}"
        )

    session_in_memory = manager.get_session(session_id) is not None
    state_file_path = state_manager.get_state_file_path(session_id)
    state_file_exists = bool(state_file_path and state_file_path.exists())

    manager.delete_session(session_id)
    state_deleted = state_manager.delete_state(session_id)

    llm_deleted = False
    try:
        from backtest.llm_data_saver import delete_llm_data

        llm_deleted = delete_llm_data(session_id)
    except Exception as e:
        print(f"[Delete] Error deleting LLM data for {session_id}: {e}")

    deleted = bool(
        session_in_memory or state_file_exists or state_deleted or llm_deleted
    )
    return {
        "deleted": deleted,
        "session_in_memory": session_in_memory,
        "state_file_exists": state_file_exists,
        "state_deleted": state_deleted,
        "llm_deleted": llm_deleted,
        "process_stop": process_stop,
    }


@router.delete("/{session_id}")
async def delete_backtest_session(session_id: str):
    """Delete a backtest session and all associated data files.

    仅允许删除终态会话。
    运行中会话请使用 cancel-and-delete 或先 cancel 再 delete。
    """
    manager = get_session_manager()
    state_manager = get_state_manager()
    terminal_statuses = {"completed", "cancelled", "failed"}

    # 读取当前状态（内存 + 文件）用于运行态保护
    session = manager.get_session(session_id)
    if not session:
        session = manager.restore_session_from_file(session_id)

    raw_state = state_manager.load_raw_state(session_id)
    raw_status = str(raw_state.get("status", "")).lower() if raw_state else ""
    session_status = (
        (
            session.status.value
            if session and hasattr(session.status, "value")
            else str(session.status).lower()
        )
        if session
        else ""
    )

    # 任一来源判定为 running/pending，都禁止直接 delete
    if raw_status in {"running", "pending"} or session_status in {"running", "pending"}:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SESSION_RUNNING",
                "message": "Session is still running; cancel it before delete.",
                "session_id": session_id,
                "lifecycle_status": raw_status or session_status,
            },
        )

    # 允许终态删除；如果两端都没有状态，则按历史兼容逻辑尝试删除数据目录
    if (
        raw_status
        and raw_status not in terminal_statuses
        and raw_status not in {"", "unknown", "stale"}
    ):
        raise HTTPException(
            status_code=400, detail=f"Cannot delete session in status: {raw_status}"
        )
    if (
        session_status
        and session_status not in terminal_statuses
        and session_status not in {"", "unknown", "stale"}
    ):
        raise HTTPException(
            status_code=400, detail=f"Cannot delete session in status: {session_status}"
        )

    delete_result = _delete_backtest_artifacts(session_id)
    if delete_result["deleted"]:
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")


@router.post("/{session_id}/cancel-and-delete")
async def cancel_and_delete_backtest(session_id: str, request: Request):
    """
    Cancel a running session and delete it after it reaches terminal state.
    If already terminal, delete directly.
    """
    manager = get_session_manager()
    state_manager = get_state_manager()
    terminal_statuses = {"completed", "cancelled", "failed"}
    running_statuses = {"running", "pending"}

    session = manager.get_session(session_id)
    if not session:
        session = manager.restore_session_from_file(session_id)
    raw_state = state_manager.load_raw_state(session_id)

    # 至少要有一种持久化/内存痕迹
    exists = bool(session or raw_state)
    if not exists:
        # 兼容：如果只有 llm_data 目录，也允许删除
        delete_result = _delete_backtest_artifacts(session_id)
        if delete_result["deleted"]:
            return {"status": "deleted", "session_id": session_id}
        raise HTTPException(status_code=404, detail="Session not found")

    raw_status = str(raw_state.get("status", "")).lower() if raw_state else ""
    session_status = (
        (
            session.status.value
            if session and hasattr(session.status, "value")
            else str(session.status).lower()
        )
        if session
        else ""
    )
    current_status = raw_status or session_status or "unknown"

    # 运行态 -> 发起 cancel
    subprocess_stopped = False
    if current_status in running_statuses:
        process_info = (
            raw_state.get("process_info", {}) if isinstance(raw_state, dict) else {}
        )
        has_raw_pid = (
            bool(_normalize_pid(process_info.get("pid")))
            if isinstance(process_info, dict)
            else False
        )
        is_subprocess = bool(
            (session and session.process_type == "subprocess") or has_raw_pid
        )
        if is_subprocess:
            if not raw_state:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot cancel subprocess session: state file not found",
                )
            requested_at = datetime.now().isoformat()
            raw_state["stop_requested"] = True
            raw_state["cancel_requested"] = (
                True  # 同时设置cancel_requested，确保check_stop_requested能检测到
            )
            raw_state["stop_requested_at"] = requested_at
            raw_state["stop_requested_source"] = "api_cancel_and_delete"
            raw_state["stop_requested_by"] = {
                "client_ip": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
                "referer": request.headers.get("referer"),
            }
            file_path = state_manager.get_state_file_path(session_id)
            if not file_path:
                file_path = state_manager._get_state_file_path(
                    session_id,
                    raw_state.get("agent_type")
                    or (session.agent_type if session else None),
                )
            if not file_path:
                raise HTTPException(
                    status_code=500,
                    detail="Cannot resolve state file path for subprocess cancel",
                )
            stop_write_error = None
            try:
                _atomic_write_json(file_path, raw_state)
            except PermissionError as e:
                stop_write_error = str(e)
                print(
                    f"[Cancel+Delete] Permission denied writing stop flags for {session_id}: {e}"
                )
            if session:
                session.cancel_requested = True

            # cancel-and-delete 的目标是立即终止并删除，写标记失败时直接按PID终止
            pid = _resolve_backtest_pid(
                session_id,
                manager=manager,
                state_manager=state_manager,
                session=session,
                raw_state=raw_state,
            )
            process_stop = _terminate_backtest_process_by_pid(pid)
            subprocess_stopped = bool(process_stop.get("terminated"))
            if stop_write_error and not subprocess_stopped:
                print(
                    f"[Cancel+Delete] Failed to terminate subprocess fallback for {session_id}, pid={pid}"
                )
        else:
            # thread 模式
            if not manager.cancel_session(session_id):
                latest_status = (
                    session.status.value
                    if session and hasattr(session.status, "value")
                    else current_status
                )
                if str(latest_status).lower() not in terminal_statuses:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Cannot cancel session in status: {latest_status}",
                    )

        # 等待进入终态（最长 30 秒）
        if not subprocess_stopped:
            wait_timeout_sec = 30.0
            deadline = time.time() + wait_timeout_sec
            while time.time() < deadline:
                await asyncio.sleep(0.5)
                latest_raw = state_manager.load_raw_state(session_id)
                latest_raw_status = (
                    str(latest_raw.get("status", "")).lower() if latest_raw else ""
                )
                latest_session = manager.get_session(
                    session_id
                ) or manager.restore_session_from_file(session_id)
                latest_session_status = (
                    latest_session.status.value
                    if latest_session and hasattr(latest_session.status, "value")
                    else str(latest_session.status).lower()
                    if latest_session
                    else ""
                )
                latest_status = latest_raw_status or latest_session_status
                if latest_status in terminal_statuses:
                    break
            else:
                return {
                    "status": "cancel_requested",
                    "session_id": session_id,
                    "lifecycle_status": current_status,
                    "message": "Cancel requested but session has not reached terminal state yet",
                }

    # 终态或取消完成后删除
    delete_result = _delete_backtest_artifacts(session_id)
    if delete_result["deleted"]:
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")


@router.get("/session/{session_id}")
async def get_session_detail(session_id: str):
    """获取回测session详情，包含system_prompt。

    用于前端"查看Prompt"按钮获取LLM回测的system_prompt。
    """
    from backtest.llm_data_saver import get_llm_data_saver

    backtest_state_manager = get_state_manager()

    try:
        state = backtest_state_manager.load_state(session_id)

        # 从saver获取system_prompt（如果存在）
        system_prompt = None
        try:
            saver = get_llm_data_saver(session_id)
            system_prompt = saver.get_system_prompt()
        except Exception:
            pass

        # 如果状态不存在，但 system_prompt 存在，也允许返回
        if not state:
            if system_prompt:
                return {
                    "session_id": session_id,
                    "system_prompt": system_prompt,
                    "agent_type": "llm",
                    "status": "unknown",
                    "config": {},
                    "current_step": 0,
                    "total_steps": 0,
                    "progress_percent": 0.0,
                    "start_time": "",
                    "elapsed_time": 0.0,
                }
            raise HTTPException(status_code=404, detail="Session not found")

        return {
            "session_id": session_id,
            "system_prompt": system_prompt,
            "agent_type": state.agent_type,
            "status": state.status,
            "config": state.config,
            "current_step": state.current_step,
            "total_steps": state.total_steps,
            "progress_percent": state.progress_percent,
            "start_time": state.start_time,
            "elapsed_time": state.elapsed_time,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{session_id}/action")
async def get_llm_action_detail(
    session_id: str, step: int = Query(..., ge=0, description="Step index")
):
    """Get action detail for a specific step from actions.jsonl."""
    from backtest.llm_data_saver import get_llm_data_saver

    try:
        saver = get_llm_data_saver(session_id)
        record = saver.get_action_by_step(step)
        if not record:
            raise HTTPException(status_code=404, detail="Action not found")
        return {"session_id": session_id, "step": step, "action": record}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load action: {str(e)}")


@router.get("/{session_id}/llm-data")
async def get_llm_backtest_data(
    session_id: str,
    since_step: int = Query(
        0, ge=0, description="Only return actions from step >= this value"
    ),
    limit: int = Query(
        200, ge=1, le=5000, description="Maximum number of actions to return"
    ),
    include_first_prompt: bool = Query(
        True, description="Whether to include first_prompt text"
    ),
):
    """Get saved LLM backtest data for a session."""
    from backtest.llm_data_saver import get_llm_data_saver

    # 尝试从保存的文件中获取数据
    try:
        saver = get_llm_data_saver(session_id)
        data = saver.get_saved_data(
            since_step=since_step,
            limit=limit,
            include_first_prompt=include_first_prompt,
            include_step_indices=False,
        )
        # For windowed queries (since_step > 0 / no first prompt), empty result is valid.
        if (
            since_step == 0
            and include_first_prompt
            and data["first_prompt"] is None
            and not data["actions"]
        ):
            raise HTTPException(
                status_code=404, detail="No LLM data found for this session"
            )
        return data
    except Exception as e:
        raise HTTPException(
            status_code=404, detail=f"Failed to load LLM data: {str(e)}"
        )


@router.get("/{session_id}/full-result")
async def get_full_backtest_result(session_id: str):
    """Get complete backtest result with step data for chart rendering.

    This endpoint returns the full backtest result including all step data,
    which can be used to render buy/sell charts and asset curves.

    For running backtests, returns partial data from step_data.jsonl and metadata.json.
    """
    from backtest.llm_data_saver import get_llm_data_saver

    try:
        saver = get_llm_data_saver(session_id)
        result = saver.get_full_result()

        if not result:
            # Fallback: PPO sessions persist full result in backtest_state/<agent>/<session_id>.json
            # instead of llm_backtest_data/<session_id>/backtest_result.json.
            state_manager = get_state_manager()
            raw_state = state_manager.load_raw_state(session_id) or {}
            state_result = raw_state.get("result")
            if isinstance(state_result, dict) and state_result:
                merged_result = dict(state_result)
                merged_result["session_id"] = merged_result.get("session_id") or session_id

                state_config = (
                    raw_state.get("config")
                    if isinstance(raw_state.get("config"), dict)
                    else {}
                )
                result_config = (
                    merged_result.get("config")
                    if isinstance(merged_result.get("config"), dict)
                    else {}
                )
                if state_config:
                    for field in (
                        "stock_code",
                        "start_date",
                        "end_date",
                        "dataset",
                        "agent_type",
                        "debug_mode",
                    ):
                        if result_config.get(field) in (None, "", []):
                            result_config[field] = state_config.get(field)
                    merged_result["config"] = result_config

                    if merged_result.get("stock_code") in (None, ""):
                        merged_result["stock_code"] = state_config.get("stock_code", "")
                    if merged_result.get("agent_type") in (None, ""):
                        merged_result["agent_type"] = state_config.get("agent_type", "")

                if merged_result.get("agent_type") in (None, ""):
                    merged_result["agent_type"] = raw_state.get("agent_type", "")
                if merged_result.get("status") in (None, ""):
                    merged_result["status"] = raw_state.get("status", "completed")

                return merged_result

            # 尝试获取运行中回测的部分数据
            metadata = saver.get_metadata()
            step_data = saver.get_step_data(limit=100000)

            if metadata or step_data:
                return {
                    "session_id": session_id,
                    "status": "running"
                    if not saver.has_complete_result()
                    else "incomplete",
                    "metadata": metadata,
                    "results": step_data,
                    "partial": True,
                    "stock_code": metadata.get("config", {}).get("stock_code", "")
                    if metadata
                    else "",
                    "agent_type": metadata.get("config", {}).get("agent_type", "llm")
                    if metadata
                    else "llm",
                }

            raise HTTPException(status_code=404, detail="Backtest result not found")

        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load backtest result: {str(e)}"
        )


@router.get("/{session_id}/step-data")
async def get_step_data(
    session_id: str,
    start: int = Query(0, description="Start step index"),
    limit: int = Query(1000, description="Maximum steps to return"),
):
    """Get step-by-step data for chart rendering.

    Supports pagination for large backtests.
    """
    from backtest.llm_data_saver import get_llm_data_saver

    try:
        saver = get_llm_data_saver(session_id)
        steps = saver.get_step_data(start=start, limit=limit)

        return {
            "session_id": session_id,
            "steps": steps,
            "count": len(steps),
            "start": start,
            "limit": limit,
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load step data: {str(e)}"
        )


@router.get("/{session_id}/streaming-history")
async def get_streaming_history(
    session_id: str,
    since_step: int = Query(
        0, description="Only return data from steps after this step"
    ),
    since_timestamp: float = Query(
        0,
        description="Only return data with timestamps after this (seconds since epoch)",
    ),
):
    """Get historical streaming data for recovery after reconnection.

    Used by frontend to recover missed streaming chunks and logs
    when page becomes visible again or WebSocket reconnects.

    Args:
        session_id: Session identifier
        since_step: Only return data from steps >= this step
        since_timestamp: Only return data with timestamps > this value

    Returns:
        Dictionary with filtered 'chunks' and 'logs' lists
    """
    state_manager = get_state_manager()

    try:
        result = state_manager.get_streaming_data_since(
            session_id, since_step=since_step, since_timestamp=since_timestamp
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get streaming history: {str(e)}"
        )


@router.get("/history")
async def list_backtest_history(
    agent_type: Optional[str] = Query(
        None, description="Filter by agent type: llm or ppo"
    ),
    limit: int = Query(50, description="Maximum number of results"),
    terminal_only: bool = Query(True, description="Only return terminal sessions"),
):
    """List completed backtest sessions with results.

    Returns historical backtests that have been saved to disk,
    including metrics and status.
    """
    from backtest.llm_data_saver import list_all_sessions

    try:
        sessions = list_all_sessions(agent_type=agent_type, limit=max(limit * 2, limit))
        if terminal_only:
            terminal_statuses = {"completed", "cancelled", "failed"}
            sessions = [
                s
                for s in sessions
                if str(s.get("status", "")).lower() in terminal_statuses
            ]
        sessions = sessions[: max(0, limit)]
        return {"sessions": sessions, "count": len(sessions)}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list backtest history: {str(e)}"
        )


@router.get("/running")
async def list_running_backtests():
    """Get list of all running backtest sessions.

    Returns sessions from both active memory and persisted state.
    Automatically cleans up stale running states.
    """
    manager = get_session_manager()
    state_manager = get_state_manager()
    terminal_statuses = {"completed", "cancelled", "failed"}

    # Clean up stale running states and aggressively purge dead process sessions.
    state_manager.cleanup_stale_running_states(max_stale_seconds=3600)

    def _estimate_remaining(elapsed_time: float, progress_percent: float) -> float:
        try:
            elapsed = float(elapsed_time or 0.0)
            progress = float(progress_percent or 0.0)
            if elapsed > 0 and progress > 0 and progress < 100:
                return round(elapsed * ((100 - progress) / progress), 1)
        except Exception:
            pass
        return 0.0

    # Build in-memory running sessions with raw-state reconciliation.
    # If persisted state is terminal, do not expose session as running.
    in_memory_running = []
    in_memory_running_ids = set()
    for s in manager._sessions.values():
        session_status = s.status.value if hasattr(s.status, "value") else str(s.status)
        if str(session_status).lower() != BacktestStatus.RUNNING.value:
            continue

        raw_state = state_manager.load_raw_state(s.session_id) or {}
        raw_status = str(raw_state.get("status", "")).lower()

        if raw_status in terminal_statuses:
            # Keep memory session consistent with persisted terminal state
            # so subsequent reads don't keep surfacing stale RUNNING entries.
            if raw_status == "completed":
                s.status = BacktestStatus.COMPLETED
            elif raw_status == "cancelled":
                s.status = BacktestStatus.CANCELLED
            elif raw_status == "failed":
                s.status = BacktestStatus.FAILED
                if raw_state.get("error_message"):
                    s.error = raw_state.get("error_message")
            continue

        if raw_status in {"running", "pending"}:
            if "current_step" in raw_state:
                s.current_step = raw_state.get("current_step", s.current_step)
            if "total_steps" in raw_state:
                s.total_steps = raw_state.get("total_steps", s.total_steps)
            if "progress_percent" in raw_state:
                s.progress_percent = raw_state.get("progress_percent", s.progress_percent)
            if "current_date" in raw_state:
                s.current_date = raw_state.get("current_date", s.current_date)
            if "elapsed_time" in raw_state:
                s.elapsed_time = raw_state.get("elapsed_time", s.elapsed_time)
            if "step_time_ms" in raw_state:
                s.step_time_ms = raw_state.get("step_time_ms", getattr(s, "step_time_ms", 0.0))
            if "avg_step_time_ms" in raw_state:
                s.avg_step_time_ms = raw_state.get(
                    "avg_step_time_ms", getattr(s, "avg_step_time_ms", 0.0)
                )
            if "latest_step_data" in raw_state:
                s.latest_step_data = raw_state.get("latest_step_data")

        in_memory_running.append(
            {
                "session_id": s.session_id,
                "status": BacktestStatus.RUNNING.value,
                "agent_type": s.agent_type,
                "progress_percent": s.progress_percent,
                "current_step": s.current_step,
                "total_steps": s.total_steps,
                "current_date": s.current_date,
                "elapsed_time": round(s.elapsed_time, 1),
                "step_time_ms": round(getattr(s, "step_time_ms", 0.0), 2),
                "avg_step_time_ms": round(getattr(s, "avg_step_time_ms", 0.0), 2),
                "estimated_remaining": _estimate_remaining(s.elapsed_time, s.progress_percent),
                "config": s.config,
                "latest_step_data": getattr(s, "latest_step_data", None),
                "source": "memory",
            }
        )
        in_memory_running_ids.add(s.session_id)

    # Get persisted running sessions not already included above.
    # IMPORTANT: de-duplicate against returned running IDs only, not all memory sessions.
    # Otherwise, a memory session in PENDING could hide its persisted RUNNING state.
    persisted_running = []
    for s in state_manager.list_running_states(verify_process=True):
        if s.session_id not in in_memory_running_ids:
            # CRITICAL: Restore session to memory for WebSocket access
            # This ensures the session is available even after server restart
            session = None
            if hasattr(manager, 'restore_session_from_file'):
                session = manager.restore_session_from_file(s.session_id)
            if session:
                # Session restored to memory, add to in-memory list
                in_memory_running.append({
                    "session_id": s.session_id,
                    "status": s.status,
                    "agent_type": s.agent_type,
                    "progress_percent": s.progress_percent,
                    "current_step": s.current_step,
                    "total_steps": s.total_steps,
                    "current_date": s.current_date,
                    "elapsed_time": s.elapsed_time,
                    "step_time_ms": s.step_time_ms,
                    "avg_step_time_ms": s.avg_step_time_ms,
                    "estimated_remaining": _estimate_remaining(s.elapsed_time, s.progress_percent),
                    "source": "memory_restored",
                    "config": s.config,
                    "latest_step_data": s.latest_step_data,
                })
            else:
                # Could not restore, add as persisted
                persisted_running.append({
                    "session_id": s.session_id,
                    "status": s.status,
                    "agent_type": s.agent_type,
                    "progress_percent": s.progress_percent,
                    "current_step": s.current_step,
                    "total_steps": s.total_steps,
                    "current_date": s.current_date,
                    "elapsed_time": s.elapsed_time,
                    "step_time_ms": s.step_time_ms,
                    "avg_step_time_ms": s.avg_step_time_ms,
                    "estimated_remaining": _estimate_remaining(s.elapsed_time, s.progress_percent),
                    "source": "persisted",
                    "config": s.config,
                    "latest_step_data": s.latest_step_data,
                })

    return {
        "running": in_memory_running + persisted_running,
        "total_count": len(in_memory_running) + len(persisted_running),
    }


@router.get("/log/{session_id}")
async def get_backtest_log(session_id: str):
    """Get backtest subprocess log file.

    This endpoint returns the log file generated by the backtest subprocess,
    which is essential for debugging issues like index out of range errors.

    Args:
        session_id: Session identifier

    Returns:
        Log file content as plain text
    """
    from core.config import SystemConfig

    config = SystemConfig()

    log_file = Path(config.paths.log_dir) / "backtest_subprocess" / f"{session_id}.log"

    if not log_file.exists():
        raise HTTPException(status_code=404, detail=f"Log file not found: {log_file}")

    return FileResponse(
        log_file, media_type="text/plain", filename=f"backtest_{session_id}.log"
    )


@router.get("/{session_id}/status")
async def get_backtest_status(session_id: str):
    """Get backtest session status."""
    manager = get_session_manager()
    state_manager = get_state_manager()
    session = manager.get_session(session_id)

    # 如果session不在内存中，尝试从持久化文件恢复
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    raw_state = state_manager.load_raw_state(session_id)
    if raw_state:
        raw_status = raw_state.get("status")
        if raw_status in ("completed", "cancelled", "failed"):
            complete_data = session.to_complete_dict()
            complete_data["status"] = raw_status
            if raw_status == "failed":
                complete_data["error"] = raw_state.get(
                    "error_message", complete_data.get("error")
                )
            if raw_status == "completed" and raw_state.get("metrics"):
                complete_data["result"] = {"metrics": raw_state.get("metrics")}
            for field in (
                "stop_requested",
                "stop_requested_at",
                "stop_requested_source",
                "stop_requested_by",
            ):
                if field in raw_state:
                    complete_data[field] = raw_state[field]
            return complete_data

        progress_data = session.to_progress_dict()
        for field in (
            "current_step",
            "total_steps",
            "progress_percent",
            "current_date",
            "elapsed_time",
            "step_time_ms",
            "avg_step_time_ms",
            "llm_failure_total",
            "llm_failure_consecutive",
            "llm_fallback_hold_count",
            "llm_last_error",
            "stop_requested",
            "stop_requested_at",
            "stop_requested_source",
            "stop_requested_by",
        ):
            if field in raw_state:
                progress_data[field] = raw_state[field]
        return progress_data

    if session.status in (
        BacktestStatus.COMPLETED,
        BacktestStatus.CANCELLED,
        BacktestStatus.FAILED,
    ):
        return session.to_complete_dict()

    return session.to_progress_dict()


def run_backtest_sync(session_id: str, request: RangeBacktestRequest):
    """
    Synchronous backtest runner for thread pool execution.
    Updates session progress directly (no async calls).
    """
    print(f"[Backtest] Starting sync backtest for session: {session_id}")

    manager = get_session_manager()
    session = manager.get_session(session_id)

    if not session:
        print(f"[Backtest] Session {session_id} not found!")
        return

    manager.start_session(session_id)
    print(f"[Backtest] Session started, total_steps: {session.total_steps}")

    try:
        config = SystemConfig()

        # 使用统一的数据加载函数（与训练模块一致）
        # 获取模型训练时的特征顺序（如果是PPO且有checkpoint）
        train_feature_names = None
        is_llm_agent = request.agent_type.lower() == "llm"
        if not is_llm_agent and request.model_path:
            model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
            if model_config_dict:
                train_feature_names = model_config_dict.get("feature_names")

        try:
            # 强制使用 "raw" 数据以确保与前端K线显示的日期范围一致
            # 避免使用 request.dataset（可能是 "test"）导致数据源不一致
            df, dates, dropped_rows = load_stock_data(
                stock_code=request.stock_code,
                dataset="raw",  # 强制使用全量数据
                stock_data_path=config.paths.stock_data_path,
                feature_names=train_feature_names,
                return_dates=True,
            )
            print(
                f"[Backtest Sync] 使用全量数据: {len(df)} 行, warmup删除 {dropped_rows} 行"
            )
            print(
                f"[Backtest Sync] 数据日期范围: {dates[0]} ~ {dates[-1] if dates else 'N/A'}"
            )
        except FileNotFoundError as e:
            manager.complete_session(session_id, error=str(e))
            return

        # 为了保持K线图渲染，我们需要从原始数据中提取OHLCV
        raw_df = read_stock_csv(
            os.path.join(config.paths.stock_data_path, f"{request.stock_code}.csv")
        )
        # 跳过warmup行以对齐
        raw_df = raw_df.iloc[dropped_rows:].reset_index(drop=True)
        print(f"[Backtest Sync] 原始数据行数(跳过warmup后): {len(raw_df)} 行")

        # 处理日期索引或行号索引
        df_max_idx = len(df) - 1

        # 优先使用日期索引
        if request.start_date and request.end_date and dates:
            print(
                f"[Backtest Sync] 请求的日期范围: {request.start_date} ~ {request.end_date}"
            )
            date_indices = _convert_dates_using_list(
                dates, request.start_date, request.end_date, request.seq_length
            )
            if date_indices[0] is None:
                valid_range = f"{dates[0]} ~ {dates[-1]}" if dates else "N/A"
                manager.complete_session(
                    session_id,
                    error=f"日期范围 [{request.start_date}, {request.end_date}] 无法转换为有效索引，有效日期范围: {valid_range}",
                )
                return
            start_idx, end_idx = date_indices
            print(
                f"[Backtest Sync] 日期范围转换结果: {request.start_date} -> {request.end_date} => 索引 [{start_idx}, {end_idx}]"
            )
        else:
            # 使用行号索引（兼容旧版本）
            start_idx = max(
                request.start_index or request.seq_length, request.seq_length
            )
            end_idx = min(request.end_index or df_max_idx, df_max_idx)

        if start_idx >= end_idx:
            manager.complete_session(session_id, error="Invalid range")
            return

        # Find column names for OHLCV access
        col_map = {}
        for cn, en in [
            ("\u65e5\u671f", "date"),
            ("\u5f00\u76d8", "open"),
            ("\u6536\u76d8", "close"),
            ("\u6700\u9ad8", "high"),
            ("\u6700\u4f4e", "low"),
            ("\u6210\u4ea4\u91cf", "volume"),
            ("\u6210\u4ea4\u989d", "amount"),
        ]:
            if cn in raw_df.columns:
                col_map[en] = cn
            elif en in raw_df.columns:
                col_map[en] = en

        close_col = col_map.get("close", "close")
        open_col = col_map.get("open", close_col)  # Use open price, fallback to close

        # Feature columns are now directly from the unified loader
        feature_cols = list(df.columns)

        # Initialize agent
        state_dim = len(feature_cols)
        actual_seq_len = request.seq_length

        if is_llm_agent:
            from core.config import LLMConfig

            # 支持自定义 system_prompt 覆盖默认值
            if request.llm_profile_id:
                saved_llm_config = get_llm_config_dict(
                    profile_id=request.llm_profile_id,
                    custom_system_prompt=request.system_prompt
                )
            else:
                saved_llm_config = get_llm_config_dict(
                    custom_system_prompt=request.system_prompt
                )

            if not saved_llm_config.get("api_key"):
                manager.complete_session(session_id, error="LLM API key not configured")
                return

            llm_config = LLMConfig(
                api_base_url=request.llm_api_base
                or saved_llm_config.get("api_base_url", "https://api.openai.com/v1"),
                api_key=saved_llm_config.get("api_key", ""),
                model=request.llm_model or saved_llm_config.get("model", "gpt-4o-mini"),
                temperature=request.llm_temperature
                if request.llm_temperature is not None
                else saved_llm_config.get("temperature", 0.1),
                include_history_days=saved_llm_config.get("include_history_days", 30),
                system_prompt=saved_llm_config.get("system_prompt", LLMConfig.system_prompt),
            )
            agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)
            # Set cancellation callback for LLM agent
            agent.set_cancel_check(lambda: session.cancel_requested)

            # Set log callback for debug logging and streaming chunks
            def log_callback(log_type: str, content: str, step_id: int):
                session.set_debug_log(log_type, content, step_id)
                # For streaming chunks, add to streaming queue for real-time display
                if log_type == "streaming" and content:
                    session.add_streaming_chunk(content, step_id)  # 使用传入的step_id

            agent.set_log_callback(log_callback)
            uncertainty_estimator = None  # LLM agent不使用不确定性估计
        else:
            model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
            if model_config_dict:
                from core.config import ModelConfig

                architecture = model_config_dict.get("architecture", "lstm_base")
                checkpoint_seq_len = model_config_dict.get(
                    "seq_len", request.seq_length
                )

                if architecture == "itransformer":
                    actual_seq_len = checkpoint_seq_len

                model_config = ModelConfig(
                    architecture=architecture,
                    hidden_dim=model_config_dict.get("hidden_dim", 256),
                    dropout=model_config_dict.get("dropout", 0.2),
                    residual_num_lstm=model_config_dict.get("residual_num_lstm", 3),
                    residual_num_fc=model_config_dict.get("residual_num_fc", 3),
                    n_heads=model_config_dict.get("n_heads", 8),
                    d_ff=model_config_dict.get("d_ff", 512),
                    e_layers=model_config_dict.get("e_layers", 3),
                )
                model_config.seq_len = actual_seq_len

                train_feature_names = model_config_dict.get("feature_names")
                if train_feature_names and feature_cols != train_feature_names:
                    feature_cols = train_feature_names
                    state_dim = len(feature_cols)

                agent = PPOAgent(
                    state_dim=state_dim,
                    model_config=model_config,
                    continuous=True,
                    return_prediction_config=PPOAgent.return_prediction_config_from_checkpoint(
                        model_config_dict
                    ),
                )
            else:
                agent = PPOAgent(state_dim=state_dim, continuous=True)

            agent.load(request.model_path, load_actor_only=True)

            # === 不确定性建模 (仅PPO) ===
            from core.uncertainty import UncertaintyEstimator, UncertaintyConfig

            uncertainty_config = UncertaintyConfig(
                enabled=request.uncertainty_enabled
                if request.uncertainty_enabled is not None
                else True,
                perturbation_ratio=request.uncertainty_perturbation_ratio
                if request.uncertainty_perturbation_ratio is not None
                else 0.01,
                shrink_factor=request.uncertainty_shrink_factor
                if request.uncertainty_shrink_factor is not None
                else 1.5,
                num_perturbations=request.uncertainty_num_perturbations
                if request.uncertainty_num_perturbations is not None
                else 10,
            )
            uncertainty_estimator = UncertaintyEstimator(
                uncertainty_config, agent.device
            )
            uncertainty_estimator.set_policy(agent.policy_old)
            print(
                f"[Backtest] Uncertainty estimation enabled={uncertainty_config.enabled}, shrink_factor={uncertainty_config.shrink_factor}"
            )

        # Get price offset
        offset_cache = get_price_offset_cache()
        if offset_cache.has(request.stock_code):
            price_offset = offset_cache.get(request.stock_code)
        else:
            price_offset = calculate_price_offset(df)
            offset_cache.set(request.stock_code, price_offset)

        # Run backtest
        balance = request.initial_balance
        stock_owned = request.initial_stock_owned
        results = []

        total_steps = end_idx - start_idx + 1
        session.total_steps = total_steps

        # Buy and Hold baseline
        first_price = float(df.iloc[start_idx][close_col])
        bh_shares = int(
            request.initial_balance
            // (first_price * (1 + ActionSpaceConfig.TRANSACTION_FEE))
        )
        bh_remaining_cash = request.initial_balance - bh_shares * first_price * (
            1 + ActionSpaceConfig.TRANSACTION_FEE
        )

        normalizer = get_state_normalizer()
        normalizer.set_price_offset(price_offset)

        # 初始化LLM数据保存器
        llm_saver = None
        llm_failure_total = 0
        llm_failure_consecutive = 0
        llm_fallback_hold_count = 0
        llm_last_error = ""
        llm_failure_policy = _normalize_llm_failure_policy(
            getattr(request, "llm_failure_policy", "fail_fast")
        )
        llm_failure_consecutive_threshold = _normalize_non_negative_int(
            getattr(request, "llm_failure_consecutive_threshold", 3),
            default=3,
            min_value=1,
        )
        llm_retry_per_step = _normalize_non_negative_int(
            getattr(request, "llm_retry_per_step", 0), default=0, min_value=0
        )
        if is_llm_agent:
            from backtest.llm_data_saver import LLMDataSaver

            llm_saver = LLMDataSaver(session_id)

            # === 设置Debug模式 ===
            debug_mode = request.debug_mode if hasattr(request, "debug_mode") else False
            llm_saver.set_debug_mode(debug_mode)
            print(f"[Backtest] Debug mode: {debug_mode}")

            # === 设置Debug数据回调 ===
            if debug_mode:

                def debug_callback(step_idx: int, debug_data: Dict[str, Any]):
                    """Debug数据回调：保存完整的调试信息"""
                    llm_saver.save_debug_step(step_idx, debug_data)
                    print(f"[Backtest] Saved debug data for step {step_idx}")

                agent.set_debug_callback(debug_callback)

        for step_idx, i in enumerate(range(start_idx, end_idx + 1)):
            # Check for cancellation
            if session.cancel_requested:
                manager.complete_session(session_id)
                return

            step_start_time = time.time()

            # Prepare state with boundary check
            window_start = max(0, i - actual_seq_len)
            window_df = df.iloc[window_start:i][feature_cols].copy()

            # 强制计算gap特征（使用共用工具函数）
            gap = calculate_gap(raw_df, i, price_offset=price_offset)

            # 必须传递gap参数
            state = normalizer.normalize_with_account(
                window_df, stock_owned, balance, gap=gap
            )

            # T日开盘成交：交易用open，结算用close
            open_price = (
                float(raw_df.iloc[i][open_col])
                if open_col in raw_df.columns
                else float(raw_df.iloc[i][close_col])
            )
            close_price = (
                float(raw_df.iloc[i][close_col])
                if close_col in raw_df.columns
                else open_price
            )
            prev_close_price = close_price
            if i > 0 and close_col in raw_df.columns:
                prev_close_price = float(raw_df.iloc[i - 1][close_col])

            # Set LLM context
            if is_llm_agent:
                _set_llm_context_for_trade_day(
                    agent,
                    market_data=df,
                    price_data=raw_df,
                    trade_idx=i,
                    stock_code=request.stock_code,
                    balance=balance,
                    stock_owned=stock_owned,
                    close_col=close_col,
                    open_col=open_col,
                    dates=dates,
                )

            # Get action (may raise CancelledException for LLM agent)
            # Use streaming for LLM agent to enable real-time reasoning display
            reasoning = ""
            if is_llm_agent:
                action = 0.0
                step_failed = False
                step_error_msg = ""
                max_attempts = llm_retry_per_step + 1
                for attempt_idx in range(max_attempts):
                    try:
                        action, reasoning = agent.select_action_streaming(
                            state, deterministic=request.deterministic
                        )
                    except CancelledException:
                        print(f"[Backtest] Cancelled at step {step_idx}")
                        session.cancel_requested = True
                        manager.complete_session(session_id)
                        return
                    except Exception as e:
                        step_error_msg = f"LLM调用失败: {str(e)}"
                        if attempt_idx < llm_retry_per_step:
                            print(
                                f"[Backtest] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} failed: {step_error_msg}"
                            )
                            continue
                        step_failed = True
                        break

                    parse_failure = _llm_parse_failure_message(agent)
                    if parse_failure:
                        step_error_msg = parse_failure
                        if attempt_idx < llm_retry_per_step:
                            print(
                                f"[Backtest] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} parse failed: {step_error_msg}"
                            )
                            continue
                        step_failed = True
                        break

                    if isinstance(
                        reasoning, str
                    ) and reasoning.strip().lower().startswith("error:"):
                        step_error_msg = reasoning.strip()
                        if attempt_idx < llm_retry_per_step:
                            print(
                                f"[Backtest] Retry LLM step {step_idx}: attempt {attempt_idx + 1}/{max_attempts} got fallback error"
                            )
                            continue
                        step_failed = True
                        break

                    step_failed = False
                    break

                if step_failed:
                    llm_failure_total += 1
                    llm_failure_consecutive += 1
                    llm_last_error = step_error_msg or "LLM调用失败"

                    if (
                        llm_failure_policy == "fail_fast"
                        and llm_failure_consecutive >= llm_failure_consecutive_threshold
                    ):
                        manager.complete_session(
                            session_id,
                            error=(
                                f"LLM连续失败达到阈值({llm_failure_consecutive_threshold})，已终止回测。"
                                f" last_error={llm_last_error}"
                            ),
                        )
                        return

                    action = 0.0
                    reasoning = llm_last_error
                    llm_fallback_hold_count += 1
                else:
                    llm_failure_consecutive = 0
            else:
                try:
                    action = agent.select_action(
                        state, deterministic=request.deterministic
                    )
                except Exception as e:
                    print(f"[Backtest] Error getting action at step {step_idx}: {e}")
                    action = 0.0  # Hold action on error

                # Apply uncertainty adjustment for PPO agent
                if uncertainty_estimator is not None and isinstance(
                    action, (int, float, np.floating, np.integer)
                ):
                    original_action = action
                    uncertainty, action = uncertainty_estimator.estimate_and_adjust(
                        state, float(action)
                    )
                    if step_idx < 3:  # Debug first few steps
                        print(
                            f"[Backtest Debug] Uncertainty adjustment: original={original_action:.4f}, adjusted={action:.4f}, uncertainty={uncertainty:.4f}"
                        )

            step_time_ms = (time.time() - step_start_time) * 1000

            prev_asset = balance + stock_owned * prev_close_price

            # Execute action
            action_type = "hold"
            trade_shares = 0
            trade_value = 0

            # Debug: Log action details
            print(f"[Backtest-Debug] action={action}, type={type(action).__name__}")

            # Fixed: Support numpy types and any numeric type
            action_valid = isinstance(
                action, (int, float, np.floating, np.integer)
            ) or (hasattr(action, "__float__") and -1.0 <= float(action) <= 1.0)
            print(
                f"[Backtest-Debug] action_valid={action_valid}, is_hold={ActionSpaceConfig.is_hold_action(action) if action_valid else 'N/A'}"
            )

            if action_valid:
                if ActionSpaceConfig.is_hold_action(action):
                    action_type = "hold"
                    print(
                        f"[Backtest-Debug] Action identified as HOLD (abs(action)={abs(float(action)):.4f} < {ActionSpaceConfig.HOLD_THRESHOLD})"
                    )
                elif ActionSpaceConfig.is_buy_action(action):
                    buy_pct = float(action)
                    if open_price > 0 and balance > 0:
                        max_buyable = int(
                            balance
                            / (open_price * (1 + ActionSpaceConfig.TRANSACTION_FEE))
                        )
                        trade_shares = round(max_buyable * buy_pct)
                        if (
                            trade_shares == 0
                            and max_buyable >= 1
                            and buy_pct > ActionSpaceConfig.HOLD_THRESHOLD
                        ):
                            trade_shares = 1
                        if trade_shares > 0:
                            action_type = "buy"
                            trade_value = (
                                trade_shares
                                * open_price
                                * (1 + ActionSpaceConfig.TRANSACTION_FEE)
                            )
                            balance -= trade_value
                            stock_owned += trade_shares
                            print(
                                f"[Backtest-Debug] BUY executed: shares={trade_shares}, value={trade_value:.2f}, balance={balance:.2f}"
                            )
                        else:
                            print(
                                f"[Backtest-Debug] BUY skipped: trade_shares=0, max_buyable={max_buyable}, buy_pct={buy_pct:.4f}"
                            )
                    else:
                        print(
                            f"[Backtest-Debug] BUY skipped: current_price={open_price}, balance={balance}"
                        )
                else:
                    sell_pct = abs(float(action))
                    trade_shares = round(stock_owned * sell_pct)
                    if (
                        trade_shares == 0
                        and stock_owned >= 1
                        and sell_pct > ActionSpaceConfig.HOLD_THRESHOLD
                    ):
                        trade_shares = 1
                    if trade_shares > 0:
                        action_type = "sell"
                        trade_value = (
                            trade_shares
                            * open_price
                            * (1 - ActionSpaceConfig.TRANSACTION_FEE)
                        )
                        balance += trade_value
                        stock_owned -= trade_shares
                        print(
                            f"[Backtest-Debug] SELL executed: shares={trade_shares}, value={trade_value:.2f}, balance={balance:.2f}"
                        )
                    else:
                        print(
                            f"[Backtest-Debug] SELL skipped: trade_shares=0, stock_owned={stock_owned}, sell_pct={sell_pct:.4f}"
                        )

            asset = balance + stock_owned * close_price
            current_date = dates[i] if i < len(dates) else str(i)

            results.append(
                {
                    "index": i,
                    "date": current_date,
                    "open": float(df.iloc[i][col_map.get("open", close_col)])
                    if "open" in col_map
                    else open_price,
                    "close": close_price,
                    "high": float(df.iloc[i][col_map.get("high", close_col)])
                    if "high" in col_map
                    else close_price,
                    "low": float(df.iloc[i][col_map.get("low", close_col)])
                    if "low" in col_map
                    else close_price,
                    "action": float(action)
                    if hasattr(action, "__float__")
                    else action,  # 转换numpy类型为Python float
                    "action_type": action_type,
                    "trade_shares": trade_shares,
                    "trade_value": round(trade_value, 2),
                    "balance": round(balance, 2),
                    "stock_owned": stock_owned,
                    "asset": round(asset, 2),
                    "baseline_asset": round(
                        bh_shares * close_price + bh_remaining_cash, 2
                    ),
                    "asset_change": round(asset - prev_asset, 2),
                }
            )
            if reasoning:
                results[-1]["reasoning"] = reasoning

            # 保存LLM数据 (prompt和action)
            if is_llm_agent and llm_saver:
                # 保存真实发送给LLM的prompt，避免审计时看到重建后的简化版本。
                try:
                    prompt = getattr(agent, "last_prompt", None)
                    if prompt:
                        if step_idx == 0:
                            llm_saver.save_first_prompt(prompt)
                        llm_saver.save_step_prompt(step_idx, prompt)
                except Exception as e:
                    print(f"[Backtest] Error saving prompt at step {step_idx}: {e}")

                # 保存action
                parse_meta = _get_llm_parse_meta(agent)
                llm_saver.save_action(
                    step_idx,
                    action,
                    action_type,
                    open_price,
                    reasoning,
                    date=current_date,
                    parse_status=parse_meta.get("parse_status"),
                    parse_note=parse_meta.get("parse_note"),
                )

            # Update progress
            session.update_progress(
                current_step=step_idx + 1,
                total_steps=total_steps,
                current_date=current_date,
                step_time_ms=step_time_ms,
            )

            # Save progress to persistent storage (rate limited in save_progress)
            manager.save_progress(session_id)

            # 【关键修复】让出事件循环，允许WebSocket轮询执行
            # LLM推理时间可能很长，必须定期让出事件循环，否则：
            # 1. WebSocket轮询被阻塞，前端60秒内收不到消息
            # 2. 前端标记为"连接中断"，但后端LLM仍在正常推理
            # 3. 前端可能显示"失败"状态
            # 解决方案：每步结束后让出事件循环一次
            # await asyncio.sleep(0)

            # Debug log every 50 steps
            if (step_idx + 1) % 50 == 0 or step_idx == 0:
                print(
                    f"[Backtest] Progress: {step_idx + 1}/{total_steps} ({session.progress_percent:.1f}%)"
                )

        # Calculate metrics
        if results:
            initial_asset = (
                request.initial_balance
                + request.initial_stock_owned * results[0]["close"]
            )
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
            baseline_return = (
                (baseline_final - bh_initial_asset) / bh_initial_asset
            ) * 100

            metrics = {
                "initial_asset": round(initial_asset, 2),
                "final_asset": round(final_asset, 2),
                "total_return": round(total_return, 2),
                "max_drawdown": round(max_dd, 2),
                "trading_days": len(results),
                "buy_count": buy_count,
                "sell_count": sell_count,
                "fallback_hold_count": llm_fallback_hold_count if is_llm_agent else 0,
                "llm_failure_total": llm_failure_total if is_llm_agent else 0,
                "llm_degraded": llm_failure_total > 0 if is_llm_agent else False,
                "baseline_initial": round(bh_initial_asset, 2),
                "baseline_final": round(baseline_final, 2),
                "baseline_return": round(baseline_return, 2),
                "excess_return": round(total_return - baseline_return, 2),
            }
        else:
            metrics = {}

        result = {
            "status": "success",
            "stock_code": request.stock_code,
            "agent_type": request.agent_type,
            "range": {"start": request.start_index, "end": request.end_index},
            "metrics": metrics,
            "results": results,
        }

        if is_llm_agent:
            result["llm_stats"] = agent.get_stats()
            action_history = agent.get_action_history()
            if action_history:
                result["llm_reasoning_sample"] = action_history[-10:]
            result["llm_failure_summary"] = {
                "policy": llm_failure_policy,
                "consecutive_threshold": llm_failure_consecutive_threshold,
                "retry_per_step": llm_retry_per_step,
                "failure_total": llm_failure_total,
                "fallback_hold_count": llm_fallback_hold_count,
                "last_error": llm_last_error,
            }

        manager.complete_session(session_id, result=result)
        print(
            f"[Backtest] Completed: session={session_id}, steps={session.current_step}, total_return={result.get('metrics', {}).get('total_return', 'N/A')}%"
        )

    except Exception as e:
        import traceback

        traceback.print_exc()
        manager.complete_session(session_id, error=str(e))
        print(f"[Backtest] Failed: session={session_id}, error={str(e)}")
