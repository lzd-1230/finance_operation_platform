"""
Validation and prediction API routes.
"""

import os
import sys
import time
import json
import asyncio
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any, Literal
from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, Request
from pydantic import BaseModel
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Add parent directory to path for imports
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.config import SystemConfig, EnvConfig
from .llm_config import get_llm_config_dict
from core.state_space import StateNormalizer, get_state_normalizer, ActionSpaceConfig
from core.price_offset_cache import get_price_offset_cache, calculate_price_offset
from core.inference_helper import InferenceHelper, InferenceConfig, create_inference_helper, get_action_description
from agents.ppo import PPOAgent
from data_sources.preprocessor import prepare_data_for_prediction, TRAINING_INDICATORS, DataPreprocessor, NON_NUMERIC_COLUMNS
from data_sources.akshare_source import AKShareDataSource
from envs.stock_day_env import SingleStockDayEnv

# Import SSE streaming modules
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import (
    create_sse_response,
    SSEConfig,
    EventDomain,
    EventType,
    get_last_event_id_from_request,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def fetch_latest_data_for_prediction(
    stock_code: str,
    seq_length: int,
    adjust: str = "qfq"
) -> Tuple[Optional[pd.DataFrame], Optional[str], bool]:
    """
    从AKShare实时获取最新数据并计算技术指标。

    Args:
        stock_code: 股票代码
        seq_length: 序列长度
        adjust: 复权类型 ('qfq'=前复权, 'hfq'=后复权, ''=不复权)

    Returns:
        Tuple of (处理后的DataFrame, 最新日期, 是否为实时数据)
        如果获取失败，返回 (None, None, False)
    """
    try:
        # 获取足够长度的历史数据用于计算技术指标
        # 需要额外的warmup期（约120天用于SMA-120等指标）
        end_date = datetime.now().strftime("%Y%m%d")
        # 获取过去1年数据确保足够计算所有指标
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

        logger.info(f"[Realtime] 正在从AKShare获取 {stock_code} 的实时数据...")
        source = AKShareDataSource()
        df = source.fetch_stock_data(
            symbol=stock_code,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust
        )

        if df is None or df.empty:
            logger.warning(f"[Realtime] AKShare返回空数据")
            return None, None, False

        logger.info(f"[Realtime] 获取到 {len(df)} 条原始数据")

        # 提取日期列（在添加指标前）
        date_col = None
        for col in ['日期', 'date', 'Date']:
            if col in df.columns:
                date_col = col
                break

        dates = []
        if date_col:
            dates = df[date_col].astype(str).tolist()

        # 添加技术指标
        preprocessor = DataPreprocessor()
        df = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)

        # 删除NaN（warmup期）
        initial_rows = len(df)
        df = df.dropna()
        dropped_rows = initial_rows - len(df)

        if dropped_rows > 0:
            dates = dates[dropped_rows:]

        logger.info(f"[Realtime] 添加指标后剩余 {len(df)} 条数据（删除 {dropped_rows} 条warmup数据）")

        if len(df) < seq_length:
            logger.warning(f"[Realtime] 数据不足: {len(df)} < {seq_length}")
            return None, None, False

        # 获取最新日期
        latest_date = dates[-1] if dates else "unknown"

        # 删除非数值列
        for col in NON_NUMERIC_COLUMNS:
            if col in df.columns:
                df = df.drop(columns=[col])

        logger.info(f"[Realtime] 成功获取实时数据，最新日期: {latest_date}")
        return df, latest_date, True

    except Exception as e:
        logger.warning(f"[Realtime] 获取实时数据失败: {e}, 将回退到本地数据")
        import traceback
        traceback.print_exc()
        return None, None, False


def _to_float(val):
    """安全转换为 Python float，处理 numpy/pandas 类型"""
    if val is None:
        return None
    if isinstance(val, (np.floating, np.float64, np.float32)):
        return float(val)
    return float(val)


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


class PredictionRequest(BaseModel):
    """Prediction request configuration."""
    model_path: str
    stock_code: str
    seq_length: int = 10
    num_predictions: int = 100  # Number of historical points to predict
    deterministic: bool = True  # Use deterministic policy by default
    uncertainty_enabled: bool = True  # Enable uncertainty estimation
    uncertainty_shrink_factor: float = 1.0  # Shrink factor for uncertainty adjustment
    uncertainty_perturbation_ratio: float = 0.02  # Perturbation ratio
    uncertainty_num_perturbations: int = 10  # Number of perturbations


class TomorrowPredictionRequest(BaseModel):
    """Tomorrow prediction request."""
    model_path: str
    stock_code: str
    seq_length: int = 10
    current_balance: float = 100000
    current_stock_owned: int = 5000
    adjust: str = "qfq"  # 'qfq' (前复权), 'hfq' (后复权), '' (不复权)
    deterministic: bool = True  # Use deterministic policy by default
    uncertainty_enabled: bool = True  # Enable uncertainty estimation
    uncertainty_shrink_factor: float = 1.0  # Shrink factor for uncertainty adjustment
    uncertainty_perturbation_ratio: float = 0.02  # Perturbation ratio
    uncertainty_num_perturbations: int = 10  # Number of perturbations


# Note: get_action_description is now imported from core.inference_helper

# Fixed scaling constants (replacing MinMaxScaler)
# Removed: from sklearn.preprocessing import MinMaxScaler

def prepare_state_from_data(
    df: pd.DataFrame,
    idx: int,
    seq_length: int,
    feature_names: List[str] = None,
    stock_owned: int = 0,
    balance: float = 0.0,
    num_account_features: int = 2,  # 2 for new models (stock_owned, balance)
    price_offset: float = 0.0  # Offset for stocks with negative prices
) -> np.ndarray:
    """Prepare state array from dataframe for model prediction.

    Uses centralized StateNormalizer for consistent scaling with training and backtesting.

    Args:
        df: DataFrame with stock data
        idx: Current index in the dataframe
        seq_length: Sequence length for the state window
        feature_names: List of feature column names (from model checkpoint)
        stock_owned: Current stock holdings (raw value, will be scaled)
        balance: Current cash balance (raw value, will be scaled)
        num_account_features: Number of account features to add (2 for new models)
        price_offset: Offset to add to price columns for stocks with negative prices

    Returns:
        State array with shape (seq_length, num_features + num_account_features)
    """
    if idx < seq_length:
        return None

    # Get window of data
    window = df.iloc[idx - seq_length:idx].copy()

    # Feature selection
    if feature_names:
        # Use exact features from model
        missing_cols = [c for c in feature_names if c not in window.columns]
        if missing_cols:
            print(f"[Validation] Warning: Missing columns {missing_cols}")
            return None
        window = window[feature_names]
    else:
        # Fallback to default features (legacy support)
        feature_columns = ['开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']
        available_cols = [c for c in feature_columns if c in window.columns]

        if len(available_cols) == 0:
            # Try English column names
            feature_columns = ['open', 'close', 'high', 'low', 'volume', 'amount']
            available_cols = [c for c in feature_columns if c in window.columns]

        if len(available_cols) == 0:
            return None
        window = window[available_cols]

    # Use centralized normalizer
    normalizer = get_state_normalizer()

    # Set price offset for stocks with negative prices (from forward adjustment)
    normalizer.set_price_offset(price_offset)

    if num_account_features >= 2:
        # Use normalizer with account features
        return normalizer.normalize_with_account(
            window,
            stock_owned,
            balance
        )
    else:
        # Legacy: normalize array and manually add single stock feature
        # (This path is rarely used for new models but kept for compatibility)
        features = normalizer.normalize_array(window)

        # Manually scale stock for legacy format
        stock_scaled = stock_owned * normalizer.scaling.STOCK_SCALE
        stock_col = np.full((features.shape[0], 1), stock_scaled, dtype=np.float32)
        return np.hstack([features, stock_col])


@router.post("/predict-history")
async def predict_history(request: PredictionRequest):
    """
    Run model predictions on historical data and validate direction accuracy.

    复用回测循环，只修改统计指标计算方式。
    - 回测重点：资产收益、最大回撤、夏普比率
    - 验证重点：方向预测准确率（买入→涨✅, 卖出→跌✅）
    """
    # Check model exists
    if not os.path.exists(request.model_path):
        raise HTTPException(status_code=404, detail=f"Model not found: {request.model_path}")

    # ⭐ 新增：验证股票代码是否存在
    from .validation_utils import validate_stock_code

    is_valid, error_msg, available_codes = validate_stock_code(request.stock_code)

    if not is_valid:
        # 返回友好的404错误
        raise HTTPException(
            status_code=404,
            detail={
                "error": error_msg,
                "requested_code": request.stock_code,
                "available_count": len(available_codes),
                "sample_available": available_codes[:10],  # 返回前10个可用代码
                "hint": f"请从以下可用股票中选择：{', '.join(available_codes[:5])}{'...' if len(available_codes) > 5 else ''}"
            }
        )

    try:
        # ========== 创建环境配置（与回测完全一致） ==========
        env_config = EnvConfig(
            code=request.stock_code,
            seq_length=request.seq_length,
            initial_balance=100000,
            initial_stock_owned=5000,
            transaction_fee=0.0003,
            punishment=0.03,
            fixed_quantity=True,
            random_init=False,
            min_episode_length=10,
            uncertainty_enabled=request.uncertainty_enabled,
            stock_list=[(request.stock_code, "raw")]  # 使用完整数据集
        )

        config = SystemConfig(env=env_config, train_mode=False)
        env = SingleStockDayEnv(config)

        df = env.get_data()

        # 计算预测范围
        # end_idx: 最后一天无法验证明日涨跌，所以用倒数第二天
        # start_idx: 至少需要 seq_length 天的历史数据
        end_idx = len(df) - 2  # 减2因为需要i+1的价格
        start_idx = max(request.seq_length, len(df) - request.num_predictions)

        # 确保start_idx不超过end_idx
        if start_idx > end_idx:
            start_idx = max(request.seq_length, end_idx - request.num_predictions + 1)

        print(f"[Predict History] Validation window: [{start_idx}, {end_idx}] ({end_idx - start_idx + 1} days)")

        # ========== 加载模型 ==========
        sample_state = env.get_state(request.seq_length)
        state_dim = sample_state.shape[1]

        model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)
        if model_config_dict:
            from core.config import ModelConfig
            model_config = ModelConfig(
                architecture=model_config_dict.get('architecture', 'lstm_base'),
                hidden_dim=model_config_dict.get('hidden_dim', 256),
                dropout=model_config_dict.get('dropout', model_config_dict.get('dropout_lstm', 0.2)),
                residual_num_lstm=model_config_dict.get('residual_num_lstm', 3),
                residual_num_fc=model_config_dict.get('residual_num_fc', 3),
                n_heads=model_config_dict.get('n_heads', 8),
                d_ff=model_config_dict.get('d_ff', 512),
                e_layers=model_config_dict.get('e_layers', 3)
            )
            model_config.seq_len = request.seq_length
            agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)
        else:
            agent = PPOAgent(state_dim=state_dim, continuous=True)

        agent.load(request.model_path, load_actor_only=True)

        # 设置不确定性估计
        if request.uncertainty_enabled:
            import torch
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            env.set_policy_for_uncertainty(agent.policy_old, device)

        # ========== ⭐ 复用回测循环函数 ==========
        from .backtest import run_backtest_with_env

        # 创建适配的request对象（包含backtest需要的字段）
        class BacktestRequestAdapter:
            def __init__(self, validation_request):
                self.deterministic = validation_request.deterministic
                self.initial_balance = 100000
                self.initial_stock_owned = 5000

        backtest_result = run_backtest_with_env(
            env=env,
            agent=agent,
            is_llm_agent=False,
            checkpoint_input_dim=state_dim,
            start_idx=start_idx,
            end_idx=end_idx,
            request=BacktestRequestAdapter(request)
        )

        raw_results = backtest_result["results"]

        # ========== ⭐ 计算验证特有指标（方向预测准确率） ==========
        correct_predictions = 0
        total_predictions = 0
        enriched_results = []

        # 获取收盘价列名
        close_col = None
        for col in ['收盘', 'close', 'Close']:
            if col in df.columns:
                close_col = col
                break

        for i, row in enumerate(raw_results):
            # 获取第二天价格（用于验证方向预测）
            if i + 1 < len(raw_results):
                next_close = raw_results[i + 1]["close"]
            else:
                # 最后一条记录，从df中获取
                next_close = df.iloc[row["index"] + 1][close_col]

            current_close = row["close"]
            actual_change = ((next_close - current_close) / current_close) * 100
            actual_direction = "up" if actual_change > 0 else ("down" if actual_change < 0 else "flat")

            # 判断预测是否正确
            is_correct = False
            if row["action_type"] == "buy" and actual_direction == "up":
                is_correct = True
            elif row["action_type"] == "sell" and actual_direction == "down":
                is_correct = True
            elif row["action_type"] == "hold" and abs(actual_change) < 0.5:
                is_correct = True

            total_predictions += 1
            if is_correct:
                correct_predictions += 1

            # 补全预测展示字段（兼容老数据）
            action_info = get_action_description(row.get("action", 0))
            if row.get("price") is None:
                row["price"] = row.get("close")
            if not row.get("action_description"):
                row["action_description"] = action_info.get("description")
            if row.get("action_percentage") is None:
                row["action_percentage"] = action_info.get("percentage")
            if row.get("confidence_level") is None:
                confidence_level, confidence_note = _get_confidence_info(row.get("uncertainty"), action_info.get("type", row.get("action_type", "")))
                row["confidence_level"] = confidence_level
                row["confidence_note"] = confidence_note

            # 添加验证特有字段
            enriched_results.append({
                **row,  # 保留所有回测字段（index, date, open, close, action, balance, stock_owned, asset等）
                "actual_change": round(actual_change, 2),
                "actual_direction": actual_direction,
                "is_correct": is_correct,
                "next_close": next_close
            })

        accuracy = (correct_predictions / total_predictions * 100) if total_predictions > 0 else 0

        # 统计各类action的准确率
        buy_correct = sum(1 for r in enriched_results if r["action_type"] == "buy" and r["is_correct"])
        buy_total = sum(1 for r in enriched_results if r["action_type"] == "buy")
        sell_correct = sum(1 for r in enriched_results if r["action_type"] == "sell" and r["is_correct"])
        sell_total = sum(1 for r in enriched_results if r["action_type"] == "sell")
        hold_correct = sum(1 for r in enriched_results if r["action_type"] == "hold" and r["is_correct"])
        hold_total = sum(1 for r in enriched_results if r["action_type"] == "hold")

        # 验证账户状态是否动态变化（调试用）
        initial_balance = enriched_results[0]["balance"] if enriched_results else 0
        final_balance = enriched_results[-1]["balance"] if enriched_results else 0
        initial_stock = enriched_results[0]["stock_owned"] if enriched_results else 0
        final_stock = enriched_results[-1]["stock_owned"] if enriched_results else 0

        print(f"[Predict History] Account state changed: balance {initial_balance}→{final_balance}, stock {initial_stock}→{final_stock}")

        return {
            "status": "success",
            "stock_code": request.stock_code,
            "total_predictions": total_predictions,
            "accuracy": round(float(accuracy), 2),

            # 验证特有统计
            "direction_accuracy": {
                "buy": {
                    "correct": buy_correct,
                    "total": buy_total,
                    "rate": round(buy_correct / buy_total * 100, 2) if buy_total > 0 else 0
                },
                "sell": {
                    "correct": sell_correct,
                    "total": sell_total,
                    "rate": round(sell_correct / sell_total * 100, 2) if sell_total > 0 else 0
                },
                "hold": {
                    "correct": hold_correct,
                    "total": hold_total,
                    "rate": round(hold_correct / hold_total * 100, 2) if hold_total > 0 else 0
                }
            },

            # 保留账户状态变化（验证动态更新是否生效）
            "account_tracking": {
                "initial_balance": float(initial_balance),
                "final_balance": float(final_balance),
                "initial_stock": int(initial_stock),
                "final_stock": int(final_stock),
                "final_asset": float(enriched_results[-1]["asset"]) if enriched_results else 0,
            },

            # 原始预测结果
            "predictions": enriched_results
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict-next")
async def predict_next(request: TomorrowPredictionRequest):
    """
    Predict tomorrow's trading action based on latest data.

    Now fetches real-time data from AKShare first, falls back to local CSV if unavailable.
    Uses SingleStockDayEnv to ensure consistency with backtest system.
    """
    # Check model exists
    if not os.path.exists(request.model_path):
        raise HTTPException(status_code=404, detail=f"Model not found: {request.model_path}")

    # ⭐ 新增：验证股票代码是否存在
    from .validation_utils import validate_stock_code

    is_valid, error_msg, available_codes = validate_stock_code(request.stock_code)

    if not is_valid:
        raise HTTPException(
            status_code=404,
            detail={
                "error": error_msg,
                "requested_code": request.stock_code,
                "available_count": len(available_codes),
                "sample_available": available_codes[:10],
                "hint": f"请从以下可用股票中选择：{', '.join(available_codes[:5])}{'...' if len(available_codes) > 5 else ''}"
            }
        )

    try:
        # ========== 1. 尝试实时获取最新数据 ==========
        realtime_df, realtime_date, is_realtime = fetch_latest_data_for_prediction(
            request.stock_code,
            request.seq_length,
            request.adjust
        )

        use_realtime = realtime_df is not None and len(realtime_df) >= request.seq_length
        data_source = "realtime" if use_realtime else "local_csv"

        print(f"[Predict Next] 数据源: {data_source}")

        # ========== 2. 创建环境配置 ==========
        env_config = EnvConfig(
            code=request.stock_code,
            seq_length=request.seq_length,
            initial_balance=request.current_balance,
            initial_stock_owned=request.current_stock_owned,
            transaction_fee=0.0003,
            fixed_quantity=True,
            random_init=False,
            min_episode_length=10,
            uncertainty_enabled=request.uncertainty_enabled
        )

        config = SystemConfig(env=env_config, train_mode=False)

        # ========== 3. 根据数据源选择不同的状态构建方式 ==========
        if use_realtime:
            # 使用实时数据
            print(f"[Predict Next] 使用实时数据，最新日期: {realtime_date}")

            # 创建环境并注入实时数据
            env = SingleStockDayEnv(config)
            env.inject_realtime_data(realtime_df)

            df = realtime_df
            latest_date = realtime_date
            price_offset = env.get_price_offset()
        else:
            # 回退到本地CSV数据
            print(f"[Predict Next] 使用本地CSV数据")
            env = SingleStockDayEnv(config)

            df = env.get_data()
            dates = env.get_dates()
            latest_date = str(dates[-1]) if dates else "unknown"
            price_offset = env.get_price_offset()

        print(f"[Predict Next] Environment created for {request.stock_code}")

        if len(df) < request.seq_length:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient data: {len(df)} rows, need at least {request.seq_length}"
            )

        # Get latest price
        close_col = None
        for col in ['收盘', 'close', 'Close']:
            if col in df.columns:
                close_col = col
                break

        latest_price = float(df.iloc[-1][close_col]) if close_col else 1.0

        # Set account state in environment
        env.stock_owned = request.current_stock_owned
        env.balance = request.current_balance
        print(f"[Predict Next] Account state: stock_owned={request.current_stock_owned}, balance={request.current_balance}")

        # Get state from environment (automatically applies fallback and padding)
        state = env.get_state(len(df))

        if state is None:
            raise HTTPException(status_code=500, detail="Failed to prepare state from environment")

        # Load model config
        model_config_dict = PPOAgent.load_config_from_checkpoint(request.model_path)

        if price_offset > 0:
            print(f"[Predict Next] Using price offset: {price_offset}")

        # Initialize agent with correct architecture
        state_dim = state.shape[1]
        if model_config_dict:
            from core.config import ModelConfig
            model_config = ModelConfig(
                architecture=model_config_dict.get('architecture', 'lstm_base'),
                hidden_dim=model_config_dict.get('hidden_dim', 256),
                dropout=model_config_dict.get('dropout', model_config_dict.get('dropout_lstm', 0.2)),
                residual_num_lstm=model_config_dict.get('residual_num_lstm', 3),
                residual_num_fc=model_config_dict.get('residual_num_fc', 3),
                n_heads=model_config_dict.get('n_heads', 8),
                d_ff=model_config_dict.get('d_ff', 512),
                e_layers=model_config_dict.get('e_layers', 3)
            )
            model_config.seq_len = request.seq_length
            agent = PPOAgent(state_dim=state_dim, model_config=model_config, continuous=True)
        else:
            agent = PPOAgent(state_dim=state_dim, continuous=True)
        agent.load(request.model_path, load_actor_only=True)  # 只加载 actor 用于推理

        # Create InferenceHelper for uncertainty-aware prediction
        inference_config = InferenceConfig(
            deterministic=request.deterministic,
            uncertainty_enabled=request.uncertainty_enabled,
            perturbation_ratio=request.uncertainty_perturbation_ratio,
            shrink_factor=request.uncertainty_shrink_factor,
            num_perturbations=request.uncertainty_num_perturbations
        )
        inference_helper = InferenceHelper(agent, inference_config)
        print(f"[Predict Next] InferenceHelper created: deterministic={request.deterministic}, uncertainty={request.uncertainty_enabled}")

        # Get prediction using InferenceHelper
        result = inference_helper.infer(state)
        action = result.action
        action_info = {"type": result.action_type, "description": result.action_description, "percentage": result.action_percentage}
        uncertainty = result.uncertainty
        confidence_level = result.confidence_level
        confidence_note = result.confidence_note

        print(f"[Predict Next] Prediction: action={action:.4f}, original={result.original_action:.4f}, uncertainty={uncertainty:.4f}, confidence={confidence_level}")

        # Calculate suggested trade
        suggested_trade = None
        if action_info["type"] == "buy" and action_info["percentage"] > 0:
            max_buyable = request.current_balance / latest_price if latest_price else 0
            buy_amount = int(max_buyable * action_info["percentage"] / 100)
            suggested_trade = {
                "action": "买入",
                "shares": buy_amount,
                "estimated_cost": round(buy_amount * latest_price, 2) if latest_price else 0
            }
        elif action_info["type"] == "sell" and action_info["percentage"] > 0:
            sell_amount = int(request.current_stock_owned * action_info["percentage"] / 100)
            suggested_trade = {
                "action": "卖出",
                "shares": sell_amount,
                "estimated_value": round(sell_amount * latest_price, 2) if latest_price else 0
            }
        else:
            suggested_trade = {
                "action": "持仓",
                "shares": 0,
                "reason": "模型建议维持当前持仓"
            }

        return {
            "status": "success",
            "stock_code": request.stock_code,
            "prediction_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_source": data_source,  # 新增：标注数据来源 ("realtime" 或 "local_csv")
            "is_realtime": use_realtime,  # 新增：是否为实时数据
            "data_updated_to": latest_date,
            "latest_price": latest_price,
            "adjust": request.adjust,
            "action_code": float(action),
            "original_action": float(result.original_action),
            "action_type": action_info["type"],
            "action_description": action_info["description"],
            "suggested_trade": suggested_trade,
            "uncertainty": round(uncertainty, 4),
            "confidence_level": confidence_level,
            "confidence_note": confidence_note if request.uncertainty_enabled else "此预测基于模型学习的历史模式，仅供参考，不构成投资建议"
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/available-data")
async def list_available_data():
    """
    List stocks available for validation.

    返回所有可用于验证的股票代码列表。
    """
    from .validation_utils import list_available_stocks

    config = SystemConfig()
    stock_path = config.paths.stock_data_path  # ✅ 修复：使用正确的路径
    available_codes = list_available_stocks(stock_path)

    # 构建详细信息
    stocks = []
    for code in available_codes:
        filepath = os.path.join(stock_path, f"{code}.csv")
        try:
            df = pd.read_csv(filepath, nrows=1)  # 只读取1行获取列信息
            latest_date = str(df.iloc[-1].get('日期', 'unknown')) if len(df) > 0 else 'unknown'

            # 获取完整行数（避免读取整个文件）
            with open(filepath, 'r', encoding='utf-8') as f:
                row_count = sum(1 for line in f) - 1  # 减去表头

            stocks.append({
                "code": code,
                "rows": row_count,
                "latest_date": latest_date,
                "path": filepath
            })
        except Exception as e:
            logger.warning(f"Failed to read {filepath}: {e}")
            stocks.append({
                "code": code,
                "rows": 0,
                "latest_date": "unknown",
                "path": filepath,
                "error": str(e)
            })

    return {
        "stocks": stocks,
        "total": len(stocks),
        "data_path": stock_path
    }


# ==================== Helper Functions ====================

def _atomic_write_json(file_path, data) -> None:
    """Atomically write JSON to avoid readers observing partial file content."""
    from pathlib import Path
    temp_file = file_path.with_name(
        f"{file_path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    )
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        temp_file.replace(file_path)
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass


# ==================== SSE Event Queues ====================

_validation_event_queues: Dict[str, asyncio.Queue] = {}


def _publish_validation_event(session_id: str, event_type: str, data: dict):
    """Publish validation event to SSE subscribers."""
    queue = _validation_event_queues.get(session_id)
    if queue:
        try:
            queue.put_nowait({"type": event_type, "payload": data})
        except asyncio.QueueFull:
            pass


# ==================== LLM Validation API ====================

# Import session manager for validation sessions
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from backtest.session import get_session_manager, BacktestStatus
from backtest.state_manager import get_state_manager
from core.config import LLMConfig


class ValidationRequest(BaseModel):
    """LLM validation configuration request."""
    stock_code: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_index: Optional[int] = None  # Alternative to date range
    end_index: Optional[int] = None
    seq_length: int = 10
    initial_balance: float = 100000
    llm_config: Optional[Dict[str, Any]] = None  # 保留向后兼容
    llm_profile_id: Optional[str] = None  # 新增：支持profile系统
    compare_with_ppo: bool = False
    model_path: Optional[str] = None
    # LLM failure policy options
    llm_failure_policy: Literal["continue", "fail_fast"] = "fail_fast"
    llm_failure_consecutive_threshold: int = 3
    llm_retry_per_step: int = 0
    debug_mode: bool = False


def start_validation_process(session_id: str, config_dict: dict) -> bool:
    """Start LLM validation as a separate subprocess.

    This allows validation to survive server restarts.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary

    Returns:
        True if process started successfully
    """
    try:
        python_exe = sys.executable
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'validation_process.py'
        )
        script_path = os.path.abspath(script_path)

        if not os.path.exists(script_path):
            print(f"[Validation] ERROR: validation_process.py not found at {script_path}")
            return False

        config_json = json.dumps(config_dict)
        cmd = [python_exe, script_path, '--session-id', session_id, '--config', config_json]

        # Windows: Make process independent of server
        kwargs = {}
        if sys.platform == 'win32':
            kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS

        # Create log file for subprocess output
        from core.config import SystemConfig
        config = SystemConfig()
        LOG_DIR = Path(config.paths.log_dir) / "validation_subprocess"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOG_DIR / f"{session_id}.log"

        # Open log file for writing subprocess output
        log_fh = open(log_file, 'w', encoding='utf-8')

        process = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(script_path),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **kwargs
        )

        # Close log file handle - process has inherited it
        log_fh.close()

        # Save PID and process_type to session manager
        manager = get_session_manager()
        session = manager.get_session(session_id)
        if session:
            session.pid = process.pid
            session.process_type = "subprocess"

        # Save log_file path to state file for API access
        state_manager = get_state_manager()
        raw_state = state_manager.load_raw_state(session_id)
        if raw_state:
            raw_state['log_file'] = str(log_file)
            state_file_path = state_manager.get_state_file_path(session_id)
            if state_file_path:
                _atomic_write_json(state_file_path, raw_state)

        print(f"[Validation] Started subprocess: session={session_id}, pid={process.pid}, log={log_file}")
        return True

    except Exception as e:
        print(f"[Validation] Failed to start subprocess: {e}")
        import traceback
        traceback.print_exc()
        return False


@router.post("/start")
async def start_validation(request: ValidationRequest) -> Dict:
    """
    Start LLM validation backtest.
    Returns session_id for WebSocket connection.

    The validation runs as an independent subprocess (survives server restart).
    It records LLM predicted actions without executing real trades,
    then compares predicted actions vs actual returns.
    """
    # Validate LLM config - 与回测接口保持一致的逻辑
    # 优先使用profile，其次使用legacy配置
    if request.llm_profile_id:
        saved_llm_config = get_llm_config_dict(profile_id=request.llm_profile_id)
        print(f"[Validation] Loading LLM config from profile: {request.llm_profile_id}")
    else:
        saved_llm_config = get_llm_config_dict()
        print(f"[Validation] Loading LLM config from legacy config file")

    # 如果前端传了llm_config，使用前端的（向后兼容）
    # 否则使用保存的配置
    if request.llm_config and request.llm_config.get('api_key'):
        llm_config = request.llm_config
        print(f"[Validation] Using LLM config from request")
    else:
        # 验证保存的配置是否有效
        if not saved_llm_config.get('api_key'):
            raise HTTPException(
                status_code=400,
                detail="LLM API key not configured. Please configure in Backtest settings first."
            )
        llm_config = saved_llm_config
        print(f"[Validation] Using saved LLM config")

    # Create config dict for subprocess
    config_dict = {
        'stock_code': request.stock_code,
        'start_date': request.start_date,
        'end_date': request.end_date,
        'start_index': request.start_index,
        'end_index': request.end_index,
        'seq_length': request.seq_length,
        'initial_balance': request.initial_balance,
        'llm_config': llm_config,
        'compare_with_ppo': request.compare_with_ppo,
        'model_path': request.model_path,
        'llm_failure_policy': request.llm_failure_policy,
        'llm_failure_consecutive_threshold': request.llm_failure_consecutive_threshold,
        'llm_retry_per_step': request.llm_retry_per_step,
        'debug_mode': request.debug_mode,
        'agent_type': 'llm_validation'  # Mark as validation session
    }

    # Create session using session manager
    manager = get_session_manager()
    session = manager.create_session(config_dict)

    # Start validation as subprocess
    success = start_validation_process(session.session_id, config_dict)

    if not success:
        manager.complete_session(session.session_id, error="Failed to start validation process")
        raise HTTPException(status_code=500, detail="Failed to start validation process")

    return {
        "status": "started",
        "session_id": session.session_id,
        "process_type": "subprocess",
        "message": "LLM Validation started as independent process. Connect to SSE for progress updates.",
        "sse_url": f"/api/validation/stream/{session.session_id}",
        "config": {
            "stock_code": request.stock_code,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "seq_length": request.seq_length
        }
    }


@router.get("/{session_id}/status")
async def get_validation_status(session_id: str) -> Dict:
    """Get validation progress and results."""
    manager = get_session_manager()
    state_manager = get_state_manager()

    # Try to get session from memory first
    session = manager.get_session(session_id)

    # If not in memory, try to restore from file
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Validation session not found")

    # For subprocess mode, read state from file for real-time updates
    if session.process_type == "subprocess":
        # Read state from validation state file
        state = state_manager.load_raw_state(session_id)
        if state:
            return {
                "session_id": session_id,
                "status": state.get('status', session.status.value),
                "current_step": state.get('current_step', 0),
                "total_steps": state.get('total_steps', 0),
                "progress_percent": state.get('progress_percent', 0.0),
                "current_date": state.get('current_date', ''),
                "elapsed_time": state.get('elapsed_time', 0.0),
                "step_time_ms": state.get('step_time_ms', 0.0),
                "avg_step_time_ms": state.get('avg_step_time_ms', 0.0),
                "validation_info": state.get('validation_info', {}),
                "metrics": state.get('metrics'),
                "error": state.get('error_message') or state.get('error'),
                "log_file": state.get('log_file', '')
            }

    # For thread mode or fallback
    return {
        "session_id": session_id,
        "status": session.status.value,
        "current_step": session.current_step,
        "total_steps": session.total_steps,
        "progress_percent": session.progress_percent,
        "current_date": session.current_date,
        "elapsed_time": session.elapsed_time,
        "step_time_ms": session.step_time_ms,
        "avg_step_time_ms": session.avg_step_time_ms,
        "metrics": session.result.get('metrics') if session.result else None,
        "error": session.error
    }


@router.post("/{session_id}/cancel")
async def cancel_validation(session_id: str) -> Dict:
    """Cancel a running validation."""
    manager = get_session_manager()

    # Try memory first, then file
    session = manager.get_session(session_id)
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Validation session not found")

    # Check if session is in a state that can be cancelled
    if session.status not in (BacktestStatus.PENDING, BacktestStatus.RUNNING):
        return {
            "status": "cancelled" if session.status == BacktestStatus.CANCELLED else "unchanged",
            "session_id": session_id,
            "message": f"Session is already {session.status.value}, cannot cancel"
        }

    # Cancel via session manager (sets both cancel_requested and stop_requested flags)
    cancelled = manager.cancel_session(session_id)

    if cancelled:
        return {
            "status": "cancelling",
            "session_id": session_id,
            "message": "Validation cancellation requested"
        }
    else:
        return {
            "status": "failed",
            "session_id": session_id,
            "message": "Failed to cancel validation"
        }


@router.get("/{session_id}/result")
async def get_validation_result(session_id: str) -> Dict:
    """Get final validation result."""
    manager = get_session_manager()
    state_manager = get_state_manager()

    # Try memory first, then file
    session = manager.get_session(session_id)
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Validation session not found")

    # Read from state file for completed results
    state = state_manager.load_raw_state(session_id)
    if state:
        metrics = state.get('metrics')
        status = state.get('status', 'unknown')

        return {
            "session_id": session_id,
            "status": status,
            "metrics": metrics,
            "config": session.config,
            "error": state.get('error_message') or state.get('error')
        }

    return {
        "session_id": session_id,
        "status": session.status.value,
        "metrics": session.result.get('metrics') if session.result else None,
        "config": session.config,
        "error": session.error
    }


@router.get("/list")
async def list_validations() -> Dict:
    """List all validation sessions."""
    manager = get_session_manager()
    state_manager = get_state_manager()

    # First list sessions in memory
    memory_sessions = manager.list_sessions()

    # Also check for sessions that might only be in files
    running_states = state_manager.list_running_states()

    # Combine and deduplicate
    all_sessions = []
    seen_ids = set()

    for s in memory_sessions:
        if s['session_id'] not in seen_ids:
            all_sessions.append(s)
            seen_ids.add(s['session_id'])

    for state in running_states:
        if state.session_id not in seen_ids:
            all_sessions.append({
                "session_id": state.session_id,
                "status": state.status,
                "agent_type": state.agent_type,
                "progress_percent": state.progress_percent,
                "current_step": state.current_step,
                "total_steps": state.total_steps
            })
            seen_ids.add(state.session_id)

    return {
        "validations": all_sessions,
        "total": len(all_sessions)
    }


@router.websocket("/ws/{session_id}")
async def validation_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time validation progress.

    Actively polls for progress updates every 0.3 seconds.
    For subprocess mode, reads state from file.
    """
    manager = get_session_manager()
    state_manager = get_state_manager()

    # Try to get session from memory first
    session = manager.get_session(session_id)

    # If not in memory, try to restore from file
    if not session:
        session = manager.restore_session_from_file(session_id)

    if not session:
        await websocket.close(code=4004, reason="Session not found")
        return

    await websocket.accept()
    print(f"[Validation WS] Connected: session={session_id}, process_type={session.process_type}")

    try:
        while True:
            # For subprocess mode, read state from file
            if session.process_type == "subprocess":
                state = state_manager.load_raw_state(session_id)
                if state:
                    status = state.get('status', 'unknown')
                    current_step = state.get('current_step', 0)
                    total_steps = state.get('total_steps', 0)
                    progress_percent = state.get('progress_percent', 0.0)
                    elapsed_time = state.get('elapsed_time', 0.0)
                    current_date = state.get('current_date', '')
                    validation_info = state.get('validation_info', {})
                    metrics = state.get('metrics')
                    error = state.get('error_message') or state.get('error')
                    logs = state.get('logs', [])
                    streaming_chunks = state.get('streaming_chunks', [])

                    # Estimate remaining time
                    estimated_remaining = 0.0
                    if current_step > 0 and total_steps > 0:
                        time_per_step = elapsed_time / current_step
                        remaining_steps = total_steps - current_step
                        estimated_remaining = time_per_step * remaining_steps

                    data = {
                        "type": "progress",
                        "session_id": session_id,
                        "status": status,
                        "current_step": current_step,
                        "total_steps": total_steps,
                        "progress_percent": round(progress_percent, 1),
                        "current_date": current_date,
                        "agent_type": "llm_validation",
                        "elapsed_time": round(elapsed_time, 1),
                        "estimated_remaining": round(estimated_remaining, 1),
                        "validation_info": validation_info,
                        "metrics": metrics,
                        "logs": logs,
                        "streaming_chunks": streaming_chunks
                    }

                    # Check if completed
                    if status in ("completed", "failed", "cancelled"):
                        data["type"] = "completed"
                        data["error"] = error

                    await websocket.send_json(data)

                    if status in ("completed", "failed", "cancelled"):
                        break
                else:
                    # State file not found
                    await websocket.send_json({
                        "type": "error",
                        "session_id": session_id,
                        "message": "State file not found"
                    })
                    break
            else:
                # Thread mode: use session from memory
                data = session.to_progress_dict()
                await websocket.send_json(data)

                if session.status in (BacktestStatus.COMPLETED, BacktestStatus.FAILED, BacktestStatus.CANCELLED):
                    break

            await asyncio.sleep(0.3)

    except WebSocketDisconnect:
        print(f"[Validation WS] Client disconnected: session={session_id}")
    except Exception as e:
        print(f"[Validation WS] Error: session={session_id}, error={e}")
    finally:
        print(f"[Validation WS] Connection closed: session={session_id}")


# SSE Endpoint for validation real-time progress

@router.get("/stream/{session_id}")
async def validation_stream(request: Request, session_id: str):
    """
    SSE endpoint for validation real-time updates.

    Features:
    - Real-time progress updates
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
    _validation_event_queues[session_id] = event_queue

    # Create SSE response
    response = create_sse_response(
        session_id=session_id,
        domain=EventDomain.VALIDATION.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(heartbeat_interval=15),
        last_event_id=last_event_id,
        event_queue=event_queue
    )

    # Clean up queue when done
    def cleanup():
        _validation_event_queues.pop(session_id, None)

    # Return response with cleanup
    return response
