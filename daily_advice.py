#!/usr/bin/env python3
"""
定时投资建议任务
- 每个交易日 18:00 运行
- 跑 PPO 回测信号 + LLM 交易信号 + 技术面分析
- 生成综合投资建议
- 推送到飞书
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

import json, re, time, traceback
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from data_sources.preprocessor import load_stock_data, read_stock_csv
from core.config import SystemConfig, LLMConfig
from agents.llm_agent import LLMAgent
from scripts.daily_advice_data import DataFreshnessError, ensure_daily_advice_data_fresh

# ============================================================
# 配置
# ============================================================
STOCKS = [
    ("601919", "中远海控"),
    ("513130", "恒生科技ETF"),
    ("518880", "黄金ETF"),
]

LLM_PROFILE = "5169d286"  # Qwen3-Coder-Next
BACKEND_URL = "http://localhost:8000"
PORTFOLIO_STATE_DIR = "./portfolio_state"
TRAINING_STATE_DIR = "./training_state"
MODEL_DIR = "./model"

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, "daily_advice.log"), "a") as f:
        f.write(line + "\n")

# ============================================================
# 1. 技术面分析
# ============================================================
def classify_macd_signal(current_hist, previous_hist=None):
    """Distinguish a fresh MACD cross from an ongoing positive/negative state."""
    current_hist = float(current_hist or 0)
    previous_hist = None if previous_hist is None else float(previous_hist)

    if previous_hist is not None:
        if current_hist > 0 and previous_hist <= 0:
            return {
                "macd": "今日金叉",
                "macd_signal_state": "多头区",
                "macd_cross": "金叉",
            }
        if current_hist < 0 and previous_hist >= 0:
            return {
                "macd": "今日死叉",
                "macd_signal_state": "空头区",
                "macd_cross": "死叉",
            }

    if current_hist > 0:
        return {
            "macd": "多头延续",
            "macd_signal_state": "多头区",
            "macd_cross": "无新交叉",
        }
    if current_hist < 0:
        return {
            "macd": "空头延续",
            "macd_signal_state": "空头区",
            "macd_cross": "无新交叉",
        }
    return {
        "macd": "零轴附近",
        "macd_signal_state": "中性",
        "macd_cross": "无新交叉",
    }


def analyze_technicals(code, name, config):
    result = load_stock_data(code, "raw", config.paths.stock_data_path, None, True)
    df = result[0]
    dropped = result[1]
    raw_df = read_stock_csv(os.path.join(config.paths.stock_data_path, f"{code}.csv"))
    raw_df = raw_df.iloc[dropped:].reset_index(drop=True)
    
    last = df.iloc[-1]
    close = float(raw_df.iloc[-1, 3])
    
    chg_5d = (close - float(raw_df.iloc[-6, 3])) / float(raw_df.iloc[-6, 3]) * 100 if len(raw_df) > 5 else 0
    chg_20d = (close - float(raw_df.iloc[-21, 3])) / float(raw_df.iloc[-21, 3]) * 100 if len(raw_df) > 20 else 0
    
    sma30 = last.get("close_30_sma", 0)
    sma60 = last.get("close_60_sma", 0)
    rsi = last.get("rsi_30", last.get("rsi_14", 0))
    macd_hist = last.get("macd_hist", 0)
    prev_macd_hist = df.iloc[-2].get("macd_hist", None) if len(df) > 1 else None
    boll_ub = last.get("boll_ub", 0)
    boll_lb = last.get("boll_lb", 0)
    dx = last.get("dx_30", 0)
    kdj_j = last.get("kdj_j", 0)
    
    if close > sma30 > sma60: trend = "多头↗"
    elif close < sma30 < sma60: trend = "空头↘"
    else: trend = "震荡↔"
    
    macd_info = classify_macd_signal(macd_hist, prev_macd_hist)
    rsi_state = "超买" if rsi > 70 else ("超卖" if rsi < 30 else "中性")
    
    return {
        "code": code, "name": name, "close": close,
        "chg_5d": round(chg_5d, 2), "chg_20d": round(chg_20d, 2),
        "trend": trend,
        "macd": macd_info["macd"],
        "macd_signal_state": macd_info["macd_signal_state"],
        "macd_cross": macd_info["macd_cross"],
        "macd_hist": round(float(macd_hist), 4),
        "prev_macd_hist": round(float(prev_macd_hist), 4) if prev_macd_hist is not None else None,
        "rsi": round(float(rsi), 1), "rsi_state": rsi_state,
        "sma30": round(float(sma30), 2), "sma60": round(float(sma60), 2),
        "boll": f"{round(float(boll_lb),2)}~{round(float(boll_ub),2)}",
        "dx": round(float(dx), 1), "kdj_j": round(float(kdj_j), 1),
    }

# ============================================================
# 2. PPO 回测信号 (通过 API)
# ============================================================
def _stock_code_from_training_state(state):
    if not isinstance(state, dict):
        return None
    for key in ("stock_code", "current_stock_code"):
        if state.get(key):
            return str(state[key])
    config = state.get("config")
    if isinstance(config, dict):
        if config.get("stock_code"):
            return str(config["stock_code"])
        stock_configs = config.get("stock_configs") or []
        if len(stock_configs) == 1 and isinstance(stock_configs[0], dict):
            return str(stock_configs[0].get("code") or "")
    return None


import logging
logger = logging.getLogger(__name__)


def resolve_ppo_model_for_stock(code, training_state_dir=TRAINING_STATE_DIR, model_dir=MODEL_DIR):
    code = str(code)
    candidates = []
    state_dir = Path(training_state_dir)
    if state_dir.exists():
        for state_path in state_dir.glob("*.json"):
            if state_path.name.endswith("_best.json"):
                continue
            try:
                with open(state_path, encoding="utf-8") as f:
                    state = json.load(f)
            except Exception:
                continue
            if _stock_code_from_training_state(state) != code:
                continue
            session_id = state.get("session_id") or state_path.stem
            best_reward = state.get("best_reward_mean_50")
            if best_reward is None:
                best_reward = -float("inf")
            for suffix, priority in (("_best.pth", 3), ("_checkpoint.pth", 2)):
                checkpoint = state_dir / f"{session_id}{suffix}"
                if checkpoint.exists():
                    candidates.append((priority, best_reward, checkpoint.stat().st_mtime, str(checkpoint)))

    legacy_dir = Path(model_dir)
    if legacy_dir.exists():
        for checkpoint in legacy_dir.glob(f"*{code}*.pth"):
            candidates.append((1, -float("inf"), checkpoint.stat().st_mtime, str(checkpoint)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    logger.info(f"Selected PPO model for {code}: {candidates[0][3]} (reward={candidates[0][1]:.2f})")
    return candidates[0][3]


def _classify_ppo_direction(score, threshold=0.25):
    if score >= threshold:
        return "看涨"
    if score <= -threshold:
        return "看跌"
    return "中性"


def _extract_latest_ppo_direction(results, threshold=0.25):
    """Extract latest signed direction strength from backtest return_pred rows."""
    for row in reversed(results or []):
        preds = row.get("return_pred")
        if not isinstance(preds, list) or not preds:
            continue

        masks = row.get("return_masks")
        horizons = row.get("return_pred_horizons") or []
        valid_indices = []
        for idx, value in enumerate(preds):
            if value is None:
                continue
            if isinstance(masks, list) and idx < len(masks) and float(masks[idx]) <= 0:
                continue
            valid_indices.append(idx)
        if not valid_indices:
            continue

        score = None
        horizon = None
        if len(valid_indices) >= 2 and horizons:
            positive_idx = next(
                (idx for idx in valid_indices if idx < len(horizons) and float(horizons[idx]) > 0),
                valid_indices[0],
            )
            negative_idx = next(
                (idx for idx in valid_indices if idx < len(horizons) and float(horizons[idx]) < 0),
                None,
            )
            if negative_idx is not None and negative_idx != positive_idx:
                score = float(preds[positive_idx]) - float(preds[negative_idx])
            else:
                score = float(preds[positive_idx])
            horizon = int(abs(float(horizons[positive_idx]))) if positive_idx < len(horizons) else None
        else:
            idx = valid_indices[0]
            score = float(preds[idx])
            if idx < len(horizons):
                horizon = int(abs(float(horizons[idx])))

        if score is None:
            continue

        score = max(-1.0, min(1.0, float(score)))
        return {
            "ppo_direction_score": round(score, 2),
            "ppo_direction_label": _classify_ppo_direction(score, threshold),
            "ppo_direction_horizon": horizon or 20,
            "ppo_direction_date": row.get("date"),
        }
    return {}


def format_ppo_direction(row):
    if "ppo_direction_score" not in row:
        return "—"
    score = float(row.get("ppo_direction_score", 0.0))
    sign = "+" if score >= 0 else ""
    horizon = row.get("ppo_direction_horizon") or 20
    return f"{row.get('ppo_direction_label', '中性')}({sign}{score:.2f}/{horizon}日)"


def get_ppo_signal(code):
    import requests
    model_path = resolve_ppo_model_for_stock(code)
    if not model_path:
        return {"ppo_error": "no matched PPO model"}
    try:
        r = requests.post(f"{BACKEND_URL}/api/backtest/run-range", json={
            "stock_code": code, "model_path": model_path,
            "start_date": (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
            "seq_length": 60, "agent_type": "ppo", "deterministic": True, "dataset": "raw",
        }, timeout=60)
        d = r.json()
        m = d.get("metrics", {})
        signal = {
            "ppo_return": round(m.get("total_return", 0), 2),
            "ppo_baseline": round(m.get("baseline_return", 0), 2),
            "ppo_excess": round(m.get("excess_return", 0), 2),
            "ppo_trades": m.get("buy_count", 0) + m.get("sell_count", 0),
            "ppo_model_path": model_path,
        }
        signal.update(_extract_latest_ppo_direction(d.get("results", [])))
        return signal
    except Exception as e:
        return {"ppo_error": str(e)[:80]}


# ============================================================
# 2.2 Portfolio 策略调仓信号
# ============================================================
def _portfolio_stock_codes(state):
    config = state.get("config") if isinstance(state, dict) else {}
    pool = config.get("stock_pool") if isinstance(config, dict) else []
    codes = []
    for item in pool or []:
        if isinstance(item, dict) and item.get("code"):
            codes.append(str(item["code"]))
        elif isinstance(item, (list, tuple)) and item:
            codes.append(str(item[0]))
    return codes


def find_matching_portfolio_session(target_codes, state_dir=PORTFOLIO_STATE_DIR):
    target_set = set(map(str, target_codes))
    candidates = []
    for path in Path(state_dir).glob("portfolio*.json"):
        if path.name.startswith("."):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            continue
        codes = _portfolio_stock_codes(state)
        if set(codes) != target_set:
            continue
        status = str(state.get("status", "")).lower()
        candidates.append({
            "path": str(path),
            "mtime": path.stat().st_mtime,
            "status": status,
            "session_id": state.get("session_id") or path.stem,
            "state": state,
        })
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item["status"] == "running", item["mtime"]), reverse=True)
    return candidates[0]


def _portfolio_checkpoint_for_session(session_id, state_dir=PORTFOLIO_STATE_DIR):
    state_dir_path = Path(state_dir)
    for suffix in ("_checkpoint.pth", "_best.pt"):
        candidate = state_dir_path / f"{session_id}{suffix}"
        if candidate.exists():
            return str(candidate)
    return None


def _normalize_portfolio_action(raw_weights, cash_buffer):
    weights = np.asarray(raw_weights, dtype=np.float64).reshape(-1)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.maximum(weights, 0.0)
    if float(weights.sum()) <= 0:
        weights = np.ones_like(weights) / len(weights)
    else:
        weights = weights / float(weights.sum())

    stock_weights = weights[:-1].copy()
    cash_weight = float(weights[-1])
    cash_buffer = min(max(float(cash_buffer or 0.0), 0.0), 1.0)
    if cash_weight < cash_buffer:
        stock_total = float(stock_weights.sum())
        if stock_total > 0:
            stock_weights = stock_weights / stock_total * (1.0 - cash_buffer)
        cash_weight = cash_buffer
    return stock_weights, cash_weight


def get_portfolio_policy_advice(stock_codes, config):
    match = find_matching_portfolio_session(stock_codes)
    if not match:
        return {"available": False, "error": "未找到与cron标的池完全一致的portfolio session"}

    session_id = match["session_id"]
    state = match["state"]
    checkpoint_path = _portfolio_checkpoint_for_session(session_id)
    if not checkpoint_path:
        return {"available": False, "session_id": session_id, "error": "未找到portfolio checkpoint"}

    try:
        import torch
        from portfolio.env_portfolio import PortfolioEnv
        from portfolio.networks import PortfolioActorCritic

        session_config = state.get("config") or {}
        config.portfolio.stock_pool = [(code, "raw") for code in stock_codes]
        config.portfolio.max_stocks = len(stock_codes)
        config.portfolio.max_stocks_upper_bound = len(stock_codes)
        config.portfolio.initial_cash = float(session_config.get("initial_cash", config.portfolio.initial_cash))
        config.portfolio.cash_buffer = float(session_config.get("cash_buffer", config.portfolio.cash_buffer))
        config.portfolio.base_seq_length = int(session_config.get("base_seq_length", config.portfolio.base_seq_length))
        config.model.hidden_dim = int(session_config.get("hidden_dim", config.model.hidden_dim))
        config.model.dropout = float(session_config.get("dropout", config.model.dropout))

        env = PortfolioEnv(config)
        env.active_stocks = list(stock_codes)
        env._action_dim = len(stock_codes) + 1
        env.current_seq_length = config.portfolio.base_seq_length
        env.current_date_idx = len(env.aligned_dates) - 1
        env.portfolio_state.reset(config.portfolio.initial_cash)
        observation = env._build_state()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy = PortfolioActorCritic(
            state_dim=env._get_num_features() + 2,
            max_stocks=len(stock_codes),
            hidden_dim=config.model.hidden_dim,
            dropout=config.model.dropout,
            seq_length=config.portfolio.base_seq_length,
        ).to(device)
        if not policy.load_checkpoint(checkpoint_path, strict=False):
            return {"available": False, "session_id": session_id, "checkpoint_path": checkpoint_path, "error": "checkpoint加载失败"}
        policy.eval()

        state_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            weights, _, _ = policy.act(state_tensor, deterministic=True)
        stock_weights, cash_weight = _normalize_portfolio_action(
            weights.detach().cpu().numpy()[0],
            config.portfolio.cash_buffer,
        )

        target_weights = {code: round(float(stock_weights[i]), 4) for i, code in enumerate(stock_codes)}
        cash_weight = round(float(cash_weight), 4)
        reference_stock_weight = round((1.0 - cash_weight) / max(len(stock_codes), 1), 4)
        reference_weights = {code: reference_stock_weight for code in stock_codes}

        return {
            "available": True,
            "session_id": session_id,
            "status": state.get("status"),
            "episode": state.get("episode"),
            "total_episodes": state.get("total_episodes"),
            "checkpoint_path": checkpoint_path,
            "decision_date": str(env.aligned_dates[-1]),
            "target_weights": target_weights,
            "cash_weight": cash_weight,
            "reference_weights": reference_weights,
        }
    except Exception as e:
        return {"available": False, "session_id": session_id, "checkpoint_path": checkpoint_path, "error": str(e)[:200]}


def apply_portfolio_policy_advice(all_data, portfolio_policy):
    if not portfolio_policy or not portfolio_policy.get("target_weights"):
        return
    targets = portfolio_policy.get("target_weights", {})
    refs = portfolio_policy.get("reference_weights", {})
    for row in all_data:
        code = row.get("code")
        target = float(targets.get(code, 0.0))
        ref = float(refs.get(code, 0.0))
        delta = target - ref
        if delta >= 0.03:
            signal = "加仓"
        elif delta <= -0.03:
            signal = "减仓"
        else:
            signal = "持有"
        row["portfolio_target_weight"] = round(target, 4)
        row["portfolio_reference_weight"] = round(ref, 4)
        row["portfolio_delta_vs_equal"] = round(delta, 4)
        row["portfolio_signal"] = signal

# ============================================================
# 3. LLM 交易信号
# ============================================================
def get_llm_signal(code, name, config):
    result = load_stock_data(code, "raw", config.paths.stock_data_path, None, True)
    df = result[0]
    dropped = result[1]
    raw_df = read_stock_csv(os.path.join(config.paths.stock_data_path, f"{code}.csv"))
    raw_df = raw_df.iloc[dropped:].reset_index(drop=True)
    
    profile_path = os.path.join("config/llm_profiles", f"{LLM_PROFILE}.json")
    with open(profile_path) as f:
        profile = json.load(f)
    
    llm_config = LLMConfig(
        api_base_url=profile["api_base_url"], api_key=profile["api_key"],
        model=profile["model"], temperature=profile["temperature"],
        include_history_days=profile.get("include_history_days", 30),
    )
    
    agent = LLMAgent(state_dim=len(df.columns), llm_config=llm_config)
    step = len(df) - 1
    state = df.iloc[step-10:step].values.flatten()
    close_p = float(raw_df.iloc[-1, 3])
    
    agent.set_env_context(
        stock_code=code, current_idx=step, market_data=df,
        info={"balance": 200000.0, "stock_owned": 0, "current_price": close_p},
        dates=raw_df.iloc[:, 0].tolist(),
    )
    
    action, dist = agent.select_action(state, deterministic=True, return_dist=True)
    reasoning = dist.get("reasoning", "")[:200] if dist else ""
    
    if action > 0.3: signal = "买入"
    elif action < -0.3: signal = "卖出"
    else: signal = "观望"
    
    return {"llm_signal": signal, "llm_action": round(float(action), 3), "llm_reason": reasoning}

# ============================================================
# 3.5 Rule-Based 策略信号
# ============================================================
def get_rule_signal(code, name):
    """通过策略回测API获取rule-based信号"""
    import requests
    
    # 预设参数映射
    PRESETS = {
        "601919": {
            "template_id": "pid_ma_control",
            "preset_id": "cosco_601919_robust",
            "params": {
                "anchor": 32,
                "kp": 1.0135330548737471,
                "ki": 8.403868673515673,
                "kd": 6.760201592785449,
                "buy": 0.6780222472290323,
                "sell": -0.6785960805900585,
                "stop_loss": 0.13057741858242686,
                "take_profit": 0.0,
                "trailing_stop": 0.09998573668142278,
                "min_hold": 20,
                "cooldown": 3,
            }
        },
        "513130": {
            "template_id": "pid_ma_control",
            "preset_id": "hstech_513130_adaptive",
            "params": {
                "anchor": 30,
                "kp": 7.874476203072833,
                "ki": 0.040291246699029115,
                "kd": 7.434151644745587,
                "buy": 0.357798257249023,
                "sell": -0.2101909936860565,
                "stop_loss": 0.16,
                "take_profit": 0.35,
                "trailing_stop": 0.0,
                "min_hold": 15,
                "cooldown": 3,
            }
        },
        "518880": {
            "template_id": "pid_ma_control",
            "preset_id": "gold_518880_defensive_trend",
            "params": {
                "anchor": 60,
                "kp": 3.0,
                "ki": 1.0,
                "kd": 4.0,
                "buy": 0.18,
                "sell": -0.18,
                "stop_loss": 0.08,
                "take_profit": 0.25,
                "trailing_stop": 0.06,
                "min_hold": 10,
                "cooldown": 5,
                "risk_ma": 120,
                "risk_buffer": -0.005,
                "risk_exit_buffer": 0.002,
                "risk_slope_window": 20,
                "risk_slope_min": -0.001,
                "risk_drawdown_window": 80,
                "risk_drawdown_limit": 0.10,
                "risk_cooldown": 20,
                "aux_entry": 2,
                "pullback_ma": 60,
                "pullback_lookback": 30,
                "pullback_min_depth": 0.025,
                "pullback_max_depth": 0.09,
                "rebound_window": 3,
                "rebound_min": 0.004,
                "pullback_ma_buffer": 0.004,
                "aux_control_min": -0.05,
            }
        },
    }
    
    if code not in PRESETS:
        return {"rule_signal": "—", "rule_return": "—"}
    
    preset = PRESETS[code]
    try:
        r = requests.post(f"{BACKEND_URL}/api/rule-backtest/run", json={
            "stock_code": code,
            "start_date": (pd.Timestamp.now() - pd.Timedelta(days=90)).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
            "dataset": "raw",
            "initial_balance": 100000.0,
            "strategy": {
                "source_type": "template",
                "template_id": preset["template_id"],
                "params": preset["params"],
            },
        }, timeout=60)
        d = r.json()
        
        # 获取最新信号（signals列表最后一个）
        signals = d.get("signals", [])
        last_signal = signals[-1] if signals else {}
        signal_str = last_signal.get("signal", "HOLD")
        
        # 获取回测指标
        metrics = d.get("metrics", {})
        rule_return = metrics.get("total_return", 0)
        
        # 获取最近一笔交易
        trades = d.get("trades", [])
        last_trade = trades[-1] if trades else {}
        
        return {
            "rule_signal": signal_str,
            "rule_return": round(rule_return, 2),
            "rule_preset": preset["preset_id"],
            "rule_last_action": signal_str,
            "rule_trades": len(trades),
        }
    except Exception as e:
        return {"rule_error": str(e)[:80]}

# ============================================================
# 4. LLM 综合投资建议
# ============================================================
def _format_portfolio_policy_summary(portfolio_policy):
    if not portfolio_policy or not portfolio_policy.get("available"):
        error = (portfolio_policy or {}).get("error", "未匹配")
        return f"Portfolio组合模型：不可用（{error}）"

    target_parts = [
        f"{code}={weight * 100:.1f}%"
        for code, weight in portfolio_policy.get("target_weights", {}).items()
    ]
    target_parts.append(f"现金={portfolio_policy.get('cash_weight', 0.0) * 100:.1f}%")
    return (
        f"Portfolio组合模型：session={portfolio_policy.get('session_id')}, "
        f"episode={portfolio_policy.get('episode')}/{portfolio_policy.get('total_episodes')}, "
        f"decision_date={portfolio_policy.get('decision_date')}, "
        f"目标权重: {', '.join(target_parts)}"
    )


def get_comprehensive_advice(all_data, portfolio_policy=None):
    import httpx
    
    stock_summary = "\n".join([
        f"- {d['code']} {d['name']}: 价{d['close']:.2f}, 5日{d['chg_5d']:+.1f}%, 20日{d['chg_20d']:+.1f}%, "
        f"趋势{d['trend']}, MACD={d['macd']}, RSI={d['rsi']}({d['rsi_state']}), "
        f"PPO超额={d.get('ppo_excess','N/A')}%, RL方向={format_ppo_direction(d)}, "
        f"LLM={d.get('llm_signal','N/A')}({d.get('llm_action','')}), "
        f"Rule策略={d.get('rule_signal','N/A')}(近90天收益={d.get('rule_return','N/A')}%)"
        for d in all_data
    ])
    portfolio_summary = _format_portfolio_policy_summary(portfolio_policy)
    
    r = httpx.post("http://gpu-new.myslab.site:8000/v1/chat/completions",
        json={
            "model": "Qwen3-Coder-Next",
            "messages": [
                {"role": "system", "content": "你是资深A股投资顾问。用简洁中文回复，给出明确的操作建议。"},
                {"role": "user", "content": f"""基于以下技术面+单股RL+LLM信号，以及Portfolio组合模型权重，给出明日(下一交易日)操作建议：

{stock_summary}

{portfolio_summary}

请输出：
1. 每只标的的明确操作建议(买入/加仓/持有/减仓/卖出/观望)
2. 如果有10万资金，优先参考Portfolio组合模型给出目标仓位和调仓/换股建议
3. 需关注的风险点(2-3条)

保持简洁，每只标的一行，总计不超过300字。"""}
            ],
            "temperature": 0.3, "max_tokens": 800,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        headers={"Authorization": "Bearer Token-123!!"},
        timeout=120,
    )
    return r.json()["choices"][0]["message"]["content"]

# ============================================================
# 5. 推送飞书
# ============================================================
def _clean_feishu_text(text):
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", str(text))
    return text.replace("### ", "").replace("## ", "").replace("# ", "")


def _post_text_line(text):
    return [{"tag": "text", "text": _clean_feishu_text(text)}]


def build_feishu_post_content(all_data, advice, timestamp_text=None, portfolio_policy=None):
    timestamp_text = timestamp_text or datetime.now().strftime("%Y-%m-%d %H:%M")
    content = [
        _post_text_line("信号汇总"),
    ]

    for d in all_data:
        ppo_str = f"{d.get('ppo_excess','—')}%" if 'ppo_excess' in d else "—"
        ppo_direction = format_ppo_direction(d)
        rule_ret = f"{d.get('rule_return','—')}%" if 'rule_return' in d else "—"
        content.extend([
            _post_text_line(f"{d['code']} {d['name']}"),
            _post_text_line(
                f"价格 {d.get('close',0):.2f} | 5日 {d.get('chg_5d',0):+.1f}% | "
                f"趋势 {d.get('trend','—')} | MACD状态 {d.get('macd','—')} | RSI {d.get('rsi','—')}"
            ),
            _post_text_line(
                f"PPO超额 {ppo_str} | RL方向 {ppo_direction} | LLM {d.get('llm_signal', '—')} | "
                f"Rule {d.get('rule_signal', '—')} | 回测收益 {rule_ret}"
            ),
            _post_text_line(
                f"Portfolio {d.get('portfolio_signal', '—')} | "
                f"目标 {float(d.get('portfolio_target_weight', 0.0)) * 100:.1f}% | "
                f"相对等权 {float(d.get('portfolio_delta_vs_equal', 0.0)) * 100:+.1f}%"
            ) if "portfolio_target_weight" in d else _post_text_line("Portfolio —"),
            _post_text_line(""),
        ])

    if portfolio_policy:
        content.append(_post_text_line("Portfolio组合模型"))
        content.append(_post_text_line(_format_portfolio_policy_summary(portfolio_policy)))
        content.append(_post_text_line(""))

    content.append(_post_text_line("综合建议"))
    for line in _clean_feishu_text(advice).splitlines():
        if line.strip():
            content.append(_post_text_line(line.strip()))

    return {
        "zh_cn": {
            "title": f"每日投资建议 | {timestamp_text}",
            "content": content,
        }
    }


def push_to_feishu(report_text, post_content=None):
    # 保存最新报告到文件
    report_file = os.path.join(RESULTS_DIR, "latest_report.md")
    with open(report_file, "w") as f:
        f.write(report_text)
    log(f"报告已保存: {report_file}")
    
    # 通过飞书 API 直接发送消息
    try:
        import requests as http_requests
        
        # 飞书 App 凭证 (coding account) — 从环境变量或项目根 .env 读取
        _env_path = Path(__file__).resolve().parent / ".env"
        if _env_path.exists():
            for _line in _env_path.read_text().splitlines():
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _, _v = _line.partition("=")
                    os.environ.setdefault(_k.strip(), _v.strip())
        FEISHU_APP_ID = os.environ.get("FEISHU_APP_ID", "")
        FEISHU_APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "")
        FEISHU_USER_OPEN_ID = os.environ.get("FEISHU_USER_OPEN_ID", "")
        if not (FEISHU_APP_ID and FEISHU_APP_SECRET and FEISHU_USER_OPEN_ID):
            raise RuntimeError("缺少飞书凭证: 请在项目根 .env 设置 FEISHU_APP_ID/FEISHU_APP_SECRET/FEISHU_USER_OPEN_ID")
        
        # 1. 获取 tenant_access_token
        token_resp = http_requests.post(
            "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
            json={
                "app_id": FEISHU_APP_ID,
                "app_secret": FEISHU_APP_SECRET
            },
            timeout=10
        )
        token_data = token_resp.json()
        if token_data.get("code") != 0:
            log(f"飞书获取token失败: {token_data}")
            return
        token = token_data["tenant_access_token"]
        
        # 2. 发送消息
        if post_content:
            msg_type = "post"
            content = post_content
        else:
            msg_type = "text"
            content = {"text": report_text[:4000]}
        send_resp = http_requests.post(
            "https://open.feishu.cn/open-apis/im/v1/messages",
            params={"receive_id_type": "open_id"},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            },
            json={
                "receive_id": FEISHU_USER_OPEN_ID,
                "msg_type": msg_type,
                "content": json.dumps(content, ensure_ascii=False)
            },
            timeout=30
        )
        send_data = send_resp.json()
        if send_data.get("code") == 0:
            log("飞书推送成功")
        else:
            log(f"飞书推送失败: {send_data.get('msg', send_resp.text[:200])}")
    except Exception as e:
        log(f"飞书推送异常: {e}")

# ============================================================
# Main
# ============================================================
def main():
    log("=" * 50)
    log("开始执行每日投资建议任务")
    
    config = SystemConfig()
    all_data = []
    target_codes = [code for code, _ in STOCKS]

    log("检查并更新目标股票数据到 T-1...")
    try:
        freshness_reports = ensure_daily_advice_data_fresh(
            target_codes,
            config.paths.stock_data_path,
            logger=log,
        )
        for report in freshness_reports:
            log(
                f"  {report['code']}: 数据状态={report['status']} "
                f"latest={report['latest_after']} target={report['target_date']}"
            )
    except DataFreshnessError as e:
        log(f"数据未达到 T-1，停止生成投资建议: {e}")
        raise
    
    # 1. 技术面
    log("分析技术面...")
    tech_data = {}
    for code, name in STOCKS:
        try:
            tech = analyze_technicals(code, name, config)
            tech_data[code] = tech
            log(f"  {code} {name}: {tech['close']:.2f} {tech['trend']} MACD={tech['macd']} RSI={tech['rsi']}")
        except Exception as e:
            log(f"  {code} {name}: 技术分析失败 {e}")
            tech_data[code] = {"code": code, "name": name, "close": 0, "error": str(e)}
    
    # 2. PPO 信号
    log("获取 PPO 信号...")
    for code, name in STOCKS:
        try:
            ppo = get_ppo_signal(code)
            tech_data[code].update(ppo)
            log(f"  {code}: PPO超额={ppo.get('ppo_excess','ERR')}%")
        except Exception as e:
            log(f"  {code}: PPO失败 {e}")
    
    # 2.5 Rule-based 信号
    log("获取 Rule-based 策略信号...")
    for code, name in STOCKS:
        try:
            rule = get_rule_signal(code, name)
            tech_data[code].update(rule)
            log(f"  {code} {name}: Rule={rule.get('rule_signal','ERR')} 回测收益={rule.get('rule_return','ERR')}%")
        except Exception as e:
            log(f"  {code} {name}: Rule策略失败 {e}")
    
    # 3. LLM 信号 (只对重点标的)
    log("获取 LLM 信号...")
    key_stocks = ["601919", "513130", "518880"]
    for code, name in STOCKS:
        if code not in key_stocks:
            continue
        try:
            llm = get_llm_signal(code, name, config)
            tech_data[code].update(llm)
            log(f"  {code} {name}: LLM={llm['llm_signal']} ({llm['llm_action']})")
        except Exception as e:
            log(f"  {code} {name}: LLM失败 {e}")
            tech_data[code].update({"llm_error": str(e)[:80]})
    
    all_data = [tech_data[code] for code, _ in STOCKS if code in tech_data]

    # 3.8 Portfolio 组合模型调仓信号
    log("获取 Portfolio 组合模型调仓信号...")
    portfolio_policy = get_portfolio_policy_advice(target_codes, config)
    if portfolio_policy.get("available"):
        apply_portfolio_policy_advice(all_data, portfolio_policy)
        log(
            f"  Portfolio={portfolio_policy.get('session_id')} "
            f"episode={portfolio_policy.get('episode')}/{portfolio_policy.get('total_episodes')} "
            f"date={portfolio_policy.get('decision_date')} "
            f"target={portfolio_policy.get('target_weights')} cash={portfolio_policy.get('cash_weight')}"
        )
    else:
        log(f"  Portfolio不可用: {portfolio_policy.get('error')}")
    
    # 4. 综合建议
    log("生成综合投资建议...")
    try:
        advice = get_comprehensive_advice(all_data, portfolio_policy)
        log(f"综合建议:\n{advice}")
    except Exception as e:
        log(f"综合建议失败: {e}")
        advice = "综合建议生成失败"
    
    # 5. 保存结果
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(RESULTS_DIR, f"advice_{timestamp}.json")
    result = {"timestamp": timestamp, "data": all_data, "portfolio_policy": portfolio_policy, "advice": advice}
    with open(result_file, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"结果已保存: {result_file}")
    
    # 6. 构建报告
    report_lines = [
        f"**📊 每日投资建议 | {now.strftime('%Y-%m-%d %H:%M')}**\n",
        "### 信号汇总\n",
        "| 标的 | 价格 | 5日 | 趋势 | MACD状态 | RSI | PPO超额 | RL方向 | LLM信号 | Rule信号 | 回测收益 | Portfolio | 目标仓位 |",
        "|------|------|-----|------|------|-----|---------|--------|---------|---------|----------|-----------|----------|",
    ]
    for d in all_data:
        ppo_str = f"{d.get('ppo_excess','—')}%" if 'ppo_excess' in d else "—"
        ppo_direction = format_ppo_direction(d)
        llm_str = d.get('llm_signal', '—')
        rule_str = d.get('rule_signal', '—')
        rule_ret = f"{d.get('rule_return','—')}%" if 'rule_return' in d else "—"
        pf_signal = d.get('portfolio_signal', '—')
        pf_weight = f"{float(d.get('portfolio_target_weight', 0.0)) * 100:.1f}%" if 'portfolio_target_weight' in d else "—"
        report_lines.append(
            f"| {d['code']} {d['name']} | {d.get('close',0):.2f} | {d.get('chg_5d',0):+.1f}% "
            f"| {d.get('trend','—')} | {d.get('macd','—')} | {d.get('rsi','—')} "
            f"| {ppo_str} | {ppo_direction} | {llm_str} | {rule_str} | {rule_ret} | {pf_signal} | {pf_weight} |"
        )
    
    report_lines.append(f"\n### Portfolio组合模型\n\n{_format_portfolio_policy_summary(portfolio_policy)}")
    report_lines.append(f"\n### 综合建议\n\n{advice}")
    report_text = "\n".join(report_lines)
    feishu_post_content = build_feishu_post_content(all_data, advice, now.strftime('%Y-%m-%d %H:%M'), portfolio_policy)
    
    # 7. 推送飞书
    push_to_feishu(report_text, feishu_post_content)
    
    log("任务完成")

if __name__ == "__main__":
    main()
