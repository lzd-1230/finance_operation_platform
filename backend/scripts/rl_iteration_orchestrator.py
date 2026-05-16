#!/usr/bin/env python3
"""
RL 训练迭代编排器。

五阶段流程:
  1. COLLECT  读取本地 state，必要时快速回测
  2. DIAGNOSE 诊断训练健康状态
  3. DECIDE   决策继续、告警或停止重启
  4. ACT      通过 API 停止旧 session 并按规则重启
  5. REPORT   输出中文报告并原子更新历史
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "scripts"))
os.chdir(str(BACKEND_DIR))

SINGLE_STATE_DIR = BACKEND_DIR / "training_state"
PORTFOLIO_STATE_DIR = BACKEND_DIR / "portfolio_state"
PORTFOLIO_MODEL_DIR = BACKEND_DIR / "model" / "portfolio"
DATA_DIR = BACKEND_DIR / "database" / "stockData"
HISTORY_FILE = BACKEND_DIR / "scripts" / "iteration_history.json"
LOCK_FILE = BACKEND_DIR / "scripts" / ".orchestrator.lock"
API_BASE = "http://localhost:8000"

LOCK_MAX_AGE_SECONDS = 30 * 60
REQUEST_TIMEOUT = 10
MIN_DIAGNOSIS_EPISODE = 50
HISTORY_VERSION = 1
REPLACED_SESSION_CLEANUP_WAIT_SECONDS = 30


def log(message: str) -> None:
    print(message, file=sys.stderr)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def acquire_lock() -> bool:
    """Create lock file unless a fresh lock already exists."""
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        age = time.time() - LOCK_FILE.stat().st_mtime
        if age < LOCK_MAX_AGE_SECONDS:
            print("⏳ 上次编排仍在运行，当前任务退出")
            return False
        log(f"⚠️ 发现 stale lock，已超过 {LOCK_MAX_AGE_SECONDS // 60} 分钟，删除后继续")
        try:
            LOCK_FILE.unlink()
        except FileNotFoundError:
            pass

    try:
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("⏳ 上次编排仍在运行，当前任务退出")
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "created_at": now_iso()}, ensure_ascii=False))
    return True


def release_lock() -> None:
    try:
        LOCK_FILE.unlink()
    except FileNotFoundError:
        pass


def load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception as exc:
        log(f"⚠️ 读取 JSON 失败 {path}: {exc}")
        return None


def load_history() -> Dict[str, Any]:
    default = {
        "version": HISTORY_VERSION,
        "single_rl": {"iterations": []},
        "portfolio": {"iterations": []},
    }
    if not HISTORY_FILE.exists():
        return default
    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default
        data.setdefault("version", HISTORY_VERSION)
        data.setdefault("single_rl", {}).setdefault("iterations", [])
        data.setdefault("portfolio", {}).setdefault("iterations", [])
        return data
    except Exception as exc:
        log(f"⚠️ 历史文件读取失败，将创建新历史: {exc}")
        return default


def atomic_write_history(history: Dict[str, Any]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(HISTORY_FILE.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    tmp.replace(HISTORY_FILE)


try:
    import single_rl_monitor as single_monitor  # type: ignore
except Exception as exc:  # pragma: no cover - fallback for broken optional deps
    single_monitor = None
    log(f"⚠️ single_rl_monitor 导入失败，单股回测降级跳过: {exc}")

try:
    import portfolio_monitor as portfolio_monitor  # type: ignore
except Exception as exc:  # pragma: no cover - fallback for broken optional deps
    portfolio_monitor = None
    log(f"⚠️ portfolio_monitor 导入失败，组合回测降级跳过: {exc}")


def normalize_stock_configs(value: Any) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    if not isinstance(value, list):
        return normalized
    for item in value:
        code = ""
        dataset = "raw"
        if isinstance(item, dict):
            code = str(item.get("code", "")).strip()
            dataset = str(item.get("dataset", "raw") or "raw")
        elif isinstance(item, (list, tuple)) and item:
            code = str(item[0]).strip()
            if len(item) > 1:
                dataset = str(item[1] or "raw")
        elif isinstance(item, str):
            code = item.strip()
        if code:
            normalized.append({"code": code, "dataset": dataset})
    return normalized


def normalize_stock_pool(value: Any) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    if not isinstance(value, list):
        return normalized
    for item in value:
        code = ""
        dataset = "train"
        if isinstance(item, dict):
            code = str(item.get("code", "")).strip()
            dataset = str(item.get("dataset", "train") or "train")
        elif isinstance(item, (list, tuple)) and item:
            code = str(item[0]).strip()
            if len(item) > 1:
                dataset = str(item[1] or "train")
        elif isinstance(item, str):
            code = item.strip()
        if code:
            normalized.append({"code": code, "dataset": dataset})
    return normalized


def latest_existing(paths: Iterable[Path]) -> Optional[Path]:
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def get_single_checkpoint(session_id: str) -> Optional[Path]:
    if single_monitor is not None:
        try:
            path = single_monitor.get_latest_checkpoint(session_id)
            if path:
                return Path(path)
        except Exception as exc:
            log(f"⚠️ 单股 checkpoint 查找失败，使用 fallback: {exc}")
    return latest_existing(
        [
            SINGLE_STATE_DIR / f"{session_id}_checkpoint.pth",
            SINGLE_STATE_DIR / f"{session_id}_stage1_checkpoint.pth",
        ]
    )


def get_portfolio_checkpoint(session_id: str) -> Optional[Path]:
    return latest_existing(
        [
            PORTFOLIO_STATE_DIR / f"{session_id}_best.pt",
            PORTFOLIO_STATE_DIR / f"{session_id}_checkpoint.pth",
            PORTFOLIO_MODEL_DIR / f"{session_id}_best.pt",
            PORTFOLIO_MODEL_DIR / f"{session_id}_checkpoint.pth",
        ]
    )


def iter_state_files(state_dir: Path) -> Iterable[Path]:
    if not state_dir.exists():
        return []
    return sorted(state_dir.glob("*.json"))


def read_episode_best_reward(session_id: str, window: Optional[int] = None) -> Optional[float]:
    """从 episode_history.jsonl 读取最佳 reward。

    Args:
        session_id: 训练 session ID
        window: 只看最近 N 条记录。None 表示全历史。

    Returns:
        best (max) total_reward，文件不存在或空返回 None
    """
    jsonl_path = SINGLE_STATE_DIR / f"{session_id}_episode_history.jsonl"
    if not jsonl_path.exists():
        log(f"⚠️ episode_history 不存在: {jsonl_path}")
        return None

    rewards = []
    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ep = json.loads(line)
                    tr = ep.get("total_reward")
                    if tr is not None:
                        rewards.append(float(tr))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
    except Exception as exc:
        log(f"⚠️ 读取 episode_history 失败: {exc}")
        return None

    if not rewards:
        return None

    if window is not None and window > 0:
        rewards = rewards[-window:]

    return max(rewards)


def read_jsonl_tail(path: Path, limit: int = 50) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
    except Exception as exc:
        log(f"⚠️ 读取 JSONL 失败 {path}: {exc}")
    return records


def avg_numeric(records: List[Dict[str, Any]], key: str) -> Optional[float]:
    values: List[float] = []
    for item in records:
        try:
            value = item.get(key)
            if value is not None:
                values.append(float(value))
        except (TypeError, ValueError):
            continue
    return statistics.mean(values) if values else None


def summarize_single_behavior(session_id: str, window: int = 50) -> Dict[str, Any]:
    episodes = read_jsonl_tail(SINGLE_STATE_DIR / f"{session_id}_episode_history.jsonl", window)
    metrics = read_jsonl_tail(SINGLE_STATE_DIR / f"{session_id}_metrics_history.jsonl", window)

    action_counts = {"hold": 0.0, "buy": 0.0, "sell": 0.0}
    reward_breakdown: Dict[str, float] = {}
    for ep in episodes:
        dist = ep.get("action_distribution")
        if isinstance(dist, dict):
            for key in action_counts:
                try:
                    action_counts[key] += float(dist.get(key, 0) or 0)
                except (TypeError, ValueError):
                    pass
        breakdown = ep.get("reward_breakdown")
        if isinstance(breakdown, dict):
            for key, value in breakdown.items():
                try:
                    reward_breakdown[key] = reward_breakdown.get(key, 0.0) + float(value)
                except (TypeError, ValueError):
                    continue

    total_actions = sum(action_counts.values())
    action_ratios = {
        key: (value / total_actions if total_actions > 0 else 0.0)
        for key, value in action_counts.items()
    }
    abs_breakdown = {key: abs(value) for key, value in reward_breakdown.items()}
    abs_total = sum(abs_breakdown.values())
    dominant_component = None
    dominant_share = 0.0
    if abs_breakdown and abs_total > 0:
        dominant_component = max(abs_breakdown, key=abs_breakdown.get)
        dominant_share = abs_breakdown[dominant_component] / abs_total

    latest_metric = metrics[-1] if metrics else {}
    return {
        "window": window,
        "episode_count": len(episodes),
        "action_counts": action_counts,
        "action_ratios": action_ratios,
        "trade_frequency_avg": avg_numeric(episodes, "trade_frequency"),
        "action_trade_ratio_avg": avg_numeric(episodes, "action_trade_ratio"),
        "reward_breakdown_sum": reward_breakdown,
        "dominant_reward_component": dominant_component,
        "dominant_reward_share": dominant_share,
        "metrics_avg": {
            "total_loss": avg_numeric(metrics, "total_loss"),
            "value_loss": avg_numeric(metrics, "value_loss"),
            "approx_kl": avg_numeric(metrics, "approx_kl"),
            "clip_fraction": avg_numeric(metrics, "clip_fraction"),
            "explained_variance": avg_numeric(metrics, "explained_variance"),
        },
        "latest_metrics": {
            key: latest_metric.get(key)
            for key in (
                "total_loss",
                "value_loss",
                "policy_loss",
                "approx_kl",
                "clip_fraction",
                "explained_variance",
            )
            if key in latest_metric
        },
    }


def summarize_portfolio_behavior(session_id: str, window: int = 50) -> Dict[str, Any]:
    episodes = read_jsonl_tail(PORTFOLIO_STATE_DIR / f"{session_id}_episode_history.jsonl", window)
    metrics = read_jsonl_tail(PORTFOLIO_STATE_DIR / f"{session_id}_metrics_history.jsonl", window)
    latest_metric = metrics[-1] if metrics else {}
    return {
        "window": window,
        "episode_count": len(episodes),
        "cash_ratio_avg": avg_numeric(episodes, "cash_ratio"),
        "cash_ratio_max": max(
            [float(ep["cash_ratio"]) for ep in episodes if isinstance(ep.get("cash_ratio"), (int, float))],
            default=None,
        ),
        "trade_frequency_avg": avg_numeric(episodes, "trade_frequency"),
        "portfolio_value_avg": avg_numeric(episodes, "portfolio_value"),
        "max_drawdown_avg": avg_numeric(episodes, "max_drawdown"),
        "metrics_avg": {
            "total_loss": avg_numeric(metrics, "total_loss"),
            "value_loss": avg_numeric(metrics, "value_loss"),
            "approx_kl": avg_numeric(metrics, "approx_kl"),
            "clip_fraction": avg_numeric(metrics, "clip_fraction"),
            "explained_variance": avg_numeric(metrics, "explained_variance"),
        },
        "latest_metrics": {
            key: latest_metric.get(key)
            for key in (
                "total_loss",
                "value_loss",
                "policy_loss",
                "approx_kl",
                "clip_fraction",
                "explained_variance",
            )
            if key in latest_metric
        },
    }


def root_cause_adjustment_plan(
    session_info: Dict[str, Any],
    stop_conditions: List[str],
    anomalies: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    anomaly_types = {str(item.get("type") or "") for item in anomalies}
    confirmed_single_collapse = bool(
        mode == "single"
        and (
            anomaly_types & {"only_sell", "only_buy", "static_output", "always_hold"}
            or "reward_instability" in stop_conditions
        )
    )
    confirmed_portfolio_collapse = bool(
        mode == "portfolio"
        and (
            anomaly_types & {"concentration_collapse", "static_policy"}
            or "concentration_collapse" in stop_conditions
        )
    )

    if not confirmed_single_collapse and not confirmed_portfolio_collapse:
        return {
            "confirmed_policy_collapse": False,
            "root_causes": [],
            "evidence": [],
            "optimization_plan": [],
            "config_adjustments": {},
        }

    evidence: List[str] = []
    root_causes: List[str] = []
    plan: List[str] = []
    adjustments: Dict[str, Any] = {}

    if mode == "single":
        behavior = summarize_single_behavior(str(session_info.get("session_id")), window=50)
        ratios = behavior.get("action_ratios", {})
        metrics = behavior.get("metrics_avg", {})
        reward_breakdown = behavior.get("reward_breakdown_sum", {})
        buy_ratio = float(ratios.get("buy", 0.0) or 0.0)
        sell_ratio = float(ratios.get("sell", 0.0) or 0.0)
        hold_ratio = float(ratios.get("hold", 0.0) or 0.0)
        trade_frequency = safe_float(behavior.get("trade_frequency_avg")) or 0.0
        invalid_share = 0.0
        abs_breakdown_total = sum(abs(float(v)) for v in reward_breakdown.values()) if reward_breakdown else 0.0
        if abs_breakdown_total > 0:
            invalid_share = abs(float(reward_breakdown.get("invalid_penalty", 0.0))) / abs_breakdown_total

        evidence.append(
            f"recent_action_ratio hold={hold_ratio:.1%}, buy={buy_ratio:.1%}, sell={sell_ratio:.1%}, trade_frequency={trade_frequency:.2f}%"
        )
        if reward_breakdown:
            evidence.append(f"recent_reward_breakdown={json.dumps(reward_breakdown, ensure_ascii=False)}")
        if metrics:
            evidence.append(f"recent_metrics={json.dumps(metrics, ensure_ascii=False)}")

        lr_actor = float(config.get("lr_actor", 0.0001))
        lr_critic = float(config.get("lr_critic", 0.003))
        k_epochs = int(config.get("K_epochs", 12))
        entropy_coef = float(config.get("entropy_coef", 0.005))
        entropy_coef_end = float(config.get("entropy_coef_end", 0.01))
        alpha_exposure = float(config.get("default_alpha_benchmark_exposure", 0.5))
        drawdown_weight = float(config.get("default_drawdown_weight", 0.4))
        invalid_penalty = float(config.get("default_invalid_action_penalty", 0.0005))
        invalid_scale = float(config.get("default_invalid_action_scale", 0.0045))
        invalid_cap = float(config.get("default_invalid_action_cap", 0.005))

        # Do not resume from a collapsed checkpoint: keep data/architecture, reset weights.
        adjustments["resume_from"] = None
        adjustments["use_mhv"] = False
        plan.append("从当前数据和架构重新初始化权重，不继承已坍塌 checkpoint")

        if "only_sell" in anomaly_types or (sell_ratio > 0.90 and buy_ratio < 0.05):
            root_causes.append("empty_sell_noop_shortcut")
            plan.append("空仓重复 SELL 说明模型在利用低回撤/低交易成本捷径，增强 alpha 缺席成本并保留很小的无效动作惩罚")
            adjustments["default_alpha_benchmark_exposure"] = min(max(alpha_exposure, 0.35), 0.60)
            adjustments["default_drawdown_weight"] = max(min(drawdown_weight * 0.85, 0.50), 0.25)
            if invalid_share > 0.25:
                root_causes.append("invalid_penalty_dominates_objective")
                plan.append("invalid_penalty 占比过高，降低辅助惩罚，避免偏离收益/alpha 主目标")
                adjustments["default_invalid_action_penalty"] = max(invalid_penalty * 0.5, 0.0001)
                adjustments["default_invalid_action_scale"] = max(invalid_scale * 0.5, 0.0015)
                adjustments["default_invalid_action_cap"] = max(invalid_cap * 0.5, 0.0015)
            else:
                adjustments["default_invalid_action_penalty"] = min(max(invalid_penalty, 0.0005), 0.001)
                adjustments["default_invalid_action_scale"] = min(max(invalid_scale, 0.0045), 0.008)
                adjustments["default_invalid_action_cap"] = min(max(invalid_cap, 0.005), 0.008)

        if "only_buy" in anomaly_types or (buy_ratio > 0.90 and sell_ratio < 0.05):
            root_causes.append("full_position_buy_hold_shortcut")
            plan.append("满仓重复 BUY/买后不动说明风险约束弱或无效 BUY 成本太低，轻微加强回撤项和无效动作辅助惩罚")
            adjustments["default_drawdown_weight"] = min(max(drawdown_weight * 1.15, 0.45), 0.65)
            adjustments["default_invalid_action_penalty"] = min(max(invalid_penalty, 0.0005), 0.001)
            adjustments["default_invalid_action_scale"] = min(max(invalid_scale, 0.0045), 0.008)
            adjustments["default_invalid_action_cap"] = min(max(invalid_cap, 0.005), 0.008)

        if "static_output" in anomaly_types or "always_hold" in anomaly_types or hold_ratio > 0.95:
            root_causes.append("policy_entropy_collapse")
            plan.append("输出接近静态动作，提高早期 entropy 并重启探索")
            adjustments["entropy_coef"] = min(max(entropy_coef * 1.5, 0.01), 0.03)
            adjustments["entropy_coef_end"] = min(max(entropy_coef_end, 0.01), 0.02)

        approx_kl = safe_float(metrics.get("approx_kl"))
        clip_fraction = safe_float(metrics.get("clip_fraction"))
        explained_variance = safe_float(metrics.get("explained_variance"))
        value_loss = safe_float(metrics.get("value_loss"))
        if (approx_kl is not None and approx_kl > 0.05) or (clip_fraction is not None and clip_fraction > 0.35):
            root_causes.append("ppo_update_too_aggressive")
            plan.append("KL/clip_fraction 偏高，降低 actor 更新幅度和 K_epochs")
            adjustments["lr_actor"] = max(lr_actor * 0.7, 1e-5)
            adjustments["K_epochs"] = max(6, min(k_epochs, 8))
        if explained_variance is not None and abs(explained_variance) < 0.01 and value_loss is not None and value_loss > 100:
            root_causes.append("critic_target_not_explained")
            plan.append("explained_variance 长期接近 0 且 value_loss 高，提高 critic 学习率上限内的拟合能力")
            adjustments["lr_critic"] = min(max(lr_critic * 1.5, 0.0015), 0.006)

        if not root_causes:
            root_causes.append("confirmed_policy_collapse_unspecified")
            plan.append("已确认策略坍塌但模式不明确，重置权重并提高探索，后续按新日志继续定位")
            adjustments["entropy_coef"] = min(max(entropy_coef * 1.5, 0.01), 0.03)

        return {
            "confirmed_policy_collapse": True,
            "root_causes": sorted(set(root_causes)),
            "evidence": evidence,
            "optimization_plan": plan,
            "config_adjustments": adjustments,
        }

    behavior = summarize_portfolio_behavior(str(session_info.get("session_id")), window=50)
    evidence.append(f"portfolio_recent_behavior={json.dumps(behavior, ensure_ascii=False)}")
    weight_uncertainty = float(config.get("weight_uncertainty", 0.1))
    weight_concentration = float(config.get("weight_concentration", 3.0))
    if "concentration_collapse" in anomaly_types or "concentration_collapse" in stop_conditions:
        root_causes.append("portfolio_concentration_shortcut")
        plan.append("组合集中到少数资产，增加探索并加强集中度惩罚，而不是只重启")
        adjustments["weight_uncertainty"] = min(max(weight_uncertainty * 1.5, 0.15), 0.5)
        adjustments["weight_concentration"] = min(max(weight_concentration * 1.2, 3.5), 6.0)
        adjustments["pretrained_model_path"] = None
    else:
        root_causes.append("portfolio_static_policy")
        plan.append("组合输出接近静态，重置权重并提高探索噪声")
        adjustments["weight_uncertainty"] = min(max(weight_uncertainty * 1.5, 0.15), 0.5)
        adjustments["pretrained_model_path"] = None

    return {
        "confirmed_policy_collapse": True,
        "root_causes": sorted(set(root_causes)),
        "evidence": evidence,
        "optimization_plan": plan,
        "config_adjustments": adjustments,
    }


def collect_single_rl(session_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []
    for path in iter_state_files(SINGLE_STATE_DIR):
        state = load_json_file(path)
        if not state or state.get("status") != "running":
            continue
        sid = str(state.get("session_id") or path.stem)
        if session_filter and sid != session_filter:
            continue

        config = state.get("config") if isinstance(state.get("config"), dict) else {}
        episode = int(state.get("current_episode") or 0)
        total = int(config.get("total_episodes") or state.get("total_episodes") or 0)
        stock_code = str(config.get("stock_code") or state.get("stock_code") or "")
        stock_configs = normalize_stock_configs(config.get("stock_configs", []))
        checkpoint = get_single_checkpoint(sid)

        info: Dict[str, Any] = {
            "mode": "single",
            "session_id": sid,
            "status": state.get("status"),
            "episode": episode,
            "total_episodes": total,
            "best_reward": state.get("best_reward"),
            "pid": state.get("pid"),
            "config": config,
            "stock_code": stock_code,
            "stock_configs": stock_configs,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "backtest": None,
            "backtest_error": None,
        }

        # 从 episode_history 回填 best_reward
        if info.get("best_reward") is None:
            info["best_reward"] = read_episode_best_reward(sid)

        # 诊断用：最近 30 条 episode 的 reward 统计
        _recent_rewards = []
        jsonl_path = SINGLE_STATE_DIR / f"{sid}_episode_history.jsonl"
        if jsonl_path.exists():
            try:
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                for line in lines[-30:]:
                    try:
                        ep = json.loads(line.strip())
                        tr = ep.get("total_reward")
                        if tr is not None:
                            _recent_rewards.append(float(tr))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
            except Exception:
                pass
        if _recent_rewards:
            info["avg_recent_reward"] = statistics.mean(_recent_rewards)
            info["max_abs_reward"] = max(abs(r) for r in _recent_rewards)
        else:
            info["avg_recent_reward"] = None
            info["max_abs_reward"] = None

        if episode < MIN_DIAGNOSIS_EPISODE:
            info["backtest_error"] = "早训练保护：episode < 50，跳过诊断和回测"
        elif not checkpoint:
            info["backtest_error"] = "没有 checkpoint，跳过回测"
        else:
            code = stock_code or (stock_configs[0]["code"] if stock_configs else "")
            if not code:
                info["backtest_error"] = "缺少 stock_code，跳过回测"
            elif single_monitor is None:
                info["backtest_error"] = "single_rl_monitor 不可用，跳过回测"
            else:
                try:
                    log(f"📊 单股回测 {sid} @ {code}")
                    info["backtest"] = single_monitor.run_quick_backtest_api(sid, str(checkpoint), code)
                    if info["backtest"] is None:
                        info["backtest_error"] = "回测无结果"
                except Exception as exc:
                    info["backtest_error"] = str(exc)
                    log(f"❌ 单股回测失败 {sid}: {exc}")

        sessions.append(info)
    return sessions


def collect_portfolio(session_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []
    for path in iter_state_files(PORTFOLIO_STATE_DIR):
        state = load_json_file(path)
        if not state or state.get("status") != "running":
            continue
        sid = str(state.get("session_id") or path.stem)
        if session_filter and sid != session_filter:
            continue

        config = state.get("config") if isinstance(state.get("config"), dict) else {}
        episode = int(state.get("episode") or state.get("current_episode") or 0)
        total = int(state.get("total_episodes") or config.get("num_episodes") or 0)
        stock_pool = normalize_stock_pool(config.get("stock_pool", state.get("stock_pool", [])))
        checkpoint = get_portfolio_checkpoint(sid)

        info: Dict[str, Any] = {
            "mode": "portfolio",
            "session_id": sid,
            "status": state.get("status"),
            "episode": episode,
            "total_episodes": total,
            "best_reward": state.get("best_reward"),
            "pid": state.get("pid"),
            "config": config,
            "stock_pool": stock_pool,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "backtest": None,
            "backtest_error": None,
        }

        if episode < MIN_DIAGNOSIS_EPISODE:
            info["backtest_error"] = "早训练保护：episode < 50，跳过诊断和回测"
        elif not checkpoint:
            info["backtest_error"] = "没有 checkpoint，跳过回测"
        elif portfolio_monitor is None:
            info["backtest_error"] = "portfolio_monitor 不可用，跳过回测"
        else:
            stock_codes = [item["code"] for item in stock_pool] or ["601919", "518880", "513130"]
            try:
                log(f"📊 组合回测 {sid} @ {','.join(stock_codes)}")
                model = portfolio_monitor.load_model_for_backtest(
                    str(checkpoint),
                    max_stocks=len(stock_codes),
                )
                if model is None:
                    info["backtest_error"] = "模型加载失败"
                else:
                    initial_cash = float(config.get("initial_cash") or state.get("initial_cash") or 100000.0)
                    info["backtest"] = portfolio_monitor.run_quick_backtest(
                        model,
                        stock_codes,
                        initial_cash=initial_cash,
                    )
                    if info["backtest"] is None:
                        info["backtest_error"] = "回测无结果"
            except Exception as exc:
                info["backtest_error"] = str(exc)
                log(f"❌ 组合回测失败 {sid}: {exc}")

        sessions.append(info)
    return sessions


# ---------------------------------------------------------------------------
# Dead session recovery: detect failed / completed sessions for auto-restart
# ---------------------------------------------------------------------------

# Default configs for auto-restart (used when no previous config available)
DEFAULT_SINGLE_RESTART_CONFIG: Dict[str, Any] = {
    "stock_configs": [
        {"code": "300750", "dataset": "raw"},
        {"code": "600177", "dataset": "raw"},
        {"code": "601919", "dataset": "raw"},
        {"code": "510300", "dataset": "raw"},
        {"code": "518880", "dataset": "raw"},
        {"code": "513130", "dataset": "raw"},
        {"code": "159819", "dataset": "raw"},
    ],
    "stock_code": "300750",
    "episode_num": 5000,
    "lr_actor": 0.0003,
    "lr_critic": 0.003,
    "K_epochs": 10,
    "eps_clip": 0.2,
    "gamma": 0.99,
    "buffer_size": 2048,
    "mini_batch_size": 64,
    "hidden_dim": 256,
    "dropout": 0.2,
    "architecture": "lstm_base",
    "use_gae": True,
    "normalize_advantage": True,
    "random_init": True,
    "use_mhv": False,
}

DEFAULT_PORTFOLIO_RESTART_CONFIG: Dict[str, Any] = {
    "stock_pool": [
        {"code": "601919", "dataset": "raw"},
        {"code": "518880", "dataset": "raw"},
        {"code": "513130", "dataset": "raw"},
    ],
    "initial_cash": 100000,
    "num_episodes": 1000,
    "num_steps_per_episode": 1000,
    "hidden_dim": 256,
    "dropout": 0.2,
    "use_curriculum": True,
}


def _find_latest_session(state_dir: Path, prefix: str = "") -> Optional[Dict[str, Any]]:
    """Find the most recently modified session state file in a directory."""
    candidates = []
    for path in iter_state_files(state_dir):
        state = load_json_file(path)
        if state and state.get("session_id"):
            candidates.append(state)
    if not candidates:
        return None
    # Sort by last_updated or start_time descending
    def _sort_key(s: Dict[str, Any]) -> str:
        return str(s.get("last_updated") or s.get("start_time") or "")
    candidates.sort(key=_sort_key, reverse=True)
    return candidates[0]


def diagnose_dead_session(dead_state: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Diagnose why a session ended (failed or completed) and decide what to do.

    Returns:
        {
            "action": "RESTART" | "RESTART_ADJUSTED" | "SKIP",
            "reason": str,
            "adjustments": dict,
            "progress_pct": float,
        }
    """
    status = str(dead_state.get("status", "unknown"))
    error_msg = str(dead_state.get("error_message", ""))
    episode = int(dead_state.get("current_episode") or dead_state.get("episode") or 0)
    total = int(dead_state.get("total_episodes") or
                (dead_state.get("config", {}).get("episode_num") or
                 dead_state.get("config", {}).get("num_episodes") or 1))
    progress = episode / max(total, 1)

    result: Dict[str, Any] = {
        "action": "SKIP",
        "reason": "",
        "adjustments": {},
        "progress_pct": round(progress * 100, 1),
    }

    if status == "completed":
        # Normal completion - restart with same config for next iteration
        best = dead_state.get("best_reward")
        result["action"] = "RESTART"
        result["reason"] = f"正常完成 {episode}/{total} ep, best_reward={best}"
        return result

    # status == "failed" or other abnormal
    # Classify error
    error_lower = error_msg.lower()

    if "killed" in error_lower or "signal" in error_lower:
        result["action"] = "RESTART"
        result["reason"] = f"进程被杀 (进度 {progress:.0%}): {error_msg[:100]}"
    elif "out of memory" in error_lower or "cuda" in error_lower:
        result["action"] = "RESTART_ADJUSTED"
        result["reason"] = f"内存/GPU错误 (进度 {progress:.0%}): {error_msg[:100]}"
        result["adjustments"] = {"buffer_size": 1024}
    elif "unboundlocal" in error_lower or "import" in error_lower or "syntax" in error_lower:
        # Code error - don't restart, need human fix
        result["action"] = "SKIP"
        result["reason"] = f"代码错误，需人工修复: {error_msg[:100]}"
    elif progress < 0.05:
        # Failed very early - probably config/env issue
        result["action"] = "RESTART"
        result["reason"] = f"极早期失败 ({episode}ep): {error_msg[:100]}"
    else:
        # Failed mid-training - restart with same config
        result["action"] = "RESTART"
        result["reason"] = f"训练中途失败 (进度 {progress:.0%}): {error_msg[:100]}"

    return result


def execute_restart(
    dead_state: Dict[str, Any],
    diagnosis: Dict[str, Any],
    mode: str,
    api_available: bool = True,
) -> Dict[str, Any]:
    """Start a new training session to replace a dead/completed one.

    Returns:
        {"success": bool, "new_session_id": str|None, "error": str|None}
    """
    result: Dict[str, Any] = {
        "success": False,
        "new_session_id": None,
        "error": None,
        "cleanup_result": None,
    }

    if not api_available:
        result["error"] = "API不可达，无法启动新训练"
        return result

    # Build payload from dead session's config, with adjustments
    config = dead_state.get("config") if isinstance(dead_state.get("config"), dict) else {}
    adjustments = diagnosis.get("adjustments", {})

    if mode == "single":
        payload = _build_single_restart_payload(config, adjustments)
        start_path = "/api/training/start"
    else:
        payload = _build_portfolio_restart_payload(config, adjustments)
        start_path = "/api/portfolio/training/start"

    try:
        log(f"🚀 启动新 {mode} 训练 (替代已结束的 session)")
        response = api_post(start_path, payload)
        new_sid = response.get("session_id") if isinstance(response, dict) else None
        result["success"] = bool(new_sid)
        result["new_session_id"] = new_sid
        result["payload_used"] = payload
        if not new_sid:
            result["error"] = f"API未返回session_id: {response}"
        else:
            result["cleanup_result"] = cleanup_replaced_session(
                dead_state.get("session_id"),
                new_sid,
                mode,
                dead_state.get("pid"),
            )
    except Exception as exc:
        result["error"] = f"启动新训练失败: {exc}"
        log(f"❌ {result['error']}")

    return result


def _build_single_restart_payload(
    old_config: Dict[str, Any], adjustments: Dict[str, Any]
) -> Dict[str, Any]:
    """Build API payload for restarting a single-stock RL training."""
    base = dict(DEFAULT_SINGLE_RESTART_CONFIG)
    # Override with old config values where available
    for key in [
        "stock_configs", "stock_code", "episode_num", "lr_actor", "lr_critic",
        "K_epochs", "eps_clip", "gamma", "buffer_size", "mini_batch_size",
        "hidden_dim", "dropout", "architecture", "use_gae", "normalize_advantage",
        "random_init", "seq_length", "step_num", "update_num", "use_per",
        "large_buffer_mode", "gae_lambda", "use_mhv", "reward_mode",
        "default_alpha_benchmark_exposure", "default_drawdown_weight",
        "default_invalid_action_penalty", "default_invalid_action_scale",
        "default_invalid_action_cap", "entropy_coef", "entropy_coef_end",
        "entropy_decay_steps",
    ]:
        if key in old_config and old_config[key] is not None:
            base[key] = old_config[key]
    # Apply adjustments
    base.update(adjustments)
    return base


def _build_portfolio_restart_payload(
    old_config: Dict[str, Any], adjustments: Dict[str, Any]
) -> Dict[str, Any]:
    """Build API payload for restarting a portfolio training."""
    base = dict(DEFAULT_PORTFOLIO_RESTART_CONFIG)
    for key in [
        "stock_pool", "initial_cash", "num_episodes", "num_steps_per_episode",
        "hidden_dim", "dropout", "use_curriculum", "variable_context",
        "min_stocks", "max_stocks", "max_stocks_upper_bound",
        "execution_price_type", "weight_differential", "weight_concentration",
        "weight_uncertainty", "uncertainty_threshold",
    ]:
        if key in old_config and old_config[key] is not None:
            base[key] = old_config[key]
    base.update(adjustments)
    return base


def recent_iterations(history_iterations: List[Dict[str, Any]], session_id: str, limit: int = 5) -> List[Dict[str, Any]]:
    filtered = [it for it in history_iterations if it.get("session_id") == session_id]
    return filtered[-limit:]


def rewards_stalled(current_reward: Optional[float], previous: List[Dict[str, Any]]) -> bool:
    if current_reward is None or len(previous) < 3:
        return False
    values = [it.get("best_reward") for it in previous[-3:]] + [current_reward]
    numeric: List[float] = []
    for value in values:
        try:
            numeric.append(float(value))
        except (TypeError, ValueError):
            return False
    span = max(numeric) - min(numeric)
    scale = max(abs(max(numeric)), 1.0)
    return span / scale < 0.01


def backtest_anomalies(backtest_results: Optional[Dict[str, Any]], session_info: Dict[str, Any], mode: str) -> List[Dict[str, Any]]:
    if backtest_results is None:
        return []
    try:
        if mode == "single" and single_monitor is not None:
            anomalies = single_monitor.detect_anomalies(backtest_results, session_info)
        elif mode == "portfolio" and portfolio_monitor is not None:
            anomalies = portfolio_monitor.detect_anomalies(backtest_results, session_info)
        else:
            anomalies = []
        return anomalies if isinstance(anomalies, list) else []
    except Exception as exc:
        log(f"⚠️ 异常检测函数失败，使用保守 fallback: {exc}")
        return [{"level": "WARNING", "type": "anomaly_detection_failed", "message": str(exc)}]


def diagnose(
    session_info: Dict[str, Any],
    backtest_results: Optional[Dict[str, Any]],
    history_iterations: List[Dict[str, Any]],
    mode: str = "single",
) -> Dict[str, Any]:
    episode = int(session_info.get("episode") or 0)
    diagnosis: Dict[str, Any] = {
        "health_score": 100,
        "stop_conditions": [],
        "warnings": [],
        "anomalies": [],
        "protected": episode < MIN_DIAGNOSIS_EPISODE,
    }

    if episode < MIN_DIAGNOSIS_EPISODE:
        diagnosis["warnings"].append("早训练保护：episode < 50，仅采集记录，不诊断不行动")
        return diagnosis

    score = 100
    warnings: List[str] = []
    stop_conditions: List[str] = []

    if session_info.get("checkpoint") is None:
        score -= 10
        warnings.append("没有 checkpoint，已跳过回测")

    if backtest_results is None:
        if session_info.get("checkpoint"):
            score -= 15
            warnings.append("checkpoint 存在但回测未成功")
    else:
        anomalies = backtest_anomalies(backtest_results, session_info, mode)
        diagnosis["anomalies"] = anomalies
        for anomaly in anomalies:
            level = anomaly.get("level")
            anomaly_type = str(anomaly.get("type") or "unknown")
            message = str(anomaly.get("message") or anomaly_type)
            if level == "CRITICAL":
                score -= 30
            elif level == "WARNING":
                score -= 12
            else:
                score -= 6
            warnings.append(message)

            if mode == "single":
                if anomaly_type in {"huge_loss"}:
                    stop_conditions.append("huge_loss")
                elif anomaly_type in {"static_output", "only_buy", "only_sell"}:
                    stop_conditions.append("reward_instability")
                elif anomaly_type == "overtrading":
                    stop_conditions.append("overfitting")
            else:
                if anomaly_type in {"concentration_collapse", "static_policy"}:
                    stop_conditions.append("concentration_collapse")

        total_return = safe_float(backtest_results.get("total_return"))
        max_drawdown = safe_float(backtest_results.get("max_drawdown"))
        if total_return is not None and total_return < -0.30:
            stop_conditions.append("huge_loss" if mode == "single" else "no_convergence")
        if max_drawdown is not None and max_drawdown > 0.40:
            warnings.append(f"最大回撤过大: {max_drawdown:.1%}")
            score -= 8

        if mode == "single":
            action_std = safe_float(backtest_results.get("action_std"))
            excess_return = safe_float(backtest_results.get("excess_return"))
            if action_std is not None and action_std > 0.75:
                stop_conditions.append("reward_instability")
                warnings.append(f"动作波动过大: action_std={action_std:.4f}")
                score -= 15
            if excess_return is not None and excess_return < -0.20:
                warnings.append(f"严重跑输 B&H: excess_return={excess_return:.1%}")
                score -= 10
        else:
            max_hhi = safe_float(backtest_results.get("max_hhi"))
            avg_hhi = safe_float(backtest_results.get("avg_hhi"))
            if max_hhi is not None and max_hhi > 0.80:
                stop_conditions.append("concentration_collapse")
            if avg_hhi is not None and avg_hhi > 0.70:
                warnings.append(f"组合集中度偏高: avg_hhi={avg_hhi:.3f}")
                score -= 10

    # reward 极端值检测
    max_abs = safe_float(session_info.get("max_abs_reward"))
    if max_abs is not None and max_abs > 500:
        stop_conditions.append("reward_extreme")
        warnings.append(f"reward 绝对值过大: max_abs={max_abs:.0f}")
        score -= 20

    previous = recent_iterations(history_iterations, str(session_info.get("session_id")), limit=5)
    if rewards_stalled(safe_float(session_info.get("best_reward")), previous):
        stop_conditions.append("no_convergence")
        warnings.append("best_reward 连续多次采集几乎无改善")
        score -= 20

    diagnosis["health_score"] = max(0, min(100, int(round(score))))
    diagnosis["stop_conditions"] = sorted(set(stop_conditions))
    diagnosis["warnings"] = warnings
    diagnosis["root_cause_analysis"] = root_cause_adjustment_plan(
        session_info,
        diagnosis["stop_conditions"],
        diagnosis.get("anomalies", []),
        mode,
    )
    return diagnosis


def decide(diagnosis: Dict[str, Any], session_info: Dict[str, Any]) -> str:
    if diagnosis.get("protected"):
        return "CONTINUE"
    if diagnosis["stop_conditions"]:
        return "STOP_AND_RESTART"
    if diagnosis["health_score"] < 40:
        return "WARN_CRITICAL"
    if diagnosis["health_score"] < 60:
        return "WARN_CONTINUE"
    return "CONTINUE"


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def api_get(path: str) -> Any:
    response = requests.get(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
    response = requests.post(f"{API_BASE}{path}", json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_delete(path: str) -> Any:
    response = requests.delete(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def is_pid_alive(pid: Any) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def wait_until_pid_exits(pid: Any, timeout_seconds: int) -> bool:
    if not is_pid_alive(pid):
        return True
    deadline = time.time() + max(0, timeout_seconds)
    while time.time() < deadline:
        time.sleep(1)
        if not is_pid_alive(pid):
            return True
    return not is_pid_alive(pid)


def cleanup_replaced_session(
    old_session_id: Any,
    new_session_id: Any,
    mode: str,
    old_pid: Any = None,
) -> Dict[str, Any]:
    """Delete an old session only after its replacement is known and old PID is gone."""
    old_sid = str(old_session_id or "").strip()
    new_sid = str(new_session_id or "").strip()
    result: Dict[str, Any] = {
        "attempted": False,
        "success": False,
        "skipped": False,
        "reason": None,
        "old_session_id": old_sid or None,
        "new_session_id": new_sid or None,
        "old_pid": old_pid,
        "old_pid_alive_after_wait": None,
        "files": [],
        "error": None,
    }

    if not old_sid:
        result.update({"skipped": True, "reason": "缺少旧 session_id"})
        return result
    if not new_sid:
        result.update({"skipped": True, "reason": "新 session 未启动成功"})
        return result
    if old_sid == new_sid:
        result.update({"skipped": True, "reason": "新旧 session_id 相同，拒绝清理"})
        return result

    if old_pid is not None:
        exited = wait_until_pid_exits(old_pid, REPLACED_SESSION_CLEANUP_WAIT_SECONDS)
        result["old_pid_alive_after_wait"] = not exited
        if not exited:
            result.update({
                "skipped": True,
                "reason": f"旧进程 PID {old_pid} 仍存活，跳过删除以避免误清理",
            })
            return result

    delete_path = (
        f"/api/training/{old_sid}"
        if mode == "single"
        else f"/api/portfolio/training/{old_sid}"
    )

    result["attempted"] = True
    try:
        response = api_delete(delete_path)
        result["success"] = True
        if isinstance(response, dict):
            files = response.get("files")
            result["files"] = files if isinstance(files, list) else []
            result["response"] = response
        log(f"🧹 已清理旧 session: {old_sid} (mode={mode})")
    except Exception as exc:
        result["error"] = str(exc)
        log(f"⚠️ 旧 session 清理失败 {old_sid}: {exc}")
    return result


def check_api_available() -> Tuple[bool, Optional[str]]:
    try:
        single_sessions = api_get("/api/training/sessions")
        if not isinstance(single_sessions, list):
            return False, "单股 sessions API 响应不是 list"
        portfolio_sessions = api_get("/api/portfolio/training/sessions")
        if not isinstance(portfolio_sessions, dict) or not isinstance(portfolio_sessions.get("sessions"), list):
            return False, "Portfolio sessions API 响应不是 {'sessions': [...]}"
        return True, None
    except Exception as exc:
        return False, str(exc)


def adjust_single_config(
    config: Dict[str, Any],
    stop_conditions: List[str],
    diagnosis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    adjusted: Dict[str, Any] = {}
    root_cause = (diagnosis or {}).get("root_cause_analysis")
    confirmed_root_cause = False
    if isinstance(root_cause, dict) and root_cause.get("confirmed_policy_collapse"):
        confirmed_root_cause = True
        root_adjustments = root_cause.get("config_adjustments")
        if isinstance(root_adjustments, dict):
            adjusted.update(root_adjustments)

    lr_actor = float(config.get("lr_actor", 0.0003))
    lr_critic = float(config.get("lr_critic", 0.003))
    k_epochs = int(config.get("K_epochs", 10))
    dropout = float(config.get("dropout", 0.2))
    buffer_size = int(config.get("buffer_size", 2048))

    if "no_convergence" in stop_conditions:
        # Critic 不收敛：加大 lr_critic，小幅降低 lr_actor
        adjusted.setdefault("lr_critic", min(lr_critic * 2.0, 0.01))
        adjusted.setdefault("lr_actor", max(lr_actor * 0.8, 1e-5))
    if "overfitting" in stop_conditions:
        adjusted["dropout"] = min(dropout + 0.1, 0.5)
    if (
        "reward_instability" in stop_conditions
        and "K_epochs" not in adjusted
        and not confirmed_root_cause
    ):
        adjusted["K_epochs"] = min(k_epochs + 4, 20)
    if "huge_loss" in stop_conditions:
        adjusted["buffer_size"] = min(buffer_size * 2, 8192)
    if "reward_extreme" in stop_conditions:
        # reward 极端值：加大 lr_critic 帮助 Critic 追踪
        adjusted.setdefault("lr_critic", min(lr_critic * 3.0, 0.01))
        adjusted["dropout"] = min(dropout + 0.05, 0.5)

    return adjusted


def adjust_portfolio_config(
    config: Dict[str, Any],
    stop_conditions: List[str],
    diagnosis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    adjusted: Dict[str, Any] = {}
    root_cause = (diagnosis or {}).get("root_cause_analysis")
    if isinstance(root_cause, dict) and root_cause.get("confirmed_policy_collapse"):
        root_adjustments = root_cause.get("config_adjustments")
        if isinstance(root_adjustments, dict):
            adjusted.update(root_adjustments)

    weight_uncertainty = float(config.get("weight_uncertainty", 0.1))
    steps = int(config.get("num_steps_per_episode", config.get("step_num", 1000)))

    if "concentration_collapse" in stop_conditions and "weight_uncertainty" not in adjusted:
        adjusted["weight_uncertainty"] = min(weight_uncertainty * 2, 0.5)
    if "no_convergence" in stop_conditions:
        adjusted["num_steps_per_episode"] = min(steps + 200, 2000)

    return adjusted


def build_single_payload(session_info: Dict[str, Any], adjustments: Dict[str, Any]) -> Dict[str, Any]:
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    stock_configs = normalize_stock_configs(config.get("stock_configs", session_info.get("stock_configs", [])))
    stock_code = str(config.get("stock_code") or session_info.get("stock_code") or "")
    if not stock_code and stock_configs:
        stock_code = stock_configs[0]["code"]

    payload = {
        "lr_actor": float(config.get("lr_actor", 0.0001)),
        "lr_critic": float(config.get("lr_critic", 0.0001)),
        "K_epochs": int(config.get("K_epochs", 20)),
        "eps_clip": float(config.get("eps_clip", 0.2)),
        "gamma": float(config.get("gamma", 0.99)),
        "dropout": float(config.get("dropout", 0.2)),
        "hidden_dim": int(config.get("hidden_dim", 256)),
        "buffer_size": int(config.get("buffer_size", 2048)),
        "mini_batch_size": int(config.get("mini_batch_size", 64)),
        "episode_num": int(config.get("total_episodes") or session_info.get("total_episodes") or config.get("episode_num") or 1),
        "step_num": int(config.get("step_num", 6000)),
        "seq_length": int(config.get("seq_length", 10)),
        "update_num": int(config.get("update_num", 100)),
        "random_init": bool(config.get("random_init", True)),
        "large_buffer_mode": bool(config.get("large_buffer_mode", False)),
        "use_gae": bool(config.get("use_gae", True)),
        "gae_lambda": float(config.get("gae_lambda", 0.95)),
        "normalize_advantage": bool(config.get("normalize_advantage", True)),
        "use_mhv": bool(config.get("use_mhv", False)),
        "architecture": str(config.get("architecture", "itransformer")),
        "reward_mode": str(config.get("reward_mode", "default")),
        "default_alpha_benchmark_exposure": float(config.get("default_alpha_benchmark_exposure", 0.5)),
        "default_drawdown_weight": float(config.get("default_drawdown_weight", 0.4)),
        "default_invalid_action_penalty": float(config.get("default_invalid_action_penalty", 0.0005)),
        "default_invalid_action_scale": float(config.get("default_invalid_action_scale", 0.0045)),
        "default_invalid_action_cap": float(config.get("default_invalid_action_cap", 0.005)),
        "entropy_coef": float(config.get("entropy_coef", 0.005)),
        "entropy_coef_end": float(config.get("entropy_coef_end", 0.01)),
        "entropy_decay_steps": int(config.get("entropy_decay_steps", 500000)),
        "resume_from": session_info.get("checkpoint"),
        "stock_code": stock_code,
        "stock_configs": stock_configs,
    }
    payload.update(adjustments)
    return payload


def build_portfolio_payload(session_info: Dict[str, Any], adjustments: Dict[str, Any]) -> Dict[str, Any]:
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    stock_pool = normalize_stock_pool(config.get("stock_pool", session_info.get("stock_pool", [])))
    payload = {
        "stock_pool": stock_pool,
        "num_episodes": int(session_info.get("total_episodes") or config.get("num_episodes") or 1000),
        "num_steps_per_episode": int(config.get("num_steps_per_episode", 1000)),
        "initial_cash": float(config.get("initial_cash", 100000.0)),
        "min_stocks": int(config.get("min_stocks", 0)),
        "max_stocks": int(config.get("max_stocks", 0)),
        "max_stocks_upper_bound": int(config.get("max_stocks_upper_bound", 64)),
        "execution_price_type": str(config.get("execution_price_type", "next_open")),
        "use_curriculum": bool(config.get("use_curriculum", True)),
        "variable_context": bool(config.get("variable_context", False)),
        "weight_differential": float(config.get("weight_differential", 1.5)),
        "weight_concentration": float(config.get("weight_concentration", 3.0)),
        "weight_uncertainty": float(config.get("weight_uncertainty", 0.1)),
        "uncertainty_threshold": float(config.get("uncertainty_threshold", 0.5)),
        "pretrained_model_path": session_info.get("checkpoint"),
    }
    payload.update(adjustments)
    return payload


def execute_action(
    action: str,
    session_info: Dict[str, Any],
    diagnosis: Dict[str, Any],
    mode: str = "single",
    no_act: bool = False,
    api_available: bool = True,
) -> Dict[str, Any]:
    result = {
        "stop_success": None,
        "start_success": None,
        "cleanup_result": None,
        "error": None,
        "response": None,
    }
    if action != "STOP_AND_RESTART":
        return result
    if no_act:
        result["error"] = "--no-act：行动阶段已跳过"
        return result
    if not api_available:
        result["error"] = "API不可达，行动阶段已跳过"
        return result

    sid = str(session_info.get("session_id"))
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    stop_conditions = list(diagnosis.get("stop_conditions", []))

    if mode == "single":
        adjustments = adjust_single_config(config, stop_conditions, diagnosis)
        payload = build_single_payload(session_info, adjustments)
        stop_path = f"/api/training/{sid}/stop"
        start_path = "/api/training/start"
    else:
        adjustments = adjust_portfolio_config(config, stop_conditions, diagnosis)
        payload = build_portfolio_payload(session_info, adjustments)
        stop_path = f"/api/portfolio/training/{sid}/stop"
        start_path = "/api/portfolio/training/start"

    result["adjustments"] = adjustments
    result["root_cause_analysis"] = diagnosis.get("root_cause_analysis")
    try:
        log(f"🛑 停止旧 session: {sid}")
        api_post(stop_path)
        result["stop_success"] = True
    except Exception as exc:
        result["stop_success"] = False
        result["error"] = f"停止旧 session 失败: {exc}"
        log(f"❌ {result['error']}")
        return result

    try:
        log(f"🚀 启动新 session: mode={mode}")
        response = api_post(start_path, payload)
        new_sid = response.get("session_id") if isinstance(response, dict) else None
        result["start_success"] = bool(new_sid)
        result["new_session_id"] = new_sid
        result["response"] = response
        if not new_sid:
            result["error"] = "启动 API 未返回 session_id"
        else:
            result["cleanup_result"] = cleanup_replaced_session(
                sid,
                new_sid,
                mode,
                session_info.get("pid"),
            )
    except Exception as exc:
        result["start_success"] = False
        result["error"] = f"启动新 session 失败: {exc}"
        log(f"❌ {result['error']}")

    return result


def compact_backtest(backtest: Optional[Dict[str, Any]], mode: str) -> Optional[Dict[str, Any]]:
    if not isinstance(backtest, dict):
        return None
    keys = ["total_return", "max_drawdown"]
    if mode == "single":
        keys.extend(["action_std", "buy_hold_return", "excess_return", "trade_count", "win_rate"])
    else:
        keys.extend(["avg_hhi", "max_hhi", "avg_cash_ratio", "min_cash_ratio", "num_steps"])
    return {key: backtest.get(key) for key in keys if key in backtest}


def snapshot_config(session_info: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Extract a structured config snapshot for reproducibility and rollback."""
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    snap: Dict[str, Any] = {}

    # --- Common training hyperparams ---
    snap["lr_actor"] = config.get("lr_actor")
    snap["lr_critic"] = config.get("lr_critic")
    snap["K_epochs"] = config.get("K_epochs")
    snap["dropout"] = config.get("dropout")
    snap["gamma"] = config.get("gamma")
    snap["hidden_dim"] = config.get("hidden_dim")
    snap["architecture"] = config.get("architecture", "lstm_base")
    snap["buffer_size"] = config.get("buffer_size")
    snap["mini_batch_size"] = config.get("mini_batch_size")
    snap["episode_num"] = config.get("episode_num") or config.get("total_episodes")

    # --- Entropy & exploration ---
    snap["entropy_coef"] = config.get("entropy_coef")
    snap["entropy_coef_end"] = config.get("entropy_coef_end")
    snap["entropy_decay_steps"] = config.get("entropy_decay_steps")

    # --- Reward composition (single RL) ---
    if mode == "single":
        snap["reward_mode"] = config.get("reward_mode", "default")
        snap["reward_weights"] = {
            "weight_return": config.get("default_weight_return"),
            "weight_downside": config.get("default_weight_downside"),
            "weight_differential": config.get("default_weight_differential"),
            "weight_treynor": config.get("default_weight_treynor"),
        }
        snap["reward_scales"] = {
            "return_scale": config.get("default_return_scale"),
            "diff_scale": config.get("default_diff_scale"),
            "alpha_benchmark_exposure": config.get("default_alpha_benchmark_exposure"),
            "drawdown_weight": config.get("default_drawdown_weight"),
            "invalid_action_penalty": config.get("default_invalid_action_penalty"),
            "invalid_action_scale": config.get("default_invalid_action_scale"),
            "invalid_action_cap": config.get("default_invalid_action_cap"),
            "risk_free_rate": config.get("default_risk_free_rate_annual"),
        }
        snap["inaction_penalty"] = {
            "strength": config.get("inaction_penalty_strength"),
            "warmup": config.get("inaction_penalty_warmup"),
            "max": config.get("inaction_penalty_max"),
        }
        snap["stock_configs"] = normalize_stock_configs(
            config.get("stock_configs", session_info.get("stock_configs", []))
        )

    # --- Portfolio-specific config ---
    if mode == "portfolio":
        snap["reward_weights"] = {
            "weight_return": config.get("weight_return"),
            "weight_downside": config.get("weight_downside"),
            "weight_differential": config.get("weight_differential"),
            "weight_uncertainty": config.get("weight_uncertainty"),
        }
        snap["portfolio_params"] = {
            "initial_cash": config.get("initial_cash"),
            "use_curriculum": config.get("use_curriculum"),
            "weight_uncertainty": config.get("weight_uncertainty"),
            "uncertainty_threshold": config.get("uncertainty_threshold"),
            "num_steps_per_episode": config.get("num_steps_per_episode"),
        }
        snap["stock_pool"] = normalize_stock_pool(
            config.get("stock_pool", session_info.get("stock_pool", []))
        )

    # Clean up None values for readability
    return {k: v for k, v in snap.items() if v is not None}


def snapshot_backtest_summary(backtest: Optional[Dict[str, Any]], mode: str) -> Optional[Dict[str, Any]]:
    """Create a structured summary of backtest results for the history record."""
    if backtest is None:
        return None
    summary: Dict[str, Any] = {}

    # Core performance
    for key in ["total_return", "annualized_return", "max_drawdown", "sharpe_ratio",
                "sortino_ratio", "win_rate", "total_trades", "calmar_ratio"]:
        if key in backtest:
            summary[key] = backtest[key]

    if mode == "single":
        for key in ["excess_return", "action_std", "buy_ratio", "sell_ratio", "hold_ratio",
                    "avg_holding_period", "profit_factor"]:
            if key in backtest:
                summary[key] = backtest[key]
    else:
        for key in ["avg_hhi", "max_hhi", "final_value", "final_cash_ratio",
                    "per_stock_return", "rebalance_count"]:
            if key in backtest:
                summary[key] = backtest[key]

    return summary if summary else None


def get_rollback_config(mode: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieve the last known good config snapshot from iteration history for rollback."""
    if not HISTORY_FILE.exists():
        return None
    try:
        history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None

    key = "portfolio" if mode == "portfolio" else "single_rl"
    iterations = history.get(key, {}).get("iterations", [])

    # If session_id specified, find the latest non-restart iteration for that session
    candidates = iterations
    if session_id:
        candidates = [it for it in iterations if it.get("session_id") == session_id]

    # Walk backwards to find an iteration with a config_snapshot
    for it in reversed(candidates):
        snap = it.get("config_snapshot")
        if snap and it.get("action") != "STOP_AND_RESTART":
            return snap
    # Fallback: any iteration with a snapshot
    for it in reversed(candidates):
        snap = it.get("config_snapshot")
        if snap:
            return snap
    return None


def generate_narrative(
    session_info: Dict[str, Any],
    diagnosis: Dict[str, Any],
    action: str,
    api_results: Dict[str, Any],
    mode: str,
    history_iterations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate structured narrative text for this iteration: what we saw, what we did, why."""
    config = session_info.get("config") if isinstance(session_info.get("config"), dict) else {}
    episode = int(session_info.get("episode") or 0)
    total = session_info.get("total_episodes") or "?"
    best_reward = session_info.get("best_reward")
    health = diagnosis.get("health_score", 100)
    stops = diagnosis.get("stop_conditions", [])
    warns = diagnosis.get("warnings", [])
    protected = diagnosis.get("protected", False)
    adjustments = api_results.get("adjustments") if isinstance(api_results, dict) else {}
    backtest_summary = snapshot_backtest_summary(session_info.get("backtest"), mode)
    root_cause = diagnosis.get("root_cause_analysis")
    mode_label = "Portfolio" if mode == "portfolio" else "单股RL"
    sid = str(session_info.get("session_id", "?"))[:12]
    new_sid = api_results.get("new_session_id") if isinstance(api_results, dict) else None
    adjustments = adjustments or {}

    narrative: Dict[str, Any] = {
        "summary": "",
        "observations": [],
        "problems": [],
        "decision_reason": "",
        "changes": [],
        "hypothesis": "",
        "cross_session_note": "",
    }

    # --- Summary line ---
    progress = f"{episode}/{total}"
    reward_str = f"best_reward={best_reward:.1f}" if isinstance(best_reward, (int, float)) else "训练初期"
    narrative["summary"] = f"{mode_label} {sid} ep {progress}，{reward_str}，健康分 {health}，决策: {action}"

    # --- Observations ---
    obs: List[str] = []
    if protected:
        obs.append(f"早训练保护期 (ep {episode} < {MIN_DIAGNOSIS_EPISODE})，仅采集不行动")
    if isinstance(best_reward, (int, float)):
        obs.append(f"best_reward = {best_reward:.2f}")
    if backtest_summary:
        tr = backtest_summary.get("total_return")
        dd = backtest_summary.get("max_drawdown")
        if tr is not None:
            obs.append(f"回测总收益 = {tr:.2%}")
        if dd is not None:
            obs.append(f"最大回撤 = {dd:.2%}")
        if mode == "portfolio":
            hhi = backtest_summary.get("avg_hhi")
            if hhi is not None:
                obs.append(f"组合集中度 HHI = {hhi:.3f}")
        if mode == "single":
            exr = backtest_summary.get("excess_return")
            astd = backtest_summary.get("action_std")
            if exr is not None:
                obs.append(f"超额收益 = {exr:.2%}")
            if astd is not None:
                obs.append(f"动作标准差 = {astd:.4f}")
    narrative["observations"] = obs

    # --- Problems (from stop conditions + warnings) ---
    problems: List[str] = []
    for sc in stops:
        problem_map = {
            "concentration_collapse": "策略坍缩：组合过度集中于单一资产，缺乏分散",
            "no_convergence": "不收敛：reward 长期无改善，训练可能陷入局部最优",
            "huge_loss": "严重亏损：回测总收益低于 -30%，策略表现极差",
            "reward_instability": "动作不稳定：策略输出波动过大或只买/只卖",
            "overfitting": "过拟合：过度交易，模型可能记住了训练数据的噪声",
        }
        problems.append(problem_map.get(sc, f"异常: {sc}"))
    for w in warns[:3]:
        if "早训练保护" not in w:
            problems.append(w)
    narrative["problems"] = problems

    # --- Decision reason ---
    reason_map = {
        "CONTINUE": "训练正常进行中，无需干预" if health >= 60 else "健康分偏低但未触发 STOP 条件，继续观察",
        "WARN_CONTINUE": f"健康分 {health} < 60，发出警告但暂不行动",
        "WARN_CRITICAL": f"健康分 {health} < 40，严重告警，下次可能触发重启",
        "STOP_AND_RESTART": "触发 STOP 条件，停止训练并调参重启",
    }
    narrative["decision_reason"] = reason_map.get(action, action)

    # --- Changes (what was adjusted) ---
    changes: List[str] = []
    if adjustments:
        for k, v in adjustments.items():
            old_val = config.get(k, "default")
            changes.append(f"{k}: {old_val} → {v}")
    if new_sid:
        changes.append(f"旧 session {sid} → 新 session {str(new_sid)[:12]}")
    narrative["changes"] = changes

    # --- Hypothesis (why we think this change will help) ---
    hyp_parts: List[str] = []
    if isinstance(root_cause, dict) and root_cause.get("confirmed_policy_collapse"):
        causes = root_cause.get("root_causes") or []
        plan = root_cause.get("optimization_plan") or []
        if causes:
            hyp_parts.append("根因: " + ", ".join(str(c) for c in causes))
        if plan:
            hyp_parts.append("优化: " + "；".join(str(item) for item in plan[:3]))
    if "no_convergence" in stops:
        hyp_parts.append("降低学习率以减缓更新步伐，避免在 reward landscape 中震荡")
    if "concentration_collapse" in stops:
        hyp_parts.append("增加 weight_uncertainty 引入更多探索噪声，打破策略坍缩")
    if "overfitting" in stops:
        hyp_parts.append("增加 dropout 提高泛化能力，减少对训练数据噪声的记忆")
    if "reward_instability" in stops:
        hyp_parts.append("增加 K_epochs 提升 PPO 更新稳定性")
    if "huge_loss" in stops:
        hyp_parts.append("增大 buffer 积累更多经验再更新，减少方差")
    if not hyp_parts and action == "CONTINUE":
        hyp_parts.append("当前配置有效，继续训练等待更多数据")
    narrative["hypothesis"] = "；".join(hyp_parts) if hyp_parts else "无"

    # --- Cross-session comparison note ---
    prev_iters = [it for it in history_iterations if it.get("session_id") != session_info.get("session_id")]
    if prev_iters:
        latest_prev = prev_iters[-1]
        prev_best = latest_prev.get("best_reward")
        prev_health = latest_prev.get("health_score", "?")
        prev_summary = latest_prev.get("backtest_summary") or {}
        prev_adj = latest_prev.get("adjustments") or {}
        prev_narrative = latest_prev.get("narrative") or {}
        note_parts: List[str] = []
        if isinstance(prev_best, (int, float)) and isinstance(best_reward, (int, float)):
            delta = best_reward - prev_best
            direction = "↑" if delta > 0 else "↓"
            note_parts.append(f"vs 上 session: best_reward {direction}{abs(delta):.1f}")
        if prev_adj:
            note_parts.append(f"上轮调参: {json.dumps(prev_adj, ensure_ascii=False)}")
        if prev_summary:
            prev_tr = prev_summary.get("total_return")
            if prev_tr is not None:
                note_parts.append(f"上轮回测 return={prev_tr:.2%}")
        prev_hyp = prev_narrative.get("hypothesis", "")
        if prev_hyp and prev_hyp != "无":
            note_parts.append(f"上轮假设: {prev_hyp[:80]}")
        narrative["cross_session_note"] = " | ".join(note_parts)
    else:
        narrative["cross_session_note"] = "首次迭代，无历史对比"

    return narrative


def build_iteration(
    session_info: Dict[str, Any],
    diagnosis: Dict[str, Any],
    action: str,
    api_results: Dict[str, Any],
    mode: str,
    history_iterations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    adjustments = api_results.get("adjustments") if isinstance(api_results, dict) else {}
    return {
        "timestamp": now_iso(),
        "session_id": session_info.get("session_id"),
        "episode": session_info.get("episode"),
        "total_episodes": session_info.get("total_episodes"),
        "best_reward": session_info.get("best_reward"),
        "health_score": diagnosis.get("health_score"),
        "diagnosis": {
            "stop_conditions": diagnosis.get("stop_conditions", []),
            "warnings": diagnosis.get("warnings", []),
            "root_cause_analysis": diagnosis.get("root_cause_analysis"),
        },
        "action": action,
        "adjustments": adjustments or {},
        "config_snapshot": snapshot_config(session_info, mode),
        "backtest_summary": snapshot_backtest_summary(session_info.get("backtest"), mode),
        "narrative": generate_narrative(
            session_info, diagnosis, action, api_results, mode,
            history_iterations or [],
        ),
        "backtest": compact_backtest(session_info.get("backtest"), mode),
        "old_session_id": session_info.get("session_id") if action == "STOP_AND_RESTART" else None,
        "new_session_id": api_results.get("new_session_id") if isinstance(api_results, dict) else None,
        "api_results": {
            "stop_success": api_results.get("stop_success") if isinstance(api_results, dict) else None,
            "start_success": api_results.get("start_success") if isinstance(api_results, dict) else None,
            "cleanup_result": api_results.get("cleanup_result") if isinstance(api_results, dict) else None,
            "error": api_results.get("error") if isinstance(api_results, dict) else None,
            "root_cause_analysis": api_results.get("root_cause_analysis") if isinstance(api_results, dict) else None,
        },
    }


def render_session_line(iteration: Dict[str, Any], mode_label: str) -> str:
    sid = iteration.get("session_id")
    episode = iteration.get("episode")
    total = iteration.get("total_episodes") or "?"
    score = iteration.get("health_score")
    action = iteration.get("action")
    stops = iteration.get("diagnosis", {}).get("stop_conditions", [])
    stop_text = f"；STOP={','.join(stops)}" if stops else ""
    new_sid = iteration.get("new_session_id")
    new_text = f"；新 session={new_sid}" if new_sid else ""
    base = f"- {mode_label} {sid}: episode {episode}/{total}，健康分 {score}，动作 {action}{stop_text}{new_text}"
    # Append narrative summary if available
    narrative = iteration.get("narrative") or {}
    summary = narrative.get("summary", "")
    hypothesis = narrative.get("hypothesis", "")
    problems = narrative.get("problems") or []
    changes = narrative.get("changes") or []
    cross = narrative.get("cross_session_note", "")
    root_cause = iteration.get("diagnosis", {}).get("root_cause_analysis") or {}
    parts = [base]
    if problems:
        parts.append(f"  📋 问题: {'; '.join(problems)}")
    if isinstance(root_cause, dict) and root_cause.get("confirmed_policy_collapse"):
        causes = root_cause.get("root_causes") or []
        evidence = root_cause.get("evidence") or []
        if causes:
            parts.append(f"  🧠 根因: {', '.join(str(c) for c in causes)}")
        if evidence:
            parts.append(f"  🔎 证据: {'; '.join(str(item) for item in evidence[:2])}")
    if changes:
        parts.append(f"  🔧 调整: {'; '.join(changes)}")
    if hypothesis and hypothesis != "无":
        parts.append(f"  💡 假设: {hypothesis}")
    if cross and cross != "首次迭代，无历史对比":
        parts.append(f"  📊 {cross}")
    cleanup_result = iteration.get("api_results", {}).get("cleanup_result")
    if isinstance(cleanup_result, dict):
        if cleanup_result.get("success"):
            removed_count = len(cleanup_result.get("files") or [])
            parts.append(f"  🧹 已清理旧 session，删除 {removed_count} 个文件/目录")
        elif cleanup_result.get("skipped"):
            parts.append(f"  🧹 旧 session 未清理: {cleanup_result.get('reason')}")
        elif cleanup_result.get("error"):
            parts.append(f"  🧹 旧 session 清理失败: {cleanup_result.get('error')}")
    return "\n".join(parts)


def run(args: argparse.Namespace) -> int:
    # --- Rollback mode: print last good config and exit ---
    if args.rollback:
        snap = get_rollback_config(args.rollback)
        if snap:
            print(json.dumps(snap, indent=2, ensure_ascii=False))
        else:
            print(f"❌ 未找到 {args.rollback} 的历史配置快照")
        return 0

    # --- History mode: print iteration history summary ---
    if args.history:
        if not HISTORY_FILE.exists():
            print("📭 无迭代历史记录")
            return 0
        try:
            hist = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"❌ 读取历史失败: {exc}")
            return 1
        for label, key in [("单股 RL", "single_rl"), ("Portfolio", "portfolio")]:
            iters = hist.get(key, {}).get("iterations", [])
            if not iters:
                print(f"\n{label}: 无记录")
                continue
            print(f"\n{'='*60}")
            print(f"{label} 迭代历史 ({len(iters)} 条记录)")
            print(f"{'='*60}")
            for i, it in enumerate(iters):
                ts = it.get("timestamp", "?")
                sid = it.get("session_id", "?")[:12]
                ep = it.get("episode", "?")
                total = it.get("total_episodes") or "?"
                best = it.get("best_reward")
                best_str = f"{best:.1f}" if isinstance(best, (int, float)) else "N/A"
                score = it.get("health_score", "?")
                act = it.get("action", "?")
                adj = it.get("adjustments", {})
                adj_str = f" | 调参: {json.dumps(adj, ensure_ascii=False)}" if adj else ""
                new_sid = it.get("new_session_id")
                new_str = f" → {new_sid[:12]}" if new_sid else ""
                summary = it.get("backtest_summary") or {}
                perf_str = ""
                if summary:
                    tr = summary.get("total_return")
                    dd = summary.get("max_drawdown")
                    if tr is not None:
                        perf_str = f" | return={tr:.1%}"
                    if dd is not None:
                        perf_str += f" dd={dd:.1%}"
                print(f"  [{i+1}] {ts} | {sid} ep={ep}/{total} best={best_str} 健康={score} {act}{adj_str}{new_str}{perf_str}")
        return 0

    if not acquire_lock():
        return 0

    try:
        history = load_history()
        api_available, api_error = check_api_available()
        api_unreachable = not api_available

        single_sessions = collect_single_rl(args.session_id)
        portfolio_sessions = collect_portfolio(args.session_id)

        all_sessions = single_sessions + portfolio_sessions

        # --- Recovery layer: check for dead/completed sessions ---
        recovery_log: List[str] = []

        if not single_sessions:
            dead = _find_latest_session(SINGLE_STATE_DIR)
            if dead and str(dead.get("status", "")) in ("failed", "completed"):
                diag = diagnose_dead_session(dead, "single")
                recovery_log.append(
                    f"单股 RL 无活跃session — 最近 {dead.get('session_id','?')} "
                    f"状态={dead.get('status')} 进度={diag['progress_pct']}% — {diag['reason']}"
                )
                if diag["action"] != "SKIP":
                    restart_result = execute_restart(dead, diag, "single", api_available=api_available)
                    if restart_result.get("success"):
                        recovery_log.append(
                            f"  ✅ 已启动新单股训练: {restart_result['new_session_id']}"
                        )
                        cleanup_result = restart_result.get("cleanup_result")
                        if isinstance(cleanup_result, dict):
                            if cleanup_result.get("success"):
                                recovery_log.append("  🧹 已清理被替换的旧单股 session")
                            elif cleanup_result.get("skipped"):
                                recovery_log.append(
                                    f"  🧹 旧单股 session 未清理: {cleanup_result.get('reason')}"
                                )
                            elif cleanup_result.get("error"):
                                recovery_log.append(
                                    f"  🧹 旧单股 session 清理失败: {cleanup_result.get('error')}"
                                )
                        # Re-collect to include the new session
                        single_sessions = collect_single_rl(args.session_id)
                    else:
                        recovery_log.append(
                            f"  ❌ 启动失败: {restart_result.get('error', 'unknown')}"
                        )

        if not portfolio_sessions:
            dead = _find_latest_session(PORTFOLIO_STATE_DIR, prefix="portfolio_")
            if dead and str(dead.get("status", "")) in ("failed", "completed"):
                diag = diagnose_dead_session(dead, "portfolio")
                recovery_log.append(
                    f"Portfolio 无活跃session — 最近 {dead.get('session_id','?')} "
                    f"状态={dead.get('status')} 进度={diag['progress_pct']}% — {diag['reason']}"
                )
                if diag["action"] != "SKIP":
                    restart_result = execute_restart(dead, diag, "portfolio", api_available=api_available)
                    if restart_result.get("success"):
                        recovery_log.append(
                            f"  ✅ 已启动新Portfolio训练: {restart_result['new_session_id']}"
                        )
                        cleanup_result = restart_result.get("cleanup_result")
                        if isinstance(cleanup_result, dict):
                            if cleanup_result.get("success"):
                                recovery_log.append("  🧹 已清理被替换的旧 Portfolio session")
                            elif cleanup_result.get("skipped"):
                                recovery_log.append(
                                    f"  🧹 旧 Portfolio session 未清理: {cleanup_result.get('reason')}"
                                )
                            elif cleanup_result.get("error"):
                                recovery_log.append(
                                    f"  🧹 旧 Portfolio session 清理失败: {cleanup_result.get('error')}"
                                )
                        portfolio_sessions = collect_portfolio(args.session_id)
                    else:
                        recovery_log.append(
                            f"  ❌ 启动失败: {restart_result.get('error', 'unknown')}"
                        )

        # Re-check after recovery attempts
        all_sessions = single_sessions + portfolio_sessions
        if not all_sessions:
            print("📭 当前无活跃训练 session")
            if api_unreachable:
                print("⚠️ API不可达，行动阶段已跳过")
            if recovery_log:
                print("")
                print("🔄 恢复尝试:")
                for line in recovery_log:
                    print(f"  {line}")
            return 0

        if api_unreachable:
            log(f"⚠️ API 不可达: {api_error}")

        new_iterations: Dict[str, List[Dict[str, Any]]] = {"single_rl": [], "portfolio": []}

        for session in single_sessions:
            iterations = history["single_rl"]["iterations"]
            diagnosis = diagnose(session, session.get("backtest"), iterations, mode="single")
            action = decide(diagnosis, session)
            api_results = execute_action(
                action,
                session,
                diagnosis,
                mode="single",
                no_act=args.no_act,
                api_available=api_available,
            )
            iteration = build_iteration(session, diagnosis, action, api_results, mode="single",
                                        history_iterations=iterations)
            iterations.append(iteration)
            new_iterations["single_rl"].append(iteration)

        for session in portfolio_sessions:
            iterations = history["portfolio"]["iterations"]
            diagnosis = diagnose(session, session.get("backtest"), iterations, mode="portfolio")
            action = decide(diagnosis, session)
            api_results = execute_action(
                action,
                session,
                diagnosis,
                mode="portfolio",
                no_act=args.no_act,
                api_available=api_available,
            )
            iteration = build_iteration(session, diagnosis, action, api_results, mode="portfolio",
                                        history_iterations=iterations)
            iterations.append(iteration)
            new_iterations["portfolio"].append(iteration)

        atomic_write_history(history)

        print("RL 迭代编排报告")
        print(f"时间: {now_iso()}")
        if args.no_act:
            print("模式: --no-act，仅采集诊断，不执行行动")
        if api_unreachable:
            print("⚠️ API不可达，行动阶段已跳过")
        print(f"历史文件: {HISTORY_FILE}")
        print("")

        if recovery_log:
            print("")
            print("🔄 恢复操作:")
            for line in recovery_log:
                print(f"  {line}")

        for iteration in new_iterations["single_rl"]:
            print(render_session_line(iteration, "单股"))
            warnings = iteration.get("diagnosis", {}).get("warnings", [])
            if warnings:
                print(f"  告警: {'；'.join(warnings[:3])}")
        for iteration in new_iterations["portfolio"]:
            print(render_session_line(iteration, "组合"))
            warnings = iteration.get("diagnosis", {}).get("warnings", [])
            if warnings:
                print(f"  告警: {'；'.join(warnings[:3])}")

        return 0
    finally:
        release_lock()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL 训练迭代编排器")
    parser.add_argument("--no-act", action="store_true", help="只采集诊断，不执行停止/重启动作")
    parser.add_argument("--session-id", help="只检查特定 session")
    parser.add_argument("--rollback", choices=["single", "portfolio"], metavar="MODE",
                        help="回退到上一轮已知良好的配置并打印 JSON（single/portfolio）")
    parser.add_argument("--history", action="store_true", help="打印完整迭代历史摘要")
    return parser.parse_args()


def main() -> None:
    raise SystemExit(run(parse_args()))


if __name__ == "__main__":
    main()
