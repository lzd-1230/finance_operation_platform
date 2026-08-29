"""
Benchmark 管理器 — 编排多场景回测并聚合统计。

每个 benchmark run 包含多个场景（不同股票/时间段），
每个场景复用现有 backtest 路径。LLM benchmark 保持原实现；
PPO benchmark 复用 /api/backtest/run-range 的 SingleStockDayEnv 路径。
"""

import asyncio
import math
import os
import sys
import time
import uuid
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, List, Dict, Any

# 确保后端根目录在 sys.path 中
_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from benchmark.storage import save_run, load_run, list_runs


@dataclass
class ScenarioResult:
    """单个场景的回测结果。"""
    name: str
    stock_code: str
    start_date: str
    end_date: str
    regime: Optional[str] = None
    purpose: Optional[str] = None
    status: str = "pending"
    error: Optional[str] = None
    # 收益指标
    total_return: Optional[float] = None
    baseline_return: Optional[float] = None
    annualized_return: Optional[float] = None
    excess_return: Optional[float] = None
    # 风控指标
    max_drawdown: Optional[float] = None
    # 信号质量
    win_rate: Optional[float] = None
    profit_loss_ratio: Optional[float] = None
    trade_frequency: Optional[float] = None
    total_trades: int = 0
    buy_intent_pct: Optional[float] = None
    sell_intent_pct: Optional[float] = None
    hold_intent_pct: Optional[float] = None
    exposure_pct: Optional[float] = None
    fullish_pct: Optional[float] = None
    invalid_intent_pct: Optional[float] = None
    # Return prediction head
    return_pred_prob_mean: Optional[float] = None
    return_pred_positive_rate: Optional[float] = None
    return_pred_precision: Optional[float] = None
    return_pred_recall: Optional[float] = None
    return_pred_f1: Optional[float] = None
    return_pred_false_positive_rate: Optional[float] = None
    # LLM 专属
    parse_success_rate: Optional[float] = None
    avg_response_time_ms: Optional[float] = None
    token_usage: Optional[int] = None


def _to_dict(obj) -> dict:
    """递归转换 dataclass 为 dict。"""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_dict(v) for k, v in asdict(obj).items()}
    return obj


def _run_single_scenario(
    scenario: dict,
    llm_config_dict: dict,
    system_prompt: Optional[str],
    initial_balance: float,
) -> dict:
    """
    同步执行单个 LLM 回测场景。

    复用 create_backtest_env（支持日期范围）+ run_backtest_with_env。
    """
    from core.config import LLMConfig
    from envs.backtest_env_factory import create_backtest_env
    from agents.llm_agent import LLMAgent
    from api.routes.backtest import run_backtest_with_env, RangeBacktestRequest

    stock_code = scenario["stock_code"]
    start_date = scenario.get("start_date")
    end_date = scenario.get("end_date")

    # create_backtest_env 内部处理数据加载和日期转换
    env = create_backtest_env(
        stock_code=stock_code,
        seq_length=10,
        initial_balance=initial_balance,
        dataset="raw",
        start_date=start_date,
        end_date=end_date,
    )

    # 构造 LLMConfig
    llm_cfg = LLMConfig(
        api_base_url=llm_config_dict.get("api_base_url", "https://api.openai.com/v1"),
        api_key=llm_config_dict.get("api_key", ""),
        model=llm_config_dict.get("model", "gpt-4o-mini"),
        temperature=llm_config_dict.get("temperature", 0.3),
        system_prompt=system_prompt or llm_config_dict.get("system_prompt", ""),
    )

    agent = LLMAgent(state_dim=0, llm_config=llm_cfg)

    # 构建回测请求（run_backtest_with_env 需要）
    request = RangeBacktestRequest(
        stock_code=stock_code,
        start_date=start_date,
        end_date=end_date,
        initial_balance=initial_balance,
        agent_type="llm",
        system_prompt=system_prompt,
    )

    # 从环境获取回测范围（create_backtest_env 内部已设置）
    start_idx = env.backtest_start if hasattr(env, "backtest_start") else env.seq_length
    end_idx = env.backtest_end if hasattr(env, "backtest_end") else len(env.df) - 1

    t0 = time.time()

    result = run_backtest_with_env(
        env=env,
        agent=agent,
        is_llm_agent=True,
        checkpoint_input_dim=None,
        start_idx=start_idx,
        end_idx=end_idx,
        request=request,
    )

    elapsed_ms = (time.time() - t0) * 1000

    return {
        "backtest_result": result,
        "elapsed_ms": elapsed_ms,
        "total_steps": end_idx - start_idx + 1,
    }


def _run_single_ppo_scenario(
    scenario: dict,
    model_path: str,
    defaults: dict,
) -> dict:
    """
    同步执行单个 PPO 回测场景。

    在 executor 线程中创建独立事件循环，复用 run-range 的环境/模型加载逻辑。
    """
    from api.routes.backtest import _run_range_backtest_with_env, RangeBacktestRequest

    request = RangeBacktestRequest(
        model_path=model_path,
        stock_code=scenario["stock_code"],
        start_date=scenario.get("start_date"),
        end_date=scenario.get("end_date"),
        seq_length=int(scenario.get("seq_length", defaults.get("seq_length", 60))),
        initial_balance=float(
            scenario.get("initial_balance", defaults.get("initial_balance", 100000))
        ),
        initial_stock_owned=int(
            scenario.get(
                "initial_stock_owned",
                defaults.get("initial_stock_owned", 0),
            )
        ),
        dataset=scenario.get("dataset", defaults.get("dataset", "raw")),
        deterministic=bool(defaults.get("deterministic", True)),
        agent_type="ppo",
        uncertainty_enabled=bool(defaults.get("uncertainty_enabled", False)),
    )

    t0 = time.time()
    result = asyncio.run(_run_range_backtest_with_env(None, request))
    elapsed_ms = (time.time() - t0) * 1000

    return {
        "backtest_result": result,
        "elapsed_ms": elapsed_ms,
        "total_steps": len(result.get("results", [])),
    }


def _round_pct(value: float) -> float:
    return round(float(value) * 100.0, 2)


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _extract_behavior_metrics(sr: ScenarioResult, results: List[dict]) -> None:
    """从逐日结果中提取动作意图、实际成交和持仓画像。"""
    if not results:
        sr.trade_frequency = 0.0
        return

    total = len(results)
    buy_intents = sell_intents = hold_intents = invalid_intents = 0
    trades = 0
    stock_positions = []

    for row in results:
        action = row.get("action")
        try:
            action_value = float(action)
        except Exception:
            action_value = 0.0

        if action_value > 0.05:
            buy_intents += 1
            intended_trade = True
        elif action_value < -0.05:
            sell_intents += 1
            intended_trade = True
        else:
            hold_intents += 1
            intended_trade = False

        actual_trade = row.get("action_type") in ("buy", "sell")
        if actual_trade:
            trades += 1
        elif intended_trade:
            invalid_intents += 1

        try:
            stock_positions.append(float(row.get("stock_owned") or 0.0))
        except Exception:
            stock_positions.append(0.0)

    sr.total_trades = trades
    sr.trade_frequency = round(trades / max(total, 1), 4)
    sr.buy_intent_pct = _round_pct(_safe_div(buy_intents, total))
    sr.sell_intent_pct = _round_pct(_safe_div(sell_intents, total))
    sr.hold_intent_pct = _round_pct(_safe_div(hold_intents, total))
    sr.invalid_intent_pct = _round_pct(_safe_div(invalid_intents, total))

    if stock_positions:
        max_pos = max(stock_positions)
        sr.exposure_pct = _round_pct(_safe_div(sum(1 for p in stock_positions if p > 0), total))
        if max_pos > 0:
            sr.fullish_pct = _round_pct(
                _safe_div(sum(1 for p in stock_positions if p >= max_pos * 0.95), total)
            )
        else:
            sr.fullish_pct = 0.0


def _extract_return_prediction_metrics(sr: ScenarioResult, results: List[dict]) -> None:
    """评估 large_trend_binary 方向头的基础校准/识别指标。"""
    pairs = []
    for row in results:
        preds = row.get("return_pred")
        targets = row.get("return_targets")
        masks = row.get("return_masks")
        if not preds or not targets:
            continue
        if masks and float(masks[0]) <= 0:
            continue
        try:
            prob = float(preds[0])
            target = 1 if float(targets[0]) >= 0.5 else 0
        except Exception:
            continue
        if math.isfinite(prob):
            pairs.append((prob, target))

    if not pairs:
        return

    probs = [p for p, _ in pairs]
    pred_pos = [1 if p >= 0.5 else 0 for p in probs]
    targets = [t for _, t in pairs]
    tp = sum(1 for p, t in zip(pred_pos, targets) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(pred_pos, targets) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(pred_pos, targets) if p == 0 and t == 1)
    tn = sum(1 for p, t in zip(pred_pos, targets) if p == 0 and t == 0)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    sr.return_pred_prob_mean = round(sum(probs) / len(probs), 4)
    sr.return_pred_positive_rate = round(sum(pred_pos) / len(pred_pos), 4)
    sr.return_pred_precision = round(precision, 4)
    sr.return_pred_recall = round(recall, 4)
    sr.return_pred_f1 = round(f1, 4)
    sr.return_pred_false_positive_rate = round(_safe_div(fp, fp + tn), 4)


def _extract_scenario_metrics(raw: dict, scenario: dict, total_steps: int) -> ScenarioResult:
    """从回测原始结果中提取指标。"""
    bt = raw.get("backtest_result", {})
    metrics = bt.get("metrics", {})
    results = bt.get("results", [])
    elapsed_ms = raw.get("elapsed_ms", 0)

    sr = ScenarioResult(
        name=scenario["name"],
        stock_code=scenario["stock_code"],
        start_date=scenario.get("start_date", ""),
        end_date=scenario.get("end_date", ""),
        regime=scenario.get("regime"),
        purpose=scenario.get("purpose"),
        status="completed",
    )

    # 收益指标
    sr.total_return = metrics.get("total_return")
    sr.baseline_return = metrics.get("baseline_return")
    sr.excess_return = metrics.get("excess_return")
    trading_days = metrics.get("trading_days", total_steps)
    sr.annualized_return = _calc_annualized(sr.total_return, trading_days)

    # 风控
    sr.max_drawdown = metrics.get("max_drawdown")

    # 信号质量：从 results 提取
    if results:
        _extract_behavior_metrics(sr, results)
        _extract_return_prediction_metrics(sr, results)

        # 胜率：资产增长的天数占比
        profitable = [r for r in results if r.get("asset_change", 0) > 0]
        sr.win_rate = round(len(profitable) / len(results), 4) if results else 0.0

        # 盈亏比
        gains = [r["asset_change"] for r in results if r.get("asset_change", 0) > 0]
        losses = [abs(r["asset_change"]) for r in results if r.get("asset_change", 0) < 0]
        avg_gain = sum(gains) / len(gains) if gains else 0
        avg_loss = sum(losses) / len(losses) if losses else 1
        sr.profit_loss_ratio = round(avg_gain / avg_loss, 4) if avg_loss > 0 else 0.0
    else:
        sr.win_rate = 0.0
        sr.profit_loss_ratio = 0.0
        sr.trade_frequency = 0.0

    # LLM 专属
    sr.avg_response_time_ms = round(elapsed_ms / max(total_steps, 1), 2)

    return sr


def _calc_annualized(total_return_pct, trading_days):
    """从总收益率百分比计算年化收益率。"""
    if total_return_pct is None or trading_days is None or trading_days <= 0:
        return None
    try:
        total_return = total_return_pct / 100.0
        annualized = (1 + total_return) ** (252 / trading_days) - 1
        return round(annualized * 100, 2)
    except Exception:
        return None


def _aggregate_metrics(scenario_results: List[ScenarioResult]) -> dict:
    """聚合所有场景的指标。"""
    completed = [s for s in scenario_results if s.status == "completed"]
    failed_count = sum(1 for s in scenario_results if s.status == "failed")

    def _safe_avg(attr_name):
        vals = [getattr(s, attr_name) for s in completed if getattr(s, attr_name) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _safe_max(attr_name):
        vals = [getattr(s, attr_name) for s in completed if getattr(s, attr_name) is not None]
        return max(vals) if vals else None

    def _safe_min(attr_name):
        vals = [getattr(s, attr_name) for s in completed if getattr(s, attr_name) is not None]
        return min(vals) if vals else None

    def _regime_summary():
        summary = {}
        for item in completed:
            key = item.regime or "unknown"
            bucket = summary.setdefault(key, {"count": 0, "returns": [], "excess": [], "drawdowns": []})
            bucket["count"] += 1
            if item.total_return is not None:
                bucket["returns"].append(item.total_return)
            if item.excess_return is not None:
                bucket["excess"].append(item.excess_return)
            if item.max_drawdown is not None:
                bucket["drawdowns"].append(item.max_drawdown)
        for bucket in summary.values():
            bucket["avg_return"] = round(sum(bucket["returns"]) / len(bucket["returns"]), 4) if bucket["returns"] else None
            bucket["avg_excess"] = round(sum(bucket["excess"]) / len(bucket["excess"]), 4) if bucket["excess"] else None
            bucket["worst_drawdown"] = max(bucket["drawdowns"]) if bucket["drawdowns"] else None
            bucket.pop("returns", None)
            bucket.pop("excess", None)
            bucket.pop("drawdowns", None)
        return summary

    def _quality_flags():
        flags = []
        for item in completed:
            if item.regime and "down" in item.regime and item.excess_return is not None and item.excess_return < -5:
                flags.append(f"{item.name}: 下跌段跑输买入持有 {abs(item.excess_return):.2f}pct")
            if item.regime and "range" in item.regime and item.excess_return is not None and item.excess_return < 0 and (item.trade_frequency or 0) > 0.25:
                flags.append(f"{item.name}: 震荡段高交易频率且负超额")
            if (item.buy_intent_pct or 0) >= 95 and (item.invalid_intent_pct or 0) >= 50:
                flags.append(f"{item.name}: BUY 意图单边化且大量无效动作")
            if (item.sell_intent_pct or 0) >= 95 and (item.invalid_intent_pct or 0) >= 50:
                flags.append(f"{item.name}: SELL 意图单边化且大量无效动作")
        return flags

    return {
        "scenario_count": len(scenario_results),
        "completed_count": len(completed),
        "failed_count": failed_count,
        # 收益
        "avg_total_return": _safe_avg("total_return"),
        "avg_baseline_return": _safe_avg("baseline_return"),
        "avg_annualized_return": _safe_avg("annualized_return"),
        "avg_excess_return": _safe_avg("excess_return"),
        # 风控
        "avg_max_drawdown": _safe_avg("max_drawdown"),
        "worst_max_drawdown": _safe_max("max_drawdown"),
        # 信号质量
        "avg_win_rate": _safe_avg("win_rate"),
        "avg_profit_loss_ratio": _safe_avg("profit_loss_ratio"),
        "avg_trade_frequency": _safe_avg("trade_frequency"),
        "avg_invalid_intent_pct": _safe_avg("invalid_intent_pct"),
        "avg_fullish_pct": _safe_avg("fullish_pct"),
        "min_return_pred_f1": _safe_min("return_pred_f1"),
        "regime_summary": _regime_summary(),
        "quality_flags": _quality_flags(),
        # LLM 专属
        "avg_response_time_ms": _safe_avg("avg_response_time_ms"),
    }


class BenchmarkManager:
    """管理 benchmark run 的生命周期。"""

    def __init__(self):
        self._running_tasks: Dict[str, asyncio.Task] = {}

    def create_run(self, params: dict) -> dict:
        """创建 benchmark run 并返回初始状态。"""
        run_id = uuid.uuid4().hex[:8]
        now = time.time()

        run_data = {
            "run_id": run_id,
            "name": params.get("name", f"benchmark-{run_id}"),
            "description": params.get("description", ""),
            "status": "pending",
            "created_at": now,
            "updated_at": now,
            "config": {
                "agent_type": params.get("agent_type", "llm"),
                "model_path": params.get("model_path"),
                "runtime_defaults": params.get("runtime_defaults", {}),
                "llm_profile_id": params.get("llm_profile_id"),
                "llm_model": params.get("llm_model", "gpt-4o-mini"),
                "llm_api_base": params.get("llm_api_base"),
                "system_prompt": params.get("system_prompt"),
            },
            "scenarios": params.get("scenarios", []),
            "results": [],
            "aggregated": None,
            "error": None,
        }

        save_run(run_data)
        return run_data

    def start_run(self, run_id: str) -> None:
        """异步启动 benchmark run。"""
        loop = asyncio.get_event_loop()
        task = loop.create_task(self._execute_run(run_id))
        self._running_tasks[run_id] = task

    async def _execute_run(self, run_id: str) -> None:
        """执行所有场景并聚合结果。"""
        run_data = load_run(run_id)
        if not run_data:
            return

        # 更新状态为 running
        run_data["status"] = "running"
        run_data["updated_at"] = time.time()
        save_run(run_data)

        config = run_data.get("config", {})
        agent_type = str(config.get("agent_type") or "llm").lower()
        llm_config = self._resolve_llm_config(config) if agent_type == "llm" else {}
        system_prompt = config.get("system_prompt")
        model_path = config.get("model_path")
        runtime_defaults = config.get("runtime_defaults") or {}
        scenarios = run_data.get("scenarios", [])

        scenario_results: List[ScenarioResult] = []

        for i, scenario in enumerate(scenarios):
            sr = ScenarioResult(
                name=scenario.get("name", f"场景{i + 1}"),
                stock_code=scenario["stock_code"],
                start_date=scenario.get("start_date", ""),
                end_date=scenario.get("end_date", ""),
                status="running",
            )

            # 更新当前进度
            run_data["current_scenario"] = i
            run_data["current_scenario_name"] = sr.name
            run_data["updated_at"] = time.time()
            save_run(run_data)

            try:
                if agent_type == "ppo":
                    if not model_path:
                        raise ValueError("PPO benchmark requires model_path")
                    raw = await asyncio.get_event_loop().run_in_executor(
                        None,
                        _run_single_ppo_scenario,
                        scenario,
                        model_path,
                        runtime_defaults,
                    )
                else:
                    # 在线程池中同步执行（LLM 回测是同步的）
                    raw = await asyncio.get_event_loop().run_in_executor(
                        None,
                        _run_single_scenario,
                        scenario,
                        llm_config,
                        system_prompt,
                        scenario.get("initial_balance", 100000),
                    )
                sr = _extract_scenario_metrics(raw, scenario, raw.get("total_steps", 0))
            except Exception as e:
                sr.status = "failed"
                sr.error = str(e)
                print(f"[Benchmark] 场景 {sr.name} 失败: {e}\n{traceback.format_exc()}")

            scenario_results.append(sr)

            # 每跑完一个场景就保存进度
            run_data["results"] = [_to_dict(r) for r in scenario_results]
            run_data["updated_at"] = time.time()
            save_run(run_data)

        # 聚合
        run_data["aggregated"] = _aggregate_metrics(scenario_results)
        run_data["status"] = "completed" if all(s.status == "completed" for s in scenario_results) else "failed"
        run_data["completed_at"] = time.time()
        run_data["updated_at"] = time.time()
        run_data.pop("current_scenario", None)
        run_data.pop("current_scenario_name", None)
        save_run(run_data)

        # 清理任务引用
        self._running_tasks.pop(run_id, None)

    def _resolve_llm_config(self, config: dict) -> dict:
        """解析 LLM 配置，复用 llm_config 模块的 profile 系统。"""
        from api.routes.llm_config import get_llm_config_dict

        profile_id = config.get("llm_profile_id")
        result = get_llm_config_dict(profile_id=profile_id)

        # 允许 benchmark 级别覆盖 model 和 api_base
        if config.get("llm_model"):
            result["model"] = config["llm_model"]
        if config.get("llm_api_base"):
            result["api_base_url"] = config["llm_api_base"]

        return result

    def get_run(self, run_id: str) -> Optional[dict]:
        return load_run(run_id)

    def list_runs(self) -> List[dict]:
        return list_runs()

    def is_running(self, run_id: str) -> bool:
        task = self._running_tasks.get(run_id)
        return task is not None and not task.done()


# 单例
_manager: Optional[BenchmarkManager] = None


def get_benchmark_manager() -> BenchmarkManager:
    global _manager
    if _manager is None:
        _manager = BenchmarkManager()
    return _manager
