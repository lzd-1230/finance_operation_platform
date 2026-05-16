#!/usr/bin/env python3
"""
Portfolio 训练监控 + 回测 + 异常检测
定时检查训练进度，对新 checkpoint 做快速回测，检测异常行为并汇报。

用法:
  python scripts/portfolio_monitor.py [--session-id SID] [--backtest]

输出到 stdout (JSON)，供 cron job 的 Hermes prompt 消费。
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

# 确保后端目录在 path 中
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIR = BACKEND_DIR / "portfolio_state"
MODEL_DIR = BACKEND_DIR / "model" / "portfolio"


def find_active_sessions():
    """查找所有正在运行的 portfolio 训练 session"""
    active = []
    if not STATE_DIR.exists():
        return active
    for f in STATE_DIR.glob("*.json"):
        try:
            with open(f) as fp:
                state = json.load(fp)
            if state.get("status") == "running":
                active.append(state)
        except Exception:
            pass
    return active


def get_session_info(session_id):
    """获取 session 状态信息"""
    state_file = STATE_DIR / f"{session_id}.json"
    if not state_file.exists():
        return None
    with open(state_file) as f:
        return json.load(f)


def load_model_for_backtest(checkpoint_path, state_dim=37, seq_length=10, max_stocks=3):
    """加载模型用于回测"""
    from portfolio.networks import PortfolioActorCritic

    model = PortfolioActorCritic(
        state_dim=state_dim,
        seq_length=seq_length,
        action_dim=max_stocks,
        max_stocks=max_stocks,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # 处理不同 checkpoint 格式
    if isinstance(ckpt, dict):
        if "policy_state_dict" in ckpt:
            state_dict = ckpt["policy_state_dict"]
        elif "backbone" in ckpt:
            state_dict = ckpt
        else:
            state_dict = ckpt
    else:
        return None

    try:
        model.load_state_dict(state_dict, strict=False)
    except Exception:
        # 逐模块加载
        for key_prefix in ["backbone", "cross_attention", "actor_weight_head",
                           "critic_value_head", "cash_logit"]:
            if key_prefix in state_dict:
                try:
                    sub_dict = state_dict[key_prefix]
                    getattr(model, key_prefix).load_state_dict(sub_dict, strict=False)
                except Exception:
                    pass

    model.eval()
    return model


def run_quick_backtest(model, stock_codes, initial_cash=1000000.0, device="cpu"):
    """
    快速回测: 用历史数据跑一遍，记录每步的权重分配和收益。
    不走 env，直接用 DataManager + 模型推理。
    """
    import pandas as pd

    # 直接读 CSV（避免 DataManager 缓存机制）
    data_dir = BACKEND_DIR / "database" / "stockData"

    stock_data = {}
    for code in stock_codes:
        try:
            csv_path = data_dir / f"{code}.csv"
            if csv_path.exists():
                data = pd.read_csv(csv_path)
                if len(data) > 20:
                    stock_data[code] = data
        except Exception as e:
            print(f"  ⚠️ 加载 {code} 数据失败: {e}", file=sys.stderr)

    if len(stock_data) < len(stock_codes):
        print(f"  ⚠️ 只加载了 {len(stock_data)}/{len(stock_codes)} 只股票数据", file=sys.stderr)
        if len(stock_data) == 0:
            return None

    # 对齐日期（用中文列名 '日期' 或英文 'date'）
    date_col = '日期' if '日期' in list(stock_data.values())[0].columns else 'date'
    all_dates = None
    for code, data in stock_data.items():
        dates = set(data[date_col].tolist()) if hasattr(data[date_col], "tolist") else set(data[date_col].values)
        if all_dates is None:
            all_dates = dates
        else:
            all_dates = all_dates & dates

    if not all_dates:
        return None

    sorted_dates = sorted(all_dates)
    # 至少需要 seq_length + 1 天
    seq_length = 10
    if len(sorted_dates) < seq_length + 1:
        return None

    # 特征列（排除日期/代码列，只保留数值列）
    close_col = '收盘' if '收盘' in list(stock_data.values())[0].columns else 'close'
    first_df = list(stock_data.values())[0]
    feature_cols = [c for c in first_df.columns
                    if c not in [date_col, '股票代码', 'code', 'date', '日期']
                    and first_df[c].dtype in [np.float32, np.float64, np.int32, np.int64, float, int]]

    active_codes = list(stock_data.keys())
    num_stocks = len(active_codes)

    # 运行回测
    portfolio_value = initial_cash
    cash = initial_cash
    positions = {code: 0.0 for code in active_codes}

    results = {
        "steps": [],
        "total_return": 0.0,
        "max_drawdown": 0.0,
        "concentration_hhi": [],
        "cash_ratios": [],
        "stock_weights_history": [],
    }

    peak_value = initial_cash
    max_dd = 0.0

    model = model.to(device)

    with torch.no_grad():
        for step_idx in range(seq_length, len(sorted_dates) - 1):
            current_date = sorted_dates[step_idx]
            next_date = sorted_dates[step_idx + 1]

            # 构建状态: (1, N, seq_len, features)
            states = []
            valid = True
            for code in active_codes:
                data = stock_data[code]
                # 找到当前日期及之前 seq_length 天的数据
                date_vals = data[date_col].values if hasattr(data[date_col], "values") else data[date_col].tolist()
                mask = [d <= current_date for d in date_vals]
                masked_data = data[mask].tail(seq_length)

                if len(masked_data) < seq_length:
                    valid = False
                    break

                features = masked_data[feature_cols].values[-seq_length:].astype(np.float32)
                # 简单填充 NaN
                features = np.nan_to_num(features, nan=0.0)
                states.append(features)

            if not valid:
                continue

            state_tensor = torch.FloatTensor(np.array(states)).unsqueeze(0).to(device)  # (1, N, T, F)

            try:
                actor_logits, critic_values, cash_logits, _ = model(state_tensor)
            except Exception:
                continue

            # 合并股票 logits + 现金 logit
            weight_logits = torch.cat([actor_logits, cash_logits], dim=-1)  # (1, N+1)
            weights = F.softmax(weight_logits, dim=-1).squeeze(0).cpu().numpy()  # (N+1,)

            stock_weights = weights[:num_stocks]
            cash_weight = weights[num_stocks]
            total_stock_weight = stock_weights.sum()

            # 获取次日价格
            next_prices = {}
            for i, code in enumerate(active_codes):
                data = stock_data[code]
                date_vals = data[date_col].values if hasattr(data[date_col], "values") else data[date_col].tolist()
                next_mask = [d == next_date for d in date_vals]
                next_data = data[next_mask]
                if len(next_data) > 0:
                    next_prices[code] = float(next_data[close_col].values[0])

            if len(next_prices) < num_stocks:
                continue

            # 计算组合价值
            total_value = cash
            for code in active_codes:
                if positions[code] > 0 and code in next_prices:
                    total_value += positions[code] * next_prices[code]

            # 按 target weights 调仓（简化，忽略交易成本）
            target_cash = total_value * cash_weight
            cash = target_cash
            for i, code in enumerate(active_codes):
                if code in next_prices and next_prices[code] > 0:
                    target_stock_value = total_value * stock_weights[i]
                    positions[code] = target_stock_value / next_prices[code]

            # 重新计算总值
            portfolio_value = cash
            for code in active_codes:
                if positions[code] > 0 and code in next_prices:
                    portfolio_value += positions[code] * next_prices[code]

            # HHI
            hhi = float(np.sum(stock_weights ** 2))

            # 记录
            peak_value = max(peak_value, portfolio_value)
            drawdown = (peak_value - portfolio_value) / peak_value
            max_dd = max(max_dd, drawdown)

            results["concentration_hhi"].append(hhi)
            results["cash_ratios"].append(float(cash_weight))
            results["stock_weights_history"].append({
                "step": step_idx - seq_length,
                "date": str(current_date),
                "weights": {active_codes[i]: float(stock_weights[i]) for i in range(num_stocks)},
                "cash": float(cash_weight),
                "portfolio_value": portfolio_value,
                "drawdown": float(drawdown),
            })

    # 最终统计
    total_return = (portfolio_value - initial_cash) / initial_cash
    results["total_return"] = float(total_return)
    results["max_drawdown"] = float(max_dd)
    results["final_value"] = float(portfolio_value)
    results["num_steps"] = len(results["stock_weights_history"])

    if results["concentration_hhi"]:
        results["avg_hhi"] = float(np.mean(results["concentration_hhi"]))
        results["max_hhi"] = float(np.max(results["concentration_hhi"]))
        results["min_cash_ratio"] = float(np.min(results["cash_ratios"]))
        results["avg_cash_ratio"] = float(np.mean(results["cash_ratios"]))
    else:
        results["avg_hhi"] = 0
        results["max_hhi"] = 0

    # 采样关键步骤的权重
    if results["stock_weights_history"]:
        n = len(results["stock_weights_history"])
        sample_indices = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        results["sample_steps"] = [results["stock_weights_history"][i] for i in sample_indices if i < n]

    return results


def detect_anomalies(backtest_results, session_info):
    """检测异常行为"""
    anomalies = []

    if backtest_results is None:
        return [{"level": "ERROR", "type": "backtest_failed", "message": "回测无法执行"}]

    avg_hhi = backtest_results.get("avg_hhi", 0)
    max_hhi = backtest_results.get("max_hhi", 0)
    avg_cash = backtest_results.get("avg_cash_ratio", 0)
    min_cash = backtest_results.get("min_cash_ratio", 0)
    total_return = backtest_results.get("total_return", 0)
    max_dd = backtest_results.get("max_drawdown", 0)

    n_stocks = len(backtest_results.get("sample_steps", [{}])[0].get("weights", {}))
    min_hhi = 1.0 / max(n_stocks, 1)

    # 1. 极端集中度（HHI > 0.8 表示几乎全仓一只）
    if max_hhi > 0.8:
        anomalies.append({
            "level": "CRITICAL",
            "type": "concentration_collapse",
            "message": f"策略坍缩！最大HHI={max_hhi:.3f}（理想值≈{min_hhi:.3f}），模型全仓单一资产",
            "value": max_hhi,
        })

    # 2. 现金比例极端
    if min_cash < 0.01:
        anomalies.append({
            "level": "WARNING",
            "type": "zero_cash",
            "message": f"现金比例最低仅{min_cash:.1%}，模型几乎不留现金",
            "value": min_cash,
        })

    if avg_cash > 0.9:
        anomalies.append({
            "level": "WARNING",
            "type": "excessive_cash",
            "message": f"平均现金比例{avg_cash:.1%}，模型几乎不投资",
            "value": avg_cash,
        })

    # 3. 收益极端
    if total_return < -0.3:
        anomalies.append({
            "level": "CRITICAL",
            "type": "huge_loss",
            "message": f"回测亏损{total_return:.1%}，严重跑输基准",
            "value": total_return,
        })

    # 4. 最大回撤
    if max_dd > 0.4:
        anomalies.append({
            "level": "WARNING",
            "type": "large_drawdown",
            "message": f"最大回撤{max_dd:.1%}，风险控制可能失效",
            "value": max_dd,
        })

    # 5. 权重完全不动（死策略）
    sample_steps = backtest_results.get("sample_steps", [])
    if len(sample_steps) >= 3:
        first_w = list(sample_steps[0].get("weights", {}).values())
        mid_w = list(sample_steps[len(sample_steps)//2].get("weights", {}).values())
        last_w = list(sample_steps[-1].get("weights", {}).values())
        if first_w and mid_w and last_w:
            var_first_mid = np.mean(np.abs(np.array(first_w) - np.array(mid_w)))
            var_mid_last = np.mean(np.abs(np.array(mid_w) - np.array(last_w)))
            if var_first_mid < 0.01 and var_mid_last < 0.01:
                anomalies.append({
                    "level": "WARNING",
                    "type": "static_policy",
                    "message": f"策略完全静止！权重变化<0.01，模型未学到动态调整",
                    "value": float(max(var_first_mid, var_mid_last)),
                })

    return anomalies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", help="指定 session ID，默认自动检测")
    parser.add_argument("--backtest", action="store_true", help="执行回测（默认只检查状态）")
    parser.add_argument("--output", default="stdout", help="输出路径（stdout 或文件路径）")
    args = parser.parse_args()

    output = {
        "timestamp": datetime.now().isoformat(),
        "sessions": [],
    }

    if args.session_id:
        sessions = [get_session_info(args.session_id)]
        if sessions[0] is None:
            print(json.dumps({"error": f"Session {args.session_id} not found"}))
            return
    else:
        sessions = find_active_sessions()

    if not sessions:
        output["message"] = "没有正在运行的 portfolio 训练 session"
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    for state in sessions:
        sid = state.get("session_id", "unknown")
        episode = state.get("episode", 0)
        total = state.get("total_episodes", 0)
        progress = f"{episode}/{total} ({episode/total*100:.1f}%)" if total > 0 else "N/A"

        session_report = {
            "session_id": sid,
            "status": state.get("status"),
            "episode": episode,
            "total_episodes": total,
            "progress": progress,
            "best_reward": state.get("best_reward", 0),
            "current_reward": state.get("current_reward", 0),
            "curriculum_phase": state.get("curriculum_phase"),
            "portfolio_value": state.get("portfolio_value", 0),
            "cash_ratio": state.get("cash_ratio", 0),
        }

        # 查找 best model checkpoint
        best_ckpt = STATE_DIR / f"{sid}_best.pt"
        checkpoint_ckpt = STATE_DIR / f"{sid}_checkpoint.pth"

        ckpt_path = None
        ckpt_mtime = 0
        for p in [best_ckpt, checkpoint_ckpt]:
            if p.exists():
                mt = os.path.getmtime(p)
                if mt > ckpt_mtime:
                    ckpt_path = str(p)
                    ckpt_mtime = mt

        session_report["checkpoint"] = ckpt_path
        session_report["checkpoint_age_seconds"] = time.time() - ckpt_mtime if ckpt_mtime > 0 else None

        if args.backtest and ckpt_path:
            print(f"  📊 回测 {sid} checkpoint...", file=sys.stderr)

            # 从 state 获取股票池
            stock_pool = state.get("config", {}).get("stock_pool", [])
            if not stock_pool:
                stock_pool = state.get("stock_pool", [])

            stock_codes = [s["code"] if isinstance(s, dict) else s for s in stock_pool]
            if not stock_codes:
                stock_codes = ["601919", "518880", "513130"]  # 默认

            try:
                model = load_model_for_backtest(ckpt_path, max_stocks=len(stock_codes))
                if model is not None:
                    bt_results = run_quick_backtest(model, stock_codes)
                    anomalies = detect_anomalies(bt_results, state)

                    session_report["backtest"] = bt_results
                    session_report["anomalies"] = anomalies
                    session_report["anomaly_count"] = len(anomalies)
                    session_report["has_critical"] = any(a["level"] == "CRITICAL" for a in anomalies)

                    if bt_results:
                        print(f"  ✅ 回测完成: {bt_results['num_steps']}步, "
                              f"收益={bt_results['total_return']:.2%}, "
                              f"HHI均值={bt_results.get('avg_hhi', 0):.3f}, "
                              f"现金均值={bt_results.get('avg_cash_ratio', 0):.1%}",
                              file=sys.stderr)
                else:
                    session_report["backtest_error"] = "模型加载失败"
            except Exception as e:
                session_report["backtest_error"] = str(e)
                print(f"  ❌ 回测失败: {e}", file=sys.stderr)

        output["sessions"].append(session_report)

    # 输出
    text = json.dumps(output, ensure_ascii=False, indent=2, default=str)
    if args.output == "stdout":
        print(text)
    else:
        with open(args.output, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
