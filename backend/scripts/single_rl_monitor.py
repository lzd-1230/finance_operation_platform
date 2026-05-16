#!/usr/bin/env python3
"""
单股 RL 训练监控 + 回测 + 异常检测
定时检查训练进度，对 checkpoint 做快速回测，检测异常行为并汇报。

用法:
  python scripts/single_rl_monitor.py [--session-id SID] [--backtest]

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

STATE_DIR = BACKEND_DIR / "training_state"
DATA_DIR = BACKEND_DIR / "database" / "stockData"


def find_active_sessions():
    """查找所有正在运行的单股训练 session"""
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


def get_latest_checkpoint(session_id):
    """获取 session 最新的 checkpoint 路径"""
    # 训练进程保存的 checkpoint
    ckpt_path = STATE_DIR / f"{session_id}_checkpoint.pth"
    if ckpt_path.exists():
        return str(ckpt_path)
    # stage1 checkpoint
    stage1_path = STATE_DIR / f"{session_id}_stage1_checkpoint.pth"
    if stage1_path.exists():
        return str(stage1_path)
    return None


def load_agent_from_checkpoint(checkpoint_path, device="cpu"):
    """从 checkpoint 加载 PPOAgent（用于回测）"""
    from core.config import TrainingConfig, ModelConfig
    from agents.ppo import PPOAgent

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        return None, None

    model_config = ckpt.get("model_config", {})
    total_steps = ckpt.get("total_steps", 0)

    # 从 checkpoint 推断模型配置
    is_separate = model_config.get("separate_actor_critic", False)
    continuous = model_config.get("continuous", True)
    input_dim = model_config.get("input_dim", 35)
    seq_len = model_config.get("seq_len", 10)
    feature_names = model_config.get("feature_names", None)

    # state_dim = seq_len * input_dim (iTransformer 输入是 2D: seq_len x features)
    # 但 PPOAgent 的 state_dim 应该是 observation_space.shape[1]
    # 对于 iTransformer，env 返回的 state shape 是 (seq_len, features)
    # PPOAgent state_dim = features 的数量 (因为 env 的 observation_space.shape[1])
    state_dim = input_dim

    # 构建 ModelConfig
    mc = ModelConfig()
    mc.architecture = model_config.get("architecture", "itransformer")
    mc.hidden_dim = model_config.get("hidden_dim", 256)
    mc.dropout = model_config.get("dropout", 0.2)
    mc.separate_actor_critic = is_separate
    mc.seq_len = seq_len
    mc.feature_names = feature_names
    if hasattr(mc, 'continuous'):
        mc.continuous = continuous

    tc = TrainingConfig()

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=1,
        training_config=tc,
        model_config=mc,
        device=torch.device(device),
        continuous=continuous,
    )

    # 加载权重
    agent.load(checkpoint_path, load_actor_only=True)
    agent.policy.eval()
    agent.policy_old.eval()

    return agent, model_config


def run_quick_backtest_api(session_id, checkpoint_path, stock_code, device="cpu"):
    """
    通过内部函数调用运行回测（不走 HTTP API，直接调用 Python 函数）。
    这样避免 API 配置问题（如 max_stocks=0 的坑）。
    """
    import pandas as pd
    from core.config import SystemConfig
    from envs.stock_day_env import SingleStockDayEnv
    from core.state_space import get_state_normalizer

    # 加载 CSV 数据
    csv_path = DATA_DIR / f"{stock_code}.csv"
    if not csv_path.exists():
        return None

    # 加载 agent
    agent, model_config = load_agent_from_checkpoint(checkpoint_path, device)
    if agent is None:
        return None

    feature_names = model_config.get("feature_names", None)
    seq_len = model_config.get("seq_len", 10)
    continuous = model_config.get("continuous", True)

    # 读取 CSV
    df = pd.read_csv(csv_path)
    date_col = '日期' if '日期' in df.columns else 'date'
    close_col = '收盘' if '收盘' in df.columns else 'close'

    # 跳过非数值列
    numeric_cols = [c for c in df.columns if c not in [date_col, '股票代码', 'code', 'date', '日期']
                    and df[c].dtype in [np.float32, np.float64, np.int32, np.int64, float, int]]
    df_numeric = df[numeric_cols].copy()
    df_numeric = df_numeric.fillna(0)
    df_numeric = df_numeric.replace([np.inf, -np.inf], 0)

    # 回测参数
    initial_balance = 100000.0
    initial_stock_owned = 0
    balance = initial_balance
    stock_owned = initial_stock_owned
    total_steps = len(df_numeric)
    start_idx = seq_len

    # 采样区间: 最后 200 个交易日
    end_idx = min(total_steps - 1, start_idx + 500)
    if end_idx <= start_idx + 20:
        end_idx = min(total_steps - 1, start_idx + 100)

    results = {
        "stock_code": stock_code,
        "steps": 0,
        "total_return": 0.0,
        "max_drawdown": 0.0,
        "action_distribution": {"buy": 0, "sell": 0, "hold": 0},
        "avg_action": 0.0,
        "action_std": 0.0,
        "trade_count": 0,
        "win_rate": 0.0,
        "actions_history": [],
        "portfolio_history": [],
    }

    actions_list = []
    portfolio_values = []
    peak_value = initial_balance
    max_dd = 0.0
    wins = 0
    total_trades = 0
    last_action = 0.0

    with torch.no_grad():
        for idx in range(start_idx, end_idx):
            # 构建状态: 取 seq_len 天的数据
            if idx < seq_len:
                continue

            window = df_numeric.iloc[idx - seq_len:idx].values.astype(np.float32)
            state = torch.FloatTensor(window).unsqueeze(0).to(device)  # (1, seq_len, features)

            # 获取动作
            try:
                action, log_prob, _ = agent.policy_old.act(state)
                if continuous:
                    action_val = float(action.cpu().numpy().flatten()[0])
                else:
                    action_val = float(action.cpu().numpy().flatten()[0])
            except Exception as e:
                continue

            # 获取当日收盘价
            try:
                current_price = float(df.iloc[idx][close_col])
                prev_price = float(df.iloc[idx - 1][close_col])
            except Exception:
                continue

            if current_price <= 0 or prev_price <= 0:
                continue

            # 执行交易 (action 范围 [-1, 1])
            # 正值 = 买入（用 balance 的 action% 买入股票）
            # 负值 = 卖出（卖出持仓的 |action|%）
            # 接近零 = 持有
            action_clamped = np.clip(action_val, -1.0, 1.0)
            actions_list.append(action_clamped)

            if action_clamped > 0.1:
                # 买入
                buy_amount = balance * action_clamped * 0.5  # 最多用50%资金
                shares_to_buy = int(buy_amount / current_price)
                if shares_to_buy > 0:
                    balance -= shares_to_buy * current_price
                    stock_owned += shares_to_buy
                    results["action_distribution"]["buy"] += 1
                    total_trades += 1
                else:
                    results["action_distribution"]["hold"] += 1
            elif action_clamped < -0.1:
                # 卖出
                sell_ratio = abs(action_clamped) * 0.5
                shares_to_sell = int(stock_owned * sell_ratio)
                if shares_to_sell > 0:
                    balance += shares_to_sell * current_price
                    stock_owned -= shares_to_sell
                    results["action_distribution"]["sell"] += 1
                    total_trades += 1
                    # 计算是否盈利
                    if current_price > prev_price:
                        wins += 1
                else:
                    results["action_distribution"]["hold"] += 1
            else:
                results["action_distribution"]["hold"] += 1

            # 计算组合价值
            portfolio_value = balance + stock_owned * current_price
            portfolio_values.append(portfolio_value)

            peak_value = max(peak_value, portfolio_value)
            drawdown = (peak_value - portfolio_value) / peak_value if peak_value > 0 else 0
            max_dd = max(max_dd, drawdown)

            last_action = action_clamped

            # 采样记录
            if len(results["portfolio_history"]) < 200 or idx % 10 == 0:
                results["portfolio_history"].append({
                    "step": idx - start_idx,
                    "date": str(df.iloc[idx].get(date_col, idx)),
                    "action": round(action_clamped, 4),
                    "portfolio_value": round(portfolio_value, 2),
                    "price": round(current_price, 2),
                    "balance": round(balance, 2),
                    "stock_owned": stock_owned,
                    "drawdown": round(float(drawdown), 4),
                })

    # 汇总统计
    n_steps = len(actions_list)
    if n_steps == 0:
        return None

    final_price = float(df.iloc[end_idx - 1][close_col])
    final_value = balance + stock_owned * final_price
    total_return = (final_value - initial_balance) / initial_balance

    # Buy & Hold 基准
    first_price = float(df.iloc[start_idx][close_col])
    bh_shares = int(initial_balance / first_price)
    bh_value = bh_shares * final_price + (initial_balance - bh_shares * first_price)
    bh_return = (bh_value - initial_balance) / initial_balance

    results["total_return"] = float(total_return)
    results["buy_hold_return"] = float(bh_return)
    results["excess_return"] = float(total_return - bh_return)
    results["max_drawdown"] = float(max_dd)
    results["final_value"] = float(final_value)
    results["steps"] = n_steps
    results["avg_action"] = float(np.mean(actions_list))
    results["action_std"] = float(np.std(actions_list))
    results["trade_count"] = total_trades
    results["win_rate"] = float(wins / max(total_trades, 1))

    # 采样关键步骤
    if results["portfolio_history"]:
        ph = results["portfolio_history"]
        n = len(ph)
        sample_indices = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        results["sample_steps"] = [ph[i] for i in sample_indices if i < n]

    return results


def detect_anomalies(backtest_results, session_info):
    """检测单股 RL 异常行为"""
    anomalies = []

    if backtest_results is None:
        return [{"level": "ERROR", "type": "backtest_failed", "message": "回测无法执行"}]

    action_dist = backtest_results.get("action_distribution", {})
    total_actions = sum(action_dist.values())
    avg_action = backtest_results.get("avg_action", 0)
    action_std = backtest_results.get("action_std", 0)
    total_return = backtest_results.get("total_return", 0)
    bh_return = backtest_results.get("buy_hold_return", 0)
    excess_return = backtest_results.get("excess_return", 0)
    max_dd = backtest_results.get("max_drawdown", 0)
    trade_count = backtest_results.get("trade_count", 0)
    win_rate = backtest_results.get("win_rate", 0)

    if total_actions == 0:
        return [{"level": "ERROR", "type": "no_actions", "message": "模型未产生任何交易动作"}]

    buy_ratio = action_dist.get("buy", 0) / total_actions
    sell_ratio = action_dist.get("sell", 0) / total_actions
    hold_ratio = action_dist.get("hold", 0) / total_actions

    # 1. 策略坍缩: 只买不卖 或 只卖不买
    if buy_ratio > 0.9 and sell_ratio < 0.05:
        anomalies.append({
            "level": "CRITICAL",
            "type": "only_buy",
            "message": f"策略坍缩！买入{buy_ratio:.1%}，几乎不卖出",
            "value": buy_ratio,
        })

    if sell_ratio > 0.9 and buy_ratio < 0.05:
        anomalies.append({
            "level": "CRITICAL",
            "type": "only_sell",
            "message": f"策略坍缩！卖出{sell_ratio:.1%}，几乎不买入",
            "value": sell_ratio,
        })

    # 2. 策略静止: 几乎全部持有不动
    if hold_ratio > 0.95:
        anomalies.append({
            "level": "WARNING",
            "type": "always_hold",
            "message": f"策略几乎静止！持有{hold_ratio:.1%}，模型未学到交易",
            "value": hold_ratio,
        })

    # 3. 动作方差极低（输出几乎恒定值）
    if action_std < 0.01:
        anomalies.append({
            "level": "CRITICAL",
            "type": "static_output",
            "message": f"模型输出几乎恒定！action_std={action_std:.6f}，未学到差异化策略",
            "value": action_std,
        })

    # 4. 严重跑输 B&H
    if excess_return < -0.2:
        anomalies.append({
            "level": "WARNING",
            "type": "underperform_bh",
            "message": f"严重跑输B&H {excess_return:.1%}（策略{total_return:.1%} vs B&H{bh_return:.1%}）",
            "value": excess_return,
        })

    # 5. 严重亏损
    if total_return < -0.3:
        anomalies.append({
            "level": "CRITICAL",
            "type": "huge_loss",
            "message": f"严重亏损 {total_return:.1%}，模型策略无效",
            "value": total_return,
        })

    # 6. 最大回撤过大
    if max_dd > 0.4:
        anomalies.append({
            "level": "WARNING",
            "type": "large_drawdown",
            "message": f"最大回撤 {max_dd:.1%}，风险控制可能失效",
            "value": max_dd,
        })

    # 7. 胜率极低
    if trade_count > 10 and win_rate < 0.2:
        anomalies.append({
            "level": "WARNING",
            "type": "low_win_rate",
            "message": f"胜率仅 {win_rate:.1%}（{trade_count}笔交易），模型决策质量差",
            "value": win_rate,
        })

    # 8. 交易过于频繁（过拟合/噪音交易）
    if total_actions > 0 and trade_count / total_actions > 0.8:
        anomalies.append({
            "level": "WARNING",
            "type": "overtrading",
            "message": f"交易频率{trade_count/total_actions:.1%}过高，可能是噪音交易",
            "value": trade_count / total_actions,
        })

    return anomalies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", help="指定 session ID，默认自动检测所有活跃 session")
    parser.add_argument("--backtest", action="store_true", help="执行回测（默认只检查状态）")
    parser.add_argument("--output", default="stdout", help="输出路径（stdout 或文件路径）")
    args = parser.parse_args()

    output = {
        "timestamp": datetime.now().isoformat(),
        "type": "single_rl",
        "sessions": [],
    }

    if args.session_id:
        info = get_session_info(args.session_id)
        sessions = [info] if info else []
        if not sessions:
            print(json.dumps({"error": f"Session {args.session_id} not found"}))
            return
    else:
        sessions = find_active_sessions()

    if not sessions:
        output["message"] = "没有正在运行的单股 RL 训练 session"
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    for state in sessions:
        sid = state.get("session_id", "unknown")
        episode = state.get("current_episode", 0)
        total = state.get("total_episodes") or state.get("config", {}).get("total_episodes", 0)
        progress = f"{episode}/{total} ({episode/total*100:.1f}%)" if total > 0 else f"{episode}/?"

        # 股票信息
        stock_code = state.get("config", {}).get("stock_code", "")
        stock_configs = state.get("config", {}).get("stock_configs", [])

        session_report = {
            "session_id": sid,
            "status": state.get("status"),
            "episode": episode,
            "total_episodes": total,
            "progress": progress,
            "stock_code": stock_code,
            "stock_configs": [sc["code"] for sc in stock_configs] if stock_configs else [],
        }

        # 获取最新 checkpoint
        ckpt_path = get_latest_checkpoint(sid)
        session_report["checkpoint"] = ckpt_path

        if args.backtest and ckpt_path:
            # 对训练的目标股票做回测
            test_codes = [stock_code] if stock_code else [sc["code"] for sc in stock_configs[:1]]
            all_backtests = []
            all_anomalies = []

            for code in test_codes:
                print(f"  📊 单股回测 {sid} @ {code}...", file=sys.stderr)
                try:
                    bt_results = run_quick_backtest_api(sid, ckpt_path, code)
                    anomalies = detect_anomalies(bt_results, state)
                    all_backtests.append({"stock_code": code, "backtest": bt_results, "anomalies": anomalies})
                    all_anomalies.extend(anomalies)

                    if bt_results:
                        print(f"  ✅ {code}: 收益={bt_results['total_return']:.2%}, "
                              f"B&H={bt_results.get('buy_hold_return', 0):.2%}, "
                              f"动作均值={bt_results['avg_action']:.4f}, "
                              f"动作std={bt_results['action_std']:.4f}, "
                              f"交易={bt_results['trade_count']}笔",
                              file=sys.stderr)
                    else:
                        print(f"  ⚠️ {code}: 回测无结果", file=sys.stderr)
                except Exception as e:
                    all_backtests.append({"stock_code": code, "error": str(e)})
                    print(f"  ❌ {code} 回测失败: {e}", file=sys.stderr)

            session_report["backtests"] = all_backtests
            session_report["anomalies"] = all_anomalies
            session_report["anomaly_count"] = len(all_anomalies)
            session_report["has_critical"] = any(a.get("level") == "CRITICAL" for a in all_anomalies)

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
