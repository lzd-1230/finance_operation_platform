#!/usr/bin/env python3
"""
RL 训练迭代优化器 - 主执行脚本

使用：
  python3 scripts/rl_training_optimizer.py
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any


# ============================================================================
# 配置
# ============================================================================

PROJECT_ROOT = Path("/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation")
BACKEND_ROOT = PROJECT_ROOT / "backend"
SINGLE_STATE_DIR = BACKEND_ROOT / "training_state"
PORTFOLIO_STATE_DIR = BACKEND_ROOT / "portfolio_state"
ITERATION_HISTORY = BACKEND_ROOT / "scripts" / "iteration_history.jsonl"
PATTERN_MEMORY = BACKEND_ROOT / "scripts" / "rl_patterns.json"

# 行为分析阈值
THRESHOLDS = {
    "single": {
        "high_freq_trading": 0.5,
        "low_freq_trading": 0.2,
        "collapsed_entropy": 0.3,
        "bad_reward": -50,
    },
    "portfolio": {
        "excessive_rebalance": 30,
        "stable_rebalance": 10,
        "extreme_threshold": 100,
        "concentrated_hhi": 0.6,
    }
}


# ============================================================================
# 行为分析
# ============================================================================

def analyze_single_rl_behavior(log_path: Path) -> Dict[str, Any]:
    """分析单股 RL 行为模式"""
    if not log_path.exists():
        return {"error": "日志文件不存在"}
    
    log_content = log_path.read_text()
    lines = log_content.split('\n')
    
    # 提取 reward 数据
    episode_rewards = []
    step_rewards = []
    
    for line in lines:
        ep_match = re.search(r'Episode (\d+),\s+.*Reward:\s*([-+]?\d+\.?\d*)', line)
        if ep_match:
            episode_rewards.append(float(ep_match.group(2)))
        
        step_match = re.search(r'Step \d+.*reward:\s*([-+]?\d+\.?\d*)', line)
        if step_match:
            step_rewards.append(float(step_match.group(1)))
    
    if not episode_rewards:
        return {"error": "无法解析 episode 数据"}
    
    # 计算行为指标
    total_episodes = len(episode_rewards)
    best_reward = max(episode_rewards) if episode_rewards else 0
    avg_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0
    
    avg_step_reward = sum(step_rewards) / len(step_rewards) if step_rewards else avg_reward
    
    # 判断行为类型
    if avg_step_reward < THRESHOLDS["single"]["bad_reward"]:
        behavior_type = "高频波段型"
        issues = ["过度交易"]
    else:
        behavior_type = "平衡型"
        issues = []
    
    # 检查学习停滞
    if total_episodes > 100:
        early_avg = sum(episode_rewards[:50]) / 50
        late_avg = sum(episode_rewards[-50:]) / 50
        if late_avg < early_avg * 0.8:
            issues.append("学习停滞")
    
    return {
        "pattern": behavior_type,
        "total_episodes": total_episodes,
        "best_reward": best_reward,
        "avg_reward": avg_reward,
        "avg_reward_per_step": avg_step_reward,
        "issues": issues,
        "trade_frequency_estimate": 0.7 if avg_step_reward < -50 else 0.3,
    }


def analyze_portfolio_behavior(log_path: Path) -> Dict[str, Any]:
    """分析 Portfolio 行为模式"""
    if not log_path.exists():
        return {"error": "日志文件不存在"}
    
    log_content = log_path.read_text()
    lines = log_content.split('\n')
    
    # 提取权重数据
    weight_changes = []
    extreme_count = 0
    cash_ratios = []
    weights_list = []
    
    for line in lines:
        weight_match = re.search(r'Weights:\s*\[([\d.,\s]+)\]', line)
        if weight_match:
            weights_str = weight_match.group(1)
            weights = [float(w.strip()) for w in weights_str.split(',') if w.strip()]
            if weights:
                weights_list.append(weights)
                
                if len(weights_list) > 1:
                    prev_weights = weights_list[-2]
                    change = sum(abs(w - p) for w, p in zip(weights, prev_weights))
                    weight_changes.append(change * 100)
                    
                    if change > 0.5:
                        extreme_count += 1
        
        cash_match = re.search(r'Cash:\s*([\d.]+)', line)
        if cash_match:
            cash_ratios.append(float(cash_match.group(1)) / 100)
    
    if not weights_list:
        return {"error": "无法解析权重数据"}
    
    # 计算行为指标
    avg_weight_change = sum(weight_changes) / len(weight_changes) if weight_changes else 0
    avg_cash_ratio = sum(cash_ratios) / len(cash_ratios) if cash_ratios else 0
    
    final_weights = weights_list[-1]
    weight_spread = max(final_weights) - min(final_weights)
    hhi = sum(w ** 2 for w in final_weights)
    
    # 判断行为类型
    issues = []
    
    if avg_weight_change > THRESHOLDS["portfolio"]["excessive_rebalance"]:
        behavior_type = "过度调仓型"
        issues.append("过度调仓")
    elif avg_weight_change < THRESHOLDS["portfolio"]["stable_rebalance"]:
        behavior_type = "稳健配置型"
    else:
        behavior_type = "平衡型"
    
    if extreme_count > THRESHOLDS["portfolio"]["extreme_threshold"]:
        issues.append("可能的reward_hacking")
    
    if hhi > THRESHOLDS["portfolio"]["concentrated_hhi"]:
        issues.append("过度集中")
    
    return {
        "pattern": behavior_type,
        "avg_weight_change": avg_weight_change,
        "weight_spread": weight_spread * 100,
        "extreme_rebalances": extreme_count,
        "avg_cash_ratio": avg_cash_ratio,
        "hhi_index": hhi,
        "final_weights": final_weights,
        "issues": issues,
    }


# ============================================================================
# 诊断与决策
# ============================================================================

def diagnose_session(session: Dict[str, Any]) -> Dict[str, Any]:
    """诊断单个 session"""
    behavior = session.get("behavior", {})
    mode = session.get("mode", "single")
    
    diagnosis = {
        "pattern": behavior.get("pattern", "未知"),
        "issues": behavior.get("issues", []),
        "health_score": 100,
        "recommendations": []
    }
    
    # 计算健康分
    for issue in diagnosis["issues"]:
        if issue in ["过度交易", "过度调仓", "可能的reward_hacking"]:
            diagnosis["health_score"] -= 40
        elif issue in ["学习停滞", "策略坍缩", "过度集中"]:
            diagnosis["health_score"] -= 30
        else:
            diagnosis["health_score"] -= 20
    
    diagnosis["health_score"] = max(0, diagnosis["health_score"])
    
    # 生成建议
    if mode == "single":
        if "过度交易" in diagnosis["issues"]:
            diagnosis["recommendations"].append({
                "action": "adjust_config",
                "params": {
                    "inaction_penalty_strength": 0.02,
                    "transaction_cost": 0.001,
                    "entropy_coef": 0.005,
                },
                "rationale": "降低过度交易"
            })
        
        elif "学习停滞" in diagnosis["issues"]:
            diagnosis["recommendations"].append({
                "action": "adjust_config",
                "params": {
                    "lr_actor": 0.0005,
                    "entropy_coef": 0.02,
                },
                "rationale": "重新激活学习"
            })
    
    elif mode == "portfolio":
        if "过度调仓" in diagnosis["issues"]:
            diagnosis["recommendations"].append({
                "action": "adjust_config",
                "params": {
                    "weight_uncertainty": 0.02,
                    "rebalance_penalty": 0.5,
                    "stability_bonus": 0.1,
                },
                "rationale": "减少权重震荡"
            })
        
        elif "过度集中" in diagnosis["issues"]:
            diagnosis["recommendations"].append({
                "action": "adjust_config",
                "params": {
                    "concentration_penalty": 0.5,
                    "max_single_weight": 0.5,
                },
                "rationale": "增加分散化"
            })
    
    return diagnosis


def should_restart_training(session: Dict[str, Any], diagnosis: Dict[str, Any]) -> Tuple[bool, str]:
    """判断是否应该重启训练"""
    # 1. 进程失败
    if session.get("status") == "failed":
        return True, "进程异常终止"
    
    # 2. 健康分过低
    if diagnosis["health_score"] < 40:
        return True, f"健康分过低: {diagnosis['health_score']}/100"
    
    # 3. Reward hacking
    if "可能的reward_hacking" in diagnosis["issues"]:
        return True, "检测到可能的 reward hacking"
    
    # 4. 训练完成
    if session.get("status") == "completed":
        return True, "训练完成，启动新一轮"
    
    # 5. 健康的训练继续
    return False, "训练健康，继续观察"


# ============================================================================
# 数据采集
# ============================================================================

def collect_sessions() -> List[Dict[str, Any]]:
    """采集所有训练 session"""
    sessions = []
    
    # 单股 RL
    for state_file in SINGLE_STATE_DIR.glob("*.json"):
        try:
            data = json.loads(state_file.read_text())
            session_id = state_file.stem
            
            session = {
                "session_id": session_id,
                "mode": "single",
                "status": data.get("status", "unknown"),
                "config": data.get("config", {}),
                "best_reward": data.get("best_reward"),
                "episode": data.get("current_episode"),
            }
            
            # 行为分析
            log_file = state_file.with_suffix(".log")
            if log_file.exists():
                session["behavior"] = analyze_single_rl_behavior(log_file)
            
            sessions.append(session)
        except Exception as e:
            print(f"⚠️  解析单股 session 失败: {state_file.name}, {e}")
    
    # Portfolio
    for state_file in PORTFOLIO_STATE_DIR.glob("portfolio_*.json"):
        try:
            data = json.loads(state_file.read_text())
            session_id = state_file.stem.replace("portfolio_", "")
            
            session = {
                "session_id": f"portfolio_{session_id}",
                "mode": "portfolio",
                "status": data.get("status", "unknown"),
                "config": data.get("config", {}),
                "best_reward": data.get("best_reward"),
                "episode": data.get("episode"),
            }
            
            # 行为分析
            log_file = state_file.with_suffix(".log")
            if log_file.exists():
                session["behavior"] = analyze_portfolio_behavior(log_file)
            
            sessions.append(session)
        except Exception as e:
            print(f"⚠️  解析 Portfolio session 失败: {state_file.name}, {e}")
    
    return sessions


# ============================================================================
# 主流程
# ============================================================================

def main():
    print("=" * 70)
    print("RL 训练迭代优化器")
    print("=" * 70)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Step 1: 采集数据
    print("[Step 1] 采集训练数据...")
    sessions = collect_sessions()
    print(f"  ✅ 采集到 {len(sessions)} 个 session")
    print()
    
    # Step 2: 诊断
    print("[Step 2] 诊断策略行为...")
    actions = []
    
    for session in sessions:
        diagnosis = diagnose_session(session)
        session["diagnosis"] = diagnosis
        
        # 显示简要信息
        sid = session["session_id"][:12]
        mode = "单股" if session["mode"] == "single" else "组合"
        status = session["status"]
        pattern = diagnosis["pattern"]
        health = diagnosis["health_score"]
        
        print(f"  [{mode}] {sid} ({status})")
        print(f"    行为: {pattern}")
        print(f"    健康分: {health}/100")
        
        if diagnosis["issues"]:
            print(f"    问题: {', '.join(diagnosis['issues'])}")
        
        # 判断是否需要重启
        should_restart, reason = should_restart_training(session, diagnosis)
        
        if should_restart:
            print(f"    ⚠️  建议: {reason}")
            
            # 记录行动
            if diagnosis["recommendations"]:
                rec = diagnosis["recommendations"][0]
                actions.append({
                    "action": "restart",
                    "session_id": session["session_id"],
                    "mode": session["mode"],
                    "reason": reason,
                    "adjustments": rec["params"]
                })
        
        print()
    
    # Step 3: 生成报告
    print("[Step 3] 生成迭代记忆...")
    
    iteration_record = {
        "iteration_id": f"iter_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.now().isoformat(),
        "sessions_analyzed": [
            {
                "session_id": s["session_id"],
                "mode": s["mode"],
                "status": s["status"],
                "behavior_pattern": s.get("behavior", {}).get("pattern"),
                "issues": s["diagnosis"].get("issues", []),
                "health_score": s["diagnosis"]["health_score"],
            }
            for s in sessions
        ],
        "actions_taken": actions,
        "lessons_learned": extract_lessons(sessions),
    }
    
    # 保存到历史
    ITERATION_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with ITERATION_HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(iteration_record, ensure_ascii=False) + "\n")
    
    print(f"  ✅ 迭代记录已保存: {ITERATION_HISTORY}")
    print()
    
    # Step 4: 显示行动建议
    if actions:
        print("[Step 4] 建议执行的行动:")
        print()
        
        for action in actions:
            if action["action"] == "restart":
                print(f"  🔄 重启训练: {action['session_id'][:12]}")
                print(f"     理由: {action['reason']}")
                print(f"     调整: {json.dumps(action['adjustments'], ensure_ascii=False)}")
                print()
        
        print("提示: 这些行动需要手动执行或通过 API 调用")
    else:
        print("[Step 4] ✅ 所有训练健康，无需干预")
    
    print()
    print("=" * 70)
    print("优化分析完成")
    print("=" * 70)


def extract_lessons(sessions: List[Dict[str, Any]]) -> List[str]:
    """从分析结果中提取经验教训"""
    lessons = []
    
    # 统计问题
    issue_counts = {}
    for session in sessions:
        for issue in session.get("diagnosis", {}).get("issues", []):
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    
    # 生成教训
    for issue, count in issue_counts.items():
        if count >= 2:
            if issue == "过度交易":
                lessons.append("单股RL容易陷入高频交易陷阱，需要显式建模交易成本")
            elif issue == "过度调仓":
                lessons.append("Portfolio的weight_uncertainty过高会导致频繁调仓")
            elif issue == "学习停滞":
                lessons.append("学习停滞通常由探索不足或学习率过低导致")
    
    return lessons


if __name__ == "__main__":
    main()
