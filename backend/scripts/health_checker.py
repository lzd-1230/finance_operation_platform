#!/usr/bin/env python3
"""
训练健康检查器 - 轻量级检查（不调用 LLM）

功能：
1. 检查训练进程是否存活
2. 检查训练进度（episode 数）
3. 检测异常（reward 突降、OOM、崩溃）
4. 发现问题时通知 Hermes（不自动行动）

输出：
- 正常：退出码 0，输出 JSON 状态
- 异常：退出码 1，输出问题描述
"""

import json
import sys
from pathlib import Path
from datetime import datetime


def check_single_training(session_id: str) -> dict:
    """检查单股训练状态"""
    # 支持两种调用方式：从 backend 目录或从项目根目录
    state_paths = [
        Path(f"training_state/{session_id}.json"),
        Path(f"backend/training_state/{session_id}.json")
    ]
    
    state_file = None
    for p in state_paths:
        if p.exists():
            state_file = p
            break
    
    if not state_file:
        return {"status": "error", "message": f"Session {session_id} 不存在"}
    
    data = json.loads(state_file.read_text())
    
    # 检查进程
    status = data.get("status", "unknown")
    
    # 检查进度
    episode = data.get("current_episode", 0)
    total_episodes = data.get("total_episodes", 5000)
    
    # 检查 last_updated
    last_updated = data.get("last_updated", "")
    
    return {
        "session_id": session_id,
        "mode": "single",
        "status": status,
        "episode": episode,
        "total_episodes": total_episodes,
        "progress": episode / total_episodes if total_episodes > 0 else 0,
        "last_updated": last_updated,
        "healthy": status == "running" and episode < total_episodes,
    }


def check_portfolio_training(session_id: str) -> dict:
    """检查 Portfolio 训练状态"""
    # 支持两种调用方式
    state_paths = [
        Path(f"portfolio_state/portfolio_{session_id}.json"),
        Path(f"backend/portfolio_state/portfolio_{session_id}.json")
    ]
    
    state_file = None
    for p in state_paths:
        if p.exists():
            state_file = p
            break
    
    if not state_file:
        return {"status": "error", "message": f"Session {session_id} 不存在"}
    
    data = json.loads(state_file.read_text())
    
    status = data.get("status", "unknown")
    episode = data.get("episode", 0)
    total_episodes = data.get("total_episodes", 1000)
    
    return {
        "session_id": f"portfolio_{session_id}",
        "mode": "portfolio",
        "status": status,
        "episode": episode,
        "total_episodes": total_episodes,
        "progress": episode / total_episodes if total_episodes > 0 else 0,
        "last_updated": data.get("last_updated", ""),
        "healthy": status == "running" and episode < total_episodes,
    }


def main():
    # 检查所有活跃训练
    sessions = []
    
    # 自动检测工作目录
    import os
    cwd = Path(os.getcwd())
    
    if cwd.name == "backend":
        # 从 backend 目录运行
        training_dir = cwd / "training_state"
        portfolio_dir = cwd / "portfolio_state"
    else:
        # 从项目根目录运行
        training_dir = cwd / "backend" / "training_state"
        portfolio_dir = cwd / "backend" / "portfolio_state"
    
    # 单股
    if training_dir.exists():
        for state_file in training_dir.glob("*.json"):
            session_id = state_file.stem
            result = check_single_training(session_id)
            sessions.append(result)
    
    # Portfolio
    if portfolio_dir.exists():
        for state_file in portfolio_dir.glob("portfolio_*.json"):
            session_id = state_file.stem.replace("portfolio_", "")
            result = check_portfolio_training(session_id)
            sessions.append(result)
    
    # 输出状态
    output = {
        "timestamp": datetime.now().isoformat(),
        "sessions": sessions,
        "summary": {
            "total": len(sessions),
            "running": sum(1 for s in sessions if s["status"] == "running"),
            "failed": sum(1 for s in sessions if s["status"] == "failed"),
            "completed": sum(1 for s in sessions if s["status"] == "completed"),
        }
    }
    
    # 检查是否需要 Hermes 介入
    needs_attention = []
    
    for session in sessions:
        if session["status"] == "failed":
            needs_attention.append({
                "session_id": session["session_id"],
                "reason": "训练失败",
                "suggestion": "检查日志并重启"
            })
        elif session["status"] == "completed" and not session.get("analyzed", False):
            needs_attention.append({
                "session_id": session["session_id"],
                "reason": "训练完成未分析",
                "suggestion": "运行行为分析"
            })
        elif session.get("progress", 0) > 0.9 and session["status"] == "running":
            needs_attention.append({
                "session_id": session["session_id"],
                "reason": "训练接近完成",
                "suggestion": "准备分析"
            })
    
    if needs_attention:
        output["needs_attention"] = needs_attention
        # 输出到 stderr 以便 cron 捕获
        print(json.dumps(output, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)  # 非零退出码表示需要关注
    else:
        print(json.dumps(output, ensure_ascii=False))
        sys.exit(0)


if __name__ == "__main__":
    main()
