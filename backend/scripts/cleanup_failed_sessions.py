#!/usr/bin/env python3
"""
清理失败的训练 session

策略：
1. 保留最近 3 个失败 session（用于分析失败原因）
2. 删除其他的失败 session
3. 永不删除 running 和 completed 的 session
"""

import json
import shutil
from pathlib import Path
from datetime import datetime


def parse_timestamp(timestamp_str):
    """解析时间戳"""
    try:
        return datetime.fromisoformat(timestamp_str)
    except:
        return datetime.min


def cleanup_failed_sessions(dry_run=True):
    """清理失败的 session"""
    backend = Path("backend")
    training_dir = backend / "training_state"
    portfolio_dir = backend / "portfolio_state"
    
    failed_sessions = []
    
    # 收集失败的 session
    for state_file in training_dir.glob("*.json"):
        data = json.loads(state_file.read_text())
        if data.get("status") == "failed":
            failed_sessions.append({
                "session_id": state_file.stem,
                "mode": "single",
                "state_file": state_file,
                "log_file": state_file.with_suffix(".log"),
                "checkpoint_dir": backend / "models" / state_file.stem,
                "last_updated": parse_timestamp(data.get("last_updated", ""))
            })
    
    for state_file in portfolio_dir.glob("portfolio_*.json"):
        data = json.loads(state_file.read_text())
        if data.get("status") == "failed":
            session_id = state_file.stem.replace("portfolio_", "")
            failed_sessions.append({
                "session_id": session_id,
                "mode": "portfolio",
                "state_file": state_file,
                "log_file": state_file.with_suffix(".log"),
                "checkpoint_dir": backend / "portfolio_models" / f"portfolio_{session_id}",
                "last_updated": parse_timestamp(data.get("last_updated", ""))
            })
    
    if not failed_sessions:
        print("✅ 没有失败的 session 需要清理")
        return
    
    # 按时间排序，保留最近的 3 个
    failed_sessions.sort(key=lambda x: x["last_updated"], reverse=True)
    
    to_keep = failed_sessions[:3]
    to_delete = failed_sessions[3:]
    
    print(f"发现 {len(failed_sessions)} 个失败 session")
    print(f"  保留最近 3 个（用于分析）:")
    for s in to_keep:
        print(f"    - [{s['mode']}] {s['session_id']}: {s['last_updated'].strftime('%Y-%m-%d %H:%M')}")
    
    print(f"\n  删除 {len(to_delete)} 个旧的失败 session:")
    for s in to_delete:
        print(f"    - [{s['mode']}] {s['session_id']}: ep {s.get('episode', '?')}, {s['last_updated'].strftime('%Y-%m-%d %H:%M')}")
    
    if dry_run:
        print("\n⚠️  DRY RUN - 未实际删除文件")
        print("    实际清理请运行: python3 scripts/cleanup_failed_sessions.py --execute")
        return
    
    # 实际删除
    print("\n开始清理...")
    deleted_count = 0
    
    for s in to_delete:
        try:
            # 删除 state 文件
            if s["state_file"].exists():
                s["state_file"].unlink()
                print(f"  ✅ 删除 {s['state_file']}")
                deleted_count += 1
            
            # 删除日志文件
            if s["log_file"].exists():
                s["log_file"].unlink()
                print(f"  ✅ 删除 {s['log_file']}")
            
            # 删除 checkpoint 目录
            if s["checkpoint_dir"].exists():
                shutil.rmtree(s["checkpoint_dir"])
                print(f"  ✅ 删除 {s['checkpoint_dir']}")
            
        except Exception as e:
            print(f"  ❌ 清理 {s['session_id']} 失败: {e}")
    
    print(f"\n✅ 清理完成: 删除了 {deleted_count} 个 session")


if __name__ == "__main__":
    import sys
    
    dry_run = "--execute" not in sys.argv
    
    if dry_run:
        print("=" * 70)
        print("清理失败的训练 session (DRY RUN)")
        print("=" * 70)
        print()
    else:
        print("=" * 70)
        print("清理失败的训练 session (EXECUTE)")
        print("=" * 70)
        print()
    
    cleanup_failed_sessions(dry_run=dry_run)
