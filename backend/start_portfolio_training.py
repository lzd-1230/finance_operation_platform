#!/usr/bin/env python3
"""
启动 Portfolio 多股票训练：
- 股票：601919(中远海控) + 518880(黄金ETF) + 513130(恒生科技ETF)
- 使用 56d0c062 单股票 RL checkpoint 预训练 backbone
- 500 episodes, 课程学习 (Phase A: backbone frozen, Phase B: unfreeze)
"""
import os, sys, json, subprocess, uuid
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from portfolio.state_io import get_state_dir, atomic_write_json, clear_stop_signal

SESSION_ID = f"portfolio_{uuid.uuid4().hex[:8]}"
CKPT_PATH = os.path.abspath("training_state/56d0c062_checkpoint.pth")

config_dict = {
    "stock_pool": [
        {"code": "601919", "dataset": "raw"},
        {"code": "518880", "dataset": "raw"},
        {"code": "513130", "dataset": "raw"},
    ],
    "min_stocks": 0,
    "max_stocks": 3,
    "max_stocks_upper_bound": 3,
    "initial_cash": 100000.0,
    "use_curriculum": True,
    "variable_context": False,
    "weight_uncertainty": 0.1,
    "uncertainty_threshold": 0.5,
    "num_episodes": 500,
    "num_steps_per_episode": 120,
    "pretrained_model_path": CKPT_PATH,
    "hidden_dim": 256,
    "dropout": 0.2,
}

# 创建 session state 文件
state_dir = get_state_dir()
state_dir.mkdir(parents=True, exist_ok=True)

state = {
    "id": SESSION_ID,
    "status": "running",
    "current_episode": 0,
    "total_episodes": 500,
    "best_reward": -999999,
    "curriculum_phase": "A",
    "config": config_dict,
    "start_time": datetime.now().isoformat(),
    "last_updated": datetime.now().isoformat(),
    "stock_pool": config_dict["stock_pool"],
}

state_file = state_dir / f"{SESSION_ID}.json"
atomic_write_json(state_file, state)
clear_stop_signal(state_dir, SESSION_ID)

print(f"Session ID: {SESSION_ID}")
print(f"Checkpoint: {CKPT_PATH}")
print(f"Stocks: 601919(中远海控), 518880(黄金ETF), 513130(恒生科技ETF)")
print(f"Episodes: 500, Steps/ep: 120")
print(f"State file: {state_file}")

# 启动训练子进程
script_path = os.path.abspath("portfolio_train_process.py")
config_json = json.dumps(config_dict, ensure_ascii=False)

log_dir = state_dir / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / f"{SESSION_ID}.log"

cmd = ["/usr/bin/python3", script_path, "--session-id", SESSION_ID, "--config", config_json]

print(f"\nStarting training subprocess...")
print(f"Log: {log_file}")

with open(log_file, 'w', encoding='utf-8') as log_fh:
    proc = subprocess.Popen(
        cmd,
        cwd=os.path.dirname(script_path),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )

print(f"PID: {proc.pid}")
print(f"\nMonitor with: tail -f {log_file}")
