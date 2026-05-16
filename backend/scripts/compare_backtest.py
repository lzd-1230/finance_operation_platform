#!/usr/bin/env python3
"""Comprehensive PPO vs LLM comparison backtest"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])

import json, time
import numpy as np
import pandas as pd
from data_sources.preprocessor import load_stock_data, read_stock_csv
from core.config import SystemConfig, LLMConfig
from agents.llm_agent import LLMAgent
from agents.ppo import PPOAgent

config = SystemConfig()

STOCK = "601919"
START = "2025-10-01"
END = "2026-04-24"

print(f"=== Comprehensive Backtest: {STOCK} ({START} ~ {END}) ===", flush=True)

# Load data
df, dates, dropped_rows = load_stock_data(
    stock_code=STOCK, dataset="raw",
    stock_data_path=config.paths.stock_data_path,
    feature_names=None, return_dates=True,
)
raw_df = read_stock_csv(os.path.join(config.paths.stock_data_path, f"{STOCK}.csv"))
raw_df = raw_df.iloc[dropped_rows:].reset_index(drop=True)
raw_date_col = raw_df.columns[0]
raw_close_col = '收盘' if '收盘' in raw_df.columns else 'close'
raw_open_col = '开盘' if '开盘' in raw_df.columns else 'open'

# Find range
date_series = pd.to_datetime(raw_df[raw_date_col])
start_idx = end_idx = None
for i, d in enumerate(date_series):
    if d >= pd.Timestamp(START) and start_idx is None:
        start_idx = i
    if d <= pd.Timestamp(END):
        end_idx = i
start_idx = max(start_idx, 60)  # Need at least 60 for PPO
print(f"Range: index {start_idx}~{end_idx}, {raw_df[raw_date_col].iloc[start_idx]}~{raw_df[raw_date_col].iloc[end_idx]}", flush=True)
trading_days = end_idx - start_idx + 1

# --- Helper: run backtest for a given action-generating function ---
def run_backtest(get_action_fn, name, seq_len):
    initial = 200000.0
    balance = initial
    shares = 0
    buys = sells = 0
    peak = initial
    max_dd = 0
    t0 = time.time()
    
    for step in range(start_idx, end_idx + 1):
        state = df.iloc[step - seq_len:step].values.flatten()
        close_p = float(raw_df[raw_close_col].iloc[step])
        open_p = float(raw_df[raw_open_col].iloc[step])
        
        action = get_action_fn(step, state, close_p, open_p, balance, shares, raw_df, raw_date_col, raw_close_col)
        
        if action < -0.3 and shares > 0:
            qty = min(int(shares * abs(action)), shares)
            if qty > 0:
                balance += qty * open_p
                shares -= qty
                sells += 1
        elif action > 0.3 and balance > open_p:
            qty = int((balance * action * 0.5) / open_p)
            if qty > 0:
                balance -= qty * open_p
                shares += qty
                buys += 1
        
        asset = balance + shares * close_p
        peak = max(peak, asset)
        dd = (peak - asset) / peak
        max_dd = max(max_dd, dd)
    
    final_close = float(raw_df[raw_close_col].iloc[end_idx])
    final_asset = balance + shares * final_close
    total_ret = (final_asset - initial) / initial * 100
    elapsed = time.time() - t0
    
    start_close = float(raw_df[raw_close_col].iloc[start_idx])
    baseline = (final_close - start_close) / start_close * 100
    
    print(f"\n--- {name} ---", flush=True)
    print(f"  Return: {total_ret:.2f}% | Baseline: {baseline:.2f}% | Excess: {total_ret-baseline:.2f}%", flush=True)
    print(f"  Max Drawdown: {max_dd*100:.2f}% | Trades: buy={buys} sell={sells}", flush=True)
    print(f"  Time: {elapsed:.1f}s", flush=True)
    return total_ret, baseline, max_dd*100, buys+sells

# --- PPO: 601919 compat model ---
model_path = os.path.join(config.paths.model_save_path, "PPO_60d600019L5F5R2H256U100K20DP0.2_unfixed_ex_1_compatible.pth")
model_config = PPOAgent.load_config_from_checkpoint(model_path)
checkpoint_input_dim = model_config.get("input_dim", len(df.columns))
state_dim = checkpoint_input_dim if checkpoint_input_dim > len(df.columns) else len(df.columns)
ppo_agent = PPOAgent(state_dim=state_dim, action_dim=1, continuous=True)
ppo_agent.load(model_path)

def ppo_action(step, state, close_p, open_p, balance, shares, *args):
    n_features = len(df.columns)
    state_2d = state.reshape(-1, n_features)
    # Pad with account features if needed
    if checkpoint_input_dim > n_features:
        pad_size = checkpoint_input_dim - n_features
        padding = np.zeros((state_2d.shape[0], pad_size), dtype=np.float32)
        # Add account features: balance/share ratio, position ratio
        padding[:, 0] = shares * close_p / 200000.0  # position ratio
        padding[:, 1] = balance / 200000.0  # cash ratio
        state_2d = np.hstack([state_2d, padding])
    action = ppo_agent.select_action(state_2d, deterministic=True)
    return action

print("\nRunning PPO (601919 compat, 60d)...", flush=True)
run_backtest(ppo_action, "PPO-601919-compat", 60)

# --- PPO: 563020 model cross-stock ---
model_path2 = os.path.join(config.paths.model_save_path, "PPO_60d563020L5F5R2H256U64K20DP0.2_unfixed_ex_5000.pth")
model_config2 = PPOAgent.load_config_from_checkpoint(model_path2)
checkpoint_input_dim2 = model_config2.get("input_dim", len(df.columns))
state_dim2 = checkpoint_input_dim2 if checkpoint_input_dim2 > len(df.columns) else len(df.columns)
ppo_agent2 = PPOAgent(state_dim=state_dim2, action_dim=1, continuous=True)
ppo_agent2.load(model_path2)

def ppo_action2(step, state, close_p, open_p, balance, shares, *args):
    n_features = len(df.columns)
    state_2d = state.reshape(-1, n_features)
    if checkpoint_input_dim2 > n_features:
        pad_size = checkpoint_input_dim2 - n_features
        padding = np.zeros((state_2d.shape[0], pad_size), dtype=np.float32)
        padding[:, 0] = shares * close_p / 200000.0
        padding[:, 1] = balance / 200000.0
        state_2d = np.hstack([state_2d, padding])
    action = ppo_agent2.select_action(state_2d, deterministic=True)
    return action

print("\nRunning PPO (563020 cross, 60d)...", flush=True)
run_backtest(ppo_action2, "PPO-563020-cross", 60)

# --- LLM: Qwen3-Coder-Next ---
profile_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "config", "llm_profiles", "5169d286.json")
with open(profile_path) as f:
    profile = json.load(f)

llm_config = LLMConfig(
    api_base_url=profile["api_base_url"],
    api_key=profile["api_key"],
    model=profile["model"],
    temperature=profile["temperature"],
    include_history_days=profile.get("include_history_days", 30),
)
llm_agent = LLMAgent(state_dim=len(df.columns), llm_config=llm_config)

def llm_action(step, state, close_p, open_p, balance, shares, raw_df_arg, raw_date_col_arg, raw_close_col_arg):
    # Set context
    llm_agent.set_env_context(
        stock_code=STOCK,
        current_idx=step,
        market_data=raw_df_arg,
        info={'balance': balance, 'stock_owned': shares, 'current_price': close_p},
        dates=raw_df_arg[raw_date_col_arg].tolist(),
    )
    action = llm_agent.select_action(state, deterministic=True)
    return action

print(f"\nRunning LLM (Qwen3-Coder-Next, 10d, ~{trading_days} days)...", flush=True)
run_backtest(llm_action, "LLM-Qwen3-Coder", 10)

# --- Buy & Hold baseline ---
start_close = float(raw_df[raw_close_col].iloc[start_idx])
end_close = float(raw_df[raw_close_col].iloc[end_idx])
print(f"\n--- Buy & Hold ---", flush=True)
print(f"  Return: {(end_close-start_close)/start_close*100:.2f}%", flush=True)
