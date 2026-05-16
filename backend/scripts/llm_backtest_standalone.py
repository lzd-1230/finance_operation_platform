#!/usr/bin/env python3
"""Standalone LLM backtest - bypasses HTTP layer to debug issues"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])  # Ensure we're in backend dir

import json
import numpy as np
import pandas as pd

# Load stock data
from data_sources.preprocessor import load_stock_data, read_stock_csv
from core.config import SystemConfig, LLMConfig
from agents.llm_agent import LLMAgent

config = SystemConfig()

# Args
stock_code = sys.argv[1] if len(sys.argv) > 1 else "601919"
start_date = sys.argv[2] if len(sys.argv) > 2 else "2026-04-01"
end_date = sys.argv[3] if len(sys.argv) > 3 else "2026-04-24"
seq_length = int(sys.argv[4]) if len(sys.argv) > 4 else 10

print(f"[LLM Backtest] stock={stock_code}, range={start_date}~{end_date}, seq={seq_length}", flush=True)

# Load LLM profile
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

# Load data
print("[LLM Backtest] Loading data...")
df, dates, dropped_rows = load_stock_data(
    stock_code=stock_code,
    dataset="raw",
    stock_data_path=config.paths.stock_data_path,
    feature_names=None,
    return_dates=True,
)
print(f"[LLM Backtest] Data: {len(df)} rows, {len(df.columns)} features")

# Read raw OHLCV
raw_df = read_stock_csv(os.path.join(config.paths.stock_data_path, f"{stock_code}.csv"))
raw_df = raw_df.iloc[dropped_rows:].reset_index(drop=True)

# Find date range
# Map column names
raw_date_col = raw_df.columns[0]  # 日期
raw_close_col = '收盘' if '收盘' in raw_df.columns else 'close'
raw_open_col = '开盘' if '开盘' in raw_df.columns else 'open'
date_series = pd.to_datetime(raw_df[raw_date_col])
start_idx = None
end_idx = None
for i, d in enumerate(date_series):
    if d >= pd.Timestamp(start_date) and start_idx is None:
        start_idx = i
    if d <= pd.Timestamp(end_date):
        end_idx = i

if start_idx is None or end_idx is None or start_idx >= end_idx:
    print(f"[LLM Backtest] Invalid range: start_idx={start_idx}, end_idx={end_idx}")
    sys.exit(1)

start_idx = max(start_idx, seq_length)
print(f"[LLM Backtest] Range: index {start_idx}~{end_idx}, dates {raw_df[raw_date_col].iloc[start_idx]}~{raw_df[raw_date_col].iloc[end_idx]}")

# Create agent
state_dim = len(df.columns)
agent = LLMAgent(state_dim=state_dim, llm_config=llm_config)

# Run backtest
initial_balance = 200000.0
balance = initial_balance
stock_owned = 0
buy_count = 0
sell_count = 0
trades = []
peak_asset = initial_balance
max_drawdown = 0

for step in range(start_idx, end_idx + 1):
    # Get state window
    state = df.iloc[step - seq_length:step].values.flatten()
    
    # Get price info
    close_price = float(raw_df[raw_close_col].iloc[step])
    open_price = float(raw_df[raw_open_col].iloc[step])
    ctx_idx = max(step - 1, 0)
    yesterday_close = float(raw_df[raw_close_col].iloc[ctx_idx])
    
    # Set env context for LLM
    if hasattr(agent, 'set_env_context'):
        agent.set_env_context(
            stock_code=stock_code,
            current_idx=ctx_idx,
            market_data=raw_df,
            info={
                'balance': balance,
                'stock_owned': stock_owned,
                'current_price': open_price,
                'today_open_price': open_price,
                'yesterday_close_price': yesterday_close,
            },
            dates=raw_df[raw_date_col].tolist(),
        )
    
    # Get action
    print(f"[Step {step}] Calling select_action (state shape: {state.shape})...")
    import time
    t0 = time.time()
    action = agent.select_action(state, deterministic=True)
    print(f"[Step {step}] Got action={action:.4f} in {time.time()-t0:.1f}s")
    
    # Execute trade
    if action < -0.3 and stock_owned > 0:
        sell_qty = min(int(stock_owned * abs(action)), stock_owned)
        if sell_qty > 0:
            balance += sell_qty * open_price
            stock_owned -= sell_qty
            sell_count += 1
            trades.append(('sell', step, sell_qty, open_price))
    elif action > 0.3 and balance > open_price:
        buy_qty = int((balance * action * 0.5) / open_price)
        if buy_qty > 0:
            balance -= buy_qty * open_price
            stock_owned += buy_qty
            buy_count += 1
            trades.append(('buy', step, buy_qty, open_price))
    
    # Track
    asset = balance + stock_owned * close_price
    peak_asset = max(peak_asset, asset)
    drawdown = (peak_asset - asset) / peak_asset
    max_drawdown = max(max_drawdown, drawdown)

# Final
final_close = float(raw_df[raw_close_col].iloc[end_idx])
final_asset = balance + stock_owned * final_close
total_return = (final_asset - initial_balance) / initial_balance * 100

# Baseline
start_close = float(raw_df[raw_close_col].iloc[start_idx])
baseline_return = (final_close - start_close) / start_close * 100

print(f"\n====== LLM Backtest Results ({start_date} ~ {end_date}) ======")
print(f"Stock: {stock_code}")
print(f"LLM Model: {profile['model']}")
print(f"Total Return: {total_return:.2f}%")
print(f"Baseline (Hold): {baseline_return:.2f}%")
print(f"Excess Return: {total_return - baseline_return:.2f}%")
print(f"Max Drawdown: {max_drawdown*100:.2f}%")
print(f"Trades: buy={buy_count}, sell={sell_count}")
print(f"Trading Days: {end_idx - start_idx + 1}")
