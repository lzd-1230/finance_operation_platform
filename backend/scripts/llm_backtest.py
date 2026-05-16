#!/usr/bin/env python3
"""LLM-only backtest with detailed output"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])

import json, time
import numpy as np
import pandas as pd
from data_sources.preprocessor import load_stock_data, read_stock_csv
from core.config import SystemConfig, LLMConfig
from agents.llm_agent import LLMAgent

config = SystemConfig()

STOCK = sys.argv[1] if len(sys.argv) > 1 else "601919"
START = sys.argv[2] if len(sys.argv) > 2 else "2026-01-01"
END = sys.argv[3] if len(sys.argv) > 3 else "2026-04-24"
SEQ = int(sys.argv[4]) if len(sys.argv) > 4 else 10

print(f"=== LLM Backtest: {STOCK} ({START} ~ {END}) ===", flush=True)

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
start_idx = max(start_idx, SEQ)
trading_days = end_idx - start_idx + 1
print(f"Range: {raw_df[raw_date_col].iloc[start_idx]}~{raw_df[raw_date_col].iloc[end_idx]} ({trading_days} days)", flush=True)

# LLM setup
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

# Run backtest
initial = 200000.0
balance = initial
shares = 0
buys = sells = 0
peak = initial
max_dd = 0
actions_list = []

for step in range(start_idx, end_idx + 1):
    state = df.iloc[step - SEQ:step].values.flatten()
    close_p = float(raw_df[raw_close_col].iloc[step])
    open_p = float(raw_df[raw_open_col].iloc[step])
    ctx_idx = max(step - 1, 0)
    yesterday_close = float(raw_df[raw_close_col].iloc[ctx_idx])
    date_str = str(raw_df[raw_date_col].iloc[step])
    
    llm_agent.set_env_context(
        stock_code=STOCK,
        current_idx=ctx_idx,
        market_data=raw_df,
        info={
            'balance': balance,
            'stock_owned': shares,
            'current_price': open_p,
            'today_open_price': open_p,
            'yesterday_close_price': yesterday_close,
        },
        dates=raw_df[raw_date_col].tolist(),
    )
    
    t0 = time.time()
    action = llm_agent.select_action(state, deterministic=True)
    elapsed = time.time() - t0
    
    # Execute
    trade_info = ""
    if action < -0.3 and shares > 0:
        qty = min(int(shares * abs(action)), shares)
        if qty > 0:
            balance += qty * open_p
            shares -= qty
            sells += 1
            trade_info = f" SELL {qty}@{open_p:.2f}"
    elif action > 0.3 and balance > open_p:
        qty = int((balance * action * 0.5) / open_p)
        if qty > 0:
            balance -= qty * open_p
            shares += qty
            buys += 1
            trade_info = f" BUY {qty}@{open_p:.2f}"
    
    asset = balance + shares * close_p
    peak = max(peak, asset)
    dd = (peak - asset) / peak
    max_dd = max(max_dd, dd)
    
    actions_list.append(action)
    print(f"  [{date_str}] action={action:+.4f} | asset={asset:.0f} | dd={dd*100:.1f}% | {elapsed:.1f}s{trade_info}", flush=True)

# Results
final_close = float(raw_df[raw_close_col].iloc[end_idx])
final_asset = balance + shares * final_close
total_ret = (final_asset - initial) / initial * 100
start_close = float(raw_df[raw_close_col].iloc[start_idx])
baseline = (final_close - start_close) / start_close * 100

print(f"\n====== Results ======", flush=True)
print(f"Stock: {STOCK}", flush=True)
print(f"LLM Model: {profile['model']}", flush=True)
print(f"Period: {START} ~ {END} ({trading_days} trading days)", flush=True)
print(f"Total Return: {total_ret:.2f}%", flush=True)
print(f"Baseline (Hold): {baseline:.2f}%", flush=True)
print(f"Excess Return: {total_ret - baseline:.2f}%", flush=True)
print(f"Max Drawdown: {max_dd*100:.2f}%", flush=True)
print(f"Trades: buy={buys}, sell={sells}, total={buys+sells}", flush=True)
print(f"Action stats: mean={np.mean(actions_list):.4f}, std={np.std(actions_list):.4f}, min={np.min(actions_list):.4f}, max={np.max(actions_list):.4f}", flush=True)
