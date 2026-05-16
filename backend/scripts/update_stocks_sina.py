#!/usr/bin/env python3
"""Update stock data using Sina data source (akshare stock_zh_a_daily)."""
import os
import sys
import pandas as pd
from datetime import datetime

# All stocks that need updating (individual stocks, not ETFs)
# ETFs were already updated successfully via AKShare ETF API
STOCKS = ["601919", "600019", "600177", "300750", "688213"]

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "stockData")

# Column mapping: sina -> local format
SINA_TO_LOCAL = {
    "date": "日期",
    "open": "开盘",
    "high": "最高", 
    "low": "最低",
    "close": "收盘",
    "volume": "成交量",
    "amount": "成交额",
    "turnover": "换手率",
}

import akshare as ak

for code in STOCKS:
    csv_path = os.path.join(DATA_DIR, f"{code}.csv")
    
    # Determine if we need full replacement or incremental update
    need_full_replace = False
    last_date = None
    
    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
        first_val = str(df_existing.iloc[0].iloc[0]) if len(df_existing) > 0 else ""
        if not first_val.startswith("20"):
            need_full_replace = True
            print(f"[{code}] Fake data, will replace entirely")
        else:
            last_date_str = str(df_existing.iloc[-1].iloc[0])
            try:
                last_date = pd.to_datetime(last_date_str)
                if (datetime.now() - last_date).days <= 1:
                    print(f"[{code}] Already up to date ({last_date_str})")
                    continue
                print(f"[{code}] Incremental update from {last_date_str}")
            except:
                need_full_replace = True
                print(f"[{code}] Bad date format, will replace")
    else:
        need_full_replace = True
        print(f"[{code}] No existing data")

    try:
        # Fetch from Sina
        start = "20000101" if need_full_replace else last_date.strftime("%Y%m%d")
        end = datetime.now().strftime("%Y%m%d")
        
        prefix = "sh" if code.startswith("6") else "sz"
        df_new = ak.stock_zh_a_daily(symbol=f"{prefix}{code}", start_date=start, end_date=end, adjust="qfq")
        
        if df_new is None or len(df_new) == 0:
            print(f"[{code}] No data returned")
            continue
        
        # Rename columns to local format
        df_new = df_new.rename(columns=SINA_TO_LOCAL)
        
        # Add stock code column
        if "股票代码" not in df_new.columns:
            df_new.insert(1, "股票代码", code)
        
        # Add missing columns with default values
        for col in ["涨跌额", "涨跌幅", "振幅"]:
            if col not in df_new.columns:
                df_new[col] = 0.0
        
        # Reorder columns to match existing format
        standard_cols = ["日期", "股票代码", "开盘", "收盘", "最高", "最低", "成交量", "成交额", "振幅", "涨跌幅", "涨跌额", "换手率"]
        for col in standard_cols:
            if col not in df_new.columns:
                df_new[col] = 0.0
        df_new = df_new[standard_cols]
        
        if need_full_replace:
            df_new.to_csv(csv_path, index=False)
            print(f"[{code}] Replaced: {len(df_new)} rows ({df_new.iloc[0]['日期']} ~ {df_new.iloc[-1]['日期']})")
        else:
            # Filter to only new rows
            df_new = df_new[df_new["日期"].astype(str) > str(last_date_str)]
            if len(df_new) == 0:
                print(f"[{code}] No new rows")
                continue
            df_merged = pd.concat([df_existing, df_new], ignore_index=True)
            df_merged.to_csv(csv_path, index=False)
            print(f"[{code}] Updated: {len(df_existing)} -> {len(df_merged)} (+{len(df_new)} new)")
    
    except Exception as e:
        print(f"[{code}] Error: {e}")

print("\nDone!")
