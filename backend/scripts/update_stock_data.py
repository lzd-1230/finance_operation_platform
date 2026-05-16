#!/usr/bin/env python3
"""Update all stock CSV data from local latest date to today using AKShare fallback."""
import os
import sys
import pandas as pd
from datetime import datetime

# Add parent dir
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_sources.akshare_source import AKShareDataSource

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "stockData")

# All stocks to update
STOCKS = ["159692", "159770", "300750", "510210", "510300", "518880", "563020", "600019", "600177", "601919", "688213"]
# 513130 has fake data, skip unless we fix it

ds = AKShareDataSource()

for code in STOCKS:
    csv_path = os.path.join(DATA_DIR, f"{code}.csv")
    
    if not os.path.exists(csv_path):
        print(f"[{code}] CSV not found, skipping")
        continue
    
    # Read existing data
    df_existing = pd.read_csv(csv_path)
    existing_lines = len(df_existing)
    
    # Check if data is fake (first row doesn't have proper date)
    first_date = str(df_existing.iloc[0].iloc[0]) if len(df_existing) > 0 else ""
    is_fake = not first_date.startswith("20")
    
    if is_fake:
        print(f"[{code}] Fake data detected ({existing_lines} rows), replacing with real data...")
        try:
            df_new = ds.fetch_stock_data(symbol=code, start_date="20200101", end_date=datetime.now().strftime("%Y%m%d"), adjust="qfq")
            if df_new is not None and len(df_new) > 0:
                # Add stock code column if missing
                if "股票代码" not in df_new.columns:
                    df_new.insert(1, "股票代码", code)
                df_new.to_csv(csv_path, index=False)
                print(f"[{code}] Replaced with {len(df_new)} rows of real data")
            else:
                print(f"[{code}] Failed to fetch real data")
        except Exception as e:
            print(f"[{code}] Error: {e}")
        continue
    
    # Get last date
    last_date_str = str(df_existing.iloc[-1].iloc[0])
    try:
        last_date = pd.to_datetime(last_date_str)
    except:
        print(f"[{code}] Cannot parse last date: {last_date_str}")
        continue
    
    today = datetime.now()
    
    if (today - last_date).days <= 1:
        print(f"[{code}] Already up to date ({last_date_str})")
        continue
    
    print(f"[{code}] Updating from {last_date_str} to today ({existing_lines} rows existing)...")
    
    try:
        # Fetch new data
        start_fetch = last_date.strftime("%Y%m%d")
        end_fetch = today.strftime("%Y%m%d")
        df_new = ds.fetch_stock_data(symbol=code, start_date=start_fetch, end_date=end_fetch, adjust="qfq")
        
        if df_new is None or len(df_new) == 0:
            print(f"[{code}] No new data returned")
            continue
        
        # Ensure columns match
        # Existing may have '股票代码' column, new may not
        if "股票代码" in df_existing.columns and "股票代码" not in df_new.columns:
            df_new.insert(1, "股票代码", code)
        
        # Align columns
        common_cols = [c for c in df_existing.columns if c in df_new.columns]
        extra_existing = [c for c in df_existing.columns if c not in df_new.columns]
        
        # Filter out rows that overlap (keep only truly new rows)
        if "日期" in df_new.columns:
            df_new = df_new[df_new["日期"] > last_date_str]
        
        if len(df_new) == 0:
            print(f"[{code}] No new rows after dedup")
            continue
        
        # Merge: append new rows to existing
        # Make sure column order matches
        for col in extra_existing:
            df_new[col] = None
        
        df_merged = pd.concat([df_existing, df_new[df_existing.columns]], ignore_index=True)
        df_merged.to_csv(csv_path, index=False)
        print(f"[{code}] Updated: {existing_lines} -> {len(df_merged)} rows (+{len(df_merged)-existing_lines} new)")
        
    except Exception as e:
        print(f"[{code}] Error: {e}")

print("\nDone!")
