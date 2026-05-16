#!/usr/bin/env python3
"""
批量下载全A股日线数据（2020年至今）。
数据源：新浪财经（WSL2环境下唯一可用的API）。
输出格式与现有 stockData/*.csv 完全一致。
"""

import json
import os
import sys
import time
import argparse
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# ========== 配置 ==========
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "stockData")
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "stocks_cache.json")
PROGRESS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "download_progress.json")

START_DATE = "2020-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")
DATALEN = 1600  # 足够覆盖2020至今
MAX_STOCKS = None
SINA_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

# 标准列顺序（与现有CSV完全一致）
STD_COLS = ['日期', '股票代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']


def get_prefix(code: str) -> str:
    """根据股票代码判断交易所前缀"""
    if code.startswith(('60', '68', '90', '51', '52', '56')):
        return 'sh'
    else:
        return 'sz'


def fetch_sina(code: str, prefix: str) -> list:
    """从新浪获取K线JSON数据"""
    symbol = f"{prefix}{code}"
    params = {
        "symbol": symbol,
        "scale": "240",
        "ma": "no",
        "datalen": str(DATALEN),
    }
    r = requests.get(SINA_URL, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data or not isinstance(data, list):
        return []
    return data


def process(raw: list, code: str) -> pd.DataFrame:
    """处理原始JSON → 标准DataFrame"""
    df = pd.DataFrame(raw)
    df = df.rename(columns={
        "day": "日期", "open": "开盘", "high": "最高",
        "low": "最低", "close": "收盘", "volume": "成交量",
    })

    for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 成交额 ≈ 成交量 × (最高+最低)/2
    df["成交额"] = df["成交量"] * (df["最高"] + df["最低"]) / 2

    # 涨跌额 & 涨跌幅（基于前收盘）
    df["涨跌额"] = df["收盘"].diff()
    df["涨跌幅"] = df["收盘"].pct_change() * 100

    # 振幅 = (最高-最低)/前收盘 * 100
    prev_close = df["收盘"].shift(1).clip(lower=0.01)
    df["振幅"] = (df["最高"] - df["最低"]) / prev_close * 100

    # 换手率：新浪无此数据，设为0（后续可用AKShare补全）
    df["换手率"] = 0.0

    df["股票代码"] = code

    # 日期过滤
    df = df[(df["日期"] >= START_DATE) & (df["日期"] <= END_DATE)].copy()
    df = df.reset_index(drop=True)

    # 精度对齐
    for c in ["开盘", "收盘", "最高", "最低"]:
        df[c] = df[c].round(3)
    df["振幅"] = df["振幅"].round(4)
    df["涨跌幅"] = df["涨跌幅"].round(4)
    df["涨跌额"] = df["涨跌额"].round(4)
    df["成交额"] = df["成交额"].round(2)
    df["成交量"] = df["成交量"].astype(int)

    df = df[STD_COLS]

    # 保持股票代码为6位字符串（避免 000001 → 1）
    df["股票代码"] = df["股票代码"].astype(str).str.zfill(6)

    return df


def load_progress() -> dict:
    """加载下载进度（支持断点续传）"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"completed": [], "failed": []}


def save_progress(progress: dict):
    """保存下载进度"""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="批量下载A股日线数据（新浪数据源）")
    parser.add_argument(
        "--max-stocks",
        type=int,
        default=MAX_STOCKS,
        help="最多处理多少只股票；默认处理缓存中的全部A股",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("全A股批量数据下载（新浪数据源）")
    print(f"日期范围: {START_DATE} ~ {END_DATE}")
    print(f"最大处理数: {args.max_stocks if args.max_stocks else '全部'}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    # 加载股票列表
    with open(CACHE_FILE, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    all_stocks = cache["items"]
    selected_stocks = all_stocks[:args.max_stocks] if args.max_stocks else all_stocks
    print(f"股票列表共 {len(all_stocks)} 只，本次处理 {len(selected_stocks)} 只")

    # 只取股票（排除ETF和北交所），按代码排序
    stocks = []
    for s in selected_stocks:
        code = s["code"]
        # 跳过北交所（8/9开头）和ETF
        if code.startswith(('8', '9')):
            continue
        if code.startswith(('51', '52', '56', '15', '16', '11')):
            continue
        stocks.append(s)

    # 去掉已有文件的股票（跳过已下载）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    existing = {f.replace('.csv', '') for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')}
    todo = [s for s in stocks if s["code"] not in existing]
    print(f"已存在: {len(existing)} 只, 需下载: {len(todo)} 只")

    # 加载断点续传进度
    progress = load_progress()
    completed_set = set(progress["completed"])
    todo = [s for s in todo if s["code"] not in completed_set]
    print(f"断点续传后需下载: {len(todo)} 只")

    if not todo:
        print("所有股票已下载完成！")
        return

    # 开始下载
    ok_count = len(existing) + len(completed_set)
    fail_count = len(progress["failed"])
    t0 = time.time()

    for i, stock in enumerate(todo):
        code = stock["code"]
        name = stock["name"]
        prefix = get_prefix(code)

        for attempt in range(3):
            try:
                raw = fetch_sina(code, prefix)
                if not raw:
                    print(f"  [{i+1}/{len(todo)}] {code} {name}: 空数据，跳过")
                    progress["failed"].append(code)
                    fail_count += 1
                    break

                df = process(raw, code)
                if len(df) < 10:
                    print(f"  [{i+1}/{len(todo)}] {code} {name}: 数据太少({len(df)}行)，跳过")
                    progress["failed"].append(code)
                    fail_count += 1
                    break

                path = os.path.join(OUTPUT_DIR, f"{code}.csv")
                df.to_csv(path, index=False, encoding="utf-8-sig")
                ok_count += 1
                progress["completed"].append(code)

                elapsed = time.time() - t0
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (len(todo) - i - 1) / speed if speed > 0 else 0
                print(f"  [{i+1}/{len(todo)}] {code} {name}: {len(df)}行 OK "
                      f"(总{ok_count}成功/{fail_count}失败, "
                      f"速度{speed:.1f}只/s, ETA {eta/60:.1f}min)")
                break

            except Exception as e:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"  [{i+1}/{len(todo)}] {code} {name}: 失败 - {e}")
                    progress["failed"].append(code)
                    fail_count += 1

        # 请求间隔（避免被封）
        time.sleep(0.3)

        # 每100只保存一次进度
        if (i + 1) % 100 == 0:
            save_progress(progress)

    # 最终保存进度
    save_progress(progress)

    # 汇总
    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"下载完成！")
    print(f"  耗时: {elapsed/60:.1f} 分钟")
    print(f"  成功: {ok_count} 只")
    print(f"  失败: {fail_count} 只")
    print(f"  输出: {OUTPUT_DIR}")
    total_size = sum(os.path.getsize(os.path.join(OUTPUT_DIR, f))
                     for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv'))
    print(f"  总大小: {total_size / 1024 / 1024:.1f} MB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
