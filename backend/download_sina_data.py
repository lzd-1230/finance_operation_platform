#!/usr/bin/env python3
"""
用新浪数据源重新下载所有标的的完整日线数据。
保存到 database/stockData/{code}.csv
"""
import json
import os
import sys
import time
import requests
import pandas as pd
import numpy as np

# 目标标的列表: (code, prefix)
TARGETS = [
    ("601919", "sh"),
    ("600019", "sh"),
    ("300750", "sz"),
    ("600177", "sh"),
    ("510300", "sh"),
    ("510210", "sh"),
    ("518880", "sh"),
    ("513130", "sh"),
    ("688213", "sh"),
    ("563020", "sh"),
    ("159770", "sz"),
]

BASE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "stockData")

START_DATE = "2020-01-01"
END_DATE = "2026-04-29"
DATALEN = 1600  # 多拉一些确保覆盖


def fetch_sina_data(code: str, prefix: str, datalen: int = 1600):
    """从新浪获取K线数据，返回原始JSON"""
    symbol = f"{prefix}{code}"
    params = {
        "symbol": symbol,
        "scale": "240",  # 日线
        "ma": "no",
        "datalen": str(datalen),
    }
    print(f"  请求新浪API: {symbol}, datalen={datalen}")
    r = requests.get(BASE_URL, params=params, timeout=30)
    r.raise_for_status()
    data = json.loads(r.text)
    if not data:
        raise ValueError(f"新浪返回空数据 for {symbol}")
    return data


def process_and_save(raw_data, code: str, prefix: str):
    """处理原始数据并保存为CSV"""
    df = pd.DataFrame(raw_data)

    # 重命名列
    df = df.rename(columns={
        "day": "日期",
        "open": "开盘",
        "high": "最高",
        "low": "最低",
        "close": "收盘",
        "volume": "成交量",
    })

    # 类型转换
    for col in ["开盘", "收盘", "最高", "最低", "成交量"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 计算成交额 = 成交量 * (最高+最低)/2 （近似）
    if "成交量" in df.columns and "最高" in df.columns and "最低" in df.columns:
        df["成交额"] = df["成交量"] * (df["最高"] + df["最低"]) / 2

    # 计算涨跌额和涨跌幅
    if "收盘" in df.columns:
        df["涨跌额"] = df["收盘"].diff()
        df["涨跌幅"] = df["收盘"].pct_change() * 100

    # 计算振幅 = (最高-最低)/前收盘 * 100
    if all(c in df.columns for c in ["最高", "最低"]):
        prev_close = df["收盘"].shift(1)
        df["振幅"] = (df["最高"] - df["最低"]) / prev_close.clip(lower=0.01) * 100

    # 换手率 - 新浪没有此数据，设为0占位
    df["换手率"] = 0.0

    # 添加股票代码列
    df["股票代码"] = code

    # 日期过滤
    df = df[df["日期"] >= START_DATE].copy()
    df = df[df["日期"] <= END_DATE].copy()
    df = df.reset_index(drop=True)

    # 统一列顺序
    std_cols = ['日期', '股票代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']
    df = df[std_cols]

    # 四舍五入到合理精度
    df["开盘"] = df["开盘"].round(3)
    df["收盘"] = df["收盘"].round(3)
    df["最高"] = df["最高"].round(3)
    df["最低"] = df["最低"].round(3)
    df["振幅"] = df["振幅"].round(4)
    df["涨跌幅"] = df["涨跌幅"].round(4)
    df["涨跌额"] = df["涨跌额"].round(4)
    df["成交额"] = df["成交额"].round(2)

    # 保存
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"{code}.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  保存到 {output_path}, 共 {len(df)} 行")
    return df


def main():
    print(f"=" * 60)
    print(f"新浪数据源批量下载")
    print(f"日期范围: {START_DATE} ~ {END_DATE}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"=" * 60)

    results = {}
    for code, prefix in TARGETS:
        print(f"\n>>> 下载 {code} ({prefix})")
        for attempt in range(3):
            try:
                raw = fetch_sina_data(code, prefix, DATALEN)
                df = process_and_save(raw, code, prefix)
                results[code] = {"status": "OK", "rows": len(df), "start": df["日期"].iloc[0], "end": df["日期"].iloc[-1]}
                break
            except Exception as e:
                print(f"  尝试 {attempt+1}/3 失败: {e}")
                if attempt < 2:
                    time.sleep(2)
                else:
                    results[code] = {"status": "FAILED", "error": str(e)}

        time.sleep(0.5)  # 请求间隔

    print(f"\n{'=' * 60}")
    print("下载结果汇总:")
    print(f"{'=' * 60}")
    for code, info in results.items():
        if info["status"] == "OK":
            print(f"  {code}: ✅ {info['rows']} 行, {info['start']} ~ {info['end']}")
        else:
            print(f"  {code}: ❌ {info.get('error', '未知错误')}")


if __name__ == "__main__":
    main()
