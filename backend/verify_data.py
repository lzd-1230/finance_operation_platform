#!/usr/bin/env python3
"""
数据质量验证脚本
检查每个CSV文件的数据完整性和质量
"""
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "stockData")

CODES = ["601919", "600019", "300750", "600177", "510300", "510210", "518880", "513130", "688213", "563020", "159770"]

# 每只标的的上市日期（用于验证起始日期）
LISTING_DATES = {
    "601919": "2020-01-02",
    "600019": "2020-01-02",
    "300750": "2020-01-02",
    "600177": "2020-01-02",
    "510300": "2020-01-02",
    "510210": "2020-01-02",
    "518880": "2020-01-02",
    "513130": "2021-06-01",
    "688213": "2022-05-20",
    "563020": "2023-12-14",
    "159770": "2021-11-08",
}

def check_file(code):
    """检查单个文件的数据质量"""
    filepath = os.path.join(DATA_DIR, f"{code}.csv")
    issues = []
    warnings = []

    if not os.path.exists(filepath):
        return {"code": code, "status": "❌ 文件不存在", "issues": issues, "warnings": warnings}

    df = pd.read_csv(filepath, encoding="utf-8-sig")
    rows = len(df)

    # 1. 行数检查
    if rows < 100:
        issues.append(f"行数过少: {rows} 行")
    elif rows < 500:
        warnings.append(f"行数偏少: {rows} 行（可能上市较晚）")

    # 2. 日期范围检查
    dates = df["日期"]
    start_date = dates.iloc[0]
    end_date = dates.iloc[-1]

    expected_start = LISTING_DATES.get(code, "2020-01-02")
    if start_date > expected_start:
        issues.append(f"起始日期 {start_date} 晚于预期 {expected_start}")

    if end_date < "2026-04-28":
        issues.append(f"结束日期 {end_date} 过早，缺少近期数据")
    elif end_date == "2026-04-28":
        warnings.append(f"结束日期为 2026-04-28，缺少 4/29 数据")

    # 3. 列格式检查
    expected_cols = ['日期', '股票代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        issues.append(f"缺少列: {missing_cols}")

    # 4. 成交额非零检查
    if "成交额" in df.columns:
        zero_amount = (df["成交额"] == 0).sum()
        total = len(df)
        if zero_amount == total:
            issues.append(f"成交额全部为0")
        elif zero_amount > total * 0.1:
            warnings.append(f"成交额为0的行占比 {zero_amount}/{total} ({zero_amount/total*100:.1f}%)")

    # 5. OHLC波动检查
    if all(c in df.columns for c in ["开盘", "最高", "最低", "收盘"]):
        # 检查最高=最低的比例
        hl_equal = (df["最高"] == df["最低"]).sum()
        total = len(df)
        if hl_equal == total:
            issues.append(f"最高=最低对所有行成立（OHLC由净值构造）")
        elif hl_equal > total * 0.5:
            issues.append(f"最高=最低的行占比 {hl_equal}/{total} ({hl_equal/total*100:.1f}%)")
        elif hl_equal > total * 0.05:
            warnings.append(f"最高=最低的行占比 {hl_equal}/{total} ({hl_equal/total*100:.1f}%)")

        # 检查OHLC是否正常（开盘和收盘应在最高最低范围内）
        valid_ohlc = ((df["最高"] >= df["开盘"]) & (df["最高"] >= df["收盘"]) &
                      (df["最低"] <= df["开盘"]) & (df["最低"] <= df["收盘"])).sum()
        if valid_ohlc < total * 0.95:
            issues.append(f"OHLC关系异常的行: {total - valid_ohlc}/{total}")

    # 6. 成交量检查
    if "成交量" in df.columns:
        zero_vol = (df["成交量"] == 0).sum()
        total = len(df)
        if zero_vol == total:
            issues.append(f"成交量全部为0")
        elif zero_vol > total * 0.1:
            warnings.append(f"成交量为0的行: {zero_vol}/{total}")

    # 7. NaN检查
    nan_counts = df.isnull().sum()
    nan_cols = {col: int(count) for col, count in nan_counts.items() if count > 0}
    if nan_cols:
        # 涨跌幅和涨跌额第一行为NaN是正常的
        normal_nan = {k: v for k, v in nan_cols.items() if k in ["涨跌幅", "涨跌额"] and v <= 1}
        abnormal_nan = {k: v for k, v in nan_cols.items() if k not in ["涨跌幅", "涨跌额"]}
        if abnormal_nan:
            issues.append(f"存在异常NaN: {abnormal_nan}")

    # 8. 日期连续性检查（简单：检查是否有重复日期）
    if "日期" in df.columns:
        dup_dates = df["日期"].duplicated().sum()
        if dup_dates > 0:
            issues.append(f"存在 {dup_dates} 个重复日期")

    status = "✅ 正常" if not issues else "❌ 有问题"
    return {
        "code": code,
        "status": status,
        "rows": rows,
        "start_date": start_date,
        "end_date": end_date,
        "issues": issues,
        "warnings": warnings,
    }


def main():
    print("=" * 70)
    print("数据质量验证报告")
    print("=" * 70)

    all_ok = True
    results = []
    for code in CODES:
        r = check_file(code)
        results.append(r)
        if r["issues"]:
            all_ok = False

    # 打印报告
    print(f"\n{'标的':<10} {'状态':<12} {'行数':<8} {'起始日期':<14} {'结束日期':<14}")
    print("-" * 70)
    for r in results:
        print(f"{r['code']:<10} {r['status']:<12} {r.get('rows', 'N/A'):<8} {r.get('start_date', 'N/A'):<14} {r.get('end_date', 'N/A'):<14}")

    # 详细问题
    has_issues = False
    for r in results:
        if r.get("issues") or r.get("warnings"):
            has_issues = True
            print(f"\n{'='*50}")
            print(f"标的: {r['code']}")
            if r.get("issues"):
                for iss in r["issues"]:
                    print(f"  ❌ 问题: {iss}")
            if r.get("warnings"):
                for w in r["warnings"]:
                    print(f"  ⚠️ 警告: {w}")

    if all_ok:
        print(f"\n{'='*70}")
        print("🎉 所有标的数据质量检查通过！")
    else:
        print(f"\n{'='*70}")
        print("⚠️ 存在数据质量问题，请查看上方详情。")

    # 额外统计：抽样展示几只标的的数据
    print(f"\n{'='*70}")
    print("数据样本验证（展示最后3行）")
    print("=" * 70)
    sample_codes = ["600019", "510300", "159770", "518880", "563020"]
    for code in sample_codes:
        filepath = os.path.join(DATA_DIR, f"{code}.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath, encoding="utf-8-sig")
            print(f"\n--- {code} 最后3行 ---")
            print(df.tail(3).to_string(index=False))

    print(f"\n{'='*70}")
    print("验证完成")


if __name__ == "__main__":
    main()
