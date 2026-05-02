"""
检查601919在2024年2月的实际交易数据
"""
import pandas as pd
import os

# 查找数据文件
stock_code = "601919"
data_dir = "database/stockData"

# 查找可能的文件路径
possible_paths = [
    f"{data_dir}/{stock_code}.csv",
    f"{data_dir}/{stock_code}_raw.csv",
    f"{data_dir}/{stock_code}_train.csv",
    f"{data_dir}/{stock_code}_test.csv",
]

file_path = None
for path in possible_paths:
    if os.path.exists(path):
        file_path = path
        break

if not file_path:
    print(f"找不到 {stock_code} 的数据文件")
    print(f"搜索路径：{possible_paths}")
    # 列出实际存在的文件
    if os.path.exists(data_dir):
        files = [f for f in os.listdir(data_dir) if stock_code in f]
        print(f"\n实际存在的相关文件：{files}")
    exit(1)

print(f"使用数据文件：{file_path}\n")

# 读取数据
df = pd.read_csv(file_path)

# 检查日期列
date_col = None
for col in ['date', '日期', 'timestamp', 'time']:
    if col in df.columns:
        date_col = col
        break

if date_col is None:
    print("找不到日期列，使用索引")
    df['date'] = pd.date_range('2024-01-01', periods=len(df))
    date_col = 'date'

# 转换日期
df[date_col] = pd.to_datetime(df[date_col])

# 筛选2024年2月的数据
feb_data = df[(df[date_col] >= '2024-02-01') & (df[date_col] <= '2024-02-29')]
feb_data = feb_data.copy()
feb_data = feb_data.sort_values(date_col)

print("=" * 80)
print(f"601919 - 2024年2月交易数据")
print("=" * 80)
print(f"\n总共有 {len(feb_data)} 个交易日的数据\n")

# 显示2月所有交易日
print("日期列表：")
for i, row in feb_data.iterrows():
    date_str = row[date_col].strftime('%Y-%m-%d (%A)')
    close_col = '收盘' if '收盘' in df.columns else 'close'
    close_val = row[close_col] if close_col in df.columns else 'N/A'
    print(f"  {date_str}: 收盘价 {close_val}")

print("\n" + "=" * 80)
print("关键日期检查：")
print("=" * 80)

key_dates = ['2024-02-22', '2024-02-23', '2024-02-26', '2024-02-27', '2024-02-28']
for check_date in key_dates:
    check_dt = pd.to_datetime(check_date)
    exists = check_dt in feb_data[date_col].values
    status = "✓ 有数据" if exists else "✗ 无数据"
    print(f"  {check_date}: {status}")

# 检查是否有缺失的交易日
print("\n" + "=" * 80)
print("日期连续性检查：")
print("=" * 80)

if len(feb_data) > 1:
    feb_data_sorted = feb_data.sort_values(date_col).reset_index(drop=True)
    gaps = []
    for i in range(len(feb_data_sorted) - 1):
        curr_date = feb_data_sorted.loc[i, date_col]
        next_date = feb_data_sorted.loc[i + 1, date_col]
        gap_days = (next_date - curr_date).days

        # 跳过周末（周六=5, 周日=6）
        if gap_days > 3:  # 正常情况：周五到周一=3天
            gaps.append({
                'from': curr_date.strftime('%Y-%m-%d'),
                'to': next_date.strftime('%Y-%m-%d'),
                'gap': gap_days
            })

    if gaps:
        print("发现时间间隔 > 3天：")
        for gap in gaps:
            print(f"  {gap['from']} → {gap['to']}: 相隔 {gap['gap']} 天")
    else:
        print("✓ 交易日基本连续（正常间隔）")
