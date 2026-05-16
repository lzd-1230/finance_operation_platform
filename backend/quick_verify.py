import pandas as pd
import os

DATA_DIR = '/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/backend/database/stockData'
CODES = ['601919','600019','300750','600177','510300','510210','518880','513130','688213','563020','159770']

print('=== 核心质量指标验证 ===')
header = f"{'标的':<10} {'行数':<8} {'日期范围':<28} {'成交额>0':<10} {'HL不等率':<10} {'量>0率'}"
print(header)
print('-' * 90)

for code in CODES:
    df = pd.read_csv(os.path.join(DATA_DIR, f'{code}.csv'), encoding='utf-8-sig')
    n = len(df)
    avg_amt = df['成交额'].mean()
    hl_diff_rate = (df['最高'] != df['最低']).sum() / n * 100
    vol_pos_rate = (df['成交量'] > 0).sum() / n * 100
    date_range = f"{df['日期'].iloc[0]} ~ {df['日期'].iloc[-1]}"
    amt_ok = "✅" if avg_amt > 0 else "❌"
    hl_ok = "✅" if hl_diff_rate > 90 else "❌"
    print(f"{code:<10} {n:<8} {date_range:<28} {amt_ok:<10} {hl_diff_rate:.1f}%{'✅' if hl_diff_rate > 90 else '❌':<5} {vol_pos_rate:.1f}%")

# 特别检查之前有问题的标的
print()
print('=== 之前有问题标的的修复验证 ===')
for code in ['510300', '518880', '563020', '159770']:
    df = pd.read_csv(os.path.join(DATA_DIR, f'{code}.csv'), encoding='utf-8-sig')
    print(f'\n{code}:')
    print(f'  成交额>0: {(df["成交额"]>0).sum()}/{len(df)} ({(df["成交额"]>0).mean()*100:.1f}%)')
    print(f'  最高!=最低: {(df["最高"]!=df["最低"]).sum()}/{len(df)} ({(df["最高"]!=df["最低"]).mean()*100:.1f}%)')
    print(f'  成交量>0: {(df["成交量"]>0).sum()}/{len(df)} ({(df["成交量"]>0).mean()*100:.1f}%)')
    print(f'  最新日期: {df["日期"].iloc[-1]}')
    print(f'  最后3行收盘价: {df["收盘"].iloc[-3:].tolist()}')
