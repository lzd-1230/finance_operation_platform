"""
测试脚本：验证LLM回测索引越界问题

问题现象：
- LLM回测报错 "single positional indexer is out-of-bounds"
- 发生在 raw_df.iloc[start_idx] 访问时
"""

import os
import sys
import pandas as pd

# Add parent directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.config import SystemConfig
from data_sources.preprocessor import load_stock_data


def test_index_alignment():
    """测试 df 和 raw_df 的索引对齐问题"""

    config = SystemConfig()
    stock_code = "601919"
    dataset = "test"
    start_index = 60
    end_index = 854
    seq_length = 60

    # 1. 加载 df（统一加载器）
    df, dates, dropped_rows = load_stock_data(
        stock_code=stock_code,
        dataset=dataset,
        stock_data_path=config.paths.stock_data_path,
        feature_names=None,
        return_dates=True
    )
    print(f"df 长度: {len(df)}, warmup rows dropped: {dropped_rows}")

    # 2. 加载 raw_df（backtest_process.py 的方式）
    raw_df = pd.read_csv(os.path.join(config.paths.stock_data_path, f"{stock_code}.csv"))
    print(f"raw_df 原始长度: {len(raw_df)}")

    # 跳过warmup行
    raw_df = raw_df.iloc[dropped_rows:].reset_index(drop=True)
    print(f"raw_df 跳过warmup后长度: {len(raw_df)}")

    # 按dataset切分
    if dataset == "test":
        split_idx = int(len(raw_df) * 0.8)
        raw_df = raw_df.iloc[split_idx:].reset_index(drop=True)
        print(f"raw_df 切分后长度: {len(raw_df)}, split_idx: {split_idx}")

    # 3. 验证索引范围
    start_idx = max(start_index, seq_length)
    end_idx = min(end_index, len(df))

    print(f"\n索引范围计算:")
    print(f"  start_idx (基于df): {start_idx}")
    print(f"  end_idx (基于df): {end_idx}")
    print(f"  total_steps: {end_idx - start_idx}")

    print(f"\n索引边界检查:")
    print(f"  df 有效索引范围: 0 ~ {len(df) - 1}")
    print(f"  raw_df 有效索引范围: 0 ~ {len(raw_df) - 1}")

    # 4. 测试越界访问
    print(f"\n越界测试:")
    try:
        _ = df.iloc[start_idx]
        print(f"  [OK] df.iloc[{start_idx}] 可访问")
    except IndexError as e:
        print(f"  [FAIL] df.iloc[{start_idx}] 越界: {e}")
        return False

    try:
        _ = raw_df.iloc[start_idx]
        print(f"  [OK] raw_df.iloc[{start_idx}] 可访问")
    except IndexError as e:
        print(f"  [FAIL] raw_df.iloc[{start_idx}] 越界: {e}")
        return False

    # 5. 分析问题
    print(f"\n===== 问题分析 =====")
    if len(raw_df) <= start_idx:
        print(f"[ISSUE] 发现问题: raw_df 长度 ({len(raw_df)}) <= start_idx ({start_idx})")
        print(f"   原因: raw_df 切分后索引重置，但 start_idx 仍基于原始索引")
        return False
    else:
        print(f"[OK] 索引范围正常")

    return True


def test_proposed_fix():
    """测试修复方案：不重置索引或使用映射"""

    print("\n===== 修复方案测试 =====")
    print("建议: raw_df 和 df 使用相同的切分逻辑，保持索引一致")


if __name__ == "__main__":
    print("=" * 60)
    print("LLM回测索引越界问题诊断")
    print("=" * 60)

    result = test_index_alignment()
    test_proposed_fix()

    if result:
        print("\n[PASS] 索引测试通过")
    else:
        print("\n[FAIL] 存在索引问题")
