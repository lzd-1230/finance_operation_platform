"""
测试脚本：验证PromptBuilder输出的原始数据格式
读取真实数据并输出prompt供核对
"""

import sys
import os

# 添加项目根目录到路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pandas as pd
import numpy as np
from agents.llm.prompt_builder import PromptBuilder, AccountState, IndexMarketData


def load_stock_data(stock_code: str, dataset_type: str = 'train') -> pd.DataFrame:
    """加载股票数据"""
    base_path = os.path.join(backend_dir, 'database')

    if dataset_type == 'train':
        file_path = os.path.join(base_path, 'trainDataset', f'{stock_code}.csv')
    elif dataset_type == 'test':
        file_path = os.path.join(base_path, 'testDataset', f'{stock_code}.csv')
    else:
        file_path = os.path.join(base_path, 'stockData', f'{stock_code}.csv')

    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    else:
        raise FileNotFoundError(f"找不到文件: {file_path}")


def test_prompt_builder():
    """测试PromptBuilder输出"""

    print("=" * 80)
    print("测试 PromptBuilder 原始数据输出")
    print("=" * 80)

    # 加载股票数据
    stock_code = '600019'
    print(f"\n加载股票数据: {stock_code}")

    try:
        df = load_stock_data(stock_code, 'train')
        print(f"数据加载成功，共 {len(df)} 行")
        print(f"列名: {df.columns.tolist()[:10]}...")  # 只显示前10个
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    # 选择一个中间位置作为当前索引
    current_idx = min(100, len(df) - 1)
    print(f"\n当前索引: {current_idx}")

    # 获取当前价格
    close_col = '收盘' if '收盘' in df.columns else 'close'
    current_price = float(df.iloc[current_idx][close_col])
    print(f"当前价格: {current_price}")

    # 创建账户状态
    account = AccountState(
        stock_code=stock_code,
        stock_owned=1000,
        balance=50000.0,
        cost_price=current_price * 0.95,
        current_price=current_price
    )

    # 创建PromptBuilder并生成prompt
    builder = PromptBuilder(history_days=30)

    # 准备dates列表（如果数据中有日期列）
    dates = None
    date_col = 'date' if 'date' in df.columns else ('日期' if '日期' in df.columns else None)
    if date_col:
        dates = df[date_col].tolist()

    prompt = builder.build_prompt(
        account=account,
        market_data=df,
        current_idx=current_idx,
        indicators=None,
        index_market_data_list=None,
        dates=dates
    )

    # 验证prompt包含必要部分
    required_sections = ['=== 账户状态 ===', '=== 市场数据 ===']
    for section in required_sections:
        if section in prompt:
            print(f"[OK] {section} 存在")
        else:
            print(f"[FAIL] {section} 不存在")

    # 保存到文件
    output_file = os.path.join(os.path.dirname(__file__), 'prompt_output.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(prompt)
    print(f"\nPrompt已保存到: {output_file}")


def test_raw_sections_only():
    """仅测试新增的原始数据部分"""

    print("\n" + "=" * 80)
    print("单独测试原始数据部分")
    print("=" * 80)

    stock_code = '600019'
    try:
        df = load_stock_data(stock_code, 'train')
    except FileNotFoundError:
        print("[SKIP] 测试数据文件不存在")
        return

    current_idx = min(50, len(df) - 1)
    builder = PromptBuilder(history_days=30)

    # 准备dates列表
    dates = None
    date_col = 'date' if 'date' in df.columns else ('日期' if '日期' in df.columns else None)
    if date_col:
        dates = df[date_col].tolist()

    # 测试原始市场数据
    print("\n--- _build_raw_market_data_section ---")
    raw_market = builder._build_raw_market_data_section(df, current_idx, dates=dates)
    print(f"生成了 {len(raw_market)} 字符")

    # 测试简化版量化数据
    print("\n--- _build_quant_section_simplified ---")
    quant_simplified = builder._build_quant_section_simplified(df, current_idx, {})
    print(f"生成了 {len(quant_simplified)} 字符")


if __name__ == '__main__':
    print("开始测试...\n")

    # 完整prompt测试
    test_prompt_builder()

    # 单独部分测试
    test_raw_sections_only()

    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)
