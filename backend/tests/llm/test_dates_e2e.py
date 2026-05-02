"""
端到端测试：验证LLM回测中的日期显示

创建一个模拟回测场景，验证prompt中的日期显示是否正确
"""

import sys
import os

# 添加项目根目录到路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pandas as pd
import numpy as np
from agents.llm_agent import LLMAgent
from agents.llm.prompt_builder import PromptBuilder, AccountState
from core.config import LLMConfig


def create_mock_data_with_dates():
    """创建包含日期的模拟数据"""
    dates = pd.date_range(start='2024-01-01', periods=50, freq='D')

    df = pd.DataFrame({
        'date': [d.strftime('%Y-%m-%d') for d in dates],
        'open': np.random.uniform(10, 12, 50),
        'high': np.random.uniform(11, 13, 50),
        'low': np.random.uniform(9, 11, 50),
        'close': np.random.uniform(10, 12, 50),
        'volume': np.random.randint(10000, 20000, 50),
    })

    # 添加一些技术指标
    df['MACD_12_26_9'] = np.random.uniform(-0.5, 0.5, 50)
    df['MACDs_12_26_9'] = np.random.uniform(-0.3, 0.3, 50)
    df['RSI_30'] = np.random.uniform(20, 80, 50)

    return df, [d.strftime('%Y-%m-%d') for d in dates]


def test_prompt_date_display():
    """测试prompt中的日期显示"""
    print("=" * 80)
    print("测试LLM回测日期显示修复")
    print("=" * 80)

    # 创建模拟数据
    df, dates = create_mock_data_with_dates()
    print(f"\n1. 创建模拟数据: {len(df)} 行, 日期范围 {dates[0]} 至 {dates[-1]}")

    # 初始化Agent和PromptBuilder
    llm_config = LLMConfig()
    agent = LLMAgent(state_dim=df.shape[1], llm_config=llm_config)
    builder = PromptBuilder(history_days=10)

    # 设置环境上下文
    current_idx = 40  # 选择中间位置
    agent.set_env_context(
        market_data=df,
        current_idx=current_idx,
        stock_code="600000",
        dates=dates
    )
    print(f"\n2. 设置Agent环境上下文: current_idx={current_idx}")

    # 创建账户状态
    account = AccountState(
        stock_code="600000",
        stock_owned=1000,
        balance=50000.0,
        cost_price=10.5,
        current_price=float(df.iloc[current_idx]['close'])
    )

    # 构建prompt
    prompt = builder.build_prompt(
        account=account,
        market_data=df,
        current_idx=current_idx,
        indicators=None,
        index_market_data_list=None,
        dates=dates
    )
    print(f"\n3. 构建prompt: {len(prompt)} 字符")

    # 验证日期显示
    print("\n4. 验证日期显示:")

    # 检查是否包含真实日期格式
    date_count = 0
    for date in dates[-10:]:  # 检查最后10天
        if date in prompt:
            date_count += 1

    if date_count > 0:
        print(f"   [OK] prompt包含 {date_count} 个真实日期")
    else:
        print("   [FAIL] prompt不包含真实日期")

    # 检查是否显示索引数字（不应该显示）
    index_numbers = [str(i) for i in range(len(df))]
    index_in_prompt = [num for num in index_numbers if num in prompt and len(num) >= 4]

    if not index_in_prompt:
        print("   [OK] prompt不包含索引数字")
    else:
        print(f"   [WARNING] prompt可能包含索引数字: {index_in_prompt[:5]}...")

    # 检查市场数据表格部分
    market_section_start = prompt.find("=== 600000 市场数据 ===")
    market_section_end = prompt.find("===", market_section_start + 10)
    if market_section_end == -1:
        market_section_end = len(prompt)

    market_section = prompt[market_section_start:market_section_end]

    print("\n5. 市场数据部分示例（前500字符）:")
    print("-" * 80)
    print(market_section[:500])
    print("-" * 80)

    # 验证关键元素
    print("\n6. 关键元素验证:")
    checks = {
        "包含日期标题": "日期" in market_section,
        "包含开盘价": "开盘" in market_section,
        "包含收盘价": "收盘" in market_section,
        "包含今日开盘价": "今日开盘价" in market_section,
        "包含昨日收盘价": "昨日收盘价" in market_section,
    }

    for check_name, result in checks.items():
        status = "[OK]" if result else "[FAIL]"
        print(f"   {status} {check_name}")

    all_passed = all(checks.values())

    print("\n" + "=" * 80)
    if all_passed:
        print("✅ 日期显示修复验证成功！")
    else:
        print("❌ 日期显示修复验证失败！")
    print("=" * 80)

    return all_passed


if __name__ == '__main__':
    try:
        success = test_prompt_date_display()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] 测试过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
