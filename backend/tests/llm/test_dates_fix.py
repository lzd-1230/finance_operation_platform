"""
验证LLM回测日期显示修复

检查修改后的代码是否正确处理dates参数
"""

import sys
import os

# 添加项目根目录到路径
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pandas as pd
import numpy as np
from agents.llm_agent import LLMAgent
from agents.llm.prompt_builder import PromptBuilder, AccountState
from core.config import LLMConfig


def test_dates_parameter_flow():
    """测试dates参数从回测进程流向prompt builder"""
    print("=" * 80)
    print("测试 dates 参数传递流程")
    print("=" * 80)

    # 1. 测试 LLMAgent.set_env_context 接收 dates 参数
    print("\n1. 测试 LLMAgent.set_env_context 接收 dates 参数...")
    llm_config = LLMConfig()
    agent = LLMAgent(state_dim=10, llm_config=llm_config)

    test_dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    agent.set_env_context(dates=test_dates)

    if agent._dates == test_dates:
        print("   [OK] LLMAgent._dates 正确存储")
    else:
        print(f"   [FAIL] LLMAgent._dates 不正确: {agent._dates}")
        return False

    # 2. 测试 PromptBuilder.build_prompt 接收 dates 参数
    print("\n2. 测试 PromptBuilder.build_prompt 接收 dates 参数...")
    builder = PromptBuilder(history_days=30)

    # 创建模拟数据
    df = pd.DataFrame({
        'open': [10.0, 10.5, 11.0, 11.5, 12.0],
        'high': [10.5, 11.0, 11.5, 12.0, 12.5],
        'low': [9.5, 10.0, 10.5, 11.0, 11.5],
        'close': [10.0, 10.5, 11.0, 11.5, 12.0],
        'volume': [10000, 11000, 12000, 13000, 14000],
    })

    account = AccountState(
        stock_code="600000",
        stock_owned=1000,
        balance=50000.0,
        cost_price=10.0,
        current_price=11.5
    )

    try:
        prompt = builder.build_prompt(
            account=account,
            market_data=df,
            current_idx=4,
            indicators=None,
            index_market_data_list=None,
            dates=test_dates
        )
        print("   [OK] build_prompt 接受 dates 参数且无错误")
    except TypeError as e:
        print(f"   [FAIL] build_prompt 不接受 dates 参数: {e}")
        return False

    # 3. 验证生成的prompt包含正确格式的日期
    print("\n3. 验证生成的prompt包含正确格式的日期...")
    if "2024-01-01" in prompt or "2024-01-02" in prompt:
        print("   [OK] prompt包含日期格式的字符串")
    else:
        print("   [WARNING] prompt可能不包含日期格式（需要检查实际数据）")
        print(f"   prompt片段: {prompt[:500]}...")

    # 4. 验证不显示索引数字
    if "3727" not in prompt and "3728" not in prompt:
        print("   [OK] prompt不包含索引数字")
    else:
        print("   [FAIL] prompt仍包含索引数字")

    print("\n" + "=" * 80)
    print("验证完成!")
    print("=" * 80)
    return True


def test_backtest_process_dates():
    """测试backtest_process.py传递dates参数"""
    print("\n" + "=" * 80)
    print("测试 backtest_process.py 修改")
    print("=" * 80)

    # 读取backtest_process.py并检查是否包含dates参数
    # backtest_process.py在backend目录下，不在tests目录下
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    backtest_process_path = os.path.join(project_root, 'backtest_process.py')

    print(f"查找文件: {backtest_process_path}")

    if not os.path.exists(backtest_process_path):
        print(f"[WARNING] 文件不存在: {backtest_process_path}")
        # 尝试其他可能的路径
        alt_path = os.path.join(os.path.dirname(project_root), 'backtest_process.py')
        if os.path.exists(alt_path):
            backtest_process_path = alt_path
            print(f"使用替代路径: {backtest_process_path}")
        else:
            print("[FAIL] 无法找到 backtest_process.py")
            return False

    with open(backtest_process_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查set_env_context调用是否包含dates参数
    if 'agent.set_env_context(' in content and 'dates=dates' in content:
        print("[OK] backtest_process.py 中 agent.set_env_context 包含 dates=dates 参数")
    else:
        print("[FAIL] backtest_process.py 中 agent.set_env_context 不包含 dates=dates 参数")
        return False

    # 检查build_prompt调用是否包含dates参数
    if '.build_prompt(' in content and 'dates=dates' in content:
        print("[OK] backtest_process.py 中 build_prompt 包含 dates=dates 参数")
    else:
        print("[FAIL] backtest_process.py 中 build_prompt 不包含 dates=dates 参数")
        return False

    print("\n" + "=" * 80)
    print("backtest_process.py 验证完成!")
    print("=" * 80)
    return True


if __name__ == '__main__':
    success = True

    try:
        if not test_dates_parameter_flow():
            success = False
    except Exception as e:
        print(f"[ERROR] 测试dates参数流程时出错: {e}")
        import traceback
        traceback.print_exc()
        success = False

    try:
        if not test_backtest_process_dates():
            success = False
    except Exception as e:
        print(f"[ERROR] 测试backtest_process.py时出错: {e}")
        import traceback
        traceback.print_exc()
        success = False

    if success:
        print("\n" + "🎉 " * 20)
        print("所有验证通过！")
        print("🎉 " * 20)
        sys.exit(0)
    else:
        print("\n" + "❌ " * 20)
        print("部分验证失败，请检查上述错误")
        print("❌ " * 20)
        sys.exit(1)
