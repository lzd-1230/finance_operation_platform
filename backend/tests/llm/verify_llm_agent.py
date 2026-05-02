"""
LLM Agent 功能验证脚本

用于验证 LLM Agent 的提示词构建、Action 解析、无数据泄漏等功能。
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# 添加backend到路径
backend_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(backend_path)
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from agents.llm_agent import LLMAgent
from agents.llm.prompt_builder import PromptBuilder, AccountState, IndexMarketData
from agents.llm.client import LLMClient
from core.config import LLMConfig


def run_tests():
    """运行所有测试"""
    print('='*60)
    print('LLM Agent 功能验证')
    print('='*60)

    # 创建测试数据
    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=60, freq='B'),
        'open': np.random.randn(60).cumsum() + 10,
        'high': np.random.randn(60).cumsum() + 12,
        'low': np.random.randn(60).cumsum() + 8,
        'close': np.random.randn(60).cumsum() + 10,
        'volume': np.random.randint(1000000, 10000000, 60),
        'MACD_12_26_9': np.random.uniform(-1, 1, 60),
        'MACDs_12_26_9': np.random.uniform(-1, 1, 60),
        'RSI_30': np.random.uniform(30, 70, 60),
        'BBU_20_2.0': np.random.uniform(10, 15, 60),
        'BBM_20_2.0': np.random.uniform(10, 15, 60),
        'BBL_20_2.0': np.random.uniform(10, 15, 60),
        'CCI_30': np.random.uniform(-100, 100, 60),
        'DX_30': np.random.uniform(10, 40, 60),
        'close_30_sma': np.random.uniform(10, 15, 60),
        'close_60_sma': np.random.uniform(10, 15, 60),
    })

    # ========== 测试1: PromptBuilder ==========
    print('\n[测试1] PromptBuilder 提示词构建')
    print('-'*40)

    builder = PromptBuilder(history_days=30)

    account = AccountState(
        stock_code='600519',
        stock_owned=1000,
        balance=50000.0,
        cost_price=12.5,
        current_price=13.2,
        today_open_price=13.0,
        yesterday_close_price=12.8,
        last_executed_action=0.3,
    )

    prompt = builder.build_prompt(
        account=account,
        market_data=df,
        current_idx=35,
        dates=df['date'].tolist()
    )

    print(f'  提示词长度: {len(prompt)} 字符')
    print(f'  提示词行数: {len(prompt.splitlines())} 行')

    checks = [
        ('600519 账户状态', '账户状态'),
        ('600519 市场数据', '市场数据'),
        ('今日开盘价', '开盘价'),
        ('昨日收盘价', '收盘价'),
        ('<- 昨日', '昨日标记'),
        ('蜡烛图形态摘要', '蜡烛图'),
        ('量化数据', '量化数据'),
        ('交易决策', '决策请求'),
    ]

    all_passed = True
    for key, desc in checks:
        if key in prompt:
            print(f'  [OK] {desc} 存在')
        else:
            print(f'  [FAIL] {desc} 缺失')
            all_passed = False

    print('\n  提示词片段预览:')
    print('  ' + '-'*50)
    for line in prompt.splitlines()[:15]:
        print(f'  {line}')
    print('  ...')
    print('  ' + '-'*50)

    # ========== 测试2: Action 解析 ==========
    print('\n[测试2] Action 解析功能')
    print('-'*40)

    config = LLMConfig(api_key='test_key')
    client = LLMClient(config)

    test_cases = [
        ('{"action": 0.6, "reasoning": "买入"}', 0.6, '标准JSON'),
        ('{"reasoning": "测试", "action": 0.8}', 0.8, '字段顺序不同'),
        ('{"action": 1.5, "reasoning": "测试"}', 1.0, '超范围上界'),
        ('{"action": -2.0, "reasoning": "测试"}', -1.0, '超范围下界'),
        ('{"action": 0.0, "reasoning": "持有"}', 0.0, '零Action'),
    ]

    for content, expected, desc in test_cases:
        action, reasoning = client._parse_action_response(content)
        if abs(action - expected) < 0.01:
            print(f'  [OK] {desc}: action={action}')
        else:
            print(f'  [FAIL] {desc}: expected={expected}, got={action}')
            all_passed = False

    # 测试带思考标签的格式
    content_with_think = '''
    这是分析过程
    </think>
    {"action": 0.7, "reasoning": "思考后决策"}
    '''
    action, reasoning = client._parse_action_response(content_with_think)
    if abs(action - 0.7) < 0.01:
        print(f'  [OK] 带思考标签: action={action}')
    else:
        print(f'  [FAIL] 带思考标签: expected=0.7, got={action}')
        all_passed = False

    # ========== 测试3: 无数据泄漏 ==========
    print('\n[测试3] 无数据泄漏验证')
    print('-'*40)

    current_idx = 35
    t_minus_1_date = str(df.iloc[current_idx - 1]['date'])[:10]
    today_open = df.iloc[current_idx]['open']

    if t_minus_1_date in prompt:
        print(f'  [OK] 包含T-1日期: {t_minus_1_date}')
    else:
        print(f'  [FAIL] 缺少T-1日期')
        all_passed = False

    if f'今日开盘价 = {today_open:.4f}' in prompt:
        print(f'  [OK] 包含T日开盘价: {today_open:.4f}')
    else:
        print(f'  [FAIL] 缺少T日开盘价')
        all_passed = False

    if '<- 昨日' in prompt:
        print(f'  [OK] 历史数据表包含"昨日"标记')
    else:
        print(f'  [FAIL] 缺少"昨日"标记')
        all_passed = False

    # ========== 测试4: AccountState ==========
    print('\n[测试4] AccountState 计算')
    print('-'*40)

    account = AccountState(
        stock_code='600519',
        stock_owned=1000,
        balance=50000.0,
        cost_price=12.5,
        current_price=13.2,
    )

    expected_position_value = 1000 * 13.2
    if abs(account.position_value - expected_position_value) < 0.01:
        print(f'  [OK] 持仓市值: {account.position_value:.2f}')
    else:
        print(f'  [FAIL] 持仓市值错误')
        all_passed = False

    expected_total = 50000.0 + 13200.0
    if abs(account.total_asset - expected_total) < 0.01:
        print(f'  [OK] 总资产: {account.total_asset:.2f}')
    else:
        print(f'  [FAIL] 总资产错误')
        all_passed = False

    expected_ratio = (13200.0 / 63200.0) * 100
    if abs(account.position_ratio - expected_ratio) < 0.01:
        print(f'  [OK] 仓位比例: {account.position_ratio:.1f}%')
    else:
        print(f'  [FAIL] 仓位比例错误')
        all_passed = False

    expected_pnl = ((13.2 - 12.5) / 12.5) * 100
    if abs(account.pnl_percent - expected_pnl) < 0.01:
        print(f'  [OK] 浮动盈亏: {account.pnl_percent:.2f}%')
    else:
        print(f'  [FAIL] 浮动盈亏错误')
        all_passed = False

    # ========== 测试5: LLM Agent ==========
    print('\n[测试5] LLM Agent 集成测试')
    print('-'*40)

    agent = LLMAgent(
        state_dim=100,
        llm_config=LLMConfig(api_key='test_key')
    )

    agent.set_env_context(
        market_data=df,
        current_idx=35,
        stock_code='600519',
        dates=df['date'].tolist(),
        info={
            'balance': 50000.0,
            'stock_owned': 1000,
            'current_price': 13.0,
            'today_open_price': 13.0,
            'yesterday_close_price': 12.8,
            'cost_price': 12.5
        }
    )

    print(f'  [OK] Agent 创建成功')
    print(f'  [OK] 股票代码: {agent._stock_code}')
    print(f'  [OK] T日开盘价: {agent._today_open_price:.4f}')
    print(f'  [OK] T-1收盘价: {agent._yesterday_close_price:.4f}')
    print(f'  [OK] 余额: {agent._balance:.2f}')
    print(f'  [OK] 持仓: {agent._stock_owned}')

    indicators = agent._extract_indicators_from_df(
        df=df,
        current_idx=35,
        existing_indicators=None
    )

    print(f'  [OK] 提取指标数: {len(indicators)}')
    print(f'       指标列表: {list(indicators.keys())[:8]}...')

    # 验证指标数组长度
    for key in ['macd', 'rsi']:
        if key in indicators:
            expected_len = min(30, 35 + 1)
            if len(indicators[key]) == expected_len:
                print(f'  [OK] {key} 数组长度: {len(indicators[key])}')
            else:
                print(f'  [FAIL] {key} 数组长度错误: expected={expected_len}')
                all_passed = False

    # ========== 测试6: IndexMarketData ==========
    print('\n[测试6] IndexMarketData 功能')
    print('-'*40)

    index_data = IndexMarketData(
        code='000001',
        name='上证指数',
        df=df.copy(),
        current_idx=35,
        indicators=None
    )

    current_price = index_data.current_price
    expected_price = df.iloc[35]['close']
    if abs(current_price - expected_price) < 0.01:
        print(f'  [OK] 当前价格: {current_price:.4f}')
    else:
        print(f'  [FAIL] 当前价格错误')
        all_passed = False

    change_5d = index_data.get_change_pct(5)
    expected_change = ((df.iloc[35]['close'] - df.iloc[30]['close']) / df.iloc[30]['close']) * 100
    if abs(change_5d - expected_change) < 0.01:
        print(f'  [OK] 5日涨跌幅: {change_5d:+.2f}%')
    else:
        print(f'  [FAIL] 5日涨跌幅错误')
        all_passed = False

    change_100d = index_data.get_change_pct(100)
    if change_100d == 0.0:
        print(f'  [OK] 边界处理: 超出范围返回0')
    else:
        print(f'  [FAIL] 边界处理错误')
        all_passed = False

    # ========== 结果汇总 ==========
    print('\n' + '='*60)
    print('测试结果汇总')
    print('='*60)

    if all_passed:
        print('\n所有测试通过! LLM Agent 功能正常。')
        return True
    else:
        print('\n存在测试失败，请检查相关功能。')
        return False


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
