"""
LLM Agent 功能快速验证脚本
直接在backend目录下运行: python tests/llm/quick_verify.py
"""

import sys
import os

# 确保backend在路径中
backend_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import numpy as np
import pandas as pd

def main():
    print('='*60)
    print('LLM Agent 功能快速验证')
    print('='*60)

    # ========== 导入模块 ==========
    print('\n[1] 导入模块...')
    try:
        from agents.llm_agent import LLMAgent
        from agents.llm.prompt_builder import PromptBuilder, AccountState, IndexMarketData
        from agents.llm.client import LLMClient
        from core.config import LLMConfig
        print('    [OK] 所有模块导入成功')
    except Exception as e:
        print(f'    [FAIL] 导入错误: {e}')
        return False

    # ========== 测试 PromptBuilder ==========
    print('\n[2] 测试 PromptBuilder...')
    try:
        builder = PromptBuilder(history_days=30)
        print('    [OK] PromptBuilder 创建成功')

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
        })

        account = AccountState(
            stock_code='600519',
            stock_owned=1000,
            balance=50000.0,
            cost_price=12.5,
            current_price=13.2,
            today_open_price=13.0,
            yesterday_close_price=12.8,
        )

        prompt = builder.build_prompt(
            account=account,
            market_data=df,
            current_idx=35,
            dates=df['date'].tolist()
        )

        print(f'    [OK] 提示词构建成功: {len(prompt)} 字符')
        assert '600519 账户状态' in prompt, '缺少账户状态'
        assert '600519 市场数据' in prompt, '缺少市场数据'
        assert '今日开盘价' in prompt, '缺少开盘价'
        assert '<- 昨日' in prompt, '缺少昨日标记'
        print('    [OK] 提示词内容验证通过')
    except Exception as e:
        print(f'    [FAIL] PromptBuilder 错误: {e}')
        return False

    # ========== 测试 Action 解析 ==========
    print('\n[3] 测试 Action 解析...')
    try:
        config = LLMConfig(api_key='test_key')
        client = LLMClient(config)

        test_cases = [
            ('{"action": 0.6, "reasoning": "买入"}', 0.6),
            ('{"action": 1.5, "reasoning": "测试"}', 1.0),
            ('{"action": -2.0, "reasoning": "测试"}', -1.0),
        ]

        for content, expected in test_cases:
            action, _ = client._parse_action_response(content)
            assert abs(action - expected) < 0.01, f'期望{expected},得到{action}'
            print(f'    [OK] {content[:30]}... -> {action}')
    except Exception as e:
        print(f'    [FAIL] Action解析错误: {e}')
        return False

    # ========== 测试 LLM Agent ==========
    print('\n[4] 测试 LLM Agent...')
    try:
        agent = LLMAgent(
            state_dim=100,
            llm_config=LLMConfig(api_key='test_key')
        )
        print('    [OK] LLMAgent 创建成功')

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

        assert agent._stock_code == '600519', '股票代码错误'
        assert abs(agent._today_open_price - 13.0) < 0.01, '开盘价错误'
        assert abs(agent._yesterday_close_price - 12.8) < 0.01, '收盘价错误'
        print('    [OK] Agent 上下文设置正确')

        indicators = agent._extract_indicators_from_df(
            df=df, current_idx=35, existing_indicators=None
        )
        print(f'    [OK] 提取指标: {list(indicators.keys())[:5]}...')
    except Exception as e:
        print(f'    [FAIL] LLM Agent 错误: {e}')
        return False

    # ========== 测试 AccountState ==========
    print('\n[5] 测试 AccountState...')
    try:
        account = AccountState(
            stock_code='600519',
            stock_owned=1000,
            balance=50000.0,
            cost_price=12.5,
            current_price=13.2,
        )

        assert abs(account.position_value - 13200.0) < 0.01, '持仓市值错误'
        assert abs(account.total_asset - 63200.0) < 0.01, '总资产错误'
        assert abs(account.position_ratio - 20.89) < 0.5, '仓位比例错误'
        assert abs(account.pnl_percent - 5.6) < 0.1, '浮动盈亏错误'
        print('    [OK] AccountState 计算正确')
    except Exception as e:
        print(f'    [FAIL] AccountState 错误: {e}')
        return False

    # ========== 测试 IndexMarketData ==========
    print('\n[6] 测试 IndexMarketData...')
    try:
        index_data = IndexMarketData(
            code='000001',
            name='上证指数',
            df=df,
            current_idx=35,
            indicators=None
        )

        change_5d = index_data.get_change_pct(5)
        print(f'    [OK] 5日涨跌幅: {change_5d:+.2f}%')

        boundary = index_data.get_change_pct(100)
        assert boundary == 0.0, '边界处理错误'
        print('    [OK] IndexMarketData 功能正常')
    except Exception as e:
        print(f'    [FAIL] IndexMarketData 错误: {e}')
        return False

    # ========== 结果 ==========
    print('\n' + '='*60)
    print('所有测试通过!')
    print('='*60)
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
