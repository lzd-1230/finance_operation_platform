"""
基本面数据相关测试

测试覆盖：
1. 静态/动态基本面数据分离
2. 缓存策略
3. 提示词格式
4. 数据时效性标注
"""

import pytest
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import json

# 添加backend目录到路径
# __file__ = backend/tests/data_sources/test_fundamental.py
# Path(__file__).parent = backend/tests/data_sources/
# Path(__file__).parent.parent = backend/tests/
# Path(__file__).parent.parent.parent = backend/
backend_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_dir))

# 清除可能存在的旧缓存
import importlib
if 'data_sources' in sys.modules:
    importlib.reload(sys.modules['data_sources'])

# 导入模块
from data_sources.fundamental import (
    StaticFundamentalData,
    DynamicFundamentalData,
    FundamentalSummary,
    MockFundamentalProvider,
    AKShareFundamentalProvider,
    get_fundamental_provider
)
from agents.llm.prompt_builder import PromptBuilder, AccountState
from core.config import LLMConfig
from agents.llm_agent import LLMAgent


class TestFundamentalDataStructures:
    """测试基本面数据结构"""

    def test_static_fundamental_data_creation(self):
        """测试静态基本面数据创建"""
        static = StaticFundamentalData(
            roe={'value': 0.335, 'period': '2023Q3', 'publish_date': '2023-11-20'},
            gross_margin={'value': 0.915, 'period': '2023Q3'},
            net_margin={'value': 0.512, 'period': '2023Q3'},
            revenue_growth={'value': 0.185, 'period': '2023Q3', 'yoy': True},
            profit_growth={'value': 0.152, 'period': '2023Q3', 'yoy': True},
            debt_ratio={'value': 0.203, 'period': '2023Q3'},
            dividend_history=[
                {'year': 2023, 'dps': 2.5, 'payout_ratio': 45.0},
                {'year': 2022, 'dps': 2.2, 'payout_ratio': 43.0},
            ],
            report_date='2023Q3',
            publish_date='2023-11-20',
            data_source='akshare'
        )

        assert static.roe['value'] == 0.335
        assert static.roe['period'] == '2023Q3'
        assert static.gross_margin['value'] == 0.915
        assert len(static.dividend_history) == 2
        assert static.data_source == 'akshare'

    def test_dynamic_fundamental_data_creation(self):
        """测试动态基本面数据创建"""
        dynamic = DynamicFundamentalData(
            pe_ttm={'value': 28.5, 'update_time': '2024-01-15 16:00'},
            pe_ttm_percentile={'value': 45.0, 'period': '5年'},
            pb={'value': 8.2, 'update_time': '2024-01-15 16:00'},
            dividend_yield={'value': 0.015, 'update_time': '2024-01-15 16:00'},
            total_mv={'value': 22000, 'unit': '亿', 'update_time': '2024-01-15 16:00'},
            update_time='2024-01-15 16:00'
        )

        assert dynamic.pe_ttm['value'] == 28.5
        assert dynamic.pe_ttm_percentile['value'] == 45.0
        assert dynamic.total_mv['value'] == 22000
        assert dynamic.total_mv['unit'] == '亿'

    def test_fundamental_summary_creation(self):
        """测试完整基本面汇总创建"""
        summary = FundamentalSummary(
            stock_code='600519',
            stock_name='贵州茅台',
            static=StaticFundamentalData(
                roe={'value': 0.335, 'period': '2023Q3', 'publish_date': '2023-11-20'},
                gross_margin={'value': 0.915, 'period': '2023Q3'},
                report_date='2023Q3',
                publish_date='2023-11-20'
            ),
            dynamic=DynamicFundamentalData(
                pe_ttm={'value': 28.5, 'update_time': '2024-01-15'},
                pe_ttm_percentile={'value': 45.0, 'period': '5年'}
            ),
            data_age_info={
                'static': '财报数据: 2023-11-20',
                'dynamic': '估值数据: 2024-01-15'
            }
        )

        assert summary.stock_code == '600519'
        assert summary.stock_name == '贵州茅台'
        assert summary.static.roe['value'] == 0.335
        assert summary.dynamic.pe_ttm['value'] == 28.5


class TestFundamentalSummaryMethods:
    """测试FundamentalSummary的方法"""

    def test_quality_summary_generation(self):
        """测试企业质量摘要生成"""
        summary = FundamentalSummary(
            stock_code='600519',
            static=StaticFundamentalData(
                roe={'value': 0.335, 'period': '2023Q3', 'publish_date': '2023-11-20'},
                gross_margin={'value': 0.915, 'period': '2023Q3'},
                revenue_growth={'value': 0.185, 'period': '2023Q3', 'yoy': True},
                profit_growth={'value': 0.152, 'period': '2023Q3', 'yoy': True},
                debt_ratio={'value': 0.203, 'period': '2023Q3'},
                dividend_history=[
                    {'year': 2023, 'dps': 2.5, 'payout_ratio': 45.0},
                    {'year': 2022, 'dps': 2.2, 'payout_ratio': 43.0},
                    {'year': 2021, 'dps': 2.0, 'payout_ratio': 42.0},
                ],
                report_date='2023Q3',
                publish_date='2023-11-20'
            ),
            dynamic=DynamicFundamentalData(
                pe_ttm={'value': 28.5, 'update_time': '2024-01-15'}
            )
        )

        quality_text = summary.get_quality_summary()

        # 验证关键内容
        assert '企业质量锚点' in quality_text
        assert 'ROE' in quality_text
        assert '护城河评估' in quality_text
        assert '数据时效提示' in quality_text

    def test_quality_summary_no_data(self):
        """测试无数据时的质量摘要"""
        summary = FundamentalSummary(stock_code='000000')
        quality_text = summary.get_quality_summary()

        assert '基本面数据不可用' in quality_text

    def test_valuation_summary_generation(self):
        """测试估值动态摘要生成"""
        summary = FundamentalSummary(
            stock_code='600519',
            static=StaticFundamentalData(
                industry={'name': '白酒', 'pe': 32.1, 'pb': 6.5}
            ),
            dynamic=DynamicFundamentalData(
                pe_ttm={'value': 28.5, 'update_time': '2024-01-15'},
                pe_ttm_percentile={'value': 45.0, 'period': '5年'},
                pb={'value': 8.2, 'update_time': '2024-01-15'},
                dividend_yield={'value': 0.015, 'update_time': '2024-01-15'},
                total_mv={'value': 22000, 'unit': '亿', 'update_time': '2024-01-15'},
                update_time='2024-01-15'
            )
        )

        valuation_text = summary.get_valuation_summary()

        # 验证关键内容
        assert '估值动态' in valuation_text
        assert '当前状态' in valuation_text

    def test_quality_score_calculation(self):
        """测试质量评分计算"""
        # 高质量公司
        summary_high = FundamentalSummary(
            stock_code='600519',
            static=StaticFundamentalData(
                roe={'value': 0.335, 'period': '2023Q3'},
                gross_margin={'value': 0.915, 'period': '2023Q3'},
                debt_ratio={'value': 0.203, 'period': '2023Q3'},
                dividend_history=[
                    {'year': 2023, 'dps': 2.5, 'payout_ratio': 45.0},
                    {'year': 2022, 'dps': 2.2, 'payout_ratio': 43.0},
                    {'year': 2021, 'dps': 2.0, 'payout_ratio': 42.0},
                    {'year': 2020, 'dps': 1.8, 'payout_ratio': 40.0},
                    {'year': 2019, 'dps': 1.6, 'payout_ratio': 38.0},
                ]
            )
        )
        high_score = summary_high._calc_quality_score()
        assert high_score >= 80  # 应该得高分

        # 低质量公司
        summary_low = FundamentalSummary(
            stock_code='000000',
            static=StaticFundamentalData(
                roe={'value': 0.05, 'period': '2023Q3'},
                gross_margin={'value': 0.15, 'period': '2023Q3'},
                debt_ratio={'value': 0.80, 'period': '2023Q3'}
            )
        )
        low_score = summary_low._calc_quality_score()
        assert low_score < 60  # 应该得低分


class TestMockFundamentalProvider:
    """测试模拟基本面提供者"""

    def test_mock_provider_creation(self):
        """测试模拟提供者创建"""
        provider = MockFundamentalProvider()
        assert provider is not None

    def test_mock_provider_get_summary(self):
        """测试模拟提供者获取汇总"""
        provider = MockFundamentalProvider()

        # 测试白酒股
        summary = provider.get_fundamental_summary('600519')
        assert summary is not None
        assert summary.stock_code == '600519'
        assert summary.static is not None
        assert summary.static.roe['value'] == 0.335

        # 测试银行股
        summary = provider.get_fundamental_summary('000001')
        assert summary is not None
        assert summary.static.roe['value'] == 0.12

    def test_mock_provider_refresh(self):
        """测试模拟提供者刷新"""
        provider = MockFundamentalProvider()

        # 首次获取
        summary1 = provider.get_fundamental_summary('600519')

        # 刷新后获取（应该相同，因为是模拟数据）
        result = provider.refresh_data('600519')
        assert result is True

        summary2 = provider.get_fundamental_summary('600519')
        assert summary2 is not None


class TestFundamentalPromptBuilder:
    """测试基本面提示词构建"""

    def test_prompt_builder_fundamental_quality_section(self):
        """测试企业质量提示词section"""
        builder = PromptBuilder()

        fundamental_data = {
            'static': {
                'roe': {'value': 0.335, 'period': '2023Q3'},
                'gross_margin': {'value': 0.915, 'period': '2023Q3'},
                'revenue_growth': {'value': 0.185, 'period': '2023Q3', 'yoy': True},
                'profit_growth': {'value': 0.152, 'period': '2023Q3', 'yoy': True},
                'debt_ratio': {'value': 0.203, 'period': '2023Q3'},
                'dividend_history': [
                    {'year': 2023, 'dps': 2.5, 'payout_ratio': 45.0}
                ],
                'report_date': '2023Q3',
                'publish_date': '2023-11-20'
            },
            'dynamic': {
                'pe_ttm': {'value': 28.5},
                'pe_ttm_percentile': {'value': 45.0, 'period': '5年'},
                'pb': {'value': 8.2},
                'dividend_yield': {'value': 0.015}
            }
        }

        section = builder._build_fundamental_quality_section(fundamental_data)

        assert '企业质量锚点' in section
        assert '护城河评估' in section
        assert '最新财报' in section

    def test_prompt_builder_fundamental_valuation_section(self):
        """测试估值动态提示词section"""
        builder = PromptBuilder()

        fundamental_data = {
            'static': {},
            'dynamic': {
                'pe_ttm': {'value': 28.5},
                'pe_ttm_percentile': {'value': 45.0, 'period': '5年'},
                'pb': {'value': 8.2},
                'dividend_yield': {'value': 0.015},
                'update_time': '2024-01-15 16:00'
            }
        }

        section = builder._build_fundamental_valuation_section(fundamental_data)

        assert '估值动态' in section
        assert '当前状态' in section

    def test_build_prompt_with_fundamental_data(self):
        """测试完整提示词构建（包含基本面数据）"""
        builder = PromptBuilder()
        import pandas as pd
        import numpy as np

        # 创建账户状态
        account = AccountState(
            stock_code='600519',
            stock_owned=100,
            balance=50000,
            cost_price=1800,
            current_price=2000,
            today_open_price=1995,
            yesterday_close_price=1980
        )

        # 创建模拟市场数据
        dates = pd.date_range('2024-01-01', periods=100)
        df = pd.DataFrame({
            'date': dates,
            'open': np.random.uniform(1900, 2000, 100),
            'high': np.random.uniform(1950, 2100, 100),
            'low': np.random.uniform(1850, 1950, 100),
            'close': np.random.uniform(1900, 2000, 100),
            'volume': np.random.randint(1000000, 10000000, 100)
        })

        # 创建基本面数据
        fundamental_data = {
            'static': {
                'roe': {'value': 0.335, 'period': '2023Q3'},
                'gross_margin': {'value': 0.915, 'period': '2023Q3'},
                'revenue_growth': {'value': 0.185, 'period': '2023Q3'},
                'debt_ratio': {'value': 0.203, 'period': '2023Q3'}
            },
            'dynamic': {
                'pe_ttm': {'value': 28.5},
                'pe_ttm_percentile': {'value': 45.0, 'period': '5年'}
            }
        }

        # 构建提示词
        prompt = builder.build_prompt(
            account=account,
            market_data=df,
            current_idx=50,
            indicators=None,
            dates=[str(d.date()) for d in dates],
            fundamental_data=fundamental_data
        )

        # 验证
        assert account.stock_code in prompt
        assert '账户状态' in prompt
        assert '企业质量锚点' in prompt
        assert '估值动态' in prompt


class TestLLMConfigFundamental:
    """测试LLM配置中的基本面设置"""

    def test_llm_config_defaults(self):
        """测试LLMConfig默认值"""
        config = LLMConfig()

        # 验证基本面相关默认值
        assert config.include_fundamental_data is False
        assert config.fundamental_provider_type == 'mock'
        assert config.static_cache_days == 7
        assert config.dynamic_cache_hours == 24
        assert config.show_data_age_in_prompt is True

    def test_llm_config_custom_values(self):
        """测试LLMConfig自定义值"""
        config = LLMConfig(
            include_fundamental_data=True,
            fundamental_provider_type='akshare',
            static_cache_days=14,
            dynamic_cache_hours=48,
            show_data_age_in_prompt=False
        )

        assert config.include_fundamental_data is True
        assert config.fundamental_provider_type == 'akshare'
        assert config.static_cache_days == 14
        assert config.dynamic_cache_hours == 48
        assert config.show_data_age_in_prompt is False


class TestLLMAgentFundamentalIntegration:
    """测试LLMAgent基本面集成"""

    def test_set_env_context_with_fundamental_data(self):
        """测试set_env_context接收基本面数据"""
        llm_config = LLMConfig()
        agent = LLMAgent(state_dim=10, llm_config=llm_config)

        fundamental_data = {
            'stock_code': '600519',
            'static': {'roe': {'value': 0.335}},
            'dynamic': {'pe_ttm': {'value': 28.5}}
        }

        # 调用set_env_context
        agent.set_env_context(
            env=None,
            info={'balance': 50000, 'stock_owned': 100},
            stock_code='600519',
            fundamental_data=fundamental_data
        )

        # 验证
        assert agent._fundamental_data == fundamental_data


class TestFundamentalProviderFactory:
    """测试基本面提供者工厂函数"""

    def test_get_mock_provider(self):
        """测试获取模拟提供者"""
        provider = get_fundamental_provider('mock')
        assert provider is not None

    def test_provider_type_insensitive(self):
        """测试提供者类型大小写不敏感"""
        provider1 = get_fundamental_provider('MOCK')
        provider2 = get_fundamental_provider('Mock')
        provider3 = get_fundamental_provider('mock')

        assert provider1 is not None
        assert provider2 is not None
        assert provider3 is not None


class TestCacheValidation:
    """测试缓存验证逻辑"""

    def test_cache_path_generation(self):
        """测试缓存路径生成"""
        provider = AKShareFundamentalProvider(cache_dir="/test/cache")

        static_path = provider._get_cache_path("600519", "static")
        dynamic_path = provider._get_cache_path("600519", "dynamic")

        assert "600519" in str(static_path)
        assert "600519" in str(dynamic_path)
        assert "static" in str(static_path)
        assert "dynamic" in str(dynamic_path)


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
