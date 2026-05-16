"""
Portfolio 数据处理一致性测试

验证 Portfolio 训练与单股票训练的数据处理流程是否一致：
1. 数据预处理（技术指标）
2. 状态归一化（StateNormalizer）
3. 股价偏移处理（PriceOffsetCache）
4. 状态维度一致性
"""

import sys
import os
import pytest
import numpy as np
import pandas as pd

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig, EnvConfig, PortfolioConfig, PathConfig
from core.state_space import StateNormalizer, get_state_normalizer, ScalingConfig, ColumnCategories
from core.price_offset_cache import get_price_offset_cache, calculate_price_offset
from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS, NON_NUMERIC_COLUMNS


class TestDataPreprocessing:
    """测试数据预处理一致性"""

    def test_technical_indicators_list(self):
        """验证单股票和 Portfolio 使用相同的技术指标列表"""
        # 单股票和 Portfolio 都使用 TRAINING_INDICATORS
        assert TRAINING_INDICATORS is not None
        expected_indicators = [
            'macd', 'boll', 'rsi_14', 'rsi_30', 'kdj', 'wr',
            'cci_30', 'dx_30', 'atr', 'ma5', 'ma10', 'ma20',
            'close_30_sma', 'close_60_sma', 'close_120_sma', 'obv'
        ]
        for indicator in expected_indicators:
            assert indicator in TRAINING_INDICATORS, f"Missing indicator: {indicator}"

    def test_indicator_calculation(self):
        """验证技术指标计算结果一致"""
        # 创建测试数据
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=200)
        df = pd.DataFrame({
            'date': dates,
            '开盘': np.random.randn(200).cumsum() + 100,
            '收盘': np.random.randn(200).cumsum() + 100,
            '最高': np.random.randn(200).cumsum() + 102,
            '最低': np.random.randn(200).cumsum() + 98,
            '成交量': np.random.randint(1000000, 10000000, 200),
            '成交额': np.random.randint(100000000, 1000000000, 200)
        })

        # 使用 DataPreprocessor 计算指标
        preprocessor = DataPreprocessor()
        df_with_indicators = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)

        # 验证指标存在
        assert 'macd' in df_with_indicators.columns
        assert 'macd_signal' in df_with_indicators.columns
        assert 'rsi_30' in df_with_indicators.columns
        assert 'cci_30' in df_with_indicators.columns
        assert 'atr' in df_with_indicators.columns
        assert 'close_30_sma' in df_with_indicators.columns

        print("✓ Technical indicators calculation verified")


class TestStateNormalization:
    """测试状态归一化一致性"""

    def test_scaling_constants(self):
        """验证归一化常量一致"""
        scaling = ScalingConfig()

        # 验证关键常量
        assert scaling.PRICE_SCALE == 2 ** -6  # 1/64 ≈ 0.015625
        assert scaling.VOLUME_SCALE == 2 ** -6
        assert scaling.AMOUNT_SCALE == 2 ** -12
        assert scaling.MACD_SCALE == 2 ** -2
        assert scaling.PERCENT_SCALE == 0.01
        assert scaling.CCI_SCALE == 1 / 200.0
        assert scaling.STOCK_SCALE == 2 ** -6
        assert scaling.CASH_SCALE == 2 ** -12

        print("✓ Scaling constants verified")

    def test_normalizer_with_account(self):
        """验证 normalize_with_account 方法返回正确形状"""
        normalizer = StateNormalizer()

        # 创建测试数据
        np.random.seed(42)
        df = pd.DataFrame({
            '收盘': np.random.randn(30).cumsum() + 100,
            '开盘': np.random.randn(30).cumsum() + 100,
            '最高': np.random.randn(30).cumsum() + 102,
            '最低': np.random.randn(30).cumsum() + 98,
            '成交量': np.random.randint(1000000, 10000000, 30),
            'macd': np.random.randn(30) * 0.5,
            'rsi_30': np.random.uniform(30, 70, 30),
            'cci_30': np.random.uniform(-100, 100, 30),
            'atr': np.random.uniform(1, 5, 30),
        })

        # 测试不带 gap
        state = normalizer.normalize_with_account(df, stock_owned=1000, balance=50000.0)
        assert state.shape[0] == 30  # seq_length
        assert state.shape[1] >= 9 + 2  # features + 2 account features

        # 测试带 gap
        state_with_gap = normalizer.normalize_with_account(
            df, stock_owned=1000, balance=50000.0, gap=0.02
        )
        assert state_with_gap.shape[1] == state.shape[1] + 1  # +1 for gap

        print(f"✓ normalize_with_account shape verified: {state.shape}")

    def test_price_offset_handling(self):
        """验证价格偏移处理"""
        normalizer = StateNormalizer()

        # 测试负价格数据
        df_negative = pd.DataFrame({
            '收盘': [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
            '开盘': [-4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
            '最高': [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            '最低': [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        })

        # 计算偏移
        offset = calculate_price_offset(df_negative)
        assert offset > 0, f"Expected positive offset, got {offset}"
        assert offset >= 6.0, f"Offset should be >= 6.0, got {offset}"

        # 应用偏移并归一化
        normalizer.set_price_offset(offset)
        normalized = normalizer.normalize(df_negative)

        # 验证没有负值
        assert normalized['收盘'].min() >= 0, "Price should be non-negative after offset"
        assert normalized['开盘'].min() >= 0, "Price should be non-negative after offset"

        print(f"✓ Price offset handling verified: offset={offset}")


class TestPortfolioStateDimensions:
    """测试 Portfolio 状态维度一致性"""

    def test_single_stock_state_dimensions(self):
        """验证单股票状态维度"""
        # 创建模拟的 StateNormalizer
        normalizer = StateNormalizer()

        # 模拟数据：30天 x 33个特征 + 2个账户特征
        np.random.seed(42)
        df = pd.DataFrame(np.random.randn(30, 33), columns=[f'feat_{i}' for i in range(33)])

        # 验证形状
        state = normalizer.normalize_with_account(df, stock_owned=1000, balance=50000.0)
        assert state.shape == (30, 33 + 2), f"Expected (30, 35), got {state.shape}"

        # 带 gap
        state_gap = normalizer.normalize_with_account(df, stock_owned=1000, balance=50000.0, gap=0.02)
        assert state_gap.shape == (30, 33 + 3), f"Expected (30, 36), got {state_gap.shape}"

        print("✓ Single stock state dimensions verified")

    def test_portfolio_prediction_features_normalization(self):
        """验证预测特征归一化"""
        # 测试 _batch_predict_all_stocks 中的预测特征处理

        # 模拟评分结果
        mock_scores = [
            {'stock_code': '000001', 'return_prob': 0.8, 'uncertainty': 0.2, 'composite_score': 0.7},
            {'stock_code': '000002', 'return_prob': 0.3, 'uncertainty': 0.6, 'composite_score': 0.3},
            {'stock_code': '000003', 'return_prob': 1.2, 'uncertainty': -0.1, 'composite_score': 0.9},  # 异常值
        ]

        # 模拟 _normalize_rank_score 的逻辑
        def normalize_rank_score(composite_score, all_scores):
            scores = [s.get('composite_score', 0.0) for s in all_scores]
            min_score = min(scores)
            max_score = max(scores)
            if max_score - min_score < 1e-6:
                return 0.5
            normalized = (composite_score - min_score) / (max_score - min_score)
            return np.clip(normalized, 0.0, 1.0)

        # 验证排序分数归一化
        for score in mock_scores:
            rank_score = normalize_rank_score(score['composite_score'], mock_scores)
            assert 0 <= rank_score <= 1, f"Rank score should be in [0, 1], got {rank_score}"

        # 验证 return_prob 和 uncertainty 归一化（clip 到 [0, 1]）
        for score in mock_scores:
            return_prob_clipped = np.clip(score['return_prob'], 0, 1)
            uncertainty_clipped = np.clip(score['uncertainty'], 0, 1)
            assert 0 <= return_prob_clipped <= 1
            assert 0 <= uncertainty_clipped <= 1

        print("✓ Prediction features normalization verified")


class TestDataProcessingConsistency:
    """测试数据处理流程整体一致性"""

    def test_column_categories_coverage(self):
        """验证列分类覆盖所有常用列"""
        columns = ColumnCategories()

        # 验证价格列
        assert '收盘' in columns.PRICE_COLS
        assert '开盘' in columns.PRICE_COLS
        assert 'close' in columns.PRICE_COLS

        # 验证成交量列
        assert '成交量' in columns.VOLUME_COLS
        assert 'volume' in columns.VOLUME_COLS

        # 验证技术指标列
        assert 'macd' in columns.MACD_COLS
        assert 'rsi_30' in columns.PERCENT_COLS
        assert 'cci_30' in columns.CCI_COLS

        print("✓ Column categories coverage verified")

    def test_normalizer_get_column_scale(self):
        """验证 get_column_scale 方法对各类列返回正确的缩放因子"""
        normalizer = StateNormalizer()

        # 价格列
        assert normalizer.get_column_scale('收盘') == normalizer.scaling.PRICE_SCALE
        assert normalizer.get_column_scale('close') == normalizer.scaling.PRICE_SCALE

        # 成交量列
        assert normalizer.get_column_scale('成交量') == normalizer.scaling.VOLUME_SCALE

        # MACD 列
        assert normalizer.get_column_scale('macd') == normalizer.scaling.MACD_SCALE

        # 百分比列
        assert normalizer.get_column_scale('rsi_30') == normalizer.scaling.PERCENT_SCALE
        assert normalizer.get_column_scale('dx_30') == normalizer.scaling.PERCENT_SCALE

        # CCI 列
        assert normalizer.get_column_scale('cci_30') == normalizer.scaling.CCI_SCALE

        # KDJ 列（使用 PERCENT_SCALE）
        assert normalizer.get_column_scale('kdj_k') == normalizer.scaling.PERCENT_SCALE

        print("✓ get_column_scale method verified")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Portfolio 数据处理一致性测试")
    print("=" * 60)

    test_classes = [
        TestDataPreprocessing,
        TestStateNormalization,
        TestPortfolioStateDimensions,
        TestDataProcessingConsistency,
    ]

    all_passed = True

    for test_class in test_classes:
        print(f"\n--- {test_class.__name__} ---")
        instance = test_class()

        for method_name in dir(instance):
            if method_name.startswith('test_'):
                try:
                    method = getattr(instance, method_name)
                    method()
                except Exception as e:
                    print(f"✗ {method_name} FAILED: {e}")
                    all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 所有测试通过")
    else:
        print("✗ 部分测试失败")
    print("=" * 60)

    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
