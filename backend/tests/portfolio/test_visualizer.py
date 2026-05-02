"""
Phase 3: 可视化接口单元测试

测试PortfolioVisualizer的7个核心可视化接口
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from datetime import datetime
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from portfolio.visualizer import (
    PortfolioVisualizer,
    RankingSnapshot,
    DecisionExplanation,
    PredictionTracking,
    UncertaintyAnalysis,
    ReturnAttribution,
    FeatureImportance,
    RealtimeDashboard
)
from core.config import SystemConfig


class TestRankingSnapshot:
    """股票排序快照测试"""

    def test_get_ranking_snapshot_basic(self):
        """测试基本排序快照功能"""
        print("\n[Test] Testing basic ranking snapshot...")

        config = SystemConfig()
        config.portfolio.stock_pool = [
            ('600019', 'train'),
            ('600028', 'train'),
            ('601857', 'train')
        ]

        visualizer = PortfolioVisualizer(config)

        # 无scorer时应该使用默认评分
        snapshot = visualizer.get_ranking_snapshot()

        assert isinstance(snapshot, RankingSnapshot)
        assert len(snapshot.stocks) == 3
        assert len(snapshot.top_picks) == 3
        assert len(snapshot.bottom_picks) == 3

        # 验证排序
        for i in range(len(snapshot.stocks) - 1):
            assert snapshot.stocks[i]['rank'] <= snapshot.stocks[i + 1]['rank']

        print(f"  [OK] Ranking snapshot created with {len(snapshot.stocks)} stocks")

    def test_get_ranking_snapshot_with_subset(self):
        """测试指定股票子集的排序"""
        config = SystemConfig()
        config.portfolio.stock_pool = [
            ('600019', 'train'),
            ('600028', 'train'),
            ('601857', 'train'),
            ('000001', 'train')
        ]

        visualizer = PortfolioVisualizer(config)

        # 只请求2只股票
        snapshot = visualizer.get_ranking_snapshot(
            stock_codes=['600019', '601857']
        )

        assert len(snapshot.stocks) == 2
        assert set(s['stock_code'] for s in snapshot.stocks) == {'600019', '601857'}

        print(f"  [OK] Subset ranking works correctly")

    def test_get_ranking_snapshot_top_n(self):
        """测试Top N筛选"""
        config = SystemConfig()
        config.portfolio.stock_pool = [(f'stock_{i}', 'train') for i in range(20)]

        visualizer = PortfolioVisualizer(config)

        snapshot = visualizer.get_ranking_snapshot(include_top_n=5)

        assert len(snapshot.top_picks) == 5
        assert len(snapshot.bottom_picks) == 5
        # top_picks应该是股票代码列表
        assert all(isinstance(code, str) for code in snapshot.top_picks)

        # 验证排序：top_picks应该与stocks的前N个股票代码一致
        top_stock_codes = [s['stock_code'] for s in snapshot.stocks[:5]]
        assert snapshot.top_picks == top_stock_codes

        print(f"  [OK] Top N filtering works (top={len(snapshot.top_picks)})")


class TestDecisionExplanation:
    """决策解释测试"""

    def test_decision_explanation_buy(self):
        """测试买入决策解释"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        prediction = {
            'return_prob': 0.75,
            'uncertainty': 0.2,
            'rank_score': 0.9
        }

        explanation = visualizer.get_decision_explanation(
            stock_code='600019',
            action='buy',
            current_price=10.0,
            prediction=prediction
        )

        assert isinstance(explanation, DecisionExplanation)
        assert explanation.stock_code == '600019'
        assert explanation.action == 'buy'
        assert explanation.confidence > 0.5  # 高置信度买入
        assert len(explanation.factors) == 3

        print(f"  [OK] Buy explanation confidence: {explanation.confidence:.2%}")
        print(f"  [OK] Reasoning: {explanation.reasoning}")

    def test_decision_explanation_sell(self):
        """测试卖出决策解释"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        prediction = {
            'return_prob': 0.3,
            'uncertainty': 0.8,
            'rank_score': 0.2
        }

        explanation = visualizer.get_decision_explanation(
            stock_code='600019',
            action='sell',
            current_price=10.0,
            prediction=prediction
        )

        assert explanation.action == 'sell'
        assert explanation.confidence < 0.5

        print(f"  [OK] Sell explanation confidence: {explanation.confidence:.2%}")

    def test_decision_explanation_hold(self):
        """测试持有决策解释"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        prediction = {
            'return_prob': 0.5,
            'uncertainty': 0.5,
            'rank_score': 0.5
        }

        explanation = visualizer.get_decision_explanation(
            stock_code='600019',
            action='hold',
            current_price=10.0,
            prediction=prediction
        )

        assert explanation.action == 'hold'
        assert 0.4 <= explanation.confidence <= 0.6  # 中等置信度

        print(f"  [OK] Hold explanation confidence: {explanation.confidence:.2%}")


class TestPredictionTracking:
    """预测准确性追踪测试"""

    def test_record_and_track_predictions(self):
        """测试预测记录和追踪"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        # 记录一些预测
        visualizer.record_prediction('600019', 0.6, 0.05, horizon=1)
        visualizer.record_prediction('600028', 0.7, 0.08, horizon=1)
        visualizer.record_prediction('601857', 0.4, -0.02, horizon=5)

        tracking = visualizer.get_prediction_tracking()

        assert isinstance(tracking, PredictionTracking)
        assert tracking.total_predictions == 3

        # 检查指标
        assert 'overall_accuracy' in tracking.accuracy_metrics
        assert tracking.accuracy_metrics['overall_accuracy'] >= 0

        print(f"  [OK] Tracked {tracking.total_predictions} predictions")
        print(f"  [OK] Overall accuracy: {tracking.accuracy_metrics['overall_accuracy']:.2%}")

    def test_prediction_tracking_window(self):
        """测试追踪窗口限制"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        # 记录超过100条预测
        for i in range(150):
            visualizer.record_prediction(f'stock_{i}', 0.5 + (i % 3 - 1) * 0.1)

        tracking = visualizer.get_prediction_tracking(window=50)

        # 应该只返回最近50条
        assert tracking.total_predictions == 50

        print(f"  [OK] Window limit works (got {tracking.total_predictions})")


class TestUncertaintyAnalysis:
    """不确定性分析测试"""

    def test_uncertainty_analysis(self):
        """测试不确定性分析"""
        config = SystemConfig()
        config.portfolio.stock_pool = [
            ('600019', 'train'),
            ('600028', 'train'),
            ('601857', 'train')
        ]

        visualizer = PortfolioVisualizer(config)
        analysis = visualizer.get_uncertainty_analysis()

        assert isinstance(analysis, UncertaintyAnalysis)
        assert len(analysis.stocks) == 3

        # 验证每只股票的不确定性
        for stock in analysis.stocks:
            assert 'uncertainty' in stock
            assert 'confidence' in stock
            assert 0 <= stock['uncertainty'] <= 1
            assert 0 <= stock['confidence'] <= 1

        print(f"  [OK] Portfolio uncertainty: {analysis.portfolio_uncertainty:.2%}")
        print(f"  [OK] High uncertainty alerts: {len(analysis.high_uncertainty_alerts)}")

    def test_high_uncertainty_alerts(self):
        """测试高不确定性告警"""
        config = SystemConfig()
        config.portfolio.stock_pool = [
            ('high_unc', 'train'),
            ('low_unc', 'train')
        ]

        visualizer = PortfolioVisualizer(config)

        # Mock scorer返回高不确定性
        visualizer.scorer = Mock()
        visualizer.scorer.score_stocks = Mock(return_value=[
            {'stock_code': 'high_unc', 'uncertainty': 0.85, 'composite_score': 0.3},
            {'stock_code': 'low_unc', 'uncertainty': 0.2, 'composite_score': 0.7}
        ])

        analysis = visualizer.get_uncertainty_analysis()

        assert 'high_unc' in analysis.high_uncertainty_alerts
        assert 'low_unc' not in analysis.high_uncertainty_alerts

        print(f"  [OK] High uncertainty alerts working correctly")


class TestReturnAttribution:
    """收益归因测试"""

    def test_return_attribution(self):
        """测试收益归因分析"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        period_returns = {
            'week_1': 0.02,
            'week_2': -0.01,
            'week_3': 0.03,
            'week_4': 0.015
        }

        attribution = visualizer.get_return_attribution(period_returns)

        assert isinstance(attribution, ReturnAttribution)
        assert abs(attribution.total_return - 0.055) < 0.001
        assert len(attribution.factor_contribution) == 4

        print(f"  [OK] Total return: {attribution.total_return:.2%}")
        print(f"  [OK] Avg daily: {attribution.attribution['avg_daily_return']:.2%}")

    def test_record_return(self):
        """测试收益记录"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        # 记录收益
        visualizer.record_return(0.02, {'return_component': 0.015})
        visualizer.record_return(-0.01, {'return_component': -0.012})

        # 触发归因分析
        attribution = visualizer.get_return_attribution({})

        # 应该能获取历史记录
        assert len(visualizer._return_history) == 2

        print(f"  [OK] Return recording works")


class TestFeatureImportance:
    """特征重要性测试"""

    def test_feature_importance(self):
        """测试特征重要性获取"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        importance = visualizer.get_feature_importance()

        assert isinstance(importance, FeatureImportance)
        assert len(importance.overall_importance) > 0
        assert len(importance.temporal_patterns) > 0

        # 验证重要性值范围
        for feature, value in importance.overall_importance.items():
            assert 0 <= value <= 1

        print(f"  [OK] Feature importance categories: {list(importance.overall_importance.keys())}")


class TestRealtimeDashboard:
    """实时监控面板测试"""

    def test_realtime_dashboard_basic(self):
        """测试基本仪表板功能"""
        config = SystemConfig()
        config.portfolio.max_stocks = 10
        visualizer = PortfolioVisualizer(config)

        dashboard = visualizer.get_realtime_dashboard(
            portfolio_value=1500000.0,
            cash_ratio=0.2,
            positions={'600019': 0.3, '600028': 0.3, '601857': 0.2}
        )

        assert isinstance(dashboard, RealtimeDashboard)
        assert dashboard.portfolio_summary['total_value'] == 1500000.0
        assert dashboard.portfolio_summary['cash_ratio'] == 0.2

        print(f"  [OK] Dashboard portfolio value: {dashboard.portfolio_summary['total_value']:,.0f}")

    def test_dashboard_alerts(self):
        """测试仪表板告警"""
        config = SystemConfig()
        config.portfolio.max_stocks = 5
        visualizer = PortfolioVisualizer(config)

        # 高现金比例
        dashboard_high_cash = visualizer.get_realtime_dashboard(
            portfolio_value=1000000.0,
            cash_ratio=0.6,
            positions={}
        )

        assert any('现金比例过高' in alert for alert in dashboard_high_cash.alerts)

        # 低现金比例
        dashboard_low_cash = visualizer.get_realtime_dashboard(
            portfolio_value=1000000.0,
            cash_ratio=0.03,
            positions={'600019': 0.97}
        )

        assert any('满仓' in alert for alert in dashboard_low_cash.alerts)

        print(f"  [OK] Alerts generated correctly (high_cash: {len(dashboard_high_cash.alerts)}, low_cash: {len(dashboard_low_cash.alerts)})")

    def test_record_trade(self):
        """测试交易记录"""
        config = SystemConfig()
        visualizer = PortfolioVisualizer(config)

        visualizer.record_trade(
            stock_code='600019',
            action='buy',
            shares=1000,
            price=10.5,
            value=10500.0
        )

        assert len(visualizer._trade_history) == 1
        assert visualizer._trade_history[0]['stock_code'] == '600019'
        assert visualizer._trade_history[0]['action'] == 'buy'

        print(f"  [OK] Trade recording works")


class TestVisualizerIntegration:
    """可视化器集成测试"""

    def test_full_workflow(self):
        """测试完整工作流程"""
        config = SystemConfig()
        config.portfolio.stock_pool = [
            ('600019', 'train'),
            ('600028', 'train'),
            ('601857', 'train')
        ]
        config.portfolio.max_stocks = 5

        visualizer = PortfolioVisualizer(config)

        # 1. 获取排序快照
        snapshot = visualizer.get_ranking_snapshot()
        assert len(snapshot.stocks) == 3

        # 2. 记录预测
        visualizer.record_prediction('600019', 0.65, 0.05)
        visualizer.record_prediction('600028', 0.55, -0.02)

        # 3. 记录交易
        visualizer.record_trade('600019', 'buy', 500, 10.0, 5000.0)

        # 4. 记录收益
        visualizer.record_return(0.02, {'component': 0.01})

        # 5. 生成仪表板
        dashboard = visualizer.get_realtime_dashboard(
            portfolio_value=1100000.0,
            cash_ratio=0.15,
            positions={'600019': 0.4, '600028': 0.3, '601857': 0.15}
        )

        # 6. 获取不确定性分析
        uncertainty = visualizer.get_uncertainty_analysis()

        # 7. 获取特征重要性
        importance = visualizer.get_feature_importance()

        # 8. 获取预测追踪
        tracking = visualizer.get_prediction_tracking()

        # 9. 获取归因分析
        attribution = visualizer.get_return_attribution({'day1': 0.01, 'day2': -0.005})

        # 验证所有组件都正常工作
        assert dashboard is not None
        assert uncertainty is not None
        assert importance is not None
        assert tracking is not None
        assert attribution is not None

        print(f"  [OK] Full workflow completed successfully")


class TestVisualizerExport:
    """可视化器导出测试"""

    def test_export_report(self, tmp_path):
        """测试报告导出"""
        config = SystemConfig()
        config.portfolio.stock_pool = [('600019', 'train')]
        visualizer = PortfolioVisualizer(config)

        # 添加一些数据
        visualizer.record_prediction('600019', 0.6, 0.05)

        # 导出报告
        filepath = os.path.join(tmp_path, 'report.json')
        visualizer.export_report(filepath)

        assert os.path.exists(filepath)

        # 验证报告内容
        with open(filepath, 'r', encoding='utf-8') as f:
            report = f.read()
            assert 'ranking_snapshot' in report
            assert 'uncertainty_analysis' in report

        print(f"  [OK] Report exported to {filepath}")


if __name__ == '__main__':
    print("="*60)
    print("Phase 3: Portfolio Visualizer Tests")
    print("="*60)

    # 运行所有测试
    test_ranking = TestRankingSnapshot()
    test_ranking.test_get_ranking_snapshot_basic()
    test_ranking.test_get_ranking_snapshot_with_subset()
    test_ranking.test_get_ranking_snapshot_top_n()

    test_decision = TestDecisionExplanation()
    test_decision.test_decision_explanation_buy()
    test_decision.test_decision_explanation_sell()
    test_decision.test_decision_explanation_hold()

    test_prediction = TestPredictionTracking()
    test_prediction.test_record_and_track_predictions()
    test_prediction.test_prediction_tracking_window()

    test_uncertainty = TestUncertaintyAnalysis()
    test_uncertainty.test_uncertainty_analysis()
    test_uncertainty.test_high_uncertainty_alerts()

    test_return = TestReturnAttribution()
    test_return.test_return_attribution()
    test_return.test_record_return()

    test_feature = TestFeatureImportance()
    test_feature.test_feature_importance()

    test_dashboard = TestRealtimeDashboard()
    test_dashboard.test_realtime_dashboard_basic()
    test_dashboard.test_dashboard_alerts()
    test_dashboard.test_record_trade()

    test_integration = TestVisualizerIntegration()
    test_integration.test_full_workflow()

    print("\n" + "="*60)
    print("[SUCCESS] All Phase 3 visualizer tests passed!")
    print("="*60)
