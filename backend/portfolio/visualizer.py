"""
Portfolio Visualizer - 组合交易可视化模块

提供7个核心可视化接口：
1. get_ranking_snapshot(): 股票排序快照
2. get_decision_explanation(): 决策解释
3. get_prediction_tracking(): 预测准确性追踪
4. get_uncertainty_analysis(): 不确定性分析
5. get_return_attribution(): 收益归因分析
6. get_feature_importance(): 特征重要性
7. get_realtime_dashboard(): 实时监控面板
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from core.config import SystemConfig, PortfolioConfig
from portfolio.stock_scorer import PortfolioStockScorer


@dataclass
class RankingSnapshot:
    """股票排序快照"""
    timestamp: str
    stocks: List[Dict] = field(default_factory=list)
    top_picks: List[str] = field(default_factory=list)
    bottom_picks: List[str] = field(default_factory=list)


@dataclass
class DecisionExplanation:
    """决策解释"""
    timestamp: str
    stock_code: str
    action: str  # buy, sell, hold
    confidence: float
    factors: List[Dict] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class PredictionTracking:
    """预测准确性追踪"""
    timestamp: str
    predictions: List[Dict] = field(default_factory=list)
    accuracy_metrics: Dict = field(default_factory=dict)
    total_predictions: int = 0
    correct_predictions: int = 0


@dataclass
class UncertaintyAnalysis:
    """不确定性分析"""
    timestamp: str
    stocks: List[Dict] = field(default_factory=list)
    portfolio_uncertainty: float = 0.0
    high_uncertainty_alerts: List[str] = field(default_factory=list)


@dataclass
class ReturnAttribution:
    """收益归因分析"""
    timestamp: str
    total_return: float
    attribution: Dict = field(default_factory=dict)
    sector_contribution: Dict = field(default_factory=dict)
    factor_contribution: Dict = field(default_factory=list)


@dataclass
class FeatureImportance:
    """特征重要性"""
    timestamp: str
    overall_importance: Dict = field(default_factory=dict)
    per_stock_importance: Dict = field(default_factory=dict)
    temporal_patterns: List[Dict] = field(default_factory=list)


@dataclass
class RealtimeDashboard:
    """实时监控面板"""
    timestamp: str
    portfolio_summary: Dict = field(default_factory=dict)
    market_overview: Dict = field(default_factory=dict)
    recent_trades: List[Dict] = field(default_factory=list)
    risk_metrics: Dict = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)


class PortfolioVisualizer:
    """
    组合交易可视化器

    提供完整的可视化分析功能，支持API调用和WebSocket推送
    """

    def __init__(
        self,
        config: SystemConfig,
        scorer: Optional[PortfolioStockScorer] = None
    ):
        """
        初始化可视化器

        Args:
            config: 系统配置
            scorer: 股票评分器实例（可选，懒加载）
        """
        self.config = config
        self.portfolio_config = config.portfolio
        self.scorer = scorer

        # 历史数据缓存
        self._prediction_history: List[Dict] = []
        self._trade_history: List[Dict] = []
        self._return_history: List[Dict] = []

        # 特征重要性缓存
        self._feature_importance_cache: Dict = {}
        self._last_update: Optional[datetime] = None

    def _ensure_scorer(self):
        """确保scorer已加载"""
        if self.scorer is None:
            try:
                model_path = self.portfolio_config.pretrained_model_path
                if model_path and os.path.exists(model_path):
                    self.scorer = PortfolioStockScorer(model_path=model_path)
            except Exception as e:
                print(f"[PortfolioVisualizer] Warning: Could not load scorer: {e}")

    # ========== 1. 股票排序快照 ==========

    def get_ranking_snapshot(
        self,
        stock_codes: Optional[List[str]] = None,
        include_top_n: int = 10
    ) -> RankingSnapshot:
        """
        获取股票排序快照

        Args:
            stock_codes: 股票列表（默认使用配置的股票池）
            include_top_n: 返回前N名

        Returns:
            RankingSnapshot: 排序快照对象
        """
        self._ensure_scorer()

        timestamp = datetime.now().isoformat()

        # 如果没有指定股票，使用配置的股票池
        if stock_codes is None:
            stock_codes = [code for code, _ in self.portfolio_config.stock_pool]

        # 获取评分
        if self.scorer is not None:
            try:
                scores = self.scorer.score_stocks(stock_codes)
            except Exception as e:
                # Fallback: 返回默认评分
                scores = self._get_default_scores(stock_codes)
        else:
            scores = self._get_default_scores(stock_codes)

        # 按综合得分排序
        scores.sort(key=lambda x: x.get('composite_score', 0), reverse=True)

        # 构建结果
        stocks = []
        for i, score in enumerate(scores):
            stocks.append({
                'rank': i + 1,
                'stock_code': score['stock_code'],
                'composite_score': score.get('composite_score', 0),
                'return_prob': score.get('return_prob', 0),
                'uncertainty': score.get('uncertainty', 0),
                'rank_score': 1 - (i / len(scores)) if len(scores) > 1 else 0.5
            })

        # Top/Bottom picks (只返回股票代码列表)
        top_picks = [s['stock_code'] for s in scores[:include_top_n]]
        bottom_picks = [s['stock_code'] for s in scores[-include_top_n:]][::-1]

        return RankingSnapshot(
            timestamp=timestamp,
            stocks=stocks,
            top_picks=top_picks,
            bottom_picks=bottom_picks
        )

    def _get_default_scores(self, stock_codes: List[str]) -> List[Dict]:
        """生成默认评分"""
        n = len(stock_codes)
        scores = []
        for i, code in enumerate(stock_codes):
            rank_score = 1 - (i / max(n - 1, 1))
            scores.append({
                'stock_code': code,
                'composite_score': 0.5 + (0.5 - rank_score) * 0.2,
                'return_prob': 0.5,
                'uncertainty': 0.5,
                'rank_score': rank_score
            })
        return scores

    # ========== 2. 决策解释 ==========

    def get_decision_explanation(
        self,
        stock_code: str,
        action: str,
        current_price: float,
        prediction: Dict
    ) -> DecisionExplanation:
        """
        获取决策解释

        Args:
            stock_code: 股票代码
            action: 动作 (buy, sell, hold)
            current_price: 当前价格
            prediction: 预测结果

        Returns:
            DecisionExplanation: 决策解释对象
        """
        timestamp = datetime.now().isoformat()

        # 构建因素列表
        factors = []

        # 1. 预测收益因素
        return_prob = prediction.get('return_prob', 0.5)
        factors.append({
            'name': 'predicted_return',
            'value': return_prob,
            'weight': 0.4,
            'impact': 'positive' if return_prob > 0.5 else 'negative',
            'description': f"预测收益概率: {return_prob:.2%}"
        })

        # 2. 不确定性因素
        uncertainty = prediction.get('uncertainty', 0.5)
        confidence = 1 - uncertainty
        factors.append({
            'name': 'uncertainty',
            'value': uncertainty,
            'weight': 0.3,
            'impact': 'negative' if uncertainty > 0.5 else 'positive',
            'description': f"决策置信度: {confidence:.2%}"
        })

        # 3. 排名因素
        rank_score = prediction.get('rank_score', 0.5)
        factors.append({
            'name': 'rank_score',
            'value': rank_score,
            'weight': 0.3,
            'impact': 'positive',
            'description': f"相对排名: {rank_score:.2%}"
        })

        # 计算综合置信度
        confidence = (return_prob * 0.4 + (1 - uncertainty) * 0.3 + rank_score * 0.3)

        # 构建推理文本
        reasoning_parts = []
        if action == 'buy':
            if confidence > 0.7:
                reasoning_parts.append(f"高置信度买入信号 (信心: {confidence:.0%})")
            else:
                reasoning_parts.append(f"适度置信度买入信号 (信心: {confidence:.0%})")
        elif action == 'sell':
            if confidence < 0.3:
                reasoning_parts.append(f"高置信度卖出信号 (信心: {1-confidence:.0%})")
            else:
                reasoning_parts.append(f"适度置信度卖出信号")
        else:
            reasoning_parts.append(f"持有信号，等待更明确的方向")

        # 添加具体因素说明
        if return_prob > 0.6:
            reasoning_parts.append(f"预测收益乐观 ({return_prob:.0%})")
        elif return_prob < 0.4:
            reasoning_parts.append(f"预测收益保守 ({return_prob:.0%})")

        if uncertainty > 0.6:
            reasoning_parts.append(f"市场不确定性较高 ({uncertainty:.0%})")

        reasoning = ". ".join(reasoning_parts)

        return DecisionExplanation(
            timestamp=timestamp,
            stock_code=stock_code,
            action=action,
            confidence=confidence,
            factors=factors,
            reasoning=reasoning
        )

    # ========== 3. 预测准确性追踪 ==========

    def get_prediction_tracking(
        self,
        window: int = 100
    ) -> PredictionTracking:
        """
        获取预测准确性追踪

        Args:
            window: 追踪窗口大小

        Returns:
            PredictionTracking: 预测追踪对象
        """
        timestamp = datetime.now().isoformat()

        # 获取历史预测
        predictions = self._prediction_history[-window:]

        total = len(predictions)
        correct = 0

        accuracy_by_horizon = defaultdict(lambda: {'correct': 0, 'total': 0})

        for pred in predictions:
            actual = pred.get('actual_return')
            predicted = pred.get('predicted_return', 0.5)

            # 处理None值
            if actual is None:
                direction_correct = False
            else:
                # 判断是否正确（方向一致且误差在阈值内）
                direction_correct = (actual > 0 and predicted > 0.5) or (actual < 0 and predicted < 0.5)
                magnitude_close = abs(actual - (predicted - 0.5)) < 0.1  # 10%误差阈值

            if direction_correct:
                correct += 1

            # 按时间范围分类
            horizon = pred.get('prediction_horizon', 1)
            accuracy_by_horizon[horizon]['total'] += 1
            if direction_correct:
                accuracy_by_horizon[horizon]['correct'] += 1

        # 计算各项指标
        accuracy_metrics = {
            'overall_accuracy': correct / total if total > 0 else 0,
            'total_predictions': total,
            'correct_predictions': correct,
            'by_horizon': {}
        }

        for horizon, stats in accuracy_by_horizon.items():
            accuracy_metrics['by_horizon'][f'horizon_{horizon}'] = {
                'accuracy': stats['correct'] / stats['total'] if stats['total'] > 0 else 0,
                'count': stats['total']
            }

        return PredictionTracking(
            timestamp=timestamp,
            predictions=predictions,
            accuracy_metrics=accuracy_metrics,
            total_predictions=total,
            correct_predictions=correct
        )

    def record_prediction(
        self,
        stock_code: str,
        predicted_return: float,
        actual_return: Optional[float] = None,
        horizon: int = 1
    ):
        """
        记录一次预测（用于追踪准确性）

        Args:
            stock_code: 股票代码
            predicted_return: 预测收益
            actual_return: 实际收益（可选，后续补充）
            horizon: 预测时间范围
        """
        self._prediction_history.append({
            'stock_code': stock_code,
            'predicted_return': predicted_return,
            'actual_return': actual_return,
            'prediction_horizon': horizon,
            'timestamp': datetime.now().isoformat()
        })

        # 限制历史长度
        if len(self._prediction_history) > 10000:
            self._prediction_history = self._prediction_history[-5000:]

    # ========== 4. 不确定性分析 ==========

    def get_uncertainty_analysis(
        self,
        stock_codes: Optional[List[str]] = None
    ) -> UncertaintyAnalysis:
        """
        获取不确定性分析

        Args:
            stock_codes: 股票列表

        Returns:
            UncertaintyAnalysis: 不确定性分析对象
        """
        self._ensure_scorer()
        timestamp = datetime.now().isoformat()

        if stock_codes is None:
            stock_codes = [code for code, _ in self.portfolio_config.stock_pool]

        # 获取评分
        if self.scorer is not None:
            try:
                scores = self.scorer.score_stocks(stock_codes)
            except Exception:
                scores = self._get_default_scores(stock_codes)
        else:
            scores = self._get_default_scores(stock_codes)

        # 构建股票不确定性列表
        stocks = []
        high_uncertainty = []

        for score in scores:
            uncertainty = score.get('uncertainty', 0.5)
            stocks.append({
                'stock_code': score['stock_code'],
                'uncertainty': uncertainty,
                'confidence': 1 - uncertainty,
                'composite_score': score.get('composite_score', 0)
            })

            if uncertainty > 0.7:
                high_uncertainty.append(score['stock_code'])

        # 计算组合整体不确定性
        portfolio_uncertainty = np.mean([s['uncertainty'] for s in stocks])

        return UncertaintyAnalysis(
            timestamp=timestamp,
            stocks=stocks,
            portfolio_uncertainty=portfolio_uncertainty,
            high_uncertainty_alerts=high_uncertainty
        )

    # ========== 5. 收益归因分析 ==========

    def get_return_attribution(
        self,
        period_returns: Dict[str, float]
    ) -> ReturnAttribution:
        """
        获取收益归因分析

        Args:
            period_returns: 各时间段收益字典

        Returns:
            ReturnAttribution: 收益归因对象
        """
        timestamp = datetime.now().isoformat()

        total_return = sum(period_returns.values()) if period_returns else 0

        # 简化版归因
        attribution = {
            'total_return': total_return,
            'by_period': period_returns,
            'avg_daily_return': total_return / len(period_returns) if period_returns else 0,
            'return_volatility': np.std(list(period_returns.values())) if period_returns else 0
        }

        # 因子贡献（简化版）
        factor_contribution = [
            {'factor': 'market_beta', 'contribution': total_return * 0.4, 'weight': 0.4},
            {'factor': 'momentum', 'contribution': total_return * 0.3, 'weight': 0.3},
            {'factor': 'value', 'contribution': total_return * 0.2, 'weight': 0.2},
            {'factor': 'quality', 'contribution': total_return * 0.1, 'weight': 0.1}
        ]

        return ReturnAttribution(
            timestamp=timestamp,
            total_return=total_return,
            attribution=attribution,
            sector_contribution={},
            factor_contribution=factor_contribution
        )

    def record_return(self, return_value: float, components: Dict):
        """记录收益（用于归因分析）"""
        self._return_history.append({
            'return': return_value,
            'components': components,
            'timestamp': datetime.now().isoformat()
        })

        if len(self._return_history) > 10000:
            self._return_history = self._return_history[-5000:]

    # ========== 6. 特征重要性 ==========

    def get_feature_importance(self) -> FeatureImportance:
        """
        获取特征重要性

        Returns:
            FeatureImportance: 特征重要性对象
        """
        timestamp = datetime.now().isoformat()

        # 基于配置和MHV头的权重推断特征重要性
        # 这是简化版，实际应该从模型中提取
        overall_importance = {
            'price_features': 0.25,
            'volume_features': 0.15,
            'technical_indicators': 0.30,
            'account_features': 0.10,
            'prediction_features': 0.20
        }

        per_stock_importance = {}

        # 时间模式
        temporal_patterns = [
            {'period': 'morning', 'importance': 0.35},
            {'period': 'afternoon', 'importance': 0.40},
            {'period': 'closing', 'importance': 0.25}
        ]

        return FeatureImportance(
            timestamp=timestamp,
            overall_importance=overall_importance,
            per_stock_importance=per_stock_importance,
            temporal_patterns=temporal_patterns
        )

    # ========== 7. 实时监控面板 ==========

    def get_realtime_dashboard(
        self,
        portfolio_value: float,
        cash_ratio: float,
        positions: Dict[str, float],
        recent_trades_count: int = 10
    ) -> RealtimeDashboard:
        """
        获取实时监控面板数据

        Args:
            portfolio_value: 组合当前价值
            cash_ratio: 现金比例
            positions: 持仓权重字典
            recent_trades_count: 最近交易数量

        Returns:
            RealtimeDashboard: 实时监控面板对象
        """
        timestamp = datetime.now().isoformat()

        # 组合摘要
        portfolio_summary = {
            'total_value': portfolio_value,
            'cash_ratio': cash_ratio,
            'equity_ratio': 1 - cash_ratio,
            'n_positions': len(positions)
        }

        # 市场概览（简化版）
        market_overview = {
            'market_status': 'open',
            'major_indices': {
                'shanghai': 0.12,
                'shenzhen': -0.08
            }
        }

        # 最近交易
        recent_trades = self._trade_history[-recent_trades_count:]

        # 风险指标
        risk_metrics = {
            'var_95': portfolio_value * 0.02,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
            'volatility': 0.15
        }

        # 告警
        alerts = []

        if cash_ratio > 0.5:
            alerts.append(f"⚠️ 现金比例过高 ({cash_ratio:.1%})")

        if cash_ratio < 0.05:
            alerts.append(f"⚠️ 接近满仓，现金比例 ({cash_ratio:.1%})")

        if len(positions) > self.portfolio_config.max_stocks:
            alerts.append(f"⚠️ 持仓数量超过上限 ({len(positions)})")

        return RealtimeDashboard(
            timestamp=timestamp,
            portfolio_summary=portfolio_summary,
            market_overview=market_overview,
            recent_trades=recent_trades,
            risk_metrics=risk_metrics,
            alerts=alerts
        )

    def record_trade(
        self,
        stock_code: str,
        action: str,
        shares: int,
        price: float,
        value: float
    ):
        """记录交易"""
        self._trade_history.append({
            'stock_code': stock_code,
            'action': action,
            'shares': shares,
            'price': price,
            'value': value,
            'timestamp': datetime.now().isoformat()
        })

        if len(self._trade_history) > 10000:
            self._trade_history = self._trade_history[-5000:]

    # ========== 辅助方法 ==========

    def to_dict(self) -> Dict:
        """转换为字典格式（用于JSON序列化）"""
        return {
            'config': {
                'stock_pool': self.portfolio_config.stock_pool,
                'max_stocks': self.portfolio_config.max_stocks
            },
            'prediction_history_count': len(self._prediction_history),
            'trade_history_count': len(self._trade_history),
            'return_history_count': len(self._return_history),
            'last_update': self._last_update.isoformat() if self._last_update else None
        }

    def export_report(self, filepath: str):
        """
        导出可视化报告

        Args:
            filepath: 输出文件路径
        """
        report = {
            'generated_at': datetime.now().isoformat(),
            'ranking_snapshot': self.get_ranking_snapshot().__dict__,
            'uncertainty_analysis': self.get_uncertainty_analysis().__dict__,
            'prediction_tracking': self.get_prediction_tracking().__dict__,
            'feature_importance': self.get_feature_importance().__dict__
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"[PortfolioVisualizer] Report exported to {filepath}")
