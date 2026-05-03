"""
Portfolio stock scoring module.

Uses PortfolioActorCritic model with real market data to score stocks
based on predicted return probability, uncertainty estimation, and
composite scoring.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from portfolio.networks import PortfolioActorCritic
from core.state_space import StateNormalizer, ScalingConfig
from data_sources.akshare_source import AKShareDataSource
from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS, NON_NUMERIC_COLUMNS

logger = logging.getLogger(__name__)

# Interpretation thresholds
_RETURN_PROB_HIGH = 0.6
_RETURN_PROB_MED = 0.4
_UNCERTAINTY_LOW = 0.3
_UNCERTAINTY_MED = 0.5


def _generate_interpretation(return_prob: float, uncertainty: float, composite_score: float) -> Tuple[str, str, str, str]:
    """Generate investment interpretation based on return_prob and uncertainty.

    Returns:
        (interpretation, action_suggestion, risk_level, risk_note)
    """
    # Determine risk level
    if uncertainty > _UNCERTAINTY_MED:
        risk_level = "high"
        risk_note = "模型信心不足，不确定性较高，当前市场波动较大，建议谨慎操作"
    elif uncertainty > _UNCERTAINTY_LOW:
        risk_level = "medium"
        risk_note = "模型置信度中等，市场存在一定波动"
    else:
        risk_level = "low"
        risk_note = "模型置信度较高，预测结果较为可靠"

    # Determine action suggestion and interpretation
    if return_prob > _RETURN_PROB_HIGH and uncertainty < _UNCERTAINTY_LOW:
        action_suggestion = "建议关注/买入"
        interpretation = (
            f"该股票模型预测未来正收益概率较高（{return_prob:.1%}），"
            f"且模型置信度高（不确定性{uncertainty:.1%}），建议适度配置"
        )
    elif return_prob > _RETURN_PROB_HIGH and uncertainty < _UNCERTAINTY_MED:
        action_suggestion = "可适度配置"
        interpretation = (
            f"该股票模型预测正收益概率较高（{return_prob:.1%}），"
            f"但存在一定不确定性（{uncertainty:.1%}），建议适度配置并注意风控"
        )
    elif return_prob > _RETURN_PROB_MED and uncertainty < _UNCERTAINTY_LOW:
        action_suggestion = "可轻仓配置"
        interpretation = (
            f"该股票模型预测正收益概率中等（{return_prob:.1%}），"
            f"模型置信度较高（不确定性{uncertainty:.1%}），可考虑轻仓参与"
        )
    elif return_prob > _RETURN_PROB_MED and uncertainty < _UNCERTAINTY_MED:
        action_suggestion = "建议观望"
        interpretation = (
            f"该股票模型预测正收益概率一般（{return_prob:.1%}），"
            f"不确定性中等（{uncertainty:.1%}），建议观望为主"
        )
    elif uncertainty > _UNCERTAINTY_MED:
        action_suggestion = "建议谨慎"
        interpretation = (
            f"模型信心不足（不确定性{uncertainty:.1%}），"
            f"正收益预测概率{return_prob:.1%}，建议谨慎操作或暂时规避"
        )
    else:
        action_suggestion = "建议观望"
        interpretation = (
            f"该股票模型预测正收益概率较低（{return_prob:.1%}），"
            f"建议暂时观望，等待更好的入场时机"
        )

    return interpretation, action_suggestion, risk_level, risk_note


class PortfolioStockScorer:
    def __init__(self, model_path: str, seq_length: int = 10):
        """
        Args:
            model_path: 模型路径
            seq_length: 序列长度
        """
        self.model_path = model_path
        self.seq_length = seq_length
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._normalizer = StateNormalizer()
        self._preprocessor = DataPreprocessor()
        self._data_source = AKShareDataSource()
        self._load_model()

    def _load_model(self):
        try:
            # Read hyperparams and weights from checkpoint
            checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
            state_dim = checkpoint.get('state_dim', 37)
            max_stocks = checkpoint.get('max_stocks', 10)
            hidden_dim = checkpoint.get('hidden_dim', 256)

            # Infer actor intermediate dim from checkpoint
            actor_0_w = checkpoint.get('actor_weight_head', {}).get('0.weight')
            actor_mid = actor_0_w.shape[0] if actor_0_w is not None else hidden_dim // 2

            self.model = PortfolioActorCritic(
                state_dim=state_dim,
                max_stocks=max_stocks,
                action_dim=max_stocks,
                hidden_dim=hidden_dim,
            )

            # Rebuild actor_weight_head to match checkpoint architecture
            if actor_mid != hidden_dim:
                self.model.actor_weight_head = torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, actor_mid),
                    torch.nn.ReLU(),
                    torch.nn.Linear(actor_mid, max_stocks)
                )
                logger.info(f"Rebuilt actor_weight_head: {hidden_dim} -> {actor_mid} -> {max_stocks}")

            # Load backbone and cross_attention (these should match)
            if 'backbone' in checkpoint:
                self.model.backbone.load_state_dict(checkpoint['backbone'], strict=False)
            if 'cross_attention' in checkpoint:
                self.model.cross_attention.load_state_dict(checkpoint['cross_attention'], strict=False)
            if 'actor_weight_head' in checkpoint:
                self.model.actor_weight_head.load_state_dict(checkpoint['actor_weight_head'], strict=False)

            # Try to load critic; if structure mismatches, skip (we use actor for scoring)
            if 'critic_value_head' in checkpoint:
                try:
                    # Rebuild critic head from checkpoint structure
                    critic_keys = [k for k in checkpoint['critic_value_head'].keys() if k.endswith('.0.weight')]
                    n_heads = len(critic_keys)
                    if n_heads > 0:
                        critic_mid_dim = checkpoint['critic_value_head']['heads.0.0.weight'].shape[0]
                        # Build matching MultiHeadCritic
                        class MultiHeadCritic(torch.nn.Module):
                            def __init__(self, hidden_d, mid_d, n_h):
                                super().__init__()
                                self.head_weights = torch.nn.Parameter(torch.ones(n_h) / n_h)
                                self.heads = torch.nn.ModuleList([
                                    torch.nn.Sequential(
                                        torch.nn.Linear(hidden_d, mid_d),
                                        torch.nn.ReLU(),
                                        torch.nn.Linear(mid_d, 1)
                                    ) for _ in range(n_h)
                                ])
                            def forward(self, x):
                                outputs = torch.cat([h(x) for h in self.heads], dim=-1)
                                weights = torch.softmax(self.head_weights, dim=0)
                                return outputs * weights.unsqueeze(0)
                        self.model.critic_value_head = MultiHeadCritic(hidden_dim, critic_mid_dim, n_heads)
                    self.model.critic_value_head.load_state_dict(checkpoint['critic_value_head'], strict=False)
                except Exception as e:
                    logger.warning(f"Critic head load skipped: {e}")

            # Load cash_logit
            if 'cash_logit' in checkpoint:
                cash = checkpoint['cash_logit']
                if isinstance(cash, torch.Tensor) and cash.dim() >= 1:
                    # It's the state_dict of nn.Linear -> rebuild
                    try:
                        self.model.cash_logit.load_state_dict(cash, strict=False)
                    except Exception:
                        pass

            self.model.to(self.device)
            self.model.eval()
            logger.info(f"成功加载模型: {self.model_path} (state_dim={state_dim}, max_stocks={max_stocks})")
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise

    def _fetch_and_prepare_state(self, stock_code: str) -> Optional[np.ndarray]:
        """Fetch recent market data, add indicators, normalize, and return state array.

        Returns:
            Normalized state array with shape (seq_length, num_features) or None on failure
        """
        # Fetch recent data — need enough for indicator warmup (e.g. 120 SMA) + seq_length
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=400)).strftime("%Y%m%d")

        try:
            df = self._data_source.fetch_stock_data(
                symbol=stock_code,
                start_date=start_date,
                end_date=end_date,
                adjust="hfq"
            )
        except Exception as e:
            logger.warning(f"获取 {stock_code} 数据失败: {e}")
            return None

        if df is None or df.empty or len(df) < 30:
            logger.warning(f"{stock_code} 数据不足（需要至少 {self.seq_length + 30} 行）")
            return None

        # Add technical indicators
        try:
            df = self._preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)
        except Exception as e:
            logger.warning(f"{stock_code} 添加技术指标失败: {e}")
            return None

        # For indicators that couldn't be computed (insufficient history),
        # forward-fill or fill with available data
        for col in TRAINING_INDICATORS:
            col_names = [c for c in df.columns if col in c]
            for c in col_names:
                if df[c].isna().all():
                    # Fill with neutral/default values
                    if 'sma' in c or 'ma' in c:
                        df[c] = df['收盘'] if '收盘' in df.columns else df.iloc[:, 3]
                    else:
                        df[c] = 0.0
                elif df[c].isna().any():
                    df[c] = df[c].ffill().bfill()

        # Drop rows that still have NaN after fill (should be rare)
        df = df.dropna()

        if len(df) < self.seq_length:
            logger.warning(f"{stock_code} 清洗后数据不足 {self.seq_length} 行")
            return None

        # Drop non-numeric columns
        feature_cols = [c for c in df.columns if c not in NON_NUMERIC_COLUMNS]
        df_features = df[feature_cols].select_dtypes(include=[np.number])

        # Take last seq_length rows
        df_window = df_features.iloc[-self.seq_length:]

        # Normalize
        state = self._normalizer.normalize_array(df_window)
        return state.astype(np.float32)

    def _estimate_uncertainty(self, state: np.ndarray, num_perturbations: int = 10,
                              perturbation_ratio: float = 0.02) -> float:
        """Estimate uncertainty via input perturbation method.

        Generates perturbed versions of the input state and measures the
        variance of the model's actor output across perturbations.

        Returns:
            Uncertainty value in [0, 1]
        """
        perturbed_states = []
        for _ in range(num_perturbations):
            noise = np.random.uniform(-perturbation_ratio, perturbation_ratio, size=state.shape).astype(np.float32)
            perturbed = state * (1 + noise)
            perturbed_states.append(perturbed)

        perturbed_tensor = torch.FloatTensor(np.array(perturbed_states)).to(self.device)
        # Shape: (num_perturbations, seq_length, num_features)

        self.model.eval()
        with torch.no_grad():
            try:
                all_logits = []
                for i in range(num_perturbations):
                    single = perturbed_tensor[i:i+1]
                    actor_logits, critic_values, cash_logits = self.model(single, torch.tensor([[0]]))
                    # Use the first logit as a proxy for the stock's predicted return direction
                    all_logits.append(actor_logits[0, 0].item())

                actions = np.array(all_logits)
                action_std = np.std(actions)
                action_mean = np.abs(np.mean(actions))

                if action_mean > 1e-6:
                    raw_uncertainty = action_std / action_mean
                else:
                    raw_uncertainty = action_std

                return min(1.0, raw_uncertainty)
            except Exception as e:
                logger.warning(f"不确定性估算失败: {e}")
                return 0.5

    def _predict_return_prob(self, state: np.ndarray) -> float:
        """Predict the probability of positive future return using the model.

        Uses the model's critic value head output as a proxy for return prediction.
        Higher critic values indicate more optimistic outlook.

        Returns:
            return_prob in [0, 1]
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            try:
                actor_logits, critic_values, cash_logits = self.model(state_tensor, torch.tensor([[0]]))

                # Use the first horizon's critic prediction as return proxy
                # critic_values shape: (batch, n_horizons)
                pred_value = float(critic_values[0, 0].cpu().numpy())

                # Map to probability using sigmoid-like normalization
                # Critic values are typically in range [-2, 2] for normalized returns
                return_prob = 1.0 / (1.0 + np.exp(-pred_value))
                return float(np.clip(return_prob, 0.0, 1.0))
            except Exception as e:
                logger.warning(f"收益预测失败: {e}")
                return 0.5

    def score_stocks(self, stock_codes: List[str], seq_length: int = 10) -> List[Dict]:
        """Score stocks using real market data and model inference.

        Args:
            stock_codes: 股票代码列表
            seq_length: 序列长度

        Returns:
            List of scoring result dicts with scores and interpretation
        """
        if not self.model:
            raise RuntimeError("模型未加载")

        results = []
        for idx, code in enumerate(stock_codes):
            # Fetch data and prepare state
            state = self._fetch_and_prepare_state(code)

            if state is None:
                # Data fetch failed — return explicit error result
                results.append({
                    "stock_code": code,
                    "return_prob": 0.0,
                    "uncertainty": 1.0,
                    "composite_score": 0.0,
                    "rank": 0,
                    "interpretation": f"无法获取 {code} 的行情数据，请检查股票代码是否正确或稍后重试",
                    "action_suggestion": "数据获取失败",
                    "risk_level": "high",
                    "risk_note": "无法获取数据，无法进行评估",
                })
                continue

            # Model inference
            return_prob = self._predict_return_prob(state)

            # Uncertainty estimation
            uncertainty = self._estimate_uncertainty(state)

            # Composite score: weighted combination
            # Higher return_prob and lower uncertainty -> higher score
            composite_score = 0.6 * return_prob + 0.4 * (1.0 - uncertainty)
            composite_score = float(np.clip(composite_score, 0.0, 1.0))

            # Generate interpretation
            interpretation, action_suggestion, risk_level, risk_note = _generate_interpretation(
                return_prob, uncertainty, composite_score
            )

            results.append({
                "stock_code": code,
                "return_prob": round(return_prob, 4),
                "uncertainty": round(uncertainty, 4),
                "composite_score": round(composite_score, 4),
                "rank": 0,  # Will be set by caller after sorting
                "interpretation": interpretation,
                "action_suggestion": action_suggestion,
                "risk_level": risk_level,
                "risk_note": risk_note,
            })

        return results

    def get_model_info(self) -> Dict:
        return {
            "model_path": self.model_path,
            "is_loaded": self.model is not None,
            "device": str(self.device),
        }


def load_model(model_path: str) -> PortfolioActorCritic:
    """Load model (compatibility wrapper)."""
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        state_dim = checkpoint.get('state_dim', 37)
        max_stocks = checkpoint.get('max_stocks', 10)
        hidden_dim = checkpoint.get('hidden_dim', 256)
        model = PortfolioActorCritic(
            state_dim=state_dim, max_stocks=max_stocks, action_dim=max_stocks, hidden_dim=hidden_dim,
        )
        model.load_checkpoint(model_path)
        return model
    except Exception as e:
        logger.error(f"加载模型失败: {e}")
        raise
