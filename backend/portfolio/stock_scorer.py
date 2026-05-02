"""
PortfolioStockScorer - 批量打分（推理用）

用于对多只股票进行评分和排序
"""

import os
import sys
from typing import List, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig
from core.data_manager import DataManager
from core.state_builder import StateBuilder
from .networks import PortfolioActorCritic


class PortfolioStockScorer:
    """
    组合股票评分器

    对多只股票进行批量打分，返回每只股票的评分和不确定性估计
    """

    def __init__(
        self,
        model_path: str,
        seq_length: int = 10,
        device: str = None
    ):
        """
        初始化评分器

        Args:
            model_path: 模型检查点路径
            seq_length: 序列长度
            device: 计算设备
        """
        self.model_path = model_path
        self.seq_length = seq_length
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load config from checkpoint
        self.config = self._load_config()

        # Create data manager
        self.data_manager = DataManager(self.config.paths.stock_data_path)

        # Create state builder
        self.state_builder = StateBuilder(self.data_manager)

        # Load model
        self.policy = self._load_model()
        self.policy.eval()

        print(f"[PortfolioStockScorer] Loaded model from {model_path}")
        print(f"[PortfolioStockScorer] Using device: {self.device}")

    def _load_config(self) -> SystemConfig:
        """从检查点加载配置"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location='cpu')
        config_dict = checkpoint.get('config', {})

        if config_dict:
            return SystemConfig.from_dict(config_dict)
        else:
            return SystemConfig()

    def _load_model(self) -> PortfolioActorCritic:
        """加载模型，自动识别 Portfolio checkpoint 或单股票 RL checkpoint 格式"""
        checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)

        is_single_stock_format = (
            'actor_state_dict' in checkpoint or 'actor_backbone' in checkpoint
        )

        if is_single_stock_format:
            return self._load_from_single_stock_checkpoint(checkpoint)
        else:
            return self._load_from_portfolio_checkpoint(checkpoint)

    def _load_from_single_stock_checkpoint(self, checkpoint) -> PortfolioActorCritic:
        """从单股票RL训练的checkpoint加载（只加载backbone，heads随机初始化）"""
        model_config = checkpoint.get('model_config', {})
        state_dim = model_config.get('state_dim', None)
        if state_dim is None:
            actor_sd = checkpoint.get('actor_state_dict', {})
            backbone_sd = actor_sd.get('actor_backbone', {})
            emb_w = backbone_sd.get('enc_embedding.value_embedding.weight')
            state_dim = emb_w.shape[1] if emb_w is not None else 37

        hidden_dim = model_config.get('hidden_dim', 256)

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=10,
            hidden_dim=hidden_dim,
        ).to(self.device)

        # 只加载 backbone（特征提取器），actor/critic heads 维度不匹配，用随机初始化
        actor_sd = checkpoint.get('actor_state_dict', {})
        backbone_sd = actor_sd.get('actor_backbone', {})
        if backbone_sd:
            missing, unexpected = policy.backbone.load_state_dict(backbone_sd, strict=False)
            print(f"[PortfolioStockScorer] Loaded backbone from single-stock checkpoint "
                  f"({len(backbone_sd)} keys, missing={len(missing)}, unexpected={len(unexpected)})")
        print("[PortfolioStockScorer] Actor/critic heads use random init (single-stock format)")

        policy.eval()
        return policy

    def _load_from_portfolio_checkpoint(self, checkpoint) -> PortfolioActorCritic:
        """从 Portfolio 自有 checkpoint 格式加载"""
        state_dim = 30 + 3
        max_stocks = self.config.portfolio.max_stocks

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=max_stocks,
            hidden_dim=self.config.model.hidden_dim,
            n_attention_heads=self.config.portfolio.n_attention_heads,
            n_attention_layers=self.config.portfolio.n_attention_layers,
            dropout=self.config.model.dropout
        ).to(self.device)

        policy.load_state_dict(checkpoint['policy_state_dict'])
        policy.eval()
        return policy

    def _get_single_stock_state(
        self,
        stock_code: str,
        dataset_type: str = "raw"
    ) -> np.ndarray:
        """
        获取单只股票的状态

        Args:
            stock_code: 股票代码
            dataset_type: 数据集类型

        Returns:
            状态数组
        """
        # Preload if not already loaded
        if not self.data_manager.get_cache_keys():
            self.data_manager.preload(
                [(stock_code, dataset_type)],
                self.seq_length
            )

        # Get latest date index
        cache = self.data_manager.get_stock_data(stock_code, dataset_type)
        date_idx = len(cache.df)

        # Build state (no position, full cash)
        state = self.state_builder.build_single_stock_state(
            stock_code=stock_code,
            date_idx=date_idx,
            seq_length=self.seq_length,
            stock_owned=0,
            balance=100000.0,  # Dummy balance
            dataset_type=dataset_type
        )

        return state

    def score_stocks(
        self,
        stock_codes: List[str],
        dataset_type: str = "raw"
    ) -> List[Dict]:
        """
        对多只股票进行评分

        Args:
            stock_codes: 股票代码列表
            dataset_type: 数据集类型

        Returns:
            评分结果列表，每项包含:
                - stock_code: 股票代码
                - return_prob: 收益概率
                - uncertainty: 不确定性
                - composite_score: 综合评分
        """
        results = []

        # Preload all stocks
        stock_list = [(code, dataset_type) for code in stock_codes]
        self.data_manager.preload(stock_list, self.seq_length)

        with torch.no_grad():
            for code in stock_codes:
                try:
                    # Get state
                    state = self._get_single_stock_state(code, dataset_type)

                    # Convert to tensor
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(self.device)
                    # Shape: (1, 1, seq_len, features)

                    # Forward pass (4 returns: weight_logits, value, return_preds, head_values)
                    weight_logits, value, return_preds, _ = self.policy(state_tensor)

                    # Calculate scores
                    weights = torch.softmax(weight_logits, dim=-1)
                    stock_weight = weights[0, 0].item()  # First stock weight
                    cash_weight = weights[0, -1].item()  # Cash weight

                    # Uncertainty estimation (entropy-based)
                    entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=-1)
                    uncertainty = entropy.item() / np.log(weights.shape[-1])  # Normalized entropy

                    # Return probability (if available)
                    if return_preds is not None:
                        # Use first horizon prediction
                        return_prob = torch.sigmoid(return_preds[0, 0, 0]).item()
                    else:
                        return_prob = stock_weight

                    # Composite score
                    # Higher weight, lower uncertainty, higher return prob = better
                    composite_score = (
                        0.4 * stock_weight +
                        0.3 * (1 - uncertainty) +  # Inverse uncertainty
                        0.3 * return_prob
                    )

                    results.append({
                        'stock_code': code,
                        'return_prob': float(return_prob),
                        'uncertainty': float(uncertainty),
                        'composite_score': float(composite_score),
                        'stock_weight': float(stock_weight),
                        'cash_weight': float(cash_weight),
                        'value_estimate': float(value.item())
                    })

                except Exception as e:
                    print(f"[PortfolioStockScorer] Error scoring {code}: {e}")
                    results.append({
                        'stock_code': code,
                        'return_prob': 0.0,
                        'uncertainty': 1.0,
                        'composite_score': 0.0,
                        'error': str(e)
                    })

        # Sort by composite score descending
        results.sort(key=lambda x: x['composite_score'], reverse=True)

        return results

    def score_with_perturbation(
        self,
        stock_codes: List[str],
        dataset_type: str = "raw",
        n_perturbations: int = 10,
        perturbation_ratio: float = 0.01
    ) -> List[Dict]:
        """
        使用扰动估计不确定性

        Args:
            stock_codes: 股票代码列表
            dataset_type: 数据集类型
            n_perturbations: 扰动次数
            perturbation_ratio: 扰动比例

        Returns:
            评分结果列表
        """
        results = []

        # Preload all stocks
        stock_list = [(code, dataset_type) for code in stock_codes]
        self.data_manager.preload(stock_list, self.seq_length)

        with torch.no_grad():
            for code in stock_codes:
                try:
                    # Get base state
                    base_state = self._get_single_stock_state(code, dataset_type)

                    # Collect predictions with perturbations
                    predictions = []

                    for _ in range(n_perturbations + 1):
                        if _ == 0:
                            # Original state
                            state = base_state
                        else:
                            # Perturbed state
                            noise = np.random.normal(0, perturbation_ratio, base_state.shape)
                            state = base_state * (1 + noise)

                        # Convert to tensor
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(self.device)

                        # Forward pass (4 returns)
                        weight_logits, _, _, _ = self.policy(state_tensor)
                        weights = torch.softmax(weight_logits, dim=-1)
                        stock_weight = weights[0, 0].item()

                        predictions.append(stock_weight)

                    # Calculate statistics
                    mean_pred = np.mean(predictions)
                    std_pred = np.std(predictions)
                    uncertainty = std_pred / (mean_pred + 1e-8) if mean_pred > 0 else std_pred

                    # Composite score
                    composite_score = mean_pred * (1 - min(uncertainty, 1.0))

                    results.append({
                        'stock_code': code,
                        'return_prob': float(mean_pred),
                        'uncertainty': float(uncertainty),
                        'composite_score': float(composite_score),
                        'std': float(std_pred)
                    })

                except Exception as e:
                    print(f"[PortfolioStockScorer] Error scoring {code}: {e}")
                    results.append({
                        'stock_code': code,
                        'return_prob': 0.0,
                        'uncertainty': 1.0,
                        'composite_score': 0.0,
                        'error': str(e)
                    })

        # Sort by composite score
        results.sort(key=lambda x: x['composite_score'], reverse=True)

        return results

    def get_top_k_stocks(
        self,
        stock_codes: List[str],
        k: int = 5,
        min_score: float = 0.0
    ) -> List[Dict]:
        """
        获取 Top K 股票

        Args:
            stock_codes: 股票代码列表
            k: 返回数量
            min_score: 最小分数阈值

        Returns:
            Top K 股票列表
        """
        scores = self.score_stocks(stock_codes)

        # Filter by min score
        filtered = [s for s in scores if s['composite_score'] >= min_score]

        # Return top k
        return filtered[:k]
