"""
StateBuilder - 状态构建器（共享层）

提供三种构建模式：
1. 单股票模式：(seq_len, features + 2)  — SingleStockEnv 用
2. 组合模式（基础）：(N, seq_len, features + 3) — PortfolioEnv 用
3. 组合模式（混合）：(N, seq_len, features + 6) — PortfolioEnv 用（含预测特征）
"""

from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np
import pandas as pd

from core.data_manager import DataManager
from core.state_space import get_state_normalizer

if TYPE_CHECKING:
    from portfolio.stock_scorer import PortfolioStockScorer


class StateBuilder:
    """
    状态构建器（共享层）

    提供三种构建模式：
    1. 单股票模式：(seq_len, features + 2)  — SingleStockEnv 用
    2. 组合模式（基础）：(N, seq_len, features + 3) — PortfolioEnv 用
    3. 组合模式（混合）：(N, seq_len, features + 6) — PortfolioEnv 用（含预测特征）
    """

    def __init__(self, data_manager: DataManager):
        """
        初始化 StateBuilder

        Args:
            data_manager: DataManager 实例
        """
        self.data_manager = data_manager
        self.normalizer = get_state_normalizer()

        # 预测特征缓存（避免重复计算）
        self._prediction_cache: Optional[Dict] = None
        self._prediction_cache_key: Optional[Tuple] = None

    def build_single_stock_state(
        self,
        stock_code: str,
        date_idx: int,
        seq_length: int,
        stock_owned: int,
        balance: float,
        dataset_type: str = "train"
    ) -> np.ndarray:
        """
        构建单股票状态 (seq_len, features+2)

        Args:
            stock_code: 股票代码
            date_idx: 当前日期索引
            seq_length: 序列长度
            stock_owned: 持仓数量
            balance: 现金余额
            dataset_type: 数据集类型

        Returns:
            归一化状态数组 (seq_len, features+2)
        """
        # Get data window with fallback logic
        state_df, _ = self.data_manager.get_data_window(
            stock_code, date_idx, seq_length, dataset_type
        )

        # Handle insufficient data
        actual_len = len(state_df)
        if actual_len < seq_length:
            if actual_len > 0:
                first_row = state_df.iloc[0:1]
                padding_needed = seq_length - actual_len
                padding = pd.concat([first_row] * padding_needed, ignore_index=True)
                state_df = pd.concat([padding, state_df], ignore_index=True)
            else:
                # Return zeros if no data
                cache = self.data_manager.get_stock_data(stock_code, dataset_type)
                num_features = len(cache.columns) if cache.columns else 30
                return np.zeros((seq_length, num_features + 2))

        # Get price offset
        price_offset = self.data_manager.get_price_offset(stock_code, dataset_type)
        self.normalizer.set_price_offset(price_offset)

        # Normalize with account features
        return self.normalizer.normalize_with_account(
            state_df, stock_owned, balance
        )

    def build_portfolio_state(
        self,
        stock_codes: List[str],
        date_idx: int,
        seq_length: int,
        positions: Dict[str, int],
        cash: float,
        total_value: float,
        dataset_type: str = "train"
    ) -> np.ndarray:
        """
        构建组合状态 (N, seq_len, features+3)

        账户特征（附加到每只股票的最后3列）：
        - col[-3]: position_weight_i — 该股票当前仓位占总资产比例 [0, 1]
        - col[-2]: cash_ratio — 当前现金占总资产比例 [0, 1]
        - col[-1]: total_value_scaled — 总资产缩放值（× 2^-12）

        Args:
            stock_codes: 股票代码列表 (N 只)
            date_idx: 当前日期索引
            seq_length: 序列长度
            positions: {stock_code: shares} 持仓字典
            cash: 现金余额
            total_value: 总资产
            dataset_type: 数据集类型

        Returns:
            归一化状态数组 (N, seq_len, features+3)
        """
        if not stock_codes:
            raise ValueError("stock_codes cannot be empty")

        # Build state for each stock
        stock_states = []
        cache = self.data_manager.get_stock_data(stock_codes[0], dataset_type)
        num_features = len(cache.columns) if cache.columns else 30

        for code in stock_codes:
            # Get market data window
            state_df, _ = self.data_manager.get_data_window(
                code, date_idx, seq_length, dataset_type
            )

            # Handle insufficient data
            actual_len = len(state_df)
            if actual_len < seq_length:
                if actual_len > 0:
                    first_row = state_df.iloc[0:1]
                    padding_needed = seq_length - actual_len
                    padding = pd.concat([first_row] * padding_needed, ignore_index=True)
                    state_df = pd.concat([padding, state_df], ignore_index=True)
                else:
                    # Create zeros if no data
                    state_df = pd.DataFrame(
                        np.zeros((seq_length, num_features)),
                        columns=cache.columns if cache.columns else None
                    )

            # Get price offset and normalize market features
            price_offset = self.data_manager.get_price_offset(code, dataset_type)
            self.normalizer.set_price_offset(price_offset)

            # Normalize market features only (without account features)
            market_state = self.normalizer.normalize(state_df)

            # Calculate account features for this stock
            position_shares = positions.get(code, 0)

            # Get current price for position value calculation
            try:
                current_price = self._get_current_price(code, date_idx, dataset_type)
                position_value = position_shares * current_price
            except:
                position_value = 0.0

            # Calculate ratios
            position_weight = position_value / total_value if total_value > 0 else 0.0
            cash_ratio = cash / total_value if total_value > 0 else 0.0
            total_value_scaled = total_value / 4096.0  # 2^12 scaling

            # Append account features to each time step
            account_features = np.array([
                [position_weight, cash_ratio, total_value_scaled]
                for _ in range(seq_length)
            ])

            # Combine market and account features
            stock_state = np.concatenate([market_state, account_features], axis=1)
            stock_states.append(stock_state)

        # Stack to (N, seq_len, features+3)
        return np.array(stock_states)

    def build_portfolio_state_with_predictions(
        self,
        stock_codes: List[str],
        date_idx: int,
        seq_length: int,
        positions: Dict[str, int],
        cash: float,
        total_value: float,
        stock_scorer: Optional['PortfolioStockScorer'] = None,
        dataset_type: str = "train",
        use_cache: bool = True
    ) -> np.ndarray:
        """
        构建组合状态（混合方案）：支持预测特征 (N, seq_len, features+6)

        状态结构：
        - 基础特征：市场数据 (OHLC + 技术指标)
        - 账户特征（3个）：position_weight, cash_ratio, total_value_scaled
        - 预测特征（3个）：rank_score, uncertainty, predicted_return

        Args:
            stock_codes: 股票代码列表 (N 只)
            date_idx: 当前日期索引
            seq_length: 序列长度
            positions: {stock_code: shares} 持仓字典
            cash: 现金余额
            total_value: 总资产
            stock_scorer: PortfolioStockScorer实例（可选）
            dataset_type: 数据集类型
            use_cache: 是否使用预测缓存

        Returns:
            归一化状态数组
            - 如果 stock_scorer=None: (N, seq_len, features+3)
            - 如果提供 stock_scorer: (N, seq_len, features+6)
        """
        # 1. 构建基础状态（市场数据 + 账户特征）
        base_state = self.build_portfolio_state(
            stock_codes=stock_codes,
            date_idx=date_idx,
            seq_length=seq_length,
            positions=positions,
            cash=cash,
            total_value=total_value,
            dataset_type=dataset_type
        )  # Shape: (N, seq_len, features+3)

        # 2. 如果未提供 scorer，直接返回基础状态
        if stock_scorer is None:
            return base_state

        # 3. 批量预测获取排序特征
        try:
            # 缓存机制：避免同一step重复预测
            cache_key = (tuple(stock_codes), date_idx, dataset_type)

            if use_cache and self._prediction_cache_key == cache_key and self._prediction_cache is not None:
                # 使用缓存
                prediction_scores = self._prediction_cache
            else:
                # 批量评分（一次性预测所有股票）
                prediction_scores = stock_scorer.score_stocks(
                    stock_codes=stock_codes,
                    dataset_type=dataset_type
                )

                # 更新缓存
                if use_cache:
                    self._prediction_cache = prediction_scores
                    self._prediction_cache_key = cache_key

            # 4. 提取预测特征并归一化
            N = len(stock_codes)
            prediction_features = np.zeros((N, seq_length, 3))

            # 将评分结果转为字典（方便查找）
            score_dict = {score['stock_code']: score for score in prediction_scores}

            for i, code in enumerate(stock_codes):
                if code in score_dict:
                    score_info = score_dict[code]

                    # 提取3个预测特征
                    rank_score = self._normalize_rank_score(
                        score_info.get('composite_score', 0.0),
                        prediction_scores
                    )
                    uncertainty = np.clip(score_info.get('uncertainty', 0.5), 0.0, 1.0)
                    predicted_return = np.clip(score_info.get('return_prob', 0.5), 0.0, 1.0)

                    # 广播到整个序列
                    prediction_features[i] = np.tile(
                        [rank_score, uncertainty, predicted_return],
                        (seq_length, 1)
                    )
                else:
                    # 如果评分失败，使用默认值（中性）
                    prediction_features[i] = np.tile([0.5, 0.5, 0.5], (seq_length, 1))

            # 5. 拼接预测特征到基础状态
            extended_state = np.concatenate([base_state, prediction_features], axis=-1)
            # Shape: (N, seq_len, features+6)

            return extended_state

        except Exception as e:
            # 如果预测失败，降级为基础状态
            print(f"[StateBuilder] Warning: Prediction failed, falling back to base state. Error: {e}")
            return base_state

    def _normalize_rank_score(
        self,
        composite_score: float,
        all_scores: List[Dict]
    ) -> float:
        """
        归一化排序分数到 [0, 1]

        Args:
            composite_score: 当前股票的综合得分
            all_scores: 所有股票的评分列表

        Returns:
            归一化的排序分数 [0, 1]，1表示最高分
        """
        try:
            # 提取所有分数
            scores = [s.get('composite_score', 0.0) for s in all_scores]

            if not scores or len(scores) == 1:
                return 0.5  # 单个股票或空列表返回中性值

            # Min-Max归一化
            min_score = min(scores)
            max_score = max(scores)

            if max_score - min_score < 1e-6:
                return 0.5  # 所有分数相同

            normalized = (composite_score - min_score) / (max_score - min_score)
            return np.clip(normalized, 0.0, 1.0)

        except Exception as e:
            print(f"[StateBuilder] Warning: Rank score normalization failed: {e}")
            return 0.5

    def clear_prediction_cache(self) -> None:
        """清除预测缓存"""
        self._prediction_cache = None
        self._prediction_cache_key = None

    def _get_current_price(self, stock_code: str, date_idx: int, dataset_type: str) -> float:
        """获取当前价格（内部辅助方法）"""
        cache = self.data_manager.get_stock_data(stock_code, dataset_type)
        if date_idx < 0:
            date_idx = 0
        if date_idx >= len(cache.df):
            date_idx = len(cache.df) - 1

        df = cache.df
        price_offset = cache.price_offset

        # Try to get close price
        for col in ['close', '收盘']:
            if col in df.columns:
                price = float(df.iloc[date_idx][col])
                return price + price_offset if price_offset > 0 else price

        # Fallback to first column
        price = float(df.iloc[date_idx].iloc[0])
        return price + price_offset if price_offset > 0 else price

    def build_state_for_inference(
        self,
        stock_code: str,
        df: pd.DataFrame,
        stock_owned: int,
        balance: float,
        price_offset: float = 0.0
    ) -> np.ndarray:
        """
        为推理构建状态（使用外部数据）

        Args:
            stock_code: 股票代码
            df: 外部数据 DataFrame
            stock_owned: 持仓数量
            balance: 现金余额
            price_offset: 价格偏移量

        Returns:
            归一化状态数组
        """
        self.normalizer.set_price_offset(price_offset)
        return self.normalizer.normalize_with_account(df, stock_owned, balance)

    def get_state_shape(
        self,
        stock_code: str,
        seq_length: int,
        dataset_type: str = "train",
        mode: str = "single"
    ) -> Tuple[int, ...]:
        """
        获取状态形状

        Args:
            stock_code: 股票代码
            seq_length: 序列长度
            dataset_type: 数据集类型
            mode: "single" 或 "portfolio"

        Returns:
            状态形状元组
        """
        cache = self.data_manager.get_stock_data(stock_code, dataset_type)
        num_features = len(cache.columns) if cache.columns else 30

        if mode == "single":
            return (seq_length, num_features + 2)
        elif mode == "portfolio":
            # Portfolio mode: (N, seq_len, features+3)
            # Note: N is determined at runtime
            return (seq_length, num_features + 3)
        else:
            raise ValueError(f"Unknown mode: {mode}")
