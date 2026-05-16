"""
PortfolioEnv - 组合交易环境

与 SingleStockDayEnv 完全解耦，但共享 DataManager、StateBuilder 等。
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig, PortfolioConfig
from core.data_manager import DataManager
from core.state_builder import StateBuilder
from core.risk_metrics import RiskMetrics
from core.transaction_cost import TransactionCostCalculator
from core.benchmark import BuyAndHoldBenchmark
from .portfolio_state import PortfolioState
from .reward import PortfolioReward


class PortfolioEnv:
    """
    组合交易环境

    状态空间: (N, seq_len, features + 2)
    动作空间: (N + 1,) — N只股票 + 1个现金
    """

    def __init__(self, config: SystemConfig, allow_empty: bool = False):
        """
        初始化组合环境

        Args:
            config: SystemConfig 实例
            allow_empty: 是否允许在没有数据的情况下创建环境（用于API验证）
        """
        self.config = config
        self.portfolio_config: PortfolioConfig = config.portfolio

        # 共享层
        self.data_manager = DataManager(config.paths.stock_data_path)
        self.state_builder = StateBuilder(self.data_manager)
        self.risk_metrics = RiskMetrics()
        self.cost_calculator = TransactionCostCalculator(
            fee_rate=getattr(config.env, 'transaction_fee', 0.001)
        )

        # 组合特有
        self.portfolio_state = PortfolioState(
            initial_cash=self.portfolio_config.initial_cash
        )
        self.reward_fn = PortfolioReward(self.portfolio_config)
        self.benchmark = BuyAndHoldBenchmark()

        # 数据加载
        self.stock_pool = self.portfolio_config.stock_pool
        self.stock_codes = [code for code, _ in self.stock_pool]

        # 检查股票池是否为空
        if not self.stock_codes:
            if allow_empty:
                # API验证模式：设置基本属性，跳过数据加载
                self._setup_empty_environment()
                return
            else:
                raise ValueError("股票池为空! 请先添加股票到股票池。")

        # 数据加载 - 始终使用 raw 数据（复用单股票训练的数据处理流程）
        # 类似于 SingleStockDayEnv，直接使用原始 CSV + 动态计算技术指标
        seq_length = self.portfolio_config.base_seq_length
        try:
            # 将 stock_pool 转换为 raw 数据集（忽略用户选择的数据集类型）
            raw_stock_pool = [(code, "raw") for code, _ in self.stock_pool]
            self.data_manager.preload(raw_stock_pool, seq_length)
        except ValueError as e:
            if "No stock data could be loaded" in str(e):
                raise ValueError(
                    f"无法加载股票数据! 请确保已下载股票数据到: {config.paths.stock_data_path}\n"
                    f"当前股票池: {self.stock_codes}\n"
                    f"请使用 /api/data/download 下载数据，或使用 /api/data/stocks 检查可用股票。"
                )
            raise

        # 对齐日期 - 始终使用 raw 数据
        self.aligned_dates = self.data_manager.get_aligned_dates(
            self.stock_codes,
            dataset_type="raw"
        )
        if len(self.aligned_dates) == 0:
            raise ValueError(
                f"No aligned dates found for raw data!\n"
                f"Stock pool: {self.stock_codes}\n"
                f"Please check your stock data exists in: {config.paths.stock_data_path}"
            )

        # 当前状态
        self.active_stocks: List[str] = []
        self.current_date_idx: int = 0
        self.current_seq_length: int = seq_length
        self.episode_step: int = 0
        configured_upper = int(getattr(self.portfolio_config, "max_stocks_upper_bound", 0) or 0)
        auto_upper = int(getattr(self.portfolio_config, "max_stocks", 0) or 0)
        if auto_upper <= 0:
            auto_upper = len(self.stock_codes)
        self.max_stocks_upper_bound: int = max(
            configured_upper if configured_upper > 0 else auto_upper,
            len(self.stock_codes),
        )

        # Action/observation spaces
        self._action_dim = None  # Will be set based on active_stocks
        self._obs_shape = None

        # Episode tracking
        self.initial_value = self.portfolio_config.initial_cash
        self.benchmark_positions: Dict[str, float] = {}
        self.benchmark_initialized: bool = False

    def _setup_empty_environment(self) -> None:
        """设置空环境（用于验证模式）"""
        seq_length = self.portfolio_config.base_seq_length
        self.aligned_dates = []
        self.active_stocks = []
        self.current_date_idx = 0
        self.current_seq_length = seq_length
        self.episode_step = 0
        self._action_dim = None
        self._obs_shape = None
        self.initial_value = self.portfolio_config.initial_cash
        self.benchmark_positions = {}
        self.benchmark_initialized = False

    def _sample_active_stocks(self) -> List[str]:
        """返回当前股票池中的全部股票（全股票池逐步决策）。"""
        return self.stock_codes.copy()

    def _get_prices_at(self, date_idx: int, price_type: str = "close") -> Dict[str, float]:
        """获取指定日期的开盘/收盘价格。"""
        prices = {}
        normalized_type = (price_type or "close").lower()
        col_candidates = {
            "open": ["open", "开盘"],
            "close": ["close", "收盘"],
        }.get(normalized_type, ["close", "收盘"])

        for code in self.active_stocks:
            try:
                cache = self.data_manager.get_stock_data(code, "raw")
                idx = min(max(int(date_idx), 0), len(cache.df) - 1)

                for col in col_candidates:
                    if col in cache.df.columns:
                        price = float(cache.df.iloc[idx][col])
                        if cache.price_offset > 0:
                            price += cache.price_offset
                        prices[code] = price
                        break
            except Exception as e:
                print(f"[PortfolioEnv] Warning: Could not get price for {code}: {e}")
                prices[code] = 0.0

        return prices

    def _get_current_prices(self) -> Dict[str, float]:
        """获取当前决策日收盘价。"""
        return self._get_prices_at(self.current_date_idx, "close")

    def reset(self) -> Tuple[np.ndarray, Dict]:
        """
        重置环境

        Returns:
            Tuple of (initial_state, info)
        """
        # 验证 aligned_dates
        if len(self.aligned_dates) == 0:
            raise ValueError("No aligned dates available! Check that stock data files exist.")

        # 全股票池决策：每个 step 都在完整股票集合上做权重分配
        self.active_stocks = self.stock_codes.copy()
        self._action_dim = len(self.active_stocks) + 1  # +1 for cash

        # 随机上下文长度（如果启用）
        if self.portfolio_config.variable_context:
            self.current_seq_length = np.random.randint(
                self.portfolio_config.min_seq_length,
                self.portfolio_config.max_seq_length + 1
            )
        else:
            self.current_seq_length = self.portfolio_config.base_seq_length

        # 随机选择起始决策日 T。状态窗口包含 T 收盘，动作在 T 收盘后生成，
        # 因此至少需要保留 T+1 作为实际执行/估值日期。
        min_start = max(self.current_seq_length - 1, 0)
        if len(self.aligned_dates) > min_start + 101:
            max_start = len(self.aligned_dates) - 101
        else:
            max_start = len(self.aligned_dates) - 2
        max_start = max(min_start, max_start)
        self.current_date_idx = np.random.randint(min_start, max_start + 1)

        # 重置组合状态
        self.portfolio_state.reset(self.portfolio_config.initial_cash)
        self.initial_value = self.portfolio_config.initial_cash

        # 重置奖励函数
        self.reward_fn.reset()

        # 基准策略与模型使用同一执行口径：模型在 T 收盘后决策，T+1 开盘执行；
        # 因此等权 B&H 也延迟到首个可执行日 T+1 开盘建仓，避免把隔夜跳空收益算给基准。
        self.benchmark.reset()
        self.benchmark_positions = {}
        self.benchmark_initialized = False

        # 构建初始状态
        state = self._build_state()

        info = {
            'active_stocks': self.active_stocks.copy(),
            'n_stocks': len(self.active_stocks),
            'valid_stock_count': len(self.active_stocks),
            'stock_mask': [1] * len(self.active_stocks),
            'current_date_idx': self.current_date_idx,
            'seq_length': self.current_seq_length,
            'total_value': self.portfolio_state.total_value,
            'cash': self.portfolio_state.cash,
            'positions': self.portfolio_state.positions.copy(),  # Current stock holdings
        }

        self.episode_step = 0

        return state, info

    def _build_state(self) -> np.ndarray:
        """
        构建状态。

        时间口径：current_date_idx 是决策日 T，状态窗口包含 T 收盘及以前数据；
        动作代表 T 收盘后的调仓建议，实际在 T+1 执行。

        形状: (N, seq_len, features+2)  # 市场特征 + 2个账户特征
        """
        num_features = self._get_num_features()
        if len(self.active_stocks) == 0:
            return np.zeros((0, self.current_seq_length, num_features + 2), dtype=np.float32)

        # 构建每只股票的 state
        positions = {code: self.portfolio_state.positions.get(code, 0)
                    for code in self.active_stocks}

        total_value = self.portfolio_state.total_value
        decision_close_prices = self._get_current_prices()
        state_window_end_idx = min(self.current_date_idx + 1, len(self.aligned_dates))

        stock_states = []
        for code in self.active_stocks:
            if total_value > 0 and decision_close_prices.get(code, 0) > 0:
                position_value = positions[code] * decision_close_prices[code]
                position_weight = position_value / total_value
            else:
                position_weight = 0.0

            stock_state = self.state_builder.build_single_stock_state(
                stock_code=code,
                date_idx=state_window_end_idx,
                seq_length=self.current_seq_length,
                stock_owned=position_weight,
                balance=self.portfolio_state.cash,
                dataset_type="raw"  # 始终使用 raw 数据
            )  # (seq_len, features+2)
            stock_states.append(stock_state)

        return np.array(stock_states, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行一步交易

        Args:
            action: (N+1,) 目标权重（N股票 + 1现金）

        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        self.episode_step += 1

        # 1. 解析动作为权重（避免对已归一化动作二次 softmax）
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if len(action) != self._action_dim:
            raise ValueError(f"Action dimension mismatch: expected {self._action_dim}, got {len(action)}")

        finite_nonnegative = np.all(np.isfinite(action)) and np.all(action >= 0)
        action_sum = float(np.sum(action))
        if finite_nonnegative and action_sum > 0:
            weights = action / action_sum
        else:
            sanitized = np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
            exp_action = np.exp(sanitized - np.max(sanitized))
            exp_sum = float(np.sum(exp_action))
            if exp_sum <= 0:
                weights = np.ones_like(sanitized) / len(sanitized)
            else:
                weights = exp_action / exp_sum

        stock_weights = weights[:-1]  # N stock weights
        cash_weight = float(weights[-1])     # Cash target weight
        cash_buffer = min(max(float(getattr(self.portfolio_config, "cash_buffer", 0.0)), 0.0), 1.0)
        if cash_weight < cash_buffer:
            stock_total = float(np.sum(stock_weights))
            stock_budget = max(0.0, 1.0 - cash_buffer)
            if stock_total > 0:
                stock_weights = stock_weights / stock_total * stock_budget
            cash_weight = cash_buffer

        # 2. T收盘后生成建议，T+1执行。默认 T+1 开盘执行，更贴近日K调仓助手。
        decision_date_idx = min(self.current_date_idx, len(self.aligned_dates) - 1)
        execution_date_idx = min(self.current_date_idx + 1, len(self.aligned_dates) - 1)
        decision_date = str(self.aligned_dates[decision_date_idx]) if len(self.aligned_dates) > 0 else None
        execution_date = str(self.aligned_dates[execution_date_idx]) if len(self.aligned_dates) > 0 else None
        decision_close_prices = self._get_prices_at(decision_date_idx, "close")
        execution_price_type = str(getattr(self.portfolio_config, "execution_price_type", "next_open") or "next_open")
        if execution_price_type not in {"next_open", "next_close"}:
            execution_price_type = "next_open"
        execution_price_field = "close" if execution_price_type == "next_close" else "open"
        execution_prices = self._get_prices_at(execution_date_idx, execution_price_field)
        close_prices = self._get_prices_at(execution_date_idx, "close")
        period_start_value = float(self.portfolio_state.total_value)

        # 3. 目标权重与调仓前权重
        proposed_target_weights = {
            code: float(stock_weights[i])
            for i, code in enumerate(self.active_stocks)
        }
        prev_weights = {
            code: self.portfolio_state.get_position_weight(code, decision_close_prices.get(code, 0.0))
            for code in self.active_stocks
        }
        prev_cash_weight = self.portfolio_state.get_cash_ratio()
        proposed_cash_weight = cash_weight
        proposed_weight_delta = {
            code: float(proposed_target_weights.get(code, 0.0) - prev_weights.get(code, 0.0))
            for code in self.active_stocks
        }
        proposed_l1_weight_change = (
            sum(abs(v) for v in proposed_weight_delta.values())
            + abs(float(proposed_cash_weight - prev_cash_weight))
        )
        rebalance_threshold = max(0.0, float(getattr(self.portfolio_config, "rebalance_threshold", 0.0)))
        rebalance_l1_cap = max(0.0, float(getattr(self.portfolio_config, "max_rebalance_l1_change", 0.0)))
        rebalance_skipped = proposed_l1_weight_change <= rebalance_threshold
        rebalance_capped = False
        target_weights = proposed_target_weights

        if not rebalance_skipped and rebalance_l1_cap > 0 and proposed_l1_weight_change > rebalance_l1_cap:
            scale = rebalance_l1_cap / proposed_l1_weight_change
            target_weights = {
                code: float(prev_weights.get(code, 0.0) + proposed_weight_delta.get(code, 0.0) * scale)
                for code in self.active_stocks
            }
            cash_weight = float(prev_cash_weight + (proposed_cash_weight - prev_cash_weight) * scale)
            rebalance_capped = True

        # 先按执行价重估旧持仓，再用重估后的资产执行目标权重。
        self.portfolio_state.update_prices(execution_prices)

        # 4. 执行再平衡（交易成本在execute_rebalance中自动扣除）
        # Handle empty position (all cash - no stocks to rebalance)
        if rebalance_skipped:
            target_weights = prev_weights.copy()
            cash_weight = prev_cash_weight
            total_cost = 0.0
            shares_traded = {code: 0 for code in self.active_stocks}
            new_positions = self.portfolio_state.positions.copy()
        elif len(self.active_stocks) > 0:
            total_cost, shares_traded, new_positions = self.portfolio_state.execute_rebalance(
                target_weights,
                execution_prices,
                self.cost_calculator
            )
        else:
            target_weights = {}
            total_cost = 0.0
            shares_traded = {}
            new_positions = {}

        # 5. 推进到 T+1，并按 T+1 收盘估值
        self.current_date_idx = execution_date_idx
        new_total_value = self.portfolio_state.update_prices(close_prices)

        # 7. 更新基准：全股票等权买入并持有，首日按同一 T+1 开盘执行价建仓。
        if not self.benchmark_initialized:
            self.benchmark_positions = self.benchmark.init_equal_weight(
                self.initial_value,
                execution_prices,
            )
            self.benchmark_initialized = True
        benchmark_value = self.benchmark.update_portfolio(close_prices, self.benchmark_positions)

        # 8. 计算收益
        portfolio_return = (
            (new_total_value - period_start_value) / period_start_value
            if period_start_value > 0 else 0.0
        )
        benchmark_return = self.benchmark.get_period_return()

        # 9. 检查终止条件
        terminated = self.current_date_idx >= len(self.aligned_dates) - 1
        truncated = False

        # 10. 计算奖励（简化版本，移除weights和turnover参数）
        # 计算不确定性暴露（按调仓后实际权重）
        actual_weights = {
            code: self.portfolio_state.get_position_weight(code, close_prices.get(code, 0.0))
            for code in self.active_stocks
        }
        turnover = (
            sum(abs(shares_traded.get(code, 0)) * execution_prices.get(code, 0)
                for code in self.active_stocks) / new_total_value
            if new_total_value > 0 else 0
        )
        uncertainty_by_stock = {code: 0.0 for code in self.active_stocks}
        uncertainty_exposure = 0.0

        reward, reward_components, reward_vector = self.reward_fn.calculate(
            portfolio_return,
            benchmark_return,
            new_total_value,
            self.initial_value,
            transaction_cost=total_cost,
            exposure_uncertainty=uncertainty_exposure,
            terminated=terminated,
            weights=np.array(list(actual_weights.values())) if actual_weights else None,
            turnover=turnover,
        )

        # 11. 构建新状态
        if terminated:
            # 终止时返回实际最后状态，而非全零状态
            next_state = self._build_state()
        else:
            next_state = self._build_state()

        # 12. 构建 info（保留分析指标，但不用于训练奖励）
        # 计算实际现金权重和股票权重
        actual_cash_weight = self.portfolio_state.cash / new_total_value if new_total_value > 0 else 0.0

        weight_delta = {
            code: float(target_weights.get(code, 0.0) - prev_weights.get(code, 0.0))
            for code in self.active_stocks
        }
        cash_weight_delta = float(cash_weight - prev_cash_weight)
        applied_l1_weight_change = sum(abs(v) for v in weight_delta.values()) + abs(cash_weight_delta)

        info = {
            'total_value': new_total_value,
            'cash': self.portfolio_state.cash,
            'cash_ratio': self.portfolio_state.get_cash_ratio(),
            'portfolio_return': portfolio_return,
            'benchmark_return': benchmark_return,
            'benchmark_value': benchmark_value,
            'excess_return': portfolio_return - benchmark_return,
            'transaction_cost': total_cost,  # 保留用于分析
            'turnover': turnover,  # 换手率
            'shares_traded': shares_traded,
            'reward_components': reward_components,
            'reward_vector': reward_vector,
            'weights': actual_weights,  # Actual portfolio weights after trading
            'target_weights': target_weights,
            'proposed_target_weights': proposed_target_weights,
            'prev_weights': prev_weights,
            'weight_delta': weight_delta,
            'proposed_weight_delta': proposed_weight_delta,
            'proposed_l1_weight_change': float(proposed_l1_weight_change),
            'applied_l1_weight_change': float(applied_l1_weight_change),
            'rebalance_skipped': bool(rebalance_skipped),
            'rebalance_capped': bool(rebalance_capped),
            'rebalance_threshold': float(rebalance_threshold),
            'rebalance_l1_cap': float(rebalance_l1_cap),
            'cash_weight_delta': cash_weight_delta,
            'target_cash_weight': cash_weight,
            'proposed_cash_weight': float(proposed_cash_weight),
            'cash_buffer': float(cash_buffer),
            'cash_weight': float(actual_cash_weight),
            'prev_cash_weight': float(prev_cash_weight),
            'predicted_uncertainty': uncertainty_by_stock,
            'uncertainty_exposure': uncertainty_exposure,
            'valid_stock_count': len(self.active_stocks),
            'stock_mask': [1] * len(self.active_stocks),
            'step': self.episode_step,
            'date': execution_date,
            'decision_date': decision_date,
            'trade_date': execution_date,
            'value_date': execution_date,
            'execution_price_type': execution_price_type,
            'positions': self.portfolio_state.positions.copy(),  # Current stock holdings
        }

        return next_state, reward, terminated, truncated, info

    def _get_num_features(self) -> int:
        """获取特征数量"""
        try:
            cache = self.data_manager.get_stock_data(self.stock_codes[0], "raw")
            return len(cache.columns) if cache.columns else 30
        except:
            return 30

    @property
    def observation_space(self):
        """观察空间: (N, seq_len, features + 2) - 市场特征 + 账户特征"""
        num_features = self._get_num_features()
        return {
            'shape': (self.max_stocks_upper_bound,
                     self.portfolio_config.max_seq_length,
                     num_features + 2)
        }

    @property
    def action_space(self):
        """动作空间: (N + 1,) — N只股票 + 1个现金"""
        return {
            'shape': (self.max_stocks_upper_bound + 1,),
            'low': -np.inf,
            'high': np.inf
        }

    def get_portfolio_summary(self) -> Dict:
        """获取组合摘要"""
        prices = self._get_current_prices()
        return {
            'active_stocks': self.active_stocks,
            'total_value': self.portfolio_state.total_value,
            'cash': self.portfolio_state.cash,
            'cash_ratio': self.portfolio_state.get_cash_ratio(),
            'positions': self.portfolio_state.positions.copy(),
            'weights': {code: self.portfolio_state.get_position_weight(code, prices.get(code, 0.0))
                       for code in self.active_stocks},
            'total_return': self.portfolio_state.get_portfolio_return(),
        }

    def render(self) -> None:
        """渲染环境状态"""
        summary = self.get_portfolio_summary()
        print(f"\n=== Portfolio State (Step {self.episode_step}) ===")
        print(f"Total Value: {summary['total_value']:,.2f}")
        print(f"Cash: {summary['cash']:,.2f} ({summary['cash_ratio']*100:.1f}%)")
        print(f"Total Return: {summary['total_return']*100:.2f}%")
        print("\nPositions:")
        for code, weight in summary['weights'].items():
            shares = summary['positions'].get(code, 0)
            print(f"  {code}: {shares} shares ({weight*100:.1f}%)")

    def close(self) -> None:
        """清理资源"""
        pass

    def _compute_composite_scores(
        self,
        predictions: np.ndarray,
        uncertainties: np.ndarray
    ) -> np.ndarray:
        """
        计算综合得分

        Args:
            predictions: 预测收益概率数组
            uncertainties: 不确定性数组

        Returns:
            综合得分数组
        """
        w_return = 1.0
        w_risk = 0.5

        scores = w_return * predictions - w_risk * uncertainties
        return scores
