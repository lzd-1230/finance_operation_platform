"""
Stage1 supervised dataset builder.

Builds return-classification batches directly from preprocessed market data
without calling agent.select_action() / env.step().
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.config import ReturnPredictionConfig, SystemConfig
from core.gap_utils import calculate_gap
from core.price_offset_cache import calculate_price_offset
from core.return_targets import compute_pivot_event_triclass_series
from core.state_space import get_state_normalizer
from data_sources.preprocessor import (
    DataPreprocessor,
    NON_NUMERIC_COLUMNS,
    TRAINING_INDICATORS,
    load_stock_data,
    read_stock_csv,
    repair_market_data_quality,
)


_CLOSE_COL_CANDIDATES: Tuple[str, ...] = ("close", "收盘")
_DATE_COL_CANDIDATES: Tuple[str, ...] = ("date", "日期")
_RAW_STAGE1_COL_CANDIDATES: Tuple[str, ...] = (
    "date",
    "日期",
    "code",
    "股票代码",
    "open",
    "开盘",
    "close",
    "收盘",
    "high",
    "最高",
    "low",
    "最低",
    "volume",
    "成交量",
    "amount",
    "成交额",
    "振幅",
    "涨跌幅",
    "涨跌额",
    "换手率",
)


def _resolve_close_col(columns: Sequence[str]) -> str:
    for col in _CLOSE_COL_CANDIDATES:
        if col in columns:
            return col
    raise ValueError(
        "Close column missing after preprocessing. "
        f"Candidates={_CLOSE_COL_CANDIDATES}, available={list(columns)[:10]}"
    )


def _resolve_date_col(columns: Sequence[str]) -> Optional[str]:
    for col in _DATE_COL_CANDIDATES:
        if col in columns:
            return col
    return None


def _resolve_stock_list(config: SystemConfig) -> List[Tuple[str, str]]:
    stock_list = list(getattr(config.env, "stock_list", []) or [])
    if stock_list:
        return [(str(code), str(dataset)) for code, dataset in stock_list]

    dataset = "train" if bool(getattr(config, "train_mode", True)) else "test"
    fallback_code = str(getattr(config.env, "code", "600019"))
    return [(fallback_code, dataset)]


def _stage1_adjacent_dataset_paths(stock_data_path: str, stock_code: str) -> List[Path]:
    stock_dir = Path(stock_data_path)
    parent = stock_dir.parent
    return [
        parent / "trainDataset" / f"{stock_code}.csv",
        parent / "testDataset" / f"{stock_code}.csv",
        stock_dir / f"{stock_code}.csv",
    ]


def _extract_raw_stage1_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in _RAW_STAGE1_COL_CANDIDATES if c in df.columns]
    if not cols:
        return df.copy()
    return df.loc[:, cols].copy()


def _load_stage1_stock_data(
    *,
    stock_code: str,
    dataset: str,
    stock_data_path: str,
    feature_names: Optional[List[str]],
    session_id: str,
    use_multi_timeframe: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Load Stage1 data, using longer adjacent raw history for raw datasets.

    The regular environment/backtest loader stays unchanged. Stage1 can use the
    older trainDataset/testDataset CSVs as raw OHLCV history, then recompute the
    canonical indicators once so feature semantics stay aligned.
    """
    if str(dataset).lower() != "raw":
        return load_stock_data(
            stock_code=stock_code,
            dataset=dataset,
            stock_data_path=stock_data_path,
            feature_names=feature_names,
            train_ratio=0.8,
            return_dates=False,
        )

    source_frames: List[pd.DataFrame] = []
    used_paths: List[str] = []
    for path in _stage1_adjacent_dataset_paths(stock_data_path, stock_code):
        if not path.exists():
            continue
        try:
            raw_df = read_stock_csv(str(path))
            raw_df = repair_market_data_quality(raw_df, stock_code=stock_code)
            raw_df = _extract_raw_stage1_columns(raw_df)
            _resolve_close_col(raw_df.columns)
            source_frames.append(raw_df)
            used_paths.append(str(path))
        except Exception as exc:
            print(f"[{session_id}] WARNING: skip Stage1 source {path}: {exc}")

    if not source_frames:
        return load_stock_data(
            stock_code=stock_code,
            dataset=dataset,
            stock_data_path=stock_data_path,
            feature_names=feature_names,
            train_ratio=0.8,
            return_dates=False,
        )

    combined = pd.concat(source_frames, ignore_index=True, sort=False)
    date_col = _resolve_date_col(combined.columns)
    if date_col:
        combined["_stage1_date_key"] = pd.to_datetime(combined[date_col], errors="coerce")
        valid_dates = combined["_stage1_date_key"].notna()
        if bool(valid_dates.any()):
            combined = combined.loc[valid_dates].copy()
            combined = combined.sort_values("_stage1_date_key")
            combined = combined.drop_duplicates(subset=[date_col], keep="last")
        combined = combined.drop(columns=["_stage1_date_key"], errors="ignore")

    close_col = _resolve_close_col(combined.columns)
    close_values = pd.to_numeric(combined[close_col], errors="coerce")
    combined = combined.loc[close_values > 0.0].copy()
    initial_rows = len(combined)
    preprocessor = DataPreprocessor()
    combined = preprocessor.add_technical_indicators(combined, TRAINING_INDICATORS)
    if use_multi_timeframe:
        from data_sources.preprocessor import compute_multi_timeframe_features
        combined = compute_multi_timeframe_features(combined, use_multi_timeframe=True)
    combined = combined.dropna().reset_index(drop=True)
    dropped_rows = initial_rows - len(combined)

    for col in NON_NUMERIC_COLUMNS:
        if col in combined.columns:
            combined = combined.drop(columns=[col])

    if feature_names:
        available_cols = [c for c in feature_names if c in combined.columns]
        missing_cols = [c for c in feature_names if c not in combined.columns]
        if missing_cols:
            print(f"[{session_id}] Stage1 warning: missing columns after long-history load: {missing_cols}")
        combined = combined[available_cols]

    print(
        f"[{session_id}] Stage1 raw history sources for {stock_code}: "
        f"files={len(used_paths)}, rows_before_indicators={initial_rows}, "
        f"rows_after_dropna={len(combined)}, dropped={dropped_rows}"
    )
    return combined, dropped_rows


@dataclass
class _StockCache:
    code: str
    dataset: str
    states: np.ndarray  # (T, feat_dim), normalized market features only
    closes: np.ndarray  # (T,)
    gaps: np.ndarray  # (T,), opening-gap feature by execution index
    rule_actions: Optional[np.ndarray] = None  # (T,), action for T open, labeled from T-1 close signal
    rule_action_masks: Optional[np.ndarray] = None  # (T,), 0 when rule label is invalid for simulated account
    rule_positions: Optional[np.ndarray] = None  # (T,), simulated shares before action at T
    rule_cash: Optional[np.ndarray] = None  # (T,), simulated cash before action at T
    rule_avg_costs: Optional[np.ndarray] = None  # (T,), simulated average cost before action at T


class Stage1SupervisedPool:
    """In-memory supervised sample pool for fast Stage1 batch sampling."""

    def __init__(
        self,
        *,
        stocks: List[_StockCache],
        candidate_indices: np.ndarray,
        seq_length: int,
        horizons: Tuple[int, ...],
        threshold_return: float,
        target_mode: str = "direction_value",
        direction_value_scale: float = float(np.log(1.2)),
        pivot_event_tolerance: float = 0.03,
        pivot_event_radius: int = 3,
        pivot_event_merge_gap: Optional[int] = None,
        pivot_event_lookback: Optional[int] = None,
        imitation_enabled: bool = False,
        imitation_event_sample_ratio: float = 0.0,
        initial_stock_owned: int = 0,
        initial_balance: float = 0.0,
    ):
        self.stocks = stocks
        self.candidate_indices = candidate_indices  # shape=(N,2), [stock_idx, base_idx]
        self.seq_length = int(seq_length)
        self.horizons = tuple(int(h) for h in horizons if int(h) != 0)
        self.target_mode = str(target_mode or "threshold_binary").lower()
        self.direction_value_scale = max(float(direction_value_scale), 1e-6)
        self.pivot_event_tolerance = float(pivot_event_tolerance)
        self.pivot_event_radius = int(pivot_event_radius)
        self.pivot_event_merge_gap = (
            None if pivot_event_merge_gap is None else int(pivot_event_merge_gap)
        )
        self.pivot_event_lookback = (
            None if pivot_event_lookback is None else int(pivot_event_lookback)
        )
        threshold = min(max(float(threshold_return), 0.0), 0.95)
        self.log_up_threshold = float(np.log(1.0 + threshold))
        self.log_down_threshold = float(np.log(1.0 - threshold))
        self.imitation_enabled = bool(imitation_enabled)
        self.imitation_event_sample_ratio = min(
            max(float(imitation_event_sample_ratio), 0.0), 1.0
        )
        self.initial_stock_owned = int(initial_stock_owned)
        self.initial_balance = float(initial_balance)
        scaling = get_state_normalizer().scaling
        self.stock_scale = float(scaling.STOCK_SCALE)
        self.cash_scale = float(scaling.CASH_SCALE)
        self.event_candidate_positions = self._find_event_candidate_positions()
        self._pivot_target_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _find_event_candidate_positions(self) -> np.ndarray:
        if not self.imitation_enabled:
            return np.asarray([], dtype=np.int32)
        positions: List[int] = []
        for pos, (stock_idx, base_idx) in enumerate(self.candidate_indices):
            stock = self.stocks[int(stock_idx)]
            base_idx = int(base_idx)
            action_target, action_mask = self._get_imitation_target_mask(stock, base_idx)
            if action_mask > 0.0 and abs(action_target) > 1e-8:
                positions.append(pos)
        return np.asarray(positions, dtype=np.int32)

    def _build_state_window(self, stock: _StockCache, base_idx: int) -> np.ndarray:
        """Build Stage1 state with the same account/gap feature layout as the env."""
        feature_window = stock.states[base_idx - self.seq_length:base_idx]
        current_price = float(stock.closes[base_idx]) if 0 <= base_idx < len(stock.closes) else 0.0
        if stock.rule_positions is not None and 0 <= base_idx < len(stock.rule_positions):
            stock_owned = int(stock.rule_positions[base_idx])
        else:
            stock_owned = self.initial_stock_owned
        if stock.rule_cash is not None and 0 <= base_idx < len(stock.rule_cash):
            balance = float(stock.rule_cash[base_idx])
        else:
            balance = self.initial_balance
        asset = balance + stock_owned * max(current_price, 0.0)

        account_features = np.full(
            (feature_window.shape[0], 2),
            [stock_owned * self.stock_scale, balance * self.cash_scale],
            dtype=np.float32,
        )
        gap_value = float(stock.gaps[base_idx]) if 0 <= base_idx < len(stock.gaps) else 0.0
        gap_feature = np.full((feature_window.shape[0], 1), gap_value, dtype=np.float32)

        position_value = stock_owned * current_price
        position_ratio = (
            min(max(position_value / max(asset, 1e-8), 0.0), 1.0) if asset > 0 else 0.0
        )
        avg_cost = 0.0
        if stock.rule_avg_costs is not None and 0 <= base_idx < len(stock.rule_avg_costs):
            avg_cost = float(stock.rule_avg_costs[base_idx])
        unrealized_pnl_pct = 0.0
        if stock_owned > 0 and avg_cost > 0 and current_price > 0:
            unrealized_pnl_pct = (current_price - avg_cost) / avg_cost
        cash_ratio = min(max(balance / max(asset, 1e-8), 0.0), 1.0) if asset > 0 else 1.0
        position_features = np.full(
            (feature_window.shape[0], 3),
            [position_ratio, unrealized_pnl_pct, cash_ratio],
            dtype=np.float32,
        )
        return np.hstack(
            [feature_window, account_features, gap_feature, position_features]
        ).astype(np.float32, copy=False)

    def _get_imitation_target_mask(self, stock: _StockCache, base_idx: int) -> Tuple[float, float]:
        if stock.rule_actions is None or not (0 <= base_idx < len(stock.rule_actions)):
            return 0.0, 0.0

        action = float(stock.rule_actions[base_idx])
        mask = 1.0
        if stock.rule_action_masks is not None and 0 <= base_idx < len(stock.rule_action_masks):
            mask = float(stock.rule_action_masks[base_idx])
        if mask <= 0.0:
            return 0.0, 0.0

        if stock.rule_positions is not None and 0 <= base_idx < len(stock.rule_positions):
            stock_owned = int(stock.rule_positions[base_idx])
        else:
            stock_owned = self.initial_stock_owned
        if stock.rule_cash is not None and 0 <= base_idx < len(stock.rule_cash):
            cash = float(stock.rule_cash[base_idx])
        else:
            cash = self.initial_balance
        price = float(stock.closes[base_idx]) if 0 <= base_idx < len(stock.closes) else 0.0

        if action < -1e-8 and stock_owned <= 0:
            return 0.0, 0.0
        if action > 1e-8 and (price <= 0.0 or cash <= 0.0):
            return 0.0, 0.0
        return action, 1.0

    @property
    def candidate_count(self) -> int:
        return int(self.candidate_indices.shape[0])

    def _compute_targets_masks(self, closes: np.ndarray, base_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        current_close = float(closes[base_idx])
        if self.target_mode == "pivot_event_triclass":
            cache_key = id(closes)
            if cache_key not in self._pivot_target_cache:
                self._pivot_target_cache[cache_key] = compute_pivot_event_triclass_series(
                    closes,
                    self.horizons,
                    threshold_return=1.0 - float(np.exp(self.log_down_threshold)),
                    pivot_tolerance=self.pivot_event_tolerance,
                    event_radius=self.pivot_event_radius,
                    event_merge_gap=self.pivot_event_merge_gap,
                    lookback=self.pivot_event_lookback,
                )
            targets_series, masks_series = self._pivot_target_cache[cache_key]
            if base_idx < 0 or base_idx >= len(targets_series):
                return np.zeros((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32)
            return targets_series[base_idx].copy(), masks_series[base_idx].copy()

        if self.target_mode in {"event_triclass", "threshold_triclass"}:
            targets = np.zeros((3,), dtype=np.float32)
            masks = np.zeros((3,), dtype=np.float32)
            if current_close <= 0.0 or not self.horizons:
                return targets, masks

            positive_horizons = [int(h) for h in self.horizons if int(h) > 0]
            horizon = positive_horizons[0] if positive_horizons else abs(int(self.horizons[0]))
            future_idx = base_idx + horizon
            if horizon <= 0 or future_idx >= len(closes):
                return targets, masks
            future_close = float(closes[future_idx])
            if future_close <= 0.0:
                return targets, masks

            log_return = np.log(future_close / current_close)
            if log_return <= self.log_down_threshold:
                targets[0] = 1.0
            elif log_return >= self.log_up_threshold:
                targets[2] = 1.0
            else:
                targets[1] = 1.0
            masks[:] = 1.0
            return targets, masks

        if self.target_mode in {"direction_value", "large_trend_binary"}:
            targets = np.zeros((1,), dtype=np.float32)
            masks = np.zeros((1,), dtype=np.float32)
            if current_close <= 0.0 or not self.horizons:
                return targets, masks

            horizon = abs(int(self.horizons[0]))
            future_idx = base_idx + horizon
            if horizon <= 0 or future_idx >= len(closes):
                return targets, masks
            future_close = float(closes[future_idx])
            if future_close <= 0.0:
                return targets, masks
            log_return = np.log(future_close / current_close)
            if self.target_mode == "direction_value":
                targets[0] = np.tanh(log_return / self.direction_value_scale)
                masks[0] = 1.0
                return targets, masks

            if log_return >= self.log_up_threshold:
                targets[0] = 1.0
                masks[0] = 1.0
                return targets, masks
            if log_return <= self.log_down_threshold:
                targets[0] = 0.0
                masks[0] = 1.0
                return targets, masks
            targets[0] = 0.0
            masks[0] = 0.0
            return targets, masks

        targets = np.zeros((len(self.horizons),), dtype=np.float32)
        masks = np.zeros((len(self.horizons),), dtype=np.float32)
        if current_close <= 0.0:
            return targets, masks

        for i, h in enumerate(self.horizons):
            horizon = abs(int(h))
            if horizon <= 0:
                continue
            future_idx = base_idx + horizon
            if future_idx >= len(closes):
                continue
            future_close = float(closes[future_idx])
            if future_close <= 0.0:
                continue
            log_return = np.log(future_close / current_close)
            if int(h) < 0:
                targets[i] = 1.0 if log_return <= self.log_down_threshold else 0.0
            else:
                targets[i] = 1.0 if log_return >= self.log_up_threshold else 0.0
            masks[i] = 1.0
        return targets, masks

    def sample_batches(
        self,
        *,
        num_batches: int,
        batch_size: int,
        session_id: str,
        imitation_event_sample_ratio: Optional[float] = None,
        progress_cb: Optional[Callable] = None
    ) -> List[Dict[str, np.ndarray]]:
        num_batches = max(1, int(num_batches))
        batch_size = max(1, int(batch_size))

        if self.candidate_count <= 0:
            raise RuntimeError(f"[{session_id}] Stage1 supervised pool is empty")

        target_samples = num_batches * batch_size
        rng = np.random.default_rng()
        event_target_samples = 0
        effective_event_sample_ratio = (
            self.imitation_event_sample_ratio
            if imitation_event_sample_ratio is None
            else min(max(float(imitation_event_sample_ratio), 0.0), 1.0)
        )
        if (
            self.imitation_enabled
            and effective_event_sample_ratio > 0.0
            and len(self.event_candidate_positions) > 0
        ):
            event_target_samples = int(round(target_samples * effective_event_sample_ratio))
            event_chosen = rng.choice(
                self.event_candidate_positions,
                size=event_target_samples,
                replace=len(self.event_candidate_positions) < event_target_samples,
            )
        else:
            event_chosen = np.asarray([], dtype=np.int32)

        base_target_samples = max(target_samples - int(len(event_chosen)), 0)
        if self.candidate_count >= base_target_samples:
            base_chosen = rng.permutation(self.candidate_count)[:base_target_samples]
        else:
            base_chosen = rng.integers(0, self.candidate_count, size=base_target_samples)
        chosen = np.concatenate([base_chosen, event_chosen]).astype(np.int32, copy=False)
        rng.shuffle(chosen)

        batches: List[Dict[str, np.ndarray]] = []
        states: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        masks: List[np.ndarray] = []
        action_targets: List[np.ndarray] = []
        action_masks: List[np.ndarray] = []
        collect_steps = 0

        if progress_cb:
            progress_cb(
                collected_batches=0,
                collect_steps=0,
                max_collect_steps=target_samples,
                force=True
            )

        for pick in chosen:
            stock_idx, base_idx = self.candidate_indices[int(pick)]
            stock = self.stocks[int(stock_idx)]
            base_idx = int(base_idx)

            state_window = self._build_state_window(stock, base_idx)
            target_vec, mask_vec = self._compute_targets_masks(stock.closes, base_idx)
            if float(mask_vec.sum()) <= 0.0:
                continue

            states.append(state_window.astype(np.float32, copy=True))
            targets.append(target_vec)
            masks.append(mask_vec)
            if self.imitation_enabled:
                action_target, action_mask = self._get_imitation_target_mask(stock, base_idx)
                action_targets.append(np.asarray([action_target], dtype=np.float32))
                action_masks.append(np.asarray([action_mask], dtype=np.float32))
            collect_steps += 1

            if len(states) == batch_size:
                batch = {
                    "states": np.stack(states, axis=0).astype(np.float32),
                    "targets": np.stack(targets, axis=0).astype(np.float32),
                    "masks": np.stack(masks, axis=0).astype(np.float32),
                }
                if self.imitation_enabled:
                    batch["action_targets"] = np.stack(action_targets, axis=0).astype(np.float32)
                    batch["action_masks"] = np.stack(action_masks, axis=0).astype(np.float32)
                batches.append(batch)
                states, targets, masks = [], [], []
                action_targets, action_masks = [], []
                if progress_cb:
                    progress_cb(
                        collected_batches=len(batches),
                        collect_steps=collect_steps,
                        max_collect_steps=target_samples
                    )

            if len(batches) >= num_batches:
                break

        if len(batches) < num_batches and states:
            idx = rng.integers(0, len(states), size=batch_size)
            states_arr = np.stack(states, axis=0).astype(np.float32)
            targets_arr = np.stack(targets, axis=0).astype(np.float32)
            masks_arr = np.stack(masks, axis=0).astype(np.float32)
            batch = {
                "states": states_arr[idx],
                "targets": targets_arr[idx],
                "masks": masks_arr[idx],
            }
            if self.imitation_enabled:
                action_targets_arr = np.stack(action_targets, axis=0).astype(np.float32)
                action_masks_arr = np.stack(action_masks, axis=0).astype(np.float32)
                batch["action_targets"] = action_targets_arr[idx]
                batch["action_masks"] = action_masks_arr[idx]
            batches.append(batch)
            if progress_cb:
                progress_cb(
                    collected_batches=len(batches),
                    collect_steps=collect_steps,
                    max_collect_steps=target_samples,
                    force=True,
                    message=(
                        f"Building Stage1 dataset: {len(batches)}/{num_batches} batches "
                        f"(with replacement fallback)"
                    ),
                )

        if not batches:
            raise RuntimeError(f"[{session_id}] Stage1 supervised sampling failed: no valid samples collected")

        if progress_cb:
            progress_cb(
                collected_batches=min(len(batches), num_batches),
                collect_steps=collect_steps,
                max_collect_steps=target_samples,
                force=True,
            )

        if len(batches) > num_batches:
            batches = batches[:num_batches]

        print(
            f"[{session_id}] Stage1 supervised sampled {len(batches)} batches "
            f"(batch_size={batch_size}, sampled_windows={collect_steps}, "
            f"pool_candidates={self.candidate_count}, event_samples={event_target_samples}, "
            f"event_candidates={len(self.event_candidate_positions)}, "
            f"imitation_event_sample_ratio={effective_event_sample_ratio:.3f})"
        )
        return batches


def _normalize_stock_code(code: str) -> str:
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _rule_signal_to_action(signal_value) -> float:
    value = getattr(signal_value, "value", signal_value)
    value = str(value).upper()
    if value == "BUY":
        return 1.0
    if value == "SELL":
        return -1.0
    return 0.0


def _select_rule_params(
    stock_code: str, preset_id: str
) -> Tuple[Optional[object], Optional[Dict[str, object]]]:
    """Find the strategy class and resolved params for ``preset_id``.

    Scans every strategy in ``STRATEGY_TEMPLATES`` (not just PID) so that
    presets belonging to other strategies (e.g. ``general_moderate`` on
    TrendTrackerStrategy) resolve correctly.

    Stock-code aware matching:
      * preset ``stock_code`` empty/blank  -> generic preset, matches any stock
      * preset ``stock_code`` == stock      -> dedicated preset, returns immediately
      * preset ``stock_code`` != stock      -> skipped, keep searching

    Returns ``(strategy, params)`` where ``strategy`` is the resolved strategy
    instance and ``params`` is the default params merged with the preset. If no
    matching preset is found across all strategies, returns ``(None, None)`` and
    the caller is responsible for emitting a warning.
    """
    from rule_backtest.strategy_templates import STRATEGY_TEMPLATES

    normalized_code = _normalize_stock_code(stock_code)

    for _, strategy in STRATEGY_TEMPLATES.items():
        for preset in getattr(strategy, "param_presets", []) or []:
            if str(preset.get("id", "")) != str(preset_id):
                continue
            preset_stock = _normalize_stock_code(str(preset.get("stock_code", "")))
            if preset_stock:
                # Dedicated preset: must match current stock exactly.
                if normalized_code != preset_stock:
                    continue
                params = strategy.get_param_defaults()
                params.update(dict(preset.get("params", {}) or {}))
                return strategy, params
            # Generic preset (stock_code empty): matches any stock.
            params = strategy.get_param_defaults()
            params.update(dict(preset.get("params", {}) or {}))
            return strategy, params

    return None, None


def _build_rule_imitation_actions(
    *,
    df: pd.DataFrame,
    stock_code: str,
    preset_id: str,
    session_id: str,
) -> Optional[np.ndarray]:
    """Build no-lookahead action labels for T open from the rule signal at T-1 close."""
    try:
        strategy, params = _select_rule_params(stock_code, preset_id)
        if strategy is None:
            print(
                f"[{session_id}] WARNING: Stage1 rule preset '{preset_id}' not "
                f"found in any strategy, skipping imitation"
            )
            return None
        # Use SignalEngine as the unified entry point: it transparently
        # dispatches to strategy.generate_signals (vectorised) when present
        # (e.g. PIDMovingAverageControlStrategy) and otherwise falls back to
        # looping strategy.generate_signal via StrategyContext (e.g.
        # TrendTrackerStrategy). Calling strategy.generate_signals directly
        # raised AttributeError for strategies without that method, which the
        # outer try/except silently swallowed and disabled imitation learning.
        from rule_backtest.signal_engine import SignalEngine

        signals = SignalEngine().generate_all_signals(
            df=df,
            stock_code=stock_code,
            strategy=strategy,
            params=params,
            start_index=0,
        )
        actions = np.zeros((len(df),), dtype=np.float32)
        for idx in range(1, min(len(df), len(signals) + 1)):
            actions[idx] = np.float32(_rule_signal_to_action(signals[idx - 1].signal))
        return actions
    except Exception as exc:
        print(
            f"[{session_id}] WARNING: Stage1 rule imitation labels disabled "
            f"for stock={stock_code}: {exc}"
        )
        return None


def _simulate_rule_account_path(
    *,
    closes: np.ndarray,
    rule_actions: Optional[np.ndarray],
    initial_stock_owned: int,
    initial_balance: float,
    transaction_fee: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Simulate account state before each rule action and mask impossible labels."""
    if rule_actions is None:
        return None, None, None, None

    positions = np.zeros((len(closes),), dtype=np.float32)
    cash_values = np.zeros((len(closes),), dtype=np.float32)
    avg_costs = np.zeros((len(closes),), dtype=np.float32)
    action_masks = np.ones((len(closes),), dtype=np.float32)

    shares = max(int(initial_stock_owned), 0)
    cash = max(float(initial_balance), 0.0)
    avg_cost = 0.0

    for idx in range(len(closes)):
        price = float(closes[idx]) if idx < len(closes) else 0.0
        positions[idx] = float(shares)
        cash_values[idx] = float(cash)
        avg_costs[idx] = float(avg_cost if shares > 0 else 0.0)

        action = float(rule_actions[idx]) if idx < len(rule_actions) else 0.0
        if abs(action) <= 1e-8:
            continue

        if price <= 0.0:
            action_masks[idx] = 0.0
            continue

        if action > 0.0:
            cost_per_share = price * (1.0 + transaction_fee)
            buy_shares = int(cash / cost_per_share) if cost_per_share > 0.0 else 0
            if buy_shares <= 0:
                action_masks[idx] = 0.0
                continue
            old_cost = avg_cost * shares
            new_cost = buy_shares * cost_per_share
            shares += buy_shares
            cash -= new_cost
            avg_cost = (old_cost + new_cost) / max(shares, 1)
            continue

        if shares <= 0:
            action_masks[idx] = 0.0
            continue
        cash += shares * price * (1.0 - transaction_fee)
        shares = 0
        avg_cost = 0.0

    return action_masks, positions, cash_values, avg_costs


def build_stage1_supervised_pool(
    *,
    config: SystemConfig,
    return_pred_config: ReturnPredictionConfig,
    session_id: str
) -> Stage1SupervisedPool:
    """Build reusable Stage1 supervised sample pool from preprocessed stock data."""
    horizons = tuple(int(h) for h in getattr(return_pred_config, "horizons", ()) if int(h) != 0)
    if not horizons:
        raise RuntimeError(f"[{session_id}] Stage1 build failed: return prediction horizons are empty")

    seq_length = max(1, int(config.env.seq_length))
    stock_owned = int(getattr(config.env, "initial_stock_owned", 0))
    balance = float(getattr(config.env, "initial_balance", 0.0))
    stock_list = _resolve_stock_list(config)
    paths_cfg = getattr(config, "paths", None)
    stock_data_path = (
        getattr(paths_cfg, "stock_data_path", None)
        or getattr(config, "stock_data_path", None)
        or "./database/stockData"
    )
    normalizer = get_state_normalizer()
    prev_price_offset = float(getattr(normalizer, "price_offset", 0.0))

    stocks: List[_StockCache] = []
    candidate_tuples: List[Tuple[int, int]] = []
    feature_names: Optional[List[str]] = None
    imitation_enabled = bool(getattr(return_pred_config, "stage1_imitation_enabled", True))
    rule_preset = str(
        getattr(return_pred_config, "stage1_rule_preset", "cosco_601919_defensive_trend_plus")
    )
    imitation_event_sample_ratio = float(
        getattr(return_pred_config, "stage1_imitation_event_sample_ratio", 0.25)
    )

    try:
        for code, dataset in stock_list:
            df, _ = _load_stage1_stock_data(
                stock_code=code,
                dataset=dataset,
                stock_data_path=stock_data_path,
                feature_names=feature_names,
                session_id=session_id,
                use_multi_timeframe=bool(getattr(config.env, 'use_multi_timeframe', False)),
            )
            if df.empty:
                print(f"[{session_id}] WARNING: skip empty Stage1 source for stock={code}, dataset={dataset}")
                continue

            if feature_names is None:
                feature_names = list(df.columns)

            if list(df.columns) != feature_names:
                missing_cols = [c for c in feature_names if c not in df.columns]
                raise RuntimeError(
                    f"[{session_id}] Stage1 feature mismatch for stock={code}, dataset={dataset}. "
                    f"missing={missing_cols[:10]}"
                )

            close_col = _resolve_close_col(df.columns)
            closes = df[close_col].to_numpy(dtype=np.float64)
            rule_actions = None
            rule_action_masks = None
            rule_positions = None
            rule_cash = None
            rule_avg_costs = None
            if imitation_enabled:
                rule_actions = _build_rule_imitation_actions(
                    df=df,
                    stock_code=code,
                    preset_id=rule_preset,
                    session_id=session_id,
                )
                (
                    rule_action_masks,
                    rule_positions,
                    rule_cash,
                    rule_avg_costs,
                ) = _simulate_rule_account_path(
                    closes=closes,
                    rule_actions=rule_actions,
                    initial_stock_owned=stock_owned,
                    initial_balance=balance,
                    transaction_fee=float(getattr(config.env, "transaction_fee", 0.0)),
                )
            if len(closes) <= seq_length:
                print(
                    f"[{session_id}] WARNING: skip stock={code} (rows={len(closes)}) "
                    f"because rows <= seq_length({seq_length})"
                )
                continue

            price_offset = calculate_price_offset(df)
            normalizer.set_price_offset(price_offset)
            norm_features = normalizer.normalize(df).to_numpy(dtype=np.float32)
            gap_values = np.array(
                [calculate_gap(df, t, price_offset=price_offset) for t in range(len(df))],
                dtype=np.float32,
            )
            states = norm_features.astype(np.float32, copy=False)

            stock_idx = len(stocks)
            stocks.append(
                _StockCache(
                    code=code,
                    dataset=dataset,
                    states=states,
                    closes=closes,
                    gaps=gap_values,
                    rule_actions=rule_actions,
                    rule_action_masks=rule_action_masks,
                    rule_positions=rule_positions,
                    rule_cash=rule_cash,
                    rule_avg_costs=rule_avg_costs,
                )
            )

            max_h = max(abs(int(h)) for h in horizons)
            for base_idx in range(seq_length, len(closes)):
                current_close = float(closes[base_idx])
                if current_close <= 0:
                    continue
                if base_idx + 1 >= len(closes):
                    continue
                if base_idx + max_h < len(closes):
                    candidate_tuples.append((stock_idx, base_idx))
                    continue

                # Tail region: keep sample only when at least one horizon remains valid.
                valid_h = False
                for h in horizons:
                    fut_idx = base_idx + abs(int(h))
                    if fut_idx < len(closes) and float(closes[fut_idx]) > 0:
                        valid_h = True
                        break
                if valid_h:
                    candidate_tuples.append((stock_idx, base_idx))
    finally:
        normalizer.set_price_offset(prev_price_offset)

    if not stocks:
        raise RuntimeError(f"[{session_id}] Stage1 build failed: no valid stock source after preprocessing")
    if not candidate_tuples:
        raise RuntimeError(
            f"[{session_id}] Stage1 build failed: no valid supervised windows "
            f"(seq_length={seq_length}, horizons={horizons})"
        )

    candidate_indices = np.asarray(candidate_tuples, dtype=np.int32)
    print(
        f"[{session_id}] Stage1 supervised pool ready: stocks={len(stocks)}, "
        f"candidates={len(candidate_tuples)}, horizons={horizons}, seq_length={seq_length}, "
        f"imitation_enabled={imitation_enabled}, event_sample_ratio={imitation_event_sample_ratio}, "
        f"rule_preset={rule_preset}"
    )
    return Stage1SupervisedPool(
        stocks=stocks,
        candidate_indices=candidate_indices,
        seq_length=seq_length,
        horizons=horizons,
        threshold_return=float(getattr(return_pred_config, "threshold_return", 0.05)),
        target_mode=str(getattr(return_pred_config, "target_mode", "direction_value")),
        direction_value_scale=float(
            getattr(return_pred_config, "direction_value_scale", np.log(1.2))
        ),
        pivot_event_tolerance=float(
            getattr(return_pred_config, "pivot_event_tolerance", 0.03)
        ),
        pivot_event_radius=int(getattr(return_pred_config, "pivot_event_radius", 3)),
        pivot_event_merge_gap=getattr(return_pred_config, "pivot_event_merge_gap", None),
        pivot_event_lookback=getattr(return_pred_config, "pivot_event_lookback", None),
        imitation_enabled=imitation_enabled,
        imitation_event_sample_ratio=imitation_event_sample_ratio,
        initial_stock_owned=stock_owned,
        initial_balance=balance,
    )
