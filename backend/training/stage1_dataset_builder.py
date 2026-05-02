"""
Stage1 supervised dataset builder.

Builds return-classification batches directly from preprocessed market data
without calling agent.select_action() / env.step().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import ReturnPredictionConfig, SystemConfig
from core.gap_utils import calculate_gap
from core.price_offset_cache import calculate_price_offset
from core.state_space import get_state_normalizer
from data_sources.preprocessor import load_stock_data


_CLOSE_COL_CANDIDATES: Tuple[str, ...] = ("close", "收盘")


def _resolve_close_col(columns: Sequence[str]) -> str:
    for col in _CLOSE_COL_CANDIDATES:
        if col in columns:
            return col
    raise ValueError(
        "Close column missing after preprocessing. "
        f"Candidates={_CLOSE_COL_CANDIDATES}, available={list(columns)[:10]}"
    )


def _resolve_stock_list(config: SystemConfig) -> List[Tuple[str, str]]:
    stock_list = list(getattr(config.env, "stock_list", []) or [])
    if stock_list:
        return [(str(code), str(dataset)) for code, dataset in stock_list]

    dataset = "train" if bool(getattr(config, "train_mode", True)) else "test"
    fallback_code = str(getattr(config.env, "code", "600019"))
    return [(fallback_code, dataset)]


@dataclass
class _StockCache:
    code: str
    dataset: str
    states: np.ndarray  # (T, feat_dim+3), already normalized (features + stock_owned + balance + gap)
    closes: np.ndarray  # (T,)


class Stage1SupervisedPool:
    """In-memory supervised sample pool for fast Stage1 batch sampling."""

    def __init__(
        self,
        *,
        stocks: List[_StockCache],
        candidate_indices: np.ndarray,
        seq_length: int,
        horizons: Tuple[int, ...],
        threshold_return: float
    ):
        self.stocks = stocks
        self.candidate_indices = candidate_indices  # shape=(N,2), [stock_idx, base_idx]
        self.seq_length = int(seq_length)
        self.horizons = tuple(int(h) for h in horizons)
        self.log_threshold = float(np.log(1.0 + float(threshold_return)))

    @property
    def candidate_count(self) -> int:
        return int(self.candidate_indices.shape[0])

    def _compute_targets_masks(self, closes: np.ndarray, base_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        current_close = float(closes[base_idx])
        targets = np.zeros((len(self.horizons),), dtype=np.float32)
        masks = np.zeros((len(self.horizons),), dtype=np.float32)
        if current_close <= 0.0:
            return targets, masks

        for i, h in enumerate(self.horizons):
            future_idx = base_idx + h
            if future_idx >= len(closes):
                continue
            future_close = float(closes[future_idx])
            if future_close <= 0.0:
                continue
            log_return = np.log(future_close / current_close)
            targets[i] = 1.0 if log_return > self.log_threshold else 0.0
            masks[i] = 1.0
        return targets, masks

    def sample_batches(
        self,
        *,
        num_batches: int,
        batch_size: int,
        session_id: str,
        progress_cb: Optional[Callable] = None
    ) -> List[Dict[str, np.ndarray]]:
        num_batches = max(1, int(num_batches))
        batch_size = max(1, int(batch_size))

        if self.candidate_count <= 0:
            raise RuntimeError(f"[{session_id}] Stage1 supervised pool is empty")

        target_samples = num_batches * batch_size
        rng = np.random.default_rng()
        if self.candidate_count >= target_samples:
            chosen = rng.permutation(self.candidate_count)[:target_samples]
        else:
            chosen = rng.integers(0, self.candidate_count, size=target_samples)

        batches: List[Dict[str, np.ndarray]] = []
        states: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        masks: List[np.ndarray] = []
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

            state_window = stock.states[base_idx - self.seq_length:base_idx]
            target_vec, mask_vec = self._compute_targets_masks(stock.closes, base_idx)
            if float(mask_vec.sum()) <= 0.0:
                continue

            states.append(state_window.astype(np.float32, copy=True))
            targets.append(target_vec)
            masks.append(mask_vec)
            collect_steps += 1

            if len(states) == batch_size:
                batches.append(
                    {
                        "states": np.stack(states, axis=0).astype(np.float32),
                        "targets": np.stack(targets, axis=0).astype(np.float32),
                        "masks": np.stack(masks, axis=0).astype(np.float32),
                    }
                )
                states, targets, masks = [], [], []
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
            batches.append(
                {
                    "states": states_arr[idx],
                    "targets": targets_arr[idx],
                    "masks": masks_arr[idx],
                }
            )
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
            f"(batch_size={batch_size}, sampled_windows={collect_steps}, pool_candidates={self.candidate_count})"
        )
        return batches


def build_stage1_supervised_pool(
    *,
    config: SystemConfig,
    return_pred_config: ReturnPredictionConfig,
    session_id: str
) -> Stage1SupervisedPool:
    """Build reusable Stage1 supervised sample pool from preprocessed stock data."""
    horizons = tuple(int(h) for h in getattr(return_pred_config, "horizons", ()) if int(h) > 0)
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

    try:
        for code, dataset in stock_list:
            df, _ = load_stock_data(
                stock_code=code,
                dataset=dataset,
                stock_data_path=stock_data_path,
                feature_names=feature_names,
                train_ratio=0.8,
                return_dates=False,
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
            if len(closes) <= seq_length:
                print(
                    f"[{session_id}] WARNING: skip stock={code} (rows={len(closes)}) "
                    f"because rows <= seq_length({seq_length})"
                )
                continue

            price_offset = calculate_price_offset(df)
            normalizer.set_price_offset(price_offset)
            norm_features = normalizer.normalize(df).to_numpy(dtype=np.float32)
            stock_scaled = np.float32(stock_owned * normalizer.scaling.STOCK_SCALE)
            cash_scaled = np.float32(balance * normalizer.scaling.CASH_SCALE)
            account_features = np.full((norm_features.shape[0], 2), [stock_scaled, cash_scaled], dtype=np.float32)
            gap_values = np.array(
                [calculate_gap(df, t, price_offset=price_offset) for t in range(len(df))],
                dtype=np.float32,
            ).reshape(-1, 1)
            states = np.hstack([norm_features, account_features, gap_values]).astype(np.float32, copy=False)

            stock_idx = len(stocks)
            stocks.append(_StockCache(code=code, dataset=dataset, states=states, closes=closes))

            max_h = max(horizons)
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
                    fut_idx = base_idx + h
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
        f"candidates={len(candidate_tuples)}, horizons={horizons}, seq_length={seq_length}"
    )
    return Stage1SupervisedPool(
        stocks=stocks,
        candidate_indices=candidate_indices,
        seq_length=seq_length,
        horizons=horizons,
        threshold_return=float(getattr(return_pred_config, "threshold_return", 0.05)),
    )
