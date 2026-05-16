# Large Trend Direction Head Design

Date: 2026-05-16
Repo: `/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation`

## Context

The current single-stock RL auxiliary return prediction path uses `target_mode=direction_value` for the direction head. In this mode:

- `backend/models/aux_heads.py` emits one tanh-bounded scalar for `direction_value`.
- `backend/training/stage1_dataset_builder.py` builds the target as `tanh(future_log_return / direction_value_scale)`.
- `backend/agents/ppo.py` selects `ReturnPredictionValueLoss`, a SmoothL1 regression loss, for this mode.
- `threshold_return` is read from config, but it does not define the `direction_value` target.

The observed `hstech_fresh_40608bfd` stage1 behavior indicates that this regression target can learn a weak mean or majority-direction baseline: validation sign accuracy is close to the majority negative baseline while correlation stays near zero. That does not serve the intended purpose of filtering noisy RL decisions.

## Goal

Keep one clear direction head, but redefine it as a medium-term large-trend predictor:

- Predict whether the future medium-term move is a meaningful uptrend or downtrend.
- Ignore small, noisy moves for the direction-head supervised loss.
- Expose one scalar direction score to the UI and RL logic.
- Preserve the existing stock pool, episode length, and training architecture boundaries.

## Approved Direction

Use a single large-trend binary logit:

- Model output: one raw logit.
- Probability: `p_up_trend = sigmoid(logit)`.
- Display or policy-facing score: `direction_score = 2 * p_up_trend - 1`.
- Positive label: future medium-term return is at or above a positive threshold.
- Negative label: future medium-term return is at or below a negative threshold.
- Neutral zone: future return between the two thresholds is masked out of direction-head loss, or given an explicitly low weight if masking creates too few samples.

This preserves a one-head mental model while making the target a large-trend event instead of a noisy continuous return regression.

## Label Semantics

For a forward horizon `H`, compute the future return from the current price to the price at `t + H`.

Preferred default:

- `up_label = 1` when `future_return >= +large_trend_threshold`.
- `down_label = 0` when `future_return <= -large_trend_threshold`.
- `mask = 0` for `abs(future_return) < large_trend_threshold`.

Threshold selection should remain configurable:

- Keep compatibility with existing `threshold_return`.
- Add or alias a clearer config name such as `large_trend_threshold`.
- For broad equity or high-volatility single stocks, `0.20` can remain a valid large-event default.
- For ETF-like instruments such as HSTECH ETF, allow a lower configured threshold such as `0.08` to `0.12` if `0.20` creates too few valid samples.

Implementation should report label support before and during stage1 training so threshold sparsity is visible.

## Alternatives Considered

1. Single binary large-up trend head.
   This predicts only whether a large upside event exists. It is simple, but weak for sell or avoid decisions because the negative side mixes large downside with neutral noise unless carefully masked.

2. Single signed large-trend head.
   This is the approved option. One logit separates large uptrend from large downtrend, and neutral moves do not dominate the loss. It keeps the UI and model contract simple.

3. Two internal event heads, `big_up` and `big_down`, compressed to one UI score.
   This is more expressive, but it reintroduces multi-output semantics. It is not needed unless the single-logit design proves unable to separate asymmetric upside and downside events.

## Code-Level Design

### Target Mode

Add a target mode such as `large_trend_binary` rather than overloading the old continuous `direction_value` behavior silently.

Recommended config:

```yaml
return_prediction:
  enabled: true
  target_mode: large_trend_binary
  horizons: [20]
  threshold_return: 0.10
  aux_loss_type: bce
```

`direction_value` can remain as a legacy mode for checkpoint compatibility, but new HSTECH fresh sessions should use `large_trend_binary`.

### Head Output

In `backend/models/aux_heads.py`:

- For `large_trend_binary`, keep `num_horizons = 1`.
- Return the raw logit, not tanh output.
- Convert to probability or score only at metric/UI/detail boundaries.

### Target Builder

In `backend/training/stage1_dataset_builder.py`:

- Compute future return over the positive medium-term horizon.
- Generate target `1.0` for large uptrend and `0.0` for large downtrend.
- Set mask `0.0` for neutral samples.
- Track and expose support counts for `large_up`, `large_down`, and `neutral`.

The builder should avoid using short-term event oversampling to define validation quality. If imitation/event sampling remains enabled, validation batches for the direction head should either be natural deterministic batches or separately balanced large-trend batches with their distribution reported.

### Loss

In `backend/agents/ppo.py`:

- Use BCE or focal BCE for `large_trend_binary`.
- Do not use `ReturnPredictionValueLoss` for this target.
- If valid positive/negative support is imbalanced, use existing focal loss or explicit class weighting, but always report the majority baseline.

### Metrics

Replace or supplement the current regression metrics for the new mode:

- `return_pred_large_trend_valid_count`
- `return_pred_large_trend_pos_rate`
- `return_pred_large_trend_majority_baseline_acc`
- `return_pred_large_trend_acc`
- `return_pred_large_trend_balanced_acc`
- `return_pred_large_trend_precision`
- `return_pred_large_trend_recall`
- `return_pred_large_trend_f1`
- `return_pred_large_trend_prob_mean`
- `return_pred_large_trend_prob_std`

For UI continuity, still emit a direction score:

- `direction_score = 2 * sigmoid(logit) - 1`

Do not judge success by raw sign accuracy alone, because a skewed sampled distribution can make a constant baseline look acceptable.

## Data Flow

1. Stage1 dataset reads price windows and builds medium-term large-trend labels.
2. Neutral samples keep their state/imitation data but do not contribute to direction-head BCE loss.
3. The actor backbone feeds the one-logit direction head.
4. Stage1 logs both supervised loss and classification metrics against a fixed validation set.
5. Stage2 uses the auxiliary head with decayed weight, and detail episode JSON records the probability/score for later behavior analysis.

## Error Handling And Safeguards

- If a threshold produces too few valid trend samples, log a warning with support counts and keep training observable rather than silently learning a baseline.
- If a batch has no valid direction labels, skip only the direction loss for that batch and report zero valid count.
- If a checkpoint was trained with legacy `direction_value`, require `reset_return_prediction_head=true` or a fresh session before switching to `large_trend_binary`.
- Do not resume old direction-head weights into the new output semantics.

## Testing Plan

Minimum tests before starting a new HSTECH session:

- Unit test target construction for large up, large down, and neutral samples.
- Unit test that `large_trend_binary` head output is one raw logit and is not tanh-clamped.
- Unit test BCE/focal loss masking when neutral samples are present.
- Metrics test showing majority baseline and balanced accuracy differ on skewed labels.
- Smoke test stage1 batch creation with HSTECH data and verify positive/negative/neutral support counts are reported.

## Acceptance Criteria

- New HSTECH fresh stage1 no longer reports only continuous-regression `direction_mae/sign_acc/corr` for the direction task.
- Validation metrics show class support and majority baseline.
- A constant negative predictor is visibly identifiable as baseline-level performance.
- Direction score remains a single scalar for UI and RL behavior interpretation.
- Old checkpoints are not accidentally reused under the new target semantics.

