# Pitfalls Research — RL Finance Trading System

**Researched:** 2026-04-23

## Critical Pitfalls

### 1. torch.load Deserialization Vulnerability
- **Risk:** `torch.load()` without `weights_only=True` executes arbitrary code via pickle
- **Warning signs:** Files loading `.pt` checkpoints without safety parameter
- **Prevention:** Use `weights_only=True` everywhere; for full checkpoints, use `RestrictedUnpickler`
- **Phase:** Phase 1 (security fixes)
- **Affected:** `backend/agents/ppo.py:1467,1480`, test files

### 2. Data Leakage in RL Training
- **Risk:** Future data leaking into training state (look-ahead bias)
- **Warning signs:** State normalization using full dataset stats instead of training split only
- **Prevention:** Strict temporal split — normalize using training data stats, apply to test data
- **Phase:** Phase 4 (iTransformer integration — critical for prediction model)

### 3. iTransformer Tensor Shape Mismatch
- **Risk:** iTransformer uses "variate-as-token" paradigm (inverted attention), NOT time-step-as-token
- **Warning signs:** Shape errors like `(batch, seq_len, n_vars)` vs expected `(batch, n_vars, seq_len)`
- **Prevention:** Carefully read iTransformer paper; test with small tensors first
- **Phase:** Phase 4 (iTransformer integration)

## Moderate Pitfalls

### 4. FastAPI Monolith Refactoring Import Cycles
- **Risk:** Splitting route files can create circular imports
- **Warning signs:** `ImportError` or `AttributeError` at startup
- **Prevention:** Use `APIRouter` with lazy imports; keep route files thin (delegate to services)
- **Phase:** Phase 3 (route decomposition)

### 5. AKShare Data Quality
- **Risk:** AKShare is scraping-based — API breaks frequently, data may have gaps/duplicates
- **Warning signs:** NaN values, duplicate dates, delisted stocks (survivorship bias)
- **Prevention:** Always validate downloaded data; cache locally; handle API failures gracefully
- **Phase:** Ongoing

### 6. Graduation Project Scope Creep
- **Risk:** Over-engineering features that aren't needed for thesis defense
- **Warning signs:** Spending more time on devops than ML research
- **Prevention:** Focus on Tier 1 + Tier 2 features only; defer everything else
- **Phase:** All phases

## Minor Pitfalls

### 7. Over-engineering Logging Migration
- **Risk:** Replacing all `print()` at once is risky and time-consuming
- **Prevention:** Incremental migration — new code uses logging, old code migrated per-module
- **Phase:** Phase 5

### 8. Premature Visualization Optimization
- **Risk:** Spending time on ECharts polish before core functionality works
- **Prevention:** Get ML pipeline working first, polish UI last
- **Phase:** After all core features

## Phase-Pitfall Mapping

| Pitfall | Phase | Severity | Mitigation Priority |
|---------|-------|----------|-------------------|
| torch.load vulnerability | 1 | Critical | Must fix |
| Data leakage | 4 | Critical | Must verify |
| iTransformer shapes | 4 | Critical | Test early |
| Import cycles | 3 | Moderate | Plan imports |
| AKShare quality | Ongoing | Moderate | Validate data |
| Scope creep | All | Moderate | Stick to Tier 2 |
| Logging migration | 5 | Minor | Incremental |
| UI polish | Last | Minor | Defer |

---
*Pitfalls research: 2026-04-23*
