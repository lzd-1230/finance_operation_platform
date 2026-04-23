# Stack Research — RL Finance Trading System

**Researched:** 2026-04-23
**Confidence:** High

## Current Stack

- Python 3 + FastAPI + PyTorch + Vue 3 + ECharts
- AKShare for A-share data, MySQL (optional)
- SSE for real-time streaming, subprocess isolation for ML

## Recommendations

### PyTorch >= 2.6 (Critical)
- **Why:** `weights_only=True` default fix prevents pickle deserialization attacks
- **Action:** Upgrade and audit all `torch.load()` calls
- **Confidence:** High (verified from GitHub releases)

### structlog for Logging
- **Why:** Structured logging with stdlib integration — no need to rewrite existing `print()` calls immediately
- **Action:** Replace `print()` with `logger.info/warning/error` incrementally
- **Confidence:** High

### pyproject.toml (Recommended)
- **Why:** Replaces `requirements.txt`, eliminates `sys.path.insert` hacks, enables `pip install -e .`
- **Action:** Add `pyproject.toml` with `[project]` section, remove all `sys.path.insert`
- **Confidence:** High

### iTransformer (ICLR 2024)
- **Why:** Treats variables as tokens (not timesteps) — excels on multivariate financial data
- **Action:** Integrate existing `iTransformer/` module into training pipeline
- **Confidence:** High (verified from paper and GitHub repo)

### sse-starlette
- **Why:** More robust SSE implementation for FastAPI, better than manual streaming
- **Action:** Consider for future SSE improvements (low priority — current SSE works)
- **Confidence:** Medium

## What NOT to Use

- **stable-baselines3:** Listed in requirements but unused — custom PPO is sufficient for graduation project. Remove to reduce dependency bloat.
- **Celery/RQ:** Over-engineering for single-user graduation project. Subprocess model works fine.

---
*Stack research: 2026-04-23*
