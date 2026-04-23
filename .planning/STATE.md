# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-04-23)

**Core value:** PPO 强化学习交易策略训练和回测完整运行，Web 界面直观展示训练过程和回测结果
**Current focus:** Phase 1: Security & Structure

## Current Position

Phase: 1 of 4 (Security & Structure)
Plan: 0 of TBD in current phase
Status: Ready to plan
Last activity: 2026-04-23 -- Roadmap created from codebase map analysis

Progress: [░░░░░░░░░░] 0%

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: -
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**
- Last 5 plans: -
- Trend: -

*Updated after each plan completion*

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Roadmap: Coarse granularity (4 phases), aligned with graduation project timeline
- Phase order: Security first (eliminate leaks before sharing code), quality second (clean code for integration), iTransformer third (core innovation), visualization last (defense presentation)
- iTransformer integration: Use existing `backend/models/itransformer.py` via `BaseBackbone` registry, NOT rewrite from scratch

### Pending Todos

None yet.

### Blockers/Concerns

- [Phase 3]: iTransformer uses "variate-as-token" (inverted attention) — tensor shape `(batch, n_vars, seq_len)` differs from LSTM-ResNet's `(batch, seq_len, hidden)`. Must verify alignment with `stock_day_env.py` state space.
- [Phase 2]: Route file splitting may introduce circular imports — plan import graph before splitting.
- [Phase 1]: `git rm --cached` for secrets requires force push or history rewrite to fully remove from git history — consider if this is needed.

## Session Continuity

Last session: 2026-04-23
Stopped at: Roadmap created, ready for Phase 1 planning
Resume file: None
