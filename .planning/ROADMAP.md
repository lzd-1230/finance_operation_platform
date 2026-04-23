# Roadmap: RL Finance Trading System

## Overview

Transform the existing brownfield codebase into a secure, well-structured system with iTransformer model integration and enhanced visualization. The journey starts with eliminating security risks and normalizing project structure, then improves internal code quality, adds the iTransformer as a new backbone option for training and backtest, and finishes with visualization enhancements that showcase multi-model comparison and benchmark analysis.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3, 4): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Security & Structure** - Remove secrets from git, fix unsafe deserialization, normalize project packaging
- [ ] **Phase 2: Code Quality** - Deduplicate shared state management, split monolithic route files, adopt structured logging, fix error handling
- [ ] **Phase 3: iTransformer Integration** - Integrate iTransformer backbone into training and backtest pipeline with frontend selection support
- [ ] **Phase 4: Visualization** - Multi-model comparison dashboard, benchmark analysis, complete missing frontend pages

## Phase Details

### Phase 1: Security & Structure
**Goal**: The codebase is safe to share and properly installable -- no secrets in git, no unsafe deserialization, and `pip install -e .` works cleanly.
**Depends on**: Nothing (first phase)
**Requirements**: SEC-01, SEC-02, SEC-03, SEC-04, STR-01, STR-02, STR-03
**Success Criteria** (what must be TRUE):
  1. `git clone` produces a repo with zero API keys or .env files in tracked history
  2. `pip install -e .` succeeds and all imports resolve without any `sys.path.insert` calls
  3. All `torch.load()` calls use `weights_only=True` -- no arbitrary pickle deserialization
  4. IPC module uses JSON serialization exclusively -- no `pickle.loads()` on network data
  5. `pip install -r requirements.txt` succeeds without whitespace parsing errors
**Plans**: TBD

### Phase 2: Code Quality
**Goal**: The codebase is maintainable -- shared state logic lives in one place, route files are navigable, logging is structured, and errors are caught explicitly.
**Depends on**: Phase 1
**Requirements**: QUAL-01, QUAL-02, QUAL-03, QUAL-04, QUAL-05
**Success Criteria** (what must be TRUE):
  1. A single shared state management module exists and all 5 domain modules use it instead of their own copies
  2. `backtest.py` is split into sub-modules where no single file exceeds 600 lines
  3. `prompt_tuning.py` is split into sub-modules where no single file exceeds 600 lines
  4. Core training and backtest modules emit structured log output via `logging` instead of `print()`
  5. No bare `except:` clauses remain anywhere in the codebase -- all catch specific exception types
**Plans**: TBD

### Phase 3: iTransformer Integration
**Goal**: Users can select iTransformer as a backbone and run complete training and backtest pipelines with it, alongside the existing LSTM-ResNet model.
**Depends on**: Phase 2
**Requirements**: TRANS-01, TRANS-02, TRANS-03, TRANS-04, TRANS-05
**Success Criteria** (what must be TRUE):
  1. iTransformer appears in the backbone registry and can be instantiated via `BaseBackbone` factory
  2. Training config accepts `iTransformer` as a backbone choice and trains successfully end-to-end
  3. Trained iTransformer models save to disk and load back correctly with matching architecture and weights
  4. iTransformer tensor dimensions are correct through the full pipeline (input state, backbone output, actor-critic input)
  5. Frontend training and backtest forms show iTransformer as a selectable backbone option
**Plans**: TBD
**UI hint**: yes

### Phase 4: Visualization
**Goal**: Users can visually compare LSTM-ResNet and iTransformer backtest results side-by-side, see benchmark performance, and navigate a complete frontend without broken pages.
**Depends on**: Phase 3
**Requirements**: VIS-01, VIS-02, VIS-03
**Success Criteria** (what must be TRUE):
  1. A dashboard view displays backtest results for LSTM-ResNet and iTransformer side-by-side with shared chart axes
  2. Every backtest result panel includes a buy-and-hold benchmark line on the equity curve for comparison
  3. All frontend routes resolve to working pages with no 404s or blank views
**Plans**: TBD
**UI hint**: yes

## Progress

**Execution Order:**
Phases execute in numeric order: 1 -> 2 -> 3 -> 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Security & Structure | 0/? | Not started | - |
| 2. Code Quality | 0/? | Not started | - |
| 3. iTransformer Integration | 0/? | Not started | - |
| 4. Visualization | 0/? | Not started | - |
