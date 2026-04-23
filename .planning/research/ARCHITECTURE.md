# Architecture Research — RL Finance Trading System

**Researched:** 2026-04-23

## Target Architecture

### Python Project Layout (pyproject.toml)
```
reinforcement-learning-finance/
├── pyproject.toml          # 替代 requirements.txt
├── src/
│   └── backend/            # 可 pip install -e . 的包
│       ├── api/
│       │   ├── routes/
│       │   │   ├── backtest/    # 拆分后的子模块
│       │   │   │   ├── __init__.py
│       │   │   │   ├── ppo.py
│       │   │   │   ├── llm.py
│       │   │   │   ├── session.py
│       │   │   │   └── results.py
│       │   │   ├── training/
│       │   │   └── ...
│       │   └── main.py
│       ├── core/
│       │   └── state_management/  # 共享状态管理
│       │       ├── base.py
│       │       ├── db_manager.py
│       │       └── file_manager.py
│       └── ...
└── frontend/
```

### Route File Decomposition
- `backtest.py` (4489 lines) → `backtest/ppo.py` + `backtest/llm.py` + `backtest/session.py` + `backtest/results.py`
- `prompt_tuning.py` (1813 lines) → `tuning/session.py` + `tuning/judge.py` + `tuning/prompts.py`
- Use FastAPI `APIRouter` with prefixes for each sub-module

### Shared State Management
- Replace 5 duplicated `db_state_manager.py` with single generic `DatabaseStateManager[T]`
- Parameterize by domain (training, backtest, portfolio, validation, prompt_tuning)
- Use FastAPI dependency injection for shared services instead of global singletons

### Subprocess Architecture (keep as-is)
- Current subprocess isolation pattern is sound for ML workloads
- IPC via UDP loopback is performant
- SSE streaming works well for frontend

## Build Order

1. **Phase 1:** Security fixes + pyproject.toml + remove sys.path hacks
2. **Phase 2:** Shared state management (deduplicate db_state_manager)
3. **Phase 3:** Route file decomposition
4. **Phase 4:** iTransformer integration
5. **Phase 5:** Structured logging + print() replacement

## Component Boundaries

| Component | Depends On | Used By |
|-----------|-----------|---------|
| API Routes | Core, ML, Data | Frontend |
| Training Manager | Agents, Envs, Streaming | API Routes |
| Backtest Manager | Agents, Envs, Data | API Routes |
| Data Sources | AKShare | Envs, Training |
| Streaming | IPC, SSE | All subprocesses |
| Core/Shared | Config, State | All modules |

---
*Architecture research: 2026-04-23*
