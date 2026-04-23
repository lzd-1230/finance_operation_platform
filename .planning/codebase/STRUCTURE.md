# Codebase Structure

**Analysis Date:** 2026-04-23

## Directory Layout

```
Reinforcement-Learning-in-Finance_Minimal-implementation/
├── backend/                        # Python backend (FastAPI + RL system, ~63K LOC)
│   ├── api/                        # FastAPI application and route handlers
│   │   ├── main.py                 # App entry point, router registration, lifespan
│   │   └── routes/                 # API route modules
│   │       ├── training.py         # Training session management endpoints
│   │       ├── backtest.py         # Backtest execution and results endpoints
│   │       ├── data.py             # Data source and stock data management
│   │       ├── models.py           # Saved model management
│   │       ├── validation.py       # Model validation endpoints
│   │       ├── portfolio.py        # Portfolio trading endpoints
│   │       ├── prompt_tuning.py    # Prompt tuning session endpoints
│   │       ├── llm_config.py       # LLM configuration and profile management
│   │       ├── sse_test.py         # SSE testing endpoints
│   │       └── health.py           # Health check
│   ├── agents/                     # RL agent implementations
│   │   ├── ppo.py                  # PPO agent (discrete + continuous action spaces)
│   │   ├── buffer.py               # Rollout buffer for experience collection
│   │   ├── priority_buffer.py      # Prioritized Experience Replay buffer
│   │   ├── llm_agent.py            # LLM-based trading agent
│   │   └── llm/                    # LLM agent sub-components
│   │       ├── client.py           # OpenAI-compatible API client
│   │       ├── prompt_builder.py   # Market data prompt construction
│   │       └── candlestick_summary.py  # Candlestick pattern summarization
│   ├── models/                     # Neural network architectures
│   │   ├── networks.py             # ActorCritic and ContinuousActorCritic networks
│   │   ├── base_backbone.py        # Abstract BaseBackbone interface
│   │   ├── lstm_resnet.py          # LSTM-ResNet backbone (primary)
│   │   ├── itransformer.py         # iTransformer backbone (attention-based)
│   │   ├── aux_heads.py            # Auxiliary prediction heads (return prediction)
│   │   ├── losses.py               # Loss functions (return prediction, focal loss)
│   │   └── model_registry.py       # Architecture registry for lookup
│   ├── envs/                       # Trading environments (gym-style)
│   │   └── stock_day_env.py        # SingleStockDayEnv (single-stock daily trading)
│   ├── training/                   # Training orchestration
│   │   ├── trainer.py              # TrainingManager (subprocess lifecycle)
│   │   ├── gateway.py              # SSE gateway for training progress
│   │   ├── callbacks.py            # Training event callbacks
│   │   ├── state_io.py             # Atomic JSON state file read/write
│   │   ├── db_state_manager.py     # MySQL-backed state persistence
│   │   ├── reward_machine.py       # Reward computation for training
│   │   ├── reward_model.py         # Learned reward model
│   │   └── stage1_dataset_builder.py  # Stage1 auxiliary classification dataset
│   ├── backtest/                   # Backtest management
│   │   ├── manager.py              # BacktestProcessManager (subprocess lifecycle)
│   │   ├── session.py              # Backtest session tracking
│   │   ├── state_manager.py        # File-based backtest state persistence
│   │   ├── db_state_manager.py     # MySQL-backed backtest state
│   │   └── llm_data_saver.py       # LLM backtest data persistence
│   ├── validation/                 # Model validation
│   ├── portfolio/                  # Portfolio trading module
│   │   ├── env_portfolio.py        # PortfolioEnv (multi-stock environment)
│   │   ├── networks.py             # Portfolio-specific network architectures
│   │   ├── trainer.py              # Portfolio training manager
│   │   ├── reward.py               # Portfolio reward function
│   │   ├── stock_scorer.py         # Stock scoring with pretrained models
│   │   ├── portfolio_state.py      # Portfolio state management
│   │   ├── visualizer.py           # Portfolio visualization
│   │   └── gateway.py              # Portfolio SSE gateway
│   ├── prompt_tuning/              # LLM prompt optimization
│   │   ├── session_manager.py      # Tuning session lifecycle
│   │   ├── orchestrator.py         # Tuning orchestrator
│   │   ├── judge.py                # LLM judge for prompt evaluation
│   │   ├── judge_tools.py          # Judge tool definitions
│   │   ├── scoring.py              # Scoring metrics
│   │   ├── models.py               # Data models for tuning
│   │   ├── mcp_server.py           # MCP server integration
│   │   ├── failure_analyzer.py     # Failure analysis
│   │   └── final_context.py        # Final context builder
│   ├── streaming/                  # Real-time event infrastructure
│   │   ├── event_bus.py            # Pub/sub event bus with ring buffer
│   │   ├── ipc.py                  # UDP loopback IPC (subprocess -> server)
│   │   ├── sse_endpoint.py         # SSE HTTP endpoint for frontend streaming
│   │   ├── session_registry.py     # SSE connection tracking
│   │   └── aggregator.py           # Event aggregation for batched metrics
│   ├── core/                       # Shared utilities and configuration
│   │   ├── config.py               # SystemConfig dataclass hierarchy (all config)
│   │   ├── data_manager.py         # Stock data loading and caching
│   │   ├── state_builder.py        # State tensor construction for environments
│   │   ├── state_space.py          # State normalizer and action space config
│   │   ├── db_config.py            # MySQL connection configuration
│   │   ├── db_pool.py              # MySQL connection pool
│   │   ├── benchmark.py            # Buy-and-hold benchmark
│   │   ├── risk_metrics.py         # Risk metric calculations
│   │   ├── transaction_cost.py     # Transaction cost calculation
│   │   ├── uncertainty.py          # Uncertainty estimation for actions
│   │   ├── price_offset_cache.py   # Price offset caching
│   │   ├── gap_utils.py            # Gap calculation utilities
│   │   ├── inference_helper.py     # Model inference utilities
│   │   ├── config.py               # Shared configuration
│   │   └── performance_analyzer.py # Performance analysis tools
│   ├── data_sources/               # Data provider implementations
│   │   ├── base.py                 # DataSourceBase ABC
│   │   ├── akshare_source.py       # AKShare data source (Chinese A-share market)
│   │   ├── preprocessor.py         # Data preprocessing and feature engineering
│   │   └── fundamental.py          # Fundamental data provider
│   ├── analysis/                   # Post-training analysis
│   │   ├── metrics.py              # Trading metrics calculation
│   │   └── visualizer.py           # Chart generation
│   ├── utils/                      # Shared utilities
│   ├── train_process.py            # Training subprocess entry point (~1664 lines)
│   ├── tune_process.py             # Prompt tuning subprocess (~2890 lines)
│   ├── backtest_process.py         # Backtest subprocess (~1312 lines)
│   ├── portfolio_train_process.py  # Portfolio training subprocess (~713 lines)
│   ├── validation_process.py       # Validation subprocess (~1093 lines)
│   ├── process_dataset.py          # Dataset processing utility
│   ├── requirements.txt            # Python dependencies
│   ├── pytest.ini                  # Test configuration
│   └── .env                        # Environment variables (SECRETS)
├── frontend/                       # Vue 3 SPA frontend
│   ├── src/
│   │   ├── main.js                 # Vue app entry point
│   │   ├── App.vue                 # Root component with layout
│   │   ├── router/index.js         # Vue Router configuration
│   │   ├── api/                    # API client layer
│   │   │   ├── index.js            # Axios-based API client with all endpoints
│   │   │   └── tuning.js           # Tuning-specific API calls
│   │   ├── views/                  # Page-level components
│   │   │   ├── Dashboard.vue       # Main dashboard
│   │   │   ├── DataManage.vue      # Data source management
│   │   │   ├── Training.vue        # Training control panel
│   │   │   ├── Backtest.vue        # Backtest analysis
│   │   │   ├── ModelManage.vue     # Saved model management
│   │   │   ├── Validation.vue      # Model validation
│   │   │   ├── PromptTuning.vue    # LLM prompt tuning
│   │   │   └── Portfolio.vue       # Portfolio trading
│   │   ├── components/             # Reusable UI components
│   │   │   ├── ChartContainer.vue  # ECharts wrapper
│   │   │   ├── DataTable.vue       # Data table component
│   │   │   ├── StatCard.vue        # Statistics card
│   │   │   ├── StatusBadge.vue     # Status indicator badge
│   │   │   ├── LlmProfileDialog.vue # LLM profile configuration dialog
│   │   │   ├── JudgeAnalysisCard.vue # Judge analysis display
│   │   │   └── PromptTuningStats.vue # Tuning statistics display
│   │   ├── streaming/              # SSE client infrastructure
│   │   │   ├── index.js            # Module exports
│   │   │   ├── sse-client.js       # SSE client wrapper
│   │   │   ├── event-normalizer.js # Event normalization
│   │   │   └── stream-controller.js # Stream lifecycle management
│   │   ├── utils/
│   │   │   └── websocket-manager.js # WebSocket connection manager
│   │   └── assets/styles/
│   │       └── main.scss           # Global styles
│   ├── tests/                      # Frontend tests
│   ├── dist/                       # Built frontend assets (generated)
│   ├── package.json                # Node.js dependencies
│   ├── vite.config.js              # Vite build configuration
│   └── index.html                  # HTML entry point
├── database/                       # Data storage
│   └── stockData/                  # Downloaded stock CSV files
├── model/                          # Saved model checkpoints
├── log/                            # Log output directory
├── logs/                           # Additional log directory
├── iTransformer/                   # Reference iTransformer implementation
│   ├── model/                      # iTransformer model source
│   ├── layers/                     # Transformer layers
│   ├── data_provider/              # Data loading
│   ├── experiments/                # Experiment configs
│   └── scripts/                    # Utility scripts
├── docs/                           # Project documentation
│   ├── plans/                      # Implementation plans
│   ├── feature/                    # Feature documentation
│   ├── migration/                  # Migration guides
│   ├── diagrams/                   # Architecture diagrams
│   └── paper/                      # Research paper references
├── scripts/                        # Utility scripts
│   ├── start-agent.sh              # Agent automation launcher
│   ├── migrate_state_to_db.py      # State migration to MySQL
│   └── ...                         # Various utility scripts
├── tests/                          # Root-level tests (redirects to backend/tests/)
├── draw/                           # Diagram assets
├── ppt/                            # Presentation materials
├── adapters/                       # LLM-specific adapter docs
│   ├── CLAUDE.md                   # Claude-specific enhancements
│   ├── GEMINI.md                   # Gemini-specific enhancements
│   └── GPT_OSS.md                  # GPT/open-source enhancements
├── Makefile                        # Build and automation targets
├── README.md                       # Project overview (Chinese)
├── QUICKSTART.md                   # Quick start guide
├── PROJECT_RULES.md                # GSD methodology rules
├── GSD-STYLE.md                    # Coding style guide
├── AUTOMATION_SUMMARY.md           # Automation documentation
└── model_capabilities.yaml         # Model capability definitions
```

## Directory Purposes

**`backend/`:**
- Purpose: Entire Python backend -- API, RL system, data pipeline, streaming
- Contains: FastAPI routes, RL agents, neural networks, trading environments, training orchestration, subprocess management, streaming infrastructure
- Key files: `api/main.py` (app entry), `agents/ppo.py` (core agent), `core/config.py` (all configuration), `train_process.py` (training subprocess)

**`backend/api/routes/`:**
- Purpose: FastAPI route handlers for each functional domain
- Contains: One module per domain (training, backtest, data, models, validation, portfolio, prompt_tuning, llm_config, sse_test, health)
- Key files: `training.py`, `backtest.py`, `data.py`

**`backend/agents/`:**
- Purpose: RL agent implementations and LLM trading agent
- Contains: PPO agent, rollout buffer, prioritized buffer, LLM agent with prompt builder
- Key files: `ppo.py` (1685 lines -- PPO with discrete/continuous, MHV, PER, large buffer mode), `llm/client.py`

**`backend/models/`:**
- Purpose: Neural network architectures and loss functions
- Contains: Actor-critic networks, backbone implementations (LSTM-ResNet, iTransformer), auxiliary heads, loss functions
- Key files: `networks.py`, `lstm_resnet.py`, `itransformer.py`, `base_backbone.py`

**`backend/envs/`:**
- Purpose: Gym-style trading environments for RL
- Contains: `SingleStockDayEnv` -- the primary single-stock daily trading simulation
- Key files: `stock_day_env.py` (1688 lines)

**`backend/streaming/`:**
- Purpose: Real-time event pipeline from subprocesses to frontend
- Contains: Event bus, UDP IPC, SSE endpoint, session registry, aggregator
- Key files: `event_bus.py`, `ipc.py`, `sse_endpoint.py`

**`backend/core/`:**
- Purpose: Shared configuration, data management, and utility functions
- Contains: Config dataclasses, data manager, state builder, DB config, risk metrics, uncertainty estimator
- Key files: `config.py` (558 lines -- SystemConfig with all sub-configs), `data_manager.py`, `state_builder.py`

**`backend/data_sources/`:**
- Purpose: Stock data provider abstraction and implementations
- Contains: Abstract base class, AKShare implementation, preprocessor, fundamental data
- Key files: `base.py`, `akshare_source.py`, `preprocessor.py`

**`backend/tests/`:**
- Purpose: Comprehensive test suite organized by module
- Contains: 130+ test files across agents, api, backtest, data_sources, envs, llm, models, portfolio, prompt_tuning, streaming, training, validation
- Key files: `conftest.py` (shared fixtures)

**`frontend/src/`:**
- Purpose: Vue 3 single-page application
- Contains: Views (8 pages), reusable components, API client, SSE streaming client, router
- Key files: `api/index.js` (all API calls), `streaming/sse-client.js`, `router/index.js`

**`frontend/src/views/`:**
- Purpose: Page-level Vue components (one per route)
- Contains: Dashboard, DataManage, Training, Backtest, ModelManage, Validation, PromptTuning, Portfolio
- Key files: All `.vue` files correspond to routes defined in `router/index.js`

**`frontend/src/streaming/`:**
- Purpose: Client-side SSE infrastructure
- Contains: SSE client wrapper, event normalizer, stream controller with factory methods per domain
- Key files: `stream-controller.js` (creates domain-specific stream controllers)

**`iTransformer/`:**
- Purpose: Reference implementation of the iTransformer paper (ported into `backend/models/itransformer.py`)
- Contains: Original iTransformer source code from thuml/iTransformer GitHub repository
- Key files: Used as reference only; actual implementation is in `backend/models/itransformer.py`

## Key File Locations

**Entry Points:**
- `backend/api/main.py`: FastAPI application entry point (`create_app()`)
- `backend/train_process.py`: Training subprocess entry point (spawned by TrainingManager)
- `backend/backtest_process.py`: Backtest subprocess entry point
- `backend/portfolio_train_process.py`: Portfolio training subprocess entry point
- `backend/tune_process.py`: Prompt tuning subprocess entry point
- `backend/validation_process.py`: Validation subprocess entry point
- `frontend/src/main.js`: Vue 3 app bootstrap

**Configuration:**
- `backend/core/config.py`: All system configuration dataclasses (TrainingConfig, ModelConfig, EnvConfig, LLMConfig, PortfolioConfig, etc.)
- `backend/.env.example`: Environment variable template
- `backend/.env`: Active environment variables (SECRETS -- do not read)
- `backend/agent_loop_config.yaml`: Agent loop configuration
- `model_capabilities.yaml`: Model capability definitions
- `frontend/vite.config.js`: Frontend build configuration

**Core Logic:**
- `backend/agents/ppo.py`: PPO agent with discrete/continuous modes, MHV, PER, large buffer mode
- `backend/models/networks.py`: ActorCritic and ContinuousActorCritic networks
- `backend/envs/stock_day_env.py`: Single-stock daily trading environment
- `backend/portfolio/env_portfolio.py`: Multi-stock portfolio trading environment
- `backend/data_sources/preprocessor.py`: Feature engineering (TRAINING_INDICATORS constant)
- `backend/core/config.py`: SystemConfig -- central configuration object

**State Management:**
- `backend/training/state_io.py`: Atomic JSON read/write for training state
- `backend/backtest/state_manager.py`: Backtest session state persistence
- `backend/streaming/event_bus.py`: Event bus with ring buffer for replay
- `backend/streaming/ipc.py`: UDP loopback IPC transport
- `backend/training/db_state_manager.py`: MySQL-backed state persistence
- `backend/backtest/db_state_manager.py`: MySQL-backed backtest state

**Testing:**
- `backend/tests/conftest.py`: Shared test fixtures
- `backend/pytest.ini`: Pytest configuration
- `frontend/tests/`: Frontend test files (vitest)

## Naming Conventions

**Files:**
- Python: `snake_case.py` (e.g., `train_process.py`, `ppo.py`, `state_io.py`)
- Vue components: `PascalCase.vue` (e.g., `Dashboard.vue`, `ChartContainer.vue`)
- JavaScript modules: `camelCase.js` or `kebab-case.js` (e.g., `sse-client.js`, `stream-controller.js`)
- Test files: `test_*.py` for Python, `*.test.js` for JavaScript
- Config files: `snake_case.yaml`, `snake_case.json`

**Directories:**
- Backend modules: `snake_case/` (e.g., `data_sources/`, `prompt_tuning/`, `training_state/`)
- Frontend source: `camelCase/` for JS directories (`api/`, `views/`, `components/`, `streaming/`, `utils/`)

**Imports:**
- Backend uses `sys.path.insert(0, ...)` pattern for relative imports from project root
- Frontend uses ES module imports with `@/` path alias (configured in Vite)

## Where to Add New Code

**New API Endpoint:**
- Route handler: `backend/api/routes/<domain>.py` (create new file if new domain)
- Register router in: `backend/api/main.py` (`app.include_router(...)`)
- Frontend API client: `frontend/src/api/index.js` (add to appropriate API object)

**New RL Agent Algorithm:**
- Agent implementation: `backend/agents/<agent_name>.py`
- Reference pattern: `backend/agents/ppo.py` (implements `select_action()`, `store_reward()`, `update()`)
- Integration point: `backend/train_process.py` (agent instantiation and training loop)

**New Neural Network Architecture:**
- Backbone: `backend/models/<architecture>.py` (inherit from `BaseBackbone`)
- Register in: `backend/models/model_registry.py`
- Config support: Add architecture name to `ModelConfig.architecture` in `backend/core/config.py`

**New Trading Environment:**
- Environment: `backend/envs/<env_name>.py` (follow `SingleStockDayEnv` pattern)
- Config: Add sub-config to `backend/core/config.py` if needed

**New Data Source:**
- Implementation: `backend/data_sources/<source_name>.py` (inherit from `DataSourceBase`)
- Register in API routes: `backend/api/routes/data.py`

**New Frontend Page:**
- View component: `frontend/src/views/<PageName>.vue`
- Route definition: `frontend/src/router/index.js`
- API calls (if needed): `frontend/src/api/index.js`
- SSE streaming (if needed): `frontend/src/streaming/stream-controller.js`

**New Streaming Event Type:**
- Backend event emission: Use `streaming/ipc.py` IPC client in subprocess
- Backend SSE handling: `backend/streaming/sse_endpoint.py`
- Frontend SSE consumption: `frontend/src/streaming/sse-client.js` or inline in `frontend/src/api/index.js`

**New Utility/Helper:**
- Backend shared utilities: `backend/utils/`
- Backend core infrastructure: `backend/core/`
- Frontend utilities: `frontend/src/utils/`

**Tests:**
- Backend unit/integration tests: `backend/tests/<module>/test_<feature>.py`
- Frontend tests: `frontend/tests/`
- Test data: Create fixtures in `backend/tests/conftest.py` or module-level conftest

## Special Directories

**`backend/training_state/`:**
- Purpose: JSON state files for active/completed training sessions
- Generated: Yes (created by training manager)
- Committed: No (runtime state)

**`backend/backtest_state/`:**
- Purpose: JSON state files for backtest sessions
- Generated: Yes
- Committed: No

**`backend/portfolio_state/`:**
- Purpose: JSON state files for portfolio training sessions
- Generated: Yes
- Committed: No

**`backend/tuning_state/`:**
- Purpose: JSON state files for prompt tuning sessions
- Generated: Yes
- Committed: No

**`backend/log/` and `backend/logs/`:**
- Purpose: Training and system log files
- Generated: Yes
- Committed: No

**`backend/llm_backtest_data/`:**
- Purpose: Cached data for LLM agent backtests
- Generated: Yes
- Committed: No

**`database/stockData/`:**
- Purpose: Downloaded stock market CSV data files
- Generated: Yes (downloaded via AKShare)
- Committed: Partially (some reference datasets)

**`model/`:**
- Purpose: Saved PyTorch model checkpoints
- Generated: Yes (output of training)
- Committed: No (large binary files)

**`frontend/dist/`:**
- Purpose: Built frontend assets for production
- Generated: Yes (output of `npm run build`)
- Committed: Yes (currently committed)

**`iTransformer/`:**
- Purpose: Reference implementation from academic paper
- Generated: No
- Committed: Yes (third-party reference code)

---

*Structure analysis: 2026-04-23*
