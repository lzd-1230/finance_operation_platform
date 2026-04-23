# Architecture

**Analysis Date:** 2026-04-23

## Pattern Overview

**Overall:** Modular full-stack application with subprocess-based ML training and Server-Sent Events (SSE) for real-time communication.

**Key Characteristics:**
- FastAPI backend serving REST API and SSE streams; Vue 3 SPA frontend
- Training/backtest/tuning run as detached subprocesses for resilience across server restarts
- Abstract base classes for data sources and model backbones enable extension
- JSON file-based state management for training sessions with optional MySQL persistence
- Inter-Process Communication (IPC) via UDP loopback for low-latency event streaming from subprocesses to the API server

## Layers

**API Layer (HTTP + SSE):**
- Purpose: Expose REST endpoints and SSE streams to the frontend
- Location: `backend/api/`
- Contains: FastAPI app definition, route handlers, Pydantic request/response models
- Depends on: All backend modules (training, backtest, validation, portfolio, prompt_tuning, data_sources)
- Used by: Frontend SPA (`frontend/src/`)

**Business Logic Layer:**
- Purpose: Coordinate domain operations (training, backtesting, validation, portfolio management, prompt tuning)
- Location: `backend/training/`, `backend/backtest/`, `backend/validation/`, `backend/portfolio/`, `backend/prompt_tuning/`
- Contains: Managers, gateways, orchestrators, session managers
- Depends on: Agents, environments, models, data sources, streaming infrastructure
- Used by: API route handlers

**ML/RL Layer:**
- Purpose: Reinforcement learning agent implementation, neural network architectures, and trading environments
- Location: `backend/agents/`, `backend/models/`, `backend/envs/`
- Contains: PPO agent, actor-critic networks, trading environments, loss functions
- Depends on: PyTorch, config, data sources
- Used by: Training/backtest/validation subprocesses

**Data Layer:**
- Purpose: Fetch, cache, and preprocess stock market data
- Location: `backend/data_sources/`, `backend/core/data_manager.py`, `backend/core/state_builder.py`
- Contains: Data source adapters (AKShare), preprocessors, state builders
- Depends on: AKShare library, pandas, filesystem for CSV storage
- Used by: Environments, training processes, backtest processes

**Streaming Layer:**
- Purpose: Real-time event transport from subprocesses to frontend
- Location: `backend/streaming/`
- Contains: Event bus, IPC (UDP loopback + file polling fallback), SSE endpoint, session registry, aggregator
- Depends on: asyncio, UDP sockets, filesystem
- Used by: All long-running processes (training, backtest, validation, portfolio, tuning)

**Core/Shared Layer:**
- Purpose: Cross-cutting utilities, configuration, state space management
- Location: `backend/core/`
- Contains: Config dataclasses, state normalizer, data manager, risk metrics, uncertainty estimation, benchmark
- Depends on: numpy, pandas
- Used by: All backend modules

**Frontend Layer:**
- Purpose: Web UI for interacting with the RL finance system
- Location: `frontend/src/`
- Contains: Vue 3 components, views, API client, streaming client, router
- Depends on: Vue 3, Element Plus, ECharts, axios, native EventSource (SSE)
- Used by: End users via browser

## Data Flow

**Training Flow:**

1. User submits training config via frontend -> `POST /api/training/start`
2. `backend/api/routes/training.py` delegates to `backend/training/trainer.py` (TrainingManager)
3. TrainingManager spawns `backend/train_process.py` as a subprocess
4. Subprocess creates `SingleStockDayEnv` + `PPOAgent`, runs training loop
5. Progress events sent via UDP IPC to `backend/streaming/ipc.py` -> EventBus
6. SSE endpoint (`backend/streaming/sse_endpoint.py`) forwards events to frontend
7. State persisted to JSON files in `backend/training_state/{session_id}.json`

**Backtest Flow:**

1. User submits backtest config -> `POST /api/backtest/start-async`
2. `backend/backtest/manager.py` spawns `backend/backtest_process.py` as subprocess
3. Subprocess loads trained model, runs simulation in `SingleStockDayEnv`
4. Progress/results streamed via IPC -> EventBus -> SSE -> frontend
5. State persisted in `backend/backtest_state/`

**Portfolio Training Flow:**

1. User configures portfolio -> `POST /api/portfolio/training/start`
2. `backend/portfolio/trainer.py` spawns `backend/portfolio_train_process.py`
3. Subprocess uses `PortfolioEnv` with multi-stock state space
4. Same IPC -> SSE pipeline for progress

**Prompt Tuning Flow:**

1. User starts tuning session -> `POST /api/tuning/start`
2. `backend/prompt_tuning/session_manager.py` manages tuning lifecycle
3. `backend/tune_process.py` runs as subprocess with judge-based evaluation
4. Events streamed through same IPC/SSE infrastructure

**LLM Agent Flow:**

1. During backtest/validation, LLM agent fetches market data and technical indicators
2. `backend/agents/llm/client.py` calls OpenAI-compatible API with structured prompts
3. `backend/agents/llm/prompt_builder.py` constructs trading prompts with market context
4. LLM returns action decisions parsed as JSON

**State Management:**
- Training sessions: JSON files in `backend/training_state/` with atomic writes
- Backtest sessions: JSON files in `backend/backtest_state/`
- Portfolio sessions: JSON files in `backend/portfolio_state/`
- Tuning sessions: JSON files in `backend/tuning_state/`
- Optional MySQL database via `backend/core/db_config.py` for persistent state

## Key Abstractions

**DataSourceBase (`backend/data_sources/base.py`):**
- Purpose: Unified interface for stock data providers
- Examples: `backend/data_sources/akshare_source.py`
- Pattern: Abstract base class with methods `fetch_stock_data()`, `list_available_stocks()`, `search_stocks()`

**BaseBackbone (`backend/models/base_backbone.py`):**
- Purpose: Common interface for neural network architectures
- Examples: `backend/models/lstm_resnet.py` (LSTMResNet), `backend/models/itransformer.py` (iTransformer)
- Pattern: ABC with `forward()`, `from_config()`, `get_output_dim()`, `get_config()`

**Actor-Critic Networks (`backend/models/networks.py`):**
- Purpose: Policy and value network implementations
- Examples: `ActorCritic` (discrete), `ContinuousActorCritic` (continuous action space)
- Pattern: Composite networks using pluggable backbone (LSTM-ResNet or iTransformer)

**Trading Environments (`backend/envs/stock_day_env.py`, `backend/portfolio/env_portfolio.py`):**
- Purpose: Gym-style environments for RL training and simulation
- Examples: `SingleStockDayEnv` (single stock), `PortfolioEnv` (multi-stock portfolio)
- Pattern: Custom env classes with `reset()`, `step()`, reward computation, state construction

**Session Managers (various):**
- Purpose: Lifecycle management for long-running subprocess-based sessions
- Examples: `backend/training/trainer.py` (TrainingManager), `backend/backtest/manager.py` (BacktestProcessManager), `backend/prompt_tuning/session_manager.py`
- Pattern: Singleton managers that spawn, track, and recover subprocess sessions

**Streaming Pipeline (`backend/streaming/`):**
- Purpose: Real-time event transport from child processes to HTTP clients
- Components: `EventBus` (pub/sub + ring buffer), `IPC` (UDP loopback transport), `SSEEndpoint` (HTTP streaming), `SessionRegistry` (connection tracking), `Aggregator` (batched metrics)
- Pattern: Publish-subscribe with ordered event replay support

## Entry Points

**Backend API Server:**
- Location: `backend/api/main.py`
- Triggers: `uvicorn api.main:app --reload --port 8000` or `python -m backend.api.main`
- Responsibilities: Creates FastAPI app, registers routers, manages lifespan (startup/shutdown recovery)

**Training Subprocess:**
- Location: `backend/train_process.py`
- Triggers: Spawned by TrainingManager via `subprocess.Popen`
- Responsibilities: Runs PPO training loop, emits progress events via IPC

**Backtest Subprocess:**
- Location: `backend/backtest_process.py`
- Triggers: Spawned by BacktestProcessManager
- Responsibilities: Loads model, simulates trading, emits progress/results

**Portfolio Training Subprocess:**
- Location: `backend/portfolio_train_process.py`
- Triggers: Spawned by portfolio trainer
- Responsibilities: Multi-stock portfolio RL training

**Tuning Subprocess:**
- Location: `backend/tune_process.py`
- Triggers: Spawned by prompt tuning session manager
- Responsibilities: Runs prompt optimization with judge evaluation

**Validation Subprocess:**
- Location: `backend/validation_process.py`
- Triggers: Spawned by validation route handlers
- Responsibilities: Model prediction validation, LLM agent validation

**Frontend Dev Server:**
- Location: `frontend/vite.config.js`, `frontend/src/main.js`
- Triggers: `npm run dev`
- Responsibilities: Serves Vue 3 SPA with HMR

## Error Handling

**Strategy:** Subprocess isolation with file-based state persistence and session recovery.

**Patterns:**
- Subprocess failures are isolated; API server remains healthy
- Training/backtest state written atomically to JSON files (`backend/training/state_io.py`)
- Server startup recovers orphaned running sessions via `on_server_startup()` in lifespan handler
- SSE clients auto-reconnect with exponential backoff and event replay via `Last-Event-ID`
- Lock files prevent concurrent writes to state files (`verify_lock_fix.py`)
- Partial weight loading with warnings when model architecture changes between checkpoint and current config

## Cross-Cutting Concerns

**Logging:** Print statements to stdout/stderr in subprocesses; log files in `backend/log/` and `backend/logs/` directories. Frontend logs to browser console.

**Validation:** Pydantic models for API request/response validation. Environment-level validation of trading parameters. Preprocessor validates data integrity (encoding, missing values).

**Authentication:** None implemented. CORS allows all origins (`allow_origins=["*"]`). Not suitable for production without adding auth middleware.

**Configuration:** Dataclass-based config hierarchy (`SystemConfig` in `backend/core/config.py`) with YAML serialization. Sub-configs for training, model, environment, reward, LLM, return prediction, and portfolio settings. Environment variable overrides via `.env` file (note: `.env` exists in backend/ -- treat as secrets).

**IPC/Streaming:** UDP loopback for subprocess-to-server events, with automatic fallback to file polling. Event bus provides ordered delivery with ring buffer for replay.

---

*Architecture analysis: 2026-04-23*
