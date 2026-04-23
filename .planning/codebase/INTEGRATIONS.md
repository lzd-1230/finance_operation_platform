# External Integrations

**Analysis Date:** 2026-04-23

## APIs & External Services

**LLM API (OpenAI-compatible):**
- OpenAI / Azure OpenAI / local LLMs (Ollama, vLLM) - Used for LLM-based trading agent decisions
  - SDK/Client: `openai` Python package; fallback to `httpx` raw HTTP
  - Implementation: `backend/agents/llm/client.py`
  - Config: `backend/core/config.py` -> `LLMConfig` (api_base_url, model, temperature, etc.)
  - Auth: `OPENAI_API_KEY` environment variable or `LLMConfig.api_key`
  - Default model: `gpt-4o-mini`
  - Supports streaming responses for real-time reasoning display
  - Used by: LLM trading agent (`backend/agents/llm_agent.py`), prompt tuning judge (`backend/prompt_tuning/judge.py`)

**Chinese A-Share Market Data (AKShare):**
- AKShare library - Fetches Chinese stock and ETF historical data
  - SDK/Client: `akshare` Python package
  - Implementation: `backend/data_sources/akshare_source.py`
  - Functions used: `ak.stock_zh_a_hist` (stocks), `ak.fund_etf_hist_em` (ETFs), `ak.stock_info_a_code_name` (stock list), `ak.fund_etf_spot_em` (ETF list), `ak.stock_individual_info_em` (stock info)
  - Auth: None (public data API)
  - Includes retry logic with exponential backoff (2s, 4s, 8s)
  - Disk caching: JSON files in `database/stocks_cache.json` and `database/etfs_cache.json`

**Eastmoney Fund Data (ETF NAV Fallback):**
- Eastmoney fund data API - Fallback source for ETF net asset value data
  - SDK/Client: Raw `requests` HTTP calls
  - Implementation: `backend/data_sources/akshare_source.py` -> `fetch_etf_nav_direct()`
  - Endpoint: `http://fund.eastmoney.com/pingzhongdata/{symbol}.js`
  - Auth: None (public data)
  - Used when primary AKShare ETF data fetch fails; provides NAV-based OHLC data

**Fundamental Data (AKShare):**
- AKShare fundamental data APIs - Stock fundamental/financial data for value investing
  - Implementation: `backend/data_sources/fundamental.py`
  - Provider types: "akshare" (real) or "mock" (placeholder)
  - Config: `LLMConfig.include_fundamental_data`, `LLMConfig.fundamental_provider_type`
  - Caching: static (7-day) and dynamic (24-hour) cache

## Data Storage

**Databases:**
- MySQL (via PyMySQL + DBUtils connection pool)
  - Connection: Configured via `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` env vars
  - Client: `pymysql` with `dbutils.pooled_db.PooledDB` connection pooling
  - Implementation: `backend/core/db_pool.py` (singleton `DatabaseConnectionPool`)
  - Config: `backend/core/db_config.py` -> `MySQLConfig` dataclass
  - Default database: `rl_finance`
  - Default pool size: 5 connections
  - Used for: Training sessions, backtest results, LLM profiles, prompt tuning state, validation sessions
  - State managers: `backend/training/db_state_manager.py`, `backend/backtest/db_state_manager.py`, `backend/portfolio/db_state_manager.py`, `backend/prompt_tuning/db_state_manager.py`, `backend/validation/db_state_manager.py`

**File Storage:**
- Local filesystem
  - Stock data CSV files: `database/stockData/{code}.csv`
  - Model checkpoints: `model/` directory (PyTorch `.pt` files)
  - Training logs: `logs/{env_name}/` directory
  - ETF/stock list caches: `database/stocks_cache.json`, `database/etfs_cache.json`
  - LLM profile configs: Persisted via MySQL or local JSON

**Caching:**
- In-memory caching for stock/ETF lists (class-level `_stock_cache`, `_etf_cache` in `AKShareDataSource`)
- Disk-based JSON caching for stock/ETF lists (24-hour expiry)
- AKShare availability check cached for 5 minutes (`_availability_cache_ttl = 300`)
- Frontend API response caching with TTL (in `frontend/src/api/index.js` -> `responseCache` Map)

## Authentication & Identity

**Auth Provider:**
- Custom / None
  - The application has no user authentication system
  - API endpoints are unauthenticated (FastAPI CORS allows all origins `["*"]`)
  - LLM API key authentication is handled per-request via `OPENAI_API_KEY` env var
  - MySQL authentication is via environment variables

## Monitoring & Observability

**Error Tracking:**
- None (no external error tracking service)

**Logs:**
- Python `logging` module used throughout backend
- Console output (`print()`) for operational messages
- Training metrics logged to files via `backend/core/config.py:SystemConfig.save_params()`
- Frontend console logging for WebSocket/SSE events

## Real-time Communication

**Server-Sent Events (SSE):**
- Primary real-time transport for training progress, backtest progress, validation, portfolio training, and prompt tuning
  - Implementation: `backend/streaming/sse_endpoint.py`
  - Event bus: `backend/streaming/event_bus.py`
  - IPC bridge: `backend/streaming/ipc.py` (subprocess-to-server communication)
  - Frontend consumers:
    - `frontend/src/api/index.js` -> `createTrainingSSE()`, `createBacktestSSE()`, `createValidationSSE()`, `createPortfolioSSE()`
  - Features: auto-reconnect (up to 10 attempts), exponential backoff, event replay via `since_event_id`, heartbeat detection
  - Session registry: `backend/streaming/session_registry.py`

**WebSocket:**
- Secondary real-time transport, primarily for prompt tuning sessions
  - Frontend manager: `frontend/src/utils/websocket-manager.js` -> `WebSocketManager` class
  - Features: auto-reconnect, exponential backoff, page visibility handling, heartbeat detection (30s), stale detection (60s), message buffering during background, cursor persistence in localStorage

## Frontend-Backend Communication

**REST API:**
- Base URL: `/api` (proxied from Vite dev server on port 5000 to FastAPI on port 8000)
  - Routes defined in `backend/api/routes/`: `data.py`, `training.py`, `backtest.py`, `models.py`, `validation.py`, `llm_config.py`, `portfolio.py`, `prompt_tuning.py`, `sse_test.py`, `health.py`
  - API docs: Swagger UI at `/api/docs`, ReDoc at `/api/redoc`
  - HTTP client: Axios with 5-minute default timeout
  - Proxy config: `frontend/vite.config.js` routes `/api` and `/ws` to backend

## CI/CD & Deployment

**Hosting:**
- Not configured (no deployment manifests found)

**CI Pipeline:**
- None detected (no `.github/workflows/`, no `.gitlab-ci.yml`)

## Environment Configuration

**Required env vars:**
- `OPENAI_API_KEY` - LLM API key for trading agent (critical for LLM mode)
- `MYSQL_HOST` - MySQL host (default: "localhost")
- `MYSQL_PORT` - MySQL port (default: 3306)
- `MYSQL_USER` - MySQL user (default: "root")
- `MYSQL_PASSWORD` - MySQL password (default: "")
- `MYSQL_DATABASE` - MySQL database name (default: "rl_finance")

**Optional env vars:**
- `API_RELOAD` - Enable FastAPI hot-reload (default: "0")
- `BACKTEST_STOP_ON_SHUTDOWN` - Stop detached backtests on server shutdown (default: "0")
- `MYSQL_POOL_SIZE` - Connection pool size (default: 5)
- `MYSQL_CONNECT_TIMEOUT` - Connection timeout in seconds (default: 10)

**Secrets location:**
- Environment variables only (no `.env` file in project; no secrets manager detected)

## Webhooks & Callbacks

**Incoming:**
- None

**Outgoing:**
- None

## Training & Model Architecture

**Neural Network Architectures:**
- LSTM-ResNet - Primary backbone with residual LSTM layers + residual FC blocks (`backend/models/lstm_resnet.py`)
- iTransformer - Inverted Transformer variant for time-series (`iTransformer/model/iTransformer.py`), integrated via `backend/models/` architecture selector
- Actor-Critic networks - Separate actor (policy) and critic (value) networks (`backend/models/networks.py`)
- ContinuousActorCritic - Continuous action space variant for stock trading

**RL Algorithm:**
- PPO (Proximal Policy Optimization) - Custom implementation in `backend/agents/ppo.py`
- Extensions: Multi-Head Value (MHV), Prioritized Experience Replay (PER), Large Buffer Mode with GAE, Return Prediction auxiliary task (two-stage training with focal loss)

---

*Integration audit: 2026-04-23*
