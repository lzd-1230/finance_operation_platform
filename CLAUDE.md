<!-- GSD:project-start source:PROJECT.md -->
## Project

**RL Finance Trading System (强化学习金融交易系统)**

基于 PPO 算法的 A 股强化学习交易系统（毕业设计项目）。后端 FastAPI + PyTorch，前端 Vue 3 + ECharts，支持训练可视化（SSE 实时推送）、回测分析、数据管理（AKShare 数据源）、LLM 辅助交易决策。

项目已有较完整的后端框架（训练/回测/Prompt 调优/组合管理/验证五大模块）和前端界面，但存在大量技术债务和安全隐患需要清理，部分功能待完善。

**Core Value:** PPO 强化学习交易策略的训练和回测能够完整运行，并通过 Web 界面直观展示训练过程和回测结果。

### Constraints

- **时间**: 毕业设计有截止日期，优先核心功能
- **技术栈**: 已锁定 FastAPI + PyTorch + Vue 3，不更换
- **单用户**: 无需认证、多租户等生产级特性
- **A股数据**: 仅支持 AKShare 数据源
- **GPU**: 训练需要 CUDA（自动检测），无 GPU 时使用 CPU
<!-- GSD:project-end -->

<!-- GSD:stack-start source:codebase/STACK.md -->
## Technology Stack

## Languages
- Python 3 - Backend API, RL training, data processing, LLM agent logic
- JavaScript (ES Modules) - Frontend Vue 3 SPA
- Shell (Bash) - Build scripts, automation (`Makefile`, `scripts/*.sh`)
- YAML - Configuration (`model_capabilities.yaml`, training configs via `core/config.py`)
- Vue SFC (`.vue`) - Frontend component templates with `<script>` and `<style>`
## Runtime
- Python 3.x (version not pinned; uses `python3` on Linux, `python` on Windows per `Makefile`)
- Node.js (version not pinned; required for Vite 5.x which needs Node 18+)
- Backend: `pip` (no lockfile; dependencies in `backend/requirements.txt`)
- Frontend: `npm` (lockfile present at `frontend/package-lock.json`)
- iTransformer module: `pip` (separate `iTransformer/requirements.txt`)
## Frameworks
- FastAPI >= 0.100.0 - REST API backend, serving at `backend/api/main.py`
- Vue 3.4+ - Frontend SPA framework
- PyTorch >= 2.0.0 - Deep learning / RL model training and inference
- Vite 5.x - Build tool and dev server
- Element Plus 2.4+ - UI component library
- ECharts 5.4+ / vue-echarts 6.6+ - Data visualization charts
- Vue Router 4.2+ - Client-side routing
- Axios 1.6+ - HTTP client for API calls
- Sass - CSS preprocessor
- Gymnasium >= 0.28.0 - RL environment interface
- stable-baselines3 >= 2.0.0 - RL algorithms (referenced in requirements but PPO is custom-implemented)
- pytest - Backend test runner (config: `backend/pytest.ini`)
- Vitest 4.x - Frontend unit testing
- @vue/test-utils 2.4+ - Vue component testing
- happy-dom - DOM environment for tests
- Uvicorn >= 0.22.0 - ASGI server for FastAPI
- ESLint 8.x + eslint-plugin-vue - Frontend linting
- Vite plugin-vue 5.x - Vue SFC compilation
## Key Dependencies
- `torch` >= 2.0.0 - Core ML framework; powers all neural network models (Actor-Critic, LSTM-ResNet, iTransformer)
- `fastapi` >= 0.100.0 + `uvicorn` - Backend API serving all frontend interactions
- `pydantic` >= 2.0.0 - Request/response validation in FastAPI routes
- `numpy` >= 1.23.0 + `pandas` >= 2.0.0 - Data manipulation for stock data, replay buffers, metrics
- `openai` >= 1.0.0 - LLM API client for trading agent decisions (`backend/agents/llm/client.py`)
- `akshare` >= 1.0.0 - Chinese A-share market data fetching (`backend/data_sources/akshare_source.py`)
- `pymysql` >= 1.1.0 - MySQL database driver
- `dbutils` >= 3.0.0 - Database connection pooling (`DBUtils.PooledDB`)
- `httpx` >= 0.24.0 - Async HTTP client (LLM API fallback, data fetching)
- `requests` - Used in ETF NAV fallback fetching from Eastmoney
- `matplotlib` >= 3.7.0 - Static chart generation for analysis
- `plotly` >= 5.15.0 - Interactive visualization in `backend/analysis/visualizer.py`
- `scipy` >= 1.10.0 - Scientific computing for analysis/metrics
- `reformer-pytorch` == 1.4.4 - Reformer attention mechanism
- `scikit-learn` == 1.2.2 - ML utilities for the iTransformer module
## Configuration
- Python virtual environment (`venv/`) recommended (per `README.md`)
- Node.js environment for frontend (`node_modules/` present)
- Configuration loaded via YAML files or API parameters
- Dataclass-based config system in `backend/core/config.py`: `SystemConfig` combines `TrainingConfig`, `ModelConfig`, `EnvConfig`, `LLMConfig`, `RewardConfig`, `ReturnPredictionConfig`, `PortfolioConfig`, `PathConfig`
- `backend/requirements.txt` - Python dependencies
- `iTransformer/requirements.txt` - Separate deps for iTransformer module
- `frontend/package.json` - Node.js dependencies and scripts
- `frontend/vite.config.js` - Vite build configuration with proxy rules
- `backend/pytest.ini` - Pytest configuration
- `Makefile` - Build automation (test, lint, clean, agent workflows)
- `backend/core/db_config.py` - MySQL connection configuration via env vars
- `OPENAI_API_KEY` env var - For LLM trading agent
- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` env vars - For MySQL
- `API_RELOAD` env var - Controls FastAPI hot-reload (default "0")
- `BACKTEST_STOP_ON_SHUTDOWN` env var - Controls backtest process lifecycle (default "0")
## Platform Requirements
- Python 3.8+ with pip
- Node.js 18+ with npm
- MySQL 5.7+ or 8.0 (optional; some features work with CSV file storage)
- CUDA-capable GPU recommended for training (auto-detected in `backend/agents/ppo.py:get_device()`)
- Linux server with Python + Node.js runtime
- MySQL database for persistent state (training sessions, backtest results, LLM profiles)
- Optional: GPU for inference acceleration
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

## Naming Patterns
- Python modules: `snake_case.py` (e.g., `reward_model.py`, `price_offset_cache.py`)
- Test files: `test_<module_name>.py` (e.g., `test_buffer.py`, `test_losses.py`)
- Vue components: `PascalCase.vue` (e.g., `StatusBadge.vue`, `ChartContainer.vue`)
- Frontend utilities: `kebab-case.js` (e.g., `websocket-manager.js`, `stream-controller.js`)
- Frontend views: `PascalCase.vue` (e.g., `Dashboard.vue`, `Backtest.vue`)
- PascalCase for all classes (e.g., `PPOAgent`, `RolloutBuffer`, `PortfolioReward`)
- Abstract base classes prefixed with `Base` (e.g., `BaseBackbone`, `NetworkBase`)
- Configuration classes suffixed with `Config` (e.g., `TrainingConfig`, `ModelConfig`, `EnvConfig`, `InferenceConfig`)
- Result/data classes suffixed with `Result` (e.g., `InferenceResult`)
- `snake_case` for all functions and methods (e.g., `select_action()`, `compute_returns()`, `get_device()`)
- Private methods prefixed with `_` (e.g., `_is_stage1_active()`, `_compute_confusion_stats()`)
- Factory functions use `create_` prefix (e.g., `create_backtest_env()`, `create_env_for_range()`)
- `snake_case` for all variables (e.g., `state_dim`, `action_dim`, `buffer_size`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `TRAINING_INDICATORS`, `NON_NUMERIC_COLUMNS`, `MAX_MINI_BATCH_SIZE`)
- Private/internal: `_leading_underscore` for module-level internals (e.g., `_backend_dir`, `_MOJIBAKE_COL_MAP`)
- Use `typing` module imports for type hints (e.g., `Optional`, `List`, `Dict`, `Tuple`, `Callable`)
- Use `Literal` for restricted string options (e.g., `Literal["initial_asset", "initial_balance"]`)
- Use `TYPE_CHECKING` guard for circular import avoidance (see `backend/core/inference_helper.py`)
## Code Style
- No project-level Python formatter configuration (no black, ruff, or autopep8 config detected)
- Indentation: 4 spaces
- Line length: Not enforced but most lines stay under 120 characters
- Strings: Single quotes and double quotes both used; no strict convention
- Python: No linter configuration detected (no flake8, ruff, pylint config)
- Frontend: ESLint with `eslint-plugin-vue` (see `frontend/package.json`)
- Frontend lint command: `cd frontend && npm run lint`
- Frontend fix command: `cd frontend && npm run lint:fix`
- No Python formatter configuration (black/ruff)
- No Python linter configuration (flake8/ruff)
- No pre-commit hooks detected
- Rely on code review and developer discipline
## Import Organization
- No custom import aliases configured
- No `pyproject.toml` or `setup.cfg` for package installation
- Imports are absolute from the `backend/` directory (e.g., `from core.config import TrainingConfig`)
## Error Handling
- Functions return `None` for missing/invalid data (e.g., `ModelRegistry.get()` returns `None` instead of raising)
- `ValueError` raised for invalid arguments (e.g., in `create_backtest_env()` for invalid date ranges)
- `KeyError` / `AttributeError` not explicitly caught; relied on to surface bugs
- Try/except used sparingly, mainly for import fallbacks:
- Environment variable defaults: `os.environ.setdefault("ENABLE_JSON_STATE_FALLBACK", "true")`
- Partial weight loading handled gracefully in PPO model loading with `strict=False` and shape comparison
- Chinese-language warning messages for user-facing prints (e.g., `[PPO WARNING] mini_batch_size 过大`)
- Not used; errors propagate naturally
- `pytest.skip()` used in tests when external data is unavailable
## Logging
- Prefix-tagged console output: `print(f"[BacktestEnv] stock_data_path: {stock_data_path}")`
- Module-specific prefixes: `[PPO]`, `[PPOAgent]`, `[GPU]`, `[DEBUG]`, `[Fixture]`, `[PASS]`
- Debug diagnostics gated by one-time flags: `if not hasattr(self, '_return_pred_debug_printed'):`
- No log levels, no log files, no structured logging
- Training callback system (`TrainingCallback` class) for event-based metric emission
## Comments
- Module-level docstrings on every Python file (triple-double-quoted)
- Class-level docstrings explaining purpose and usage
- Method docstrings with Args/Returns sections using Google-style format
- Inline comments for complex algorithm steps, especially math formulas
- Section dividers using `# ========` for major blocks within methods
- Google-style with `Args:` and `Returns:` sections
- Both English and Chinese comments coexist (Chinese for domain-specific financial terms, implementation notes)
- Example from `backend/agents/buffer.py`:
- Pervasive in the codebase for financial domain explanations
- Section headers in Chinese: `# ========== Returns 归一化（解决 Critic Loss 过高问题）==========`
- Variable/method names remain English; comments provide Chinese context
## Function Design
- Typed parameters with defaults preferred
- Configuration via dataclasses rather than many individual arguments
- `Optional[T]` with `None` default for optional parameters
- `Dict[str, float]` for metrics (e.g., PPO update methods return metrics dicts)
- Tuples for multi-value returns (e.g., `(reward, components, reward_vector)`)
- `None` for optional/missing results
- `@dataclass` for structured results (e.g., `InferenceResult`)
## Module Design
- Explicit imports in `__init__.py` files (e.g., `backend/models/__init__.py` exports `LSTMResNet`, `ActorCritic`)
- No wildcard imports (`from module import *` not used)
- `__all__` not used
- `__init__.py` files serve as barrel files for packages
- Keep imports minimal and explicit
- `dataclass` pattern with defaults for all configuration (see `backend/core/config.py`)
- `TrainingConfig`, `ModelConfig`, `EnvConfig`, `SystemConfig`, `PortfolioConfig`
- Use `field(default_factory=...)` for mutable defaults like lists
- **Factory**: `ModelRegistry` for architecture lookup; `create_backtest_env()` for environment creation
- **Strategy**: `TrainingCallback` base class for training event hooks
- **Template Method**: `BaseBackbone` ABC with `forward()`, `from_config()`, `get_output_dim()`, `get_config()` abstract methods
- **Registry**: `ModelRegistry` with `@ModelRegistry.register("name")` decorator pattern
## Type Hints
- Type hints used on function signatures (arguments and return types)
- Not used on local variables
- `from typing import Optional, List, Dict, Tuple, Callable, Any` at module level
- `TYPE_CHECKING` guard for avoiding circular imports
## Frontend Conventions
- In-memory response cache with TTL
- In-flight request deduplication
- Namespace-based cache invalidation
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

## Pattern Overview
- FastAPI backend serving REST API and SSE streams; Vue 3 SPA frontend
- Training/backtest/tuning run as detached subprocesses for resilience across server restarts
- Abstract base classes for data sources and model backbones enable extension
- JSON file-based state management for training sessions with optional MySQL persistence
- Inter-Process Communication (IPC) via UDP loopback for low-latency event streaming from subprocesses to the API server
## Layers
- Purpose: Expose REST endpoints and SSE streams to the frontend
- Location: `backend/api/`
- Contains: FastAPI app definition, route handlers, Pydantic request/response models
- Depends on: All backend modules (training, backtest, validation, portfolio, prompt_tuning, data_sources)
- Used by: Frontend SPA (`frontend/src/`)
- Purpose: Coordinate domain operations (training, backtesting, validation, portfolio management, prompt tuning)
- Location: `backend/training/`, `backend/backtest/`, `backend/validation/`, `backend/portfolio/`, `backend/prompt_tuning/`
- Contains: Managers, gateways, orchestrators, session managers
- Depends on: Agents, environments, models, data sources, streaming infrastructure
- Used by: API route handlers
- Purpose: Reinforcement learning agent implementation, neural network architectures, and trading environments
- Location: `backend/agents/`, `backend/models/`, `backend/envs/`
- Contains: PPO agent, actor-critic networks, trading environments, loss functions
- Depends on: PyTorch, config, data sources
- Used by: Training/backtest/validation subprocesses
- Purpose: Fetch, cache, and preprocess stock market data
- Location: `backend/data_sources/`, `backend/core/data_manager.py`, `backend/core/state_builder.py`
- Contains: Data source adapters (AKShare), preprocessors, state builders
- Depends on: AKShare library, pandas, filesystem for CSV storage
- Used by: Environments, training processes, backtest processes
- Purpose: Real-time event transport from subprocesses to frontend
- Location: `backend/streaming/`
- Contains: Event bus, IPC (UDP loopback + file polling fallback), SSE endpoint, session registry, aggregator
- Depends on: asyncio, UDP sockets, filesystem
- Used by: All long-running processes (training, backtest, validation, portfolio, tuning)
- Purpose: Cross-cutting utilities, configuration, state space management
- Location: `backend/core/`
- Contains: Config dataclasses, state normalizer, data manager, risk metrics, uncertainty estimation, benchmark
- Depends on: numpy, pandas
- Used by: All backend modules
- Purpose: Web UI for interacting with the RL finance system
- Location: `frontend/src/`
- Contains: Vue 3 components, views, API client, streaming client, router
- Depends on: Vue 3, Element Plus, ECharts, axios, native EventSource (SSE)
- Used by: End users via browser
## Data Flow
- Training sessions: JSON files in `backend/training_state/` with atomic writes
- Backtest sessions: JSON files in `backend/backtest_state/`
- Portfolio sessions: JSON files in `backend/portfolio_state/`
- Tuning sessions: JSON files in `backend/tuning_state/`
- Optional MySQL database via `backend/core/db_config.py` for persistent state
## Key Abstractions
- Purpose: Unified interface for stock data providers
- Examples: `backend/data_sources/akshare_source.py`
- Pattern: Abstract base class with methods `fetch_stock_data()`, `list_available_stocks()`, `search_stocks()`
- Purpose: Common interface for neural network architectures
- Examples: `backend/models/lstm_resnet.py` (LSTMResNet), `backend/models/itransformer.py` (iTransformer)
- Pattern: ABC with `forward()`, `from_config()`, `get_output_dim()`, `get_config()`
- Purpose: Policy and value network implementations
- Examples: `ActorCritic` (discrete), `ContinuousActorCritic` (continuous action space)
- Pattern: Composite networks using pluggable backbone (LSTM-ResNet or iTransformer)
- Purpose: Gym-style environments for RL training and simulation
- Examples: `SingleStockDayEnv` (single stock), `PortfolioEnv` (multi-stock portfolio)
- Pattern: Custom env classes with `reset()`, `step()`, reward computation, state construction
- Purpose: Lifecycle management for long-running subprocess-based sessions
- Examples: `backend/training/trainer.py` (TrainingManager), `backend/backtest/manager.py` (BacktestProcessManager), `backend/prompt_tuning/session_manager.py`
- Pattern: Singleton managers that spawn, track, and recover subprocess sessions
- Purpose: Real-time event transport from child processes to HTTP clients
- Components: `EventBus` (pub/sub + ring buffer), `IPC` (UDP loopback transport), `SSEEndpoint` (HTTP streaming), `SessionRegistry` (connection tracking), `Aggregator` (batched metrics)
- Pattern: Publish-subscribe with ordered event replay support
## Entry Points
- Location: `backend/api/main.py`
- Triggers: `uvicorn api.main:app --reload --port 8000` or `python -m backend.api.main`
- Responsibilities: Creates FastAPI app, registers routers, manages lifespan (startup/shutdown recovery)
- Location: `backend/train_process.py`
- Triggers: Spawned by TrainingManager via `subprocess.Popen`
- Responsibilities: Runs PPO training loop, emits progress events via IPC
- Location: `backend/backtest_process.py`
- Triggers: Spawned by BacktestProcessManager
- Responsibilities: Loads model, simulates trading, emits progress/results
- Location: `backend/portfolio_train_process.py`
- Triggers: Spawned by portfolio trainer
- Responsibilities: Multi-stock portfolio RL training
- Location: `backend/tune_process.py`
- Triggers: Spawned by prompt tuning session manager
- Responsibilities: Runs prompt optimization with judge evaluation
- Location: `backend/validation_process.py`
- Triggers: Spawned by validation route handlers
- Responsibilities: Model prediction validation, LLM agent validation
- Location: `frontend/vite.config.js`, `frontend/src/main.js`
- Triggers: `npm run dev`
- Responsibilities: Serves Vue 3 SPA with HMR
## Error Handling
- Subprocess failures are isolated; API server remains healthy
- Training/backtest state written atomically to JSON files (`backend/training/state_io.py`)
- Server startup recovers orphaned running sessions via `on_server_startup()` in lifespan handler
- SSE clients auto-reconnect with exponential backoff and event replay via `Last-Event-ID`
- Lock files prevent concurrent writes to state files (`verify_lock_fix.py`)
- Partial weight loading with warnings when model architecture changes between checkpoint and current config
## Cross-Cutting Concerns
<!-- GSD:architecture-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd:quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd:debug` for investigation and bug fixing
- `/gsd:execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd:profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
