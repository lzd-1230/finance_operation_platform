# Technology Stack

**Analysis Date:** 2026-04-23

## Languages

**Primary:**
- Python 3 - Backend API, RL training, data processing, LLM agent logic
- JavaScript (ES Modules) - Frontend Vue 3 SPA

**Secondary:**
- Shell (Bash) - Build scripts, automation (`Makefile`, `scripts/*.sh`)
- YAML - Configuration (`model_capabilities.yaml`, training configs via `core/config.py`)
- Vue SFC (`.vue`) - Frontend component templates with `<script>` and `<style>`

## Runtime

**Environment:**
- Python 3.x (version not pinned; uses `python3` on Linux, `python` on Windows per `Makefile`)
- Node.js (version not pinned; required for Vite 5.x which needs Node 18+)

**Package Manager:**
- Backend: `pip` (no lockfile; dependencies in `backend/requirements.txt`)
- Frontend: `npm` (lockfile present at `frontend/package-lock.json`)
- iTransformer module: `pip` (separate `iTransformer/requirements.txt`)

## Frameworks

**Core:**
- FastAPI >= 0.100.0 - REST API backend, serving at `backend/api/main.py`
- Vue 3.4+ - Frontend SPA framework
- PyTorch >= 2.0.0 - Deep learning / RL model training and inference

**Frontend:**
- Vite 5.x - Build tool and dev server
- Element Plus 2.4+ - UI component library
- ECharts 5.4+ / vue-echarts 6.6+ - Data visualization charts
- Vue Router 4.2+ - Client-side routing
- Axios 1.6+ - HTTP client for API calls
- Sass - CSS preprocessor

**ML / RL:**
- Gymnasium >= 0.28.0 - RL environment interface
- stable-baselines3 >= 2.0.0 - RL algorithms (referenced in requirements but PPO is custom-implemented)

**Testing:**
- pytest - Backend test runner (config: `backend/pytest.ini`)
- Vitest 4.x - Frontend unit testing
- @vue/test-utils 2.4+ - Vue component testing
- happy-dom - DOM environment for tests

**Build/Dev:**
- Uvicorn >= 0.22.0 - ASGI server for FastAPI
- ESLint 8.x + eslint-plugin-vue - Frontend linting
- Vite plugin-vue 5.x - Vue SFC compilation

## Key Dependencies

**Critical:**
- `torch` >= 2.0.0 - Core ML framework; powers all neural network models (Actor-Critic, LSTM-ResNet, iTransformer)
- `fastapi` >= 0.100.0 + `uvicorn` - Backend API serving all frontend interactions
- `pydantic` >= 2.0.0 - Request/response validation in FastAPI routes
- `numpy` >= 1.23.0 + `pandas` >= 2.0.0 - Data manipulation for stock data, replay buffers, metrics
- `openai` >= 1.0.0 - LLM API client for trading agent decisions (`backend/agents/llm/client.py`)
- `akshare` >= 1.0.0 - Chinese A-share market data fetching (`backend/data_sources/akshare_source.py`)

**Infrastructure:**
- `pymysql` >= 1.1.0 - MySQL database driver
- `dbutils` >= 3.0.0 - Database connection pooling (`DBUtils.PooledDB`)
- `httpx` >= 0.24.0 - Async HTTP client (LLM API fallback, data fetching)
- `requests` - Used in ETF NAV fallback fetching from Eastmoney

**Visualization:**
- `matplotlib` >= 3.7.0 - Static chart generation for analysis
- `plotly` >= 5.15.0 - Interactive visualization in `backend/analysis/visualizer.py`
- `scipy` >= 1.10.0 - Scientific computing for analysis/metrics

**iTransformer submodule:**
- `reformer-pytorch` == 1.4.4 - Reformer attention mechanism
- `scikit-learn` == 1.2.2 - ML utilities for the iTransformer module

## Configuration

**Environment:**
- Python virtual environment (`venv/`) recommended (per `README.md`)
- Node.js environment for frontend (`node_modules/` present)
- Configuration loaded via YAML files or API parameters
- Dataclass-based config system in `backend/core/config.py`: `SystemConfig` combines `TrainingConfig`, `ModelConfig`, `EnvConfig`, `LLMConfig`, `RewardConfig`, `ReturnPredictionConfig`, `PortfolioConfig`, `PathConfig`

**Build:**
- `backend/requirements.txt` - Python dependencies
- `iTransformer/requirements.txt` - Separate deps for iTransformer module
- `frontend/package.json` - Node.js dependencies and scripts
- `frontend/vite.config.js` - Vite build configuration with proxy rules
- `backend/pytest.ini` - Pytest configuration
- `Makefile` - Build automation (test, lint, clean, agent workflows)
- `backend/core/db_config.py` - MySQL connection configuration via env vars

**Key configs required:**
- `OPENAI_API_KEY` env var - For LLM trading agent
- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` env vars - For MySQL
- `API_RELOAD` env var - Controls FastAPI hot-reload (default "0")
- `BACKTEST_STOP_ON_SHUTDOWN` env var - Controls backtest process lifecycle (default "0")

## Platform Requirements

**Development:**
- Python 3.8+ with pip
- Node.js 18+ with npm
- MySQL 5.7+ or 8.0 (optional; some features work with CSV file storage)
- CUDA-capable GPU recommended for training (auto-detected in `backend/agents/ppo.py:get_device()`)

**Production:**
- Linux server with Python + Node.js runtime
- MySQL database for persistent state (training sessions, backtest results, LLM profiles)
- Optional: GPU for inference acceleration

---

*Stack analysis: 2026-04-23*
