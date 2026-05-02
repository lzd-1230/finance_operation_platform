# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Agent Teams Workflow

This project uses Agent Teams for complex debugging and feature implementation. When encountering issues affecting frontend, backend, algorithm, or testing simultaneously:

### Team Structure

| Agent | Focus Area | Key Files |
|-------|-----------|-----------|
| **Frontend Agent** | Vue.js UI, API integration, WebSocket handling | `frontend/src/views/*.vue`, `frontend/src/api/` |
| **Backend Agent** | FastAPI routes, WebSocket gateway, state management | `backend/api/routes/*.py`, `backend/training/gateway.py` |
| **Algorithm Agent** | RL training, environment, reward functions, neural networks | `backend/train_process.py`, `backend/envs/`, `backend/agents/`, `backend/models/` |
| **Testing Agent** | Unit tests, integration tests, validation scripts | `backend/tests/` |

### Team Workflow

1. **Problem Analysis Phase**: Use Explore agent to understand the codebase
2. **Parallel Investigation**: Spawn specialized agents for each affected area
3. **Solution Design**: Create plan in `docs/plan/` (Chinese)
4. **Implementation**: Each agent works on their area
5. **Verification**: Run tests to verify fixes

### Debugging Commands

```bash
# Verify backend fixes
cd backend
python -m pytest tests/training/test_stage1_metrics_fix.py -v

# Verify frontend compiles
cd frontend && npm run build

# Full verification
pytest --cov=. -x
```

## Project Overview

A production-grade reinforcement learning stock trading system using PPO (Proximal Policy Optimization) for Chinese A-share market. Features real-time training visualization, backtesting, multi-stock training with episode rotation, LLM agent trading, and advanced RL techniques (MHV, return prediction, uncertainty-aware actions).

## Common Commands

### Backend
```bash
# Run API server (from project root)
cd backend && uvicorn api.main:app --reload --port 8000

# Or directly
python -m backend.api.main

# Install dependencies
pip install -r backend/requirements.txt
```

### Frontend
```bash
cd frontend
npm install      # First time setup
npm run dev      # Development server (port 5000)
npm run build    # Production build
npm run preview  # Preview production build
```

### Testing
```bash
# Run all tests (from backend directory)
pytest

# Run specific test module
pytest tests/training/reward/test_annualized_return.py

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test patterns
pytest tests/training/ -k "reward"
pytest tests/llm/

# Run verification tests for recent fixes
pytest tests/training/test_stage1_metrics_fix.py -v
```

### API Documentation
- Swagger UI: http://localhost:8000/api/docs
- ReDoc: http://localhost:8000/api/redoc

## Architecture

### Data Flow
```
[AKShare] → [DataPreprocessor] → [CSV Storage] → [SingleStockDayEnv] → [PPOAgent] → [Model Checkpoints]
                                                         ↑
[Vue Frontend] ←—HTTP/WebSocket—→ [FastAPI Backend] ←————┘
                         ↓
                   [LLMAgent] → [OpenAI API]
```

### Key Subsystems

1. **Training System**: Runs as subprocess (`train_process.py`) that survives server restarts. State persisted in `backend/training_state/` as JSON files. WebSocket pushes real-time updates to frontend. Supports PPO-LBM (Large Buffer Mode), PER (Prioritized Experience Replay), and GAE.

2. **Environment** (`envs/stock_day_env.py`): Gymnasium-compatible with continuous action space [-1, 1]. Supports multi-stock training via episode-level rotation. Composite reward function with 5 components (annualized return, downside risk, differential return, Treynor ratio, transaction cost). Features MHV (Multi-Head Value) mechanism and uncertainty-aware action adjustment.

3. **State Normalization** (`core/state_space.py`): Centralized scaling constants ensure consistent state representation across training, backtesting, and prediction. Uses fixed scaling constants instead of MinMaxScaler to avoid train/inference inconsistency.

4. **Neural Networks**: Two backbone options - LSTM-ResNet (default) and iTransformer. Both feed into Actor-Critic networks with optional return prediction auxiliary task. Actor outputs Gaussian policy, Critic uses multi-head value estimation.

5. **Data Pipeline**: AKShare fetches Chinese A-share data → `DataPreprocessor` adds technical indicators (MACD, Bollinger, RSI-30, CCI-30, DX-30, SMA-30/60/120, KDJ, ATR) → CSV storage in `database/`. Price offset caching handles negative prices from forward adjustment.

6. **LLM Agent** (`agents/llm_agent.py`): GPT-4o-mini based trading agent with streaming reasoning output. Uses quantitative trend sniper role with structured market state definitions and decision rules. Provides interpretable baseline strategy.

7. **Testing Suite**: Comprehensive pytest-based tests in `backend/tests/` covering reward functions, state consistency, MHV mechanism, return prediction, LLM backtest, and inference.

### Directory Layout

| Directory | Purpose |
|-----------|---------|
| `backend/api/routes/` | FastAPI endpoints (data, training, backtest, models, validation, llm_config) |
| `backend/agents/` | PPO agent, rollout buffer, priority buffer, LLM agent |
| `backend/agents/llm/` | LLM client, prompt builder |
| `backend/envs/` | Trading environment with reward function and MHV |
| `backend/models/` | Neural network architectures (LSTM-ResNet, iTransformer, Actor-Critic) |
| `backend/core/` | Configuration dataclasses, state normalization, uncertainty, price offset cache |
| `backend/training/` | Training manager, callbacks, reward machine |
| `backend/backtest/` | Backtest session manager, state manager, LLM data saver |
| `backend/training_state/` | JSON files for training session persistence |
| `backend/backtest_state/` | JSON files for backtest session persistence |
| `backend/tests/` | pytest test suite |
| `frontend/src/views/` | Vue page components (Dashboard, Training, Backtest, etc.) |
| `database/stockData/` | CSV data storage (raw stock data) |
| `model/` | Saved model checkpoints |

### Configuration

All configuration via dataclasses in `backend/core/config.py`:
- `SystemConfig` (root) contains `TrainingConfig`, `ModelConfig`, `EnvConfig`, `PathConfig`, `RewardConfig`, `LLMConfig`, `ReturnPredictionConfig`
- Frontend sends config via training API, converted to `SystemConfig` for training subprocess
- Supports YAML serialization: `config.to_yaml(path)` and `SystemConfig.from_yaml(path)`

### Frontend-Backend Communication

- REST API via Axios (`frontend/src/api/index.js`)
- WebSocket for real-time training progress (`ws://localhost:8000/api/training/ws/{session_id}`)
- WebSocket for real-time backtest progress (`ws://localhost:8000/api/backtest/ws/{session_id}`)
- Vite proxies `/api` → `localhost:8000`, `/ws` for WebSocket

## Key Implementation Details

### Multi-Stock Training
Set `stock_list` in `EnvConfig` with `[(code, dataset), ...]`. Environment randomly selects stock each episode.

### Dataset Types
- `raw`: Use all data (100%)
- `train`: Use first 80% of data
- `test`: Use last 20% of data with automatic history buffer from train portion (preserves `seq_length` days from end of train portion)

### Action Space
Continuous actions in [-1, 1] where negative=sell, positive=buy, magnitude=percentage of max position.

### Technical Indicators
Added dynamically: MACD, Bollinger Bands (U/M/L), RSI-30, CCI-30, DX-30, SMA-30/60/120, KDJ, ATR.

### Advanced RL Features

#### MHV (Multi-Head Value) Mechanism
Based on NeurIPS 2020 paper "Towards Playing Full MOBA Games with Deep Reinforcement Learning". Decomposes value estimation into 5 specialized heads:
- Head 0 (Return): Annualized return + terminal reward, weight=1.0
- Head 1 (Risk): -(downside penalty + drawdown penalty), weight=0.5
- Head 2 (Alpha): Differential return vs buy & hold, weight=5.0
- Head 3 (Efficiency): Treynor ratio, weight=0.3
- Head 4 (Cost): Transaction penalty, weight=1.0

Enabled by default (`use_mhv=True`). Reduces value estimation variance and improves training stability.

#### Return Prediction Auxiliary Task
Multi-task learning that predicts future log returns at horizons (1, 5, 10 days). Uses dynamic weight scheduling:
- Initial weight: 0.5 (dominates early training)
- Final weight: 0.01 (fades out in later training)
- Helps learn better state representations

Configuration:
```python
return_prediction=ReturnPredictionConfig(
    enabled=True,
    horizons=(1, 5, 10),
    loss_weight_initial=0.5,
    loss_weight_final=0.01
)
```

#### Uncertainty-Aware Action Adjustment
Estimates decision uncertainty through input perturbation:
```python
# Generate perturbed states (±1-2% on features)
# Measure action variance
# Shrink action based on uncertainty
adjusted_action = action * (1 - shrink_factor * uncertainty)
```

Configuration in `EnvConfig`:
- `uncertainty_enabled=True`
- `uncertainty_perturbation_ratio=0.01` (±1% perturbation)
- `uncertainty_shrink_factor=1.5`
- `uncertainty_num_perturbations=10`

#### PPO-LBM (Large Buffer Mode)
Based on ICML 2022 paper. Uses larger experience buffer (2048-5000) with mini-batch updates:
```python
large_buffer_mode=True
buffer_size=2048
mini_batch_size=64
use_gae=True
gae_lambda=0.95
```

#### Prioritized Experience Replay (PER)
Prioritizes important transitions for more efficient learning:
```python
use_per=True
per_capacity=10000
per_alpha=0.6  # Priority exponent
per_beta=0.4   # IS weight exponent
```

### Reward Function
5-component composite reward based on Risk-Aware RL:
```
reward = w1*R_ann - w2*σ_down + w3*D_ret + w4*T_ry - cost - drawdown

Where:
R_ann = Annualized return (clamped to ±10%)
σ_down = Downside risk (penalty for negative returns)
D_ret = Differential return vs buy & hold
T_ry = Treynor ratio (return / beta)
cost = Transaction cost penalty
drawdown = Drawdown penalty
```

Weights configured in `RewardConfig`:
- `weight_return=1.0`
- `weight_downside=0.1`
- `weight_differential=1.5`
- `weight_treynor=0.5`

### Price Offset Handling
Handles negative prices from forward adjustment (前复权):
- Calculates price offset: `abs(min_price) + 0.01`
- Caches offset in `database/price_offset_cache/`
- Ensures all normalized prices >= 0
- Applied consistently across training, backtesting, inference

## LLM Agent Backtesting

### Architecture
```
[LLMAgent] → [LLMClient] → [OpenAI-compatible API]
                ↓
         [PromptBuilder] → Structured prompts with market data
                ↓
         [Streaming] → Real-time reasoning display via WebSocket
```

### Key Files
- `backend/agents/llm_agent.py`: LLM agent implementation with `select_action_streaming()` for real-time output
- `backend/agents/llm/client.py`: Streaming LLM client with cancellation support
- `backend/agents/llm/prompt_builder.py`: Builds prompts with account state and market data
- `backend/backtest/session.py`: `BacktestSession` with LLM-specific fields (`first_prompt`, `action_records`, `streaming_chunks`)
- `backend/backtest/state_manager.py`: Saves session state to `backend/backtest_state/`

### LLM Prompt Design
Uses **Quantitative Trend Sniper** role with:

**Market States:**
- State A: Bullish Breakout (主升浪突破)
- State B: Golden Pit / Pullback (黄金坑/良性回调)
- State C: Bearish Breakdown (趋势破位)
- State D: Choppy/Noise (震荡/噪音)
- State E: Trend Continuation (趋势延续)
- State F: Overbought Consolidation (超买整理)

**Execution Logic:**
- Offense: Buy signals (0.3 to 1.0)
- Defense: Sell signals (-0.5 to -1.0)
- Wait: Hold position (0.0)

**Output Format:**
```json
{
  "action": float,  // -1.0 to 1.0
  "reasoning": "string"
}
```

### Logging Flow (Critical for Step Grouping)
LLM logs are sent via `_log_callback` with `step_id` for frontend step grouping:
```python
# llm_agent.py - All _log calls pass step_id explicitly
self._log("input", content, self.total_steps)
self._log("streaming", chunk, self.total_steps)
self._log("action", content, self.total_steps)
```

Frontend groups logs by `step_id` (not `data.current_step`) to handle timing issues where logs arrive before progress update.

### LLM-Specific Session Fields
```python
@dataclass
class BacktestSession:
    first_prompt: Optional[str] = None      # First complete prompt
    action_records: List[Dict]              # Per-step action info
    streaming_chunks: List[Dict]            # Real-time reasoning stream
    debug_logs: List[Dict]                  # All logs
```

### API Endpoints
- `POST /api/backtest/start`: Start async backtest (PPO or LLM), returns `session_id`
- `WS /api/backtest/ws/{session_id}`: WebSocket for real-time progress, logs, streaming
- `GET /api/backtest/running`: List running backtests for recovery
- `GET/POST /api/llm/config`: LLM configuration management

### Frontend LLM Debug Display
`frontend/src/views/Backtest.vue`:
- Groups logs by `step.stepId` using log's own `step_id`
- Auto-expands new steps
- First step input has no `max-height` limit for full display
- Streaming chunks accumulate in real-time

## Testing

### Test Structure
```
backend/tests/
├── conftest.py                    # pytest fixtures
├── pytest.ini                     # pytest configuration
├── training/                      # Training system tests
│   ├── reward/                    # Reward function tests
│   ├── agent/                     # Agent tests
│   └── env/                       # Environment tests
├── backtest/                      # Backtest system tests
├── inference/                     # Inference tests
├── llm/                          # LLM agent tests
└── data_sources/                 # Data source tests
```

### Key Test Coverage
| Test Module | Coverage |
|-------------|----------|
| **Reward Functions** | Annualized return, downside risk, differential return, counterfactual, price offset, uncertainty |
| **State Consistency** | Training/backtest/inference state normalization consistency |
| **MHV Mechanism** | Multi-head value estimation and loss calculation |
| **Return Prediction** | Auxiliary task forward pass and loss |
| **LLM Backtest** | Prompt building, streaming output, session recovery |
| **Backtest** | Date indexing, inference consistency, state dimensions |
| **Inference** | Weight loading, result serialization |

### Running Tests
```bash
# From backend directory
pytest                           # All tests
pytest tests/training/reward/    # Reward tests only
pytest tests/llm/               # LLM tests only
pytest -k "mhv"                 # Tests matching keyword
pytest -v --tb=short            # Verbose with short traceback

# WebSocket and metrics update fixes verification
pytest tests/training/test_stage1_metrics_fix.py -v
```

## API Endpoints Summary

| Endpoint | Method | Function |
|----------|--------|----------|
| `/api/data/search` | GET | Search stocks |
| `/api/data/download` | POST | Download stock data |
| `/api/data/split` | POST | Split train/test dataset |
| `/api/training/start` | POST | Start training |
| `/api/training/{id}/stop` | POST | Stop training |
| `/api/training/{id}/status` | GET | Get training status |
| `/api/training/sessions` | GET | List all training sessions |
| `/api/backtest/start` | POST | Start backtest (PPO/LLM) |
| `/api/backtest/ws/{id}` | WebSocket | Backtest real-time progress |
| `/api/backtest/running` | GET | List running backtests |
| `/api/models/list` | GET | List saved models |
| `/api/models/copy` | POST | Copy model |
| `/api/validation/predict` | POST | Model inference prediction |
| `/api/llm/config` | GET/POST | LLM configuration |

## Rules
- 将修复计划放在 `docs/plan`，将发现问题的分析放在 `docs/debug` 下面，尽量用中文
- 关键功能实现后需要写单元测试脚本
- 复杂问题使用Agent Teams并行处理：Frontend/Backend/Algorithm/Testing
- 修复后运行 `pytest tests/training/test_stage1_metrics_fix.py -v` 验证WebSocket和状态同步修复
