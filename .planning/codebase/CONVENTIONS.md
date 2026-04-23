# Coding Conventions

**Analysis Date:** 2026-04-23

## Naming Patterns

**Files:**
- Python modules: `snake_case.py` (e.g., `reward_model.py`, `price_offset_cache.py`)
- Test files: `test_<module_name>.py` (e.g., `test_buffer.py`, `test_losses.py`)
- Vue components: `PascalCase.vue` (e.g., `StatusBadge.vue`, `ChartContainer.vue`)
- Frontend utilities: `kebab-case.js` (e.g., `websocket-manager.js`, `stream-controller.js`)
- Frontend views: `PascalCase.vue` (e.g., `Dashboard.vue`, `Backtest.vue`)

**Classes:**
- PascalCase for all classes (e.g., `PPOAgent`, `RolloutBuffer`, `PortfolioReward`)
- Abstract base classes prefixed with `Base` (e.g., `BaseBackbone`, `NetworkBase`)
- Configuration classes suffixed with `Config` (e.g., `TrainingConfig`, `ModelConfig`, `EnvConfig`, `InferenceConfig`)
- Result/data classes suffixed with `Result` (e.g., `InferenceResult`)

**Functions:**
- `snake_case` for all functions and methods (e.g., `select_action()`, `compute_returns()`, `get_device()`)
- Private methods prefixed with `_` (e.g., `_is_stage1_active()`, `_compute_confusion_stats()`)
- Factory functions use `create_` prefix (e.g., `create_backtest_env()`, `create_env_for_range()`)

**Variables:**
- `snake_case` for all variables (e.g., `state_dim`, `action_dim`, `buffer_size`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `TRAINING_INDICATORS`, `NON_NUMERIC_COLUMNS`, `MAX_MINI_BATCH_SIZE`)
- Private/internal: `_leading_underscore` for module-level internals (e.g., `_backend_dir`, `_MOJIBAKE_COL_MAP`)

**Types:**
- Use `typing` module imports for type hints (e.g., `Optional`, `List`, `Dict`, `Tuple`, `Callable`)
- Use `Literal` for restricted string options (e.g., `Literal["initial_asset", "initial_balance"]`)
- Use `TYPE_CHECKING` guard for circular import avoidance (see `backend/core/inference_helper.py`)

## Code Style

**Formatting:**
- No project-level Python formatter configuration (no black, ruff, or autopep8 config detected)
- Indentation: 4 spaces
- Line length: Not enforced but most lines stay under 120 characters
- Strings: Single quotes and double quotes both used; no strict convention

**Linting:**
- Python: No linter configuration detected (no flake8, ruff, pylint config)
- Frontend: ESLint with `eslint-plugin-vue` (see `frontend/package.json`)
- Frontend lint command: `cd frontend && npm run lint`
- Frontend fix command: `cd frontend && npm run lint:fix`

**Missing Tooling:**
- No Python formatter configuration (black/ruff)
- No Python linter configuration (flake8/ruff)
- No pre-commit hooks detected
- Rely on code review and developer discipline

## Import Organization

**Order (observed pattern in backend Python):**
1. Standard library (`os`, `sys`, `typing`, `datetime`)
2. Blank line
3. Third-party libraries (`torch`, `numpy`, `pandas`, `pytest`)
4. Blank line
5. Local application imports (`from core.config import ...`, `from agents.buffer import ...`)

**Path manipulation pattern:**
Most source files use `sys.path.insert(0, ...)` at module level to ensure imports resolve. Example from `backend/agents/ppo.py`:
```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```
Tests use a similar pattern. The global `conftest.py` (`backend/tests/conftest.py`) handles path setup via `pytest_configure`, but individual test files also include redundant `sys.path` manipulation.

**Path Aliases:**
- No custom import aliases configured
- No `pyproject.toml` or `setup.cfg` for package installation
- Imports are absolute from the `backend/` directory (e.g., `from core.config import TrainingConfig`)

## Error Handling

**Patterns:**
- Functions return `None` for missing/invalid data (e.g., `ModelRegistry.get()` returns `None` instead of raising)
- `ValueError` raised for invalid arguments (e.g., in `create_backtest_env()` for invalid date ranges)
- `KeyError` / `AttributeError` not explicitly caught; relied on to surface bugs
- Try/except used sparingly, mainly for import fallbacks:
  ```python
  try:
      from sklearn.preprocessing import MinMaxScaler, StandardScaler
  except ImportError:
      MinMaxScaler = None
      StandardScaler = None
  ```
- Environment variable defaults: `os.environ.setdefault("ENABLE_JSON_STATE_FALLBACK", "true")`
- Partial weight loading handled gracefully in PPO model loading with `strict=False` and shape comparison
- Chinese-language warning messages for user-facing prints (e.g., `[PPO WARNING] mini_batch_size 过大`)

**Exception-based control flow:**
- Not used; errors propagate naturally
- `pytest.skip()` used in tests when external data is unavailable

## Logging

**Framework:** `print()` statements (no structured logging library)

**Patterns:**
- Prefix-tagged console output: `print(f"[BacktestEnv] stock_data_path: {stock_data_path}")`
- Module-specific prefixes: `[PPO]`, `[PPOAgent]`, `[GPU]`, `[DEBUG]`, `[Fixture]`, `[PASS]`
- Debug diagnostics gated by one-time flags: `if not hasattr(self, '_return_pred_debug_printed'):`
- No log levels, no log files, no structured logging
- Training callback system (`TrainingCallback` class) for event-based metric emission

## Comments

**When to Comment:**
- Module-level docstrings on every Python file (triple-double-quoted)
- Class-level docstrings explaining purpose and usage
- Method docstrings with Args/Returns sections using Google-style format
- Inline comments for complex algorithm steps, especially math formulas
- Section dividers using `# ========` for major blocks within methods

**Docstrings:**
- Google-style with `Args:` and `Returns:` sections
- Both English and Chinese comments coexist (Chinese for domain-specific financial terms, implementation notes)
- Example from `backend/agents/buffer.py`:
  ```python
  def add(self, state, action, logprob, reward, state_value, is_terminal,
          reward_components=None, return_targets=None, return_masks=None) -> None:
      """
      Add a transition to the buffer.

      Args:
          state: Current state
          action: Action taken
          ...
      """
  ```

**Chinese comments:**
- Pervasive in the codebase for financial domain explanations
- Section headers in Chinese: `# ========== Returns 归一化（解决 Critic Loss 过高问题）==========`
- Variable/method names remain English; comments provide Chinese context

## Function Design

**Size:** Functions range from short helpers (5-15 lines) to long methods (100+ lines). The `PPOAgent.update_large_buffer()` method exceeds 250 lines, which is a known pattern in the RL training code.

**Parameters:**
- Typed parameters with defaults preferred
- Configuration via dataclasses rather than many individual arguments
- `Optional[T]` with `None` default for optional parameters

**Return Values:**
- `Dict[str, float]` for metrics (e.g., PPO update methods return metrics dicts)
- Tuples for multi-value returns (e.g., `(reward, components, reward_vector)`)
- `None` for optional/missing results
- `@dataclass` for structured results (e.g., `InferenceResult`)

## Module Design

**Exports:**
- Explicit imports in `__init__.py` files (e.g., `backend/models/__init__.py` exports `LSTMResNet`, `ActorCritic`)
- No wildcard imports (`from module import *` not used)
- `__all__` not used

**Barrel Files:**
- `__init__.py` files serve as barrel files for packages
- Keep imports minimal and explicit

**Configuration via dataclasses:**
- `dataclass` pattern with defaults for all configuration (see `backend/core/config.py`)
- `TrainingConfig`, `ModelConfig`, `EnvConfig`, `SystemConfig`, `PortfolioConfig`
- Use `field(default_factory=...)` for mutable defaults like lists

**Design Patterns:**
- **Factory**: `ModelRegistry` for architecture lookup; `create_backtest_env()` for environment creation
- **Strategy**: `TrainingCallback` base class for training event hooks
- **Template Method**: `BaseBackbone` ABC with `forward()`, `from_config()`, `get_output_dim()`, `get_config()` abstract methods
- **Registry**: `ModelRegistry` with `@ModelRegistry.register("name")` decorator pattern

## Type Hints

**Usage:**
- Type hints used on function signatures (arguments and return types)
- Not used on local variables
- `from typing import Optional, List, Dict, Tuple, Callable, Any` at module level
- `TYPE_CHECKING` guard for avoiding circular imports

## Frontend Conventions

**Framework:** Vue 3 with Composition API (detected from `.vue` files)

**State Management:** No Vuex/Pinia detected; local component state and prop drilling

**HTTP Client:** Axios with custom API layer (`frontend/src/api/index.js`) featuring:
- In-memory response cache with TTL
- In-flight request deduplication
- Namespace-based cache invalidation

**Styling:** Element Plus component library with custom SCSS

**Build:** Vite with `@vitejs/plugin-vue`

---

*Convention analysis: 2026-04-23*
