# Testing Patterns

**Analysis Date:** 2026-04-23

## Test Framework

**Runner:**
- pytest (version not pinned, no `pyproject.toml`)
- Config: `backend/pytest.ini`
- asyncio_mode = auto (configured for async test support)

**Assertion Library:**
- pytest assertions (bare `assert` statements)
- No assertion helper libraries (no `assertpy`, `expects`, etc.)

**Run Commands:**
```bash
cd backend && pytest tests/ -v                   # Run all tests
cd backend && pytest tests/training/ -v          # Run unit tests only
cd backend && pytest tests/integration/ -v       # Run integration tests only
make test                                        # Via Makefile (runs backend tests)
make test-unit                                   # Via Makefile (runs training tests)
make test-integration                            # Via Makefile (runs integration tests)
cd frontend && npm test                          # Run frontend tests (vitest)
```

**Markers:**
- `slow` - marks slow tests (deselect with `-m "not slow"`)
- `integration` - marks integration tests

## Test File Organization

**Location:**
- Backend tests: `backend/tests/` directory (separate from source)
- Frontend tests: Not detected in `frontend/src/` (vitest configured but no test files found)

**Naming:**
- Test files: `test_<module_or_feature>.py`
- Test classes: `Test<Feature>` (e.g., `TestRolloutBuffer`, `TestDateToIndexConversion`)
- Test functions: `test_<behavior>` (e.g., `test_init_basic_buffer`, `test_reward_calculation`)

**Structure:**
```
backend/tests/
├── conftest.py                    # Global fixtures and path setup
├── agents/
│   └── test_buffer.py
├── backtest/
│   ├── test_date_index.py
│   ├── test_state_dim_fix.py
│   ├── test_cancel_mechanism.py
│   ├── test_session_persistence.py
│   └── ...
├── backend/
│   ├── test_seq_length.py
│   └── test_session_api.py
├── data_sources/
│   ├── test_indicators.py
│   ├── test_akshare_index.py
│   └── test_etf.py
├── envs/
│   ├── test_gap_feature.py
│   └── test_continuous_action_filter.py
├── inference/
│   ├── test_weight_loading.py
│   └── test_inference_result_serialization.py
├── llm/
│   ├── test_market_overview.py
│   ├── test_llm_backtest.py
│   ├── test_prompt_builder.py
│   └── ...
├── models/
│   └── test_losses.py
├── portfolio/
│   ├── test_smoke.py
│   ├── test_reward.py
│   ├── test_networks.py
│   ├── test_e2e.py
│   └── ...
├── prompt_tuning/
│   ├── test_scoring.py
│   ├── test_judge_config_fix.py
│   └── ...
├── training/
│   ├── env/
│   ├── reward/
│   │   ├── test_downside_risk.py
│   │   ├── test_price_offset.py
│   │   ├── test_differential_return.py
│   │   └── ...
│   ├── agent/
│   ├── test_stage1_metrics_fix.py
│   └── test_stage1_supervised_pool.py
└── validation/
    ├── test_validation_reuse_backtest.py
    ├── test_validation_utils.py
    └── ...
```

## Test Configuration

**pytest.ini** (`backend/pytest.ini`):
```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short
filterwarnings =
    ignore::DeprecationWarning
    ignore::UserWarning
asyncio_mode = auto
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    integration: marks tests as integration tests
```

**conftest.py** (`backend/tests/conftest.py`):
- Sets `ENABLE_JSON_STATE_FALLBACK=true` environment variable for test isolation
- Configures `sys.path` to include `backend/` and project root via `pytest_configure`
- Provides shared fixtures: `project_root`, `backend_dir_fixture`, `sample_stock_data`, `mock_price_data`, `realistic_stock_data`, `env_with_realistic_data`

## Test Structure

**Suite Organization:**
```python
class TestRolloutBuffer:
    """Tests for RolloutBuffer class."""

    def test_init_basic_buffer(self):
        """Test basic buffer initialization."""
        buffer = RolloutBuffer()
        assert buffer.num_reward_components == 0
        assert len(buffer.states) == 0

    def test_add_single_transition(self):
        """Test adding a single transition."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")
        state = torch.randn(10, 32).to(device)
        action = torch.randn(1).to(device)
        # ...
        buffer.add(state, action, logprob, reward, state_value, is_terminal)
        assert len(buffer) == 1
```

**Patterns:**
- Setup: Inline object creation within each test (no factory pattern)
- Teardown: Not needed; tests create fresh instances per test method
- Assertion: Bare `assert` with descriptive error messages for complex checks:
  ```python
  assert reward_vector.shape == (5,), "reward_vector should have 5 elements (MHV)"
  ```

## Fixtures

**Global Fixtures (conftest.py):**
```python
@pytest.fixture(scope="session")
def project_root():
    """Project root directory"""
    return _backend_dir

@pytest.fixture
def sample_stock_data():
    """Returns test stock data DataFrame"""
    dates = pd.date_range('2024-01-01', periods=300)
    np.random.seed(42)
    return pd.DataFrame({...})

@pytest.fixture
def realistic_stock_data(tmp_path):
    """Creates realistic stock data simulating real backtest scenarios"""
    # Creates CSV, adds indicators, drops warmup rows
    return df_processed, csv_path, tmp_path, warmup_lost

@pytest.fixture
def env_with_realistic_data(realistic_stock_data):
    """Creates SingleStockDayEnv with realistic data"""
    config = SystemConfig(env=EnvConfig(...), ...)
    env = SingleStockDayEnv(config)
    return env, df_expected, warmup_lost
```

**Local Fixtures (per test file):**
```python
@pytest.fixture
def reward_config():
    """Create test PortfolioConfig"""
    return PortfolioConfig(weight_return=1.0, weight_downside=0.5)

@pytest.fixture
def portfolio_reward(reward_config):
    """Create PortfolioReward instance"""
    return PortfolioReward(reward_config)
```

**What to fixture:**
- Configuration objects (dataclass instances)
- Environment instances (when they need real data)
- Data generators (DataFrames, arrays)

**What NOT to fixture:**
- Simple object instantiation (create inline)
- PyTorch tensors (create inline with `torch.randn()`)

## Mocking

**Framework:** `unittest.mock` (available but rarely used)

**Patterns:**
- Most tests do NOT mock; they use real instances with synthetic data
- `pytest.skip()` used instead of mocking when external resources (stock data files) are unavailable:
  ```python
  def test_env_gymnasium_api_reset(self, minimal_config):
      if not os.path.exists(minimal_config.paths.stock_data_path):
          pytest.skip("No stock data available")
  ```
- Exception-based skip for data-dependent tests:
  ```python
  try:
      state, info = env.reset()
  except ValueError as e:
      if "No aligned dates found" in str(e):
          pytest.skip("Stock data not available for testing")
      else:
          raise
  ```
- Temporary files via `tmp_path` fixture for file-based tests:
  ```python
  @pytest.fixture
  def realistic_stock_data(tmp_path):
      csv_path = tmp_path / "TEST_STOCK.csv"
      df.to_csv(csv_path, index=False)
  ```

**What to Mock:**
- Not established as a convention; prefer real instances with synthetic data

**What NOT to Mock:**
- PyTorch operations (use real tensors)
- Configuration objects (instantiate real dataclasses)
- Reward/loss functions (test with actual calculations)

## Fixtures and Factories

**Test Data:**
```python
# Tensor data - created inline with torch.randn
state = torch.randn(10, 32).to(device)
action = torch.randn(1).to(device)

# NumPy data - created inline with np.random
reward_components = np.array([0.5, 0.8, 0.7])

# Pandas data - created inline or via fixture
dates = pd.date_range('2024-01-01', periods=300)
df = pd.DataFrame({'close': ..., 'open': ..., ...})

# Mock checkpoint files - created with tempfile
with tempfile.TemporaryDirectory() as tmp_dir:
    checkpoint_path = os.path.join(tmp_dir, 'mock_model.pth')
    torch.save(checkpoint, checkpoint_path)
```

**Location:**
- Global fixtures: `backend/tests/conftest.py`
- Local fixtures: top of each test file
- No separate `fixtures/` directory

## Coverage

**Requirements:** None enforced (no coverage tooling configured)

**Coverage tools:** Not configured (no `.coveragerc`, no `pytest-cov` dependency)

## Test Types

**Unit Tests:**
- Scope: Individual functions, classes, and methods
- Approach: Instantiate objects with known inputs, verify outputs
- Examples: `test_buffer.py` (RolloutBuffer), `test_losses.py` (loss functions), `test_reward.py` (reward calculations)
- No external dependencies; all data synthesized

**Integration Tests:**
- Scope: Multi-component interactions (env + config + data loading)
- Marked with `@pytest.mark.integration` (when used)
- Examples: `test_smoke.py` (full env lifecycle), `test_date_index.py` (date conversion in backtest API)
- May require stock data files; skip gracefully if absent

**E2E Tests:**
- `backend/tests/portfolio/test_e2e.py` exists
- `backend/tests/portfolio/test_complete_flow.py` exists
- `backend/tests/llm/test_dates_e2e.py` exists
- These test full workflows through multiple system layers

**Smoke Tests:**
- `backend/tests/portfolio/test_smoke.py` - verifies basic component instantiation and API compliance
- Pattern: instantiate, call method, verify return type/shape

## Common Patterns

**Numeric Tolerance Testing:**
```python
assert torch.allclose(returns, torch.tensor(expected_returns, dtype=torch.float32))
assert np.isclose(reward, expected_reward, atol=1e-5)
assert returns[4].item() == pytest.approx(5.0)
```

**Shape Verification (PyTorch/NumPy):**
```python
assert states.shape == (3, 10, 32)
assert reward_vector.shape == (5,)
assert next_state.ndim == 3
```

**Finite Value Checks:**
```python
assert np.isfinite(reward)
assert not np.any(np.isnan(reward_vector))
assert not np.any(np.isinf(reward_vector))
```

**Data-Dependent Test Skipping:**
```python
if not os.path.exists(data_path):
    pytest.skip("No stock data available")
```

**Dual-Format Tests (scriptable + pytest):**
Many test files support both `pytest` and direct execution:
```python
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```
Some files have manual test runners:
```python
if __name__ == '__main__':
    test_conv = TestDateToIndexConversion()
    test_conv.test_convert_dates_to_indices_basic()
    print("All tests passed!")
```

**Error Testing:**
```python
# Verify exceptions are raised
with pytest.raises(ValueError):
    create_backtest_env("600019", seq_length=10, ...)

# Verify error conditions
assert config is not None, "Config should not be None"
assert state_dim == expected, f"Expected state_dim={expected}, got {state_dim}"
```

**Async Testing:**
- `asyncio_mode = auto` configured in pytest.ini
- No explicit async test examples found in current test files

## Test Data Seeding

```python
np.random.seed(42)  # Used in fixtures for reproducibility
```

## Path Setup Convention

Every test file that imports backend modules must ensure `backend/` is on `sys.path`. Three patterns coexist:

1. **conftest.py** handles it globally via `pytest_configure`
2. Individual test files add it redundantly:
   ```python
   backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
   if backend_dir not in sys.path:
       sys.path.insert(0, backend_dir)
   ```
3. Some tests use `pathlib.Path` instead of `os.path`:
   ```python
   backend_dir = Path(__file__).parent.parent.parent.resolve()
   if str(backend_dir) not in sys.path:
       sys.path.insert(0, str(backend_dir))
   ```

## Frontend Testing

**Framework:** Vitest (configured in `frontend/package.json`)

**Components:**
- `@vue/test-utils` installed for component testing
- `happy-dom` as test environment
- No test files detected in `frontend/src/`

**Status:** Frontend test infrastructure configured but not actively used.

---

*Testing analysis: 2026-04-23*
