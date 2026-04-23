# Codebase Concerns

**Analysis Date:** 2026-04-23

## Security Considerations

**CRITICAL - Hardcoded API keys in committed config files:**
- Risk: LLM API keys are stored in JSON files and tracked in git history
- Files: `backend/config/llm_profiles/*.json` (all 7 profile files contain `api_key` fields)
- Current mitigation: `.gitignore` has `backend/config/llm_settings.json` but NOT `llm_profiles/`
- Recommendations:
  1. Move all API keys to environment variables or a secrets manager
  2. Remove `backend/config/llm_profiles/` from git tracking (`git rm --cached -r backend/config/llm_profiles/`)
  3. Add `backend/config/llm_profiles/` to `.gitignore` or use `.gitignore` per-file with `*.local.json` pattern
  4. Rotate all exposed API keys immediately

**CRITICAL - `.env` file tracked in git:**
- Risk: `backend/.env` is committed to git and contains `MYSQL_PASSWORD=LzdhomeDb1122!`
- Files: `backend/.env` (tracked: confirmed via `git ls-files`)
- Current mitigation: Root `.gitignore` has `.env` but `backend/.gitignore` does not, and git tracks the file regardless
- Recommendations:
  1. `git rm --cached backend/.env` to untrack
  2. Ensure `backend/.env` is in `backend/.gitignore`
  3. Rotate the MySQL password

**CORS allows all origins:**
- Risk: `allow_origins=["*"]` with `allow_credentials=True` is insecure for production
- Files: `backend/api/main.py:81`
- Current mitigation: Comment says "In production, specify allowed origins" but no follow-up
- Recommendations: Restrict to actual frontend origin(s)

**Unsafe model deserialization:**
- Risk: `torch.load()` without `weights_only=True` can execute arbitrary code via pickle
- Files:
  - `backend/agents/ppo.py:1467` - `torch.load(checkpoint_path, map_location='cpu')`
  - `backend/agents/ppo.py:1480` - `torch.load(checkpoint_path, map_location=self.device)`
  - `backend/tests/portfolio/test_e2e.py:346` - `torch.load(checkpoint_path, map_location='cpu')`
  - `backend/tests/backtest/test_inference_consistency.py:68` - `torch.load(checkpoint_path, map_location=device)`
- Current mitigation: Several files DO use `weights_only=False` explicitly (acknowledging the risk), but two calls in `ppo.py` omit the parameter entirely (defaults to unsafe)
- Recommendations: Use `weights_only=True` where possible; for files needing full checkpoint, validate source

**Unsafe IPC deserialization via pickle:**
- Risk: `pickle.loads()` on UDP data in IPC module can execute arbitrary code
- Files: `backend/streaming/ipc.py:62`
- Current mitigation: None beyond try/except
- Recommendations: Switch to JSON serialization for IPC messages (a `to_json()` method already exists on `IPCMessage`)

## Tech Debt

**Monolithic API route files:**
- Issue: Single route files exceed 4000+ lines, mixing concerns
- Files:
  - `backend/api/routes/backtest.py` (4489 lines, 44 functions)
  - `backend/api/routes/prompt_tuning.py` (1813 lines, 37 functions)
  - `backend/api/routes/validation.py` (1220 lines)
  - `backend/api/routes/portfolio.py` (1174 lines)
- Impact: Difficult to navigate, review, and test. High merge conflict probability.
- Fix approach: Split each route file into sub-modules by feature (e.g., `backtest/llm.py`, `backtest/ppo.py`, `backtest/session.py`)

**Massive process files:**
- Issue: Training/backtest process files are enormous monoliths
- Files:
  - `backend/tune_process.py` (2890 lines, 41 functions)
  - `backend/train_process.py` (1664 lines)
  - `backend/portfolio_train_process.py` (33815 bytes)
  - `backend/validation_process.py` (1093 lines)
  - `backend/backtest_process.py` (1312 lines)
- Impact: Hard to reason about lifecycle, debug, and test individual steps
- Fix approach: Extract shared patterns (state persistence, checkpointing, progress reporting) into base class or mixins

**Pervasive sys.path manipulation:**
- Issue: 30+ files use `sys.path.insert(0, ...)` to resolve imports, indicating no proper package installation
- Files: Every major module and test file (see grep results for `sys.path.insert`)
- Impact: Import order fragility, potential for shadowing, breaks IDE navigation
- Fix approach:
  1. Add `pyproject.toml` with `[project]` section and `pip install -e .`
  2. Remove all `sys.path.insert` calls
  3. Use proper package-relative imports throughout

**Excessive print-based logging:**
- Issue: Production code uses `print()` for all logging instead of Python `logging` module
- Files: Nearly all source files in `backend/` (100+ instances)
- Impact: No log levels, no structured output, no log rotation, cannot filter in production
- Fix approach:
  1. Only `backend/training/db_state_manager.py` and `backend/validation/db_state_manager.py` use `logging` properly -- follow their pattern
  2. Replace `print(f"[TAG] message")` with `logger.info/warning/error("message")`
  3. Configure per-module log levels

**Bare except clauses:**
- Issue: Multiple files use `except:` (bare) or `except Exception:` without specific handling, silently swallowing errors
- Files:
  - `backend/training/trainer.py` lines 203, 208 - `except: pass` on datetime parsing
  - `backend/training/gateway.py` line 119 - `except: pass`
  - `backend/training/db_state_manager.py` line 333 - `except: pass`
- Impact: Bugs go undetected; silent failures make debugging extremely difficult
- Fix approach: Catch specific exceptions (`except ValueError:`, `except KeyError:`), and at minimum log the error

**Code duplication across domain modules:**
- Issue: Training, Portfolio, Validation, Backtest, and PromptTuning each have nearly identical `db_state_manager.py`, `state_io.py`, `gateway.py`, and `trainer.py` files
- Files:
  - 5x `db_state_manager.py` (in `training/`, `portfolio/`, `validation/`, `backtest/`, `prompt_tuning/`)
  - 2x `state_io.py` (in `training/`, `portfolio/`)
  - 2x `gateway.py` (in `training/`, `portfolio/`)
  - 2x `trainer.py` (in `training/`, `portfolio/`)
- Impact: Bug fixes must be applied in 5 places; feature additions multiply effort
- Fix approach: Create shared `backend/core/state_management/` module with generic `DatabaseStateManager`, `StateIO`, and `SessionGateway` classes parameterized by domain

**Global singleton pattern overuse:**
- Issue: Many modules use `global` variables with lazy-init singleton getters, causing hidden coupling and test difficulty
- Files:
  - `backend/core/db_config.py:83` - `default_mysql_config = MySQLConfig.from_env()` (module-level, reads env at import time)
  - `backend/training/trainer.py:604-605` - `global _training_manager`
  - `backend/training/gateway.py:875` - `global _gateway`
  - `backend/streaming/aggregator.py:300` - `global _global_aggregator`
  - `backend/backtest/session.py:883` - `global _manager`
  - `backend/api/routes/prompt_tuning.py:1733` - `global _tuning_ws_manager`
- Impact: Testing requires monkeypatching globals; import order can cause env reads before test setup
- Fix approach: Use dependency injection or FastAPI's dependency system for shared services

## Performance Bottlenecks

**Synchronous training operations in async API:**
- Problem: Long-running training/backtest operations are launched via `subprocess.Popen` but state polling uses file-based JSON reads
- Files: `backend/training/trainer.py:402`, `backend/backtest/manager.py:98`
- Cause: JSON file polling for state updates introduces I/O overhead and latency
- Improvement path: Already partially addressed by IPC/UDP in `backend/streaming/ipc.py`, but fallback file polling remains

**Large data accumulation in llm_backtest_data:**
- Problem: `backend/llm_backtest_data/` is 96MB and growing with no cleanup mechanism
- Files: `backend/llm_backtest_data/` directory (gitignored but on disk)
- Cause: Every backtest saves step-by-step prompts and responses
- Improvement path: Add TTL-based cleanup or size-limited circular buffer

**No connection pooling standardization:**
- Problem: MySQL connections managed inconsistently; some modules create new connections per operation
- Files: `backend/core/db_config.py` defines pooling config but not all consumers use it
- Cause: Multiple `db_state_manager.py` implementations evolved independently
- Improvement path: Centralize all database access through a shared connection pool manager

## Fragile Areas

**State file locking and corruption:**
- Files: `backend/training/state_io.py`, `backend/backtest/state_manager.py`, `backend/portfolio/state_io.py`
- Why fragile: File-based locking with JSON state files is prone to race conditions, especially across process crashes and server restarts
- Safe modification: Always use the provided `_atomic_write_json()` helper; never write state files directly
- Test coverage: Some tests in `tests/training/test_state_io_locking.py` but edge cases around crash recovery are limited

**Checkpoint loading with dimension mismatches:**
- Files: `backend/train_process.py:629`, `backend/train_process.py:729`, `backend/portfolio/networks.py:369`
- Why fragile: When model architecture changes, old checkpoints may have incompatible dimensions. Current code prints warnings and loads partial weights.
- Safe modification: Always test checkpoint loading after architecture changes; the partial-load path needs explicit user notification
- Test coverage: Minimal -- no tests for dimension mismatch scenarios

**Environment price offset handling:**
- Files: `backend/envs/stock_day_env.py:630-643`
- Why fragile: Multiple safeguards for non-positive prices and negative assets indicate real-world data quality issues. The fallback to `0.01` price and `max(0, balance)` mask underlying data problems.
- Safe modification: Validate stock data CSVs before loading; the offset cache (`core/price_offset_cache.py`) should be refreshed when data changes
- Test coverage: Some fixtures in `conftest.py` but edge cases with extreme price data are untested

**Process lifecycle management:**
- Files: `backend/training/trainer.py:113-121`, `backend/portfolio/trainer.py:95-103`
- Why fragile: SIGTERM followed by SIGKILL with hardcoded timeout; PID-based process tracking can go stale if processes die between checks
- Safe modification: Never assume PID validity; always check with `os.kill(pid, 0)` before sending signals
- Test coverage: `tests/training/test_gateway_process_detection.py` covers some scenarios

## Scaling Limits

**Thread pool constrained to 2 workers:**
- Current capacity: `_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)` in `backend/api/routes/backtest.py:28`
- Limit: Only 2 concurrent backtest API operations; others queue
- Scaling path: Increase `max_workers` or use async subprocess management

**Subprocess-per-session architecture:**
- Current capacity: Each training/backtest session spawns a full Python subprocess
- Limit: Memory and process table constraints limit concurrent sessions (each subprocess loads PyTorch)
- Scaling path: Consider a worker process pool with shared model loading, or move to a task queue (Celery/RQ)

**File-based state for all sessions:**
- Current capacity: JSON files per session on local filesystem
- Limit: Directory scanning (`glob("*.json")`) degrades with session count; no pagination
- Scaling path: The `db_state_manager.py` files add database support, but JSON fallback is default and database is optional

## Dependencies at Risk

**akshare (data source):**
- Risk: Package name in requirements has leading space (` akshare>=1.0.0`), may cause install issues
- Impact: Stock data fetching fails
- Migration plan: Fix whitespace in requirements.txt; pin exact version

**stable-baselines3:**
- Risk: Listed in `requirements.txt` but no code appears to actually import it
- Impact: Unnecessary dependency increases install size and potential version conflicts
- Migration plan: Verify usage; remove if unused

**Leading space in requirements.txt:**
- Risk: ` akshare>=1.0.0` has a leading space on line 27 of `backend/requirements.txt`
- Impact: `pip install -r requirements.txt` may fail silently or install incorrectly
- Migration plan: Remove leading whitespace

## Missing Critical Features

**No authentication on API:**
- Problem: All API endpoints are publicly accessible with no auth middleware
- Files: `backend/api/main.py` - no auth dependency
- Blocks: Multi-user deployment, production security

**No rate limiting:**
- Problem: No rate limiting on API endpoints, especially expensive ones like backtest and training
- Files: `backend/api/routes/backtest.py`, `backend/api/routes/training.py`
- Blocks: Protection against resource exhaustion

**No structured logging or observability:**
- Problem: `print()` used everywhere; no structured logs, no metrics, no tracing
- Files: All source files
- Blocks: Production monitoring, debugging in deployed environments

**No database migration tooling:**
- Problem: `backend/migrations/` directory exists but no migration tool (alembic, etc.) is configured
- Files: `backend/migrations/`
- Blocks: Safe schema evolution

## Test Coverage Gaps

**No integration tests for API routes:**
- What's not tested: Most API endpoints lack integration tests with actual HTTP requests
- Files: `backend/api/routes/*.py` (5 route files, 10,000+ lines, minimal route-level tests)
- Risk: Route-level bugs (parameter validation, error handling, response format) go undetected
- Priority: High

**No tests for torch.load safety:**
- What's not tested: Checkpoint loading with malicious or corrupted files
- Files: `backend/agents/ppo.py:1467,1480`
- Risk: Deserialization attacks if model files are tampered
- Priority: Medium

**No concurrency tests for state files:**
- What's not tested: Simultaneous read/write from multiple processes on state JSON files
- Files: `backend/training/state_io.py`, `backend/backtest/state_manager.py`
- Risk: Data corruption under concurrent access
- Priority: Medium (partially mitigated by file locking, but edge cases remain)

**No tests for environment data quality edge cases:**
- What's not tested: Zero-volume days, extreme price gaps, missing dates, negative prices
- Files: `backend/envs/stock_day_env.py`
- Risk: Silent failures or incorrect trading simulation
- Priority: High (financial correctness)

**Prompt tuning judge tests are diagnostic scripts:**
- What's not tested: Many "tests" in `backend/tests/prompt_tuning/` are diagnostic/monitoring scripts with `[WARN]` and `[PASS]` print output, not pytest assertions
- Files: `backend/tests/prompt_tuning/test_diagnose_function_call.py` (600+ lines of manual status checks)
- Risk: False positives in CI -- these tests pass regardless of actual functionality
- Priority: Medium

---

*Concerns audit: 2026-04-23*
