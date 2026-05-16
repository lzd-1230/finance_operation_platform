"""
FastAPI application entry point.
"""

import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add project root directory to path (for absolute imports like 'from backend.xxx')
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from api.routes import data, training, backtest, models, validation, llm_config, portfolio, prompt_tuning, sse_test, health, benchmark, rule_backtest, strategy_radar
from backtest.manager import get_process_manager
from prompt_tuning.session_manager import get_tuning_session_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown events."""
    # Startup: Restore running backtests
    print("[API] Server starting up...")

    # Restore running backtests
    try:
        process_manager = get_process_manager()
        restored = process_manager.on_server_startup()
        if restored:
            print(f"[API] Restored {len(restored)} running backtest sessions")
    except Exception as e:
        print(f"[API] Warning: Failed to restore backtests: {e}")

    # Restore running prompt tuning sessions
    try:
        session_mgr = get_tuning_session_manager()
        recovered = await session_mgr.recover_running_sessions()
        if recovered:
            print(f"[API] Restored {len(recovered)} running prompt tuning sessions")
    except Exception as e:
        print(f"[API] Warning: Failed to restore prompt tuning sessions: {e}")

    # Restore long-running training managers. These managers attach to state
    # files/PIDs on construction and must be initialized even before a user
    # opens the corresponding page after an API restart.
    try:
        from training.trainer import get_training_manager
        training_manager = get_training_manager()
        running = [
            s for s in training_manager.list_sessions(refresh=True, limit=None)
            if s.get("status") == "running"
        ]
        if running:
            print(f"[API] Restored {len(running)} running single-stock training sessions")
    except Exception as e:
        print(f"[API] Warning: Failed to restore training sessions: {e}")

    try:
        from portfolio.trainer import get_portfolio_training_manager
        portfolio_manager = get_portfolio_training_manager()
        running = [
            s for s in portfolio_manager.list_sessions(limit=None)
            if s.get("status") == "running"
        ]
        if running:
            print(f"[API] Restored {len(running)} running portfolio training sessions")
    except Exception as e:
        print(f"[API] Warning: Failed to restore portfolio training sessions: {e}")

    yield

    # Shutdown
    print("[API] Server shutting down...")

    # By default, do NOT stop detached backtests.
    # Use BACKTEST_STOP_ON_SHUTDOWN=1 to restore legacy behavior.
    try:
        should_stop_backtests = str(os.getenv("BACKTEST_STOP_ON_SHUTDOWN", "0")).lower() in ("1", "true", "yes")
        if should_stop_backtests:
            process_manager = get_process_manager()
            stopped = process_manager.shutdown()
            if stopped:
                print(f"[API] Stopped {stopped} running backtest processes")
        else:
            print("[API] Skip stopping detached backtests on shutdown (BACKTEST_STOP_ON_SHUTDOWN=0)")
    except Exception as e:
        print(f"[API] Warning: Failed to stop backtests: {e}")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""

    app = FastAPI(
        title="RL Finance Trading System",
        description="强化学习金融交易系统 API",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan  # Add lifespan handler
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify allowed origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(data.router, prefix="/api/data", tags=["Data Management"])
    app.include_router(training.router, prefix="/api/training", tags=["Training"])
    app.include_router(backtest.router, prefix="/api/backtest", tags=["Backtesting"])
    app.include_router(models.router, prefix="/api/models", tags=["Model Management"])
    app.include_router(validation.router, prefix="/api/validation", tags=["Validation"])
    app.include_router(llm_config.router, prefix="/api/llm", tags=["LLM Configuration"])
    app.include_router(portfolio.router, prefix="/api/portfolio", tags=["Portfolio Trading"])
    app.include_router(prompt_tuning.router, prefix="/api/tuning", tags=["Prompt Tuning"])
    app.include_router(benchmark.router, prefix="/api/benchmark", tags=["Benchmark"])
    app.include_router(rule_backtest.router, prefix="/api/rule-backtest", tags=["Rule Backtest"])
    app.include_router(strategy_radar.router, prefix="/api/strategy-radar", tags=["Strategy Radar"])
    app.include_router(sse_test.router, prefix="/api/sse", tags=["SSE Test"])
    app.include_router(health.router, tags=["Health Check"])

    # Health check endpoint
    @app.get("/api/health")
    async def health_check():
        return {"status": "healthy", "version": "1.0.0"}

    # Root endpoint
    @app.get("/")
    async def root():
        return {
            "message": "RL Finance Trading System API",
            "docs": "/api/docs",
            "version": "1.0.0"
        }

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    import os

    # 确保工作目录是项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)

    # 再次确保路径正确
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Default to stable mode (no hot-reload) to avoid interrupting long-running tasks.
    reload_enabled = str(os.getenv("API_RELOAD", "0")).lower() in ("1", "true", "yes")
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=reload_enabled,
        reload_dirs=[project_root] if reload_enabled else None,
    )
