"""
API routes for Prompt Tuning module.

Endpoints for managing tuning sessions and WebSocket for real-time progress.
"""

import asyncio
from collections import deque
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Ensure project root directory is in sys.path for absolute imports
# __file__ = backend/api/routes/prompt_tuning.py
# We need to go up 4 levels to reach project root (F:\file_sum\python\Reinforcement-Learning-in-Finance_Minimal-implementation)
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Use absolute imports to ensure consistency across different import contexts
from backend.core.config import LLMConfig
from backend.prompt_tuning.models import (
    TuningRequest,
    TuningSession,
    TestCase,
    ApplyBestPromptRequest,
    QuickTestRequest,
    JudgeLLMConfig,
)
from backend.prompt_tuning.session_manager import get_tuning_session_manager
from backend.prompt_tuning.session_manager import get_tuning_state_manager
from backend.prompt_tuning.db_state_manager import get_db_tuning_state_manager
from backend.prompt_tuning.mcp_server import (
    get_case_metrics,
    get_underperform_steps,
    get_step_details,
    compare_sessions_and_prompts,
)

# Import profile loader from llm_config route (using relative import to avoid circular dependency)
from .llm_config import (
    _load_profile,
    _save_profile,
    _list_profiles,
    resolve_judge_config,
)

from backend.training.state_io import (
    atomic_write_json,
    read_json_with_retry,
    request_stop_signal,
    clear_stop_signal,
)

# SSE streaming imports
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import (
    SSEConfig,
    EventDomain,
    get_last_event_id_from_request,
    create_sse_response,
)

router = APIRouter()

TUNING_STATE_DIR = (
    Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    / "tuning_state"
)
_EVENT_LOOP_LATENCIES_MS = deque(maxlen=240)


# --- Helper Functions ---


def _request_to_config(request: TuningRequest, profile_data: dict) -> dict:
    """Convert TuningRequest to config dict."""
    return {
        "test_cases": [tc.model_dump() for tc in request.test_cases],
        "backtest_profile_id": request.backtest_profile_id,
        "judge_config": request.judge_config.model_dump(),
        "max_rounds": request.max_rounds,
        "initial_system_prompt": request.initial_system_prompt,
        "scoring_weights": request.scoring_weights.model_dump(),
        "seq_length": request.seq_length,
        "initial_balance": request.initial_balance,
        "initial_stock_owned": request.initial_stock_owned,
        "deterministic": request.deterministic,
        "detail_capture": request.detail_capture.model_dump(),
    }


def _raise_mcp_error(exc: Exception):
    msg = str(exc)
    lowered = msg.lower()
    if "not found" in lowered:
        raise HTTPException(status_code=404, detail=msg)
    raise HTTPException(status_code=400, detail=msg)


def _normalize_view(view: str) -> str:
    normalized = (view or "compact").strip().lower()
    if normalized not in ("compact", "full"):
        raise HTTPException(
            status_code=400, detail=f"Invalid view: {view}. Allowed: compact, full"
        )
    return normalized


def _load_session_with_refresh(session_id: str) -> Optional[TuningSession]:
    """Load session from memory and refresh from disk for subprocess sessions."""
    session_mgr = get_tuning_session_manager()
    session = session_mgr.get_session(session_id)
    if not session:
        return None

    if session.process_type == "subprocess" and session.pid is not None:
        disk_session = get_db_tuning_state_manager().load_session(session_id)
        # Only trust well-formed persisted sessions.
        # Some tests mock state manager methods without return values (MagicMock),
        # and runtime code should ignore malformed payloads similarly.
        if isinstance(disk_session, TuningSession):
            session = disk_session
            session_mgr.set_session(session)
    return session


def _update_session_from_state_summary(session: TuningSession, state_data: dict) -> None:
    """Apply lightweight session fields from persisted subprocess state."""
    session.status = state_data.get("status", session.status)
    session.current_round = state_data.get("current_round", session.current_round)
    session.best_round = state_data.get("best_round", session.best_round)
    best_score = state_data.get("best_score", session.best_score)
    session.best_score = float("-inf") if best_score is None else best_score
    session.best_prompt = state_data.get("best_prompt", session.best_prompt)
    session.progress_detail = state_data.get("progress_detail", session.progress_detail)
    session.overall_progress_percent = state_data.get(
        "overall_progress_percent", session.overall_progress_percent
    )
    session.error_message = state_data.get("error_message", session.error_message)
    session.updated_at = state_data.get("updated_at", session.updated_at)
    session.pid = state_data.get("pid", session.pid)
    session.process_type = state_data.get("process_type", session.process_type)
    session.cancel_requested = bool(
        state_data.get("cancel_requested", session.cancel_requested)
    )


def _progress_payload_from_session(session_id: str, session: TuningSession) -> dict:
    return {
        "type": "progress",
        "session_id": session_id,
        "status": session.status,
        "round": session.current_round,
        "total_rounds": session.config.get("max_rounds", 0),
        "progress_detail": session.progress_detail,
        "detail": session.progress_detail,
        "overall_progress_percent": session.overall_progress_percent,
        "percent": session.overall_progress_percent,
    }


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * p))
    idx = max(0, min(idx, len(ordered) - 1))
    return ordered[idx]


async def _run_tuning_subprocess(session_id: str, session: TuningSession):
    """Spawn tuning subprocess and poll state file for progress.

    The actual tuning runs in a separate process (tune_process.py),
    completely isolated from the FastAPI event loop.
    This coroutine polls the state file and broadcasts updates via WebSocket.
    """
    session_mgr = get_tuning_session_manager()
    config_path: Optional[Path] = None

    try:
        # 1. Resolve configs
        backtest_profile = _load_profile(session.config.get("backtest_profile_id", ""))
        judge_config_raw = session.config.get("judge_config", {})
        judge_config = resolve_judge_config(judge_config_raw)

        # 2. Write launch config to file (run in executor to avoid blocking)
        TUNING_STATE_DIR.mkdir(parents=True, exist_ok=True)
        launch_config = {
            "config": session.config,
            "backtest_profile": backtest_profile,
            "judge_config": judge_config,
            "initial_prompt": session.initial_prompt,
        }
        # Add created_at to config so subprocess preserves it
        launch_config["config"]["created_at"] = session.created_at

        config_path = TUNING_STATE_DIR / f"{session_id}_launch.json"

        # Use executor for file I/O to avoid blocking event loop
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, atomic_write_json, config_path, launch_config
        )

        # 3. Spawn subprocess (run in executor to avoid blocking)
        backend_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        script_path = os.path.join(backend_dir, "tune_process.py")

        cmd = [
            sys.executable,
            script_path,
            "--session-id",
            session_id,
            "--config-file",
            str(config_path),
        ]

        # Windows: Make process independent of server
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            )

        # Create log directory and file
        log_dir = TUNING_STATE_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{session_id}.log"

        def _spawn_subprocess():
            """Spawn subprocess in a thread to avoid blocking."""
            log_fh = open(log_file, "w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                cwd=backend_dir,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                **kwargs,
            )
            log_fh.close()
            return proc

        process = await loop.run_in_executor(None, _spawn_subprocess)

        print(
            f"[Tuning] Started subprocess: session={session_id}, pid={process.pid}, log={log_file}"
        )

        # Mark session running immediately after process spawn.
        session.status = "running"
        session.process_type = "subprocess"
        session.pid = process.pid
        session.updated_at = datetime.now().isoformat()
        session_mgr.set_session(session)
        await get_db_tuning_state_manager().async_save_session(session)

        # Store process reference for management
        session_mgr.register_subprocess(session_id, process)

        # 4. Poll state file and broadcast updates
        state_file = TUNING_STATE_DIR / f"{session_id}.json"
        poll_interval = 1.0  # seconds
        last_progress_signature = None

        while True:
            await asyncio.sleep(poll_interval)

            # Check if subprocess is still running
            proc_status = process.poll()

            # Read state from file (run in executor to avoid blocking)
            session_data = await loop.run_in_executor(
                None,
                lambda: read_json_with_retry(
                    state_file, retries=3, delay_ms=50, context=f"tuning-poll-{session_id}"
                ),
            )

            if session_data:
                # Update in-memory session from state file
                try:
                    session_mgr.update_heartbeat(session_id)

                    current_session = session_mgr.get_session(session_id) or session
                    _update_session_from_state_summary(current_session, session_data)
                    session_mgr.set_session(current_session)

                    progress_signature = (
                        current_session.status,
                        current_session.current_round,
                        current_session.progress_detail,
                        current_session.overall_progress_percent,
                        current_session.best_round,
                        current_session.best_score,
                        current_session.error_message,
                    )
                    if progress_signature != last_progress_signature:
                        await session_mgr.broadcast(
                            session_id,
                            _progress_payload_from_session(session_id, current_session),
                        )
                        last_progress_signature = progress_signature

                    # Check if session has ended and load full payload once.
                    if current_session.status in ("completed", "failed", "cancelled"):
                        updated_session = TuningSession.from_dict(session_data)
                        session_mgr.set_session(updated_session)
                        print(
                            f"[Tuning] Session {session_id} ended: status={current_session.status}"
                        )
                        state_mgr = get_db_tuning_state_manager()
                        state_mgr.save_session(updated_session)
                        break
                except Exception as e:
                    print(f"[Tuning] Error parsing state for {session_id}: {e}")

            # If subprocess exited but we haven't seen a terminal state yet
            if proc_status is not None:
                print(
                    f"[Tuning] Subprocess exited (code={proc_status}) for {session_id}"
                )
                # Read one more time to get final state (run in executor to avoid blocking)
                final_data = await loop.run_in_executor(
                    None,
                    lambda: read_json_with_retry(
                        state_file,
                        retries=5,
                        delay_ms=100,
                        context=f"tuning-final-{session_id}",
                    ),
                )
                if final_data:
                    try:
                        final_session = TuningSession.from_dict(final_data)
                        session_mgr.set_session(final_session)
                        state_mgr = get_db_tuning_state_manager()
                        state_mgr.save_session(final_session)
                    except Exception:
                        pass
                else:
                    # Subprocess crashed without writing final state
                    session = session_mgr.get_session(session_id)
                    if session and session.status in ("running", "pending"):
                        session.status = "failed"
                        session.error_message = (
                            f"子进程异常退出 (exit code: {proc_status})"
                        )
                        session.updated_at = datetime.now().isoformat()
                        session_mgr.set_session(session)
                        state_mgr = get_db_tuning_state_manager()
                        state_mgr.save_session(session)
                break

    except Exception as e:
        print(f"[Tuning] Failed to run subprocess for {session_id}: {e}")
        import traceback

        traceback.print_exc()

        # Mark session as failed
        session = session_mgr.get_session(session_id)
        if session:
            session.status = "failed"
            session.error_message = f"无法启动调优子进程: {str(e)}"
            session.updated_at = datetime.now().isoformat()
            session_mgr.set_session(session)
            state_mgr = get_db_tuning_state_manager()
            state_mgr.save_session(session)
            try:
                await session_mgr.broadcast(
                    session_id,
                    {
                        "type": "error",
                        "session_id": session_id,
                        "message": f"调优任务异常终止: {str(e)}",
                    },
                )
            except Exception:
                pass
    finally:
        clear_stop_signal(TUNING_STATE_DIR, session_id)
        if config_path:
            try:
                if config_path.exists():
                    config_path.unlink()
            except Exception:
                pass
        # Cleanup task/subprocess references
        session_mgr._running_tasks.pop(session_id, None)
        session_mgr._subprocesses.pop(session_id, None)


# --- Endpoints ---


@router.post("/start")
async def start_tuning(request: TuningRequest):
    """Start a new prompt tuning session.

    调优流程使用 asyncio.create_task 在后台异步运行，
    不会阻塞 FastAPI 主事件循环或其他 API 请求。
    """
    # Debug: Log incoming request for 422 diagnosis
    print(f"[Tuning] Received start request:")
    print(f"  - backtest_profile_id: {request.backtest_profile_id}")
    print(f"  - test_cases count: {len(request.test_cases)}")
    print(f"  - max_rounds: {request.max_rounds}")
    print(f"  - judge_config: {request.judge_config}")
    print(f"  - initial_balance: {request.initial_balance}")
    print(f"  - seq_length: {request.seq_length}")

    session_mgr = get_tuning_session_manager()

    # Check if another session is running
    if session_mgr.has_running_session():
        running_id = session_mgr.get_running_session_id()
        return JSONResponse(
            status_code=409,
            content={
                "error": "conflict",
                "message": f"已有调优会话正在运行: {running_id}",
                "running_session_id": running_id,
            },
        )

    # Validate backtest_profile_id before loading
    if not request.backtest_profile_id or not request.backtest_profile_id.strip():
        raise HTTPException(
            status_code=422,
            detail="backtest_profile_id cannot be empty"
        )

    # Load backtest profile
    profile = _load_profile(request.backtest_profile_id)
    if not profile:
        raise HTTPException(
            status_code=404, detail=f"Profile not found: {request.backtest_profile_id}"
        )

    # Generate session ID
    session_id = str(uuid.uuid4())[:8]
    now = datetime.now().isoformat()

    # Resolve initial prompt
    initial_prompt = request.initial_system_prompt
    if initial_prompt is None:
        # 从 LLMConfig 读取默认的 system prompt（不是从 Profile）
        initial_prompt = LLMConfig.system_prompt

    # Create session
    config = _request_to_config(request, profile)
    session = TuningSession(
        session_id=session_id,
        status="pending",
        process_type="subprocess",
        config=config,
        rounds=[],
        current_round=0,
        best_round=-1,
        best_score=float("-inf"),
        best_prompt="",
        initial_prompt=initial_prompt,
        progress_detail="准备启动...",
        overall_progress_percent=0.0,
        created_at=now,
        updated_at=now,
    )

    # Save session (use async to avoid blocking event loop during slow I/O)
    state_mgr = get_db_tuning_state_manager()
    await state_mgr.async_save_session(session)
    session_mgr.set_session(session)

    # Start subprocess-based tuning with async poller
    # The actual tuning runs in a separate process, completely isolated
    # from the FastAPI event loop. The poller task only reads state files.
    task = asyncio.create_task(_run_tuning_subprocess(session_id, session))
    session_mgr.register_task(session_id, task)

    return {
        "status": "started",
        "session_id": session_id,
        "config": config,
    }


@router.post("/quick-test")
async def start_quick_test(request: QuickTestRequest):
    """快速测试模式：使用预设配置启动调优。

    预设配置：
    - 2个短测试用例（2023年上半年数据）
    - 4轮迭代
    - 启用详细日志
    """
    print(f"[QuickTest] Starting quick test request")
    print(f"[QuickTest]   - backtest_profile_id: {request.backtest_profile_id}")
    print(f"[QuickTest]   - judge_profile_id: {request.judge_profile_id}")

    session_mgr = get_tuning_session_manager()

    # Check if another session is running
    if session_mgr.has_running_session():
        running_id = session_mgr.get_running_session_id()
        print(f"[QuickTest] Conflict: Another session is running: {running_id}")
        return JSONResponse(
            status_code=409,
            content={
                "error": "conflict",
                "message": f"已有调优会话正在运行: {running_id}",
                "running_session_id": running_id,
            },
        )

    # 验证 Profile 存在
    print(f"[QuickTest] Loading backtest profile: {request.backtest_profile_id}")
    backtest_profile = _load_profile(request.backtest_profile_id)
    if not backtest_profile:
        print(
            f"[QuickTest] ERROR: Backtest profile not found: {request.backtest_profile_id}"
        )
        raise HTTPException(
            status_code=404, detail=f"Profile not found: {request.backtest_profile_id}"
        )
    print(
        f"[QuickTest]   - Backtest profile loaded: api_base_url={backtest_profile.get('api_base_url', 'N/A')}, model={backtest_profile.get('model', 'N/A')}"
    )

    print(f"[QuickTest] Loading judge profile: {request.judge_profile_id}")
    judge_profile = _load_profile(request.judge_profile_id)
    if not judge_profile:
        print(f"[QuickTest] ERROR: Judge profile not found: {request.judge_profile_id}")
        raise HTTPException(
            status_code=404,
            detail=f"Judge profile not found: {request.judge_profile_id}",
        )
    print(
        f"[QuickTest]   - Judge profile loaded: api_base_url={judge_profile.get('api_base_url', 'N/A')}, model={judge_profile.get('model', 'N/A')}"
    )

    # 预设测试用例：2个短测试用例（使用项目中已有的数据）
    # 注意：股票代码使用数字格式（如600019），不带后缀
    quick_test_cases = [
        TestCase(
            stock_code="600019",  # 宝钢股份（已存在于 backend/database/stockData/）
            start_date="2023-01-01",
            end_date="2023-06-30",
            label="宝钢股份-2023上半年",
        ),
        TestCase(
            stock_code="601919",  # 中远海控（已存在于 backend/database/stockData/）
            start_date="2023-01-01",
            end_date="2023-06-30",
            label="中远海控-2023上半年",
        ),
    ]
    print(f"[QuickTest] Created {len(quick_test_cases)} quick test cases")

    # 构建完整调优配置
    config = TuningRequest(
        test_cases=quick_test_cases,
        max_rounds=4,
        backtest_profile_id=request.backtest_profile_id,
        judge_config=JudgeLLMConfig(profile_id=request.judge_profile_id),
        verbose=True,
    )
    print(
        f"[QuickTest] Config: max_rounds={config.max_rounds}, verbose={config.verbose}"
    )

    # 使用现有的 start_tuning 端点逻辑
    print(f"[QuickTest] Delegating to start_tuning endpoint...")
    try:
        result = await start_tuning(config)
        print(
            f"[QuickTest] Session started successfully: session_id={result.get('session_id')}"
        )
        return result
    except Exception as e:
        print(f"[QuickTest] ERROR: Failed to start session: {e}")
        import traceback

        traceback.print_exc()
        raise


@router.get("/sessions")
async def list_sessions():
    """List all tuning sessions."""
    session_mgr = get_tuning_session_manager()
    sessions = session_mgr.list_all_sessions()
    return {
        "sessions": [s.to_summary_dict() for s in sessions],
    }


class BatchDeleteRequest(BaseModel):
    """Request for batch deleting tuning sessions."""

    session_ids: List[str] = Field(..., description="List of session IDs to delete")
    force: bool = Field(default=False, description="Force delete running/zombie sessions")


class BatchDeleteResult(BaseModel):
    """Result of a single session deletion in batch operation."""

    session_id: str
    success: bool
    error: Optional[str] = None


@router.post("/sessions/batch-delete")
async def batch_delete_sessions(request: BatchDeleteRequest):
    """Batch delete multiple tuning sessions.

    This endpoint allows deleting multiple sessions at once. It handles each session
    independently and returns detailed results for each deletion attempt.

    Args:
        request: BatchDeleteRequest containing session_ids and force flag

    Returns:
        Dict with success count, failed count, and detailed results
    """
    if not request.session_ids:
        raise HTTPException(status_code=400, detail="session_ids cannot be empty")

    results = []
    success_count = 0
    failed_count = 0

    for session_id in request.session_ids:
        try:
            # Validate session_id
            if not session_id or session_id == "undefined" or session_id == "null":
                results.append(
                    BatchDeleteResult(
                        session_id=session_id,
                        success=False,
                        error=f"Invalid session_id: '{session_id}'",
                    )
                )
                failed_count += 1
                continue

            session_mgr = get_tuning_session_manager()
            session = _load_session_with_refresh(session_id)

            if not session:
                results.append(
                    BatchDeleteResult(
                        session_id=session_id,
                        success=False,
                        error=f"Session not found: {session_id}",
                    )
                )
                failed_count += 1
                continue

            # Check if session is still running
            if session.status in ("running", "pending"):
                is_alive = session_mgr.is_task_alive(session_id)

                if is_alive and not request.force:
                    results.append(
                        BatchDeleteResult(
                            session_id=session_id,
                            success=False,
                            error=f"Session is running. Use force=true to delete.",
                        )
                    )
                    failed_count += 1
                    continue
                elif is_alive and request.force:
                    # Terminate running session
                    request_stop_signal(TUNING_STATE_DIR, session_id)
                    proc = session_mgr._subprocesses.get(session_id)
                    if proc and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    # Cancel the poller task
                    task = session_mgr._running_tasks.get(session_id)
                    if task and not task.done():
                        task.cancel()
                        try:
                            await asyncio.wait_for(task, timeout=2.0)
                        except (asyncio.CancelledError, asyncio.TimeoutError):
                            pass
                else:
                    # Zombie session - mark as failed
                    session.status = "failed"
                    session.error_message = "Session deleted (was zombie)"
                    state_mgr = get_db_tuning_state_manager()
                    state_mgr.save_session(session)

            # Delete session
            clear_stop_signal(TUNING_STATE_DIR, session_id)
            session_mgr.remove_session(session_id)
            state_mgr = get_db_tuning_state_manager()
            state_mgr.delete_session(session_id)

            results.append(
                BatchDeleteResult(session_id=session_id, success=True, error=None)
            )
            success_count += 1

        except Exception as e:
            results.append(
                BatchDeleteResult(
                    session_id=session_id, success=False, error=str(e)
                )
            )
            failed_count += 1

    return {
        "success_count": success_count,
        "failed_count": failed_count,
        "total": len(request.session_ids),
        "results": [r.model_dump() for r in results],
        "message": f"Successfully deleted {success_count}/{len(request.session_ids)} sessions",
    }


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, view: str = Query(default="compact")):
    """Get session details."""
    normalized_view = _normalize_view(view)
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return session.to_dict(view=normalized_view)


@router.post("/sessions/{session_id}/stop")
async def stop_session(session_id: str):
    """Stop a running tuning session."""
    session_mgr = get_tuning_session_manager()
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    if session.status not in ("running", "pending"):
        return {
            "status": "not_running",
            "message": f"Session {session_id} is not running (status: {session.status})",
        }

    # Use file-based stop signal for subprocess
    request_stop_signal(TUNING_STATE_DIR, session_id)
    session.cancel_requested = True
    session.updated_at = datetime.now().isoformat()
    state_mgr = get_db_tuning_state_manager()
    state_mgr.save_session(session)
    session_mgr.set_session(session)
    # Also set in-memory cancel flag for backward compatibility
    session_mgr.request_cancel(session_id)
    return {
        "status": "cancelling",
        "message": f"Cancellation requested for session {session_id}",
    }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, force: bool = Query(default=False)):
    """Delete a tuning session.

    Args:
        session_id: The session ID to delete
        force: If True, allow deleting even if status is 'running' (for zombie sessions)
    """
    # Validate session_id - reject invalid IDs
    if not session_id or session_id == "undefined" or session_id == "null":
        raise HTTPException(
            status_code=400,
            detail=f"Invalid session_id: '{session_id}'. Session ID cannot be empty, 'undefined', or 'null'."
        )

    session_mgr = get_tuning_session_manager()
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    # Check if session is still running and task is alive
    if session.status in ("running", "pending"):
        is_alive = session_mgr.is_task_alive(session_id)

        if is_alive:
            # Session is actually running, not a zombie
            if not force:
                return JSONResponse(
                    status_code=409,
                    content={
                        "error": "conflict",
                        "message": f"Cannot delete running session: {session_id}. Use ?force=true to force delete.",
                    },
                )
            else:
                # Send stop signal and terminate subprocess
                request_stop_signal(TUNING_STATE_DIR, session_id)
                proc = session_mgr._subprocesses.get(session_id)
                if proc and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                # Cancel the poller task
                task = session_mgr._running_tasks.get(session_id)
                if task and not task.done():
                    task.cancel()
                    try:
                        await asyncio.wait_for(task, timeout=2.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pass
        else:
            # Task doesn't exist or is done - this is a zombie
            # Mark as failed before deleting
            session.status = "failed"
            session.error_message = (
                "Session deleted (was zombie - task was missing or dead)"
            )
            state_mgr = get_db_tuning_state_manager()
            state_mgr.save_session(session)

    # Remove from memory and disk
    clear_stop_signal(TUNING_STATE_DIR, session_id)
    session_mgr.remove_session(session_id)
    state_mgr = get_db_tuning_state_manager()
    state_mgr.delete_session(session_id)

    return {"status": "deleted", "session_id": session_id}


@router.post("/sessions/recover")
async def recover_sessions():
    """Manually recover zombie sessions that are marked as 'running' but have no active task.

    This endpoint is useful after server restarts where running sessions were interrupted.
    It will mark zombie sessions as 'failed' with an explanatory error message.

    Returns:
        Dict with count of recovered sessions and their IDs
    """
    session_mgr = get_tuning_session_manager()
    state_mgr = get_db_tuning_state_manager()
    recovered = []

    # Check all disk sessions for zombie sessions
    disk_sessions = state_mgr.list_sessions()
    for s in disk_sessions:
        if s.status in ("running", "pending"):
            if not session_mgr.is_task_alive(s.session_id):
                # This is a zombie - mark as failed
                s.status = "failed"
                s.error_message = "会话在服务器重启后被自动标记为失败，请重新开始"
                s.updated_at = datetime.now().isoformat()
                state_mgr.save_session(s)
                recovered.append(s.session_id)
                print(f"[Recover] Marked zombie session {s.session_id} as failed")

    return {
        "recovered_count": len(recovered),
        "recovered_ids": recovered,
        "message": f"已恢复 {len(recovered)} 个中断的会话",
    }


class ImportRequest(BaseModel):
    """Request for importing JSON sessions to database."""

    session_id: Optional[str] = Field(
        default=None, description="Specific session ID to import, or None for all"
    )


@router.post("/sessions/import-from-json")
async def import_sessions_from_json(request: ImportRequest):
    """Import historical JSON tuning sessions to database.

    This endpoint allows one-time migration of JSON-based session history to MySQL.
    It checks for existing sessions and skips duplicates.

    Args:
        request: ImportRequest with optional session_id

    Returns:
        Dict with import count and status
    """
    try:
        db_state_mgr = get_db_tuning_state_manager()
        imported_count = db_state_mgr.import_from_json(request.session_id)

        return {
            "imported_count": imported_count,
            "session_id": request.session_id,
            "message": f"Successfully imported {imported_count} sessions from JSON to database",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to import sessions: {str(e)}"
        )


@router.get("/sessions/{session_id}/best-prompt")
async def get_best_prompt(session_id: str):
    """Get the best prompt from a completed session."""
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    if session.best_round < 0:
        return JSONResponse(
            status_code=400,
            content={
                "error": "no_best",
                "message": "No best prompt found yet",
            },
        )

    return {
        "session_id": session_id,
        "best_round": session.best_round,
        "best_score": session.best_score,
        "best_prompt": session.best_prompt,
    }


@router.post("/sessions/{session_id}/apply-best")
async def apply_best_prompt(session_id: str, request: ApplyBestPromptRequest):
    """Apply the best prompt from a session to a profile."""
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    if session.best_round < 0:
        return JSONResponse(
            status_code=400,
            content={
                "error": "no_best",
                "message": "No best prompt found in session",
            },
        )

    # Load target profile
    profile = _load_profile(request.profile_id)
    if not profile:
        raise HTTPException(
            status_code=404, detail=f"Profile not found: {request.profile_id}"
        )

    # Update profile with best prompt
    profile["system_prompt"] = session.best_prompt
    _save_profile(profile)

    return {
        "status": "applied",
        "session_id": session_id,
        "profile_id": request.profile_id,
        "prompt_length": len(session.best_prompt),
    }


@router.get("/sessions/{session_id}/analysis/case-metrics")
async def analysis_case_metrics(
    session_id: str,
    round_num: Optional[int] = Query(default=None),
    stock_code: Optional[str] = Query(default=None),
):
    """Get detailed metrics for one case or all cases in a round."""
    try:
        return get_case_metrics(
            session_id=session_id, round_num=round_num, stock_code=stock_code
        )
    except Exception as e:
        _raise_mcp_error(e)


@router.get("/sessions/{session_id}/analysis/underperform-steps")
async def analysis_underperform_steps(
    session_id: str,
    round_num: Optional[int] = Query(default=None),
    stock_code: Optional[str] = Query(default=None),
    min_consecutive: int = Query(default=1, ge=1, le=200),
):
    """Find steps where strategy underperformed baseline."""
    try:
        return get_underperform_steps(
            session_id=session_id,
            round_num=round_num,
            stock_code=stock_code,
            min_consecutive=min_consecutive,
        )
    except Exception as e:
        _raise_mcp_error(e)


@router.get("/sessions/{session_id}/analysis/step-details")
async def analysis_step_details(
    session_id: str,
    step: int = Query(..., ge=0),
    round_num: Optional[int] = Query(default=None),
    stock_code: Optional[str] = Query(default=None),
    include_prompt: bool = Query(default=True),
):
    """Get detailed input/output for one backtest step."""
    try:
        return get_step_details(
            session_id=session_id,
            round_num=round_num,
            stock_code=stock_code,
            step=step,
            include_prompt=include_prompt,
        )
    except Exception as e:
        _raise_mcp_error(e)


@router.get("/sessions/{session_id}/analysis/compare")
async def analysis_compare(
    session_id: str,
    round_num: Optional[int] = Query(default=None),
    top_k: int = Query(default=5, ge=1, le=50),
):
    """Compare current session and prompt quality against historical sessions."""
    try:
        return compare_sessions_and_prompts(
            session_id=session_id,
            round_num=round_num,
            top_k=top_k,
        )
    except Exception as e:
        _raise_mcp_error(e)


@router.post("/sessions/cleanup-zombies")
async def cleanup_zombies(
    timeout_seconds: float = Query(default=300.0, ge=60.0, le=3600.0),
):
    """Detect and mark zombie sessions as failed.

    A zombie session is one where status is 'running' but the background task is dead
    or there has been no heartbeat for the specified timeout period.

    Args:
        timeout_seconds: Maximum time (in seconds) since last heartbeat before considering a session dead

    Returns:
        List of zombie session IDs that were marked as failed
    """
    session_mgr = get_tuning_session_manager()
    zombies = session_mgr.check_zombie_sessions(timeout_seconds)

    for session_id in zombies:
        session_mgr.mark_session_failed(
            session_id,
            error_message=f"Session terminated unexpectedly (zombie detected, no heartbeat for {timeout_seconds}s)",
        )

    return {
        "zombies_found": len(zombies),
        "zombie_ids": zombies,
        "message": f"Detected and marked {len(zombies)} zombie sessions as failed",
    }


@router.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str, view: str = Query(default="compact")):
    """Get detailed session status including task health.

    Returns:
        Session details plus task_alive flag and last_heartbeat timestamp
    """
    normalized_view = _normalize_view(view)
    session_mgr = get_tuning_session_manager()
    session = _load_session_with_refresh(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    task_alive = session_mgr.is_task_alive(session_id)
    last_heartbeat = session_mgr.get_heartbeat(session_id)

    return {
        "session": session.to_dict(view=normalized_view),
        "task_alive": task_alive,
        "last_heartbeat": last_heartbeat,
        "is_zombie": session.status in ("running", "pending") and not task_alive,
    }


@router.get("/diagnostics/event-loop-status")
async def event_loop_status():
    """Diagnostic endpoint: check if event loop is responsive.

    If this endpoint responds quickly (<200ms), the event loop is NOT blocked.
    Use this to verify that tuning sessions don't block other API requests.

    Returns additional task health information for debugging.
    """
    start = time.time()
    # Yield control to the event loop to measure actual responsiveness
    await asyncio.sleep(0)
    loop_latency_ms = (time.time() - start) * 1000
    _EVENT_LOOP_LATENCIES_MS.append(loop_latency_ms)
    latency_samples = list(_EVENT_LOOP_LATENCIES_MS)

    session_mgr = get_tuning_session_manager()
    has_running = session_mgr.has_running_session()
    running_id = session_mgr.get_running_session_id() if has_running else None

    # Gather task health information
    tasks_health = []
    for session_id, task in session_mgr._running_tasks.items():
        task_info = {
            "session_id": session_id,
            "done": task.done(),
            "cancelled": task.cancelled(),
            "exception": str(task.exception()) if task.done() and not task.cancelled() else None,
        }
        # Add heartbeat info
        last_hb = session_mgr.get_heartbeat(session_id)
        if last_hb:
            task_info["last_heartbeat_ago_sec"] = round(time.time() - last_hb, 2)
        tasks_health.append(task_info)

    # Gather subprocess health information
    subprocesses_health = []
    for session_id, proc in session_mgr._subprocesses.items():
        proc_info = {
            "session_id": session_id,
            "pid": proc.pid,
            "poll": proc.poll(),  # None = still running, int = exit code
            "running": proc.poll() is None,
        }
        # Add heartbeat info
        last_hb = session_mgr.get_heartbeat(session_id)
        if last_hb:
            proc_info["last_heartbeat_ago_sec"] = round(time.time() - last_hb, 2)
        subprocesses_health.append(proc_info)

    return {
        "responsive": True,
        "loop_latency_ms": round(loop_latency_ms, 2),
        "loop_latency_p95_ms": round(_percentile(latency_samples, 0.95), 2),
        "loop_latency_max_ms": round(max(latency_samples), 2)
        if latency_samples
        else 0.0,
        "samples": len(latency_samples),
        "overloaded": loop_latency_ms > 200,
        "tuning_session_running": has_running,
        "running_session_id": running_id,
        "timestamp": time.time(),
        "tasks_count": len(session_mgr._running_tasks),
        "tasks_health": tasks_health,
        "subprocesses_count": len(session_mgr._subprocesses),
        "subprocesses_health": subprocesses_health,
        "websockets_count": sum(len(ws) for ws in session_mgr._websockets.values()),
    }


# --- SSE Stream (New) ---


@router.get("/stream/{session_id}")
async def tuning_stream(request: Request, session_id: str):
    """SSE endpoint for real-time tuning progress.

    Features:
    - Real-time progress updates (round, phase, case_index)
    - Event types: init, progress, backtest_complete, judging, judge_result, round_complete, completed, error
    - Last-Event-ID header for reconnection recovery
    - 15-second heartbeat
    - Automatic event replay on reconnection
    """
    # Get event bus
    event_bus = get_event_bus()

    # Get last event id for replay
    last_event_id = get_last_event_id_from_request(request)

    # Create event queue for external event injection
    event_queue = asyncio.Queue()

    # Get session manager to subscribe to events
    session_mgr = get_tuning_session_manager()

    # Subscribe to session events
    def forward_to_queue(event):
        try:
            if event.session_id == session_id:
                asyncio.get_event_loop().run_until_complete(event_queue.put(event.data))
        except Exception:
            pass

    subscription_id = event_bus.subscribe(
        session_id=session_id,
        event_types=["status", "progress", "backtest_complete", "judging", "judge_result", "round_complete", "completed", "error"],
        callback=forward_to_queue
    )

    # Send initial state
    session = _load_session_with_refresh(session_id)
    if session:
        initial_event = {
            "type": "init",
            "session_id": session_id,
            "session": session.to_compact_dict()
        }
        await event_queue.put(initial_event)

    return create_sse_response(
        session_id=session_id,
        domain=EventDomain.TUNING.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(heartbeat_interval=15),
        last_event_id=last_event_id,
        event_queue=event_queue
    )


# ==================== Push Output Compatible Endpoint ====================
# This endpoint provides compatibility for output push scenarios
# and serves as an alternative to SSE streaming for specific use cases


class PushOutputRequest(BaseModel):
    """Request to push output data to a session."""

    session_id: str = Field(..., description="Target session ID")
    event_type: str = Field(..., description="Event type (e.g., progress, output, error)")
    data: Dict[str, Any] = Field(default_factory=dict, description="Event data payload")


@router.post("/push-output")
@router.post("")  # Also accept empty path for compatibility
async def push_output(request: PushOutputRequest):
    """Push output data to a tuning session.

    This endpoint allows external processes to push output data to a session,
    which will be distributed to connected clients via SSE/WebSocket.

    Note: The full path is /api/tuning/push-output. If you're calling /api/push-output
    and getting 404, update your client to use the correct path.

    Args:
        request: PushOutputRequest containing session_id, event_type, and data

    Returns:
        Success response with event_id
    """
    session_mgr = get_tuning_session_manager()
    event_bus = get_event_bus()

    # Debug: Log the push-output call
    print(f"[PushOutput] Received push-output request: session={request.session_id}, type={request.event_type}")

    # Create event data
    event_data = {
        "type": request.event_type,
        "session_id": request.session_id,
        "data": request.data,
        "timestamp": datetime.now().isoformat()
    }

    # Publish event to event bus for SSE distribution
    event_bus.publish(
        session_id=request.session_id,
        event_type=request.event_type,
        data=event_data
    )

    # Also try to broadcast via session manager (WebSocket fallback)
    try:
        await session_mgr.broadcast(request.session_id, event_data)
    except Exception as e:
        # Log but don't fail - SSE should still work
        print(f"[PushOutput] WebSocket broadcast failed, SSE still available: {e}")

    return {
        "status": "ok",
        "session_id": request.session_id,
        "event_type": request.event_type,
        "message": "Output pushed successfully"
    }


# ==================== WebSocket Endpoint ====================


class ConnectionManager:
    """WebSocket connection manager for Prompt Tuning."""

    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = []
        self.active_connections[session_id].append(websocket)

    def disconnect(self, session_id: str, websocket: WebSocket):
        if session_id in self.active_connections:
            if websocket in self.active_connections[session_id]:
                self.active_connections[session_id].remove(websocket)
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]

    async def send_message(self, session_id: str, message: dict):
        """Send message to all WebSockets for a session."""
        if session_id in self.active_connections:
            disconnected = []
            for connection in self.active_connections[session_id]:
                try:
                    await connection.send_json(message)
                except Exception:
                    disconnected.append(connection)
            # Clean up dead connections
            for conn in disconnected:
                self.disconnect(session_id, conn)

    async def broadcast(self, message: dict):
        """Broadcast message to all connected sessions."""
        for session_id in list(self.active_connections.keys()):
            await self.send_message(session_id, message)


# Singleton
_tuning_ws_manager: Optional[ConnectionManager] = None


def get_tuning_ws_manager() -> ConnectionManager:
    global _tuning_ws_manager
    if _tuning_ws_manager is None:
        _tuning_ws_manager = ConnectionManager()
    return _tuning_ws_manager


# Keep track of completed sessions to avoid duplicate session_ended
_completed_sessions: Dict[str, bool] = {}


@router.websocket("/ws/{session_id}")
async def tuning_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time tuning progress.

    Features:
    - Real-time progress updates
    - Init message on connection with current session state
    - Progress updates during execution
    - session_ended event on completion
    - Automatic reconnection support via init message
    """
    manager = get_tuning_ws_manager()
    await manager.connect(session_id, websocket)

    # Track if session_ended has been sent to this connection
    session_ended_sent = False

    try:
        # Send initial state (init message)
        session = _load_session_with_refresh(session_id)

        if session:
            init_message = {
                "type": "init",
                "session_id": session_id,
                "session": session.to_compact_dict()
            }
            await manager.send_message(session_id, init_message)

            # If session already completed, send session_ended
            if session.status in ("completed", "failed", "cancelled"):
                session_ended = {
                    "type": "session_ended",
                    "session_id": session_id,
                    "status": session.status,
                    "best_round": session.best_round,
                    "best_score": session.best_score if session.best_score != float("-inf") else None,
                    "best_prompt": session.best_prompt,
                    "error_message": session.error_message,
                }
                await manager.send_message(session_id, session_ended)
                session_ended_sent = True
        else:
            # Session not found - send init with null session
            init_message = {
                "type": "init",
                "session_id": session_id,
                "session": None
            }
            await manager.send_message(session_id, init_message)

        # Keep connection alive and handle incoming messages
        while True:
            try:
                # Wait for messages from client (e.g., ping/pong)
                data = await websocket.receive_text()
                # Handle client messages if needed
                # For now, just ignore them
            except Exception:
                # Connection closed or error
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[Tuning WS] Error in websocket connection {session_id}: {e}")
    finally:
        manager.disconnect(session_id, websocket)
        # Also notify session manager for legacy support
        session_mgr = get_tuning_session_manager()
        await session_mgr.remove_websocket(session_id, websocket)
