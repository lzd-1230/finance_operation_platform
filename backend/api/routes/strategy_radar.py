"""策略雷达 API 路由"""

import asyncio
import json
import os
import sys
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

_backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from rule_backtest.radar.session_manager import get_radar_session_manager


router = APIRouter()


class RadarStartRequest(BaseModel):
    strategy: Dict[str, Any]
    universe: Dict[str, Any] = Field(default_factory=dict)
    date_range: Dict[str, Any] = Field(default_factory=dict)
    execution: Dict[str, Any] = Field(default_factory=dict)
    ranking: Dict[str, Any] = Field(default_factory=dict)
    concurrency: int = 4


@router.post("/start")
async def start_radar(request: RadarStartRequest):
    manager = get_radar_session_manager()
    try:
        return manager.start(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/sessions")
async def list_sessions():
    return {"sessions": get_radar_session_manager().list_sessions()}


@router.get("/{session_id}/status")
async def get_status(session_id: str):
    try:
        return get_radar_session_manager().get_status(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Radar session not found")


@router.get("/{session_id}/result")
async def get_result(session_id: str):
    try:
        return get_radar_session_manager().get_result(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Radar session not found")


@router.get("/{session_id}/ranking")
async def get_ranking(
    session_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
):
    try:
        return get_radar_session_manager().get_ranking(session_id, page, page_size)
    except KeyError:
        raise HTTPException(status_code=404, detail="Radar session not found")


@router.post("/{session_id}/cancel")
async def cancel(session_id: str):
    try:
        return get_radar_session_manager().cancel(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Radar session not found")


@router.delete("/{session_id}")
async def delete(session_id: str):
    get_radar_session_manager().delete(session_id)
    return {"status": "ok", "session_id": session_id}


@router.get("/stream/{session_id}")
async def stream(request: Request, session_id: str):
    manager = get_radar_session_manager()

    async def event_generator():
        index = 0
        while True:
            if await request.is_disconnected():
                break
            try:
                events = manager.get_events_since(session_id, index)
                status = manager.get_status(session_id)
            except KeyError:
                yield "event: error\ndata: {\"detail\":\"Radar session not found\"}\n\n"
                break
            for event in events:
                index = event["index"] + 1
                yield (
                    f"id: {event['index']}\n"
                    f"event: {event['type']}\n"
                    f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                )
            if status.get("status") in {"completed", "failed", "cancelled", "stale"}:
                break
            await asyncio.sleep(1)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
