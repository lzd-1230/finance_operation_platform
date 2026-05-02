"""
SSE 测试路由 - 提供 SSE Endpoint 功能验证

端点:
- GET /api/sse/test/{session_id} - SSE 测试流
- POST /api/sse/publish - 发布测试事件
"""

import asyncio
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from streaming.sse_endpoint import (
    create_sse_response,
    get_last_event_id_from_request,
    publish_sse_event,
    SSEConfig,
    EventDomain,
    EventType
)
from streaming.event_bus import get_event_bus, set_event_bus, EventBus

router = APIRouter(tags=["SSE Test"])


class PublishEventRequest(BaseModel):
    """发布事件请求"""
    session_id: str
    event_type: str
    payload: Dict[str, Any]
    domain: str = "test"


class PublishEventResponse(BaseModel):
    """发布事件响应"""
    event_id: str
    domain: str
    type: str
    session_id: str
    ts: int


@router.get("/test/{session_id}")
async def sse_test_stream(request: Request, session_id: str):
    """
    SSE 测试流端点

    支持:
    - Last-Event-ID header 续传
    - since_event_id query 参数续传
    - 15秒心跳
    """
    # 获取 event bus
    event_bus = get_event_bus()

    # 获取 last event id
    last_event_id = get_last_event_id_from_request(request)

    # 创建 event queue 用于接收外部事件
    event_queue = asyncio.Queue()

    return create_sse_response(
        session_id=session_id,
        domain=EventDomain.SYSTEM.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(heartbeat_interval=15),
        last_event_id=last_event_id,
        event_queue=event_queue
    )


@router.post("/publish", response_model=PublishEventResponse)
async def publish_event(req: PublishEventRequest):
    """
    发布 SSE 事件

    用于测试: 先调用此接口发布事件，然后通过 SSE 端点接收
    """
    envelope = publish_sse_event(
        session_id=req.session_id,
        event_type=req.event_type,
        payload=req.payload,
        domain=req.domain
    )

    return PublishEventResponse(
        event_id=envelope.event_id,
        domain=envelope.domain,
        type=envelope.type,
        session_id=envelope.session_id,
        ts=envelope.ts
    )


@router.get("/events/{session_id}")
async def get_events(session_id: str):
    """获取会话的所有事件"""
    event_bus = get_event_bus()
    events = event_bus.get_events(session_id)

    return {
        "session_id": session_id,
        "count": len(events),
        "events": [
            {
                "event_id": f"{e.session_id}:{e.sequence}",
                "type": e.event_type,
                "data": e.data,
                "timestamp": e.timestamp
            }
            for e in events
        ]
    }


@router.delete("/events/{session_id}")
async def clear_events(session_id: str):
    """清除会话的所有事件"""
    event_bus = get_event_bus()
    event_bus.clear_session(session_id)
    return {"status": "ok", "message": f"Session {session_id} cleared"}


@router.get("/sessions")
async def list_sessions():
    """列出所有会话"""
    event_bus = get_event_bus()
    sessions = event_bus.list_sessions()

    return {
        "count": len(sessions),
        "sessions": [
            {
                "session_id": s,
                "info": event_bus.get_session_info(s)
            }
            for s in sessions
        ]
    }
