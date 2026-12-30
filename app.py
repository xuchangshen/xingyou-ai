import json
import logging
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag import answer_question, stream_answer
from agent import run_agent
from settings import BASE_DIR
from memory import load_history, rewrite_query, save_turn

logger = logging.getLogger("xingyou-ai")

app = FastAPI(title="Xingyou AI Assistant")

# 只允许本地前端来源。通过 Spring 代理访问时浏览器是同源请求，基本用不到 CORS。
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8090,http://127.0.0.1:8090",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# 简单的内存滑动窗口限流：每个 IP 每分钟最多 RATE_LIMIT_PER_MINUTE 次。
# 注意：经 Spring 代理的请求来源 IP 都是 127.0.0.1，所以浏览器侧相当于全局限流；
# 单人本地演示够用，多用户上线时应改为网关限流或由可信代理透传真实 IP。
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "40"))
_RATE_WINDOW_SECONDS = 60
_rate_hits: dict[str, deque[float]] = defaultdict(deque)
FRIENDLY_ERROR = "AI 服务暂时不可用，请稍后再试"


def check_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    hits = _rate_hits[ip]
    while hits and now - hits[0] > _RATE_WINDOW_SECONDS:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")
    hits.append(now)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    game_name: str | None = None
    top_k: int = Field(default=4, ge=1, le=8)
    conversation_id: str | None = Field(default=None, max_length=64)


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: Literal["up", "down"]
    query: str = ""
    answer: str = ""
    reason: str = ""


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat")
async def api_chat(req: ChatRequest, _: None = Depends(check_rate_limit)):
    try:
        history = load_history(req.conversation_id)
        effective_query = await rewrite_query(req.query, history)
        result = await answer_question(effective_query, req.game_name, req.top_k)
        if req.conversation_id:
            save_turn(req.conversation_id, "user", req.query)
            save_turn(req.conversation_id, "assistant", result["answer"])
        return result
    except Exception:
        logger.exception("chat failed")
        raise HTTPException(status_code=502, detail=FRIENDLY_ERROR)


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest, _: None = Depends(check_rate_limit)):
    history = load_history(req.conversation_id)
    effective_query = await rewrite_query(req.query, history)

    async def gen():
        parts = []
        try:
            async for event, data in stream_answer(effective_query, req.game_name, req.top_k):
                if event == "delta":
                    parts.append(data.get("delta", ""))
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            if req.conversation_id and parts:
                save_turn(req.conversation_id, "user", req.query)
                save_turn(req.conversation_id, "assistant", "".join(parts))
        except Exception:
            logger.exception("stream chat failed")
            payload = json.dumps({"error": FRIENDLY_ERROR}, ensure_ascii=False)
            yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest, _: None = Depends(check_rate_limit)):
    path = BASE_DIR / "data" / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**req.model_dump(), "time": datetime.now(timezone.utc).isoformat()}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"ok": True}


class AgentChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    game_name: str | None = None
    max_steps: int = Field(default=3, ge=1, le=5)


@app.post("/api/agent/chat")
async def api_agent_chat(req: AgentChatRequest, _: None = Depends(check_rate_limit)):
    try:
        return await run_agent(req.query, req.game_name, req.max_steps)
    except Exception:
        logger.exception("agent chat failed")
        raise HTTPException(status_code=502, detail=FRIENDLY_ERROR)
