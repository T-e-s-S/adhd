"""Local chat API. Run with python -m uvicorn backend.api:app --host 127.0.0.1."""

import json
import sqlite3
from contextlib import closing
from threading import Lock

import anyio
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agent import GenerationError
from .chat import chat_turn
from .history import load_messages, open_history
from .memory import open_memory
from .tools import build_monitoring_tools


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    message: str = Field(min_length=1, max_length=8192)


# Every client shares the same local conversation. Avoid generating two
# answers from the same history while the first turn is still in progress.
busy = Lock()


async def reserve_conversation():
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "A chat request is already in progress.")
    try:
        yield
    finally:
        busy.release()


app = FastAPI(title="ADHD local chat", dependencies=[Depends(reserve_conversation)])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def respond(message, on_text=None, on_tool_status=None):
    # Create and close SQLite connections in the worker that uses them.
    try:
        with closing(open_history()) as db, closing(open_memory()) as memories:
            return chat_turn(
                message, db, memories, messages=load_messages(db), tools=build_monitoring_tools(),
                on_text=on_text, on_tool_status=on_tool_status,
            )
    except GenerationError as error:
        raise HTTPException(502, "Ollama could not complete the reply.") from error
    except (sqlite3.Error, OSError) as error:
        raise HTTPException(503, "Conversation storage is unavailable.") from error


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    """Return one complete assistant reply."""
    return {"reply": respond(request.message)}


def event(kind, **data):
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


async def stream_events(message):
    # The agent is synchronous. A bounded channel lets the worker forward
    # callbacks while the HTTP response sends each event to the client.
    sender, receiver = anyio.create_memory_object_stream[str](8)

    def emit(kind, **data):
        anyio.from_thread.run(sender.send, event(kind, **data))

    def generate():
        try:
            respond(
                message,
                on_text=lambda text: emit("text", text=text),
                on_tool_status=lambda name, status: emit("tool", name=name, status=status),
            )
        except HTTPException as error:
            emit("error", detail=error.detail)
        else:
            emit("done")

    async def produce():
        async with sender:
            try:
                await anyio.to_thread.run_sync(generate, abandon_on_cancel=True)
            except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                # A disconnected client closed the channel.
                return

    async with anyio.create_task_group() as group:
        group.start_soon(produce)
        async with receiver:
            async for item in receiver:
                yield item


@app.post("/chat/stream", response_class=StreamingResponse)
async def stream_chat(request: ChatRequest):
    """Stream server-sent events for text, tool status, and a final done or error."""
    return StreamingResponse(
        stream_events(request.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
