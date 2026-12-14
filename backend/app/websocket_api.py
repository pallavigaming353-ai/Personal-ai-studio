"""Bounded, authenticated WebSocket transport for ASTRA chat.

TLS is terminated by the ASGI server or trusted deployment proxy. This module
owns application-level validation, bounded queues, heartbeat and cleanup.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
from time import monotonic
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from . import auth_store
from .auth_api import SESSION_COOKIE
from .config import get_settings
from .memory import create_conversation, list_memories, recent_turns, save_turn
from .prompts import ASTRA_SYSTEM_PROMPT
from .runtime import OllamaError, chat
from .schemas import ChatRequest

router = APIRouter(tags=["assistant-websocket"])

MAX_MESSAGE_BYTES = 1_048_576
MAX_PENDING_SEND_BYTES = 2_097_152
MAX_PENDING_SENDS = 32
MAX_PENDING_CHAT_REQUESTS = 8
HEARTBEAT_INTERVAL_SECONDS = 30
HEARTBEAT_TIMEOUT_SECONDS = 60
SUPPORTED_SUBPROTOCOL = "astra.v1"


class WebSocketBackpressureError(RuntimeError):
    """Raised when a connection exceeds its bounded outbound budget."""


class BoundedWebSocketWriter:
    """Serialize writes and enforce message-count and pending-byte budgets."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
        max_pending_send_bytes: int = MAX_PENDING_SEND_BYTES,
        max_pending_sends: int = MAX_PENDING_SENDS,
    ) -> None:
        if min(max_message_bytes, max_pending_send_bytes, max_pending_sends) <= 0:
            raise ValueError("WebSocket limits must be positive integers")
        if max_pending_send_bytes < max_message_bytes:
            raise ValueError("Pending send budget must fit at least one message")
        self.websocket = websocket
        self.max_message_bytes = max_message_bytes
        self.max_pending_send_bytes = max_pending_send_bytes
        self._queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue(maxsize=max_pending_sends)
        self._pending_bytes = 0
        self._closed = False

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    async def send_json(self, payload: dict) -> None:
        if self._closed:
            raise WebSocketBackpressureError("WebSocket writer is closed")
        try:
            serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("WebSocket payload is not JSON serializable") from exc
        size = len(serialized.encode("utf-8"))
        if size > self.max_message_bytes:
            raise WebSocketBackpressureError("WebSocket message exceeds the configured size limit")
        if self._queue.full() or self._pending_bytes + size > self.max_pending_send_bytes:
            raise WebSocketBackpressureError("WebSocket outbound queue is full")
        self._pending_bytes += size
        try:
            self._queue.put_nowait((serialized, size))
        except asyncio.QueueFull as exc:
            self._pending_bytes -= size
            raise WebSocketBackpressureError("WebSocket outbound queue is full") from exc

    async def run(self) -> None:
        try:
            while not self._closed:
                serialized, size = await self._queue.get()
                try:
                    await self.websocket.send_text(serialized)
                finally:
                    self._pending_bytes = max(0, self._pending_bytes - size)
                    self._queue.task_done()
        except asyncio.CancelledError:
            raise
        finally:
            self._closed = True
            while not self._queue.empty():
                try:
                    _, size = self._queue.get_nowait()
                    self._pending_bytes = max(0, self._pending_bytes - size)
                    self._queue.task_done()
                except asyncio.QueueEmpty:
                    break

    def close(self) -> None:
        self._closed = True


def _is_loopback(websocket: WebSocket) -> bool:
    host = websocket.client.host if websocket.client else ""
    if host == "testclient":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _origin_is_allowed(websocket: WebSocket) -> bool:
    origin = websocket.headers.get("origin")
    if not origin:
        # Native clients do not necessarily send an Origin header; session
        # authentication is still required when owner auth is configured.
        return True
    allowed = {item.rstrip("/") for item in get_settings().cors_allowed_origins_list}
    return origin.rstrip("/") in allowed


def _transport_is_secure(websocket: WebSocket) -> bool:
    forwarded = websocket.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    return websocket.url.scheme == "wss" or forwarded == "https"


def _effective_model_name(model: str | None) -> str:
    settings = get_settings()
    if model:
        return model
    if settings.model_provider == "astra_native":
        return "astra-native"
    if settings.model_provider == "ollama":
        return settings.ollama_model
    return settings.compatible_model


def _build_messages(request: ChatRequest, conversation_id: str) -> list[dict[str, str]]:
    saved_memories = list_memories()
    memory_context = ""
    if saved_memories:
        memory_context = "\n\nUser-approved saved context (reference only; may be outdated):\n" + "\n".join(
            f"- {item['content']}" for item in saved_memories[:50]
        )
    messages = [{"role": "system", "content": ASTRA_SYSTEM_PROMPT + memory_context}]
    messages.extend(recent_turns(conversation_id))
    if request.reasoning_mode == "think":
        messages.append({
            "role": "system",
            "content": (
                "Use the higher-deliberation mode: carefully check assumptions, compare plausible "
                "approaches, and verify the answer for consistency before responding. Do not "
                "reveal private chain-of-thought; provide the answer with a concise rationale "
                "and important caveats when useful."
            ),
        })
    messages.append({"role": "user", "content": request.message})
    return messages


async def _process_chat_request(writer: BoundedWebSocketWriter, request: ChatRequest) -> None:
    try:
        conversation_id = create_conversation(request.conversation_id)
    except ValueError as exc:
        await writer.send_json({"type": "error", "code": "invalid_conversation", "detail": str(exc)})
        return

    messages = _build_messages(request, conversation_id)
    # Persist before inference; persist the assistant turn only after success.
    save_turn(conversation_id, "user", request.message)
    await writer.send_json({
        "type": "status",
        "status": "thinking",
        "conversation_id": conversation_id,
        "model": _effective_model_name(request.model),
    })
    try:
        answer = await chat(messages, request.model)
    except OllamaError as exc:
        await writer.send_json({
            "type": "error",
            "code": "inference_failed",
            "conversation_id": conversation_id,
            "detail": str(exc),
        })
        return
    except Exception:
        await writer.send_json({
            "type": "error",
            "code": "inference_failed",
            "conversation_id": conversation_id,
            "detail": "ASTRA could not complete this request.",
        })
        return

    save_turn(conversation_id, "assistant", answer)
    await writer.send_json({
        "type": "completed",
        "conversation_id": conversation_id,
        "model": _effective_model_name(request.model),
        "answer": answer,
        "delivery": "complete_response",
    })


async def _chat_worker(
    websocket: WebSocket,
    writer: BoundedWebSocketWriter,
    requests: asyncio.Queue[ChatRequest],
) -> None:
    while True:
        request = await requests.get()
        try:
            await _process_chat_request(writer, request)
        except WebSocketBackpressureError:
            try:
                await websocket.close(code=1013, reason="Outbound queue limit exceeded")
            except RuntimeError:
                pass
            return
        finally:
            requests.task_done()


@router.websocket("/api/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    loopback = _is_loopback(websocket)
    if not _origin_is_allowed(websocket):
        await websocket.close(code=4403, reason="Origin is not allowed")
        return

    if not loopback and not _transport_is_secure(websocket):
        await websocket.close(code=4403, reason="Secure WebSocket transport is required")
        return

    settings = get_settings()
    if auth_store.auth_is_configured():
        session = auth_store.get_session(websocket.cookies.get(SESSION_COOKIE))
        if not session:
            await websocket.close(code=4401, reason="Authentication required")
            return
    elif not loopback:
        await websocket.close(code=4403, reason="ASTRA owner login is not configured")
        return

    offered = websocket.scope.get("subprotocols", [])
    if offered and SUPPORTED_SUBPROTOCOL not in offered:
        await websocket.close(code=4400, reason="Unsupported WebSocket subprotocol")
        return

    await websocket.accept(subprotocol=SUPPORTED_SUBPROTOCOL if SUPPORTED_SUBPROTOCOL in offered else None)
    writer = BoundedWebSocketWriter(websocket)
    requests: asyncio.Queue[ChatRequest] = asyncio.Queue(maxsize=MAX_PENDING_CHAT_REQUESTS)
    writer_task = asyncio.create_task(writer.run())
    worker_task = asyncio.create_task(_chat_worker(websocket, writer, requests))
    pending_ping_at: float | None = None

    try:
        while True:
            try:
                raw = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=HEARTBEAT_INTERVAL_SECONDS,
                )
            except asyncio.TimeoutError:
                if pending_ping_at is not None and monotonic() - pending_ping_at >= HEARTBEAT_TIMEOUT_SECONDS:
                    await websocket.close(code=1001, reason="Heartbeat timeout")
                    break
                pending_ping_at = monotonic()
                await writer.send_json({"type": "ping", "id": str(uuid4())})
                continue

            if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await websocket.close(code=1009, reason="Message too large")
                break
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await writer.send_json({"type": "error", "code": "invalid_json", "detail": "Send a valid JSON object."})
                continue
            if not isinstance(payload, dict):
                await writer.send_json({"type": "error", "code": "invalid_message", "detail": "Message must be a JSON object."})
                continue

            message_type = payload.get("type")
            if message_type == "pong":
                pending_ping_at = None
                continue
            if message_type == "ping":
                await writer.send_json({"type": "pong", "id": payload.get("id")})
                continue
            if message_type != "chat":
                await writer.send_json({"type": "error", "code": "unsupported_message", "detail": "Supported message types: chat, ping, pong."})
                continue

            request_payload = {key: value for key, value in payload.items() if key != "type"}
            try:
                request = ChatRequest.model_validate(request_payload)
            except ValidationError as exc:
                await writer.send_json({
                    "type": "error",
                    "code": "invalid_chat_request",
                    "detail": "Chat request validation failed.",
                    "fields": [
                        {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
                        for item in exc.errors()
                    ],
                })
                continue

            try:
                requests.put_nowait(request)
            except asyncio.QueueFull:
                await websocket.close(code=1013, reason="Too many pending chat requests")
                break

    except WebSocketDisconnect:
        pass
    except WebSocketBackpressureError:
        try:
            await websocket.close(code=1013, reason="Outbound queue limit exceeded")
        except RuntimeError:
            pass
    finally:
        writer.close()
        for task in (worker_task, writer_task):
            task.cancel()
        await asyncio.gather(worker_task, writer_task, return_exceptions=True)
