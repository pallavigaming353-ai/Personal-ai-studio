import asyncio
import json

import pytest

from app.websocket_api import (
    BoundedWebSocketWriter,
    WebSocketBackpressureError,
)


class FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_text(self, value):
        self.sent.append(value)


def test_writer_enforces_positive_and_consistent_limits():
    socket = FakeWebSocket()
    with pytest.raises(ValueError, match="positive"):
        BoundedWebSocketWriter(socket, max_message_bytes=0)
    with pytest.raises(ValueError, match="fit at least one"):
        BoundedWebSocketWriter(
            socket,
            max_message_bytes=100,
            max_pending_send_bytes=99,
        )


def test_writer_rejects_message_larger_than_limit():
    async def run():
        writer = BoundedWebSocketWriter(
            FakeWebSocket(),
            max_message_bytes=10,
            max_pending_send_bytes=20,
        )
        with pytest.raises(WebSocketBackpressureError, match="size limit"):
            await writer.send_json({"message": "this is too large"})
    asyncio.run(run())


def test_writer_enforces_pending_message_count():
    async def run():
        writer = BoundedWebSocketWriter(
            FakeWebSocket(),
            max_message_bytes=100,
            max_pending_send_bytes=200,
            max_pending_sends=1,
        )
        await writer.send_json({"type": "one"})
        with pytest.raises(WebSocketBackpressureError, match="queue is full"):
            await writer.send_json({"type": "two"})
    asyncio.run(run())


def test_writer_serializes_unicode_and_releases_pending_byte_budget():
    async def run():
        socket = FakeWebSocket()
        writer = BoundedWebSocketWriter(
            socket,
            max_message_bytes=100,
            max_pending_send_bytes=200,
            max_pending_sends=2,
        )
        await writer.send_json({"answer": "नमस्ते"})
        assert writer.pending_bytes > 0
        task = asyncio.create_task(writer.run())
        await asyncio.wait_for(writer._queue.join(), timeout=1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert json.loads(socket.sent[0]) == {"answer": "नमस्ते"}
        assert writer.pending_bytes == 0
    asyncio.run(run())
