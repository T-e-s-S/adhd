import asyncio
import json
import tempfile
import unittest
from contextlib import closing
from functools import partial
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import httpx
from ollama import ChatResponse

from backend import api, history, memory
from backend.agent import run_turn


def chunk(text="", *, tool=None, done=False):
    message = {"role": "assistant", "content": text}
    if tool:
        message["tool_calls"] = [{"function": {"name": tool, "arguments": {}}}]
    return ChatResponse(message=message, done=done)


def events(response):
    result = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.splitlines()
        result.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        for module in (history, memory):
            self.enterContext(patch.object(module, "__file__", str(Path(directory) / "module.py")))
        self.chat = Mock()
        self.enterContext(patch("backend.chat.run_turn", partial(run_turn, chat=self.chat)))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://127.0.0.1",
        ))

    def saved(self):
        with closing(history.open_history()) as db:
            return history.load_messages(db)

    async def test_json_reply_uses_existing_history_and_temporary_memory(self):
        with closing(history.open_history()) as db:
            history.save_turn(db, [{"role": "user", "content": "Hello"},
                                   {"role": "assistant", "content": "Hi"}])
        lookup = {"role": "tool", "tool_name": "memory_lookup", "content": "example"}
        self.chat.return_value = [chunk("Good "), chunk("morning", done=True)]
        with patch.object(memory, "memory_context", return_value=[lookup]):
            response = await self.client.post("/chat", json={"message": "  Ready?  "})
        self.assertEqual(response.json(), {"reply": "Good morning"})
        saved = self.saved()
        self.assertEqual([m["content"] for m in saved], ["Hello", "Hi", "Ready?", "Good morning"])
        self.assertEqual(self.chat.call_args.kwargs["messages"][1:], saved[:2] + [lookup, saved[2]])

    async def test_stream_tools_and_text_match_one_saved_turn(self):
        self.chat.side_effect = [
            [chunk(tool="get_ram_usage", done=True)],
            [chunk("RAM\n"), chunk("checked", done=True)],
        ]
        response = await self.client.post("/chat/stream", json={"message": "Check RAM"})
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(events(response), [
            ("tool", {"name": "get_ram_usage", "status": "running"}),
            ("tool", {"name": "get_ram_usage", "status": "done"}),
            ("text", {"text": "RAM\n"}),
            ("text", {"text": "checked"}),
            ("done", {}),
        ])
        saved = self.saved()
        self.assertEqual([m["role"] for m in saved], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(saved[-1]["content"], "RAM\nchecked")

    async def test_api_cannot_supply_permissions_or_execute_computer_tools(self):
        self.chat.side_effect = [
            [chunk(tool="open_application", done=True)], [chunk("Unavailable", done=True)],
        ]
        with patch("backend.computer.subprocess.Popen") as launch:
            response = await self.client.post("/chat", json={"message": "Open calculator"})
        self.assertEqual(response.status_code, 200)
        launch.assert_not_called()
        tools = self.chat.call_args.kwargs["tools"]
        self.assertEqual(len(tools), 6)
        self.assertTrue(all(tool.__name__.startswith("get_") for tool in tools))
        self.assertIn("Unknown tool", self.saved()[2]["content"])

    async def test_reject_invalid_requests_before_calling_ollama(self):
        for body in ({}, {"message": "  "}, {"message": "x" * 8193},
                     {"message": "test", "approved": True}):
            response = await self.client.post("/chat", json=body)
            self.assertEqual(response.status_code, 422)
        self.chat.assert_not_called()

    async def test_failure_does_not_persist_partial_turn_or_expose_error_details(self):
        self.chat.side_effect = [ConnectionError("sensitive"), [chunk("partial")]]
        response = await self.client.post("/chat", json={"message": "one"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("sensitive", response.text)
        stream = await self.client.post("/chat/stream", json={"message": "two"})
        self.assertEqual([name for name, data in events(stream)], ["text", "error"])
        self.assertEqual(self.saved(), [])

    async def test_busy_until_stream_finishes(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = Event()

        def reply():
            yield chunk("First")
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=5)
            yield chunk(" second", done=True)

        self.chat.return_value = reply()
        first = asyncio.create_task(self.client.post("/chat/stream", json={"message": "one"}))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            second = await self.client.post("/chat", json={"message": "two"})
            self.assertEqual(second.status_code, 409)
        finally:
            release.set()
            await first
        self.assertEqual(len(self.saved()), 2)

    async def test_disconnect_after_first_fragment_discards_unfinished_turn(self):
        release = Event()
        finished = Event()
        disconnected = asyncio.Event()
        bodies = []

        def reply():
            try:
                yield chunk("first")
                release.wait(timeout=5)
                yield chunk("second", done=True)
            finally:
                finished.set()

        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                bodies.append(message["body"])
                disconnected.set()

        self.chat.return_value = reply()
        response = await api.stream_chat(api.ChatRequest(message="one"))
        try:
            await asyncio.wait_for(response({"type": "http"}, receive, send), timeout=2)
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 2))
        self.assertEqual(bodies, [b'event: text\ndata: {"text": "first"}\n\n'])
        self.assertEqual(self.saved(), [])
