import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from ollama import ChatResponse

from backend import history
from backend.agent import run_turn
from backend.tools import TOOLS


def answer(content):
    return ChatResponse(message={"role": "assistant", "content": content})


def requests(*calls):
    return ChatResponse(message={
        "role": "assistant",
        "tool_calls": [
            {"function": {"name": name, "arguments": arguments}}
            for name, arguments in calls
        ],
    })


def double(value):
    return value * 2


class AgentTests(unittest.TestCase):
    def test_plain_reply_uses_history_and_returns_only_new_messages(self):
        previous = [{"role": "system", "content": "Be concise."}]
        chat = Mock(return_value=answer("Hello"))
        turn = run_turn("Hi", previous, model="test", tools=TOOLS, chat=chat)
        self.assertEqual(turn, [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ])
        chat.assert_called_once_with(model="test", messages=previous + turn[:1],
                                     tools=list(TOOLS.values()))
        self.assertEqual(len(previous), 1)

    def test_batch_followup_and_sqlite_restart(self):
        chat = Mock(side_effect=[
            requests(("double", {"value": 2}), ("double", {"value": 3})),
            requests(("double", {"value": 6})),
            answer("12"),
        ])
        turn = run_turn("Calculate", [], model="test", tools={"double": double},
                        max_tool_iterations=2, chat=chat)
        self.assertEqual([m["role"] for m in turn],
                         ["user", "assistant", "tool", "tool", "assistant", "tool", "assistant"])
        self.assertEqual([json.loads(m["content"]) for m in turn if m["role"] == "tool"],
                         [4, 6, 12])
        second, final = chat.call_args_list[1:]
        self.assertEqual(second.kwargs["messages"], turn[:4])
        self.assertEqual(second.kwargs["tools"], [double])
        self.assertEqual(final.kwargs["messages"], turn[:6])
        self.assertEqual(final.kwargs["tools"], [])

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(history, "__file__", str(Path(directory) / "history.py")):
                with closing(history.open_history()) as db:
                    history.save_turn(db, turn)
                with closing(history.open_history()) as db:
                    self.assertEqual(history.load_messages(db), turn)

    def test_errors_become_results_and_remaining_calls_still_run(self):
        def broken():
            raise RuntimeError("measurement failed")

        chat = Mock(side_effect=[
            requests(("unregistered", {}), ("broken", {}), ("double", {}), ("double", {"value": 4})),
            answer("One result was 8."),
        ])
        turn = run_turn("Try tools", [], model="test", tools={"double": double, "broken": broken},
                        chat=chat)
        results = [json.loads(m["content"]) for m in turn if m["role"] == "tool"]
        self.assertIn("unregistered", results[0]["error"])
        self.assertIn("measurement failed", results[1]["error"])
        self.assertIn("TypeError", results[2]["error"])
        self.assertEqual(results[3], 8)
        self.assertEqual(chat.call_args.kwargs["messages"], turn[:-1])

    def test_repeated_requests_stop_at_limit(self):
        tool = Mock(return_value=1)
        chat = Mock(return_value=requests(("repeat", {})))
        turn = run_turn("Loop", [], model="test", tools={"repeat": tool},
                        max_tool_iterations=2, chat=chat)
        self.assertEqual(tool.call_count, 2)
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(chat.call_args.kwargs["tools"], [])
        self.assertEqual(turn[-1]["role"], "assistant")
        self.assertIn("Stopped", turn[-1]["content"])
        self.assertNotIn("tool_calls", turn[-1])

    def test_zero_disables_tools_and_negative_budget_is_rejected(self):
        chat = Mock(return_value=answer("Hello"))
        run_turn("Hi", [], model="test", tools=TOOLS, max_tool_iterations=0, chat=chat)
        self.assertEqual(chat.call_args.kwargs["tools"], [])
        with self.assertRaises(ValueError):
            run_turn("Hi", [], model="test", tools=TOOLS, max_tool_iterations=-1, chat=chat)
        self.assertEqual(chat.call_count, 1)

    def test_registered_ram_tool_supplies_a_live_reading(self):
        chat = Mock(side_effect=[requests(("get_ram_usage", {})), answer("Done")])
        turn = run_turn("Measure RAM", [], model="test", tools=TOOLS, chat=chat)
        self.assertEqual(turn[2]["tool_name"], "get_ram_usage")
        reading = json.loads(turn[2]["content"])
        self.assertGreater(reading["total_ram"], 0)
        self.assertIn("usage_percentage", reading)


if __name__ == "__main__":
    unittest.main()
