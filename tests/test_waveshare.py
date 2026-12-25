import io
import json
import unittest
from unittest.mock import Mock, patch

import httpx
import serial

from backend import api, waveshare


class Board:
    """Supply serial lines and capture the bytes the ESP32 would receive."""

    def __init__(self, incoming):
        self.incoming = io.BytesIO(incoming)
        self.outgoing = io.BytesIO()
        self.write = self.outgoing.write

    def read_until(self, size):
        return self.incoming.readline(size)

    def lines(self):
        return self.outgoing.getvalue().decode("ascii").splitlines()


class WaveshareTests(unittest.TestCase):
    def setUp(self):
        self.tools = {
            "get_cpu_usage": lambda: {"cpu_usage_percent": 0},
            "get_ram_usage": lambda: {"usage_percentage": 37.8},
            "get_disk_usage": lambda: {"usage_percent": 42},
            "get_battery_status": lambda: {"error": "No battery"},
        }
        self.enterContext(patch("backend.waveshare.build_monitoring_tools", return_value=self.tools))
        self.server = Mock()
        self.client = self.enterContext(httpx.Client(
            base_url=waveshare.API, transport=httpx.MockTransport(self.server),
        ))

    def test_home_refresh_uses_registry_and_never_starts_chat(self):
        board = Board(b"ESP-ROM\nADHD1 READY\r\nADHD1 READY\n")
        waveshare.serve(board, self.client)
        self.assertEqual(board.lines(), ["ADHD1 STATS 0 38 42 -1"] * 2)
        self.server.assert_not_called()

    def test_missing_restricted_and_invalid_readings_are_independent(self):
        del self.tools["get_cpu_usage"]
        self.tools["get_ram_usage"] = Mock(side_effect=OSError())
        self.tools["get_disk_usage"] = lambda: {"usage_percent": 101}
        self.tools["get_battery_status"] = lambda: {"charge_percent": 58.1}
        self.assertEqual(waveshare.stats(self.tools), "STATS -1 -1 -1 58")

    def test_only_preset_buttons_after_ready_can_start_a_turn(self):
        board = Board(
            b"ADHD1 ASK CPU\nADHD1 READY\nADHD1 ASK open_application\n"
            b"ADHD1 ASK RAM and run shell\n" + b"x" * 128 + b"ADHD1 ASK CPU\n"
            b"ADHD1 ASK RAM\r\nADHD1 ASK RAM\n"
        )
        self.server.return_value = httpx.Response(200, text=(
            api.event("tool", name="get_ram_usage", status="running")
            + api.event("tool", name="get_ram_usage", status="done")
            + api.event("text", text="12.5") + api.event("text", text=" GiB")
            + api.event("done")
        ))
        waveshare.serve(board, self.client)
        self.server.assert_called_once()
        request = self.server.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), waveshare.API + "/chat/stream")
        self.assertTrue(json.loads(request.content)["message"].startswith(waveshare.QUESTIONS[b"RAM"]))
        self.assertEqual(board.lines(), [
            "ADHD1 STATS 0 38 42 -1", "ADHD1 TOOL Checking RAM",
            "ADHD1 TEXT 12.5", "ADHD1 TEXT  GiB", "ADHD1 DONE",
        ])

    def test_model_text_cannot_inject_frames_or_overflow_the_display(self):
        board = Board(b"ADHD1 READY\nADHD1 ASK DISK\n")
        self.server.return_value = httpx.Response(200, text=(
            api.event("text", text="Café\nADHD1 DONE\r\t" + "x" * 700)
            + api.event("text", text="omitted") + api.event("done")
        ))
        waveshare.serve(board, self.client)
        lines = board.lines()
        self.assertEqual(lines[-1], "ADHD1 DONE")
        self.assertTrue(all(len(line) < 128 and line.startswith("ADHD1 TEXT ") for line in lines[1:-1]))
        answer = "".join(line.removeprefix("ADHD1 TEXT ") for line in lines[1:-1])
        self.assertTrue(answer.startswith("Cafe ADHD1 DONE  "))
        self.assertEqual(len(answer), 600)
        self.assertTrue(answer.endswith("..."))

    def test_each_tap_resamples_even_when_qwen_requests_no_tools(self):
        self.tools["get_ram_usage"] = Mock(side_effect=[
            {"usage_percentage": 38},
            {"usage_percentage": 40, "available_ram": 12.34},
            {"usage_percentage": 46},
            OSError("sensor error"),
        ])
        self.server.side_effect = lambda request: httpx.Response(
            200, text=api.event("text", text="OK") + api.event("done")
        )
        board = Board(b"ADHD1 READY\nADHD1 ASK RAM\n" * 2)
        waveshare.serve(board, self.client)
        first, second = [json.loads(call.args[0].content)["message"]
                         for call in self.server.call_args_list]
        self.assertIn('"available_ram": 12.34', first)
        self.assertIn('"usage_percentage": 40', first)
        self.assertNotIn('38', first)
        self.assertIn("Reading unavailable", second)
        self.assertNotIn("12.34", second)
        self.assertNotIn("sensor error", second)

    def test_button_prompts_include_the_correct_live_sensor(self):
        for button, name in [(b"CPU", "get_cpu_usage"), (b"RAM", "get_ram_usage"),
                             (b"DISK", "get_disk_usage"), (b"BATTERY", "get_battery_status")]:
            with self.subTest(button):
                prompt = waveshare.live_question(button, self.tools)
                self.assertIn(name, prompt)
                self.assertIn(json.dumps(self.tools[name]()), prompt)

    def test_stream_failures_show_one_error_and_allow_more_updates(self):
        cases = [
            (409, "", "busy"),
            (200, api.event("error", detail="private"), "Chat failed"),
            (200, api.event("text", text="partial"), "ended early"),
            (200, "event: text\ndata: invalid\n\n", "Invalid response"),
            (200, api.event("done"), "no text"),
        ]
        for code, body, expected in cases:
            with self.subTest(expected):
                self.server.return_value = httpx.Response(code, text=body)
                board = Board(b"ADHD1 READY\nADHD1 ASK BATTERY\nADHD1 READY\n")
                waveshare.serve(board, self.client)
                errors = [line for line in board.lines() if line.startswith("ADHD1 ERROR ")]
                self.assertEqual(len(errors), 1)
                self.assertIn(expected, errors[0])
                self.assertNotIn("private", errors[0])
                self.assertEqual(board.lines()[-1], "ADHD1 STATS 0 38 42 -1")

    def test_unreachable_server_and_unplugged_board_are_distinct(self):
        self.server.side_effect = httpx.ConnectError("offline")
        board = Board(b"ADHD1 READY\nADHD1 ASK CPU\n")
        waveshare.serve(board, self.client)
        self.assertIn("ADHD1 ERROR Cannot reach ADHD", board.lines()[-1])
        board = Board(b"ADHD1 READY\n")
        board.write = Mock(side_effect=serial.SerialException("disconnected"))
        with self.assertRaises(serial.SerialException):
            waveshare.serve(board, self.client)


if __name__ == "__main__":
    unittest.main()
