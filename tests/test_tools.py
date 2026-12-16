import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from ollama import ChatResponse

from backend import tools
from backend.agent import run_turn


class MonitoringTests(unittest.TestCase):
    @patch("backend.tools.psutil.cpu_percent", return_value=12.5)
    def test_cpu_uses_a_timed_sample(self, cpu_percent):
        self.assertEqual(tools.get_cpu_usage(), {"cpu_usage_percent": 12.5})
        cpu_percent.assert_called_once_with(interval=tools.SAMPLE_SECONDS)
        self.assertGreater(tools.SAMPLE_SECONDS, 0)

    @patch("backend.tools.subprocess.run")
    def test_gpu_preserves_zero_and_handles_missing_sensors_per_device(self, run):
        run.return_value.stdout = (
            "0, NVIDIA A, 0, 1024, 8192, 51\n"
            "1, NVIDIA B, 42, N/A, 4096, [Not Supported]\n"
        )
        first, second = tools.get_gpu_usage()["gpus"]
        self.assertEqual(first, {
            "index": 0, "name": "NVIDIA A", "gpu_usage_percent": 0,
            "vram_used_mib": 1024, "vram_total_mib": 8192, "temperature_celsius": 51,
        })
        self.assertEqual(second["gpu_usage_percent"], 42)
        self.assertIsNone(second["vram_used_mib"])
        self.assertIsNone(second["temperature_celsius"])
        self.assertEqual(run.call_args.args[0][0], "nvidia-smi")
        self.assertGreater(run.call_args.kwargs["timeout"], 0)
        self.assertTrue(run.call_args.kwargs["check"])

    @patch("backend.tools.subprocess.run")
    def test_gpu_command_failures(self, run):
        for failure in (
            FileNotFoundError(),
            subprocess.TimeoutExpired("nvidia-smi", 5),
            subprocess.CalledProcessError(9, "nvidia-smi"),
        ):
            with self.subTest(failure=failure):
                run.side_effect = failure
                self.assertIn("error", tools.get_gpu_usage())

    @patch("backend.tools.subprocess.run")
    def test_missing_gpu_and_malformed_readings(self, run):
        for output in ("", "No devices were found", "incomplete", "0, GPU, bad, 0, 4096, 45"):
            with self.subTest(output=output):
                run.return_value.stdout = output
                self.assertIn("error", tools.get_gpu_usage())

    @patch("backend.tools.psutil.sensors_battery")
    def test_battery_readings(self, sensor):
        sensor.return_value = None
        self.assertIn("error", tools.get_battery_status())
        sensor.return_value = SimpleNamespace(percent=42.54, power_plugged=False, secsleft=3600)
        self.assertEqual(tools.get_battery_status(), {
            "charge_percent": 42.5, "power_plugged": False, "remaining_seconds": 3600,
        })
        for sentinel in (psutil.POWER_TIME_UNKNOWN, psutil.POWER_TIME_UNLIMITED):
            sensor.return_value.secsleft = sentinel
            self.assertIsNone(tools.get_battery_status()["remaining_seconds"])

    @patch("backend.tools.psutil.disk_usage")
    def test_disk_reports_root_in_gib(self, disk_usage):
        gib = 1024**3
        disk_usage.return_value = SimpleNamespace(total=10*gib, used=4*gib, free=6*gib, percent=40)
        self.assertEqual(tools.get_disk_usage(), {
            "path": "/", "total_gib": 10, "used_gib": 4, "free_gib": 6, "usage_percent": 40,
        })
        disk_usage.assert_called_once_with("/")

    @patch("backend.tools.time.sleep")
    @patch("backend.tools.psutil.process_iter")
    def test_top_processes_share_sampling_delay_and_skip_unreadable_processes(self, process_iter, sleep):
        processes = []
        for pid, usage in enumerate([5, 20, 20, 30, 110, 10], start=1):
            process = Mock(pid=pid)
            process.name.return_value = f"process-{pid}"
            process.cpu_percent.side_effect = [0, usage]
            process.memory_info.return_value.rss = pid * 1024**2
            processes.append(process)
        denied = Mock()
        denied.cpu_percent.side_effect = psutil.AccessDenied(7)
        exited = Mock()
        exited.cpu_percent.side_effect = [0, psutil.NoSuchProcess(8)]
        process_iter.return_value = [denied, exited, *processes]
        top = tools.get_top_processes()["top_by_cpu"]
        sleep.assert_called_once_with(tools.SAMPLE_SECONDS)
        self.assertEqual([row["pid"] for row in top], [5, 4, 3, 2, 6])
        self.assertEqual(top[0], {
            "pid": 5, "name": "process-5", "cpu_percent": 110, "ram_rss_mib": 5,
        })

    @patch("backend.tools.psutil.cpu_percent", return_value=18)
    @patch("backend.tools.subprocess.run", side_effect=FileNotFoundError())
    def test_agent_returns_all_readings_when_gpu_is_unavailable(self, run, cpu_percent):
        names = ["get_gpu_usage", "get_cpu_usage"]
        chat = Mock(side_effect=[
            [ChatResponse(done=True, message={
                "role": "assistant",
                "tool_calls": [{"function": {"name": name, "arguments": {}}} for name in names],
            })],
            [ChatResponse(done=True, message={"role": "assistant", "content": "GPU unavailable. CPU 18%."})],
        ])
        turn = run_turn("How busy are my GPU and CPU?", [], model="test", tools=tools.TOOLS, chat=chat)
        results = chat.call_args.kwargs["messages"][2:]
        self.assertEqual([message["tool_name"] for message in results], names)
        self.assertIn("error", json.loads(results[0]["content"]))
        self.assertEqual(json.loads(results[1]["content"]), {"cpu_usage_percent": 18})
        self.assertEqual(turn[-1]["content"], "GPU unavailable. CPU 18%.")
