"""USB bridge for the Waveshare dashboard. Run with python -m backend.waveshare --port PORT."""

import argparse
import json
import time
import unicodedata

import httpx
import psutil
import serial

from .tools import build_monitoring_tools


API = "http://127.0.0.1:8000"
DISPLAY_LIMIT = 600
# Same order as the four tiles in dashboard.cpp.
READINGS = {
    b"CPU": ("get_cpu_usage", "cpu_usage_percent"),
    b"RAM": ("get_ram_usage", "usage_percentage"),
    b"DISK": ("get_disk_usage", "usage_percent"),
    b"BATTERY": ("get_battery_status", "charge_percent"),
}
QUESTIONS = {
    b"CPU": "What is my current CPU usage? Call get_top_processes to identify the busiest process.",
    b"RAM": "How much RAM is used and available on my laptop right now?",
    b"DISK": "How much disk space is used and free on my root filesystem right now?",
    b"BATTERY": "What is my laptop's battery charge, power source and time remaining?",
}
TOOL_LABELS = {
    "get_cpu_usage": "CPU",
    "get_ram_usage": "RAM",
    "get_disk_usage": "disk",
    "get_battery_status": "battery",
    "get_top_processes": "processes",
    "get_gpu_usage": "GPU",
}


def read_sensor(tools, name):
    try:
        return tools[name]()
    except (KeyError, TypeError, ValueError, OSError, psutil.Error):
        return {"error": "Reading unavailable"}


def stats(tools):
    """Read the four tiles in display order. -1 means unavailable, 0 is a reading."""
    values = []
    for name, key in READINGS.values():
        value = read_sensor(tools, name).get(key)
        valid = isinstance(value, (float, int)) and 0 <= value <= 100
        values.append(str(round(value)) if valid else "-1")
    return "STATS " + " ".join(values)


def live_question(button, tools):
    # Qwen can otherwise reuse an earlier turn without asking for a new reading.
    name, _ = READINGS[button]
    reading = read_sensor(tools, name)
    return (
        f"{QUESTIONS[button]} Fresh laptop reading from {name}: {json.dumps(reading)}. "
        "Use this measurement, ignore older readings and report missing values as unavailable."
    )


def display_text(text):
    # The built-in font is ASCII. Never let model output create a serial command.
    return "".join(
        char if " " <= char <= "~" else " "
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def events(response):
    """Read the single-line JSON events emitted by backend.api.event."""
    kind = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            kind = line[7:]
        elif line.startswith("data: ") and kind:
            data = json.loads(line[6:])
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            yield kind, data
            kind = None


def stream_answer(client, question, send):
    prompt = question + " Answer in plain text in under 35 words for a small screen."
    remaining = DISPLAY_LIMIT - 3  # Reserve space for an ellipsis.
    has_text = False
    try:
        with client.stream("POST", "/chat/stream", json={"message": prompt}) as response:
            if response.status_code == 409:
                send("ERROR ADHD is busy. Try again shortly.")
                return
            response.raise_for_status()
            for kind, data in events(response):
                if kind == "tool" and data.get("status") == "running":
                    send("TOOL Checking " + TOOL_LABELS.get(data["name"], "system"))
                elif kind == "text" and remaining >= 0:
                    text = display_text(data["text"])
                    fragment = text[:remaining]
                    has_text = has_text or bool(fragment.strip())
                    remaining -= len(text)
                    if remaining < 0:
                        fragment += "..."
                    for start in range(0, len(fragment), 80):
                        send("TEXT " + fragment[start:start + 80])
                    # Keep consuming the stream even when the screen is full.
                    # The agent still needs to finish and save the complete turn.
                elif kind == "done":
                    send("DONE" if has_text else "ERROR Qwen returned no text. Please try again.")
                    return
                elif kind == "error":
                    send("ERROR Chat failed. Check Ollama and the ADHD server.")
                    return
    except httpx.HTTPError:
        send("ERROR Cannot reach ADHD. Check the local API on port 8000.")
        return
    except (KeyError, TypeError, ValueError):
        send("ERROR Invalid response from ADHD.")
        return
    send("ERROR The reply ended early. Try again.")


def serve(port, client):
    """Handle one USB connection. Only the four preset questions can start chat."""
    def send(payload):
        port.write(f"ADHD1 {payload}\n".encode("ascii"))

    tools = build_monitoring_tools()
    ready = False
    discard = False
    # A blocking read joins partial USB packets. Discard oversized lines in full.
    while chunk := port.read_until(size=128):
        if not chunk.endswith(b"\n"):
            discard = True
            continue
        if discard:
            discard = False
            continue
        line = chunk.rstrip(b"\r\n")
        if line == b"ADHD1 READY":
            send(stats(tools))
            ready = True
        elif ready and line.startswith(b"ADHD1 ASK "):
            button = line.removeprefix(b"ADHD1 ASK ")
            if button in READINGS:
                ready = False
                stream_answer(client, live_question(button, tools), send)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="e.g. /dev/ttyACM0 or COM3")
    args = parser.parse_args()
    port = serial.Serial(baudrate=115200, write_timeout=2)
    port.dtr = port.rts = False
    port.port = args.port
    try:
        with httpx.Client(base_url=API, timeout=90, trust_env=False) as client:
            while True:
                try:
                    with port:
                        print(f"Listening on {args.port} for the ADHD dashboard. Ctrl+C to stop.")
                        serve(port, client)
                except serial.SerialException as error:
                    print(f"USB unavailable ({error}). Retrying in 3 seconds.")
                    time.sleep(3)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
