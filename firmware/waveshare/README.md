# ADHD on the Waveshare 1.75-inch AMOLED

The ESP32 draws the dashboard and reports taps over USB. Your laptop takes the
measurements, runs Qwen and stores chat history. No Wi-Fi credentials are needed.

This targets the **standard ESP32-S3-Touch-AMOLED-1.75** with a 466 × 466
CO5300 display, CST9217 touch, 16 MB flash and 8 MB PSRAM. The 1.75C is a
different board. The pin assignments, display setup, USB settings and upload
guard come from [waveshare-ide at 0e57be9](https://github.com/T-e-s-S/waveshare-ide/tree/0e57be9).
The original Windows project and its backups stay separate.

## Build on Ubuntu

Run these commands from the ADHD project root. Keep the board toolchain in a
separate Python environment so its dependencies stay separate from FastAPI.
The first build downloads the compiler and libraries and needs internet access.

```bash
.venv/bin/python -m pip install -r requirements.txt
python3 -m venv .venv/waveshare
.venv/waveshare/bin/python -m pip install pioarduino==6.2.0
export PLATFORMIO_CORE_DIR="$PWD/.venv/waveshare/core"
python3 firmware/waveshare/scripts/fetch_gfx.py
.venv/waveshare/bin/pio run -d firmware/waveshare -e adhd
```

`fetch_gfx.py` checks the SHA-256 digest of each graphics file against
[`gfx.json`](scripts/gfx.json). The source is the [pinned Waveshare GFX library](https://github.com/waveshareteam/ESP32-S3-Touch-AMOLED-1.75/tree/e4344e70c2fa78a13e8a06566507f1ba8af6672a/examples/arduino/libraries/GFX_Library_for_Arduino).
The build writes `firmware/waveshare/.pio/build/adhd/firmware.bin` locally.
Building leaves the connected device unchanged.

## Install on the board

The previous HELLO WORLD sketch cannot receive dashboard messages. Plug the
board into a USB data cable and identify its port. Compare the list before
and after plugging it in if several devices appear.

```bash
.venv/bin/python -m serial.tools.list_ports -v
```

On Ubuntu, if the bridge reports `Permission denied`, grant your account access
to the identified board for this connection. Replace the example port with
the one you just checked. This permission expires when the device is unplugged.

```bash
sudo setfacl -m "u:$USER:rw" /dev/ttyACM0
```

**Uploading replaces the firmware and writes a partition table.** Check the
physical model and keep the verified factory backup from the Windows setup.
That backup was ignored by Git, so cloning the repository does not bring it
over. Close the USB bridge and any serial monitor before uploading.

Only run the following when ready to flash. Replace `/dev/ttyACM0` with the
actual port. The approval variable applies to this single command. The project
guard blocks upload by default and always blocks erase targets.

```bash
export PLATFORMIO_CORE_DIR="$PWD/.venv/waveshare/core"
WAVESHARE_APPROVED_UPLOAD=adhd .venv/waveshare/bin/pio run -d firmware/waveshare -e adhd -t upload --upload-port /dev/ttyACM0
```

## Run the dashboard

If the dashboard firmware is already installed, skip the upload. After
reconnecting USB, check the port and access as described above.

Start the existing API in one terminal with Ollama running locally.

```bash
.venv/bin/python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the USB bridge with the board's port. If the
port changed after uploading, list the ports again. Press Ctrl+C to stop.

```bash
.venv/bin/python -m backend.waveshare --port /dev/ttyACM0
```

| On the screen | What happens |
| --- | --- |
| Home | CPU usage, RAM usage, root disk usage and laptop battery charge refresh every three seconds. A missing measurement shows `--`. |
| Tap a tile | The bridge sends the corresponding preset question to ADHD. CPU also asks which process is busiest. |
| Answer | Tool status and text arrive as Qwen works. Once finished, tap for the next page or to return home. |
| Waiting for USB | Check the cable, port, firmware and bridge. Readings expire after ten seconds without updates. |
| Touch offline | The touch controller failed to start. The read-only measurements can still update. |
| Chat error | Check FastAPI and Ollama. The home readings work independently of chat. |

## How a tap travels

```text
ESP32             Python USB bridge            Local FastAPI
  READY  ------>  read monitoring tools
  STATS  <------  send four percentages

  ASK RAM ----->  measure RAM and ask     -->  POST /chat/stream
  TOOL   <------  show status if needed   <--  Qwen requests extra tools
  TEXT   <------  show answer pieces      <--  Qwen explains the result
  DONE   <------  enable page taps        <--  completed turn saved to SQLite
```

[main.cpp](src/main.cpp) handles USB and touch interrupts.
[dashboard.cpp](src/dashboard.cpp) draws the screens and processes one line at
a time. Each line starts with `ADHD1 ` and ends with a newline at 115200 baud.
For example, `ADHD1 STATS 12 38 49 -1` means 12% CPU, 38% RAM, 49% disk
and no battery reading.

[waveshare.py](../../backend/waveshare.py) accepts only the four button names
after a home refresh. It uses ADHD's read-only monitoring registry for the
tiles. Refreshing the screen never calls Qwen or saves a message. Each tap
takes a new measurement and includes it in the preset question, so Qwen has
fresh data even if it skips a tool call. Taps use the same chat history and
memory context as the local API, so connect a trusted
board and keep the screen somewhere private. The board shows up to 600 ASCII
characters. ADHD saves the full completed exchange on the laptop.

Run the Python tests without a board using
`.venv/bin/python -m unittest discover -s tests`. For a physical check, confirm
all four tiles fit, tap RAM, check that the answer is about RAM, then tap back
home and unplug USB to check that stale readings disappear if the board stays
powered.
