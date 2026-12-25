"""Restore the board-specific subset of Waveshare GFX from the pinned upstream."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
REVISION = "e4344e70c2fa78a13e8a06566507f1ba8af6672a"
URL = (
    f"https://raw.githubusercontent.com/waveshareteam/ESP32-S3-Touch-AMOLED-1.75/{REVISION}/"
    "examples/arduino/libraries/GFX_Library_for_Arduino/"
)


def fetch(item):
    relative, digest = item
    target = ROOT / "lib" / "WaveshareGFX" / relative
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return
    with urlopen(URL + relative, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected content for {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


if __name__ == "__main__":
    manifest = json.loads((ROOT / "scripts/gfx.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(fetch, manifest.items()))
    print(f"Verified {len(manifest)} Waveshare GFX files.")
