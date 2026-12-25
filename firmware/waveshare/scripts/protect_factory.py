"""Block writes by default; allow a specifically approved ADHD firmware upload."""
import os
from SCons.Script import COMMAND_LINE_TARGETS, Exit, Import

Import("env")

blocked = [target for target in COMMAND_LINE_TARGETS
           if "upload" in target.lower() or "erase" in target.lower()]
approved_upload = (
    blocked == ["upload"]
    and env["PIOENV"] == "adhd"
    and os.environ.get("WAVESHARE_APPROVED_UPLOAD") == "adhd"
)
if blocked and not approved_upload:
    print("Factory firmware protection: upload/erase is disabled in this project.")
    print("Upload remains blocked until the user explicitly approves flashing this build.")
    Exit(1)
