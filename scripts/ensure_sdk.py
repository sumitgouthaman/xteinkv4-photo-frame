"""PlatformIO pre-build hook: automatically clones FreeInk SDK if not present."""

import os
import re
import subprocess

Import("env")  # noqa: F821  (injected by PlatformIO SCons)

project_dir = env["PROJECT_DIR"]  # noqa: F821
sdk_dir = os.path.join(project_dir, "freeink-sdk")
board_cfg = os.path.join(sdk_dir, "libs", "hardware", "BoardConfig", "library.json")

if not os.path.isfile(board_cfg):
    print("[ensure_sdk] Cloning Free-Ink/freeink-sdk into ./freeink-sdk ...")
    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/Free-Ink/freeink-sdk.git",
            sdk_dir,
        ]
    )

raw_version = os.environ.get("FIRMWARE_VERSION", "").strip()
if not raw_version:
    try:
        raw_version = subprocess.check_output(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=project_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        raw_version = ""

safe_version = re.sub(r"[^A-Za-z0-9._+-]", "", raw_version) or "dev"
env.Append(CPPDEFINES=[("FIRMWARE_VERSION_RAW", safe_version)])  # noqa: F821
print(f"[ensure_sdk] Embedding FIRMWARE_VERSION={safe_version}")

