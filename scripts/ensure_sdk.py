"""PlatformIO pre-build hook: automatically clones FreeInk SDK if not present."""

import os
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
