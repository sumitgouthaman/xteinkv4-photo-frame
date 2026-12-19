#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "fastapi>=0.115.0",
#   "pillow>=10.3.0",
#   "pillow-heif>=0.18.0",
#   "python-multipart>=0.0.12",
#   "pyyaml>=6.0.1",
#   "uvicorn>=0.32.0",
# ]
# ///
"""Xteink X4 Photo Frame Studio — local web UI with immediate `/processed` sync.

Launch with:

    uv run studio/app.py /path/to/sdcard
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

STUDIO_DIR = Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from imaging import COLOR_MODES, DITHER_MODES, render_dither_tile_png_worker
from state import (
    FRAME_CFG_FILENAME,
    STUDIO_PREFS_FILENAME,
    StudioManager,
)

STATIC_DIR = STUDIO_DIR / "static"
DEFAULT_PORT = 8420


def resolve_sd_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    markers = ("images", "processed", FRAME_CFG_FILENAME, STUDIO_PREFS_FILENAME)
    cwd = Path.cwd()
    if any((cwd / m).exists() for m in markers):
        return cwd
    parent = STUDIO_DIR.parent
    if any((parent / m).exists() for m in markers):
        return parent
    return cwd


def find_available_port(host: str, preferred_port: int, *, strict: bool) -> int:
    if strict:
        return preferred_port
    for candidate in range(preferred_port, preferred_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def create_app(sd_root: Path) -> FastAPI:
    manager = StudioManager(sd_root)
    manager.reconcile()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        manager.shutdown()

    app = FastAPI(title="Xteink X4 Photo Frame Studio", lifespan=lifespan)
    app.state.manager = manager

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return manager.get_state()

    @app.post("/api/images")
    async def upload_images(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        payload: list[tuple[str, bytes]] = []
        for f in files:
            content = await f.read()
            payload.append((f.filename or "photo.png", content))
        if not payload:
            raise HTTPException(status_code=400, detail="No files provided")
        return await asyncio.to_thread(manager.add_uploaded_images, payload)

    @app.patch("/api/images/{image_id}")
    async def update_image(image_id: str, patch: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            image = await asyncio.to_thread(manager.update_image_settings, image_id, patch)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"image": image, "state": manager.get_state()}

    @app.post("/api/images/{image_id}/reset-tone")
    async def reset_image_tone(image_id: str) -> dict[str, Any]:
        try:
            image = await asyncio.to_thread(manager.reset_image_tone, image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"image": image, "state": manager.get_state()}

    @app.post("/api/images/apply-style-all")
    async def apply_style_all(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        style_patch = body.get("style", body)
        if not isinstance(style_patch, dict):
            raise HTTPException(status_code=400, detail="Invalid style payload")
        include_tone = bool(body.get("include_tone", True))
        include_zoom = bool(body.get("include_zoom", False))
        save_as_default = bool(body.get("save_as_default", False))
        try:
            return await asyncio.to_thread(
                manager.apply_style_to_all,
                style_patch,
                include_tone=include_tone,
                include_zoom=include_zoom,
                save_as_default=save_as_default,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/images/{image_id}")
    async def delete_image(image_id: str) -> dict[str, Any]:
        try:
            state = await asyncio.to_thread(manager.delete_image, image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"state": state}

    @app.patch("/api/preferences")
    async def update_preferences(patch: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(manager.update_preferences, patch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/slideshow")
    async def update_slideshow(patch: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            slideshow = await asyncio.to_thread(manager.update_slideshow, patch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"slideshow": slideshow, "state": manager.get_state()}

    @app.get("/api/images/{image_id}/preview")
    async def preview_image(
        image_id: str,
        v: str | None = Query(default=None),
        color_mode: str | None = Query(default=None),
        dither: str | None = Query(default=None),
        dither_strength: float | None = Query(default=None),
        rotation: int | None = Query(default=None),
        fit: str | None = Query(default=None),
        background: str | None = Query(default=None),
        zoom: float | None = Query(default=None),
        pan_x: float | None = Query(default=None),
        pan_y: float | None = Query(default=None),
        auto_contrast: bool | None = Query(default=None),
        auto_contrast_cutoff: float | None = Query(default=None),
        brightness: float | None = Query(default=None),
        contrast: float | None = Query(default=None),
        gamma: float | None = Query(default=None),
        sharpen: float | None = Query(default=None),
        invert: bool | None = Query(default=None),
    ) -> Response:
        overrides = {
            "color_mode": color_mode,
            "dither": dither,
            "dither_strength": dither_strength,
            "rotation": rotation,
            "fit": fit,
            "background": background,
            "zoom": zoom,
            "pan_x": pan_x,
            "pan_y": pan_y,
            "auto_contrast": auto_contrast,
            "auto_contrast_cutoff": auto_contrast_cutoff,
            "brightness": brightness,
            "contrast": contrast,
            "gamma": gamma,
            "sharpen": sharpen,
            "invert": invert,
        }
        has_overrides = any(val is not None for val in overrides.values())
        cache_header = (
            "private, max-age=86400, immutable" if (v and not has_overrides) else "no-store"
        )

        if not has_overrides:
            try:
                fast_png = await asyncio.to_thread(manager.get_saved_bmp_preview_png, image_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            if fast_png is not None:
                return Response(
                    content=fast_png,
                    media_type="image/png",
                    headers={"Cache-Control": cache_header},
                )

        try:
            gray_bytes, w, h, eff = await asyncio.to_thread(
                manager.get_framed_grayscale,
                image_id,
                overrides,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if eff.color_mode not in COLOR_MODES or eff.dither not in DITHER_MODES:
            raise HTTPException(status_code=400, detail="Invalid color_mode or dither")

        loop = asyncio.get_running_loop()
        executor = manager.get_executor()
        png_bytes = await loop.run_in_executor(
            executor,
            render_dither_tile_png_worker,
            gray_bytes,
            w,
            h,
            eff.color_mode,
            eff.dither,
            eff.dither_strength,
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": cache_header},
        )

    @app.get("/api/images/{image_id}/source")
    async def source_preview(
        image_id: str,
        rotation: int | None = Query(default=None),
    ) -> Response:
        try:
            jpeg_bytes = await asyncio.to_thread(manager.get_source_preview_jpeg, image_id, rotation)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Launch the Xteink X4 Photo Frame Studio local web server.",
    )
    p.add_argument(
        "sd_root",
        nargs="?",
        default=None,
        help="Path to the SD card root directory.",
    )
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    p.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port to bind (default: {DEFAULT_PORT}, auto-picks next free port if busy).",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser on launch.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sd_root = resolve_sd_root(args.sd_root)
    port = find_available_port(
        args.host,
        args.port if args.port is not None else DEFAULT_PORT,
        strict=args.port is not None,
    )

    app = create_app(sd_root)
    state_snapshot = app.state.manager.get_state()
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{port}"

    print("=" * 60)
    print("  Xteink X4 Photo Frame Studio")
    print(f"  SD card path : {sd_root}")
    print(f"  Synced photos: {len(state_snapshot['images'])} BMP(s) in processed/")
    print(f"  Mount mode   : {state_snapshot['preferences']['mount_orientation']}")
    print(f"  Web UI       : {url}")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    if not args.no_browser:
        timer = threading.Timer(0.45, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=args.host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
