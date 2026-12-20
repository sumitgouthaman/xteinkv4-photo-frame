#!/usr/bin/env python3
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
"""Host test suite for Xteink X4 Photo Frame (`studio/` + `src/main.cpp`).

Runs without physical ESP32 hardware or PlatformIO by:
  1. Testing `studio/` (`imaging.py`, `state.py`, `app.py`) end-to-end across cold
     bootstrap, legacy `/processed/frame.cfg` migration, auto-import, upload
     deduplication, per-image rotation/zoom/pan/contain/tone/reset-tone, all 18
     `2 x 9` color/dither preview tiles, mount orientation re-sync, slideshow
     `/frame.cfg` persistence, bulk style apply, and deletion.
  2. Compiling `src/main.cpp` verbatim with `g++ -std=gnu++2a -Wall -Wextra -Werror`
     against `Free-Ink/freeink-sdk` and desktop ESP-IDF/POSIX stubs, then running
     the compiled firmware binary directly against the generated SD card directory.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_DIR = REPO_ROOT / "studio"
FIRMWARE_MAIN = REPO_ROOT / "src" / "main.cpp"


def ensure_freeink_sdk() -> Path:
    sdk_dir = REPO_ROOT / "freeink-sdk"
    marker = sdk_dir / "libs" / "hardware" / "BoardConfig" / "include" / "BoardConfig.h"
    if not marker.is_file():
        print("[verify_host] Cloning Free-Ink/freeink-sdk into ./freeink-sdk ...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/Free-Ink/freeink-sdk.git",
                str(sdk_dir),
            ],
            check=True,
        )
    return sdk_dir


def _http_json(base_url: str, method: str, path: str, body: dict | None = None) -> dict:
    import json

    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"{method} {path} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(base_url: str, path: str) -> bytes:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=30) as resp:
        assert resp.status == 200, f"GET {path} returned {resp.status}"
        return resp.read()


def _http_upload(base_url: str, path: str, files: list[tuple[str, bytes]]) -> dict:
    import json

    boundary = "----x4studioboundary7d9e"
    parts: list[bytes] = []
    for fname, content in files:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="files"; filename="{fname}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(parts)
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"POST {path} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def _run_studio_tests_in_process(sd_dir: Path) -> None:
    if str(STUDIO_DIR) not in sys.path:
        sys.path.insert(0, str(STUDIO_DIR))

    import socket
    import uvicorn
    from PIL import Image, ImageDraw
    import app as studio_app
    import imaging
    import state as studio_state

    # 1. Cold bootstrap on empty SD root
    mgr = studio_state.StudioManager(sd_dir)
    mgr.reconcile()
    assert (sd_dir / "images").is_dir()
    assert (sd_dir / "processed").is_dir()
    assert (sd_dir / "frame.cfg").is_file()
    assert "disable_auto_off_on_power=1\n" in (sd_dir / "frame.cfg").read_text(encoding="utf-8")
    assert (sd_dir / "studio_preferences.yaml").is_file()
    assert (sd_dir / "processed" / "per_image_settings.yaml").is_file()
    mgr.shutdown()

    # 2. Seed legacy /processed/frame.cfg & .manifest.json + pre-existing images/
    (sd_dir / "frame.cfg").unlink()
    (sd_dir / "processed" / "frame.cfg").write_text(
        "interval_seconds=1200\nshuffle=1\nauto_off_seconds=7200\n",
        encoding="utf-8",
    )
    (sd_dir / "processed" / ".manifest.json").write_text("{}", encoding="utf-8")

    imgs = sd_dir / "images"
    (imgs / "album").mkdir(parents=True, exist_ok=True)
    px = bytes(((x * 255 // 599 + y * 255 // 999) // 2) for y in range(1000) for x in range(600))
    Image.frombytes("L", (600, 1000), px).convert("RGB").save(imgs / "01_portrait.jpg", quality=90)

    im2 = Image.new("RGBA", (1000, 650), (245, 245, 245, 255))
    d = ImageDraw.Draw(im2)
    d.ellipse((180, 80, 720, 580), fill=(35, 35, 35, 210), outline=(0, 0, 0, 255), width=6)
    im2.save(imgs / "album" / "02_shape.png")

    (imgs / "._01_portrait.jpg").write_bytes(b"\x00\x05\x16\x07appledouble")

    if imaging.HEIF_AVAILABLE:
        im3 = Image.new("RGB", (1200, 750), (230, 230, 230))
        d3 = ImageDraw.Draw(im3)
        d3.rectangle((80, 120, 540, 630), fill=(30, 30, 30))
        d3.ellipse((680, 150, 1120, 600), fill=(135, 135, 135), outline=(0, 0, 0), width=8)
        im3.save(imgs / "03_iphone.HEIC", format="HEIF", quality=85)

    # 3. Boot real uvicorn loopback server against sd_dir
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base_url = f"http://127.0.0.1:{port}"

    fastapi_app = studio_app.create_app(sd_dir)
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        # Wait for startup
        import time

        deadline = time.time() + 10.0
        st = None
        while time.time() < deadline:
            try:
                st = _http_json(base_url, "GET", "/api/state")
                break
            except Exception:
                time.sleep(0.05)
        assert st is not None, "Studio server failed to start"

        # Verify legacy migration
        assert (sd_dir / "frame.cfg").is_file()
        assert not (sd_dir / "processed" / "frame.cfg").exists()
        assert not (sd_dir / "processed" / ".manifest.json").exists()
        assert st["slideshow"]["interval_minutes"] == 20.0
        assert st["slideshow"]["shuffle"] is True
        assert st["slideshow"]["auto_off_hours"] == 2.0
        assert st["slideshow"]["disable_auto_off_on_power"] is True

        # Verify auto-imported images & BMPs
        proc = sd_dir / "processed"
        expected_bmps = ["01_portrait.bmp", "album__02_shape.bmp"]
        if imaging.HEIF_AVAILABLE:
            expected_bmps.insert(1, "03_iphone.bmp")
        actual_bmps = sorted(p.name for p in proc.glob("*.bmp"))
        assert actual_bmps == expected_bmps, f"Unexpected BMPs: {actual_bmps}"
        for name in actual_bmps:
            assert (proc / name).stat().st_size == 192118

        # Verify index HTML served
        index_html = _http_bytes(base_url, "/").decode("utf-8")
        assert "Xteink X4 Studio" in index_html
        assert "Disable auto-off when connected to power" in index_html
        assert "input-disable-auto-off-on-power" in index_html

        # 4. Upload a new image + duplicate filename deduplication
        buf = io.BytesIO()
        up_im = Image.new("RGB", (900, 600), (220, 220, 220))
        du = ImageDraw.Draw(up_im)
        du.rectangle((100, 100, 450, 500), fill=(25, 25, 25))
        up_im.save(buf, format="PNG")
        up_bytes = buf.getvalue()

        res_up1 = _http_upload(base_url, "/api/images", [("99_upload.png", up_bytes)])
        assert len(res_up1["added"]) == 1 and not res_up1["errors"]
        up_id1 = res_up1["added"][0]["id"]
        assert (proc / "99_upload.bmp").is_file()

        res_up2 = _http_upload(base_url, "/api/images", [("99_upload.png", up_bytes)])
        assert len(res_up2["added"]) == 1 and not res_up2["errors"]
        up_id2 = res_up2["added"][0]["id"]
        assert res_up2["added"][0]["filename"] == "99_upload_2.png"
        assert (proc / "99_upload_2.bmp").is_file()

        # 5. Per-image rotation, unified zoom (-1 Contain .. 0 Cover .. +3 Crop), zoomed letterbox pan, legacy migration & reset-tone
        # Verify legacy framing dict migration helper
        assert studio_state.migrate_legacy_framing_dict({"fit": "contain"})["zoom"] == -1.0
        assert studio_state.migrate_legacy_framing_dict({"fit": "cover", "zoom": 1.6})["zoom"] == 0.6

        # Test zoomed-in letterbox (-0.45) on a landscape photo (99_upload.png, 900x600 on 480x800 portrait mount)
        lb_contain = _http_json(
            base_url,
            "PATCH",
            f"/api/images/{up_id1}",
            {"zoom": -1.0, "background": "black", "pan_x": 0.5, "pan_y": 0.5},
        )
        assert lb_contain["image"]["settings"]["zoom"] == -1.0
        contain_bmp = (proc / "99_upload.bmp").read_bytes()

        # Verify pure black letterbox bars stay pure black (0) even with invert=True!
        _http_json(base_url, "PATCH", f"/api/images/{up_id1}", {"invert": True})
        inv_lb_png = _http_bytes(base_url, f"/api/images/{up_id1}/preview")
        with Image.open(io.BytesIO(inv_lb_png)).convert("L") as lim:
            assert lim.getpixel((0, 0)) == 0, f"Expected pure black letterbox bar, got {lim.getpixel((0, 0))}"
        _http_json(base_url, "PATCH", f"/api/images/{up_id1}", {"invert": False})

        # Zoom in within letterbox range (-0.45) and confirm horizontal pan works
        _http_json(
            base_url,
            "PATCH",
            f"/api/images/{up_id1}",
            {"zoom": -0.45, "background": "black", "pan_x": 0.1},
        )
        lb_pan_left = (proc / "99_upload.bmp").read_bytes()
        assert lb_pan_left != contain_bmp, "Expected zoomed-in letterbox (-0.45) to differ from contain (-1.0)"
        _http_json(
            base_url,
            "PATCH",
            f"/api/images/{up_id1}",
            {"zoom": -0.45, "background": "black", "pan_x": 0.9},
        )
        lb_pan_right = (proc / "99_upload.bmp").read_bytes()
        assert lb_pan_left != lb_pan_right, "Expected horizontal panning to work in zoomed-in letterbox mode"

        p_bmp_before = (proc / "99_upload.bmp").read_bytes()
        _http_json(base_url, "PATCH", f"/api/images/{up_id1}", {"rotation": 90})
        assert (proc / "99_upload.bmp").read_bytes() != p_bmp_before

        # Verify legacy API payload `{fit: "cover", zoom: 1.6}` migrates transparently to zoom=0.6
        mig_res = _http_json(
            base_url,
            "PATCH",
            f"/api/images/{up_id1}",
            {"fit": "cover", "zoom": 1.6, "pan_x": 0.2, "pan_y": 0.8},
        )
        assert mig_res["image"]["settings"]["zoom"] == 0.6
        zoomed_bmp = (proc / "99_upload.bmp").read_bytes()
        assert zoomed_bmp != contain_bmp

        _http_json(
            base_url,
            "PATCH",
            f"/api/images/{up_id1}",
            {"brightness": 1.25, "contrast": 1.3, "gamma": 1.15, "sharpen": 1.4},
        )
        rst = _http_json(base_url, "POST", f"/api/images/{up_id1}/reset-tone")
        assert rst["image"]["settings"]["brightness"] == 1.0
        assert rst["image"]["settings"]["contrast"] == 1.05
        assert rst["image"]["settings"]["gamma"] == 1.0
        assert rst["image"]["settings"]["sharpen"] == 1.15

        # 6. Verify all 2 x 9 = 18 preview tiles in portrait mode (upright 480x800)
        for color_mode in imaging.COLOR_MODES:
            for dither in imaging.DITHER_MODES:
                qs = urllib.parse.urlencode({"color_mode": color_mode, "dither": dither})
                png = _http_bytes(base_url, f"/api/images/{up_id1}/preview?{qs}")
                with Image.open(io.BytesIO(png)) as pim:
                    assert pim.size == (480, 800), f"Expected 480x800, got {pim.size}"

        # 7. Verify source preview endpoint returns upright continuous-tone JPEG
        src_jpg = _http_bytes(base_url, f"/api/images/{up_id1}/source?rotation=90")
        with Image.open(io.BytesIO(src_jpg)) as sim:
            assert sim.size == (600, 900), f"Expected rotated 600x900, got {sim.size}"

        # 8. Mount orientation switch re-syncs all BMPs & rotates portrait vs portrait-inverted differently
        portrait_bmp = (proc / "01_portrait.bmp").read_bytes()
        _http_json(base_url, "PATCH", "/api/preferences", {"mount_orientation": "portrait-inverted"})
        portrait_inv_bmp = (proc / "01_portrait.bmp").read_bytes()
        assert portrait_bmp != portrait_inv_bmp, "Expected portrait vs portrait-inverted BMPs to differ"

        _http_json(base_url, "PATCH", "/api/preferences", {"mount_orientation": "landscape"})
        land_png = _http_bytes(base_url, f"/api/images/{up_id1}/preview")
        with Image.open(io.BytesIO(land_png)) as pim:
            assert pim.size == (800, 480), f"Expected 800x480 in landscape, got {pim.size}"

        # Restore portrait mount
        _http_json(base_url, "PATCH", "/api/preferences", {"mount_orientation": "portrait"})

        # 9. Apply style to all (1-bit B&W -> 48,062 bytes), then verify deletion
        _http_json(
            base_url,
            "POST",
            "/api/images/apply-style-all",
            {
                "style": {"color_mode": "bw", "dither": "atkinson"},
                "include_tone": False,
                "save_as_default": True,
            },
        )
        assert (proc / "01_portrait.bmp").stat().st_size == 48062
        bw_first = (proc / "01_portrait.bmp").read_bytes()

        # Switch all back to gray4 + floyd-steinberg
        _http_json(
            base_url,
            "POST",
            "/api/images/apply-style-all",
            {
                "style": {"color_mode": "gray4", "dither": "floyd-steinberg"},
                "include_tone": False,
                "save_as_default": True,
            },
        )
        assert (proc / "album__02_shape.bmp").stat().st_size == 192118

        # Delete both uploaded images & verify cleanup across images/, processed/*.bmp, and YAML
        _http_json(base_url, "DELETE", f"/api/images/{up_id1}")
        del_res = _http_json(base_url, "DELETE", f"/api/images/{up_id2}")
        assert not (imgs / "99_upload.png").exists()
        assert not (proc / "99_upload.bmp").exists()
        assert not (imgs / "99_upload_2.png").exists()
        assert not (proc / "99_upload_2.bmp").exists()
        assert len(del_res["state"]["images"]) == len(expected_bmps)

        # Verify toggling disable_auto_off_on_power off persists to /frame.cfg
        off_res = _http_json(
            base_url,
            "PATCH",
            "/api/slideshow",
            {"disable_auto_off_on_power": False},
        )
        assert off_res["slideshow"]["disable_auto_off_on_power"] is False
        assert "disable_auto_off_on_power=0\n" in (sd_dir / "frame.cfg").read_text(encoding="utf-8")

        # Reset slideshow /frame.cfg to default 15m continuous for C++ firmware test
        _http_json(
            base_url,
            "PATCH",
            "/api/slideshow",
            {
                "interval_minutes": 15,
                "shuffle": False,
                "auto_off_hours": 0,
                "disable_auto_off_on_power": True,
            },
        )
        cfg_text = (sd_dir / "frame.cfg").read_text(encoding="utf-8")
        assert (
            cfg_text
            == "interval_seconds=900\nshuffle=0\nauto_off_seconds=0\ndisable_auto_off_on_power=1\n"
        ), cfg_text

        # Keep image 0 as 1-bit B&W and remaining as 4-gray so C++ firmware test exercises both paths!
        (proc / "01_portrait.bmp").write_bytes(bw_first)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        fastapi_app.state.manager.shutdown()


def _run_studio_perf_regression_test(perf_sd: Path) -> None:
    if str(STUDIO_DIR) not in sys.path:
        sys.path.insert(0, str(STUDIO_DIR))

    import socket
    import time
    import uvicorn
    from PIL import Image
    import app as studio_app
    import imaging
    import state as studio_state

    imgs_dir = perf_sd / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    base_im = Image.new("RGB", (600, 900), (210, 210, 210))
    buf = io.BytesIO()
    base_im.save(buf, format="JPEG", quality=85)
    jpg_bytes = buf.getvalue()
    for i in range(55):
        (imgs_dir / f"batch_{i:02d}.jpg").write_bytes(jpg_bytes)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base_url = f"http://127.0.0.1:{port}"

    fastapi_app = studio_app.create_app(perf_sd)
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.time() + 10.0
        st = None
        while time.time() < deadline:
            try:
                st = _http_json(base_url, "GET", "/api/state")
                break
            except Exception:
                time.sleep(0.05)
        assert st is not None and len(st["images"]) == 55

        # Ensure get_state() never calls load_normalized_source() for 55 cached images.
        orig_loader = studio_state.load_normalized_source
        decode_calls = 0

        def _counting_loader(path: Path):
            nonlocal decode_calls
            decode_calls += 1
            return orig_loader(path)

        studio_state.load_normalized_source = _counting_loader
        try:
            t0 = time.perf_counter()
            st2 = _http_json(base_url, "GET", "/api/state")
            dt_state_ms = (time.perf_counter() - t0) * 1000.0
            assert len(st2["images"]) == 55
            assert decode_calls == 0, f"get_state() decoded {decode_calls} source images!"
            assert dt_state_ms < 200.0, f"get_state() took too long: {dt_state_ms:.1f} ms"

            # Verify single-image PATCH only decodes at most the 1 edited image.
            target = st2["images"][0]
            t1 = time.perf_counter()
            _http_json(base_url, "PATCH", f"/api/images/{target['id']}", {"brightness": 1.12})
            dt_patch_ms = (time.perf_counter() - t1) * 1000.0
            assert decode_calls <= 1, f"PATCH decoded {decode_calls} images instead of <=1!"

            # Verify fast BMP->PNG preview path emits immutable cache header on ?v= and matches BMP dimensions.
            sig = _http_json(base_url, "GET", "/api/state")["images"][0]["render_signature"]
            t2 = time.perf_counter()
            with urllib.request.urlopen(
                f"{base_url}/api/images/{target['id']}/preview?v={sig}", timeout=10
            ) as resp:
                assert resp.status == 200
                cc = resp.headers.get("Cache-Control", "")
                assert "immutable" in cc, f"Expected immutable cache header, got {cc!r}"
                png_fast = resp.read()
            dt_prev_ms = (time.perf_counter() - t2) * 1000.0
            assert decode_calls <= 1, f"Fast preview decoded source image ({decode_calls} total)!"
            with Image.open(io.BytesIO(png_fast)) as pim:
                assert pim.size == (480, 800), pim.size

            # Verify direct BMP->PNG parity against quantize_gray_bytes preview.
            bmp_path = perf_sd / "processed" / target["output_bmp"]
            direct_check = imaging.bmp_file_to_upright_preview_png(bmp_path, "portrait")
            assert Image.open(io.BytesIO(direct_check)).tobytes() == Image.open(io.BytesIO(png_fast)).tobytes()
            print(
                f"[PASS] 55-photo perf checks: get_state={dt_state_ms:.1f}ms, "
                f"patch={dt_patch_ms:.1f}ms, fast_preview={dt_prev_ms:.1f}ms, decode_calls={decode_calls}"
            )
        finally:
            studio_state.load_normalized_source = orig_loader
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        fastapi_app.state.manager.shutdown()


def test_python_studio(tmp_root: Path) -> Path:
    print("=== [1/3] Testing studio/ image engine, state manager, and web API ===")
    sd_dir = tmp_root / "test_sd"
    sd_dir.mkdir(parents=True, exist_ok=True)
    _run_studio_tests_in_process(sd_dir)
    perf_sd = tmp_root / "perf_sd"
    perf_sd.mkdir(parents=True, exist_ok=True)
    _run_studio_perf_regression_test(perf_sd)
    print("[PASS] studio/ bootstrap, migration, pan/zoom, 2x9 previews, mount sync, perf & API checks passed.\n")
    return sd_dir


def test_cpp_firmware_host(tmp_root: Path, sdk_dir: Path, sd_dir: Path) -> None:
    print("=== [2/3] Compiling & testing src/main.cpp with host C++20 ===")
    root = tmp_root / "cpp_host"
    for d in ("src/driver", "src/bus", "src/lut", "include", "driver", "soc"):
        (root / d).mkdir(parents=True, exist_ok=True)

    disp_lib = sdk_dir / "libs" / "display" / "FreeInkDisplay"
    for name in ("Ssd1677", "Uc8179", "Uc8279X4"):
        for ext in ("h", "cpp"):
            shutil.copy2(disp_lib / f"src/driver/{name}Driver.{ext}", root / f"src/driver/{name}Driver.{ext}")
    for h in (disp_lib / "src/driver").glob("*.h"):
        shutil.copy2(h, root / "src/driver" / h.name)
    for h in ("EInkDisplay.h", "FreeInkDisplay.h", "GrayscaleCapabilities.h", "LgfxEpdConfig.h"):
        shutil.copy2(disp_lib / "include" / h, root / "include" / h)
    shutil.copy2(disp_lib / "src/FreeInkDisplay.cpp", root / "src/FreeInkDisplay.cpp")
    for lut in (disp_lib / "src/lut").glob("*.h"):
        shutil.copy2(lut, root / "src/lut" / lut.name)
    epd_bus_src = (disp_lib / "test/host/pro_stubs/EpdBus.h").read_text(encoding="utf-8")
    epd_bus_hooked = epd_bus_src.replace(
        "#include <vector>\n",
        "#include <vector>\nextern std::vector<std::vector<uint8_t>> g_capturedBwPlanes;\n",
    ).replace(
        "if (onRefreshWait) onRefreshWait();",
        "for (auto it = writes.rbegin(); it != writes.rend(); ++it) {\n"
        "      if (it->command == 0x24 && it->bytes.size() == 48000) {\n"
        "        g_capturedBwPlanes.push_back(it->bytes);\n"
        "        break;\n"
        "      }\n"
        "    }\n"
        "    if (onRefreshWait) onRefreshWait();",
    )
    assert "g_capturedBwPlanes.push_back" in epd_bus_hooked
    (root / "src/bus/EpdBus.h").write_text(epd_bus_hooked, encoding="utf-8")
    shutil.copy2(disp_lib / "test/host/pro_stubs/esp_heap_caps.h", root / "esp_heap_caps.h")

    for hdr in ("BoardConfig.h", "I2cBusLock.h", "M5Pm1.h"):
        shutil.copy2(sdk_dir / f"libs/hardware/BoardConfig/include/{hdr}", root / f"include/{hdr}")
    shutil.copy2(sdk_dir / "libs/hardware/BatteryMonitor/include/BatteryMonitor.h", root / "include/BatteryMonitor.h")
    shutil.copy2(sdk_dir / "libs/hardware/BatteryMonitor/src/BatteryMonitor.cpp", root / "src/BatteryMonitor.cpp")
    shutil.copy2(sdk_dir / "libs/hardware/BatteryMonitor/test/host/stubs/Wire.h", root / "Wire.h")
    shutil.copy2(
        sdk_dir / "libs/hardware/BatteryMonitor/test/host/stubs/esp_idf_version.h",
        root / "esp_idf_version.h",
    )
    shutil.copy2(sdk_dir / "libs/hardware/PowerManager/include/PowerManager.h", root / "include/PowerManager.h")
    shutil.copy2(sdk_dir / "libs/hardware/PowerManager/src/PowerManager.cpp", root / "src/PowerManager.cpp")
    shutil.copy2(sdk_dir / "libs/hardware/XteinkDetect/include/XteinkDetect.h", root / "include/XteinkDetect.h")
    shutil.copy2(sdk_dir / "libs/hardware/SDCardManager/include/SDCardManager.h", root / "include/SDCardManager.h")
    shutil.copy2(sdk_dir / "libs/hardware/SDCardManager/test/host/stubs/WString.h", root / "WString.h")

    (root / "Arduino.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "WString.h"

#define LOW 0
#define HIGH 1
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define INPUT_PULLDOWN 3
#define PROGMEM
#define RTC_DATA_ATTR
#define RTC_NOINIT_ATTR
#define pgm_read_byte(p) (*(reinterpret_cast<const uint8_t*>(p)))

extern unsigned long g_mockMillis;
extern int g_mockPinLevel[64];
extern int g_mockPinMode[64];
extern uint16_t g_mockAdcMillivolts[64];

inline unsigned long millis() { return g_mockMillis; }
inline void delay(unsigned long ms) { g_mockMillis += ms; }
inline void delayMicroseconds(unsigned int) {}
inline void pinMode(int pin, int mode) { if (pin >= 0 && pin < 64) g_mockPinMode[pin] = mode; }
inline void digitalWrite(int pin, int val) { if (pin >= 0 && pin < 64) g_mockPinLevel[pin] = val; }
inline int digitalRead(int pin) { return (pin >= 0 && pin < 64) ? g_mockPinLevel[pin] : HIGH; }
inline uint16_t analogReadMilliVolts(int pin) { return (pin >= 0 && pin < 64) ? g_mockAdcMillivolts[pin] : 0; }
inline uint32_t esp_random() { static uint32_t s = 0x12345678u; s = s * 1664525u + 1013904223u; return s; }

struct MockSerial {
  explicit operator bool() const { return false; }
  int printf(const char*, ...) { return 0; }
};
extern MockSerial Serial;
class Print {
 public:
  virtual ~Print() = default;
  virtual size_t write(const uint8_t* buf, size_t size) = 0;
};
"""
    )
    (root / "SPI.h").write_text("#pragma once\nclass SPIClass {};\nextern SPIClass SPI;\n")
    (root / "sdkconfig.h").write_text("#pragma once\n")
    (root / "esp_rom_sys.h").write_text("#pragma once\n#define esp_rom_printf(...)\n")
    (root / "soc/soc_caps.h").write_text("#pragma once\n#define SOC_GPIO_SUPPORT_DEEPSLEEP_WAKEUP 1\n")
    (root / "driver/gpio.h").write_text(
        """#pragma once
#include <cstdint>
using gpio_num_t = int;
extern bool g_gpioHold[64];
extern bool g_deepSleepHoldEn;
inline int gpio_hold_en(gpio_num_t p) { if (p >= 0 && p < 64) g_gpioHold[p] = true; return 0; }
inline int gpio_hold_dis(gpio_num_t p) { if (p >= 0 && p < 64) g_gpioHold[p] = false; return 0; }
inline void gpio_deep_sleep_hold_en() { g_deepSleepHoldEn = true; }
inline void gpio_deep_sleep_hold_dis() { g_deepSleepHoldEn = false; }
inline int gpio_set_level(gpio_num_t, uint32_t) { return 0; }
"""
    )
    (root / "esp_system.h").write_text(
        """#pragma once
struct DeepSleepExit { bool restarted; };
[[noreturn]] inline void esp_restart() { throw DeepSleepExit{true}; }
"""
    )
    (root / "esp_sleep.h").write_text(
        """#pragma once
#include <cstdint>
#include "esp_system.h"
enum esp_sleep_wakeup_cause_t {
  ESP_SLEEP_WAKEUP_UNDEFINED = 0,
  ESP_SLEEP_WAKEUP_EXT0 = 2,
  ESP_SLEEP_WAKEUP_EXT1 = 3,
  ESP_SLEEP_WAKEUP_TIMER = 4,
  ESP_SLEEP_WAKEUP_GPIO = 7,
};
enum esp_deepsleep_gpio_wake_up_mode_t {
  ESP_GPIO_WAKEUP_GPIO_LOW = 0,
  ESP_GPIO_WAKEUP_GPIO_HIGH = 1,
};
extern esp_sleep_wakeup_cause_t g_wakeupCause;
extern uint64_t g_armedTimerUs;
extern uint64_t g_armedGpioMask;
inline esp_sleep_wakeup_cause_t esp_sleep_get_wakeup_cause() { return g_wakeupCause; }
inline int esp_sleep_enable_timer_wakeup(uint64_t us) { g_armedTimerUs = us; return 0; }
inline int esp_deep_sleep_enable_gpio_wakeup(uint64_t mask, esp_deepsleep_gpio_wake_up_mode_t) {
  g_armedGpioMask = mask;
  return 0;
}
inline void esp_sleep_config_gpio_isolate() {}
[[noreturn]] inline void esp_deep_sleep_start() { throw DeepSleepExit{false}; }
"""
    )
    (root / "SdFat.h").write_text(
        """#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using oflag_t = int;
#ifndef O_RDONLY
#define O_RDONLY 0
#endif

extern std::string g_sdRootDir;

class SdSpiConfig {
 public:
  SdSpiConfig(int, int, uint32_t) {}
  SdSpiConfig(int, int, uint32_t, void*) {}
};

class FsBlockDeviceInterface {};
class SdCard : public FsBlockDeviceInterface {
 public:
  uint32_t sectorCount() { return 1024 * 1024; }
};

class FsVolume;

class FsFile {
 public:
  FsFile() = default;
  explicit operator bool() const { return _open; }
  bool isOpen() const { return _open; }
  bool isDirectory() const { return _isDir; }

  bool open(const char* absPath, oflag_t = O_RDONLY) {
    close();
    _path = absPath;
    struct stat st{};
    if (stat(absPath, &st) == 0 && S_ISDIR(st.st_mode)) {
      _isDir = true;
      _open = true;
      DIR* d = opendir(absPath);
      if (!d) { _open = false; return false; }
      while (struct dirent* e = readdir(d)) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        _entries.emplace_back(std::string(absPath) + "/" + e->d_name);
      }
      closedir(d);
      std::sort(_entries.begin(), _entries.end());
      return true;
    }
    _fp = fopen(absPath, "rb");
    if (!_fp) return false;
    _isDir = false;
    _open = true;
    return true;
  }

  FsFile openNextFile(oflag_t flags = O_RDONLY) {
    FsFile child;
    if (!_isDir || _dirIdx >= _entries.size()) return child;
    child.open(_entries[_dirIdx++].c_str(), flags);
    return child;
  }

  size_t getName(char* dst, size_t size) const {
    auto pos = _path.find_last_of('/');
    std::string base = (pos == std::string::npos) ? _path : _path.substr(pos + 1);
    if (base.size() + 1 > size) return 0;
    memcpy(dst, base.c_str(), base.size() + 1);
    return base.size();
  }

  bool seekSet(uint64_t pos) { return _fp && fseek(_fp, static_cast<long>(pos), SEEK_SET) == 0; }
  int read(void* buf, size_t count) { return _fp ? static_cast<int>(fread(buf, 1, count, _fp)) : -1; }
  bool close() {
    if (_fp) fclose(_fp);
    _fp = nullptr;
    _entries.clear();
    _dirIdx = 0;
    bool wasOpen = _open;
    _open = false;
    _isDir = false;
    return wasOpen;
  }

 private:
  bool _open = false;
  bool _isDir = false;
  FILE* _fp = nullptr;
  std::string _path;
  std::vector<std::string> _entries;
  size_t _dirIdx = 0;
};

class FsVolume {
 public:
  static std::string mapPath(const char* p) {
    if (!p || p[0] == '\\0') return g_sdRootDir;
    if (p[0] == '/') return g_sdRootDir + p;
    return g_sdRootDir + "/" + p;
  }
  FsFile open(const char* path, oflag_t flags = O_RDONLY) {
    FsFile f;
    f.open(mapPath(path).c_str(), flags);
    return f;
  }
  bool exists(const char* path) {
    struct stat st{};
    return stat(mapPath(path).c_str(), &st) == 0;
  }
  bool mkdir(const char*, bool = true) { return true; }
  bool remove(const char*) { return true; }
  bool rmdir(const char*) { return true; }
  bool rename(const char*, const char*) { return true; }
};

class SdFat : public FsVolume {};
"""
    )

    (root / "src/HostHarness.cpp").write_text(
        """#include <Arduino.h>
#include <BoardConfig.h>
#include <EInkDisplay.h>
#include <SDCardManager.h>
#include <SPI.h>
#include <SdFat.h>
#include <XteinkDetect.h>
#include <driver/gpio.h>
#include <esp_sleep.h>
#include "driver/UcVcom.h"

#include <cassert>
#include <cstdio>
#include <vector>

unsigned long g_mockMillis = 100;
int g_mockPinLevel[64];
int g_mockPinMode[64];
uint16_t g_mockAdcMillivolts[64];
bool g_gpioHold[64];
bool g_deepSleepHoldEn = false;
esp_sleep_wakeup_cause_t g_wakeupCause = ESP_SLEEP_WAKEUP_UNDEFINED;
uint64_t g_armedTimerUs = 0;
uint64_t g_armedGpioMask = 0;
std::string g_sdRootDir;
std::vector<std::vector<uint8_t>> g_capturedBwPlanes;
MockSerial Serial;
SPIClass SPI;

bool hostI2cWrite(uint8_t, const std::vector<uint8_t>&) { return false; }
bool hostI2cRead(uint8_t, uint8_t, uint8_t*, size_t) { return false; }

namespace freeink {
bool selectXteinkDevice() { return false; }
bool applyXteinkDisplayController() { return false; }
uint8_t ucVcomFromHistory(uint8_t fallback) { return fallback; }
bool ucRecordVcomReading(EpdBus&, ucvcom::Window) { return true; }
}  // namespace freeink

SDCardManager SDCardManager::instance;
SDCardManager::SDCardManager() = default;
bool SDCardManager::begin() {
  initialized = !g_sdRootDir.empty();
  startupError_ = initialized ? StartupError::None : StartupError::CardNotDetected;
  return initialized;
}
bool SDCardManager::syncFilesystem() { return initialized; }
size_t SDCardManager::readFileToBuffer(const char* path, char* buffer, size_t bufferSize, size_t maxBytes) {
  if (!initialized || !buffer || bufferSize == 0) return 0;
  FsFile f = open(path, O_RDONLY);
  if (!f) { buffer[0] = '\\0'; return 0; }
  size_t limit = (maxBytes == 0 || maxBytes > bufferSize - 1) ? (bufferSize - 1) : maxBytes;
  int n = f.read(buffer, limit);
  f.close();
  if (n < 0) n = 0;
  buffer[n] = '\\0';
  return static_cast<size_t>(n);
}

void setup();
void loop();

static std::vector<uint8_t> slicePanelRect(const std::vector<uint8_t>& plane,
                                           int pyStart, int pyEnd,
                                           int byteColStart, int byteColEnd) {
  assert(plane.size() == 48000);
  std::vector<uint8_t> out;
  for (int py = pyStart; py < pyEnd; ++py) {
    for (int bc = byteColStart; bc < byteColEnd; ++bc) {
      out.push_back(plane[static_cast<size_t>(py * 100 + bc)]);
    }
  }
  return out;
}

// Under Portrait orientation (logical 480x800 -> panel px = y, py = 479 - x):
//   - Bottom-right logical badge (x in [335..464), y in [736..784)) -> py in [16..145), byteCol in [92..98)
//   - Wider startup FW+battery badge extension (x in [175..325), y in [736..784)) -> py in [155..305), byteCol in [92..98)
//   - Top-left untouched photo region (x in [0..120), y in [0..160)) -> py in [360..480), byteCol in [0..20)
static std::vector<uint8_t> extractCompactCornerRegion(const std::vector<uint8_t>& plane) {
  return slicePanelRect(plane, 16, 145, 92, 98);
}
static std::vector<uint8_t> extractWideStartupExtension(const std::vector<uint8_t>& plane) {
  return slicePanelRect(plane, 155, 305, 92, 98);
}
static std::vector<uint8_t> extractTopLeftPhotoRegion(const std::vector<uint8_t>& plane) {
  return slicePanelRect(plane, 360, 480, 0, 20);
}

static size_t countProcessedBmps(const std::string& sdRoot) {
  FsVolume vol;
  FsFile dir = vol.open("/processed", O_RDONLY);
  assert(dir && dir.isDirectory());
  size_t count = 0;
  char name[128];
  while (FsFile entry = dir.openNextFile()) {
    const bool isDir = entry.isDirectory();
    const size_t len = entry.getName(name, sizeof(name));
    entry.close();
    if (!isDir && len >= 5 && name[0] != '.' && strcmp(name + len - 4, ".bmp") == 0) {
      ++count;
    }
  }
  dir.close();
  return count;
}

static void runOneBootCycle(esp_sleep_wakeup_cause_t cause) {
  g_armedTimerUs = 0;
  g_armedGpioMask = 0;
  g_wakeupCause = cause;
  bool slept = false;
  try {
    setup();
  } catch (const DeepSleepExit& e) {
    assert(!e.restarted);
    slept = true;
  }
  assert(slept);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  g_sdRootDir = argv[1];
  for (int i = 0; i < 64; ++i) {
    g_mockPinLevel[i] = HIGH;
    g_mockAdcMillivolts[i] = 0;
  }
  // X4 GPIO20 is active-HIGH USB VBUS detect; start unplugged (LOW) at 90% battery (4080 mV = 2 * 2040 mV on GPIO0).
  g_mockPinLevel[20] = LOW;
  g_mockAdcMillivolts[0] = 2040;
  const size_t numBmps = countProcessedBmps(g_sdRootDir);
  assert(numBmps >= 2);

  // 1) Cold boot at 90%: shows FW + 90% battery badge for 3s, then redraws clean photo
  g_capturedBwPlanes.clear();
  unsigned long t0 = g_mockMillis;
  runOneBootCycle(ESP_SLEEP_WAKEUP_UNDEFINED);
  assert((g_mockMillis - t0) >= 3000);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert((g_armedGpioMask & (1ULL << 3)) != 0);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  assert(g_capturedBwPlanes.size() == 2);
  const auto coldStartupFrame = g_capturedBwPlanes[0];
  const auto cleanImg0Frame = g_capturedBwPlanes[1];
  assert(extractTopLeftPhotoRegion(coldStartupFrame) == extractTopLeftPhotoRegion(cleanImg0Frame));
  assert(extractCompactCornerRegion(coldStartupFrame) != extractCompactCornerRegion(cleanImg0Frame));
  assert(extractWideStartupExtension(coldStartupFrame) != extractWideStartupExtension(cleanImg0Frame));
  printf("[PASS] Cold boot (90%%) -> rendered FW + battery startup badge for >=3s, then cleared cleanly.\\n");

  // 2) 15-minute RTC timer wakeup at 80% (3980 mV = 2 * 1990 mV): renders 4-gray BMP immediately & re-arms sleep
  g_mockAdcMillivolts[0] = 1990;
  g_capturedBwPlanes.clear();
  unsigned long t1 = g_mockMillis;
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert((g_mockMillis - t1) < 1000);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  assert(!g_capturedBwPlanes.empty());
  printf("[PASS] 15m timer wake (80%%) -> 4-gray BMP rendered without badge delay & re-entered deep sleep.\\n");

  // 3) Advance back to image 0 with low battery (20% = 3730 mV -> 1865 mV on GPIO0, USB unplugged):
  //    must show compact persistent battery icon + 20% badge in corner without 3s startup delay!
  for (size_t step = 2; step < numBmps; ++step) {
    runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  }
  g_mockAdcMillivolts[0] = 1865;  // 3730 mV -> 20%
  g_mockPinLevel[20] = LOW;       // On battery (USB unplugged)
  g_capturedBwPlanes.clear();
  unsigned long t2 = g_mockMillis;
  runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  assert((g_mockMillis - t2) < 1000);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH);
  assert(g_capturedBwPlanes.size() == 1);
  const auto lowBattImg0Frame = g_capturedBwPlanes[0];
  assert(extractTopLeftPhotoRegion(lowBattImg0Frame) == extractTopLeftPhotoRegion(cleanImg0Frame));
  assert(extractCompactCornerRegion(lowBattImg0Frame) != extractCompactCornerRegion(cleanImg0Frame));
  assert(extractWideStartupExtension(lowBattImg0Frame) == extractWideStartupExtension(cleanImg0Frame));
  printf("[PASS] Low-battery wake (20%%) -> persistent compact battery icon + %% badge rendered in corner.\\n");

  // 4) Plug in USB-C (GPIO20 HIGH) at the same 3730 mV voltage and cycle back to image 0:
  //    low-battery warning badge must be suppressed while on external USB power!
  g_mockPinLevel[20] = HIGH;
  for (size_t step = 1; step < numBmps; ++step) {
    runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  }
  g_capturedBwPlanes.clear();
  runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  assert(g_capturedBwPlanes.size() == 1);
  const auto usbImg0Frame = g_capturedBwPlanes[0];
  assert(extractCompactCornerRegion(usbImg0Frame) == extractCompactCornerRegion(cleanImg0Frame));
  printf("[PASS] External USB power (GPIO20 HIGH) -> low-battery corner warning suppressed.\\n");

  // 5a) Default (disable_auto_off_on_power omitted -> true) while on USB power (GPIO20 HIGH):
  //     repeated timer wakeups past auto_off_seconds must stay running!
  g_mockPinLevel[20] = HIGH;
  FILE* cfg = fopen((g_sdRootDir + "/frame.cfg").c_str(), "wb");
  assert(cfg != nullptr);
  fputs("interval_seconds=900\\nshuffle=0\\nauto_off_seconds=900\\n", cfg);
  fclose(cfg);
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  printf("[PASS] Default auto-off on USB power -> stayed running across timer wakeups past expiry.\\n");

  // 5b) Unplugging USB (GPIO20 LOW) starts a fresh battery countdown (auto_off_seconds=1800, disable_auto_off_on_power=1):
  //     1st timer wake (900s on battery) stays ON; 2nd timer wake (1800s) drops GPIO13 LOW (0 uA)!
  cfg = fopen((g_sdRootDir + "/frame.cfg").c_str(), "wb");
  assert(cfg != nullptr);
  fputs("interval_seconds=900\\nshuffle=0\\nauto_off_seconds=1800\\ndisable_auto_off_on_power=1\\n", cfg);
  fclose(cfg);
  g_mockPinLevel[20] = LOW;
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 0);                     // No timer wakeup armed in full power-off
  assert((g_armedGpioMask & (1ULL << 3)) != 0);    // Only physical power button armed
  assert(g_mockPinLevel[13] == LOW && g_gpioHold[13]);
  printf("[PASS] Unplugging USB -> fresh 1800s battery countdown expired and dropped GPIO13 LOW (0 uA).\\n");

  // 5c) Explicit opt-out (disable_auto_off_on_power=0) while on USB power (GPIO20 HIGH):
  //     cold boot runs normally, then timer wake past auto_off_seconds=900 shuts off!
  cfg = fopen((g_sdRootDir + "/frame.cfg").c_str(), "wb");
  assert(cfg != nullptr);
  fputs("interval_seconds=900\\nshuffle=0\\nauto_off_seconds=900\\ndisable_auto_off_on_power=0\\n", cfg);
  fclose(cfg);
  g_mockPinLevel[20] = HIGH;
  runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 0);
  assert((g_armedGpioMask & (1ULL << 3)) != 0);
  assert(g_mockPinLevel[13] == LOW && g_gpioHold[13]);
  printf("[PASS] Explicit disable_auto_off_on_power=0 on USB -> auto-off triggered as configured.\\n");

  // 6) Cold boot after shutoff when battery is already low (10% = 3670 mV -> 1835 mV on GPIO0):
  //    Pass 1 shows wide FW + 10% startup badge for 3s; Pass 2 keeps compact 10% low-battery badge!
  cfg = fopen((g_sdRootDir + "/frame.cfg").c_str(), "wb");
  assert(cfg != nullptr);
  fputs("interval_seconds=900\\nshuffle=0\\nauto_off_seconds=0\\n", cfg);
  fclose(cfg);
  g_mockAdcMillivolts[0] = 1835;  // 3670 mV -> 10%
  g_mockPinLevel[20] = LOW;
  g_capturedBwPlanes.clear();
  unsigned long t3 = g_mockMillis;
  runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  assert((g_mockMillis - t3) >= 3000);
  assert(g_capturedBwPlanes.size() == 2);
  assert(extractWideStartupExtension(g_capturedBwPlanes[0]) != extractWideStartupExtension(cleanImg0Frame));
  assert(extractWideStartupExtension(g_capturedBwPlanes[1]) == extractWideStartupExtension(cleanImg0Frame));
  assert(extractCompactCornerRegion(g_capturedBwPlanes[1]) != extractCompactCornerRegion(cleanImg0Frame));
  assert(extractCompactCornerRegion(g_capturedBwPlanes[1]) != extractCompactCornerRegion(lowBattImg0Frame));
  printf("[PASS] Cold boot while low (10%%) -> 3s FW+10%% startup badge followed by persistent 10%% corner badge.\\n");

  return 0;
}
"""
    )

    cxx = os.environ.get("CXX", "g++")
    include_flags = [
        "-std=gnu++2a",
        "-DARDUINO=1",
        "-DFIRMWARE_VERSION_RAW=v0.9.9-test",
        "-DEINK_DISPLAY_SINGLE_BUFFER_MODE=1",
        "-DUSE_UTF8_LONG_NAMES=1",
        "-DUSE_SPI_ARRAY_TRANSFER=1",
        "-isystem",
        str(root),
        "-isystem",
        str(root / "include"),
        "-isystem",
        str(sdk_dir / "libs/ui/FreeInkUI/include"),
    ]
    common_flags = ["-DFREEINK_DEVICE_X4=1", *include_flags]
    main_obj = root / "main.o"
    subprocess.run(
        [cxx, "-Wall", "-Wextra", "-Werror", *common_flags, "-c", str(FIRMWARE_MAIN), "-o", str(main_obj)],
        check=True,
    )
    # Also verify clean -Wall -Wextra -Werror compile for ESP32-S3 CW2017 I2C fuel-gauge targets (X4 Classic / X4 Pro)
    for s3_flag in ("-DFREEINK_DEVICE_X4CLASSIC=1", "-DFREEINK_DEVICE_X4PRO=1"):
        subprocess.run(
            [
                cxx,
                "-Wall",
                "-Wextra",
                "-Werror",
                s3_flag,
                *include_flags,
                "-c",
                str(FIRMWARE_MAIN),
                "-o",
                str(root / "main_s3_check.o"),
            ],
            check=True,
        )
        subprocess.run(
            [
                cxx,
                "-Wall",
                "-Wextra",
                "-Werror",
                s3_flag,
                *include_flags,
                "-c",
                str(root / "src/BatteryMonitor.cpp"),
                "-o",
                str(root / "batt_s3_check.o"),
            ],
            check=True,
        )

    exe = root / "firmware_host_test"
    subprocess.run(
        [
            cxx,
            *common_flags,
            str(main_obj),
            str(root / "src/HostHarness.cpp"),
            str(root / "src/BatteryMonitor.cpp"),
            str(root / "src/PowerManager.cpp"),
            str(root / "src/FreeInkDisplay.cpp"),
            str(root / "src/driver/Ssd1677Driver.cpp"),
            str(root / "src/driver/Uc8179Driver.cpp"),
            str(root / "src/driver/Uc8279X4Driver.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe), str(sd_dir)], check=True)
    print("[PASS] C++ firmware host compile (X4 C3 + X4 Classic/Pro S3) & runtime battery simulation passed.\n")


def test_release_version_resolver() -> None:
    print("=== [3/3] Testing scripts/resolve_release_version.py ===")
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import resolve_release_version as rrv

    # 1. No prior vX.Y.Z tags -> starts at v0.1.0 with dated title
    tag, prev, title = rrv.resolve_release(
        [],
        github_ref="refs/heads/main",
        github_sha="aaa111",
        commit_message="Initial release",
        release_date="2026-12-18",
    )
    assert (tag, prev, title) == (
        "v0.1.0",
        "",
        "Xteink X4 Photo Frame v0.1.0 (2026-12-18)",
    )

    refs = [
        [
            {"ref": "refs/tags/latest", "object": {"sha": "old"}},
            {"ref": "refs/tags/v0.1.0", "object": {"sha": "aaa111"}},
        ]
    ]

    # 2. Idempotent re-run on already-tagged commit SHA -> reuses v0.1.0 without bumping
    tag, prev, _ = rrv.resolve_release(
        refs,
        github_ref="refs/heads/main",
        github_sha="aaa111",
        commit_message="feat: would otherwise bump minor",
        release_date="2026-12-18",
    )
    assert (tag, prev) == ("v0.1.0", "")

    # 3. Default push -> patch bump v0.1.1
    tag, prev, title = rrv.resolve_release(
        refs,
        github_ref="refs/heads/main",
        github_sha="bbb222",
        commit_message="fix: tweak contrast defaults",
        release_date="2026-12-19",
    )
    assert (tag, prev, title) == (
        "v0.1.1",
        "v0.1.0",
        "Xteink X4 Photo Frame v0.1.1 (2026-12-19)",
    )

    # 4. feat: commit -> minor bump v0.2.0
    refs_011 = refs + [[{"ref": "refs/tags/v0.1.1", "object": {"sha": "bbb222"}}]]
    tag, prev, _ = rrv.resolve_release(
        refs_011,
        github_ref="refs/heads/main",
        github_sha="ccc333",
        commit_message="feat(dither): add ordered halftone preset",
        release_date="2026-12-20",
    )
    assert (tag, prev) == ("v0.2.0", "v0.1.1")

    # 5. Breaking change -> major bump v1.0.0
    refs_020 = refs_011 + [[{"ref": "refs/tags/v0.2.0", "object": {"sha": "ccc333"}}]]
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/heads/main",
        github_sha="ddd444",
        commit_message="feat!: new manifest schema",
        release_date="2026-12-21",
    )
    assert (tag, prev) == ("v1.0.0", "v0.2.0")

    # 6. Manual workflow_dispatch input override (with or without leading 'v')
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/heads/main",
        input_version="1.2.0",
        github_sha="eee555",
        release_date="2026-12-22",
    )
    assert (tag, prev) == ("v1.2.0", "v0.2.0")

    # 7. Explicit pushed git tag refs/tags/v2.0.0
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/tags/v2.0.0",
        github_sha="fff666",
        release_date="2026-12-23",
    )
    assert (tag, prev) == ("v2.0.0", "v0.2.0")
    print("[PASS] Semantic release version & dated title resolver tests passed.")


def main() -> int:
    sdk_dir = ensure_freeink_sdk()
    with tempfile.TemporaryDirectory(prefix="x4-photo-frame-test-") as tmp:
        tmp_path = Path(tmp)
        sd_dir = test_python_studio(tmp_path)
        test_cpp_firmware_host(tmp_path, sdk_dir, sd_dir)
    test_release_version_resolver()
    print("\nAll verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
