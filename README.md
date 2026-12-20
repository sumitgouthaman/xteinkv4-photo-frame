# Xteink X4 E-Ink Photo Frame

[![Build & Test](https://github.com/sumitgouthaman/xteinkv4-photo-frame/actions/workflows/build.yml/badge.svg)](https://github.com/sumitgouthaman/xteinkv4-photo-frame/actions/workflows/build.yml)

Minimal, battery-focused custom firmware and a local `uv` web studio (`studio/`) that turns an **Xteink X4** (`ESP32-C3`, plus optional targets for `X4 Classic` / `X4 Pro`) into a dedicated 4-tone grayscale or 1-bit black-and-white digital photo frame.

## SD Card Layout

```text
<SD_CARD_ROOT>/
├── frame.cfg                     # Top-level slideshow config read by ESP32 firmware (interval, shuffle, auto-off)
├── studio_preferences.yaml       # Studio settings (mount orientation & defaults for newly added photos)
├── images/                       # Original source photos (HEIC / JPG / PNG / WebP / GIF / TIFF / BMP)
└── processed/
    ├── per_image_settings.yaml   # Per-image rotation, crop/pan/zoom, color mode, dithering, and tone sliders
    └── *.bmp                     # Auto-synced panel-ready 800x480 BMPs (clean source stems, alphabetical)
```

## 1. Manage & Sync Photos with the Local Web Studio

![Xteink X4 Photo Frame Studio](docs/studio.png)

You only need [`uv`](https://docs.astral.sh/uv/) installed — dependencies (`fastapi`, `uvicorn`, `pillow`, `pillow-heif`, `python-multipart`, `pyyaml`) are fetched automatically with zero setup:

```bash
uv run studio/app.py /path/to/sdcard
```

*(You can also download and unzip `xteink-x4-studio.zip` from the [Latest Release](https://github.com/sumitgouthaman/xteinkv4-photo-frame/releases/latest) without cloning the repo. If you copy the `studio/` folder onto your SD card root, you can launch with `uv run studio/app.py` with no path argument.)*

Launching `studio/app.py` automatically opens your browser to the local studio UI (pass `--no-browser` or `--port <N>` if desired).

### Studio Features
* **Drag-and-drop & live sync:** Drop images anywhere in the window (or click **Add Photos**) to import them into `images/` and immediately write panel-ready `800×480` BMPs into `processed/`. Pre-existing photos in `images/` are auto-imported on startup, and deleting a photo removes it from `images/`, `processed/*.bmp`, and `processed/per_image_settings.yaml`.
* **Mount vs. photo orientation:** Always rotate each photo (`0°`, `90°`, `180°`, `270°`) so it looks right-side-up on your monitor. Pick how the X4 reader is physically mounted (**Portrait**, **Portrait Inverted**, **Landscape**, or **Landscape Inverted**); the studio rotates the exported `800×480` BMP buffer internally and immediately re-syncs `processed/`.
* **Interactive framing:** Unified continuous **Zoom** slider from `-1.0` (**Contain** with paper white or ink black letterbox bars) through smooth zoomed-in letterbox, `0.0` (**Cover**, filling the screen edge-to-edge), and up to `+3.0×` crop — with quick-snap **Contain** / **Cover** presets and live drag-to-pan & scroll-wheel zoom directly on the X4 bezel preview (including panning in zoomed-in letterbox mode).
* **Color mode, dithering & `2 × 9` comparison grid:** Per-photo toggle between `gray4` (4-tone hardware grayscale) and `bw` (1-bit pure black & white) with 9 dithering algorithms (`floyd-steinberg`, `stucki`, `jarvis`, `sierra`, `sierra-lite`, `atkinson`, `bayer8`, `bayer4`, `none`). Click **Compare 2 × 9 Grid** to view all 18 combinations side-by-side with **1:1 Native Pixel Zoom** (lockstep panning across all 18 tiles).
* **Fine-tuning sliders & defaults:** Adjust auto-contrast, cutoff, brightness, contrast, gamma, sharpen, dither strength, and invert per image (double-click any slider to reset individually). Configure **Slideshow** (`frame.cfg`), **Defaults** for newly added photos (`studio_preferences.yaml`), and optionally **Apply style to all images**.

Every change made in the studio is immediately written and synced to `/processed`.

## 2. Backup & Flash Firmware

### Step A: Back up your current flash (optional, recommended once)
With your X4 awake and connected over USB-C:

```bash
uvx --from esptool esptool.py --chip esp32c3 read_flash 0x0 0x1000000 x4_backup.bin
```

### Step B (Option 1): Flash prebuilt `.bin` from GitHub Releases (no PlatformIO needed)
1. Download **`xteink-x4-photo-frame.bin`** directly from the [Latest Release](https://github.com/sumitgouthaman/xteinkv4-photo-frame/releases/latest).
2. Flash in Chrome/Edge via [crosspointreader.com/#flash-tools](https://crosspointreader.com/#flash-tools) (**X4** → **Custom .bin**), or via CLI:
   ```bash
   uvx --from esptool esptool.py --chip esp32c3 --baud 921600 write_flash 0x10000 xteink-x4-photo-frame.bin
   ```

### Step B (Option 2): Build & flash locally with PlatformIO
[`scripts/ensure_sdk.py`](./scripts/ensure_sdk.py) automatically clones [`Free-Ink/freeink-sdk`](https://github.com/Free-Ink/freeink-sdk) on first build:

```bash
uvx --from platformio pio run -e xteink_x4 --target upload
```

## 3. Physical Button Controls & Battery Indicators on the X4

* **Turn ON (from 0 µA power-off):** Press the side **Power** button. Cold boot briefly displays a bottom-right pill with the **firmware version and battery `%`** (`10%` steps via rested LiPo ADC divider on ESP32-C3 X4; `1%` steps via CW2017 fuel gauge on ESP32-S3 X4 Classic / X4 Pro) for 3 seconds before redrawing the clean photo.
* **Skip to next photo immediately:** Short-tap the side **Power** button (also resets the 15-minute timer).
* **Turn completely OFF (`0 µA` battery draw):** Hold the side **Power** button for ~1.5 seconds while running.
* **Auto power-off (optional):** Set **Auto power-off (hours)** in the Studio **Slideshow** modal (`auto_off_seconds` in `frame.cfg`, `0` = stay on 24/7). **Disable auto-off when connected to power** is enabled by default (`disable_auto_off_on_power=1`), keeping the slideshow running while plugged into USB-C unless turned off.
* **Low-battery indicator:** When unplugged and battery drops to `≤ 20%` (customizable via optional `low_battery_percent=<0..100>` in `frame.cfg`, `0` to disable), a compact battery icon + `%` pill remains in the bottom-right corner across refreshes until recharged.

## 4. Running Host Tests

To run the end-to-end `studio/` server/imaging tests, C++20 host firmware simulation, and release version resolver tests (requires `uv` and a C++20 compiler such as `g++`):

```bash
uv run tests/verify_host.py
```

## License

MIT License — see [LICENSE](./LICENSE).
