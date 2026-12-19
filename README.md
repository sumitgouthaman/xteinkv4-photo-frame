# Xteink X4 E-Ink Photo Frame

[![Build & Test](https://github.com/sumitgouthaman/xteinkv4-photo-frame/actions/workflows/build.yml/badge.svg)](https://github.com/sumitgouthaman/xteinkv4-photo-frame/actions/workflows/build.yml)

Minimal, battery-focused custom firmware and `uv` SD-card reconciliation tool that turns an **Xteink X4** (`ESP32-C3`, plus optional targets for `X4 Classic` / `X4 Pro`) into a dedicated black-and-white (or 4-tone grayscale) digital photo frame.

## SD Card Layout

```text
<SD_CARD_ROOT>/
├── images/             # Drop your raw HEIC / JPG / PNG / WebP / GIF / TIFF photos here
├── processed/          # Auto-managed by sync_images.py (panel-ready 800x480 BMPs)
├── comparisons/        # Created on demand by --compare (giant 1:1 option grid PNGs)
├── photo_frame.toml    # Auto-created config file (dithering, interval, orientation, etc.)
└── sync_images.py      # (Optional) copy tools/sync_images.py right onto the SD card
```

## 1. Prepare & Reconcile Photos (with `uv`)

You only need [`uv`](https://docs.astral.sh/uv/) installed — dependencies (`pillow`, `pillow-heif`, `numpy`) are fetched automatically in an isolated cache with zero setup, including native iPhone/iPad `.heic` / `.heif` photo support:

```bash
uv run tools/sync_images.py /path/to/sdcard
```

*(If you copy `tools/sync_images.py` onto the root of your SD card, you can simply run `uv run /path/to/sdcard/sync_images.py` with no path arguments.)*

### What `sync_images.py` does:
1. Creates `images/`, `processed/`, and a commented `photo_frame.toml` on first run (defaulting to **`gray4` 4-tone grayscale + `floyd-steinberg` dithering + `auto_rotate = true`** for natural photographs).
2. Converts new or modified photos (including `.heic`/`.heif`, `.jpg`, `.png`, `.webp`, `.gif`, `.tiff`, `.bmp`) in `images/` into `800×480` panel-ready `.bmp` files in `processed/`.
3. Skips already up-to-date images, automatically deletes stale files from `processed/` when you remove photos from `images/`, and re-converts all photos automatically whenever you change dithering or framing settings.

### Compare All Processing Combinations (`--compare`):

Not sure which dithering algorithm, color mode, framing, or gamma looks best on your photos? Generate a giant 1:1 native-resolution comparison grid PNG (`114` panels per photo: `6` framing/histogram references + `108` color-mode × tone-profile × dither combinations, each labeled with its exact CLI flags) into `comparisons/`:

```bash
# Generate giant comparison grid PNGs for every photo in <sdcard>/images/:
uv run tools/sync_images.py /path/to/sdcard --compare

# Or test a single photo file directly (including .heic):
uv run tools/sync_images.py /path/to/IMG_1234.HEIC --compare
```

### Useful CLI Overrides (or edit `photo_frame.toml`):

```bash
# Switch from default 4-tone grayscale (gray4 + floyd-steinberg) to crisp 1-bit B&W:
uv run tools/sync_images.py /path/to/sdcard --color-mode bw --dither stucki

# Classic high-contrast Macintosh / newspaper 1-bit Atkinson look:
uv run tools/sync_images.py /path/to/sdcard --color-mode bw --dither atkinson

# Disable automatic 90-degree rotation of opposite-aspect photos and letterbox instead:
uv run tools/sync_images.py /path/to/sdcard --no-auto-rotate --fit contain

# Cycle every 15 mins for 10 hours, then cut battery power (0 uA) overnight:
uv run tools/sync_images.py /path/to/sdcard --interval-minutes 15 --auto-off-hours 10
```

Supported `--dither` modes: `floyd-steinberg` (default), `stucki`, `jarvis`, `sierra`, `sierra-lite`, `atkinson`, `bayer8`, `bayer4`, `none`.

## 2. Backup & Flash Firmware

### Step A: Back up your current flash (optional, recommended once)
With your X4 awake and connected over USB-C:

```bash
uvx --from esptool esptool.py --chip esp32c3 read_flash 0x0 0x1000000 x4_backup.bin
```

### Step B (Option 1): Flash prebuilt `.bin` from GitHub Releases (no PlatformIO needed)
1. Download **`xteink-x4-photo-frame.bin`** directly from the [Latest Release](https://github.com/sumitgouthaman/xteinkv4-photo-frame/releases/latest) *(no unzipping required; `sync_images.py` is also attached there for convenience)*.
2. Flash in Chrome/Edge via [crosspointreader.com/#flash-tools](https://crosspointreader.com/#flash-tools) (**X4** → **Custom .bin**), or via CLI:
   ```bash
   uvx --from esptool esptool.py --chip esp32c3 --baud 921600 write_flash 0x10000 xteink-x4-photo-frame.bin
   ```

### Step B (Option 2): Build & flash locally with PlatformIO
[`scripts/ensure_sdk.py`](./scripts/ensure_sdk.py) automatically clones [`Free-Ink/freeink-sdk`](https://github.com/Free-Ink/freeink-sdk) on first build:

```bash
uvx --from platformio pio run -e xteink_x4 --target upload
```

## 3. Physical Button Controls on the X4

* **Turn ON (from 0 µA power-off):** Press the side **Power** button.
* **Skip to next photo immediately:** Short-tap the side **Power** button (also resets the 15-minute timer).
* **Turn completely OFF (`0 µA` battery draw):** Hold the side **Power** button for ~1.5 seconds while running.

## 4. Running Host Tests

To run the end-to-end Python image-sync tests and C++20 host firmware simulation (requires `uv` and a C++20 compiler such as `g++`):

```bash
python3 tests/verify_host.py
```

## License

MIT License — see [LICENSE](./LICENSE).
