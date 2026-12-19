#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26.0",
#   "pillow>=10.3.0",
#   "pillow-heif>=0.18.0",
# ]
# ///
"""Reconcile an SD card's `images/` folder into panel-ready BMPs in `processed/`.

Run directly with uv (no manual virtualenv or dependency installation needed):

    uv run sync_images.py /path/to/sdcard

Or copy `sync_images.py` onto the root of the SD card and run:

    uv run /path/to/sdcard/sync_images.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

PANEL_NATIVE_WIDTH = 800
PANEL_NATIVE_HEIGHT = 480

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic",
    ".heif",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
}

DITHER_MODES = (
    "floyd-steinberg",
    "stucki",
    "jarvis",
    "sierra",
    "sierra-lite",
    "atkinson",
    "bayer8",
    "bayer4",
    "none",
)

COLOR_MODES = ("gray4", "bw")
ORIENTATIONS = ("portrait", "landscape", "portrait-inverted", "landscape-inverted")
FIT_MODES = ("cover", "contain")
BACKGROUNDS = ("white", "black")

MANIFEST_FILENAME = ".manifest.json"
FRAME_CONFIG_FILENAME = "frame.cfg"
DEFAULT_TOML_FILENAME = "photo_frame.toml"
DEFAULT_COMPARISONS_DIRNAME = "comparisons"

# Measured 4-gray luminance levels (0..255) on Xteink X4's SSD1677 panel.
SSD1677_GRAY4_LEVELS = (0, 89, 204, 255)
# BMP palette written to 4-bit indexed BMPs (matches SSD1677_GRAY4_LEVELS so desktop
# BMP previews look identical to --compare tiles, while decoding to tones 0..3 on device).
BMP_GRAY4_PALETTE = SSD1677_GRAY4_LEVELS

DEFAULT_TOML_TEMPLATE = """\
# Xteink X4 Photo Frame Configuration
# Uncomment and edit any setting below to override the built-in defaults,
# then re-run: uv run sync_images.py <sd_card_path>

[slideshow]
# Minutes between automatic photo changes in deep sleep (default: 15)
# interval_minutes = 15

# Randomize playback order on device (default: false)
# shuffle = false

# Optional battery-saver auto power-off after N hours (0 = run continuously 24/7).
# For example, 10 = cycle every 15 mins for 10 hours, then cut battery power (0 uA)
# overnight until you tap the side power button again.
# auto_off_hours = 0

[conversion]
# Color mode (default: "gray4"):
#   "gray4" = 4-tone hardware grayscale (black, dark gray, light gray, white; best for photos)
#   "bw"    = Crisp 1-bit pure black & white (fastest refresh, classic print look)
# color_mode = "gray4"

# Dithering algorithm (default: "floyd-steinberg"):
#   "floyd-steinberg" = Smooth photographic gradients (default; best with gray4)
#   "stucki"          = Sharp wide-kernel diffusion (great for 1-bit portraits/skies)
#   "jarvis"          = Soft 3-row gradients (Jarvis-Judice-Ninke)
#   "sierra"          = Balanced 3-row error diffusion
#   "sierra-lite"     = Fast 2-row error diffusion
#   "atkinson"        = Crisp high-contrast midtones (classic 1-bit e-ink look)
#   "bayer8"          = Fine 8x8 halftone ordered matrix
#   "bayer4"          = Retro 4x4 halftone / crosshatch ordered matrix
#   "none"            = Hard tone threshold (best for line art & text)
# dither = "floyd-steinberg"

# How you stand/mount the X4 reader (default: "portrait"):
#   "portrait"           = Upright (480x800), buttons at the bottom
#   "landscape"          = Horizontal (800x480), buttons on the right
#   "portrait-inverted"  = Upside-down upright (480x800), buttons at the top
#   "landscape-inverted" = Horizontal (800x480), buttons on the left
# orientation = "portrait"

# Aspect ratio handling (default: "cover"):
#   "cover"   = Fill the entire screen edge-to-edge (center crop)
#   "contain" = Show entire photo without cropping (adds letterbox bars)
# fit = "cover"

# Automatically rotate photos whose aspect ratio is opposite the frame orientation (default: true)
# auto_rotate = true

# Letterbox background color when fit = "contain" ("white" or "black", default: "white")
# background = "white"

# Stretch histogram so shadows hit true black and highlights hit paper white (default: true)
# auto_contrast = true
# auto_contrast_cutoff = 1.0

# Fine tuning multipliers (1.0 = neutral)
# brightness = 1.0
# contrast = 1.05
# gamma = 1.0
# sharpen = 1.15
# dither_strength = 1.0
# invert = false
"""


@dataclass(frozen=True)
class ConversionSettings:
    color_mode: str = "gray4"
    dither: str = "floyd-steinberg"
    orientation: str = "portrait"
    fit: str = "cover"
    auto_rotate: bool = True
    background: str = "white"
    auto_contrast: bool = True
    auto_contrast_cutoff: float = 1.0
    brightness: float = 1.0
    contrast: float = 1.05
    gamma: float = 1.0
    sharpen: float = 1.15
    dither_strength: float = 1.0
    invert: bool = False

    def validate(self) -> None:
        if self.color_mode not in COLOR_MODES:
            raise ValueError(f"Invalid color_mode {self.color_mode!r}; choose from {COLOR_MODES}")
        if self.dither not in DITHER_MODES:
            raise ValueError(f"Invalid dither {self.dither!r}; choose from {DITHER_MODES}")
        if self.orientation not in ORIENTATIONS:
            raise ValueError(f"Invalid orientation {self.orientation!r}; choose from {ORIENTATIONS}")
        if self.fit not in FIT_MODES:
            raise ValueError(f"Invalid fit {self.fit!r}; choose from {FIT_MODES}")
        if self.background not in BACKGROUNDS:
            raise ValueError(f"Invalid background {self.background!r}; choose from {BACKGROUNDS}")
        if not (0.0 <= self.auto_contrast_cutoff < 45.0):
            raise ValueError("auto_contrast_cutoff must be between 0.0 and 45.0")
        if self.brightness <= 0 or self.contrast <= 0 or self.gamma <= 0 or self.sharpen < 0:
            raise ValueError("brightness, contrast, gamma must be > 0 and sharpen >= 0")
        if not (0.0 <= self.dither_strength <= 1.5):
            raise ValueError("dither_strength must be between 0.0 and 1.5")

    def signature(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SlideshowSettings:
    interval_minutes: int = 15
    shuffle: bool = False
    auto_off_hours: float = 0.0


# Error-diffusion kernels: list of (dx, dy, weight) with divisor sum.
DIFFUSION_KERNELS: dict[str, tuple[float, tuple[tuple[int, int, float], ...]]] = {
    "atkinson": (
        8.0,
        (
            (1, 0, 1.0),
            (2, 0, 1.0),
            (-1, 1, 1.0),
            (0, 1, 1.0),
            (1, 1, 1.0),
            (0, 2, 1.0),
        ),
    ),
    "floyd-steinberg": (
        16.0,
        (
            (1, 0, 7.0),
            (-1, 1, 3.0),
            (0, 1, 5.0),
            (1, 1, 1.0),
        ),
    ),
    "jarvis": (
        48.0,
        (
            (1, 0, 7.0),
            (2, 0, 5.0),
            (-2, 1, 3.0),
            (-1, 1, 5.0),
            (0, 1, 7.0),
            (1, 1, 5.0),
            (2, 1, 3.0),
            (-2, 2, 1.0),
            (-1, 2, 3.0),
            (0, 2, 5.0),
            (1, 2, 3.0),
            (2, 2, 1.0),
        ),
    ),
    "stucki": (
        42.0,
        (
            (1, 0, 8.0),
            (2, 0, 4.0),
            (-2, 1, 2.0),
            (-1, 1, 4.0),
            (0, 1, 8.0),
            (1, 1, 4.0),
            (2, 1, 2.0),
            (-2, 2, 1.0),
            (-1, 2, 2.0),
            (0, 2, 4.0),
            (1, 2, 2.0),
            (2, 2, 1.0),
        ),
    ),
    "sierra": (
        32.0,
        (
            (1, 0, 5.0),
            (2, 0, 3.0),
            (-2, 1, 2.0),
            (-1, 1, 4.0),
            (0, 1, 5.0),
            (1, 1, 4.0),
            (2, 1, 2.0),
            (-1, 2, 2.0),
            (0, 2, 3.0),
            (1, 2, 2.0),
        ),
    ),
    "sierra-lite": (
        4.0,
        (
            (1, 0, 2.0),
            (-1, 1, 1.0),
            (0, 1, 1.0),
        ),
    ),
}


def bayer_matrix(size: int) -> np.ndarray:
    """Generate a normalized Bayer threshold matrix in [-0.5, 0.5]."""
    mat = np.array([[0, 2], [3, 1]], dtype=np.float32)
    cur = 2
    while cur < size:
        mat = np.block(
            [
                [4 * mat + 0, 4 * mat + 2],
                [4 * mat + 3, 4 * mat + 1],
            ]
        )
        cur *= 2
    return (mat + 0.5) / float(size * size) - 0.5


def quantize_error_diffusion(
    gray: np.ndarray,
    levels: tuple[int, ...],
    dither_mode: str,
    strength: float,
) -> np.ndarray:
    """Quantize a 2D float32 image (0..255) into level indices 0..len(levels)-1."""
    h, w = gray.shape
    divisor, taps = DIFFUSION_KERNELS[dither_mode]
    scale = strength / divisor

    # Precompute midpoints between adjacent perceptual levels for fast O(1) lookup.
    num_levels = len(levels)
    thresholds = [0.5 * (levels[i] + levels[i + 1]) for i in range(num_levels - 1)]

    # Pad horizontally by 2 pixels and vertically by 2 rows to eliminate bounds checks
    # inside the tight pixel loop.
    pad_left = 2
    pad_right = 2
    pad_bottom = 2
    stride = w + pad_left + pad_right
    buf = [0.0] * ((h + pad_bottom) * stride)
    flat_src = gray.astype(np.float32).tolist()
    for y in range(h):
        row_start = y * stride + pad_left
        buf[row_start : row_start + w] = flat_src[y]

    weighted_taps = tuple((dy * stride + dx, weight * scale) for dx, dy, weight in taps)
    out = bytearray(h * w)

    if num_levels == 2:
        t0 = thresholds[0]
        lv0, lv1 = float(levels[0]), float(levels[1])
        for y in range(h):
            base = y * stride + pad_left
            out_base = y * w
            for x in range(w):
                idx = base + x
                old_val = buf[idx]
                if old_val < t0:
                    q_idx = 0
                    new_val = lv0
                else:
                    q_idx = 1
                    new_val = lv1
                out[out_base + x] = q_idx
                err = old_val - new_val
                if err:
                    for offset, factor in weighted_taps:
                        buf[idx + offset] += err * factor
    else:
        t0, t1, t2 = thresholds[0], thresholds[1], thresholds[2]
        lv0, lv1, lv2, lv3 = (
            float(levels[0]),
            float(levels[1]),
            float(levels[2]),
            float(levels[3]),
        )
        for y in range(h):
            base = y * stride + pad_left
            out_base = y * w
            for x in range(w):
                idx = base + x
                old_val = buf[idx]
                if old_val < t0:
                    q_idx = 0
                    new_val = lv0
                elif old_val < t1:
                    q_idx = 1
                    new_val = lv1
                elif old_val < t2:
                    q_idx = 2
                    new_val = lv2
                else:
                    q_idx = 3
                    new_val = lv3
                out[out_base + x] = q_idx
                err = old_val - new_val
                if err:
                    for offset, factor in weighted_taps:
                        buf[idx + offset] += err * factor

    return np.frombuffer(out, dtype=np.uint8).reshape((h, w))


def quantize_image(gray: np.ndarray, settings: ConversionSettings) -> np.ndarray:
    """Return 2D uint8 array of tone indices: {0,1} for bw or {0,1,2,3} for gray4."""
    levels = (0, 255) if settings.color_mode == "bw" else SSD1677_GRAY4_LEVELS
    thresholds = [0.5 * (levels[i] + levels[i + 1]) for i in range(len(levels) - 1)]

    if settings.dither == "none" or settings.dither_strength == 0.0:
        return np.digitize(gray, thresholds).astype(np.uint8)

    if settings.dither in ("bayer4", "bayer8"):
        size = 4 if settings.dither == "bayer4" else 8
        mat = bayer_matrix(size)
        tiled = np.tile(
            mat,
            (
                (gray.shape[0] + size - 1) // size,
                (gray.shape[1] + size - 1) // size,
            ),
        )[: gray.shape[0], : gray.shape[1]]
        # Scale ordered spread to average step spacing.
        step = 255.0 / (len(levels) - 1)
        perturbed = np.clip(gray + tiled * step * settings.dither_strength, 0.0, 255.0)
        return np.digitize(perturbed, thresholds).astype(np.uint8)

    return quantize_error_diffusion(
        gray=gray,
        levels=levels,
        dither_mode=settings.dither,
        strength=settings.dither_strength,
    )


def prepare_grayscale_canvas(img: Image.Image, settings: ConversionSettings) -> np.ndarray:
    """Normalize EXIF, composite transparency, frame to logical display, and enhance."""
    img = ImageOps.exif_transpose(img)

    bg_val = 255 if settings.background == "white" else 0
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (bg_val, bg_val, bg_val, 255))
        img = Image.alpha_composite(bg, rgba).convert("L")
    else:
        img = img.convert("L")

    is_portrait_frame = settings.orientation in ("portrait", "portrait-inverted")
    target_w = PANEL_NATIVE_HEIGHT if is_portrait_frame else PANEL_NATIVE_WIDTH
    target_h = PANEL_NATIVE_WIDTH if is_portrait_frame else PANEL_NATIVE_HEIGHT

    if settings.auto_rotate:
        img_is_landscape = img.width > img.height
        frame_is_landscape = target_w > target_h
        if img_is_landscape != frame_is_landscape:
            img = img.transpose(Image.Transpose.ROTATE_90)

    if settings.fit == "cover":
        img = ImageOps.fit(
            img,
            (target_w, target_h),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
    else:
        contained = ImageOps.contain(img, (target_w, target_h), method=Image.Resampling.LANCZOS)
        canvas = Image.new("L", (target_w, target_h), color=bg_val)
        offset_x = (target_w - contained.width) // 2
        offset_y = (target_h - contained.height) // 2
        canvas.paste(contained, (offset_x, offset_y))
        img = canvas

    if settings.auto_contrast:
        img = ImageOps.autocontrast(img, cutoff=settings.auto_contrast_cutoff)
    if settings.brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(settings.brightness)
    if settings.contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(settings.contrast)
    if settings.sharpen != 1.0:
        img = ImageEnhance.Sharpness(img).enhance(settings.sharpen)
    if settings.invert:
        img = ImageOps.invert(img)

    arr = np.asarray(img, dtype=np.float32)
    if settings.gamma != 1.0:
        arr = np.clip(((arr / 255.0) ** (1.0 / settings.gamma)) * 255.0, 0.0, 255.0)
    return arr


def rotate_to_panel_native(indices: np.ndarray, orientation: str) -> np.ndarray:
    """Transform logical frame indices into Xteink X4 native 800x480 panel coordinates.

    Matches FreeInk SDK's `DisplayTarget::toPanel`:
      - portrait (480x800):           px = y,       py = 479 - x  (90 deg CCW)
      - portrait-inverted (480x800):  px = 799 - y, py = x        (90 deg CW)
      - landscape (800x480):          px = x,       py = y        (native)
      - landscape-inverted (800x480): px = 799 - x, py = 479 - y  (180 deg)
    """
    if orientation == "portrait":
        rotated = np.rot90(indices, k=1)  # 90 deg CCW: (480, 800) -> shape (480, 800) in (py, px)
    elif orientation == "portrait-inverted":
        rotated = np.rot90(indices, k=-1)  # 90 deg CW
    elif orientation == "landscape-inverted":
        rotated = np.rot90(indices, k=2)  # 180 deg
    else:
        rotated = indices

    if rotated.shape != (PANEL_NATIVE_HEIGHT, PANEL_NATIVE_WIDTH):
        raise AssertionError(f"Expected panel array (480, 800), got {rotated.shape}")
    return np.ascontiguousarray(rotated)


def write_1bit_bmp(path: Path, indices: np.ndarray) -> None:
    """Write a standard 800x480 1-bit indexed BMP (0 = black, 1 = white)."""
    h, w = indices.shape
    packed = np.packbits(indices, axis=1)  # 800 / 8 = 100 bytes/row (already 4-byte aligned)
    # Standard bottom-up BMP stores bottom row first.
    pixel_bytes = np.flipud(packed).tobytes()

    palette = struct.pack("<BBBBBBBB", 0, 0, 0, 0, 255, 255, 255, 0)
    bf_off_bits = 14 + 40 + len(palette)
    bf_size = bf_off_bits + len(pixel_bytes)

    file_header = struct.pack("<2sIHHI", b"BM", bf_size, 0, 0, bf_off_bits)
    dib_header = struct.pack(
        "<IiiHHIIiiII",
        40,  # biSize
        w,  # biWidth (800)
        h,  # biHeight (480, bottom-up)
        1,  # biPlanes
        1,  # biBitCount (1-bit)
        0,  # biCompression (BI_RGB)
        len(pixel_bytes),
        8636,  # ~219 DPI (pixels/meter)
        8636,
        2,  # biClrUsed
        2,  # biClrImportant
    )

    tmp_path = path.with_suffix(".bmp.tmp")
    with open(tmp_path, "wb") as f:
        f.write(file_header)
        f.write(dib_header)
        f.write(palette)
        f.write(pixel_bytes)
    os.replace(tmp_path, path)


def write_4gray_bmp(path: Path, indices: np.ndarray) -> None:
    """Write a standard 800x480 4-bit indexed BMP with 4 grayscale tones (0..3)."""
    h, w = indices.shape
    # Pack two 4-bit pixels per byte (high nibble = even column, low nibble = odd column).
    # 800 / 2 = 400 bytes/row (already 4-byte aligned).
    even = (indices[:, 0::2] & 0x0F) << 4
    odd = indices[:, 1::2] & 0x0F
    packed = (even | odd).astype(np.uint8)
    pixel_bytes = np.flipud(packed).tobytes()

    # 16-entry color table: entries 0..3 hold the 4 e-ink tones, remaining zeroed.
    palette_entries = []
    for i in range(16):
        g = BMP_GRAY4_PALETTE[i] if i < 4 else 0
        palette_entries.append(struct.pack("<BBBB", g, g, g, 0))
    palette = b"".join(palette_entries)

    bf_off_bits = 14 + 40 + len(palette)
    bf_size = bf_off_bits + len(pixel_bytes)

    file_header = struct.pack("<2sIHHI", b"BM", bf_size, 0, 0, bf_off_bits)
    dib_header = struct.pack(
        "<IiiHHIIiiII",
        40,  # biSize
        w,  # biWidth (800)
        h,  # biHeight (480, bottom-up)
        1,  # biPlanes
        4,  # biBitCount (4-bit indexed)
        0,  # biCompression (BI_RGB)
        len(pixel_bytes),
        8636,
        8636,
        4,  # biClrUsed (4 tones)
        4,  # biClrImportant
    )

    tmp_path = path.with_suffix(".bmp.tmp")
    with open(tmp_path, "wb") as f:
        f.write(file_header)
        f.write(dib_header)
        f.write(palette)
        f.write(pixel_bytes)
    os.replace(tmp_path, path)


def discover_source_images(images_dir: Path) -> list[Path]:
    """Return all valid source image files in deterministic sorted order."""
    found: list[Path] = []
    for root, dirs, files in os.walk(images_dir):
        # Skip hidden directories (e.g. .Spotlight-V100, .Trash)
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith(".") or fname.startswith("._"):
                continue
            ext = Path(fname).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                found.append(Path(root) / fname)
    found.sort(key=lambda p: p.relative_to(images_dir).as_posix().lower())
    return found


def make_output_filename(rel_path: Path, used_names: set[str]) -> str:
    """Map a relative path under `images/` to a clean, unique `.bmp` filename."""
    parts = list(rel_path.with_suffix("").parts)
    raw_stem = "__".join(parts)
    safe_chars = [c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in raw_stem]
    stem = "".join(safe_chars).strip("._") or "image"
    candidate = f"{stem}.bmp"
    counter = 2
    while candidate.lower() in used_names:
        candidate = f"{stem}_{counter}.bmp"
        counter += 1
    used_names.add(candidate.lower())
    return candidate


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {"settings_signature": "", "entries": {}}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"settings_signature": "", "entries": {}}


def save_manifest(manifest_path: Path, manifest: dict) -> None:
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, manifest_path)


def write_device_frame_config(processed_dir: Path, slideshow: SlideshowSettings) -> None:
    """Write a tiny key=value config read by the ESP32 photo-frame firmware."""
    cfg_path = processed_dir / FRAME_CONFIG_FILENAME
    interval_sec = max(10, int(round(slideshow.interval_minutes * 60)))
    auto_off_sec = max(0, int(round(slideshow.auto_off_hours * 3600)))
    content = (
        f"interval_seconds={interval_sec}\n"
        f"shuffle={1 if slideshow.shuffle else 0}\n"
        f"auto_off_seconds={auto_off_sec}\n"
    )
    if cfg_path.exists():
        try:
            if cfg_path.read_text(encoding="utf-8") == content:
                return
        except OSError:
            pass
    tmp = cfg_path.with_suffix(".cfg.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, cfg_path)


def resolve_sd_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "images").is_dir() or (cwd / DEFAULT_TOML_FILENAME).is_file():
        return cwd
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "images").is_dir() or (script_dir / DEFAULT_TOML_FILENAME).is_file():
        return script_dir
    return cwd


_LEGACY_SLIDESHOW_DEFAULTS = {
    "interval_minutes": 15,
    "shuffle": False,
    "auto_off_hours": 0,
}
_LEGACY_V010_CONVERSION_DEFAULTS = {
    "color_mode": "bw",
    "dither": "atkinson",
    "orientation": "portrait",
    "fit": "cover",
    "auto_rotate": False,
    "background": "white",
    "auto_contrast": True,
    "auto_contrast_cutoff": 1.0,
    "brightness": 1.0,
    "contrast": 1.05,
    "gamma": 1.0,
    "sharpen": 1.15,
    "dither_strength": 1.0,
    "invert": False,
}
_LEGACY_V020_CONVERSION_DEFAULTS = {
    **_LEGACY_V010_CONVERSION_DEFAULTS,
    "color_mode": "gray4",
    "dither": "floyd-steinberg",
}


def load_toml_config(
    config_path: Path,
    *,
    dry_run: bool = False,
) -> tuple[ConversionSettings, SlideshowSettings]:
    if not config_path.exists():
        return ConversionSettings(), SlideshowSettings()
    raw_text = config_path.read_text(encoding="utf-8")
    raw = tomllib.loads(raw_text)

    if raw_text.lstrip().startswith("# Xteink X4 Photo Frame Configuration") and raw in (
        {"slideshow": _LEGACY_SLIDESHOW_DEFAULTS, "conversion": _LEGACY_V010_CONVERSION_DEFAULTS},
        {"slideshow": _LEGACY_SLIDESHOW_DEFAULTS, "conversion": _LEGACY_V020_CONVERSION_DEFAULTS},
    ):
        if not dry_run:
            tmp = config_path.with_suffix(".toml.tmp")
            tmp.write_text(DEFAULT_TOML_TEMPLATE, encoding="utf-8")
            os.replace(tmp, config_path)
        print(
            "Migrated untouched legacy photo_frame.toml to latest defaults "
            f"(gray4, floyd-steinberg, auto_rotate=true): {config_path}"
        )
        return ConversionSettings(), SlideshowSettings()

    conv_raw = raw.get("conversion", {})
    slide_raw = raw.get("slideshow", {})

    conv_kwargs = {}
    for field_name in ConversionSettings.__dataclass_fields__:
        if field_name in conv_raw:
            conv_kwargs[field_name] = conv_raw[field_name]

    slide_kwargs = {}
    for field_name in SlideshowSettings.__dataclass_fields__:
        if field_name in slide_raw:
            slide_kwargs[field_name] = slide_raw[field_name]

    if conv_kwargs or slide_kwargs:
        merged = {**slide_kwargs, **conv_kwargs}
        summary = ", ".join(f"{k}={v!r}" for k, v in merged.items())
        print(f"Loaded config overrides from {config_path}: {summary}")

    return ConversionSettings(**conv_kwargs), SlideshowSettings(**slide_kwargs)


def convert_single_image(src_path: Path, dst_path: Path, settings: ConversionSettings) -> None:
    if not HEIF_AVAILABLE and src_path.suffix.lower() in (".heic", ".heif"):
        raise RuntimeError("Run via 'uv run sync_images.py' (or install pillow-heif) to process HEIC/HEIF photos.")
    with Image.open(src_path) as im:
        gray = prepare_grayscale_canvas(im, settings)
    # Note: logical orientation framing happens first, then dithering runs in logical
    # viewer orientation so directional diffusion / Bayer matrices look natural upright,
    # and finally pixels are rotated losslessly to the panel's 800x480 native scan.
    quantized_logical = quantize_image(gray, settings)
    panel_indices = rotate_to_panel_native(quantized_logical, settings.orientation)
    if settings.color_mode == "bw":
        write_1bit_bmp(dst_path, panel_indices)
    else:
        write_4gray_bmp(dst_path, panel_indices)


def reconcile(
    sd_root: Path,
    settings: ConversionSettings,
    slideshow: SlideshowSettings,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> int:
    settings.validate()
    images_dir = sd_root / "images"
    processed_dir = sd_root / "processed"

    if not dry_run:
        images_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)
        toml_path = sd_root / DEFAULT_TOML_FILENAME
        if not toml_path.exists():
            toml_path.write_text(DEFAULT_TOML_TEMPLATE, encoding="utf-8")
            print(f"Created default config: {toml_path}")

    source_files = discover_source_images(images_dir) if images_dir.exists() else []
    manifest_path = processed_dir / MANIFEST_FILENAME
    old_manifest = load_manifest(manifest_path)
    old_entries: dict[str, dict] = old_manifest.get("entries", {})
    sig = settings.signature()
    settings_changed = old_manifest.get("settings_signature") != sig

    used_names: set[str] = set()
    planned: list[tuple[Path, str, str]] = []  # (src_path, rel_posix, out_name)
    for src in source_files:
        rel = src.relative_to(images_dir)
        # Reuse previous output filename when unambiguous to minimize churn.
        prev = old_entries.get(rel.as_posix())
        if (
            prev
            and isinstance(prev.get("output"), str)
            and prev["output"].lower() not in used_names
        ):
            out_name = prev["output"]
            used_names.add(out_name.lower())
        else:
            out_name = make_output_filename(rel, used_names)
        planned.append((src, rel.as_posix(), out_name))

    expected_outputs = {out_name for _, _, out_name in planned}

    # 1) Prune stale/orphaned files in `processed/`
    removed_count = 0
    if processed_dir.exists():
        for existing in sorted(processed_dir.iterdir()):
            if existing.name in (MANIFEST_FILENAME, FRAME_CONFIG_FILENAME):
                continue
            if existing.is_file() and existing.name not in expected_outputs:
                removed_count += 1
                if dry_run:
                    print(f"[DRY-RUN] Remove stale: processed/{existing.name}")
                else:
                    existing.unlink(missing_ok=True)
                    print(f"Removed stale: processed/{existing.name}")

    # 2) Convert added/modified images (or all if settings changed / --force)
    new_entries: dict[str, dict] = {}
    converted_count = 0
    skipped_count = 0
    failed_count = 0
    t_start = time.perf_counter()

    for src, rel_key, out_name in planned:
        dst = processed_dir / out_name
        stat = src.stat()
        prev = old_entries.get(rel_key)

        needs_convert = force or settings_changed or (not dst.exists()) or (prev is None)
        sha = ""

        if not needs_convert and prev is not None:
            if prev.get("size") == stat.st_size and prev.get("mtime_ns") == stat.st_mtime_ns:
                sha = prev.get("sha256", "")
            else:
                sha = file_sha256(src)
                if sha != prev.get("sha256"):
                    needs_convert = True

        if not needs_convert:
            skipped_count += 1
            new_entries[rel_key] = {
                "output": out_name,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha,
            }
            continue

        if dry_run:
            print(f"[DRY-RUN] Convert: images/{rel_key} -> processed/{out_name}")
            converted_count += 1
            continue

        try:
            if not sha:
                sha = file_sha256(src)
            convert_single_image(src, dst, settings)
            new_stat = src.stat()
            new_entries[rel_key] = {
                "output": out_name,
                "size": new_stat.st_size,
                "mtime_ns": new_stat.st_mtime_ns,
                "sha256": sha,
            }
            converted_count += 1
            print(f"Converted: images/{rel_key} -> processed/{out_name}")
        except Exception as exc:  # noqa: BLE001
            failed_count += 1
            print(f"ERROR converting images/{rel_key}: {exc}", file=sys.stderr)

    if not dry_run:
        save_manifest(
            manifest_path,
            {
                "settings_signature": sig,
                "settings": asdict(settings),
                "entries": new_entries,
            },
        )
        write_device_frame_config(processed_dir, slideshow)

    elapsed = time.perf_counter() - t_start
    print(
        f"\nSync complete in {elapsed:.2f}s "
        f"[{settings.color_mode}, dither={settings.dither}, orientation={settings.orientation}, "
        f"fit={settings.fit}, auto_rotate={'on' if settings.auto_rotate else 'off'}]: "
        f"{converted_count} converted, {skipped_count} up-to-date, {removed_count} removed"
        + (f", {failed_count} failed" if failed_count else "")
        + f" ({len(planned)} total in images/)."
    )
    if len(planned) == 0:
        print(f"Tip: Drop your photos into {images_dir} and re-run this script.")
    return 1 if failed_count else 0


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_fitted_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    base_size: int,
    max_width: int,
    fill: int,
    min_size: int = 9,
) -> None:
    size = base_size
    font = _load_font(size)
    while size > min_size and draw.textlength(text, font=font) > max_width:
        size -= 1
        font = _load_font(size)
    rendered = text
    if draw.textlength(rendered, font=font) > max_width:
        while len(rendered) > 4 and draw.textlength(rendered + "...", font=font) > max_width:
            rendered = rendered[:-1]
        rendered = rendered + "..."
    draw.text(xy, rendered, fill=fill, font=font)


def _indices_to_preview_uint8(indices: np.ndarray, color_mode: str) -> np.ndarray:
    if color_mode == "bw":
        return np.where(indices == 0, 0, 255).astype(np.uint8)
    lut = np.asarray(SSD1677_GRAY4_LEVELS, dtype=np.uint8)
    return lut[indices]


def _build_compare_tone_profiles(
    base: ConversionSettings,
) -> list[tuple[str, str, ConversionSettings, str]]:
    """Return `(title, subtitle, row_settings, extra_cli_flags)` for comparison rows."""
    ac_str = "on" if base.auto_contrast else "off"
    return [
        (
            "Default / Active Tone",
            f"auto_contrast={ac_str}, c={base.contrast:g}, g={base.gamma:g}, s={base.sharpen:g}",
            base,
            "",
        ),
        (
            "Natural (No Auto-Contrast)",
            "Unstretched source histogram (c=1.0, g=1.0, s=1.0)",
            replace(base, auto_contrast=False, contrast=1.0, gamma=1.0, sharpen=1.0),
            "--no-auto-contrast --contrast 1.0 --sharpen 1.0",
        ),
        (
            "Bright Midtones (Gamma 1.3)",
            "Lifts dark shadows for reflective e-ink room light",
            replace(base, gamma=1.30),
            "--gamma 1.3",
        ),
        (
            "Deep Shadows (Gamma 0.8)",
            "Adds rich shadow depth to bright / hazy photos",
            replace(base, gamma=0.80),
            "--gamma 0.8",
        ),
        (
            "Punchy & Extra Crisp",
            "Boosted contrast=1.30 and sharpen=1.50",
            replace(base, contrast=1.30, sharpen=1.50),
            "--contrast 1.3 --sharpen 1.5",
        ),
        (
            "Soft Dither (70% Strength)",
            "Calmer grain texture (dither_strength=0.70)",
            replace(base, dither_strength=0.70),
            "--dither-strength 0.7",
        ),
    ]


def _compute_compare_row_task(
    task: tuple[np.ndarray, ConversionSettings, str],
) -> list[bytes]:
    """Worker: quantize one pre-framed grayscale row across all 9 dithering modes."""
    gray, row_base, color_mode = task
    rendered_row: list[bytes] = []
    for dither in DITHER_MODES:
        cell_settings = replace(row_base, color_mode=color_mode, dither=dither)
        indices = quantize_image(gray, cell_settings)
        preview = _indices_to_preview_uint8(indices, color_mode)
        rendered_row.append(preview.tobytes())
    return rendered_row


def generate_comparison_sheet(
    src_path: Path,
    dst_path: Path,
    rel_label: str,
    base_settings: ConversionSettings,
) -> tuple[int, int]:
    """Render a 1:1 native-resolution comparison grid PNG covering framing, tone, color, and dither options."""
    if not HEIF_AVAILABLE and src_path.suffix.lower() in (".heic", ".heif"):
        raise RuntimeError("Run via 'uv run sync_images.py' (or install pillow-heif) to process HEIC/HEIF photos.")
    with Image.open(src_path) as raw_im:
        orig_w, orig_h = raw_im.size
        src_im = raw_im.copy()

    is_portrait = base_settings.orientation in ("portrait", "portrait-inverted")
    cell_w = PANEL_NATIVE_HEIGHT if is_portrait else PANEL_NATIVE_WIDTH
    cell_h = PANEL_NATIVE_WIDTH if is_portrait else PANEL_NATIVE_HEIGHT

    tone_profiles = _build_compare_tone_profiles(base_settings)
    num_cols = len(DITHER_MODES)  # 9 dither modes
    num_tone_rows = len(tone_profiles)  # 6 tone presets per color mode

    alt_rot_title = (
        "Ref 5 · Unrotated (No Auto-Rotate)"
        if base_settings.auto_rotate
        else "Ref 5 · Auto-Rotate + Cover"
    )
    alt_rot_cli = (
        "--no-auto-rotate --fit cover"
        if base_settings.auto_rotate
        else "--auto-rotate --fit cover"
    )

    # Reference framing & preprocessing strip (6 continuous-tone reference previews)
    ref_specs: list[tuple[str, str, ConversionSettings]] = [
        ("Ref 1 · Cover (Auto-Contrast)", "--fit cover --auto-contrast", replace(base_settings, fit="cover", auto_contrast=True)),
        ("Ref 2 · Cover (Raw Histogram)", "--fit cover --no-auto-contrast", replace(base_settings, fit="cover", auto_contrast=False, contrast=1.0, sharpen=1.0)),
        ("Ref 3 · Contain (White Bars)", "--fit contain --background white", replace(base_settings, fit="contain", background="white")),
        ("Ref 4 · Contain (Black Bars)", "--fit contain --background black", replace(base_settings, fit="contain", background="black")),
        (alt_rot_title, alt_rot_cli, replace(base_settings, auto_rotate=not base_settings.auto_rotate, fit="cover")),
        ("Ref 6 · Inverted Negative", "--invert", replace(base_settings, invert=True)),
    ]
    ref_arrays = [
        np.clip(prepare_grayscale_canvas(src_im, spec_settings), 0.0, 255.0).astype(np.uint8)
        for _, _, spec_settings in ref_specs
    ]

    # Precompute the 6 grayscale canvases once, then evaluate (2 color modes x 6 rows x 9 dithers = 108 cells)
    profile_grays = [prepare_grayscale_canvas(src_im, prof_settings) for _, _, prof_settings, _ in tone_profiles]
    row_tasks: list[tuple[np.ndarray, ConversionSettings, str]] = []
    for color_mode in COLOR_MODES:
        for idx, (_, _, prof_settings, _) in enumerate(tone_profiles):
            row_tasks.append((profile_grays[idx], prof_settings, color_mode))

    max_workers = min(len(row_tasks), os.cpu_count() or 1)
    row_results: list[list[bytes]] | None = None
    if max_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                row_results = list(pool.map(_compute_compare_row_task, row_tasks))
        except (OSError, PermissionError):
            row_results = None
    if row_results is None:
        row_results = [_compute_compare_row_task(t) for t in row_tasks]

    # Layout metrics (1:1 panel pixel fidelity in every tile)
    outer_pad = 28
    left_gutter = 264
    col_gap = 18
    row_gap = 22
    cell_caption_h = 46
    tile_total_h = cell_caption_h + cell_h
    top_banner_h = 108
    ref_header_h = 46
    section_header_h = 74

    grid_x0 = outer_pad + left_gutter
    sheet_w = grid_x0 + num_cols * cell_w + (num_cols - 1) * col_gap + outer_pad
    section_rows_h = num_tone_rows * tile_total_h + (num_tone_rows - 1) * row_gap
    sheet_h = (
        top_banner_h
        + 20
        + ref_header_h
        + 12
        + tile_total_h
        + 28
        + (section_header_h + 12 + section_rows_h)
        + 28
        + (section_header_h + 12 + section_rows_h)
        + outer_pad
    )

    sheet = Image.new("L", (sheet_w, sheet_h), color=236)
    draw = ImageDraw.Draw(sheet)

    # 1. Top title banner
    draw.rectangle((0, 0, sheet_w - 1, top_banner_h - 1), fill=22)
    _draw_fitted_text(
        draw,
        (outer_pad, 18),
        f"Xteink X4 Photo Frame | Processing Comparison Grid: {rel_label}  "
        f"({orig_w}x{orig_h} source -> {cell_w}x{cell_h} frame, orientation={base_settings.orientation})",
        base_size=26,
        max_width=sheet_w - 2 * outer_pad,
        fill=255,
    )
    _draw_fitted_text(
        draw,
        (outer_pad, 58),
        "114 full-resolution 1:1 previews (6 framing references + 108 color/tone/dither combinations). "
        "Zoom to 100% to inspect true 220 PPI pixels without scaling moire, then pass any tile's CLI flags to sync_images.py.",
        base_size=16,
        max_width=sheet_w - 2 * outer_pad,
        fill=200,
    )

    cursor_y = top_banner_h + 20

    def paste_labeled_tile(
        col_idx: int,
        top_y: int,
        pixel_arr: np.ndarray,
        title: str,
        cli_hint: str,
        *,
        is_default: bool = False,
    ) -> None:
        tx = grid_x0 + col_idx * (cell_w + col_gap)
        ty = top_y
        cap_bg = 22 if is_default else 252
        title_fill = 255 if is_default else 18
        sub_fill = 205 if is_default else 85

        draw.rectangle((tx, ty, tx + cell_w - 1, ty + tile_total_h - 1), fill=cap_bg)
        _draw_fitted_text(
            draw,
            (tx + 8, ty + 5),
            f"{title}  [DEFAULT]" if is_default else title,
            base_size=14,
            max_width=cell_w - 16,
            fill=title_fill,
        )
        _draw_fitted_text(
            draw,
            (tx + 8, ty + 25),
            cli_hint,
            base_size=11,
            max_width=cell_w - 16,
            fill=sub_fill,
        )
        tile_im = Image.fromarray(pixel_arr, mode="L")
        sheet.paste(tile_im, (tx, ty + cell_caption_h))
        draw.line((tx, ty + cell_caption_h - 1, tx + cell_w - 1, ty + cell_caption_h - 1), fill=160)
        border_color = 15 if is_default else 155
        border_w = 3 if is_default else 1
        draw.rectangle(
            (tx, ty, tx + cell_w - 1, ty + tile_total_h - 1),
            outline=border_color,
            width=border_w,
        )

    # 2. Framing & Continuous-Tone Reference Strip
    draw.rectangle((outer_pad, cursor_y, sheet_w - outer_pad - 1, cursor_y + ref_header_h - 1), fill=44)
    _draw_fitted_text(
        draw,
        (outer_pad + 14, cursor_y + 12),
        "FRAMING & PREPROCESSING REFERENCES (Continuous 8-bit Grayscale Before Dithering)",
        base_size=18,
        max_width=sheet_w - 2 * outer_pad - 28,
        fill=255,
    )
    cursor_y += ref_header_h + 12

    # Left card for reference strip
    ref_card_x1 = grid_x0 - 18
    draw.rectangle((outer_pad, cursor_y, ref_card_x1, cursor_y + tile_total_h - 1), fill=248, outline=170, width=1)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 14), "Framing & Crop Options", base_size=16, max_width=left_gutter - 42, fill=18)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 40), f"Active fit: {base_settings.fit}", base_size=13, max_width=left_gutter - 42, fill=70)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 60), f"Orientation: {base_settings.orientation}", base_size=13, max_width=left_gutter - 42, fill=70)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 80), f"Auto-rotate: {str(base_settings.auto_rotate).lower()}", base_size=13, max_width=left_gutter - 42, fill=70)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 112), "Compare crop vs letterbox", base_size=12, max_width=left_gutter - 42, fill=95)
    _draw_fitted_text(draw, (outer_pad + 12, cursor_y + 130), "before choosing dither below.", base_size=12, max_width=left_gutter - 42, fill=95)

    for r_idx, ((r_title, r_cli, _), r_arr) in enumerate(zip(ref_specs, ref_arrays)):
        paste_labeled_tile(r_idx, cursor_y, r_arr, r_title, r_cli)

    # Legend & 4-gray reflectance swatch card occupying remaining 3 columns (cols 6..8)
    legend_x0 = grid_x0 + len(ref_specs) * (cell_w + col_gap)
    legend_x1 = sheet_w - outer_pad - 1
    draw.rectangle((legend_x0, cursor_y, legend_x1, cursor_y + tile_total_h - 1), fill=250, outline=160, width=1)
    legend_w = legend_x1 - legend_x0 - 36
    _draw_fitted_text(
        draw,
        (legend_x0 + 18, cursor_y + 18),
        "How to Apply Any Combination",
        base_size=22,
        max_width=legend_w,
        fill=18,
    )
    guide_lines = [
        "1. Zoom this PNG to 100% (1:1 pixels) to compare real panel dot patterns.",
        "2. Copy the CLI flags shown above your favorite tile:",
        "   uv run sync_images.py /path/to/sdcard --color-mode gray4 --dither floyd-steinberg",
        "3. Or set permanent defaults in <sd_root>/photo_frame.toml under [conversion]:",
        '   color_mode = "gray4"      # or "bw"',
        '   dither = "floyd-steinberg" # any of the 9 column names',
        "   gamma = 1.0               # >1.0 lifts shadows, <1.0 deepens shadows",
        "   contrast = 1.05           # >1.0 increases punch",
        "   sharpen = 1.15            # >1.0 crisps fine edges",
        "   dither_strength = 1.0     # 0.7 reduces grain texture",
    ]
    gy = cursor_y + 58
    for line in guide_lines:
        _draw_fitted_text(draw, (legend_x0 + 18, gy), line, base_size=14, max_width=legend_w, fill=45)
        gy += 26

    # Draw measured 4-tone gray4 panel swatch bar inside legend card
    swatch_top = gy + 18
    _draw_fitted_text(
        draw,
        (legend_x0 + 18, swatch_top),
        "Xteink X4 Measured 4-Tone Reflectance Levels (gray4):",
        base_size=14,
        max_width=legend_w,
        fill=25,
    )
    swatch_y0 = swatch_top + 26
    swatch_names = ("Tone 0 · Black (0)", "Tone 1 · Dark Gray (89)", "Tone 2 · Light Gray (204)", "Tone 3 · Paper White (255)")
    sw_w = max(80, (legend_w - 3 * 12) // 4)
    for s_idx, (lvl, s_label) in enumerate(zip(SSD1677_GRAY4_LEVELS, swatch_names)):
        sx = legend_x0 + 18 + s_idx * (sw_w + 12)
        draw.rectangle((sx, swatch_y0, sx + sw_w, swatch_y0 + 54), fill=int(lvl), outline=110, width=1)
        txt_fill = 255 if lvl < 128 else 18
        _draw_fitted_text(draw, (sx + 8, swatch_y0 + 18), s_label, base_size=12, max_width=sw_w - 16, fill=txt_fill)

    cursor_y += tile_total_h + 28

    # 3. Main Sections: gray4 (54 tiles) + bw (54 tiles)
    section_titles = {
        "gray4": 'SECTION A: 4-TONE HARDWARE GRAYSCALE (color_mode = "gray4") · 6 Tone Profiles x 9 Dither Modes',
        "bw": 'SECTION B: CRISP 1-BIT BLACK & WHITE (color_mode = "bw") · 6 Tone Profiles x 9 Dither Modes',
    }

    task_cursor = 0
    for s_idx, color_mode in enumerate(COLOR_MODES):
        draw.rectangle((outer_pad, cursor_y, sheet_w - outer_pad - 1, cursor_y + section_header_h - 1), fill=28)
        _draw_fitted_text(
            draw,
            (outer_pad + 14, cursor_y + 10),
            section_titles[color_mode],
            base_size=19,
            max_width=sheet_w - 2 * outer_pad - 28,
            fill=255,
        )
        # Repeat column headers above both sections for effortless scrolling
        for c_idx, dither in enumerate(DITHER_MODES):
            cx = grid_x0 + c_idx * (cell_w + col_gap)
            col_tag = f"--dither {dither}" + ("  [DEFAULT]" if (color_mode == "gray4" and dither == "floyd-steinberg") else "")
            draw.rectangle((cx, cursor_y + 40, cx + cell_w - 1, cursor_y + section_header_h - 6), fill=54)
            _draw_fitted_text(
                draw,
                (cx + 10, cursor_y + 45),
                col_tag,
                base_size=14,
                max_width=cell_w - 20,
                fill=245,
            )

        cursor_y += section_header_h + 12

        for r_idx, (prof_title, prof_sub, _, extra_cli) in enumerate(tone_profiles):
            row_bytes_list = row_results[task_cursor]
            task_cursor += 1

            # Row header card in left gutter
            draw.rectangle(
                (outer_pad, cursor_y, grid_x0 - 18, cursor_y + tile_total_h - 1),
                fill=250,
                outline=165,
                width=1,
            )
            _draw_fitted_text(
                draw,
                (outer_pad + 12, cursor_y + 14),
                f"{color_mode.upper()} · Row {r_idx + 1}",
                base_size=13,
                max_width=left_gutter - 42,
                fill=90,
            )
            _draw_fitted_text(
                draw,
                (outer_pad + 12, cursor_y + 36),
                prof_title,
                base_size=16,
                max_width=left_gutter - 42,
                fill=15,
            )
            _draw_fitted_text(
                draw,
                (outer_pad + 12, cursor_y + 62),
                prof_sub,
                base_size=12,
                max_width=left_gutter - 42,
                fill=70,
            )
            if extra_cli:
                _draw_fitted_text(
                    draw,
                    (outer_pad + 12, cursor_y + 90),
                    extra_cli,
                    base_size=11,
                    max_width=left_gutter - 42,
                    fill=40,
                )

            for c_idx, dither in enumerate(DITHER_MODES):
                arr = np.frombuffer(row_bytes_list[c_idx], dtype=np.uint8).reshape((cell_h, cell_w))
                is_default_cell = color_mode == "gray4" and dither == "floyd-steinberg" and r_idx == 0
                cell_title = f"{color_mode} · {dither} · {prof_title}"
                cli_parts = [f"--color-mode {color_mode}", f"--dither {dither}"]
                if extra_cli:
                    cli_parts.append(extra_cli)
                paste_labeled_tile(
                    c_idx,
                    cursor_y,
                    arr,
                    cell_title,
                    " ".join(cli_parts),
                    is_default=is_default_cell,
                )

            cursor_y += tile_total_h + (row_gap if r_idx < num_tone_rows - 1 else 0)

        if s_idx < len(COLOR_MODES) - 1:
            cursor_y += 28

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".png.tmp")
    sheet.save(tmp_path, format="PNG", compress_level=6)
    os.replace(tmp_path, dst_path)
    return sheet_w, sheet_h


def run_compare_mode(
    target_arg: str | None,
    base_settings: ConversionSettings,
    compare_dir_override: Path | None,
    *,
    dry_run: bool = False,
) -> int:
    base_settings.validate()

    explicit_file: Path | None = None
    if target_arg:
        candidate = Path(target_arg).expanduser().resolve()
        if candidate.is_file():
            explicit_file = candidate

    if explicit_file is not None:
        out_dir = (
            compare_dir_override.expanduser().resolve()
            if compare_dir_override
            else (explicit_file.parent / DEFAULT_COMPARISONS_DIRNAME)
        )
        planned = [(explicit_file, explicit_file.name, f"{explicit_file.stem}_compare.png")]
    else:
        sd_root = resolve_sd_root(target_arg)
        images_dir = sd_root / "images"
        out_dir = (
            compare_dir_override.expanduser().resolve()
            if compare_dir_override
            else (sd_root / DEFAULT_COMPARISONS_DIRNAME)
        )
        source_files = discover_source_images(images_dir) if images_dir.exists() else []
        used_names: set[str] = set()
        planned = []
        for src in source_files:
            rel = src.relative_to(images_dir)
            bmp_name = make_output_filename(rel, used_names)
            png_name = f"{Path(bmp_name).stem}_compare.png"
            planned.append((src, rel.as_posix(), png_name))

    if not planned:
        print("No source images found to compare. Add photos to images/ (or pass an image path) and re-run with --compare.")
        return 0

    t_start = time.perf_counter()
    generated = 0
    failed = 0

    for src, rel_label, out_name in planned:
        dst = out_dir / out_name
        if dry_run:
            print(f"[DRY-RUN] Compare grid: {rel_label} -> {dst}")
            generated += 1
            continue
        try:
            t_img = time.perf_counter()
            w, h = generate_comparison_sheet(src, dst, rel_label, base_settings)
            dt_img = time.perf_counter() - t_img
            print(f"Generated comparison grid ({w}x{h} px, {dt_img:.2f}s): {dst}")
            generated += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR generating comparison grid for {rel_label}: {exc}", file=sys.stderr)

    elapsed = time.perf_counter() - t_start
    print(
        f"\nComparison complete in {elapsed:.2f}s: "
        f"{generated} contact sheet(s) in {out_dir}"
        + (f" ({failed} failed)" if failed else "")
        + "."
    )
    return 1 if failed else 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reconcile <sd_root>/images/ into Xteink X4 e-ink BMPs in <sd_root>/processed/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "sd_root",
        nargs="?",
        default=None,
        help="Path to SD card root (or a single image file when using --compare).",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Optional TOML config path (defaults to <sd_root>/{DEFAULT_TOML_FILENAME}).",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Generate a giant 1:1 comparison grid PNG for each photo across framing, tone, color, and dither combinations.",
    )
    p.add_argument(
        "--compare-dir",
        type=Path,
        default=None,
        help=f"Output folder for --compare PNG sheets (defaults to <sd_root>/{DEFAULT_COMPARISONS_DIRNAME}/).",
    )
    p.add_argument("--color-mode", choices=COLOR_MODES, help="4-tone gray ('gray4', default) or 1-bit B&W ('bw').")
    p.add_argument("--dither", choices=DITHER_MODES, help="Dithering algorithm (default: 'floyd-steinberg').")
    p.add_argument("--orientation", choices=ORIENTATIONS, help="How the X4 is stood/mounted.")
    p.add_argument("--fit", choices=FIT_MODES, help="'cover' (crop to fill) or 'contain' (letterbox).")
    p.add_argument(
        "--auto-rotate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Auto-rotate landscape photos to portrait (or vice versa) to maximize screen fill.",
    )
    p.add_argument("--background", choices=BACKGROUNDS, help="Letterbox bar color when --fit=contain.")
    p.add_argument(
        "--auto-contrast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable automatic histogram contrast stretching.",
    )
    p.add_argument("--auto-contrast-cutoff", type=float, help="Auto-contrast percentile cutoff (default 1.0).")
    p.add_argument("--brightness", type=float, help="Brightness multiplier (1.0 = neutral).")
    p.add_argument("--contrast", type=float, help="Contrast multiplier (1.0 = neutral).")
    p.add_argument("--gamma", type=float, help="Gamma correction (1.0 = neutral, >1 brightens midtones).")
    p.add_argument("--sharpen", type=float, help="Sharpness multiplier (1.0 = neutral).")
    p.add_argument("--dither-strength", type=float, help="Error diffusion / Bayer strength (0.0 to 1.5).")
    p.add_argument(
        "--invert",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Invert black and white output.",
    )
    p.add_argument("--interval-minutes", type=float, help="Slideshow wakeup interval in minutes (default 15).")
    p.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Shuffle image playback order on device.",
    )
    p.add_argument(
        "--auto-off-hours",
        type=float,
        help="Cut battery power completely after N hours until power button press (0 = 24/7).",
    )
    p.add_argument("--force", action="store_true", help="Re-convert all images even if unchanged.")
    p.add_argument("--dry-run", action="store_true", help="Preview changes without writing files.")
    return p


def apply_overrides(
    conv: ConversionSettings,
    slide: SlideshowSettings,
    args: argparse.Namespace,
) -> tuple[ConversionSettings, SlideshowSettings]:
    conv_dict = asdict(conv)
    for key in conv_dict:
        val = getattr(args, key, None)
        if val is not None:
            conv_dict[key] = val

    slide_dict = asdict(slide)
    for key in slide_dict:
        val = getattr(args, key, None)
        if val is not None:
            slide_dict[key] = val

    return ConversionSettings(**conv_dict), SlideshowSettings(**slide_dict)


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    target_is_file = bool(args.sd_root and Path(args.sd_root).expanduser().is_file())
    sd_root = Path(args.sd_root).expanduser().resolve().parent if target_is_file else resolve_sd_root(args.sd_root)
    config_path = args.config.expanduser().resolve() if args.config else (sd_root / DEFAULT_TOML_FILENAME)

    conv, slide = load_toml_config(config_path, dry_run=args.dry_run)
    conv, slide = apply_overrides(conv, slide, args)

    if args.compare:
        return run_compare_mode(args.sd_root, conv, args.compare_dir, dry_run=args.dry_run)
    return reconcile(sd_root, conv, slide, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
