#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26.0",
#   "pillow>=10.3.0",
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

PANEL_NATIVE_WIDTH = 800
PANEL_NATIVE_HEIGHT = 480

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
}

DITHER_MODES = (
    "atkinson",
    "floyd-steinberg",
    "jarvis",
    "stucki",
    "sierra",
    "sierra-lite",
    "bayer4",
    "bayer8",
    "none",
)

COLOR_MODES = ("bw", "gray4")
ORIENTATIONS = ("portrait", "landscape", "portrait-inverted", "landscape-inverted")
FIT_MODES = ("cover", "contain")
BACKGROUNDS = ("white", "black")

MANIFEST_FILENAME = ".manifest.json"
FRAME_CONFIG_FILENAME = "frame.cfg"
DEFAULT_TOML_FILENAME = "photo_frame.toml"

# Measured 4-gray luminance levels (0..255) on Xteink X4's SSD1677 panel.
SSD1677_GRAY4_LEVELS = (0, 89, 204, 255)
# Canonical BMP palette values written to 4-bit indexed BMPs (indices 0..3).
BMP_GRAY4_PALETTE = (0, 85, 170, 255)

DEFAULT_TOML_TEMPLATE = """\
# Xteink X4 Photo Frame Configuration
# Edit settings below and re-run: uv run sync_images.py <sd_card_path>

[slideshow]
# Minutes between automatic photo changes in deep sleep
interval_minutes = 15

# Randomize playback order on device (true / false)
shuffle = false

# Optional battery-saver auto power-off after N hours (0 = run continuously 24/7).
# For example, 10 = cycle every 15 mins for 10 hours, then cut battery power (0 uA)
# overnight until you tap the side power button again.
auto_off_hours = 0

[conversion]
# Color mode:
#   "bw"    = Crisp 1-bit pure black & white (fastest refresh, classic e-ink look)
#   "gray4" = 4-tone hardware grayscale (black, dark gray, light gray, white)
color_mode = "bw"

# Dithering algorithm:
#   "atkinson"        = Crisp high-contrast midtones (recommended for 1-bit e-ink)
#   "floyd-steinberg" = Smooth photographic gradients
#   "jarvis"          = Detailed soft gradients (Jarvis-Judice-Ninke)
#   "stucki"          = Slightly sharper wide-kernel diffusion
#   "sierra"          = Balanced 3-row error diffusion
#   "sierra-lite"     = Fast 2-row error diffusion
#   "bayer4"          = Retro 4x4 halftone / crosshatch ordered matrix
#   "bayer8"          = Finer 8x8 halftone ordered matrix
#   "none"            = Hard black/white threshold (best for line art & text)
dither = "atkinson"

# How you stand/mount the X4 reader:
#   "portrait"           = Upright (480x800), buttons at the bottom
#   "landscape"          = Horizontal (800x480), buttons on the right
#   "portrait-inverted"  = Upside-down upright (480x800), buttons at the top
#   "landscape-inverted" = Horizontal (800x480), buttons on the left
orientation = "portrait"

# Aspect ratio handling:
#   "cover"   = Fill the entire screen edge-to-edge (center crop)
#   "contain" = Show entire photo without cropping (adds letterbox bars)
fit = "cover"

# Automatically rotate photos whose aspect ratio is opposite the frame orientation
auto_rotate = false

# Letterbox background color when fit = "contain" ("white" or "black")
background = "white"

# Stretch histogram so shadows hit true black and highlights hit paper white
auto_contrast = true
auto_contrast_cutoff = 1.0

# Fine tuning multipliers (1.0 = neutral)
brightness = 1.0
contrast = 1.05
gamma = 1.0
sharpen = 1.15
dither_strength = 1.0
invert = false
"""


@dataclass(frozen=True)
class ConversionSettings:
    color_mode: str = "bw"
    dither: str = "atkinson"
    orientation: str = "portrait"
    fit: str = "cover"
    auto_rotate: bool = False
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


def load_toml_config(
    config_path: Path,
) -> tuple[ConversionSettings, SlideshowSettings]:
    if not config_path.exists():
        return ConversionSettings(), SlideshowSettings()
    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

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

    return ConversionSettings(**conv_kwargs), SlideshowSettings(**slide_kwargs)


def convert_single_image(src_path: Path, dst_path: Path, settings: ConversionSettings) -> None:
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
        f"[{settings.color_mode}, dither={settings.dither}, orientation={settings.orientation}, fit={settings.fit}]: "
        f"{converted_count} converted, {skipped_count} up-to-date, {removed_count} removed"
        + (f", {failed_count} failed" if failed_count else "")
        + f" ({len(planned)} total in images/)."
    )
    if len(planned) == 0:
        print(f"Tip: Drop your photos into {images_dir} and re-run this script.")
    return 1 if failed_count else 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reconcile <sd_root>/images/ into Xteink X4 e-ink BMPs in <sd_root>/processed/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "sd_root",
        nargs="?",
        default=None,
        help="Path to SD card root (defaults to current directory or script directory).",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Optional TOML config path (defaults to <sd_root>/{DEFAULT_TOML_FILENAME}).",
    )
    p.add_argument("--color-mode", choices=COLOR_MODES, help="1-bit B&W ('bw') or 4-tone gray ('gray4').")
    p.add_argument("--dither", choices=DITHER_MODES, help="Dithering algorithm.")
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
    sd_root = resolve_sd_root(args.sd_root)
    config_path = args.config.expanduser().resolve() if args.config else (sd_root / DEFAULT_TOML_FILENAME)

    conv, slide = load_toml_config(config_path)
    conv, slide = apply_overrides(conv, slide, args)
    return reconcile(sd_root, conv, slide, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
