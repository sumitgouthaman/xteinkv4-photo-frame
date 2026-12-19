"""Pure-Pillow image framing, tone adjustment, dithering, and BMP export engine.

Designed with zero numpy dependency so cold starts via `uv run` are fast and
the studio runs cleanly offline in standard Python + Pillow environments.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageEnhance, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

PANEL_NATIVE_WIDTH = 800
PANEL_NATIVE_HEIGHT = 480

# Measured 4-gray luminance levels (0..255) on Xteink X4's SSD1677 panel.
SSD1677_GRAY4_LEVELS: tuple[int, int, int, int] = (0, 89, 204, 255)
BMP_GRAY4_PALETTE: tuple[int, int, int, int] = SSD1677_GRAY4_LEVELS

COLOR_MODES: tuple[str, ...] = ("gray4", "bw")
DITHER_MODES: tuple[str, ...] = (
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
MOUNT_ORIENTATIONS: tuple[str, ...] = (
    "portrait",
    "portrait-inverted",
    "landscape",
    "landscape-inverted",
)
BACKGROUNDS: tuple[str, ...] = ("white", "black")
IMAGE_ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)
ZOOM_MIN = -1.0
ZOOM_MAX = 3.0

SUPPORTED_EXTENSIONS: set[str] = {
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

TONE_FIELDS: tuple[str, ...] = (
    "auto_contrast",
    "auto_contrast_cutoff",
    "brightness",
    "contrast",
    "gamma",
    "sharpen",
    "dither_strength",
    "invert",
)

STYLE_FIELDS: tuple[str, ...] = (
    "color_mode",
    "dither",
    "zoom",
    "background",
    *TONE_FIELDS,
)

BATCH_STYLE_NO_ZOOM_FIELDS: tuple[str, ...] = (
    "color_mode",
    "dither",
    "background",
    *TONE_FIELDS,
)

# Error-diffusion kernels: (divisor, tuple of (dx, dy, weight)).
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


@dataclass(frozen=True)
class ImageStyleDefaults:
    color_mode: str = "gray4"
    dither: str = "floyd-steinberg"
    zoom: float = 0.0
    background: str = "white"
    auto_contrast: bool = True
    auto_contrast_cutoff: float = 1.0
    brightness: float = 1.0
    contrast: float = 1.05
    gamma: float = 1.0
    sharpen: float = 1.15
    dither_strength: float = 1.0
    invert: bool = False

    def validate(self) -> "ImageStyleDefaults":
        if self.color_mode not in COLOR_MODES:
            raise ValueError(f"Invalid color_mode {self.color_mode!r}; choose from {COLOR_MODES}")
        if self.dither not in DITHER_MODES:
            raise ValueError(f"Invalid dither {self.dither!r}; choose from {DITHER_MODES}")
        if self.background not in BACKGROUNDS:
            raise ValueError(f"Invalid background {self.background!r}; choose from {BACKGROUNDS}")
        zoom = max(ZOOM_MIN, min(ZOOM_MAX, float(self.zoom)))
        cutoff = max(0.0, min(44.9, float(self.auto_contrast_cutoff)))
        brightness = max(0.1, min(4.0, float(self.brightness)))
        contrast = max(0.1, min(4.0, float(self.contrast)))
        gamma = max(0.1, min(4.0, float(self.gamma)))
        sharpen = max(0.0, min(5.0, float(self.sharpen)))
        dither_strength = max(0.0, min(1.5, float(self.dither_strength)))
        return ImageStyleDefaults(
            color_mode=self.color_mode,
            dither=self.dither,
            zoom=round(zoom, 4),
            background=self.background,
            auto_contrast=bool(self.auto_contrast),
            auto_contrast_cutoff=round(cutoff, 3),
            brightness=round(brightness, 3),
            contrast=round(contrast, 3),
            gamma=round(gamma, 3),
            sharpen=round(sharpen, 3),
            dither_strength=round(dither_strength, 3),
            invert=bool(self.invert),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PerImageSettings(ImageStyleDefaults):
    rotation: int = 0
    pan_x: float = 0.5
    pan_y: float = 0.5

    def validate(self) -> "PerImageSettings":
        base = ImageStyleDefaults(
            color_mode=self.color_mode,
            dither=self.dither,
            zoom=self.zoom,
            background=self.background,
            auto_contrast=self.auto_contrast,
            auto_contrast_cutoff=self.auto_contrast_cutoff,
            brightness=self.brightness,
            contrast=self.contrast,
            gamma=self.gamma,
            sharpen=self.sharpen,
            dither_strength=self.dither_strength,
            invert=self.invert,
        ).validate()
        rot = int(self.rotation) % 360
        if rot not in IMAGE_ROTATIONS:
            raise ValueError(f"Invalid rotation {self.rotation!r}; choose from {IMAGE_ROTATIONS}")
        pan_x = max(0.0, min(1.0, float(self.pan_x)))
        pan_y = max(0.0, min(1.0, float(self.pan_y)))
        return PerImageSettings(
            **asdict(base),
            rotation=rot,
            pan_x=round(pan_x, 4),
            pan_y=round(pan_y, 4),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def render_signature(self, mount_orientation: str) -> str:
        payload = asdict(self)
        payload["mount_orientation"] = mount_orientation
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def framing_and_tone_key(self, mount_orientation: str) -> str:
        """Cache key for the pre-dithered upright grayscale buffer."""
        is_portrait = mount_orientation in ("portrait", "portrait-inverted")
        payload = {
            "is_portrait": is_portrait,
            "rotation": self.rotation,
            "background": self.background,
            "zoom": self.zoom,
            "pan_x": self.pan_x,
            "pan_y": self.pan_y,
            "auto_contrast": self.auto_contrast,
            "auto_contrast_cutoff": self.auto_contrast_cutoff,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "gamma": self.gamma,
            "sharpen": self.sharpen,
            "invert": self.invert,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_style_defaults(cls, defaults: ImageStyleDefaults) -> "PerImageSettings":
        return cls(**asdict(defaults), rotation=0, pan_x=0.5, pan_y=0.5).validate()


def logical_frame_size(mount_orientation: str) -> tuple[int, int]:
    """Return upright logical (width, height) for the given physical mount orientation."""
    if mount_orientation not in MOUNT_ORIENTATIONS:
        raise ValueError(f"Invalid mount_orientation {mount_orientation!r}")
    if mount_orientation in ("portrait", "portrait-inverted"):
        return PANEL_NATIVE_HEIGHT, PANEL_NATIVE_WIDTH  # 480x800
    return PANEL_NATIVE_WIDTH, PANEL_NATIVE_HEIGHT  # 800x480


EXIF_ORIENTATION_TAG = 0x0112
MAX_WORKING_SOURCE_SIDE = 3200
_EXIF_SWAP_ORIENTATIONS = {5, 6, 7, 8}


def probe_upright_dimensions(src_path: Path) -> tuple[int, int]:
    """Read image dimensions and EXIF orientation from file headers without decoding pixels."""
    if not HEIF_AVAILABLE and src_path.suffix.lower() in (".heic", ".heif"):
        raise RuntimeError(
            "Install pillow-heif (or run via 'uv run studio/app.py') to process HEIC/HEIF photos."
        )
    with Image.open(src_path) as raw:
        w, h = raw.size
        try:
            orientation = raw.getexif().get(EXIF_ORIENTATION_TAG, 1)
        except Exception:  # noqa: BLE001
            orientation = 1
    if orientation in _EXIF_SWAP_ORIENTATIONS:
        return h, w
    return w, h


def load_normalized_source(src_path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, cap working resolution, and return an in-memory copy."""
    if not HEIF_AVAILABLE and src_path.suffix.lower() in (".heic", ".heif"):
        raise RuntimeError(
            "Install pillow-heif (or run via 'uv run studio/app.py') to process HEIC/HEIF photos."
        )
    with Image.open(src_path) as raw:
        im = ImageOps.exif_transpose(raw)
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            out = im.convert("RGBA")
        elif im.mode == "L":
            out = im.copy()
        else:
            out = im.convert("RGB")
    if max(out.size) > MAX_WORKING_SOURCE_SIDE:
        out.thumbnail((MAX_WORKING_SOURCE_SIDE, MAX_WORKING_SOURCE_SIDE), Image.Resampling.LANCZOS)
    return out


def apply_user_rotation(im: Image.Image, rotation_cw: int) -> Image.Image:
    """Rotate image clockwise by 0, 90, 180, or 270 degrees in viewer space.

    Note: Pillow's ROTATE_90 is counter-clockwise, so 90 deg CW uses ROTATE_270.
    """
    rot = int(rotation_cw) % 360
    if rot == 90:
        return im.transpose(Image.Transpose.ROTATE_270)
    if rot == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if rot == 270:
        return im.transpose(Image.Transpose.ROTATE_90)
    return im


def prepare_upright_grayscale(
    src_im: Image.Image,
    settings: PerImageSettings,
    mount_orientation: str,
) -> tuple[bytes, int, int]:
    """Rotate upright for viewer, composite transparency, frame to mount aspect, and apply tone sliders."""
    target_w, target_h = logical_frame_size(mount_orientation)
    im = apply_user_rotation(src_im, settings.rotation)

    bg_val = 255 if settings.background == "white" else 0
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (bg_val, bg_val, bg_val, 255))
        img = Image.alpha_composite(bg, im).convert("L")
    elif im.mode == "L":
        img = im
    else:
        img = im.convert("L")

    src_w, src_h = img.size
    contain_scale = min(target_w / src_w, target_h / src_h)
    cover_scale = max(target_w / src_w, target_h / src_h)
    zoom = max(ZOOM_MIN, min(ZOOM_MAX, float(settings.zoom)))
    if zoom >= 0.0:
        eff_scale = cover_scale * (1.0 + zoom)
    else:
        eff_scale = contain_scale + (1.0 + zoom) * (cover_scale - contain_scale)

    scaled_w = src_w * eff_scale
    if scaled_w >= target_w - 1e-6:
        dst_x = 0
        dst_w = target_w
        crop_w = min(float(src_w), target_w / eff_scale)
        slack_x = max(0.0, src_w - crop_w)
        src_left = max(0.0, min(1.0, settings.pan_x)) * slack_x
    else:
        dst_w = max(1, min(target_w, int(round(scaled_w))))
        dst_x = (target_w - dst_w) // 2
        crop_w = float(src_w)
        src_left = 0.0

    scaled_h = src_h * eff_scale
    if scaled_h >= target_h - 1e-6:
        dst_y = 0
        dst_h = target_h
        crop_h = min(float(src_h), target_h / eff_scale)
        slack_y = max(0.0, src_h - crop_h)
        src_top = max(0.0, min(1.0, settings.pan_y)) * slack_y
    else:
        dst_h = max(1, min(target_h, int(round(scaled_h))))
        dst_y = (target_h - dst_h) // 2
        crop_h = float(src_h)
        src_top = 0.0

    region = img.resize(
        (dst_w, dst_h),
        resample=Image.Resampling.LANCZOS,
        box=(src_left, src_top, src_left + crop_w, src_top + crop_h),
    )

    # Apply tone adjustments on the photo region BEFORE pasting onto letterbox bars
    # so white/black bars stay pure and never skew auto-contrast histograms.
    if settings.auto_contrast:
        region = ImageOps.autocontrast(region, cutoff=settings.auto_contrast_cutoff)
    if settings.brightness != 1.0:
        region = ImageEnhance.Brightness(region).enhance(settings.brightness)
    if settings.contrast != 1.0:
        region = ImageEnhance.Contrast(region).enhance(settings.contrast)
    if settings.sharpen != 1.0:
        region = ImageEnhance.Sharpness(region).enhance(settings.sharpen)
    if settings.invert:
        region = ImageOps.invert(region)
    if settings.gamma != 1.0:
        inv_gamma = 1.0 / settings.gamma
        gamma_lut = [min(255, max(0, int(round(((i / 255.0) ** inv_gamma) * 255.0)))) for i in range(256)]
        region = region.point(gamma_lut)

    if dst_w == target_w and dst_h == target_h:
        img = region
    else:
        canvas = Image.new("L", (target_w, target_h), color=bg_val)
        canvas.paste(region, (dst_x, dst_y))
        img = canvas

    return img.tobytes(), target_w, target_h


def _build_bayer_matrix(size: int) -> list[list[float]]:
    """Return a normalized Bayer threshold matrix in [-0.5, 0.5]."""
    mat = [[0, 2], [3, 1]]
    cur = 2
    while cur < size:
        nxt: list[list[int]] = []
        for row in mat:
            nxt.append([4 * v + 0 for v in row] + [4 * v + 2 for v in row])
        for row in mat:
            nxt.append([4 * v + 3 for v in row] + [4 * v + 1 for v in row])
        mat = nxt
        cur *= 2
    denom = float(size * size)
    return [[(v + 0.5) / denom - 0.5 for v in row] for row in mat]


_BAYER_MATRICES: dict[int, list[list[float]]] = {
    4: _build_bayer_matrix(4),
    8: _build_bayer_matrix(8),
}


def _make_threshold_table(levels: tuple[int, ...], bias: float = 0.0) -> bytes:
    """Build a 256-entry uint8 tone-index lookup table with optional ordered dither bias."""
    thresholds = [0.5 * (levels[i] + levels[i + 1]) for i in range(len(levels) - 1)]
    out = bytearray(256)
    num_t = len(thresholds)
    for i in range(256):
        val = i + bias
        if val < 0.0:
            val = 0.0
        elif val > 255.0:
            val = 255.0
        q = 0
        while q < num_t and val >= thresholds[q]:
            q += 1
        out[i] = q
    return bytes(out)


def _compile_diffusion_kernel(
    dither_mode: str,
    levels: tuple[int, ...],
) -> Callable[[bytes, int, int, float], bytes]:
    """Compile an unrolled pure-Python error-diffusion function for fast execution."""
    divisor, taps = DIFFUSION_KERNELS[dither_mode]
    num_levels = len(levels)
    thresholds = [0.5 * (levels[i] + levels[i + 1]) for i in range(num_levels - 1)]

    offset_defs = []
    factor_defs = []
    update_lines = []
    for i, (dx, dy, weight) in enumerate(taps):
        off_expr = (
            f"{dy} * stride + {dx}"
            if dx > 0
            else (f"{dy} * stride - {-dx}" if dx < 0 else f"{dy} * stride")
        )
        if dy == 0:
            off_expr = f"{dx}"
        offset_defs.append(f"    o{i} = {off_expr}")
        factor_defs.append(f"    f{i} = {weight!r} * scale")
        update_lines.append(f"                buf[idx + o{i}] += err * f{i}")

    if num_levels == 2:
        t0 = thresholds[0]
        lv1 = float(levels[1])
        quant_block = (
            f"            if v < {t0!r}:\n"
            f"                err = v\n"
            f"            else:\n"
            f"                out[ob + x] = 1\n"
            f"                err = v - {lv1!r}\n"
        )
    else:
        t0, t1, t2 = thresholds
        lv1, lv2, lv3 = float(levels[1]), float(levels[2]), float(levels[3])
        quant_block = (
            f"            if v < {t0!r}:\n"
            f"                err = v\n"
            f"            elif v < {t1!r}:\n"
            f"                out[ob + x] = 1\n"
            f"                err = v - {lv1!r}\n"
            f"            elif v < {t2!r}:\n"
            f"                out[ob + x] = 2\n"
            f"                err = v - {lv2!r}\n"
            f"            else:\n"
            f"                out[ob + x] = 3\n"
            f"                err = v - {lv3!r}\n"
        )

    src = (
        f"def _diffuse(raw, w, h, strength):\n"
        f"    scale = strength / {divisor!r}\n"
        f"    stride = w + 4\n"
        f"    buf = [0.0] * ((h + 2) * stride)\n"
        f"    for y in range(h):\n"
        f"        rs = y * stride + 2\n"
        f"        ys = y * w\n"
        f"        buf[rs:rs + w] = raw[ys:ys + w]\n"
        f"    out = bytearray(h * w)\n"
        + "\n".join(offset_defs)
        + "\n"
        + "\n".join(factor_defs)
        + "\n"
        + "    for y in range(h):\n"
        + "        base = y * stride + 2\n"
        + "        ob = y * w\n"
        + "        for x in range(w):\n"
        + "            idx = base + x\n"
        + "            v = buf[idx]\n"
        + quant_block
        + "            if err:\n"
        + "\n".join(update_lines)
        + "\n"
        + "    return bytes(out)\n"
    )
    ns: dict[str, Callable[[bytes, int, int, float], bytes]] = {}
    exec(src, {}, ns)
    return ns["_diffuse"]


_DIFFUSION_FUNCS: dict[tuple[str, str], Callable[[bytes, int, int, float], bytes]] = {}
for _mode in COLOR_MODES:
    _lvls = (0, 255) if _mode == "bw" else SSD1677_GRAY4_LEVELS
    for _dither in DIFFUSION_KERNELS:
        _DIFFUSION_FUNCS[(_mode, _dither)] = _compile_diffusion_kernel(_dither, _lvls)


def quantize_gray_bytes(
    gray_bytes: bytes,
    w: int,
    h: int,
    color_mode: str,
    dither: str,
    dither_strength: float = 1.0,
) -> bytes:
    """Quantize upright 8-bit grayscale bytes into tone indices ({0,1} or {0,1,2,3})."""
    levels: tuple[int, ...] = (0, 255) if color_mode == "bw" else SSD1677_GRAY4_LEVELS
    strength = max(0.0, min(1.5, float(dither_strength)))

    if dither == "none" or strength == 0.0:
        lut = _make_threshold_table(levels, bias=0.0)
        return gray_bytes.translate(lut)

    if dither in ("bayer4", "bayer8"):
        size = 4 if dither == "bayer4" else 8
        mat = _BAYER_MATRICES[size]
        step = 255.0 / (len(levels) - 1)
        luts = [
            [_make_threshold_table(levels, bias=mat[my][mx] * step * strength) for mx in range(size)]
            for my in range(size)
        ]
        out = bytearray(w * h)
        for y in range(h):
            row_luts = luts[y % size]
            row_off = y * w
            for x in range(w):
                out[row_off + x] = row_luts[x % size][gray_bytes[row_off + x]]
        return bytes(out)

    fn = _DIFFUSION_FUNCS[(color_mode, dither)]
    return fn(gray_bytes, w, h, strength)


_PREVIEW_LUT_BW = [0] + [255] * 255
_PREVIEW_LUT_GRAY4 = [SSD1677_GRAY4_LEVELS[i] if i < 4 else 255 for i in range(256)]


def indices_to_preview_png(indices: bytes, w: int, h: int, color_mode: str) -> bytes:
    """Encode quantized tone indices into a fast upright grayscale PNG for browser display."""
    lut = _PREVIEW_LUT_BW if color_mode == "bw" else _PREVIEW_LUT_GRAY4
    im = Image.frombytes("L", (w, h), indices).point(lut)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def render_dither_tile_png_worker(
    gray_bytes: bytes,
    w: int,
    h: int,
    color_mode: str,
    dither: str,
    dither_strength: float,
) -> bytes:
    """Top-level picklable worker for parallel preview & 2x9 grid rendering."""
    indices = quantize_gray_bytes(gray_bytes, w, h, color_mode, dither, dither_strength)
    return indices_to_preview_png(indices, w, h, color_mode)


def rotate_indices_to_panel_native(
    indices: bytes,
    w: int,
    h: int,
    mount_orientation: str,
) -> bytes:
    """Transform upright logical viewer indices into Xteink X4 native 800x480 panel coordinates.

    Matches FreeInk SDK's `DisplayTarget::toPanel`:
      - portrait (480x800):           90 deg CCW -> Pillow ROTATE_90
      - portrait-inverted (480x800):  90 deg CW  -> Pillow ROTATE_270
      - landscape (800x480):          native     -> unchanged
      - landscape-inverted (800x480): 180 deg    -> Pillow ROTATE_180
    """
    im = Image.frombytes("L", (w, h), indices)
    if mount_orientation == "portrait":
        im = im.transpose(Image.Transpose.ROTATE_90)
    elif mount_orientation == "portrait-inverted":
        im = im.transpose(Image.Transpose.ROTATE_270)
    elif mount_orientation == "landscape-inverted":
        im = im.transpose(Image.Transpose.ROTATE_180)
    elif mount_orientation != "landscape":
        raise ValueError(f"Invalid mount_orientation {mount_orientation!r}")

    if im.size != (PANEL_NATIVE_WIDTH, PANEL_NATIVE_HEIGHT):
        raise AssertionError(
            f"Expected panel array {(PANEL_NATIVE_WIDTH, PANEL_NATIVE_HEIGHT)}, got {im.size}"
        )
    return im.tobytes()


def bmp_file_to_upright_preview_png(bmp_path: Path, mount_orientation: str) -> bytes:
    """Convert an already-synced 800x480 panel BMP back into an upright preview PNG (~2.5 ms)."""
    with Image.open(bmp_path) as raw:
        im = raw.convert("L")
    if mount_orientation == "portrait":
        im = im.transpose(Image.Transpose.ROTATE_270)
    elif mount_orientation == "portrait-inverted":
        im = im.transpose(Image.Transpose.ROTATE_90)
    elif mount_orientation == "landscape-inverted":
        im = im.transpose(Image.Transpose.ROTATE_180)
    elif mount_orientation != "landscape":
        raise ValueError(f"Invalid mount_orientation {mount_orientation!r}")
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def write_1bit_bmp(path: Path, panel_indices: bytes, *, tmp_suffix: str = ".bmp.tmp") -> int:
    """Write a standard 800x480 1-bit indexed BMP (0 = black, 1 = white, bottom-up)."""
    w, h = PANEL_NATIVE_WIDTH, PANEL_NATIVE_HEIGHT
    im1 = Image.frombytes("L", (w, h), panel_indices).point(_PREVIEW_LUT_BW, mode="1")
    top_down = im1.tobytes()
    row_stride = w // 8  # 100 bytes/row (already 4-byte aligned)
    pixel_bytes = b"".join(top_down[y * row_stride : (y + 1) * row_stride] for y in range(h - 1, -1, -1))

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
        1,  # biBitCount
        0,  # biCompression (BI_RGB)
        len(pixel_bytes),
        8636,  # ~219 DPI (pixels/meter)
        8636,
        2,  # biClrUsed
        2,  # biClrImportant
    )

    tmp_path = path.with_suffix(tmp_suffix)
    with open(tmp_path, "wb") as f:
        f.write(file_header)
        f.write(dib_header)
        f.write(palette)
        f.write(pixel_bytes)
    os.replace(tmp_path, path)
    return bf_size


def write_4gray_bmp(path: Path, panel_indices: bytes, *, tmp_suffix: str = ".bmp.tmp") -> int:
    """Write a standard 800x480 4-bit indexed BMP with 4 grayscale tones (0..3, bottom-up)."""
    w, h = PANEL_NATIVE_WIDTH, PANEL_NATIVE_HEIGHT
    # Pack two 4-bit pixels per byte (high nibble = even column, low nibble = odd column).
    even = panel_indices[0::2]
    odd = panel_indices[1::2]
    packed = bytes(((e & 0x0F) << 4) | (o & 0x0F) for e, o in zip(even, odd))
    row_stride = w // 2  # 400 bytes/row (already 4-byte aligned)
    pixel_bytes = b"".join(packed[y * row_stride : (y + 1) * row_stride] for y in range(h - 1, -1, -1))

    palette_entries = [
        struct.pack("<BBBB", BMP_GRAY4_PALETTE[i], BMP_GRAY4_PALETTE[i], BMP_GRAY4_PALETTE[i], 0)
        if i < 4
        else struct.pack("<BBBB", 0, 0, 0, 0)
        for i in range(16)
    ]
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
        4,  # biBitCount
        0,  # biCompression (BI_RGB)
        len(pixel_bytes),
        8636,
        8636,
        4,  # biClrUsed
        4,  # biClrImportant
    )

    tmp_path = path.with_suffix(tmp_suffix)
    with open(tmp_path, "wb") as f:
        f.write(file_header)
        f.write(dib_header)
        f.write(palette)
        f.write(pixel_bytes)
    os.replace(tmp_path, path)
    return bf_size


def render_bmp_from_grayscale(
    gray_bytes: bytes,
    w: int,
    h: int,
    dst_path: Path,
    color_mode: str,
    dither: str,
    dither_strength: float,
    mount_orientation: str,
    *,
    tmp_suffix: str = ".bmp.tmp",
) -> tuple[bytes, int]:
    """Quantize upright grayscale bytes, rotate to panel-native 800x480, write BMP, return (indices, bmp_bytes)."""
    indices = quantize_gray_bytes(gray_bytes, w, h, color_mode, dither, dither_strength)
    panel_indices = rotate_indices_to_panel_native(indices, w, h, mount_orientation)
    if color_mode == "bw":
        bmp_bytes = write_1bit_bmp(dst_path, panel_indices, tmp_suffix=tmp_suffix)
    else:
        bmp_bytes = write_4gray_bmp(dst_path, panel_indices, tmp_suffix=tmp_suffix)
    return indices, bmp_bytes


def render_bmp_file_worker(
    src_path: str,
    dst_path: str,
    settings_dict: dict,
    mount_orientation: str,
) -> tuple[int, int, int]:
    """Top-level picklable worker for batch BMP re-rendering across CPU cores.

    Returns `(source_width, source_height, bmp_bytes)`.
    """
    settings = PerImageSettings(**settings_dict).validate()
    src_file = Path(src_path)
    orig_w, orig_h = probe_upright_dimensions(src_file)
    src_im = load_normalized_source(src_file)
    gray_bytes, w, h = prepare_upright_grayscale(src_im, settings, mount_orientation)
    _, bmp_bytes = render_bmp_from_grayscale(
        gray_bytes,
        w,
        h,
        Path(dst_path),
        settings.color_mode,
        settings.dither,
        settings.dither_strength,
        mount_orientation,
    )
    return orig_w, orig_h, bmp_bytes
