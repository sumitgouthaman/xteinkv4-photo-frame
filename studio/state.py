"""Thread-safe SD card state, YAML config, caching, and immediate `/processed` sync."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import yaml
except ImportError:
    sys.path.append("/usr/lib/python3/dist-packages")
    import yaml

from imaging import (
    BATCH_STYLE_NO_ZOOM_FIELDS,
    HEIF_AVAILABLE,
    MOUNT_ORIENTATIONS,
    STYLE_FIELDS,
    SUPPORTED_EXTENSIONS,
    TONE_FIELDS,
    ImageStyleDefaults,
    PerImageSettings,
    apply_user_rotation,
    bmp_file_to_upright_preview_png,
    load_normalized_source,
    prepare_upright_grayscale,
    probe_upright_dimensions,
    render_bmp_file_worker,
    render_bmp_from_grayscale,
)

FRAME_CFG_FILENAME = "frame.cfg"
STUDIO_PREFS_FILENAME = "studio_preferences.yaml"
PER_IMAGE_SETTINGS_FILENAME = "per_image_settings.yaml"
LEGACY_MANIFEST_FILENAME = ".manifest.json"
LEGACY_TOML_FILENAME = "photo_frame.toml"

MAX_SOURCE_CACHE_ENTRIES = 24
MAX_GRAY_CACHE_ENTRIES = 32
SOURCE_PREVIEW_MAX_SIDE = 1600


def _parse_cfg_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
        return int(norm) != 0
    return bool(val)


@dataclass(frozen=True)
class SlideshowSettings:
    interval_minutes: float = 15.0
    shuffle: bool = False
    auto_off_hours: float = 0.0
    disable_auto_off_on_power: bool = True

    def validate(self) -> "SlideshowSettings":
        # Device enforces minimum 10 seconds (0.1667 min).
        interval = max(10.0 / 60.0, min(10080.0, float(self.interval_minutes)))
        auto_off = max(0.0, min(720.0, float(self.auto_off_hours)))
        return SlideshowSettings(
            interval_minutes=round(interval, 2),
            shuffle=bool(self.shuffle),
            auto_off_hours=round(auto_off, 2),
            disable_auto_off_on_power=_parse_cfg_bool(self.disable_auto_off_on_power),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudioPreferences:
    mount_orientation: str = "portrait"
    defaults: ImageStyleDefaults = field(default_factory=ImageStyleDefaults)

    def validate(self) -> "StudioPreferences":
        if self.mount_orientation not in MOUNT_ORIENTATIONS:
            raise ValueError(
                f"Invalid mount_orientation {self.mount_orientation!r}; choose from {MOUNT_ORIENTATIONS}"
            )
        return StudioPreferences(
            mount_orientation=self.mount_orientation,
            defaults=self.defaults.validate(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "mount_orientation": self.mount_orientation,
            "defaults": self.defaults.to_dict(),
        }


def compute_image_id(rel_posix: str) -> str:
    return hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, content: str, suffix: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(suffix)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_yaml(path: Path, data: dict[str, Any]) -> None:
    rendered = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    _atomic_write_text(path, rendered, ".yaml.tmp")


def _safe_load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _parse_frame_cfg(path: Path) -> SlideshowSettings:
    interval_minutes = 15.0
    shuffle = False
    auto_off_hours = 0.0
    disable_auto_off_on_power = True
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return SlideshowSettings()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        try:
            if key == "interval_seconds":
                interval_minutes = int(val) / 60.0
            elif key == "shuffle":
                shuffle = _parse_cfg_bool(val)
            elif key == "auto_off_seconds":
                auto_off_hours = int(val) / 3600.0
            elif key == "disable_auto_off_on_power":
                disable_auto_off_on_power = _parse_cfg_bool(val)
        except ValueError:
            continue
    return SlideshowSettings(
        interval_minutes=interval_minutes,
        shuffle=shuffle,
        auto_off_hours=auto_off_hours,
        disable_auto_off_on_power=disable_auto_off_on_power,
    ).validate()


def _format_frame_cfg(slideshow: SlideshowSettings) -> str:
    s = slideshow.validate()
    interval_sec = max(10, int(round(s.interval_minutes * 60.0)))
    auto_off_sec = max(0, int(round(s.auto_off_hours * 3600.0)))
    return (
        f"interval_seconds={interval_sec}\n"
        f"shuffle={1 if s.shuffle else 0}\n"
        f"auto_off_seconds={auto_off_sec}\n"
        f"disable_auto_off_on_power={1 if s.disable_auto_off_on_power else 0}\n"
    )


def discover_source_images(images_dir: Path) -> list[Path]:
    """Return all valid source image files in deterministic sorted order."""
    found: list[Path] = []
    if not images_dir.exists():
        return found
    for root, dirs, files in os.walk(images_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith(".") or fname.startswith("._"):
                continue
            if Path(fname).suffix.lower() in SUPPORTED_EXTENSIONS:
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


def _sanitize_upload_filename(raw_name: str, images_dir: Path) -> Path:
    base = Path(raw_name).name
    suffix = Path(base).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {base}")
    raw_stem = Path(base).stem
    safe_chars = [c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in raw_stem]
    stem = "".join(safe_chars).strip("._") or "photo"
    candidate = images_dir / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = images_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def _filter_dict_fields(raw: dict[str, Any], allowed: tuple[str, ...] | set[str]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in allowed and v is not None}


def migrate_legacy_framing_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert legacy `{fit, zoom}` dicts to unified continuous `zoom` (-1.0..3.0)."""
    d = dict(raw)
    if "fit" in d and d["fit"] is not None:
        fit_val = d.pop("fit")
        z = d.get("zoom")
        if fit_val == "contain":
            if z is None or float(z) == 1.0:
                d["zoom"] = -1.0
        else:
            if z is not None:
                zf = float(z)
                if zf >= 1.0:
                    d["zoom"] = round(min(3.0, zf - 1.0), 4)
            else:
                d["zoom"] = 0.0
    return d


class StudioManager:
    """Manages SD card files, image caches, and immediate BMP reconciliation."""

    def __init__(self, sd_root: Path) -> None:
        self.sd_root = sd_root.resolve()
        self.images_dir = self.sd_root / "images"
        self.processed_dir = self.sd_root / "processed"
        self.frame_cfg_path = self.sd_root / FRAME_CFG_FILENAME
        self.prefs_path = self.sd_root / STUDIO_PREFS_FILENAME
        self.per_image_path = self.processed_dir / PER_IMAGE_SETTINGS_FILENAME

        self._lock = threading.RLock()
        self._source_cache: OrderedDict[tuple[str, int, int], Image.Image] = OrderedDict()
        self._gray_cache: OrderedDict[tuple[str, int, int, str], tuple[bytes, int, int]] = OrderedDict()
        self._pool: ProcessPoolExecutor | None = None
        self._pool_disabled = False

        self.preferences = StudioPreferences()
        self.slideshow = SlideshowSettings()
        self._entries: dict[str, dict[str, Any]] = {}
        self._id_to_rel: dict[str, str] = {}
        self._render_seq: dict[str, int] = {}
        self._image_locks: dict[str, threading.Lock] = {}

    def get_executor(self) -> ProcessPoolExecutor | None:
        with self._lock:
            if self._pool_disabled:
                return None
            if self._pool is None:
                workers = max(1, min(os.cpu_count() or 1, 8))
                if workers <= 1:
                    self._pool_disabled = True
                    return None
                try:
                    self._pool = ProcessPoolExecutor(max_workers=workers)
                except (OSError, PermissionError):
                    self._pool_disabled = True
                    return None
            return self._pool

    def shutdown(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None

    def _load_preferences(self) -> StudioPreferences:
        raw = _safe_load_yaml(self.prefs_path)
        mount = raw.get("mount_orientation", "portrait")
        defaults_raw = raw.get("defaults", {})
        if not isinstance(defaults_raw, dict):
            defaults_raw = {}
        defaults_raw = migrate_legacy_framing_dict(defaults_raw)
        valid_keys = set(ImageStyleDefaults.__dataclass_fields__.keys())
        try:
            defaults = ImageStyleDefaults(**_filter_dict_fields(defaults_raw, valid_keys)).validate()
        except (TypeError, ValueError):
            defaults = ImageStyleDefaults()
        if mount not in MOUNT_ORIENTATIONS:
            mount = "portrait"
        return StudioPreferences(mount_orientation=mount, defaults=defaults).validate()

    def _save_preferences(self) -> None:
        _atomic_write_yaml(self.prefs_path, self.preferences.to_dict())

    def _load_slideshow_and_migrate_legacy(self) -> SlideshowSettings:
        legacy_cfg = self.processed_dir / FRAME_CFG_FILENAME
        legacy_manifest = self.processed_dir / LEGACY_MANIFEST_FILENAME
        legacy_manifest.unlink(missing_ok=True)

        if not self.frame_cfg_path.exists() and legacy_cfg.exists():
            migrated = _parse_frame_cfg(legacy_cfg)
            _atomic_write_text(self.frame_cfg_path, _format_frame_cfg(migrated), ".cfg.tmp")
            legacy_cfg.unlink(missing_ok=True)
            return migrated

        legacy_cfg.unlink(missing_ok=True)
        if self.frame_cfg_path.exists():
            return _parse_frame_cfg(self.frame_cfg_path)
        return SlideshowSettings()

    def _save_slideshow(self) -> None:
        _atomic_write_text(self.frame_cfg_path, _format_frame_cfg(self.slideshow), ".cfg.tmp")

    def _load_per_image_entries(self) -> dict[str, dict[str, Any]]:
        raw = _safe_load_yaml(self.per_image_path)
        images = raw.get("images")
        if isinstance(images, dict):
            return {str(k): dict(v) for k, v in images.items() if isinstance(v, dict)}
        return {}

    def _save_per_image_entries(self) -> None:
        payload = {
            "version": 1,
            "images": {k: self._entries[k] for k in sorted(self._entries.keys(), key=str.lower)},
        }
        _atomic_write_yaml(self.per_image_path, payload)

    def _parse_settings(self, raw_settings: Any) -> PerImageSettings:
        if not isinstance(raw_settings, dict):
            return PerImageSettings.from_style_defaults(self.preferences.defaults)
        migrated = migrate_legacy_framing_dict(raw_settings)
        valid_keys = set(PerImageSettings.__dataclass_fields__.keys())
        base = PerImageSettings.from_style_defaults(self.preferences.defaults).to_dict()
        base.update(_filter_dict_fields(migrated, valid_keys))
        try:
            return PerImageSettings(**base).validate()
        except (TypeError, ValueError):
            return PerImageSettings.from_style_defaults(self.preferences.defaults)

    def _get_source_image(self, rel_posix: str, src_path: Path) -> tuple[Image.Image, int, int]:
        st = src_path.stat()
        cache_key = (rel_posix, st.st_size, st.st_mtime_ns)
        with self._lock:
            cached = self._source_cache.get(cache_key)
            if cached is not None:
                self._source_cache.move_to_end(cache_key)
                return cached, st.st_size, st.st_mtime_ns
        im = load_normalized_source(src_path)
        with self._lock:
            self._source_cache[cache_key] = im
            self._source_cache.move_to_end(cache_key)
            while len(self._source_cache) > MAX_SOURCE_CACHE_ENTRIES:
                self._source_cache.popitem(last=False)
        return im, st.st_size, st.st_mtime_ns

    def get_framed_grayscale(
        self,
        image_id: str,
        override_settings: dict[str, Any] | None = None,
    ) -> tuple[bytes, int, int, PerImageSettings]:
        """Return cached upright grayscale bytes `(gray_bytes, w, h, effective_settings)`."""
        with self._lock:
            rel_posix = self._id_to_rel.get(image_id)
            if rel_posix is None:
                raise KeyError(f"Unknown image id: {image_id}")
            entry = self._entries[rel_posix]
            src_path = self.images_dir / rel_posix
            base_settings = self._parse_settings(entry.get("settings"))
            mount = self.preferences.mount_orientation

        if override_settings:
            valid_keys = set(PerImageSettings.__dataclass_fields__.keys())
            migrated_overrides = migrate_legacy_framing_dict(override_settings)
            merged = base_settings.to_dict()
            merged.update(_filter_dict_fields(migrated_overrides, valid_keys))
            effective = PerImageSettings(**merged).validate()
        else:
            effective = base_settings

        src_im, size, mtime_ns = self._get_source_image(rel_posix, src_path)
        frame_key = effective.framing_and_tone_key(mount)
        cache_key = (image_id, size, mtime_ns, frame_key)

        with self._lock:
            cached = self._gray_cache.get(cache_key)
            if cached is not None:
                self._gray_cache.move_to_end(cache_key)
                return cached[0], cached[1], cached[2], effective

        gray_bytes, w, h = prepare_upright_grayscale(src_im, effective, mount)
        with self._lock:
            self._gray_cache[cache_key] = (gray_bytes, w, h)
            self._gray_cache.move_to_end(cache_key)
            while len(self._gray_cache) > MAX_GRAY_CACHE_ENTRIES:
                self._gray_cache.popitem(last=False)
        return gray_bytes, w, h, effective

    def get_source_preview_jpeg(self, image_id: str, rotation: int | None = None) -> bytes:
        """Return a continuous-tone upright preview JPEG (PNG if alpha) for interactive pan/zoom."""
        with self._lock:
            rel_posix = self._id_to_rel.get(image_id)
            if rel_posix is None:
                raise KeyError(f"Unknown image id: {image_id}")
            entry = self._entries[rel_posix]
            src_path = self.images_dir / rel_posix
            rot = self._parse_settings(entry.get("settings")).rotation if rotation is None else int(rotation) % 360

        src_im, _, _ = self._get_source_image(rel_posix, src_path)
        im = apply_user_rotation(src_im, rot)
        if max(im.size) > SOURCE_PREVIEW_MAX_SIDE:
            im = im.copy()
            im.thumbnail((SOURCE_PREVIEW_MAX_SIDE, SOURCE_PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if im.mode == "RGBA":
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            Image.alpha_composite(bg, im).convert("RGB").save(buf, format="JPEG", quality=88)
        elif im.mode == "L":
            im.save(buf, format="JPEG", quality=88)
        else:
            im.convert("RGB").save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def get_saved_bmp_preview_png(self, image_id: str) -> bytes | None:
        """Fast preview path: read already-synced 800x480 BMP and rotate upright outside the lock."""
        with self._lock:
            rel_posix = self._id_to_rel.get(image_id)
            if rel_posix is None:
                raise KeyError(f"Unknown image id: {image_id}")
            entry = self._entries[rel_posix]
            dst_path = self.processed_dir / entry["output"]
            mount = self.preferences.mount_orientation
        if not dst_path.is_file():
            return None
        try:
            return bmp_file_to_upright_preview_png(dst_path, mount)
        except OSError:
            return None

    def _compute_entry_metadata(
        self,
        rel_posix: str,
        out_name: str,
        settings: PerImageSettings,
        mount: str,
        *,
        prev_size: int | None = None,
        prev_mtime_ns: int | None = None,
        prev_sha: str = "",
        prev_w: int = 0,
        prev_h: int = 0,
        tmp_suffix: str = ".bmp.tmp",
    ) -> dict[str, Any]:
        """Decode (cached), frame, dither, and write BMP without holding self._lock."""
        src_path = self.images_dir / rel_posix
        dst_path = self.processed_dir / out_name
        src_im, size, mtime_ns = self._get_source_image(rel_posix, src_path)

        if prev_w > 0 and prev_h > 0 and size == prev_size and mtime_ns == prev_mtime_ns:
            orig_w, orig_h = prev_w, prev_h
        else:
            orig_w, orig_h = probe_upright_dimensions(src_path)

        gray_bytes, w, h = prepare_upright_grayscale(src_im, settings, mount)

        image_id = compute_image_id(rel_posix)
        frame_key = settings.framing_and_tone_key(mount)
        with self._lock:
            self._gray_cache[(image_id, size, mtime_ns, frame_key)] = (gray_bytes, w, h)
            self._gray_cache.move_to_end((image_id, size, mtime_ns, frame_key))
            while len(self._gray_cache) > MAX_GRAY_CACHE_ENTRIES:
                self._gray_cache.popitem(last=False)

        _, bmp_bytes = render_bmp_from_grayscale(
            gray_bytes,
            w,
            h,
            dst_path,
            settings.color_mode,
            settings.dither,
            settings.dither_strength,
            mount,
            tmp_suffix=tmp_suffix,
        )
        sha = prev_sha if (prev_sha and size == prev_size and mtime_ns == prev_mtime_ns) else _file_sha256(src_path)
        return {
            "output": out_name,
            "size": size,
            "mtime_ns": mtime_ns,
            "sha256": sha,
            "source_width": orig_w,
            "source_height": orig_h,
            "bmp_bytes": bmp_bytes,
            "render_signature": settings.render_signature(mount),
            "settings": settings.to_dict(),
        }

    def _batch_render_jobs(
        self,
        jobs: list[tuple[str, str, PerImageSettings]],
    ) -> tuple[dict[str, tuple[int, int, int]], dict[str, str]]:
        """Render multiple BMPs in parallel when beneficial.

        Returns `(results_by_rel_posix, errors_by_rel_posix)` where each result is
        `(source_width, source_height, bmp_bytes)`.
        """
        if not jobs:
            return {}, {}
        mount = self.preferences.mount_orientation
        results: dict[str, tuple[int, int, int]] = {}
        errors: dict[str, str] = {}
        pool = self.get_executor() if len(jobs) > 1 else None
        if pool is not None:
            futures = []
            for rel_posix, out_name, settings in jobs:
                src_path = str(self.images_dir / rel_posix)
                dst_path = str(self.processed_dir / out_name)
                futures.append(
                    (
                        rel_posix,
                        pool.submit(render_bmp_file_worker, src_path, dst_path, settings.to_dict(), mount),
                    )
                )
            for rel_posix, fut in futures:
                try:
                    results[rel_posix] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    errors[rel_posix] = str(exc)
        else:
            for rel_posix, out_name, settings in jobs:
                try:
                    results[rel_posix] = render_bmp_file_worker(
                        str(self.images_dir / rel_posix),
                        str(self.processed_dir / out_name),
                        settings.to_dict(),
                        mount,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors[rel_posix] = str(exc)
        return results, errors

    def reconcile(self) -> dict[str, Any]:
        """Ensure SD card directories/configs exist, import new images, prune stale BMPs, and sync."""
        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self.processed_dir.mkdir(parents=True, exist_ok=True)

            self.preferences = self._load_preferences()
            self._save_preferences()

            self.slideshow = self._load_slideshow_and_migrate_legacy()
            self._save_slideshow()

            old_entries = self._load_per_image_entries()
            source_files = discover_source_images(self.images_dir)

            used_names: set[str] = set()
            planned: list[tuple[Path, str, str]] = []
            for src in source_files:
                rel = src.relative_to(self.images_dir)
                rel_posix = rel.as_posix()
                prev = old_entries.get(rel_posix)
                if (
                    prev
                    and isinstance(prev.get("output"), str)
                    and prev["output"].lower().endswith(".bmp")
                    and prev["output"].lower() not in used_names
                ):
                    out_name = prev["output"]
                    used_names.add(out_name.lower())
                else:
                    out_name = make_output_filename(rel, used_names)
                planned.append((src, rel_posix, out_name))

            expected_outputs = {out_name for _, _, out_name in planned}
            removed = 0
            for existing in sorted(self.processed_dir.iterdir()):
                if existing.name == PER_IMAGE_SETTINGS_FILENAME:
                    continue
                if existing.is_file() and existing.name not in expected_outputs:
                    existing.unlink(missing_ok=True)
                    removed += 1

            new_entries: dict[str, dict[str, Any]] = {}
            jobs: list[tuple[str, str, PerImageSettings]] = []
            job_meta: dict[str, tuple[str, int, int, str]] = {}
            skipped = 0
            mount = self.preferences.mount_orientation

            for src, rel_posix, out_name in planned:
                st = src.stat()
                prev = old_entries.get(rel_posix)
                settings = self._parse_settings(prev.get("settings") if prev else None)
                sig = settings.render_signature(mount)
                dst = self.processed_dir / out_name

                needs_render = (
                    prev is None
                    or not dst.exists()
                    or prev.get("render_signature") != sig
                    or prev.get("output") != out_name
                )
                sha = prev.get("sha256", "") if prev else ""
                if not needs_render and prev is not None:
                    if prev.get("size") != st.st_size or prev.get("mtime_ns") != st.st_mtime_ns:
                        sha = _file_sha256(src)
                        if sha != prev.get("sha256"):
                            needs_render = True

                if not needs_render:
                    skipped += 1
                    src_w = int(prev.get("source_width", 0)) if prev else 0
                    src_h = int(prev.get("source_height", 0)) if prev else 0
                    if src_w <= 0 or src_h <= 0:
                        try:
                            src_w, src_h = probe_upright_dimensions(src)
                        except Exception:  # noqa: BLE001
                            src_w, src_h = 0, 0
                    bmp_bytes = int(prev.get("bmp_bytes", 0)) if prev else 0
                    if bmp_bytes <= 0 and dst.exists():
                        bmp_bytes = dst.stat().st_size
                    new_entries[rel_posix] = {
                        "output": out_name,
                        "size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                        "sha256": sha,
                        "source_width": src_w,
                        "source_height": src_h,
                        "bmp_bytes": bmp_bytes,
                        "render_signature": sig,
                        "settings": settings.to_dict(),
                    }
                else:
                    if not sha:
                        try:
                            sha = _file_sha256(src)
                        except OSError:
                            sha = ""
                    jobs.append((rel_posix, out_name, settings))
                    job_meta[rel_posix] = (out_name, st.st_size, st.st_mtime_ns, sig)

            results, errors = self._batch_render_jobs(jobs)
            converted = 0
            for rel_posix, out_name, settings in jobs:
                if rel_posix in errors:
                    continue
                out_name, size, mtime_ns, sig = job_meta[rel_posix]
                orig_w, orig_h, bmp_bytes = results[rel_posix]
                src = self.images_dir / rel_posix
                new_entries[rel_posix] = {
                    "output": out_name,
                    "size": size,
                    "mtime_ns": mtime_ns,
                    "sha256": _file_sha256(src),
                    "source_width": orig_w,
                    "source_height": orig_h,
                    "bmp_bytes": bmp_bytes,
                    "render_signature": sig,
                    "settings": settings.to_dict(),
                }
                converted += 1

            self._entries = new_entries
            self._id_to_rel = {compute_image_id(k): k for k in self._entries}
            self._save_per_image_entries()

            return {
                "converted": converted,
                "skipped": skipped,
                "removed": removed,
                "errors": errors,
                "total": len(self._entries),
            }

    def serialize_image(self, rel_posix: str) -> dict[str, Any]:
        """Serialize cached metadata without decoding source images."""
        entry = self._entries[rel_posix]
        settings = self._parse_settings(entry.get("settings"))
        mount = self.preferences.mount_orientation
        sig = entry.get("render_signature") or settings.render_signature(mount)

        width = int(entry.get("source_width", 0))
        height = int(entry.get("source_height", 0))
        if width <= 0 or height <= 0:
            src_path = self.images_dir / rel_posix
            try:
                width, height = probe_upright_dimensions(src_path)
                entry["source_width"] = width
                entry["source_height"] = height
            except Exception:  # noqa: BLE001
                width, height = 0, 0

        bmp_bytes = int(entry.get("bmp_bytes", 0))
        if bmp_bytes <= 0:
            dst_path = self.processed_dir / entry["output"]
            if dst_path.exists():
                bmp_bytes = dst_path.stat().st_size
                entry["bmp_bytes"] = bmp_bytes

        return {
            "id": compute_image_id(rel_posix),
            "filename": Path(rel_posix).name,
            "rel_path": rel_posix,
            "output_bmp": entry["output"],
            "bmp_bytes": bmp_bytes,
            "source_width": width,
            "source_height": height,
            "render_signature": sig,
            "settings": settings.to_dict(),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            sorted_keys = sorted(
                self._entries.keys(),
                key=lambda k: str(self._entries[k].get("output", k)).lower(),
            )
            images = [self.serialize_image(k) for k in sorted_keys]
            return {
                "sd_root": str(self.sd_root),
                "heif_available": HEIF_AVAILABLE,
                "preferences": {
                    "mount_orientation": self.preferences.mount_orientation,
                    "defaults": self.preferences.defaults.to_dict(),
                },
                "slideshow": self.slideshow.to_dict(),
                "images": images,
                "defaults_builtin": ImageStyleDefaults().to_dict(),
            }

    def add_uploaded_images(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        added: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        staged: list[tuple[Path, str, str, PerImageSettings, str]] = []
        mount = self.preferences.mount_orientation

        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self.processed_dir.mkdir(parents=True, exist_ok=True)
            mount = self.preferences.mount_orientation
            used_names = {
                str(e.get("output", "")).lower() for e in self._entries.values() if e.get("output")
            }

            for raw_name, content in files:
                try:
                    dst_src = _sanitize_upload_filename(raw_name, self.images_dir)
                    if not HEIF_AVAILABLE and dst_src.suffix.lower() in (".heic", ".heif"):
                        raise RuntimeError(
                            "HEIC/HEIF upload requires pillow-heif (launch via 'uv run studio/app.py')."
                        )
                    # Validate image bytes before keeping file on disk.
                    with Image.open(io.BytesIO(content)) as probe:
                        probe.verify()
                    tmp = dst_src.with_suffix(dst_src.suffix + ".tmp")
                    tmp.write_bytes(content)
                    os.replace(tmp, dst_src)

                    rel = dst_src.relative_to(self.images_dir)
                    rel_posix = rel.as_posix()
                    out_name = make_output_filename(rel, used_names)
                    settings = PerImageSettings.from_style_defaults(self.preferences.defaults)
                    sha = hashlib.sha256(content).hexdigest()
                    staged.append((dst_src, rel_posix, out_name, settings, sha))
                except Exception as exc:  # noqa: BLE001
                    errors.append({"filename": Path(raw_name).name, "error": str(exc)})

        if staged:
            jobs = [(rel_posix, out_name, settings) for _, rel_posix, out_name, settings, _ in staged]
            results, render_errors = self._batch_render_jobs(jobs)

            with self._lock:
                for dst_src, rel_posix, out_name, settings, sha in staged:
                    if rel_posix in render_errors:
                        dst_src.unlink(missing_ok=True)
                        (self.processed_dir / out_name).unlink(missing_ok=True)
                        errors.append({"filename": dst_src.name, "error": render_errors[rel_posix]})
                        continue
                    st = dst_src.stat()
                    orig_w, orig_h, bmp_bytes = results[rel_posix]
                    self._entries[rel_posix] = {
                        "output": out_name,
                        "size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                        "sha256": sha,
                        "source_width": orig_w,
                        "source_height": orig_h,
                        "bmp_bytes": bmp_bytes,
                        "render_signature": settings.render_signature(mount),
                        "settings": settings.to_dict(),
                    }
                    self._id_to_rel[compute_image_id(rel_posix)] = rel_posix
                    added.append(self.serialize_image(rel_posix))
                if added:
                    self._save_per_image_entries()

        return {"added": added, "errors": errors, "state": self.get_state()}

    def update_image_settings(self, image_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rel_posix = self._id_to_rel.get(image_id)
            if rel_posix is None:
                raise KeyError(f"Unknown image id: {image_id}")
            entry = self._entries[rel_posix]
            old_settings = self._parse_settings(entry.get("settings"))
            merged = old_settings.to_dict()
            valid_keys = set(PerImageSettings.__dataclass_fields__.keys())
            migrated_patch = migrate_legacy_framing_dict(patch)
            filtered = _filter_dict_fields(migrated_patch, valid_keys)
            merged.update(filtered)

            if (
                "rotation" in filtered
                and int(filtered["rotation"]) % 360 != old_settings.rotation
                and "pan_x" not in filtered
                and "pan_y" not in filtered
            ):
                merged["pan_x"] = 0.5
                merged["pan_y"] = 0.5

            new_settings = PerImageSettings(**merged).validate()
            seq = self._render_seq.get(rel_posix, 0) + 1
            self._render_seq[rel_posix] = seq
            img_lock = self._image_locks.setdefault(rel_posix, threading.Lock())
            out_name = entry["output"]
            mount = self.preferences.mount_orientation
            prev_size = entry.get("size")
            prev_mtime_ns = entry.get("mtime_ns")
            prev_sha = entry.get("sha256", "")
            prev_w = int(entry.get("source_width", 0))
            prev_h = int(entry.get("source_height", 0))

        with img_lock:
            with self._lock:
                if rel_posix not in self._entries:
                    raise KeyError(f"Image deleted during update: {image_id}")
                if self._render_seq.get(rel_posix) != seq:
                    return self.serialize_image(rel_posix)

            updated_entry = self._compute_entry_metadata(
                rel_posix,
                out_name,
                new_settings,
                mount,
                prev_size=prev_size,
                prev_mtime_ns=prev_mtime_ns,
                prev_sha=prev_sha,
                prev_w=prev_w,
                prev_h=prev_h,
                tmp_suffix=f".bmp.{seq}.tmp",
            )

            with self._lock:
                if rel_posix not in self._entries:
                    raise KeyError(f"Image deleted during update: {image_id}")
                self._entries[rel_posix] = updated_entry
                self._save_per_image_entries()
                return self.serialize_image(rel_posix)

    def reset_image_tone(self, image_id: str) -> dict[str, Any]:
        builtin = ImageStyleDefaults()
        patch = {k: getattr(builtin, k) for k in TONE_FIELDS}
        return self.update_image_settings(image_id, patch)

    def apply_style_to_all(
        self,
        patch: dict[str, Any],
        *,
        include_tone: bool = True,
        include_zoom: bool = False,
        save_as_default: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            migrated_patch = migrate_legacy_framing_dict(patch)
            if include_tone and include_zoom:
                allowed = set(STYLE_FIELDS)
            elif include_tone:
                allowed = set(BATCH_STYLE_NO_ZOOM_FIELDS)
            elif include_zoom:
                allowed = {"color_mode", "dither", "zoom", "background"}
            else:
                allowed = {"color_mode", "dither", "background"}
            filtered = _filter_dict_fields(migrated_patch, allowed)

            if save_as_default:
                cur_defaults = self.preferences.defaults.to_dict()
                def_allowed = set(STYLE_FIELDS if include_zoom else BATCH_STYLE_NO_ZOOM_FIELDS)
                cur_defaults.update(_filter_dict_fields(migrated_patch, def_allowed))
                self.preferences = StudioPreferences(
                    mount_orientation=self.preferences.mount_orientation,
                    defaults=ImageStyleDefaults(**cur_defaults).validate(),
                ).validate()
                self._save_preferences()

            mount = self.preferences.mount_orientation
            jobs: list[tuple[str, str, PerImageSettings]] = []
            for rel_posix, entry in self._entries.items():
                old_settings = self._parse_settings(entry.get("settings"))
                merged = old_settings.to_dict()
                merged.update(filtered)
                new_settings = PerImageSettings(**merged).validate()
                sig = new_settings.render_signature(mount)
                dst = self.processed_dir / entry["output"]
                if entry.get("render_signature") != sig or not dst.exists():
                    jobs.append((rel_posix, entry["output"], new_settings))

            results, errors = self._batch_render_jobs(jobs)
            for rel_posix, out_name, new_settings in jobs:
                if rel_posix in errors:
                    continue
                orig_w, orig_h, bmp_bytes = results[rel_posix]
                entry = self._entries[rel_posix]
                entry["source_width"] = orig_w
                entry["source_height"] = orig_h
                entry["bmp_bytes"] = bmp_bytes
                entry["settings"] = new_settings.to_dict()
                entry["render_signature"] = new_settings.render_signature(mount)
                self._entries[rel_posix] = entry

            self._save_per_image_entries()
            return {"updated": len(jobs) - len(errors), "errors": errors, "state": self.get_state()}

    def delete_image(self, image_id: str) -> dict[str, Any]:
        with self._lock:
            rel_posix = self._id_to_rel.pop(image_id, None)
            if rel_posix is None:
                raise KeyError(f"Unknown image id: {image_id}")
            entry = self._entries.pop(rel_posix)
            self._render_seq.pop(rel_posix, None)
            self._image_locks.pop(rel_posix, None)
            src_path = self.images_dir / rel_posix
            dst_path = self.processed_dir / entry["output"]

            src_path.unlink(missing_ok=True)
            dst_path.unlink(missing_ok=True)

            # Remove empty parent subdirectories inside images/ (never remove images/ itself).
            parent = src_path.parent
            while parent != self.images_dir and parent.exists():
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent

            # Evict stale cache entries.
            for k in [ck for ck in self._source_cache if ck[0] == rel_posix]:
                self._source_cache.pop(k, None)
            for k in [ck for ck in self._gray_cache if ck[0] == image_id]:
                self._gray_cache.pop(k, None)

            self._save_per_image_entries()
            return self.get_state()

    def update_preferences(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            old_mount = self.preferences.mount_orientation
            new_mount = patch.get("mount_orientation", old_mount)
            new_defaults = self.preferences.defaults
            if isinstance(patch.get("defaults"), dict):
                merged_def = self.preferences.defaults.to_dict()
                migrated_def = migrate_legacy_framing_dict(patch["defaults"])
                merged_def.update(_filter_dict_fields(migrated_def, set(STYLE_FIELDS)))
                new_defaults = ImageStyleDefaults(**merged_def).validate()

            self.preferences = StudioPreferences(
                mount_orientation=new_mount,
                defaults=new_defaults,
            ).validate()
            self._save_preferences()

            re_rendered = 0
            errors: dict[str, str] = {}
            if new_mount != old_mount:
                jobs: list[tuple[str, str, PerImageSettings]] = []
                for rel_posix, entry in self._entries.items():
                    settings = self._parse_settings(entry.get("settings"))
                    jobs.append((rel_posix, entry["output"], settings))
                results, errors = self._batch_render_jobs(jobs)
                for rel_posix, _, settings in jobs:
                    if rel_posix in errors:
                        continue
                    orig_w, orig_h, bmp_bytes = results[rel_posix]
                    self._entries[rel_posix]["source_width"] = orig_w
                    self._entries[rel_posix]["source_height"] = orig_h
                    self._entries[rel_posix]["bmp_bytes"] = bmp_bytes
                    self._entries[rel_posix]["render_signature"] = settings.render_signature(new_mount)
                    re_rendered += 1
                self._save_per_image_entries()

            return {"re_rendered": re_rendered, "errors": errors, "state": self.get_state()}

    def update_slideshow(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            merged = self.slideshow.to_dict()
            merged.update(
                _filter_dict_fields(
                    patch,
                    ("interval_minutes", "shuffle", "auto_off_hours", "disable_auto_off_on_power"),
                )
            )
            self.slideshow = SlideshowSettings(**merged).validate()
            self._save_slideshow()
            return self.slideshow.to_dict()
