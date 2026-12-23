"""T6 bounded-strip print PNG rendering and destination publication."""

from __future__ import annotations

from dataclasses import dataclass
from errno import EDQUOT, ENOSPC
import hashlib
import math
import os
from numbers import Integral, Real
from pathlib import Path
import shutil
import struct
import tempfile
import time
from typing import Iterable, Mapping, Sequence

import numpy as np
import png
from PIL import Image

from .assignment import PreviewData, SourceImage, blend_rgb, lab_mean_shift_rgb
from .layout import (
    LayoutError,
    MAX_OUTPUT_PIXELS,
    MAX_OUTPUT_SIDE_PIXELS,
    pad_tile_rgb,
    resize_fitted_tile,
    rotate_tile_for_shape,
    rotate_source_for_effective_shape,
    linear_srgb_to_lab,
    srgb_to_linear,
    validate_output_size,
)


RENDERER_VERSION = 2
DEFAULT_STRIP_HEIGHT = 64
DEFAULT_MAX_RENDER_MEMORY_BYTES = 512 * 1024 * 1024
DEFAULT_DPI = 300
PNG_CHUNK_LIMIT = 1024 * 1024


class RenderError(LayoutError):
    pass


class ResourceLimitError(RenderError):
    pass


class DiskFullError(RenderError):
    pass


class DestinationCollisionError(RenderError):
    pass


class DestinationSourceError(RenderError):
    pass


class ReplacementRaceError(RenderError):
    pass


class ReplacementDisabledError(RenderError):
    pass


class CancelledRenderError(RenderError):
    pass


class SourceChangedError(RenderError):
    pass


@dataclass(frozen=True)
class RenderSettings:
    dpi: int = DEFAULT_DPI
    strip_height: int = DEFAULT_STRIP_HEIGHT
    max_render_memory_bytes: int = DEFAULT_MAX_RENDER_MEMORY_BYTES
    compression_level: int = 6

    def __post_init__(self) -> None:
        for name in ("dpi", "strip_height", "max_render_memory_bytes", "compression_level"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise RenderError(f"{name} must be an integer")
        if not 1 <= int(self.dpi) <= 10000:
            raise RenderError("DPI must be from 1 to 10000")
        if int(self.strip_height) < 1:
            raise RenderError("strip_height must be at least 1")
        if int(self.max_render_memory_bytes) < 1:
            raise RenderError("max_render_memory_bytes must be at least 1")
        if not 0 <= int(self.compression_level) <= 9:
            raise RenderError("compression_level must be from 0 to 9")


@dataclass(frozen=True)
class RenderWarning:
    code: str
    message: str


@dataclass(frozen=True)
class RenderResourceEstimate:
    width: int
    height: int
    strip_height: int
    strip_pixels: int
    strip_rgb_bytes: int
    estimated_png_bytes: int


@dataclass(frozen=True)
class DestinationSnapshot:
    device: int
    inode: int
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class RenderResult:
    destination: str
    width: int
    height: int
    dpi: int
    pixels_per_meter_x: int
    pixels_per_meter_y: int
    png_bytes: int
    warnings: tuple[RenderWarning, ...]


class _SRGBWriter(png.Writer):
    def write_preamble(self, outfile):
        super().write_preamble(outfile)
        png.write_chunk(outfile, b"sRGB", b"\x00")


def _is_cancelled(cancel_event: object | None) -> bool:
    return cancel_event is not None and bool(cancel_event.is_set())


def _require_preview(preview: PreviewData) -> PreviewData:
    if not isinstance(preview, PreviewData):
        raise RenderError("preview must be a PreviewData instance")
    return preview


def validate_render_settings(preview: PreviewData,
                             settings: RenderSettings | None = None) -> RenderResourceEstimate:
    preview = _require_preview(preview)
    if settings is None:
        settings = RenderSettings()
    if not isinstance(settings, RenderSettings):
        raise RenderError("settings must be a RenderSettings instance")
    width = int(preview.layout.output_width)
    height = int(preview.layout.output_height)
    validate_output_size(width, height, MAX_OUTPUT_SIDE_PIXELS, MAX_OUTPUT_PIXELS)
    strip_height = min(settings.strip_height, height)
    strip_rgb_bytes = width * strip_height * 3
    # Includes one strip, one resize result, encoder/native overhead, and metadata allowance.
    estimated_memory = strip_rgb_bytes * 5 + 64 * 1024 * 1024
    if estimated_memory > settings.max_render_memory_bytes:
        raise ResourceLimitError(
            f"Render resource check requires approximately {estimated_memory:,} bytes, exceeding "
            f"the configured limit of {settings.max_render_memory_bytes:,} bytes"
        )
    estimated_png = max(width * height * 3 // 4, 1024 * 1024)
    return RenderResourceEstimate(width, height, strip_height,
                                  width * strip_height, strip_rgb_bytes, estimated_png)


def estimate_render_resources(preview: PreviewData,
                              settings: RenderSettings | None = None) -> RenderResourceEstimate:
    return validate_render_settings(preview, settings)


def snapshot_destination(destination: os.PathLike[str] | str) -> DestinationSnapshot | None:
    path = Path(destination)
    try:
        state = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RenderError(f"Could not inspect destination {path}: {exc}") from exc
    return DestinationSnapshot(int(state.st_dev), int(state.st_ino), int(state.st_size), int(state.st_mtime_ns))


def _snapshot_matches(path: Path, snapshot: DestinationSnapshot | None) -> bool:
    if snapshot is None:
        return not path.exists()
    current = snapshot_destination(path)
    return current == snapshot


def _source_paths(sources: Iterable[object]) -> tuple[Path, ...]:
    paths = []
    for item in sources:
        record = getattr(item, "record", item)
        candidate = getattr(record, "path", getattr(item, "path", None))
        if candidate:
            paths.append(Path(candidate).expanduser())
    return tuple(paths)


def _source_map(sources: Iterable[object], required_source_ids: set[str] | None = None) -> dict[str, np.ndarray]:
    result = {}
    for item in sources:
        if isinstance(item, SourceImage):
            if required_source_ids is None or item.source_id in required_source_ids:
                result[item.source_id] = item.rgb
            continue
        record = getattr(item, "record", item)
        if not getattr(record, "success", True):
            continue
        if not getattr(item, "included", True):
            continue
        source_id = getattr(item, "source_id", None)
        if not source_id:
            source_id = getattr(record, "source_id", None)
        if not source_id:
            # PoolItem and source record identity must be reproduced by T4's helper.
            try:
                from .assignment import source_item_id
                source_id = source_item_id(item)
            except Exception:
                continue
        if required_source_ids is not None and source_id not in required_source_ids:
            continue
        verify = getattr(item, "verify", None)
        if callable(verify):
            try:
                verify()
            except Exception as exc:
                raise SourceChangedError(str(exc)) from exc
        load_full_resolution = getattr(item, "load_full_resolution", None)
        if callable(load_full_resolution):
            try:
                load_full_resolution()
            except Exception as exc:
                raise SourceChangedError(str(exc)) from exc
        rgb = getattr(record, "rgb_srgb", getattr(item, "rgb", None))
        if isinstance(rgb, np.ndarray):
            result[source_id] = rgb
            release_full_resolution = getattr(item, "release_full_resolution", None)
            if callable(release_full_resolution):
                release_full_resolution()
    return result


def _rgb_crop(rgb: np.ndarray, crop) -> np.ndarray:
    bounds = crop.bounds
    return np.ascontiguousarray(rgb[bounds.y0:bounds.y1, bounds.x0:bounds.x1])


def _cover_resize(rgb: np.ndarray, width: int, height: int,
                  tile_fit_mode: str = "fill") -> np.ndarray:
    return resize_fitted_tile(rgb, width, height, tile_fit_mode)


def _grayscale_rgb(rgb: np.ndarray) -> np.ndarray:
    lightness = linear_srgb_to_lab(srgb_to_linear(rgb.astype(np.float64) / 255.0))[..., 0]
    lightness = np.clip(lightness, 0.0, 100.0)
    fy = (lightness + 16.0) / 116.0
    luminance = np.where(lightness > 8.0, fy ** 3, lightness / 903.3)
    encoded = np.where(luminance <= 0.0031308, luminance * 12.92,
                       1.055 * np.power(luminance, 1.0 / 2.4) - 0.055)
    quantized = np.clip(np.rint(np.clip(encoded, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return np.repeat(quantized[..., None], 3, axis=2)


def _prepare_assigned_tile(source: np.ndarray, preview: PreviewData,
                           assignment, cell) -> np.ndarray:
    metadata = next((item for item in preview.source_crop_metadata
                     if item.get("source_id") == assignment.source_id), {})
    if preview.layout.tile_fit_mode == "pad":
        prepared = pad_tile_rgb(source, preview.layout.grid.nominal_aspect)
    elif metadata.get("rotation_mode") == "explicit":
        prepared = rotate_source_for_effective_shape(
            source, int(metadata["effective_rotation_quarter_turns"]),
        )
    else:
        prepared = rotate_tile_for_shape(source, preview.layout.grid.nominal_aspect)
    crop = _rgb_crop(prepared, assignment.crop)
    if preview.blend_strength:
        if preview.correction_method == "lab_mean_shift":
            crop = lab_mean_shift_rgb(
                crop,
                assignment.target_cell_mean_lab,
                preview.blend_strength,
                chunk_pixels=262_144,
            )
        else:
            crop = blend_rgb(
                crop,
                assignment.target_cell_mean_linear,
                preview.blend_strength,
                chunk_pixels=262_144,
            )
    tile = _cover_resize(crop, cell.width, cell.height, preview.layout.tile_fit_mode)
    if preview.image_mode == "grayscale":
        return _grayscale_rgb(tile)
    return tile


def _check_disk_free(path: Path, required_bytes: int) -> None:
    try:
        usage = shutil.disk_usage(str(path))
    except OSError:
        return
    if usage.free < required_bytes:
        raise DiskFullError(
            f"Insufficient free disk space on {path}: need approximately {required_bytes:,} bytes, "
            f"only {usage.free:,} available"
        )


def _disk_error(exc: OSError) -> RenderError:
    if exc.errno in (ENOSPC, EDQUOT):
        return DiskFullError(f"Disk is full or out of quota while writing PNG: {exc}")
    return RenderError(f"Could not write or publish PNG: {exc}")


def _validate_temp_png(path: Path, width: int, height: int, dpi: int) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.format != "PNG":
                raise RenderError("Temporary file is not a PNG")
            if image.size != (width, height):
                raise RenderError(
                    f"Temporary PNG dimensions are {image.size[0]} x {image.size[1]}, expected {width} x {height}"
                )
            if image.mode != "RGB":
                raise RenderError(f"Temporary PNG has mode {image.mode}, expected RGB")
            if image.info.get("srgb") != 0:
                raise RenderError("Temporary PNG is not tagged with the sRGB color space")
            dpi_info = image.info.get("dpi")
            if dpi_info is None:
                raise RenderError("Temporary PNG does not contain DPI metadata")
            expected_x = float(dpi)
            expected_y = float(dpi)
            if (not math.isclose(float(dpi_info[0]), expected_x, rel_tol=0.0, abs_tol=0.02)
                    or not math.isclose(float(dpi_info[1]), expected_y, rel_tol=0.0, abs_tol=0.02)):
                raise RenderError(
                    f"Temporary PNG DPI is {dpi_info[0]} x {dpi_info[1]}, expected {dpi} x {dpi}"
                )
    except RenderError:
        raise
    except Exception as exc:
        raise RenderError(f"Temporary PNG validation failed: {exc}") from exc


def _warnings(preview: PreviewData, sources: Mapping[str, np.ndarray]) -> tuple[RenderWarning, ...]:
    warnings = []
    target_retained = preview.target_crop.retained_fraction
    if target_retained < 0.75:
        warnings.append(RenderWarning("target_crop", f"Substantial target crop retains {target_retained:.1%} of the source"))
    upscaled = False
    cropped = False
    for item in preview.cell_assignments:
        crop = item.crop
        if crop.retained_fraction < 0.75:
            cropped = True
        source = sources.get(item.source_id)
        if source is not None:
            sh, sw = source.shape[:2]
            cw = crop.bounds.width
            ch = crop.bounds.height
            cell = preview.layout.cells[item.cell_index]
            if (cell.width > cw or cell.height > ch) or (cell.width * cell.height > cw * ch):
                upscaled = True
    if upscaled:
        warnings.append(RenderWarning("tile_upscaling", "One or more tiles are larger than their selected source crop"))
    if cropped:
        warnings.append(RenderWarning("source_crop", "One or more source photos are substantially cropped"))
    if preview.layout.output_warning_requires_resource_review:
        warnings.append(RenderWarning("output_resource_review", "Output size requires resource review before rendering"))
    return tuple(warnings)


def _publish_no_replace(temp: Path, destination: Path) -> None:
    try:
        os.link(temp, destination)
    except FileExistsError as exc:
        raise DestinationCollisionError(f"Destination already exists: {destination}") from exc
    except OSError as exc:
        raise _disk_error(exc)


def _publish_replace(temp: Path, destination: Path,
                     expected: DestinationSnapshot | None) -> None:
    if expected is None:
        current = snapshot_destination(destination)
        if current is not None:
            raise ReplacementRaceError(
                "Destination was created after replacement approval; refusing to replace it"
            )
    elif not _snapshot_matches(destination, expected):
        raise ReplacementRaceError(
            "Destination changed after replacement approval; refusing to replace it"
        )
    try:
        os.replace(temp, destination)
    except OSError as exc:
        raise _disk_error(exc)


def publish_png(temp: os.PathLike[str] | str,
                destination: os.PathLike[str] | str,
                *, replace: bool = False,
                expected_destination: DestinationSnapshot | None = None,
                source_paths: Iterable[os.PathLike[str] | str] = ()) -> str:
    temp_path = Path(temp)
    dest = Path(destination).expanduser().resolve(strict=False)
    if not temp_path.is_file():
        raise RenderError("Temporary PNG does not exist")
    source_realpaths = {Path(item).expanduser().resolve(strict=False) for item in source_paths}
    if dest in source_realpaths:
        raise DestinationSourceError("Refusing to publish over an original source file")

    if replace:
        raise ReplacementDisabledError(
            "Replacement publication is disabled; choose a new destination instead"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not replace:
        _publish_no_replace(temp_path, dest)
    else:
        current = snapshot_destination(dest)
        if expected_destination is None:
            expected_destination = current
        _publish_replace(temp_path, dest, expected_destination)
    try:
        directory_fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (AttributeError, OSError):
        pass
    return str(dest)


def render_print(preview: PreviewData,
                 sources: Iterable[object],
                 destination: os.PathLike[str] | str,
                 *, dpi: int = DEFAULT_DPI,
                 settings: RenderSettings | None = None,
                 replace: bool = False,
                 expected_destination: DestinationSnapshot | None = None,
                 session_temp_dir: os.PathLike[str] | str | None = None,
                 profile: dict | None = None,
                 cancel_event: object | None = None,
                 progress_callback: object | None = None) -> RenderResult:
    preview = _require_preview(preview)
    if isinstance(dpi, bool) or not isinstance(dpi, Integral) or not 1 <= int(dpi) <= 10000:
        raise RenderError("DPI must be an integer from 1 to 10000")
    if settings is None:
        settings = RenderSettings(dpi=int(dpi))
    elif settings.dpi != int(dpi):
        settings = RenderSettings(dpi=int(dpi), strip_height=settings.strip_height,
                                  max_render_memory_bytes=settings.max_render_memory_bytes,
                                  compression_level=settings.compression_level)

    if replace:
        raise ReplacementDisabledError(
            "Replacement publication is disabled; choose a new destination instead"
        )
    if progress_callback is not None and not callable(progress_callback):
        raise RenderError("progress_callback must be callable")

    estimate = validate_render_settings(preview, settings)
    width, height = estimate.width, estimate.height
    source_items = tuple(sources)
    required_source_ids = {item.source_id for item in preview.cell_assignments}
    profile_started = time.perf_counter()
    source_load_started = time.perf_counter()
    source_map = _source_map(source_items, required_source_ids)
    if profile is not None:
        profile["source_load_seconds"] = time.perf_counter() - source_load_started
        profile.setdefault("tile_prepare_seconds", 0.0)
        profile.setdefault("strip_copy_seconds", 0.0)
        profile.setdefault("row_generation_seconds", 0.0)
        profile.setdefault("png_write_seconds", 0.0)
        profile.setdefault("png_encode_seconds", 0.0)
        profile.setdefault("png_validation_seconds", 0.0)
        profile["strip_height"] = settings.strip_height
        profile["compression_level"] = settings.compression_level
    warnings = _warnings(preview, source_map)

    dest = Path(destination).expanduser()
    source_realpaths = {p.resolve(strict=False) for p in _source_paths(source_items)}
    if dest.resolve(strict=False) in source_realpaths:
        raise DestinationSourceError("Refusing to render over an original source file")

    staging = None
    destination_temp = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        session_dir = Path(session_temp_dir).expanduser() if session_temp_dir else dest.parent
        session_dir.mkdir(parents=True, exist_ok=True)
        _check_disk_free(session_dir, estimate.estimated_png_bytes)
        _check_disk_free(dest.parent, estimate.estimated_png_bytes)

        pixels_per_meter = int(round(settings.dpi / 0.0254))
        staging_fd, staging_name = tempfile.mkstemp(prefix=".photomosaic-", suffix=".tmp.png", dir=session_dir)
        os.close(staging_fd)
        staging = Path(staging_name)

        writer = _SRGBWriter(width=width, height=height, greyscale=False, alpha=False,
                             bitdepth=8, compression=settings.compression_level,
                             x_pixels_per_unit=pixels_per_meter,
                             y_pixels_per_unit=pixels_per_meter,
                             unit_is_meter=True, chunk_limit=PNG_CHUNK_LIMIT)
        tile_cache: dict[tuple, np.ndarray] = {}
        tile_cache_bytes = 0
        with staging.open("wb") as output:
            def rows():
                nonlocal tile_cache_bytes
                strip_count = math.ceil(height / settings.strip_height)
                for strip_index, strip_y0 in enumerate(range(0, height, settings.strip_height), start=1):
                    if _is_cancelled(cancel_event):
                        raise CancelledRenderError("Print rendering cancelled")
                    generation_started = time.perf_counter()
                    strip_y1 = min(strip_y0 + settings.strip_height, height)
                    strip = np.zeros((strip_y1 - strip_y0, width, 3), dtype=np.uint8)
                    for assignment in preview.cell_assignments:
                        if _is_cancelled(cancel_event):
                            raise CancelledRenderError("Print rendering cancelled")
                        cell = preview.layout.cells[assignment.cell_index]
                        y_overlap0 = max(cell.y0, strip_y0)
                        y_overlap1 = min(cell.y1, strip_y1)
                        if y_overlap0 >= y_overlap1:
                            continue
                        x_overlap0 = cell.x0
                        x_overlap1 = cell.x1
                        source = source_map.get(assignment.source_id)
                        if source is None:
                            raise RenderError(f"Missing source for assigned source ID {assignment.source_id}")
                        crop = assignment.crop
                        tile_key = (
                            assignment.source_id,
                            crop.position,
                            crop.bounds.x0, crop.bounds.y0,
                            crop.bounds.x1, crop.bounds.y1,
                            cell.width, cell.height,
                            preview.layout.tile_fit_mode,
                            float(preview.layout.grid.nominal_aspect).hex(),
                            float(preview.blend_strength).hex(),
                            preview.image_mode,
                            preview.correction_method,
                            preview.correction_scope,
                            preview.correction_version,
                            tuple(float(value).hex() for value in assignment.target_cell_mean_linear)
                            if preview.blend_strength else None,
                            tuple(float(value).hex() for value in assignment.target_cell_mean_lab)
                            if preview.blend_strength and preview.correction_method == "lab_mean_shift"
                            else None,
                        )
                        tile = tile_cache.get(tile_key)
                        if tile is None:
                            tile_prepare_started = time.perf_counter()
                            tile = _prepare_assigned_tile(source, preview, assignment, cell)
                            tile_bytes = int(tile.nbytes)
                            if tile_cache_bytes + tile_bytes <= settings.max_render_memory_bytes:
                                tile_cache[tile_key] = tile
                                tile_cache_bytes += tile_bytes
                            if profile is not None:
                                profile["tile_prepare_seconds"] += time.perf_counter() - tile_prepare_started
                        strip_x = x_overlap0
                        strip_y = y_overlap0 - strip_y0
                        strip_copy_started = time.perf_counter()
                        strip[strip_y:strip_y + (y_overlap1 - y_overlap0),
                              strip_x:x_overlap1] = tile[y_overlap0-cell.y0:y_overlap1-cell.y0,
                                                         0:cell.width]
                        if profile is not None:
                            profile["strip_copy_seconds"] += time.perf_counter() - strip_copy_started
                        del tile
                    if profile is not None:
                        profile["row_generation_seconds"] += time.perf_counter() - generation_started
                    for row in strip:
                        row_started = time.perf_counter()
                        row_bytes = row.tobytes()
                        if profile is not None:
                            profile["row_generation_seconds"] += time.perf_counter() - row_started
                        yield row_bytes
                    del strip
                    if progress_callback is not None:
                        progress_callback({"completed": strip_index, "total": strip_count,
                                           "stage": "rendering"})
            png_write_started = time.perf_counter()
            writer.write(output, rows())
            output.flush()
            os.fsync(output.fileno())
            if profile is not None:
                profile["png_write_seconds"] = time.perf_counter() - png_write_started
                profile["png_encode_seconds"] = max(
                    0.0,
                    profile["png_write_seconds"] - profile["row_generation_seconds"],
                )

        validation_started = time.perf_counter()
        _validate_temp_png(staging, width, height, settings.dpi)
        if profile is not None:
            profile["png_validation_seconds"] += time.perf_counter() - validation_started

        if session_dir.resolve() == dest.parent.resolve():
            destination_temp = staging
        else:
            fd, temp_name = tempfile.mkstemp(prefix=".photomosaic-publish-", suffix=".png", dir=dest.parent)
            os.close(fd)
            destination_temp = Path(temp_name)
            try:
                with staging.open("rb") as source_file, destination_temp.open("wb") as dest_file:
                    shutil.copyfileobj(source_file, dest_file, length=1024 * 1024)
                    dest_file.flush()
                    os.fsync(dest_file.fileno())
            except OSError as exc:
                raise _disk_error(exc)
            validation_started = time.perf_counter()
            _validate_temp_png(destination_temp, width, height, settings.dpi)
            if profile is not None:
                profile["png_validation_seconds"] += time.perf_counter() - validation_started

        png_bytes = destination_temp.stat().st_size
        publish_started = time.perf_counter()
        publish_png(destination_temp, dest, replace=replace,
                    expected_destination=expected_destination,
                    source_paths=source_realpaths)
        if profile is not None:
            profile["publish_seconds"] = time.perf_counter() - publish_started
            profile["total_profile_seconds"] = time.perf_counter() - profile_started
        return RenderResult(str(dest.resolve(strict=False)), width, height, settings.dpi,
                            pixels_per_meter, pixels_per_meter, int(png_bytes), warnings)
    except CancelledRenderError:
        raise
    except OSError as exc:
        raise _disk_error(exc)
    finally:
        if staging is not None and staging.exists() and staging.resolve() != dest.resolve(strict=False):
            try:
                staging.unlink()
            except FileNotFoundError:
                pass
        if destination_temp is not None and destination_temp != staging:
            try:
                destination_temp.unlink()
            except FileNotFoundError:
                pass


def render_png(preview: PreviewData,
               sources: Iterable[object],
               destination: os.PathLike[str] | str,
               **kwargs) -> RenderResult:
    return render_print(preview, sources, destination, **kwargs)


__all__ = [
    "RENDERER_VERSION", "DEFAULT_STRIP_HEIGHT", "DEFAULT_MAX_RENDER_MEMORY_BYTES",
    "DEFAULT_DPI", "RenderError", "ResourceLimitError", "DiskFullError",
    "DestinationCollisionError", "DestinationSourceError", "ReplacementRaceError",
    "ReplacementDisabledError", "CancelledRenderError", "RenderSettings", "RenderWarning",
    "RenderResourceEstimate", "DestinationSnapshot", "RenderResult",
    "validate_render_settings", "estimate_render_resources", "snapshot_destination",
    "publish_png", "render_print", "render_png",
]
