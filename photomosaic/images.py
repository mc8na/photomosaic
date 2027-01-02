"""Image probing, decoding, and sRGB normalization contracts.

This module intentionally stops before pool inventory or caching.  Callers receive
an :class:`ImageRecord` whether decoding succeeds or fails, and may inspect
``error`` to handle one bad file without aborting a batch.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import io
from pathlib import Path
from threading import RLock
from typing import Any, Literal
import warnings

import numpy as np
import pillow_heif
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError


DEFAULT_DECODED_PIXEL_LIMIT = 250_000_000

_PILLOW_MAX_PIXELS_LOCK = RLock()


@contextmanager
def _pillow_custom_pixel_limit():
    """Let the T1 probe/decode limit decide rather than Pillow's private threshold."""
    with _PILLOW_MAX_PIXELS_LOCK:
        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            yield
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit


FORMAT_ALIASES = {
    "JPEG": "jpeg",
    "MPO": "mpo",
    "PNG": "png",
    "TIFF": "tiff",
    "WEBP": "webp",
    "PPM": "ppm",
    "HEIF": "heif",
    "HEIC": "heic",
    "AVIF": "avif",
}


@dataclass(frozen=True)
class ImageError(Exception):
    code: Literal[
        "unsupported_format",
        "malformed_metadata",
        "corrupt_input",
        "unavailable_codec",
        "memory_error",
        "pixel_limit",
        "missing_file",
        "pool_limit",
        "session_storage_limit",
        "analysis_resource_limit",
        "cache_error",
    ]
    message: str

    def __post_init__(self) -> None:
        Exception.__init__(self, self.message)


@dataclass(frozen=True)
class NormalizationPolicy:
    """Records exactly which normalization decisions were applied."""

    orientation: str
    orientation_applied: bool
    original_orientation: int | None
    color_policy: str
    untagged_assumption: str | None
    color_profile: str
    color_fallback_approved: bool
    transparency: str
    first_frame_policy: str


@dataclass
class ImageMetadata:
    format: str | None = None
    mime_type: str | None = None
    original_size: tuple[int, int] | None = None
    original_mode: str | None = None
    frame_count: int = 1
    selected_frame: int = 0
    exif_orientation: int | None = None
    icc_profile_present: bool = False
    nclx_profile_present: bool = False
    nclx_profile: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageRecord:
    """Contract returned for every probed or decoded file."""

    path: str
    success: bool
    format: str | None = None
    size: tuple[int, int] | None = None
    rgb_srgb: np.ndarray | None = None
    metadata: ImageMetadata = field(default_factory=ImageMetadata)
    policy: NormalizationPolicy | None = None
    error: ImageError | None = None


def _error_record(path: Path, code: str, message: str) -> ImageRecord:
    return ImageRecord(
        path=str(path),
        success=False,
        error=ImageError(code=code, message=message),
    )


def _linearize_srgb(rgb: np.ndarray) -> np.ndarray:
    channels = rgb.astype(np.float32) / 255.0
    return np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)


def linear_srgb_to_oklab(linear: np.ndarray) -> np.ndarray:
    """Convert finite linear-sRGB vectors to standard OKLab."""
    rgb = np.asarray(linear, dtype=np.float64)
    if rgb.ndim == 0 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise ValueError("linear sRGB must contain finite RGB vectors")
    l = 0.4122214708 * rgb[..., 0] + 0.5363325363 * rgb[..., 1] + 0.0514459929 * rgb[..., 2]
    m = 0.2119034982 * rgb[..., 0] + 0.6806995451 * rgb[..., 1] + 0.1073969566 * rgb[..., 2]
    s = 0.0883024619 * rgb[..., 0] + 0.2817188376 * rgb[..., 1] + 0.6299787005 * rgb[..., 2]
    l, m, s = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.stack((
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ), axis=-1)


def _encode_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    encoded = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * (linear ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


def _composite_on_linear_white(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    rgb_linear = _linearize_srgb(rgb)
    composited = rgb_linear * alpha[..., None] + 1.0 * (1.0 - alpha[..., None])
    return _encode_srgb(composited)


def _icc_to_srgb(image: Image.Image, profile: bytes, approved_fallback: bool) -> tuple[Image.Image, str]:
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    try:
        source_profile = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if getattr(source_profile.profile, "xcolor_space", None) not in ("RGB ", "Lab ", None):
            raise ImageCms.PyCMSError("profile is not an RGB/Lab display profile")
        srgb_profile = ImageCms.createProfile("sRGB")
        converted_rgb = ImageCms.profileToProfile(
            rgba.convert("RGB"), source_profile, srgb_profile,
            outputMode="RGB", renderingIntent=ImageCms.Intent.PERCEPTUAL,
        )
        converted = Image.merge("RGBA", (*converted_rgb.split(), alpha))
        return converted, "ICC profile converted to sRGB with perceptual intent"
    except (ImageCms.PyCMSError, OSError, ValueError) as exc:
        if approved_fallback:
            fallback_rgb = rgba.convert("RGB")
            fallback = Image.merge("RGBA", (*fallback_rgb.split(), alpha))
            return fallback, f"explicitly approved sRGB fallback after ICC conversion failure: {exc}"
        raise ImageError(
            "malformed_metadata" if profile else "unavailable_codec",
            f"Embedded ICC profile could not be converted to sRGB: {exc}",
        )


def _nclx_policy(info: dict[str, Any]) -> tuple[str, str | None]:
    nclx = info.get("nclx_profile")
    if not nclx:
        return "no NCLX metadata", None
    if isinstance(nclx, dict):
        if not any(key in nclx for key in ("color_primaries", "transfer_characteristics", "matrix_coefficients", "malformed")):
            return "malformed NCLX metadata", "NCLX metadata lacks recognized fields"
        if "malformed" in nclx:
            return "malformed NCLX metadata", str(nclx["malformed"])
        primaries = nclx.get("color_primaries")
        transfer = nclx.get("transfer_characteristics")
        matrix = nclx.get("matrix_coefficients")
        if primaries == 1 and transfer == 13 and matrix in (0, None):
            if matrix is None:
                return "NCLX IEC 61966-2-1/sRGB metadata; matrix coefficients unspecified", None
            return "NCLX IEC 61966-2-1/sRGB metadata", None
        if primaries in (None, 2) or transfer in (None, 2):
            return "NCLX metadata has unspecified primaries or transfer", "NCLX values are unspecified"
        return "unsupported NCLX metadata", f"Unsupported NCLX primaries={primaries}, transfer={transfer}, matrix={matrix}"
    return "malformed NCLX metadata", "NCLX metadata was not in the decoder's expected mapping"


def _apply_orientation(image: Image.Image, metadata: ImageMetadata, heif: bool) -> tuple[Image.Image, int | None, str]:
    if heif:
        orientation = metadata.raw.get("original_orientation")
        if orientation not in range(1, 9):
            orientation = None
        if orientation is None:
            return image, None, "container orientation not present"
        rotated = _apply_exif_orientation(image, orientation)
        return rotated, orientation, f"HEIF/container EXIF orientation {orientation} applied exactly once"

    orientation = image.getexif().get(274) if hasattr(image, "getexif") else None
    if orientation not in range(1, 9):
        return image, None, "EXIF orientation not present"
    rotated = ImageOps.exif_transpose(image)
    return rotated, int(orientation), f"EXIF orientation {orientation} applied exactly once"


def _apply_exif_orientation(image: Image.Image, orientation: int) -> Image.Image:
    operations = {
        2: lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        3: lambda im: im.transpose(Image.Transpose.ROTATE_180),
        4: lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        5: lambda im: im.transpose(Image.Transpose.TRANSPOSE),
        6: lambda im: im.transpose(Image.Transpose.ROTATE_270),
        7: lambda im: im.transpose(Image.Transpose.TRANSVERSE),
        8: lambda im: im.transpose(Image.Transpose.ROTATE_90),
    }
    if orientation == 1:
        return image.copy()
    operation = operations.get(orientation)
    if operation is None:
        raise ValueError(f"unsupported EXIF orientation {orientation}")
    return operation(image)


def probe_image(path: str | Path, decoded_pixel_limit: int = DEFAULT_DECODED_PIXEL_LIMIT) -> ImageRecord:
    """Probe format and dimensions without retaining decoded pixel data."""
    source = Path(path)
    if not source.exists():
        return _error_record(source, "missing_file", f"File does not exist: {source}")
    if not source.is_file():
        return _error_record(source, "unsupported_format", f"Path is not a regular file: {source}")
    if decoded_pixel_limit < 1:
        return _error_record(source, "pixel_limit", "Decoded-pixel limit must be at least 1")

    try:
        with source.open("rb") as stream:
            magic = stream.read(32)
            stream.seek(0)

            is_avif = any(brand in magic for brand in (b"avif", b"avis"))
            if is_avif:
                return _error_record(source, "unsupported_format", "AVIF is outside the Task T1 format allowlist")

            try:
                is_heif = pillow_heif.is_supported(stream)
            except (OSError, RuntimeError, ValueError) as exc:
                return _error_record(source, "corrupt_input", f"HEIF/HEIC support probe failed: {exc}")
            stream.seek(0)
            if is_heif:
                try:
                    heif = pillow_heif.open_heif(stream, convert_hdr_to_8bit=True)
                    size = heif.size
                    pillow_format = "HEIC" if magic[:4] in (b"ftyp", b"\x00\x00\x00") else "HEIF"
                    frame_count = len(heif)
                    return _probe_result(source, pillow_format, size, frame_count, decoded_pixel_limit)
                except (OSError, RuntimeError, ValueError, EOFError, IndexError) as exc:
                    return _error_record(source, "corrupt_input", f"HEIF/HEIC container could not be read: {exc}")

            is_heif_brand = b"ftypheic" in magic or b"ftypheix" in magic or b"ftyphevc" in magic or b"ftypmif1" in magic
            if is_heif_brand:
                return _error_record(source, "unavailable_codec", "HEIF/HEIC decoder support is unavailable for this input")

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                    with _pillow_custom_pixel_limit():
                        with Image.open(stream) as image:
                            pillow_format = image.format
                            if pillow_format == "PPM" and magic[:2] != b"P6":
                                return _error_record(source, "unsupported_format", "Only P6 Netpbm PPM files are supported")
                            if pillow_format not in ("JPEG", "MPO", "PNG", "TIFF", "WEBP", "PPM"):
                                return _error_record(source, "unsupported_format", f"Unsupported image format: {pillow_format or 'unknown'}")
                            return _probe_result(source, pillow_format, image.size, getattr(image, "n_frames", 1), decoded_pixel_limit)
            except Image.DecompressionBombWarning as exc:
                return _error_record(source, "pixel_limit", f"Pillow decompression-bomb check rejected input: {exc}")
            except UnidentifiedImageError as exc:
                return _error_record(source, "unsupported_format", f"Format is unsupported or not recognized: {exc}")
            except (Image.DecompressionBombError, SyntaxError, OSError, RuntimeError, EOFError, ValueError) as exc:
                return _error_record(source, "corrupt_input", f"Malformed or corrupt image metadata: {exc}")
    except MemoryError:
        return _error_record(source, "memory_error", "Insufficient memory while probing the image")
    except OSError as exc:
        return _error_record(source, "corrupt_input", f"File could not be opened: {exc}")


def _probe_result(source: Path, pillow_format: str, size: tuple[int, int], frame_count: int, limit: int) -> ImageRecord:
    width, height = size
    pixels = width * height
    if pixels > limit:
        return ImageRecord(
            path=str(source), success=False,
            format=FORMAT_ALIASES.get(pillow_format, pillow_format.lower()),
            size=size,
            metadata=ImageMetadata(format=pillow_format, original_size=size, frame_count=frame_count),
            error=ImageError("pixel_limit", f"Decoded size {width}x{height} ({pixels} pixels) exceeds limit {limit}"),
        )
    return ImageRecord(
        path=str(source), success=True, format=FORMAT_ALIASES.get(pillow_format, pillow_format.lower()), size=size,
        metadata=ImageMetadata(format=pillow_format, original_size=size, frame_count=frame_count),
    )


def decode_image(
    path: str | Path,
    *,
    decoded_pixel_limit: int = DEFAULT_DECODED_PIXEL_LIMIT,
    approved_color_fallback: bool = False,
    probe_record: ImageRecord | None = None,
) -> ImageRecord:
    """Decode the first frame and return an RGB/sRGB-normalized image record.

    Untagged images are explicitly assumed to be sRGB.  An ICC or unsupported
    NCLX problem is returned as an error unless ``approved_color_fallback`` is
    true, in which case the record discloses the exact fallback in its policy.
    """
    source = Path(path)
    probe = (probe_record if probe_record is not None
             else probe_image(source, decoded_pixel_limit))
    if not probe.success:
        return probe

    try:
        with source.open("rb") as stream:
            stream.seek(0)
            heif_magic = stream.read(32)
            stream.seek(0)
            if any(brand in heif_magic for brand in (b"avif", b"avis")):
                return _error_record(source, "unsupported_format", "AVIF is outside the Task T1 format allowlist")

            try:
                heif_supported = pillow_heif.is_supported(stream)
            except (OSError, RuntimeError, ValueError) as exc:
                return _error_record(source, "corrupt_input", f"HEIF/HEIC support probe failed: {exc}")
            if heif_supported:
                stream.seek(0)
                try:
                    heif = pillow_heif.open_heif(stream, convert_hdr_to_8bit=True)
                except (OSError, RuntimeError, ValueError, EOFError, IndexError) as exc:
                    return _error_record(source, "corrupt_input", f"HEIF/HEIC container could not be decoded: {exc}")
                pillow_image = heif[0].to_pillow()
                info = dict(pillow_image.info)
                raw_metadata = {
                    key: value for key, value in info.items()
                    if key in ("original_orientation", "icc_profile", "icc_profile_type", "nclx_profile", "exif", "xmp")
                }
                metadata = ImageMetadata(
                    format=probe.format.upper() if probe.format else "HEIF",
                    mime_type=pillow_heif.get_file_mimetype(stream) if hasattr(pillow_heif, "get_file_mimetype") else None,
                    original_size=pillow_image.size,
                    original_mode=pillow_image.mode,
                    frame_count=len(heif),
                    selected_frame=0,
                    exif_orientation=raw_metadata.get("original_orientation"),
                    icc_profile_present=bool(info.get("icc_profile")),
                    nclx_profile_present=bool(info.get("nclx_profile")),
                    nclx_profile=(
                        info.get("nclx_profile")
                        if isinstance(info.get("nclx_profile"), dict)
                        else {"malformed": f"NCLX metadata has unsupported type {type(info.get('nclx_profile')).__name__}"}
                        if info.get("nclx_profile") is not None
                        else None
                    ),
                    raw=raw_metadata,
                )
                image = pillow_image
                heif_decode = True
            else:
                stream.seek(0)
                with _pillow_custom_pixel_limit():
                    image = Image.open(stream)
                    image.seek(0)
                metadata = ImageMetadata(
                    format=image.format,
                    mime_type=Image.MIME.get(image.format),
                    original_size=image.size,
                    original_mode=image.mode,
                    frame_count=getattr(image, "n_frames", 1),
                    selected_frame=0,
                    exif_orientation=image.getexif().get(274) if hasattr(image, "getexif") else None,
                    icc_profile_present=bool(image.info.get("icc_profile")),
                    raw=dict(image.info),
                )
                heif_decode = False

            if metadata.frame_count > 1:
                first_frame_note = "first displayed frame selected; other frames ignored"
            else:
                first_frame_note = "single-frame input"

            image, applied_orientation, orientation_description = _apply_orientation(image, metadata, heif_decode)
            metadata.raw["applied_orientation"] = applied_orientation

            if info_present := bool(metadata.raw.get("icc_profile") or (image.info.get("icc_profile") if hasattr(image, "info") else None)):
                icc_profile = metadata.raw.get("icc_profile") or image.info.get("icc_profile")
                metadata.icc_profile_present = True
                try:
                    image, color_description = _icc_to_srgb(image, icc_profile, approved_color_fallback)
                except ImageError as exc:
                    return ImageRecord(
                        path=str(source), success=False, format=probe.format, size=metadata.original_size,
                        metadata=metadata, error=exc,
                    )
            else:
                nclx_info = {"nclx_profile": metadata.nclx_profile} if metadata.nclx_profile_present else metadata.raw
                nclx_description, nclx_error = _nclx_policy(nclx_info)
                if nclx_error:
                    if approved_color_fallback:
                        color_description = f"explicitly approved sRGB fallback: {nclx_error}"
                    else:
                        return ImageRecord(
                            path=str(source), success=False, format=probe.format, size=metadata.original_size,
                            metadata=metadata,
                            error=ImageError("malformed_metadata" if "malformed" in nclx_description else "unsupported_format", nclx_error),
                        )
                elif metadata.nclx_profile_present:
                    color_description = nclx_description
                else:
                    color_description = "untagged image; assumed sRGB"

            if image.mode == "RGBA" or "A" in image.mode:
                rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
                normalized = _composite_on_linear_white(rgba)
                transparency_description = "alpha composited over pure white in linear sRGB light"
            else:
                normalized = np.asarray(image.convert("RGB"), dtype=np.uint8)
                transparency_description = "no alpha channel"

            policy = NormalizationPolicy(
                orientation=orientation_description,
                orientation_applied=applied_orientation is not None,
                original_orientation=applied_orientation,
                color_policy=color_description,
                untagged_assumption="sRGB is assumed because no recognized color metadata was present" if not metadata.icc_profile_present and not metadata.nclx_profile_present else None,
                color_profile="icc" if metadata.icc_profile_present else "nclx" if metadata.nclx_profile_present else "untagged",
                color_fallback_approved=approved_color_fallback,
                transparency=transparency_description,
                first_frame_policy=first_frame_note,
            )
            return ImageRecord(
                path=str(source), success=True, format=probe.format,
                size=normalized.shape[:2][::-1], rgb_srgb=normalized,
                metadata=metadata, policy=policy,
            )
    except MemoryError:
        return _error_record(source, "memory_error", "Insufficient memory while decoding or converting the image")
    except (Image.DecompressionBombError, UnidentifiedImageError, SyntaxError, OSError, RuntimeError, ValueError, EOFError, IndexError) as exc:
        return _error_record(source, "corrupt_input", f"Image decoding failed: {exc}")


pillow_heif.register_heif_opener()
