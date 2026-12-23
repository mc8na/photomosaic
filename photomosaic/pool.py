"""Image pool inventory and private per-session analysis caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile
import threading
import time
from typing import Iterable, Iterator

import numpy as np
from PIL import Image

from .images import (
    DEFAULT_DECODED_PIXEL_LIMIT,
    ImageError,
    ImageMetadata,
    ImageRecord,
    NormalizationPolicy,
    decode_image,
    probe_image,
)


T2_CACHE_VERSION = 2
DEFAULT_POOL_COUNT_LIMIT = 1500
DEFAULT_IMPORT_FILE_LIMIT = 1500
DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024
DEFAULT_SESSION_STORAGE_LIMIT = 8 * 1024 * 1024 * 1024
DEFAULT_ANALYSIS_RESOURCE_LIMIT = 20_000_000_000
DEFAULT_THUMBNAIL_SIZE = 256


@dataclass(frozen=True)
class PoolLimits:
    max_files_per_import: int = DEFAULT_IMPORT_FILE_LIMIT
    max_pool_count: int = DEFAULT_POOL_COUNT_LIMIT
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    per_file_decoded_pixels: int = DEFAULT_DECODED_PIXEL_LIMIT
    session_storage_bytes: int = DEFAULT_SESSION_STORAGE_LIMIT
    analysis_resource_pixels: int = DEFAULT_ANALYSIS_RESOURCE_LIMIT

    def __post_init__(self) -> None:
        for name, value in (
            ("max_files_per_import", self.max_files_per_import),
            ("max_pool_count", self.max_pool_count),
            ("max_file_bytes", self.max_file_bytes),
            ("per_file_decoded_pixels", self.per_file_decoded_pixels),
            ("session_storage_bytes", self.session_storage_bytes),
            ("analysis_resource_pixels", self.analysis_resource_pixels),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class NormalizationSettings:
    thumbnail_size: int = DEFAULT_THUMBNAIL_SIZE
    decoded_pixel_limit: int = DEFAULT_DECODED_PIXEL_LIMIT
    approved_color_fallback: bool = False
    orientation_mode: str = "auto-oriented"
    color_mode: str = "color-managed"
    native_decoder_version: str = "pillow-heif-v1/pillow-v1"
    heif_primary_selection: str = "primary-image"
    heif_primary_version: str = "v1"
    color_policy: str = "sRGB normalization"
    transparency: str = "linear sRGB over white"
    first_frame_policy: str = "first displayed frame"

    def __post_init__(self) -> None:
        if self.thumbnail_size < 1:
            raise ValueError("thumbnail_size must be at least 1")
        if self.decoded_pixel_limit < 1:
            raise ValueError("decoded_pixel_limit must be at least 1")


@dataclass(frozen=True)
class SourceSnapshot:
    content_hash: str
    device: int
    inode: int
    size: int
    mtime_ns: int


@dataclass
class PoolItem:
    record: ImageRecord
    content_hash: str | None = None
    cache: "PrivateAnalysisCache | None" = None
    duplicate: bool = False
    duplicate_group: str | None = None
    included: bool = True
    thumbnail: np.ndarray | None = None
    snapshot: SourceSnapshot | None = None
    normalization: NormalizationSettings | None = None
    full_resolution_released: bool = False

    @property
    def path(self) -> str:
        return self.record.path

    def load_full_resolution(self) -> np.ndarray:
        if not self.record.success:
            raise ImageError("missing_file", "Cannot load a failed source")
        if self.record.rgb_srgb is not None:
            return self.record.rgb_srgb
        if self.snapshot is None:
            raise ImageError("missing_file", "Source has no verification snapshot")
        source = Path(self.record.path)
        if not source.is_file():
            raise ImageError("missing_file", f"Source file is missing: {source}")
        state_before = source.stat()
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        state_after = source.stat()
        before_key = (state_before.st_dev, state_before.st_ino,
                      state_before.st_size, state_before.st_mtime_ns)
        after_key = (state_after.st_dev, state_after.st_ino,
                     state_after.st_size, state_after.st_mtime_ns)
        if before_key != after_key:
            raise ImageError("corrupt_input", f"Source changed while it was being reloaded: {source}")
        current = SourceSnapshot(digest.hexdigest(), *before_key)
        if current != self.snapshot:
            raise ImageError("corrupt_input", f"Source changed after import: {source}")
        if self.cache is not None and self.content_hash:
            settings = self.normalization or NormalizationSettings()
            cached = self.cache.get_cached(self.content_hash, settings, str(source))
            if cached is not None:
                _, cached_record, _ = cached
                if cached_record.rgb_srgb is not None:
                    final_state = source.stat()
                    final_key = (final_state.st_dev, final_state.st_ino,
                                 final_state.st_size, final_state.st_mtime_ns)
                    if final_key != before_key:
                        raise ImageError("corrupt_input", f"Source changed while cached pixels were being loaded: {source}")
                    final_digest = hashlib.sha256()
                    with source.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            final_digest.update(chunk)
                    if final_digest.hexdigest() != self.snapshot.content_hash:
                        raise ImageError("corrupt_input", f"Source changed after import: {source}")
                    self.record.rgb_srgb = cached_record.rgb_srgb
                    self.full_resolution_released = False
                    return cached_record.rgb_srgb
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(prefix=".photomosaic-source-",
                                         suffix=source.suffix) as copy:
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    copy.write(chunk)
            copy.flush()
            state_after = source.stat()
            before_key = (state_before.st_dev, state_before.st_ino,
                          state_before.st_size, state_before.st_mtime_ns)
            after_key = (state_after.st_dev, state_after.st_ino,
                         state_after.st_size, state_after.st_mtime_ns)
            if before_key != after_key:
                raise ImageError("corrupt_input", f"Source changed while it was being reloaded: {source}")
            current = SourceSnapshot(digest.hexdigest(), *before_key)
            if current != self.snapshot:
                raise ImageError("corrupt_input", f"Source changed after import: {source}")
            settings = self.normalization or NormalizationSettings()
            probe_record = ImageRecord(
                path=copy.name,
                success=True,
                format=self.record.format,
                size=(self.record.metadata.original_size or self.record.size),
                metadata=self.record.metadata,
            )
            record = decode_image(copy.name, decoded_pixel_limit=settings.decoded_pixel_limit,
                                  approved_color_fallback=settings.approved_color_fallback,
                                  probe_record=probe_record)
        if not record.success:
            raise record.error or ImageError("corrupt_input", f"Could not reload source: {source}")
        if record.rgb_srgb is None:
            raise ImageError("corrupt_input", f"Source reload produced no RGB data: {source}")
        final_state = source.stat()
        final_key = (final_state.st_dev, final_state.st_ino,
                     final_state.st_size, final_state.st_mtime_ns)
        if final_key != before_key:
            raise ImageError("corrupt_input", f"Source changed while it was being reloaded: {source}")
        record.path = str(source)
        self.record.rgb_srgb = record.rgb_srgb
        self.full_resolution_released = False
        return record.rgb_srgb

    def release_full_resolution(self) -> bool:
        if self.record.rgb_srgb is None:
            return False
        self.record.rgb_srgb = None
        self.full_resolution_released = True
        return True

    def verify(self) -> None:
        if not self.record.success:
            raise ImageError("missing_file", "Cannot verify a failed source")
        if self.snapshot is None:
            raise ImageError("missing_file", "Source has no verification snapshot")
        source = Path(self.record.path)
        if not source.is_file():
            raise ImageError("missing_file", f"Source file is missing: {source}")
        state_before = source.stat()
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        state_after = source.stat()
        before_key = (state_before.st_dev, state_before.st_ino,
                      state_before.st_size, state_before.st_mtime_ns)
        after_key = (state_after.st_dev, state_after.st_ino,
                     state_after.st_size, state_after.st_mtime_ns)
        if before_key != after_key:
            raise ImageError("corrupt_input", f"Source changed while it was being verified: {source}")
        current = SourceSnapshot(digest.hexdigest(), *before_key)
        if current != self.snapshot:
            raise ImageError("corrupt_input", f"Source changed after import: {source}")


@dataclass
class DuplicateGroup:
    content_hash: str
    paths: list[str] = field(default_factory=list)
    included_count: int = 0


class PrivateAnalysisCache:
    """A private, per-session cache for thumbnails and metadata."""

    def __init__(
        self,
        session_dir: str | Path | None = None,
        storage_limit: int = DEFAULT_SESSION_STORAGE_LIMIT,
    ) -> None:
        if storage_limit < 1:
            raise ValueError("storage_limit must be at least 1")
        self.storage_limit = storage_limit
        owns_root = session_dir is None
        if session_dir is None:
            session_dir = tempfile.mkdtemp(prefix="photomosaic-session-")
        self.root = Path(session_dir)
        self._owns_root = owns_root
        self.root.mkdir(parents=True, exist_ok=True)
        self._private_permissions(self.root)
        self.entries_dir = self.root / "analysis-cache"
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self._private_permissions(self.entries_dir)
        self._session_bytes = self._measure_session_bytes()
        self._lock = threading.RLock()
        self._cleaned = False

    def _measure_session_bytes(self) -> int:
        if self._owns_root:
            return sum(path.stat().st_size for path in self.root.rglob("*")
                       if path.is_file())
        session_root = self.root.parent
        return sum(path.stat().st_size for path in session_root.rglob("*")
                   if path.is_file())

    def _entry_bytes(self, entry: Path) -> int:
        return sum(path.stat().st_size for path in entry.rglob("*")
                   if path.is_file())

    @property
    def session_bytes(self) -> int:
        return self._measure_session_bytes()

    def _remove_entry(self, entry: Path) -> None:
        removed = self._entry_bytes(entry)
        shutil.rmtree(entry, ignore_errors=True)
        self._session_bytes = max(0, self._session_bytes - removed)

    @staticmethod
    def _private_permissions(path: Path) -> None:
        os.chmod(path, 0o700)

    def _directory_size(self) -> int:
        total = 0
        for path in self.entries_dir.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        return total

    def cache_key(
        self,
        content_hash: str,
        settings: NormalizationSettings,
    ) -> str:
        payload = {
            "cache_version": T2_CACHE_VERSION,
            "source_sha256": content_hash,
            "settings": asdict(settings),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def get_or_create(
        self,
        record: ImageRecord,
        content_hash: str,
        settings: NormalizationSettings,
    ) -> tuple[np.ndarray | None, ImageRecord, str | None]:
        with self._lock:
            return self._get_or_create(record, content_hash, settings)

    def _get_or_create(
        self,
        record: ImageRecord,
        content_hash: str,
        settings: NormalizationSettings,
    ) -> tuple[np.ndarray | None, ImageRecord, str | None]:
        if not record.success or record.rgb_srgb is None:
            return None, record, None

        key = self.cache_key(content_hash, settings)
        entry = self.entries_dir / key
        thumbnail_path = entry / "thumbnail.png"
        normalized_path = entry / "normalized.ppm"
        metadata_path = entry / "metadata.json"

        if thumbnail_path.is_file() and normalized_path.is_file() and metadata_path.is_file():
            try:
                with Image.open(thumbnail_path) as image:
                    thumbnail = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                with Image.open(normalized_path) as image:
                    normalized = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                metadata = json.loads(metadata_path.read_text("utf-8"))
                cached_record = metadata.get("record")
                expected_record = _serializable_record(record, content_hash)
                cached_record = dict(cached_record) if isinstance(cached_record, dict) else None
                if cached_record:
                    cached_record.pop("path", None)
                expected_record.pop("path", None)
                if (cached_record != expected_record
                        or metadata.get("cache_key") != key
                        or normalized.shape != record.rgb_srgb.shape
                        or thumbnail.shape != _thumbnail_shape(
                            (record.rgb_srgb.shape[1], record.rgb_srgb.shape[0]),
                            settings.thumbnail_size,
                        )):
                    raise ValueError("cached record is stale")
                record.rgb_srgb = normalized
                return thumbnail, record, key
            except (OSError, ValueError, MemoryError, json.JSONDecodeError):
                self._remove_entry(entry)

        try:
            if entry.exists():
                self._remove_entry(entry)
            entry.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(entry, 0o700)
            thumbnail = _thumbnail(record.rgb_srgb, settings.thumbnail_size)

            thumbnail_bytes = _png_bytes(thumbnail)
            normalized_bytes = _ppm_bytes(record.rgb_srgb)
            metadata_bytes = json.dumps(
                {"cache_key": key, "record": _serializable_record(record, content_hash)},
                sort_keys=True,
            ).encode("utf-8")
            if len(thumbnail_bytes) + len(normalized_bytes) + len(metadata_bytes) + self._session_bytes > self.storage_limit:
                self._remove_entry(entry)
                return None, record, "session_storage_limit"

            nonce = secrets.token_hex(8)
            thumbnail_tmp = entry / f"thumbnail-{nonce}.tmp"
            normalized_tmp = entry / f"normalized-{nonce}.tmp"
            metadata_tmp = entry / f"metadata-{nonce}.tmp"
            thumbnail_tmp.write_bytes(thumbnail_bytes)
            os.chmod(thumbnail_tmp, 0o600)
            normalized_tmp.write_bytes(normalized_bytes)
            os.chmod(normalized_tmp, 0o600)
            metadata_tmp.write_bytes(metadata_bytes)
            os.chmod(metadata_tmp, 0o600)
            thumbnail_tmp.replace(thumbnail_path)
            normalized_tmp.replace(normalized_path)
            metadata_tmp.replace(metadata_path)
            self._session_bytes += len(thumbnail_bytes) + len(normalized_bytes) + len(metadata_bytes)
            return thumbnail, record, key
        except (OSError, ValueError, MemoryError) as exc:
            self._remove_entry(entry)
            return None, record, "cache_error"

    def get_cached(
        self,
        content_hash: str,
        settings: NormalizationSettings,
        path: str,
    ) -> tuple[np.ndarray, ImageRecord, str] | None:
        with self._lock:
            return self._get_cached(content_hash, settings, path)

    def _get_cached(
        self,
        content_hash: str,
        settings: NormalizationSettings,
        path: str,
    ) -> tuple[np.ndarray, ImageRecord, str] | None:
        key = self.cache_key(content_hash, settings)
        entry = self.entries_dir / key
        thumbnail_path = entry / "thumbnail.png"
        metadata_path = entry / "metadata.json"
        normalized_path = entry / "normalized.ppm"
        if not thumbnail_path.is_file() or not normalized_path.is_file() or not metadata_path.is_file():
            return None
        try:
            payload = json.loads(metadata_path.read_text("utf-8"))
            record_data = payload.get("record")
            if (payload.get("cache_key") != key
                    or not isinstance(record_data, dict)
                    or record_data.get("content_hash") != content_hash
                    or record_data.get("success") is not True):
                raise ValueError("cached metadata is stale")
            record = _restore_record(record_data, path)
            with Image.open(thumbnail_path) as image:
                thumbnail = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            with Image.open(normalized_path) as image:
                normalized = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            if thumbnail.shape != _thumbnail_shape(record.size, settings.thumbnail_size):
                raise ValueError("cached thumbnail dimensions are stale")
            if normalized.shape[:2] != record.size[::-1]:
                raise ValueError("cached normalized dimensions are stale")
            record.rgb_srgb = normalized
            return thumbnail, record, key
        except (OSError, ValueError, TypeError, KeyError, MemoryError, json.JSONDecodeError):
            self._remove_entry(entry)
            return None

    def invalidate(self, content_hash: str | None = None) -> int:
        with self._lock:
            return self._invalidate(content_hash)

    def _invalidate(self, content_hash: str | None = None) -> int:
        if content_hash is None:
            entries = [entry for entry in self.entries_dir.iterdir() if entry.is_dir()]
            entries_bytes = sum(self._entry_bytes(entry) for entry in entries)
            count = len(entries)
            shutil.rmtree(self.entries_dir, ignore_errors=True)
            self.entries_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.entries_dir, 0o700)
            self._session_bytes = max(0, self._session_bytes - entries_bytes)
            return count

        removed = 0
        for entry in list(self.entries_dir.iterdir()):
            metadata_path = entry / "metadata.json"
            if not metadata_path.is_file():
                continue
            try:
                metadata = json.loads(metadata_path.read_text("utf-8"))
                record = metadata.get("record", {})
                if record.get("content_hash") == content_hash:
                    entry_bytes = self._entry_bytes(entry)
                    shutil.rmtree(entry, ignore_errors=True)
                    self._session_bytes = max(0, self._session_bytes - entry_bytes)
                    removed += 1
            except (OSError, json.JSONDecodeError):
                pass
        return removed

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def close(self) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if not self._cleaned:
            shutil.rmtree(self.entries_dir, ignore_errors=True)
            self._session_bytes = 0
            if self._owns_root:
                shutil.rmtree(self.root, ignore_errors=True)
            self._cleaned = True

    def __enter__(self) -> "PrivateAnalysisCache":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.cleanup()


def _png_bytes(rgb: np.ndarray) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _thumbnail(rgb: np.ndarray, size: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    thumb_width = max(1, width)
    thumb_height = max(1, height)
    scale = min(size / thumb_width, size / thumb_height)
    if scale != 1:
        thumb_width = max(1, round(thumb_width * scale))
        thumb_height = max(1, round(thumb_height * scale))
    return np.asarray(Image.fromarray(rgb).resize((thumb_width, thumb_height), Image.Resampling.LANCZOS), dtype=np.uint8)


def _ppm_bytes(rgb: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format="PPM")
    return output.getvalue()


def _thumbnail_shape(size: tuple[int, int] | None, bound: int) -> tuple[int, int, int]:
    if size is None:
        return (0, 0, 3)
    width, height = size
    scale = min(bound / width, bound / height)
    thumb_width = max(1, round(width * scale))
    thumb_height = max(1, round(height * scale))
    return thumb_height, thumb_width, 3


def _json_restore(value):
    if isinstance(value, dict):
        if set(value) == {"__bytes_b64__"} and isinstance(value["__bytes_b64__"], str):
            return base64.b64decode(value["__bytes_b64__"])
        return {key: _json_restore(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_restore(item) for item in value]
    return value


def _restore_record(data: dict, path: str) -> ImageRecord:
    metadata_data = dict(data["metadata"])
    metadata_data["raw"] = _json_restore(metadata_data.get("raw", {}))
    original_size = metadata_data.get("original_size")
    if original_size is not None:
        metadata_data["original_size"] = tuple(original_size)
    metadata = ImageMetadata(**metadata_data)
    size = data.get("size")
    if size is not None:
        size = tuple(size)
    policy_data = data.get("policy")
    policy = NormalizationPolicy(**policy_data) if policy_data is not None else None
    error_data = data.get("error")
    error = ImageError(error_data["code"], error_data["message"]) if error_data else None
    return ImageRecord(path=path, success=True, format=data.get("format"), size=size,
                       metadata=metadata, policy=policy, error=error)


def _json_safe(value):
    if isinstance(value, bytes):
        return {"__bytes_b64__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _serializable_record(record: ImageRecord, content_hash: str | None = None) -> dict:
    metadata = record.metadata
    policy = record.policy
    return {
        "path": record.path,
        "success": record.success,
        "format": record.format,
        "size": list(record.size) if record.size else None,
        "content_hash": content_hash,
        "metadata": {
            "format": metadata.format,
            "mime_type": metadata.mime_type,
            "original_size": list(metadata.original_size) if metadata.original_size else None,
            "original_mode": metadata.original_mode,
            "frame_count": metadata.frame_count,
            "selected_frame": metadata.selected_frame,
            "exif_orientation": metadata.exif_orientation,
            "icc_profile_present": metadata.icc_profile_present,
            "nclx_profile_present": metadata.nclx_profile_present,
            "nclx_profile": metadata.nclx_profile,
            "raw": _json_safe(metadata.raw),
        },
        "policy": asdict(policy) if policy is not None else None,
        "error": {"code": record.error.code, "message": record.error.message} if record.error else None,
    }


def content_hash(path: str | Path) -> str:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ImagePool:
    """Inventory and duplicate policy over T1 ImageRecords."""

    def __init__(
        self,
        limits: PoolLimits | None = None,
        cache: PrivateAnalysisCache | None = None,
        settings: NormalizationSettings | None = None,
        include_duplicates: bool = False,
    ) -> None:
        self.limits = limits or PoolLimits()
        self.cache = cache or PrivateAnalysisCache(storage_limit=(limits or PoolLimits()).session_storage_bytes)
        self.settings = settings or NormalizationSettings(decoded_pixel_limit=self.limits.per_file_decoded_pixels)
        self.include_duplicates = include_duplicates
        self.items: list[PoolItem] = []
        self.duplicate_groups: dict[str, DuplicateGroup] = {}
        self._include_by_hash: dict[str, bool] = {}
        self._analysis_resource_pixels_used = 0
        self.import_profile = {
            "hash_copy_seconds": 0.0,
            "probe_seconds": 0.0,
            "decode_seconds": 0.0,
            "thumbnail_seconds": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    @property
    def inventory(self) -> list[PoolItem]:
        return list(self.items)

    @property
    def errors(self) -> list[PoolItem]:
        return [item for item in self.items if not item.record.success]

    @property
    def usable(self) -> list[PoolItem]:
        return [item for item in self.items if item.record.success and item.included]

    @property
    def records(self) -> list[ImageRecord]:
        return [item.record for item in self.usable]

    def import_files(
        self,
        paths: Iterable[str | Path],
        include_duplicates: bool | None = None,
        *,
        cancel_event: object | None = None,
        progress_callback: object | None = None,
    ) -> list[PoolItem]:
        if include_duplicates is not None:
            self.include_duplicates = include_duplicates
        if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
            raise ValueError("cancel_event must provide is_set()")
        if progress_callback is not None and not callable(progress_callback):
            raise ValueError("progress_callback must be callable")

        def cancelled() -> bool:
            return cancel_event is not None and bool(cancel_event.is_set())

        incoming = [Path(path) for path in paths]
        if len(incoming) > self.limits.max_files_per_import:
            allowed = incoming[: self.limits.max_files_per_import]
            rejected = incoming[self.limits.max_files_per_import :]
        else:
            allowed = incoming
            rejected = []

        imported: list[PoolItem] = []
        if progress_callback:
            progress_callback({"completed": 0, "total": len(incoming), "stage": "inventory"})
        for source in rejected:
            if len(self.items) >= self.limits.max_pool_count:
                error = ImageError("pool_limit", f"Pool count limit of {self.limits.max_pool_count} reached")
            else:
                error = ImageError("pool_limit", f"Import exceeds pool import limit of {self.limits.max_files_per_import} files")
            record = ImageRecord(path=str(source), success=False, error=error)
            item = PoolItem(record=record)
            if len(self.items) < self.limits.max_pool_count:
                self.items.append(item)
                imported.append(item)

        for source_index, source in enumerate(allowed, start=1):
            if cancelled():
                break
            if len(self.items) >= self.limits.max_pool_count:
                record = ImageRecord(
                    path=str(source),
                    success=False,
                    error=ImageError("pool_limit", f"Pool count limit of {self.limits.max_pool_count} reached"),
                )
                item = PoolItem(record=record)
                imported.append(item)
                continue

            cached_thumbnail = None
            cache_reused = False
            try:
                if not source.is_file():
                    record = probe_image(source, decoded_pixel_limit=self.settings.decoded_pixel_limit)
                    digest = None
                else:
                    size = source.stat().st_size
                    if size > self.limits.max_file_bytes:
                        record = ImageRecord(path=str(source), success=False, error=ImageError("pool_limit", f"File exceeds per-file byte limit of {self.limits.max_file_bytes}"))
                        digest = None
                    else:
                        state_before = source.stat()
                        digest_engine = hashlib.sha256()
                        hash_copy_started = time.perf_counter()
                        with tempfile.NamedTemporaryFile(prefix=".photomosaic-import-",
                                                         suffix=source.suffix) as copy:
                            with source.open("rb") as stream:
                                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                    digest_engine.update(chunk)
                                    copy.write(chunk)
                            copy.flush()
                            self.import_profile["hash_copy_seconds"] += time.perf_counter() - hash_copy_started
                            state_after = source.stat()
                            before_key = (state_before.st_dev, state_before.st_ino,
                                          state_before.st_size, state_before.st_mtime_ns)
                            after_key = (state_after.st_dev, state_after.st_ino,
                                         state_after.st_size, state_after.st_mtime_ns)
                            if before_key != after_key:
                                record = ImageRecord(path=str(source), success=False,
                                                     error=ImageError("corrupt_input", "Source changed while it was being imported"))
                                digest = None
                            else:
                                digest = digest_engine.hexdigest()
                                cache_started = time.perf_counter()
                                cached = self.cache.get_cached(digest, self.settings, str(source))
                                self.import_profile["thumbnail_seconds"] += time.perf_counter() - cache_started
                                if cached is not None:
                                    self.import_profile["cache_hits"] += 1
                                    cached_thumbnail, record, _ = cached
                                    cache_reused = True
                                else:
                                    self.import_profile["cache_misses"] += 1
                                    probe_started = time.perf_counter()
                                    record = probe_image(copy.name, decoded_pixel_limit=self.settings.decoded_pixel_limit)
                                    self.import_profile["probe_seconds"] += time.perf_counter() - probe_started
                                    if record.success:
                                        analysis_pixels = record.size[0] * record.size[1] if record.size else 0
                                        if (analysis_pixels > self.limits.analysis_resource_pixels
                                                or self._analysis_resource_pixels_used + analysis_pixels > self.limits.analysis_resource_pixels):
                                            record.success = False
                                            record.error = ImageError("analysis_resource_limit", f"Analysis-resource limit of {self.limits.analysis_resource_pixels} pixels reached")
                                        else:
                                            decode_started = time.perf_counter()
                                            record = decode_image(copy.name, decoded_pixel_limit=self.settings.decoded_pixel_limit,
                                                                  approved_color_fallback=self.settings.approved_color_fallback,
                                                                  probe_record=record)
                                            self.import_profile["decode_seconds"] += time.perf_counter() - decode_started
                                    record.path = str(source)
                                    if record.error:
                                        record.error = ImageError(
                                            record.error.code,
                                            record.error.message.replace(copy.name, str(source)),
                                        )
                                if record.success:
                                    final_state = source.stat()
                                    final_key = (final_state.st_dev, final_state.st_ino,
                                                 final_state.st_size, final_state.st_mtime_ns)
                                    if final_key != before_key:
                                        record = ImageRecord(path=str(source), success=False,
                                                             error=ImageError("corrupt_input", "Source changed while it was being imported"))
                                        digest = None
            except (OSError, MemoryError) as exc:
                record = ImageRecord(path=str(source), success=False, error=ImageError("memory_error" if isinstance(exc, MemoryError) else "corrupt_input", str(exc)))
                digest = None

            if record.success:
                analysis_pixels = record.size[0] * record.size[1] if record.size else 0
                if (analysis_pixels > self.limits.analysis_resource_pixels
                        or self._analysis_resource_pixels_used + analysis_pixels > self.limits.analysis_resource_pixels):
                    record.success = False
                    record.error = ImageError("analysis_resource_limit", f"Analysis-resource limit of {self.limits.analysis_resource_pixels} pixels reached")

            snapshot = None
            if record.success and digest:
                try:
                    state = source.stat()
                    snapshot = SourceSnapshot(digest, state.st_dev, state.st_ino,
                                              state.st_size, state.st_mtime_ns)
                except OSError:
                    snapshot = None
            item = PoolItem(record=record, content_hash=digest, snapshot=snapshot,
                            normalization=self.settings, cache=self.cache)
            if digest:
                group = self.duplicate_groups.get(digest)
                item.duplicate = group is not None
                item.duplicate_group = digest
                if group is None:
                    group = DuplicateGroup(content_hash=digest)
                    self.duplicate_groups[digest] = group
                group.paths.append(str(source))
                item.included = False if not record.success else self._include_by_hash.get(digest, self.include_duplicates if item.duplicate else True)
            self.items.append(item)
            imported.append(item)

            if record.success and digest:
                analysis_pixels = record.size[0] * record.size[1] if record.size else 0
                if cache_reused:
                    thumbnail, cache_error = cached_thumbnail, None
                else:
                    thumbnail_started = time.perf_counter()
                    thumbnail, _, cache_error = self.cache.get_or_create(record, digest, self.settings)
                    self.import_profile["thumbnail_seconds"] += time.perf_counter() - thumbnail_started
                if cache_error == "session_storage_limit":
                    record.success = False
                    record.error = ImageError("session_storage_limit", f"Session storage limit of {self.cache.storage_limit} bytes reached")
                elif cache_error == "cache_error":
                    record.success = False
                    record.error = ImageError("cache_error", "Private analysis cache could not store the thumbnail")
                else:
                    self._analysis_resource_pixels_used += analysis_pixels
                    item.thumbnail = thumbnail
                    item.release_full_resolution()
            if digest:
                group = self.duplicate_groups.get(digest)
                if group:
                    group.included_count = sum(
                        1 for candidate in self.items
                        if candidate.content_hash == digest
                        and candidate.record.success
                        and candidate.included
                    )
            if progress_callback:
                progress_callback({"completed": source_index, "total": len(incoming),
                                   "stage": "importing"})
        if progress_callback:
            progress_callback({"completed": len(imported), "total": len(incoming),
                               "stage": "cancelled" if cancelled() else "complete"})
        return imported

    def release_full_resolution(self) -> int:
        released = 0
        for item in self.items:
            if item.release_full_resolution():
                released += 1
        return released

    def verify_sources(self) -> None:
        for item in self.usable:
            item.verify()

    def set_duplicate_inclusion(self, content_hash: str, included: bool) -> None:
        self._include_by_hash[content_hash] = included
        seen_successful = 0
        for item in self.items:
            if item.content_hash == content_hash:
                if item.record.success:
                    seen_successful += 1
                    item.included = included or seen_successful == 1
                else:
                    item.included = False
        group = self.duplicate_groups.get(content_hash)
        if group:
            group.included_count = sum(1 for item in self.items if item.content_hash == content_hash and item.record.success and item.included)

    def set_path_inclusion(self, path: str | Path, included: bool) -> None:
        target = str(Path(path))
        for item in self.items:
            if item.path == target:
                item.included = included
                item.included = included
                if item.content_hash:
                    group = self.duplicate_groups.get(item.content_hash)
                    if group:
                        group.included_count = sum(1 for candidate in self.items if candidate.content_hash == item.content_hash and candidate.included)
                return

    def __iter__(self) -> Iterator[PoolItem]:
        return iter(self.usable)


Pool = ImagePool
SessionCache = PrivateAnalysisCache
AnalysisCache = PrivateAnalysisCache

__all__ = [
    "T2_CACHE_VERSION",
    "PoolLimits",
    "NormalizationSettings",
    "PoolItem",
    "SourceSnapshot",
    "DuplicateGroup",
    "PrivateAnalysisCache",
    "SessionCache",
    "AnalysisCache",
    "ImagePool",
    "Pool",
    "content_hash",
]
