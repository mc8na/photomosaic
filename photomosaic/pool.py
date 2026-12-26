"""Image pool inventory and private per-session analysis caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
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
DEFAULT_MAX_IMPORT_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_SESSION_STORAGE_LIMIT = 8 * 1024 * 1024 * 1024
DEFAULT_PERSISTENT_CACHE_LIMIT = 8 * 1024 * 1024 * 1024
DEFAULT_ANALYSIS_RESOURCE_LIMIT = 20_000_000_000
DEFAULT_DECODE_WORKING_SET_LIMIT = 2 * 1024 * 1024 * 1024
DECODE_WORKING_BYTES_PER_PIXEL = 32
DEFAULT_THUMBNAIL_SIZE = 256

try:
    import fcntl
except ImportError:  # pragma: no cover - macOS uses flock; retain thread safety elsewhere.
    fcntl = None

_CACHE_LOCKS: dict[str, threading.RLock] = {}
_CACHE_LOCKS_GUARD = threading.Lock()


@dataclass(frozen=True)
class PoolLimits:
    max_files_per_import: int = DEFAULT_IMPORT_FILE_LIMIT
    max_pool_count: int = DEFAULT_POOL_COUNT_LIMIT
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    per_file_decoded_pixels: int = DEFAULT_DECODED_PIXEL_LIMIT
    session_storage_bytes: int = DEFAULT_SESSION_STORAGE_LIMIT
    analysis_resource_pixels: int = DEFAULT_ANALYSIS_RESOURCE_LIMIT
    decode_working_set_bytes: int = DEFAULT_DECODE_WORKING_SET_LIMIT
    max_import_bytes: int = DEFAULT_MAX_IMPORT_BYTES

    def __post_init__(self) -> None:
        for name, value in (
            ("max_files_per_import", self.max_files_per_import),
            ("max_pool_count", self.max_pool_count),
            ("max_file_bytes", self.max_file_bytes),
            ("max_import_bytes", self.max_import_bytes),
            ("per_file_decoded_pixels", self.per_file_decoded_pixels),
            ("session_storage_bytes", self.session_storage_bytes),
            ("analysis_resource_pixels", self.analysis_resource_pixels),
            ("decode_working_set_bytes", self.decode_working_set_bytes),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class NormalizationSettings:
    thumbnail_size: int = DEFAULT_THUMBNAIL_SIZE
    decoded_pixel_limit: int = DEFAULT_DECODED_PIXEL_LIMIT
    approved_color_fallback: bool = False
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
    duplicate: bool = False
    duplicate_group: str | None = None
    included: bool = True
    thumbnail: np.ndarray | None = None
    snapshot: SourceSnapshot | None = None
    normalization: NormalizationSettings | None = None
    decode_working_set_bytes: int = DEFAULT_DECODE_WORKING_SET_LIMIT
    full_resolution_released: bool = False
    exif_orientation_applied: bool = False
    effective_rotation_quarter_turns: int = 0
    rotation_mode: str = "automatic"
    tile_aspect: float | None = None
    crop_mode: str = "automatic"
    crop_x: float | None = None
    crop_y: float | None = None
    crop_width: float | None = None
    crop_height: float | None = None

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
        source_size = self.record.metadata.original_size or self.record.size
        if source_size is not None:
            estimated_bytes = source_size[0] * source_size[1] * DECODE_WORKING_BYTES_PER_PIXEL
            if estimated_bytes > self.decode_working_set_bytes:
                raise ImageError(
                    "decode_working_set_limit",
                    f"Estimated decode working set of {estimated_bytes:,} bytes exceeds the configured limit of {self.decode_working_set_bytes:,} bytes",
                )
        source = Path(self.record.path)
        if not source.is_file():
            raise ImageError("missing_file", f"Source file is missing: {source}")
        state_before = source.stat()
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

    def crop_orientation_metadata(self) -> dict:
        policy = self.record.policy
        exif_applied = bool(self.exif_orientation_applied
                            or (policy is not None and bool(getattr(policy, "orientation_applied", False))))
        return {
            "exif_orientation_applied": exif_applied,
            "effective_rotation_quarter_turns": int(self.effective_rotation_quarter_turns),
            "rotation_mode": self.rotation_mode,
            "tile_aspect": self.tile_aspect,
            "crop_mode": self.crop_mode,
            "crop_x": self.crop_x,
            "crop_y": self.crop_y,
            "crop_width": self.crop_width,
            "crop_height": self.crop_height,
        }

    def set_fixed_crop(self, tile_aspect: float, crop_x: float, crop_y: float,
                       crop_width: float, crop_height: float) -> None:
        self.tile_aspect = float(tile_aspect)
        self.crop_mode = "fixed"
        self.crop_x = float(crop_x)
        self.crop_y = float(crop_y)
        self.crop_width = float(crop_width)
        self.crop_height = float(crop_height)

    def reset_crop(self) -> None:
        self.crop_mode = "automatic"
        self.tile_aspect = None
        self.crop_x = None
        self.crop_y = None
        self.crop_width = None
        self.crop_height = None

    def set_rotation_override(self, quarter_turns: int) -> None:
        self.rotation_mode = "explicit"
        self.effective_rotation_quarter_turns = int(quarter_turns)

    def reset_rotation(self) -> None:
        self.rotation_mode = "automatic"
        self.effective_rotation_quarter_turns = 0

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


class _ImportCancelled(Exception):
    pass


class PrivateAnalysisCache:
    """A private cache for immutable content-derived artifacts."""

    def __init__(
        self,
        session_dir: str | Path | None = None,
        storage_limit: int = DEFAULT_SESSION_STORAGE_LIMIT,
        persistent_root: str | Path | None = None,
    ) -> None:
        if storage_limit < 1:
            raise ValueError("storage_limit must be at least 1")
        self.storage_limit = storage_limit
        self._persistent = persistent_root is not None
        self._owns_root = session_dir is None and persistent_root is None
        if persistent_root is not None:
            self.root = Path(persistent_root).expanduser()
        elif session_dir is not None:
            self.root = Path(session_dir)
        else:
            self.root = Path(tempfile.mkdtemp(prefix="photomosaic-session-"))
        accounting_root = (Path(session_dir).parent if session_dir is not None
                           else self.root if not self._persistent else None)
        self._accounting_root = accounting_root
        self.root.mkdir(parents=True, exist_ok=True)
        self._private_permissions(self.root)
        self.entries_dir = self.root / "analysis-cache"
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self._private_permissions(self.entries_dir)
        self._session_bytes = self._measure_session_bytes()
        self._cache_bytes = 0
        with self._locked():
            self._cache_bytes = self._directory_size()
        self._cleaned = False

    def _measure_session_bytes(self) -> int:
        if self._accounting_root is None:
            return 0
        return sum(path.stat().st_size for path in self._accounting_root.rglob("*")
                   if path.is_file())

    def _entry_bytes(self, entry: Path) -> int:
        return sum(path.stat().st_size for path in entry.rglob("*")
                   if path.is_file())

    @property
    def session_bytes(self) -> int:
        return self._session_bytes

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    @property
    def is_persistent(self) -> bool:
        return self._persistent

    def _remove_entry(self, entry: Path) -> None:
        removed = self._entry_bytes(entry)
        if entry.is_symlink():
            entry.unlink(missing_ok=True)
        else:
            shutil.rmtree(entry, ignore_errors=True)
        self._cache_bytes = max(0, self._cache_bytes - removed)
        if self._accounting_root is not None and self._is_within(entry, self._accounting_root):
            self._session_bytes = max(0, self._session_bytes - removed)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.resolve(strict=False).relative_to(root.resolve(strict=False))
            return True
        except ValueError:
            return False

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

    @contextmanager
    def _locked(self):
        key = str(self.root.resolve())
        with _CACHE_LOCKS_GUARD:
            thread_lock = _CACHE_LOCKS.setdefault(key, threading.RLock())
        with thread_lock:
            lock_path = self.root / ".cache.lock"
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                os.chmod(lock_path, 0o600)
                if fcntl is not None:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        descriptor, temporary_name = tempfile.mkstemp(prefix=".cache-write-", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def _used_for_quota(self) -> int:
        return self._cache_bytes if self._persistent else self._session_bytes

    def _make_room(self, needed: int, exclude: Path | None = None) -> bool:
        if needed > self.storage_limit:
            return False
        self._cache_bytes = self._directory_size()
        if not self._persistent:
            self._session_bytes = self._measure_session_bytes()
        while self._used_for_quota() + needed > self.storage_limit:
            entries = [entry for entry in self.entries_dir.iterdir()
                       if entry != exclude and (entry.is_dir() or entry.is_symlink())]
            if not entries:
                return False
            oldest = min(entries, key=lambda item: item.stat().st_mtime_ns)
            self._remove_entry(oldest)
        return True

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
        with self._locked():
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
        metadata_path = entry / "metadata.json"

        if thumbnail_path.is_file() and metadata_path.is_file():
            try:
                with Image.open(thumbnail_path) as image:
                    thumbnail = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                metadata = json.loads(metadata_path.read_text("utf-8"))
                cached_record = metadata.get("record")
                expected_record = _serializable_record(record, content_hash)
                if (cached_record != expected_record
                        or metadata.get("cache_key") != key
                        or metadata.get("cache_version") != T2_CACHE_VERSION
                        or thumbnail.shape != _thumbnail_shape(
                            (record.rgb_srgb.shape[1], record.rgb_srgb.shape[0]),
                            settings.thumbnail_size,
                        )):
                    raise ValueError("cached record is stale")
                os.utime(entry, None)
                return thumbnail, record, key
            except (OSError, ValueError, MemoryError, json.JSONDecodeError):
                self._remove_entry(entry)
        elif entry.exists() or entry.is_symlink():
            self._remove_entry(entry)

        try:
            entry.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(entry, 0o700)
            thumbnail = _thumbnail(record.rgb_srgb, settings.thumbnail_size)

            thumbnail_bytes = _png_bytes(thumbnail)
            metadata_bytes = json.dumps(
                {"cache_key": key, "cache_version": T2_CACHE_VERSION,
                 "record": _serializable_record(record, content_hash)},
                sort_keys=True,
            ).encode("utf-8")
            added = len(thumbnail_bytes) + len(metadata_bytes)
            if not self._make_room(added, exclude=entry):
                return None, record, "session_storage_limit"

            self._atomic_write(thumbnail_path, thumbnail_bytes)
            self._atomic_write(metadata_path, metadata_bytes)
            self._cache_bytes += added
            if not self._persistent:
                self._session_bytes += added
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
        with self._locked():
            return self._get_cached(content_hash, settings, path)

    def get_cached_metadata(
        self,
        content_hash: str,
        settings: NormalizationSettings,
        path: str,
    ) -> tuple[ImageRecord, str] | None:
        """Restore cache metadata without reading or creating pixel artifacts."""
        with self._locked():
            key = self.cache_key(content_hash, settings)
            entry = self.entries_dir / key
            metadata_path = entry / "metadata.json"
            if not metadata_path.is_file():
                return None
            try:
                payload = json.loads(metadata_path.read_text("utf-8"))
                record_data = payload.get("record")
                if (payload.get("cache_key") != key
                        or payload.get("cache_version") != T2_CACHE_VERSION
                        or not isinstance(record_data, dict)
                        or record_data.get("content_hash") != content_hash
                        or record_data.get("success") is not True):
                    return None
                record = _restore_cached_record(record_data, path)
                try:
                    os.utime(entry, None)
                except OSError:
                    pass
                return record, key
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                return None

    def put_cached_metadata(
        self,
        record: ImageRecord,
        content_hash: str,
        settings: NormalizationSettings,
    ) -> tuple[str | None, str | None]:
        """Persist metadata for a cold metadata-only import without thumbnail pixels."""
        with self._locked():
            if not record.success:
                return None, None
            key = self.cache_key(content_hash, settings)
            entry = self.entries_dir / key
            if entry.exists() or entry.is_symlink():
                metadata_path = entry / "metadata.json"
                try:
                    existing = json.loads(metadata_path.read_text("utf-8")) if metadata_path.is_file() else None
                    existing_record = existing.get("record") if isinstance(existing, dict) else None
                    if (isinstance(existing, dict)
                            and existing.get("cache_key") == key
                            and existing.get("cache_version") == T2_CACHE_VERSION
                            and isinstance(existing_record, dict)
                            and existing_record.get("content_hash") == content_hash
                            and existing_record.get("success") is True):
                        try:
                            _restore_cached_record(existing_record, "")
                            return key, None
                        except (TypeError, ValueError, KeyError):
                            pass
                except (OSError, json.JSONDecodeError, TypeError):
                    pass
                self._remove_entry(entry)
            metadata_bytes = json.dumps(
                {
                    "cache_key": key,
                    "cache_version": T2_CACHE_VERSION,
                    "kind": "metadata_only",
                    "record": _serializable_record(record, content_hash),
                },
                sort_keys=True,
            ).encode("utf-8")
            if not self._make_room(len(metadata_bytes), exclude=entry):
                return None, "session_storage_limit"
            try:
                entry.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(entry, 0o700)
                self._atomic_write(entry / "metadata.json", metadata_bytes)
                self._cache_bytes += len(metadata_bytes)
                if not self._persistent:
                    self._session_bytes += len(metadata_bytes)
                return key, None
            except (OSError, ValueError, MemoryError):
                self._remove_entry(entry)
                return None, "cache_error"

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
        if not thumbnail_path.is_file() or not metadata_path.is_file():
            return None
        try:
            payload = json.loads(metadata_path.read_text("utf-8"))
            record_data = payload.get("record")
            if (payload.get("cache_key") != key
                    or payload.get("cache_version") != T2_CACHE_VERSION
                    or not isinstance(record_data, dict)
                    or record_data.get("content_hash") != content_hash
                    or record_data.get("success") is not True):
                raise ValueError("cached metadata is stale")
            record = _restore_cached_record(record_data, path)
            with Image.open(thumbnail_path) as image:
                thumbnail = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            if thumbnail.shape != _thumbnail_shape(record.size, settings.thumbnail_size):
                raise ValueError("cached thumbnail dimensions are stale")
            os.utime(entry, None)
            return thumbnail, record, key
        except (OSError, ValueError, TypeError, KeyError, MemoryError, json.JSONDecodeError):
            self._remove_entry(entry)
            return None

    def _descriptor_key(self, descriptor_key: object) -> str:
        def normalize(value):
            if isinstance(value, dict):
                return {str(key): normalize(item) for key, item in sorted(value.items())}
            if isinstance(value, (tuple, list)):
                return [normalize(item) for item in value]
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float):
                return value.hex()
            if isinstance(value, bytes):
                return {"bytes_hex": value.hex()}
            return value

        encoded = json.dumps(normalize(descriptor_key), sort_keys=True,
                             separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def descriptor_cache_stats(self) -> dict:
        with self._locked():
            return self._descriptor_cache_stats()

    def _descriptor_cache_stats(self) -> dict:
        entries = [entry for entry in self.entries_dir.glob("descriptor-*") if entry.is_dir()]
        payload_bytes = sum(self._entry_bytes(entry) for entry in entries)
        descriptor_bytes = sum(
            path.stat().st_size for path in entries
            for path in path.rglob("descriptor.bin")
        )
        return {
            "hits": getattr(self, "_descriptor_hits", 0),
            "misses": getattr(self, "_descriptor_misses", 0),
            "entries": len(entries),
            "bytes": descriptor_bytes,
            "storage_bytes": payload_bytes,
        }

    def get_descriptor(self, descriptor_key: object) -> bytes | None:
        with self._locked():
            return self._get_descriptor(descriptor_key)

    def _get_descriptor(self, descriptor_key: object) -> bytes | None:
        key = self._descriptor_key(descriptor_key)
        entry = self.entries_dir / f"descriptor-{key}"
        payload_path = entry / "descriptor.bin"
        metadata_path = entry / "metadata.json"
        if not payload_path.is_file() or not metadata_path.is_file():
            if entry.exists() or entry.is_symlink():
                self._remove_entry(entry)
            self._descriptor_misses = getattr(self, "_descriptor_misses", 0) + 1
            return None
        try:
            metadata = json.loads(metadata_path.read_text("utf-8"))
            payload = payload_path.read_bytes()
            payload_sha256 = metadata.get("payload_sha256")
            if (metadata.get("cache_key") != key
                    or metadata.get("cache_version") != T2_CACHE_VERSION
                    or not isinstance(payload_sha256, str)
                    or len(payload_sha256) != 64
                    or hashlib.sha256(payload).hexdigest() != payload_sha256
                    or not isinstance(payload, bytes)
                    or len(payload) not in (
                        8, 32, 128, 24, 96, 384,
                        40, 120,
                        168, 504,
                    )):
                raise ValueError("descriptor payload is stale")
            self._descriptor_hits = getattr(self, "_descriptor_hits", 0) + 1
            os.utime(entry, None)
            return payload
        except (OSError, ValueError, json.JSONDecodeError):
            self._remove_entry(entry)
            self._descriptor_misses = getattr(self, "_descriptor_misses", 0) + 1
            return None

    def put_descriptor(self, descriptor_key: object, payload: bytes,
                       content_hash: str | None = None) -> bool:
        with self._locked():
            return self._put_descriptor(descriptor_key, payload, content_hash)

    def _put_descriptor(self, descriptor_key: object, payload: bytes,
                         content_hash: str | None = None) -> bool:
        if not isinstance(payload, bytes):
            return False
        valid_lengths = (
            8, 32, 128, 24, 96, 384,
            40, 120,
            168, 504,
        )
        if len(payload) not in valid_lengths:
            return False
        key = self._descriptor_key(descriptor_key)
        entry = self.entries_dir / f"descriptor-{key}"
        metadata_bytes = json.dumps(
            {
                "cache_key": key,
                "cache_version": T2_CACHE_VERSION,
                "kind": "compact_descriptor",
                "content_hash": content_hash,
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
            },
            sort_keys=True,
        ).encode("utf-8")
        added = len(payload) + len(metadata_bytes)
        if entry.exists():
            self._remove_entry(entry)
        if not self._make_room(added):
            return False
        try:
            entry.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(entry, 0o700)
            self._atomic_write(entry / "descriptor.bin", payload)
            self._atomic_write(entry / "metadata.json", metadata_bytes)
            self._cache_bytes += added
            if not self._persistent:
                self._session_bytes += added
            return True
        except (OSError, ValueError, MemoryError):
            self._remove_entry(entry)
            return False

    def invalidate(self, content_hash: str | None = None) -> int:
        with self._locked():
            return self._invalidate(content_hash)

    def _invalidate(self, content_hash: str | None = None) -> int:
        if content_hash is None:
            entries = [entry for entry in self.entries_dir.iterdir() if entry.is_dir()]
            entries_bytes = sum(self._entry_bytes(entry) for entry in entries)
            count = len(entries)
            shutil.rmtree(self.entries_dir, ignore_errors=True)
            self.entries_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.entries_dir, 0o700)
            self._cache_bytes = max(0, self._cache_bytes - entries_bytes)
            if not self._persistent:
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
                descriptor_hash = metadata.get("content_hash")
                if (record.get("content_hash") == content_hash
                        or descriptor_hash == content_hash):
                    entry_bytes = self._entry_bytes(entry)
                    shutil.rmtree(entry, ignore_errors=True)
                    self._cache_bytes = max(0, self._cache_bytes - entry_bytes)
                    if not self._persistent:
                        self._session_bytes = max(0, self._session_bytes - entry_bytes)
                    removed += 1
            except (OSError, json.JSONDecodeError):
                pass
        return removed

    def clear(self) -> dict:
        with self._locked():
            before_bytes = self._directory_size()
            entries = self._invalidate()
            return {"entries_removed": entries, "bytes_removed": before_bytes}

    def close(self) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if not self._cleaned:
            if not self._persistent:
                with self._locked():
                    shutil.rmtree(self.entries_dir, ignore_errors=True)
                    self._session_bytes = 0
                    self._cache_bytes = 0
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


def _thumbnail_shape(size: tuple[int, int] | None, bound: int) -> tuple[int, int, int]:
    if size is None:
        return (0, 0, 3)
    width, height = size
    scale = min(bound / width, bound / height)
    thumb_width = max(1, round(width * scale))
    thumb_height = max(1, round(height * scale))
    return thumb_height, thumb_width, 3


def _restore_cached_record(data: dict, path: str) -> ImageRecord:
    if not isinstance(data, dict):
        raise ValueError("cached record is not an object")
    if data.get("success") is not True:
        raise ValueError("cached record is not successful")

    def valid_size(value):
        return (isinstance(value, list)
                and len(value) == 2
                and all(isinstance(part, int) and not isinstance(part, bool) and part > 0
                        for part in value))

    size = data.get("size")
    if size is None or not valid_size(size):
        raise ValueError("cached record has invalid dimensions")

    metadata_data = data.get("metadata")
    if not isinstance(metadata_data, dict):
        raise ValueError("cached record has invalid metadata")
    original_size = metadata_data.get("original_size")
    if original_size is not None and not valid_size(original_size):
        raise ValueError("cached metadata has invalid original dimensions")
    for name in ("format", "mime_type", "original_mode"):
        value = metadata_data.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError("cached metadata has invalid text fields")
    frame_count = metadata_data.get("frame_count")
    selected_frame = metadata_data.get("selected_frame")
    if (not isinstance(frame_count, int) or isinstance(frame_count, bool)
            or frame_count < 1):
        raise ValueError("cached metadata has invalid frame count")
    if (not isinstance(selected_frame, int) or isinstance(selected_frame, bool)
            or not 0 <= selected_frame < frame_count):
        raise ValueError("cached metadata has invalid selected frame")
    exif_orientation = metadata_data.get("exif_orientation")
    if exif_orientation is not None and (
            not isinstance(exif_orientation, int) or isinstance(exif_orientation, bool)):
        raise ValueError("cached metadata has invalid EXIF orientation")
    for name in ("icc_profile_present", "nclx_profile_present"):
        value = metadata_data.get(name)
        if not isinstance(value, bool):
            raise ValueError("cached metadata has invalid profile fields")
    nclx_profile = metadata_data.get("nclx_profile")
    if nclx_profile is not None and not isinstance(nclx_profile, dict):
        raise ValueError("cached metadata has invalid NCLX profile")

    if data.get("error") is not None:
        raise ValueError("cached record contains an error")

    policy_data = data.get("policy")
    if not isinstance(policy_data, dict):
        raise ValueError("cached record has invalid normalization policy")
    if policy_data is not None:
        required_policy = {
            "orientation": str,
            "orientation_applied": bool,
            "original_orientation": (int, type(None)),
            "color_policy": str,
            "untagged_assumption": (str, type(None)),
            "color_profile": str,
            "color_fallback_approved": bool,
            "transparency": str,
            "first_frame_policy": str,
        }
        for name, expected in required_policy.items():
            value = policy_data.get(name)
            if expected is bool:
                if not isinstance(value, bool):
                    raise ValueError("cached normalization policy is invalid")
            elif isinstance(expected, tuple):
                if not isinstance(value, expected) or (
                        name == "original_orientation"
                        and isinstance(value, bool)):
                    raise ValueError("cached normalization policy is invalid")
            elif not isinstance(value, expected) or isinstance(value, bool):
                raise ValueError("cached normalization policy is invalid")

    return _restore_record(data, path)


def _restore_record(data: dict, path: str) -> ImageRecord:
    metadata_data = dict(data["metadata"])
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


def _serializable_record(record: ImageRecord, content_hash: str | None = None) -> dict:
    metadata = record.metadata
    policy = record.policy
    return {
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


def default_persistent_cache_dir() -> Path:
    configured = os.environ.get("PHOTOMOSAIC_CACHE_DIR")
    if configured:
        base = Path(configured).expanduser()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "Photomosaic"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "photomosaic"
    return base / f"v{T2_CACHE_VERSION}"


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
        self._compressed_bytes_hashed = 0
        self.import_profile = {
            "hash_copy_seconds": 0.0,
            "probe_seconds": 0.0,
            "decode_seconds": 0.0,
            "thumbnail_seconds": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
            "decode_workers": 1,
            "decode_queue_capacity": 1,
            "peak_decode_reservation_bytes": 0,
            "compressed_bytes_hashed": 0,
            "compressed_bytes_copied": 0,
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

    def _probe_and_decode_record(
        self,
        copy_path: str,
        source_path: str,
        cancelled,
    ) -> ImageRecord:
        probe_started = time.perf_counter()
        record = probe_image(copy_path, decoded_pixel_limit=self.settings.decoded_pixel_limit)
        self.import_profile["probe_seconds"] += time.perf_counter() - probe_started
        if record.success:
            analysis_pixels = record.size[0] * record.size[1] if record.size else 0
            if (analysis_pixels > self.limits.analysis_resource_pixels
                    or self._analysis_resource_pixels_used + analysis_pixels > self.limits.analysis_resource_pixels):
                record.success = False
                record.error = ImageError(
                    "analysis_resource_limit",
                    f"Analysis-resource limit of {self.limits.analysis_resource_pixels} pixels reached",
                )
            else:
                reservation = analysis_pixels * DECODE_WORKING_BYTES_PER_PIXEL
                if reservation > self.limits.decode_working_set_bytes:
                    record.success = False
                    record.error = ImageError(
                        "decode_working_set_limit",
                        f"Estimated decode working set of {reservation:,} bytes exceeds the configured limit of "
                        f"{self.limits.decode_working_set_bytes:,} bytes",
                    )
                else:
                    if cancelled():
                        raise _ImportCancelled()
                    self.import_profile["peak_decode_reservation_bytes"] = max(
                        self.import_profile["peak_decode_reservation_bytes"],
                        reservation,
                    )
                    decode_started = time.perf_counter()
                    record = decode_image(
                        copy_path,
                        decoded_pixel_limit=self.settings.decoded_pixel_limit,
                        approved_color_fallback=self.settings.approved_color_fallback,
                        probe_record=record,
                    )
                    self.import_profile["decode_seconds"] += time.perf_counter() - decode_started
                    if cancelled():
                        raise _ImportCancelled()
        record.path = source_path
        if record.error:
            record.error = ImageError(
                record.error.code,
                record.error.message.replace(copy_path, source_path),
            )
        return record

    def import_files(
        self,
        paths: Iterable[str | Path],
        include_duplicates: bool | None = None,
        *,
        cancel_event: object | None = None,
        progress_callback: object | None = None,
        metadata_only: bool = False,
    ) -> list[PoolItem]:
        if not isinstance(metadata_only, bool):
            raise ValueError("metadata_only must be a boolean")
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
            metadata_cache_reused = False
            bytes_hashed = 0
            bytes_recorded = False
            try:
                if not source.is_file():
                    record = probe_image(source, decoded_pixel_limit=self.settings.decoded_pixel_limit)
                    digest = None
                else:
                    size = source.stat().st_size
                    if size > self.limits.max_file_bytes:
                        record = ImageRecord(path=str(source), success=False, error=ImageError("pool_limit", f"File exceeds per-file byte limit of {self.limits.max_file_bytes}"))
                        digest = None
                    elif self._compressed_bytes_hashed + size > self.limits.max_import_bytes:
                        record = ImageRecord(
                            path=str(source), success=False,
                            error=ImageError(
                                "import_bytes_limit",
                                f"Aggregate import exceeds {self.limits.max_import_bytes:,} compressed bytes",
                            ),
                        )
                        digest = None
                    else:
                        state_before = source.stat()
                        digest_engine = hashlib.sha256()
                        bytes_hashed = 0
                        hash_copy_started = time.perf_counter()
                        with tempfile.NamedTemporaryFile(prefix=".photomosaic-import-",
                                                         suffix=source.suffix) as copy:
                            with source.open("rb") as stream:
                                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                    if cancelled():
                                        raise _ImportCancelled()
                                    digest_engine.update(chunk)
                                    copy.write(chunk)
                                    bytes_hashed += len(chunk)
                                if cancelled():
                                    raise _ImportCancelled()
                            copy.flush()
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
                                if metadata_only:
                                    cache_started = time.perf_counter()
                                    cached_metadata = self.cache.get_cached_metadata(
                                        digest, self.settings, str(source),
                                    )
                                    self.import_profile["probe_seconds"] += time.perf_counter() - cache_started
                                    if cached_metadata is not None:
                                        self.import_profile["cache_hits"] += 1
                                        record, _ = cached_metadata
                                        metadata_cache_reused = True
                                    else:
                                        self.import_profile["cache_misses"] += 1
                                        if cancelled():
                                            raise _ImportCancelled()
                                        record = self._probe_and_decode_record(
                                            copy.name, str(source), cancelled,
                                        )
                                    if record.success:
                                        analysis_pixels = record.size[0] * record.size[1] if record.size else 0
                                        if (analysis_pixels > self.limits.analysis_resource_pixels
                                                or self._analysis_resource_pixels_used + analysis_pixels > self.limits.analysis_resource_pixels):
                                            record.success = False
                                            record.error = ImageError(
                                                "analysis_resource_limit",
                                                f"Analysis-resource limit of {self.limits.analysis_resource_pixels} pixels reached",
                                            )
                                        else:
                                            reservation = analysis_pixels * DECODE_WORKING_BYTES_PER_PIXEL
                                            if reservation > self.limits.decode_working_set_bytes:
                                                record.success = False
                                                record.error = ImageError(
                                                    "decode_working_set_limit",
                                                    f"Estimated decode working set of {reservation:,} bytes exceeds the configured limit of {self.limits.decode_working_set_bytes:,} bytes",
                                                )
                                else:
                                    cache_started = time.perf_counter()
                                    cached = self.cache.get_cached(digest, self.settings, str(source))
                                    self.import_profile["thumbnail_seconds"] += time.perf_counter() - cache_started
                                    if cached is not None:
                                        self.import_profile["cache_hits"] += 1
                                        cached_thumbnail, record, _ = cached
                                        cache_reused = True
                                    else:
                                        self.import_profile["cache_misses"] += 1
                                        if cancelled():
                                            raise _ImportCancelled()
                                        record = self._probe_and_decode_record(
                                            copy.name, str(source), cancelled,
                                        )
                                if record.success:
                                    final_state = source.stat()
                                    final_key = (final_state.st_dev, final_state.st_ino,
                                                 final_state.st_size, final_state.st_mtime_ns)
                                    if final_key != before_key:
                                        record = ImageRecord(path=str(source), success=False,
                                                             error=ImageError("corrupt_input", "Source changed while it was being imported"))
                                        digest = None
                        self._compressed_bytes_hashed += bytes_hashed
                        self.import_profile["compressed_bytes_hashed"] = self._compressed_bytes_hashed
                        self.import_profile["compressed_bytes_copied"] += bytes_hashed
                        self.import_profile["hash_copy_seconds"] += time.perf_counter() - hash_copy_started
                        bytes_recorded = True
            except _ImportCancelled:
                if bytes_hashed and not bytes_recorded:
                    self._compressed_bytes_hashed += bytes_hashed
                    self.import_profile["compressed_bytes_hashed"] = self._compressed_bytes_hashed
                    self.import_profile["compressed_bytes_copied"] += bytes_hashed
                    self.import_profile["hash_copy_seconds"] += time.perf_counter() - hash_copy_started
                break
            except (OSError, MemoryError) as exc:
                if bytes_hashed and not bytes_recorded:
                    self._compressed_bytes_hashed += bytes_hashed
                    self.import_profile["compressed_bytes_hashed"] = self._compressed_bytes_hashed
                    self.import_profile["compressed_bytes_copied"] += bytes_hashed
                    self.import_profile["hash_copy_seconds"] += time.perf_counter() - hash_copy_started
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
                            normalization=self.settings,
                            decode_working_set_bytes=self.limits.decode_working_set_bytes,
                            exif_orientation_applied=bool(record.policy and record.policy.orientation_applied))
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
                if metadata_only:
                    item.thumbnail = None
                    if not metadata_cache_reused:
                        _, cache_error = self.cache.put_cached_metadata(
                            record, digest, self.settings,
                        )
                        if cache_error == "session_storage_limit":
                            record.success = False
                            record.error = ImageError(
                                "session_storage_limit",
                                f"Session storage limit of {self.cache.storage_limit} bytes reached",
                            )
                        elif cache_error == "cache_error":
                            record.success = False
                            record.error = ImageError(
                                "cache_error",
                                "Private analysis cache could not store the metadata",
                            )
                    if record.success:
                        self._analysis_resource_pixels_used += analysis_pixels
                        item.release_full_resolution()
                else:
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
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_IMPORT_BYTES",
    "DEFAULT_PERSISTENT_CACHE_LIMIT",
    "DEFAULT_DECODE_WORKING_SET_LIMIT",
    "default_persistent_cache_dir",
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
