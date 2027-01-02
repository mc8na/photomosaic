"""Loopback-only HTTP backend for the local photomosaic application."""

from __future__ import annotations

from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import hashlib
from io import BytesIO
import json
import math
import mimetypes
import multiprocessing
import os
from pathlib import Path
import queue as queue_module
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from .assignment import (AssignmentSettings, build_preview_data_from_items,
                         MAX_OKLAB_CANDIDATE_WINDOW, MAX_RANKED_CANDIDATE_WINDOW,
                         source_from_pool_item,
                         source_item_id)
from .cli import (PROVISIONAL_RMSE_WARNING_THRESHOLD, _preview_warnings,
                  _validate_oklab_capacity,
                  _rmse_warning_for, _small_preview)
from .layout import (LayoutSettings, build_layout, resolve_output_size, source_reuse_capacity,
                      fixed_crop_bounds, effective_rotation_quarter_turns,
                      normalize_nominal_shape)
from .pool import (
    DEFAULT_PERSISTENT_CACHE_LIMIT,
    ImagePool,
    NormalizationSettings,
    PoolLimits,
    PrivateAnalysisCache,
    default_persistent_cache_dir,
)
from .renderer import RenderError, RenderSettings, estimate_render_resources, publish_png, render_print

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_REQUEST_BYTES = 8 * 1024 * 1024 * 1024
MAX_POOL_FILES = 1500
MAX_PHOTOS_ALBUM_ITEMS = 1500
MAX_SESSION_BYTES = 8 * 1024 * 1024 * 1024
MAX_PERSISTENT_CACHE_BYTES = DEFAULT_PERSISTENT_CACHE_LIMIT
MAX_FOLDER_DEPTH = 8
IDLE_TIMEOUT_SECONDS = 300


def _require_choice(payload: dict, key: str, choices: tuple[str, ...], default: str) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str) or value not in choices:
        raise BackendError(f"{key} must be one of: {', '.join(choices)}")
    return value


def _require_integer(payload: dict, key: str, default: int,
                     minimum: int, maximum: int | None = None) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackendError(f"{key} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        suffix = f" to {maximum}" if maximum is not None else " or greater"
        raise BackendError(f"{key} must be {minimum}{suffix}")
    return value


def _require_strength(payload: dict) -> float:
    if "correction_strength" in payload and "blend" in payload:
        if payload["correction_strength"] != payload["blend"]:
            raise BackendError("correction_strength and blend must match when both are supplied")
    value = payload["correction_strength"] if "correction_strength" in payload else payload.get("blend", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendError("correction_strength must be a finite number from 0 to 1")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise BackendError("correction_strength must be a finite number from 0 to 1")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise BackendError("correction_strength must be a finite number from 0 to 1")
    return value


def _solver_metadata(assignment, swap_limit: int | None = None,
                     matching_preset: str | None = None,
                     source_count: int | None = None) -> dict:
    fallback_scope = (
        "retained_sparse_graph" if assignment.matching_algorithm == "sparse"
        else "global_exact_assignment" if assignment.matching_algorithm == "exact"
        else "heuristic_assignment"
    )
    return {
        "algorithm": assignment.matching_algorithm,
        "matching_algorithm": assignment.matching_algorithm,
        "algorithm_identity": (
            "sparse-retained-graph" if assignment.matching_algorithm == "sparse"
            else assignment.matching_algorithm
        ),
        "algorithm_version": assignment.algorithm_version,
        "status": "complete",
        "optimality_scope": (
            assignment.optimality_scope
            if assignment.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca") else fallback_scope
        ),
        **({
            "ranked_candidate_window": assignment.ranked_candidate_window,
            "ranked_candidate_count": assignment.ranked_candidate_count,
        } if assignment.matching_algorithm == "ranked_grayscale" else {}),
        **({
            "oklab_candidate_window": assignment.oklab_candidate_window,
            "oklab_candidate_count": assignment.oklab_candidate_count,
            "source_count": source_count,
            "target_cell_count": len(assignment.cell_assignments),
        } if assignment.matching_algorithm == "mean_oklab_pca" else {}),
        "matching_preset": matching_preset,
        "cost_version": assignment.cost_version,
        "descriptor_version": assignment.descriptor_version,
        "fallback_used": assignment.sparse_fallback_used,
        "fallback_policy": assignment.sparse_fallback_policy,
        "candidate_count": assignment.sparse_candidate_count,
        "effective_k": assignment.sparse_final_k,
        "attempted_k": list(assignment.sparse_attempted_k),
        "edge_count": assignment.sparse_edge_count,
        "max_k": assignment.sparse_max_k,
        "edge_budget": assignment.sparse_edge_budget,
        "expansion_time_limit_seconds": assignment.sparse_expansion_time_limit_seconds,
        "solver_time_limit_seconds": assignment.sparse_solver_time_limit_seconds,
        "swaps": assignment.swap_count,
        "swap_limit": swap_limit,
        "image_mode": assignment.image_mode,
        "descriptor_mode": assignment.descriptor_mode,
        "correction_method": assignment.correction_method,
        "correction_scope": assignment.correction_scope,
        "correction_version": assignment.correction_version,
        "blend_strength": assignment.blend_strength,
        "reuse_limit": assignment.source_reuse_limit,
        "assigned_cells": len(assignment.cell_assignments),
        "distinct_sources_used": len({cell.source_id for cell in assignment.cell_assignments}),
        "repeated_source_counts": list(assignment.repeated_source_counts),
        "exact_fallback_used": False,
        "sparse_expansion_budget_applies": (
            assignment.matching_algorithm == "sparse"
            and assignment.source_reuse_limit != "unlimited"
        ),
        "sparse_solver_budget_applies": (
            assignment.matching_algorithm == "sparse"
            and assignment.source_reuse_limit != "unlimited"
        ),
        "sparse_expansion_budget_scope": "feasibility checks and K growth after coarse ranking, before detailed costs",
        "sparse_solver_budget_scope": "stable assignment and configured greedy-swap fallback after detailed costs",
        "sparse_budget_enforcement": "checked deadlines; blocking SciPy calls are not preempted",
        "sparse_budget_excludes": ["coarse descriptor ranking", "detailed retained-edge costs"],
    }


def _validate_ranked_comparison(matching_algorithm: str, image_mode: str,
                                descriptor_mode: str, correction_strength: float,
                                source_reuse_limit: str, ranked_candidate_window: int,
                                source_count: int | None = None,
                                cell_count: int | None = None) -> None:
    if matching_algorithm != "ranked_grayscale":
        return
    if image_mode != "grayscale":
        raise BackendError("ranked_grayscale requires image_mode='grayscale'")
    if descriptor_mode != "4x4":
        raise BackendError("ranked_grayscale requires descriptor_mode='4x4'")
    if correction_strength != 0.0:
        raise BackendError("ranked_grayscale does not support nonzero correction_strength")
    if (isinstance(ranked_candidate_window, bool)
            or not isinstance(ranked_candidate_window, int)
            or not 1 <= ranked_candidate_window <= MAX_RANKED_CANDIDATE_WINDOW):
        raise BackendError(
            f"ranked_candidate_window must be an integer from 1 to {MAX_RANKED_CANDIDATE_WINDOW}"
        )
    if source_count is not None and cell_count is not None:
        capacity = source_reuse_capacity(source_count, source_reuse_limit)
        if capacity < cell_count:
            raise BackendError(
                "ranked_grayscale source reuse capacity is infeasible for the mosaic cell count"
            )


def _validate_oklab_comparison(matching_algorithm: str, image_mode: str,
                               correction_strength: float, correction_scope: str) -> None:
    if matching_algorithm != "mean_oklab_pca":
        return
    if image_mode != "full_color":
        raise BackendError("mean_oklab_pca requires image_mode='full_color'")
    if correction_strength != 0.0 and correction_scope == "matching":
        raise BackendError("mean_oklab_pca requires correction_scope='render_only' for nonzero correction_strength")


IDLE_CHECK_INTERVAL_SECONDS = 15
STATIC_FILES = {"/": "index.html", "/app.css": "app.css", "/app.js": "app.js"}
PHOTOS_ALBUM_CHOOSER = '''
tell application "Photos"
    set albumIds to id of every album
    set albumNames to name of every album
end tell
if (count of albumIds) is 0 then return "NO_ALBUMS"
set choices to {}
repeat with albumIndex from 1 to count of albumIds
    set end of choices to ((albumIndex as text) & ". " & item albumIndex of albumNames)
end repeat
set chosenAlbum to choose from list choices with prompt "Choose a Photos album"
if chosenAlbum is false then return ""
repeat with albumIndex from 1 to count of choices
    if item albumIndex of choices is item 1 of chosenAlbum then
        return (item albumIndex of albumIds) & linefeed & (item albumIndex of albumNames)
    end if
end repeat
return ""
'''
PHOTOS_ALBUM_ITEMS = '''
on run arguments
    tell application "Photos"
        set assetIds to id of every media item of album id (item 1 of arguments)
    end tell
    set AppleScript's text item delimiters to linefeed
    return assetIds as text
end run
'''
PHOTOS_EXPORT_ITEM = '''
on run arguments
    set assetId to item 1 of arguments
    set outputFolder to item 2 of arguments
    set maxBytes to (item 3 of arguments) as integer
    tell application "Photos"
        set asset to media item id assetId
        set assetName to filename of asset
        if assetName ends with ".mov" or assetName ends with ".mp4" or assetName ends with ".m4v" then return "VIDEO"
        set assetSize to size of asset
        if assetSize is missing value or assetSize is less than 1 then return "UNKNOWN_SIZE"
        if assetSize is greater than maxBytes then return "TOO_LARGE"
        with timeout of 86400 seconds
            export {asset} to (POSIX file outputFolder as alias) with using originals
        end timeout
    end tell
    return "OK"
end run
'''


class BackendError(ValueError):
    pass


class Session:
    def __init__(self, root: Path, token: str,
                 persistent_cache_root: Path | None = None) -> None:
        self.token = token
        self.root = root
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.cache = PrivateAnalysisCache(
            session_dir=root / "cache",
            storage_limit=MAX_PERSISTENT_CACHE_BYTES,
            persistent_root=persistent_cache_root,
        )
        self.pool = None
        self.authorized_roots: dict[str, Path] = {}
        self.photos_album: dict | None = None
        self.jobs: dict[str, dict] = {}
        self.results: dict[str, dict] = {}
        self.uploaded_bytes = 0
        self.upload_original_names: dict[str, str] = {}
        self.folder_errors: dict[str, str] = {}
        self.pool_generation = 0
        self.comparison_generation = 0
        self.import_cancellation = threading.Event()
        self.import_job: dict | None = None
        self.preview_building = False
        self.retouch_heads: dict[str, str] = {}
        self.lock = threading.RLock()
        self.closed = False
        self.closed_event = threading.Event()
        self.created_at = time.monotonic()
        self.last_activity = time.monotonic()

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def cleanup(self) -> None:
        with self.lock:
            self.closed = True
            self.closed_event.set()
        if self.import_job is not None:
            cancellation = self.import_job.get("cancellation")
            if cancellation is not None:
                cancellation.set()
            thread = self.import_job.get("thread")
            if thread is not None and thread.is_alive():
                thread.join(timeout=5)
        for job in self.jobs.values():
            cancellation = job.get("cancellation")
            if cancellation is not None:
                cancellation.set()
            process = job.get("process")
            if process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
            thread = job.get("thread")
            if thread is not None and thread.is_alive():
                thread.join(timeout=5)
        self.cache.cleanup()
        shutil.rmtree(self.root, ignore_errors=True)


class LocalAppBackend:
    def __init__(self, storage_root: str | Path | None = None,
                 cache_root: str | Path | None = None) -> None:
        self.owns_storage_root = storage_root is None
        provided_storage_root = storage_root is not None
        self.storage_root = Path(storage_root) if storage_root else Path(tempfile.mkdtemp(prefix="photomosaic-app-"))
        self.storage_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.storage_root, 0o700)
        if cache_root is not None:
            self.cache_root = Path(cache_root).expanduser()
        elif provided_storage_root:
            self.cache_root = self.storage_root / "persistent-cache"
        else:
            self.cache_root = default_persistent_cache_dir()
        self.cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.cache_root, 0o700)
        self.sessions: dict[str, Session] = {}
        self.lock = threading.RLock()
        self.job_slots = threading.BoundedSemaphore(1)
        self.last_activity = time.monotonic()

    def create_session(self) -> tuple[str, dict]:
        token = secrets.token_urlsafe(32)
        session_id = secrets.token_hex(16)
        while session_id in self.sessions:
            session_id = secrets.token_hex(16)
        root = self.storage_root / session_id
        session = Session(root, token, self.cache_root)
        with self.lock:
            self.sessions[session_id] = session
            self.last_activity = time.monotonic()
        return session_id, {
            "session_id": session_id,
            "token": token,
            "session_root": str(root),
            "platform": sys.platform,
        }

    def ensure_pool_mutation_allowed(self, session: Session) -> None:
        if session.import_job is not None and session.import_job.get("status") == "running":
            raise BackendError("A pool operation is already running")
        if session.preview_building:
            raise BackendError("A preview is being built")
        running = [job for job in session.jobs.values() if job.get("status") == "running"]
        if running:
            raise BackendError("Wait for the current comparison or render operation to finish")

    def invalidate_comparisons(self, session: Session) -> dict:
        session.comparison_generation += 1
        session.retouch_heads.clear()
        running = [job for job in session.jobs.values() if job.get("status") == "running"]
        for job in running:
            job["cancellation"].set()
        for job in running:
            thread = job.get("thread")
            if thread is not None and thread.is_alive():
                thread.join(timeout=5)
            process = job.get("process")
            if thread is not None and thread.is_alive() and process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=5)
                thread.join(timeout=5)
        for job in session.jobs.values():
            job.pop("previews", None)
            job.pop("sources", None)
            job.pop("targets", None)
            job.pop("descriptor_cache", None)
        for record in session.results.values():
            try:
                record["path"].unlink(missing_ok=True)
            except OSError:
                pass
        session.results.clear()
        return {"status": "invalidated", "comparison_generation": session.comparison_generation}

    def invalidate_preview(self, session: Session, preview_id: str) -> dict:
        record = session.results.pop(preview_id, None)
        if record is None:
            return {"status": "already_stale", "preview_id": preview_id}
        try:
            record["path"].unlink(missing_ok=True)
        except OSError:
            pass
        return {"status": "invalidated", "preview_id": preview_id}

    def get_session(self, request_token: str | None) -> tuple[str, Session]:
        if not request_token:
            raise BackendError("Session token required")
        with self.lock:
            for session_id, session in self.sessions.items():
                if secrets.compare_digest(session.token, request_token):
                    session.touch()
                    self.last_activity = time.monotonic()
                    return session_id, session
        raise BackendError("Invalid or expired session token")

    def delete_session(self, session_id: str, token: str) -> bool:
        with self.lock:
            session = self.sessions.get(session_id)
            if session is None or not secrets.compare_digest(session.token, token):
                raise BackendError("Session is unknown or stale")
            del self.sessions[session_id]
            self.last_activity = time.monotonic()
            is_empty = not self.sessions
        session.cleanup()
        return is_empty

    def cleanup_idle_sessions(self, idle_timeout: float) -> bool:
        now = time.monotonic()
        with self.lock:
            expired = [session_id for session_id, session in self.sessions.items()
                       if now - session.last_activity >= idle_timeout]
            sessions = [self.sessions.pop(session_id) for session_id in expired]
            no_sessions = not self.sessions
            should_stop = no_sessions and now - self.last_activity >= idle_timeout
        for session in sessions:
            session.cleanup()
        return should_stop

    def cleanup(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for session in sessions:
            session.cleanup()
        if self.owns_storage_root:
            shutil.rmtree(self.storage_root, ignore_errors=True)

    def _pool(self, session: Session, include_duplicates: bool = False,
              approved_color_fallback: bool = False) -> ImagePool:
        limits = PoolLimits(
            max_files_per_import=MAX_POOL_FILES,
            max_pool_count=MAX_POOL_FILES,
            max_file_bytes=MAX_UPLOAD_BYTES,
            session_storage_bytes=MAX_SESSION_BYTES,
        )
        settings = NormalizationSettings(approved_color_fallback=approved_color_fallback)
        return ImagePool(limits=limits, cache=session.cache, settings=settings,
                         include_duplicates=include_duplicates)

    @staticmethod
    def _run_cancellable(command: list[str], cancellation: threading.Event,
                         timeout: float | None = None) -> subprocess.CompletedProcess:
        if cancellation.is_set():
            raise BackendError("Operation was cancelled")
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            wait_time = 0.25 if deadline is None else min(0.25, max(0.01, deadline - time.monotonic()))
            try:
                stdout, stderr = process.communicate(timeout=wait_time)
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                cancelled = cancellation.is_set()
                timed_out = deadline is not None and time.monotonic() >= deadline
                if not cancelled and not timed_out:
                    continue
                try:
                    process.terminate()
                except OSError:
                    pass
                try:
                    stdout, stderr = process.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
                if cancelled:
                    raise BackendError("Operation was cancelled")
                raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)

    def choose_folder(self, session: Session) -> dict:
        if sys.platform != "darwin":
            raise BackendError("Native folder selection is available only on macOS; enter a path manually")
        script = ('try\nPOSIX path of (choose folder with prompt "Choose a photo folder")\n'
                  'on error message number errorNumber\n'
                  'if errorNumber is -128 then return ""\n'
                  'error message number errorNumber\nend try')
        try:
            result = self._run_cancellable(["/usr/bin/osascript", "-e", script],
                                           session.closed_event, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            raise BackendError("Native folder dialog is unavailable; enter a path manually")
        if result.returncode:
            raise BackendError("Native folder dialog failed; enter a path manually")
        selected = result.stdout.removesuffix("\n")
        return {"path": selected or None}

    def choose_photos_album(self, session: Session) -> dict:
        if sys.platform != "darwin":
            raise BackendError("Photos albums are available only on macOS")
        try:
            result = self._run_cancellable(["/usr/bin/osascript", "-e", PHOTOS_ALBUM_CHOOSER],
                                           session.closed_event, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            raise BackendError("Photos album selection is unavailable")
        if result.returncode:
            raise BackendError("Could not access Photos albums. Allow Photos automation in macOS Privacy & Security settings and try again")
        output = result.stdout.removesuffix("\n")
        if not output:
            return {"album": None}
        if output == "NO_ALBUMS":
            raise BackendError("No user-created Photos albums are available")
        album_id, separator, name = output.partition("\n")
        if not separator or not album_id or not name:
            raise BackendError("Photos returned an invalid album selection")
        token = secrets.token_urlsafe(24)
        session.photos_album = {"id": album_id, "name": name, "token": token}
        return {"album": {"token": token, "name": name},
                "max_items": min(MAX_PHOTOS_ALBUM_ITEMS, MAX_POOL_FILES)}

    def _photos_script(self, script: str, *arguments: str,
                       cancellation: threading.Event | None = None) -> str:
        command = ["/usr/bin/osascript", "-e", script, *arguments]
        try:
            if cancellation is None:
                result = subprocess.run(command, capture_output=True, text=True, check=False)
            else:
                result = self._run_cancellable(command, cancellation)
        except OSError as exc:
            raise BackendError(f"Photos automation is unavailable: {exc}")
        if result.returncode:
            raise BackendError("Photos could not complete the request. Check Photos automation permission and iCloud availability")
        return result.stdout.removesuffix("\n")

    def import_photos_album(self, session: Session, payload: dict) -> dict:
        self.ensure_pool_mutation_allowed(session)
        if sys.platform != "darwin":
            raise BackendError("Photos albums are available only on macOS")
        selected = session.photos_album
        if not selected or payload.get("album_token") != selected["token"]:
            raise BackendError("Choose a Photos album for this session first")
        if payload.get("copy_consent") is not True:
            raise BackendError("Confirm temporary copies before importing a Photos album")
        with session.lock:
            if session.closed:
                raise BackendError("Session has ended")
            if session.import_job is not None and session.import_job.get("status") == "running":
                raise BackendError("A pool import is already running")
            cancellation = threading.Event()
            job = {"status": "running", "cancellation": cancellation, "photos": True,
                   "completed": 0, "total": 0, "stage": "checking album",
                   "result": None, "error": None}
            session.import_cancellation = cancellation
            session.import_job = job
            thread = threading.Thread(target=self._run_photos_import,
                                      args=(session, job, selected["id"],
                                            bool(payload.get("include_duplicates", False))),
                                      daemon=True)
            job["thread"] = thread
            try:
                thread.start()
            except Exception as exc:
                job.update(status="failed", stage="failed", error={"type": type(exc).__name__, "message": str(exc)})
                raise BackendError(f"Could not start Photos import: {exc}")
        return {"job_id": "import", "status": "running"}

    def _run_photos_import(self, session: Session, job: dict, album_id: str,
                           include_duplicates: bool) -> None:
        batch = session.root / "uploads" / ("photos-" + secrets.token_hex(12))
        keep = False
        exported_bytes = 0
        try:
            output = self._photos_script(PHOTOS_ALBUM_ITEMS, album_id,
                                         cancellation=job["cancellation"])
            asset_ids = output.splitlines() if output else []
            limit = min(MAX_PHOTOS_ALBUM_ITEMS, MAX_POOL_FILES)
            if len(asset_ids) > limit:
                raise BackendError(f"Photos album has {len(asset_ids)} items; the limit is {limit}. No photos were copied")
            if not asset_ids:
                raise BackendError("The selected Photos album is empty")
            if job["cancellation"].is_set():
                job.update(status="cancelled", stage="cancelled")
                return
            self.invalidate_comparisons(session)
            session.pool_generation += 1
            session.pool = None
            session.folder_errors = {}
            batch.mkdir(mode=0o700, parents=True)
            os.chmod(batch.parent, 0o700)
            paths = []
            failures = []
            job.update(total=len(asset_ids), stage="copying Photos originals")
            for index, asset_id in enumerate(asset_ids, 1):
                if job["cancellation"].is_set():
                    job.update(status="cancelled", stage="cancelled")
                    return
                if (self._session_storage_bytes(session) + MAX_UPLOAD_BYTES > MAX_SESSION_BYTES
                        or shutil.disk_usage(session.root).free < MAX_UPLOAD_BYTES * 2):
                    raise BackendError("Not enough private session storage or free disk space for another photo")
                destination = batch / str(index)
                destination.mkdir(mode=0o700)
                try:
                    result = self._photos_script(PHOTOS_EXPORT_ITEM, asset_id, str(destination),
                                                 str(MAX_UPLOAD_BYTES),
                                                 cancellation=job["cancellation"])
                    files = [item for item in destination.iterdir()
                             if item.is_file() and not item.is_symlink()
                             and item.suffix.lower() not in (".mov", ".mp4", ".m4v")]
                    if result != "OK" or len(files) != 1:
                        reason = {"VIDEO": "Videos are not photographs", "UNKNOWN_SIZE": "Photos did not report the original file size", "TOO_LARGE": "Photo exceeds the 100 MB per-file limit"}.get(result, "Photos did not export one original photo")
                        raise BackendError(reason)
                    exported_size = files[0].stat().st_size
                    if (exported_size > MAX_UPLOAD_BYTES
                            or self._session_storage_bytes(session) + exported_size > MAX_SESSION_BYTES):
                        raise BackendError("Photo exceeds the private storage limit")
                    for extra in destination.iterdir():
                        if extra != files[0] and extra.is_file():
                            extra.unlink()
                    source = files[0].resolve()
                    source_bytes = exported_size
                    session.upload_original_names[str(source)] = source.name
                    paths.append(source)
                    session.uploaded_bytes += source_bytes
                    exported_bytes += source_bytes
                except (BackendError, OSError) as exc:
                    shutil.rmtree(destination, ignore_errors=True)
                    failures.append({"path": f"Photos item {index}", "display_name": f"Photos item {index}",
                                     "success": False, "included": False,
                                     "error": {"code": "photos_export", "message": str(exc)}})
                job["completed"] = index
            if not paths:
                raise BackendError(f"No photos could be copied from this album. {failures[0]['error']['message']}")
            keep = True
            self._run_import(session, job, paths, include_duplicates, False, failures)
            keep = job["status"] == "complete"
        except Exception as exc:
            job.update(status="cancelled" if job["cancellation"].is_set() else "failed",
                       error={"type": type(exc).__name__, "message": str(exc)})
            job["stage"] = job["status"]
        finally:
            if not keep:
                shutil.rmtree(batch, ignore_errors=True)
                session.uploaded_bytes = max(0, session.uploaded_bytes - exported_bytes)
                for name in list(session.upload_original_names):
                    if Path(name).is_relative_to(batch.resolve(strict=False)):
                        session.upload_original_names.pop(name, None)

    def authorize_folder(self, session: Session, requested: str, recursive: bool = True) -> dict:
        if not isinstance(requested, str) or not requested.strip():
            raise BackendError("Folder path is required")
        requested_path = Path(requested).expanduser()
        if requested_path.is_symlink():
            raise BackendError("Symlinks are not authorized as folder roots")
        if not requested_path.is_absolute():
            raise BackendError("Authorized folder path must be absolute")
        try:
            resolved = requested_path.resolve(strict=True)
        except OSError as exc:
            raise BackendError(f"Folder is unavailable: {exc}")
        if not resolved.is_dir():
            raise BackendError("Authorized root must be a directory")
        if not os.access(resolved, os.R_OK | os.X_OK):
            raise BackendError("Authorized folder is not readable")
        name = secrets.token_hex(12)
        session.authorized_roots[name] = resolved
        session.__dict__.setdefault("authorized_recursive", {})[name] = bool(recursive)
        return {"root_id": name, "path": str(resolved), "recursive": bool(recursive)}

    def _authorized_files(self, session: Session, root_id: str, recursive: bool = True,
                          base: Path | None = None) -> list[Path]:
        root = session.authorized_roots.get(root_id)
        if root is None:
            raise BackendError("Folder root is not authorized for this session")
        files: list[Path] = []
        base = base or root
        if not recursive:
            try:
                candidates = list(base.iterdir())
            except OSError as exc:
                session.folder_errors[str(base.resolve(strict=False))] = (
                    f"Could not list authorized folder: {type(exc).__name__}: {exc}"
                )
                return [base]
        else:
            candidates = []
            walk_errors = []
            permission_error_paths = set()
            for directory, dirnames, filenames in os.walk(base, followlinks=False,
                                                           onerror=walk_errors.append):
                directory_path = Path(directory)
                depth = len(directory_path.relative_to(base).parts)
                dirnames[:] = [name for name in dirnames
                               if depth < MAX_FOLDER_DEPTH
                               and not (directory_path / name).is_symlink()]
                for name in filenames:
                    candidates.append(directory_path / name)
            for error in walk_errors:
                error_path = Path(error.filename or base)
                if self._is_within(error_path, root) and not error_path.is_symlink():
                    candidates.append(error_path)
                    permission_error_paths.add(error_path)
                    session.folder_errors[str(error_path.resolve(strict=False))] = (
                        f"Could not read authorized folder: {type(error).__name__}: {error}"
                    )
        if not recursive:
            permission_error_paths = set()
        file_count = 0
        for candidate in candidates:
            if candidate.is_symlink() or (candidate not in permission_error_paths and not candidate.is_file()):
                continue
            file_count += 1
            if file_count > MAX_POOL_FILES:
                raise BackendError(f"Folder import exceeds {MAX_POOL_FILES}-file limit")
            if len(files) >= MAX_POOL_FILES:
                break
            if candidate.is_symlink() or (candidate not in permission_error_paths and not candidate.is_file()):
                continue
            resolved = candidate.resolve(strict=False)
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            if resolved.is_symlink():
                continue
            files.append(resolved)
        return sorted(files, key=lambda value: str(value))

    def upload(self, session: Session, files: list[dict]) -> list[dict]:
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_POOL_FILES:
            raise BackendError("Uploads must contain one to 1,500 files")
        upload_dir = session.root / "uploads"
        upload_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(upload_dir, 0o700)
        saved = []
        staged: list[tuple[Path, bytes]] = []
        try:
            staged_bytes = 0
            for index, item in enumerate(files):
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise BackendError("Each upload needs a name")
                name = item["name"]
                if (not name or name in (".", "..") or "\x00" in name
                        or "/" in name or "\\" in name or len(name.encode("utf-8")) > 255):
                    raise BackendError("Upload name is invalid")
                payload = item.get("data")
                if not isinstance(payload, str):
                    raise BackendError("Upload data must be base64")
                try:
                    content = base64.b64decode(payload.encode("ascii"), validate=True)
                except (UnicodeEncodeError, base64.binascii.Error):
                    raise BackendError("Upload data is not valid base64")
                if len(content) > MAX_UPLOAD_BYTES:
                    raise BackendError(f"Upload exceeds {MAX_UPLOAD_BYTES} bytes")
                staged_bytes += len(content)
                if self._session_storage_bytes(session) + staged_bytes > MAX_SESSION_BYTES:
                    raise BackendError(f"Session storage limit of {MAX_SESSION_BYTES} bytes reached")
                destination = upload_dir / f"{index:04d}-{secrets.token_hex(8)}-{name}"
                staged.append((destination, content))

            for destination, content in staged:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                fd = os.open(destination, flags, 0o600)
                with os.fdopen(fd, "wb") as output:
                    output.write(content)
                session.uploaded_bytes += len(content)
                session.upload_original_names[str(destination.resolve(strict=False))] = destination.name.split("-", 2)[-1]
                saved.append(str(destination))
            return [{"path": path} for path in saved]
        except Exception:
            for destination, content in staged:
                try:
                    if destination.exists():
                        destination.unlink()
                        session.uploaded_bytes = max(0, session.uploaded_bytes - len(content))
                        session.upload_original_names.pop(str(destination.resolve(strict=False)), None)
                except (FileNotFoundError, OSError):
                    pass
            raise

    @staticmethod
    def _session_storage_bytes(session: Session) -> int:
        return session.cache.session_bytes + session.uploaded_bytes

    def import_pool(self, session: Session, payload: dict) -> dict:
        with session.lock:
            if session.closed:
                raise BackendError("Session has ended")
            return self._start_import_pool(session, payload)

    def _start_import_pool(self, session: Session, payload: dict) -> dict:
        self.ensure_pool_mutation_allowed(session)
        if session.import_job is not None and session.import_job.get("status") == "running":
            raise BackendError("A pool import is already running")
        paths_payload = payload.get("paths", [])
        uploaded_payload = payload.get("uploaded_paths", [])
        if not isinstance(paths_payload, list) or not isinstance(uploaded_payload, list):
            raise BackendError("paths and uploaded_paths must be arrays")
        include_duplicates = bool(payload.get("include_duplicates", False))
        approved_fallback = bool(payload.get("approve_color_fallback", False))
        session.folder_errors = {}
        paths: list[Path] = []
        for item in paths_payload:
            if not isinstance(item, str):
                raise BackendError("Path entries must be strings")
            path = Path(item).expanduser()
            if not path.is_absolute():
                raise BackendError("Folder imports require an absolute authorized path")
            if path.is_symlink():
                raise BackendError("Symlinks are not authorized for import")
            resolved = path.resolve(strict=False)
            authorized = any(self._is_within(resolved, root) for root in session.authorized_roots.values())
            if not authorized:
                raise BackendError("Local path is not within an authorized folder root")
            if resolved.is_symlink():
                raise BackendError("Symlinks are not authorized for import")
            if resolved.is_file():
                paths.append(resolved)
            elif resolved.is_dir():
                root_id = next(
                    key for key, root in session.authorized_roots.items()
                    if self._is_within(resolved, root)
                )
                recursive = session.__dict__.get("authorized_recursive", {}).get(root_id, True)
                paths.extend(self._authorized_files(session, root_id, recursive, resolved))
            else:
                raise BackendError("Import path does not exist")
        if uploaded_payload:
            for value in uploaded_payload:
                path = Path(value).expanduser().resolve(strict=False)
                if not self._is_within(path, session.root / "uploads"):
                    raise BackendError("Upload path is outside private session storage")
                if path.is_symlink() or not path.is_file():
                    raise BackendError("Upload path is invalid or symlinked")
                paths.append(path)
        if not paths:
            raise BackendError("No import paths were provided")
        if len(paths) > MAX_POOL_FILES:
            raise BackendError(f"Pool import exceeds {MAX_POOL_FILES} files")
        cancellation = threading.Event()
        job = {"status": "running", "cancellation": cancellation,
               "completed": 0, "total": len(paths), "stage": "queued",
               "result": None, "error": None}
        session.import_cancellation = cancellation
        session.import_job = job
        self.invalidate_comparisons(session)
        session.pool_generation += 1
        session.pool = None
        thread = threading.Thread(target=self._run_import,
                                  args=(session, job, paths, include_duplicates, approved_fallback),
                                  daemon=True)
        job["thread"] = thread
        try:
            thread.start()
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise BackendError(f"Could not start pool import: {exc}")
        return {"job_id": "import", "status": "running", "total": len(paths)}

    def _run_import(self, session: Session, job: dict, paths: list[Path],
                    include_duplicates: bool, approved_fallback: bool,
                    failures: list[dict] | None = None) -> None:
        pool = self._pool(session, include_duplicates, approved_fallback)
        def progress(update: dict) -> None:
            job.update({"completed": update.get("completed", job["completed"]),
                        "total": update.get("total", job["total"]),
                        "stage": update.get("stage", "import")})
        try:
            pool.import_files(paths, include_duplicates=include_duplicates,
                              cancel_event=job["cancellation"], progress_callback=progress)
            if job["cancellation"].is_set():
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                return
            pool.verify_sources()
            inventory = []
            for item in pool.inventory:
                record = item.record
                source_path = str(Path(record.path).resolve(strict=False))
                traversal_error = session.folder_errors.get(source_path)
                display_name = session.upload_original_names.get(source_path, Path(record.path).name)
                error = asdict(record.error) if record.error else None
                if error:
                    for private_name in (record.path, source_path, Path(record.path).name):
                        error["message"] = error["message"].replace(private_name, display_name)
                if traversal_error:
                    for private_name in (record.path, source_path, Path(record.path).name):
                        traversal_error = traversal_error.replace(private_name, display_name)
                inventory.append({
                    "path": record.path,
                    "display_name": display_name,
                    "id": source_item_id(item) if record.success else None,
                    "success": record.success,
                    "included": bool(record.success and item.included),
                    "duplicate": item.duplicate,
                    "content_hash": item.content_hash,
                    "size": record.size,
                    "format": record.format,
                    "frame_count": record.metadata.frame_count,
                    "selected_frame": record.metadata.selected_frame,
                    "policy": asdict(record.policy) if record.policy else None,
                    "crop_orientation": item.crop_orientation_metadata(),
                    "error": ({"code": "permission_denied", "message": traversal_error}
                              if traversal_error else error),
                })
            inventory.extend(failures or [])
            session.pool = pool
            session.pool_generation += 1
            import_profile = dict(pool.import_profile)
            import_profile["cache_persistent"] = pool.cache.is_persistent
            import_profile["cache_storage_bytes"] = pool.cache.cache_bytes
            job["result"] = {"status": "complete", "usable_count": len(pool.usable),
                              "inventory": inventory,
                              "profile": import_profile}
            job["status"] = "complete"
            job["stage"] = "complete"
        except Exception as exc:
            job["error"] = {"type": type(exc).__name__, "message": str(exc)}
            job["status"] = "cancelled" if job["cancellation"].is_set() else "failed"
            job["stage"] = job["status"]
            pool.cache.cleanup()

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.resolve(strict=False).relative_to(root.resolve(strict=False))
            return True
        except ValueError:
            return False

    def create_comparison_job(self, session: Session, payload: dict) -> dict:
        if session.import_job is not None and session.import_job.get("status") == "running":
            raise BackendError("Wait for the pool import to finish")
        if session.preview_building:
            raise BackendError("A preview is being built")
        if session.pool is None:
            raise BackendError("Import a pool before comparison")
        if not isinstance(payload, dict):
            raise BackendError("Request JSON must be an object")
        candidates = payload.get("candidate_ids")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            raise BackendError("Select between one and three target candidates")
        if any(not isinstance(candidate, str) or not candidate.strip()
               for candidate in candidates):
            raise BackendError("Every candidate_id must be a non-empty string")
        if len(set(candidates)) != len(candidates):
            raise BackendError("Each target candidate must be selected only once")
        width = payload.get("width")
        height = payload.get("height")
        fit_mode = payload.get("fit_mode", "fill_paper")
        tile_fit_mode = payload.get("tile_fit_mode", "fill")
        if fit_mode not in ("fill_paper", "keep_target_shape"):
            raise BackendError("fit_mode must be 'fill_paper' or 'keep_target_shape'")
        if tile_fit_mode not in ("fill", "pad"):
            raise BackendError("tile_fit_mode must be 'fill' or 'pad'")
        paper_width = payload.get("paper_width_inches")
        paper_height = payload.get("paper_height_inches")
        paper_follow_target = payload.get("paper_follow_target", False)
        dpi = payload.get("dpi", 300)
        if isinstance(dpi, bool) or not isinstance(dpi, int):
            raise BackendError("DPI must be an integer")
        if dpi < 1:
            raise BackendError("DPI must be positive")
        paper_settings = None
        if paper_width is not None or paper_height is not None:
            if paper_width is None or paper_height is None:
                raise BackendError("Both paper dimensions are required")
            if not isinstance(paper_follow_target, bool):
                raise BackendError("paper_follow_target must be a boolean")
            if isinstance(dpi, bool) or not isinstance(dpi, int):
                raise BackendError("DPI must be an integer")
            paper_settings = {"width": paper_width, "height": paper_height,
                              "dpi": dpi, "fit_mode": fit_mode,
                              "follow_target": paper_follow_target}
            width = height = 1
        if isinstance(width, bool) or isinstance(height, bool):
            raise BackendError("Width and height must be integers")
        if not isinstance(width, int) or not isinstance(height, int):
            raise BackendError("Width and height must be integers")
        try:
            tile_shape = payload.get("tile_shape", "auto")
            if not isinstance(tile_shape, str):
                raise BackendError("tile_shape must be a string")
            blend = _require_strength(payload)
            cell_limit = payload.get("cell_limit")
            if cell_limit is not None:
                if isinstance(cell_limit, bool) or not isinstance(cell_limit, int):
                    raise BackendError("cell_limit must be an integer or null")
            matching_preset = payload.get("matching_preset")
            if matching_preset not in (None, "fast_sparse"):
                raise BackendError("matching_preset must be 'fast_sparse' or null")
            matching_algorithm = _require_choice(
                payload, "matching_algorithm",
                ("exact", "greedy", "greedy_swaps", "sparse", "ranked_grayscale", "mean_oklab_pca"), "exact",
            )
            source_reuse_limit = _require_choice(payload, "source_reuse_limit", ("one", "two", "three", "unlimited"), "one")
            swap_iteration_limit = _require_integer(payload, "swap_iteration_limit", 100, 0)
            sparse_candidate_count = _require_integer(payload, "sparse_candidate_count", 20, 1)
            ranked_candidate_window = _require_integer(
                payload, "ranked_candidate_window", 32, 1,
                MAX_RANKED_CANDIDATE_WINDOW,
            )
            oklab_candidate_window = _require_integer(
                payload, "oklab_candidate_window", 32, 1, MAX_OKLAB_CANDIDATE_WINDOW,
            )
            sparse_fallback = _require_choice(payload, "sparse_fallback", ("greedy_swaps", "none"), "greedy_swaps")
            descriptor_mode = _require_choice(payload, "descriptor_mode", ("4x4", "multiscale"), "4x4")
            image_mode = _require_choice(payload, "image_mode", ("full_color", "grayscale"), "full_color")
            correction_method = _require_choice(payload, "correction_method", ("linear_blend", "lab_mean_shift"), "linear_blend")
            correction_scope = _require_choice(payload, "correction_scope", ("matching", "render_only"), "matching")
            if matching_preset == "fast_sparse":
                preset_values = {
                    "matching_algorithm": "sparse",
                    "source_reuse_limit": "one",
                    "sparse_candidate_count": 30,
                    "sparse_fallback": "none",
                    "descriptor_mode": "4x4",
                    "correction_strength": 0.0,
                }
                supplied_strength = _require_strength(payload)
                actual_values = {
                    "matching_algorithm": matching_algorithm,
                    "source_reuse_limit": source_reuse_limit,
                    "sparse_candidate_count": sparse_candidate_count,
                    "sparse_fallback": sparse_fallback,
                    "descriptor_mode": descriptor_mode,
                    "correction_strength": supplied_strength,
                }
                for key, expected in preset_values.items():
                    supplied = (key in payload or key == "correction_strength" and "blend" in payload)
                    if supplied and actual_values[key] != expected:
                        raise BackendError(f"{key} conflicts with the fast_sparse preset")
                matching_algorithm = preset_values["matching_algorithm"]
                source_reuse_limit = preset_values["source_reuse_limit"]
                sparse_candidate_count = preset_values["sparse_candidate_count"]
                sparse_fallback = preset_values["sparse_fallback"]
                descriptor_mode = preset_values["descriptor_mode"]
                blend = preset_values["correction_strength"]
            _validate_ranked_comparison(
                matching_algorithm, image_mode, descriptor_mode, blend,
                source_reuse_limit, ranked_candidate_window,
            )
            _validate_oklab_comparison(matching_algorithm, image_mode, blend, correction_scope)
            if image_mode == "grayscale" and correction_method == "lab_mean_shift":
                raise BackendError("lab_mean_shift correction is unsupported with grayscale image_mode")
            layout_settings = LayoutSettings(fit_mode=fit_mode, tile_shape=tile_shape,
                                             cell_limit=cell_limit,
                                             tile_fit_mode=tile_fit_mode)
            assignment_kwargs = dict(
                blend_strength=blend,
                matching_algorithm=matching_algorithm,
                source_reuse_limit=source_reuse_limit,
                swap_iteration_limit=swap_iteration_limit,
                sparse_candidate_count=sparse_candidate_count,
                sparse_fallback=sparse_fallback,
                descriptor_mode=descriptor_mode,
                image_mode=image_mode,
                correction_method=correction_method,
                correction_scope=correction_scope,
            )
            assignment_kwargs["ranked_candidate_window"] = ranked_candidate_window
            assignment_kwargs["oklab_candidate_window"] = oklab_candidate_window
            assignment_settings = AssignmentSettings(**assignment_kwargs)
        except (TypeError, ValueError) as exc:
            raise BackendError(str(exc))
        items_by_id = {source_item_id(item): item for item in session.pool.usable}
        missing = [candidate for candidate in candidates if candidate not in items_by_id]
        if missing:
            raise BackendError("Every candidate must be an imported, included source")
        pool_items = tuple(sorted(session.pool.usable, key=source_item_id))
        sources = pool_items
        try:
            session.pool.verify_sources()
        except Exception as exc:
            raise BackendError(f"Pool source verification failed: {exc}")
        if not self.job_slots.acquire(blocking=False):
            raise BackendError("Another comparison or render job is already running")
        job_id = "job-" + secrets.token_hex(12)
        cancellation = threading.Event()
        pool_inventory = tuple(session.pool.inventory)
        targets = {source_item_id(items_by_id[candidate]): source_from_pool_item(items_by_id[candidate])
                   for candidate in candidates}
        if paper_settings is not None:
            try:
                for target in targets.values():
                    if (not paper_settings["follow_target"]
                            and paper_width != paper_height
                            and (target.rgb.shape[1] > target.rgb.shape[0]) != (paper_width > paper_height)):
                        raise BackendError(
                            "Custom paper orientation must match every selected target; swap the explicit dimensions or select targets with matching orientation"
                        )
                    resolve_output_size(target.rgb.shape[1], target.rgb.shape[0],
                                        paper_width, paper_height, dpi, fit_mode)
            except BackendError:
                self.job_slots.release()
                raise
            except (TypeError, ValueError) as exc:
                self.job_slots.release()
                raise BackendError(str(exc))
        self.invalidate_comparisons(session)
        job = {"id": job_id, "status": "running", "completed": 0,
             "total": len(candidates), "stage": "comparing",
             "cancellation": cancellation,
               "created_at": time.monotonic(), "result": None, "error": None,
               "pool_generation": session.pool_generation,
               "comparison_generation": session.comparison_generation,
               "sources": sources, "previews": {},
               "descriptor_cache": {},
               "descriptor_cache_stats": {"hits": 0, "misses": 0, "entries": 0, "bytes": 0},
               "cost_profile": {"source_load_seconds": 0.0, "cost_calculation_seconds": 0.0,
                                "stable_assignment_seconds": 0.0},
               "pool_inventory": pool_inventory,
               "settings": {"width": width, "height": height, "tile_shape": tile_shape,
                            "blend": blend, "correction_strength": blend, "cell_limit": cell_limit,
                            "fit_mode": fit_mode, "tile_fit_mode": tile_fit_mode, "dpi": dpi,
                            "paper": paper_settings,
                            "matching_algorithm": matching_algorithm,
                            "matching_preset": matching_preset,
                            "source_reuse_limit": source_reuse_limit,
                            "swap_iteration_limit": swap_iteration_limit,
                            "sparse_candidate_count": sparse_candidate_count,
                            "ranked_candidate_window": ranked_candidate_window,
                            "oklab_candidate_window": oklab_candidate_window,
                            "sparse_fallback": sparse_fallback,
                            "descriptor_mode": descriptor_mode,
                            "image_mode": image_mode,
                            "correction_method": correction_method,
                            "correction_scope": correction_scope,
                            "layout_settings": asdict(layout_settings),
                            "assignment_settings": asdict(assignment_settings)},
               "pool_source_ids": [source_item_id(item) for item in sources]}
        session.jobs[job_id] = job
        thread = threading.Thread(target=self._run_comparison,
                                  args=(session, job, sources, items_by_id, candidates,
                                        width, height, layout_settings, assignment_settings,
                                        paper_settings),
                                  daemon=True)
        try:
            thread.start()
        except Exception as exc:
            self.job_slots.release()
            raise BackendError(f"Could not start comparison worker: {exc}")
        job["thread"] = thread
        return {"job_id": job_id, "status": "running"}

    def _run_comparison(self, session, job, sources, items_by_id, candidates,
                        width, height, layout_settings, assignment_settings,
                        paper_settings=None) -> None:
        results = []
        cancel = job["cancellation"]
        try:
            for candidate_id in sorted(candidates):
                if cancel.is_set():
                    break
                item = items_by_id[candidate_id]
                job["current_target_id"] = candidate_id
                job["target_completed"] = 0
                job["target_total"] = 0
                job["target_stage"] = "layout"
                target = source_from_pool_item(item)
                candidate_width, candidate_height = width, height
                if paper_settings is not None:
                    paper_width = paper_settings["width"]
                    paper_height = paper_settings["height"]
                    if paper_settings["follow_target"] and (
                            (target.rgb.shape[1] > target.rgb.shape[0]) !=
                            (paper_width > paper_height)):
                        paper_width, paper_height = paper_height, paper_width
                    candidate_width, candidate_height = resolve_output_size(
                        target.rgb.shape[1], target.rgb.shape[0],
                        paper_width, paper_height,
                        paper_settings["dpi"], paper_settings["fit_mode"],
                    )
                reuse_limit = assignment_settings.source_reuse_limit
                source_capacity = source_reuse_capacity(len(sources), reuse_limit)
                layout = build_layout(target.rgb,
                                      [(item.record.size[0], item.record.size[1]) for item in sources],
                                      candidate_width, candidate_height, settings=layout_settings,
                                      source_capacity=source_capacity)
                _validate_ranked_comparison(
                    assignment_settings.matching_algorithm,
                    assignment_settings.image_mode,
                    assignment_settings.descriptor_mode,
                    assignment_settings.blend_strength,
                    assignment_settings.source_reuse_limit,
                    assignment_settings.ranked_candidate_window,
                    source_count=len(sources),
                    cell_count=len(layout.cells),
                )
                _validate_oklab_capacity(assignment_settings, len(sources), len(layout.cells))
                def target_progress(update):
                    job["target_completed"] = update.get("completed", 0)
                    job["target_total"] = update.get("total", 0)
                    job["target_stage"] = update.get("stage", "costs")

                preview = build_preview_data_from_items(layout, target.source_id, target.rgb, sources,
                                                        assignment_settings, cancel_event=cancel,
                                                        progress_callback=target_progress,
                                                        descriptor_cache=job["descriptor_cache"],
                                                        descriptor_cache_stats=job["descriptor_cache_stats"],
                                                        cost_profile=job["cost_profile"],
                                                        persistent_descriptor_cache=session.cache)
                job["previews"][target.source_id] = replace(preview, cost_calculation=None)
                assignment = preview.assignment
                layout_summary = self._layout_summary(layout, assignment)
                usage = self._assignment_usage(assignment)
                results.append({
                    "target_id": target.source_id,
                    "assignment_id": assignment.assignment_id,
                    "mean_assignment_error": assignment.total_cost / len(layout.cells),
                    "rmse": assignment.rmse,
                    "rmse_warning": (None if assignment.matching_algorithm == "mean_oklab_pca"
                                     else _rmse_warning_for(assignment.rmse)),
                    "relative_match_score": assignment.relative_match_score,
                    "relaxed_rmse_diagnostic": assignment.relaxed_rmse,
                    "relaxed_score_diagnostic": assignment.relaxed_relative_match_score,
                    "score_version": assignment.score_version,
                    "cost_version": assignment.cost_version,
                    "layout": layout_summary,
                    **usage,
                    "eligible_source_ids": [source_item_id(item) for item in sources],
                    "solver_metadata": _solver_metadata(
                        assignment, job["settings"]["swap_iteration_limit"],
                        job["settings"].get("matching_preset"),
                        len(sources),
                    ),
                })
                results[-1]["frozen_handoff"] = self._frozen_handoff(
                    job["previews"][target.source_id], job["settings"],
                    results[-1]["solver_metadata"],
                )
                job["completed"] = len(results)
                session.pool.release_full_resolution()
            results.sort(key=lambda value: (value["mean_assignment_error"], value["target_id"]))
            complete = len(results) == len(candidates)
            descriptor_stats = job.get("descriptor_cache_stats", {})
            descriptor_stats["entries"] = len(job.get("descriptor_cache", {}))
            descriptor_stats["bytes"] = sum(
                len(value) for value in job.get("descriptor_cache", {}).values()
            )
            persistent_stats = session.cache.descriptor_cache_stats()
            descriptor_stats["persistent_entries"] = persistent_stats["entries"]
            descriptor_stats["persistent_bytes"] = persistent_stats["bytes"]
            descriptor_stats["persistent_storage_bytes"] = persistent_stats["storage_bytes"]
            descriptor_stats["persistent_hits"] = persistent_stats["hits"]
            descriptor_stats["persistent_misses"] = persistent_stats["misses"]
            job["result"] = {
                "status": "complete" if complete else "cancelled",
                "candidate_count": len(candidates),
                "completed_candidates": len(results),
                "pool_source_ids": [source_item_id(item) for item in sources],
                "results": results,
                "rmse_warning_threshold": (None if assignment_settings.matching_algorithm == "mean_oklab_pca"
                                           else PROVISIONAL_RMSE_WARNING_THRESHOLD),
                "descriptor_cache": descriptor_stats,
                "cost_profile": dict(job.get("cost_profile", {})),
                "effective_settings": dict(job["settings"]),
                "rmse_warning_state": ("unconfigured" if assignment_settings.matching_algorithm == "mean_oklab_pca"
                                       else "provisional"),
            }
            job["status"] = "cancelled" if cancel.is_set() else "complete"
            job["stage"] = job["status"]
        except Exception as exc:
            if cancel.is_set():
                job["error"] = {"type": "CancelledRenderError", "message": "Comparison cancelled"}
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
            else:
                message = str(exc)
                lowered = message.lower()
                failure_code = (
                    "sparse_expansion_budget_exhausted"
                    if "sparse expansion" in lowered and "budget exhausted" in lowered
                    else "sparse_k_budget_exhausted"
                    if "sparse k expansion budget exhausted" in lowered
                    else "sparse_edge_budget_exhausted"
                    if "sparse retained-edge budget exhausted" in lowered
                    else "sparse_solver_budget_exhausted"
                    if "sparse solver" in lowered and "budget exhausted" in lowered
                    else "sparse_matching_failed"
                    if job["settings"].get("matching_algorithm") == "sparse"
                    else "comparison_failed"
                )
                job["error"] = {"type": type(exc).__name__, "code": failure_code,
                                 "status": "failed", "message": message,
                                 "algorithm": job["settings"].get("matching_algorithm"),
                                 "fallback_policy": job["settings"].get("sparse_fallback"),
                                 "fallback_used": None,
                                 "exact_fallback_used": False}
                job["status"] = "failed"
                job["stage"] = "failed"
        finally:
            job.pop("descriptor_cache", None)
            self.job_slots.release()

    def status(self, session: Session, job_id: str) -> dict:
        if job_id == "import":
            job = session.import_job
            if job is None:
                raise BackendError("Job is unknown or stale")
            return {"job_id": "import", "status": job["status"], "completed": job.get("completed", 0),
                    "total": job.get("total", 0), "stage": job.get("stage"),
                    "result": job.get("result"), "error": job.get("error")}
        job = session.jobs.get(job_id)
        if job is None:
            raise BackendError("Job is unknown or stale")
        return {"job_id": job_id, "status": job["status"],
                "completed": job["completed"], "total": job["total"],
                "stage": job.get("stage"),
                "current_target_id": job.get("current_target_id"),
                "target_completed": job.get("target_completed", 0),
                "target_total": job.get("target_total", 0),
                "target_stage": job.get("target_stage"),
                "result": job["result"],
                "error": job["error"]}

    def source_crop_orientation(self, session: Session, source_id: str) -> dict:
        if session.pool is None:
            raise BackendError("Import a tile pool before reading source state")
        item = next((candidate for candidate in session.pool.inventory
                     if candidate.record.success and source_item_id(candidate) == source_id), None)
        if item is None:
            raise BackendError("Pool source is unknown")
        return {"source_id": source_id,
                "crop_orientation": item.crop_orientation_metadata()}

    def set_source_crop(self, session: Session, payload: dict) -> dict:
        self.ensure_pool_mutation_allowed(session)
        source_id = payload.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise BackendError("source_id is required")
        if session.pool is None:
            raise BackendError("Import a tile pool before setting crop state")
        item = next((candidate for candidate in session.pool.usable
                     if source_item_id(candidate) == source_id), None)
        if item is None:
            raise BackendError("Pool source is unknown or not usable")
        if payload.get("tile_fit_mode", "fill") == "pad":
            item.reset_crop()
            self.invalidate_comparisons(session)
            return {"source_id": source_id, "crop_orientation": item.crop_orientation_metadata()}
        if payload.get("reset") is True:
            item.reset_crop()
            self.invalidate_comparisons(session)
            return {"source_id": source_id, "crop_orientation": item.crop_orientation_metadata()}
        values = [payload.get(name) for name in ("crop_x", "crop_y", "crop_width", "crop_height")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise BackendError("Fixed crop coordinates must be numbers")
        tile_aspect = payload.get("tile_aspect")
        if isinstance(tile_aspect, bool) or not isinstance(tile_aspect, (int, float)):
            raise BackendError("tile_aspect is required for a fixed crop")
        tile_aspect = float(tile_aspect)
        if not math.isfinite(tile_aspect) or tile_aspect <= 0:
            raise BackendError("tile_aspect must be positive and finite")
        normalized = tuple(map(float, values))
        if item.record.size:
            width, height = item.record.size
            metadata = item.crop_orientation_metadata()
            rotation_override = (int(metadata["effective_rotation_quarter_turns"])
                                 if metadata["rotation_mode"] == "explicit" else None)
            quarter_turns = effective_rotation_quarter_turns(
                width, height, tile_aspect, rotation_override,
            )
            if quarter_turns in (1, 3):
                width, height = height, width
            fixed_crop_bounds(width, height, tile_aspect, *normalized)
        item.set_fixed_crop(tile_aspect, *normalized)
        self.invalidate_comparisons(session)
        return {"source_id": source_id, "crop_orientation": item.crop_orientation_metadata()}

    def set_source_rotation(self, session: Session, payload: dict) -> dict:
        self.ensure_pool_mutation_allowed(session)
        source_id = payload.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise BackendError("source_id is required")
        if session.pool is None:
            raise BackendError("Import a tile pool before setting rotation state")
        item = next((candidate for candidate in session.pool.usable
                     if source_item_id(candidate) == source_id), None)
        if item is None:
            raise BackendError("Pool source is unknown or not usable")
        if payload.get("reset") is True or payload.get("quarter_turns") is None:
            item.reset_rotation()
            item.reset_crop()
        else:
            quarter_turns = payload.get("quarter_turns")
            if isinstance(quarter_turns, bool) or not isinstance(quarter_turns, int):
                raise BackendError("quarter_turns must be an integer")
            if not 0 <= quarter_turns <= 3:
                raise BackendError("quarter_turns must be from 0 through 3")
            item.set_rotation_override(quarter_turns)
            item.reset_crop()
        self.invalidate_comparisons(session)
        return {"source_id": source_id, "crop_orientation": item.crop_orientation_metadata()}

    def candidate_thumbnail(self, session: Session, source_id: str,
                            tile_shape: str = "auto", tile_fit_mode: str = "fill") -> bytes:
        if session.pool is None:
            raise BackendError("Import a tile pool before requesting thumbnails")
        item = next((candidate for candidate in session.pool.usable
                     if source_item_id(candidate) == source_id), None)
        if item is None or item.thumbnail is None:
            raise BackendError("Thumbnail is unavailable for this pool source")
        image = Image.fromarray(item.thumbnail)
        if tile_fit_mode != "pad":
            metadata = item.crop_orientation_metadata()
            if metadata.get("rotation_mode") == "explicit":
                quarter_turns = int(metadata["effective_rotation_quarter_turns"])
            else:
                shape_aspects = {"square": 1.0, "3:2": 1.5,
                                 "2:3": 2.0 / 3.0, "3:4": 3.0 / 4.0,
                                 "4:3": 4.0 / 3.0}
                nominal_aspect = shape_aspects.get(tile_shape)
                source_aspect = image.width / image.height
                quarter_turns = (1 if nominal_aspect is not None
                                 and ((nominal_aspect < 1 and source_aspect > 1)
                                      or (nominal_aspect > 1 and source_aspect < 1)) else 0)
            if quarter_turns:
                image = image.transpose({1: Image.Transpose.ROTATE_270,
                                         2: Image.Transpose.ROTATE_180,
                                         3: Image.Transpose.ROTATE_90}[quarter_turns])
        if item.crop_mode == "fixed" and tile_fit_mode != "pad":
            x0 = min(image.width - 1, max(0, int(round(item.crop_x * image.width))))
            y0 = min(image.height - 1, max(0, int(round(item.crop_y * image.height))))
            x1 = min(image.width, max(x0 + 1, int(round((item.crop_x + item.crop_width) * image.width))))
            y1 = min(image.height, max(y0 + 1, int(round((item.crop_y + item.crop_height) * image.height))))
            x0 = max(0, min(x0, image.width - 1))
            y0 = max(0, min(y0, image.height - 1))
            image = image.crop((x0, y0, x1, y1))
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def cancel(self, session: Session, job_id: str) -> dict:
        if job_id == "import":
            if session.import_job is None:
                raise BackendError("Job is unknown or stale")
            session.import_cancellation.set()
            thread = session.import_job.get("thread")
            if thread is not None and thread.is_alive():
                thread.join(timeout=5)
            return {"job_id": "import", "status": session.import_job["status"],
                    "cancelled": session.import_job["status"] == "cancelled"}
        job = session.jobs.get(job_id)
        if job is None:
            raise BackendError("Job is unknown or stale")
        if job["status"] in ("complete", "failed"):
            return {"job_id": job_id, "status": job["status"], "cancelled": False}
        job["cancellation"].set()
        thread = job.get("thread")
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        process = job.get("process")
        if thread is not None and thread.is_alive() and process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
            thread.join(timeout=5)
        return {"job_id": job_id, "status": job["status"],
                "cancelled": job["status"] == "cancelled"}

    @staticmethod
    def _assignment_usage(assignment) -> dict:
        counts = {}
        for cell in assignment.cell_assignments:
            counts[cell.source_id] = counts.get(cell.source_id, 0) + 1
        assigned_source_ids = sorted(counts)
        repeated_source_counts = [[source_id, count]
                                  for source_id, count in sorted(counts.items())
                                  if count > 1]
        return {
            "assigned_cells": len(assignment.cell_assignments),
            "distinct_sources_used": len(assigned_source_ids),
            "assigned_source_ids": assigned_source_ids,
            "repeated_source_counts": repeated_source_counts,
        }

    @classmethod
    def _layout_summary(cls, layout, assignment) -> dict:
        usage = cls._assignment_usage(assignment)
        return {
            "width": layout.output_width,
            "height": layout.output_height,
            "columns": layout.grid.columns,
            "rows": layout.grid.rows,
            "tile_shape": layout.shape.shape.value,
            "fit_mode": layout.fit_mode,
            "tile_fit_mode": layout.tile_fit_mode,
            "eligible_photos": layout.eligible_target_count,
            "used_photos": usage["distinct_sources_used"],
            **usage,
            "actual_cell_aspect": layout.grid.average_cell_aspect,
            "relative_aspect_error": layout.grid.relative_aspect_error,
            "perfectly_fitted": layout.grid.perfectly_fitted,
            "mismatch_requires_approval": layout.mismatch_requires_approval,
            "target_crop": asdict(layout.target_crop),
            "target_retained_fraction": layout.target_crop.retained_fraction,
            "output_warning_requires_resource_review": layout.output_warning_requires_resource_review,
        }

    @classmethod
    def _frozen_handoff(cls, preview, settings: dict, solver_metadata: dict) -> dict:
        layout = preview.layout
        return {
            "assignment_id": preview.assignment.assignment_id,
            "target_id": preview.target_id,
            "source_ids": list(preview.source_ids),
            "target_crop": asdict(layout.target_crop),
            "grid": {"columns": layout.grid.columns, "rows": layout.grid.rows,
                     "width": layout.output_width, "height": layout.output_height},
            "cells": [{
                "cell_index": cell.cell_index,
                "row": cell.row,
                "column": cell.column,
                "source_id": cell.source_id,
                "crop": asdict(cell.crop),
                "target_cell_bounds": asdict(cell.target_cell_bounds),
            } for cell in preview.cell_assignments],
            "source_crop_metadata": list(preview.source_crop_metadata),
            "fit_settings": {"fit_mode": layout.fit_mode,
                             "tile_fit_mode": layout.tile_fit_mode},
            "matching_settings": dict(settings),
            "solver_metadata": dict(solver_metadata),
        }

    def create_preview(self, session: Session, payload: dict) -> dict:
        job_id = payload.get("comparison_job_id")
        job = session.jobs.get(job_id)
        if job is None or job["status"] != "complete" or job.get("result") is None:
            raise BackendError("Comparison job is unknown, stale, or not complete")
        if (job.get("pool_generation") != session.pool_generation
                or job.get("comparison_generation") != session.comparison_generation):
            raise BackendError("Comparison pool is stale; rerun the comparison")
        target_id = payload.get("target_id")
        target_result = next((item for item in job["result"]["results"] if item["target_id"] == target_id), None)
        if target_result is None:
            raise BackendError("Target is not an approved candidate from this comparison")
        frozen = job["settings"]
        flat_keys = ("width", "height", "fit_mode", "tile_shape", "tile_fit_mode",
                     "blend", "correction_strength", "cell_limit", "matching_algorithm",
                     "matching_preset",
                     "source_reuse_limit", "swap_iteration_limit", "sparse_candidate_count",
                     "ranked_candidate_window", "oklab_candidate_window", "sparse_fallback", "descriptor_mode", "image_mode",
                     "correction_method", "correction_scope")
        for key in flat_keys:
            if key not in payload:
                continue
            if key in ("blend", "correction_strength"):
                try:
                    supplied = _require_strength(payload)
                except BackendError:
                    raise
                if supplied != float(frozen["correction_strength"]):
                    raise BackendError("Preview settings differ from the comparison job")
                continue
            if key in ("ranked_candidate_window", "oklab_candidate_window"):
                supplied = _require_integer(
                    payload, key, frozen.get(key, 32), 1,
                    MAX_RANKED_CANDIDATE_WINDOW if key == "ranked_candidate_window" else MAX_OKLAB_CANDIDATE_WINDOW,
                )
                if supplied != frozen.get(key, 32):
                    raise BackendError("Preview settings differ from the comparison job")
                continue
            if payload[key] != frozen[key]:
                raise BackendError("Preview settings differ from the comparison job")
        dpi = payload.get("dpi", frozen.get("dpi", 300))
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi != frozen.get("dpi", 300):
            raise BackendError("Preview DPI differs from the comparison job")
        preview = job["previews"].get(target_id)
        if preview is None:
            raise BackendError("Comparison preview data is unavailable; rerun comparison")
        retouch = payload.get("retouch")
        if "retouch" in payload:
            if not isinstance(retouch, dict) or set(retouch) != {"correction_method", "correction_strength"}:
                raise BackendError("Retouch requires correction_method and correction_strength")
            method = _require_choice(retouch, "correction_method", ("linear_blend", "lab_mean_shift"), "linear_blend")
            strength = _require_strength(retouch)
            if preview.image_mode == "grayscale" and method == "lab_mean_shift":
                raise BackendError("lab_mean_shift correction is unsupported with grayscale image_mode")
            preview = replace(preview, correction_method=method, blend_strength=strength)
            previous_id = payload.get("previous_preview_id")
            with session.lock:
                previous = session.results.get(previous_id) if isinstance(previous_id, str) else None
                if (previous is None or previous.get("kind") != "preview"
                        or previous.get("comparison_job_id") != job_id
                        or previous["preview"].target_id != target_id
                        or previous.get("pool_generation") != session.pool_generation
                        or previous.get("comparison_generation") != session.comparison_generation
                        or session.retouch_heads.get(job_id, previous_id) != previous_id):
                    raise BackendError("Retouch preview is unknown or stale")
                if any(item.get("status") == "running" for item in session.jobs.values()):
                    raise BackendError("Wait for the current render operation to finish")
                session.retouch_heads[job_id] = previous_id
                for record in session.results.values():
                    if record.get("kind") == "preview" and record.get("comparison_job_id") == job_id:
                        record["superseded"] = True
        try:
            for item in job["pool_inventory"]:
                if item.record.success:
                    item.verify()
        except Exception as exc:
            raise BackendError(f"Preview source verification failed: {exc}")
        layout = preview.layout
        if preview.assignment.assignment_id != target_result["assignment_id"]:
            raise BackendError("Preview identity changed; rerun the comparison")
        preview_dir = session.root / "previews"
        preview_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(preview_dir, 0o700)
        preview_path = preview_dir / f"{secrets.token_hex(12)}.png"
        try:
            render_print(_small_preview(preview), job["pool_inventory"], preview_path,
                         dpi=dpi, replace=False)
        except Exception as exc:
            preview_path.unlink(missing_ok=True)
            raise BackendError(f"Preview rendering failed: {exc}") from exc
        preview_id = "preview-" + secrets.token_hex(12)
        solver_metadata = _solver_metadata(
            preview.assignment, frozen["swap_iteration_limit"],
            frozen.get("matching_preset"),
            len(preview.source_ids),
        )
        frozen_handoff = self._frozen_handoff(preview, frozen, solver_metadata)
        if retouch is not None:
            frozen_handoff["render_correction"] = {"correction_method": preview.correction_method,
                                                   "correction_strength": preview.blend_strength}
        with session.lock:
            if (session.closed or job.get("pool_generation") != session.pool_generation
                    or job.get("comparison_generation") != session.comparison_generation
                    or (retouch is not None and (previous_id not in session.results
                        or session.retouch_heads.get(job_id) != previous_id))):
                preview_path.unlink(missing_ok=True)
                raise BackendError("Preview became stale while rendering")
            session.results[preview_id] = {"kind": "preview", "path": preview_path,
                                           "preview": preview, "assignment_id": preview.assignment.assignment_id,
                                           "frozen_handoff": frozen_handoff,
                                           "comparison_job_id": job_id,
                                           "pool_generation": job["pool_generation"],
                                           "comparison_generation": job["comparison_generation"],
                                           "inventory": job["pool_inventory"], "dpi": dpi,
                                           "settings": frozen}
            if retouch is not None:
                session.retouch_heads[job_id] = preview_id
            elif job_id in session.retouch_heads:
                for old_id, record in session.results.items():
                    if old_id != preview_id and record.get("comparison_job_id") == job_id:
                        record["superseded"] = True
                session.retouch_heads[job_id] = preview_id
        retained = [cell.crop.retained_fraction for cell in preview.cell_assignments]
        return {
            "preview_id": preview_id,
            "assignment_id": preview.assignment.assignment_id,
            "job_id": target_result["assignment_id"],
            "download_url": f"/api/download/{preview_id}",
            "warnings": _preview_warnings(layout, preview),
            "crop_summary": {"mean_retained_fraction": sum(retained) / len(retained),
                             "worst_retained_fraction": min(retained)},
            "dimensions": {"width": layout.output_width, "height": layout.output_height,
                           "dpi": dpi,
                           "physical_width_inches": layout.output_width / dpi,
                           "physical_height_inches": layout.output_height / dpi},
            "layout": self._layout_summary(layout, preview.assignment),
            **self._assignment_usage(preview.assignment),
            "cells": [{"source_id": cell.source_id, "crop": asdict(cell.crop),
                       "retained_fraction": cell.crop.retained_fraction}
                      for cell in preview.cell_assignments],
            "mean_assignment_error": preview.assignment.total_cost / len(layout.cells),
            "rmse": preview.assignment.rmse,
            "relative_match_score": preview.assignment.relative_match_score,
            "blend_strength": preview.blend_strength,
            "correction_strength": preview.blend_strength,
            "render_correction": {"correction_method": preview.correction_method,
                                  "correction_strength": preview.blend_strength},
            "settings": dict(frozen),
            "frozen_handoff": frozen_handoff,
            "source_crop_metadata": list(preview.source_crop_metadata),
            "solver_metadata": solver_metadata,
            "resources": asdict(estimate_render_resources(
                preview, RenderSettings(dpi=dpi), job["pool_inventory"],
            )),
        }

    def create_render_job(self, session: Session, payload: dict) -> dict:
        if session.import_job is not None and session.import_job.get("status") == "running":
            raise BackendError("Wait for the pool import to finish")
        preview_id = payload.get("preview_id")
        if preview_id not in session.results:
            raise BackendError("Preview is unknown or stale")
        preview_record = session.results[preview_id]
        if session.preview_building or preview_record.get("superseded"):
            raise BackendError("Preview is being updated or has been superseded")
        if preview_record["pool_generation"] != session.pool_generation:
            raise BackendError("Preview is stale because the pool changed")
        if preview_record["comparison_generation"] != session.comparison_generation:
            raise BackendError("Preview is stale because comparison inputs changed")
        if preview_record["kind"] != "preview":
            raise BackendError("Preview type is invalid")
        render_dpi = payload.get("dpi", 300)
        if isinstance(render_dpi, bool) or not isinstance(render_dpi, int):
            raise BackendError("DPI must be an integer")
        render_dpi = int(render_dpi)
        if render_dpi != preview_record["dpi"]:
            raise BackendError("Render DPI differs from the preview; rerun the preview")
        compression_level = payload.get("compression_level", 1)
        if (isinstance(compression_level, bool) or not isinstance(compression_level, int)
                or compression_level not in (1, 2, 3)):
            raise BackendError("PNG compression level must be 1, 2, or 3")
        try:
            for item in preview_record["inventory"]:
                if item.record.success:
                    item.verify()
        except Exception as exc:
            raise BackendError(f"Preview source verification failed: {exc}")
        if payload.get("replace") is True:
            raise BackendError("replace=True is refused")
        destination = payload.get("destination")
        if not isinstance(destination, str) or not destination.strip():
            raise BackendError("A destination path is required")
        requested_destination = Path(destination).expanduser()
        if not requested_destination.is_absolute():
            raise BackendError("Destination path must be absolute")
        dest = requested_destination.resolve(strict=False)
        if dest.exists():
            raise BackendError("Destination collision: existing files are never overwritten")
        preview_warnings = _preview_warnings(preview_record["preview"].layout,
                                             preview_record["preview"])
        if preview_warnings and (payload.get("approved_preview_id") != preview_id
                                 or payload.get("approve_warnings") is not True):
            raise BackendError("Review and approve the warnings for this preview before rendering")
        if (preview_record["preview"].layout.mismatch_requires_approval
                and payload.get("approve_grid_mismatch") is not True):
            raise BackendError("Grid aspect mismatch requires explicit approval")
        if not self.job_slots.acquire(blocking=False):
            raise BackendError("Another comparison or render job is already running")
        job_id = "render-" + secrets.token_hex(12)
        cancellation = multiprocessing.get_context("spawn").Event()
        job = {"id": job_id, "status": "running", "completed": 0, "total": 1,
             "stage": "starting", "cancellation": cancellation,
             "result": None, "error": None,
                             "preview_record": preview_record, "destination": dest,
                             "frozen_handoff": preview_record["frozen_handoff"]}
        session.jobs[job_id] = job
        thread = threading.Thread(target=self._run_render_process,
                                  args=(session, job, render_dpi, compression_level), daemon=True)
        try:
            thread.start()
        except Exception as exc:
            self.job_slots.release()
            raise BackendError(f"Could not start render worker: {exc}")
        job["thread"] = thread
        return {"job_id": job_id, "status": "running", "destination": str(dest),
            "frozen_handoff": preview_record["frozen_handoff"]}

    def _run_render_process(self, session, job, dpi: int, compression_level: int) -> None:
        queue = multiprocessing.get_context("spawn").Queue()
        process = multiprocessing.get_context("spawn").Process(
            target=_render_worker,
            args=(job["preview_record"]["preview"], job["preview_record"]["inventory"],
                job["destination"], session.root, dpi, compression_level,
                job["cancellation"], queue),
        )
        job["process"] = process
        try:
            process.start()
            cancellation_started = None
            worker_result = None
            while process.is_alive():
                process.join(timeout=0.1)
                worker_result = self._read_render_messages(queue, job, return_result=True) or worker_result
                if job["cancellation"].is_set():
                    cancellation_started = cancellation_started or time.monotonic()
                    if time.monotonic() - cancellation_started > 5:
                        process.terminate()
                        process.join(timeout=5)
                        if process.is_alive():
                            process.kill()
                            process.join(timeout=5)
                        break
            worker_result = self._read_render_messages(queue, job, return_result=True) or worker_result
            if job["cancellation"].is_set():
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["error"] = {"type": "CancelledRenderError", "message": "Print rendering cancelled"}
            elif process.exitcode != 0:
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = {"type": "SubprocessError",
                                "message": f"Render worker exited with code {process.exitcode}"}
            else:
                if not worker_result:
                    job["status"] = "failed"
                    job["stage"] = "failed"
                    job["error"] = {"type": "SubprocessError", "message": "Render worker returned no result"}
                elif worker_result["ok"]:
                    job["result"] = dict(worker_result["result"])
                    job["result"]["profile"] = worker_result.get("profile", {})
                    job["result"]["frozen_handoff"] = job["frozen_handoff"]
                    job["status"] = "complete"
                    job["stage"] = "complete"
                    job["completed"] = job["total"]
                else:
                    job["status"] = "failed"
                    job["stage"] = "failed"
                    job["error"] = worker_result["error"]
        except Exception as exc:
            job["status"] = "failed"
            job["stage"] = "failed"
            job["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            if job["cancellation"].is_set():
                self._cleanup_worker_temps(session, job["destination"])
            queue.close()
            queue.join_thread()
            self.job_slots.release()

    @staticmethod
    def _read_render_messages(queue, job: dict, return_result: bool = False):
        result = None
        while True:
            try:
                message = queue.get_nowait()
            except queue_module.Empty:
                break
            if message.get("kind") == "progress":
                progress = message["progress"]
                job["completed"] = progress["completed"]
                job["total"] = progress["total"]
                job["stage"] = progress["stage"]
            elif message.get("kind") == "result":
                result = message
        return result if return_result else None

    def _cleanup_worker_temps(self, session: Session, destination: Path) -> None:
        for directory in (session.root, destination.parent):
            if not directory.exists():
                continue
            for pattern in (".photomosaic-*", ".photomosaic-publish-*.png"):
                for path in directory.glob(pattern):
                    try:
                        if path.is_file():
                            path.unlink()
                    except OSError:
                        pass

    def publish_preview_download(self, session: Session, preview_id: str) -> tuple[Path, str]:
        record = session.results.get(preview_id)
        if record is None:
            raise BackendError("Preview is unknown or stale")
        if record.get("pool_generation") != session.pool_generation:
            raise BackendError("Preview is stale because the pool changed")
        if record.get("comparison_generation") != session.comparison_generation:
            raise BackendError("Preview is stale because comparison inputs changed")
        try:
            for item in record["inventory"]:
                if item.record.success:
                    item.verify()
        except Exception as exc:
            self.invalidate_preview(session, preview_id)
            raise BackendError(f"Preview source verification failed: {exc}")
        path = record["path"]
        if not path.is_file():
            raise BackendError("Preview file is unavailable")
        return path, "image/png"


def _render_worker(preview, inventory, destination, session_root, dpi, compression_level,
                   cancellation, queue) -> None:
    try:
        def progress(update):
            queue.put({"kind": "progress", "progress": update})
        profile = {}
        result = render_print(preview, inventory, destination, dpi=dpi,
                      settings=RenderSettings(dpi=dpi,
                                  compression_level=compression_level),
                              replace=False, session_temp_dir=session_root,
                              profile=profile, cancel_event=cancellation,
                              progress_callback=progress)
        queue.put({"kind": "result", "ok": True, "result": asdict(result), "profile": profile})
    except Exception as exc:
        queue.put({"kind": "result", "ok": False,
                   "error": {"type": type(exc).__name__, "message": str(exc)}})


class LocalAppHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalAppHandler(BaseHTTPRequestHandler):
    server_version = "PhotomosaicLocal/1"

    def log_message(self, format: str, *args) -> None:
        return

    @property
    def backend(self) -> LocalAppBackend:
        return self.server.backend

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _static(self, path: str) -> bool:
        filename = STATIC_FILES.get(path)
        if filename is None:
            return False
        content = (Path(__file__).with_name("static") / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; "
                         "script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)
        return True

    def _read_json(self) -> dict:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise BackendError("A JSON request body is required")
        try:
            length = int(length_header)
        except ValueError:
            raise BackendError("Invalid Content-Length")
        if length < 1 or length > MAX_REQUEST_BYTES:
            raise BackendError(f"Request body must be 1 to {MAX_REQUEST_BYTES} bytes")
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BackendError("Request body must be valid JSON")
        if not isinstance(payload, dict):
            raise BackendError("JSON body must be an object")
        return payload

    def _host_origin_ok(self) -> bool:
        host = self.headers.get("Host", "")
        if host.startswith("127.0.0.1:"):
            port = host.rsplit(":", 1)[1]
            if port.isdigit() and int(port) == self.server.server_port:
                host_ok = True
            else:
                host_ok = False
        elif host.startswith("localhost:"):
            port = host.rsplit(":", 1)[1]
            host_ok = port.isdigit() and int(port) == self.server.server_port
        else:
            host_ok = False
        if not host_ok:
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            return False
        if parsed.port is None or parsed.port != self.server.server_port:
            return False
        return True

    def _session(self) -> tuple[str, Session]:
        token = self.headers.get("Authorization")
        if token:
            if not token.lower().startswith("bearer "):
                raise BackendError("Authorization must use Bearer token")
            token = token[7:].strip()
        else:
            token = self.headers.get("X-Session-Token")
        return self.backend.get_session(token)

    def _schedule_shutdown_if_empty(self) -> None:
        server = self.server
        backend = self.backend

        def shutdown_if_empty() -> None:
            with backend.lock:
                if backend.sessions:
                    return
            server.shutdown()

        timer = threading.Timer(1, shutdown_if_empty)
        timer.daemon = True
        timer.start()

    def do_POST(self) -> None:
        try:
            if not self._host_origin_ok():
                self._json(403, {"error": "Loopback Host or Origin is not allowed", "type": "SecurityError"})
                return
            parsed = urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/api/session":
                session_id, result = self.backend.create_session()
                self._json(201, result)
                return
            if path == "/api/session/close":
                payload = self._read_json()
                session_id = payload.get("session_id")
                token = payload.get("token")
                if not isinstance(session_id, str) or not isinstance(token, str):
                    raise BackendError("Session id and token are required")
                if self.backend.delete_session(session_id, token):
                    self._json(200, {"status": "deleted"})
                    self._schedule_shutdown_if_empty()
                else:
                    self._json(200, {"status": "deleted"})
                return
            session_id, session = self._session()
            if path == "/api/choose-folder":
                if self._read_json():
                    raise BackendError("Folder dialog does not accept parameters")
                self._json(200, self.backend.choose_folder(session))
            elif path == "/api/choose-photos-album":
                if self._read_json():
                    raise BackendError("Photos album selection does not accept parameters")
                self._json(200, self.backend.choose_photos_album(session))
            elif path == "/api/import-photos-album":
                self._json(202, self.backend.import_photos_album(session, self._read_json()))
            elif path == "/api/authorize-folder":
                payload = self._read_json()
                self._json(200, self.backend.authorize_folder(session, payload.get("folder"),
                                                              bool(payload.get("recursive", True))))
            elif path == "/api/invalidate":
                self._read_json()
                with session.lock:
                    result = self.backend.invalidate_comparisons(session)
                self._json(200, result)
            elif path == "/api/invalidate-preview":
                payload = self._read_json()
                preview_id = payload.get("preview_id")
                if not isinstance(preview_id, str) or not preview_id:
                    raise BackendError("preview_id is required")
                with session.lock:
                    result = self.backend.invalidate_preview(session, preview_id)
                self._json(200, result)
            elif path == "/api/upload":
                payload = self._read_json()
                self._json(200, {"uploaded": self.backend.upload(session, payload.get("files", []))})
            elif path == "/api/import":
                payload = self._read_json()
                self._json(202, self.backend.import_pool(session, payload))
            elif path == "/api/source/crop":
                payload = self._read_json()
                self._json(200, self.backend.set_source_crop(session, payload))
            elif path == "/api/source/rotation":
                payload = self._read_json()
                self._json(200, self.backend.set_source_rotation(session, payload))
            elif path == "/api/compare":
                payload = self._read_json()
                self._json(202, self.backend.create_comparison_job(session, payload))
            elif path == "/api/preview":
                payload = self._read_json()
                with session.lock:
                    if session.preview_building:
                        raise BackendError("A preview is being built")
                    if any(job.get("status") == "running" for job in session.jobs.values()):
                        raise BackendError("Wait for the current comparison or render operation to finish")
                    session.preview_building = True
                try:
                    self._json(200, self.backend.create_preview(session, payload))
                finally:
                    with session.lock:
                        session.preview_building = False
            elif path == "/api/render":
                payload = self._read_json()
                with session.lock:
                    result = self.backend.create_render_job(session, payload)
                self._json(202, result)
            elif path.startswith("/api/cancel/"):
                job_id = path.rsplit("/", 1)[1]
                self._json(200, self.backend.cancel(session, job_id))
            elif path == "/api/publish":
                payload = self._read_json()
                if payload.get("replace") is True:
                    raise BackendError("replace=True is refused")
                self._json(400, {"error": "Use /api/render for publication jobs", "type": "BackendError"})
            else:
                self._json(404, {"error": "Endpoint not found", "type": "NotFound"})
        except BackendError as exc:
            self._json(400, {"error": str(exc), "type": "BackendError"})
        except (ValueError, OSError, RenderError, MemoryError) as exc:
            self._json(400, {"error": str(exc), "type": type(exc).__name__})

    def do_GET(self) -> None:
        try:
            if not self._host_origin_ok():
                self._json(403, {"error": "Loopback Host or Origin is not allowed", "type": "SecurityError"})
                return
            parsed = urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if self._static(path):
                return
            if path == "/health":
                self._json(200, {"status": "ok", "loopback": True})
                return
            session_id, session = self._session()
            if path == "/api/heartbeat":
                self._json(200, {"status": "ok"})
            elif path.startswith("/api/status/"):
                job_id = path.rsplit("/", 1)[1]
                self._json(200, self.backend.status(session, job_id))
            elif path.startswith("/api/source/"):
                source_id = path.rsplit("/", 1)[1]
                self._json(200, self.backend.source_crop_orientation(session, source_id))
            elif path.startswith("/api/thumbnail/"):
                source_id = path.rsplit("/", 1)[1]
                query = parse_qs(parsed.query)
                data = self.backend.candidate_thumbnail(
                    session, source_id,
                    query.get("tile_shape", ["auto"])[0],
                    query.get("tile_fit_mode", ["fill"])[0],
                )
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
            elif path.startswith("/api/download/"):
                result_id = path.rsplit("/", 1)[1]
                file_path, content_type = self.backend.publish_preview_download(session, result_id)
                data = file_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, no-store")
                self.send_header("Content-Disposition", "attachment; filename=photomosaic-preview.png")
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json(404, {"error": "Endpoint not found", "type": "NotFound"})
        except BackendError as exc:
            self._json(400, {"error": str(exc), "type": "BackendError"})
        except (OSError, RenderError) as exc:
            self._json(400, {"error": str(exc), "type": type(exc).__name__})

    def do_DELETE(self) -> None:
        try:
            if not self._host_origin_ok():
                self._json(403, {"error": "Loopback Host or Origin is not allowed", "type": "SecurityError"})
                return
            session_id_for_request, session = self._session()
            parsed = urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path.startswith("/api/session/"):
                session_id = path.rsplit("/", 1)[1]
                if session_id not in self.backend.sessions:
                    raise BackendError("Session is unknown or stale")
                if session_id != session_id_for_request:
                    raise BackendError("Session token cannot delete another session")
                self.backend.delete_session(session_id, session.token)
                self._json(200, {"status": "deleted"})
            else:
                self._json(404, {"error": "Endpoint not found", "type": "NotFound"})
        except BackendError as exc:
            self._json(400, {"error": str(exc), "type": "BackendError"})


def create_server(host: str = "127.0.0.1", port: int = 0,
                  storage_root: str | Path | None = None) -> tuple[LocalAppHTTPServer, LocalAppBackend]:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("The local app server may only bind to loopback")
    bind_host = "127.0.0.1" if host == "localhost" else host
    backend = LocalAppBackend(storage_root)
    server = LocalAppHTTPServer((bind_host, port), LocalAppHandler)
    server.backend = backend
    return server, backend


def run_server(host: str = "127.0.0.1", port: int = 8765,
               storage_root: str | Path | None = None) -> None:
    server, backend = create_server(host, port, storage_root)
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

    watcher_stop = threading.Event()
    parent_pid = os.getppid()

    def stop_when_idle() -> None:
        while not watcher_stop.wait(IDLE_CHECK_INTERVAL_SECONDS):
            if os.getppid() != parent_pid:
                server.shutdown()
                return
            if backend.cleanup_idle_sessions(IDLE_TIMEOUT_SECONDS):
                server.shutdown()
                return

    idle_watcher = threading.Thread(target=stop_when_idle, daemon=True)
    idle_watcher.start()
    try:
        server.serve_forever()
    finally:
        watcher_stop.set()
        server.server_close()
        backend.cleanup()
        idle_watcher.join(timeout=1)
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)


__all__ = [
    "MAX_UPLOAD_BYTES", "MAX_REQUEST_BYTES", "MAX_POOL_FILES", "MAX_SESSION_BYTES",
    "BackendError", "Session", "LocalAppBackend", "LocalAppHTTPServer", "LocalAppHandler",
    "create_server", "run_server",
]
