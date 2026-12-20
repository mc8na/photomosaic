"""Loopback-only HTTP backend for the local photomosaic application."""

from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import shutil
import tempfile
import threading
import time
from urllib.parse import urlsplit

from .assignment import AssignmentSettings, build_preview_data, source_from_pool_item, source_item_id
from .cli import _preview_warnings, _small_preview
from .layout import LayoutSettings, build_layout
from .pool import ImagePool, NormalizationSettings, PoolLimits, PrivateAnalysisCache
from .renderer import RenderError, RenderSettings, estimate_render_resources, publish_png, render_print

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_REQUEST_BYTES = 140 * 1024 * 1024
MAX_POOL_FILES = 500
MAX_SESSION_BYTES = 2 * 1024 * 1024 * 1024
MAX_FOLDER_DEPTH = 8


class BackendError(ValueError):
    pass


class Session:
    def __init__(self, root: Path, token: str) -> None:
        self.token = token
        self.root = root
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.cache = PrivateAnalysisCache(session_dir=root / "cache", storage_limit=MAX_SESSION_BYTES)
        self.pool = None
        self.authorized_roots: dict[str, Path] = {}
        self.jobs: dict[str, dict] = {}
        self.results: dict[str, dict] = {}
        self.uploaded_bytes = 0
        self.pool_generation = 0
        self.import_cancellation = threading.Event()
        self.import_job: dict | None = None
        self.lock = threading.RLock()
        self.created_at = time.monotonic()
        self.last_activity = time.monotonic()

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def cleanup(self) -> None:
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
        shutil.rmtree(self.root / "cache", ignore_errors=True)
        for path in (self.root / "uploads", self.root / "previews", self.root / "renders"):
            if path.exists():
                for item in path.rglob("*"):
                    if item.is_file():
                        item.unlink()
                for item in sorted(path.rglob("*"), key=lambda value: len(value.parts), reverse=True):
                    if item.is_dir():
                        item.rmdir()
        try:
            self.root.rmdir()
        except OSError:
            pass


class LocalAppBackend:
    def __init__(self, storage_root: str | Path | None = None) -> None:
        self.storage_root = Path(storage_root) if storage_root else Path(tempfile.mkdtemp(prefix="photomosaic-app-"))
        self.storage_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.storage_root, 0o700)
        self.sessions: dict[str, Session] = {}
        self.lock = threading.RLock()
        self.job_slots = threading.BoundedSemaphore(1)

    def create_session(self) -> tuple[str, dict]:
        token = secrets.token_urlsafe(32)
        session_id = secrets.token_hex(16)
        while session_id in self.sessions:
            session_id = secrets.token_hex(16)
        root = self.storage_root / session_id
        session = Session(root, token)
        with self.lock:
            self.sessions[session_id] = session
        return session_id, {
            "session_id": session_id,
            "token": token,
            "session_root": str(root),
        }

    def get_session(self, request_token: str | None) -> tuple[str, Session]:
        if not request_token:
            raise BackendError("Session token required")
        with self.lock:
            for session_id, session in self.sessions.items():
                if secrets.compare_digest(session.token, request_token):
                    session.touch()
                    return session_id, session
        raise BackendError("Invalid or expired session token")

    def cleanup(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for session in sessions:
            session.cleanup()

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
            candidates = base.iterdir()
        else:
            candidates = []
            for directory, dirnames, filenames in os.walk(base, followlinks=False):
                directory_path = Path(directory)
                depth = len(directory_path.relative_to(base).parts)
                dirnames[:] = [name for name in dirnames
                               if depth < MAX_FOLDER_DEPTH
                               and not (directory_path / name).is_symlink()]
                for name in filenames:
                    candidates.append(directory_path / name)
        file_count = 0
        for candidate in candidates:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            file_count += 1
            if file_count > MAX_POOL_FILES:
                raise BackendError(f"Folder import exceeds {MAX_POOL_FILES}-file limit")
            if len(files) >= MAX_POOL_FILES:
                break
            if candidate.is_symlink() or not candidate.is_file():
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
            raise BackendError("Uploads must contain one to 500 files")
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
                saved.append(str(destination))
            return [{"path": path} for path in saved]
        except Exception:
            for destination, content in staged:
                try:
                    if destination.exists():
                        destination.unlink()
                        session.uploaded_bytes = max(0, session.uploaded_bytes - len(content))
                except (FileNotFoundError, OSError):
                    pass
            raise

    @staticmethod
    def _session_storage_bytes(session: Session) -> int:
        total = 0
        for item in session.root.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
        return total

    def import_pool(self, session: Session, payload: dict) -> dict:
        paths_payload = payload.get("paths", [])
        uploaded_payload = payload.get("uploaded_paths", [])
        if not isinstance(paths_payload, list) or not isinstance(uploaded_payload, list):
            raise BackendError("paths and uploaded_paths must be arrays")
        include_duplicates = bool(payload.get("include_duplicates", False))
        approved_fallback = bool(payload.get("approve_color_fallback", False))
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
        pool = self._pool(session, include_duplicates, approved_fallback)
        session.import_cancellation = threading.Event()
        session.import_job = {"status": "running", "cancellation": session.import_cancellation,
                              "completed": 0, "total": len(paths)}
        pool.import_files(paths, include_duplicates=include_duplicates,
                          cancel_event=session.import_cancellation)
        if session.import_cancellation.is_set():
            session.import_job["status"] = "cancelled"
            session.import_job["cancelled"] = True
            raise BackendError("Pool import cancelled")
        pool.verify_sources()
        session.import_job["status"] = "complete"
        session.pool = pool
        session.pool_generation += 1
        inventory = []
        for item in pool.inventory:
            record = item.record
            inventory.append({
                "path": record.path,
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
                "error": asdict(record.error) if record.error else None,
            })
        return {"status": "complete", "usable_count": len(pool.usable), "inventory": inventory}

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.resolve(strict=False).relative_to(root.resolve(strict=False))
            return True
        except ValueError:
            return False

    def create_comparison_job(self, session: Session, payload: dict) -> dict:
        if session.pool is None:
            raise BackendError("Import a pool before comparison")
        candidates = payload.get("candidate_ids")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            raise BackendError("Select between one and three target candidates")
        if len(set(candidates)) != len(candidates):
            raise BackendError("Each target candidate must be selected only once")
        width = payload.get("width")
        height = payload.get("height")
        if isinstance(width, bool) or isinstance(height, bool):
            raise BackendError("Width and height must be integers")
        if not isinstance(width, int) or not isinstance(height, int):
            raise BackendError("Width and height must be integers")
        try:
            tile_shape = payload.get("tile_shape", "auto")
            blend = payload.get("blend", 0.0)
            cell_limit = payload.get("cell_limit")
            layout_settings = LayoutSettings(tile_shape=tile_shape, cell_limit=cell_limit)
            assignment_settings = AssignmentSettings(blend_strength=float(blend))
        except (TypeError, ValueError) as exc:
            raise BackendError(str(exc))
        items_by_id = {source_item_id(item): item for item in session.pool.usable}
        missing = [candidate for candidate in candidates if candidate not in items_by_id]
        if missing:
            raise BackendError("Every candidate must be an imported, included source")
        sources = tuple(sorted((source_from_pool_item(item) for item in session.pool.usable),
                               key=lambda source: source.source_id))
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
        job = {"id": job_id, "status": "running", "completed": 0,
               "total": len(candidates), "cancellation": cancellation,
               "created_at": time.monotonic(), "result": None, "error": None,
               "pool_generation": session.pool_generation, "sources": sources,
               "targets": targets, "pool_inventory": pool_inventory,
               "settings": {"width": width, "height": height, "tile_shape": tile_shape,
                            "blend": float(blend), "cell_limit": cell_limit,
                            "layout_settings": asdict(layout_settings),
                            "assignment_settings": asdict(assignment_settings)},
               "pool_source_ids": [source.source_id for source in sources]}
        session.jobs[job_id] = job
        thread = threading.Thread(target=self._run_comparison,
                                  args=(session, job, sources, items_by_id, candidates,
                                        width, height, layout_settings, assignment_settings),
                                  daemon=True)
        try:
            thread.start()
        except Exception as exc:
            self.job_slots.release()
            raise BackendError(f"Could not start comparison worker: {exc}")
        job["thread"] = thread
        return {"job_id": job_id, "status": "running"}

    def _run_comparison(self, session, job, sources, items_by_id, candidates,
                        width, height, layout_settings, assignment_settings) -> None:
        results = []
        cancel = job["cancellation"]
        try:
            for candidate_id in sorted(candidates):
                if cancel.is_set():
                    break
                item = items_by_id[candidate_id]
                target = source_from_pool_item(item)
                layout = build_layout(target.rgb,
                                      [(source.rgb.shape[1], source.rgb.shape[0]) for source in sources],
                                      width, height, settings=layout_settings)
                preview = build_preview_data(layout, target.source_id, target.rgb, sources,
                                             assignment_settings, cancel_event=cancel)
                assignment = preview.assignment
                results.append({
                    "target_id": target.source_id,
                    "assignment_id": assignment.assignment_id,
                    "mean_assignment_error": assignment.total_cost / len(layout.cells),
                    "rmse": assignment.rmse,
                    "relative_match_score": assignment.relative_match_score,
                    "relaxed_rmse_diagnostic": assignment.relaxed_rmse,
                    "relaxed_score_diagnostic": assignment.relaxed_relative_match_score,
                    "score_version": assignment.score_version,
                    "cost_version": assignment.cost_version,
                    "layout": self._layout_summary(layout),
                    "eligible_source_ids": [source.source_id for source in sources],
                })
                job["completed"] = len(results)
                session.pool.release_full_resolution()
            results.sort(key=lambda value: (value["mean_assignment_error"], value["target_id"]))
            complete = len(results) == len(candidates)
            job["result"] = {
                "status": "complete" if complete else "cancelled",
                "candidate_count": len(candidates),
                "completed_candidates": len(results),
                "pool_source_ids": [source.source_id for source in sources],
                "results": results,
                "rmse_warning_threshold": None,
                "rmse_warning_state": "unconfigured",
            }
            job["status"] = "cancelled" if cancel.is_set() else "complete"
        except Exception as exc:
            if cancel.is_set():
                job["error"] = {"type": "CancelledRenderError", "message": "Comparison cancelled"}
                job["status"] = "cancelled"
            else:
                job["error"] = {"type": type(exc).__name__, "message": str(exc)}
                job["status"] = "failed"
        finally:
            self.job_slots.release()

    def status(self, session: Session, job_id: str) -> dict:
        if job_id == "import":
            job = session.import_job
            if job is None:
                raise BackendError("Job is unknown or stale")
            return {"job_id": "import", "status": job["status"], "completed": job.get("completed", 0),
                    "total": job.get("total", 0), "result": None, "error": None}
        job = session.jobs.get(job_id)
        if job is None:
            raise BackendError("Job is unknown or stale")
        return {"job_id": job_id, "status": job["status"],
                "completed": job["completed"], "total": job["total"],
                "result": job["result"], "error": job["error"]}

    def cancel(self, session: Session, job_id: str) -> dict:
        if job_id == "import":
            if session.import_job is None:
                raise BackendError("Job is unknown or stale")
            session.import_cancellation.set()
            session.import_job["status"] = "cancelled"
            session.import_job["cancelled"] = True
            return {"job_id": "import", "status": "cancelled", "cancelled": True}
        job = session.jobs.get(job_id)
        if job is None:
            raise BackendError("Job is unknown or stale")
        if job["status"] in ("complete", "failed"):
            return {"job_id": job_id, "status": job["status"], "cancelled": False}
        job["cancellation"].set()
        process = job.get("process")
        if process is not None and process.is_alive():
            process.terminate()
        thread = job.get("thread")
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        job["status"] = "cancelled"
        return {"job_id": job_id, "status": "cancelled", "cancelled": True}

    @staticmethod
    def _layout_summary(layout) -> dict:
        return {
            "width": layout.output_width,
            "height": layout.output_height,
            "columns": layout.grid.columns,
            "rows": layout.grid.rows,
            "tile_shape": layout.shape.shape.value,
            "actual_cell_aspect": layout.grid.average_cell_aspect,
            "relative_aspect_error": layout.grid.relative_aspect_error,
            "mismatch_requires_approval": layout.mismatch_requires_approval,
            "target_crop": asdict(layout.target_crop),
        }

    def create_preview(self, session: Session, payload: dict) -> dict:
        job_id = payload.get("comparison_job_id")
        job = session.jobs.get(job_id)
        if job is None or job["status"] != "complete" or job["result"] is None:
            raise BackendError("Comparison job is unknown, stale, or not complete")
        if job.get("pool_generation") != session.pool_generation:
            raise BackendError("Comparison pool is stale; rerun the comparison")
        target_id = payload.get("target_id")
        target_result = next((item for item in job["result"]["results"] if item["target_id"] == target_id), None)
        if target_result is None:
            raise BackendError("Target is not an approved candidate from this comparison")
        width = payload.get("width")
        height = payload.get("height")
        tile_shape = payload.get("tile_shape", "auto")
        blend = float(payload.get("blend", 0.0))
        cell_limit = payload.get("cell_limit")
        frozen = job["settings"]
        if (width != frozen["width"] or height != frozen["height"]
                or tile_shape != frozen["tile_shape"]
                or blend != frozen["blend"]
                or cell_limit != frozen["cell_limit"]):
            raise BackendError("Preview settings differ from the comparison job")
        layout_settings = LayoutSettings(tile_shape=tile_shape, cell_limit=cell_limit)
        assignment_settings = AssignmentSettings(blend_strength=blend)
        sources = job["sources"]
        try:
            for item in job["pool_inventory"]:
                item.verify()
        except Exception as exc:
            raise BackendError(f"Preview source verification failed: {exc}")
        target = job["targets"][target_id]
        layout = build_layout(target.rgb,
                              [(source.rgb.shape[1], source.rgb.shape[0]) for source in sources],
                              width, height, settings=layout_settings)
        preview = build_preview_data(layout, target.source_id, target.rgb, sources, assignment_settings)
        if preview.assignment.assignment_id != target_result["assignment_id"]:
            raise BackendError("Preview identity changed; rerun the comparison")
        preview_dir = session.root / "previews"
        preview_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(preview_dir, 0o700)
        preview_path = preview_dir / f"{secrets.token_hex(12)}.png"
        dpi = payload.get("dpi", 300)
        if isinstance(dpi, bool) or not isinstance(dpi, int):
            raise BackendError("DPI must be an integer")
        dpi = int(dpi)
        rendered = render_print(_small_preview(preview), job["pool_inventory"], preview_path,
                                dpi=dpi, replace=False)
        preview_id = "preview-" + secrets.token_hex(12)
        session.results[preview_id] = {"kind": "preview", "path": preview_path,
                                       "preview": preview, "assignment_id": preview.assignment.assignment_id,
                                       "comparison_job_id": job_id,
                                       "pool_generation": job["pool_generation"],
                                       "inventory": job["pool_inventory"], "dpi": dpi,
                                       "settings": frozen}
        session.pool.release_full_resolution()
        retained = [cell.crop.retained_fraction for cell in preview.cell_assignments]
        return {
            "preview_id": preview_id,
            "assignment_id": preview.assignment.assignment_id,
            "job_id": target_result["assignment_id"],
            "download_url": f"/api/download/{preview_id}",
            "warnings": _preview_warnings(layout, preview),
            "crop_summary": {"mean_retained_fraction": sum(retained) / len(retained),
                             "worst_retained_fraction": min(retained)},
            "resources": asdict(estimate_render_resources(preview,
                                                          RenderSettings(dpi=int(payload.get("dpi", 300))))),
        }

    def create_render_job(self, session: Session, payload: dict) -> dict:
        preview_id = payload.get("preview_id")
        if preview_id not in session.results:
            raise BackendError("Preview is unknown or stale")
        preview_record = session.results[preview_id]
        if preview_record["pool_generation"] != session.pool_generation:
            raise BackendError("Preview is stale because the pool changed")
        if preview_record["kind"] != "preview":
            raise BackendError("Preview type is invalid")
        render_dpi = payload.get("dpi", 300)
        if isinstance(render_dpi, bool) or not isinstance(render_dpi, int):
            raise BackendError("DPI must be an integer")
        render_dpi = int(render_dpi)
        if render_dpi != preview_record["dpi"]:
            raise BackendError("Render DPI differs from the preview; rerun the preview")
        try:
            for item in preview_record["inventory"]:
                item.verify()
        except Exception as exc:
            raise BackendError(f"Preview source verification failed: {exc}")
        if payload.get("replace") is True:
            raise BackendError("replace=True is refused")
        destination = payload.get("destination")
        if not isinstance(destination, str) or not destination.strip():
            raise BackendError("A destination path is required")
        dest = Path(destination).expanduser().resolve(strict=False)
        if dest.exists():
            raise BackendError("Destination collision: existing files are never overwritten")
        if not self.job_slots.acquire(blocking=False):
            raise BackendError("Another comparison or render job is already running")
        job_id = "render-" + secrets.token_hex(12)
        cancellation = multiprocessing.get_context("spawn").Event()
        job = {"id": job_id, "status": "running", "completed": 0, "total": 1,
               "cancellation": cancellation, "result": None, "error": None,
               "preview_record": preview_record, "destination": dest}
        session.jobs[job_id] = job
        thread = threading.Thread(target=self._run_render_process,
                                  args=(session, job, render_dpi), daemon=True)
        try:
            thread.start()
        except Exception as exc:
            self.job_slots.release()
            raise BackendError(f"Could not start render worker: {exc}")
        job["thread"] = thread
        return {"job_id": job_id, "status": "running", "destination": str(dest)}

    def _run_render_process(self, session, job, dpi: int) -> None:
        queue = multiprocessing.get_context("spawn").Queue()
        process = multiprocessing.get_context("spawn").Process(
            target=_render_worker,
            args=(job["preview_record"]["preview"], job["preview_record"]["inventory"],
                  job["destination"], session.root, dpi, job["cancellation"], queue),
        )
        job["process"] = process
        try:
            process.start()
            process.join(timeout=15)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
            if job["cancellation"].is_set():
                job["status"] = "cancelled"
                job["error"] = {"type": "CancelledRenderError", "message": "Print rendering cancelled"}
            elif process.exitcode != 0:
                job["status"] = "failed"
                job["error"] = {"type": "SubprocessError",
                                "message": f"Render worker exited with code {process.exitcode}"}
            else:
                try:
                    worker_result = queue.get(timeout=5)
                except Exception:
                    worker_result = None
                if not worker_result:
                    job["status"] = "failed"
                    job["error"] = {"type": "SubprocessError", "message": "Render worker returned no result"}
                elif worker_result["ok"]:
                    job["result"] = worker_result["result"]
                    job["status"] = "complete"
                    job["completed"] = 1
                else:
                    job["status"] = "failed"
                    job["error"] = worker_result["error"]
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            if job["cancellation"].is_set():
                self._cleanup_worker_temps(session, job["destination"])
            queue.close()
            queue.join_thread()
            self.job_slots.release()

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
        path = record["path"]
        if not path.is_file():
            raise BackendError("Preview file is unavailable")
        return path, "image/png"


def _render_worker(preview, inventory, destination, session_root, dpi,
                   cancellation, queue) -> None:
    try:
        result = render_print(preview, inventory, destination, dpi=dpi,
                              replace=False, session_temp_dir=session_root,
                              cancel_event=cancellation)
        queue.put({"ok": True, "result": asdict(result)})
    except Exception as exc:
        queue.put({"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}})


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
        self.end_headers()
        self.wfile.write(data)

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
            session_id, session = self._session()
            if path == "/api/authorize-folder":
                payload = self._read_json()
                self._json(200, self.backend.authorize_folder(session, payload.get("folder"),
                                                              bool(payload.get("recursive", True))))
            elif path == "/api/upload":
                payload = self._read_json()
                self._json(200, {"uploaded": self.backend.upload(session, payload.get("files", []))})
            elif path == "/api/import":
                payload = self._read_json()
                self._json(200, self.backend.import_pool(session, payload))
            elif path == "/api/compare":
                payload = self._read_json()
                self._json(202, self.backend.create_comparison_job(session, payload))
            elif path == "/api/preview":
                payload = self._read_json()
                self._json(200, self.backend.create_preview(session, payload))
            elif path == "/api/render":
                payload = self._read_json()
                self._json(202, self.backend.create_render_job(session, payload))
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
            if path == "/health":
                self._json(200, {"status": "ok", "loopback": True})
                return
            session_id, session = self._session()
            if path.startswith("/api/status/"):
                job_id = path.rsplit("/", 1)[1]
                self._json(200, self.backend.status(session, job_id))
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
                stored = session
                with self.backend.lock:
                    stored = self.backend.sessions.pop(session_id, None)
                if stored is None:
                    raise BackendError("Session is unknown or stale")
                stored.cleanup()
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
    try:
        server.serve_forever()
    finally:
        server.server_close()
        backend.cleanup()


__all__ = [
    "MAX_UPLOAD_BYTES", "MAX_REQUEST_BYTES", "MAX_POOL_FILES", "MAX_SESSION_BYTES",
    "BackendError", "Session", "LocalAppBackend", "LocalAppHTTPServer", "LocalAppHandler",
    "create_server", "run_server",
]
