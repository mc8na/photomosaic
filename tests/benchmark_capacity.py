from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from photomosaic.pool import DEFAULT_PERSISTENT_CACHE_LIMIT, PrivateAnalysisCache
from photomosaic.server import LocalAppBackend


class Timer:
    def __init__(self, label: str, stages: dict) -> None:
        self.label = label
        self.stages = stages

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stages[self.label] = time.perf_counter() - self.start


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform != "darwin" else peak


class ProcessTreeMemorySampler:
    def __init__(self) -> None:
        self.root_pid = os.getpid()
        self.peak_bytes = 0
        self.samples = 0
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)

    def _sample(self) -> None:
        try:
            output = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,rss="],
                check=True, capture_output=True, text=True,
            ).stdout
            processes = {}
            for line in output.splitlines():
                fields = line.split()
                if len(fields) == 3:
                    pid, parent_pid, rss_kib = map(int, fields)
                    processes[pid] = (parent_pid, rss_kib)
            tree = {self.root_pid}
            while True:
                children = {pid for pid, (parent_pid, _) in processes.items()
                            if parent_pid in tree}
                expanded = tree | children
                if expanded == tree:
                    break
                tree = expanded
            rss_bytes = sum(processes[pid][1] * 1024 for pid in tree
                            if pid in processes)
            self.peak_bytes = max(self.peak_bytes, rss_bytes)
            self.samples += 1
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _sample_loop(self) -> None:
        while not self._stop.wait(0.5):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self._sample()
        return {"bytes": self.peak_bytes, "samples": self.samples,
                "error": self.error}


def record_memory(report: dict, sampler: ProcessTreeMemorySampler) -> None:
    report["peak_rss_bytes"] = peak_rss_bytes()
    report["peak_process_tree_rss"] = sampler.stop()


def disk_usage(path: Path) -> dict:
    usage = __import__("shutil").disk_usage(path)
    return {"total": usage.total, "used": usage.used, "free": usage.free}


def temporary_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
    except OSError:
        pass
    return total


class DiskUsageSampler:
    def __init__(self, work: Path, cache_root: Path) -> None:
        self.paths = {"temporary_work_bytes": work,
                      "persistent_cache_bytes": cache_root}
        self.peaks = {name: 0 for name in self.paths}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)

    def _sample(self) -> None:
        for name, path in self.paths.items():
            self.peaks[name] = max(self.peaks[name], directory_bytes(path))

    def _sample_loop(self) -> None:
        while not self._stop.wait(1.0):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self._sample()
        return dict(self.peaks)


def record_disk(report: dict, work: Path, cache_root: Path,
                sampler: DiskUsageSampler) -> None:
    report["disk"] = disk_usage(work)
    report["temporary_disk_bytes"] = temporary_bytes(work)
    report["persistent_cache_bytes"] = directory_bytes(cache_root)
    report["peak_disk_bytes"] = sampler.stop()


def private_safe_error(error: dict | None, source_paths: list[Path]) -> dict | None:
    if not isinstance(error, dict):
        return None
    safe = dict(error)
    message = safe.get("message")
    if isinstance(message, str):
        for source in source_paths:
            message = message.replace(str(source), "[source]")
            message = message.replace(source.name, "[source]")
        safe["message"] = message
    return safe


def profile_png_encoding(path: Path) -> dict:
    with Image.open(path) as image:
        sample_height = min(128, image.height)
        sample = np.asarray(image.crop((0, 0, image.width, sample_height)).convert("RGB"))
    measurements = []
    for strip_height in (16, 32, 64, 128):
        if strip_height > sample_height:
            continue
        for compression_level in (1, 3, 6, 9):
            compressor = zlib.compressobj(compression_level)
            compressed_bytes = 0
            started = time.perf_counter()
            for strip_start in range(0, sample_height, strip_height):
                strip_end = min(strip_start + strip_height, sample_height)
                payload = b"".join(
                    b"\x00" + sample[row].tobytes()
                    for row in range(strip_start, strip_end)
                )
                compressed_bytes += len(compressor.compress(payload))
            compressed_bytes += len(compressor.flush())
            measurements.append({
                "strip_height": strip_height,
                "compression_level": compression_level,
                "seconds": time.perf_counter() - started,
                "compressed_bytes": compressed_bytes,
            })
    baseline = next((item for item in measurements
                     if item["strip_height"] == 64 and item["compression_level"] == 6), None)
    eligible = [item for item in measurements
                if baseline is not None
                and item["compressed_bytes"] <= baseline["compressed_bytes"] * 1.10]
    recommendation = min(eligible, key=lambda item: item["seconds"]) if eligible else baseline
    return {
        "profile_kind": "sampled_zlib_not_pillow_encoder",
        "sample_rows": sample_height,
        "measurements": measurements,
        "fastest_within_10_percent_of_level_6_bytes": {
            "strip_height": recommendation["strip_height"],
            "compression_level": recommendation["compression_level"],
        } if recommendation else None,
    }


def generate_dataset(root: Path, count: int, width: int, height: int) -> list[Path]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    rng = np.random.default_rng(20261220)
    paths = []
    for index in range(count):
        path = root / f"fixture-{index:04d}.jpg"
        if path.exists():
            paths.append(path)
            continue
        y = np.arange(height, dtype=np.float32)[:, None, None]
        x = np.arange(width, dtype=np.float32)[None, :, None]
        base = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint16)
        base = base.astype(np.float32)
        x_pixels = x[0, :, 0]
        y_pixels = y[:, 0, 0]
        base[:, :, 0] += 18 * np.sin((x_pixels[None, :] / 83.0) + index * 0.011)
        base[:, :, 1] += 12 * np.sin((y_pixels[:, None] / 61.0) + index * 0.017)
        base[:, :, 2] += 9 * np.cos(((x_pixels[None, :] + y_pixels[:, None]) / 97.0) + index * 0.013)
        rgb = np.clip(base, 0, 255).astype(np.uint8)
        Image.fromarray(rgb, "RGB").save(path, format="JPEG", quality=82, optimize=False)
        paths.append(path)
    return paths


def wait_job(backend: LocalAppBackend, session_id: str, token: str, job_id: str,
             timeout: float, cancel_after_seconds: float | None = None) -> dict:
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    cancellation_requested = False
    while time.monotonic() < deadline:
        _session_id, session = backend.get_session(token)
        status = backend.status(session, job_id)
        if (not cancellation_requested and cancel_after_seconds is not None
                and time.monotonic() - started >= cancel_after_seconds
                and status["status"] == "running"):
            backend.cancel(session, job_id)
            cancellation_requested = True
            status = backend.status(session, job_id)
        if status["status"] in ("complete", "failed", "cancelled"):
            status["cancellation_requested"] = cancellation_requested
            return status
        time.sleep(0.25)
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--candidate-count", type=int, choices=(1, 3), default=3)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--import-only", action="store_true")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--target", type=Path,
                        help="target image; for real folders it is the sole candidate and is included in every subset")
    parser.add_argument("--trial-type", choices=("cold", "warm"), default="cold")
    parser.add_argument("--matching-algorithm",
                        choices=("exact", "greedy", "greedy_swaps", "sparse"),
                        default="exact")
    parser.add_argument("--source-reuse-limit",
                        choices=("one", "two", "three", "unlimited"), default="one")
    parser.add_argument("--sparse-candidate-count", type=int, default=30)
    parser.add_argument("--sparse-fallback",
                        choices=("none", "greedy_swaps"), default="none")
    parser.add_argument("--descriptor-mode", choices=("4x4", "multiscale"), default="4x4")
    parser.add_argument("--image-mode", choices=("full_color", "grayscale"), default="full_color")
    parser.add_argument("--cell-limit", type=int, default=300)
    parser.add_argument("--persistent-cache-dir", type=Path)
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--cancel-after-seconds", type=float,
                        help="request cancellation this many seconds after each job starts")
    args = parser.parse_args()
    if args.cancel_after_seconds is not None and args.cancel_after_seconds < 0:
        parser.error("--cancel-after-seconds must be non-negative")
    if args.trial_type == "warm" and args.persistent_cache_dir is None:
        parser.error("--trial-type warm requires --persistent-cache-dir")
    if args.trial_type == "warm" and args.clear_cache:
        parser.error("--trial-type warm cannot be combined with --clear-cache")
    if (args.trial_type == "cold" and args.persistent_cache_dir is not None
            and not args.clear_cache):
        parser.error("cold trials with --persistent-cache-dir require --clear-cache")

    work = Path(tempfile.mkdtemp(prefix="photomosaic-benchmark-"))
    os.chmod(work, 0o700)
    dataset = work / "dataset"
    stages = {"dataset_generation": 0.0}

    with Timer("dataset_generation", stages):
        if args.source_dir:
            source_root = args.source_dir.resolve()
            available = [p.resolve() for p in sorted(source_root.iterdir())
                         if p.is_file() and not p.name.startswith(".")]
            target = args.target.resolve() if args.target else None
            if target is not None:
                if target not in available:
                    raise RuntimeError("target must be an existing file in the source directory")
                others = [p for p in available if p != target]
                effective_count = min(args.count, len(available))
                if args.count > len(available):
                    effective_count = len(available)
                selected = others[:max(0, effective_count - 1)]
                paths = [target] + selected
            else:
                effective_count = min(args.count, len(available))
                paths = available[:effective_count]
            fingerprint = hashlib.sha256()
            for p in paths:
                fingerprint.update(p.read_bytes())
        else:
            paths = generate_dataset(dataset, args.count, args.width, args.height)

    report = {
        "benchmark_contract": {
            "photo_count": args.count,
            "candidate_count": args.candidate_count,
            "purpose": "small-pool stage checkpoint",
            "trial_type": args.trial_type,
            "final_render_requested": bool(args.final),
        },
        "started_at_epoch": time.time(),
        "trial_type": args.trial_type + "_fresh_session" if args.trial_type == "cold" else "warm_repeat_fresh_session",
        "machine": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "count_requested": args.count,
        "count_available": len(available) if args.source_dir else args.count,
        "count_used": len(paths),
        "dataset_fingerprint_sha256": hashlib.sha256(b"".join(
            p.read_bytes() for p in sorted(paths)
        )).hexdigest() if args.source_dir else None,
        "target_included": bool(args.source_dir and args.target and target in paths),
        "candidate_count_requested": args.candidate_count,
        "effective_settings_requested": {
            "matching_algorithm": args.matching_algorithm,
            "source_reuse_limit": args.source_reuse_limit,
            "sparse_candidate_count": args.sparse_candidate_count,
            "sparse_fallback": args.sparse_fallback,
            "descriptor_mode": args.descriptor_mode,
            "image_mode": args.image_mode,
            "blend": 0.0,
            "cell_limit": args.cell_limit,
        },
        "dataset_format": "real JPEG/MPO files" if args.source_dir else "synthetic JPEG fixtures",
        "dataset_dimensions": "source-native" if args.source_dir else f"{args.width}x{args.height}",
        "dataset_bytes": sum(p.stat().st_size for p in paths),
        "temporary_disk_bytes": 0,
        "stages": stages,
    }

    cache_root = (args.persistent_cache_dir.expanduser().resolve()
                  if args.persistent_cache_dir else work / "persistent-cache")
    cleared_cache = None
    if args.clear_cache:
        with PrivateAnalysisCache(
            persistent_root=cache_root,
            storage_limit=DEFAULT_PERSISTENT_CACHE_LIMIT,
        ) as cache:
            cleared_cache = cache.clear()
    report["cache_contract"] = {
        "persistent": True,
        "shared_cache_directory_supplied": args.persistent_cache_dir is not None,
        "cleared_before_trial": bool(args.clear_cache),
        "trial_cache_state": args.trial_type,
        "clear_result": cleared_cache,
    }
    started = time.perf_counter()
    memory_sampler = ProcessTreeMemorySampler()
    memory_sampler.start()
    disk_sampler = DiskUsageSampler(work, cache_root)
    disk_sampler.start()
    backend = LocalAppBackend(storage_root=work / "app", cache_root=cache_root)
    session_id, session_data = backend.create_session()
    token = session_data["token"]
    _session_id, session = backend.get_session(token)

    with Timer("import", stages):
        try:
            if args.source_dir:
                backend.authorize_folder(session, str(args.source_dir.resolve()), recursive=True)
            else:
                backend.authorize_folder(session, str(dataset.resolve()), recursive=True)
            import_job = backend.import_pool(session, {"paths": [str(p) for p in paths]})
            import_status = wait_job(backend, session_id, token, "import", args.timeout,
                                     args.cancel_after_seconds)
        except TimeoutError as exc:
            import_status = {"status": "timeout", "error": {"type": "TimeoutError", "message": str(exc)}}

    report["import_status"] = {
        "status": import_status.get("status"),
        "cancellation_requested": import_status.get("cancellation_requested", False),
        "completed": import_status.get("completed", 0),
        "total": import_status.get("total", 0),
        "usable_count": (import_status.get("result") or {}).get("usable_count"),
        "failed_count": max(
            0,
            len((import_status.get("result") or {}).get("inventory", []))
            - len([item for item in (import_status.get("result") or {}).get("inventory", [])
                   if item.get("success")]),
        ),
        "error": private_safe_error(import_status.get("error"), paths),
        "profile": (import_status.get("result") or {}).get("profile", {}),
    }
    if import_status["status"] != "complete":
        backend.cleanup()
        report["end_to_end_seconds"] = time.perf_counter() - started
        record_memory(report, memory_sampler)
        record_disk(report, work, cache_root, disk_sampler)
        report_path = work / "report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    if args.import_only:
        report["usable_count"] = len(session.pool.usable)
        backend.cleanup()
        report["end_to_end_seconds"] = time.perf_counter() - started
        record_memory(report, memory_sampler)
        record_disk(report, work, cache_root, disk_sampler)
        report_path = work / "report.json"
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report, indent=2, default=str))
        return 0

    pool = session.pool
    usable = pool.usable
    if len(usable) < args.candidate_count:
        raise RuntimeError("not enough eligible sources")

    inventory = (import_status.get("result") or {}).get("inventory", [])
    formats = sorted({item.get("format") for item in inventory if item.get("success") and item.get("format")})
    dimensions = [item.get("size") for item in inventory
                  if item.get("success") and isinstance(item.get("size"), list)
                  and len(item.get("size")) == 2]
    report["import_formats"] = formats
    if dimensions:
        widths = [int(size[0]) for size in dimensions]
        heights = [int(size[1]) for size in dimensions]
        report["source_dimensions"] = {
            "min_width": min(widths), "max_width": max(widths),
            "min_height": min(heights), "max_height": max(heights),
        }

    candidates = [pool_item for pool_item in usable
                  if args.target and Path(pool_item.path).expanduser().resolve() == args.target.resolve()] if args.target else [pool_item for pool_item in usable[:args.candidate_count]]
    candidate_ids = [__import__("photomosaic.assignment", fromlist=["source_item_id"]).source_item_id(item)
                     for item in candidates]

    with Timer("compare", stages):
        comparison = backend.create_comparison_job(session, {
            "candidate_ids": candidate_ids,
            "paper_width_inches": 24,
            "paper_height_inches": 36,
            "dpi": 300,
            "fit_mode": "fill_paper",
            "tile_shape": "auto",
            "tile_fit_mode": "fill",
            "blend": 0.0,
            "paper_follow_target": False,
            "width": 1,
            "height": 1,
            "cell_limit": args.cell_limit,
            "matching_algorithm": args.matching_algorithm,
            "source_reuse_limit": args.source_reuse_limit,
            "sparse_candidate_count": args.sparse_candidate_count,
            "sparse_fallback": args.sparse_fallback,
            "descriptor_mode": args.descriptor_mode,
            "image_mode": args.image_mode,
        })
        try:
            compare_status = wait_job(backend, session_id, token, comparison["job_id"],
                                      args.timeout, args.cancel_after_seconds)
        except TimeoutError as exc:
            compare_status = {"status": "timeout", "error": {"type": "TimeoutError", "message": str(exc)}}

    report["compare_status"] = {
        "status": compare_status.get("status"),
        "cancellation_requested": compare_status.get("cancellation_requested", False),
        "error": private_safe_error(compare_status.get("error"), paths),
    }
    if compare_status.get("result"):
        report["comparison_profile"] = {
            "descriptor_cache": compare_status["result"].get("descriptor_cache", {}),
            "source_cache": compare_status["result"].get("source_cache", {}),
            "cost_profile": compare_status["result"].get("cost_profile", {}),
        }
    report["usable_count"] = len(usable)

    if compare_status["status"] == "complete" and compare_status.get("result"):
        result_layouts = [result.get("layout", {}) for result in compare_status["result"]["results"]]
        report["grid_size"] = [
            {"columns": layout.get("columns"), "rows": layout.get("rows"),
             "cells": layout.get("used_photos")}
            for layout in result_layouts
        ]

    if compare_status["status"] == "timeout":
        backend.cleanup()
        report["end_to_end_seconds"] = time.perf_counter() - started
        record_memory(report, memory_sampler)
        record_disk(report, work, cache_root, disk_sampler)
        report_path = work / "report.json"
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report, indent=2, default=str))
        return 2

    if args.final and compare_status["status"] == "complete":
        target_id = compare_status["result"]["results"][0]["target_id"]
        with Timer("preview", stages):
            preview = backend.create_preview(session, {
                "comparison_job_id": comparison["job_id"],
                "target_id": target_id,
                "dpi": 300,
            })
        report["preview"] = {k: preview[k] for k in ("preview_id", "dimensions", "layout")}

        destination = work / "24x36-300dpi.png"
        with Timer("final_render", stages):
            render = backend.create_render_job(session, {
                "preview_id": preview["preview_id"],
                "dpi": 300,
                "destination": str(destination),
                "replace": False,
                "approved_preview_id": preview["preview_id"],
                "approve_warnings": True,
            })
            try:
                render_status = wait_job(backend, session_id, token, render["job_id"],
                                         args.timeout, args.cancel_after_seconds)
            except TimeoutError as exc:
                render_status = {"status": "timeout", "error": {"type": "TimeoutError", "message": str(exc)}}
        render_result = render_status.get("result")
        private_safe_render_result = dict(render_result) if isinstance(render_result, dict) else render_result
        if isinstance(private_safe_render_result, dict):
            private_safe_render_result.pop("destination", None)
        report["render_status"] = {
            "status": render_status.get("status"),
            "cancellation_requested": render_status.get("cancellation_requested", False),
            "result": private_safe_render_result,
            "profile": ((render_status.get("result") or {}).get("profile", {})
                        if isinstance(render_status.get("result"), dict) else {}),
            "error": private_safe_error(render_status.get("error"), paths),
        }
        if render_status["status"] == "complete" and destination.is_file():
            with Image.open(destination) as output:
                dpi = output.info.get("dpi")
                report["final_png"] = {
                    "bytes": destination.stat().st_size,
                    "width": output.width,
                    "height": output.height,
                    "dpi_info": dpi,
                    "format": output.format,
                }
                if output.width != 7200 or output.height != 10800:
                    raise AssertionError(f"unexpected PNG dimensions: {output.size}")
                if dpi is not None and not all(abs(float(value) - 300.0) < 0.01 for value in dpi):
                    raise AssertionError(f"unexpected PNG DPI: {dpi}")
            with Timer("png_parameter_profile", stages):
                report["png_parameter_profile"] = profile_png_encoding(destination)

    report["end_to_end_seconds"] = time.perf_counter() - started
    record_memory(report, memory_sampler)
    record_disk(report, work, cache_root, disk_sampler)
    report_path = work / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    backend.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
