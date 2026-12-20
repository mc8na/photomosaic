from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from photomosaic.server import (
    LocalAppBackend,
    PHOTOS_ALBUM_ITEMS,
    PHOTOS_EXPORT_ITEM,
)

ALBUM_NAME = "Photomosaic"
ALBUM_ID = "8C48D5DC-E198-4598-A9E8-0116D9701483/L0/040"


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform != "darwin" else value


def wait_job(backend: LocalAppBackend, token: str, job_id: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _, session = backend.get_session(token)
        status = backend.status(session, job_id)
        if status["status"] in ("complete", "failed", "cancelled"):
            return status
        time.sleep(0.25)
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def disk_bytes(path: Path) -> dict:
    usage = shutil.disk_usage(path)
    private_bytes = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return {"private_bytes": private_bytes, "free_bytes": usage.free, "total_bytes": usage.total}


def image_facts(paths: list[Path]) -> dict:
    dimensions = []
    formats = {}
    bytes_by_format = {}
    for path in paths:
        size = path.stat().st_size
        try:
            with Image.open(path) as image:
                dimensions.append([image.width, image.height])
                fmt = image.format or "unknown"
                formats[fmt] = formats.get(fmt, 0) + 1
                bytes_by_format[fmt] = bytes_by_format.get(fmt, 0) + size
        except Exception:
            continue
    return {
        "formats": formats,
        "format_bytes": bytes_by_format,
        "min_width": min((value[0] for value in dimensions), default=0),
        "max_width": max((value[0] for value in dimensions), default=0),
        "min_height": min((value[1] for value in dimensions), default=0),
        "max_height": max((value[1] for value in dimensions), default=0),
        "sample_count": len(dimensions),
    }


def prepare_subsets(export_dir: Path, work: Path) -> dict[int, list[Path]]:
    usable = sorted(path for path in export_dir.iterdir() if path.is_file() and not path.is_symlink())
    subsets = {}
    for count in (10, 50, 100):
        subset_dir = work / "subsets" / str(count)
        subset_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        subset = []
        rng = np.random.default_rng(20261220)
        order = rng.permutation(len(usable))[:count]
        for index, source_index in enumerate(sorted(order.tolist())):
            source = usable[source_index]
            destination = subset_dir / f"photo-{index:03d}{source.suffix.lower()}"
            if not destination.exists():
                shutil.copy2(source, destination)
            subset.append(destination)
        subsets[count] = subset
    return subsets


def run_trial(backend: LocalAppBackend, paths: list[Path], count: int,
              trial: str, work: Path, timeout: float, final: bool) -> dict:
    stages = {}
    started = time.perf_counter()
    session_id, session_data = backend.create_session()
    token = session_data["token"]
    _, session = backend.get_session(token)

    common = {
        "trial": trial,
        "count_requested": count,
        "source_facts": image_facts(paths),
    }

    stage_start = time.perf_counter()
    backend.authorize_folder(session, str(paths[0].parent.resolve()), recursive=False)
    import_result = backend.import_pool(session, {"paths": [str(path.resolve()) for path in paths]})
    import_status = wait_job(backend, token, "import", timeout)
    stages["import"] = time.perf_counter() - stage_start

    common["import"] = {
        "status": import_status["status"],
        "completed": import_status.get("completed", 0),
        "total": import_status.get("total", 0),
        "usable_count": (import_status.get("result") or {}).get("usable_count"),
        "error": import_status.get("error"),
    }
    if import_status["status"] != "complete":
        common["stages"] = stages
        common["end_to_end"] = time.perf_counter() - started
        common["peak_rss_bytes"] = peak_rss_bytes()
        common["disk"] = disk_bytes(work)
        return common

    usable = session.pool.usable
    if len(usable) < 3:
        common["failed"] = "fewer than three eligible sources"
        return common

    candidate_items = usable[:3]
    candidate_ids = [__import__("photomosaic.assignment", fromlist=["source_item_id"]).source_item_id(item)
                     for item in candidate_items]

    stage_start = time.perf_counter()
    comparison = backend.create_comparison_job(session, {
        "candidate_ids": candidate_ids,
        "paper_width_inches": 24,
        "paper_height_inches": 36,
        "dpi": 300,
        "fit_mode": "fill_paper",
        "tile_shape": "auto",
        "tile_fit_mode": "fill",
        "blend": 0.0,
        "paper_follow_target": True,
        "width": 1,
        "height": 1,
    })
    compare_status = wait_job(backend, token, comparison["job_id"], timeout)
    stages["compare"] = time.perf_counter() - stage_start

    common["compare"] = {
        "status": compare_status["status"],
        "completed": compare_status.get("completed", 0),
        "total": compare_status.get("total", 0),
        "error": compare_status.get("error"),
    }
    if compare_status["status"] == "complete" and compare_status.get("result"):
        result = compare_status["result"]
        grid_results = result["results"]
        common["grid"] = grid_results[0]["layout"]

        stage_start = time.perf_counter()
        target_id = grid_results[0]["target_id"]
        preview = backend.create_preview(session, {
            "comparison_job_id": comparison["job_id"],
            "target_id": target_id,
            "dpi": 300,
        })
        stages["preview"] = time.perf_counter() - stage_start
        common["preview"] = {
            "dimensions": preview["dimensions"],
            "layout": preview["layout"],
        }

        if final:
            destination = work / "final" / f"{count}-{trial}.png"
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            stage_start = time.perf_counter()
            render = backend.create_render_job(session, {
                "preview_id": preview["preview_id"],
                "dpi": 300,
                "destination": str(destination),
                "replace": False,
                "approved_preview_id": preview["preview_id"],
                "approve_warnings": True,
                "approve_grid_mismatch": True,
            })
            render_status = wait_job(backend, token, render["job_id"], timeout)
            stages["final_render"] = time.perf_counter() - stage_start
            common["render"] = {"status": render_status["status"], "error": render_status.get("error")}

            if render_status["status"] == "complete" and destination.is_file():
                with Image.open(destination) as image:
                    dpi = image.info.get("dpi")
                    common["final_png"] = {
                        "width": image.width,
                        "height": image.height,
                        "dpi_info": dpi,
                        "format": image.format,
                        "bytes": destination.stat().st_size,
                    }
                    if image.width != 7200 or image.height != 10800:
                        common["render"]["dimension_error"] = [image.width, image.height]

    common["stages"] = stages
    common["end_to_end"] = time.perf_counter() - started
    common["peak_rss_bytes"] = peak_rss_bytes()
    common["disk"] = disk_bytes(work)
    backend.cleanup()
    return common


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--no-final", action="store_true")
    parser.add_argument("--counts", nargs="+", type=int, choices=(10, 50, 100), default=(10, 50, 100))
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="photomosaic-photos-benchmark-"))
    os.chmod(work, 0o700)
    report = {
        "machine": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "album_name": ALBUM_NAME,
        "album_expected_count": 100,
        "trial_definition": {
            "cold": "fresh backend session; album export and subset copies completed outside timing; private cache is fresh",
            "warm": "fresh backend session after the cold OS/disk/Python run; private analysis cache is fresh, but OS/Python/disk caches may be warm",
        },
        "trials": [],
    }

    backend = LocalAppBackend(storage_root=work / "photos")

    album_event = threading.Event()
    album_result = backend._run_cancellable(
        ["/usr/bin/osascript", "-e", PHOTOS_ALBUM_ITEMS, ALBUM_ID],
        album_event,
        timeout=300,
    )
    asset_ids = album_result.stdout.splitlines() if album_result.returncode == 0 else []
    report["album_export"] = {
        "status": "complete" if album_result.returncode == 0 else "failed",
        "total_reported": len(asset_ids),
    }

    if album_result.returncode != 0 or len(asset_ids) != 100:
        report["export_error"] = "Photomosaic album did not return exactly 100 asset IDs"
        report_path = work / "report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    counts = tuple(dict.fromkeys(args.counts))
    subsets = {}
    export_seconds = {}
    export_failures = {}

    for count in counts:
        export_dir = work / "exported" / str(count)
        export_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        exported_paths = []
        failures = []
        export_start = time.perf_counter()
        for index, asset_id in enumerate(asset_ids[:count], 1):
            item_dir = export_dir / str(index)
            item_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            export_event = threading.Event()
            try:
                export_result = backend._run_cancellable(
                    ["/usr/bin/osascript", "-e", PHOTOS_EXPORT_ITEM,
                     asset_id, str(item_dir), str(100 * 1024 * 1024)],
                    export_event,
                    timeout=300,
                )
                files = [path for path in item_dir.iterdir()
                         if path.is_file() and not path.is_symlink()
                         and path.suffix.lower() not in (".mov", ".mp4", ".m4v")]
                if export_result.returncode != 0 or export_result.stdout.removesuffix("\n") != "OK" or len(files) != 1:
                    failures.append(index)
                    continue
                source = files[0]
                destination = export_dir / f"photo-{len(exported_paths):03d}{source.suffix.lower()}"
                shutil.copy2(source, destination)
                exported_paths.append(destination)
            except Exception as exc:
                failures.append(index)
        export_seconds[str(count)] = time.perf_counter() - export_start
        export_failures[str(count)] = len(failures)
        subsets[count] = exported_paths

    report["album_export"].update({
        "export_seconds_by_count": export_seconds,
        "export_failures_by_count": export_failures,
        "usable_count_by_count": {str(count): len(subsets[count]) for count in counts},
    })

    for count in counts:
        if len(subsets[count]) != count:
            report["export_error"] = f"expected {count} usable exported photos, got {len(subsets[count])}"
            report_path = work / "report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 2

    report["subset_counts"] = {str(count): len(paths) for count, paths in subsets.items()}

    report_path = work / "report.json"
    for count in counts:
        for trial_name in ("cold", "warm"):
            try:
                trial = run_trial(LocalAppBackend(storage_root=work / f"{trial_name}-{count}"),
                                  subsets[count], count, trial_name, work, args.timeout,
                                  not args.no_final)
            except TimeoutError as exc:
                trial = {
                    "trial": trial_name,
                    "count_requested": count,
                    "status": "timeout",
                    "error": str(exc),
                    "stages": {},
                }
            except Exception as exc:
                trial = {
                    "trial": trial_name,
                    "count_requested": count,
                    "status": "failed",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                    "stages": {},
                }
            report["trials"].append(trial)
            report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(json.dumps(trial, indent=2, default=str))

    report_path = work / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    backend.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
