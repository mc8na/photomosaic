"""T7 command-line workflow over the existing image and mosaic contracts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import threading

from .assignment import (
    AssignmentSettings,
    MAX_OKLAB_CANDIDATE_WINDOW,
    MAX_RANKED_CANDIDATE_WINDOW,
    build_preview_data_from_items,
    source_from_pool_item,
    source_item_id,
)
from .images import ImageError
from .layout import LayoutSettings, PixelCell, build_layout, partition_axis, source_reuse_capacity
from .pool import (
    DEFAULT_PERSISTENT_CACHE_LIMIT,
    ImagePool,
    NormalizationSettings,
    PrivateAnalysisCache,
    default_persistent_cache_dir,
)
from .renderer import RenderError, RenderSettings, estimate_render_resources, render_print

PROVISIONAL_RMSE_WARNING_THRESHOLD = 20.0


def _rmse_warning_for(rmse: float) -> bool:
    return float(rmse) >= PROVISIONAL_RMSE_WARNING_THRESHOLD


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="photomosaic")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--storage-root")
    commands.add_parser("clear-cache")
    for name in ("import", "score", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--include-duplicates", action="store_true")
        command.add_argument("--approve-color-fallback", action="store_true")
        if name != "import":
            command.add_argument("--width", type=int, required=True, help="output width in pixels")
            command.add_argument("--height", type=int, required=True, help="output height in pixels")
            command.add_argument("--tile-shape", choices=("auto", "square", "3:2", "2:3", "3:4", "4:3"), default="auto")
            command.add_argument("--tile-fit", choices=("fill", "pad"), default="fill",
                                 help="fill tiles by rotating/cropping, or pad by rotating/padding")
            command.add_argument("--cell-limit", type=int)
            command.add_argument("--blend", type=float, default=0.0, help="linear-light blend strength from 0 to 0.5")
            command.add_argument("--matching-algorithm", choices=("exact", "greedy", "greedy_swaps", "sparse", "ranked_grayscale", "mean_oklab_pca"),
                                 default="exact", help="matching solver; ranked_grayscale and mean_oklab_pca are rank heuristics (default: exact)")
            command.add_argument("--source-reuse-limit", choices=("one", "two", "three", "unlimited"),
                                 default="one", help="maximum reuse of a source image")
            command.add_argument("--swap-iteration-limit", type=int, default=100,
                                 help="maximum greedy-swap iterations")
            command.add_argument("--sparse-candidate-count", type=int, default=20,
                                 help="coarse candidates retained per cell in sparse mode")
            command.add_argument("--sparse-fallback", choices=("none", "greedy_swaps"),
                                 default="greedy_swaps", help="sparse retained-edge fallback policy")
            command.add_argument("--ranked-candidate-window", type=int, default=32,
                                 help="ranked grayscale candidates per cell (default: 32, maximum: 256)")
            command.add_argument("--oklab-candidate-window", type=int, default=32,
                                 help="OKLab rank candidates per cell (default: 32, maximum: 256)")
            command.add_argument("--descriptor-mode", choices=("4x4", "multiscale"),
                                 default="4x4", help="source and target descriptor mode")
            command.add_argument("--image-mode", choices=("full_color", "grayscale"),
                                 default="full_color", help="matching image color mode")
            command.add_argument("--correction-scope", choices=("matching", "render_only"),
                                 default="matching", help="apply correction during matching or only when rendering")
            if name == "score":
                command.add_argument("--exclude-target", action="store_true")
        if name == "score":
            command.add_argument("--target", required=True, help="path to an included source")
            command.add_argument("--preview", help="new preview PNG path")
            command.add_argument("--output", help="new print PNG path")
            command.add_argument("--dpi", type=int, default=300)
            command.add_argument("--compression-level", type=int, choices=(1, 2, 3), default=1)
            command.add_argument("--approve-grid-mismatch", action="store_true")
            command.add_argument("--expected-job-id", help="job ID approved after reviewing the preview")
            command.add_argument("--export-without-review", action="store_true",
                                 help="export without reviewing a prior preview (requires --output)")
        if name == "compare":
            command.add_argument("--candidate", action="append", required=True,
                                 help="explicit target candidate path; repeat once or twice")
            command.add_argument("--target", help="candidate selected for preview or render")
            command.add_argument("--preview", help="new preview PNG path")
            command.add_argument("--output", help="new print PNG path")
            command.add_argument("--dpi", type=int, default=300)
            command.add_argument("--compression-level", type=int, choices=(1, 2, 3), default=1)
            command.add_argument("--approve-grid-mismatch", action="store_true")
            command.add_argument("--expected-job-id", help="job ID approved after reviewing the preview")
            command.add_argument("--export-without-review", action="store_true",
                                 help="export without reviewing a prior preview (requires --output)")
        command.add_argument("files", nargs="+", help="source image paths")
    return parser


def _inventory(items):
    result = []
    for item in items:
        record = item.record
        result.append({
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
    return result


def _layout_summary(layout):
    return {
        "width": layout.output_width, "height": layout.output_height,
        "columns": layout.grid.columns, "rows": layout.grid.rows,
        "tile_shape": layout.shape.shape.value,
        "tile_fit_mode": layout.tile_fit_mode,
        "eligible_photos": layout.eligible_target_count,
        "used_photos": layout.grid.cell_count,
        "actual_cell_aspect": layout.grid.average_cell_aspect,
        "relative_aspect_error": layout.grid.relative_aspect_error,
        "perfectly_fitted": layout.grid.perfectly_fitted,
        "mismatch_requires_approval": layout.mismatch_requires_approval,
        "target_crop": asdict(layout.target_crop),
        "target_retained_fraction": layout.target_crop.retained_fraction,
        "output_warning_requires_resource_review": layout.output_warning_requires_resource_review,
    }


def _assignment_summary(assignment, source_count=None):
    return {
        "assignment_id": assignment.assignment_id,
        "target_id": assignment.target_id,
        "mean_assignment_error": assignment.total_cost / len(assignment.cell_assignments),
        "relative_match_score": assignment.relative_match_score,
        "rmse": assignment.rmse,
        "relaxed_rmse_diagnostic": assignment.relaxed_rmse,
        "relaxed_score_diagnostic": assignment.relaxed_relative_match_score,
        "score_version": assignment.score_version,
        "cost_version": assignment.cost_version,
        "descriptor_version": assignment.descriptor_version,
        "matching_algorithm": assignment.matching_algorithm,
        "algorithm_version": assignment.algorithm_version,
        "ranked_candidate_window": assignment.ranked_candidate_window,
        "oklab_candidate_window": assignment.oklab_candidate_window,
        "oklab_candidate_count": (assignment.oklab_candidate_count
                                   if assignment.matching_algorithm == "mean_oklab_pca" else None),
        "source_count": source_count,
        "target_cell_count": len(assignment.cell_assignments),
        "optimality_scope": assignment.optimality_scope,
        "distinct_sources_used": len({cell.source_id for cell in assignment.cell_assignments}),
        "source_reuse_limit": assignment.source_reuse_limit,
        "repeated_source_counts": list(assignment.repeated_source_counts),
        "sparse_candidate_count": assignment.sparse_candidate_count,
        "sparse_attempted_k": list(assignment.sparse_attempted_k),
        "sparse_final_k": assignment.sparse_final_k,
        "sparse_edge_count": assignment.sparse_edge_count,
        "sparse_fallback_policy": assignment.sparse_fallback_policy,
        "sparse_fallback_used": assignment.sparse_fallback_used,
        "fallback_used": assignment.sparse_fallback_used,
        "sparse_max_k": assignment.sparse_max_k,
        "sparse_edge_budget": assignment.sparse_edge_budget,
        "sparse_expansion_time_limit_seconds": assignment.sparse_expansion_time_limit_seconds,
        "sparse_solver_time_limit_seconds": assignment.sparse_solver_time_limit_seconds,
        "blend_strength": assignment.blend_strength,
        "image_mode": assignment.image_mode,
        "correction_scope": assignment.correction_scope,
    }


def _preview_warnings(layout, preview):
    retained = [cell.crop.retained_fraction for cell in preview.cell_assignments]
    warnings = []
    if layout.mismatch_requires_approval:
        warnings.append("grid_aspect_mismatch")
    if layout.target_crop.retained_fraction < 0.75:
        warnings.append("substantial_target_crop")
    if min(retained) < 0.75:
        warnings.append("substantial_source_crop")
    if any(layout.cells[cell.cell_index].width > cell.crop.width or
           layout.cells[cell.cell_index].height > cell.crop.height
           for cell in preview.cell_assignments):
        warnings.append("tile_upscaling")
    if layout.output_warning_requires_resource_review:
        warnings.append("output_resource_review")
    return warnings


def _small_preview(preview):
    layout = preview.layout
    width, height = layout.output_width, layout.output_height
    scale = min(1.0, max(1024 / max(width, height), layout.grid.columns / width,
                         layout.grid.rows / height))
    preview_width = min(width, max(layout.grid.columns, math.ceil(width * scale)))
    preview_height = min(height, max(layout.grid.rows, math.ceil(height * scale)))
    edges_x = partition_axis(preview_width, layout.grid.columns)
    edges_y = partition_axis(preview_height, layout.grid.rows)
    cells = tuple(PixelCell(row, column, edges_x[column], edges_y[row],
                            edges_x[column + 1], edges_y[row + 1])
                  for row in range(layout.grid.rows) for column in range(layout.grid.columns))
    grid = replace(layout.grid, output_width=preview_width, output_height=preview_height)
    return replace(preview, layout=replace(layout, output_width=preview_width,
                   output_height=preview_height, grid=grid, pixel_edges_x=edges_x,
                   pixel_edges_y=edges_y, cells=cells))


def _build_cli_preview_data(layout, target_id, target, items, settings, *,
                            descriptor_cache, persistent_descriptor_cache,
                            cancel_event=None):
    return build_preview_data_from_items(
        layout, target_id, target, items, settings,
        cancel_event=cancel_event,
        descriptor_cache=descriptor_cache,
        persistent_descriptor_cache=persistent_descriptor_cache,
        legacy_pad_identity=True,
    )


def _compare(args, pool, imported, inventory, layout_settings, assignment_settings):
    if not 1 <= len(args.candidate) <= 3:
        raise ValueError("Select between one and three target candidates")
    candidate_paths = [Path(path).expanduser().resolve() for path in args.candidate]
    if len(set(candidate_paths)) != len(candidate_paths):
        raise ValueError("Each target candidate must be selected only once")
    items_by_path = {
        Path(item.path).expanduser().resolve(): item
        for item in pool.usable
    }
    missing = [path for path in candidate_paths if path not in items_by_path]
    if missing:
        raise ValueError("Every candidate must be a successfully imported, included source")

    candidate_items = [items_by_path[path] for path in candidate_paths]
    candidate_ids = {source_item_id(item) for item in candidate_items}
    source_items = tuple(sorted(pool.usable, key=source_item_id))
    source_ids = tuple(source_item_id(item) for item in source_items)
    chosen_item = None
    chosen_id = None
    if args.target:
        chosen_path = Path(args.target).expanduser().resolve()
        chosen_item = items_by_path.get(chosen_path)
        if chosen_item is None or source_item_id(chosen_item) not in candidate_ids:
            raise ValueError("The selected target must be one of the compared candidates")
        chosen_id = source_item_id(chosen_item)
    if (args.preview or args.output) and chosen_item is None:
        raise ValueError("Select a compared candidate with --target before preview or render")

    cancelled = threading.Event()
    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: cancelled.set())
    candidate_results = []
    chosen_preview = None
    descriptor_cache = {}
    try:
        for item in sorted(candidate_items, key=source_item_id):
            if cancelled.is_set():
                break
            target = source_from_pool_item(item)
            layout = build_layout(
                target.rgb,
                [(source.record.size[0], source.record.size[1]) for source in source_items],
                args.width,
                args.height,
                settings=layout_settings,
                source_capacity=(source_reuse_capacity(len(source_items), assignment_settings.source_reuse_limit)
                                 if assignment_settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca") else None),
            )
            _validate_oklab_capacity(assignment_settings, len(source_items), len(layout.cells))
            preview = _build_cli_preview_data(
                layout, target.source_id, target.rgb, source_items, assignment_settings,
                descriptor_cache=descriptor_cache,
                persistent_descriptor_cache=pool.cache,
                cancel_event=cancelled,
            )
            assignment = preview.assignment
            candidate_results.append({
                "target_id": target.source_id,
                "target_path": item.path,
                "assignment_id": assignment.assignment_id,
                "mean_assignment_error": assignment.total_cost / len(layout.cells),
                "rmse": assignment.rmse,
                "rmse_warning": (None if assignment.matching_algorithm == "mean_oklab_pca"
                                 else _rmse_warning_for(assignment.rmse)),
                "relative_match_score": assignment.relative_match_score,
                "relaxed_rmse_diagnostic": assignment.relaxed_rmse,
                "score_version": assignment.score_version,
                "matching_algorithm": assignment.matching_algorithm,
                "algorithm_version": assignment.algorithm_version,
                "ranked_candidate_window": assignment.ranked_candidate_window,
                "oklab_candidate_window": assignment.oklab_candidate_window,
                "oklab_candidate_count": (assignment.oklab_candidate_count
                                           if assignment.matching_algorithm == "mean_oklab_pca" else None),
                "source_count": len(source_items),
                "target_cell_count": len(layout.cells),
                "source_reuse_limit": assignment.source_reuse_limit,
                "image_mode": assignment.image_mode,
                "correction_scope": assignment.correction_scope,
                "fallback_used": assignment.sparse_fallback_used,
                "optimality_scope": assignment.optimality_scope,
                "distinct_sources_used": len({cell.source_id for cell in assignment.cell_assignments}),
                "repeated_source_counts": list(assignment.repeated_source_counts),
                "layout": _layout_summary(layout),
                "eligible_source_ids": list(source_ids),
                "cells": [{
                    "source_id": cell.source_id,
                    "crop": asdict(cell.crop),
                    "retained_fraction": cell.crop.retained_fraction,
                } for cell in preview.cell_assignments],
            })
            if target.source_id == chosen_id:
                chosen_preview = preview
            pool.release_full_resolution()
            del preview
            print(json.dumps({
                "completed_candidates": len(candidate_results),
                "total_candidates": len(candidate_items),
                "current_target_id": target.source_id,
            }), file=sys.stderr, flush=True)
            target = None
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    candidate_results.sort(key=lambda result: (
        result["mean_assignment_error"], result["target_id"],
    ))
    complete = len(candidate_results) == len(candidate_items)
    result = {
        "inventory": inventory,
        "usable_count": len(pool.usable),
        "status": "complete" if complete else "partial",
        "candidate_count": len(candidate_items),
        "completed_candidates": len(candidate_results),
        "pool_source_ids": list(source_ids),
        "results": candidate_results,
        "matching_algorithm": assignment_settings.matching_algorithm,
        "ranked_candidate_window": (assignment_settings.ranked_candidate_window
                                     if assignment_settings.matching_algorithm == "ranked_grayscale" else None),
        "oklab_candidate_window": (assignment_settings.oklab_candidate_window
                                    if assignment_settings.matching_algorithm == "mean_oklab_pca" else None),
        "source_reuse_limit": assignment_settings.source_reuse_limit,
        "rmse_warning_threshold": (None if assignment_settings.matching_algorithm == "mean_oklab_pca"
                                   else PROVISIONAL_RMSE_WARNING_THRESHOLD),
        "rmse_warning_state": ("unconfigured" if assignment_settings.matching_algorithm == "mean_oklab_pca"
                               else "provisional"),
    }
    if not complete or chosen_item is None:
        return result

    selected_result = next(item for item in candidate_results if item["target_id"] == chosen_id)
    layout = chosen_preview.layout
    render_settings = RenderSettings(dpi=args.dpi,
                                     compression_level=args.compression_level)
    identity = {
        "assignment_id": chosen_preview.assignment.assignment_id,
        "candidate_ids": sorted(candidate_ids),
        "target_id": chosen_id,
        "pool_source_ids": source_ids,
        "layout": asdict(layout),
        "layout_settings": asdict(layout_settings),
        "assignment_settings": asdict(assignment_settings),
        "dpi": args.dpi,
        "compression_level": args.compression_level,
    }
    job_id = "job-v1-" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    result.update(chosen_target_id=chosen_id, assignment_id=chosen_preview.assignment.assignment_id,
                  job_id=job_id, blend_strength=chosen_preview.blend_strength,
                  physical_size_inches={"width": layout.output_width / args.dpi,
                                        "height": layout.output_height / args.dpi},
                  warnings=_preview_warnings(layout, chosen_preview),
                  resources=asdict(estimate_render_resources(chosen_preview, render_settings, imported)))
    if args.output and not args.export_without_review and args.expected_job_id != job_id:
        raise ValueError("Print requires --expected-job-id matching the reviewed comparison and preview")
    if args.output and layout.mismatch_requires_approval and not args.approve_grid_mismatch:
        raise ValueError("Grid aspect deviation exceeds 2%; review the comparison and preview, then pass --approve-grid-mismatch")
    result["chosen"] = selected_result
    if args.preview:
        rendered = render_print(_small_preview(chosen_preview), imported, args.preview,
                                dpi=args.dpi, settings=render_settings)
        result["preview"] = dict(asdict(rendered), assignment_id=chosen_preview.assignment.assignment_id)
    if args.output:
        rendered = render_print(chosen_preview, imported, args.output,
                                dpi=args.dpi, settings=render_settings)
        result["render"] = dict(asdict(rendered), assignment_id=chosen_preview.assignment.assignment_id)
    return result


def _expand_local_paths(files):
    expanded = []
    for value in files:
        path = Path(value).expanduser()
        if path.is_dir():
            expanded.extend(sorted((item for item in path.iterdir() if item.is_file()),
                                   key=lambda item: str(item.resolve())))
        else:
            expanded.append(path)
    return expanded


def _validate_oklab_capacity(settings, source_count, cell_count):
    if settings.matching_algorithm != "mean_oklab_pca":
        return
    if source_count == 0 or source_reuse_capacity(source_count, settings.source_reuse_limit) < cell_count:
        raise ValueError(
            f"Mean OKLab PCA matching cannot assign {cell_count} target cells to {source_count} sources "
            f"with reuse limit '{settings.source_reuse_limit}'; use repeated source use or reduce the cell limit"
        )


def _run(args):
    if getattr(args, "matching_algorithm", None) is not None:
        if not 1 <= args.oklab_candidate_window <= MAX_OKLAB_CANDIDATE_WINDOW:
            raise ValueError(f"--oklab-candidate-window must be between 1 and {MAX_OKLAB_CANDIDATE_WINDOW}")
    if getattr(args, "matching_algorithm", None) == "mean_oklab_pca":
        if args.image_mode != "full_color":
            raise ValueError("Mean OKLab PCA matching requires --image-mode full_color")
        if args.blend != 0 and args.correction_scope == "matching":
            raise ValueError("Mean OKLab PCA matching requires --correction-scope render_only for nonzero blend")
    if getattr(args, "matching_algorithm", None) == "ranked_grayscale":
        if args.image_mode != "grayscale":
            raise ValueError("Ranked grayscale matching requires --image-mode grayscale")
        if args.blend != 0:
            raise ValueError("Ranked grayscale matching requires --blend 0")
        if args.descriptor_mode != "4x4":
            raise ValueError("Ranked grayscale matching requires --descriptor-mode 4x4")
        if not 1 <= args.ranked_candidate_window <= MAX_RANKED_CANDIDATE_WINDOW:
            raise ValueError(
                f"--ranked-candidate-window must be between 1 and {MAX_RANKED_CANDIDATE_WINDOW}"
            )
    if getattr(args, "export_without_review", False):
        if not args.output:
            raise ValueError("--export-without-review requires --output")
        if args.expected_job_id is not None:
            raise ValueError("--export-without-review cannot be combined with --expected-job-id")
    if args.command == "compare" and not 1 <= len(args.candidate) <= 3:
        raise ValueError("Select between one and three target candidates")
    resolved = [Path(path).expanduser().resolve() for path in _expand_local_paths(args.files)]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Each input path must be listed only once")
    destinations = [Path(value).expanduser().resolve() for value in
                    (getattr(args, "preview", None), getattr(args, "output", None)) if value]
    if any(destination in resolved for destination in destinations):
        raise ValueError("Refusing to write over an input file")
    if len(set(destinations)) != len(destinations):
        raise ValueError("Preview and print destinations must be different")
    with PrivateAnalysisCache(
        storage_limit=DEFAULT_PERSISTENT_CACHE_LIMIT,
        persistent_root=default_persistent_cache_dir(),
    ) as cache:
        pool = ImagePool(cache=cache, include_duplicates=args.include_duplicates,
                         settings=NormalizationSettings(approved_color_fallback=args.approve_color_fallback))
        imported = pool.import_files(_expand_local_paths(args.files), metadata_only=True)
        pool.verify_sources()
        inventory = _inventory(imported)
        result = {"inventory": inventory, "usable_count": len(pool.usable)}
        if args.command == "import":
            return result
        layout_settings = LayoutSettings(tile_shape=args.tile_shape, cell_limit=args.cell_limit,
                                         tile_fit_mode=args.tile_fit)
        assignment_settings = AssignmentSettings(
            blend_strength=args.blend,
            matching_algorithm=args.matching_algorithm,
            source_reuse_limit=args.source_reuse_limit,
            swap_iteration_limit=args.swap_iteration_limit,
            sparse_candidate_count=args.sparse_candidate_count,
            sparse_fallback=args.sparse_fallback,
            ranked_candidate_window=args.ranked_candidate_window,
            oklab_candidate_window=args.oklab_candidate_window,
            descriptor_mode=args.descriptor_mode,
            image_mode=args.image_mode,
            correction_scope=args.correction_scope,
        )
        if args.command == "compare":
            return _compare(args, pool, imported, inventory, layout_settings, assignment_settings)
        target_path = Path(args.target).expanduser().resolve()
        matches = [item for item in pool.usable if Path(item.path).expanduser().resolve() == target_path]
        if not matches:
            raise ValueError("Target must be a successfully imported, included source")
        target_item = matches[0]
        target = source_from_pool_item(target_item)
        target_id = target.source_id
        eligible = [item for item in pool.usable
                    if not args.exclude_target or source_item_id(item) != target.source_id]
        eligible_source_ids = tuple(source_item_id(item) for item in eligible)
        layout = build_layout(target.rgb, [(item.record.size[0], item.record.size[1]) for item in eligible],
                              args.width, args.height, settings=layout_settings,
                              source_capacity=(source_reuse_capacity(len(eligible), assignment_settings.source_reuse_limit)
                                               if assignment_settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca") else None))
        _validate_oklab_capacity(assignment_settings, len(eligible), len(layout.cells))
        preview = _build_cli_preview_data(
            layout, target_id, target.rgb, eligible, assignment_settings,
            descriptor_cache={},
            persistent_descriptor_cache=pool.cache,
        )
        pool.release_full_resolution()
        del eligible, target
        render_settings = RenderSettings(dpi=args.dpi,
                         compression_level=args.compression_level)
        result.update(_assignment_summary(preview.assignment, len(eligible_source_ids)))
        result.update(layout=_layout_summary(layout), blend_strength=preview.blend_strength,
                      cells=[{"source_id": cell.source_id, "crop": asdict(cell.crop),
                              "retained_fraction": cell.crop.retained_fraction}
                             for cell in preview.cell_assignments],
                  physical_size_inches={"width": layout.output_width / args.dpi,
                            "height": layout.output_height / args.dpi},
                      resources=asdict(estimate_render_resources(preview, render_settings, imported)))
        identity = {"assignment": result["assignment_id"], "layout": asdict(layout),
                    "blend": preview.blend_strength, "dpi": args.dpi,
                    "compression_level": args.compression_level,
                    "sources": sorted(eligible_source_ids),
                    "score": result["relative_match_score"],
                    "relaxed_rmse": result["relaxed_rmse_diagnostic"]}
        result["job_id"] = "job-v1-" + hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        retained = [cell.crop.retained_fraction for cell in preview.cell_assignments]
        result["crop_summary"] = {"mean_retained_fraction": sum(retained) / len(retained),
                                  "worst_retained_fraction": min(retained)}
        result["warnings"] = _preview_warnings(layout, preview)
        if args.output and not args.export_without_review and args.expected_job_id != result["job_id"]:
            raise ValueError("Print requires --expected-job-id matching the reviewed score and preview")
        if args.output and layout.mismatch_requires_approval and not args.approve_grid_mismatch:
            raise ValueError("Grid aspect deviation exceeds 2%; review the score and preview, then pass --approve-grid-mismatch")
        if args.preview:
            rendered = render_print(_small_preview(preview), imported, args.preview,
                                    dpi=args.dpi, settings=render_settings)
            result["preview"] = dict(asdict(rendered), assignment_id=preview.assignment.assignment_id)
        if args.output:
            rendered = render_print(preview, imported, args.output,
                                    dpi=args.dpi, settings=render_settings)
            result["render"] = dict(asdict(rendered), assignment_id=preview.assignment.assignment_id)
        return result


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "serve":
        from .server import run_server
        run_server(args.host, args.port, args.storage_root)
        return 0
    if args.command == "clear-cache":
        with PrivateAnalysisCache(
            storage_limit=DEFAULT_PERSISTENT_CACHE_LIMIT,
            persistent_root=default_persistent_cache_dir(),
        ) as cache:
            result = cache.clear()
        print(json.dumps(result, allow_nan=False))
        return 0
    try:
        result = _run(args)
        print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, MemoryError, RenderError, ImageError) as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 1