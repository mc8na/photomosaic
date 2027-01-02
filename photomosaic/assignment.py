"""T4 cost calculation, one-to-one assignment, scores, and preview contracts.

Numerical conventions: inputs are oriented uint8 sRGB; target and source means
are computed in linear sRGB; Lab uses T3's D65 conversion. Blend v1 mixes
linear-light pixels toward the linear-light target-cell mean, encodes to sRGB,
and rounds with NumPy's nearest-even ``rint`` to uint8 before describing them.
Cost v1 is the mean of ``2*dL**2 + da**2 + db**2`` over sixteen spatial bins.
Same-input determinism is specified for a fixed NumPy/SciPy implementation;
cross-version solver and floating-point reproducibility is not promised.

The cost-matrix limit is a conservative estimate for T4-owned arrays and
working storage, not a process RSS limit. It excludes caller-owned images,
Python/allocator overhead, and unbounded third-party native allocations.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral, Real
import time
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, min_weight_full_bipartite_matching

from .images import linear_srgb_to_oklab
from .layout import (
    Crop,
    CropBounds,
    LayoutError,
    LayoutResult,
    all_crop_positions,
    linear_srgb_to_lab,
    partition_axis,
    srgb_to_linear,
    target_cell_bounds,
    effective_rotation_quarter_turns,
    fixed_crop_bounds,
    rotate_source_for_effective_shape,
    rotate_tile_for_shape,
    pad_tile_rgb,
    resize_fitted_tile,
)


COST_VERSION = 2
SCORE_VERSION = 1
DESCRIPTOR_CACHE_VERSION = 5
DESCRIPTOR_VERSION = 1
NORMALIZATION_VERSION = 1
COLOR_NORMALIZATION_VERSION = 1
CORRECTION_VERSION = 1
DESCRIPTOR_SCALE_WEIGHTS = (0.50, 0.30, 0.20)
MAX_SPARSE_K = 256
MAX_RANKED_CANDIDATE_WINDOW = 256
MAX_OKLAB_CANDIDATE_WINDOW = 256
MAX_SPARSE_EDGE_COUNT = 100_000
MAX_SPARSE_SOLVER_SECONDS = 30.0
DEFAULT_COST_MATRIX_LIMIT_BYTES = 512 * 1024 * 1024
DEFAULT_DESCRIPTOR_CHUNK_PIXELS = 262_144
_CROP_TIE_ORDER = ("center", "start", "end")


@dataclass(frozen=True)
class SourceImage:
    """One eligible pool item, retaining a stable ID and oriented RGB pixels."""

    source_id: str
    rgb: np.ndarray


@dataclass(frozen=True)
class AssignmentSettings:
    blend_strength: float = 0.0
    cell_chunk_size: int = 8
    photo_chunk_size: int = 32
    descriptor_chunk_pixels: int = DEFAULT_DESCRIPTOR_CHUNK_PIXELS
    max_cost_matrix_bytes: int = DEFAULT_COST_MATRIX_LIMIT_BYTES
    matching_algorithm: str = "exact"
    source_reuse_limit: str = "one"
    swap_iteration_limit: int = 100
    descriptor_mode: Literal["4x4", "multiscale"] = "4x4"
    sparse_candidate_count: int = 20
    sparse_fallback: str = "greedy_swaps"
    image_mode: Literal["full_color", "grayscale"] = "full_color"
    correction_method: Literal["linear_blend", "lab_mean_shift"] = "linear_blend"
    correction_scope: Literal["matching", "render_only"] = "matching"
    ranked_candidate_window: int = 32
    oklab_candidate_window: int = 32

    def __post_init__(self) -> None:
        _validate_solver_settings(self.matching_algorithm, self.source_reuse_limit,
                                  self.swap_iteration_limit)
        _validate_sparse_settings(self.sparse_candidate_count, self.sparse_fallback)
        _validate_ranked_settings(self.ranked_candidate_window)
        if (isinstance(self.oklab_candidate_window, bool)
                or not isinstance(self.oklab_candidate_window, Integral)
                or not 1 <= self.oklab_candidate_window <= MAX_OKLAB_CANDIDATE_WINDOW):
            raise LayoutError(
                f"oklab_candidate_window must be an integer from 1 to {MAX_OKLAB_CANDIDATE_WINDOW}"
            )
        if self.descriptor_mode not in ("4x4", "multiscale"):
            raise LayoutError("descriptor_mode must be '4x4' or 'multiscale'")
        if self.image_mode not in ("full_color", "grayscale"):
            raise LayoutError("image_mode must be 'full_color' or 'grayscale'")
        if self.correction_method not in ("linear_blend", "lab_mean_shift"):
            raise LayoutError("correction_method must be 'linear_blend' or 'lab_mean_shift'")
        if self.correction_scope not in ("matching", "render_only"):
            raise LayoutError("correction_scope must be 'matching' or 'render_only'")
        if self.matching_algorithm == "ranked_grayscale":
            if self.image_mode != "grayscale":
                raise LayoutError("ranked_grayscale requires image_mode='grayscale'")
            if self.descriptor_mode != "4x4":
                raise LayoutError("ranked_grayscale requires descriptor_mode='4x4'")
            if self.blend_strength != 0.0:
                raise LayoutError("ranked_grayscale does not support nonzero blend_strength")
            if self.correction_method != "linear_blend":
                raise LayoutError("ranked_grayscale does not support correction_method='lab_mean_shift'")
        if self.matching_algorithm == "mean_oklab_pca":
            if self.image_mode != "full_color":
                raise LayoutError("mean_oklab_pca requires image_mode='full_color'")
            if self.correction_scope == "matching" and self.blend_strength != 0:
                raise LayoutError("mean_oklab_pca requires render_only scope for nonzero blend_strength")
        value = self.blend_strength
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise LayoutError("Blend strength must be a finite number from 0 to 1")
        if not 0.0 <= float(value) <= 1.0:
            raise LayoutError("Blend strength must be between 0 and 1 inclusive")
        for name in ("cell_chunk_size", "photo_chunk_size", "descriptor_chunk_pixels",
                     "max_cost_matrix_bytes"):
            item = getattr(self, name)
            if isinstance(item, bool) or not isinstance(item, Integral) or item < 1:
                raise LayoutError(f"{name} must be an integer of at least 1")


@dataclass(frozen=True)
class CostCalculation:
    source_ids: tuple[str, ...]
    cell_bounds: tuple[CropBounds, ...]
    target_descriptors: np.ndarray | tuple[np.ndarray, ...]
    target_cell_mean_linear: np.ndarray
    target_cell_mean_lab: np.ndarray
    costs: np.ndarray | tuple[np.ndarray, ...]
    crop_indices: np.ndarray | tuple[np.ndarray, ...]
    crop_options: tuple[tuple[Crop, Crop, Crop], ...]
    blend_strength: float
    cost_version: int = COST_VERSION
    descriptor_mode: str = "4x4"
    sparse_candidates: tuple[tuple[int, ...], ...] | None = None
    sparse_attempted_k: tuple[int, ...] = ()
    sparse_final_k: int | None = None
    image_mode: str = "full_color"
    correction_method: str = "linear_blend"
    correction_scope: str = "matching"
    correction_version: int = CORRECTION_VERSION
    source_crop_metadata: tuple[dict, ...] = ()
    descriptor_version: int = DESCRIPTOR_VERSION
    ranked_candidates: tuple[tuple[int, ...], ...] | None = None
    ranked_candidate_window: int | None = None
    ranked_target_order: tuple[int, ...] = ()
    ranked_preselection: tuple[int, ...] = ()
    ranked_source_reuse_limit: str | None = None
    oklab_candidate_window: int | None = None


class _RankedRowsView:
    """Scalar-indexable rows without materializing a dense rectangular matrix."""

    def __init__(self, rows: tuple[np.ndarray, ...]):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, key):
        row, column = key
        return self.rows[row][column]


@dataclass(frozen=True)
class CellAssignment:
    cell_index: int
    row: int
    column: int
    source_id: str
    crop: Crop
    target_cell_bounds: CropBounds
    target_cell_mean_linear: tuple[float, float, float]
    target_cell_mean_lab: tuple[float, float, float]
    cost: float
    ranked_candidate_rank: int | None = None


@dataclass(frozen=True)
class AssignmentResult:
    assignment_id: str
    target_id: str
    cell_assignments: tuple[CellAssignment, ...]
    total_cost: float
    rmse: float
    relative_match_score: float
    relaxed_total_cost: float
    relaxed_rmse: float
    relaxed_relative_match_score: float
    score_version: int = SCORE_VERSION
    cost_version: int = COST_VERSION
    matching_algorithm: str = "exact"
    algorithm_version: int = 1
    source_reuse_limit: str = "one"
    swap_count: int = 0
    descriptor_mode: str = "4x4"
    sparse_attempted_k: tuple[int, ...] = ()
    sparse_final_k: int | None = None
    sparse_edge_count: int = 0
    sparse_fallback_used: str | None = None
    image_mode: str = "full_color"
    correction_method: str = "linear_blend"
    correction_scope: str = "matching"
    correction_version: int = CORRECTION_VERSION
    repeated_source_counts: tuple[tuple[str, int], ...] = ()
    descriptor_version: int = DESCRIPTOR_VERSION
    sparse_candidate_count: int | None = None
    sparse_fallback_policy: str | None = None
    sparse_solver_time_limit_seconds: float | None = None
    sparse_max_k: int | None = None
    sparse_edge_budget: int | None = None
    sparse_expansion_time_limit_seconds: float | None = None
    blend_strength: float = 0.0
    ranked_candidate_window: int | None = None
    optimality_scope: str = "global_exact_assignment"
    ranked_candidate_count: int = 0
    distinct_source_count: int = 0
    oklab_candidate_window: int | None = None
    oklab_candidate_count: int = 0


@dataclass(frozen=True)
class PreviewData:
    """T5/T6 handoff: exact T3 target crop and the scored source crop per cell."""

    target_id: str
    layout: LayoutResult
    target_crop: Crop
    source_ids: tuple[str, ...]
    cell_assignments: tuple[CellAssignment, ...]
    blend_strength: float
    assignment: AssignmentResult
    cost_calculation: CostCalculation | None
    cost_version: int = COST_VERSION
    score_version: int = SCORE_VERSION
    image_mode: str = "full_color"
    correction_method: str = "linear_blend"
    correction_scope: str = "matching"
    correction_version: int = CORRECTION_VERSION
    source_crop_metadata: tuple[dict, ...] = ()


def source_item_id(item: object) -> str:
    """Return a stable ID for a T2 PoolItem; path distinguishes included duplicates."""
    record = getattr(item, "record", item)
    path = getattr(record, "path", getattr(item, "path", None))
    digest = getattr(item, "content_hash", None)
    if not digest:
        rgb = getattr(record, "rgb_srgb", None)
        if rgb is None:
            raise LayoutError("Source item needs a content hash or decoded RGB pixels")
        digest = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    if path is None:
        raise LayoutError("Source item needs a stable path")
    identity = json.dumps([str(digest), str(Path(path).resolve())], separators=(",", ":"))
    return "src-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def source_from_pool_item(item: object) -> SourceImage:
    record = getattr(item, "record", item)
    if not getattr(record, "success", True) or not getattr(item, "included", True):
        raise LayoutError("Source item must be successful and included")
    rgb = getattr(record, "rgb_srgb", None)
    load_full_resolution = getattr(item, "load_full_resolution", None)
    if rgb is None and callable(load_full_resolution):
        try:
            rgb = load_full_resolution()
        except Exception as exc:
            raise LayoutError(str(exc)) from exc
    if rgb is None:
        raise LayoutError("Source item needs decoded RGB pixels")
    verifier = getattr(item, "verify", None)
    if callable(verifier):
        try:
            verifier()
        except Exception as exc:
            raise LayoutError(str(exc)) from exc
    return SourceImage(source_item_id(item), rgb)


def _validate_rgb(rgb: np.ndarray, name: str) -> np.ndarray:
    pixels = np.asarray(rgb)
    if (pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8
            or pixels.shape[0] < 1 or pixels.shape[1] < 1):
        raise LayoutError(f"{name} must be a non-empty H x W x 3 uint8 sRGB array")
    return pixels


def _prepared_tile_shape(width: int, height: int, nominal_aspect: float,
                         tile_fit_mode: str) -> tuple[int, int]:
    source_aspect = width / height
    if ((nominal_aspect < 1.0 and source_aspect > 1.0)
            or (nominal_aspect > 1.0 and source_aspect < 1.0)):
        width, height = height, width
        source_aspect = width / height
    if tile_fit_mode == "pad" and abs(source_aspect - nominal_aspect) > 1e-12:
        if source_aspect > nominal_aspect:
            height = max(height, int(round(width / nominal_aspect)))
        else:
            width = max(width, int(round(height * nominal_aspect)))
    return width, height


def _source_working_bytes(width: int, height: int, layout: LayoutResult,
                          *, include_rgb: bool) -> int:
    prepared_width, prepared_height = _prepared_tile_shape(
        width, height, layout.grid.nominal_aspect, layout.tile_fit_mode,
    )
    prepared_bytes = prepared_width * prepared_height * 3
    largest_cell_pixels = max(cell.width * cell.height for cell in layout.cells)
    # Prepared pixels, a contiguous crop, and Pillow/resize buffers are live together.
    resize_bytes = largest_cell_pixels * 3 * 4
    raw_bytes = width * height * 3 if include_rgb else 0
    return raw_bytes + prepared_bytes * 2 + resize_bytes


def _base_cost_working_bytes(cell_count: int, source_count: int,
                             settings: AssignmentSettings) -> int:
    descriptor_bins = 21 if settings.descriptor_mode == "multiscale" else 16
    descriptor_transients = int(settings.descriptor_chunk_pixels) * 3 * 8 * (
        4 if settings.matching_algorithm == "mean_oklab_pca" else descriptor_bins)
    target_arrays = cell_count * (descriptor_bins * 3 * 8 + 3 * 8) * 2
    if settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca"):
        retained = min(source_count, (settings.ranked_candidate_window
                                     if settings.matching_algorithm == "ranked_grayscale"
                                     else settings.oklab_candidate_window),
                       MAX_RANKED_CANDIDATE_WINDOW)
        cost_assignment = cell_count * retained * (8 + 1 + 8 + 8 + 32)
        # Grid partitioning yields at most four cell sizes; allow for PCA temporaries.
        cost_assignment += source_count * 4 * 16 * 8 * 8
    else:
        cost_assignment = cell_count * source_count * (8 + 1 + 8 + 8)
    if settings.matching_algorithm in ("greedy", "greedy_swaps"):
        cost_assignment += cell_count * source_count * 160
    metadata_allowance = cell_count * 256 + source_count * 2048
    return cost_assignment + target_arrays + descriptor_transients + metadata_allowance


def _validate_inputs(layout: LayoutResult, target: np.ndarray,
                     sources: Sequence[SourceImage], settings: AssignmentSettings):
    target_pixels = _validate_rgb(target, "Target")
    if not isinstance(sources, Sequence):
        raise LayoutError("Sources must be a sequence of SourceImage items")
    if not layout.cells:
        raise LayoutError("Cannot assign a layout with zero cells")
    if source_reuse_is_infeasible(len(sources), len(layout.cells), settings.source_reuse_limit):
        if settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca"):
            raise LayoutError(
                f"{settings.matching_algorithm} capacity infeasible: "
                f"N={len(sources)} sources, M={len(layout.cells)} cells, "
                f"source_reuse_limit='{settings.source_reuse_limit}'"
            )
        raise LayoutError("Source reuse capacity is infeasible: total capacity is less than the cell count")
    if any(not isinstance(source, SourceImage) for source in sources):
        raise LayoutError("Sources must contain only SourceImage items")
    source_ids = [source.source_id for source in sources]
    if any(not isinstance(source_id, str) or not source_id.strip() for source_id in source_ids):
        raise LayoutError("Every source needs a non-empty stable source_id")
    if len(set(source_ids)) != len(source_ids):
        raise LayoutError("Source IDs must be unique")
    if target_pixels.shape[1] != layout.target_crop.source_width or target_pixels.shape[0] != layout.target_crop.source_height:
        raise LayoutError("Target dimensions do not match layout target geometry")
    if (layout.grid.cell_count != len(layout.cells)
            or layout.grid.columns < 1 or layout.grid.rows < 1):
        raise LayoutError("Layout cell geometry is inconsistent")
    for source in sources:
        _validate_rgb(source.rgb, f"Source {source.source_id}")
    cell_count = len(layout.cells)
    source_count = len(sources)
    source_working_bytes = max(
        (_ranked_source_working_bytes(source.rgb.shape[:2], layout, {}, include_rgb=False)
         if settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca")
         else _source_working_bytes(source.rgb.shape[1], source.rgb.shape[0], layout,
                                    include_rgb=False))
        for source in sources
    )
    working_bytes = (_base_cost_working_bytes(cell_count, source_count, settings)
                     + source_working_bytes)
    if working_bytes > settings.max_cost_matrix_bytes:
        raise LayoutError(
            f"Cost and assignment working set requires {working_bytes:,} bytes, exceeding the configured "
            f"limit of {settings.max_cost_matrix_bytes:,} bytes"
        )
    return target_pixels


def _mean_lab(pixels: np.ndarray, chunk_pixels: int,
              *, cancel_check: object | None = None) -> np.ndarray:
    total = np.zeros(3, dtype=np.float64)
    count = pixels.shape[0] * pixels.shape[1]
    for row in pixels:
        for offset in range(0, pixels.shape[1], chunk_pixels):
            if cancel_check is not None and cancel_check():
                raise LayoutError("Cost construction cancelled")
            sample = row[offset:offset + chunk_pixels]
            linear = srgb_to_linear(sample.astype(np.float64) / 255.0)
            total += linear_srgb_to_lab(linear).sum(axis=0)
    return total / count


def _mean_linear(pixels: np.ndarray, chunk_pixels: int,
                 *, cancel_check: object | None = None) -> np.ndarray:
    total = np.zeros(3, dtype=np.float64)
    count = pixels.shape[0] * pixels.shape[1]
    for row in pixels:
        for offset in range(0, pixels.shape[1], chunk_pixels):
            if cancel_check is not None and cancel_check():
                raise LayoutError("Cost construction cancelled")
            sample = row[offset:offset + chunk_pixels]
            total += srgb_to_linear(sample.astype(np.float64) / 255.0).sum(axis=0)
    return total / count


def _bin_edges(length: int, parts: int = 4) -> tuple[tuple[int, int], ...]:
    if length < parts:
        positions = np.floor((np.arange(parts, dtype=np.float64) + 0.5)
                             * length / parts).astype(int)
        positions = np.clip(positions, 0, length - 1)
        return tuple((int(position), int(position + 1)) for position in positions)
    edges = partition_axis(length, parts)
    return tuple((edges[index], edges[index + 1]) for index in range(parts))


def lab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """Inverse D65 CIELAB conversion, returning clipped linear-sRGB."""
    pixels = np.asarray(lab, dtype=np.float64)
    if pixels.ndim < 1 or pixels.shape[-1] != 3 or not np.isfinite(pixels).all():
        raise LayoutError("Lab pixels must contain three finite channels")
    white = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    delta = 6.0 / 29.0
    delta2 = delta * delta

    fy = (pixels[..., 0] + 16.0) / 116.0
    fx = fy + pixels[..., 1] / 500.0
    fz = fy - pixels[..., 2] / 200.0

    def inverse_f(value: np.ndarray) -> np.ndarray:
        return np.where(value > delta, value ** 3,
                        3.0 * delta2 * (value - 4.0 / 29.0))

    xyz = np.stack((inverse_f(fx) * white[0],
                    inverse_f(fy) * white[1],
                    inverse_f(fz) * white[2]), axis=-1)
    inverse_matrix = np.linalg.inv(np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64))
    linear = xyz @ inverse_matrix.T
    return np.clip(linear, 0.0, 1.0)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Encode Lab pixels to nearest-even quantized uint8 sRGB."""
    linear = lab_to_linear_srgb(lab)
    encoded = np.where(linear <= 0.0031308, linear * 12.92,
                       1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


def lab_mean_shift_rgb(source_rgb: np.ndarray, target_mean_lab: Sequence[float],
                       strength: float,
                       chunk_pixels: int = DEFAULT_DESCRIPTOR_CHUNK_PIXELS) -> np.ndarray:
    """Shift source pixels by the source/target Lab arithmetic mean difference."""
    source = _validate_rgb(source_rgb, "Source crop")
    if isinstance(strength, bool) or not isinstance(strength, Real) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise LayoutError("Blend strength must be between 0 and 1 inclusive")
    if isinstance(chunk_pixels, bool) or not isinstance(chunk_pixels, Integral) or chunk_pixels < 1:
        raise LayoutError("chunk_pixels must be an integer of at least 1")
    target_mean = np.asarray(target_mean_lab, dtype=np.float64)
    if target_mean.shape != (3,) or not np.isfinite(target_mean).all():
        raise LayoutError("Target Lab mean must contain three finite channels")
    if float(strength) == 0.0:
        return source.copy()
    source_linear = srgb_to_linear(source.astype(np.float64) / 255.0)
    source_lab = linear_srgb_to_lab(source_linear)
    shifted = source_lab + float(strength) * (
        target_mean - np.mean(source_lab, axis=(0, 1), dtype=np.float64)
    )
    return lab_to_srgb(shifted)


def blend_rgb(source_rgb: np.ndarray, target_mean_linear: Sequence[float],
              strength: float,
              chunk_pixels: int = DEFAULT_DESCRIPTOR_CHUNK_PIXELS) -> np.ndarray:
    """Apply blend v1 and return uint8 sRGB; useful to preview/render the same tile."""
    source = _validate_rgb(source_rgb, "Source crop")
    if isinstance(strength, bool) or not isinstance(strength, Real) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise LayoutError("Blend strength must be between 0 and 1 inclusive")
    if isinstance(chunk_pixels, bool) or not isinstance(chunk_pixels, Integral) or chunk_pixels < 1:
        raise LayoutError("chunk_pixels must be an integer of at least 1")
    target_mean = np.asarray(target_mean_linear, dtype=np.float64)
    if target_mean.shape != (3,) or not np.isfinite(target_mean).all() or np.any(target_mean < 0) or np.any(target_mean > 1):
        raise LayoutError("Target mean must contain three finite linear-sRGB channels in [0, 1]")
    output = np.empty_like(source)
    for row_index, row in enumerate(source):
        for offset in range(0, source.shape[1], int(chunk_pixels)):
            section = row[offset:offset + int(chunk_pixels)]
            linear = srgb_to_linear(section.astype(np.float64) / 255.0)
            blended = linear * (1.0 - float(strength)) + target_mean * float(strength)
            encoded = np.where(blended <= 0.0031308, blended * 12.92,
                               1.055 * np.power(blended, 1.0 / 2.4) - 0.055)
            output[row_index, offset:offset + len(section)] = np.clip(
                np.rint(encoded * 255.0), 0, 255
            ).astype(np.uint8)
    return output


def _blended_descriptor(source: np.ndarray, crop: Crop, target_mean: np.ndarray,
                        strength: float, chunk_pixels: int) -> np.ndarray:
    return _descriptor_for_bounds(source, crop.bounds, target_mean, strength, chunk_pixels)


def _cover_resize_for_cell(rgb: np.ndarray, width: int, height: int,
                           tile_fit_mode: str = "fill") -> np.ndarray:
    return resize_fitted_tile(rgb, width, height, tile_fit_mode)


def _actual_crop_descriptor(source: np.ndarray, crop: Crop, cell: CropBounds,
                            target_mean: np.ndarray | None, strength: float,
                            chunk_pixels: int, tile_fit_mode: str = "fill",
                            nominal_aspect: float | None = None,
                            prepared_source: np.ndarray | None = None,
                            descriptor_mode: str = "4x4",
                            image_mode: str = "full_color",
                            correction_method: str = "linear_blend",
                            target_lab_mean: np.ndarray | None = None):
    if nominal_aspect is None:
        nominal_aspect = crop.nominal_aspect
    prepared = prepared_source
    if prepared is None:
        prepared = (pad_tile_rgb(source, nominal_aspect)
                    if tile_fit_mode == "pad"
                    else rotate_tile_for_shape(source, nominal_aspect))
    cropped = np.ascontiguousarray(prepared[crop.bounds.y0:crop.bounds.y1,
                                             crop.bounds.x0:crop.bounds.x1])
    rendered = _cover_resize_for_cell(cropped, cell.width, cell.height, tile_fit_mode)
    full_bounds = CropBounds(0, 0, rendered.shape[1], rendered.shape[0])
    return _descriptors_for_bounds(rendered, full_bounds, target_mean, strength,
                                   chunk_pixels, descriptor_mode, image_mode,
                                   correction_method, target_lab_mean)


def _lab_descriptor(linear_rgb: np.ndarray, image_mode: str) -> np.ndarray:
    lab = linear_srgb_to_lab(linear_rgb)
    return lab[..., :1] if image_mode == "grayscale" else lab


def _descriptor_for_bounds(source: np.ndarray, bounds: CropBounds,
                           target_mean: np.ndarray | None, strength: float,
                           chunk_pixels: int, image_mode: str = "full_color",
                           correction_method: str = "linear_blend",
                           target_lab_mean: np.ndarray | None = None) -> np.ndarray:
    pixels = source[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
    if strength and correction_method == "lab_mean_shift":
        if target_lab_mean is None:
            raise LayoutError("Lab matching correction requires a target Lab mean")
        pixels = lab_mean_shift_rgb(pixels, target_lab_mean, strength, chunk_pixels)
    x_bins = _bin_edges(pixels.shape[1])
    y_bins = _bin_edges(pixels.shape[0])
    channels = 1 if image_mode == "grayscale" else 3
    result = np.empty((4, 4, channels), dtype=np.float64)
    for row, (y0, y1) in enumerate(y_bins):
        for column, (x0, x1) in enumerate(x_bins):
            total = np.zeros(3, dtype=np.float64)
            lightness_total = 0.0
            pixel_count = (y1 - y0) * (x1 - x0)
            bin_pixels = pixels[y0:y1, x0:x1].reshape(-1, 3)
            for offset in range(0, pixel_count, chunk_pixels):
                sample = bin_pixels[offset:min(offset + chunk_pixels, pixel_count)]
                linear = srgb_to_linear(sample.astype(np.float64) / 255.0)
                if strength and correction_method == "linear_blend":
                    mixed = linear * (1.0 - strength) + target_mean * strength
                    encoded = np.where(mixed <= 0.0031308, mixed * 12.92,
                                       1.055 * np.power(mixed, 1.0 / 2.4) - 0.055)
                    quantized = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
                    linear = srgb_to_linear(quantized.astype(np.float64) / 255.0)
                if image_mode == "grayscale":
                    lightness_total += linear_srgb_to_lab(linear)[..., 0].sum()
                else:
                    total += linear.sum(axis=0)
            if image_mode == "grayscale":
                result[row, column, 0] = lightness_total / pixel_count
            else:
                result[row, column] = _lab_descriptor(total / pixel_count, image_mode)
    return result


def _descriptor_for_scale(source: np.ndarray, bounds: CropBounds,
                          target_mean: np.ndarray | None, strength: float,
                          chunk_pixels: int, parts: int,
                          image_mode: str = "full_color",
                          correction_method: str = "linear_blend",
                          target_lab_mean: np.ndarray | None = None) -> np.ndarray:
    pixels = source[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
    if strength and correction_method == "lab_mean_shift":
        if target_lab_mean is None:
            raise LayoutError("Lab matching correction requires a target Lab mean")
        pixels = lab_mean_shift_rgb(pixels, target_lab_mean, strength, chunk_pixels)
    x_bins = _bin_edges(pixels.shape[1], parts)
    y_bins = _bin_edges(pixels.shape[0], parts)
    channels = 1 if image_mode == "grayscale" else 3
    result = np.empty((parts, parts, channels), dtype=np.float64)
    for row, (y0, y1) in enumerate(y_bins):
        for column, (x0, x1) in enumerate(x_bins):
            total = np.zeros(3, dtype=np.float64)
            lightness_total = 0.0
            pixel_count = (y1 - y0) * (x1 - x0)
            bin_pixels = pixels[y0:y1, x0:x1].reshape(-1, 3)
            for offset in range(0, pixel_count, chunk_pixels):
                sample = bin_pixels[offset:min(offset + chunk_pixels, pixel_count)]
                linear = srgb_to_linear(sample.astype(np.float64) / 255.0)
                if strength and correction_method == "linear_blend":
                    mixed = linear * (1.0 - strength) + target_mean * strength
                    encoded = np.where(mixed <= 0.0031308, mixed * 12.92,
                                       1.055 * np.power(mixed, 1.0 / 2.4) - 0.055)
                    quantized = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
                    linear = srgb_to_linear(quantized.astype(np.float64) / 255.0)
                if image_mode == "grayscale":
                    lightness_total += linear_srgb_to_lab(linear)[..., 0].sum()
                else:
                    total += linear.sum(axis=0)
            if image_mode == "grayscale":
                result[row, column, 0] = lightness_total / pixel_count
            else:
                result[row, column] = _lab_descriptor(total / pixel_count, image_mode)
    return result


def _multiscale_descriptor_for_bounds(source: np.ndarray, bounds: CropBounds,
                                      target_mean: np.ndarray | None, strength: float,
                                      chunk_pixels: int, image_mode: str = "full_color",
                                      correction_method: str = "linear_blend",
                                      target_lab_mean: np.ndarray | None = None
                                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(
        _descriptor_for_bounds(source, bounds, target_mean, strength, chunk_pixels,
                       image_mode, correction_method, target_lab_mean)
        if parts == 4 else
        _descriptor_for_scale(source, bounds, target_mean, strength, chunk_pixels,
                      parts, image_mode, correction_method, target_lab_mean)
        for parts in (1, 2, 4)
    )


def _descriptors_for_bounds(source: np.ndarray, bounds: CropBounds,
                            target_mean: np.ndarray | None, strength: float,
                            chunk_pixels: int, descriptor_mode: str,
                            image_mode: str = "full_color",
                            correction_method: str = "linear_blend",
                            target_lab_mean: np.ndarray | None = None):
    if descriptor_mode == "multiscale":
        return _multiscale_descriptor_for_bounds(
            source, bounds, target_mean, strength, chunk_pixels, image_mode,
            correction_method, target_lab_mean,
        )
    return _descriptor_for_bounds(source, bounds, target_mean, strength,
                                  chunk_pixels, image_mode, correction_method,
                                  target_lab_mean)


def _cost(target_descriptor: np.ndarray, source_descriptor: np.ndarray) -> float:
    difference = target_descriptor - source_descriptor
    if difference.shape[-1] == 1:
        values = difference[..., 0] ** 2
    else:
        values = 2.0 * difference[..., 0] ** 2 + difference[..., 1] ** 2 + difference[..., 2] ** 2
    return float(np.mean(values, dtype=np.float64))


def _multiscale_cost(target_descriptors: tuple[np.ndarray, ...],
                     source_descriptors: tuple[np.ndarray, ...]) -> float:
    return math.fsum(
        weight * _cost(target_descriptor, source_descriptor)
        for weight, target_descriptor, source_descriptor in zip(
            DESCRIPTOR_SCALE_WEIGHTS, target_descriptors, source_descriptors,
        )
    )


def _descriptor_cost(target_descriptors, source_descriptors,
                     descriptor_mode: str) -> float:
    if descriptor_mode == "multiscale":
        return _multiscale_cost(target_descriptors, source_descriptors)
    return _cost(target_descriptors, source_descriptors)


def _descriptor_cache_bytes(cache: dict) -> int:
    return sum(len(value) for value in cache.values())


def _normalize_descriptor_cache(cache: dict) -> None:
    for key, value in tuple(cache.items()):
        if isinstance(value, np.ndarray):
            if (value.shape not in ((1, 1, 1), (2, 2, 1), (4, 4, 1),
                                    (1, 1, 3), (2, 2, 3), (4, 4, 3))
                    or value.dtype != np.float64
                    or not np.isfinite(value).all()):
                raise LayoutError("Descriptor cache contains an invalid descriptor")
            cache[key] = np.ascontiguousarray(value).tobytes()
        elif isinstance(value, bytes) and len(value) in (
            1 * 1 * 1 * 8, 2 * 2 * 1 * 8, 4 * 4 * 1 * 8,
            1 * 1 * 3 * 8, 2 * 2 * 3 * 8, 4 * 4 * 3 * 8,
            (1 + 4) * 1 * 8, (1 + 4) * 3 * 8,
            (1 + 4 + 16) * 1 * 8, (1 + 4 + 16) * 3 * 8):
            if not np.isfinite(np.frombuffer(value, dtype=np.float64)).all():
                raise LayoutError("Descriptor cache contains an invalid descriptor")
        else:
            raise LayoutError("Descriptor cache contains an invalid descriptor")


def _sparse_descriptor_payload(descriptor) -> bytes:
    values = descriptor if isinstance(descriptor, tuple) else (descriptor,)
    return b"".join(np.ascontiguousarray(value).tobytes() for value in values)


def _decode_sparse_descriptor(payload: bytes, kind: str,
                              settings: AssignmentSettings):
    channels = 1 if settings.image_mode == "grayscale" else 3
    shapes = ((1, 1, channels), (2, 2, channels)) if kind == "coarse" else (
        ((1, 1, channels), (2, 2, channels), (4, 4, channels))
        if settings.descriptor_mode == "multiscale" else ((4, 4, channels),)
    )
    expected = sum(int(np.prod(shape)) for shape in shapes) * 8
    if len(payload) != expected:
        raise LayoutError("Descriptor cache contains a descriptor with the wrong size")
    values = np.frombuffer(payload, dtype=np.float64)
    if not np.isfinite(values).all():
        raise LayoutError("Descriptor cache contains an invalid descriptor")
    offset = 0
    arrays = []
    for shape in shapes:
        count = int(np.prod(shape))
        arrays.append(values[offset:offset + count].reshape(shape))
        offset += count
    return tuple(arrays) if len(arrays) > 1 else arrays[0]


def _decode_dense_descriptor(payload: bytes, settings: AssignmentSettings):
    channels = 1 if settings.image_mode == "grayscale" else 3
    expected_values = ((1 + 4 + 16) if settings.descriptor_mode == "multiscale" else 16) * channels
    if not isinstance(payload, bytes) or len(payload) != expected_values * 8:
        raise LayoutError("Descriptor cache contains a descriptor with the wrong size")
    values = np.frombuffer(payload, dtype=np.float64)
    if not np.isfinite(values).all():
        raise LayoutError("Descriptor cache contains an invalid descriptor")
    if settings.descriptor_mode == "multiscale":
        return (
            values[:channels].reshape(1, 1, channels),
            values[channels:5 * channels].reshape(2, 2, channels),
            values[5 * channels:].reshape(4, 4, channels),
        )
    return values.reshape(4, 4, channels)


def _sparse_descriptor_key(source_identity: str, source_metadata: str,
                           crop: Crop, crop_index: int, cell: CropBounds,
                           layout: LayoutResult, settings: AssignmentSettings,
                           kind: str, strength: float, method: str,
                           target_mean: np.ndarray | None,
                           target_lab_mean: np.ndarray | None) -> tuple:
    mean = None
    if strength:
        dependency = target_mean if method == "linear_blend" else target_lab_mean
        mean = tuple(float(value).hex() for value in dependency)
    return (
        DESCRIPTOR_CACHE_VERSION, DESCRIPTOR_VERSION, COST_VERSION, kind,
        settings.descriptor_mode,
        settings.image_mode, DESCRIPTOR_SCALE_WEIGHTS, source_identity,
        source_metadata, crop_index, crop.position,
        crop.bounds.x0, crop.bounds.y0, crop.bounds.x1, crop.bounds.y1,
        crop.source_width, crop.source_height, int(cell.width), int(cell.height),
        layout.tile_fit_mode, float(layout.grid.nominal_aspect).hex(),
        CORRECTION_VERSION, settings.correction_scope, method,
        float(strength).hex(), mean,
        int(settings.descriptor_chunk_pixels),
    )


def _get_sparse_descriptor(key: tuple, kind: str, settings: AssignmentSettings,
                           cache: dict, cache_limit: int, cache_stats: dict | None,
                           persistent_cache: object | None):
    payload = cache.get(key)
    if payload is None and persistent_cache is not None:
        getter = getattr(persistent_cache, "get_descriptor", None)
        if callable(getter):
            payload = getter(key)
    descriptor = None if payload is None else _decode_sparse_descriptor(payload, kind, settings)
    if cache_stats is not None:
        cache_stats["hits"] = cache_stats.get("hits", 0) + (descriptor is not None)
        cache_stats["misses"] = cache_stats.get("misses", 0) + (descriptor is None)
    if descriptor is not None:
        if isinstance(cache, OrderedDict) and key in cache:
            cache.move_to_end(key)
        if key not in cache:
            _insert_descriptor_cache(cache, key, descriptor, cache_limit, cache_stats)
    return descriptor


def _put_sparse_descriptor(key: tuple, descriptor, source_identity: str,
                           settings: AssignmentSettings, cache: dict,
                           cache_limit: int, cache_stats: dict | None,
                           persistent_cache: object | None) -> None:
    _insert_descriptor_cache(cache, key, descriptor, cache_limit, cache_stats)
    putter = getattr(persistent_cache, "put_descriptor", None)
    if callable(putter):
        putter(key, _sparse_descriptor_payload(descriptor), source_identity)


def _insert_descriptor_cache(cache: dict, key: tuple, descriptor: np.ndarray,
                             limit: int, stats: dict | None) -> None:
    if key in cache:
        return
    while len(cache) >= limit:
        if isinstance(cache, OrderedDict):
            _, evicted_descriptor = cache.popitem(last=False)
        else:
            evicted_key = next(iter(cache))
            evicted_descriptor = cache.pop(evicted_key)
        if stats is not None:
            stats["bytes"] = max(0, stats.get("bytes", 0) - len(evicted_descriptor))
    if isinstance(descriptor, tuple):
        payload = b"".join(np.ascontiguousarray(scale).tobytes()
                           for scale in descriptor)
    else:
        payload = np.ascontiguousarray(descriptor).tobytes()
    cache[key] = payload
    if stats is not None:
        stats["bytes"] = stats.get("bytes", 0) + len(payload)
        stats["entries"] = len(cache)


def calculate_costs(layout: LayoutResult, target: np.ndarray,
                    sources: Sequence[SourceImage],
                    settings: AssignmentSettings | None = None,
                    *, cancel_event: object | None = None,
                    progress_callback: object | None = None) -> CostCalculation:
    """Calculate selected-crop costs in cell/photo chunks, retaining crop indices."""
    if settings is None:
        settings = AssignmentSettings()
    if not isinstance(settings, AssignmentSettings):
        raise LayoutError("settings must be an AssignmentSettings instance")
    if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
        raise LayoutError("cancel_event must provide is_set()")
    if progress_callback is not None and not callable(progress_callback):
        raise LayoutError("progress_callback must be callable")
    def cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())

    target_pixels = _validate_inputs(layout, target, sources, settings)
    if cancelled():
        raise LayoutError("Cost construction cancelled")
    sorted_sources = tuple(sorted(sources, key=lambda source: source.source_id))
    ids = tuple(source.source_id for source in sorted_sources)
    bounds = target_cell_bounds(layout, target_pixels)
    if any(cell.width < 1 or cell.height < 1 for cell in bounds):
        raise LayoutError("Target crop is too small for the layout: a target cell has zero pixels")
    if settings.matching_algorithm == "mean_oklab_pca":
        return _oklab_cost_calculation(
            layout, target_pixels, ids, lambda index: sorted_sources[index].rgb, settings,
            source_shapes=tuple(source.rgb.shape[:2] for source in sorted_sources),
            cancel_event=cancel_event, progress_callback=progress_callback)
    if settings.matching_algorithm == "ranked_grayscale":
        if settings.image_mode != "grayscale":
            raise LayoutError("ranked matching requires image_mode='grayscale'")
        if settings.descriptor_mode != "4x4":
            raise LayoutError("ranked matching requires descriptor_mode='4x4'")
        if settings.blend_strength != 0.0:
            raise LayoutError("ranked matching does not support nonzero blend_strength")
        return _ranked_cost_calculation(
            layout, target_pixels, ids,
            lambda source_index: sorted_sources[source_index].rgb,
            settings,
            source_shapes=tuple(source.rgb.shape[:2] for source in sorted_sources),
            cancel_event=cancel_event, progress_callback=progress_callback,
        )
    if settings.matching_algorithm == "sparse":
        return _sparse_cost_calculation(
            layout, target_pixels, ids,
            lambda source_index: sorted_sources[source_index].rgb,
            settings, cancel_event=cancel_event,
            progress_callback=progress_callback,
            source_shapes=tuple(source.rgb.shape[:2] for source in sorted_sources),
            source_identities=tuple(hashlib.sha256(
                np.ascontiguousarray(source.rgb).tobytes()).hexdigest()
                for source in sorted_sources),
            source_cache_metadata=tuple("normalized-rgb-array-v1" for _ in sorted_sources),
        )
    target_cell_descriptors = tuple(
        _descriptors_for_bounds(target_pixels, cell, None, 0.0,
                                settings.descriptor_chunk_pixels,
                                settings.descriptor_mode, settings.image_mode)
        for cell in bounds
    )
    if settings.descriptor_mode == "multiscale":
        target_descriptors = tuple(
            np.stack(tuple(descriptors[scale] for descriptors in target_cell_descriptors))
            for scale in range(3)
        )
    else:
        target_descriptors = np.stack(target_cell_descriptors)
    target_means = np.stack(tuple(
        _mean_linear(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1], settings.descriptor_chunk_pixels)
        for cell in bounds
    ))
    target_lab_means = np.stack(tuple(
        _mean_lab(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1], settings.descriptor_chunk_pixels)
        for cell in bounds
    ))
    target_lab_means.setflags(write=False)
    costs = np.empty((len(bounds), len(sorted_sources)), dtype=np.float64)
    crop_indices = np.empty((len(bounds), len(sorted_sources)), dtype=np.uint8)
    strength = float(settings.blend_strength)
    matching_strength = strength if settings.correction_scope == "matching" else 0.0
    matching_method = (settings.correction_method
                       if settings.correction_scope == "matching" else "linear_blend")
    crop_options = []
    for photo_start in range(0, len(sorted_sources), settings.photo_chunk_size):
        photo_end = min(photo_start + settings.photo_chunk_size, len(sorted_sources))
        for source_index in range(photo_start, photo_end):
            source = sorted_sources[source_index]
            prepared = (pad_tile_rgb(source.rgb, layout.grid.nominal_aspect)
                        if layout.tile_fit_mode == "pad"
                        else rotate_tile_for_shape(source.rgb, layout.grid.nominal_aspect))
            options = tuple(
                (Crop(CropBounds(0, 0, prepared.shape[1], prepared.shape[0]),
                      prepared.shape[1], prepared.shape[0], layout.grid.nominal_aspect,
                      position)
                 if layout.tile_fit_mode == "pad"
                 else next(crop for crop in all_crop_positions(prepared.shape[1], prepared.shape[0],
                                                               layout.grid.nominal_aspect)
                           if crop.position == position))
                for position in _CROP_TIE_ORDER
            )
            crop_options.append(options)
            zero_blend_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
            for cell_start in range(0, len(bounds), settings.cell_chunk_size):
                cell_end = min(cell_start + settings.cell_chunk_size, len(bounds))
                for cell_index in range(cell_start, cell_end):
                    if cancelled():
                        raise LayoutError("Cost construction cancelled")
                    best_cost = math.inf
                    best_crop = 0
                    cell = bounds[cell_index]
                    for crop_index, crop in enumerate(options):
                        if matching_strength == 0.0:
                            cache_key = (source_index, crop_index, cell.width, cell.height)
                            descriptor = zero_blend_cache.get(cache_key)
                            if descriptor is None:
                                descriptor = _actual_crop_descriptor(
                                    source.rgb, crop, cell,
                                    None, 0.0, settings.descriptor_chunk_pixels,
                                    layout.tile_fit_mode, layout.grid.nominal_aspect,
                                    prepared_source=prepared,
                                    descriptor_mode=settings.descriptor_mode,
                                    image_mode=settings.image_mode,
                                )
                                zero_blend_cache[cache_key] = descriptor
                        else:
                            descriptor = _actual_crop_descriptor(
                                source.rgb, crop, cell,
                                target_means[cell_index], matching_strength,
                                settings.descriptor_chunk_pixels,
                                layout.tile_fit_mode, layout.grid.nominal_aspect,
                                prepared_source=prepared,
                                descriptor_mode=settings.descriptor_mode,
                                image_mode=settings.image_mode,
                                correction_method=matching_method,
                                target_lab_mean=target_lab_means[cell_index],
                            )
                        target_descriptor = (tuple(scale[cell_index]
                                                   for scale in target_descriptors)
                                             if settings.descriptor_mode == "multiscale"
                                             else target_descriptors[cell_index])
                        candidate = _descriptor_cost(target_descriptor, descriptor,
                                                     settings.descriptor_mode)
                        if candidate < best_cost:
                            best_cost, best_crop = candidate, crop_index
                    costs[cell_index, source_index] = best_cost
                    crop_indices[cell_index, source_index] = best_crop
                    prepared = None
            if progress_callback is not None:
                progress_callback({
                    "completed": source_index + 1,
                    "total": len(sorted_sources),
                    "stage": "detailed_costs",
                })
    descriptor_arrays = (target_descriptors if settings.descriptor_mode == "multiscale"
                         else (target_descriptors,))
    for array in (*descriptor_arrays, target_means, costs, crop_indices):
        array.setflags(write=False)
    return CostCalculation(
        source_ids=ids,
        cell_bounds=bounds,
        target_descriptors=target_descriptors,
        target_cell_mean_linear=target_means,
        target_cell_mean_lab=target_lab_means,
        costs=costs,
        crop_indices=crop_indices,
        crop_options=tuple(crop_options),
        blend_strength=strength,
        descriptor_mode=settings.descriptor_mode,
        image_mode=settings.image_mode,
        correction_method=settings.correction_method,
        correction_scope=settings.correction_scope,
        correction_version=CORRECTION_VERSION,
    )


def _assignment_costs(costs: np.ndarray, rows: Sequence[int],
                      columns: Sequence[int],
                      cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[float, ...]] | None = None
                      ) -> tuple[float, ...]:
    if not rows:
        return ()
    key = (tuple(rows), tuple(columns))
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    row_indices, column_indices = linear_sum_assignment(costs[np.ix_(rows, columns)])
    result = tuple(float(costs[rows[row], columns[column]])
                   for row, column in zip(row_indices, column_indices))
    if cache is not None:
        cache[key] = result
    return result


def _objective(costs: np.ndarray, rows: Sequence[int], columns: Sequence[int],
               cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[float, ...]] | None = None
               ) -> Fraction:
    return sum((Fraction.from_float(value)
                for value in _assignment_costs(costs, rows, columns, cache)),
               Fraction())


def _stable_assignment(costs: np.ndarray, source_ids: tuple[str, ...],
                       cancel_event: object | None = None) -> tuple[int, ...]:
    row_count, column_count = costs.shape
    if row_count == 0:
        raise LayoutError("Cannot assign zero target cells")
    if column_count < row_count:
        raise LayoutError("Eligible source count must be at least the cell count")
    available = list(range(column_count))
    rows = list(range(row_count))
    subproblem_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[float, ...]] = {}
    optimum = _objective(costs, rows, available, subproblem_cache)
    chosen: list[int] = []
    for row in rows:
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        selected = None
        for column in sorted(available, key=lambda index: source_ids[index]):
            remaining_columns = [item for item in available if item != column]
            remaining_rows = list(range(row + 1, row_count))
            remaining_costs = _assignment_costs(costs, remaining_rows, remaining_columns,
                                                subproblem_cache)
            candidate_total = sum((Fraction.from_float(value) for value in remaining_costs),
                                  Fraction.from_float(float(costs[row, column])))
            if candidate_total == optimum:
                selected = column
                optimum = sum((Fraction.from_float(value) for value in remaining_costs), Fraction())
                break
        if selected is None:
            raise LayoutError("Could not resolve a stable optimal assignment")
        chosen.append(selected)
        available.remove(selected)
    return tuple(chosen)


def _validate_solver_settings(matching_algorithm: str, source_reuse_limit: str,
                              swap_iteration_limit: int = 100) -> None:
    if matching_algorithm not in ("exact", "greedy", "greedy_swaps", "sparse", "ranked_grayscale", "mean_oklab_pca"):
        raise LayoutError("matching_algorithm must be 'exact', 'greedy', 'greedy_swaps', 'sparse', 'ranked_grayscale', or 'mean_oklab_pca'")
    if source_reuse_limit not in ("one", "two", "three", "unlimited"):
        raise LayoutError("source_reuse_limit must be 'one', 'two', 'three', or 'unlimited'")
    if (isinstance(swap_iteration_limit, bool)
            or not isinstance(swap_iteration_limit, Integral)
            or swap_iteration_limit < 0):
        raise LayoutError("swap_iteration_limit must be a non-negative integer")


def _validate_sparse_settings(sparse_candidate_count: int, sparse_fallback: str) -> None:
    if (isinstance(sparse_candidate_count, bool)
            or not isinstance(sparse_candidate_count, Integral)
            or not 1 <= sparse_candidate_count <= MAX_SPARSE_K):
        raise LayoutError(f"sparse_candidate_count must be an integer from 1 to {MAX_SPARSE_K}")
    if sparse_fallback not in ("greedy_swaps", "none"):
        raise LayoutError("sparse_fallback must be 'greedy_swaps' or 'none'")


def _validate_ranked_settings(ranked_candidate_window: int) -> None:
    if (isinstance(ranked_candidate_window, bool)
            or not isinstance(ranked_candidate_window, Integral)
            or not 1 <= ranked_candidate_window <= MAX_RANKED_CANDIDATE_WINDOW):
        raise LayoutError(
            f"ranked_candidate_window must be an integer from 1 to {MAX_RANKED_CANDIDATE_WINDOW}"
        )


def _actual_coarse_crop_descriptors(crop: Crop, cell: CropBounds,
                                    tile_fit_mode: str, prepared_source: np.ndarray,
                                    target_mean: np.ndarray | None, strength: float,
                                    chunk_pixels: int, image_mode: str = "full_color",
                                    correction_method: str = "linear_blend",
                                    target_lab_mean: np.ndarray | None = None
                                    ) -> tuple[np.ndarray, np.ndarray]:
    cropped = np.ascontiguousarray(prepared_source[
        crop.bounds.y0:crop.bounds.y1, crop.bounds.x0:crop.bounds.x1,
    ])
    rendered = _cover_resize_for_cell(cropped, cell.width, cell.height, tile_fit_mode)
    full_bounds = CropBounds(0, 0, rendered.shape[1], rendered.shape[0])
    return tuple(
        _descriptor_for_scale(rendered, full_bounds, target_mean, strength,
                              chunk_pixels, parts, image_mode, correction_method,
                              target_lab_mean)
        for parts in (1, 2)
    )


def _sparse_source_geometry(source_shape: tuple[int, int], layout: LayoutResult,
                            item_metadata: dict) -> tuple[tuple[int, int], tuple[Crop, ...]]:
    height, width = source_shape
    aspect = layout.grid.nominal_aspect
    if layout.tile_fit_mode == "pad":
        turns = effective_rotation_quarter_turns(width, height, aspect)
    else:
        rotation_mode = item_metadata.get("rotation_mode", "automatic")
        if rotation_mode not in ("automatic", "explicit"):
            raise LayoutError("Invalid rotation_mode metadata")
        turns = effective_rotation_quarter_turns(
            width, height, aspect,
            item_metadata.get("effective_rotation_quarter_turns")
            if rotation_mode == "explicit" else None,
        )
    if turns % 2:
        width, height = height, width
    if layout.tile_fit_mode == "pad":
        source_aspect = width / height
        if abs(source_aspect - aspect) > 1e-12:
            if source_aspect > aspect:
                height = max(height, int(round(width / aspect)))
            else:
                width = max(width, int(round(height * aspect)))
        options = tuple(Crop(CropBounds(0, 0, width, height), width, height,
                             aspect, position) for position in _CROP_TIE_ORDER)
    elif item_metadata.get("crop_mode", "automatic") == "fixed":
        tile_aspect = item_metadata.get("tile_aspect")
        if not isinstance(tile_aspect, Real) or abs(float(tile_aspect) - aspect) > 1e-9:
            raise LayoutError("Fixed crop is incompatible with the selected tile aspect")
        fixed = fixed_crop_bounds(
            width, height, aspect, item_metadata.get("crop_x"),
            item_metadata.get("crop_y"), item_metadata.get("crop_width"),
            item_metadata.get("crop_height"),
        )
        options = (Crop(fixed, width, height, aspect, "fixed"),)
    else:
        crops = {crop.position: crop for crop in all_crop_positions(width, height, aspect)}
        options = tuple(crops[position] for position in _CROP_TIE_ORDER)
    return (height, width), options


def _ranked_source_working_bytes(source_shape: tuple[int, int], layout: LayoutResult,
                                 metadata: dict, *, include_rgb: bool) -> int:
    height, width = source_shape
    working_bytes = _source_working_bytes(width, height, layout, include_rgb=include_rgb)
    if layout.tile_fit_mode != "fill":
        return working_bytes
    _, options = _sparse_source_geometry(source_shape, layout, metadata)
    crop = next((option for option in options if option.position == "center"), options[0])
    aspect = crop.width / crop.height
    largest_cell = max(cell.width * cell.height for cell in layout.cells)
    largest_resize = max(
        (max(cell.width, int(round(cell.height * aspect))) * cell.height
         if aspect > cell.width / cell.height else
         cell.width * max(cell.height, int(round(cell.width / aspect))))
        for cell in layout.cells
    )
    return working_bytes + max(0, largest_resize - largest_cell) * 12


def _coarse_descriptor_cost(target_descriptors: tuple[np.ndarray, np.ndarray],
                            source_descriptors: tuple[np.ndarray, np.ndarray]) -> float:
    return (0.625 * _cost(target_descriptors[0], source_descriptors[0])
            + 0.375 * _cost(target_descriptors[1], source_descriptors[1]))


def _source_capacity(limit: str, slot_count: int) -> int:
    if limit == "one":
        return 1
    if limit == "unlimited":
        return slot_count
    if limit == "two":
        return min(2, slot_count)
    if limit == "three":
        return min(3, slot_count)
    return 1


def _source_capacities(limit: str, source_count: int, slot_count: int) -> tuple[int, ...]:
    capacity = _source_capacity(limit, slot_count)
    return tuple(capacity for _ in range(source_count))


def source_reuse_is_infeasible(source_count: int, slot_count: int, limit: str) -> bool:
    if limit == "one":
        return source_count < slot_count
    if source_count == 0:
        return True
    return sum(_source_capacities(limit, source_count, slot_count)) < slot_count


def _has_complete_sparse_matching(candidates: Sequence[Sequence[int]],
                                 source_count: int,
                                 capacities: Sequence[int] | None = None) -> bool:
    row_count = len(candidates)
    if row_count == 0:
        return False
    if capacities is None:
        if source_count < row_count:
            return False
        rows = [row for row, columns in enumerate(candidates) for _ in columns]
        columns = [column for choices in candidates for column in choices]
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)),
                           shape=(row_count, source_count))
    else:
        node_offsets = []
        offset = 0
        for capacity in capacities:
            node_offsets.append(offset)
            offset += capacity
        rows = []
        columns = []
        for row, choices in enumerate(candidates):
            for source_index in choices:
                start = node_offsets[source_index]
                for node_index in range(start, start + capacities[source_index]):
                    rows.append(row)
                    columns.append(node_index)
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)),
                           shape=(row_count, offset))
    matching = maximum_bipartite_matching(graph, perm_type="column")
    return int(np.count_nonzero(matching >= 0)) == row_count


def capacity_offset(source_index: int, capacities: Sequence[int]) -> int:
    return sum(capacities[:source_index])


def _expanded_sparse_candidates(rankings: Sequence[Sequence[int]], source_count: int,
                                initial_k: int,
                                capacities: Sequence[int] | None = None,
                                max_edges: int = MAX_SPARSE_EDGE_COUNT,
                                time_limit_seconds: float = MAX_SPARSE_SOLVER_SECONDS
                                ) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    candidate_count = min(source_count, int(initial_k), MAX_SPARSE_K)
    maximum_k = min(source_count, MAX_SPARSE_K)
    deadline = time.perf_counter() + time_limit_seconds
    attempted = []
    while True:
        if time.perf_counter() >= deadline:
            raise LayoutError("Sparse expansion time budget exhausted before feasibility")
        edge_count = len(rankings) * candidate_count
        if edge_count > max_edges:
            raise LayoutError("Sparse retained-edge budget exhausted before feasibility")
        attempted.append(candidate_count)
        candidates = tuple(tuple(row[:candidate_count]) for row in rankings)
        has_matching = _has_complete_sparse_matching(candidates, source_count, capacities)
        if time.perf_counter() >= deadline:
            raise LayoutError("Sparse expansion time budget exhausted before feasibility")
        if has_matching:
            return candidates, tuple(attempted)
        if candidate_count == source_count:
            raise LayoutError("Sparse candidate graph is proven infeasible after full expansion")
        if candidate_count == maximum_k:
            raise LayoutError("Sparse K expansion budget exhausted before feasibility")
        candidate_count = min(maximum_k, max(candidate_count + 1, 2 * candidate_count))


def _ranked_lstar_bins(pixels: np.ndarray, bounds: CropBounds,
                       chunk_pixels: int) -> np.ndarray:
    """Average linear RGB within each bin before converting that mean to Lab L*."""
    descriptor = np.empty((4, 4), dtype=np.float64)
    for row, (y0, y1) in enumerate(_bin_edges(bounds.height)):
        for column, (x0, x1) in enumerate(_bin_edges(bounds.width)):
            total_linear = np.zeros(3, dtype=np.float64)
            pixel_count = (y1 - y0) * (x1 - x0)
            for image_row in range(bounds.y0 + y0, bounds.y0 + y1):
                start = bounds.x0 + x0
                end = bounds.x0 + x1
                for offset in range(start, end, chunk_pixels):
                    sample = pixels[image_row, offset:min(offset + chunk_pixels, end)]
                    total_linear += srgb_to_linear(sample.astype(np.float64) / 255.0).sum(axis=0)
            mean_linear = total_linear / pixel_count
            descriptor[row, column] = linear_srgb_to_lab(mean_linear)[0]
    return descriptor.reshape(-1)


def _ranked_pca(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = vectors.mean(axis=0, dtype=np.float64)
    centered = vectors - mean
    covariance = centered.T @ centered / max(1, len(vectors))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(-eigenvalues, kind="stable")
    components = eigenvectors[:, order].T.copy()
    for component in components:
        pivot = int(np.argmax(np.abs(component)))
        if component[pivot] < 0.0:
            component *= -1.0
    return centered @ components.T, components


def _oklab_rank_graph(target_vectors: np.ndarray, source_vectors: np.ndarray,
                      source_ids: tuple[str, ...], coordinates: Sequence[tuple[int, int]],
                      window: int, reuse_limit: str, *, cancel_event: object | None = None,
                      profile: dict | None = None):
    """Create and greedily resolve a bounded graph from mean-only inputs."""
    started = time.perf_counter()
    targets = np.asarray(target_vectors, dtype=np.float64)
    sources = np.asarray(source_vectors, dtype=np.float64)
    if (targets.ndim != 2 or sources.ndim != 2 or targets.shape[1:] != (3,)
            or sources.shape[1:] != (3,) or not len(targets) or not len(sources)
            or not np.isfinite(targets).all() or not np.isfinite(sources).all()):
        raise LayoutError("Mean OKLab PCA requires non-empty finite descriptor populations")
    combined = np.concatenate((targets, sources))
    centered = combined - combined.mean(axis=0)
    covariance = centered.T @ centered / len(combined)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if not np.any(np.ptp(combined, axis=0)):
        raise LayoutError("Mean OKLab PCA population has zero variance")
    # A repeated leading eigenvalue has no unique direction. Project the first
    # usable coordinate axis into its eigenspace instead of trusting its basis.
    tolerance = abs(float(eigenvalues[-1])) * 1e-12
    leading = eigenvectors[:, eigenvalues >= eigenvalues[-1] - tolerance]
    projector = leading @ leading.T
    axis = next((projector[:, i] for i in range(3)
                 if np.linalg.norm(projector[:, i]) > 1e-12), np.array([1., 0., 0.]))
    axis = axis / np.linalg.norm(axis)
    maximum = np.max(np.abs(axis))
    pivot = next(i for i in range(3) if maximum - abs(axis[i]) <= 1e-12)
    if axis[pivot] < 0:
        axis = -axis
    projections = centered @ axis
    if profile is not None:
        profile["oklab_pca_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    # Rounding suppresses insignificant numerical noise in nearly equal keys.
    target_order = sorted(range(len(targets)), key=lambda i: (
        round(float(projections[i]), 12), coordinates[i][0], coordinates[i][1], i))
    source_order = sorted(range(len(sources)), key=lambda i: (
        round(float(projections[len(targets) + i]), 12), source_ids[i]))
    if profile is not None:
        profile["oklab_sort_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    width = min(window, len(sources))
    candidates = [None] * len(targets)
    aligned = [0] * len(targets)
    cost_rows = [None] * len(targets)
    for rank, row in enumerate(target_order):
        mapped = round((len(sources) - 1) * rank / (len(targets) - 1)) if len(targets) > 1 else 0
        start = max(0, min(len(sources) - width, mapped - width // 2))
        choices = tuple(source_order[start:start + width])
        candidates[row] = choices
        aligned[row] = source_order[mapped]
        diff = sources[list(choices)] - targets[row]
        cost_rows[row] = np.einsum("ij,ij->i", diff, diff)
    if profile is not None:
        profile["oklab_alignment_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    capacities = list(_source_capacities(reuse_limit, len(sources), len(targets)))
    # Reserve available aligned slots first, so local color choices cannot steal
    # the only rank-aligned slot of a later cell in the common M >= N case.
    reservations = [0] * len(sources)
    reserved_rows = set()
    for row in target_order:
        index = aligned[row]
        if reservations[index] < capacities[index]:
            reservations[index] += 1
            reserved_rows.add(row)
    selected = [-1] * len(targets)
    for row in (*[r for r in target_order if r in reserved_rows],
                *[r for r in target_order if r not in reserved_rows]):
        if cancel_event is not None and cancel_event.is_set():
            raise LayoutError("Assignment solving cancelled")
        if row in reserved_rows:
            reservations[aligned[row]] -= 1
        choices = candidates[row]
        available = (rank for rank, index in enumerate(choices)
                     if capacities[index] > reservations[index])
        rank = min(available, key=lambda i: (float(cost_rows[row][i]),
                                             source_ids[choices[i]]), default=None)
        if rank is None:
            raise LayoutError("Mean OKLab PCA greedy assignment could not fill every cell within the candidate window")
        index = choices[rank]
        selected[row] = index
        capacities[index] -= 1
    for first, second in zip(target_order, target_order[1:]):
        if cancel_event is not None and cancel_event.is_set():
            raise LayoutError("Assignment solving cancelled")
        first_source, second_source = selected[first], selected[second]
        if first_source == second_source:
            continue
        if second_source not in candidates[first] or first_source not in candidates[second]:
            continue
        first_costs = cost_rows[first]
        second_costs = cost_rows[second]
        old_cost = (first_costs[candidates[first].index(first_source)]
                    + second_costs[candidates[second].index(second_source)])
        new_cost = (first_costs[candidates[first].index(second_source)]
                    + second_costs[candidates[second].index(first_source)])
        if new_cost < old_cost:
            selected[first], selected[second] = second_source, first_source
    if profile is not None:
        profile["oklab_assignment_seconds"] = time.perf_counter() - started
    return tuple(candidates), tuple(cost_rows), tuple(target_order), tuple(selected)


def _oklab_cost_calculation(layout: LayoutResult, target_pixels: np.ndarray,
                            source_ids: tuple[str, ...], source_loader: object,
                            settings: AssignmentSettings, *,
                            source_shapes: tuple[tuple[int, int], ...],
                            source_metadata: tuple[dict, ...] = (),
                            source_release: object | None = None,
                            cancel_event: object | None = None,
                            progress_callback: object | None = None,
                            cost_profile: dict | None = None) -> CostCalculation:
    bounds = target_cell_bounds(layout, target_pixels)
    target_means = np.stack([_mean_linear(target_pixels[b.y0:b.y1, b.x0:b.x1],
                                          settings.descriptor_chunk_pixels,
                                          cancel_check=cancel_event.is_set if cancel_event is not None else None)
                             for b in bounds])
    target_lab = np.stack([_mean_lab(target_pixels[b.y0:b.y1, b.x0:b.x1],
                                    settings.descriptor_chunk_pixels,
                                    cancel_check=cancel_event.is_set if cancel_event is not None else None)
                           for b in bounds])
    targets = linear_srgb_to_oklab(target_means)
    sources = np.empty((len(source_ids), 3), dtype=np.float64)
    options_list = []
    crop_choices = []
    for index, source_id in enumerate(source_ids):
        if cancel_event is not None and cancel_event.is_set():
            raise LayoutError("Cost construction cancelled")
        metadata = source_metadata[index] if index < len(source_metadata) else {}
        _, options = _sparse_source_geometry(source_shapes[index], layout, metadata)
        options_list.append(options)
        # The canonical center (or the sole fixed/pad crop) represents a source.
        crop_index = next((i for i, crop in enumerate(options) if crop.position == "center"), 0)
        crop_choices.append(crop_index)
        try:
            source = _validate_rgb(source_loader(index), f"Source {source_id}")
            if source.shape[:2] != source_shapes[index]:
                raise LayoutError("Source dimensions changed during mean OKLab calculation")
            if layout.tile_fit_mode == "pad":
                prepared = pad_tile_rgb(source, layout.grid.nominal_aspect)
            else:
                turns = effective_rotation_quarter_turns(
                    source.shape[1], source.shape[0], layout.grid.nominal_aspect,
                    metadata.get("effective_rotation_quarter_turns")
                    if metadata.get("rotation_mode", "automatic") == "explicit" else None)
                prepared = rotate_source_for_effective_shape(source, turns)
            crop = options[crop_index].bounds
            mean = _mean_linear(prepared[crop.y0:crop.y1, crop.x0:crop.x1],
                                settings.descriptor_chunk_pixels,
                                cancel_check=cancel_event.is_set if cancel_event is not None else None)
            sources[index] = linear_srgb_to_oklab(mean)
            del source, prepared
        finally:
            if callable(source_release):
                source_release(index)
        if progress_callback is not None:
            progress_callback({"completed": index + 1, "total": len(source_ids),
                               "stage": "oklab_descriptors"})
    candidates, costs, order, selected = _oklab_rank_graph(
        targets, sources, source_ids, [(cell.row, cell.column) for cell in layout.cells],
        settings.oklab_candidate_window, settings.source_reuse_limit,
        cancel_event=cancel_event, profile=cost_profile)
    crops = tuple(np.asarray([crop_choices[index] for index in row], dtype=np.uint8)
                  for row in candidates)
    for array in (*costs, *crops, targets, target_means, target_lab):
        array.setflags(write=False)
    return CostCalculation(
        source_ids=source_ids, cell_bounds=bounds, target_descriptors=targets,
        target_cell_mean_linear=target_means, target_cell_mean_lab=target_lab,
        costs=costs, crop_indices=crops, crop_options=tuple(options_list),
        blend_strength=float(settings.blend_strength), descriptor_mode=settings.descriptor_mode,
        image_mode="full_color", correction_method=settings.correction_method,
        correction_scope=settings.correction_scope, ranked_candidates=candidates,
        ranked_target_order=order, ranked_preselection=selected,
        ranked_source_reuse_limit=settings.source_reuse_limit,
        oklab_candidate_window=settings.oklab_candidate_window,
        source_crop_metadata=tuple(
            dict(metadata, source_id=source_ids[index])
            for index, metadata in enumerate(source_metadata)
            if metadata.get("crop_mode") in ("fixed", "pad")
            or metadata.get("rotation_mode") == "explicit"))


def _ranked_cost_calculation(
        layout: LayoutResult, target_pixels: np.ndarray, source_ids: tuple[str, ...],
        source_loader: object, settings: AssignmentSettings, *,
        source_shapes: tuple[tuple[int, int], ...],
        source_metadata: tuple[dict, ...] = (),
        source_release: object | None = None,
        cancel_event: object | None = None,
        progress_callback: object | None = None) -> CostCalculation:
    """Build fixed-window PCA-ranked grayscale edges without an M-by-N matrix."""
    bounds = target_cell_bounds(layout, target_pixels)
    cell_count, source_count = len(bounds), len(source_ids)
    if source_reuse_is_infeasible(source_count, cell_count, settings.source_reuse_limit):
        raise LayoutError(
            "ranked_grayscale capacity infeasible: "
            f"N={source_count} sources, M={cell_count} cells, "
            f"source_reuse_limit='{settings.source_reuse_limit}'"
        )

    def cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())

    target_vectors = np.stack(tuple(
        _ranked_lstar_bins(target_pixels, cell, settings.descriptor_chunk_pixels)
        for cell in bounds
    ))
    crop_options: list[tuple[Crop, ...]] = []
    canonical_crop_indices = []
    cell_sizes = tuple(dict.fromkeys((cell.width, cell.height) for cell in layout.cells))
    size_indices = {size: index for index, size in enumerate(cell_sizes)}
    source_vectors = np.empty((len(cell_sizes), source_count, 16), dtype=np.float64)
    for source_index, source_id in enumerate(source_ids):
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        metadata = source_metadata[source_index] if source_index < len(source_metadata) else {}
        _, options = _sparse_source_geometry(source_shapes[source_index], layout, metadata)
        crop_options.append(options)
        canonical_crop_indices.append(next(
            (index for index, crop in enumerate(options) if crop.position == "center"), 0,
        ))
        try:
            source = _validate_rgb(source_loader(source_index), f"Source {source_id}")
            if source.shape[:2] != source_shapes[source_index]:
                raise LayoutError("Source dimensions changed during ranked candidate calculation")
            if layout.tile_fit_mode == "pad":
                prepared = pad_tile_rgb(source, layout.grid.nominal_aspect)
            else:
                turns = effective_rotation_quarter_turns(
                    source.shape[1], source.shape[0], layout.grid.nominal_aspect,
                    metadata.get("effective_rotation_quarter_turns")
                    if metadata.get("rotation_mode", "automatic") == "explicit" else None,
                )
                prepared = rotate_source_for_effective_shape(source, turns)
            canonical_crop = next((crop for crop in options if crop.position == "center"), options[0])
            crop = canonical_crop.bounds
            cropped = np.ascontiguousarray(prepared[crop.y0:crop.y1, crop.x0:crop.x1])
            for size_index, (width, height) in enumerate(cell_sizes):
                fitted = resize_fitted_tile(cropped, width, height, layout.tile_fit_mode)
                source_vectors[size_index, source_index] = _ranked_lstar_bins(
                    fitted, CropBounds(0, 0, width, height), settings.descriptor_chunk_pixels,
                )
            del source, prepared, cropped, fitted
        finally:
            if callable(source_release):
                source_release(source_index)
        if progress_callback is not None:
            progress_callback({"completed": source_index + 1, "total": source_count,
                               "stage": "ranked_descriptors"})

    combined = np.concatenate((target_vectors, source_vectors.reshape(-1, 16)), axis=0)
    projected, _ = _ranked_pca(combined)
    target_projection = projected[:cell_count]
    source_projection = projected[cell_count:].reshape(len(cell_sizes), source_count, 16)
    target_order = sorted(
        range(cell_count),
        key=lambda row: (float(target_projection[row, 0]), tuple(target_vectors[row]),
                         layout.cells[row].row, layout.cells[row].column),
    )
    source_orders = tuple(
        sorted(
            range(source_count),
            key=lambda index: (float(source_projection[size_index, index, 0]),
                               tuple(source_vectors[size_index, index]), source_ids[index]),
        )
        for size_index in range(len(cell_sizes))
    )
    window = min(settings.ranked_candidate_window, source_count)
    candidates: list[tuple[int, ...] | None] = [None] * cell_count
    for target_rank, row in enumerate(target_order):
        if source_count == 1 or cell_count == 1:
            mapped = 0
        else:
            mapped = round((source_count - 1) * target_rank / (cell_count - 1))
        start = max(0, min(source_count - window, mapped - window // 2))
        end = start + window
        cell = layout.cells[row]
        source_order = source_orders[size_indices[(cell.width, cell.height)]]
        candidates[row] = tuple(source_order[rank] for rank in range(start, end))
    candidate_rows = tuple(row for row in candidates if row is not None)
    cost_rows = [np.empty(window, dtype=np.float64) for _ in range(cell_count)]
    crop_rows = [np.empty(window, dtype=np.uint8) for _ in range(cell_count)]
    for row, choices in enumerate(candidate_rows):
        cell = layout.cells[row]
        size_index = size_indices[(cell.width, cell.height)]
        for rank, source_index in enumerate(choices):
            difference = target_vectors[row] - source_vectors[size_index, source_index]
            cost_rows[row][rank] = float(np.dot(difference, difference) / 16.0)
            crop_rows[row][rank] = canonical_crop_indices[source_index]
    costs = tuple(cost_rows)
    crop_indices = tuple(crop_rows)
    preselection = _ranked_assignment(
        costs, candidate_rows, source_ids, settings.source_reuse_limit,
        cancel_event,
    )
    target_means = np.stack(tuple(
        _mean_linear(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                     settings.descriptor_chunk_pixels) for cell in bounds
    ))
    target_lab_means = np.stack(tuple(
        _mean_lab(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                  settings.descriptor_chunk_pixels) for cell in bounds
    ))
    for array in (*costs, *crop_indices, target_vectors, target_means, target_lab_means):
        array.setflags(write=False)
    return CostCalculation(
        source_ids=source_ids, cell_bounds=bounds,
        target_descriptors=target_vectors.reshape(cell_count, 4, 4, 1),
        target_cell_mean_linear=target_means, target_cell_mean_lab=target_lab_means,
        costs=costs, crop_indices=crop_indices, crop_options=tuple(crop_options),
        blend_strength=0.0, descriptor_mode="4x4", image_mode="grayscale",
        correction_scope=settings.correction_scope,
        ranked_candidates=candidate_rows,
        ranked_candidate_window=settings.ranked_candidate_window,
        ranked_target_order=tuple(target_order),
        ranked_preselection=preselection,
        ranked_source_reuse_limit=settings.source_reuse_limit,
        source_crop_metadata=tuple(
            dict(metadata, source_id=source_ids[index])
            for index, metadata in enumerate(source_metadata)
            if metadata.get("crop_mode") == "fixed"
            or metadata.get("rotation_mode") == "explicit"
            or metadata.get("crop_mode") == "pad"
        ),
    )


def _sparse_cost_calculation(layout: LayoutResult, target_pixels: np.ndarray,
                             source_ids: tuple[str, ...], source_loader: object,
                             settings: AssignmentSettings,
                             *, cancel_event: object | None = None,
                             progress_callback: object | None = None,
                             source_release: object | None = None,
                             cost_profile: dict | None = None,
                             source_metadata: tuple[dict, ...] = (),
                             source_shapes: tuple[tuple[int, int], ...] = (),
                             source_identities: tuple[str, ...] = (),
                             source_cache_metadata: tuple[str, ...] = (),
                             descriptor_cache: dict | None = None,
                             descriptor_cache_limit: int = 262144,
                             descriptor_cache_stats: dict | None = None,
                             persistent_descriptor_cache: object | None = None) -> CostCalculation:
    calculation_started = time.perf_counter()
    def cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())

    if cancelled():
        raise LayoutError("Cost construction cancelled")
    bounds = target_cell_bounds(layout, target_pixels)
    if any(cell.width < 1 or cell.height < 1 for cell in bounds):
        raise LayoutError("Target crop is too small for the layout: a target cell has zero pixels")
    target_detailed = []
    for cell in bounds:
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        target_detailed.append(_descriptors_for_bounds(
            target_pixels, cell, None, 0.0,
            settings.descriptor_chunk_pixels, settings.descriptor_mode,
            settings.image_mode,
        ))
    target_detailed = tuple(target_detailed)
    if settings.descriptor_mode == "multiscale":
        target_descriptors = tuple(
            np.stack(tuple(descriptors[scale] for descriptors in target_detailed))
            for scale in range(3)
        )
    else:
        target_descriptors = np.stack(target_detailed)
    coarse_targets = []
    for cell in bounds:
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        coarse_targets.append(tuple(
            _descriptor_for_scale(target_pixels, cell, None, 0.0,
                                  settings.descriptor_chunk_pixels, parts,
                                  settings.image_mode)
            for parts in (1, 2)
        ))
    coarse_targets = tuple(coarse_targets)
    target_means = np.stack(tuple(
        _mean_linear(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                     settings.descriptor_chunk_pixels, cancel_check=cancelled)
        for cell in bounds
    ))
    target_lab_means = np.stack(tuple(
        _mean_lab(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                  settings.descriptor_chunk_pixels, cancel_check=cancelled)
        for cell in bounds
    ))
    target_lab_means.setflags(write=False)
    cache = descriptor_cache if descriptor_cache is not None else OrderedDict()
    if not isinstance(cache, dict):
        raise LayoutError("descriptor_cache must be a dictionary")
    if (isinstance(descriptor_cache_limit, bool)
            or not isinstance(descriptor_cache_limit, Integral)
            or descriptor_cache_limit < 1):
        raise LayoutError("descriptor_cache_limit must be an integer of at least 1")
    _normalize_descriptor_cache(cache)
    if descriptor_cache_stats is not None:
        descriptor_cache_stats["bytes"] = _descriptor_cache_bytes(cache)
        descriptor_cache_stats["entries"] = len(cache)
    crop_options = []
    ranked_rows: list[list[tuple[float, str, int]]] = [[] for _ in bounds]
    strength = float(settings.blend_strength)
    matching_strength = strength if settings.correction_scope == "matching" else 0.0
    matching_method = (settings.correction_method
                       if settings.correction_scope == "matching" else "linear_blend")
    for source_index, source_id in enumerate(source_ids):
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        item_metadata = source_metadata[source_index] if source_index < len(source_metadata) else {}
        if source_index < len(source_shapes):
            source_shape = source_shapes[source_index]
        else:
            source = _validate_rgb(source_loader(source_index), f"Source {source_id}")
            source_shape = source.shape[:2]
        prepared_shape, options = _sparse_source_geometry(source_shape, layout, item_metadata)
        crop_options.append(options)
        source_identity = (source_identities[source_index]
                           if source_index < len(source_identities)
                           else source_id)
        source_key_metadata = (source_cache_metadata[source_index]
                               if source_index < len(source_cache_metadata) else "")
        source = None
        prepared = None
        try:
            for cell_index, cell in enumerate(bounds):
                if cancelled():
                    raise LayoutError("Cost construction cancelled")
                best_score = math.inf
                for crop_index, crop in enumerate(options):
                    if cancelled():
                        raise LayoutError("Cost construction cancelled")
                    key = _sparse_descriptor_key(
                        source_identity, source_key_metadata, crop, crop_index,
                        cell, layout, settings, "coarse", matching_strength,
                        matching_method, target_means[cell_index],
                        target_lab_means[cell_index],
                    )
                    coarse_descriptor = _get_sparse_descriptor(
                        key, "coarse", settings, cache, int(descriptor_cache_limit),
                        descriptor_cache_stats, persistent_descriptor_cache,
                    )
                    if coarse_descriptor is None:
                        if source is None:
                            source = _validate_rgb(source_loader(source_index), f"Source {source_id}")
                            if source.shape[:2] != source_shape:
                                raise LayoutError("Source dimensions changed after descriptor-cache lookup")
                            prepared = (pad_tile_rgb(source, layout.grid.nominal_aspect)
                                        if layout.tile_fit_mode == "pad"
                                        else rotate_source_for_effective_shape(
                                            source, effective_rotation_quarter_turns(
                                                source.shape[1], source.shape[0],
                                                layout.grid.nominal_aspect,
                                                item_metadata.get("effective_rotation_quarter_turns")
                                                if item_metadata.get("rotation_mode", "automatic") == "explicit"
                                                else None,
                                            )))
                            if prepared.shape[:2] != prepared_shape:
                                raise LayoutError("Source crop geometry changed after cache lookup")
                        coarse_descriptor = _actual_coarse_crop_descriptors(
                            crop, cell, layout.tile_fit_mode, prepared,
                            target_means[cell_index] if matching_strength else None,
                            matching_strength, settings.descriptor_chunk_pixels,
                            settings.image_mode, matching_method,
                            target_lab_means[cell_index],
                        )
                        _put_sparse_descriptor(
                            key, coarse_descriptor, source_identity, settings, cache,
                            int(descriptor_cache_limit), descriptor_cache_stats,
                            persistent_descriptor_cache,
                        )
                    score = _coarse_descriptor_cost(coarse_targets[cell_index],
                                                    coarse_descriptor)
                    if score < best_score:
                        best_score = score
                ranked_rows[cell_index].append((best_score, source_id, source_index))
        finally:
            if source is not None and callable(source_release):
                source_release(source_index)
            if progress_callback is not None:
                progress_callback({
                    "completed": source_index + 1,
                    "total": len(source_ids),
                    "stage": "coarse_costs",
                })
    rankings = tuple(tuple(index for _, _, index in sorted(row))
                     for row in ranked_rows)
    capacities = _source_capacities(
        settings.source_reuse_limit, len(source_ids), len(bounds),
    )
    if settings.source_reuse_limit == "unlimited":
        candidate_count = min(len(source_ids), settings.sparse_candidate_count)
        candidates = tuple(tuple(row[:candidate_count]) for row in rankings)
        attempted_k = (candidate_count,)
    else:
        candidates, attempted_k = _expanded_sparse_candidates(
            rankings, len(source_ids), settings.sparse_candidate_count, capacities,
        )
    costs = np.full((len(bounds), len(source_ids)), np.nan, dtype=np.float64)
    crop_indices = np.full((len(bounds), len(source_ids)), 255, dtype=np.uint8)
    retained_by_source = {
        column: tuple(row for row, choices in enumerate(candidates) if column in choices)
        for column in range(len(source_ids))
    }
    for source_index, cell_indices in retained_by_source.items():
        if not cell_indices:
            continue
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        item_metadata = source_metadata[source_index] if source_index < len(source_metadata) else {}
        source_shape = (source_shapes[source_index] if source_index < len(source_shapes)
                        else None)
        source_identity = (source_identities[source_index]
                           if source_index < len(source_identities)
                           else source_ids[source_index])
        source_key_metadata = (source_cache_metadata[source_index]
                               if source_index < len(source_cache_metadata) else "")
        source = None
        prepared = None
        try:
            options = crop_options[source_index]
            for cell_index in cell_indices:
                if cancelled():
                    raise LayoutError("Cost construction cancelled")
                best_cost = math.inf
                best_crop = 0
                cell = bounds[cell_index]
                target_descriptor = (
                    tuple(scale[cell_index] for scale in target_descriptors)
                    if settings.descriptor_mode == "multiscale"
                    else target_descriptors[cell_index]
                )
                for crop_index, crop in enumerate(options):
                    if cancelled():
                        raise LayoutError("Cost construction cancelled")
                    key = _sparse_descriptor_key(
                        source_identity, source_key_metadata, crop, crop_index,
                        cell, layout, settings, "detailed", matching_strength,
                        matching_method, target_means[cell_index],
                        target_lab_means[cell_index],
                    )
                    descriptor = _get_sparse_descriptor(
                        key, "detailed", settings, cache, int(descriptor_cache_limit),
                        descriptor_cache_stats, persistent_descriptor_cache,
                    )
                    if descriptor is None:
                        if source is None:
                            source = _validate_rgb(source_loader(source_index),
                                                  f"Source {source_ids[source_index]}")
                            if source_shape is not None and source.shape[:2] != source_shape:
                                raise LayoutError("Source dimensions changed after descriptor-cache lookup")
                            source_shape = source.shape[:2]
                            prepared_shape, _ = _sparse_source_geometry(
                                source_shape, layout, item_metadata,
                            )
                            if layout.tile_fit_mode == "pad":
                                prepared = pad_tile_rgb(source, layout.grid.nominal_aspect)
                            else:
                                prepared = rotate_source_for_effective_shape(
                                    source, effective_rotation_quarter_turns(
                                        source.shape[1], source.shape[0],
                                        layout.grid.nominal_aspect,
                                        item_metadata.get("effective_rotation_quarter_turns")
                                        if item_metadata.get("rotation_mode", "automatic") == "explicit"
                                        else None,
                                    ))
                            if prepared.shape[:2] != prepared_shape:
                                raise LayoutError("Source crop geometry changed after cache lookup")
                        descriptor = _actual_crop_descriptor(
                            source, crop, cell,
                            target_means[cell_index] if matching_strength else None,
                            matching_strength, settings.descriptor_chunk_pixels,
                            layout.tile_fit_mode, layout.grid.nominal_aspect,
                            prepared_source=prepared,
                            descriptor_mode=settings.descriptor_mode,
                            image_mode=settings.image_mode,
                            correction_method=matching_method,
                            target_lab_mean=target_lab_means[cell_index],
                        )
                        _put_sparse_descriptor(
                            key, descriptor, source_identity, settings, cache,
                            int(descriptor_cache_limit), descriptor_cache_stats,
                            persistent_descriptor_cache,
                        )
                    candidate_cost = _descriptor_cost(
                        target_descriptor, descriptor, settings.descriptor_mode,
                    )
                    if candidate_cost < best_cost:
                        best_cost, best_crop = candidate_cost, crop_index
                costs[cell_index, source_index] = best_cost
                crop_indices[cell_index, source_index] = best_crop
        finally:
            if source is not None and callable(source_release):
                source_release(source_index)
            if progress_callback is not None:
                progress_callback({
                    "completed": source_index + 1,
                    "total": len(source_ids),
                    "stage": "detailed_costs",
                })
    descriptor_arrays = (target_descriptors if settings.descriptor_mode == "multiscale"
                         else (target_descriptors,))
    for array in (*descriptor_arrays, target_means, costs, crop_indices):
        array.setflags(write=False)
    if cost_profile is not None:
        cost_profile["cost_calculation_seconds"] = (
            cost_profile.get("cost_calculation_seconds", 0.0)
            + time.perf_counter() - calculation_started
        )
        cost_profile["sparse_attempted_k"] = attempted_k
        cost_profile["sparse_final_k"] = attempted_k[-1]
        cost_profile["sparse_edge_count"] = sum(map(len, candidates))
    return CostCalculation(
        source_ids=source_ids,
        cell_bounds=bounds,
        target_descriptors=target_descriptors,
        target_cell_mean_linear=target_means,
        target_cell_mean_lab=target_lab_means,
        costs=costs,
        crop_indices=crop_indices,
        crop_options=tuple(crop_options),
        blend_strength=strength,
        descriptor_mode=settings.descriptor_mode,
        sparse_candidates=candidates,
        sparse_attempted_k=attempted_k,
        sparse_final_k=attempted_k[-1],
        image_mode=settings.image_mode,
        correction_method=settings.correction_method,
        correction_scope=settings.correction_scope,
        correction_version=CORRECTION_VERSION,
        source_crop_metadata=tuple(dict(metadata, source_id=source_ids[index])
                                  for index, metadata in enumerate(source_metadata)
                                  if metadata.get("crop_mode") == "fixed"
                                  or metadata.get("rotation_mode") == "explicit"
                                  or metadata.get("crop_mode") == "pad"),
    )


def _minimum_sparse_objective(rows: Sequence[int], columns: Sequence[int],
                              costs: np.ndarray, candidates: Sequence[Sequence[int]],
                              source_ids: tuple[str, ...], deadline: float | None = None
                              ) -> tuple[Fraction, tuple[tuple[int, int], ...]] | None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise LayoutError("Sparse solver time budget exhausted")
    if not rows:
        return Fraction(), ()
    column_positions = {column: index for index, column in enumerate(columns)}
    graph_rows = []
    graph_columns = []
    weights = []
    for local_row, row in enumerate(rows):
        for column in candidates[row]:
            local_column = column_positions.get(column)
            if local_column is None or not np.isfinite(costs[row, column]):
                continue
            graph_rows.append(local_row)
            graph_columns.append(local_column)
            # Every full matching has the same number of edges, so this preserves order
            # while allowing explicit zero-cost edges in SciPy's sparse matcher.
            weights.append(float(costs[row, column]) + 1.0)
    graph = csr_matrix((np.asarray(weights, dtype=np.float64),
                        (graph_rows, graph_columns)), shape=(len(rows), len(columns)))
    try:
        local_rows, local_columns = min_weight_full_bipartite_matching(graph)
    except ValueError:
        return None
    if deadline is not None and time.perf_counter() >= deadline:
        raise LayoutError("Sparse solver time budget exhausted")
    selected = tuple((rows[int(local_row)], columns[int(local_column)])
                     for local_row, local_column in zip(local_rows, local_columns))
    objective = sum((Fraction.from_float(float(costs[row, column]))
                     for row, column in selected), Fraction())
    return objective, selected


def _stable_sparse_assignment(costs: np.ndarray, candidates: Sequence[Sequence[int]],
                              source_ids: tuple[str, ...],
                              cancel_event: object | None = None,
                              deadline: float | None = None
                              ) -> tuple[int, ...] | None:
    row_count, column_count = costs.shape
    if row_count == 0 or column_count < row_count:
        return None
    available = list(range(column_count))
    optimum_result = _minimum_sparse_objective(
        list(range(row_count)), available, costs, candidates, source_ids, deadline,
    )
    if optimum_result is None:
        return None
    optimum = optimum_result[0]
    selected = []
    for row in range(row_count):
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        if deadline is not None and time.perf_counter() >= deadline:
            raise LayoutError("Sparse solver time budget exhausted")
        choice = None
        for column in sorted((candidate for candidate in candidates[row]
                              if candidate in available and np.isfinite(costs[row, candidate])),
                             key=lambda index: source_ids[index]):
            remaining_columns = [item for item in available if item != column]
            remainder = _minimum_sparse_objective(
                list(range(row + 1, row_count)), remaining_columns,
                costs, candidates, source_ids, deadline,
            )
            if remainder is None:
                continue
            total = remainder[0] + Fraction.from_float(float(costs[row, column]))
            if total == optimum:
                choice = column
                optimum = remainder[0]
                break
        if choice is None:
            return None
        selected.append(choice)
        available.remove(choice)
    return tuple(selected)


def _ranked_assignment(costs: np.ndarray, candidates: Sequence[Sequence[int]],
                       source_ids: tuple[str, ...], reuse_limit: str,
                       cancel_event: object | None = None) -> tuple[int, ...]:
    capacities = _source_capacities(reuse_limit, len(source_ids), len(candidates))
    remaining = list(capacities)
    selected = [-1] * len(candidates)
    for row, choices in enumerate(candidates):
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        available = [rank for rank, source_index in enumerate(choices)
                     if remaining[source_index] > 0]
        if not available:
            raise LayoutError(
                "Ranked greedy assignment could not fill every cell within the candidate window"
            )
        rank = min(available, key=lambda index: (
            float(costs[row][index]), source_ids[choices[index]], index,
        ))
        source_index = choices[rank]
        selected[row] = source_index
        remaining[source_index] -= 1
    return tuple(selected)


def _expand_capacity_nodes(costs: np.ndarray, crop_indices: np.ndarray,
                           source_ids: tuple[str, ...], reuse_limit: str,
                           slot_count: int
                           ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[int, ...]]:
    if reuse_limit == "one":
        return costs, crop_indices, source_ids, tuple(range(len(source_ids)))
    capacities = _source_capacities(reuse_limit, len(source_ids), slot_count)
    node_ids = []
    original_indices = []
    for source_index, source_id in enumerate(source_ids):
        for _ in range(capacities[source_index]):
            node_ids.append(source_id)
            original_indices.append(source_index)
    node_columns = tuple(original_indices)
    return (costs[:, node_columns].copy(), crop_indices[:, node_columns].copy(),
            tuple(node_ids), node_columns)


def _collapse_source_counts(source_ids: Sequence[str], node_columns: Sequence[int],
                            node_original_indices: Sequence[int]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for node_index in node_columns:
        source_id = source_ids[node_original_indices[node_index]]
        counts[source_id] = counts.get(source_id, 0) + 1
    return tuple((source_id, counts[source_id]) for source_id in sorted(counts)
                 if counts[source_id] > 1)


def _greedy_assignment(costs: np.ndarray, source_ids: tuple[str, ...],
                       cancel_event: object | None = None) -> tuple[int, ...]:
    row_count, column_count = costs.shape
    if row_count == 0:
        raise LayoutError("Cannot assign zero target cells")
    if column_count < row_count:
        raise LayoutError("Eligible source count must be at least the cell count")
    pairs = []
    for row in range(row_count):
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        pairs.extend((float(costs[row, column]), row, source_ids[column], column)
                     for column in range(column_count))
    pairs.sort()
    selected = [-1] * row_count
    used_sources: set[int] = set()
    remaining = row_count
    for _, row, _, column in pairs:
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        if selected[row] == -1 and column not in used_sources:
            selected[row] = column
            used_sources.add(column)
            remaining -= 1
            if remaining == 0:
                return tuple(selected)
    raise LayoutError("Could not construct a complete assignment")


def _greedy_swaps_assignment(costs: np.ndarray, source_ids: tuple[str, ...],
                             swap_iteration_limit: int,
                             cancel_event: object | None = None) -> tuple[tuple[int, ...], int]:
    selected = list(_greedy_assignment(costs, source_ids, cancel_event))
    total = math.fsum(float(costs[row, column])
                      for row, column in enumerate(selected))
    swaps = 0
    while swaps < swap_iteration_limit:
        improved = False
        for first_slot in range(len(selected)):
            for second_slot in range(first_slot + 1, len(selected)):
                if cancel_event is not None and bool(cancel_event.is_set()):
                    raise LayoutError("Assignment solving cancelled")
                first_source = selected[first_slot]
                second_source = selected[second_slot]
                change = math.fsum((
                    float(costs[first_slot, second_source]),
                    float(costs[second_slot, first_source]),
                    -float(costs[first_slot, first_source]),
                    -float(costs[second_slot, second_source]),
                ))
                new_total = math.fsum((total, change))
                tolerance = 1e-12 * max(1.0, abs(total), abs(new_total))
                if total - new_total > tolerance:
                    selected[first_slot], selected[second_slot] = second_source, first_source
                    total = new_total
                    swaps += 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return tuple(selected), swaps


def _sparse_greedy_swaps_assignment(
        costs: np.ndarray, candidates: Sequence[Sequence[int]],
        source_ids: tuple[str, ...], swap_iteration_limit: int,
    cancel_event: object | None = None,
    deadline: float | None = None) -> tuple[tuple[int, ...], int] | None:
    selected = [-1] * len(candidates)
    owners: dict[int, int] = {}

    def place(row: int, seen_columns: set[int]) -> bool:
        if cancel_event is not None and bool(cancel_event.is_set()):
            raise LayoutError("Assignment solving cancelled")
        if deadline is not None and time.perf_counter() >= deadline:
            raise LayoutError("Sparse solver time budget exhausted")
        ordered = sorted(
            (column for column in candidates[row] if np.isfinite(costs[row, column])),
            key=lambda column: (float(costs[row, column]), source_ids[column], column),
        )
        for column in ordered:
            if column in seen_columns:
                continue
            seen_columns.add(column)
            owner = owners.get(column)
            if owner is None or place(owner, seen_columns):
                owners[column] = row
                selected[row] = column
                return True
        return False

    for row in range(len(candidates)):
        if not place(row, set()):
            return None
    total = math.fsum(float(costs[row, column])
                      for row, column in enumerate(selected))
    swaps = 0
    candidate_sets = tuple(set(choices) for choices in candidates)
    while swaps < swap_iteration_limit:
        improved = False
        for first in range(len(selected)):
            for second in range(first + 1, len(selected)):
                if cancel_event is not None and bool(cancel_event.is_set()):
                    raise LayoutError("Assignment solving cancelled")
                if deadline is not None and time.perf_counter() >= deadline:
                    raise LayoutError("Sparse solver time budget exhausted")
                first_column, second_column = selected[first], selected[second]
                if (second_column not in candidate_sets[first]
                        or first_column not in candidate_sets[second]):
                    continue
                change = math.fsum((float(costs[first, second_column]),
                                    float(costs[second, first_column]),
                                    -float(costs[first, first_column]),
                                    -float(costs[second, second_column])))
                if change < -1e-12 * max(1.0, abs(total)):
                    selected[first], selected[second] = second_column, first_column
                    total = math.fsum((total, change))
                    swaps += 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return tuple(selected), swaps


def _score(total_cost: float, cell_count: int, *, scale: float = 30.0) -> tuple[float, float]:
    rmse = math.sqrt(total_cost / cell_count)
    return rmse, 100.0 * max(0.0, 1.0 - rmse / scale)


def solve_assignment(layout: LayoutResult, target_id: str,
                     calculation: CostCalculation,
                     *, matching_algorithm: str = "exact", source_reuse_limit: str = "one",
                     swap_iteration_limit: int = 100,
                     sparse_candidate_count: int = 20,
                     sparse_fallback: str = "greedy_swaps",
                     cancel_event: object | None = None) -> AssignmentResult:
    _validate_solver_settings(matching_algorithm, source_reuse_limit, swap_iteration_limit)
    _validate_sparse_settings(sparse_candidate_count, sparse_fallback)
    if not isinstance(target_id, str) or not target_id.strip():
        raise LayoutError("Target needs a non-empty stable target_id")
    if not isinstance(calculation, CostCalculation):
        raise LayoutError("calculation must be a CostCalculation instance")
    if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
        raise LayoutError("cancel_event must provide is_set()")
    if cancel_event is not None and bool(cancel_event.is_set()):
        raise LayoutError("Assignment solving cancelled")
    if calculation.cost_version != COST_VERSION:
        raise LayoutError("Cost calculation uses an unsupported cost version")
    if calculation.descriptor_version != DESCRIPTOR_VERSION:
        raise LayoutError("Cost calculation uses an unsupported descriptor version")
    if calculation.descriptor_mode not in ("4x4", "multiscale"):
        raise LayoutError("Cost calculation uses an unsupported descriptor mode")
    if calculation.image_mode not in ("full_color", "grayscale"):
        raise LayoutError("Cost calculation uses an unsupported image mode")
    ranked_mode = matching_algorithm in ("ranked_grayscale", "mean_oklab_pca")
    if ranked_mode:
        if (not isinstance(calculation.costs, tuple) or not calculation.costs
                or any(not isinstance(row, np.ndarray) or row.dtype != np.float64
                       or row.ndim != 1 for row in calculation.costs)
                or not isinstance(calculation.crop_indices, tuple)
                or len(calculation.crop_indices) != len(calculation.costs)
                or any(not isinstance(row, np.ndarray) or row.dtype != np.uint8
                       or row.ndim != 1 or len(row) != len(calculation.costs[index])
                       for index, row in enumerate(calculation.crop_indices))):
            raise LayoutError("Ranked costs and crop indices must be stored as compact per-cell rows")
        costs = _RankedRowsView(calculation.costs)
        crop_indices = _RankedRowsView(calculation.crop_indices)
    else:
        costs = calculation.costs
        crop_indices = calculation.crop_indices
        if (not isinstance(costs, np.ndarray) or costs.dtype != np.float64
                or costs.ndim != 2 or costs.shape[0] == 0
                or costs.shape[1] != len(calculation.source_ids)):
            raise LayoutError("Cost calculation must contain a float64 cost matrix")
    if costs.shape[0] == 0:
        raise LayoutError("Cost calculation must contain at least one target cell")
    if (any(not isinstance(source_id, str) or not source_id.strip()
            for source_id in calculation.source_ids)
            or len(set(calculation.source_ids)) != len(calculation.source_ids)):
        raise LayoutError("Cost calculation must have unique, non-empty source IDs")
    sparse_candidates = calculation.sparse_candidates
    ranked_candidates = calculation.ranked_candidates
    if ranked_mode:
        expected_mode = "grayscale" if matching_algorithm == "ranked_grayscale" else "full_color"
        window = (calculation.ranked_candidate_window if matching_algorithm == "ranked_grayscale"
                  else calculation.oklab_candidate_window)
        if (calculation.image_mode != expected_mode
                or (matching_algorithm == "ranked_grayscale" and calculation.descriptor_mode != "4x4")
                or (matching_algorithm == "ranked_grayscale" and calculation.blend_strength != 0.0)
                or (matching_algorithm == "mean_oklab_pca"
                    and calculation.correction_scope == "matching" and calculation.blend_strength != 0.0)
                or ranked_candidates is None
                or len(ranked_candidates) != costs.shape[0]
                or any(len(row) != costs.shape[1] for row in ranked_candidates)
                or any(not isinstance(index, Integral) or isinstance(index, bool)
                       or not 0 <= index < len(calculation.source_ids)
                       for row in ranked_candidates for index in row)
                or any(len(set(row)) != len(row) for row in ranked_candidates)
                or isinstance(window, bool) or not isinstance(window, Integral)
                or not 1 <= window <= MAX_RANKED_CANDIDATE_WINDOW
                or any(len(row) != min(window, len(calculation.source_ids))
                       for row in ranked_candidates)):
            raise LayoutError("Ranked calculation has invalid candidate metadata")
        if (len(calculation.ranked_target_order) != costs.shape[0]
                or set(calculation.ranked_target_order) != set(range(costs.shape[0]))):
            raise LayoutError("Ranked grayscale calculation has invalid target rank metadata")
        if (len(calculation.ranked_preselection) != costs.shape[0]
                or any(index not in ranked_candidates[row]
                       for row, index in enumerate(calculation.ranked_preselection))):
            raise LayoutError("Ranked grayscale calculation has invalid greedy assignment metadata")
        if any(not np.isfinite(row).all() or np.any(row < 0.0)
               for row in calculation.costs):
            raise LayoutError("Ranked grayscale costs must be finite and non-negative")
    if matching_algorithm == "sparse":
        if (sparse_candidates is None or len(sparse_candidates) != costs.shape[0]
            or any(not isinstance(choices, Sequence) for choices in sparse_candidates)):
            raise LayoutError("Sparse matching requires a sparse cost calculation")
        if any(not choices for choices in sparse_candidates):
            raise LayoutError("Sparse candidate graph must include an edge for every cell")
        source_count = costs.shape[1]
        final_k = calculation.sparse_final_k
        attempted_k = calculation.sparse_attempted_k
        if (isinstance(final_k, bool) or not isinstance(final_k, Integral)
                or not 1 <= final_k <= source_count
                or not isinstance(attempted_k, tuple) or not attempted_k
                or any(isinstance(value, bool) or not isinstance(value, Integral)
                       or not 1 <= value <= source_count for value in attempted_k)
                or attempted_k[-1] != final_k
                or any(later <= earlier for earlier, later in zip(attempted_k, attempted_k[1:]))
                or attempted_k[0] != min(sparse_candidate_count, source_count)
                or any(len(choices) != final_k for choices in sparse_candidates)):
            raise LayoutError("Sparse candidate K metadata does not match the candidate graph")
        expected_k = min(sparse_candidate_count, source_count)
        for value in attempted_k[1:]:
            expected_k = min(source_count, max(expected_k + 1, 2 * expected_k))
            if value != expected_k:
                raise LayoutError("Sparse candidate K expansion metadata is inconsistent")
        if (any(not isinstance(column, Integral) or isinstance(column, bool)
            or not 0 <= column < costs.shape[1]
            for choices in sparse_candidates for column in choices)
            or any(len(set(choices)) != len(choices) for choices in sparse_candidates)):
            raise LayoutError("Sparse candidate graph contains invalid or duplicate source indices")
        if sum(map(len, sparse_candidates)) > MAX_SPARSE_EDGE_COUNT:
            raise LayoutError("Sparse candidate graph exceeds the retained-edge budget")
        candidate_pairs = {(row, column) for row, choices in enumerate(sparse_candidates)
                           for column in choices}
        if any(
            calculation.crop_indices[row, column] >= len(calculation.crop_options[column])
            for row, column in candidate_pairs
        ):
            raise LayoutError("Sparse crop index is outside fixed or automatic crop options")
        if (any(not np.isfinite(costs[row, column]) or costs[row, column] < 0.0
                  for row, column in candidate_pairs)
              or np.any(np.isfinite(costs) & (costs < 0.0))
                            or int(np.isfinite(costs).sum()) != len(candidate_pairs)
                            or int(np.isnan(costs).sum()) != costs.size - len(candidate_pairs)):
                        raise LayoutError("Sparse costs must be finite on present edges and NaN on absent edges")
    elif (not ranked_mode
          and (not np.isfinite(costs).all() or np.any(costs < 0.0))):
        raise LayoutError("Cost calculation must contain finite, non-negative float64 costs")
    if (costs.shape[0] != len(layout.cells)
            or len(calculation.cell_bounds) != costs.shape[0]
            or len(calculation.target_cell_mean_linear) != costs.shape[0]
            or len(calculation.crop_options) != (
                len(calculation.source_ids) if ranked_mode
                else costs.shape[1]
            )
            or any(len(options) not in (1, 3) for options in calculation.crop_options)
            or (not ranked_mode and not isinstance(crop_indices, np.ndarray))
            or (not ranked_mode and crop_indices.shape != costs.shape)
            or (not ranked_mode and crop_indices.dtype != np.uint8)
            or (matching_algorithm != "sparse" and not ranked_mode
                and np.any(calculation.crop_indices > 2))
            or (matching_algorithm != "sparse" and not ranked_mode and any(
                calculation.crop_indices[row, column] >= len(calculation.crop_options[column])
                for row in range(costs.shape[0]) for column in range(costs.shape[1])
            ))
            or (ranked_mode and any(
                crop_indices[row, rank] >= len(calculation.crop_options[source_index])
                for row, choices in enumerate(ranked_candidates)
                for rank, source_index in enumerate(choices)
            ))
            or (matching_algorithm == "sparse" and any(
                calculation.crop_indices[row, column] > 2
                for row, column in candidate_pairs
            ))):
        raise LayoutError("Cost calculation does not match the layout and source contracts")
    target_means = np.asarray(calculation.target_cell_mean_linear)
    if matching_algorithm == "mean_oklab_pca":
        target_descriptors = calculation.target_descriptors
        valid_descriptors = (
            isinstance(target_descriptors, np.ndarray)
            and target_descriptors.dtype == np.float64
            and target_descriptors.shape == (costs.shape[0], 3)
            and np.isfinite(target_descriptors).all())
        descriptor_arrays = (target_descriptors,) if valid_descriptors else ()
    elif calculation.descriptor_mode == "multiscale":
        target_descriptors = calculation.target_descriptors
        valid_descriptors = (
            isinstance(target_descriptors, tuple) and len(target_descriptors) == 3
            and all(isinstance(descriptor, np.ndarray)
                    and descriptor.dtype == np.float64
                    and descriptor.shape == (costs.shape[0], parts, parts,
                                             1 if calculation.image_mode == "grayscale" else 3)
                    and np.isfinite(descriptor).all()
                    for descriptor, parts in zip(target_descriptors, (1, 2, 4)))
        )
        descriptor_arrays = target_descriptors if valid_descriptors else ()
    else:
        target_descriptors = calculation.target_descriptors
        valid_descriptors = (
            isinstance(target_descriptors, np.ndarray)
            and target_descriptors.dtype == np.float64
            and target_descriptors.shape == (costs.shape[0], 4, 4,
                                             1 if calculation.image_mode == "grayscale" else 3)
            and np.isfinite(target_descriptors).all()
        )
        descriptor_arrays = (target_descriptors,) if valid_descriptors else ()
    if (not valid_descriptors
            or target_means.shape != (costs.shape[0], 3)
            or not np.isfinite(target_means).all()
            or np.any(target_means < 0.0) or np.any(target_means > 1.0)):
        raise LayoutError("Cost calculation contains invalid target descriptors or means")
    solver_costs = costs
    solver_crop_indices = crop_indices
    solver_source_ids = calculation.source_ids
    node_original_indices: tuple[int, ...] = tuple(range(len(calculation.source_ids)))
    if (source_reuse_limit != "one"
            and not ranked_mode
            and not (matching_algorithm == "sparse" and source_reuse_limit == "unlimited")):
        solver_costs, solver_crop_indices, solver_source_ids, node_original_indices = \
            _expand_capacity_nodes(costs, crop_indices,
                                   calculation.source_ids, source_reuse_limit,
                                   costs.shape[0])

    solver_sparse_candidates = sparse_candidates
    if matching_algorithm == "sparse":
        capacities = _source_capacities(source_reuse_limit, len(calculation.source_ids), costs.shape[0])
        if source_reuse_limit not in ("one", "unlimited"):
            capacity_offsets = []
            next_offset = 0
            for capacity in capacities:
                capacity_offsets.append(next_offset)
                next_offset += capacity
            solver_sparse_candidates = tuple(tuple(
                node_index
                for source_index in choices
                for node_index in range(capacity_offsets[source_index],
                                         capacity_offsets[source_index] + capacities[source_index])
            ) for choices in sparse_candidates)

    if matching_algorithm == "exact":
        selected_columns = _stable_assignment(solver_costs, solver_source_ids, cancel_event)
        swap_count = 0
    elif matching_algorithm == "greedy_swaps":
        selected_columns, swap_count = _greedy_swaps_assignment(
            solver_costs, solver_source_ids, swap_iteration_limit, cancel_event,
        )
    elif matching_algorithm == "greedy":
        selected_columns = _greedy_assignment(solver_costs, solver_source_ids, cancel_event)
        swap_count = 0
    elif ranked_mode:
        if (matching_algorithm == "mean_oklab_pca"
                and source_reuse_limit != calculation.ranked_source_reuse_limit):
            raise LayoutError("Mean OKLab PCA calculation must be solved with the same reuse limit")
        selected_columns = (
            calculation.ranked_preselection
            if source_reuse_limit == calculation.ranked_source_reuse_limit
            else _ranked_assignment(
                calculation.costs, ranked_candidates, calculation.source_ids, source_reuse_limit,
                cancel_event,
            )
        )
        swap_count = 0
    else:
        sparse_deadline = time.perf_counter() + MAX_SPARSE_SOLVER_SECONDS
        if source_reuse_limit == "unlimited":
            selected_columns = tuple(min(
                choices,
                key=lambda column: (float(solver_costs[row, column]),
                                    solver_source_ids[column]),
            ) for row, choices in enumerate(solver_sparse_candidates))
        else:
            selected_columns = _stable_sparse_assignment(
                solver_costs, solver_sparse_candidates, solver_source_ids, cancel_event,
                sparse_deadline,
            )
        swap_count = 0
        if selected_columns is None:
            if sparse_fallback == "none":
                if _has_complete_sparse_matching(
                        sparse_candidates, len(calculation.source_ids),
                        _source_capacities(source_reuse_limit, len(calculation.source_ids), costs.shape[0])):
                    raise LayoutError("Sparse solver failed on a feasible retained graph")
                raise LayoutError("Sparse candidate graph is proven infeasible")
            if source_reuse_limit == "unlimited":
                raise LayoutError("Sparse independent selection failed on a non-empty retained graph")
            else:
                fallback_result = _sparse_greedy_swaps_assignment(
                    solver_costs, solver_sparse_candidates, solver_source_ids,
                    swap_iteration_limit, cancel_event, sparse_deadline,
                )
                if fallback_result is None:
                    raise LayoutError("Sparse retained graph has no complete fallback assignment")
                selected_columns, swap_count = fallback_result
            sparse_fallback_used = sparse_fallback
        else:
            sparse_fallback_used = None
    if (selected_columns is None or len(selected_columns) != costs.shape[0]
            or any(isinstance(column, bool) or not isinstance(column, Integral)
                   or not 0 <= column < (
                       len(calculation.source_ids) if ranked_mode
                       else solver_costs.shape[1]
                   )
                   for column in selected_columns)):
        raise LayoutError("Solver did not return a complete assignment")
    selected_counts: dict[int, int] = {}
    for row, column in enumerate(selected_columns):
        cost_column = (ranked_candidates[row].index(column)
                       if ranked_mode else column)
        if not np.isfinite(solver_costs[row, cost_column]):
            raise LayoutError("Solver selected an edge without a finite detailed cost")
        if matching_algorithm == "sparse" and column not in solver_sparse_candidates[row]:
            raise LayoutError("Solver selected an edge outside the retained sparse graph")
        source_index = node_original_indices[column]
        selected_counts[source_index] = selected_counts.get(source_index, 0) + 1
    if source_reuse_limit != "unlimited":
        capacities = _source_capacities(
            source_reuse_limit, len(calculation.source_ids), costs.shape[0],
        )
        if any(count > capacities[source_index]
               for source_index, count in selected_counts.items()):
            raise LayoutError("Solver assignment exceeds a source reuse capacity")
    cell_assignments = []
    selected_costs = []
    for cell_index, solver_source_index in enumerate(selected_columns):
        source_index = node_original_indices[solver_source_index]
        ranked_rank = (ranked_candidates[cell_index].index(source_index)
                       if ranked_mode else None)
        cost_column = ranked_rank if ranked_rank is not None else source_index
        crop = calculation.crop_options[source_index][int(crop_indices[cell_index, cost_column])]
        cell = layout.cells[cell_index]
        cost = float(costs[cell_index, cost_column])
        selected_costs.append(cost)
        cell_assignments.append(CellAssignment(
            cell_index=cell_index,
            row=cell.row,
            column=cell.column,
            source_id=calculation.source_ids[source_index],
            crop=crop,
            target_cell_bounds=calculation.cell_bounds[cell_index],
            target_cell_mean_linear=tuple(
                float(value) for value in calculation.target_cell_mean_linear[cell_index]
            ),
            target_cell_mean_lab=tuple(
                float(value) for value in calculation.target_cell_mean_lab[cell_index]
            ),
            cost=cost,
            ranked_candidate_rank=ranked_rank,
        ))
    total_cost = math.fsum(selected_costs)
    score_scale = 1.0 if matching_algorithm == "mean_oklab_pca" else 30.0
    score_version = 2 if matching_algorithm == "mean_oklab_pca" else SCORE_VERSION
    rmse, score = _score(total_cost, len(cell_assignments), scale=score_scale)
    if ranked_mode:
        repeated_source_counts = tuple(
            (calculation.source_ids[source_index], count)
            for source_index, count in sorted(
                selected_counts.items(), key=lambda item: calculation.source_ids[item[0]],
            )
            if count > 1
        )
    else:
        repeated_source_counts = tuple(
            (source_id, count)
            for source_id, count in (
                (source_id, sum(cell.source_id == source_id for cell in cell_assignments))
                for source_id in sorted(set(cell.source_id for cell in cell_assignments))
            )
            if count > 1
        )

    relaxed_columns = (range(solver_costs.shape[1])
                       if matching_algorithm != "sparse" or sparse_fallback_used
                       else None)
    relaxed_total = math.fsum(
        float(min(solver_costs[row, column] for column in (
            relaxed_columns if relaxed_columns is not None else solver_sparse_candidates[row]
        ) if np.isfinite(solver_costs[row, column])))
        for row in range(costs.shape[0])
    )
    relaxed_rmse, relaxed_score = _score(relaxed_total, len(cell_assignments), scale=score_scale)
    cost_fingerprint = hashlib.sha256()
    if ranked_mode:
        for row, choices in enumerate(ranked_candidates):
            for rank, source_index in enumerate(choices):
                cost_fingerprint.update(calculation.source_ids[source_index].encode("utf-8"))
                cost_fingerprint.update(np.float64(costs[row, rank]).tobytes())
                cost_fingerprint.update(bytes([int(crop_indices[row, rank])]))
    else:
        for column in sorted(range(len(calculation.source_ids)),
                             key=lambda index: calculation.source_ids[index]):
            cost_fingerprint.update(np.ascontiguousarray(costs[:, column]).tobytes())
            cost_fingerprint.update(np.ascontiguousarray(calculation.crop_indices[:, column]).tobytes())
    for descriptor_array in descriptor_arrays:
        cost_fingerprint.update(np.ascontiguousarray(descriptor_array).tobytes())
    cost_fingerprint.update(np.ascontiguousarray(target_means).tobytes())
    algorithm_version = 2 if matching_algorithm == "sparse" else 1
    identity = {
        "target": target_id,
        "cost_version": COST_VERSION,
        "descriptor_version": DESCRIPTOR_VERSION,
        "score_version": score_version,
        "matching_algorithm": matching_algorithm,
        "algorithm_version": algorithm_version,
        "source_reuse_limit": source_reuse_limit,
        "source_ids": sorted(calculation.source_ids),
        "source_crop_metadata": sorted(calculation.source_crop_metadata,
                                        key=lambda value: value.get("source_id", "")),
        "repeated_source_counts": repeated_source_counts,
        "image_mode": calculation.image_mode,
        "descriptor_mode": calculation.descriptor_mode,
        "cost_fingerprint": cost_fingerprint.hexdigest(),
        "layout": asdict(layout),
        "tile_fit_mode": layout.tile_fit_mode,
        "assignments": [
            [item.cell_index, item.source_id, item.crop.position,
             item.crop.bounds.x0, item.crop.bounds.y0,
             item.crop.bounds.x1, item.crop.bounds.y1, item.cost.hex()]
            for item in cell_assignments
        ],
    }
    if matching_algorithm == "ranked_grayscale":
        identity.update({
            "ranked_candidate_window": calculation.ranked_candidate_window,
            "ranked_candidates": ranked_candidates,
            "optimality_scope": "heuristic_ranked_assignment",
        })
    if matching_algorithm == "mean_oklab_pca":
        identity.update({
            "oklab_candidate_window": calculation.oklab_candidate_window,
            "ranked_candidates": ranked_candidates,
            "optimality_scope": "heuristic_mean_oklab_rank_assignment",
        })
    if calculation.correction_scope == "matching":
        identity["correction_scope"] = calculation.correction_scope
        identity["correction_version"] = calculation.correction_version
        identity["correction_method"] = calculation.correction_method
        identity["blend"] = calculation.blend_strength.hex()
        if calculation.correction_method == "lab_mean_shift":
            identity["target_cell_mean_lab"] = [
                [float(value).hex() for value in mean]
                for mean in calculation.target_cell_mean_lab
            ]
    if matching_algorithm == "greedy_swaps":
        identity["swap_iteration_limit"] = int(swap_iteration_limit)
    if matching_algorithm == "sparse":
        identity.update({
            "sparse_candidate_count": int(sparse_candidate_count),
            "sparse_fallback": sparse_fallback,
            "sparse_fallback_used": sparse_fallback_used,
            "sparse_max_k": MAX_SPARSE_K,
            "sparse_edge_budget": MAX_SPARSE_EDGE_COUNT,
            "sparse_solver_time_limit_seconds": MAX_SPARSE_SOLVER_SECONDS,
            "sparse_attempted_k": calculation.sparse_attempted_k,
            "sparse_final_k": calculation.sparse_final_k,
            "sparse_edge_count": sum(map(len, sparse_candidates)),
        })
        if sparse_fallback_used == "greedy_swaps":
            identity["swap_iteration_limit"] = int(swap_iteration_limit)
    assignment_id = "assignment-v2-" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return AssignmentResult(assignment_id, target_id, tuple(cell_assignments), total_cost,
                            rmse, score, relaxed_total, relaxed_rmse, relaxed_score,
                            score_version, COST_VERSION, matching_algorithm, algorithm_version,
                            source_reuse_limit, swap_count, calculation.descriptor_mode,
                            calculation.sparse_attempted_k if matching_algorithm == "sparse" else (),
                            calculation.sparse_final_k if matching_algorithm == "sparse" else None,
                            sum(map(len, sparse_candidates)) if matching_algorithm == "sparse" else 0,
                            sparse_fallback_used if matching_algorithm == "sparse" else None,
                            calculation.image_mode,
                            calculation.correction_method,
                            calculation.correction_scope,
                            calculation.correction_version,
                            repeated_source_counts,
                            DESCRIPTOR_VERSION,
                            int(sparse_candidate_count) if matching_algorithm == "sparse" else None,
                            sparse_fallback if matching_algorithm == "sparse" else None,
                            MAX_SPARSE_SOLVER_SECONDS if matching_algorithm == "sparse" else None,
                            MAX_SPARSE_K if matching_algorithm == "sparse" else None,
                            MAX_SPARSE_EDGE_COUNT if matching_algorithm == "sparse" else None,
                            MAX_SPARSE_SOLVER_SECONDS if matching_algorithm == "sparse" else None,
                            calculation.blend_strength,
                            calculation.ranked_candidate_window
                            if matching_algorithm == "ranked_grayscale" else None,
                            ("heuristic_ranked_assignment"
                             if matching_algorithm == "ranked_grayscale"
                             else "heuristic_mean_oklab_rank_assignment"
                             if matching_algorithm == "mean_oklab_pca"
                             else "retained_sparse_graph" if matching_algorithm == "sparse"
                             else "global_exact_assignment" if matching_algorithm == "exact"
                             else "heuristic_assignment"),
                            sum(map(len, ranked_candidates))
                            if matching_algorithm == "ranked_grayscale" else 0,
                            len(selected_counts),
                            calculation.oklab_candidate_window
                            if matching_algorithm == "mean_oklab_pca" else None,
                            sum(map(len, ranked_candidates))
                            if matching_algorithm == "mean_oklab_pca" else 0)


def calculate_costs_from_items(layout: LayoutResult, target: np.ndarray,
                              items: Sequence[object],
                              settings: AssignmentSettings | None = None,
                              *, cancel_event: object | None = None,
                              progress_callback: object | None = None,
                              descriptor_cache: dict | None = None,
                              descriptor_cache_limit: int = 262144,
                              descriptor_cache_stats: dict | None = None,
                              cost_profile: dict | None = None,
                              persistent_descriptor_cache: object | None = None) -> CostCalculation:
    """Build exact costs without retaining every pool item's full RGB array."""
    if settings is None:
        settings = AssignmentSettings()
    if not isinstance(settings, AssignmentSettings):
        raise LayoutError("settings must be an AssignmentSettings instance")
    if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
        raise LayoutError("cancel_event must provide is_set()")
    if progress_callback is not None and not callable(progress_callback):
        raise LayoutError("progress_callback must be callable")
    if descriptor_cache_stats is not None and not isinstance(descriptor_cache_stats, dict):
        raise LayoutError("descriptor_cache_stats must be a dictionary")

    def cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())

    target_pixels = _validate_rgb(target, "Target")
    if target_pixels.shape[1] != layout.target_crop.source_width or target_pixels.shape[0] != layout.target_crop.source_height:
        raise LayoutError("Target dimensions do not match layout target geometry")
    if not layout.cells:
        raise LayoutError("Cannot assign a layout with zero cells")
    if source_reuse_is_infeasible(len(items), len(layout.cells), settings.source_reuse_limit):
        if settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca"):
            raise LayoutError(
                f"{settings.matching_algorithm} capacity infeasible: "
                f"N={len(items)} sources, M={len(layout.cells)} cells, "
                f"source_reuse_limit='{settings.source_reuse_limit}'"
            )
        if settings.source_reuse_limit == "one":
            raise LayoutError("Eligible source count must be at least the cell count")
        raise LayoutError("Source reuse capacity is infeasible: total capacity is less than the cell count")

    ordered = tuple(sorted(items, key=source_item_id))
    ids = tuple(source_item_id(item) for item in ordered)
    if len(set(ids)) != len(ids):
        raise LayoutError("Source IDs must be unique")
    cost_profile_started = time.perf_counter()
    if cost_profile is not None:
        cost_profile.setdefault("source_load_seconds", 0.0)
        cost_profile.setdefault("source_descriptor_seconds", 0.0)
        cost_profile.setdefault("target_descriptor_seconds", 0.0)
        cost_profile.setdefault("cost_comparison_seconds", 0.0)
        cost_profile.setdefault("stable_assignment_seconds", 0.0)
    for item in ordered:
        record = getattr(item, "record", item)
        if not getattr(record, "success", True) or not getattr(item, "included", True):
            raise LayoutError("Source item must be successful and included")
    bounds = target_cell_bounds(layout, target_pixels)
    if any(cell.width < 1 or cell.height < 1 for cell in bounds):
        raise LayoutError("Target crop is too small for the layout: a target cell has zero pixels")
    working_bytes = _base_cost_working_bytes(len(bounds), len(ordered), settings)
    if working_bytes > settings.max_cost_matrix_bytes:
        raise LayoutError(
            f"Cost and assignment working set requires {working_bytes:,} bytes, exceeding the configured "
            f"limit of {settings.max_cost_matrix_bytes:,} bytes"
        )
    if settings.matching_algorithm in ("ranked_grayscale", "mean_oklab_pca"):
        is_oklab = settings.matching_algorithm == "mean_oklab_pca"
        if not is_oklab and settings.image_mode != "grayscale":
            raise LayoutError("ranked matching requires image_mode='grayscale'")
        if not is_oklab and settings.descriptor_mode != "4x4":
            raise LayoutError("ranked matching requires descriptor_mode='4x4'")
        if not is_oklab and settings.blend_strength != 0.0:
            raise LayoutError("ranked matching does not support nonzero blend_strength")
        source_shapes = []
        source_metadata = []
        for item in ordered:
            record = getattr(item, "record", item)
            shape = (record.rgb_srgb.shape[:2] if record.rgb_srgb is not None
                     else (record.size[1], record.size[0]) if record.size else None)
            if shape is None:
                raise LayoutError("Source metadata needs dimensions for ranked descriptor calculation")
            source_shapes.append(tuple(int(value) for value in shape))
            source_metadata.append(getattr(item, "crop_orientation_metadata", lambda: {})())

        source_working_bytes = max(
            _ranked_source_working_bytes(shape, layout, metadata, include_rgb=True)
            for shape, metadata in zip(source_shapes, source_metadata)
        )
        required_bytes = working_bytes + source_working_bytes
        if required_bytes > settings.max_cost_matrix_bytes:
            raise LayoutError(
                f"Cost and assignment working set requires {required_bytes:,} bytes, exceeding the configured "
                f"limit of {settings.max_cost_matrix_bytes:,} bytes"
            )

        def load_ranked_source(source_index: int) -> np.ndarray:
            return source_from_pool_item(ordered[source_index]).rgb

        def release_ranked_source(source_index: int) -> None:
            release = getattr(ordered[source_index], "release_full_resolution", None)
            if callable(release):
                release()

        calculation_function = _oklab_cost_calculation if is_oklab else _ranked_cost_calculation
        kwargs = {"cost_profile": cost_profile} if is_oklab else {}
        return calculation_function(
            layout, target_pixels, ids, load_ranked_source, settings,
            source_shapes=tuple(source_shapes), source_metadata=tuple(source_metadata),
            source_release=release_ranked_source, cancel_event=cancel_event,
            progress_callback=progress_callback, **kwargs,
        )
    if settings.matching_algorithm == "sparse":
        def load_sparse_source(source_index: int) -> np.ndarray:
            return source_from_pool_item(ordered[source_index]).rgb

        def release_sparse_source(source_index: int) -> None:
            release = getattr(ordered[source_index], "release_full_resolution", None)
            if callable(release):
                release()

        source_shapes = []
        source_identities = []
        source_cache_metadata = []
        for item in ordered:
            record = getattr(item, "record", item)
            shape = (record.rgb_srgb.shape[:2] if record.rgb_srgb is not None
                     else (record.size[1], record.size[0]) if record.size else None)
            if shape is None:
                raise LayoutError("Source metadata needs dimensions for sparse descriptor caching")
            source_shapes.append(tuple(int(value) for value in shape))
            identity = getattr(item, "content_hash", None)
            if not identity:
                identity = hashlib.sha256(
                    np.ascontiguousarray(record.rgb_srgb).tobytes()).hexdigest()
            source_identities.append(str(identity))
            metadata = getattr(record, "metadata", None)
            normalization = getattr(item, "normalization", None)
            policy = getattr(record, "policy", None)
            source_cache_metadata.append(json.dumps({
                "normalization_version": NORMALIZATION_VERSION,
                "color_normalization_version": COLOR_NORMALIZATION_VERSION,
                "normalization": asdict(normalization) if normalization is not None else None,
                "exif_orientation": getattr(metadata, "exif_orientation", None),
                "orientation_applied": bool(getattr(policy, "orientation_applied", False)),
                "original_orientation": getattr(policy, "original_orientation", None),
                "original_size": getattr(metadata, "original_size", None),
                "original_mode": getattr(metadata, "original_mode", None),
                "frame_count": getattr(metadata, "frame_count", None),
                "selected_frame": getattr(metadata, "selected_frame", None),
                "color_policy": getattr(policy, "color_policy", None),
                "color_profile": getattr(policy, "color_profile", None),
                "transparency": getattr(policy, "transparency", None),
                "first_frame_policy": getattr(policy, "first_frame_policy", None),
                "crop_orientation": getattr(item, "crop_orientation_metadata", lambda: {})(),
            }, sort_keys=True, separators=(",", ":")))

        return _sparse_cost_calculation(
            layout, target_pixels, ids, load_sparse_source, settings,
            cancel_event=cancel_event, progress_callback=progress_callback,
            source_release=release_sparse_source,
            cost_profile=cost_profile,
            source_metadata=tuple(getattr(item, "crop_orientation_metadata", lambda: {})()
                                  for item in ordered),
            source_shapes=tuple(source_shapes),
            source_identities=tuple(source_identities),
            source_cache_metadata=tuple(source_cache_metadata),
            descriptor_cache=descriptor_cache,
            descriptor_cache_limit=descriptor_cache_limit,
            descriptor_cache_stats=descriptor_cache_stats,
            persistent_descriptor_cache=persistent_descriptor_cache,
        )
    target_descriptor_started = time.perf_counter()
    target_cell_descriptors = tuple(
        _descriptors_for_bounds(target_pixels, cell, None, 0.0,
                                settings.descriptor_chunk_pixels,
                                settings.descriptor_mode, settings.image_mode)
        for cell in bounds
    )
    if settings.descriptor_mode == "multiscale":
        target_descriptors = tuple(
            np.stack(tuple(descriptors[scale] for descriptors in target_cell_descriptors))
            for scale in range(3)
        )
    else:
        target_descriptors = np.stack(target_cell_descriptors)
    target_means = np.stack(tuple(
        _mean_linear(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                     settings.descriptor_chunk_pixels)
        for cell in bounds
    ))
    target_lab_means = np.stack(tuple(
        _mean_lab(target_pixels[cell.y0:cell.y1, cell.x0:cell.x1],
                  settings.descriptor_chunk_pixels)
        for cell in bounds
    ))
    target_lab_means.setflags(write=False)
    if cost_profile is not None:
        cost_profile["target_descriptor_seconds"] += time.perf_counter() - target_descriptor_started
    costs = np.empty((len(bounds), len(ordered)), dtype=np.float64)
    crop_indices = np.empty((len(bounds), len(ordered)), dtype=np.uint8)
    crop_options = []
    source_crop_metadata = []
    strength = float(settings.blend_strength)
    matching_strength = strength if settings.correction_scope == "matching" else 0.0
    matching_method = (settings.correction_method
                       if settings.correction_scope == "matching" else "linear_blend")
    if descriptor_cache is not None:
        if not isinstance(descriptor_cache, dict):
            raise LayoutError("descriptor_cache must be a dictionary")
        if (isinstance(descriptor_cache_limit, bool)
                or not isinstance(descriptor_cache_limit, Integral)
                or descriptor_cache_limit < 1):
            raise LayoutError("descriptor_cache_limit must be an integer of at least 1")
        _normalize_descriptor_cache(descriptor_cache)
        if descriptor_cache_stats is not None:
            descriptor_cache_stats["bytes"] = _descriptor_cache_bytes(descriptor_cache)
            descriptor_cache_stats["entries"] = len(descriptor_cache)
    for source_index, item in enumerate(ordered):
        if cancelled():
            raise LayoutError("Cost construction cancelled")
        try:
            source_load_started = time.perf_counter()
            record = getattr(item, "record", item)
            metadata = getattr(record, "metadata", None)
            normalization = getattr(item, "normalization", None)
            normalization_key = asdict(normalization) if normalization is not None else None
            rgb = source_from_pool_item(item).rgb
            source_content_hash = getattr(item, "content_hash", None)
            if not source_content_hash:
                source_content_hash = hashlib.sha256(
                    np.ascontiguousarray(rgb).tobytes()
                ).hexdigest()
            source_working_bytes = _source_working_bytes(
                rgb.shape[1], rgb.shape[0], layout, include_rgb=True,
            )
            required_bytes = working_bytes + source_working_bytes
            if required_bytes > settings.max_cost_matrix_bytes:
                raise LayoutError(
                    f"Cost and assignment working set requires {required_bytes:,} bytes, exceeding the configured "
                    f"limit of {settings.max_cost_matrix_bytes:,} bytes"
                )
            item_metadata = getattr(item, "crop_orientation_metadata", lambda: {})()
            policy = getattr(record, "policy", None)
            source_metadata_identity = json.dumps({
                "normalization": normalization_key,
                "policy": asdict(policy) if policy is not None else None,
                "format": getattr(record, "format", None),
                "original_size": getattr(metadata, "original_size", None),
                "original_mode": getattr(metadata, "original_mode", None),
                "frame_count": getattr(metadata, "frame_count", None),
                "selected_frame": getattr(metadata, "selected_frame", None),
                "exif_orientation": getattr(metadata, "exif_orientation", None),
                "icc_profile_present": getattr(metadata, "icc_profile_present", None),
                "nclx_profile_present": getattr(metadata, "nclx_profile_present", None),
                "nclx_profile": getattr(metadata, "nclx_profile", None),
                "crop_orientation": item_metadata,
            }, sort_keys=True, separators=(",", ":"))
            if layout.tile_fit_mode == "pad":
                prepared = pad_tile_rgb(rgb, layout.grid.nominal_aspect)
                metadata_for_identity = {"crop_mode": "pad", "rotation_mode": "ignored", "effective_rotation_quarter_turns": 0}
                options = (Crop(CropBounds(0, 0, prepared.shape[1], prepared.shape[0]),
                                prepared.shape[1], prepared.shape[0],
                                layout.grid.nominal_aspect, position)
                           for position in _CROP_TIE_ORDER)
                options = tuple(options)
            else:
                rotation_mode = item_metadata.get("rotation_mode", "automatic")
                if rotation_mode not in ("automatic", "explicit"):
                    raise LayoutError("Invalid rotation_mode metadata")
                rotation_override = (item_metadata.get("effective_rotation_quarter_turns")
                                     if rotation_mode == "explicit" else None)
                quarter_turns = effective_rotation_quarter_turns(
                    rgb.shape[1], rgb.shape[0], layout.grid.nominal_aspect,
                    rotation_override,
                )
                prepared = rotate_source_for_effective_shape(rgb, quarter_turns)
                metadata_for_identity = dict(item_metadata)
                metadata_for_identity["effective_rotation_quarter_turns"] = quarter_turns
                crop_mode = item_metadata.get("crop_mode", "automatic")
                if crop_mode not in ("automatic", "fixed"):
                    raise LayoutError("Invalid crop_mode metadata")
                if crop_mode == "fixed":
                    tile_aspect = item_metadata.get("tile_aspect")
                    if not isinstance(tile_aspect, Real) or isinstance(tile_aspect, bool):
                        raise LayoutError("Fixed crop is missing a valid tile_aspect")
                    if abs(float(tile_aspect) - layout.grid.nominal_aspect) > 1e-9:
                        raise LayoutError("Fixed crop is incompatible with the selected tile aspect")
                    bounds_fixed = fixed_crop_bounds(
                        prepared.shape[1], prepared.shape[0], layout.grid.nominal_aspect,
                        item_metadata.get("crop_x"), item_metadata.get("crop_y"),
                        item_metadata.get("crop_width"), item_metadata.get("crop_height"),
                    )
                    options = (Crop(bounds_fixed, prepared.shape[1], prepared.shape[0],
                                    layout.grid.nominal_aspect, "fixed"),)
                else:
                    options = tuple(next(crop for crop in all_crop_positions(
                        prepared.shape[1], prepared.shape[0], layout.grid.nominal_aspect,
                    ) if crop.position == position) for position in _CROP_TIE_ORDER)
            if cost_profile is not None:
                cost_profile["source_load_seconds"] += time.perf_counter() - source_load_started
            crop_options.append(options)
            if (metadata_for_identity.get("crop_mode") == "fixed"
                    or metadata_for_identity.get("rotation_mode") == "explicit"
                    or metadata_for_identity.get("crop_mode") == "pad"):
                source_crop_metadata.append(dict(metadata_for_identity, source_id=ids[source_index]))
            for cell_index, cell in enumerate(bounds):
                if cancelled():
                    raise LayoutError("Cost construction cancelled")
                best_cost = math.inf
                best_crop = 0
                for crop_index, crop in enumerate(options):
                    descriptor_key = None
                    if descriptor_cache is not None:
                        mean_key = None if matching_strength == 0.0 else (
                            tuple(float(value).hex() for value in target_means[cell_index])
                            if matching_method == "linear_blend"
                            else tuple(float(value).hex() for value in target_lab_means[cell_index])
                        )
                        descriptor_key = (
                            DESCRIPTOR_CACHE_VERSION, COST_VERSION,
                            settings.descriptor_mode, settings.image_mode,
                            DESCRIPTOR_VERSION,
                            DESCRIPTOR_SCALE_WEIGHTS,
                            source_content_hash,
                            source_metadata_identity,
                            tuple(int(value) for value in rgb.shape),
                            json.dumps(metadata_for_identity, sort_keys=True, separators=(",", ":")),
                            crop_index, crop.position,
                            crop.bounds.x0, crop.bounds.y0, crop.bounds.x1, crop.bounds.y1,
                            int(cell.width), int(cell.height),
                            layout.tile_fit_mode,
                            (NORMALIZATION_VERSION, COLOR_NORMALIZATION_VERSION),
                            CORRECTION_VERSION, matching_method, matching_strength.hex(),
                            int(settings.descriptor_chunk_pixels),
                            float(layout.grid.nominal_aspect).hex(), mean_key,
                        )
                        payload = descriptor_cache.get(descriptor_key)
                        if payload is None and persistent_descriptor_cache is not None:
                            getter = getattr(persistent_descriptor_cache, "get_descriptor", None)
                            if callable(getter):
                                payload = getter(descriptor_key)
                        if payload is None:
                            descriptor = None
                        else:
                            descriptor = _decode_dense_descriptor(payload, settings)
                            if descriptor_key not in descriptor_cache:
                                _insert_descriptor_cache(
                                    descriptor_cache, descriptor_key, descriptor,
                                    int(descriptor_cache_limit), descriptor_cache_stats,
                                )
                        if descriptor_cache_stats is not None:
                            descriptor_cache_stats["hits"] = descriptor_cache_stats.get("hits", 0) + (descriptor is not None)
                            descriptor_cache_stats["misses"] = descriptor_cache_stats.get("misses", 0) + (descriptor is None)
                        if descriptor is not None and isinstance(descriptor_cache, OrderedDict):
                            descriptor_cache.move_to_end(descriptor_key)
                    else:
                        descriptor = None
                    if descriptor is None:
                        descriptor_started = time.perf_counter()
                        descriptor = _actual_crop_descriptor(
                            rgb, crop, cell,
                            target_means[cell_index] if matching_strength else None,
                            matching_strength, settings.descriptor_chunk_pixels,
                            layout.tile_fit_mode, layout.grid.nominal_aspect,
                            prepared_source=prepared,
                            descriptor_mode=settings.descriptor_mode,
                            image_mode=settings.image_mode,
                            correction_method=matching_method,
                            target_lab_mean=target_lab_means[cell_index],
                        )
                        if cost_profile is not None:
                            cost_profile["source_descriptor_seconds"] += time.perf_counter() - descriptor_started
                        if descriptor_cache is not None:
                            _insert_descriptor_cache(descriptor_cache, descriptor_key, descriptor,
                                                     int(descriptor_cache_limit),
                                                     descriptor_cache_stats)
                        if persistent_descriptor_cache is not None:
                            if descriptor is not None:
                                if isinstance(descriptor, tuple):
                                    persistent_payload = b"".join(
                                        np.ascontiguousarray(scale).tobytes()
                                        for scale in descriptor
                                    )
                                else:
                                    persistent_payload = np.ascontiguousarray(descriptor).tobytes()
                                putter = getattr(persistent_descriptor_cache, "put_descriptor", None)
                                if callable(putter):
                                    putter(descriptor_key, persistent_payload,
                                         source_content_hash)
                    cost_started = time.perf_counter()
                    if settings.descriptor_mode == "multiscale":
                        target_descriptor = tuple(scale[cell_index]
                                                  for scale in target_descriptors)
                    else:
                        target_descriptor = target_descriptors[cell_index]
                    candidate = _descriptor_cost(target_descriptor, descriptor,
                                                 settings.descriptor_mode)
                    if cost_profile is not None:
                        cost_profile["cost_comparison_seconds"] += time.perf_counter() - cost_started
                    if candidate < best_cost:
                        best_cost, best_crop = candidate, crop_index
                costs[cell_index, source_index] = best_cost
                crop_indices[cell_index, source_index] = best_crop
        finally:
            release_full_resolution = getattr(item, "release_full_resolution", None)
            if callable(release_full_resolution):
                release_full_resolution()
            rgb = None
            prepared = None
            if progress_callback is not None:
                progress_callback({
                    "completed": source_index + 1,
                    "total": len(ordered),
                    "stage": "detailed_costs",
                })

    crop_option_tuple = tuple(crop_options)
    if cost_profile is not None:
        elapsed = time.perf_counter() - cost_profile_started
        cost_profile["cost_calculation_seconds"] = elapsed
        cost_profile.setdefault("cost_comparison_seconds", 0.0)
    descriptor_arrays = (target_descriptors if settings.descriptor_mode == "multiscale"
                         else (target_descriptors,))
    for array in (*descriptor_arrays, target_means, costs, crop_indices):
        array.setflags(write=False)
    return CostCalculation(
        source_ids=ids,
        cell_bounds=bounds,
        target_descriptors=target_descriptors,
        target_cell_mean_linear=target_means,
        target_cell_mean_lab=target_lab_means,
        costs=costs,
        crop_indices=crop_indices,
        crop_options=crop_option_tuple,
        blend_strength=strength,
        descriptor_mode=settings.descriptor_mode,
        sparse_candidates=None,
        sparse_attempted_k=(),
        sparse_final_k=None,
        image_mode=settings.image_mode,
        correction_method=settings.correction_method,
        correction_scope=settings.correction_scope,
        correction_version=CORRECTION_VERSION,
        source_crop_metadata=tuple(source_crop_metadata),
    )


def build_preview_data_from_items(layout: LayoutResult, target_id: str, target: np.ndarray,
                                  items: Sequence[object],
                                  settings: AssignmentSettings | None = None,
                                  *, cancel_event: object | None = None,
                                  progress_callback: object | None = None,
                                  descriptor_cache: dict | None = None,
                                  descriptor_cache_limit: int = 262144,
                                  descriptor_cache_stats: dict | None = None,
                                  cost_profile: dict | None = None,
                                  persistent_descriptor_cache: object | None = None,
                                  legacy_pad_identity: bool = False) -> PreviewData:
    calculation = calculate_costs_from_items(layout, target, items, settings,
                                             cancel_event=cancel_event,
                                             progress_callback=progress_callback,
                                             descriptor_cache=descriptor_cache,
                                             descriptor_cache_limit=descriptor_cache_limit,
                                             descriptor_cache_stats=descriptor_cache_stats,
                                             cost_profile=cost_profile,
                                             persistent_descriptor_cache=persistent_descriptor_cache)
    # CLI's previous array-based builder recorded no crop metadata for padding.
    if legacy_pad_identity and layout.tile_fit_mode == "pad":
        calculation = replace(calculation, source_crop_metadata=())
    assignment_started = time.perf_counter()
    effective_settings = settings if settings is not None else AssignmentSettings()
    assignment = solve_assignment(layout, target_id, calculation,
                                  matching_algorithm=effective_settings.matching_algorithm,
                                  source_reuse_limit=effective_settings.source_reuse_limit,
                                  swap_iteration_limit=effective_settings.swap_iteration_limit,
                                  sparse_candidate_count=effective_settings.sparse_candidate_count,
                                  sparse_fallback=effective_settings.sparse_fallback,
                                  cancel_event=cancel_event)
    if cost_profile is not None:
        profile_key = ("stable_assignment_seconds" if effective_settings.matching_algorithm == "exact"
                       else "greedy_swaps_assignment_seconds"
                       if effective_settings.matching_algorithm == "greedy_swaps"
                       else "sparse_assignment_seconds"
                       if effective_settings.matching_algorithm == "sparse"
                       else "greedy_assignment_seconds")
        cost_profile[profile_key] = (
            cost_profile.get(profile_key, 0.0)
            + time.perf_counter() - assignment_started
        )
        if effective_settings.matching_algorithm == "greedy_swaps":
            cost_profile["greedy_swaps_count"] = (
                cost_profile.get("greedy_swaps_count", 0) + assignment.swap_count
            )
    return PreviewData(
        target_id=target_id,
        layout=layout,
        target_crop=layout.target_crop,
        source_ids=calculation.source_ids,
        cell_assignments=assignment.cell_assignments,
        blend_strength=calculation.blend_strength,
        assignment=assignment,
        cost_calculation=calculation,
        cost_version=COST_VERSION,
        score_version=assignment.score_version,
        image_mode=calculation.image_mode,
        correction_method=calculation.correction_method,
        correction_scope=calculation.correction_scope,
        correction_version=calculation.correction_version,
        source_crop_metadata=calculation.source_crop_metadata,
    )


def build_preview_data(layout: LayoutResult, target_id: str, target: np.ndarray,
                       sources: Sequence[SourceImage],
                       settings: AssignmentSettings | None = None,
                       *, cancel_event: object | None = None,
                       progress_callback: object | None = None) -> PreviewData:
    if not isinstance(target_id, str) or not target_id.strip():
        raise LayoutError("Target needs a non-empty stable target_id")
    calculation = calculate_costs(layout, target, sources, settings,
                                   cancel_event=cancel_event,
                                   progress_callback=progress_callback)
    effective_settings = settings if settings is not None else AssignmentSettings()
    assignment = solve_assignment(layout, target_id, calculation,
                                  matching_algorithm=effective_settings.matching_algorithm,
                                  source_reuse_limit=effective_settings.source_reuse_limit,
                                  swap_iteration_limit=effective_settings.swap_iteration_limit,
                                  sparse_candidate_count=effective_settings.sparse_candidate_count,
                                  sparse_fallback=effective_settings.sparse_fallback,
                                  cancel_event=cancel_event)
    return PreviewData(
        target_id=target_id,
        layout=layout,
        target_crop=layout.target_crop,
        source_ids=calculation.source_ids,
        cell_assignments=assignment.cell_assignments,
        blend_strength=calculation.blend_strength,
        assignment=assignment,
        cost_calculation=calculation,
        cost_version=COST_VERSION,
        score_version=assignment.score_version,
        image_mode=calculation.image_mode,
        correction_method=calculation.correction_method,
        correction_scope=calculation.correction_scope,
        correction_version=calculation.correction_version,
    )


__all__ = [
    "COST_VERSION", "SCORE_VERSION", "DEFAULT_COST_MATRIX_LIMIT_BYTES",
    "DEFAULT_DESCRIPTOR_CHUNK_PIXELS", "SourceImage", "AssignmentSettings",
    "CostCalculation", "CellAssignment", "AssignmentResult", "PreviewData",
    "source_item_id", "source_from_pool_item", "blend_rgb", "lab_mean_shift_rgb",
    "lab_to_linear_srgb", "lab_to_srgb", "calculate_costs",
    "calculate_costs_from_items", "build_preview_data_from_items",
    "solve_assignment", "build_preview_data",
]