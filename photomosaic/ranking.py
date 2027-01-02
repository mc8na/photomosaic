"""Target ranking built on the T2 pool, T3 layout, and T4 assignment APIs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Callable, Iterable, Literal

import numpy as np

from .assignment import (
    AssignmentResult,
    AssignmentSettings,
    SourceImage,
    calculate_costs,
    solve_assignment,
    source_from_pool_item,
)
from .layout import LayoutError, LayoutResult, LayoutSettings, build_layout, source_reuse_capacity


@dataclass(frozen=True)
class RankedTarget:
    target_id: str
    mean_assignment_error: float
    layout: LayoutResult
    assignment: AssignmentResult


@dataclass(frozen=True)
class RankingProgress:
    completed_candidates: int
    total_candidates: int
    exact_candidates: int
    pruned_candidates: int
    current_target_id: str | None
    stage: Literal["evaluating", "exact", "greedy", "pruned", "cancelled"]
    greedy_candidates: int = 0


@dataclass(frozen=True)
class RankingResult:
    results: tuple[RankedTarget, ...]
    status: Literal["complete", "partial"]
    requested_k: int
    candidate_count: int
    completed_candidates: int
    exact_candidates: int
    pruned_candidates: int
    greedy_candidates: int = 0

    @property
    def is_complete(self) -> bool:
        return self.status == "complete"


def _as_source(item: object) -> SourceImage:
    if isinstance(item, SourceImage):
        return item
    return source_from_pool_item(item)


def _eligible_pool_sources(pool: Iterable[object]) -> tuple[SourceImage, ...]:
    sources = []
    for item in pool:
        if not isinstance(item, SourceImage):
            record = getattr(item, "record", item)
            if not getattr(item, "included", True) or not getattr(record, "success", True):
                continue
        sources.append(_as_source(item))
    if not sources:
        raise LayoutError("Empty eligible pool")
    ids = [source.source_id for source in sources]
    if len(set(ids)) != len(ids):
        raise LayoutError("Source IDs must be unique")
    return tuple(sorted(sources, key=lambda source: source.source_id))


def _is_cancelled(cancel_event: object | None) -> bool:
    return cancel_event is not None and bool(cancel_event.is_set())


def _is_strictly_worse(lower_mean_error: float, threshold_mean_error: float) -> bool:
    """Return whether a lower bound is strictly worse within float roundoff."""
    if lower_mean_error < threshold_mean_error:
        return False
    if math.isclose(lower_mean_error, threshold_mean_error,
                    rel_tol=1e-12, abs_tol=1e-12):
        return False
    return lower_mean_error > threshold_mean_error


def rank_targets(
    candidates: Iterable[object],
    pool: Iterable[object],
    output_width: int | None = None,
    output_height: int | None = None,
    *,
    layout_settings: LayoutSettings | None = None,
    assignment_settings: AssignmentSettings | None = None,
    include_target: bool = True,
    top_k: int = 5,
    prune: bool = True,
    progress_callback: Callable[[RankingProgress], None] | None = None,
    cancel_event: object | None = None,
) -> RankingResult:
    """Return the top K by the selected solver's error, with optional safe pruning.

    Cancellation is observed between candidate calculations. A single T4 cost
    calculation and assignment solve are not interruptible; progress is emitted
    before and after each candidate so callers can report and request cancellation.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise LayoutError("top_k must be an integer of at least 1")
    if not isinstance(include_target, (bool, np.bool_)):
        raise LayoutError("include_target must be a boolean")
    if not isinstance(prune, (bool, np.bool_)):
        raise LayoutError("prune must be a boolean")
    if progress_callback is not None and not callable(progress_callback):
        raise LayoutError("progress_callback must be callable")
    if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
        raise LayoutError("cancel_event must provide is_set()")
    if layout_settings is None:
        layout_settings = LayoutSettings()
    if not isinstance(layout_settings, LayoutSettings):
        raise LayoutError("layout_settings must be a LayoutSettings instance")
    if assignment_settings is None:
        assignment_settings = AssignmentSettings()
    if not isinstance(assignment_settings, AssignmentSettings):
        raise LayoutError("assignment_settings must be an AssignmentSettings instance")

    if output_width is None:
        output_width = layout_settings.output_width
    if output_height is None:
        output_height = layout_settings.output_height
    if output_width is None or output_height is None:
        raise LayoutError("Both output_width and output_height are required")

    source_pool = _eligible_pool_sources(pool)
    pool_by_id = {source.source_id: source for source in source_pool}
    target_sources = tuple(_as_source(candidate) for candidate in candidates)
    if not target_sources:
        raise LayoutError("At least one target candidate is required")
    target_ids = [source.source_id for source in target_sources]
    if len(set(target_ids)) != len(target_ids):
        raise LayoutError("Target candidate IDs must be unique")
    missing = [target_id for target_id in target_ids if target_id not in pool_by_id]
    if missing:
        raise LayoutError(f"Target candidate is not in the eligible pool: {missing[0]}")
    ordered_candidates = tuple(sorted(target_sources, key=lambda source: source.source_id))

    exact_results: list[RankedTarget] = []
    completed = 0
    exact_count = 0
    greedy_count = 0
    pruned_count = 0

    def report(target_id: str | None, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(RankingProgress(
                completed, len(ordered_candidates), exact_count, pruned_count,
                target_id, stage, greedy_count,
            ))

    for target in ordered_candidates:
        if _is_cancelled(cancel_event):
            report(None, "cancelled")
            break
        report(target.source_id, "evaluating")
        if _is_cancelled(cancel_event):
            report(target.source_id, "cancelled")
            break

        eligible = tuple(
            source for source in source_pool
            if include_target or source.source_id != target.source_id
        )
        if not eligible:
            raise LayoutError("Empty eligible pool after excluding the target")

        layout = build_layout(
            target.rgb,
            [(source.rgb.shape[1], source.rgb.shape[0]) for source in eligible],
            output_width,
            output_height,
            settings=layout_settings,
            source_capacity=source_reuse_capacity(len(eligible), assignment_settings.source_reuse_limit),
        )
        calculation = calculate_costs(layout, target.rgb, eligible, assignment_settings)
        relaxed_cell_costs = (
            (float(np.min(row)) for row in calculation.costs)
            if isinstance(calculation.costs, tuple)
            else (float(value) for value in np.min(calculation.costs, axis=1))
        )
        relaxed_total_error = math.fsum(relaxed_cell_costs)
        relaxed_mean_error = relaxed_total_error / len(layout.cells)
        if (prune and len(exact_results) >= top_k
                and _is_strictly_worse(
                    relaxed_mean_error,
                    exact_results[top_k - 1].mean_assignment_error,
                )):
            pruned_count += 1
            completed += 1
            del calculation
            report(target.source_id, "pruned")
            continue

        assignment = solve_assignment(
            layout, target.source_id, calculation,
            matching_algorithm=assignment_settings.matching_algorithm,
            source_reuse_limit=assignment_settings.source_reuse_limit,
        )
        mean_error = assignment.total_cost / len(layout.cells)
        exact_results.append(RankedTarget(target.source_id, mean_error, layout, assignment))
        exact_results.sort(key=lambda result: (result.mean_assignment_error, result.target_id))
        del exact_results[top_k:]
        if assignment_settings.matching_algorithm == "exact":
            exact_count += 1
        else:
            greedy_count += 1
        completed += 1
        del calculation
        report(target.source_id, assignment_settings.matching_algorithm)

    status: Literal["complete", "partial"] = (
        "complete" if completed == len(ordered_candidates) else "partial"
    )
    return RankingResult(
        tuple(exact_results), status, int(top_k), len(ordered_candidates),
        completed, exact_count, pruned_count, greedy_count,
    )


__all__ = ["RankedTarget", "RankingProgress", "RankingResult", "rank_targets"]