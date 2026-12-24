"""Layout, crop geometry, and linear-sRGB/CIELAB descriptors for T3.

This module has no UI or renderer dependencies.  It consumes oriented RGB arrays
and produces fixed integer-pixel contracts that later matching and rendering tasks
can share.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from numbers import Integral, Real
import math
from typing import Iterable, Literal, Sequence

import numpy as np


MAX_OUTPUT_SIDE_PIXELS = 40_000
MAX_OUTPUT_PIXELS = 400_000_000
MAX_GRID_CELLS = 1_500
MISMATCH_APPROVAL_THRESHOLD = 0.02
WARN_OUTPUT_PIXELS = 200_000_000
TILE_PADDING_RGB = (128, 128, 128)


class LayoutError(ValueError):
    """A clear layout/configuration error."""


class NominalShape(str, Enum):
    SQUARE = "square"
    LANDSCAPE_3_2 = "3:2"
    PORTRAIT_2_3 = "2:3"
    PORTRAIT_3_4 = "3:4"
    LANDSCAPE_4_3 = "4:3"


TILE_SHAPE_ASPECTS = {
    NominalShape.SQUARE: 1.0,
    NominalShape.LANDSCAPE_3_2: 3.0 / 2.0,
    NominalShape.PORTRAIT_2_3: 2.0 / 3.0,
    NominalShape.PORTRAIT_3_4: 3.0 / 4.0,
    NominalShape.LANDSCAPE_4_3: 4.0 / 3.0,
}


@dataclass(frozen=True)
class CropBounds:
    x0: int
    y0: int
    x1: int
    y1: int

    def __iter__(self):
        yield self.x0
        yield self.y0
        yield self.x1
        yield self.y1

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class Crop:
    bounds: CropBounds
    source_width: int
    source_height: int
    nominal_aspect: float
    position: Literal["center", "start", "end", "fixed"] = "center"

    @property
    def width(self) -> int:
        return self.bounds.width

    @property
    def height(self) -> int:
        return self.bounds.height

    @property
    def actual_aspect(self) -> float:
        return self.width / self.height

    @property
    def retained_fraction(self) -> float:
        return (self.width * self.height) / (self.source_width * self.source_height)


@dataclass(frozen=True)
class GridChoice:
    columns: int
    rows: int
    nominal_aspect: float
    output_width: int
    output_height: int

    @property
    def cell_count(self) -> int:
        return self.columns * self.rows

    @property
    def average_cell_aspect(self) -> float:
        return (self.output_width / self.columns) / (self.output_height / self.rows)

    @property
    def relative_aspect_error(self) -> float:
        return abs(self.average_cell_aspect / self.nominal_aspect - 1.0)

    @property
    def actual_aspect(self) -> float:
        return self.average_cell_aspect

    @property
    def perfectly_fitted(self) -> bool:
        actual = Fraction(self.output_width * self.rows,
                          self.output_height * self.columns)
        nominal = Fraction(self.nominal_aspect).limit_denominator(1_000_000)
        return actual == nominal


@dataclass(frozen=True)
class PixelCell:
    row: int
    column: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def actual_aspect(self) -> float:
        return self.width / self.height


@dataclass(frozen=True)
class ShapeSelection:
    shape: NominalShape
    nominal_aspect: float
    retained_area_by_shape: dict[str, float]


@dataclass(frozen=True)
class LayoutResult:
    output_width: int
    output_height: int
    fit_mode: str
    tile_fit_mode: str
    target_crop: Crop
    grid: GridChoice
    shape: ShapeSelection
    pixel_edges_x: tuple[int, ...]
    pixel_edges_y: tuple[int, ...]
    cells: tuple[PixelCell, ...]
    eligible_target_count: int
    mismatch_requires_approval: bool
    output_warning_requires_resource_review: bool = False


@dataclass(frozen=True)
class LayoutSettings:
    fit_mode: Literal["fill_paper", "keep_target_shape"] = "fill_paper"
    tile_shape: str | NominalShape = "auto"
    cell_limit: int | None = None
    output_width: int | None = None
    output_height: int | None = None
    tile_fit_mode: Literal["fill", "pad"] = "fill"

    def __post_init__(self) -> None:
        normalize_fit_mode(self.fit_mode)
        normalize_tile_fit_mode(self.tile_fit_mode)
        if self.cell_limit is not None:
            _require_exact_int(self.cell_limit, "Cell limit")
            if self.cell_limit < 1:
                raise LayoutError("Cell limit must be at least 1")


@dataclass(frozen=True)
class TileCropSet:
    source_width: int
    source_height: int
    nominal_aspect: float
    crops: tuple[Crop, Crop, Crop]

    @property
    def center(self) -> Crop:
        return self.crops[1]

    @property
    def start(self) -> Crop:
        return self.crops[0]

    @property
    def end(self) -> Crop:
        return self.crops[2]


class TileShape(str, Enum):
    AUTO = "auto"
    SQUARE = "square"
    LANDSCAPE_3_2 = "3:2"
    PORTRAIT_2_3 = "2:3"
    PORTRAIT_3_4 = "3:4"
    LANDSCAPE_4_3 = "4:3"


def normalize_nominal_shape(shape: str | NominalShape | TileShape) -> NominalShape:
    if isinstance(shape, NominalShape):
        return shape
    if isinstance(shape, TileShape):
        text = shape.value
    else:
        text = str(shape).strip().lower()
    aliases = {
        "square": NominalShape.SQUARE,
        "1:1": NominalShape.SQUARE,
        "3:2": NominalShape.LANDSCAPE_3_2,
        "landscape": NominalShape.LANDSCAPE_3_2,
        "2:3": NominalShape.PORTRAIT_2_3,
        "portrait": NominalShape.PORTRAIT_2_3,
        "3:4": NominalShape.PORTRAIT_3_4,
        "4:3": NominalShape.LANDSCAPE_4_3,
    }
    if text not in aliases:
        raise LayoutError("Tile shape must be one of: square, 3:2, 2:3, 3:4, 4:3")
    return aliases[text]


def _require_exact_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise LayoutError(f"{name} must be an integer")
    return int(value)


def validate_nominal_aspect(nominal_aspect: object) -> float:
    if isinstance(nominal_aspect, bool) or not isinstance(nominal_aspect, Real):
        raise LayoutError("Nominal aspect must be numeric")
    value = float(nominal_aspect)
    if not math.isfinite(value) or value <= 0:
        raise LayoutError("Nominal aspect must be positive and finite")
    return value


def normalize_tile_fit_mode(tile_fit_mode: str) -> str:
    if not isinstance(tile_fit_mode, str):
        raise LayoutError("Tile fit mode must be fill or pad")
    text = tile_fit_mode.strip().lower()
    aliases = {"fill": "fill", "crop": "fill", "pad": "pad", "contain": "pad"}
    if text not in aliases:
        raise LayoutError("Tile fit mode must be fill or pad")
    return aliases[text]


def normalize_fit_mode(fit_mode: str) -> str:
    if not isinstance(fit_mode, str):
        raise LayoutError("Fit mode must be fill_paper or keep_target_shape")
    text = fit_mode.strip().lower()
    aliases = {
        "fill_paper": "fill_paper",
        "fill": "fill_paper",
        "keep_target_shape": "keep_target_shape",
        "keep": "keep_target_shape",
    }
    if text not in aliases:
        raise LayoutError("Fit mode must be fill_paper or keep_target_shape")
    return aliases[text]


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert encoded sRGB to linear sRGB at the documented 0.04045 breakpoint."""
    original = np.asarray(srgb)
    channels = np.asarray(original, dtype=np.float64)
    if channels.size:
        if np.issubdtype(original.dtype, np.integer) or channels.max() > 1.0:
            channels = channels / 255.0
    return np.where(channels <= 0.04045, channels / 12.92,
                    ((channels + 0.055) / 1.055) ** 2.4).astype(np.float64)


def linear_srgb_to_lab(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB to CIELAB using a D65 reference white."""
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    if rgb.size:
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = rgb @ matrix.T
    xyz_n = xyz / np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    delta = 6.0 / 29.0
    delta3 = delta ** 3
    f = np.where(xyz_n > delta3,
                 xyz_n ** (1.0 / 3.0),
                 xyz_n / (3.0 * delta ** 2) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 2]),
                     200.0 * (f[..., 1] - f[..., 2])), axis=-1)


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    return linear_srgb_to_lab(srgb_to_linear(srgb))


def spatial_descriptor(rgb: np.ndarray, crop: Crop | CropBounds | None = None) -> np.ndarray:
    """Describe a crop with a 4x4 spatial grid of mean CIELAB values."""
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise LayoutError("RGB source must be an H x W x 3/4 array")
    pixels = pixels[..., :3]
    if np.issubdtype(pixels.dtype, np.floating):
        if pixels.size and np.nanmax(pixels) <= 1.0:
            pixels = np.clip(pixels, 0.0, 1.0)
        else:
            pixels = np.clip(pixels, 0.0, 255.0)
    else:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)

    height, width = pixels.shape[:2]
    if height < 1 or width < 1:
        raise LayoutError("Cannot describe an empty image")

    if isinstance(crop, Crop):
        bounds = crop.bounds
    elif isinstance(crop, CropBounds):
        bounds = crop
    elif crop is None:
        bounds = CropBounds(0, 0, width, height)
    else:
        raise LayoutError("crop must be a Crop or CropBounds")

    if (bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > width or bounds.y1 > height
            or bounds.x1 <= bounds.x0 or bounds.y1 <= bounds.y0):
        raise LayoutError("Crop bounds are outside the source or have no area")

    crop_pixels = pixels[bounds.y0:bounds.y1, bounds.x0:bounds.x1]

    def descriptor_bins(length: int) -> tuple[tuple[int, int], ...]:
        if length < 4:
            positions = np.floor((np.arange(4, dtype=np.float64) + 0.5)
                                 * length / 4.0).astype(int)
            positions = np.clip(positions, 0, length - 1)
            return tuple((int(position), int(position + 1))
                         for position in positions)
        edges = partition_axis(length, 4)
        return tuple((edges[index], edges[index + 1]) for index in range(4))

    xs = descriptor_bins(crop_pixels.shape[1])
    ys = descriptor_bins(crop_pixels.shape[0])
    linear = srgb_to_linear(crop_pixels)
    result = np.empty((4, 4, 3), dtype=np.float64)
    for row in range(4):
        y0, y1 = ys[row]
        for column in range(4):
            x0, x1 = xs[column]
            mean_linear = linear[y0:y1, x0:x1].mean(axis=(0, 1))
            result[row, column] = linear_srgb_to_lab(mean_linear)
    return result


def partition_axis(length: int, parts: int) -> tuple[int, ...]:
    """Partition [0, length] into exact integer edges.

    Quotient pixels are distributed to every part; the first remainder parts
    receive one additional pixel.  Thus columns/rows gain remainder pixels
    from left/top and no pixel is duplicated or omitted.
    """
    length = _require_exact_int(length, "Partition length")
    parts = _require_exact_int(parts, "Partition part count")
    if length < 1:
        raise LayoutError("Partition length must be at least 1")
    if parts < 1:
        raise LayoutError("Partition part count must be at least 1")
    quotient, remainder = divmod(length, parts)
    edges = [0]
    for index in range(parts):
        edges.append(edges[-1] + quotient + (1 if index < remainder else 0))
    return tuple(edges)


def compute_crop(width: int, height: int, nominal_aspect: float,
                 position: Literal["center", "start", "end"] = "center") -> Crop:
    width = _require_exact_int(width, "Source width")
    height = _require_exact_int(height, "Source height")
    if width < 1 or height < 1:
        raise LayoutError("Source dimensions must be at least 1 pixel")
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    source_aspect = width / height
    if source_aspect > nominal_aspect:
        crop_width = max(1, int(round(height * nominal_aspect)))
        crop_width = min(crop_width, width)
        excess = width - crop_width
        offsets = {"start": 0, "center": excess // 2, "end": excess}
        if position not in offsets:
            raise LayoutError("Crop position must be center, start, or end")
        x0 = offsets[position]
        bounds = CropBounds(x0, 0, x0 + crop_width, height)
    else:
        crop_height = max(1, int(round(width / nominal_aspect)))
        crop_height = min(crop_height, height)
        excess = height - crop_height
        offsets = {"start": 0, "center": excess // 2, "end": excess}
        if position not in offsets:
            raise LayoutError("Crop position must be center, start, or end")
        y0 = offsets[position]
        bounds = CropBounds(0, y0, width, y0 + crop_height)
    return Crop(bounds, width, height, nominal_aspect, position)


def all_crop_positions(width: int, height: int, nominal_aspect: float) -> tuple[Crop, ...]:
    return tuple(compute_crop(width, height, nominal_aspect, position)
                 for position in ("start", "center", "end"))


def fixed_crop_bounds(width: int, height: int, nominal_aspect: float,
                      crop_x: float, crop_y: float,
                      crop_width: float, crop_height: float) -> CropBounds:
    """Convert normalized post-rotation fixed-crop coordinates to integer bounds."""
    width = _require_exact_int(width, "Source width")
    height = _require_exact_int(height, "Source height")
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    values = (crop_x, crop_y, crop_width, crop_height)
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise LayoutError("Fixed crop coordinates must be finite numbers")
    crop_x, crop_y, crop_width, crop_height = map(float, values)
    if any(not math.isfinite(value) for value in values):
        raise LayoutError("Fixed crop coordinates must be finite numbers")
    if not (0 <= crop_x <= 1 and 0 <= crop_y <= 1):
        raise LayoutError("Fixed crop position is outside the source")
    if not (0 < crop_width <= 1 and 0 < crop_height <= 1):
        raise LayoutError("Fixed crop dimensions must be greater than zero and at most one")
    if crop_x + crop_width > 1.0000000001 or crop_y + crop_height > 1.0000000001:
        raise LayoutError("Fixed crop must remain within the source")

    normalized_aspect = (crop_width / crop_height) * (width / height)
    if abs(normalized_aspect - nominal_aspect) > 0.02:
        raise LayoutError("Fixed crop aspect is incompatible with the effective tile aspect")

    x0 = min(width - 1, max(0, int(round(crop_x * width))))
    y0 = min(height - 1, max(0, int(round(crop_y * height))))
    x1 = min(width, max(x0 + 1, int(round((crop_x + crop_width) * width))))
    y1 = min(height, max(y0 + 1, int(round((crop_y + crop_height) * height))))
    return CropBounds(x0, y0, x1, y1)


def effective_rotation_quarter_turns(source_width: int, source_height: int,
                                     nominal_aspect: float,
                                     rotation_override: int | None = None) -> int:
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    if rotation_override is not None:
        if isinstance(rotation_override, bool) or not isinstance(rotation_override, Integral):
            raise LayoutError("Rotation override must be zero through three quarter turns")
        rotation_override = int(rotation_override)
        if not 0 <= rotation_override <= 3:
            raise LayoutError("Rotation override must be zero through three quarter turns")
        return rotation_override
    source_aspect = source_width / source_height
    needs_rotation = ((nominal_aspect < 1.0 and source_aspect > 1.0)
                      or (nominal_aspect > 1.0 and source_aspect < 1.0))
    return 1 if needs_rotation else 0


def rotate_source_for_effective_shape(rgb: np.ndarray, quarter_turns: int) -> np.ndarray:
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise LayoutError("Source must be an H x W x 3/4 RGB array")
    if isinstance(quarter_turns, bool) or not isinstance(quarter_turns, Integral):
        raise LayoutError("Rotation quarter turns must be zero through three")
    quarter_turns = int(quarter_turns)
    if not 0 <= quarter_turns <= 3:
        raise LayoutError("Rotation quarter turns must be zero through three")
    if quarter_turns == 0:
        return np.ascontiguousarray(pixels)
    return np.ascontiguousarray(np.rot90(pixels, k=quarter_turns * 3).copy())


def rotate_tile_for_shape(rgb: np.ndarray, nominal_aspect: float) -> np.ndarray:
    """Rotate a mismatched source clockwise once, deterministically."""
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise LayoutError("Tile must be an H x W x 3/4 RGB array")
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    height, width = pixels.shape[:2]
    source_aspect = width / height
    needs_rotation = (
        nominal_aspect < 1.0 and source_aspect > 1.0
    ) or (
        nominal_aspect > 1.0 and source_aspect < 1.0
    )
    if needs_rotation:
        return np.ascontiguousarray(np.rot90(pixels, k=3).copy())
    return np.ascontiguousarray(pixels)


def pad_tile_rgb(rgb: np.ndarray, nominal_aspect: float,
                 padding_rgb: tuple[int, int, int] = TILE_PADDING_RGB) -> np.ndarray:
    """Pad the entire rotated photo into the nominal tile shape."""
    pixels = rotate_tile_for_shape(rgb, nominal_aspect)
    height, width = pixels.shape[:2]
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    source_aspect = width / height
    if abs(source_aspect - nominal_aspect) <= 1e-12:
        return pixels[..., :3].copy()
    if source_aspect > nominal_aspect:
        canvas_height = max(height, int(round(width / nominal_aspect)))
        canvas_width = width
        top = (canvas_height - height) // 2
        left = 0
    else:
        canvas_width = max(width, int(round(height * nominal_aspect)))
        canvas_height = height
        left = (canvas_width - width) // 2
        top = 0
    canvas = np.empty((canvas_height, canvas_width, 3), dtype=np.uint8)
    canvas[:] = np.asarray(padding_rgb, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = pixels[..., :3]
    return np.ascontiguousarray(canvas)


def resize_fitted_tile(rgb: np.ndarray, width: int, height: int,
                       tile_fit_mode: str = "fill",
                       padding_rgb: tuple[int, int, int] = TILE_PADDING_RGB) -> np.ndarray:
    """Resize a prepared tile without losing fill consistency or pad alignment."""
    width = _require_exact_int(width, "Tile width")
    height = _require_exact_int(height, "Tile height")
    if width < 1 or height < 1:
        raise LayoutError("Tile dimensions must be at least 1 pixel")
    mode = normalize_tile_fit_mode(tile_fit_mode)
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise LayoutError("Tile must be an H x W x 3/4 RGB array")
    from PIL import Image
    source_height, source_width = pixels.shape[:2]
    source_aspect = source_width / source_height
    target_aspect = width / height
    image = Image.fromarray(pixels[..., :3])
    if mode == "fill":
        if source_aspect > target_aspect:
            resized_width = max(width, int(round(height * source_aspect)))
            resized = image.resize((resized_width, height), Image.Resampling.LANCZOS)
            left = (resized_width - width) // 2
            resized = resized.crop((left, 0, left + width, height))
        elif source_aspect < target_aspect:
            resized_height = max(height, int(round(width / source_aspect)))
            resized = image.resize((width, resized_height), Image.Resampling.LANCZOS)
            top = (resized_height - height) // 2
            resized = resized.crop((0, top, width, top + height))
        else:
            resized = image.resize((width, height), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)

    if source_aspect > target_aspect:
        resized_width = width
        resized_height = max(1, int(round(width / source_aspect)))
        resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = np.asarray(padding_rgb, dtype=np.uint8)
        top = (height - resized_height) // 2
        canvas[top:top + resized_height, :] = np.asarray(resized, dtype=np.uint8)
        return np.ascontiguousarray(canvas)
    if source_aspect < target_aspect:
        resized_height = height
        resized_width = max(1, int(round(height * source_aspect)))
        resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = np.asarray(padding_rgb, dtype=np.uint8)
        left = (width - resized_width) // 2
        canvas[:, left:left + resized_width] = np.asarray(resized, dtype=np.uint8)
        return np.ascontiguousarray(canvas)
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


def retained_area_fraction(width: int, height: int, nominal_aspect: float) -> float:
    return compute_crop(width, height, nominal_aspect).retained_fraction


def select_tile_shape(sources: Iterable[np.ndarray | tuple[int, int]],
                      output_aspect: float | None = None) -> ShapeSelection:
    """Match output ratio exactly; otherwise rank by log-distance, retained area, then shape order."""
    dimensions: list[tuple[int, int]] = []
    for source in sources:
        if isinstance(source, np.ndarray):
            if source.ndim != 3 or source.shape[2] not in (3, 4):
                raise LayoutError("Source must be an H x W x 3/4 RGB array")
            height, width = source.shape[:2]
        elif isinstance(source, (tuple, list)) and len(source) == 2:
            width = _require_exact_int(source[0], "Source width")
            height = _require_exact_int(source[1], "Source height")
            if width < 1 or height < 1:
                raise LayoutError("Source dimensions must be at least 1 pixel")
        else:
            raise LayoutError("Sources must be RGB arrays or (width, height) tuples")
        dimensions.append((width, height))
    if not dimensions:
        raise LayoutError("Cannot select a tile shape for an empty eligible pool")

    retained: dict[str, float] = {}
    shapes = tuple(TILE_SHAPE_ASPECTS)
    for shape in shapes:
        retained[shape.value] = float(np.mean([
            retained_area_fraction(width, height, TILE_SHAPE_ASPECTS[shape])
            for width, height in dimensions
        ]))
    if output_aspect is None:
        selected = max(shapes, key=lambda shape: (
            retained[shape.value], -shapes.index(shape),
        ))
    else:
        output_aspect = validate_nominal_aspect(output_aspect)
        exact = [shape for shape in shapes
                 if TILE_SHAPE_ASPECTS[shape] == output_aspect]
        if exact:
            selected = exact[0]
        else:
            selected = min(shapes, key=lambda shape: (
                abs(math.log(TILE_SHAPE_ASPECTS[shape] / output_aspect)),
                -retained[shape.value],
                shapes.index(shape),
            ))
    return ShapeSelection(selected, TILE_SHAPE_ASPECTS[selected], retained)


def source_reuse_capacity(source_count: int, reuse_limit: str) -> int:
    """Bound the number of cells by source reuse and the output safety limit."""
    source_count = _require_exact_int(source_count, "Source count")
    if source_count < 1:
        raise LayoutError("Empty eligible pool")
    if reuse_limit == "unlimited":
        return MAX_GRID_CELLS
    multipliers = {"one": 1, "two": 2, "three": 3}
    if reuse_limit not in multipliers:
        raise LayoutError("Invalid source reuse limit")
    return min(MAX_GRID_CELLS, source_count * multipliers[reuse_limit])


def select_grid(output_width: int, output_height: int, nominal_aspect: float,
                eligible_photos: int, cell_limit: int | None = None) -> GridChoice:
    """Best fit among grids using at least 90% of feasible cell capacity."""
    output_width = _require_exact_int(output_width, "Output width")
    output_height = _require_exact_int(output_height, "Output height")
    eligible_photos = _require_exact_int(eligible_photos, "Eligible photo count")
    if output_width < 1 or output_height < 1:
        raise LayoutError("Output dimensions must be at least 1 pixel")
    if eligible_photos < 1:
        raise LayoutError("Empty eligible pool")
    nominal_aspect = validate_nominal_aspect(nominal_aspect)
    if cell_limit is not None:
        cell_limit = _require_exact_int(cell_limit, "Cell limit")
        if cell_limit < 1:
            raise LayoutError("Cell limit must be at least 1")
    maximum = min(eligible_photos, MAX_GRID_CELLS)
    if cell_limit is not None:
        maximum = min(maximum, cell_limit)

    candidates: list[GridChoice] = []
    for rows in range(1, min(maximum, output_height) + 1):
        for columns in range(1, min(maximum // rows, output_width) + 1):
            candidates.append(GridChoice(columns, rows, nominal_aspect,
                                         output_width, output_height))
    if not candidates:
        raise LayoutError("No feasible grid has at least one cell")

    maximum_feasible = max(choice.cell_count for choice in candidates)
    return min((choice for choice in candidates
                if choice.cell_count * 10 >= maximum_feasible * 9),
               key=lambda choice: (choice.relative_aspect_error, -choice.cell_count,
                                   choice.rows, choice.columns))


def validate_output_size(width: int, height: int,
                         max_side: int = MAX_OUTPUT_SIDE_PIXELS,
                         max_pixels: int = MAX_OUTPUT_PIXELS) -> None:
    width = _require_exact_int(width, "Output width")
    height = _require_exact_int(height, "Output height")
    if width < 1 or height < 1:
        raise LayoutError("Output dimensions must include at least one pixel per side")
    if width > max_side or height > max_side:
        raise LayoutError(f"Output side exceeds {max_side:,} pixels: {width} x {height}")
    if width * height > max_pixels:
        raise LayoutError(f"Output pixel count exceeds {max_pixels:,}: {width * height:,}")


def resolve_output_size(target_width: int, target_height: int,
                        paper_width: float, paper_height: float,
                        dpi: int,
                        fit_mode: Literal["fill_paper", "keep_target_shape"] = "fill_paper") -> tuple[int, int]:
    target_width = _require_exact_int(target_width, "Target width")
    target_height = _require_exact_int(target_height, "Target height")
    dpi = _require_exact_int(dpi, "DPI")
    if target_width < 1 or target_height < 1:
        raise LayoutError("Target dimensions must be at least 1 pixel")
    if (isinstance(paper_width, bool) or isinstance(paper_height, bool)
            or not isinstance(paper_width, Real) or not isinstance(paper_height, Real)
            or not math.isfinite(paper_width) or not math.isfinite(paper_height)
            or paper_width <= 0 or paper_height <= 0):
        raise LayoutError("Paper dimensions must be positive finite numbers")
    if dpi < 1:
        raise LayoutError("DPI must be at least 1")

    rounded_width = int(round(paper_width * dpi))
    rounded_height = int(round(paper_height * dpi))
    fit_mode = normalize_fit_mode(fit_mode)
    if fit_mode == "fill_paper":
        result = (rounded_width, rounded_height)
    elif fit_mode == "keep_target_shape":
        long_edge = max(rounded_width, rounded_height)
        target_aspect = target_width / target_height
        if target_width >= target_height:
            result = (long_edge, max(1, int(round(long_edge / target_aspect))))
        else:
            result = (max(1, int(round(long_edge * target_aspect))), long_edge)
    else:
        raise LayoutError("Fit mode must be fill_paper or keep_target_shape")
    validate_output_size(*result)
    return result


def build_layout(target: np.ndarray,
                 eligible_sources: Iterable[np.ndarray | tuple[int, int]],
                 output_width: int | None = None,
                 output_height: int | None = None,
                 settings: LayoutSettings | None = None,
                 nominal_shape: str | NominalShape | TileShape | None = None,
                 cell_limit: int | None = None,
                 fit_mode: str | None = None,
                 source_capacity: int | None = None) -> LayoutResult:
    target_array = np.asarray(target)
    if target_array.ndim != 3 or target_array.shape[2] not in (3, 4):
        raise LayoutError("Target must be an H x W x 3/4 RGB array")
    target_height, target_width = target_array.shape[:2]

    sources = list(eligible_sources)
    if not sources:
        raise LayoutError("Empty eligible pool")

    settings = settings or LayoutSettings()
    settings = LayoutSettings(normalize_fit_mode(settings.fit_mode),
                              settings.tile_shape, settings.cell_limit,
                              settings.output_width, settings.output_height,
                              normalize_tile_fit_mode(settings.tile_fit_mode))
    if output_width is None:
        output_width = settings.output_width
    if output_height is None:
        output_height = settings.output_height
    if output_width is None or output_height is None:
        raise LayoutError("Both output_width and output_height are required")
    if fit_mode is not None:
        settings = LayoutSettings(settings.fit_mode if fit_mode is None else fit_mode,
                                  settings.tile_shape, settings.cell_limit,
                                  settings.output_width, settings.output_height,
                                  settings.tile_fit_mode)
    if cell_limit is not None:
        settings = LayoutSettings(settings.fit_mode, settings.tile_shape, cell_limit,
                                  settings.output_width, settings.output_height,
                                  settings.tile_fit_mode)

    validate_output_size(output_width, output_height)

    if nominal_shape is not None:
        settings = LayoutSettings(settings.fit_mode, nominal_shape,
                                  settings.cell_limit,
                                  settings.output_width, settings.output_height,
                                  settings.tile_fit_mode)

    if settings.tile_shape == "auto" or isinstance(settings.tile_shape, TileShape) and settings.tile_shape == TileShape.AUTO:
        effective_aspect = (target_width / target_height
                            if settings.fit_mode == "keep_target_shape"
                            else output_width / output_height)
        shape = select_tile_shape(sources, effective_aspect)
    else:
        selected = normalize_nominal_shape(settings.tile_shape)
        shape = ShapeSelection(selected, TILE_SHAPE_ASPECTS[selected], {})

    grid_capacity = len(sources) if source_capacity is None else source_capacity
    if isinstance(grid_capacity, bool) or not isinstance(grid_capacity, int):
        raise LayoutError("Source capacity must be an integer")
    if grid_capacity < 1:
        raise LayoutError("Source capacity must be at least 1")
    grid = select_grid(output_width, output_height, shape.nominal_aspect,
                       grid_capacity, settings.cell_limit)

    # The rounded, fixed output aspect controls the target crop in both modes.
    target_nominal_aspect = output_width / output_height
    target_crop = compute_crop(target_width, target_height,
                               target_nominal_aspect)
    edges_x = partition_axis(output_width, grid.columns)
    edges_y = partition_axis(output_height, grid.rows)
    cells = tuple(PixelCell(row, column, edges_x[column], edges_y[row],
                            edges_x[column + 1], edges_y[row + 1])
                  for row in range(grid.rows)
                  for column in range(grid.columns))

    return LayoutResult(
        output_width=output_width,
        output_height=output_height,
        fit_mode=settings.fit_mode,
        tile_fit_mode=normalize_tile_fit_mode(settings.tile_fit_mode),
        target_crop=target_crop,
        grid=grid,
        shape=shape,
        pixel_edges_x=edges_x,
        pixel_edges_y=edges_y,
        cells=cells,
        eligible_target_count=len(sources),
        mismatch_requires_approval=(not grid.perfectly_fitted
                                   or grid.relative_aspect_error > MISMATCH_APPROVAL_THRESHOLD),
        output_warning_requires_resource_review=(output_width * output_height > WARN_OUTPUT_PIXELS),
    )


def get_eligible_sources(pool: Iterable,
                         target: object | None = None,
                         include_target: bool = True) -> list:
    """Apply the T2 pool contract to one target, including duplicate exclusions."""
    if not isinstance(include_target, (bool, np.bool_)):
        raise LayoutError("include_target must be a boolean")

    target_record = getattr(target, "record", target)
    target_path = getattr(target_record, "path", getattr(target, "path", None))
    usable = []
    for item in pool:
        record = getattr(item, "record", item)
        if not getattr(item, "included", True):
            continue
        if not getattr(record, "success", True):
            continue
        item_path = getattr(record, "path", getattr(item, "path", None))
        same_target = (target is not None and (
            record is target_record or
            record is target or
            item is target or
            (item_path is not None and target_path is not None and item_path == target_path)
        ))
        if same_target and not include_target:
            continue
        usable.append(item)
    if not usable:
        raise LayoutError("Empty eligible pool")
    return usable


def plan_tile_crops(rgb: np.ndarray,
                    nominal_aspect: float) -> TileCropSet:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise LayoutError("Tile must be an H x W x 3/4 RGB array")
    height, width = array.shape[:2]
    crops = all_crop_positions(width, height, nominal_aspect)
    return TileCropSet(width, height, nominal_aspect, crops)


def describe_target(layout: LayoutResult, target: np.ndarray) -> np.ndarray:
    return spatial_descriptor(target, layout.target_crop)


def target_cell_bounds(layout: LayoutResult, target: np.ndarray) -> tuple[CropBounds, ...]:
    """Map each fixed-output grid cell to a crop in the oriented target crop."""
    array = np.asarray(target)
    if array.ndim < 2:
        raise LayoutError("Target must be an RGB array")
    target_height, target_width = array.shape[:2]
    if target_width != layout.target_crop.source_width or target_height != layout.target_crop.source_height:
        raise LayoutError("Target dimensions do not match layout target geometry")

    cropped_width = layout.target_crop.width
    cropped_height = layout.target_crop.height
    xs = partition_axis(cropped_width, layout.grid.columns)
    ys = partition_axis(cropped_height, layout.grid.rows)
    return tuple(
        CropBounds(
            layout.target_crop.bounds.x0 + xs[cell.column],
            layout.target_crop.bounds.y0 + ys[cell.row],
            layout.target_crop.bounds.x0 + xs[cell.column + 1],
            layout.target_crop.bounds.y0 + ys[cell.row + 1],
        )
        for cell in layout.cells
    )


def describe_target_cells(layout: LayoutResult, target: np.ndarray) -> tuple[np.ndarray, ...]:
    """Describe target cells in row-major output-grid order."""
    array = np.asarray(target)
    return tuple(spatial_descriptor(array, bounds)
                 for bounds in target_cell_bounds(layout, target))


def describe_tile_crops(rgb: np.ndarray,
                        nominal_aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plan = plan_tile_crops(rgb, nominal_aspect)
    return tuple(spatial_descriptor(rgb, crop) for crop in plan.crops)


# Short aliases for straightforward integration and hidden T3 checks.
CropGeometry = Crop
Grid = GridChoice
Layout = LayoutResult
linear_to_lab = linear_srgb_to_lab
rgb_to_linear_srgb = srgb_to_linear
rgb_to_lab = srgb_to_lab
compute_pixel_partition = partition_axis
compute_crop_geometry = compute_crop
choose_tile_shape = select_tile_shape
choose_grid = select_grid
