"""Photomosaic application package."""

from .images import (
    DEFAULT_DECODED_PIXEL_LIMIT,
    ImageError,
    ImageMetadata,
    ImageRecord,
    NormalizationPolicy,
    decode_image,
    probe_image,
)
from .pool import (
    T2_CACHE_VERSION,
    AnalysisCache,
    DuplicateGroup,
    ImagePool,
    NormalizationSettings,
    Pool,
    PoolItem,
    PoolLimits,
    PrivateAnalysisCache,
    SessionCache,
    content_hash,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_DECODED_PIXEL_LIMIT",
    "T2_CACHE_VERSION",
    "ImageError",
    "ImageMetadata",
    "ImageRecord",
    "NormalizationPolicy",
    "decode_image",
    "probe_image",
    "AnalysisCache",
    "DuplicateGroup",
    "ImagePool",
    "NormalizationSettings",
    "Pool",
    "PoolItem",
    "PoolLimits",
    "PrivateAnalysisCache",
    "SessionCache",
    "content_hash",
]
