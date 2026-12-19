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

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_DECODED_PIXEL_LIMIT",
    "ImageError",
    "ImageMetadata",
    "ImageRecord",
    "NormalizationPolicy",
    "decode_image",
    "probe_image",
]
