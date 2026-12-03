"""Preprocessing package for CSE480 Machine Vision Project (Member 1)."""

from src.preprocessing.filters import (
    build_gaussian_kernel,
    build_mean_kernel,
    convolve_image,
    gaussian_filter,
    mean_filter,
    median_filter,
)
from src.preprocessing.histogram import (
    compute_cdf,
    compute_histogram,
    contrast_stretching,
    equalize_channel,
    histogram_equalization,
    stretch_channel,
)
from src.preprocessing.normalization import (
    minmax_normalize,
    normalize_intensity,
    normalized_to_uint8,
    scale_unit_range,
    zscore_normalize,
)
from src.preprocessing.resizing import (
    SUPPORTED_RESOLUTIONS,
    PreprocessingConfig,
    preprocess_image,
    resize_image,
    resize_mask,
)

__all__ = [
    "SUPPORTED_RESOLUTIONS",
    "PreprocessingConfig",
    "build_gaussian_kernel",
    "build_mean_kernel",
    "compute_cdf",
    "compute_histogram",
    "contrast_stretching",
    "convolve_image",
    "equalize_channel",
    "gaussian_filter",
    "histogram_equalization",
    "mean_filter",
    "median_filter",
    "minmax_normalize",
    "normalize_intensity",
    "normalized_to_uint8",
    "preprocess_image",
    "resize_image",
    "resize_mask",
    "scale_unit_range",
    "stretch_channel",
    "zscore_normalize",
]
