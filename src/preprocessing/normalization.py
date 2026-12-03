"""Per-image intensity normalization utilities.

Implements per-image min-max scaling and per-image zero-mean / unit-variance
(z-score) normalization with explicit constant-image protection and documented
output dtypes and value ranges.

Conventions:
- Never mutates the input image.
- Float outputs are ``np.float32`` for memory efficiency and PyTorch/NumPy parity.
- Constant images (range <= ``eps`` or std <= ``eps``) map cleanly to zeros
  rather than producing ``NaN`` or ``Inf``.
"""

from __future__ import annotations

import numpy as np


def _validate_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError("Input image must be non-empty.")
    return arr


def minmax_normalize(
    image: np.ndarray,
    per_channel: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalize image intensities to ``[0.0, 1.0]`` per image (or per channel).

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    per_channel:
        If True and image is 3D, normalize each channel independently.
        If False (default), normalize using global per-image min and max.
    eps:
        Threshold below which ``max - min`` is treated as constant (returns 0.0).

    Returns
    -------
    np.ndarray
        ``float32`` array with values in ``[0.0, 1.0]``.
    """
    arr = _validate_image(image).astype(np.float32, copy=True)

    if arr.ndim == 2 or not per_channel:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = hi - lo
        if span <= eps:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip((arr - lo) / span, 0.0, 1.0).astype(np.float32)

    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        ch = arr[:, :, c]
        lo = float(np.min(ch))
        hi = float(np.max(ch))
        span = hi - lo
        if span > eps:
            out[:, :, c] = np.clip((ch - lo) / span, 0.0, 1.0)
    return out


def zscore_normalize(
    image: np.ndarray,
    per_channel: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """Standardize image intensities to zero mean and unit variance per image.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    per_channel:
        If True and image is 3D, standardize each channel independently.
        If False (default), standardize across all pixels of the image.
    eps:
        Threshold below which standard deviation is treated as constant
        (outputs 0.0 to avoid divide-by-zero).

    Returns
    -------
    np.ndarray
        ``float32`` array with mean ~ 0.0 and std ~ 1.0 (or 0.0 for constant inputs).
    """
    arr = _validate_image(image).astype(np.float32, copy=True)

    if arr.ndim == 2 or not per_channel:
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std <= eps:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - mean) / std).astype(np.float32)

    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        ch = arr[:, :, c]
        mean = float(np.mean(ch))
        std = float(np.std(ch))
        if std > eps:
            out[:, :, c] = (ch - mean) / std
    return out


def scale_unit_range(image: np.ndarray) -> np.ndarray:
    """Scale an 8-bit image deterministically from ``[0, 255]`` to ``[0.0, 1.0]``."""
    arr = _validate_image(image).astype(np.float32, copy=True)
    return np.clip(arr / 255.0, 0.0, 1.0).astype(np.float32)


def normalized_to_uint8(
    image: np.ndarray,
    method: str = "auto",
    clip_std: float = 3.0,
) -> np.ndarray:
    """Convert a normalized float image back to ``uint8`` ``[0, 255]`` for display or uint8 pipelines.

    Parameters
    ----------
    image:
        Normalized ``float`` (or ``uint8``) array.
    method:
        - ``"minmax"``: maps ``[0.0, 1.0]`` -> ``[0, 255]``.
        - ``"zscore"``: clips to ``[-clip_std, +clip_std]`` and linearly maps to ``[0, 255]``.
        - ``"auto"``: infers ``"minmax"`` if values lie in ``[0, 1]``, else ``"zscore"``.
    clip_std:
        Symmetric clipping bound in standard deviations for ``"zscore"`` mapping.

    Returns
    -------
    np.ndarray
        ``uint8`` array in ``[0, 255]``.
    """
    arr = _validate_image(image)
    if arr.dtype == np.uint8:
        return arr.copy()

    f = arr.astype(np.float32, copy=False)
    if method == "auto":
        if float(np.min(f)) >= -1e-6 and float(np.max(f)) <= 1.0 + 1e-6:
            method = "minmax"
        else:
            method = "zscore"

    if method == "minmax":
        return np.clip(np.rint(f * 255.0), 0.0, 255.0).astype(np.uint8)
    if method == "zscore":
        if clip_std <= 0.0:
            raise ValueError(f"clip_std must be > 0, got {clip_std}.")
        clipped = np.clip(f, -clip_std, clip_std)
        scaled = (clipped + clip_std) / (2.0 * clip_std) * 255.0
        return np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)
    raise ValueError(f"Unsupported method '{method}'. Choose 'auto', 'minmax', or 'zscore'.")


def normalize_intensity(
    image: np.ndarray,
    method: str = "minmax",
    per_channel: bool = False,
    eps: float = 1e-8,
    as_uint8: bool = False,
    clip_std: float = 3.0,
) -> np.ndarray:
    """Unified per-image intensity normalization dispatcher.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    method:
        One of ``"minmax"``, ``"zscore"``, or ``"scale_01"``.
    per_channel:
        Whether to compute statistics per channel (3D images only).
    eps:
        Numerical stability guard for constant images.
    as_uint8:
        If True, maps the normalized result into ``uint8`` ``[0, 255]`` using
        :func:`normalized_to_uint8` so downstream uint8 colour-space/descriptor
        functions can consume it directly.
    clip_std:
        Clipping bound used only when ``method="zscore"`` and ``as_uint8=True``.
    """
    if method == "minmax":
        norm = minmax_normalize(image, per_channel=per_channel, eps=eps)
        return normalized_to_uint8(norm, method="minmax") if as_uint8 else norm
    if method == "zscore":
        norm = zscore_normalize(image, per_channel=per_channel, eps=eps)
        return (
            normalized_to_uint8(norm, method="zscore", clip_std=clip_std)
            if as_uint8
            else norm
        )
    if method == "scale_01":
        norm = scale_unit_range(image)
        return normalized_to_uint8(norm, method="minmax") if as_uint8 else norm
    raise ValueError(
        f"Unsupported normalization method '{method}'. "
        "Choose from 'minmax', 'zscore', or 'scale_01'."
    )
