"""From-scratch histogram counting, histogram equalization, and contrast stretching.

Implements explicit histogram counting and cumulative distribution function (CDF)
logic without calling high-level histogram equalization or contrast stretching
wrappers (e.g., ``cv2.equalizeHist`` or ``skimage.exposure``). Library colour
conversion between RGB and HSV is permitted by the project specification.

Assumptions & Edge Cases:
- Input images are 2D grayscale ``(H, W)`` or 3D RGB ``(H, W, 3)`` ``uint8``
  arrays in ``[0, 255]`` (float images in ``[0, 1]`` or ``[0, 255]`` are cleanly
  validated/converted to ``uint8`` without mutating the caller's array).
- Constant images (where all pixels share a single value, so ``cdf_min == N`` or
  ``high_val <= low_val``) are returned unchanged as a copy with zero
  divide-by-zero risk.
- Output values are clipped to ``[0, 255]`` and returned as ``np.uint8``.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_uint8_copy(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, 3) image, got shape {arr.shape}."
        )
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel RGB image for 3D input, got {arr.shape[2]} channels."
        )
    if arr.size == 0:
        raise ValueError("Input image must be non-empty.")

    if arr.dtype == np.uint8:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.max(arr))
        min_val = float(np.min(arr))
        if min_val >= 0.0 and max_val <= 1.0:
            return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def compute_histogram(
    channel: np.ndarray,
    num_bins: int = 256,
    value_range: tuple[float, float] = (0.0, 255.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a 1D intensity histogram from scratch.

    Parameters
    ----------
    channel:
        Single-channel array (any shape; flattened internally).
    num_bins:
        Number of histogram bins (default 256 for 8-bit intensities).
    value_range:
        Inclusive ``(min_val, max_val)`` range for binning.

    Returns
    -------
    counts : np.ndarray
        ``int64`` array of shape ``(num_bins,)`` containing pixel counts per bin.
    bin_edges : np.ndarray
        ``float64`` array of shape ``(num_bins + 1,)`` containing bin edges.
    """
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}.")
    low, high = float(value_range[0]), float(value_range[1])
    if high <= low:
        raise ValueError(f"Invalid value_range {value_range}: high must exceed low.")

    flat = np.asarray(channel).ravel()
    bin_edges = np.linspace(low, high + (1.0 if num_bins == 256 and high == 255.0 and low == 0.0 else 0.0), num_bins + 1, dtype=np.float64)

    if flat.size == 0:
        return np.zeros(num_bins, dtype=np.int64), bin_edges

    # Fast exact path for standard 8-bit 256-level histogram
    if num_bins == 256 and low == 0.0 and high == 255.0 and flat.dtype == np.uint8:
        counts = np.bincount(flat, minlength=256).astype(np.int64)
        return counts, bin_edges

    # General from-scratch binning
    scaled = (flat.astype(np.float64) - low) / (high - low)
    bin_indices = np.floor(scaled * num_bins).astype(np.int64)
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    counts = np.bincount(bin_indices, minlength=num_bins).astype(np.int64)
    return counts, bin_edges


def compute_cdf(hist: np.ndarray, normalize: bool = False) -> np.ndarray:
    """Compute the cumulative distribution function (CDF) from histogram counts.

    Parameters
    ----------
    hist:
        1D array of non-negative histogram counts.
    normalize:
        If True, divide by total count so the CDF lies in ``[0.0, 1.0]``.

    Returns
    -------
    np.ndarray
        Cumulative counts (``int64``) if ``normalize=False``, or normalized
        probabilities (``float64``) if ``normalize=True``.
    """
    counts = np.asarray(hist, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError(f"Expected 1D histogram array, got shape {counts.shape}.")
    cdf = np.cumsum(counts, dtype=np.int64)
    if not normalize:
        return cdf
    total = int(cdf[-1]) if cdf.size > 0 else 0
    if total == 0:
        return np.zeros_like(cdf, dtype=np.float64)
    return cdf.astype(np.float64) / float(total)


def equalize_channel(channel_u8: np.ndarray) -> np.ndarray:
    """Equalize a single 8-bit grayscale/intensity channel using custom histogram & CDF.

    Uses the standard discrete CDF remapping:
    ``T(v) = round((CDF(v) - CDF_min) / (N - CDF_min) * 255)``.
    If all pixels have the same value (constant image, ``N == CDF_min``),
    returns an unmodified copy without division by zero.
    """
    ch = np.asarray(channel_u8)
    if ch.ndim != 2 or ch.dtype != np.uint8:
        raise ValueError(
            f"equalize_channel expects a 2D uint8 array, got shape={ch.shape}, dtype={ch.dtype}."
        )
    hist, _ = compute_histogram(ch, num_bins=256, value_range=(0.0, 255.0))
    cdf = compute_cdf(hist, normalize=False)
    total_pixels = int(ch.size)
    nonzero_cdf = cdf[hist > 0]
    if total_pixels == 0 or nonzero_cdf.size == 0:
        return ch.copy()

    cdf_min = int(nonzero_cdf[0])
    denom = total_pixels - cdf_min
    if denom <= 0:
        # Constant image: every pixel sits in a single bin
        return ch.copy()

    lut = np.clip(
        np.rint(((cdf.astype(np.float64) - cdf_min) / float(denom)) * 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)
    return lut[ch]


def histogram_equalization(
    image: np.ndarray,
    mode: str = "hsv_v",
) -> np.ndarray:
    """Apply from-scratch histogram equalization to a grayscale or RGB image.

    Parameters
    ----------
    image:
        Input 2D grayscale ``(H, W)`` or 3D RGB ``(H, W, 3)`` image. Left unmodified.
    mode:
        For RGB images:
        - ``"hsv_v"`` (default): convert RGB -> HSV, equalize the V (Value)
          channel using custom histogram/CDF logic, convert back HSV -> RGB.
          Preserves hue and avoids colour casts.
        - ``"per_channel"``: equalize R, G, and B channels independently.

    Returns
    -------
    np.ndarray
        ``uint8`` equalized copy in ``[0, 255]`` with the same shape as input.
    """
    img = _to_uint8_copy(image)
    if img.ndim == 2:
        return equalize_channel(img)

    if mode == "hsv_v":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[:, :, 2] = equalize_channel(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if mode == "per_channel":
        out = np.empty_like(img)
        for c in range(3):
            out[:, :, c] = equalize_channel(img[:, :, c])
        return out
    raise ValueError(f"Unsupported mode '{mode}'. Choose 'hsv_v' or 'per_channel'.")


def stretch_channel(
    channel_u8: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> np.ndarray:
    """Linearly stretch a single 8-bit channel using custom histogram & CDF percentiles.

    Finds ``low_val`` and ``high_val`` directly from our custom histogram/CDF:
    - When ``lower_percentile == 0`` and ``upper_percentile == 100``, uses exact
      minimum and maximum occupied intensity bins.
    - Otherwise finds the first intensity bin where normalized CDF reaches each
      percentile threshold.
    Constant or degenerate channels (``high_val <= low_val``) are returned as a
    copy unchanged without division by zero.
    """
    ch = np.asarray(channel_u8)
    if ch.ndim != 2 or ch.dtype != np.uint8:
        raise ValueError(
            f"stretch_channel expects a 2D uint8 array, got shape={ch.shape}, dtype={ch.dtype}."
        )
    if not (0.0 <= lower_percentile < upper_percentile <= 100.0):
        raise ValueError(
            "Percentiles must satisfy 0.0 <= lower_percentile < upper_percentile <= 100.0; "
            f"got ({lower_percentile}, {upper_percentile})."
        )

    hist, _ = compute_histogram(ch, num_bins=256, value_range=(0.0, 255.0))
    occupied = np.flatnonzero(hist > 0)
    if occupied.size <= 1:
        # Constant or empty image
        return ch.copy()

    cdf_norm = compute_cdf(hist, normalize=True)

    if lower_percentile == 0.0:
        low_val = int(occupied[0])
    else:
        low_val = int(np.searchsorted(cdf_norm, lower_percentile / 100.0, side="left"))
        low_val = min(low_val, 255)

    if upper_percentile == 100.0:
        high_val = int(occupied[-1])
    else:
        high_val = int(np.searchsorted(cdf_norm, upper_percentile / 100.0, side="left"))
        high_val = min(high_val, 255)

    if high_val <= low_val:
        return ch.copy()

    scale = 255.0 / float(high_val - low_val)
    stretched = (ch.astype(np.float64) - float(low_val)) * scale
    return np.clip(np.rint(stretched), 0.0, 255.0).astype(np.uint8)


def contrast_stretching(
    image: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
    mode: str = "hsv_v",
) -> np.ndarray:
    """Apply from-scratch percentile contrast stretching to a grayscale or RGB image.

    Parameters
    ----------
    image:
        Input 2D grayscale ``(H, W)`` or 3D RGB ``(H, W, 3)`` image. Left unmodified.
    lower_percentile:
        Lower clipping percentile in ``[0, 100)`` (default ``2.0``; use ``0.0``
        for pure min-max stretching).
    upper_percentile:
        Upper clipping percentile in ``(lower_percentile, 100]`` (default ``98.0``;
        use ``100.0`` for pure min-max stretching).
    mode:
        For RGB images:
        - ``"hsv_v"`` (default): stretch the V channel in HSV colour space.
        - ``"per_channel"``: stretch R, G, and B channels independently.

    Returns
    -------
    np.ndarray
        ``uint8`` contrast-stretched copy in ``[0, 255]`` with the same shape.
    """
    img = _to_uint8_copy(image)
    if img.ndim == 2:
        return stretch_channel(
            img, lower_percentile=lower_percentile, upper_percentile=upper_percentile
        )

    if mode == "hsv_v":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[:, :, 2] = stretch_channel(
            hsv[:, :, 2],
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if mode == "per_channel":
        out = np.empty_like(img)
        for c in range(3):
            out[:, :, c] = stretch_channel(
                img[:, :, c],
                lower_percentile=lower_percentile,
                upper_percentile=upper_percentile,
            )
        return out
    raise ValueError(f"Unsupported mode '{mode}'. Choose 'hsv_v' or 'per_channel'.")
