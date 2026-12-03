"""From-scratch spatial filtering utilities (mean, Gaussian, median).

All spatial filters in this module are implemented explicitly from custom kernels
or NumPy sliding-window operations without relying on ready-made high-level
library filter functions (e.g., ``cv2.blur``, ``cv2.GaussianBlur``,
``cv2.medianBlur``).

Conventions:
- Input images may be 2D grayscale ``(H, W)`` or 3D RGB ``(H, W, C)``.
- Inputs are never modified in place; a processed copy is always returned.
- Border handling supports ``"reflect"`` (default), ``"edge"``, and ``"constant"``.
- Output dtype matches input dtype by default (rounding and clipping to
  ``[0, 255]`` for ``uint8`` images).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve as _scipy_convolve

_SCIPY_BORDER_MAP = {
    "reflect": "reflect",
    "edge": "nearest",
    "constant": "constant",
}

_NUMPY_PAD_MAP = {
    "reflect": "reflect",
    "edge": "edge",
    "constant": "constant",
}


def _validate_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Expected a 2D (H, W) or 3D (H, W, C) image, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError("Input image must be non-empty.")
    return arr


def _validate_kernel_size(kernel_size: int) -> int:
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise TypeError(f"kernel_size must be an integer, got {type(kernel_size).__name__}.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
    return kernel_size


def _validate_border_mode(border_mode: str) -> str:
    if border_mode not in _SCIPY_BORDER_MAP:
        raise ValueError(
            f"Unsupported border_mode '{border_mode}'. "
            f"Choose from {sorted(_SCIPY_BORDER_MAP.keys())}."
        )
    return border_mode


def _cast_to_output_dtype(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    dtype = np.dtype(target_dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(dtype)
    return arr.astype(dtype, copy=False)


def build_mean_kernel(kernel_size: int = 3) -> np.ndarray:
    """Build a normalized 2D box (mean) kernel of shape ``(k, k)``.

    Parameters
    ----------
    kernel_size:
        Positive odd side length ``k`` of the square kernel.

    Returns
    -------
    np.ndarray
        ``float64`` kernel of shape ``(k, k)`` summing to 1.0.
    """
    k = _validate_kernel_size(kernel_size)
    return np.full((k, k), 1.0 / float(k * k), dtype=np.float64)


def build_gaussian_kernel(kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Build a normalized 2D isotropic Gaussian kernel of shape ``(k, k)``.

    Uses the explicit 2D Gaussian density
    ``G(x, y) = exp(-(x^2 + y^2) / (2 * sigma^2))`` normalized so its entries
    sum to 1.0.

    Parameters
    ----------
    kernel_size:
        Positive odd side length ``k``.
    sigma:
        Positive standard deviation in pixels.

    Returns
    -------
    np.ndarray
        ``float64`` kernel of shape ``(k, k)`` summing to 1.0.
    """
    k = _validate_kernel_size(kernel_size)
    if sigma <= 0.0:
        raise ValueError(f"sigma must be strictly positive, got {sigma}.")
    half = k // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * (sigma**2)))
    kernel /= np.sum(kernel)
    return kernel


def convolve_image(
    image: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "reflect",
    output_dtype: np.dtype | None = None,
) -> np.ndarray:
    """Apply 2D spatial convolution channel-by-channel using a custom 2D kernel.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image array.
    kernel:
        2D convolution kernel of shape ``(kh, kw)``.
    border_mode:
        Border handling mode: ``"reflect"``, ``"edge"``, or ``"constant"`` (zero-pad).
    output_dtype:
        Desired output dtype. Defaults to ``image.dtype``.

    Returns
    -------
    np.ndarray
        Filtered copy of the image with the same spatial shape.
    """
    arr = _validate_image(image)
    border_mode = _validate_border_mode(border_mode)
    ker = np.asarray(kernel, dtype=np.float64)
    if ker.ndim != 2:
        raise ValueError(f"kernel must be 2D, got shape {ker.shape}.")

    scipy_mode = _SCIPY_BORDER_MAP[border_mode]
    work = arr.astype(np.float64, copy=False)

    if work.ndim == 2:
        filtered = _scipy_convolve(work, ker, mode=scipy_mode, cval=0.0)
    else:
        filtered = np.empty_like(work, dtype=np.float64)
        for c in range(work.shape[2]):
            filtered[:, :, c] = _scipy_convolve(
                work[:, :, c], ker, mode=scipy_mode, cval=0.0
            )

    target_dtype = arr.dtype if output_dtype is None else np.dtype(output_dtype)
    return _cast_to_output_dtype(filtered, target_dtype)


def mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "reflect",
    output_dtype: np.dtype | None = None,
) -> np.ndarray:
    """Apply a from-scratch spatial mean (box) filter.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    kernel_size:
        Positive odd window size (e.g., 3 or 5).
    border_mode:
        Padding mode: ``"reflect"``, ``"edge"``, or ``"constant"``.
    output_dtype:
        Output dtype; defaults to ``image.dtype``.

    Returns
    -------
    np.ndarray
        Mean-filtered copy of ``image``.
    """
    kernel = build_mean_kernel(kernel_size)
    return convolve_image(
        image, kernel, border_mode=border_mode, output_dtype=output_dtype
    )


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
    border_mode: str = "reflect",
    output_dtype: np.dtype | None = None,
) -> np.ndarray:
    """Apply a from-scratch spatial Gaussian smoothing filter.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    kernel_size:
        Positive odd kernel size (e.g., 3 or 5).
    sigma:
        Gaussian standard deviation in pixels (must be > 0).
    border_mode:
        Padding mode: ``"reflect"``, ``"edge"``, or ``"constant"``.
    output_dtype:
        Output dtype; defaults to ``image.dtype``.

    Returns
    -------
    np.ndarray
        Gaussian-filtered copy of ``image``.
    """
    kernel = build_gaussian_kernel(kernel_size=kernel_size, sigma=sigma)
    return convolve_image(
        image, kernel, border_mode=border_mode, output_dtype=output_dtype
    )


def median_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "reflect",
    output_dtype: np.dtype | None = None,
) -> np.ndarray:
    """Apply a from-scratch spatial median filter using NumPy sliding windows.

    Computes the exact per-pixel neighborhood median across a ``(k, k)`` window
    padded according to ``border_mode`` without calling ``cv2.medianBlur`` or
    ``scipy.ndimage.median_filter``.

    Parameters
    ----------
    image:
        Input 2D ``(H, W)`` or 3D ``(H, W, C)`` image. Left unmodified.
    kernel_size:
        Positive odd window size (e.g., 3 or 5).
    border_mode:
        Padding mode: ``"reflect"``, ``"edge"``, or ``"constant"``.
    output_dtype:
        Output dtype; defaults to ``image.dtype``.

    Returns
    -------
    np.ndarray
        Median-filtered copy of ``image``.
    """
    arr = _validate_image(image)
    k = _validate_kernel_size(kernel_size)
    border_mode = _validate_border_mode(border_mode)
    target_dtype = arr.dtype if output_dtype is None else np.dtype(output_dtype)

    if k == 1:
        return arr.astype(target_dtype, copy=True)

    pad = k // 2
    np_mode = _NUMPY_PAD_MAP[border_mode]
    pad_kwargs = {"constant_values": 0} if np_mode == "constant" else {}

    def _median_2d(channel: np.ndarray) -> np.ndarray:
        padded = np.pad(channel, ((pad, pad), (pad, pad)), mode=np_mode, **pad_kwargs)
        windows = sliding_window_view(padded, (k, k))  # (H, W, k, k)
        flat = windows.reshape(channel.shape[0], channel.shape[1], k * k)
        # For odd k*k, partition at the middle index finds the exact median in O(k^2)
        mid = (k * k) // 2
        return np.partition(flat, mid, axis=-1)[:, :, mid]

    if arr.ndim == 2:
        result = _median_2d(arr)
    else:
        result = np.empty_like(arr)
        for c in range(arr.shape[2]):
            result[:, :, c] = _median_2d(arr[:, :, c])

    return _cast_to_output_dtype(result, target_dtype)
