"""Image and mask resizing utilities plus the shared team preprocessing pipeline.

Conventions:
- ``size`` arguments always follow ``(height, width)`` order (NumPy / PyTorch convention).
- Images default to ``INTER_AREA`` when downscaling and ``INTER_LINEAR`` when
  upscaling (``interpolation="auto"``).
- Segmentation masks ALWAYS use nearest-neighbour interpolation (``cv2.INTER_NEAREST``)
  so integer trimap class IDs ``{0, 1, 2}`` are never blended.
- :func:`preprocess_image` is stateless: it takes an RGB ``uint8`` image and an
  explicit :class:`PreprocessingConfig` (or dict), never reloads data, and never
  modifies the input image or labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.preprocessing.filters import gaussian_filter, mean_filter, median_filter
from src.preprocessing.histogram import contrast_stretching, histogram_equalization
from src.preprocessing.normalization import normalize_intensity

SUPPORTED_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (128, 128),
    (96, 96),
    (64, 64),
)

_INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"size must be a (height, width) 2-tuple, got {size!r}.")
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Target height and width must be positive, got {(h, w)}.")
    return (h, w)


def resize_image(
    image: np.ndarray,
    size: tuple[int, int] = (128, 128),
    interpolation: str = "auto",
) -> np.ndarray:
    """Resize a 2D grayscale or 3D RGB image to ``(height, width)``.

    Parameters
    ----------
    image:
        Input array of shape ``(H, W)`` or ``(H, W, C)``. Left unmodified.
    size:
        Target ``(height, width)`` tuple.
    interpolation:
        ``"auto"`` (uses ``INTER_AREA`` when downscaling, ``INTER_LINEAR``
        when upscaling), or one of ``"nearest"``, ``"bilinear"``, ``"bicubic"``,
        ``"area"``.

    Returns
    -------
    np.ndarray
        Resized copy preserving channel count and dtype.
    """
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {arr.shape}."
        )
    target_h, target_w = _validate_size(size)
    src_h, src_w = arr.shape[:2]

    if src_h == target_h and src_w == target_w:
        return arr.copy()

    if interpolation == "auto":
        interp_flag = (
            cv2.INTER_AREA
            if (target_h < src_h or target_w < src_w)
            else cv2.INTER_LINEAR
        )
    elif interpolation in _INTERP_MAP:
        interp_flag = _INTERP_MAP[interpolation]
    else:
        raise ValueError(
            f"Unsupported interpolation '{interpolation}'. "
            f"Choose 'auto' or one of {sorted(_INTERP_MAP.keys())}."
        )

    # OpenCV expects dsize=(width, height)
    resized = cv2.resize(arr, (target_w, target_h), interpolation=interp_flag)
    return resized


def resize_mask(
    mask: np.ndarray,
    size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Resize a 2D integer segmentation mask using nearest-neighbour interpolation.

    Always uses ``cv2.INTER_NEAREST`` so discrete class IDs (e.g., ``{0, 1, 2}``)
    are strictly preserved without introducing interpolated intermediate values.

    Parameters
    ----------
    mask:
        Input 2D integer array of shape ``(H, W)``. Left unmodified.
    size:
        Target ``(height, width)`` tuple (default ``(256, 256)`` for Milestone 2).

    Returns
    -------
    np.ndarray
        Resized 2D mask with the exact same dtype and a subset of original class IDs.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D segmentation mask (H, W), got shape {arr.shape}.")
    target_h, target_w = _validate_size(size)
    if arr.shape == (target_h, target_w):
        return arr.copy()
    return cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_NEAREST)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Explicit, serializable preprocessing configuration shared across the team.

    Attributes
    ----------
    resolution:
        Target ``(height, width)`` after resizing (e.g., ``(128, 128)``).
        Set to ``None`` to skip resizing.
    interpolation:
        Image resize interpolation mode (default ``"auto"``).
    operation:
        Single preprocessing operation applied after resizing:
        ``"none"``, ``"mean_filter"``, ``"gaussian_filter"``, ``"median_filter"``,
        ``"hist_eq"``, ``"contrast_stretch"``, ``"minmax_norm"``, ``"zscore_norm"``.
    params:
        Explicit keyword arguments forwarded to the selected operation.
    """

    resolution: tuple[int, int] | None = (128, 128)
    interpolation: str = "auto"
    operation: str = "none"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["resolution"] is not None:
            data["resolution"] = list(data["resolution"])
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreprocessingConfig":
        res = data.get("resolution", (128, 128))
        res_tuple = tuple(int(x) for x in res) if res is not None else None
        return cls(
            resolution=res_tuple,
            interpolation=str(data.get("interpolation", "auto")),
            operation=str(data.get("operation", "none")),
            params=dict(data.get("params", {})),
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "PreprocessingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig | dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply an explicit preprocessing configuration to a single RGB/grayscale image.

    Parameters
    ----------
    image:
        Input image array (left unmodified).
    config:
        :class:`PreprocessingConfig` or equivalent dictionary. If ``None``,
        defaults to resizing to ``(128, 128)`` with ``operation="none"``.

    Returns
    -------
    np.ndarray
        Processed copy of ``image``.
    """
    if config is None:
        cfg = PreprocessingConfig()
    elif isinstance(config, dict):
        cfg = PreprocessingConfig.from_dict(config)
    elif isinstance(config, PreprocessingConfig):
        cfg = config
    else:
        raise TypeError(f"Unsupported config type: {type(config).__name__}.")

    out = np.asarray(image).copy()
    if cfg.resolution is not None:
        out = resize_image(out, size=cfg.resolution, interpolation=cfg.interpolation)

    op = cfg.operation
    params = dict(cfg.params)

    if op == "none":
        return out
    if op == "mean_filter":
        return mean_filter(out, **params)
    if op == "gaussian_filter":
        return gaussian_filter(out, **params)
    if op == "median_filter":
        return median_filter(out, **params)
    if op == "hist_eq":
        return histogram_equalization(out, **params)
    if op == "contrast_stretch":
        return contrast_stretching(out, **params)
    if op == "minmax_norm":
        return normalize_intensity(out, method="minmax", **params)
    if op == "zscore_norm":
        return normalize_intensity(out, method="zscore", **params)

    raise ValueError(
        f"Unsupported preprocessing operation '{op}'. Expected one of: "
        "'none', 'mean_filter', 'gaussian_filter', 'median_filter', "
        "'hist_eq', 'contrast_stretch', 'minmax_norm', 'zscore_norm'."
    )
