"""TRAIN-only z-score feature standardization (NumPy only).

Rules enforced:
- Mean and population standard deviation (ddof=0) are computed strictly on TRAIN.
- Internal statistics use float64 to prevent float32 accumulation drift.
- Zero-variance (constant) TRAIN columns are handled safely without NaN/Inf.
- Parameters can be saved and reloaded as .npz for full reproducibility.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class TrainStandardizer:
    """Z-score feature standardizer fitted exclusively on TRAIN data."""

    def __init__(self, eps: float = 1e-12) -> None:
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.eps: float = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.zero_var_mask_: np.ndarray | None = None
        self.n_features_: int | None = None

    @staticmethod
    def _validate_2d(X: np.ndarray, name: str = "X") -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 2D array (N, D), got shape {arr.shape}.")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must be non-empty, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values.")
        return arr

    def fit(self, X_train: np.ndarray) -> TrainStandardizer:
        """Compute per-feature mean and std on TRAIN only."""
        arr = self._validate_2d(X_train, name="X_train")
        mean = np.mean(arr, axis=0, dtype=np.float64)
        std = np.std(arr, axis=0, ddof=0, dtype=np.float64)

        zero_var_mask = std < self.eps
        scale = np.where(zero_var_mask, 1.0, std)

        self.mean_ = mean
        self.std_ = std
        self.scale_ = scale
        self.zero_var_mask_ = zero_var_mask
        self.n_features_ = int(arr.shape[1])
        return self

    def transform(
        self,
        X: np.ndarray,
        dtype: np.dtype | type = np.float64,
    ) -> np.ndarray:
        """Apply TRAIN-fitted standardization to any split (TRAIN, VAL, or TEST)."""
        if self.mean_ is None or self.scale_ is None or self.n_features_ is None:
            raise RuntimeError("TrainStandardizer must be fitted on TRAIN before calling transform().")

        arr = self._validate_2d(X, name="X")
        if arr.shape[1] != self.n_features_:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.n_features_}, got {arr.shape[1]}."
            )

        scaled = (arr - self.mean_) / self.scale_
        return scaled.astype(dtype, copy=False)

    def fit_transform(
        self,
        X_train: np.ndarray,
        dtype: np.dtype | type = np.float64,
    ) -> np.ndarray:
        """Fit on TRAIN and return standardized TRAIN matrix."""
        return self.fit(X_train).transform(X_train, dtype=dtype)

    def save(self, path: str | Path) -> Path:
        """Persist TRAIN-fitted scaler statistics to an .npz file."""
        if self.mean_ is None or self.std_ is None or self.scale_ is None or self.zero_var_mask_ is None:
            raise RuntimeError("Cannot save an unfitted TrainStandardizer.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            mean=self.mean_,
            std=self.std_,
            scale=self.scale_,
            zero_var_mask=self.zero_var_mask_,
            eps=np.array(self.eps, dtype=np.float64),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> TrainStandardizer:
        """Reload previously saved TRAIN scaler statistics."""
        data = np.load(path)
        scaler = cls(eps=float(data["eps"]))
        scaler.mean_ = data["mean"].astype(np.float64)
        scaler.std_ = data["std"].astype(np.float64)
        scaler.scale_ = data["scale"].astype(np.float64)
        scaler.zero_var_mask_ = data["zero_var_mask"].astype(bool)
        scaler.n_features_ = int(scaler.mean_.shape[0])
        return scaler
