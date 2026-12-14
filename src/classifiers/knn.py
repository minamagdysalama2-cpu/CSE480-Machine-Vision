"""From-scratch NumPy-only 1-NN and K-NN classifiers.

Rules enforced:
- Uses NumPy only (zero scikit-learn neighbors usage).
- Separates distance calculation, neighbour selection, and voting.
- Standardizes features using TRAIN statistics only (via TrainStandardizer).
- Uniform majority voting over K nearest TRAIN neighbours.
- Tie-breaking: selects the class among the tied top-voted classes whose
  nearest neighbour is closest (reduces to 1-NN if all K neighbours differ).
- Uses stable sorting so equal-distance duplicates are 100% deterministic.
"""

from __future__ import annotations

import numpy as np

from src.classifiers.distance_metrics import (
    SUPPORTED_METRICS,
    compute_pairwise_distances,
)
from src.classifiers.standardization import TrainStandardizer


def select_k_nearest(
    distances: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (neighbor_indices, neighbor_distances) of shape (N_query, k),
    sorted from nearest to farthest using a stable sort for determinism.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"distances must be 2D (N_query, N_train), got {d.shape}.")
    n_q, n_tr = d.shape
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError(f"k must be an integer, got {k!r}.")
    k_int = int(k)
    if k_int < 1 or k_int > n_tr:
        raise ValueError(
            f"k must satisfy 1 <= k <= N_train ({n_tr}), got k={k_int}."
        )

    # Stable sort guarantees deterministic selection when duplicate distances exist
    sorted_idx = np.argsort(d, axis=1, kind="stable")[:, :k_int]
    row_idx = np.arange(n_q)[:, None]
    sorted_dists = d[row_idx, sorted_idx]
    return sorted_idx, sorted_dists


def majority_vote_with_tie_break(neighbor_labels: np.ndarray) -> np.ndarray:
    """Uniform majority vote over ordered neighbor_labels (N_query, k).

    neighbor_labels[:, 0] must be the nearest neighbour, neighbor_labels[:, -1]
    the farthest among the K selected neighbours. Ties among top-voted classes
    are broken by whichever tied class appears closest (smallest column index).
    """
    lbls = np.asarray(neighbor_labels, dtype=np.int64)
    if lbls.ndim != 2 or lbls.shape[0] == 0 or lbls.shape[1] == 0:
        raise ValueError(
            f"neighbor_labels must be non-empty 2D (N_query, k), got {lbls.shape}."
        )

    n_q, k = lbls.shape
    if k == 1:
        return lbls[:, 0].copy()

    preds = np.empty(n_q, dtype=np.int64)
    for i in range(n_q):
        row = lbls[i].tolist()
        counts: dict[int, int] = {}
        for cls in row:
            counts[cls] = counts.get(cls, 0) + 1
        max_count = max(counts.values())
        # Iterate from nearest to farthest; pick the first class achieving max_count
        for cls in row:
            if counts[cls] == max_count:
                preds[i] = cls
                break

    return preds


def predict_from_distances(
    distances: np.ndarray,
    y_train: np.ndarray,
    k: int,
) -> np.ndarray:
    """Predict labels directly from a precomputed (N_query, N_train) distance matrix."""
    y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    if distances.ndim != 2 or distances.shape[1] != y_tr.shape[0]:
        raise ValueError(
            f"distances shape {distances.shape} does not match y_train length {y_tr.shape[0]}."
        )
    neighbor_idx, _ = select_k_nearest(distances, k=k)
    neighbor_labels = y_tr[neighbor_idx]
    return majority_vote_with_tie_break(neighbor_labels)


class KNNClassifier:
    """From-scratch NumPy K-NN classifier with optional TRAIN-only standardization."""

    def __init__(
        self,
        k: int = 1,
        metric: str = "euclidean",
        standardize: bool = True,
        batch_size: int = 256,
        eps: float = 1e-12,
    ) -> None:
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or int(k) < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        metric_norm = metric.strip().lower()
        if metric_norm not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric '{metric}'. Choose from {SUPPORTED_METRICS}."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.k: int = int(k)
        self.metric: str = metric_norm
        self.standardize: bool = bool(standardize)
        self.batch_size: int = int(batch_size)
        self.eps: float = float(eps)

        self.scaler_: TrainStandardizer | None = None
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> KNNClassifier:
        """Store TRAIN references and fit TRAIN-only standardizer if enabled."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)

        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError(f"X_train must be non-empty 2D, got {X_arr.shape}.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X_train rows ({X_arr.shape[0]}) != y_train length ({y_arr.shape[0]})."
            )
        if self.k > X_arr.shape[0]:
            raise ValueError(
                f"k={self.k} exceeds available TRAIN samples ({X_arr.shape[0]})."
            )

        if self.standardize:
            self.scaler_ = TrainStandardizer(eps=self.eps).fit(X_arr)
            self.X_train_ = self.scaler_.transform(X_arr, dtype=np.float64)
        else:
            if not np.all(np.isfinite(X_arr)):
                raise ValueError("X_train contains NaN or Inf values.")
            self.scaler_ = None
            self.X_train_ = X_arr.copy()

        self.y_train_ = y_arr.copy()
        return self

    def compute_distances(self, X_query: np.ndarray) -> np.ndarray:
        """Transform X_query (with TRAIN scaler) and compute (N_query, N_train) distances."""
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("KNNClassifier must be fitted on TRAIN before prediction.")
        if self.standardize:
            assert self.scaler_ is not None
            Q = self.scaler_.transform(X_query, dtype=np.float64)
        else:
            Q = np.asarray(X_query, dtype=np.float64)
        return compute_pairwise_distances(
            Q,
            self.X_train_,
            metric=self.metric,
            batch_size=self.batch_size,
            eps=self.eps,
        )

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        """Predict labels for X_query using batched distance computation for bounded RAM."""
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("KNNClassifier must be fitted on TRAIN before prediction.")

        if self.standardize:
            assert self.scaler_ is not None
            Q = self.scaler_.transform(X_query, dtype=np.float64)
        else:
            Q = np.asarray(X_query, dtype=np.float64)
            if Q.ndim != 2 or Q.shape[0] == 0:
                raise ValueError(f"X_query must be non-empty 2D, got {Q.shape}.")

        n_q = Q.shape[0]
        preds = np.empty(n_q, dtype=np.int64)
        for start in range(0, n_q, self.batch_size):
            end = min(start + self.batch_size, n_q)
            d_batch = compute_pairwise_distances(
                Q[start:end],
                self.X_train_,
                metric=self.metric,
                batch_size=self.batch_size,
                eps=self.eps,
            )
            preds[start:end] = predict_from_distances(d_batch, self.y_train_, k=self.k)

        return preds


def predict_1nn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    standardize: bool = True,
    batch_size: int = 256,
) -> np.ndarray:
    """Convenience 1-NN classifier using Euclidean distance (fixed baseline)."""
    clf = KNNClassifier(
        k=1,
        metric="euclidean",
        standardize=standardize,
        batch_size=batch_size,
    )
    return clf.fit(X_train, y_train).predict(X_query)


def predict_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
    standardize: bool = True,
    batch_size: int = 256,
) -> np.ndarray:
    """Convenience K-NN classifier with uniform voting and nearest-neighbour tie-break."""
    clf = KNNClassifier(
        k=k,
        metric=metric,
        standardize=standardize,
        batch_size=batch_size,
    )
    return clf.fit(X_train, y_train).predict(X_query)
