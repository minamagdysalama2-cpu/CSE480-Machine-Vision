"""Vectorized NumPy-only pairwise distance metrics (Euclidean & Cosine).

Design notes:
- Uses BLAS-backed GEMM (Q @ X.T) with query batching to avoid 3D-broadcast OOM.
- Computes in float64 to avoid precision loss and negative-zero underflow.
- Handles zero-norm vectors in cosine distance safely (zero similarity -> distance 1.0).
"""

from __future__ import annotations

import numpy as np

SUPPORTED_METRICS = ("euclidean", "cosine")


def _validate_inputs(
    X_query: np.ndarray,
    X_train: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(X_query, dtype=np.float64)
    x = np.asarray(X_train, dtype=np.float64)

    if q.ndim != 2 or x.ndim != 2:
        raise ValueError(
            f"X_query and X_train must be 2D arrays; got {q.shape} and {x.shape}."
        )
    if q.shape[0] == 0 or x.shape[0] == 0:
        raise ValueError(
            f"X_query and X_train must be non-empty; got {q.shape} and {x.shape}."
        )
    if q.shape[1] != x.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_query has {q.shape[1]}, X_train has {x.shape[1]}."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(x))):
        raise ValueError("Input feature matrices contain NaN or Inf values.")

    return q, x


def euclidean_distances(
    X_query: np.ndarray,
    X_train: np.ndarray,
    batch_size: int = 256,
    squared: bool = False,
) -> np.ndarray:
    """Compute vectorized pairwise Euclidean distances of shape (N_query, N_train)."""
    q, x = _validate_inputs(X_query, X_train, batch_size=batch_size)
    n_q, n_tr = q.shape[0], x.shape[0]

    dists = np.empty((n_q, n_tr), dtype=np.float64)
    train_sq = np.sum(x * x, axis=1)  # (N_train,)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        q_batch = q[start:end]
        q_sq = np.sum(q_batch * q_batch, axis=1, keepdims=True)  # (B, 1)
        # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x
        d_sq = q_sq + train_sq[None, :] - 2.0 * (q_batch @ x.T)
        # Clamp tiny negative values caused by floating-point cancellation
        np.maximum(d_sq, 0.0, out=d_sq)
        dists[start:end] = d_sq if squared else np.sqrt(d_sq)

    return dists


def cosine_distances(
    X_query: np.ndarray,
    X_train: np.ndarray,
    batch_size: int = 256,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute vectorized pairwise cosine distances (1 - cos_sim) of shape (N_query, N_train).

    Zero-vector policy: any vector with L2 norm <= eps is mapped to a zero unit vector,
    yielding cosine similarity 0.0 and cosine distance 1.0 (finite, no NaN/Inf).
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}.")
    q, x = _validate_inputs(X_query, X_train, batch_size=batch_size)
    n_q, n_tr = q.shape[0], x.shape[0]

    tr_norms = np.linalg.norm(x, axis=1, keepdims=True)
    x_unit = np.divide(x, tr_norms, out=np.zeros_like(x), where=tr_norms > eps)

    dists = np.empty((n_q, n_tr), dtype=np.float64)
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        q_batch = q[start:end]
        q_norms = np.linalg.norm(q_batch, axis=1, keepdims=True)
        q_unit = np.divide(
            q_batch, q_norms, out=np.zeros_like(q_batch), where=q_norms > eps
        )
        sim = q_unit @ x_unit.T
        np.clip(sim, -1.0, 1.0, out=sim)
        dists[start:end] = 1.0 - sim

    return dists


def compute_pairwise_distances(
    X_query: np.ndarray,
    X_train: np.ndarray,
    metric: str = "euclidean",
    batch_size: int = 256,
    eps: float = 1e-12,
) -> np.ndarray:
    """Dispatch pairwise distance computation by metric name."""
    metric_norm = metric.strip().lower()
    if metric_norm == "euclidean":
        return euclidean_distances(X_query, X_train, batch_size=batch_size, squared=False)
    if metric_norm == "cosine":
        return cosine_distances(X_query, X_train, batch_size=batch_size, eps=eps)
    raise ValueError(f"Unsupported metric '{metric}'. Choose from {SUPPORTED_METRICS}.")
