"""TRAIN-only mRMR feature selection wrapper using mrmr-selection.

Rules enforced:
- Fits strictly on TRAIN (X_train, y_train); VAL/TEST labels are never passed.
- Records package name/version, relevance/redundancy measures, formulation,
  selection wall-clock time, and exact 0-based column indices.
- Maps selected indices to `features/combined/feature_dictionary.json` to
  summarize selected features by both fine-grained method and 3 top-level families.
"""

from __future__ import annotations

from collections import Counter
from importlib import metadata as importlib_metadata
import json
from pathlib import Path
import time
from typing import Any, Sequence

from mrmr import mrmr_classif
import numpy as np
import pandas as pd


def get_mrmr_package_info() -> dict[str, str]:
    """Return exact installed mrmr-selection package name and version."""
    try:
        version = importlib_metadata.version("mrmr-selection")
    except importlib_metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "package": "mrmr-selection",
        "function": "mrmr.mrmr_classif",
        "version": version,
    }


def load_feature_dictionary(
    dict_path: str | Path = "features/combined/feature_dictionary.json",
) -> dict[str, Any]:
    """Load Member 5's per-column feature dictionary JSON."""
    path = Path(dict_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature dictionary not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize_selected_features(
    selected_indices: Sequence[int],
    feature_dict: dict[str, Any],
) -> dict[str, Any]:
    """Map 0-based selected column indices to method/family counts and metadata."""
    columns = feature_dict["columns"]
    family_slices = feature_dict["combined_matrix"]["family_slices"]
    entries = feature_dict.get("entries", [])
    total_dims = len(columns)

    by_method: Counter[str] = Counter()
    by_family: Counter[str] = Counter()
    by_subgroup: Counter[str] = Counter()
    details: list[dict[str, Any]] = []

    for rank, raw_idx in enumerate(selected_indices, start=1):
        idx = int(raw_idx)
        if not (0 <= idx < total_dims):
            raise ValueError(f"Selected index {idx} out of range [0, {total_dims}).")

        col = columns[idx]
        method = str(col["method"])
        by_method[method] += 1

        family = "unknown"
        for fam_name, (start, end) in family_slices.items():
            if start <= idx < end:
                family = fam_name
                break
        by_family[family] += 1

        subgroup = method
        for entry in entries:
            if entry["start_idx"] <= idx < entry["end_idx"]:
                subgroup = str(entry["id"])
                break
        by_subgroup[subgroup] += 1

        details.append(
            {
                "rank": rank,
                "index": idx,
                "name": str(col["name"]),
                "method": method,
                "family": family,
                "subgroup": subgroup,
            }
        )

    # Ensure all 3 canonical top-level families appear even if count == 0
    family_counts = {fam: int(by_family.get(fam, 0)) for fam in family_slices.keys()}

    return {
        "counts_by_family": family_counts,
        "counts_by_method": dict(sorted(by_method.items())),
        "counts_by_subgroup": dict(sorted(by_subgroup.items())),
        "selected_features": details,
    }


def fit_mrmr_on_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    relevance: str = "f",
    redundancy: str = "c",
    denominator: str = "mean",
    feature_dict: dict[str, Any] | None = None,
    n_jobs: int = -1,
    show_progress: bool = False,
    zero_var_eps: float = 1e-12,
) -> dict[str, Any]:
    """Fit mRMR strictly on TRAIN and return selected 0-based indices and audit metadata."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)

    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(f"X_train must be non-empty 2D, got {X_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"X_train rows ({X_arr.shape[0]}) != y_train length ({y_arr.shape[0]})."
        )
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X_train contains NaN or Inf values.")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError(f"k must be an integer, got {k!r}.")

    k_int = int(k)
    n_samples, n_features = X_arr.shape
    if k_int < 1 or k_int > n_features:
        raise ValueError(
            f"k must satisfy 1 <= k <= n_features ({n_features}), got k={k_int}."
        )

    # Guard against constant TRAIN columns (F-stat / Pearson correlation would be NaN)
    stds = np.std(X_arr, axis=0, ddof=0)
    valid_cols = np.where(stds >= zero_var_eps)[0]
    if valid_cols.size < k_int:
        raise ValueError(
            f"Only {valid_cols.size} non-constant TRAIN features available for k={k_int}."
        )

    # Use exact integer column indices so returned selections map directly back to X_train
    col_names = [int(c) for c in valid_cols]
    X_df = pd.DataFrame(X_arr[:, valid_cols], columns=col_names)
    y_ser = pd.Series(y_arr, name="label")

    t0 = time.perf_counter()
    selected_raw = mrmr_classif(
        X=X_df,
        y=y_ser,
        K=k_int,
        relevance=relevance,
        redundancy=redundancy,
        denominator=denominator,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )
    elapsed = time.perf_counter() - t0

    selected_indices = [int(idx) for idx in selected_raw]
    if len(selected_indices) != k_int or len(set(selected_indices)) != k_int:
        raise RuntimeError(
            f"mRMR returned invalid selection: len={len(selected_indices)}, "
            f"unique={len(set(selected_indices))}, expected {k_int}."
        )
    if any(idx < 0 or idx >= n_features for idx in selected_indices):
        raise RuntimeError("mRMR returned out-of-range column indices.")

    pkg_info = get_mrmr_package_info()
    result: dict[str, Any] = {
        "k": k_int,
        "fitted_on": "TRAIN",
        "num_train_samples": int(n_samples),
        "num_total_features": int(n_features),
        "num_zero_var_excluded": int(n_features - valid_cols.size),
        "package": pkg_info["package"],
        "function": pkg_info["function"],
        "package_version": pkg_info["version"],
        "relevance_measure": "ANOVA F-statistic (relevance='f')" if relevance == "f" else str(relevance),
        "redundancy_measure": "mean absolute Pearson correlation (redundancy='c')" if redundancy == "c" else str(redundancy),
        "denominator": str(denominator),
        "formulation": "ratio (FCQ: relevance / mean_redundancy)",
        "selection_time_seconds": float(elapsed),
        "selected_indices": selected_indices,
    }

    if feature_dict is not None:
        result.update(summarize_selected_features(selected_indices, feature_dict))

    return result


def select_columns(X: np.ndarray, selected_indices: Sequence[int]) -> np.ndarray:
    """Slice original feature values at selected_indices without modifying values."""
    arr = np.asarray(X)
    idx = np.asarray(selected_indices, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}.")
    return arr[:, idx].copy()
