"""Unit tests for Member 4 Milestone 1: standardization, distance metrics, and NumPy K-NN."""

from __future__ import annotations

import numpy as np
import pytest

from src.classifiers.distance_metrics import (
    compute_pairwise_distances,
    cosine_distances,
    euclidean_distances,
)
from src.classifiers.knn import (
    KNNClassifier,
    majority_vote_with_tie_break,
    predict_1nn,
    predict_knn,
    select_k_nearest,
)
from src.classifiers.standardization import TrainStandardizer


def test_standardizer_train_only_and_zero_variance(tmp_path) -> None:
    X_train = np.array(
        [
            [1.0, 5.0, 10.0],
            [3.0, 5.0, 20.0],
            [5.0, 5.0, 30.0],
        ],
        dtype=np.float64,
    )
    X_val = np.array([[100.0, 5.5, -50.0]], dtype=np.float64)

    scaler = TrainStandardizer().fit(X_train)
    assert scaler.zero_var_mask_.tolist() == [False, True, False]

    Z_tr = scaler.transform(X_train)
    assert np.allclose(Z_tr[:, [0, 2]].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z_tr[:, [0, 2]].std(axis=0), 1.0, atol=1e-12)
    assert np.allclose(Z_tr[:, 1], 0.0)

    # Confirm VAL does not alter fitted TRAIN statistics
    mean_before = scaler.mean_.copy()
    std_before = scaler.std_.copy()
    Z_val = scaler.transform(X_val)
    assert np.all(np.isfinite(Z_val))
    assert np.array_equal(scaler.mean_, mean_before)
    assert np.array_equal(scaler.std_, std_before)
    assert np.isclose(Z_val[0, 1], 0.5)

    # Save / reload round-trip
    saved_path = scaler.save(tmp_path / "scaler.npz")
    reloaded = TrainStandardizer.load(saved_path)
    assert np.allclose(reloaded.transform(X_val), Z_val)


def test_euclidean_and_cosine_match_hand_calculations() -> None:
    X_tr = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]], dtype=np.float64)
    Q = np.array([[0.0, 0.0], [0.0, 1.0], [3.0, 4.0]], dtype=np.float64)

    # Hand-calculated Euclidean distances
    expected_euc = np.array(
        [
            [0.0, 5.0, 1.0],
            [1.0, np.sqrt(18.0), np.sqrt(2.0)],
            [5.0, 0.0, np.sqrt(20.0)],
        ]
    )
    d_euc = euclidean_distances(Q, X_tr, batch_size=2)
    assert np.allclose(d_euc, expected_euc, atol=1e-12)

    # Hand-calculated Cosine distances (including zero-vector [0, 0] -> dist 1.0)
    # cos([0,1], [3,4]) = 4/5 = 0.8 -> dist = 0.2
    # cos([0,1], [1,0]) = 0 -> dist = 1.0
    # cos([3,4], [1,0]) = 3/5 = 0.6 -> dist = 0.4
    expected_cos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 0.2, 1.0],
            [1.0, 0.0, 0.4],
        ]
    )
    d_cos = cosine_distances(Q, X_tr, batch_size=2)
    assert np.all(np.isfinite(d_cos))
    assert np.allclose(d_cos, expected_cos, atol=1e-12)


def test_vectorized_distances_match_naive_loop_on_random_data() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(25, 16))
    Q = rng.normal(size=(11, 16))

    d_euc = compute_pairwise_distances(Q, X_tr, metric="euclidean", batch_size=4)
    d_cos = compute_pairwise_distances(Q, X_tr, metric="cosine", batch_size=4)

    for i in range(Q.shape[0]):
        for j in range(X_tr.shape[0]):
            ref_euc = np.linalg.norm(Q[i] - X_tr[j])
            ref_cos = 1.0 - np.dot(Q[i], X_tr[j]) / (
                np.linalg.norm(Q[i]) * np.linalg.norm(X_tr[j])
            )
            assert np.isclose(d_euc[i, j], ref_euc, atol=1e-11)
            assert np.isclose(d_cos[i, j], ref_cos, atol=1e-11)


def test_tie_breaking_uses_nearest_among_tied_majority_classes() -> None:
    # Row 0: clear majority -> 1
    # Row 1: 2-2 tie between 0 and 1; 0 is nearest -> 0
    # Row 2: 2-2 tie between 2 and 5, while 9 is closer with only 1 vote -> 2 (NOT 9)
    # Row 3: all distinct -> nearest (7)
    neighbor_labels = np.array(
        [
            [0, 1, 1, 1, 2],
            [0, 1, 1, 0, 2],
            [9, 2, 5, 5, 2],
            [7, 3, 4, 8, 9],
        ],
        dtype=np.int64,
    )
    preds = majority_vote_with_tie_break(neighbor_labels)
    assert preds.tolist() == [1, 0, 2, 7]


def test_knn_edge_cases_k1_k_too_large_duplicates_and_determinism() -> None:
    # Tiny hand-checkable 1D dataset (unstandardized so distances are exact)
    X_tr = np.array([[0.0], [1.0], [1.0], [10.0], [11.0]], dtype=np.float64)
    y_tr = np.array([0, 1, 2, 3, 3], dtype=np.int64)
    Q = np.array([[0.1], [1.0], [10.4]], dtype=np.float64)

    # K = 1 (note Q[1]=1.0 has duplicate TRAIN vectors at idx 1 (label 1) and idx 2 (label 2);
    # stable sort must deterministically pick idx 1 -> label 1)
    p1 = predict_1nn(X_tr, y_tr, Q, standardize=False)
    assert p1.tolist() == [0, 1, 3]

    # K = 3 for Q[2]=10.4 -> neighbors are [10.0(3), 11.0(3), 1.0(1)] -> majority 3
    p3 = predict_knn(X_tr, y_tr, Q, k=3, metric="euclidean", standardize=False)
    assert p3[2] == 3

    # K > N_train must raise ValueError
    with pytest.raises(ValueError, match="exceeds available TRAIN samples"):
        KNNClassifier(k=6).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="1 <= k <= N_train"):
        select_k_nearest(np.zeros((2, 5)), k=6)

    # Determinism across repeated runs (with standardization + cosine)
    rng = np.random.default_rng(42)
    X_big = rng.normal(size=(40, 12))
    y_big = rng.integers(0, 5, size=40)
    Q_big = rng.normal(size=(15, 12))
    run1 = predict_knn(X_big, y_big, Q_big, k=5, metric="cosine", standardize=True, batch_size=4)
    run2 = predict_knn(X_big, y_big, Q_big, k=5, metric="cosine", standardize=True, batch_size=15)
    assert np.array_equal(run1, run2)


def test_mrmr_selects_informative_features_and_skips_zero_variance() -> None:
    from src.selection.feature_selection import fit_mrmr_on_train, select_columns

    rng = np.random.default_rng(123)
    y = np.repeat(np.arange(3, dtype=np.int64), 30)  # 90 samples, 3 classes
    n = y.shape[0]

    # Col 0: constant (zero variance -> must be excluded safely)
    # Col 1: strong signal
    # Col 2: near-duplicate of col 1 (redundant)
    # Col 3: independent second strong signal
    # Col 4..7: pure noise
    c0 = np.full(n, 7.0)
    c1 = y.astype(np.float64) * 5.0 + rng.normal(0, 0.2, size=n)
    c2 = c1 + rng.normal(0, 0.01, size=n)
    c3 = ((y == 1).astype(np.float64) * 5.0 - (y == 2).astype(np.float64) * 5.0) + rng.normal(0, 0.2, size=n)
    noise = rng.normal(0, 1.0, size=(n, 4))
    X = np.column_stack([c0, c1, c2, c3, noise])

    res = fit_mrmr_on_train(X, y, k=2, n_jobs=1, show_progress=False)
    sel = res["selected_indices"]
    assert len(sel) == 2
    assert len(set(sel)) == 2
    assert 0 not in sel  # constant column excluded
    assert 3 in sel and (1 in sel or 2 in sel)  # picks both independent signals, not {1, 2}
    assert res["num_zero_var_excluded"] == 1
    assert select_columns(X, sel).shape == (n, 2)


def test_mrmr_selects_informative_features_and_skips_zero_variance() -> None:
    from src.selection.feature_selection import fit_mrmr_on_train, select_columns

    rng = np.random.default_rng(123)
    y = np.repeat(np.arange(3, dtype=np.int64), 30)  # 90 samples, 3 classes
    n = y.shape[0]

    # Col 0: constant (zero variance -> must be excluded safely)
    # Col 1: strong signal
    # Col 2: near-duplicate of col 1 (redundant)
    # Col 3: independent second strong signal
    # Col 4..7: pure noise
    c0 = np.full(n, 7.0)
    c1 = y.astype(np.float64) * 5.0 + rng.normal(0, 0.2, size=n)
    c2 = c1 + rng.normal(0, 0.01, size=n)
    c3 = ((y == 1).astype(np.float64) * 5.0 - (y == 2).astype(np.float64) * 5.0) + rng.normal(0, 0.2, size=n)
    noise = rng.normal(0, 1.0, size=(n, 4))
    X = np.column_stack([c0, c1, c2, c3, noise])

    res = fit_mrmr_on_train(X, y, k=2, n_jobs=1, show_progress=False)
    sel = res["selected_indices"]
    assert len(sel) == 2
    assert len(set(sel)) == 2
    assert 0 not in sel  # constant column excluded
    assert 3 in sel and (1 in sel or 2 in sel)  # picks both independent signals, not {1, 2}
    assert res["num_zero_var_excluded"] == 1
    assert select_columns(X, sel).shape == (n, 2)
