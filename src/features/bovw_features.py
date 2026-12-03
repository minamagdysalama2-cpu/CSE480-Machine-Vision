"""TRAIN-fitted bag-of-visual-words feature extraction using SIFT."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import sklearn
from sklearn.cluster import KMeans


def sift_descriptors(
    image: np.ndarray,
    max_descriptors_per_image: int = 200,
    sift: cv2.SIFT | None = None,
) -> np.ndarray:
    """Detect SIFT descriptors and cap the returned number for stable fitting."""
    if max_descriptors_per_image < 1:
        raise ValueError("max_descriptors_per_image must be positive")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = sift or cv2.SIFT_create()
    _keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)
    if len(descriptors) > max_descriptors_per_image:
        selected = np.linspace(0, len(descriptors) - 1, max_descriptors_per_image, dtype=int)
        descriptors = descriptors[selected]
    return descriptors.astype(np.float32)


def collect_train_descriptors(
    images: Sequence[np.ndarray],
    max_descriptors_per_image: int = 200,
) -> np.ndarray:
    """Collect capped TRAIN-only descriptors before vocabulary fitting."""
    sift = cv2.SIFT_create()
    descriptor_sets = [
        sift_descriptors(image, max_descriptors_per_image, sift) for image in images
    ]
    nonempty = [item for item in descriptor_sets if len(item)]
    if not nonempty:
        raise ValueError("No SIFT descriptors found in TRAIN images")
    return np.vstack(nonempty)


def fit_bovw_vocabulary(
    train_images: Sequence[np.ndarray],
    vocabulary_size: int,
    seed: int = 42,
    max_descriptors_per_image: int = 200,
    max_iter: int = 300,
) -> tuple[KMeans, np.ndarray]:
    """Fit a K-means visual vocabulary exclusively on TRAIN descriptors."""
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    train_descriptors = collect_train_descriptors(
        train_images, max_descriptors_per_image
    )
    kmeans = KMeans(
        n_clusters=vocabulary_size,
        random_state=seed,
        n_init=10,
        max_iter=max_iter,
    )
    kmeans.fit(train_descriptors)
    return kmeans, train_descriptors


def compute_bovw_histogram(
    image: np.ndarray,
    kmeans: KMeans,
    max_descriptors_per_image: int | None = None,
) -> np.ndarray:
    """Assign SIFT descriptors to visual words and L1-normalize the histogram."""
    if max_descriptors_per_image is not None and max_descriptors_per_image < 1:
        raise ValueError("max_descriptors_per_image must be positive")
    descriptors = sift_descriptors(
        image,
        max_descriptors_per_image if max_descriptors_per_image is not None else 10**9,
    )
    histogram = np.zeros(kmeans.n_clusters, dtype=np.float32)
    if len(descriptors):
        words = kmeans.predict(descriptors)
        np.add.at(histogram, words, 1.0)
        histogram /= histogram.sum()
    return histogram


def extract_bovw_features(
    images_by_split: dict[str, Sequence[np.ndarray]],
    image_ids_by_split: dict[str, Sequence[str]],
    labels_by_split: dict[str, Sequence[int]],
    output_dir: str | Path,
    vocabulary_size: int,
    seed: int = 42,
    max_iter: int = 300,
) -> dict:
    """Fit on TRAIN, assign on all splits, and cache aligned BoVW artifacts."""
    required_splits = {"TRAIN", "VAL", "TEST"}
    if set(images_by_split) != required_splits:
        raise ValueError("images_by_split must contain exactly TRAIN, VAL and TEST")
    if set(image_ids_by_split) != required_splits or set(labels_by_split) != required_splits:
        raise ValueError("Image IDs and labels must be provided for all three splits")
    for split in required_splits:
        count = len(images_by_split[split])
        if len(image_ids_by_split[split]) != count or len(labels_by_split[split]) != count:
            raise ValueError(f"{split} images, image IDs and labels must align")

    started = time.perf_counter()
    kmeans, train_descriptors = fit_bovw_vocabulary(
        images_by_split["TRAIN"], vocabulary_size, seed, max_iter=max_iter
    )

    cache_dir = Path(output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "bovw_vocabulary.npy", kmeans.cluster_centers_)

    split_timings: dict[str, dict[str, float]] = {}
    for split, images in images_by_split.items():
        split_started = time.perf_counter()
        matrix = (
            np.vstack([compute_bovw_histogram(image, kmeans) for image in images])
            if images
            else np.empty((0, vocabulary_size), dtype=np.float32)
        )
        split_key = split.lower()
        np.save(cache_dir / f"{split_key}_histograms.npy", matrix)
        np.save(
            cache_dir / f"{split_key}_image_ids.npy",
            np.asarray(image_ids_by_split[split]),
        )
        np.save(
            cache_dir / f"{split_key}_labels.npy",
            np.asarray(labels_by_split[split], dtype=np.int64),
        )
        if len(matrix) and not np.allclose(matrix.sum(axis=1), 1.0):
            raise RuntimeError(f"{split} BoVW histograms are not L1-normalized")
        split_elapsed = time.perf_counter() - split_started
        split_timings[split] = {
            "elapsed_seconds": split_elapsed,
            "seconds_per_image": split_elapsed / max(len(images), 1),
        }

    elapsed = time.perf_counter() - started
    metadata = {
        "vocabulary_size": vocabulary_size,
        "seed": seed,
        "kmeans_n_init": 10,
        "kmeans_max_iter": max_iter,
        "scikit_learn_version": sklearn.__version__,
        "opencv_version": cv2.__version__,
        "max_descriptors_per_image": 200,
        "descriptor_dimension": 128,
        "empty_descriptor_rule": "Return an all-zero histogram",
        "fitted_on": "TRAIN",
        "normalization": "L1",
        "elapsed_seconds": elapsed,
        "split_timings": split_timings,
        "train_descriptor_count": int(len(train_descriptors)),
    }
    with (cache_dir / "bovw_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata
