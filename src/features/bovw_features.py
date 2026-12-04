"""TRAIN-fitted bag-of-visual-words feature extraction using SIFT."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import sklearn
from PIL import Image
from sklearn.cluster import KMeans, MiniBatchKMeans


ValidationScorer = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]
SIFT_IMAGE_SIZE = (224, 224)


def _limit_descriptors(
    descriptors: np.ndarray,
    max_descriptors_per_image: int | None,
) -> np.ndarray:
    if max_descriptors_per_image is None or len(descriptors) <= max_descriptors_per_image:
        return descriptors
    selected = np.linspace(
        0, len(descriptors) - 1, max_descriptors_per_image, dtype=int
    )
    return descriptors[selected]


def _prepare_sift_image(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB array with shape [height, width, 3]")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    interpolation = (
        cv2.INTER_AREA
        if height >= SIFT_IMAGE_SIZE[1] and width >= SIFT_IMAGE_SIZE[0]
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, SIFT_IMAGE_SIZE, interpolation=interpolation)


def sift_descriptors(
    image: np.ndarray,
    max_descriptors_per_image: int = 200,
    sift: cv2.SIFT | None = None,
) -> np.ndarray:
    """Detect SIFT descriptors and cap the returned number for stable fitting."""
    if max_descriptors_per_image < 1:
        raise ValueError("max_descriptors_per_image must be positive")
    image = _prepare_sift_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = sift or cv2.SIFT_create()
    _keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)
    return _limit_descriptors(
        descriptors, max_descriptors_per_image
    ).astype(np.float32)


def _extract_descriptor_sets(
    images: Sequence[np.ndarray],
    max_descriptors_per_image: int | None = None,
) -> list[np.ndarray]:
    sift = cv2.SIFT_create()
    limit = (
        max_descriptors_per_image
        if max_descriptors_per_image is not None
        else 10**9
    )
    return [sift_descriptors(image, limit, sift) for image in images]


def _stack_nonempty_descriptors(descriptor_sets: Sequence[np.ndarray]) -> np.ndarray:
    nonempty = [descriptors for descriptors in descriptor_sets if len(descriptors)]
    if not nonempty:
        raise ValueError("No SIFT descriptors found in TRAIN images")
    return np.vstack(nonempty).astype(np.float32, copy=False)


def _read_rgb_image(image_path: str | Path) -> np.ndarray:
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _validate_vocabulary_sizes(vocabulary_sizes: Sequence[int]) -> None:
    if len(vocabulary_sizes) == 0 or any(
        not isinstance(size, (int, np.integer))
        or isinstance(size, (bool, np.bool_))
        or size < 1
        for size in vocabulary_sizes
    ):
        raise ValueError("vocabulary_sizes must contain positive integers")
    if len(set(vocabulary_sizes)) != len(vocabulary_sizes):
        raise ValueError("vocabulary_sizes must not contain duplicates")


def _train_descriptors_from_paths(
    image_paths: Sequence[str | Path],
    image_ids: Sequence[str] | None = None,
    max_descriptors_per_image: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image_ids is not None and len(image_paths) != len(image_ids):
        raise ValueError("TRAIN image paths and image IDs must have equal lengths")
    sift = cv2.SIFT_create()
    descriptor_sets = [
        sift_descriptors(
            _read_rgb_image(path),
            max_descriptors_per_image=max_descriptors_per_image,
            sift=sift,
        )
        for path in image_paths
    ]
    descriptors = _stack_nonempty_descriptors(descriptor_sets)
    if image_ids is None:
        descriptor_image_ids = np.empty(0, dtype=str)
    else:
        descriptor_image_ids = np.concatenate(
            [
                np.full(len(item), str(image_id))
                for item, image_id in zip(descriptor_sets, image_ids)
                if len(item)
            ]
        )
    descriptor_counts = np.asarray(
        [len(item) for item in descriptor_sets], dtype=np.int32
    )
    return descriptors, descriptor_image_ids, descriptor_counts


def _histograms_from_paths(
    image_paths: Sequence[str | Path],
    kmeans: KMeans,
    max_descriptors_per_image: int | None = None,
) -> np.ndarray:
    histograms = np.zeros((len(image_paths), kmeans.n_clusters), dtype=np.float32)
    sift = cv2.SIFT_create()
    for row, image_path in enumerate(image_paths):
        descriptors = sift_descriptors(
            _read_rgb_image(image_path),
            max_descriptors_per_image=(
                max_descriptors_per_image
                if max_descriptors_per_image is not None
                else 10**9
            ),
            sift=sift,
        )
        histograms[row] = _histogram_from_descriptors(descriptors, kmeans)
    return histograms


def _histograms_from_paths_for_vocabularies(
    image_paths: Sequence[str | Path],
    vocabularies: dict[int, KMeans],
) -> dict[int, np.ndarray]:
    histograms = {
        size: np.zeros((len(image_paths), model.n_clusters), dtype=np.float32)
        for size, model in vocabularies.items()
    }
    sift = cv2.SIFT_create()
    for row, image_path in enumerate(image_paths):
        descriptors = sift_descriptors(
            _read_rgb_image(image_path),
            max_descriptors_per_image=10**9,
            sift=sift,
        )
        for size, model in vocabularies.items():
            histograms[size][row] = _histogram_from_descriptors(
                descriptors, model
            )
    return histograms


def _fit_kmeans_vocabulary(
    descriptors: np.ndarray,
    vocabulary_size: int,
    seed: int,
    max_iter: int,
) -> KMeans | MiniBatchKMeans:
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive")
    if len(descriptors) < vocabulary_size:
        raise ValueError(
            f"Need at least {vocabulary_size} TRAIN descriptors, found {len(descriptors)}"
        )
    if len(descriptors) > 10_000:
        kmeans: KMeans | MiniBatchKMeans = MiniBatchKMeans(
            n_clusters=vocabulary_size,
            random_state=seed,
            batch_size=4096,
            n_init=10,
            max_iter=max_iter,
        )
    else:
        kmeans = KMeans(
            n_clusters=vocabulary_size,
            random_state=seed,
            n_init=10,
            max_iter=max_iter,
        )
    kmeans.fit(descriptors)
    return kmeans


def collect_train_descriptors(
    images: Sequence[np.ndarray],
    max_descriptors_per_image: int = 200,
) -> np.ndarray:
    """Collect capped TRAIN-only descriptors before vocabulary fitting."""
    return _stack_nonempty_descriptors(
        _extract_descriptor_sets(images, max_descriptors_per_image)
    )


def collect_train_descriptors_with_ids(
    images: Sequence[np.ndarray],
    image_ids: Sequence[str],
    max_descriptors_per_image: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect capped TRAIN descriptors and retain the source ID for each one."""
    if len(images) != len(image_ids):
        raise ValueError("TRAIN images and image IDs must have equal lengths")
    descriptor_sets = _extract_descriptor_sets(images, max_descriptors_per_image)
    descriptors = _stack_nonempty_descriptors(descriptor_sets)
    descriptor_image_ids = np.concatenate(
        [
            np.full(len(item), str(image_id))
            for item, image_id in zip(descriptor_sets, image_ids)
            if len(item)
        ]
    )
    return descriptors, descriptor_image_ids


def fit_bovw_vocabulary(
    train_images: Sequence[np.ndarray],
    vocabulary_size: int,
    seed: int = 42,
    max_descriptors_per_image: int = 200,
    max_iter: int = 300,
) -> tuple[KMeans, np.ndarray]:
    """Fit a K-means visual vocabulary exclusively on TRAIN descriptors."""
    train_descriptors = collect_train_descriptors(
        train_images, max_descriptors_per_image
    )
    kmeans = _fit_kmeans_vocabulary(
        train_descriptors, vocabulary_size, seed, max_iter
    )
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
    return _histogram_from_descriptors(descriptors, kmeans)


def _histogram_from_descriptors(
    descriptors: np.ndarray,
    kmeans: KMeans,
) -> np.ndarray:
    histogram = np.zeros(kmeans.n_clusters, dtype=np.float32)
    if len(descriptors):
        words = kmeans.predict(descriptors)
        histogram = np.bincount(
            words, minlength=kmeans.n_clusters
        ).astype(np.float32)
        histogram /= histogram.sum()
    return histogram


def _histograms_from_descriptor_sets(
    descriptor_sets: Sequence[np.ndarray],
    kmeans: KMeans,
) -> np.ndarray:
    histograms = np.zeros(
        (len(descriptor_sets), kmeans.n_clusters), dtype=np.float32
    )
    for row, descriptors in enumerate(descriptor_sets):
        histograms[row] = _histogram_from_descriptors(descriptors, kmeans)
    return histograms


def select_bovw_vocabulary_size(
    train_images: Sequence[np.ndarray],
    train_labels: Sequence[int],
    val_images: Sequence[np.ndarray],
    val_labels: Sequence[int],
    validation_scorer: ValidationScorer,
    vocabulary_sizes: Sequence[int] = (100, 200, 500),
    seed: int = 42,
    max_iter: int = 300,
    results_path: str | Path | None = None,
) -> dict:
    """Choose vocabulary size using a caller-supplied TRAIN/VAL classifier score."""
    if len(train_images) != len(train_labels):
        raise ValueError("TRAIN images and labels must have equal lengths")
    if len(val_images) != len(val_labels):
        raise ValueError("VAL images and labels must have equal lengths")
    if len(train_images) == 0 or len(val_images) == 0:
        raise ValueError("TRAIN and VAL must each contain at least one image")
    _validate_vocabulary_sizes(vocabulary_sizes)

    train_descriptor_sets = _extract_descriptor_sets(train_images)
    val_descriptor_sets = _extract_descriptor_sets(val_images)
    fit_descriptors = _stack_nonempty_descriptors(
        [
            _limit_descriptors(descriptors, 200)
            for descriptors in train_descriptor_sets
        ]
    )
    train_y = np.asarray(train_labels, dtype=np.int64)
    val_y = np.asarray(val_labels, dtype=np.int64)
    scores = []

    for vocabulary_size in vocabulary_sizes:
        kmeans = _fit_kmeans_vocabulary(
            fit_descriptors, vocabulary_size, seed, max_iter
        )
        train_histograms = _histograms_from_descriptor_sets(
            train_descriptor_sets, kmeans
        )
        val_histograms = _histograms_from_descriptor_sets(
            val_descriptor_sets, kmeans
        )
        score = float(
            validation_scorer(
                train_histograms, train_y, val_histograms, val_y
            )
        )
        if not np.isfinite(score):
            raise RuntimeError(
                f"Validation scorer returned a non-finite score for vocabulary size "
                f"{vocabulary_size}"
            )
        scores.append({"vocabulary_size": int(vocabulary_size), "score": score})

    selected_size = max(
        scores, key=lambda result: (result["score"], -result["vocabulary_size"])
    )["vocabulary_size"]
    result = {
        "selected_vocabulary_size": selected_size,
        "selection_metric": "caller-supplied validation score",
        "fitted_on": "TRAIN",
        "seed": seed,
        "kmeans_n_init": 10,
        "kmeans_max_iter": max_iter,
        "validation_scores": scores,
    }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def select_bovw_vocabulary_size_from_paths(
    train_image_paths: Sequence[str | Path],
    train_labels: Sequence[int],
    val_image_paths: Sequence[str | Path],
    val_labels: Sequence[int],
    validation_scorer: ValidationScorer,
    vocabulary_sizes: Sequence[int] = (100, 200, 500),
    seed: int = 42,
    max_iter: int = 300,
    results_path: str | Path | None = None,
    results_csv_path: str | Path | None = None,
) -> dict:
    """Compare vocabularies from image paths without retaining image arrays."""
    if len(train_image_paths) != len(train_labels):
        raise ValueError("TRAIN image paths and labels must have equal lengths")
    if len(val_image_paths) != len(val_labels):
        raise ValueError("VAL image paths and labels must have equal lengths")
    if len(train_image_paths) == 0 or len(val_image_paths) == 0:
        raise ValueError("TRAIN and VAL must each contain at least one image")
    _validate_vocabulary_sizes(vocabulary_sizes)

    fit_descriptors, _, _ = _train_descriptors_from_paths(
        train_image_paths, max_descriptors_per_image=200
    )
    train_y = np.asarray(train_labels, dtype=np.int64)
    val_y = np.asarray(val_labels, dtype=np.int64)
    vocabularies = {
        int(vocabulary_size): _fit_kmeans_vocabulary(
            fit_descriptors, int(vocabulary_size), seed, max_iter
        )
        for vocabulary_size in vocabulary_sizes
    }
    train_histograms_by_size = _histograms_from_paths_for_vocabularies(
        train_image_paths, vocabularies
    )
    val_histograms_by_size = _histograms_from_paths_for_vocabularies(
        val_image_paths, vocabularies
    )
    scores = []

    for vocabulary_size in vocabulary_sizes:
        vocabulary_size = int(vocabulary_size)
        score = float(
            validation_scorer(
                train_histograms_by_size[vocabulary_size],
                train_y,
                val_histograms_by_size[vocabulary_size],
                val_y,
            )
        )
        if not np.isfinite(score):
            raise RuntimeError(
                "Validation scorer returned a non-finite score for "
                f"vocabulary size {vocabulary_size}"
            )
        scores.append({"vocabulary_size": int(vocabulary_size), "score": score})

    selected_size = max(
        scores, key=lambda result: (result["score"], -result["vocabulary_size"])
    )["vocabulary_size"]
    result = {
        "selected_vocabulary_size": selected_size,
        "selection_metric": "caller-supplied validation score",
        "fitted_on": "TRAIN",
        "seed": seed,
        "kmeans_n_init": 10,
        "kmeans_max_iter": max_iter,
        "validation_scores": scores,
    }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if results_csv_path is not None:
        path = Path(results_csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=("vocabulary_size", "score", "selected")
            )
            writer.writeheader()
            for entry in scores:
                writer.writerow(
                    {
                        **entry,
                        "selected": entry["vocabulary_size"] == selected_size,
                    }
                )
    return result


def extract_bovw_features_from_paths(
    image_paths_by_split: dict[str, Sequence[str | Path]],
    image_ids_by_split: dict[str, Sequence[str]],
    labels_by_split: dict[str, Sequence[int]],
    output_dir: str | Path,
    vocabulary_size: int,
    seed: int = 42,
    max_iter: int = 300,
) -> dict:
    """Fit on TRAIN and extract aligned BoVW caches by streaming image paths."""
    required_splits = {"TRAIN", "VAL", "TEST"}
    if set(image_paths_by_split) != required_splits:
        raise ValueError("image_paths_by_split must contain exactly TRAIN, VAL and TEST")
    if set(image_ids_by_split) != required_splits or set(labels_by_split) != required_splits:
        raise ValueError("Image IDs and labels must be provided for all three splits")
    for split in required_splits:
        count = len(image_paths_by_split[split])
        if (
            len(image_ids_by_split[split]) != count
            or len(labels_by_split[split]) != count
        ):
            raise ValueError(f"{split} image paths, IDs and labels must align")

    started = time.perf_counter()
    train_descriptors, train_descriptor_image_ids, descriptors_per_image = (
        _train_descriptors_from_paths(
            image_paths_by_split["TRAIN"],
            image_ids_by_split["TRAIN"],
            max_descriptors_per_image=200,
        )
    )
    kmeans = _fit_kmeans_vocabulary(
        train_descriptors, vocabulary_size, seed, max_iter
    )
    cache_dir = Path(output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "bovw_vocabulary.npy", kmeans.cluster_centers_)
    np.savez_compressed(
        cache_dir / "train_sift_descriptors.npz",
        descriptors=train_descriptors,
        descriptor_image_ids=train_descriptor_image_ids,
        image_ids=np.asarray(image_ids_by_split["TRAIN"]),
        descriptors_per_image=descriptors_per_image,
        split=np.asarray("TRAIN"),
    )

    split_timings: dict[str, dict[str, float]] = {}
    for split, image_paths in image_paths_by_split.items():
        split_started = time.perf_counter()
        matrix = _histograms_from_paths(image_paths, kmeans)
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
        row_sums = matrix.sum(axis=1)
        nonempty_rows = row_sums > 0
        if np.any(matrix < 0) or not np.allclose(row_sums[nonempty_rows], 1.0):
            raise RuntimeError(f"{split} BoVW histograms are not L1-normalized")
        split_elapsed = time.perf_counter() - split_started
        split_timings[split] = {
            "elapsed_seconds": split_elapsed,
            "seconds_per_image": split_elapsed / max(len(image_paths), 1),
        }

    elapsed = time.perf_counter() - started
    metadata = {
        "vocabulary_size": vocabulary_size,
        "seed": seed,
        "kmeans_algorithm": type(kmeans).__name__,
        "kmeans_n_init": 10,
        "kmeans_max_iter": max_iter,
        "scikit_learn_version": sklearn.__version__,
        "opencv_version": cv2.__version__,
        "sift_input_size": list(SIFT_IMAGE_SIZE),
        "max_descriptors_per_image": 200,
        "descriptor_dimension": 128,
        "empty_descriptor_rule": "Return an all-zero histogram",
        "fitted_on": "TRAIN",
        "normalization": "L1",
        "descriptor_cache": "train_sift_descriptors.npz",
        "descriptor_provenance_split": "TRAIN",
        "elapsed_seconds": elapsed,
        "seconds_per_image": elapsed
        / max(sum(len(paths) for paths in image_paths_by_split.values()), 1),
        "split_timings": split_timings,
        "train_descriptor_count": int(len(train_descriptors)),
    }
    with (cache_dir / "bovw_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def visualize_sift_keypoints(image: np.ndarray) -> np.ndarray:
    """Return an RGB image showing SIFT keypoints for the required figure."""
    image = _prepare_sift_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    keypoints = cv2.SIFT_create().detect(gray, None)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    visualized = cv2.drawKeypoints(
        bgr,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return cv2.cvtColor(visualized, cv2.COLOR_BGR2RGB)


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
    train_descriptor_sets = _extract_descriptor_sets(
        images_by_split["TRAIN"], max_descriptors_per_image=200
    )
    train_descriptors = _stack_nonempty_descriptors(train_descriptor_sets)
    train_descriptor_image_ids = np.concatenate(
        [
            np.full(len(descriptors), str(image_id))
            for descriptors, image_id in zip(
                train_descriptor_sets, image_ids_by_split["TRAIN"]
            )
            if len(descriptors)
        ]
    )
    kmeans = _fit_kmeans_vocabulary(
        train_descriptors, vocabulary_size, seed, max_iter
    )
    train_histogram_descriptor_sets = _extract_descriptor_sets(
        images_by_split["TRAIN"]
    )

    cache_dir = Path(output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "bovw_vocabulary.npy", kmeans.cluster_centers_)
    np.savez_compressed(
        cache_dir / "train_sift_descriptors.npz",
        descriptors=train_descriptors,
        descriptor_image_ids=train_descriptor_image_ids,
        image_ids=np.asarray(image_ids_by_split["TRAIN"]),
        descriptors_per_image=np.asarray(
            [len(descriptors) for descriptors in train_descriptor_sets],
            dtype=np.int32,
        ),
        split=np.asarray("TRAIN"),
    )

    split_timings: dict[str, dict[str, float]] = {}
    for split, images in images_by_split.items():
        split_started = time.perf_counter()
        if split == "TRAIN":
            matrix = _histograms_from_descriptor_sets(
                train_histogram_descriptor_sets, kmeans
            )
        elif len(images):
            matrix = np.vstack(
                [compute_bovw_histogram(image, kmeans) for image in images]
            )
        else:
            matrix = np.empty((0, vocabulary_size), dtype=np.float32)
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
        row_sums = matrix.sum(axis=1)
        nonempty_rows = row_sums > 0
        if np.any(matrix < 0) or not np.allclose(row_sums[nonempty_rows], 1.0):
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
        "kmeans_algorithm": type(kmeans).__name__,
        "kmeans_n_init": 10,
        "kmeans_max_iter": max_iter,
        "scikit_learn_version": sklearn.__version__,
        "opencv_version": cv2.__version__,
        "sift_input_size": list(SIFT_IMAGE_SIZE),
        "max_descriptors_per_image": 200,
        "descriptor_dimension": 128,
        "empty_descriptor_rule": "Return an all-zero histogram",
        "fitted_on": "TRAIN",
        "normalization": "L1",
        "descriptor_cache": "train_sift_descriptors.npz",
        "descriptor_provenance_split": "TRAIN",
        "elapsed_seconds": elapsed,
        "split_timings": split_timings,
        "train_descriptor_count": int(len(train_descriptors)),
    }
    with (cache_dir / "bovw_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata
