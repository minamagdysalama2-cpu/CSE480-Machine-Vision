"""Shared dataset configuration, conventions, and loader for Oxford-IIIT Pet.

This module is the single source of truth for:
- Image channel order (RGB) and default dtype/range (uint8 in [0, 255]).
- Breed label mapping (37 classes, 0-indexed: official CLASS_ID - 1 -> 0..36).
- Trimap segmentation mask mapping:
    raw PNG values: {1: "pet", 2: "background", 3: "border"}
    canonical 0-indexed values: {0: "pet", 1: "background", 2: "border"}
- Stable sample loading from the team's saved split manifests under ``data/splits/``.

All team members (Milestones 1 and 2) must import dataset conventions and split
manifests from this module rather than creating local label mappings or private
train/validation splits.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing.resizing import resize_mask

# ---------------------------------------------------------------------------
# Shared Team Dataset Contract Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "oxford-iiit-pet"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

DATASET_NAME = "Oxford-IIIT Pet"
NUM_CLASSES = 37
VALID_SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_SEED = 42
DEFAULT_VAL_RATIO = 0.20

IMAGE_CHANNEL_ORDER = "RGB"
IMAGE_DEFAULT_DTYPE = "uint8"
IMAGE_VALUE_RANGE = (0, 255)

SPECIES_ID_TO_NAME: dict[int, str] = {1: "cat", 2: "dog"}

# Official Oxford-IIIT Pet trimap encoding -> 0-indexed segmentation classes
RAW_TRIMAP_TO_NAME: dict[int, str] = {1: "pet", 2: "background", 3: "border"}
TRIMAP_CLASS_NAMES: tuple[str, str, str] = ("pet", "background", "border")
TRIMAP_NAME_TO_ID: dict[str, int] = {"pet": 0, "background": 1, "border": 2}
TRIMAP_ID_TO_NAME: dict[int, str] = {0: "pet", 1: "background", 2: "border"}


@dataclass(frozen=True)
class SampleRecord:
    """Stable per-sample record returned by :class:`OxfordPetDataset`.

    Attributes
    ----------
    index:
        0-based deterministic row index within the split manifest.
    image_id:
        Unique Oxford-IIIT Pet stem ID (e.g., ``"Abyssinian_100"``).
    breed_name:
        Canonical breed name derived from the official image ID.
    label:
        0-indexed breed integer label in ``[0, 36]`` (``official_class_id - 1``).
    species:
        ``"cat"`` or ``"dog"``.
    image_path:
        Absolute path to the raw JPEG image.
    mask_path:
        Absolute path to the raw trimap PNG mask.
    image:
        RGB image array (``(H, W, 3)`` ``uint8`` by default, or transformed output).
    trimap_mask:
        2D ``uint8`` trimap array of shape ``(H, W)`` with values in ``{0, 1, 2}``
        (when ``zero_indexed_mask=True``) or ``None`` if ``include_mask=False``.
    """

    index: int
    image_id: str
    breed_name: str
    label: int
    species: str
    image_path: Path
    mask_path: Path
    image: np.ndarray
    trimap_mask: np.ndarray | None = None


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Load an image file as a 3-channel RGB ``uint8`` NumPy array ``(H, W, 3)``.

    Uses Pillow ``convert("RGB")`` so grayscale, RGBA, or CMYK JPEGs in
    Oxford-IIIT Pet are always standardized to 3-channel RGB without failure.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3) array for {path}, got {arr.shape}.")
    return arr.copy()


def load_trimap_mask(
    mask_path: str | Path,
    zero_indexed: bool = True,
) -> np.ndarray:
    """Load a trimap segmentation mask as a 2D ``uint8`` NumPy array ``(H, W)``.

    Parameters
    ----------
    mask_path:
        Path to the raw trimap PNG (official pixel values ``{1, 2, 3}``).
    zero_indexed:
        If True (default), maps ``{1 -> 0 (pet), 2 -> 1 (background), 3 -> 2 (border)}``
        for direct use with 3-class segmentation losses and metrics.
        If False, returns raw values ``{1, 2, 3}``.
    """
    path = Path(mask_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trimap mask file not found: {path}")
    with Image.open(path) as img:
        raw = np.asarray(img, dtype=np.uint8)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D trimap mask for {path}, got shape {raw.shape}.")

    unique_vals = set(np.unique(raw).tolist())
    if not unique_vals.issubset({1, 2, 3}):
        raise ValueError(
            f"Unexpected raw trimap values {sorted(unique_vals)} in {path}; "
            "expected subset of {1, 2, 3}."
        )
    if zero_indexed:
        return (raw - 1).astype(np.uint8)
    return raw.copy()


def load_breed_mapping(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> dict[str, Any]:
    """Load the saved canonical breed and mask mapping JSON from ``data/splits/``."""
    mapping_path = Path(splits_dir) / "breed_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Breed mapping not found at {mapping_path}. "
            "Run `python -m src.data.split_dataset` first."
        )
    return json.loads(mapping_path.read_text(encoding="utf-8"))


def load_split_metadata(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> dict[str, Any]:
    """Load split reproducibility metadata JSON from ``data/splits/``."""
    meta_path = Path(splits_dir) / "split_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Split metadata not found at {meta_path}. "
            "Run `python -m src.data.split_dataset` first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_split_manifest(
    split: str,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
) -> pd.DataFrame:
    """Load a saved split manifest CSV (``train``, ``val``, or ``test``).

    Preserves exact deterministic row ordering.
    """
    split_lower = split.lower()
    if split_lower not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. Expected one of {VALID_SPLITS}."
        )
    csv_path = Path(splits_dir) / f"{split_lower}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {csv_path}. "
            "Run `python -m src.data.split_dataset` first."
        )
    df = pd.read_csv(csv_path)
    expected_cols = [
        "index",
        "image_id",
        "breed_name",
        "label",
        "species",
        "image_relpath",
        "mask_relpath",
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Split manifest {csv_path} is missing columns: {missing}")
    return df


class OxfordPetDataset:
    """Manifest-backed loader for the Oxford-IIIT Pet dataset.

    Reads the fixed team split manifest from ``data/splits/{split}.csv`` and
    loads images and (optionally) trimap masks from ``data/raw/oxford-iiit-pet/``.
    Never generates splits dynamically.
    """

    def __init__(
        self,
        split: str,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        splits_dir: str | Path = DEFAULT_SPLITS_DIR,
        include_mask: bool = False,
        zero_indexed_mask: bool = True,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        mask_size: tuple[int, int] | None = None,
    ) -> None:
        self.split = split.lower()
        self.raw_dir = Path(raw_dir)
        self.splits_dir = Path(splits_dir)
        self.include_mask = include_mask
        self.zero_indexed_mask = zero_indexed_mask
        self.transform = transform
        self.mask_size = mask_size

        self.manifest = load_split_manifest(self.split, splits_dir=self.splits_dir)
        self.mapping = load_breed_mapping(splits_dir=self.splits_dir)
        self._id_to_pos: dict[str, int] = {
            str(img_id): pos for pos, img_id in enumerate(self.manifest["image_id"])
        }

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> SampleRecord:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for split '{self.split}' (len={len(self)}).")

        row = self.manifest.iloc[idx]
        image_path = self.raw_dir / str(row["image_relpath"])
        mask_path = self.raw_dir / str(row["mask_relpath"])

        image = load_image_rgb(image_path)
        if self.transform is not None:
            image = self.transform(image)

        trimap_mask: np.ndarray | None = None
        if self.include_mask:
            trimap_mask = load_trimap_mask(mask_path, zero_indexed=self.zero_indexed_mask)
            if self.mask_size is not None:
                trimap_mask = resize_mask(trimap_mask, size=self.mask_size)

        return SampleRecord(
            index=int(row["index"]),
            image_id=str(row["image_id"]),
            breed_name=str(row["breed_name"]),
            label=int(row["label"]),
            species=str(row["species"]),
            image_path=image_path,
            mask_path=mask_path,
            image=image,
            trimap_mask=trimap_mask,
        )

    def __iter__(self) -> Iterator[SampleRecord]:
        for i in range(len(self)):
            yield self[i]

    def get_by_id(self, image_id: str) -> SampleRecord:
        """Retrieve a sample directly by its unique ``image_id``."""
        if image_id not in self._id_to_pos:
            raise KeyError(f"image_id '{image_id}' not found in split '{self.split}'.")
        return self[self._id_to_pos[image_id]]

    def get_image_ids(self) -> list[str]:
        """Return image IDs in exact manifest order."""
        return self.manifest["image_id"].astype(str).tolist()

    def get_labels(self) -> np.ndarray:
        """Return 0-indexed breed labels ``(N,)`` as ``int64`` in exact manifest order."""
        return self.manifest["label"].to_numpy(dtype=np.int64, copy=True)

    def load_batch(self, indices: Sequence[int]) -> list[SampleRecord]:
        """Load a list of :class:`SampleRecord` objects for the requested indices."""
        return [self[int(i)] for i in indices]


def load_split_arrays(
    split: str,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
    limit: int | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Convenience helper returning ``(images, labels, image_ids)`` for a split.

    Parameters
    ----------
    split:
        ``"train"``, ``"val"``, or ``"test"``.
    raw_dir:
        Path to the extracted Oxford-IIIT Pet root directory.
    splits_dir:
        Path to ``data/splits/``.
    transform:
        Optional stateless preprocessing callable applied to each RGB image.
    limit:
        Optional maximum number of samples to load (useful for quick smoke tests).

    Returns
    -------
    images : list[np.ndarray]
        Loaded (and optionally transformed) images in manifest order.
    labels : np.ndarray
        ``int64`` breed labels in ``[0, 36]`` matching ``images`` order.
    image_ids : list[str]
        Unique image IDs matching ``images`` order.
    """
    dataset = OxfordPetDataset(
        split=split,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        include_mask=False,
        transform=transform,
    )
    n = len(dataset) if limit is None else min(len(dataset), int(limit))
    images: list[np.ndarray] = []
    labels = np.empty(n, dtype=np.int64)
    image_ids: list[str] = []
    for i in range(n):
        rec = dataset[i]
        images.append(rec.image)
        labels[i] = rec.label
        image_ids.append(rec.image_id)
    return images, labels, image_ids


def run_environment_and_interface_check() -> None:
    """Print package versions and run a batch-of-four interface sanity check."""
    import platform
    import cv2
    import scipy
    import sklearn

    print("=== CSE480 Environment Check ===")
    print(f"Python:       {platform.python_version()}")
    print(f"NumPy:        {np.__version__}")
    print(f"OpenCV:       {cv2.__version__}")
    print(f"Pandas:       {pd.__version__}")
    print(f"SciPy:        {scipy.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")

    meta = load_split_metadata()
    c = meta["counts"]
    print(
        f"Splits:       TRAIN={c['train']}, VAL={c['val']}, TEST={c['test']} "
        f"(total={c['grand_total']}, classes={meta['num_classes']}, seed={meta['random_seed']})"
    )

    if (DEFAULT_RAW_DIR / "images").is_dir() and any((DEFAULT_RAW_DIR / "images").glob("*.jpg")):
        ds = OxfordPetDataset("train", include_mask=True, zero_indexed_mask=True)
        batch = ds.load_batch([0, 1, 2, 3])
        print("=== Batch-of-Four Interface Check (TRAIN) ===")
        for rec in batch:
            print(
                f"  idx={rec.index} id={rec.image_id:18s} label={rec.label:2d} ({rec.breed_name}) "
                f"img={rec.image.shape} {rec.image.dtype} mask={rec.trimap_mask.shape} "
                f"unique={np.unique(rec.trimap_mask).tolist()}"
            )
    else:
        print("Raw images not present under data/raw/oxford-iiit-pet/images/ (skipping batch load).")


if __name__ == "__main__":
    run_environment_and_interface_check()

