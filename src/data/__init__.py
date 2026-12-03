"""Dataset loading, shared conventions, and official split utilities (Member 1)."""

from src.data.dataset_loader import (
    DATASET_NAME,
    DEFAULT_RAW_DIR,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SPLITS_DIR,
    DEFAULT_VAL_RATIO,
    IMAGE_CHANNEL_ORDER,
    IMAGE_DEFAULT_DTYPE,
    IMAGE_VALUE_RANGE,
    NUM_CLASSES,
    RAW_TRIMAP_TO_NAME,
    SPECIES_ID_TO_NAME,
    TRIMAP_CLASS_NAMES,
    TRIMAP_ID_TO_NAME,
    TRIMAP_NAME_TO_ID,
    VALID_SPLITS,
    OxfordPetDataset,
    SampleRecord,
    load_breed_mapping,
    load_image_rgb,
    load_split_arrays,
    load_split_manifest,
    load_split_metadata,
    load_trimap_mask,
)
def __getattr__(name: str):
    if name in ("create_and_save_splits", "parse_official_list"):
        from src.data import split_dataset

        return getattr(split_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DATASET_NAME",
    "DEFAULT_RAW_DIR",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_SPLITS_DIR",
    "DEFAULT_VAL_RATIO",
    "IMAGE_CHANNEL_ORDER",
    "IMAGE_DEFAULT_DTYPE",
    "IMAGE_VALUE_RANGE",
    "NUM_CLASSES",
    "RAW_TRIMAP_TO_NAME",
    "SPECIES_ID_TO_NAME",
    "TRIMAP_CLASS_NAMES",
    "TRIMAP_ID_TO_NAME",
    "TRIMAP_NAME_TO_ID",
    "VALID_SPLITS",
    "OxfordPetDataset",
    "SampleRecord",
    "create_and_save_splits",
    "load_breed_mapping",
    "load_image_rgb",
    "load_split_arrays",
    "load_split_manifest",
    "load_split_metadata",
    "load_trimap_mask",
    "parse_official_list",
]
