"""Member 4 — Milestone 2: Pretrained ConvNeXt-Tiny third advanced classifier."""

from src.classification.convnext.model import (
    CONVNEXT_STAGE_NAMES,
    DEFAULT_CONVNEXT_BACKBONE,
    DEFAULT_CONVNEXT_WEIGHTS,
    ConvNeXtTinyBreedClassifier,
    build_convnext_classifier,
    get_convnext_model_summary,
)
from src.classification.convnext.predict import (
    AUGMENTATION_STRENGTHS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    PetClassificationDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_file_sha256,
    evaluate_classifier,
    get_ordered_breed_names,
    load_convnext_checkpoint,
    predict_image,
)

__all__ = [
    "AUGMENTATION_STRENGTHS",
    "CONVNEXT_STAGE_NAMES",
    "DEFAULT_CONVNEXT_BACKBONE",
    "DEFAULT_CONVNEXT_WEIGHTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "INPUT_SIZE",
    "ConvNeXtTinyBreedClassifier",
    "PetClassificationDataset",
    "build_convnext_classifier",
    "build_eval_transforms",
    "build_train_transforms",
    "compute_file_sha256",
    "evaluate_classifier",
    "get_convnext_model_summary",
    "get_ordered_breed_names",
    "load_convnext_checkpoint",
    "predict_image",
]
