"""Member 2 — Milestone 2: ImageNet-pretrained ResNet-50 CNN Classifier.

Exports the shared Milestone 2 classifier protocol, ResNet-50 builder,
checkpoint/inference helpers, and training entry point.
"""

from src.classification.cnn.model import (
    DEFAULT_CNN_BACKBONE,
    DEFAULT_PRETRAINED_WEIGHTS,
    ResNet50BreedClassifier,
    build_cnn_classifier,
    get_model_summary,
)
from src.classification.cnn.predict import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PetClassificationDataset,
    benchmark_inference,
    build_eval_transforms,
    build_train_transforms,
    load_cnn_checkpoint,
    predict_image,
    predict_split,
)

__all__ = [
    "DEFAULT_CNN_BACKBONE",
    "DEFAULT_PRETRAINED_WEIGHTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PetClassificationDataset",
    "ResNet50BreedClassifier",
    "benchmark_inference",
    "build_cnn_classifier",
    "build_eval_transforms",
    "build_train_transforms",
    "get_model_summary",
    "load_cnn_checkpoint",
    "predict_image",
    "predict_split",
]
