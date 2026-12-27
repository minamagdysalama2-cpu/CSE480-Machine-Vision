"""Pretrained Transformer Classifier package (Member 3, Milestone 2)."""

from src.classification.transformer.model import (
    COMMON_CLASSIFICATION_PROTOCOL,
    DEFAULT_INPUT_SIZE,
    NUM_BREED_CLASSES,
    TransformerClassifier,
    build_transformer_classifier,
    get_transformer_model_summary,
)
from src.classification.transformer.predict import (
    PetClassificationDataset,
    build_eval_transform,
    build_train_transform,
    evaluate_classifier,
    load_transformer_checkpoint,
    predict_image,
    predict_logits,
)

__all__ = [
    "COMMON_CLASSIFICATION_PROTOCOL",
    "DEFAULT_INPUT_SIZE",
    "NUM_BREED_CLASSES",
    "PetClassificationDataset",
    "TransformerClassifier",
    "build_eval_transform",
    "build_train_transform",
    "build_transformer_classifier",
    "evaluate_classifier",
    "get_transformer_model_summary",
    "load_transformer_checkpoint",
    "predict_image",
    "predict_logits",
]
