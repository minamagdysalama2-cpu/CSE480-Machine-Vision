from importlib import import_module

from .color_features import extract_color_features, get_color_feature_names
from .lbp_features import extract_lbp_features, get_lbp_feature_names
from .glcm_features import extract_glcm_features, get_glcm_feature_names
from .hog_features import extract_hog_features, get_hog_feature_names
from .bovw_features import (
    collect_train_descriptors_with_ids,
    compute_bovw_histogram,
    extract_bovw_features,
    extract_bovw_features_from_paths,
    fit_bovw_vocabulary,
    select_bovw_vocabulary_size,
    select_bovw_vocabulary_size_from_paths,
    visualize_sift_keypoints,
)

__all__ = [
    "extract_color_features",
    "get_color_feature_names",
    "extract_lbp_features",
    "get_lbp_feature_names",
    "extract_glcm_features",
    "get_glcm_feature_names",
    "extract_hog_features",
    "get_hog_feature_names",
    "collect_train_descriptors_with_ids",
    "compute_bovw_histogram",
    "extract_bovw_features",
    "extract_bovw_features_from_paths",
    "fit_bovw_vocabulary",
    "select_bovw_vocabulary_size",
    "select_bovw_vocabulary_size_from_paths",
    "visualize_sift_keypoints",
    "build_transformer_backbone",
    "extract_image_feature",
    "extract_transformer_features",
]


_TRANSFORMER_EXPORTS = {
    "build_transformer_backbone",
    "extract_image_feature",
    "extract_transformer_features",
}


def __getattr__(name: str):
    if name in _TRANSFORMER_EXPORTS:
        module = import_module(".transformer_features", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
