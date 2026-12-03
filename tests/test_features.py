import numpy as np
import pytest

from src.features.color_features import extract_color_features, get_color_feature_names
from src.features.lbp_features import extract_lbp_features, get_lbp_feature_names
from src.features.glcm_features import extract_glcm_features, get_glcm_feature_names
from src.features.hog_features import (
    extract_hog_components,
    extract_hog_features,
    get_hog_feature_names,
)


@pytest.fixture
def sample_images():
    rng = np.random.default_rng(42)
    img1 = rng.uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32)
    img2 = np.zeros((128, 128, 3), dtype=np.float32)
    img3 = np.tile(np.linspace(0, 1, 128, dtype=np.float32)[:, None, None], (1, 128, 3))
    return img1, img2, img3


def test_color_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_color_features(img1)
    v1_repeat = extract_color_features(img1)
    v2 = extract_color_features(img2)

    assert v1.ndim == 1
    assert v1.shape == (108,)
    assert len(get_color_feature_names()) == 108
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.allclose(v1, v1_repeat)
    assert np.isclose(v1[24:].sum(), 4.0, atol=1e-6)


def test_lbp_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_lbp_features(img1)
    v2 = extract_lbp_features(img2)

    assert v1.ndim == 1
    assert v1.shape == (170,)
    assert len(get_lbp_feature_names()) == 170
    assert np.all(np.isfinite(v1))
    assert np.all(v1 >= 0.0)
    assert np.allclose(v1, extract_lbp_features(img1))
    assert np.isclose(v1.sum(), 17.0, atol=1e-6)
    assert np.isclose(v2.sum(), 17.0, atol=1e-6)


def test_glcm_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_glcm_features(img1)
    v2 = extract_glcm_features(img2)

    assert v1.ndim == 1
    assert v1.shape == (40,)
    assert len(get_glcm_feature_names()) == 40
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.allclose(v1, extract_glcm_features(img1))


def test_hog_features(sample_images):
    img1, img2, _ = sample_images
    comps = extract_hog_components(img1)
    v1 = extract_hog_features(img1)
    v2 = extract_hog_features(img2)

    assert comps["hog_block"].shape == (1764,)
    assert comps["hog_pooled"].shape == (18,)
    assert v1.shape == (1782,)
    assert len(get_hog_feature_names((128, 128))) == 1782
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.allclose(v1, extract_hog_features(img1))
