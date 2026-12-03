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
    dark_u8 = np.ones((64, 64), dtype=np.uint8)
    v_dark = extract_glcm_features(dark_u8)

    assert v1.ndim == 1
    assert v1.shape == (40,)
    assert len(get_glcm_feature_names()) == 40
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.all(np.isfinite(v_dark))
    assert np.isclose(v_dark[0], 0.0)
    assert np.allclose(v1, extract_glcm_features(img1))


@pytest.mark.parametrize(
    "res,expected_block_dim,expected_total_dim",
    [
        ((128, 128), 1764, 1782),
        ((96, 96), 900, 918),
        ((64, 64), 324, 342),
    ],
)
def test_hog_multi_resolution(res, expected_block_dim, expected_total_dim):
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 1.0, size=(res[0], res[1], 3)).astype(np.float32)
    comps = extract_hog_components(img)
    v = extract_hog_features(img)

    assert comps["hog_block"].shape == (expected_block_dim,)
    assert comps["hog_pooled"].shape == (18,)
    assert v.shape == (expected_total_dim,)
    assert len(get_hog_feature_names(res)) == expected_total_dim
    assert np.all(np.isfinite(v))


def test_batch_ordering_and_determinism(sample_images):
    batch = list(sample_images)
    extracted = [
        np.concatenate([
            extract_color_features(im),
            extract_lbp_features(im),
            extract_glcm_features(im),
            extract_hog_features(im),
        ])
        for im in batch
    ]
    mat = np.vstack(extracted)
    assert mat.shape == (3, 2100)
    assert np.all(np.isfinite(mat))
    for i, im in enumerate(batch):
        single = np.concatenate([
            extract_color_features(im),
            extract_lbp_features(im),
            extract_glcm_features(im),
            extract_hog_features(im),
        ])
        assert np.allclose(mat[i], single)
