"""Unit tests for Member 1 from-scratch preprocessing modules.

Covers:
- Spatial filtering: mean, Gaussian, and median filters on synthetic impulse/step
  patterns, kernel normalization, shape/dtype preservation, and non-mutation.
- Histogram & intensity methods: custom histogram counting, CDF, histogram
  equalization, and contrast stretching on constant, low-contrast, and normal
  images (both grayscale and RGB), verifying zero NaN/Inf/divide-by-zero errors.
- Per-image normalization: min-max and z-score normalization on constant and
  varying images, plus uint8 display conversion.
- Resizing & unified pipeline: 128x128 / 96x96 / 64x64 image resizing,
  nearest-neighbor 256x256 trimap mask resizing preserving exact class IDs
  {0, 1, 2}, and PreprocessingConfig JSON round-trip.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing import (
    SUPPORTED_RESOLUTIONS,
    PreprocessingConfig,
    build_gaussian_kernel,
    build_mean_kernel,
    compute_cdf,
    compute_histogram,
    contrast_stretching,
    gaussian_filter,
    histogram_equalization,
    mean_filter,
    median_filter,
    minmax_normalize,
    normalize_intensity,
    normalized_to_uint8,
    preprocess_image,
    resize_image,
    resize_mask,
    zscore_normalize,
)


# ---------------------------------------------------------------------------
# Spatial filtering tests
# ---------------------------------------------------------------------------


def test_mean_and_gaussian_kernels_normalized() -> None:
    mean_k = build_mean_kernel(3)
    assert mean_k.shape == (3, 3)
    assert np.isclose(mean_k.sum(), 1.0)
    assert np.allclose(mean_k, 1.0 / 9.0)

    gauss_k = build_gaussian_kernel(5, sigma=1.2)
    assert gauss_k.shape == (5, 5)
    assert np.isclose(gauss_k.sum(), 1.0)
    # Center weight must be the strict maximum and kernel must be symmetric
    assert gauss_k[2, 2] == np.max(gauss_k)
    assert np.allclose(gauss_k, gauss_k.T)
    assert np.allclose(gauss_k, np.flipud(gauss_k))


def test_spatial_filters_on_synthetic_impulse_image() -> None:
    # 7x7 image with an isolated bright impulse pixel in the center
    img = np.zeros((7, 7), dtype=np.uint8)
    img[3, 3] = 255
    original = img.copy()

    mean_out = mean_filter(img, kernel_size=3)
    gauss_out = gaussian_filter(img, kernel_size=3, sigma=1.0)
    med_out = median_filter(img, kernel_size=3)

    # Original image must remain untouched
    assert np.array_equal(img, original)
    for out in (mean_out, gauss_out, med_out):
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    # Mean spreads 255 equally across 3x3 -> 255/9 = 28.33 -> 28
    assert mean_out[3, 3] == 28
    assert mean_out[2, 3] == 28
    assert mean_out[0, 0] == 0

    # Gaussian keeps strictly more energy at the center than mean
    assert gauss_out[3, 3] > mean_out[3, 3]
    assert gauss_out[3, 3] > gauss_out[2, 3] > gauss_out[2, 2] > 0

    # Median completely removes an isolated impulse spike
    assert np.all(med_out == 0)


def test_spatial_filters_rgb_and_constant_preservation() -> None:
    const_rgb = np.full((16, 20, 3), 120, dtype=np.uint8)
    for fn in (
        lambda x: mean_filter(x, kernel_size=3),
        lambda x: gaussian_filter(x, kernel_size=5, sigma=1.0),
        lambda x: median_filter(x, kernel_size=3),
    ):
        out = fn(const_rgb)
        assert out.shape == const_rgb.shape
        assert out.dtype == np.uint8
        assert np.all(out == 120)


def test_spatial_filter_invalid_arguments() -> None:
    img = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        mean_filter(img, kernel_size=4)  # even kernel
    with pytest.raises(ValueError):
        gaussian_filter(img, kernel_size=3, sigma=0.0)
    with pytest.raises(ValueError):
        median_filter(img, kernel_size=3, border_mode="invalid")


# ---------------------------------------------------------------------------
# Histogram and contrast tests
# ---------------------------------------------------------------------------


def test_custom_histogram_and_cdf() -> None:
    arr = np.array([[0, 0, 10, 255], [10, 10, 255, 255]], dtype=np.uint8)
    hist, edges = compute_histogram(arr, num_bins=256)
    assert hist.shape == (256,)
    assert edges.shape == (257,)
    assert int(hist.sum()) == arr.size
    assert hist[0] == 2
    assert hist[10] == 3
    assert hist[255] == 3

    cdf = compute_cdf(hist, normalize=False)
    assert cdf[0] == 2
    assert cdf[10] == 5
    assert cdf[255] == 8

    cdf_norm = compute_cdf(hist, normalize=True)
    assert np.isclose(cdf_norm[-1], 1.0)
    assert np.all(np.diff(cdf_norm) >= 0.0)


@pytest.mark.parametrize("constant_val", [0, 127, 255])
def test_histogram_methods_handle_constant_images(constant_val: int) -> None:
    gray = np.full((24, 24), constant_val, dtype=np.uint8)
    rgb = np.full((24, 24, 3), constant_val, dtype=np.uint8)

    for img in (gray, rgb):
        eq = histogram_equalization(img)
        st = contrast_stretching(img, lower_percentile=2.0, upper_percentile=98.0)
        st_mm = contrast_stretching(img, lower_percentile=0.0, upper_percentile=100.0)
        for out in (eq, st, st_mm):
            assert out.shape == img.shape
            assert out.dtype == np.uint8
            assert np.all(out == constant_val)


def test_histogram_equalization_and_stretching_expand_low_contrast() -> None:
    # Low-contrast gradient spanning only [100, 140]
    row = np.linspace(100, 140, 64, dtype=np.uint8)
    low_gray = np.tile(row, (64, 1))
    low_rgb = np.stack([low_gray, low_gray, low_gray], axis=-1)
    orig_copy = low_rgb.copy()

    eq_gray = histogram_equalization(low_gray)
    st_gray = contrast_stretching(low_gray, lower_percentile=0.0, upper_percentile=100.0)
    eq_rgb = histogram_equalization(low_rgb, mode="hsv_v")
    st_rgb = contrast_stretching(low_rgb, lower_percentile=2.0, upper_percentile=98.0, mode="per_channel")

    assert np.array_equal(low_rgb, orig_copy)

    # Full dynamic range should expand substantially beyond [100, 140]
    assert int(eq_gray.min()) == 0 and int(eq_gray.max()) == 255
    assert int(st_gray.min()) == 0 and int(st_gray.max()) == 255
    assert int(eq_rgb.max() - eq_rgb.min()) > 200
    assert int(st_rgb.min()) == 0 and int(st_rgb.max()) == 255


# ---------------------------------------------------------------------------
# Normalization tests
# ---------------------------------------------------------------------------


def test_normalization_normal_and_constant_images() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8)
    orig = img.copy()

    mm = minmax_normalize(img, per_channel=False)
    zs = zscore_normalize(img, per_channel=True)

    assert np.array_equal(img, orig)
    assert mm.dtype == np.float32
    assert zs.dtype == np.float32
    assert np.isclose(mm.min(), 0.0, atol=1e-6)
    assert np.isclose(mm.max(), 1.0, atol=1e-6)
    for c in range(3):
        assert np.isclose(zs[:, :, c].mean(), 0.0, atol=1e-5)
        assert np.isclose(zs[:, :, c].std(), 1.0, atol=1e-5)

    # Constant image must produce finite zeros without NaN/Inf
    const = np.full((16, 16, 3), 77, dtype=np.uint8)
    mm_const = minmax_normalize(const, per_channel=True)
    zs_const = zscore_normalize(const, per_channel=True)
    assert np.all(np.isfinite(mm_const)) and np.all(mm_const == 0.0)
    assert np.all(np.isfinite(zs_const)) and np.all(zs_const == 0.0)

    # Display conversion produces valid uint8
    u8_from_mm = normalized_to_uint8(mm, method="minmax")
    u8_from_zs = normalized_to_uint8(zs, method="zscore")
    assert u8_from_mm.dtype == np.uint8 and u8_from_zs.dtype == np.uint8
    assert normalize_intensity(img, method="minmax", as_uint8=True).dtype == np.uint8


# ---------------------------------------------------------------------------
# Resizing & unified preprocessing config tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("res", SUPPORTED_RESOLUTIONS)
def test_resize_image_supported_resolutions(res: tuple[int, int]) -> None:
    img = np.random.default_rng(1).integers(0, 256, size=(200, 150, 3), dtype=np.uint8)
    out = resize_image(img, size=res)
    assert out.shape == (res[0], res[1], 3)
    assert out.dtype == np.uint8


def test_resize_mask_preserves_exact_trimap_class_ids() -> None:
    mask = np.zeros((180, 220), dtype=np.uint8)
    mask[30:140, 40:180] = 1
    mask[60:110, 70:150] = 2
    orig = mask.copy()

    resized = resize_mask(mask, size=(256, 256))
    assert np.array_equal(mask, orig)
    assert resized.shape == (256, 256)
    assert resized.dtype == np.uint8
    # Nearest-neighbor must never introduce blended/non-class values
    assert set(np.unique(resized).tolist()).issubset({0, 1, 2})
    assert set(np.unique(resized).tolist()) == {0, 1, 2}


def test_preprocess_image_and_config_roundtrip(tmp_path) -> None:
    img = np.random.default_rng(7).integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    cfg = PreprocessingConfig(
        resolution=(96, 96),
        interpolation="auto",
        operation="gaussian_filter",
        params={"kernel_size": 3, "sigma": 1.0},
    )
    cfg_path = cfg.save_json(tmp_path / "preprocess_cfg.json")
    loaded = PreprocessingConfig.load_json(cfg_path)
    assert loaded == cfg

    out = preprocess_image(img, loaded)
    assert out.shape == (96, 96, 3)
    assert out.dtype == np.uint8


def test_fixed_descriptor_and_numpy_1nn_sanity() -> None:
    from src.preprocessing.experiments import (
        evaluate_numpy_1nn,
        extract_fixed_handcrafted_descriptor,
    )

    rng = np.random.default_rng(123)
    # Verify exact 216-D finite feature vector across all resolutions and dtypes
    for res in SUPPORTED_RESOLUTIONS:
        img = rng.integers(0, 256, size=(res[0], res[1], 3), dtype=np.uint8)
        f_u8 = extract_fixed_handcrafted_descriptor(img)
        f_mm = extract_fixed_handcrafted_descriptor(minmax_normalize(img))
        f_zs = extract_fixed_handcrafted_descriptor(zscore_normalize(img))
        for vec in (f_u8, f_mm, f_zs):
            assert vec.shape == (216,)
            assert vec.dtype == np.float32
            assert np.all(np.isfinite(vec))

    # Verify vectorized NumPy 1-NN gets 100% on linearly separable synthetic clusters
    x_tr = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.1, size=(10, 8)),
            rng.normal(loc=10.0, scale=0.1, size=(10, 8)),
        ]
    )
    y_tr = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    x_va = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.1, size=(4, 8)),
            rng.normal(loc=10.0, scale=0.1, size=(4, 8)),
        ]
    )
    y_va = np.array([0] * 4 + [1] * 4, dtype=np.int64)

    acc, f1, preds = evaluate_numpy_1nn(x_tr, y_tr, x_va, y_va, num_classes=2)
    assert acc == 1.0
    assert f1 == 1.0
    assert np.array_equal(preds, y_va)

