from typing import List, Tuple
import cv2
import numpy as np


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        arr = np.clip(image, 0.0, 1.0) * 255.0
        return np.rint(arr).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def _channel_moments(channel: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vals = channel.astype(np.float64).ravel()
    mean = float(np.mean(vals))
    diff = vals - mean
    var = float(np.mean(diff ** 2))
    std = float(np.sqrt(var))
    if std < eps:
        return np.array([mean, 0.0, 0.0, 0.0], dtype=np.float64)
    z = diff / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4) - 3.0)
    return np.array([mean, std, skew, kurt], dtype=np.float64)


def extract_color_features(
    image: np.ndarray,
    rgb_bins: int = 16,
    hue_bins: int = 36,
) -> np.ndarray:
    rgb_u8 = _to_uint8_rgb(image)
    hsv_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)

    rgb_norm = rgb_u8.astype(np.float64) / 255.0
    hsv_norm = np.empty_like(rgb_norm)
    hsv_norm[:, :, 0] = hsv_u8[:, :, 0].astype(np.float64) / 180.0
    hsv_norm[:, :, 1] = hsv_u8[:, :, 1].astype(np.float64) / 255.0
    hsv_norm[:, :, 2] = hsv_u8[:, :, 2].astype(np.float64) / 255.0

    moments = []
    for c in range(3):
        moments.append(_channel_moments(rgb_norm[:, :, c]))
    for c in range(3):
        moments.append(_channel_moments(hsv_norm[:, :, c]))
    moments_vec = np.concatenate(moments)

    rgb_hists = []
    for c in range(3):
        hist, _ = np.histogram(rgb_u8[:, :, c], bins=rgb_bins, range=(0, 256))
        hist = hist.astype(np.float64)
        total = hist.sum()
        if total > 0:
            hist /= total
        rgb_hists.append(hist)

    hue_hist, _ = np.histogram(hsv_u8[:, :, 0], bins=hue_bins, range=(0, 180))
    hue_hist = hue_hist.astype(np.float64)
    if hue_hist.sum() > 0:
        hue_hist /= hue_hist.sum()

    return np.concatenate([moments_vec, *rgb_hists, hue_hist]).astype(np.float64)


def get_color_feature_names(
    rgb_bins: int = 16,
    hue_bins: int = 36,
) -> List[Tuple[str, str]]:
    entries: List[Tuple[str, str]] = []
    for space, channels in [("rgb", ["R", "G", "B"]), ("hsv", ["H", "S", "V"])]:
        for ch in channels:
            for stat in ["mean", "std", "skewness", "excess_kurtosis"]:
                entries.append((
                    f"color_{space}_{ch}_{stat}",
                    f"{stat} of normalised {space.upper()} channel {ch}"
                ))
    for ch in ["R", "G", "B"]:
        for b in range(rgb_bins):
            entries.append((
                f"color_rgb_{ch}_hist_bin{b:02d}",
                f"L1-normalised histogram bin {b}/{rgb_bins} of RGB channel {ch} in [0, 256)"
            ))
    for b in range(hue_bins):
        entries.append((
            f"color_hsv_H_hist_bin{b:02d}",
            f"L1-normalised histogram bin {b}/{hue_bins} of HSV Hue channel in [0, 180)"
        ))
    return entries
