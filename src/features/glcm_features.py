from typing import List, Sequence, Tuple
import cv2
import numpy as np


_ANGLE_OFFSETS = {
    0: (0, 1),
    45: (-1, 1),
    90: (-1, 0),
    135: (-1, -1),
}


def _quantize_gray(image: np.ndarray, levels: int = 32) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        if np.issubdtype(image.dtype, np.floating):
            rgb_u8 = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            rgb_u8 = np.clip(image, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    elif image.ndim == 2:
        gray = image.astype(np.float64)
        if np.issubdtype(image.dtype, np.floating) and gray.max() <= 1.0:
            gray *= 255.0
    else:
        raise ValueError(f"Expected HxWx3 or HxW image, got {image.shape}")

    quant = np.floor(np.clip(gray, 0.0, 255.0) * (levels / 256.0)).astype(np.int32)
    return np.clip(quant, 0, levels - 1)


def compute_symmetric_glcm(
    quant: np.ndarray,
    distance: int,
    angle_deg: int,
    levels: int = 32,
) -> np.ndarray:
    if angle_deg not in _ANGLE_OFFSETS:
        raise ValueError(f"Unsupported angle {angle_deg}; choose from {list(_ANGLE_OFFSETS.keys())}")
    dy_unit, dx_unit = _ANGLE_OFFSETS[angle_deg]
    dy = dy_unit * distance
    dx = dx_unit * distance

    H, W = quant.shape
    r0_start = max(0, -dy)
    r0_end = min(H, H - dy)
    c0_start = max(0, -dx)
    c0_end = min(W, W - dx)

    if r0_end <= r0_start or c0_end <= c0_start:
        return np.zeros((levels, levels), dtype=np.float64)

    src = quant[r0_start:r0_end, c0_start:c0_end].ravel()
    dst = quant[r0_start + dy : r0_end + dy, c0_start + dx : c0_end + dx].ravel()

    flat_idx = src * levels + dst
    counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    sym_glcm = counts + counts.T
    total = sym_glcm.sum()
    if total > 0:
        sym_glcm /= total
    return sym_glcm


def _glcm_properties(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if P.sum() <= eps:
        return np.zeros(5, dtype=np.float64)

    L = P.shape[0]
    i_idx, j_idx = np.meshgrid(np.arange(L, dtype=np.float64), np.arange(L, dtype=np.float64), indexing="ij")
    diff = i_idx - j_idx

    contrast = float(np.sum((diff ** 2) * P))
    homogeneity = float(np.sum(P / (1.0 + np.abs(diff))))
    energy = float(np.sum(P ** 2))

    pi = np.sum(P, axis=1)
    pj = np.sum(P, axis=0)
    idx_1d = np.arange(L, dtype=np.float64)
    mu_i = float(np.sum(idx_1d * pi))
    mu_j = float(np.sum(idx_1d * pj))
    sigma_i = float(np.sqrt(np.sum(((idx_1d - mu_i) ** 2) * pi)))
    sigma_j = float(np.sqrt(np.sum(((idx_1d - mu_j) ** 2) * pj)))

    if sigma_i < eps or sigma_j < eps:
        correlation = 1.0
    else:
        correlation = float(np.sum((i_idx - mu_i) * (j_idx - mu_j) * P) / (sigma_i * sigma_j))

    nz = P[P > eps]
    entropy = float(-np.sum(nz * np.log2(nz)))

    return np.array([contrast, homogeneity, energy, correlation, entropy], dtype=np.float64)


def extract_glcm_features(
    image: np.ndarray,
    levels: int = 32,
    distances: Sequence[int] = (1, 2),
    angles: Sequence[int] = (0, 45, 90, 135),
) -> np.ndarray:
    quant = _quantize_gray(image, levels=levels)
    feats = []
    for d in distances:
        for ang in angles:
            P = compute_symmetric_glcm(quant, distance=d, angle_deg=ang, levels=levels)
            feats.append(_glcm_properties(P))
    return np.concatenate(feats).astype(np.float64)


def get_glcm_feature_names(
    levels: int = 32,
    distances: Sequence[int] = (1, 2),
    angles: Sequence[int] = (0, 45, 90, 135),
) -> List[Tuple[str, str]]:
    props = ["contrast", "homogeneity", "energy", "correlation", "entropy"]
    entries: List[Tuple[str, str]] = []
    for d in distances:
        for ang in angles:
            for p in props:
                entries.append((
                    f"glcm_d{d}_a{ang}_L{levels}_{p}",
                    f"Symmetric {levels}-level GLCM {p} at distance d={d}, angle={ang} deg"
                ))
    return entries
