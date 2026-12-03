from typing import List, Tuple
import cv2
import numpy as np


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image.astype(np.float64)
    elif image.ndim == 3 and image.shape[2] == 3:
        if np.issubdtype(image.dtype, np.floating):
            rgb = np.clip(image, 0.0, 1.0) * 255.0
        else:
            rgb = image.astype(np.float64)
        gray = cv2.cvtColor(np.rint(rgb).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}")
    return gray


def _build_uniform_lut(n_points: int = 8) -> np.ndarray:
    # 9 uniform classes (0..8 ones) + 1 non-uniform class (bin 9) = 10 bins total
    lut = np.full(1 << n_points, n_points + 1, dtype=np.int32)
    for code in range(1 << n_points):
        bits = [(code >> i) & 1 for i in range(n_points)]
        transitions = sum(bits[i] != bits[(i + 1) % n_points] for i in range(n_points))
        if transitions <= 2:
            lut[code] = sum(bits)
    return lut


_UNIFORM_LUT_8 = _build_uniform_lut(8)


def compute_uniform_lbp_map(
    gray: np.ndarray,
    radius: float = 1.0,
    n_points: int = 8,
) -> np.ndarray:
    if n_points != 8:
        raise ValueError("This implementation supports n_points=8.")
    r_pad = int(np.ceil(radius))
    H, W = gray.shape
    if H <= 2 * r_pad or W <= 2 * r_pad:
        raise ValueError(f"Image too small ({H}x{W}) for radius={radius}")

    center = gray[r_pad : H - r_pad, r_pad : W - r_pad]
    y_base, x_base = np.meshgrid(
        np.arange(r_pad, H - r_pad, dtype=np.float64),
        np.arange(r_pad, W - r_pad, dtype=np.float64),
        indexing="ij",
    )

    codes = np.zeros(center.shape, dtype=np.int32)
    for p in range(n_points):
        theta = 2.0 * np.pi * p / n_points
        yp = y_base - radius * np.sin(theta)
        xp = x_base + radius * np.cos(theta)

        y0 = np.floor(yp).astype(np.int32)
        x0 = np.floor(xp).astype(np.int32)
        y1 = np.clip(y0 + 1, 0, H - 1)
        x1 = np.clip(x0 + 1, 0, W - 1)
        y0 = np.clip(y0, 0, H - 1)
        x0 = np.clip(x0, 0, W - 1)

        wy = yp - np.floor(yp)
        wx = xp - np.floor(xp)

        sampled = (
            (1.0 - wy) * (1.0 - wx) * gray[y0, x0]
            + (1.0 - wy) * wx * gray[y0, x1]
            + wy * (1.0 - wx) * gray[y1, x0]
            + wy * wx * gray[y1, x1]
        )
        codes |= ((sampled >= center).astype(np.int32) << p)

    return _UNIFORM_LUT_8[codes]


def _l1_hist(lbp_patch: np.ndarray, n_bins: int = 10) -> np.ndarray:
    hist = np.bincount(lbp_patch.ravel(), minlength=n_bins)[:n_bins].astype(np.float64)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def extract_lbp_features(
    image: np.ndarray,
    radius: float = 1.0,
    n_points: int = 8,
    grid_size: Tuple[int, int] = (4, 4),
) -> np.ndarray:
    gray = _to_gray_float(image)
    lbp_map = compute_uniform_lbp_map(gray, radius=radius, n_points=n_points)
    n_bins = n_points + 2

    features = [_l1_hist(lbp_map, n_bins=n_bins)]

    gh, gw = grid_size
    H_map, W_map = lbp_map.shape
    row_edges = np.linspace(0, H_map, gh + 1, dtype=int)
    col_edges = np.linspace(0, W_map, gw + 1, dtype=int)

    for r in range(gh):
        for c in range(gw):
            patch = lbp_map[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            features.append(_l1_hist(patch, n_bins=n_bins))

    return np.concatenate(features).astype(np.float64)


def get_lbp_feature_names(
    radius: float = 1.0,
    n_points: int = 8,
    grid_size: Tuple[int, int] = (4, 4),
) -> List[Tuple[str, str]]:
    n_bins = n_points + 2
    entries: List[Tuple[str, str]] = []
    for b in range(n_bins):
        entries.append((
            f"lbp_global_r{int(radius)}_p{n_points}_bin{b:02d}",
            f"Global L1-normalised uniform LBP (R={radius}, P={n_points}) bin {b}/{n_bins}"
        ))
    gh, gw = grid_size
    for r in range(gh):
        for c in range(gw):
            for b in range(n_bins):
                entries.append((
                    f"lbp_grid_{r}_{c}_r{int(radius)}_p{n_points}_bin{b:02d}",
                    f"Grid cell ({r},{c}) of {gh}x{gw} uniform LBP (R={radius}, P={n_points}) bin {b}/{n_bins}"
                ))
    return entries
