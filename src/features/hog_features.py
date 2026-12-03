from typing import Dict, List, Tuple
import numpy as np


def _to_gray_float01(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        if np.issubdtype(image.dtype, np.floating):
            rgb = np.clip(image, 0.0, 1.0)
        else:
            rgb = np.clip(image.astype(np.float64) / 255.0, 0.0, 1.0)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    elif image.ndim == 2:
        gray = image.astype(np.float64)
        if gray.max() > 1.0:
            gray /= 255.0
    else:
        raise ValueError(f"Expected HxWx3 or HxW image, got {image.shape}")
    return gray.astype(np.float64)


def compute_cell_histograms(
    gray: np.ndarray,
    cell_size: Tuple[int, int] = (16, 16),
    n_bins: int = 9,
) -> np.ndarray:
    H, W = gray.shape
    ch, cw = cell_size
    n_cells_y = H // ch
    n_cells_x = W // cw
    if n_cells_y < 2 or n_cells_x < 2:
        raise ValueError(f"Image {H}x{W} too small for cell_size={cell_size}")

    crop = gray[: n_cells_y * ch, : n_cells_x * cw]

    gx = np.zeros_like(crop)
    gy = np.zeros_like(crop)
    gx[:, 1:-1] = crop[:, 2:] - crop[:, :-2]
    gx[:, 0] = crop[:, 1] - crop[:, 0]
    gx[:, -1] = crop[:, -1] - crop[:, -2]

    gy[1:-1, :] = crop[2:, :] - crop[:-2, :]
    gy[0, :] = crop[1, :] - crop[0, :]
    gy[-1, :] = crop[-1, :] - crop[-2, :]

    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx))) % 180.0

    bin_width = 180.0 / n_bins
    bin_float = ang / bin_width
    b0 = np.floor(bin_float).astype(np.int32) % n_bins
    b1 = (b0 + 1) % n_bins
    w1 = bin_float - np.floor(bin_float)
    w0 = 1.0 - w1

    b0_cells = b0.reshape(n_cells_y, ch, n_cells_x, cw).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    b1_cells = b1.reshape(n_cells_y, ch, n_cells_x, cw).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    w0_mag = (mag * w0).reshape(n_cells_y, ch, n_cells_x, cw).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    w1_mag = (mag * w1).reshape(n_cells_y, ch, n_cells_x, cw).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)

    cell_hists = np.zeros((n_cells_y, n_cells_x, n_bins), dtype=np.float64)
    for b in range(n_bins):
        cell_hists[:, :, b] += np.sum(np.where(b0_cells == b, w0_mag, 0.0), axis=-1)
        cell_hists[:, :, b] += np.sum(np.where(b1_cells == b, w1_mag, 0.0), axis=-1)

    return cell_hists


def extract_hog_components(
    image: np.ndarray,
    cell_size: Tuple[int, int] = (16, 16),
    block_size: Tuple[int, int] = (2, 2),
    n_bins: int = 9,
    eps: float = 1e-6,
) -> Dict[str, np.ndarray]:
    gray = _to_gray_float01(image)
    cell_hists = compute_cell_histograms(gray, cell_size=cell_size, n_bins=n_bins)
    n_cells_y, n_cells_x, _ = cell_hists.shape
    bh, bw = block_size

    n_blocks_y = n_cells_y - bh + 1
    n_blocks_x = n_cells_x - bw + 1
    if n_blocks_y < 1 or n_blocks_x < 1:
        raise ValueError("Grid smaller than block_size")

    blocks = []
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = cell_hists[by : by + bh, bx : bx + bw, :].ravel()
            norm = np.sqrt(np.sum(block ** 2) + eps ** 2)
            block_norm = np.minimum(block / norm, 0.2)
            norm2 = np.sqrt(np.sum(block_norm ** 2) + eps ** 2)
            blocks.append(block_norm / norm2)

    hog_block = np.concatenate(blocks).astype(np.float64)

    cell_norms = np.sqrt(np.sum(cell_hists ** 2, axis=-1, keepdims=True) + eps ** 2)
    norm_cells = cell_hists / cell_norms
    pooled_mean = np.mean(norm_cells, axis=(0, 1))
    pooled_max = np.max(norm_cells, axis=(0, 1))
    hog_pooled = np.concatenate([pooled_mean, pooled_max]).astype(np.float64)

    return {
        "hog_block": hog_block,
        "hog_pooled": hog_pooled,
    }


def extract_hog_features(
    image: np.ndarray,
    cell_size: Tuple[int, int] = (16, 16),
    block_size: Tuple[int, int] = (2, 2),
    n_bins: int = 9,
) -> np.ndarray:
    comps = extract_hog_components(
        image, cell_size=cell_size, block_size=block_size, n_bins=n_bins
    )
    return np.concatenate([comps["hog_block"], comps["hog_pooled"]]).astype(np.float64)


def get_hog_feature_names(
    image_size: Tuple[int, int] = (128, 128),
    cell_size: Tuple[int, int] = (16, 16),
    block_size: Tuple[int, int] = (2, 2),
    n_bins: int = 9,
) -> List[Tuple[str, str]]:
    H, W = image_size
    ch, cw = cell_size
    bh, bw = block_size
    n_cells_y, n_cells_x = H // ch, W // cw
    n_blocks_y = n_cells_y - bh + 1
    n_blocks_x = n_cells_x - bw + 1

    entries: List[Tuple[str, str]] = []
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            for cy in range(bh):
                for cx in range(bw):
                    for b in range(n_bins):
                        entries.append((
                            f"hog_block_by{by}_bx{bx}_cy{cy}_cx{cx}_bin{b}",
                            f"L2-Hys block-normalised HOG at block ({by},{bx}), cell ({cy},{cx}), bin {b}/{n_bins} ([0,180) deg)"
                        ))
    for pool_op in ["mean", "max"]:
        for b in range(n_bins):
            entries.append((
                f"hog_pooled_{pool_op}_bin{b}",
                f"Global spatial {pool_op}-pooled L2-normalised cell HOG orientation bin {b}/{n_bins}"
            ))
    return entries
