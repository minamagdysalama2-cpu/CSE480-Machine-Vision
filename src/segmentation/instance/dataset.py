"""Oxford-IIIT Pet instance segmentation dataset and trimap-to-instance target utilities.

Raw Oxford-IIIT Pet trimap pixel convention:
    1 -> Foreground pet interior
    2 -> Background
    3 -> Ambiguous / fur border collar surrounding the pet

 Documented Border-Handling Policy (Member 5):
    By default (`include_border=True`), border pixels (`trimap == 3`) are merged into
    the single foreground `pet` instance mask (`(trimap == 1) | (trimap == 3)` -> 1,
    `trimap == 2` -> 0). Because Oxford-IIIT Pet trimaps place a ~5-15 px border band
    along the outer fur silhouette, merging `1 | 3` produces a complete physical object
    silhouette and enclosing bounding box consistent with COCO instance annotations.
    Setting `include_border=False` restricts the mask to strict interior pixels (`trimap == 1`).
    The chosen policy is applied identically across TRAIN, VAL, TEST, and semantic comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_PET_ROOT = Path("data/raw/oxford-iiit-pet")
DEFAULT_IMAGES_DIR = DEFAULT_PET_ROOT / "images"
DEFAULT_TRIMAPS_DIR = DEFAULT_PET_ROOT / "annotations" / "trimaps"


def trimap_to_pet_mask(trimap: np.ndarray, include_border: bool = True) -> np.ndarray:
    """Convert a raw Oxford-IIIT Pet trimap `{1, 2, 3}` into a binary `{0, 1}` uint8 pet mask."""
    arr = np.asarray(trimap)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if include_border:
        return ((arr == 1) | (arr == 3)).astype(np.uint8)
    return (arr == 1).astype(np.uint8)


def semantic_pred_to_pet_mask(sem_mask: np.ndarray, include_border: bool = True) -> np.ndarray:
    """Convert Member 1's 3-class semantic mask `{0: pet, 1: background, 2: border}` to binary `{0, 1}`.

    Ensures identical foreground interpretation when comparing semantic vs. instance predictions:
      - `include_border=True`:  pet foreground = `(sem_mask == 0) | (sem_mask == 2)`
      - `include_border=False`: pet foreground = `(sem_mask == 0)`
    """
    arr = np.asarray(sem_mask)
    if include_border:
        return ((arr == 0) | (arr == 2)).astype(np.uint8)
    return (arr == 0).astype(np.uint8)


def mask_to_box_xyxy(mask: np.ndarray) -> list[float] | None:
    """Derive a tight half-open `[x_min, y_min, x_max, y_max]` float bounding box from a binary mask.

    Returns `None` if the mask contains zero foreground pixels; otherwise guarantees
    `x_max > x_min >= 0` and `y_max > y_min >= 0` as required by torchvision GeneralizedRCNN.
    """
    ys, xs = np.where(np.asarray(mask) > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    return [x1, y1, x2, y2]


def _resolve_image_id(row: pd.Series) -> str:
    for col in ("image_id", "id", "filename", "file_name"):
        if col in row and pd.notna(row[col]):
            return Path(str(row[col])).stem
    return Path(str(row.iloc[0])).stem


class PetInstanceDataset(Dataset):
    """PyTorch Dataset yielding `(image_tensor, target_dict)` for torchvision Mask R-CNN.

    Outputs:
        image_tensor: `torch.float32` tensor of shape `[3, H, W]` scaled to `[0.0, 1.0]`.
        target_dict:
            - `boxes`: `torch.float32` tensor `[N, 4]` in `[x1, y1, x2, y2]` pixel coords (`N in {0, 1}`).
            - `labels`: `torch.int64` tensor `[N]` with foreground class `1` (`pet`).
            - `masks`: `torch.uint8` tensor `[N, H, W]` with binary `{0, 1}` values.
            - `area`: `torch.float32` tensor `[N]` of bounding-box area.
            - `iscrowd`: `torch.int64` tensor `[N]` of zeros (COCO evaluation compatible).
            - `image_id`: `torch.int64` tensor `[1]` holding dataset index `idx`.
            - `image_name`: `str` canonical Oxford-IIIT Pet image stem (e.g. `'Abyssinian_1'`).
    """

    def __init__(
        self,
        split_csv: str | Path,
        images_dir: str | Path = DEFAULT_IMAGES_DIR,
        trimaps_dir: str | Path = DEFAULT_TRIMAPS_DIR,
        include_border: bool = True,
        horizontal_flip_prob: float = 0.0,
        transforms: Callable | None = None,
    ) -> None:
        self.df = pd.read_csv(split_csv).reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.trimaps_dir = Path(trimaps_dir)
        self.include_border = bool(include_border)
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        row = self.df.iloc[idx]
        image_id = _resolve_image_id(row)

        img_path = (
            Path(row["image_path"])
            if "image_path" in row and pd.notna(row["image_path"]) and (not self.images_dir.exists())
            else self.images_dir / f"{image_id}.jpg"
        )
        trimap_path = (
            Path(row["trimap_path"])
            if "trimap_path" in row and pd.notna(row["trimap_path"]) and (not self.trimaps_dir.exists())
            else self.trimaps_dir / f"{image_id}.png"
        )

        image = Image.open(img_path).convert("RGB")
        trimap = np.array(Image.open(trimap_path))
        if trimap.ndim == 3:
            trimap = trimap[..., 0]

        # Guard against rare 1-2px image/trimap size discrepancies in raw annotations
        if trimap.shape[0] != image.height or trimap.shape[1] != image.width:
            trimap = np.array(
                Image.fromarray(trimap.astype(np.uint8), mode="L").resize(
                    (image.width, image.height), resample=Image.NEAREST
                ),
                dtype=np.uint8,
            )

        pet_mask = trimap_to_pet_mask(trimap, include_border=self.include_border)
        box = mask_to_box_xyxy(pet_mask)

        if self.horizontal_flip_prob > 0.0 and float(torch.rand(1).item()) < self.horizontal_flip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            pet_mask = np.ascontiguousarray(pet_mask[:, ::-1])
            box = mask_to_box_xyxy(pet_mask)

        img_tensor = (
            torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).to(torch.float32) / 255.0
        )

        if box is None:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, pet_mask.shape[0], pet_mask.shape[1]), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor([box], dtype=torch.float32)
            labels = torch.ones((1,), dtype=torch.int64)
            masks = torch.from_numpy(pet_mask[None, :, :]).to(torch.uint8)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            iscrowd = torch.zeros((1,), dtype=torch.int64)

        target: dict[str, Any] = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "area": area,
            "iscrowd": iscrowd,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "image_name": image_id,
        }

        if self.transforms is not None:
            img_tensor, target = self.transforms(img_tensor, target)

        return img_tensor, target


def collate_instance_batch(batch):
    """Collate `(image, target)` pairs into `(tuple_of_images, tuple_of_targets)` for Mask R-CNN."""
    return tuple(zip(*batch))
