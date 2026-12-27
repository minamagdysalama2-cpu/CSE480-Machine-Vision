from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def trimap_to_pet_mask(trimap: np.ndarray, include_border: bool = True) -> np.ndarray:
    if include_border:
        return ((trimap == 1) | (trimap == 3)).astype(np.uint8)
    return (trimap == 1).astype(np.uint8)


def mask_to_box_xyxy(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _resolve_image_id(row: pd.Series) -> str:
    for col in ("image_id", "id", "filename", "file_name"):
        if col in row and pd.notna(row[col]):
            return Path(str(row[col])).stem
    return Path(str(row.iloc[0])).stem


class PetInstanceDataset(Dataset):
    def __init__(
        self,
        split_csv: str | Path,
        images_dir: str | Path,
        trimaps_dir: str | Path,
        include_border: bool = True,
        horizontal_flip_prob: float = 0.0,
        transforms: Callable | None = None,
    ) -> None:
        self.df = pd.read_csv(split_csv)
        self.images_dir = Path(images_dir)
        self.trimaps_dir = Path(trimaps_dir)
        self.include_border = include_border
        self.horizontal_flip_prob = horizontal_flip_prob
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_id = _resolve_image_id(row)

        img_path = self.images_dir / f"{image_id}.jpg"
        trimap_path = self.trimaps_dir / f"{image_id}.png"

        image = Image.open(img_path).convert("RGB")
        trimap = np.array(Image.open(trimap_path))

        pet_mask = trimap_to_pet_mask(trimap, include_border=self.include_border)
        box = mask_to_box_xyxy(pet_mask)

        if self.horizontal_flip_prob > 0.0 and torch.rand(1).item() < self.horizontal_flip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            pet_mask = np.ascontiguousarray(pet_mask[:, ::-1])
            box = mask_to_box_xyxy(pet_mask)

        img_tensor = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0

        if box is None:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, pet_mask.shape[0], pet_mask.shape[1]), dtype=torch.uint8)
        else:
            boxes = torch.tensor([box], dtype=torch.float32)
            labels = torch.ones((1,), dtype=torch.int64)
            masks = torch.from_numpy(pet_mask[None, :, :]).to(torch.uint8)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "image_name": image_id,
        }

        if self.transforms is not None:
            img_tensor, target = self.transforms(img_tensor, target)

        return img_tensor, target


def collate_instance_batch(batch):
    return tuple(zip(*batch))
