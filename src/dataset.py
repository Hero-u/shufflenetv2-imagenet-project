"""Unified ImageNet-1K Dataset and Transform builders.

Supports:
  1. Unpacked ImageFolder directory (`data_dir/train/<wnid>/...`, `data_dir/val/<wnid>/...`)
     optionally filtered/verified by `dataset/splits/train_20pct.txt` and `dataset/splits/val_50k.txt`.
  2. Direct Kaggle built-in mount (`--kaggle-raw --data-dir /kaggle/input/imagenet-object-localization-challenge`)
     using `dataset/splits/train_20pct.txt` and `dataset/splits/val_50k.txt` (handles Kaggle's flat val/ folder seamlessly).

All transforms strictly follow standard ImageNet-1K 224x224 protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    img_size: int = 224,
    color_jitter: float = 0.0,
    random_erasing: float = 0.0,
) -> transforms.Compose:
    """Standard ImageNet-1K training transform; optional controlled augmentations."""
    ops: List[Callable] = [
        transforms.RandomResizedCrop(img_size, antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    if color_jitter > 0.0:
        ops.append(
            transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
            )
        )
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    if random_erasing > 0.0:
        ops.append(transforms.RandomErasing(p=random_erasing))
    return transforms.Compose(ops)


def build_val_transform(img_size: int = 224) -> transforms.Compose:
    """Locked standard ImageNet-1K validation transform (Resize 256 -> CenterCrop 224)."""
    resize_size = int(round(img_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_size, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ManifestImageDataset(Dataset):
    """Dataset driven by a deterministic manifest file (`rel_path\\tclass_idx\\twnid`)."""

    def __init__(
        self,
        root: Path,
        manifest_path: Path,
        transform: Optional[Callable] = None,
        kaggle_raw: bool = False,
        is_val: bool = False,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        base = self.root / "ILSVRC" / "Data" / "CLS-LOC" if kaggle_raw else self.root

        with Path(manifest_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                rel_path = parts[0]
                label = int(parts[1])
                if kaggle_raw and is_val:
                    # Kaggle val images live flat inside CLS-LOC/val/<filename>.JPEG
                    img_name = Path(rel_path).name
                    full_path = base / "val" / img_name
                else:
                    full_path = base / rel_path
                self.samples.append((full_path, label))

        if not self.samples:
            raise ValueError(f"Empty manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_datasets(
    data_dir: Path,
    img_size: int = 224,
    train_split_file: Optional[Path] = None,
    val_split_file: Optional[Path] = None,
    kaggle_raw: bool = False,
    color_jitter: float = 0.0,
    random_erasing: float = 0.0,
) -> Tuple[Dataset, Dataset]:
    """Construct aligned train and validation datasets."""
    data_dir = Path(data_dir)
    train_tf = build_train_transform(
        img_size=img_size,
        color_jitter=color_jitter,
        random_erasing=random_erasing,
    )
    val_tf = build_val_transform(img_size=img_size)

    if train_split_file is not None and Path(train_split_file).is_file():
        train_ds: Dataset = ManifestImageDataset(
            root=data_dir,
            manifest_path=Path(train_split_file),
            transform=train_tf,
            kaggle_raw=kaggle_raw,
            is_val=False,
        )
    else:
        if kaggle_raw:
            raise ValueError("--kaggle-raw requires --split-file pointing to dataset/splits/train_20pct.txt")
        train_ds = datasets.ImageFolder(root=str(data_dir / "train"), transform=train_tf)

    if val_split_file is not None and Path(val_split_file).is_file():
        val_ds: Dataset = ManifestImageDataset(
            root=data_dir,
            manifest_path=Path(val_split_file),
            transform=val_tf,
            kaggle_raw=kaggle_raw,
            is_val=True,
        )
    else:
        if kaggle_raw:
            raise ValueError("--kaggle-raw requires --val-split-file pointing to dataset/splits/val_50k.txt")
        val_ds = datasets.ImageFolder(root=str(data_dir / "val"), transform=val_tf)

    return train_ds, val_ds


def build_val_loader(
    data_dir: Path,
    batch_size: int = 256,
    num_workers: int = 4,
    img_size: int = 224,
    val_split_file: Optional[Path] = None,
    kaggle_raw: bool = False,
) -> DataLoader:
    """Build deterministic full ImageNet-1K 50,000-image validation DataLoader."""
    val_tf = build_val_transform(img_size=img_size)
    if val_split_file is not None and Path(val_split_file).is_file():
        val_ds: Dataset = ManifestImageDataset(
            root=Path(data_dir),
            manifest_path=Path(val_split_file),
            transform=val_tf,
            kaggle_raw=kaggle_raw,
            is_val=True,
        )
    else:
        if kaggle_raw:
            raise ValueError("--kaggle-raw requires --val-split-file pointing to dataset/splits/val_50k.txt")
        val_ds = datasets.ImageFolder(root=str(Path(data_dir) / "val"), transform=val_tf)

    return DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
