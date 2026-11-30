#!/usr/bin/env python3
"""Build a deterministic stratified 20% ImageNet-1K train subset + full 50k val set.

Supports two input sources:
  1. Kaggle built-in `imagenet-object-localization-challenge` (--kaggle-root)
  2. Standard ImageNet-1K ImageFolder directory (--imagenet-root)

Outputs:
  - splits/classes.txt         (1,000 sorted wnids -> official torchvision index 0..999)
  - splits/train_20pct.txt     (rel_path<TAB>class_idx<TAB>wnid)
  - splits/val_50k.txt         (rel_path<TAB>class_idx<TAB>wnid)
  - splits/dataset_sha256.json (SHA256 digests + exact image counts)
  - out_dir/train_00.tar ... train_{K-1}.tar & out_dir/val.tar (optional with --skip-tar)

The resulting ~33GB .tar shards can be published as a Private Kaggle Dataset (Plan A)
or uploaded to shared cloud storage (Plan C) so all teammates train on byte-identical images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_kaggle_source(kaggle_root: Path) -> Tuple[List[str], Dict[str, List[Path]], List[Tuple[Path, str]]]:
    """Scan Kaggle's imagenet-object-localization-challenge layout."""
    cls_loc = kaggle_root / "ILSVRC" / "Data" / "CLS-LOC"
    train_root = cls_loc / "train"
    val_root = cls_loc / "val"
    val_csv = kaggle_root / "LOC_val_solution.csv"

    if not train_root.is_dir():
        raise FileNotFoundError(f"Kaggle train dir not found: {train_root}")
    if not val_root.is_dir():
        raise FileNotFoundError(f"Kaggle val dir not found: {val_root}")
    if not val_csv.is_file():
        raise FileNotFoundError(f"Kaggle LOC_val_solution.csv not found: {val_csv}")

    classes = sorted([p.name for p in train_root.iterdir() if p.is_dir()])
    if len(classes) != 1000:
        raise ValueError(f"Expected 1000 ImageNet classes in {train_root}, found {len(classes)}")

    train_by_class: Dict[str, List[Path]] = {}
    for wnid in tqdm(classes, desc="Scanning Kaggle train classes"):
        cls_dir = train_root / wnid
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
        )
        train_by_class[wnid] = imgs

    # Parse LOC_val_solution.csv -> map ImageId -> wnid
    val_entries: List[Tuple[Path, str]] = []
    class_set = set(classes)
    with val_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row["ImageId"].strip()
            pred_str = row["PredictionString"].strip()
            wnid = pred_str.split()[0]
            if wnid not in class_set:
                raise ValueError(f"Unknown wnid '{wnid}' for val image {image_id}")
            img_path = val_root / f"{image_id}.JPEG"
            if not img_path.is_file():
                # Fallback in case extension differs
                alt = val_root / f"{image_id}.jpeg"
                if alt.is_file():
                    img_path = alt
                else:
                    raise FileNotFoundError(f"Val image not found: {img_path}")
            val_entries.append((img_path, wnid))

    val_entries.sort(key=lambda item: item[0].name)
    if len(val_entries) != 50000:
        raise ValueError(f"Expected 50000 val images, found {len(val_entries)}")

    return classes, train_by_class, val_entries


def collect_standard_source(imagenet_root: Path) -> Tuple[List[str], Dict[str, List[Path]], List[Tuple[Path, str]]]:
    """Scan standard ImageFolder ImageNet-1K layout (train/<wnid>/, val/<wnid>/)."""
    train_root = imagenet_root / "train"
    val_root = imagenet_root / "val"
    if not train_root.is_dir() or not val_root.is_dir():
        raise FileNotFoundError(f"Expected train/ and val/ inside {imagenet_root}")

    classes = sorted([p.name for p in train_root.iterdir() if p.is_dir()])
    train_by_class: Dict[str, List[Path]] = {}
    for wnid in tqdm(classes, desc="Scanning standard train classes"):
        cls_dir = train_root / wnid
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
        )
        train_by_class[wnid] = imgs

    val_entries: List[Tuple[Path, str]] = []
    for wnid in tqdm(classes, desc="Scanning standard val classes"):
        cls_dir = val_root / wnid
        if not cls_dir.is_dir():
            continue
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
        )
        for p in imgs:
            val_entries.append((p, wnid))

    val_entries.sort(key=lambda item: (item[1], item[0].name))
    return classes, train_by_class, val_entries


def sample_stratified_train(
    classes: List[str],
    train_by_class: Dict[str, List[Path]],
    samples_per_class: int,
    seed: int,
) -> List[Tuple[Path, int, str]]:
    """Deterministically sample exactly `samples_per_class` images per class."""
    rng = random.Random(seed)
    selected: List[Tuple[Path, int, str]] = []
    for cls_idx, wnid in enumerate(classes):
        imgs = train_by_class[wnid]
        if len(imgs) < samples_per_class:
            raise ValueError(
                f"Class {wnid} only has {len(imgs)} images, cannot sample {samples_per_class}"
            )
        chosen = sorted(rng.sample(imgs, samples_per_class), key=lambda p: p.name)
        for p in chosen:
            selected.append((p, cls_idx, wnid))
    return selected


def write_tar_shards(
    items: List[Tuple[Path, str]],
    out_dir: Path,
    prefix: str,
    num_shards: int,
) -> List[Path]:
    """Pack (src_path, arcname) pairs into uncompressed .tar shards for fast extraction."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: List[Path] = []
    total = len(items)
    shard_size = (total + num_shards - 1) // num_shards

    for shard_idx in range(num_shards):
        start = shard_idx * shard_size
        end = min(total, start + shard_size)
        if start >= end:
            break
        shard_name = f"{prefix}.tar" if num_shards == 1 else f"{prefix}_{shard_idx:02d}.tar"
        shard_path = out_dir / shard_name
        with tarfile.open(shard_path, "w") as tf:
            for src_path, arcname in tqdm(
                items[start:end],
                desc=f"Packing {shard_name}",
                leave=False,
            ):
                tf.add(src_path, arcname=arcname)
        shard_paths.append(shard_path)
    return shard_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic 20% ImageNet-1K train subset + full 50k val manifest & tar shards."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--kaggle-root",
        type=Path,
        help="Path to Kaggle imagenet-object-localization-challenge root.",
    )
    src_group.add_argument(
        "--imagenet-root",
        type=Path,
        help="Path to standard ImageNet-1K root containing train/<wnid> and val/<wnid>.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("splits"),
        help="Directory to write deterministic split manifest files (commit this to Git).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("imagenet1k_20pct_tar"),
        help="Directory to write packaged .tar shards (~33GB).",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=256,
        help="Number of train images per class (256 * 1000 = 256,000 ~= 20%% of ImageNet-1K).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified sampling.")
    parser.add_argument("--num-train-shards", type=int, default=8, help="Number of train .tar shards.")
    parser.add_argument(
        "--skip-tar",
        action="store_true",
        help="Only generate splits/*.txt manifests without packing .tar files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.kaggle_root is not None:
        classes, train_by_class, val_entries = collect_kaggle_source(args.kaggle_root)
    else:
        classes, train_by_class, val_entries = collect_standard_source(args.imagenet_root)

    class_to_idx = {wnid: idx for idx, wnid in enumerate(classes)}
    selected_train = sample_stratified_train(
        classes=classes,
        train_by_class=train_by_class,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    classes_file = args.splits_dir / "classes.txt"
    train_split_file = args.splits_dir / "train_20pct.txt"
    val_split_file = args.splits_dir / "val_50k.txt"

    with classes_file.open("w", encoding="utf-8", newline="\n") as f:
        for wnid in classes:
            f.write(f"{wnid}\n")

    train_tar_items: List[Tuple[Path, str]] = []
    with train_split_file.open("w", encoding="utf-8", newline="\n") as f:
        for src_path, cls_idx, wnid in selected_train:
            rel_path = f"train/{wnid}/{src_path.name}"
            f.write(f"{rel_path}\t{cls_idx}\t{wnid}\n")
            train_tar_items.append((src_path, rel_path))

    val_tar_items: List[Tuple[Path, str]] = []
    with val_split_file.open("w", encoding="utf-8", newline="\n") as f:
        for src_path, wnid in val_entries:
            cls_idx = class_to_idx[wnid]
            rel_path = f"val/{wnid}/{src_path.name}"
            f.write(f"{rel_path}\t{cls_idx}\t{wnid}\n")
            val_tar_items.append((src_path, rel_path))

    meta = {
        "seed": args.seed,
        "samples_per_class": args.samples_per_class,
        "num_classes": len(classes),
        "num_train": len(selected_train),
        "num_val": len(val_entries),
        "manifests_sha256": {
            "classes.txt": sha256_file(classes_file),
            "train_20pct.txt": sha256_file(train_split_file),
            "val_50k.txt": sha256_file(val_split_file),
        },
        "tar_shards_sha256": {},
    }

    if not args.skip_tar:
        print(f"Packing {len(train_tar_items)} train images into {args.num_train_shards} shards...")
        train_shards = write_tar_shards(
            items=train_tar_items,
            out_dir=args.out_dir,
            prefix="train",
            num_shards=args.num_train_shards,
        )
        print(f"Packing {len(val_tar_items)} val images into val.tar...")
        val_shards = write_tar_shards(
            items=val_tar_items,
            out_dir=args.out_dir,
            prefix="val",
            num_shards=1,
        )
        for shard in train_shards + val_shards:
            meta["tar_shards_sha256"][shard.name] = {
                "size_bytes": shard.stat().st_size,
                "sha256": sha256_file(shard),
            }

        # Also copy splits into out_dir so Kaggle Dataset / cloud archive is self-contained
        out_splits = args.out_dir / "splits"
        out_splits.mkdir(parents=True, exist_ok=True)
        for fn in (classes_file, train_split_file, val_split_file):
            (out_splits / fn.name).write_bytes(fn.read_bytes())

    meta_file = args.splits_dir / "dataset_sha256.json"
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.skip_tar:
        (args.out_dir / "splits" / "dataset_sha256.json").write_bytes(meta_file.read_bytes())

    print("Done!")
    print(f"  Train images: {len(selected_train)}")
    print(f"  Val images:   {len(val_entries)}")
    print(f"  Manifests:    {args.splits_dir.resolve()}")
    if not args.skip_tar:
        print(f"  Tar shards:   {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
