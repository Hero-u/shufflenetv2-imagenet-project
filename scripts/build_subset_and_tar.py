#!/usr/bin/env python3
"""Build a deterministic stratified 20% ImageNet-1K train subset + full 50k val set.

Supports two input sources:
  1. Kaggle built-in `imagenet-object-localization-challenge` (--kaggle-root)
  2. Standard ImageNet-1K ImageFolder directory (--imagenet-root)

Outputs:
  - dataset/splits/classes.txt         (1,000 sorted wnids -> official torchvision index 0..999)
  - dataset/splits/train_20pct.txt     (rel_path<TAB>class_idx<TAB>wnid)
  - dataset/splits/val_50k.txt         (rel_path<TAB>class_idx<TAB>wnid)
  - dataset/splits/dataset_sha256.json (SHA256 digests + exact image counts)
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
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _rclone_base_cmd(rclone_config: Optional[Path]) -> List[str]:
    rclone_bin = shutil.which("rclone")
    if rclone_bin is None:
        raise RuntimeError(
            "rclone binary not found in PATH. Install it first (e.g. `curl https://rclone.org/install.sh | bash`)."
        )
    cmd = [rclone_bin]
    if rclone_config is not None:
        cmd.extend(["--config", str(rclone_config)])
    return cmd


def rclone_remote_file_exists(remote_file: str, rclone_config: Optional[Path] = None) -> bool:
    cmd = _rclone_base_cmd(rclone_config) + ["lsf", remote_file]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return res.returncode == 0 and bool(res.stdout.strip())


def rclone_upload_file(local_path: Path, remote_dir: str, rclone_config: Optional[Path] = None) -> None:
    remote_dst = f"{remote_dir.rstrip('/')}/{local_path.name}"
    cmd = _rclone_base_cmd(rclone_config) + [
        "copyto",
        str(local_path),
        remote_dst,
        "--retries",
        "5",
        "--low-level-retries",
        "10",
        "--stats",
        "15s",
        "--stats-one-line",
        "--progress",
    ]
    print(f"Uploading {local_path.name} ({local_path.stat().st_size / (1024 ** 3):.2f} GB) -> {remote_dst} ...")
    subprocess.run(cmd, check=True)


def rclone_upload_dir(local_dir: Path, remote_dir: str, rclone_config: Optional[Path] = None) -> None:
    cmd = _rclone_base_cmd(rclone_config) + [
        "copy",
        str(local_dir),
        remote_dir.rstrip("/"),
        "--retries",
        "5",
        "--low-level-retries",
        "10",
    ]
    print(f"Uploading directory {local_dir} -> {remote_dir} ...")
    subprocess.run(cmd, check=True)


def write_tar_shards(
    items: List[Tuple[Path, str]],
    out_dir: Path,
    prefix: str,
    num_shards: int,
    rclone_remote: Optional[str] = None,
    rclone_config: Optional[Path] = None,
    delete_after_upload: bool = False,
    skip_existing_remote: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Pack (src_path, arcname) pairs into uncompressed .tar shards.

    When `rclone_remote` is provided, each shard is uploaded immediately after packing and
    SHA256 hashing. When `delete_after_upload` is also True, the local temp shard is removed
    right after upload succeeds so Kaggle /kaggle/working never hits its 20GB disk limit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_meta: Dict[str, Dict[str, object]] = {}
    total = len(items)
    shard_size = (total + num_shards - 1) // num_shards

    for shard_idx in range(num_shards):
        start = shard_idx * shard_size
        end = min(total, start + shard_size)
        if start >= end:
            break
        shard_name = f"{prefix}.tar" if num_shards == 1 else f"{prefix}_{shard_idx:02d}.tar"
        shard_path = out_dir / shard_name

        if rclone_remote and skip_existing_remote:
            remote_file = f"{rclone_remote.rstrip('/')}/{shard_name}"
            if rclone_remote_file_exists(remote_file, rclone_config=rclone_config):
                print(f"[SKIP] {shard_name} already exists at {remote_file}")
                shard_meta[shard_name] = {"skipped_existing_remote": True}
                continue

        with tarfile.open(shard_path, "w") as tf:
            for src_path, arcname in tqdm(
                items[start:end],
                desc=f"Packing {shard_name}",
                leave=False,
            ):
                tf.add(src_path, arcname=arcname)

        size_bytes = shard_path.stat().st_size
        digest = sha256_file(shard_path)
        shard_meta[shard_name] = {
            "size_bytes": size_bytes,
            "sha256": digest,
        }
        print(f"[PACKED] {shard_name} | {size_bytes / (1024 ** 3):.2f} GB | sha256={digest[:16]}...")

        if rclone_remote:
            rclone_upload_file(shard_path, rclone_remote, rclone_config=rclone_config)
            if delete_after_upload:
                shard_path.unlink()
                print(f"[CLEANED] Deleted local temp shard {shard_path.name}")

    return shard_meta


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
        default=Path("dataset/splits"),
        help="Directory to write deterministic split manifest files (commit this to Git).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dataset/tars"),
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
        help="Only generate dataset/splits/*.txt manifests without packing .tar files.",
    )
    parser.add_argument(
        "--rclone-remote",
        type=str,
        default=None,
        help="Optional rclone remote directory (e.g. 'gdrive:imagenet1k_20pct_tar') to upload each shard right after packing.",
    )
    parser.add_argument(
        "--rclone-config",
        type=Path,
        default=None,
        help="Optional path to rclone.conf (useful on Kaggle when loaded from Secrets).",
    )
    parser.add_argument(
        "--delete-after-upload",
        action="store_true",
        help="Delete each local .tar shard immediately after rclone upload succeeds (keeps Kaggle disk usage < 7GB).",
    )
    parser.add_argument(
        "--skip-existing-remote",
        action="store_true",
        help="Skip packing/uploading shards that already exist on --rclone-remote (useful for resuming interrupted runs).",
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

    if args.delete_after_upload and not args.rclone_remote:
        raise ValueError("--delete-after-upload requires --rclone-remote to be set.")

    if not args.skip_tar:
        print(f"Packing {len(train_tar_items)} train images into {args.num_train_shards} shards...")
        train_meta = write_tar_shards(
            items=train_tar_items,
            out_dir=args.out_dir,
            prefix="train",
            num_shards=args.num_train_shards,
            rclone_remote=args.rclone_remote,
            rclone_config=args.rclone_config,
            delete_after_upload=args.delete_after_upload,
            skip_existing_remote=args.skip_existing_remote,
        )
        print(f"Packing {len(val_tar_items)} val images into val.tar...")
        val_meta = write_tar_shards(
            items=val_tar_items,
            out_dir=args.out_dir,
            prefix="val",
            num_shards=1,
            rclone_remote=args.rclone_remote,
            rclone_config=args.rclone_config,
            delete_after_upload=args.delete_after_upload,
            skip_existing_remote=args.skip_existing_remote,
        )
        combined_shards = {**train_meta, **val_meta}
        meta_file = args.splits_dir / "dataset_sha256.json"
        if meta_file.is_file():
            try:
                prev_shards = json.loads(meta_file.read_text(encoding="utf-8")).get("tar_shards_sha256", {})
                for k, v in prev_shards.items():
                    if k in combined_shards and combined_shards[k].get("skipped_existing_remote"):
                        combined_shards[k] = v
            except Exception:
                pass
        meta["tar_shards_sha256"].update(combined_shards)

        # Also copy splits into out_dir so Kaggle Dataset / cloud archive is self-contained
        out_splits = args.out_dir / "splits"
        out_splits.mkdir(parents=True, exist_ok=True)
        for fn in (classes_file, train_split_file, val_split_file):
            (out_splits / fn.name).write_bytes(fn.read_bytes())

    meta_file = args.splits_dir / "dataset_sha256.json"
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.skip_tar:
        (args.out_dir / "splits" / "dataset_sha256.json").write_bytes(meta_file.read_bytes())
        if args.rclone_remote:
            rclone_upload_dir(
                args.splits_dir,
                f"{args.rclone_remote.rstrip('/')}/splits",
                rclone_config=args.rclone_config,
            )

    print("Done!")
    print(f"  Train images: {len(selected_train)}")
    print(f"  Val images:   {len(val_entries)}")
    print(f"  Manifests:    {args.splits_dir.resolve()}")
    if not args.skip_tar:
        if args.rclone_remote:
            print(f"  Uploaded to:  {args.rclone_remote}")
        else:
            print(f"  Tar shards:   {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
