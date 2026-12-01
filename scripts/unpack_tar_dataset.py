#!/usr/bin/env python3
"""Fast parallel unpacker & merger for train_*.tar and val.tar shards.

Two modes:
  1. Default (recommended for training): extracts & merges all train_*.tar + val.tar in parallel
     into one unified ImageFolder directory (`out_dir/train/<wnid>/` + `out_dir/val/<wnid>/`).
  2. Optional `--merge-tar <merged.tar>`: losslessly combines all shard .tar files into a single
     unified `.tar` archive without unpacking 300k individual JPEGs to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_one(tar_path: Path, out_dir: Path) -> int:
    count = 0
    resolved_out = out_dir.resolve()
    with tarfile.open(tar_path, "r") as tf:
        members = tf.getmembers()
        # Safe extraction check + thread-safe directory pre-creation
        parent_dirs = set()
        for m in members:
            target = (out_dir / m.name).resolve()
            if not str(target).startswith(str(resolved_out)):
                raise RuntimeError(f"Unsafe tar member path: {m.name}")
            if m.isfile():
                parent_dirs.add(target.parent)
        for d in parent_dirs:
            os.makedirs(d, exist_ok=True)
        try:
            tf.extractall(path=out_dir, filter="data")
        except TypeError:
            tf.extractall(path=out_dir)
        count = sum(1 for m in members if m.isfile())
    return count


def merge_tar_shards(tar_files: List[Path], merged_tar_path: Path) -> int:
    """Losslessly merge multiple .tar shards into one single .tar archive."""
    merged_tar_path.parent.mkdir(parents=True, exist_ok=True)
    total_files = 0
    with tarfile.open(merged_tar_path, "w") as out_tf:
        for src_tar in tar_files:
            print(f"  Merging {src_tar.name} -> {merged_tar_path.name} ...")
            with tarfile.open(src_tar, "r") as in_tf:
                for member in in_tf.getmembers():
                    if member.isfile():
                        fileobj = in_tf.extractfile(member)
                        out_tf.addfile(member, fileobj)
                        total_files += 1
                    else:
                        out_tf.addfile(member)
    return total_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack & merge ImageNet-1K 20% subset + 50k val tar shards.")
    parser.add_argument("--tar-dir", type=Path, required=True, help="Directory containing train_*.tar and val.tar.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Local fast SSD output dir (e.g. /content/imagenet_data) where all shards unpack & merge into train/ + val/.",
    )
    parser.add_argument(
        "--merge-tar",
        type=Path,
        default=None,
        help="Optional: merge all .tar shards into one single .tar file (e.g. /content/imagenet1k_20pct_val50k.tar).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel tar extraction threads.")
    parser.add_argument(
        "--verify-sha256",
        type=Path,
        default=None,
        help="Optional path to dataset/splits/dataset_sha256.json to verify tar integrity before unpacking/merging.",
    )
    args = parser.parse_args()

    if args.out_dir is None and args.merge_tar is None:
        raise ValueError("Specify at least one of --out-dir (unpack & merge to folder) or --merge-tar (merge to single .tar).")

    tar_files: List[Path] = sorted(
        p for p in args.tar_dir.glob("*.tar")
        if args.merge_tar is None or p.resolve() != args.merge_tar.resolve()
    )
    if not tar_files:
        raise FileNotFoundError(f"No .tar files found in {args.tar_dir}")

    if args.verify_sha256 is not None:
        meta = json.loads(args.verify_sha256.read_text(encoding="utf-8"))
        expected = meta.get("tar_shards_sha256", {})
        print("Verifying SHA256 digests...")
        for tf in tar_files:
            if tf.name in expected and "sha256" in expected[tf.name]:
                actual = sha256_file(tf)
                exp = expected[tf.name]["sha256"]
                if actual != exp:
                    raise ValueError(f"SHA256 mismatch for {tf.name}: got {actual}, expected {exp}")
                print(f"  [OK] {tf.name}")

    if args.merge_tar is not None:
        print(f"Merging {len(tar_files)} shards into single archive {args.merge_tar} ...")
        merged_count = merge_tar_shards(tar_files, args.merge_tar)
        size_gb = args.merge_tar.stat().st_size / (1024 ** 3)
        print(f"Merged! {args.merge_tar} ({size_gb:.2f} GB, {merged_count} image files)")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting & merging {len(tar_files)} tar archives into {args.out_dir} using {args.workers} workers...")
        total_files = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(extract_one, tf, args.out_dir): tf for tf in tar_files}
            for fut in as_completed(futures):
                tf = futures[fut]
                cnt = fut.result()
                total_files += cnt
                print(f"  Extracted {tf.name}: {cnt} files")

        train_count = sum(1 for _ in (args.out_dir / "train").rglob("*.JPEG")) if (args.out_dir / "train").exists() else 0
        val_count = sum(1 for _ in (args.out_dir / "val").rglob("*.JPEG")) if (args.out_dir / "val").exists() else 0
        print(f"Done! Unified dataset ready at {args.out_dir}: total={total_files} (train JPEGs={train_count}, val JPEGs={val_count})")


if __name__ == "__main__":
    main()
