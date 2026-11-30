#!/usr/bin/env python3
"""Fast parallel unpacker for train_*.tar and val.tar shards onto local SSD (/content or NVMe)."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    with tarfile.open(tar_path, "r") as tf:
        members = tf.getmembers()
        # Safe extraction check: prevent path traversal
        for m in members:
            target = (out_dir / m.name).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"Unsafe tar member path: {m.name}")
        try:
            tf.extractall(path=out_dir, filter="data")
        except TypeError:
            tf.extractall(path=out_dir)
        count = sum(1 for m in members if m.isfile())
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack ImageNet-1K 20% subset + 50k val tar shards.")
    parser.add_argument("--tar-dir", type=Path, required=True, help="Directory containing train_*.tar and val.tar.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Local fast SSD output dir (e.g. /content/imagenet_data).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel tar extraction threads.")
    parser.add_argument(
        "--verify-sha256",
        type=Path,
        default=None,
        help="Optional path to splits/dataset_sha256.json to verify tar integrity before unpacking.",
    )
    args = parser.parse_args()

    tar_files: List[Path] = sorted(args.tar_dir.glob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar files found in {args.tar_dir}")

    if args.verify_sha256 is not None:
        meta = json.loads(args.verify_sha256.read_text(encoding="utf-8"))
        expected = meta.get("tar_shards_sha256", {})
        print("Verifying SHA256 digests...")
        for tf in tar_files:
            if tf.name in expected:
                actual = sha256_file(tf)
                exp = expected[tf.name]["sha256"]
                if actual != exp:
                    raise ValueError(f"SHA256 mismatch for {tf.name}: got {actual}, expected {exp}")
                print(f"  [OK] {tf.name}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {len(tar_files)} tar archives into {args.out_dir} using {args.workers} workers...")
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
    print(f"Done! Total extracted files: {total_files} (train JPEGs={train_count}, val JPEGs={val_count})")


if __name__ == "__main__":
    main()
