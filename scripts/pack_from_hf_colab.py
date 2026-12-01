#!/usr/bin/env python3
"""Pack locked ImageNet-1K 20% train subset + full 50k val directly inside Google Colab
from HuggingFace `ILSVRC/imagenet-1k` into uncompressed `.tar` shards on Google Drive.

Key design guarantees:
  1. Reads the ALREADY LOCKED `splits/train_20pct.txt` (256,000 files) and
     `splits/val_50k.txt` (50,000 files) — never changes the split or sample set!
  2. Downloads one HuggingFace raw `.tar.gz` archive at a time (~6.3GB val, ~28GB/part train),
     filters ONLY the exact images listed in the locked manifests, writes an uncompressed
     `.tar` shard directly to `--out-dir` (e.g. Google Drive), and immediately deletes the
     raw `.tar.gz` — keeping peak Colab local disk usage under ~35GB!
  3. Resumable per shard: if Colab disconnects partway through train parts 0..4, re-running
     automatically skips completed `.tar` shards already saved on Google Drive.
  4. Handles both standard `ILSVRC2012_val_00000001.JPEG` and HuggingFace's
     `ILSVRC2012_val_00000001_n01751748.JPEG` validation filenames cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Set

from tqdm import tqdm

VAL_NAME_RE = re.compile(r"^(ILSVRC2012_val_\d{8})(?:_n\d{8})?(\.[A-Za-z]+)$", re.IGNORECASE)
HF_REPO_ID = "ILSVRC/imagenet-1k"
HF_TRAIN_ARCHIVES = [f"train_images_{i}.tar.gz" for i in range(5)]
HF_VAL_ARCHIVE = "val_images.tar.gz"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest_lookup(manifest_path: Path) -> Dict[str, str]:
    """Build `{basename_lower: canonical_rel_path}` from a locked splits/*.txt manifest."""
    lookup: Dict[str, str] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path = line.split("\t")[0]
            base = Path(rel_path).name.lower()
            lookup[base] = rel_path
    if not lookup:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return lookup


def canonicalize_val_basename(raw_name: str) -> str:
    """Normalize `ILSVRC2012_val_00000001_n01751748.JPEG` -> `ilsvrc2012_val_00000001.jpeg`."""
    base = Path(raw_name).name
    m = VAL_NAME_RE.match(base)
    if m:
        return f"{m.group(1)}{m.group(2)}".lower()
    return base.lower()


def fetch_hf_archive(
    filename: str,
    tmp_dir: Path,
    token: Optional[str] = None,
    local_hf_dir: Optional[Path] = None,
) -> tuple[Path, bool]:
    """Return `(archive_path, should_delete_after)` from local dir or HuggingFace Hub."""
    if local_hf_dir is not None:
        candidate = local_hf_dir / filename
        if not candidate.is_file():
            candidate = local_hf_dir / "data" / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"Archive {filename} not found in {local_hf_dir}")
        return candidate, False

    from huggingface_hub import hf_hub_download

    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Downloading {HF_REPO_ID}/data/{filename} ...")
    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        subfolder="data",
        repo_type="dataset",
        local_dir=str(tmp_dir),
        token=token,
    )
    return Path(downloaded), True


def write_bytes_to_tar(tf_out: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf_out.addfile(info, io.BytesIO(data))


def process_val(
    val_lookup: Dict[str, str],
    out_dir: Path,
    tmp_dir: Path,
    token: Optional[str],
    local_hf_dir: Optional[Path],
    also_unpack_dir: Optional[Path],
    overwrite: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_tar = out_dir / "val.tar"
    marker = out_dir / ".val.tar.done"

    if final_tar.is_file() and marker.is_file() and not overwrite:
        print(f"[SKIP] {final_tar} already completed ({marker.name} found).")
        if also_unpack_dir is not None:
            _unpack_single_tar(final_tar, also_unpack_dir)
        return final_tar

    archive_path, should_delete = fetch_hf_archive(
        HF_VAL_ARCHIVE, tmp_dir=tmp_dir, token=token, local_hf_dir=local_hf_dir
    )

    local_stage_tar = tmp_dir / "val.tar.partial"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    matched: Set[str] = set()

    print(f"[PACK] Filtering {HF_VAL_ARCHIVE} -> {local_stage_tar} ...")
    with tarfile.open(archive_path, "r:*") as tf_in, tarfile.open(local_stage_tar, "w") as tf_out:
        for member in tqdm(tf_in, desc="Scanning val_images.tar.gz"):
            if not member.isfile():
                continue
            key = canonicalize_val_basename(member.name)
            arcname = val_lookup.get(key)
            if arcname is None or arcname in matched:
                continue
            fobj = tf_in.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            write_bytes_to_tar(tf_out, arcname, raw_bytes)
            if also_unpack_dir is not None:
                dst = also_unpack_dir / arcname
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw_bytes)
            matched.add(arcname)

    if should_delete and archive_path.is_file():
        archive_path.unlink()
        print(f"[CLEAN] Deleted temp archive {archive_path.name}")

    expected = len(val_lookup)
    print(f"[VAL] Matched {len(matched):,} / {expected:,} images.")
    if len(matched) != expected:
        missing = sorted(set(val_lookup.values()) - matched)[:10]
        raise RuntimeError(
            f"Validation mismatch! Matched {len(matched)}/{expected}. First missing examples: {missing}"
        )

    print(f"[SAVE] Copying {local_stage_tar.name} -> {final_tar} ...")
    shutil.copy2(local_stage_tar, final_tar)
    local_stage_tar.unlink()
    marker.write_text(f"count={len(matched)}\n", encoding="utf-8")
    print(f"[DONE] Saved {final_tar} ({final_tar.stat().st_size / 1e9:.2f} GB)")
    return final_tar


def _unpack_single_tar(tar_path: Path, out_dir: Path) -> None:
    print(f"[UNPACK] Extracting {tar_path.name} -> {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        try:
            tf.extractall(path=out_dir, filter="data")
        except TypeError:
            tf.extractall(path=out_dir)


def process_train_parts(
    train_lookup: Dict[str, str],
    out_dir: Path,
    tmp_dir: Path,
    token: Optional[str],
    local_hf_dir: Optional[Path],
    parts: List[int],
    overwrite: bool = False,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: List[Path] = []
    total_matched = 0

    for part_idx in parts:
        archive_name = HF_TRAIN_ARCHIVES[part_idx]
        shard_name = f"train_{part_idx:02d}.tar"
        final_tar = out_dir / shard_name
        marker = out_dir / f".{shard_name}.done"

        if final_tar.is_file() and marker.is_file() and not overwrite:
            prev_cnt = int(marker.read_text(encoding="utf-8").strip().split("=")[-1])
            total_matched += prev_cnt
            print(f"[SKIP] {final_tar} already completed (count={prev_cnt:,}).")
            shard_paths.append(final_tar)
            continue

        archive_path, should_delete = fetch_hf_archive(
            archive_name, tmp_dir=tmp_dir, token=token, local_hf_dir=local_hf_dir
        )

        local_stage_tar = tmp_dir / f"{shard_name}.partial"
        matched_in_part: Set[str] = set()

        print(f"[PACK] Filtering {archive_name} -> {local_stage_tar} ...")
        with tarfile.open(archive_path, "r:*") as tf_in, tarfile.open(local_stage_tar, "w") as tf_out:
            for member in tqdm(tf_in, desc=f"Scanning {archive_name}"):
                if not member.isfile():
                    continue
                key = Path(member.name).name.lower()
                arcname = train_lookup.get(key)
                if arcname is None or arcname in matched_in_part:
                    continue
                fobj = tf_in.extractfile(member)
                if fobj is None:
                    continue
                write_bytes_to_tar(tf_out, arcname, fobj.read())
                matched_in_part.add(arcname)

        if should_delete and archive_path.is_file():
            archive_path.unlink()
            print(f"[CLEAN] Deleted temp archive {archive_path.name} to save disk space.")

        print(f"[SAVE] Copying {local_stage_tar.name} ({len(matched_in_part):,} imgs) -> {final_tar} ...")
        shutil.copy2(local_stage_tar, final_tar)
        local_stage_tar.unlink()
        marker.write_text(f"count={len(matched_in_part)}\n", encoding="utf-8")
        total_matched += len(matched_in_part)
        shard_paths.append(final_tar)
        print(f"[DONE] Saved {final_tar} ({final_tar.stat().st_size / 1e9:.2f} GB)")

    if sorted(parts) == [0, 1, 2, 3, 4]:
        expected = len(train_lookup)
        print(f"[TRAIN SUMMARY] Total matched across all 5 parts: {total_matched:,} / {expected:,}")
        if total_matched != expected:
            raise RuntimeError(
                f"Train count mismatch across 5 parts: got {total_matched:,}, expected {expected:,}."
            )
    return shard_paths


def update_sha256_metadata(splits_dir: Path, out_dir: Path) -> None:
    """Compute SHA256 for all present .tar shards and save updated dataset_sha256.json to out_dir/splits."""
    meta_src = splits_dir / "dataset_sha256.json"
    meta = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src.is_file() else {"tar_shards_sha256": {}}
    tar_meta = meta.setdefault("tar_shards_sha256", {})

    for tar_path in sorted(out_dir.glob("*.tar")):
        print(f"[SHA256] Hashing {tar_path.name} ...")
        tar_meta[tar_path.name] = {
            "size_bytes": tar_path.stat().st_size,
            "sha256": sha256_file(tar_path),
        }

    out_splits = out_dir / "splits"
    out_splits.mkdir(parents=True, exist_ok=True)
    for fn in ("classes.txt", "train_20pct.txt", "val_50k.txt"):
        src_file = splits_dir / fn
        if src_file.is_file():
            shutil.copy2(src_file, out_splits / fn)

    serialized = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    (out_splits / "dataset_sha256.json").write_text(serialized, encoding="utf-8")
    if meta_src.is_file():
        meta_src.write_text(serialized, encoding="utf-8")
    print(f"[META] Updated dataset_sha256.json in {out_splits} and {splits_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack locked ImageNet-1K 20% train + 50k val from HuggingFace directly to Google Drive .tar shards."
    )
    parser.add_argument(
        "--stage",
        choices=["val", "train", "all"],
        default="all",
        help="Run 'val' first (~6.3GB, fast sanity check), then 'train' (5 parts, resumable), or 'all'.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("splits"),
        help="Directory containing locked train_20pct.txt and val_50k.txt.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination folder for final .tar shards (e.g. /content/drive/MyDrive/imagenet1k_20pct_tar).",
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=Path("/content/hf_tmp"),
        help="Local fast SSD scratch directory for one-by-one archive processing.",
    )
    parser.add_argument(
        "--also-unpack-val",
        type=Path,
        default=None,
        help="Optional local directory (e.g. /content/imagenet_data) to also unpack val images for instant sanity check.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace Read Token (or set HF_TOKEN environment variable).",
    )
    parser.add_argument(
        "--train-parts",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Subset of HuggingFace train archive indices (0..4) to process.",
    )
    parser.add_argument(
        "--local-hf-dir",
        type=Path,
        default=None,
        help="Optional local directory containing train_images_*.tar.gz / val_images.tar.gz (for offline testing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-pack shards even if .done markers already exist in --out-dir.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip computing SHA256 digests after packing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = args.hf_token or os.environ.get("HF_TOKEN")

    if args.stage in ("val", "all"):
        val_lookup = load_manifest_lookup(args.splits_dir / "val_50k.txt")
        process_val(
            val_lookup=val_lookup,
            out_dir=args.out_dir,
            tmp_dir=args.tmp_dir,
            token=token,
            local_hf_dir=args.local_hf_dir,
            also_unpack_dir=args.also_unpack_val,
            overwrite=args.overwrite,
        )

    if args.stage in ("train", "all"):
        train_lookup = load_manifest_lookup(args.splits_dir / "train_20pct.txt")
        process_train_parts(
            train_lookup=train_lookup,
            out_dir=args.out_dir,
            tmp_dir=args.tmp_dir,
            token=token,
            local_hf_dir=args.local_hf_dir,
            parts=args.train_parts,
            overwrite=args.overwrite,
        )

    if not args.skip_sha256:
        update_sha256_metadata(splits_dir=args.splits_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
