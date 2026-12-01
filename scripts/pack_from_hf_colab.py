#!/usr/bin/env python3
"""Pack locked ImageNet-1K 20% train subset + full 50k val directly inside Google Colab
from HuggingFace `ILSVRC/imagenet-1k` into uncompressed `.tar` shards on Google Drive.

Key design guarantees:
  1. Reads the ALREADY LOCKED `dataset/splits/train_20pct.txt` (256,000 files) and
     `dataset/splits/val_50k.txt` (50,000 files) — never changes the split or sample set!
  2. Dynamically lists files in `ILSVRC/imagenet-1k` via `HfApi.list_repo_files()` so it
     never breaks on shard count / filename changes (supports current HuggingFace Parquet
     shards `validation-*.parquet` / `train-*.parquet`, plus legacy `.tar.gz` fallback).
  3. Downloads ONE ~500MB Parquet shard at a time, reads raw JPEG bytes directly via
     `pyarrow.parquet` (zero PIL decode/re-encode), filters ONLY images in the locked
     manifests, packs into uncompressed `.tar` shards saved to Google Drive, and deletes
     each temporary Parquet shard immediately (peak Colab local disk ~6GB!).
  4. Resumable per output `.tar` shard (`val.tar`, `train_00.tar` .. `train_04.tar`):
     if Colab disconnects mid-way, re-running automatically skips completed shards on Drive.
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
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq
from tqdm import tqdm

VAL_NAME_RE = re.compile(r"^(ILSVRC2012_val_\d{8})(?:_n\d{8})?$", re.IGNORECASE)
TRAIN_DUP_SYNSET_RE = re.compile(r"^(n\d{8}_\d+)_n\d{8}$", re.IGNORECASE)
TRAIN_REV_SYNSET_RE = re.compile(r"^(\d+)_(n\d{8})$", re.IGNORECASE)
TRAIN_NUM_ONLY_RE = re.compile(r"^(\d+)$")
HF_REPO_ID = "ILSVRC/imagenet-1k"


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
    """Build `{stem_lower: canonical_rel_path}` from a locked dataset/splits/*.txt manifest."""
    lookup: Dict[str, str] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path = line.split("\t")[0]
            stem = Path(rel_path).stem.lower()
            lookup[stem] = rel_path
    if not lookup:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return lookup


def load_classes(splits_dir: Path) -> List[str]:
    classes_path = splits_dir / "classes.txt"
    if not classes_path.is_file():
        return []
    return [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonicalize_val_stem(raw_name: str) -> str:
    """Normalize `ILSVRC2012_val_00000001_n01751748.JPEG` -> `ilsvrc2012_val_00000001`."""
    stem = Path(raw_name).stem
    m = VAL_NAME_RE.match(stem)
    if m:
        return m.group(1).lower()
    return stem.lower()


def canonicalize_train_stem(
    raw_name: str,
    label: Optional[int] = None,
    classes: Optional[Sequence[str]] = None,
) -> str:
    """Normalize HuggingFace ILSVRC/imagenet-1k train filenames to canonical `<wnid>_<id>`.

    Handles all known HF / ImageNet variants:
      - `n01440764_10027_n01440764.JPEG` -> `n01440764_10027`
      - `10027_n01440764.JPEG`           -> `n01440764_10027`
      - `n01440764/n01440764_10027.JPEG` -> `n01440764_10027`
      - `10027.JPEG` (with label=0)      -> `n01440764_10027`
    """
    stem = Path(raw_name).stem
    m = TRAIN_DUP_SYNSET_RE.match(stem)
    if m:
        return m.group(1).lower()
    m = TRAIN_REV_SYNSET_RE.match(stem)
    if m:
        return f"{m.group(2)}_{m.group(1)}".lower()
    if label is not None and classes and 0 <= label < len(classes):
        m = TRAIN_NUM_ONLY_RE.match(stem)
        if m:
            return f"{classes[label]}_{m.group(1)}".lower()
    return stem.lower()


def _read_done_count(marker: Path) -> int:
    try:
        text = marker.read_text(encoding="utf-8").strip()
        for part in text.splitlines():
            if part.startswith("count="):
                return int(part.split("=", 1)[1])
    except Exception:
        return 0
    return 0


def write_bytes_to_tar(tf_out: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf_out.addfile(info, io.BytesIO(data))


def _unpack_single_tar(tar_path: Path, out_dir: Path) -> None:
    print(f"[UNPACK] Extracting {tar_path.name} -> {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        try:
            tf.extractall(path=out_dir, filter="data")
        except TypeError:
            tf.extractall(path=out_dir)


def discover_repo_files(
    split_prefix: str,
    token: Optional[str],
    local_hf_dir: Optional[Path],
) -> Tuple[str, List[str]]:
    """Dynamically discover Parquet shards (preferred) or legacy .tar.gz archives for a split."""
    if local_hf_dir is not None:
        all_files = sorted(
            str(p.relative_to(local_hf_dir)).replace("\\", "/")
            for p in local_hf_dir.rglob("*")
            if p.is_file()
        )
    else:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        all_files = sorted(api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset"))

    # 1. Prefer Parquet shards (e.g. data/validation-00000-of-00014.parquet, data/train-00000-of-00294.parquet)
    parquet_prefixes = (f"{split_prefix}-", f"{split_prefix}_")
    if split_prefix == "val":
        parquet_prefixes = ("validation-", "validation_", "val-", "val_")

    parquets = [
        f for f in all_files
        if f.endswith(".parquet") and Path(f).name.startswith(parquet_prefixes)
    ]
    if parquets:
        return "parquet", parquets

    # 2. Fallback: legacy raw tar.gz archives
    tar_prefixes = ("val_images", "val.") if split_prefix == "val" else ("train_images_",)
    tars = [
        f for f in all_files
        if f.endswith(".tar.gz") and Path(f).name.startswith(tar_prefixes)
    ]
    if tars:
        return "tar", tars

    sample_listing = all_files[:20]
    raise RuntimeError(
        f"No matching Parquet or tar.gz files found for split='{split_prefix}' in {HF_REPO_ID}. "
        f"First repo entries: {sample_listing}"
    )


def fetch_repo_file(
    repo_relpath: str,
    tmp_dir: Path,
    token: Optional[str],
    local_hf_dir: Optional[Path],
) -> Tuple[Path, bool]:
    """Download one remote file into tmp_dir (or resolve locally) and return `(path, should_delete)`."""
    if local_hf_dir is not None:
        p = local_hf_dir / repo_relpath
        if not p.is_file():
            raise FileNotFoundError(f"Local HF file not found: {p}")
        return p, False

    from huggingface_hub import hf_hub_download

    tmp_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=repo_relpath,
        repo_type="dataset",
        local_dir=str(tmp_dir),
        token=token,
    )
    return Path(downloaded), True


def iter_parquet_samples(parquet_path: Path) -> Iterator[Tuple[Optional[str], bytes, Optional[int]]]:
    """Stream `(image_path, image_bytes, label)` from a HuggingFace ImageNet Parquet shard."""
    pf = pq.ParquetFile(parquet_path)
    cols = [c for c in ("image", "label") if c in pf.schema_arrow.names]
    if "image" not in cols:
        raise ValueError(f"Parquet file {parquet_path} missing 'image' column: {pf.schema_arrow.names}")

    for batch in pf.iter_batches(batch_size=512, columns=cols):
        img_col = batch.column("image").to_pylist()
        lbl_col = batch.column("label").to_pylist() if "label" in cols else [None] * len(img_col)
        for img_entry, lbl in zip(img_col, lbl_col):
            if not isinstance(img_entry, dict):
                continue
            raw_bytes = img_entry.get("bytes")
            raw_path = img_entry.get("path")
            if raw_bytes is None:
                continue
            yield raw_path, raw_bytes, (int(lbl) if lbl is not None else None)


def iter_tar_samples(tar_path: Path) -> Iterator[Tuple[Optional[str], bytes, Optional[int]]]:
    """Stream `(member_name, raw_bytes, None)` from a legacy .tar.gz archive."""
    with tarfile.open(tar_path, "r:*") as tf_in:
        for member in tf_in:
            if not member.isfile():
                continue
            fobj = tf_in.extractfile(member)
            if fobj is None:
                continue
            yield member.name, fobj.read(), None


def iter_source_samples(fmt: str, file_path: Path) -> Iterator[Tuple[Optional[str], bytes, Optional[int]]]:
    if fmt == "parquet":
        return iter_parquet_samples(file_path)
    return iter_tar_samples(file_path)


def split_into_groups(items: Sequence[str], num_groups: int) -> List[List[str]]:
    """Partition `items` into `num_groups` contiguous, roughly equal buckets."""
    n = len(items)
    num_groups = max(1, min(num_groups, n))
    groups: List[List[str]] = []
    base = n // num_groups
    rem = n % num_groups
    start = 0
    for i in range(num_groups):
        size = base + (1 if i < rem else 0)
        groups.append(list(items[start : start + size]))
        start += size
    return groups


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

    if (
        final_tar.is_file()
        and marker.is_file()
        and not overwrite
        and _read_done_count(marker) > 0
        and final_tar.stat().st_size > 10240
    ):
        print(f"[SKIP] {final_tar} already completed ({marker.name} found, count={_read_done_count(marker):,}).")
        if also_unpack_dir is not None:
            _unpack_single_tar(final_tar, also_unpack_dir)
        return final_tar

    if marker.is_file():
        marker.unlink()

    fmt, remote_files = discover_repo_files("val", token=token, local_hf_dir=local_hf_dir)
    print(f"[HF] Discovered {len(remote_files)} validation {fmt} file(s) in {HF_REPO_ID}.")

    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_stage_tar = tmp_dir / "val.tar.partial"
    matched: Set[str] = set()
    sample_paths_seen: List[str] = []

    with tarfile.open(local_stage_tar, "w") as tf_out:
        for repo_file in tqdm(remote_files, desc=f"Processing val ({fmt})"):
            local_file, should_delete = fetch_repo_file(
                repo_file, tmp_dir=tmp_dir, token=token, local_hf_dir=local_hf_dir
            )
            try:
                for raw_path, raw_bytes, _lbl in iter_source_samples(fmt, local_file):
                    if raw_path and len(sample_paths_seen) < 3:
                        sample_paths_seen.append(raw_path)
                    if not raw_path:
                        continue
                    key = canonicalize_val_stem(raw_path)
                    arcname = val_lookup.get(key)
                    if arcname is None or arcname in matched:
                        continue
                    write_bytes_to_tar(tf_out, arcname, raw_bytes)
                    if also_unpack_dir is not None:
                        dst = also_unpack_dir / arcname
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(raw_bytes)
                    matched.add(arcname)
            finally:
                if should_delete and local_file.is_file():
                    local_file.unlink()

    expected = len(val_lookup)
    print(f"[VAL] Sample raw paths from HF: {sample_paths_seen}")
    print(f"[VAL] Matched {len(matched):,} / {expected:,} images.")
    if len(matched) != expected:
        if local_stage_tar.is_file():
            local_stage_tar.unlink()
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


def process_train_parts(
    train_lookup: Dict[str, str],
    out_dir: Path,
    tmp_dir: Path,
    token: Optional[str],
    local_hf_dir: Optional[Path],
    num_output_shards: int,
    parts: Optional[List[int]],
    classes: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fmt, remote_files = discover_repo_files("train", token=token, local_hf_dir=local_hf_dir)
    groups = split_into_groups(remote_files, num_output_shards)
    selected_parts = list(range(len(groups))) if parts is None else [p for p in parts if 0 <= p < len(groups)]

    print(
        f"[HF] Discovered {len(remote_files)} train {fmt} file(s) -> grouped into {len(groups)} output .tar shards."
    )

    shard_paths: List[Path] = []
    total_matched = 0

    for part_idx in selected_parts:
        group_files = groups[part_idx]
        shard_name = f"train_{part_idx:02d}.tar"
        final_tar = out_dir / shard_name
        marker = out_dir / f".{shard_name}.done"

        prev_cnt = _read_done_count(marker) if marker.is_file() else 0
        if (
            final_tar.is_file()
            and marker.is_file()
            and not overwrite
            and prev_cnt > 0
            and final_tar.stat().st_size > 10240
        ):
            total_matched += prev_cnt
            print(f"[SKIP] {final_tar} already completed (count={prev_cnt:,}).")
            shard_paths.append(final_tar)
            continue

        if marker.is_file():
            size_b = final_tar.stat().st_size if final_tar.is_file() else 0
            print(
                f"[REBUILD] Existing {shard_name} is invalid/empty (count={prev_cnt}, size={size_b:,} B); "
                f"removing stale marker and rebuilding..."
            )
            marker.unlink()

        local_stage_tar = tmp_dir / f"{shard_name}.partial"
        matched_in_part: Set[str] = set()
        sample_paths_seen: List[str] = []
        rows_seen = 0
        none_path_rows = 0
        fail_fast_after = min(3, len(group_files))

        print(f"[PACK] Building {shard_name} from {len(group_files)} {fmt} shard(s) ...")
        with tarfile.open(local_stage_tar, "w") as tf_out:
            for file_idx, repo_file in enumerate(tqdm(group_files, desc=f"Shard {shard_name}"), start=1):
                local_file, should_delete = fetch_repo_file(
                    repo_file, tmp_dir=tmp_dir, token=token, local_hf_dir=local_hf_dir
                )
                try:
                    for raw_path, raw_bytes, lbl in iter_source_samples(fmt, local_file):
                        rows_seen += 1
                        if not raw_path:
                            none_path_rows += 1
                            continue
                        if len(sample_paths_seen) < 5:
                            sample_paths_seen.append(raw_path)
                        key = canonicalize_train_stem(raw_path, label=lbl, classes=classes)
                        arcname = train_lookup.get(key)
                        if arcname is None or arcname in matched_in_part:
                            continue
                        write_bytes_to_tar(tf_out, arcname, raw_bytes)
                        matched_in_part.add(arcname)
                finally:
                    if should_delete and local_file.is_file():
                        local_file.unlink()

                if file_idx == 1 and sample_paths_seen:
                    norm_samples = [canonicalize_train_stem(p, classes=classes) for p in sample_paths_seen[:3]]
                    print(
                        f"[INFO] {shard_name} first-file check: matched={len(matched_in_part):,} | "
                        f"raw={sample_paths_seen[:3]} -> norm={norm_samples}"
                    )

                if file_idx == fail_fast_after and len(matched_in_part) == 0 and rows_seen > 0:
                    tf_out.close()
                    if local_stage_tar.is_file():
                        local_stage_tar.unlink()
                    raise RuntimeError(
                        f"Fail-fast: 0 train images matched after scanning {file_idx} {fmt} file(s) "
                        f"({rows_seen:,} rows, {none_path_rows:,} missing-path rows). "
                        f"Sample raw paths: {sample_paths_seen}. "
                        f"Check filename normalization against dataset/splits/train_20pct.txt."
                    )

        if len(matched_in_part) == 0:
            if local_stage_tar.is_file():
                local_stage_tar.unlink()
            raise RuntimeError(
                f"Refusing to save empty {shard_name} (0 matched images). Sample raw paths: {sample_paths_seen}"
            )

        print(f"[SAVE] Copying {local_stage_tar.name} ({len(matched_in_part):,} imgs) -> {final_tar} ...")
        shutil.copy2(local_stage_tar, final_tar)
        local_stage_tar.unlink()
        marker.write_text(f"count={len(matched_in_part)}\n", encoding="utf-8")
        total_matched += len(matched_in_part)
        shard_paths.append(final_tar)
        print(f"[DONE] Saved {final_tar} ({final_tar.stat().st_size / 1e9:.2f} GB)")

    if sorted(selected_parts) == list(range(len(groups))):
        expected = len(train_lookup)
        print(f"[TRAIN SUMMARY] Total matched across all {len(groups)} shards: {total_matched:,} / {expected:,}")
        if total_matched != expected:
            raise RuntimeError(
                f"Train count mismatch across all shards: got {total_matched:,}, expected {expected:,}."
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
        help="Run 'val' first (~6.3GB, fast sanity check), then 'train' (5 resumable output shards), or 'all'.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("dataset/splits"),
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
        help="Local fast SSD scratch directory for one-by-one Parquet shard processing.",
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
        "--num-train-shards",
        type=int,
        default=5,
        help="Number of output train_XX.tar shards to write to --out-dir (default: 5, ~5.4GB each).",
    )
    parser.add_argument(
        "--train-parts",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of output shard indices (0..num_train_shards-1) to build.",
    )
    parser.add_argument(
        "--local-hf-dir",
        type=Path,
        default=None,
        help="Optional local directory containing Parquet or .tar.gz files (for offline testing).",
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
        classes = load_classes(args.splits_dir)
        process_train_parts(
            train_lookup=train_lookup,
            out_dir=args.out_dir,
            tmp_dir=args.tmp_dir,
            token=token,
            local_hf_dir=args.local_hf_dir,
            num_output_shards=args.num_train_shards,
            parts=args.train_parts,
            classes=classes,
            overwrite=args.overwrite,
        )

    if not args.skip_sha256:
        update_sha256_metadata(splits_dir=args.splits_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
