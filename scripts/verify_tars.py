#!/usr/bin/env python
"""校验 ImageNet-20% 数据集 tar 分片：先比大小，再比 SHA256。

用法:
    python scripts/verify_tars.py --dir E:/imagenet1k_20pct_tar
    python scripts/verify_tars.py --dir E:/imagenet1k_20pct_tar --quick   # 只比大小，跳过 SHA256

退出码: 0 = 全部通过；1 = 有缺失或不匹配
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

MANIFEST_NAME = "splits/dataset_sha256.json"


def sha256_of(path: Path, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def human(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="E:/imagenet1k_20pct_tar", help="数据集根目录")
    ap.add_argument("--quick", action="store_true", help="只校验大小，不计算 SHA256")
    args = ap.parse_args()

    root = Path(args.dir)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        print(f"[错误] 找不到清单文件: {manifest_path}")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest["tar_shards_sha256"]

    ok, bad, missing = [], [], []

    print(f"数据目录: {root}")
    print(f"清单文件: {manifest_path}")
    print("-" * 72)

    for name, meta in shards.items():
        path = root / name
        expect_size = meta["size_bytes"]
        expect_sha = meta["sha256"]

        if not path.exists():
            print(f"[缺失] {name:14s}  应有 {human(expect_size)}")
            missing.append(name)
            continue

        actual_size = path.stat().st_size
        if actual_size != expect_size:
            print(f"[大小不符] {name:14s}  实际 {human(actual_size)} / 应有 {human(expect_size)}")
            bad.append(name)
            continue

        if args.quick:
            print(f"[大小OK] {name:14s}  {human(actual_size)}  (已跳过 SHA256)")
            ok.append(name)
            continue

        print(f"[校验中] {name:14s}  {human(actual_size)}  ...", end="", flush=True)
        actual_sha = sha256_of(path)
        if actual_sha == expect_sha:
            print(" SHA256 OK")
            ok.append(name)
        else:
            print(f" SHA256 不符")
            print(f"         实际: {actual_sha}")
            print(f"         应有: {expect_sha}")
            bad.append(name)

    print("-" * 72)
    print(f"通过 {len(ok)} / 共 {len(shards)}")
    if missing:
        print(f"缺失: {', '.join(missing)}")
    if bad:
        print(f"有问题: {', '.join(bad)}")

    if not missing and not bad:
        print("\n全部校验通过，可以解压。")
        return 0
    print("\n尚未全部通过，暂不解压。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
