#!/usr/bin/env python
"""把 ImageNet-20% 数据集 tar 分片解压到 unpacked/ 目录。

用法:
    python scripts/unpack_tars.py --dir E:/imagenet1k_20pct_tar
    python scripts/unpack_tars.py --dir E:/imagenet1k_20pct_tar --only val     # 只解 val
    python scripts/unpack_tars.py --dir E:/imagenet1k_20pct_tar --verify        # 解压后清点

特性:
    - 每个 tar 解压前先确认大小与清单一致
    - 已解压完成的标记文件（.unpacked_<name>）避免重复解压
    - 解压后统计类别数与图片数，与 splits 清单核对
"""
import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

MANIFEST = "splits/dataset_sha256.json"


def human(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def count_images(root: Path) -> int:
    return sum(1 for p in root.rglob("*.JPEG"))


def count_classes(root: Path) -> int:
    return sum(1 for p in root.iterdir() if p.is_dir()) if root.exists() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="E:/imagenet1k_20pct_tar")
    ap.add_argument("--only", nargs="*", help="只处理指定的分片名，如 val train_00")
    ap.add_argument("--verify", action="store_true", help="只做解压结果清点，不解压")
    ap.add_argument("--clean-tars", action="store_true", help="解压并校验通过后删除 tar（释放空间）")
    args = ap.parse_args()

    root = Path(args.dir)
    unpacked = root / "unpacked"
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    shards = manifest["tar_shards_sha256"]

    names = list(shards.keys())
    if args.only:
        names = [n for n in names if any(n.startswith(o) for o in args.only)]

    if not args.verify:
        unpacked.mkdir(parents=True, exist_ok=True)
        for name in names:
            tar_path = root / name
            marker = root / f".unpacked_{name}"
            if marker.exists():
                print(f"[跳过] {name} 已解压（标记文件存在）")
                continue
            if not tar_path.exists():
                print(f"[缺失] {name}")
                continue
            expect = shards[name]["size_bytes"]
            actual = tar_path.stat().st_size
            if actual != expect:
                print(f"[大小不符] {name} {human(actual)} != {human(expect)}，跳过")
                continue
            print(f"[解压] {name} ({human(actual)}) ...", end="", flush=True)
            try:
                with tarfile.open(tar_path, "r") as tf:
                    tf.extractall(unpacked)
            except Exception as e:
                print(f" 失败: {e}")
                continue
            marker.write_text("ok\n", encoding="utf-8")
            print(" 完成")

    print("-" * 62)
    print("解压结果清点：")
    ok = True
    for sub, expect_classes, expect_imgs in [
        ("train", 1000, manifest["num_train"]),
        ("val", 1000, manifest["num_val"]),
    ]:
        d = unpacked / sub
        if not d.exists():
            print(f"  {sub}: 目录不存在")
            ok = False
            continue
        c = count_classes(d)
        n = count_images(d)
        flag = "OK" if (c == expect_classes and n == expect_imgs) else "不符"
        print(f"  {sub}: {c} 类 / {n} 张   [期望 {expect_classes} 类 / {expect_imgs} 张] {flag}")
        if flag != "OK":
            ok = False

    if args.clean_tars and ok:
        freed = 0
        for name in names:
            p = root / name
            if p.exists():
                freed += p.stat().st_size
                p.unlink()
        print(f"\n已删除 {len(names)} 个 tar，释放 {human(freed)}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
