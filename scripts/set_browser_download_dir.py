#!/usr/bin/env python
"""把 Chrome / Edge 的默认下载目录改到 E:\\imagenet1k_20pct_tar

用法:
    python set_browser_download_dir.py            # 执行修改（会先检测浏览器是否在运行）
    python set_browser_download_dir.py --check    # 只查看当前设置
    python set_browser_download_dir.py --force    # 强制修改（浏览器在跑也改，风险：会被覆盖）
    python set_browser_download_dir.py --restore  # 恢复到修改前的值

安全措施:
    - 修改前自动备份 Preferences 文件到同目录 Preferences.bak_日期
    - 默认检测浏览器是否在运行（查 lockfile 独占锁），在运行则拒绝执行
    - 只改动 download.default_directory 一个字段，其余原样保留
    - 修改后自动读回验证
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

TARGET = r"E:\imagenet1k_20pct_tar"

# 每个浏览器: (Preferences 路径, User Data 根目录, 进程名)
BROWSERS = {
    "Chrome": (
        Path(r"C:\Users\DELL\AppData\Local\Google\Chrome\User Data\Default\Preferences"),
        Path(r"C:\Users\DELL\AppData\Local\Google\Chrome\User Data"),
        "chrome.exe",
    ),
    "Edge": (
        Path(r"C:\Users\DELL\AppData\Local\Microsoft\Edge\User Data\Default\Preferences"),
        Path(r"C:\Users\DELL\AppData\Local\Microsoft\Edge\User Data"),
        "msedge.exe",
    ),
}


def is_running(user_data_dir: Path) -> bool:
    """浏览器运行时会对 User Data\\lockfile 持有独占锁，尝试打开即可判断。"""
    lock = user_data_dir / "lockfile"
    if not lock.exists():
        return False
    try:
        with lock.open("r+b"):
            return False
    except PermissionError:
        return True
    except OSError:
        return True


def load_json_lenient(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def get_current(data: dict) -> str:
    return data.get("download", {}).get("default_directory", "(未设置，跟随系统下载文件夹)")


def cmd_check() -> int:
    print(f"目标下载目录: {TARGET}")
    print(f"目标目录存在: {'是' if Path(TARGET).exists() else '否'}")
    print("-" * 62)
    for name, (pref, udd, exe) in BROWSERS.items():
        if not pref.exists():
            print(f"[{name}] 未安装或未使用过，跳过")
            continue
        running = "运行中" if is_running(udd) else "已退出"
        try:
            data = load_json_lenient(pref)
            print(f"[{name}] ({running}) 默认下载目录: {get_current(data)}")
        except Exception as e:
            print(f"[{name}] ({running}) 读取失败: {e}")
    return 0


def cmd_apply(restore: bool = False, force: bool = False) -> int:
    if not restore:
        Path(TARGET).mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    changed, blocked = 0, []

    for name, (pref, udd, exe) in BROWSERS.items():
        if not pref.exists():
            print(f"[{name}] 未安装或未使用过，跳过")
            continue

        if is_running(udd) and not force:
            print(f"[{name}] ⚠️ 浏览器正在运行，先跳过（运行中的浏览器会在退出时覆盖配置文件）")
            blocked.append((name, exe))
            continue

        try:
            data = load_json_lenient(pref)
        except Exception as e:
            print(f"[{name}] 解析失败，跳过: {e}")
            continue

        old = get_current(data)
        backup = pref.parent / f"Preferences.bak_{stamp}"
        shutil.copy2(pref, backup)

        if restore:
            candidates = sorted(pref.parent.glob("Preferences.bak_*"))
            if not candidates:
                print(f"[{name}] 找不到备份，跳过")
                continue
            src = load_json_lenient(candidates[-1])
            if "default_directory" in src.get("download", {}):
                new_val = src["download"]["default_directory"]
                data.setdefault("download", {})["default_directory"] = new_val
            else:
                data.setdefault("download", {}).pop("default_directory", None)
                new_val = "(未设置)"
        else:
            data.setdefault("download", {})["default_directory"] = TARGET
            data["download"]["directory_upgrade"] = True
            new_val = TARGET

        save_json(pref, data)

        # 读回验证
        verify = get_current(load_json_lenient(pref))
        mark = "OK" if verify == new_val else "失败"
        print(f"[{name}] {old}  ->  {new_val}   [{mark}]")
        print(f"         备份: {backup.name}")
        changed += 1

    print("-" * 62)
    if changed:
        print(f"已修改 {changed} 个浏览器，新下载的文件会直接存到 {TARGET}")
    if blocked:
        print()
        print("以下浏览器正在运行，请手动处理：")
        for name, exe in blocked:
            print(f"  - {name}: 完全退出后重跑本脚本（注意托盘图标也要退出）")
        return 2
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只查看，不修改")
    ap.add_argument("--restore", action="store_true", help="恢复到修改前")
    ap.add_argument("--force", action="store_true", help="浏览器在运行也强制修改")
    args = ap.parse_args()

    if args.check:
        return cmd_check()
    return cmd_apply(restore=args.restore, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
