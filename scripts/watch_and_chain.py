"""等待 E4b 训练结束后，自动接着跑 E0b（batch=128 的受控基线）。

为什么需要它
------------
E4a/E4b 受 6GB 显存限制使用 batch=128，而 E0 用的是 batch=256。
为了让「Label Smoothing / Dropout 是否有效」这个结论只受一个变量影响，
需要一条同样 batch=128 的基线 E0b。

用法
----
    python scripts/watch_and_chain.py                 # 守护模式，等 E4b 完成后自动跑 E0b
    python scripts/watch_and_chain.py --status        # 只打印当前状态，不做任何事
    python scripts/watch_and_chain.py --start-now     # 不等了，立刻跑 E0b

判定逻辑
--------
- E4b 完成 = 出现 E:/outputs/E4b/summary.json
- E4b 疑似中断 = console.log 超过 45 分钟没更新且无 summary.json
  → 此时**不会**自动接 E0b（避免在错误前提下继续），只写日志并退出
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = Path("E:/outputs")
PREV = OUTPUTS / "E4b"
NEXT = OUTPUTS / "E0b"

PYTHON = Path("E:/venvs/shufflenet/Scripts/python.exe")
LOG = REPO / "records" / "chain_e0b.log"

DATA_DIR = "E:/imagenet1k_20pct_tar/unpacked"
TRAIN_SPLIT = "dataset/splits/train_20pct.txt"
VAL_SPLIT = "dataset/splits/val_50k.txt"
CONFIG = "configs/e0b_baseline_b128.yaml"

STALE_SECONDS = 45 * 60
MAX_WAIT_HOURS = 30


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def prev_summary() -> dict | None:
    p = PREV / "summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def prev_stale_seconds() -> float:
    p = PREV / "console.log"
    if not p.exists():
        return 1e9
    return time.time() - p.stat().st_mtime


def print_status() -> None:
    print("=== 链条状态 ===")
    s = prev_summary()
    if s:
        print(f"E4b 已完成：Top-1 {s.get('best_top1')}%  Top-5 {s.get('best_top5')}%  (epoch {s.get('best_epoch')})")
    else:
        print(f"E4b 未完成，console.log 更新于 {prev_stale_seconds()/60:.1f} 分钟前")
    if (NEXT / "summary.json").exists():
        s2 = json.loads((NEXT / "summary.json").read_text(encoding="utf-8"))
        print(f"E0b 已完成：Top-1 {s2.get('best_top1')}%  Top-5 {s2.get('best_top5')}%")
    elif (NEXT / "console.log").exists():
        print("E0b 已在运行或中断，见 E:/outputs/E0b/console.log")
    else:
        print("E0b 尚未开始")


def start_e0b() -> int:
    if (NEXT / "summary.json").exists():
        log("E0b 已经跑完过，跳过（如需重跑请先删除 E:/outputs/E0b）")
        return 0
    cmd = [
        str(PYTHON), "scripts/run_with_log.py", str(NEXT / "console.log"),
        str(PYTHON), "train.py",
        "--config", CONFIG,
        "--data-dir", DATA_DIR,
        "--split-file", TRAIN_SPLIT,
        "--val-split-file", VAL_SPLIT,
        "--output-dir", str(OUTPUTS),
        "--batch-size", "128",
        "--num-workers", "4",
    ]
    log("启动 E0b：" + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(REPO))
    log(f"E0b 结束，退出码 {rc}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--start-now", action="store_true")
    ap.add_argument("--interval", type=float, default=60.0)
    args = ap.parse_args()

    if args.status:
        print_status()
        return 0

    if args.start_now:
        log("按 --start-now 立即启动 E0b")
        return start_e0b()

    log("守护启动：等待 E4b 完成（每 %.0f 秒检查一次）" % args.interval)
    deadline = time.time() + MAX_WAIT_HOURS * 3600

    while True:
        if prev_summary() is not None:
            s = prev_summary() or {}
            log(f"E4b 已完成：Top-1 {s.get('best_top1')}%  Top-5 {s.get('best_top5')}%")
            time.sleep(20)
            return start_e0b()

        stale = prev_stale_seconds()
        if stale > STALE_SECONDS:
            log(f"E4b 的 console.log 已 {stale/60:.0f} 分钟未更新且无 summary.json，"
                f"判定为中断。为避免在错误前提下继续，**不自动启动 E0b**。")
            log("请检查 E:/outputs/E4b/console.log 末尾，修复后手动运行 run_e0b.cmd 或 --start-now")
            return 2

        if time.time() > deadline:
            log(f"等待超过 {MAX_WAIT_HOURS} 小时，放弃")
            return 3

        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
