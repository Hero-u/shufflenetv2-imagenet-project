"""训练实时监控面板（默认 E4a，可用 --run-dir 指定其它实验）。

用法:
    python scripts/monitor_training.py
    python scripts/monitor_training.py --run-dir E:/outputs/E4b
    python scripts/monitor_training.py --interval 1
    python scripts/monitor_training.py --once        # 只打印一次，不刷新

数据来源:
    <run-dir>/history.csv   —— 已完成的 epoch 指标
    <run-dir>/console.log   —— 当前 epoch 的 tqdm 进度

按 Ctrl+C 退出。
"""
import argparse
import csv
import ctypes
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

RUN_DIR = Path("E:/outputs/E4a")
HISTORY = RUN_DIR / "history.csv"
CONSOLE = RUN_DIR / "console.log"

# Epoch [20/60] Train:  82%|████████▏ | 1643/2000 [16:16<03:26,  1.73it/s, loss=3.617, top1=38.43%]
RE_EPOCH = re.compile(r"Epoch \[(\d+)/(\d+)\]")
RE_PHASE = re.compile(r"Epoch \[\d+/\d+\] (Train|Val):")
RE_BAR = re.compile(
    r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<([\d:?]+),\s*([\d.]+)\s*(it/s|s/it)"
)
RE_LOSS = re.compile(r"loss=([\d.]+)")
RE_TOP1 = re.compile(r"top1=([\d.]+)%")


def enable_ansi() -> bool:
    try:
        k = ctypes.windll.kernel32
        k.SetConsoleMode(k.GetStdHandle(-11), 7)
        return True
    except Exception:
        return False


def read_history(run_dir: Path = RUN_DIR) -> list:
    history = run_dir / "history.csv"
    if not history.exists():
        return []
    try:
        with history.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def read_live(run_dir: Path = RUN_DIR) -> dict:
    """从 console.log 末尾解析当前 epoch 的进度。"""
    console = run_dir / "console.log"
    info = {"epoch": None, "total": None, "phase": None, "pct": None,
            "done": None, "all": None, "elapsed": None, "eta": None,
            "rate": None, "loss": None, "top1": None, "mtime": None,
            "resumed": None}
    if not console.exists():
        return info
    try:
        info["mtime"] = console.stat().st_mtime
        with console.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 20000))
            tail = f.read().decode("utf-8", errors="replace")
    except Exception:
        return info

    # 续训标记
    m = re.search(r"Resumed at epoch (\d+), best_top1=([\d.]+)%", tail)
    if m:
        info["resumed"] = (int(m.group(1)), float(m.group(2)))

    # 取最后一条 epoch 行
    epochs = RE_EPOCH.findall(tail)
    if epochs:
        info["epoch"], info["total"] = int(epochs[-1][0]), int(epochs[-1][1])

    phases = RE_PHASE.findall(tail)
    if phases:
        info["phase"] = phases[-1]

    bars = RE_BAR.findall(tail)
    if bars:
        pct, done, total, el, eta, rate, unit = bars[-1]
        info["pct"] = int(pct)
        info["done"] = int(done)
        info["all"] = int(total)
        info["elapsed"] = el
        info["eta"] = eta
        info["rate"] = f"{rate} {unit}"

    losses = RE_LOSS.findall(tail)
    if losses:
        info["loss"] = float(losses[-1])
    top1s = RE_TOP1.findall(tail)
    if top1s:
        info["top1"] = float(top1s[-1])
    return info


def bar(pct: float, width: int = 34) -> str:
    filled = int(round(width * pct / 100))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {pct:5.1f}%"


def fmt_secs(s: float) -> str:
    s = int(s)
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{sec:02d}s"


def fmt_ago(s: float) -> str:
    if s < 3:
        return "刚刚"
    if s < 60:
        return f"{int(s)} 秒前"
    if s < 3600:
        return f"{int(s/60)} 分钟前"
    return f"{int(s/3600)} 小时前"


def build_report(run_dir: Path = RUN_DIR, title: str | None = None) -> str:
    rows = read_history(run_dir)
    live = read_live(run_dir)
    now = time.time()

    lines = []
    W = 66
    lines.append("=" * W)
    lines.append(f"  {title or run_dir.name}   训练监控")
    lines.append("=" * W)

    # 状态判定
    stale = (now - live["mtime"]) if live["mtime"] else 9999
    if not CONSOLE.exists():
        state = "未启动"
    elif stale < 90:
        state = "运行中"
    elif stale < 600:
        state = "疑似停滞（日志超过 90 秒没更新）"
    else:
        state = "已停止"
    lines.append(f"  状态      : {state}    (日志更新于 {fmt_ago(stale)})")
    lines.append("")

    # 当前 epoch
    if live["epoch"]:
        lines.append(f"  当前轮次  : {live['epoch']} / {live['total']}")
        if live["phase"]:
            lines.append(f"  当前阶段  : {live['phase']}")
        if live["pct"] is not None:
            lines.append(f"  本轮进度  : {bar(live['pct'])}")
            extra = f"     {live['done']}/{live['all']} batch"
            if live["rate"]:
                extra += f"   {live['rate']}"
            lines.append(extra)
            if live["elapsed"]:
                lines.append(f"  已用/剩余 : {live['elapsed']} / {live['eta']}")
        if live["loss"] is not None:
            lines.append(f"  本轮 loss : {live['loss']:.4f}"
                         + (f"    train top1: {live['top1']:.2f}%" if live["top1"] else ""))
    lines.append("")

    # 已完成统计
    if rows:
        best = max((r for r in rows if r.get("val_top1")), key=lambda r: float(r["val_top1"]))
        total_sec = sum(float(r["epoch_sec"]) for r in rows if r.get("epoch_sec"))
        done_n = len(rows)
        avg = total_sec / done_n if done_n else 0
        lines.append(f"  已完成    : {done_n} 轮   平均 {avg/60:.1f} 分钟/轮")
        lines.append(f"  最佳验证  : Top-1 {float(best['val_top1']):.3f}%   "
                     f"Top-5 {float(best['val_top5']):.3f}%   (epoch {best['epoch']})")
        lines.append(f"  最近一轮  : loss {float(rows[-1]['train_loss']):.4f}   "
                     f"train top1 {float(rows[-1]['train_top1']):.2f}%")
        if live["total"]:
            remain = int(live["total"]) - done_n
            if remain > 0 and avg:
                eta_s = remain * avg
                finish = datetime.now() + timedelta(seconds=eta_s)
                lines.append(f"  剩余预计  : {remain} 轮 ≈ {fmt_secs(eta_s)}   "
                             f"完成时间 约 {finish:%m-%d %H:%M}")
    lines.append("")

    # 曲线
    if rows:
        lines.append("  最近 8 轮：")
        lines.append("   epoch  train_loss  train_top1    val_top1    val_top5")
        for r in rows[-8:]:
            v1 = f"{float(r['val_top1']):9.3f}%" if r.get("val_top1") else "        -"
            v5 = f"{float(r['val_top5']):9.3f}%" if r.get("val_top5") else "        -"
            lines.append(f"   {r['epoch']:>5}  {float(r['train_loss']):10.4f}  "
                         f"{float(r['train_top1']):9.2f}%  {v1}  {v5}")
    lines.append("")
    lines.append("=" * W)
    lines.append("  Ctrl+C 退出监控（不会影响训练）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--title", type=str, default=None)
    args = ap.parse_args()

    if args.once:
        print(build_report(args.run_dir, args.title))
        return 0

    use_ansi = enable_ansi()
    try:
        while True:
            text = build_report(args.run_dir, args.title)
            if use_ansi:
                sys.stdout.write("\033[H\033[J" + text + "\n")
            else:
                import os
                os.system("cls")
                sys.stdout.write(text + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已退出监控。训练仍在后台继续。")
        return 0


if __name__ == "__main__":
    sys.exit(main())
