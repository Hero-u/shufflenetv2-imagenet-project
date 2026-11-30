"""Shared utilities: seeding, Git commit capture, metrics, and experiment CSV logging."""

from __future__ import annotations

import csv
import os
import random
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


EXPERIMENT_CSV_HEADERS: List[str] = [
    "实验编号",
    "负责成员",
    "模型/配置",
    "改动说明",
    "随机种子",
    "GPU",
    "训练时长(秒)",
    "训练样本数",
    "轮数",
    "输入边长",
    "参数量(M)",
    "Top-1(%)",
    "Top-5(%)",
    "验证样本数",
    "Commit",
    "备注",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Fast cuDNN kernels for standard ImageNet training
    torch.backends.cudnn.benchmark = True


def get_git_commit(repo_dir: Path | None = None) -> str:
    """Return current Git commit hash (appends '-dirty' if working tree has uncommitted changes)."""
    cwd = str(repo_dir) if repo_dir is not None else os.getcwd()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{commit}-dirty" if status else commit
    except Exception:
        return "NO_GIT_REPO"


def get_gpu_description() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0)
    return f"{count}x {name}" if count > 1 else name


def count_parameters_m(model: nn.Module) -> float:
    """Return total trainable parameters in millions."""
    raw = model.module if hasattr(model, "module") else model
    return sum(p.numel() for p in raw.parameters() if p.requires_grad) / 1e6


def topk_accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    topk: Sequence[int] = (1, 5),
) -> Tuple[float, ...]:
    """Compute top-k classification accuracies (%) over a batch."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res: List[float] = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(float(correct_k.mul_(100.0 / batch_size).item()))
        return tuple(res)


class AverageMeter:
    """Tracks running mean of scalar metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def append_experiment_log(csv_path: Path, row: Dict[str, object]) -> None:
    """Append a standardized experiment record row to records/experiment_log.csv."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file() and csv_path.stat().st_size > 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_CSV_HEADERS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in EXPERIMENT_CSV_HEADERS})
