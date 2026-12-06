#!/usr/bin/env python3
"""Unified controlled training script for ShuffleNetV2 ImageNet-1K experiments.

Features:
  - Single-factor controlled configuration via YAML (configs/*.yaml)
  - AMP fp16 mixed precision + CUDA channels_last + DataLoader prefetch optimization
  - Piecewise validation schedule (--val-freq / --val-last-n) to avoid redundant early val passes
  - Optional multi-GPU (Kaggle 2x T4 DataParallel) + full checkpoint resume (--resume)
  - Automatic Git commit hash, GPU name, training duration, and Top-1/Top-5 logging
    to records/experiment_log.csv and per-epoch history.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.dataset import build_datasets
from src.losses import ControlledClassificationLoss, build_teacher_model, mixup_batch
from src.models import build_shufflenetv2
from src.utils import (
    AverageMeter,
    append_experiment_log,
    count_parameters_m,
    get_git_commit,
    get_gpu_description,
    set_seed,
    topk_accuracy,
)


def make_grad_scaler(enabled: bool):
    """Cross-version PyTorch GradScaler helper."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int):
    """Linear warmup followed by cosine annealing."""
    if warmup_epochs <= 0 or warmup_epochs >= epochs:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-5
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: ControlledClassificationLoss,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool = False,
    mixup_alpha: float = 0.0,
    teacher: Optional[nn.Module] = None,
    epoch: int = 1,
    total_epochs: int = 60,
) -> Tuple[float, float, float]:
    model.train()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    pbar = tqdm(loader, desc=f"Epoch [{epoch}/{total_epochs}] Train", leave=False)
    for images, targets in pbar:
        if use_channels_last:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_alpha > 0.0:
            images, targets_a, targets_b, lam = mixup_batch(images, targets, mixup_alpha)
        else:
            targets_a, targets_b, lam = targets, None, 1.0

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            student_logits = model(images)
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
            loss = criterion(
                student_logits=student_logits,
                targets_a=targets_a,
                targets_b=targets_b,
                lam=lam,
                teacher_logits=teacher_logits,
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Report train accuracy against primary label targets_a
        acc1, acc5 = topk_accuracy(student_logits, targets_a, topk=(1, 5))
        bs = images.size(0)
        loss_meter.update(float(loss.item()), bs)
        top1_meter.update(acc1, bs)
        top5_meter.update(acc5, bs)
        pbar.set_postfix(loss=f"{loss_meter.avg:.3f}", top1=f"{top1_meter.avg:.2f}%")

    return loss_meter.avg, top1_meter.avg, top5_meter.avg


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    use_channels_last: bool = False,
    desc: str = "Val",
) -> Tuple[float, float, float]:
    model.eval()
    ce = nn.CrossEntropyLoss()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for images, targets in tqdm(loader, desc=desc, leave=False):
        if use_channels_last:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = ce(logits, targets)
        acc1, acc5 = topk_accuracy(logits, targets, topk=(1, 5))
        bs = images.size(0)
        loss_meter.update(float(loss.item()), bs)
        top1_meter.update(acc1, bs)
        top5_meter.update(acc5, bs)

    return loss_meter.avg, top1_meter.avg, top5_meter.avg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ShuffleNetV2 on ImageNet-1K with controlled YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config (e.g. configs/e0_baseline.yaml).")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root directory of unpacked ImageNet subset or Kaggle raw root.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for checkpoints and logs.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional dataset/splits/train_20pct.txt manifest.")
    parser.add_argument("--val-split-file", type=Path, default=None, help="Optional dataset/splits/val_50k.txt manifest.")
    parser.add_argument("--kaggle-raw", action="store_true", help="Read directly from Kaggle raw CLS-LOC layout.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last.pth checkpoint to resume training.")
    parser.add_argument("--multi-gpu", action="store_true", help="Use nn.DataParallel across all available GPUs (e.g. Kaggle 2x T4).")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="DataLoader prefetch_factor when num_workers > 0.")
    parser.add_argument("--val-freq", type=int, default=None, help="Validate every N epochs during early training (overrides config).")
    parser.add_argument("--val-last-n", type=int, default=None, help="Always validate every epoch in the final N epochs (overrides config).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed from config.")
    parser.add_argument("--log-csv", type=Path, default=Path("records/experiment_log.csv"), help="Experiment summary CSV path.")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP mixed precision.")
    parser.add_argument("--no-channels-last", action="store_true", help="Disable CUDA channels_last memory format optimization.")
    parser.add_argument("--skip-log", action="store_true", help="Do not append to records/experiment_log.csv (useful for dry runs).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg: Dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    exp_id: str = cfg["experiment"]["id"]
    member: str = cfg["experiment"].get("member", "TBD")
    display_name: str = cfg["experiment"]["name"]
    change_desc: str = cfg["experiment"]["change_description"]

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    loss_cfg = cfg.get("loss", {})
    aug_cfg = cfg.get("augmentation", {})
    kd_cfg = cfg.get("kd", {"enabled": False})

    epochs = args.epochs if args.epochs is not None else int(train_cfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg["batch_size"])
    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 42))
    img_size = int(train_cfg.get("img_size", 224))
    val_freq = args.val_freq if args.val_freq is not None else int(train_cfg.get("val_freq", 5))
    val_last_n = args.val_last_n if args.val_last_n is not None else int(train_cfg.get("val_last_n", 10))

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")
    use_channels_last = (not args.no_channels_last) and (device.type == "cuda")

    git_commit = get_git_commit(Path(__file__).resolve().parent)
    gpu_desc = get_gpu_description()

    run_dir = args.output_dir / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    # 记录「实际生效」的超参，而不是 YAML 里的原始值：
    # 命令行 --epochs/--batch-size/--seed/--val-freq/--val-last-n 会覆盖 YAML，
    # 若原样 dump cfg，config_used.yaml 就会与实际运行不符（E4a 曾因此误记 batch=256）。
    effective_cfg = copy.deepcopy(cfg)
    effective_cfg.setdefault("train", {})
    effective_cfg["train"].update({
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "img_size": img_size,
        "val_freq": val_freq,
        "val_last_n": val_last_n,
    })
    effective_cfg["runtime"] = {
        "amp": use_amp,
        "channels_last": use_channels_last,
        "num_workers": args.num_workers,
        "git_commit": git_commit,
    }
    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump(effective_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    print(f"=== Experiment {exp_id}: {display_name} ===")
    print(
        f"Device: {gpu_desc} | AMP: {use_amp} | channels_last: {use_channels_last} | "
        f"Epochs: {epochs} (val_freq={val_freq}, last_n={val_last_n}) | Seed: {seed} | Commit: {git_commit}"
    )
    if git_commit.endswith("-dirty"):
        print("[WARNING] Uncommitted git changes detected! Commit before formal runs for clean traceability.")

    train_ds, val_ds = build_datasets(
        data_dir=args.data_dir,
        img_size=img_size,
        train_split_file=args.split_file,
        val_split_file=args.val_split_file,
        kaggle_raw=args.kaggle_raw,
        color_jitter=float(aug_cfg.get("color_jitter", 0.0)),
        random_erasing=float(aug_cfg.get("random_erasing", 0.0)),
    )
    print(f"Dataset loaded: train={len(train_ds):,} images, val={len(val_ds):,} images (size={img_size})")

    loader_extra: Dict[str, Any] = {}
    if args.num_workers > 0:
        loader_extra["persistent_workers"] = True
        loader_extra["prefetch_factor"] = max(2, int(args.prefetch_factor))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        **loader_extra,
    )

    model = build_shufflenetv2(
        arch=model_cfg.get("arch", "shufflenet_v2_x1_0"),
        num_classes=int(model_cfg.get("num_classes", 1000)),
        pretrained=False,
        attention_type=model_cfg.get("attention_type", "none"),
        attention_stages=model_cfg.get("attention_stages", None),
        se_reduction=int(model_cfg.get("se_reduction", 8)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
    params_m = count_parameters_m(model)
    print(f"Model: {model_cfg.get('arch', 'shufflenet_v2_x1_0')} | attn={model_cfg.get('attention_type', 'none')} | Params={params_m:.3f}M")

    if use_channels_last:
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"Enabling DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    teacher: Optional[nn.Module] = None
    if bool(kd_cfg.get("enabled", False)):
        teacher_name = str(kd_cfg.get("teacher", "resnet50"))
        print(f"Loading frozen teacher model for KD: {teacher_name} (T={kd_cfg.get('temperature', 4.0)}, alpha={kd_cfg.get('alpha', 0.5)})")
        teacher = build_teacher_model(teacher_name=teacher_name, device=device)
        if use_channels_last:
            teacher = teacher.to(memory_format=torch.channels_last)
        if args.multi_gpu and torch.cuda.device_count() > 1:
            teacher = nn.DataParallel(teacher)

    criterion = ControlledClassificationLoss(
        label_smoothing=float(loss_cfg.get("label_smoothing", 0.0)),
        kd_enabled=bool(kd_cfg.get("enabled", False)),
        kd_temperature=float(kd_cfg.get("temperature", 4.0)),
        kd_alpha=float(kd_cfg.get("alpha", 0.5)),
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(train_cfg.get("lr", 0.2)),
        momentum=float(train_cfg.get("momentum", 0.9)),
        weight_decay=float(train_cfg.get("weight_decay", 4e-5)),
        nesterov=bool(train_cfg.get("nesterov", False)),
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        epochs=epochs,
        warmup_epochs=int(train_cfg.get("warmup_epochs", 3)),
    )
    scaler = make_grad_scaler(enabled=use_amp)

    start_epoch = 1
    best_top1 = 0.0
    best_top5 = 0.0
    best_epoch = 0
    prior_elapsed = 0.0

    if args.resume is not None and args.resume.is_file():
        print(f"Resuming checkpoint from {args.resume} ...")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_top1 = float(ckpt.get("best_top1", 0.0))
        best_top5 = float(ckpt.get("best_top5", 0.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        prior_elapsed = float(ckpt.get("elapsed_seconds", 0.0))
        print(f"Resumed at epoch {start_epoch}, best_top1={best_top1:.2f}% (epoch {best_epoch})")

    history_path = run_dir / "history.csv"
    write_header = not (history_path.is_file() and start_epoch > 1)
    if write_header:
        with history_path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "lr", "train_loss", "train_top1", "train_top5", "val_loss", "val_top1", "val_top5", "epoch_sec"]
            )

    mixup_alpha = float(aug_cfg.get("mixup_alpha", 0.0))
    session_start = time.time()

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_top1, train_top5 = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            use_channels_last=use_channels_last,
            mixup_alpha=mixup_alpha,
            teacher=teacher,
            epoch=epoch,
            total_epochs=epochs,
        )
        scheduler.step()

        should_eval = (
            epoch == 1
            or epoch == epochs
            or val_freq <= 1
            or (epoch % val_freq == 0)
            or (epoch > epochs - val_last_n)
        )

        val_loss: Optional[float] = None
        val_top1: Optional[float] = None
        val_top5: Optional[float] = None
        is_best = False

        if should_eval:
            val_loss, val_top1, val_top5 = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                use_amp=use_amp,
                use_channels_last=use_channels_last,
                desc=f"Epoch [{epoch}/{epochs}] Val",
            )
            is_best = val_top1 > best_top1
            if is_best:
                best_top1 = val_top1
                best_top5 = val_top5
                best_epoch = epoch

        ep_sec = time.time() - ep_t0
        total_elapsed = prior_elapsed + (time.time() - session_start)

        if should_eval and val_loss is not None and val_top1 is not None and val_top5 is not None:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lr={current_lr:.5f} | "
                f"train_loss={train_loss:.4f} top1={train_top1:.2f}% | "
                f"val_loss={val_loss:.4f} top1={val_top1:.2f}% top5={val_top5:.2f}% | "
                f"best={best_top1:.2f}% (ep {best_epoch}) | {ep_sec:.1f}s"
            )
            val_cols = [f"{val_loss:.5f}", f"{val_top1:.3f}", f"{val_top5:.3f}"]
        else:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lr={current_lr:.5f} | "
                f"train_loss={train_loss:.4f} top1={train_top1:.2f}% | "
                f"val=skipped | best={best_top1:.2f}% (ep {best_epoch}) | {ep_sec:.1f}s"
            )
            val_cols = ["", "", ""]

        with history_path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                f"{current_lr:.6f}",
                f"{train_loss:.5f}",
                f"{train_top1:.3f}",
                f"{train_top5:.3f}",
                *val_cols,
                f"{ep_sec:.1f}",
            ])

        state = {
            "epoch": epoch,
            "config": cfg,
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_top1": val_top1,
            "val_top5": val_top5,
            "best_top1": best_top1,
            "best_top5": best_top5,
            "best_epoch": best_epoch,
            "elapsed_seconds": total_elapsed,
            "git_commit": git_commit,
            "gpu": gpu_desc,
            "seed": seed,
            "params_m": params_m,
        }
        torch.save(state, run_dir / "last.pth")
        if is_best:
            torch.save(state, run_dir / "best.pth")

    final_elapsed = prior_elapsed + (time.time() - session_start)
    summary = {
        "experiment_id": exp_id,
        "member": member,
        "name": display_name,
        "change_description": change_desc,
        "seed": seed,
        "gpu": gpu_desc,
        "elapsed_seconds": round(final_elapsed, 1),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": epochs,
        "img_size": img_size,
        "params_m": round(params_m, 4),
        "best_epoch": best_epoch,
        "best_top1": round(best_top1, 3),
        "best_top5": round(best_top5, 3),
        "commit": git_commit,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not args.skip_log:
        append_experiment_log(
            args.log_csv,
            {
                "实验编号": exp_id,
                "负责成员": member,
                "模型/配置": display_name,
                "改动说明": change_desc,
                "随机种子": seed,
                "GPU": gpu_desc,
                "训练时长(秒)": f"{final_elapsed:.1f}",
                "训练样本数": len(train_ds),
                "轮数": epochs,
                "输入边长": img_size,
                "参数量(M)": f"{params_m:.3f}",
                "Top-1(%)": f"{best_top1:.3f}",
                "Top-5(%)": f"{best_top5:.3f}",
                "验证样本数": len(val_ds),
                "Commit": git_commit,
                "备注": f"best@epoch{best_epoch}",
            },
        )
        print(f"Appended experiment record to {args.log_csv}")

    print(f"Finished {exp_id}! Best Val Top-1: {best_top1:.3f}% | Top-5: {best_top5:.3f}% (epoch {best_epoch})")


if __name__ == "__main__":
    main()
