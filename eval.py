#!/usr/bin/env python3
"""Unified evaluation script for:
  1. Official torchvision pretrained sanity check (--official-sanity-check)
     to verify 50,000-image ImageNet-1K val labels & preprocessing (~69.36% Top-1).
  2. Independent cross-member verification of any trained checkpoint (--ckpt).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from tqdm import tqdm
import yaml

from src.dataset import build_val_loader
from src.models import build_shufflenetv2
from src.utils import AverageMeter, count_parameters_m, get_git_commit, get_gpu_description, topk_accuracy


@torch.no_grad()
def run_eval(
    model: nn.Module,
    val_loader,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, float]:
    model.eval()
    ce = nn.CrossEntropyLoss()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    t0 = time.time()
    for images, targets in tqdm(val_loader, desc="Evaluating on ImageNet-1K Val"):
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

    elapsed = time.time() - t0
    return {
        "val_loss": round(loss_meter.avg, 5),
        "top1": round(top1_meter.avg, 3),
        "top5": round(top5_meter.avg, 3),
        "num_samples": len(val_loader.dataset),
        "eval_seconds": round(elapsed, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ShuffleNetV2 on full ImageNet-1K validation set.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root directory containing val/ or Kaggle raw root.")
    parser.add_argument("--val-split-file", type=Path, default=None, help="Optional dataset/splits/val_50k.txt manifest.")
    parser.add_argument("--kaggle-raw", action="store_true", help="Read val directly from Kaggle CLS-LOC flat layout.")
    parser.add_argument("--official-sanity-check", action="store_true", help="Evaluate official torchvision pretrained ShuffleNetV2 x1.0.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to trained checkpoint (best.pth / last.pth).")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config (auto-loaded from ckpt if omitted).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save evaluation report JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")

    if not args.official_sanity_check and args.ckpt is None:
        raise ValueError("Provide either --official-sanity-check or --ckpt <path/to/best.pth>.")

    img_size = 224
    metadata: Dict[str, Any] = {
        "gpu": get_gpu_description(),
        "eval_git_commit": get_git_commit(Path(__file__).resolve().parent),
    }

    if args.official_sanity_check:
        print("=== Official Pretrained Sanity Check (torchvision ShuffleNetV2 x1.0) ===")
        print("Expected reference on full 50,000 ImageNet-1K val: Top-1 ~69.36%, Top-5 ~88.32%")
        model = build_shufflenetv2(arch="shufflenet_v2_x1_0", pretrained=True)
        metadata["mode"] = "official_sanity_check"
    else:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if args.config is not None:
            cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        elif "config" in ckpt:
            cfg = ckpt["config"]
        else:
            raise ValueError("Checkpoint has no embedded config; please specify --config <yaml>.")

        model_cfg = cfg["model"]
        img_size = int(cfg.get("train", {}).get("img_size", 224))
        model = build_shufflenetv2(
            arch=model_cfg.get("arch", "shufflenet_v2_x1_0"),
            num_classes=int(model_cfg.get("num_classes", 1000)),
            pretrained=False,
            attention_type=model_cfg.get("attention_type", "none"),
            attention_stages=model_cfg.get("attention_stages", None),
            se_reduction=int(model_cfg.get("se_reduction", 8)),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        metadata.update({
            "mode": "checkpoint_eval",
            "ckpt_path": str(args.ckpt),
            "experiment_id": cfg.get("experiment", {}).get("id", "unknown"),
            "train_git_commit": ckpt.get("git_commit", "unknown"),
            "ckpt_epoch": ckpt.get("epoch", "unknown"),
            "ckpt_reported_top1": ckpt.get("best_top1", None),
        })

    params_m = count_parameters_m(model)
    model = model.to(device)

    val_loader = build_val_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=img_size,
        val_split_file=args.val_split_file,
        kaggle_raw=args.kaggle_raw,
    )

    metrics = run_eval(model=model, val_loader=val_loader, device=device, use_amp=use_amp)
    report = {
        **metadata,
        "params_m": round(params_m, 4),
        **metrics,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved evaluation report to {args.save_json}")


if __name__ == "__main__":
    main()
