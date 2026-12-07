"""Controlled loss functions & knowledge distillation helpers.

Covers:
  - Baseline: Standard CrossEntropyLoss
  - Member B (Direction B): Mixup
  - Member C (Direction C): Logits Knowledge Distillation (frozen pretrained ResNet-50 teacher)
  - Member D (Direction D): Label Smoothing
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply Mixup (Zhang et al., ICLR 2018) to a mini-batch."""
    if alpha <= 0.0:
        return images, targets, targets, 1.0
    lam = float(np.random.beta(alpha, alpha))
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)
    mixed_x = lam * images + (1.0 - lam) * images[index]
    y_a, y_b = targets, targets[index]
    return mixed_x, y_a, y_b, lam


def build_teacher_model(teacher_name: str = "resnet50", device: torch.device = torch.device("cpu")) -> nn.Module:
    """Load strictly frozen official torchvision teacher for training-time logits KD.

    Note: The teacher is NEVER evaluated or tuned on the validation set; during KD it only
    produces soft logits on the exact same 20% ImageNet-1K training images seen by the student.
    """
    if teacher_name == "resnet50":
        teacher = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
    elif teacher_name == "resnet50_v1":
        teacher = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
    elif teacher_name == "convnext_tiny":
        teacher = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported teacher_name: {teacher_name}")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher.to(device)


class ControlledClassificationLoss(nn.Module):
    """Unified loss supporting CE, Label Smoothing, Mixup, and Logits KD."""

    def __init__(
        self,
        label_smoothing: float = 0.0,
        kd_enabled: bool = False,
        kd_temperature: float = 4.0,
        kd_alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.kd_enabled = kd_enabled
        self.kd_temperature = float(kd_temperature)
        self.kd_alpha = float(kd_alpha)

    def forward(
        self,
        student_logits: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0,
        teacher_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if targets_b is not None and lam < 1.0:
            hard_loss = lam * self.ce(student_logits, targets_a) + (1.0 - lam) * self.ce(student_logits, targets_b)
        else:
            hard_loss = self.ce(student_logits, targets_a)

        if not self.kd_enabled:
            return hard_loss

        if teacher_logits is None:
            raise ValueError("kd_enabled=True requires teacher_logits in loss forward()")

        t = self.kd_temperature
        # Classic Hinton et al. (2015) KL distillation with T^2 gradient scaling
        student_log_probs = F.log_softmax(student_logits / t, dim=1)
        teacher_probs = F.softmax(teacher_logits.detach() / t, dim=1)
        kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (t * t)
        return (1.0 - self.kd_alpha) * hard_loss + self.kd_alpha * kd_loss
