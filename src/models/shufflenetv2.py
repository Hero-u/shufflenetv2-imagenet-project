"""Controlled ShuffleNetV2 builder based on official torchvision implementation.

Baseline Source:
  torchvision.models.shufflenet_v2_x1_0 (BSD-3-Clause License).

Controlled Modifications (Direction A - Member A):
  Wraps InvertedResidual blocks in selected stages (stage2 / stage3 / stage4) with
  SEBlock or ECABlock right after channel_shuffle, preserving exact baseline topology
  when attention_type == "none".
"""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models

from .attention import ECABlock, SEBlock


class AttendedBlock(nn.Module):
    """Non-invasive wrapper applying channel attention after an InvertedResidual block."""

    def __init__(self, block: nn.Module, attn: nn.Module) -> None:
        super().__init__()
        self.block = block
        self.attn = attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(self.block(x))


def _make_attention(attention_type: str, channels: int, se_reduction: int = 8) -> nn.Module:
    if attention_type == "se":
        return SEBlock(channels=channels, reduction=se_reduction)
    if attention_type == "eca":
        return ECABlock(channels=channels)
    raise ValueError(f"Unsupported attention_type: {attention_type}")


def _infer_stage_channels(model: nn.Module, stage_name: str) -> int:
    """Safely read stage output channel count across torchvision versions."""
    stage_to_idx = {"stage2": 1, "stage3": 2, "stage4": 3}
    if hasattr(model, "_stage_out_channels") and stage_name in stage_to_idx:
        return int(model._stage_out_channels[stage_to_idx[stage_name]])
    # Fallback: infer via a lightweight dummy forward hook
    stage = getattr(model, stage_name)
    out_ch: List[int] = []

    def _hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        out_ch.append(int(out.shape[1]))

    handle = stage.register_forward_hook(_hook)
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224))
    handle.remove()
    if not out_ch:
        raise RuntimeError(f"Failed to infer output channels for {stage_name}")
    return out_ch[0]


def build_shufflenetv2(
    arch: str = "shufflenet_v2_x1_0",
    num_classes: int = 1000,
    pretrained: bool = False,
    attention_type: str = "none",
    attention_stages: Optional[Iterable[str]] = None,
    se_reduction: int = 8,
    dropout: float = 0.0,
) -> nn.Module:
    """Build ShuffleNetV2 baseline or controlled attention variant.

    Args:
        arch: One of 'shufflenet_v2_x0_5', 'shufflenet_v2_x1_0', 'shufflenet_v2_x1_5'.
        num_classes: Output classes (1000 for ImageNet-1K).
        pretrained: Load official torchvision ImageNet-1K weights (ONLY for sanity check!).
        attention_type: 'none' | 'se' | 'eca'.
        attention_stages: Subset of ('stage2', 'stage3', 'stage4') where attention is inserted.
        se_reduction: Reduction ratio for SEBlock.
        dropout: Optional dropout before final linear classifier (0.0 for exact baseline).
    """
    builders = {
        "shufflenet_v2_x0_5": (
            tv_models.shufflenet_v2_x0_5,
            tv_models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1,
        ),
        "shufflenet_v2_x1_0": (
            tv_models.shufflenet_v2_x1_0,
            tv_models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
        ),
        "shufflenet_v2_x1_5": (
            tv_models.shufflenet_v2_x1_5,
            tv_models.ShuffleNet_V2_X1_5_Weights.IMAGENET1K_V1,
        ),
    }
    if arch not in builders:
        raise ValueError(f"Unsupported arch '{arch}'. Choose from {list(builders.keys())}")

    fn, default_weights = builders[arch]
    if pretrained:
        if attention_type != "none" or dropout > 0.0:
            raise ValueError("Official pretrained weights are only for unmodified baseline sanity check.")
        model = fn(weights=default_weights)
    else:
        model = fn(weights=None, num_classes=num_classes)

    if attention_type != "none":
        stages = list(attention_stages) if attention_stages is not None else ["stage2", "stage3", "stage4"]
        for stage_name in stages:
            if not hasattr(model, stage_name):
                raise ValueError(f"Invalid stage name: {stage_name}")
            out_channels = _infer_stage_channels(model, stage_name)
            orig_stage: nn.Sequential = getattr(model, stage_name)
            wrapped_blocks = [
                AttendedBlock(
                    block=blk,
                    attn=_make_attention(attention_type, out_channels, se_reduction=se_reduction),
                )
                for blk in orig_stage
            ]
            setattr(model, stage_name, nn.Sequential(*wrapped_blocks))

    if dropout > 0.0:
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    return model
