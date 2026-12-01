# `src/models/` 模型架构与通道注意力模块说明

本目录基于 PyTorch 官方 `torchvision.models.shufflenet_v2_x1_0`（BSD-3-Clause License），以无侵入组合包装的方式实现成员 A（方向 D：特征表达与通道注意力）的受控结构改动与消融。

---

## 文件清单与用法

| 文件名 | 核心内容 | 说明 |
| :--- | :--- | :--- |
| `__init__.py` | 对外统一导出 `build_shufflenetv2`、`SEBlock`、`ECABlock` | 供 `train.py` 与 `eval.py` 直接 `from src.models import build_shufflenetv2` |
| `attention.py` | 轻量通道注意力实现：<br>- `SEBlock(channels, reduction=8)`：Squeeze-and-Excitation（1×1 降维-升维门控）<br>- `ECABlock(channels, gamma=2, b=1)`：Efficient Channel Attention（自适应奇数卷积核 1D 卷积，无降维） | 仅做通道维重标定，不改变特征图空间尺寸与通道数 |
| `shufflenetv2.py` | `build_shufflenetv2()` 统一构建入口与 `AttendedBlock` 包装器 | 在指定 stage（`stage2`/`stage3`/`stage4`）的每个 `InvertedResidual` 块（`channel_shuffle` 之后）挂载注意力模块；当 `attention_type="none"` 时返回 100% 未修改的官方 `torchvision` 基线（可直接 `strict=True` 加载官方预训练权重做 sanity-check） |

---

## 各变体参数量实测对照（`ShuffleNetV2 x1.0`，1,000 类）

| 配置 | `attention_type` | `attention_stages` | 总参数量 (M) | 相对基线增量 |
| :--- | :---: | :---: | :---: | :---: |
| **E0 Baseline** | `none` | `[]` | `2.278604 M` | `0` |
| **E1a SE (All)** | `se` (`reduction=8`) | `[stage2, stage3, stage4]` | `2.619236 M` | `+0.3406 M` |
| **E1b ECA (All)** | `eca` | `[stage2, stage3, stage4]` | `2.278676 M` | **`+72 params`** |
| **E1c SE (Stage 4)** | `se` (`reduction=8`) | `[stage4]` | `2.495988 M` | `+0.2174 M` |

---

## 快速调用示例

```python
from src.models import build_shufflenetv2

# 1. 基线（严格等同官方 ShuffleNetV2 x1.0）
base_model = build_shufflenetv2(arch="shufflenet_v2_x1_0", attention_type="none")

# 2. 成员 A 主改进：全阶段 SE 通道注意力
se_model = build_shufflenetv2(
    arch="shufflenet_v2_x1_0",
    attention_type="se",
    attention_stages=["stage2", "stage3", "stage4"],
    se_reduction=8,
)

# 3. 成员 A 消融：全阶段 ECA（仅增 72 个参数）
eca_model = build_shufflenetv2(
    arch="shufflenet_v2_x1_0",
    attention_type="eca",
    attention_stages=["stage2", "stage3", "stage4"],
)
```
