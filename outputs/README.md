# `outputs/` 实验产物与最佳模型权重目录说明

本目录存放全组 4 位成员共 **11 组正式实验**（含 `E0b` `bs=128` 受控对照基线）的**最佳模型权重（`best.pth`，17.6–20.2 MB）**、60 轮完整训练曲线（`history.csv`）、实验摘要（`summary.json`）、配置快照（`config_used.yaml`）以及独立评估记录（`eval_best.json`、`eval_crosscheck.json`、`sanity_check.json`）。

> **Git 追踪规则**：`.gitignore` 已放行 `outputs/*/best.pth`、`history.csv`、`summary.json`、`config_used.yaml`、`eval_best.json` 直接随代码仓库托管，同时继续屏蔽与 `best.pth` 重复的 `last.pth` 以控制仓库体积。

## 已入库实测模型清单（全组 11 组均已合入 `main`）

| 实验目录 | 负责成员 | 模型配置 | 参数量 (M) | `best.pth` 大小 | 完整 50k 验证集 Top-1 / Top-5 (%) | 训练设备 / Commit |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `outputs/E0/` | 成员 A · 刘豪杰（基线） | ShuffleNetV2 x1.0 Baseline (`bs=256`) | 2.279 | 17.6 MB | **54.470 / 77.990** (`bs=256` 基准) | NVIDIA L4 / `ff2ea4da2a` |
| `outputs/E0b/` | 成员 D · 张鑫炜 (`HHH-321`) | Baseline (`bs=128` 严控对照) | 2.279 | 17.6 MB | **55.568 / 78.808** (`bs=128` 基准, +1.098% vs E0) | RTX 3060L / `7646d59f74` |
| `outputs/E1a/` | 成员 A · 刘豪杰 (`Hero-u`) | + SE (Stages 2–4, `r=8`) | 2.619 | 20.2 MB | **55.482 / 78.684** (+1.012% vs E0) | NVIDIA L4 / `ff2ea4da2a` |
| `outputs/E1b/` | 成员 A · 刘豪杰 (`Hero-u`) | + ECA (Stages 2–4, 消融/+72p) | 2.279 | 17.6 MB | **53.732 / 77.388** (-0.738% vs E0) | NVIDIA L4 / `ff2ea4da2a` |
| `outputs/E2a/` | 成员 B · 彭伟鑫 (`Milan`) | + ColorJitter(0.2) + RandomErasing(0.25) | 2.279 | 17.6 MB | **55.844 / 78.850** (+1.374% vs E0) | 2×Tesla T4 / `c80007bbad` |
| `outputs/E2b/` | 成员 B · 彭伟鑫 (`Milan`) | + Mixup (`α=0.4`, 消融) | 2.279 | 17.6 MB | **54.578 / 78.146** (+0.108% vs E0) | 2×Tesla T4 / `841a6787d7` |
| `outputs/E3a/` | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=4, α=0.5`) | 2.279 | 17.6 MB | **54.532 / 79.010** (+0.062% vs E0) | RTX 5070 Ti / `841a6787d7` |
| `outputs/E3b/` | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=1, α=0.5`) | 2.279 | 17.6 MB | **56.598 / 80.084** (**+2.128% 🏆 vs E0**) | RTX 5070 Ti / `841a6787d7` |
| `outputs/E3c/` | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=2, α=0.5`, 探索) | 2.279 | 17.6 MB | **54.510 / 78.936** (+0.040% vs E0) | RTX 5070 Ti / `701c76e6b4` |
| `outputs/E4a/` | 成员 D · 张鑫炜 (`HHH-321`) | + Label Smoothing (`ε=0.1`, `bs=128`) | 2.279 | 17.6 MB | **56.210 / 79.184** (+0.642% 净增 vs E0b) | RTX 3060L / `e73704ce0b` |
| `outputs/E4b/` | 成员 D · 张鑫炜 (`HHH-321`) | + Classifier Dropout (`p=0.2`, `bs=128`) | 2.279 | 17.6 MB | **55.748 / 79.172** (+0.180% 净增 vs E0b) | RTX 3060L / `9fc8b4e69c` |

> 另存有 `outputs/sanity_check.json`（张鑫炜本地官方预训练校验 `69.358% / 88.314%`）以及 `outputs/{E0,E2a,E2b}/eval_crosscheck.json`（跨成员异机复测误差均 ≤ `0.010%`）。

## 组员一键交叉复现评估命令

```bash
# 示例：独立复核成员 C 的 E3b (+ResNet-50 KD T=1) 权重
python eval.py \
  --config configs/e3b_kd_temp1_ablation.yaml \
  --ckpt outputs/E3b/best.pth \
  --data-dir dataset/unpacked \
  --val-split-file dataset/splits/val_50k.txt
```
