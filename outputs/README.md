# `outputs/` 实验产物与最佳模型权重目录说明

本目录存放各组正式实验的**最佳模型权重（`best.pth`，约 17.6–20.2 MB）**、60 轮完整训练曲线（`history.csv`）、实验摘要（`summary.json`）以及复现配置快照（`config_used.yaml`）。

> **Git 追踪规则**：`.gitignore` 已放行 `outputs/*/best.pth`、`history.csv`、`summary.json`、`config_used.yaml` 直接随代码仓库托管，同时继续屏蔽与 `best.pth` 重复的 `last.pth` 以避免仓库体积翻倍。

## 已入库实测模型清单

| 实验目录 | 模型配置 | 参数量 (M) | `best.pth` 大小 | 完整 50k 验证集 Top-1 / Top-5 (%) | 训练设备 / Commit |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `outputs/E0/` | ShuffleNetV2 x1.0 Baseline | 2.279 | 17.6 MB | **54.470 / 77.990** | NVIDIA L4 / `ff2ea4da2a` |
| `outputs/E1a/` | + SE (Stages 2–4, `r=8`) | 2.619 | 20.2 MB | **55.482 / 78.684** (+1.012%) | NVIDIA L4 / `ff2ea4da2a` |
| `outputs/E1b/` | + ECA (Stages 2–4, 消融) | 2.279 | 17.6 MB | **53.732 / 77.388** (-0.738%) | NVIDIA L4 / `ff2ea4da2a` |

## 组员一键交叉复现评估命令

```bash
# 示例：独立复核成员 A 的 E1a (+SE) 权重
python eval.py \
  --config configs/e1a_se_all.yaml \
  --ckpt outputs/E1a/best.pth \
  --data-dir dataset/unpacked \
  --val-split-file dataset/splits/val_50k.txt
```
