# ShuffleNetV2 on ImageNet-1K：复现、受控改进与消融分析

本项目为《高级人工智能》课程课题 **"ImageNet 基准上的图像分类模型复现、改进与消融分析"** 的完整可复现 PyTorch 代码仓库。

- **模型选型**：`ShuffleNetV2 x1.0`（2.28M 参数，0.146 GFLOPs）
- **数据协议**：ImageNet-1K **20% 分层训练子集**（固定 `seed=42`，每类 256 张，共 256,000 张）+ **完整 50,000 张验证集**，统一 224×224 标准分辨率
- **团队主线**：围绕轻量 CNN 在有限训练数据下的表征、泛化与跨容量迁移，设计三位成员正交的受控改进与消融实验（SE/ECA 注意力、Label Smoothing / Mixup 消融、ResNet-50 Logits 知识蒸馏）

> 团队完整规划与角色认领说明请参阅 [PROJECT_PLAN.md](./PROJECT_PLAN.md)。

---

## 1. Baseline 代码来源、许可证与修改声明（学术规范）

本项目严格遵守开源署名规范：
- **Baseline 模型架构来源**：[PyTorch / torchvision](https://github.com/pytorch/vision) 官方实现 `torchvision.models.shufflenet_v2_x1_0`（许可证：**BSD-3-Clause License**），训练与评估预处理遵循 `torchvision/references/classification` 标准协议。
- **教师模型来源（方向 C 知识蒸馏）**：`torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`（严格冻结，仅在训练阶段对 20% 训练集图像做前向推理，不接触验证集）。
- **本小组独立修改与新增部分**：
  1. `src/models/attention.py` & `src/models/shufflenetv2.py`：以无侵入包装方式在 ShuffleNetV2 的 `stage2`/`stage3`/`stage4` 块后引入 **SE (Squeeze-and-Excitation)** 与 **ECA (Efficient Channel Attention)** 通道注意力模块，支持按 stage 精确消融。
  2. `src/losses.py`：实现受控单因素切换的 **Label Smoothing**、**Mixup** 与 **Logits 知识蒸馏（KL + CE，温度 `T` 与权重 `alpha` 可消融）**。
  3. `src/dataset.py` & `scripts/build_subset_and_tar.py`：实现确定性 20% 分层采样清单与 `.tar` 分片打包/校验工具，保证本地 GPU、Colab Pro、Kaggle 三端数据字节级一致。
  4. `train.py` & `eval.py` & `src/utils.py`：实现 AMP 混合精度训练、断点续训、自动捕获 Git `commit hash`、GPU 型号、训练时长并写入 `records/experiment_log.csv`，以及跨成员一键复现评估脚本。

---

## 2. 环境依赖

- Python >= 3.10
- PyTorch >= 2.1（**注意**：RTX 5070 Ti / Blackwell 架构需 PyTorch >= 2.7 + CUDA 12.8 `cu128`）
- torchvision >= 0.16

  "torch": "2.11.0+cu130",
  "torchvision": "0.26.0+cu130",

安装依赖：
```bash
pip install -r requirements.txt
```

---

## 3. 数据准备（支持方案 A 私有 Kaggle Dataset 与方案 C 共享网盘）

### 步骤 3.1：一次性生成 20% 分层训练集 + 全量 50k 验证集打包（在 Kaggle 上运行）

在 Kaggle Notebook 中挂载官方数据集 `imagenet-object-localization-challenge`，运行：
```bash
python scripts/build_subset_and_tar.py \
  --kaggle-root /kaggle/input/imagenet-object-localization-challenge \
  --out-dir /kaggle/working/imagenet1k_20pct_tar \
  --splits-dir ./splits \
  --samples-per-class 256 \
  --seed 42 \
  --num-train-shards 8
```
该命令会产出：
1. `splits/classes.txt`、`splits/train_20pct.txt`、`splits/val_50k.txt`、`splits/dataset_sha256.json`（提交到 GitHub `main` 分支锁死）；
2. `train_00.tar` ~ `train_07.tar` + `val.tar`（共约 33GB），可上传为**私有 Kaggle Dataset（方案 A）**或上传至**共享网盘（方案 C）**。

### 步骤 3.2：在 Colab Pro / 本地 SSD 解压到高速盘

> **切勿直接在 Google Drive FUSE 挂载目录中读取零散图片！** 务必先解压到本地 `/content/imagenet_data` 或本地 NVMe SSD。

```bash
python scripts/unpack_tar_dataset.py \
  --tar-dir /path/to/downloaded_tars \
  --out-dir /content/imagenet_data \
  --workers 8
```

### 步骤 3.3：评估管线权威性核验（必做，约 2 分钟）

在正式训练前，先用 `torchvision` 官方预训练权重在完整 50,000 张验证集上跑一次核验：
```bash
python eval.py \
  --data-dir /content/imagenet_data \
  --official-sanity-check
```
若输出 **Top-1 ≈ 69.36%，Top-5 ≈ 88.32%**，即可 100% 确认验证集标签映射与图像预处理与官方标准零误差。（注意：此数值仅用于校验评估管线，**绝不作为实验对照基线**。）

---

## 4. 训练与消融实验命令

**重要规范**：每次正式训练前，务必先将改动 `git commit`，避免记录中出现 `-dirty` 标记。

```bash
# E0: Baseline（ShuffleNetV2 x1.0 从头训练 90 epoch）
python train.py --config configs/e0_baseline.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 A：方向 D（通道注意力与消融）
python train.py --config configs/e1a_se_all.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e1b_eca_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs
# 可选位置消融：仅 Stage 4 加 SE
python train.py --config configs/e1c_se_stage4_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 B：方向 A/B（正则化与数据增强消融）
python train.py --config configs/e2a_label_smoothing.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e2b_mixup_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 C：方向 C（ResNet-50 知识蒸馏与温度消融）
python train.py --config configs/e3a_kd_resnet50.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e3b_kd_temp1_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 可选收尾：三合一最佳组合
python train.py --config configs/e4_combined_best.yaml --data-dir /content/imagenet_data --output-dir ./outputs
```

### Kaggle 12 小时断点续训 & 多卡参数

在 Kaggle `T4×2` 上建议开启 `--multi-gpu`，若会话中断直接传入 `--resume` 无缝续训：
```bash
python train.py \
  --config configs/e2a_label_smoothing.yaml \
  --data-dir /kaggle/input/imagenet-object-localization-challenge \
  --kaggle-raw \
  --split-file splits/train_20pct.txt \
  --val-split-file splits/val_50k.txt \
  --multi-gpu \
  --resume /kaggle/working/outputs/e2a_label_smoothing/last.pth
```

---

## 5. 跨成员一键独立评估（交叉复现）

任意成员无需询问原作者，只需拿到对应实验的 `best.pth` 与配置，执行单条命令即可在完整 50,000 张验证集上复核 Top-1 与 Top-5：
```bash
python eval.py \
  --config configs/e1a_se_all.yaml \
  --ckpt ./checkpoints/e1a_se_all_best.pth \
  --data-dir /content/imagenet_data
```

---

## 6. 结果汇总与自动作图

所有正式实验结果记录在 [records/experiment_log.csv](./records/experiment_log.csv)，执行下述命令自动生成报告与 PPT 所需图表：
```bash
python scripts/plot_results.py \
  --log-csv records/experiment_log.csv \
  --outputs-dir ./outputs \
  --fig-dir ./figures
```

---

## 7. 关键实验 Commit Hash 索引（实验完成后填写）

| 实验编号 | 负责成员 | 配置说明 | Commit Hash | Top-1 (%) | Top-5 (%) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| E0 | TBD | ShuffleNetV2 x1.0 Baseline | `TBD` | - | - |
| E1a | 成员 A | + SE (Stages 2–4) | `TBD` | - | - |
| E1b | 成员 A | + ECA (Stages 2–4, 消融) | `TBD` | - | - |
| E2a | 成员 B | + Label Smoothing (0.1) | `TBD` | - | - |
| E2b | 成员 B | + Mixup (0.4, 消融/负结果验证) | `TBD` | - | - |
| E3a | 成员 C | + ResNet-50 Logits KD (T=4, α=0.5) | `TBD` | - | - |
| E3b | 成员 C | + KD 温度消融 (T=1, α=0.5) | `TBD` | - | - |
| E4 (可选) | TBD | 三合一组合 | `TBD` | - | - |
