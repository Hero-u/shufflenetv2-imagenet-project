# ShuffleNetV2 on ImageNet-1K：复现、受控改进与消融分析

本项目为《高级人工智能》课程课题 **"ImageNet 基准上的图像分类模型复现、改进与消融分析"** 的完整可复现 PyTorch 代码仓库。

- **代码仓库**：`https://github.com/Hero-u/shufflenetv2-imagenet-project.git`
- **模型选型**：`ShuffleNetV2 x1.0`（2.28M 参数，0.146 GFLOPs）
- **数据协议**：ImageNet-1K **20% 分层训练子集**（固定 `seed=42`，每类 256 张，共 256,000 张）+ **完整 50,000 张验证集**，统一 224×224 标准分辨率
- **团队主线**：4 人小组覆盖课题任务书全部四类正交改进方向，并按成员顺序统一编号为 **方向 A / B / C / D（与成员 A / B / C / D 一一对应）**——**成员 A · 刘豪杰**（`Hero-u`，**方向 A**：SE/ECA 特征表达与通道注意力 + 期末 10 分钟全程主讲，已完成）、**成员 B · 彭伟鑫**（`Milan`，**方向 B**：ColorJitter/RandomErasing vs Mixup 数据增强消融，已完成）、**成员 C · 王振宇**（`birdCN`，**方向 C**：ResNet-50 Logits 知识蒸馏与 `T=1/2/4` 温度消融，已完成）、**成员 D · 张鑫炜**（`HHH-321`，**方向 D**：Label Smoothing / Classifier Dropout 损失与正则化 + `E0b` 受控对照 + 全组数据核验、报告统稿与 PPT 排版汇总，已完成）；期末 10 分钟汇报由 **成员 A · 刘豪杰单人全程主讲**（总时长严控 ≤ 9.5 分钟，Q&A 环节全组 4 人协同答辩）。

> 团队完整规划与角色认领说明请参阅 [PROJECT_PLAN.md](./PROJECT_PLAN.md)；数据集与线下/网盘切片管理规范请参阅 [dataset/README.md](./dataset/README.md)；Google Colab Pro 保姆级实操教程请参阅 [docs/COLAB_GUIDE.md](./docs/COLAB_GUIDE.md)。

---

## 1. Baseline 代码来源、许可证与修改声明（学术规范）

本项目严格遵守开源署名规范：
- **Baseline 模型架构来源**：[PyTorch / torchvision](https://github.com/pytorch/vision) 官方实现 `torchvision.models.shufflenet_v2_x1_0`（许可证：**BSD-3-Clause License**），训练与评估预处理遵循 `torchvision/references/classification` 标准协议。
- **教师模型来源（方向 C 知识蒸馏）**：`torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`（严格冻结，仅在训练阶段对 20% 训练集图像做前向推理，不接触验证集）。
- **本小组独立修改与新增部分**：
  1. `src/models/attention.py` & `src/models/shufflenetv2.py`：以无侵入包装方式在 ShuffleNetV2 的 `stage2`/`stage3`/`stage4` 块后引入 **SE (Squeeze-and-Excitation)** 与 **ECA (Efficient Channel Attention)** 通道注意力模块，支持按 stage 精确消融。
  2. `src/losses.py`：实现受控单因素切换的 **Label Smoothing**、**Mixup** 与 **Logits 知识蒸馏（KL + CE，温度 `T` 与权重 `alpha` 可消融）**。
  3. `src/dataset.py`、`scripts/pack_from_hf_colab.py`、`scripts/build_subset_and_tar.py` & `scripts/unpack_tar_dataset.py`：实现基于确定性 20% 分层采样清单（`dataset/splits/`）的 Colab 逐片筛选打包至 Google Drive 工具与高速并行解压校验工具，保证 Colab Pro、本地 RTX 5070 Ti、Kaggle 三端数据字节级一致。
  4. `train.py` & `eval.py` & `src/utils.py`：实现 AMP 混合精度训练、断点续训、自动捕获 Git `commit hash`、GPU 型号、训练时长并写入 `records/experiment_log.csv`，以及跨成员一键复现评估脚本。

---

## 2. 环境依赖（按平台区分，避免覆盖云端预装 CUDA）

- **克隆仓库**：
  ```bash
  git clone https://github.com/Hero-u/shufflenetv2-imagenet-project.git
  cd shufflenetv2-imagenet-project
  ```
- **Google Colab Pro / Kaggle / 常规 GPU 环境**（沿用云端预装 GPU PyTorch，`Python >= 3.10`、`PyTorch >= 2.1`）：
  ```bash
  pip install -r requirements.txt
  ```
- **本地 NVIDIA RTX 5070 Ti（Blackwell `sm_120` 架构，统一要求 PyTorch >= 2.7 + CUDA 12.8+ / 13.0）**：
  ```bash
  pip install -r requirements-rtx5070ti.txt
  ```
  > 说明：`requirements-rtx5070ti.txt` 已配置 PyTorch 官方 `cu128` 源与 `torch>=2.7.0, torchvision>=0.22.0` 并自动引用 `requirements.txt`；若本地环境已装好更高版本（实测参考：`torch 2.11.0+cu130`、`torchvision 0.26.0+cu130`），不会触发降级。改动依赖文件对已打包进 Google Drive 的 `.tar` 数据没有任何影响。

---

## 3. 数据准备与官方基模核验（统一目录 `dataset/`）

> 仓库 `dataset/splits/` 已锁死全组统一的 `train_20pct.txt`（256,000 张）与 `val_50k.txt`（50,000 张）；多 GB 切片 `.tar` 与本地解压目录规范见 [dataset/README.md](./dataset/README.md)（已通过 `.gitignore` 自动忽略），Colab 详细图文操作见 [docs/COLAB_GUIDE.md](./docs/COLAB_GUIDE.md)。

### 步骤 3.1：在 Colab 上先打包完整 50k 验证集到 Google Drive，并立即测官方基模 Top-1（约 4–6 分钟）

直接运行 [notebooks/01_colab_pack_and_sanity_check.ipynb](./notebooks/01_colab_pack_and_sanity_check.ipynb)（需免费 HuggingFace Read Token 并已在 `ILSVRC/imagenet-1k` 页面同意协议，Google Drive 剩余空间 ≥ 40GB）：
```bash
# 1) 动态拉取验证集 Parquet 分片 (~6.3GB)，严格按 dataset/splits/val_50k.txt 打包 val.tar 存 Google Drive，并同步解压到 Colab 本地盘
python scripts/pack_from_hf_colab.py \
  --stage val \
  --splits-dir dataset/splits \
  --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
  --tmp-dir /content/hf_tmp \
  --also-unpack-val /content/imagenet_data

# 2) 直接在 Colab 上运行官方 torchvision 预训练权重权威校验（约 2 分钟）
python eval.py \
  --data-dir /content/imagenet_data \
  --val-split-file dataset/splits/val_50k.txt \
  --official-sanity-check
```
若输出 **Top-1 ≈ 69.36%，Top-5 ≈ 88.32%**（`num_samples: 50000`），即可 100% 确认验证集标签映射与图像预处理与官方标准零误差。（注意：此数值仅用于校验评估管线，**绝不作为实验对照基线**。）

### 步骤 3.2：在 Colab 上逐片打包 20% 训练集存入 Google Drive（一次性，约 20–35 分钟，支持断连续传）

```bash
python scripts/pack_from_hf_colab.py \
  --stage train \
  --splits-dir dataset/splits \
  --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
  --tmp-dir /content/hf_tmp
```
脚本动态发现 HuggingFace `ILSVRC/imagenet-1k` 的 Parquet 分片，每次只下载 1 个 ~500MB 分片、滤出 `dataset/splits/train_20pct.txt` 对应原始 JPEG 字节写成 `train_00.tar`~`train_04.tar`（总计 ~27GB）存入 Google Drive 后立即删除临时分片，Colab 峰值本地盘仅 ~6–8GB。打包完成后可随时从 Google Drive 下载到本地，或通过移动硬盘拷贝给本地 RTX 5070 Ti 组员。

### 步骤 3.3：日常在 Colab Pro / 本地 RTX 5070 Ti 解压到高速盘

> **切勿直接在 Google Drive FUSE 挂载目录中读取零散图片！**

- **Google Colab Pro**：每次开 Notebook 执行高速并行解压到 `/content/imagenet_data`（约 3–5 分钟）：
```bash
python scripts/unpack_tar_dataset.py \
  --tar-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
  --out-dir /content/imagenet_data \
  --workers 8
```
- **本地 RTX 5070 Ti（手动线下硬盘拷贝或网络下载）**：将 `val.tar` 与 `train_00.tar`~`train_04.tar` 放入 `dataset/tars/`，可直接打开 [notebooks/04_local_rtx5070ti_train_eval.ipynb](./notebooks/04_local_rtx5070ti_train_eval.ipynb) 一键完成解压、校验与训练，或在终端运行（详阅 [dataset/README.md](./dataset/README.md)）：
```bash
python scripts/unpack_tar_dataset.py \
  --tar-dir dataset/tars \
  --out-dir dataset/unpacked \
  --workers 8 \
  --verify-sha256 dataset/splits/dataset_sha256.json
```

---

## 4. 训练与消融实验命令

**重要规范（必读）**：
- **Git 提交**：每次正式训练前，务必先将改动 `git commit && git push`（`E0` 可直接基于干净 `main` 跑；成员 A/B/C/D 各自切 `feat/member-*` 分支），避免记录中出现 `-dirty` 标记。
- **单因素受控铁律**：`E0` 全组只需跑 **1 遍**作为唯一共享基线（已完成：`54.470%`）；其余所有改进实验（`E1a`~`E5`）**必须同样从随机初始化（from scratch、`seed=42`）跑满 60 epoch**，**严禁加载 `E0/best.pth` 继续微调**！
- **权重共享**：每个实验的最佳权重 `outputs/<exp_id>/best.pth` 仅约 **18–21 MB**，连同 `history.csv`、`summary.json`、`config_used.yaml` 已直接纳入 Git 仓库托管（冗余的 `last.pth` 继续由 `.gitignore` 忽略），组员 `git pull` 后即可直接运行 `eval.py` 交叉复现（详见 [docs/GIT_WORKFLOW.md](./docs/GIT_WORKFLOW.md) 与 [PROJECT_PLAN.md](./PROJECT_PLAN.md)）。

```bash
# E0: Baseline（ShuffleNetV2 x1.0 从头训练 60 epoch，分段验证 + channels_last，已完成）
python train.py --config configs/e0_baseline.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 A：方向 A（特征表达与通道注意力，已完成）
python train.py --config configs/e1a_se_all.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e1b_eca_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs
# 可选位置消融：仅 Stage 4 加 SE
python train.py --config configs/e1c_se_stage4_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 B：方向 B（数据增强对比与消融，已完成）
python train.py --config configs/e2a_aug_color_erase.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e2b_mixup_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 成员 C：方向 C（ResNet-50 知识蒸馏与温度消融，已完成）
python train.py --config configs/e3a_kd_resnet50.yaml --data-dir dataset/unpacked --output-dir ./outputs
python train.py --config configs/e3b_kd_temp1_ablation.yaml --data-dir dataset/unpacked --output-dir ./outputs
python train.py --config configs/e3c_kd_temp2_exploratory.yaml --data-dir dataset/unpacked --output-dir ./outputs

# 成员 D：方向 D（损失函数与正则化 + 数据核验 / 报告统稿 / PPT 排版，已完成）
python train.py --config configs/e4a_label_smoothing.yaml --data-dir /content/imagenet_data --output-dir ./outputs
python train.py --config configs/e4b_dropout_ablation.yaml --data-dir /content/imagenet_data --output-dir ./outputs

# 可选收尾：四方向正向组合集成
python train.py --config configs/e5_combined_best.yaml --data-dir dataset/unpacked --output-dir ./outputs
```

### Kaggle 免费 T4×2 训练命令（成员 B / 成员 D 适用）

在 Kaggle `T4×2` 上开启 `--multi-gpu`，单组 60 epoch 约 4.5–6.5h 一次稳稳跑完，必要时可用 `--resume` 续训：
```bash
python train.py \
  --config configs/e2a_aug_color_erase.yaml \
  --data-dir /kaggle/input/imagenet-object-localization-challenge \
  --kaggle-raw \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt \
  --multi-gpu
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

## 7. 关键实验 Commit Hash 与实测结果索引（全组 11 组实验已完成）

> - **评估管线官方权重权威校验（50,000 张验证集）**：Colab 端实测 `Top-1 = 69.348% / Top-5 = 88.310%`，张鑫炜本地 RTX 3060 Laptop 复测 `Top-1 = 69.358% / Top-5 = 88.314%`（`outputs/sanity_check.json`，与官方标称 69.36% / 88.32% 误差仅 ~0.01%）。
> - **受控变量严控解耦（`E0b` 已完成）**：`E0 ~ E3c` 均在全局 `batch_size = 256, lr = 0.2` 下完成（`E2a/E2b` 为 Kaggle `2×T4` DataParallel 全局 256）；`E4a / E4b` 因本地 6GB 显存采用 `batch_size = 128, lr = 0.2`，张鑫炜已补跑同条件受控基线 **`E0b`（55.568%）**，精确剥离出小 batch 效应 **`+1.098%`** 与纯正则净增益（`Label Smoothing +0.642%`、`Dropout +0.180%`）。

| 实验编号 | 负责成员 | 配置说明 | 参数量 (M) | Commit Hash | Top-1 (%) | Top-5 (%) | 相对同批大小基线 (Top-1) | 权重路径 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **E0** | 全组共享基线（成员 A · 刘豪杰） | ShuffleNetV2 x1.0 Baseline (`bs=256`) | 2.279 | `ff2ea4da2a` | **54.470** | **77.990** | `bs=256` 基准 | [outputs/E0/best.pth](outputs/E0/best.pth) |
| **E0b** | 成员 D · 张鑫炜 (`HHH-321`) | Baseline (`bs=128` 严控对照) | 2.279 | `7646d59f74` | **55.568** | **78.808** | `bs=128` 基准（vs E0 **+1.098**） | [outputs/E0b/best.pth](outputs/E0b/best.pth) |
| **E1a** | 成员 A · 刘豪杰 (`Hero-u`) | + SE (Stages 2–4, `r=8`) | 2.619 | `ff2ea4da2a` | **55.482** | **78.684** | **+1.012** (vs E0) | [outputs/E1a/best.pth](outputs/E1a/best.pth) |
| **E1b** | 成员 A · 刘豪杰 (`Hero-u`) | + ECA (Stages 2–4, 消融/+72p) | 2.279 | `ff2ea4da2a` | **53.732** | **77.388** | **-0.738** (vs E0) | [outputs/E1b/best.pth](outputs/E1b/best.pth) |
| **E2a** | 成员 B · 彭伟鑫 (`Milan`) | + ColorJitter(0.2) + RandomErasing(0.25) | 2.279 | `c80007bbad` | **55.844** | **78.850** | **+1.374** (vs E0) | [outputs/E2a/best.pth](outputs/E2a/best.pth) |
| **E2b** | 成员 B · 彭伟鑫 (`Milan`) | + Mixup (`α=0.4`, 消融/欠拟合边界) | 2.279 | `841a6787d7` | **54.578** | **78.146** | **+0.108** (vs E0) | [outputs/E2b/best.pth](outputs/E2b/best.pth) |
| **E3a** | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=4, α=0.5`) | 2.279 | `841a6787d7` | **54.532** | **79.010** | **+0.062** (vs E0) | [outputs/E3a/best.pth](outputs/E3a/best.pth) |
| **E3b** | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=1, α=0.5`, 消融) | 2.279 | `841a6787d7` | **56.598** | **80.084** | **+2.128** 🏆 (vs E0) | [outputs/E3b/best.pth](outputs/E3b/best.pth) |
| **E3c** | 成员 C · 王振宇 (`birdCN`) | + ResNet-50 Logits KD (`T=2, α=0.5`, 探索) | 2.279 | `701c76e6b4` | **54.510** | **78.936** | **+0.040** (vs E0) | [outputs/E3c/best.pth](outputs/E3c/best.pth) |
| **E4a** | 成员 D · 张鑫炜 (`HHH-321`) | + Label Smoothing (`ε=0.1`, `bs=128*`) | 2.279 | `e73704ce0b` | **56.210** | **79.184** | **+0.642** 净增 (vs E0b) | [outputs/E4a/best.pth](outputs/E4a/best.pth) |
| **E4b** | 成员 D · 张鑫炜 (`HHH-321`) | + Classifier Dropout (`p=0.2`, `bs=128*`, 消融) | 2.279 | `9fc8b4e69c` | **55.748** | **79.172** | **+0.180** 净增 (vs E0b) | [outputs/E4b/best.pth](outputs/E4b/best.pth) |
| E5 (可选) | 全组集成 | 四方向正向组合 (`SE + CJ/RE + LS + KD T=1`) | 2.619 | `TBD` | - | - | - | 视算力可选 |
