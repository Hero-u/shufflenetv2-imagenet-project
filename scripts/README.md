# `scripts/` 数据准备与结果可视化脚本说明

本目录存放独立运行的工程辅助脚本，涵盖 **Colab 直接打包至 Google Drive**、本地/Kaggle 抽样备份、高速并行解压校验以及实验结果自动作图。

---

## 文件清单与用法

### 1. `pack_from_hf_colab.py`（主流程）— Colab 按锁死清单从 HuggingFace Parquet 逐片打包存 Google Drive
- **作用**：读取仓库已锁死的 `dataset/splits/val_50k.txt`（50,000 张）与 `dataset/splits/train_20pct.txt`（256,000 张），通过 `HfApi.list_repo_files()` 动态发现 HuggingFace `ILSVRC/imagenet-1k` 的 Parquet 分片（每片仅 ~500MB，亦兼容 `.tar.gz`），逐片读取原始 JPEG 字节、只筛选清单内图片打包为无压缩 `.tar` 分片（`val.tar` + `train_00.tar`~`train_04.tar`，共 ~33GB）存入 Google Drive，并立即删除临时分片（Colab 峰值本地盘仅 ~6–8GB，支持分片级断连续传）。
- **常用命令**（详细图文教程见 [docs/COLAB_GUIDE.md](../docs/COLAB_GUIDE.md)）：
  ```bash
  # 第一步：先打包 val.tar (~6.3GB) 存 Google Drive，并同步解压一份到 Colab 本地盘立刻测官方基模 Top-1
  python scripts/pack_from_hf_colab.py \
    --stage val \
    --splits-dir dataset/splits \
    --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
    --tmp-dir /content/hf_tmp \
    --also-unpack-val /content/imagenet_data

  # 第二步：逐包打包 train_00.tar ~ train_04.tar (~27GB) 存 Google Drive（断连重跑自动跳过已完成分片）
  python scripts/pack_from_hf_colab.py \
    --stage train \
    --splits-dir dataset/splits \
    --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
    --tmp-dir /content/hf_tmp
  ```

### 2. `unpack_tar_dataset.py` — 多线程解压 `.tar` 分片与 SHA256 校验
- **作用**：在本地 RTX 5070 Ti（`dataset/tars/` → `dataset/unpacked/`）或 Google Colab Pro（Google Drive → `/content/imagenet_data`）并行解压 `val.tar` 与 `train_00..04.tar`，支持解压前自动核对 `dataset/splits/dataset_sha256.json` 完整性并统计最终 JPEG 数量。
- **常用命令**：
  ```bash
  # 本地 RTX 5070 Ti（详见 dataset/README.md）
  python scripts/unpack_tar_dataset.py \
    --tar-dir dataset/tars \
    --out-dir dataset/unpacked \
    --workers 8 \
    --verify-sha256 dataset/splits/dataset_sha256.json
  ```

### 3. `build_subset_and_tar.py`（清单生成源/本地备份工具）
- **作用**：用于从完整 ImageNet-1K 原始目录（`--kaggle-root` 或 `--imagenet-root`）按固定 `seed=42` 生成 `dataset/splits/*.txt` 清单或离线打包 `.tar`。本组 `dataset/splits/*.txt` 已锁死在仓库中，日常无需再次运行；仅作清单复现留档与本地已有完整 ImageNet-1K 目录时的备用工具。

### 4. `plot_results.py` — 自动生成报告与 PPT 图表（可读标签 + 独立复用命名）
- **作用**：读取 `records/experiment_log.csv` 与 `outputs/*/history.csv`，自动使用直观的模型名称作为图例与坐标标签（如 `ShuffleNetV2 x1.0 Baseline`、`+ SE (Stages 2–4, r=8)`、`+ ECA (Stages 2–4, 消融)`，不再使用难以理解的裸编号），一键输出 5 张按用途独立命名的高分辨率 PNG 图表：
  1. `shufflenetv2_accuracy_comparison.png`：各实验 Top-1 / Top-5 柱状图与相对 Baseline 增益标注；
  2. `shufflenetv2_train_loss_curve.png`：独立 60 epoch Train Loss 收敛曲线（方便单图插进报告/PPT）；
  3. `shufflenetv2_val_top1_curve.png`：独立 60 epoch 完整 50k Val Top-1 收敛曲线；
  4. `shufflenetv2_train_val_curves_combined.png`：Train Loss 与 Val Top-1 双联对比总图；
  5. `shufflenetv2_params_vs_top1_tradeoff.png`：推理参数量 (M) vs Val Top-1 (%) 权衡散点图。
- **常用命令**：
  ```bash
  python scripts/plot_results.py \
    --log-csv records/experiment_log.csv \
    --outputs-dir ./outputs \
    --fig-dir ./figures
  ```
