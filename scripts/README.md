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

### 4. `plot_results.py` — 自动生成报告与 PPT 图表
- **作用**：读取 `records/experiment_log.csv` 与 `outputs/*/history.csv`，一键输出三张高分辨率 PNG 图表（全英文坐标标签，避免云端 Linux 缺少中文字体乱码）：
  1. `fig1_top1_top5_comparison.png`：各实验 Top-1 / Top-5 柱状图与相对 E0 增益标注；
  2. `fig2_training_curves.png`：各实验 60 epoch Train Loss 与 Val Top-1 收敛曲线（自动兼容分段验证稀疏点）；
  3. `fig3_params_vs_top1.png`：推理参数量 (M) vs Top-1 (%) 权衡散点图。
- **常用命令**：
  ```bash
  python scripts/plot_results.py \
    --log-csv records/experiment_log.csv \
    --outputs-dir ./outputs \
    --fig-dir ./figures
  ```
