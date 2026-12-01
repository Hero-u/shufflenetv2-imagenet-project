# `scripts/` 数据准备与结果可视化脚本说明

本目录存放独立运行的工程辅助脚本，涵盖数据集抽样打包、高速并行解压校验以及实验结果自动作图。

---

## 文件清单与用法

### 1. `build_subset_and_tar.py` — 确定性分层抽样与 `.tar` 分片打包
- **作用**：按固定随机种子（默认 `seed=42`）从完整 ImageNet-1K 抽取每类 256 张训练图（256,000 张）+ 完整 50,000 张验证集，生成 `splits/` 清单与 SHA256 摘要，并可选打包为无压缩 `.tar` 分片供方案 A（私有 Kaggle Dataset）或方案 C（共享网盘）分发。
- **支持数据源**：
  - `--kaggle-root`：Kaggle 内置 `imagenet-object-localization-challenge`（自动解析 `LOC_val_solution.csv` 归类验证集）；
  - `--imagenet-root`：标准 ImageFolder 目录（含 `train/<wnid>/` 和 `val/<wnid>/`）。
- **常用命令**：
  ```bash
  # 仅生成 splits/ 清单（占用仅 ~15MB，推荐先跑）
  python scripts/build_subset_and_tar.py \
    --kaggle-root /kaggle/input/imagenet-object-localization-challenge \
    --splits-dir ./splits --samples-per-class 256 --seed 42 --skip-tar

  # 同时打包 ~33GB .tar 分片（需目标磁盘 ≥ 40GB 可用空间）
  python scripts/build_subset_and_tar.py \
    --imagenet-root /path/to/imagenet1k \
    --splits-dir ./splits --out-dir ./imagenet1k_20pct_tar --num-train-shards 8
  ```

### 2. `unpack_tar_dataset.py` — 多线程解压 `.tar` 分片与 SHA256 校验
- **作用**：在 Google Colab Pro（`/content/imagenet_data`）或本地 SSD 上并行解压 `train_*.tar` 与 `val.tar`，支持解压前自动核对 `dataset_sha256.json` 完整性并统计最终 JPEG 数量。
- **常用命令**：
  ```bash
  python scripts/unpack_tar_dataset.py \
    --tar-dir /path/to/tars \
    --out-dir /content/imagenet_data \
    --workers 8 \
    --verify-sha256 splits/dataset_sha256.json
  ```

### 3. `plot_results.py` — 自动生成报告与 PPT 图表
- **作用**：读取 `records/experiment_log.csv` 与 `outputs/*/history.csv`，一键输出三张高分辨率 PNG 图表（全英文坐标标签，避免云端 Linux 缺少中文字体乱码）：
  1. `fig1_top1_top5_comparison.png`：各实验 Top-1 / Top-5 柱状图与相对 E0 增益标注；
  2. `fig2_training_curves.png`：各实验 90 epoch Train Loss 与 Val Top-1 收敛曲线；
  3. `fig3_params_vs_top1.png`：推理参数量 (M) vs Top-1 (%) 权衡散点图。
- **常用命令**：
  ```bash
  python scripts/plot_results.py \
    --log-csv records/experiment_log.csv \
    --outputs-dir ./outputs \
    --fig-dir ./figures
  ```
