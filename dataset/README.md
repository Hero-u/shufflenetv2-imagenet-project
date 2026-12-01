# `dataset/` 数据集与切片管理目录说明

本目录统一管理本项目的 **ImageNet-1K（20% 分层训练集 256,000 张 + 完整 50,000 张验证集）** 样本清单、线下/网络传输的多 GB 切片 `.tar` 归档包以及本地解压后的高速训练目录。

> **重要 Git 规范**：本目录中**仅 `dataset/README.md`、`dataset/splits/*` 与空目录占位 `.gitkeep` 由 Git 追踪**。所有几十 GB 的 `.tar` 切片与解压后的几十万张 `.JPEG` 图片已通过根目录 `.gitignore` 自动忽略，**严禁使用 `git add -f` 强制提交任何大体积数据文件到 GitHub**。

---

## 1. 目录结构说明

```text
dataset/
├── README.md                  # 本说明文档（Git 追踪）
├── splits/                    # 全组锁死的确定性样本清单与 SHA256 校验（Git 追踪，禁止修改）
│   ├── README.md              # 清单格式与校验值详情
│   ├── classes.txt            # 1,000 个 Synset ID（对应 torchvision 类别索引 0..999）
│   ├── train_20pct.txt        # 256,000 张 20% 分层训练样本清单（seed=42，每类 256 张）
│   ├── val_50k.txt            # 50,000 张完整验证集样本清单
│   └── dataset_sha256.json    # 清单及 .tar 切片的 SHA256 校验摘要
├── tars/                      # 【手动放置】多 GB 切片 .tar 归档包（Git 忽略）
│   ├── .gitkeep
│   ├── val.tar                # ~6.3 GB（完整 50,000 张验证图）
│   └── train_00.tar ~ train_04.tar   # 共 ~27 GB（256,000 张训练图）
└── unpacked/                  # 【自动解压生成】高速本地 SSD 训练目录（Git 忽略）
    ├── .gitkeep
    ├── train/<wnid>/*.JPEG    # 解压合并后的 256,000 张训练图
    └── val/<wnid>/*.JPEG      # 解压合并后的 50,000 张验证图
```

---

## 2. 使用方式（按运行设备分场景）

### 场景 A：本地 RTX 5070 Ti（手动移动硬盘拷贝 / 网络下载 `.tar` 切片）

> **环境与快捷入口**：
> - 本地 RTX 5070 Ti（Blackwell `sm_120`，要求 PyTorch >= 2.7 + CUDA 12.8+ / 13.0）请先克隆仓库并统一安装依赖：
>   ```bash
>   git clone https://github.com/Hero-u/shufflenetv2-imagenet-project.git
>   cd shufflenetv2-imagenet-project
>   pip install -r requirements-rtx5070ti.txt
>   ```
> - 随后可以直接在 VS Code / JupyterLab 打开 **`notebooks/04_local_rtx5070ti_train_eval.ipynb`** 一键点选完成以下全部步骤，也可直接在终端运行下述命令：

本地工作站不通过 Git 传大文件，请按以下 4 步直接落地使用：

1. **获取 `.tar` 切片数据（约 33GB）**：
   - 通过**移动硬盘线下拷贝**，或从团队共享的 **Google Drive（`imagenet1k_20pct_tar/`）** 手动下载全部切片文件（`val.tar` + `train_00.tar` ~ `train_04.tar`）；
   - 将这些 `.tar` 文件直接放入本仓库的 `dataset/tars/` 目录下。
2. **高速多线程解压并校验 SHA256（一次性，约 1–3 分钟）**：
   在项目根目录执行：
   ```bash
   # 如已有最新 dataset_sha256.json，建议加上 --verify-sha256 校验传输零损坏
   python scripts/unpack_tar_dataset.py \
     --tar-dir dataset/tars \
     --out-dir dataset/unpacked \
     --workers 8 \
     --verify-sha256 dataset/splits/dataset_sha256.json
   ```
   > 若只是首次本地测试尚未同步 `tar_shards_sha256`，可先去掉 `--verify-sha256` 参数直接解压。解压完成后脚本会自动汇报 `train JPEGs=256000, val JPEGs=50000`。
3. **运行官方预训练权重管线校验（必做，约 1 分钟）**：
   ```bash
   python eval.py \
     --data-dir dataset/unpacked \
     --val-split-file dataset/splits/val_50k.txt \
     --official-sanity-check
   ```
   确认输出 **Top-1 ≈ 69.36%，Top-5 ≈ 88.32%**（`num_samples: 50000`），说明本地数据与评估管线 100% 正常。
4. **启动本地 RTX 5070 Ti 正式受控训练**：
   ```bash
   # 例：运行 E0 基线或成员 C 的 ResNet-50 知识蒸馏（E3a）
   python train.py \
     --config configs/e3a_kd_resnet50.yaml \
     --data-dir dataset/unpacked \
     --split-file dataset/splits/train_20pct.txt \
     --val-split-file dataset/splits/val_50k.txt \
     --output-dir ./outputs \
     --num-workers 8
   ```
   > 解压完成并确认 `dataset/unpacked/` 可用后，如果本地 SSD 空间紧张，可将 `dataset/tars/` 中的 `.tar` 归档包移至移动硬盘冷备份，仅保留 `dataset/unpacked/` 用于训练。

---

### 场景 B：Google Colab Pro（云端从 Google Drive 解压到本地盘）

- 首次打包：使用 `notebooks/01_colab_pack_and_sanity_check.ipynb` 读取 `dataset/splits/` 打包切片存入 Google Drive（`/content/drive/MyDrive/imagenet1k_20pct_tar/`），并直接在 Colab 上测通官方基模 Top-1；
- 日常训练：使用 `notebooks/02_colab_train_eval.ipynb` 每次开机把 Drive 里的 `.tar` 解压到 Colab 本地高速盘 `/content/imagenet_data`（切勿直接从 Drive 读零散小图），训练时同样指定 `--split-file dataset/splits/train_20pct.txt --val-split-file dataset/splits/val_50k.txt`。详见 [docs/COLAB_GUIDE.md](../docs/COLAB_GUIDE.md)。

---

### 场景 C：Kaggle 免费算力（无卡组员，免下载直连）

- 在 Kaggle Notebook（`notebooks/03_kaggle_train_eval.ipynb`）直接挂载官方数据集 `imagenet-object-localization-challenge`，无需向 `dataset/tars/` 拷贝任何数据，训练与评估时直接传入仓库里的 `--kaggle-raw --split-file dataset/splits/train_20pct.txt --val-split-file dataset/splits/val_50k.txt` 即可与本地 5070 Ti 和 Colab 读到 100% 相同的图片。

---

## 3. 传输与完整性核对提醒

- 线下拷贝或网络下载大文件偶发断传损坏时，务必使用 `--verify-sha256 dataset/splits/dataset_sha256.json` 校验；
- 校验 `dataset/splits/` 文本清单本身未被误改，可核对 [dataset/splits/README.md](./splits/README.md) 中的 SHA256 值；
- 提交代码前先跑 `git status`，确认输出中**绝对不会出现** `dataset/tars/*.tar` 或 `dataset/unpacked/` 下的任何图片文件。
