# `dataset/splits/` 数据划分与校验清单说明

本目录存放全组统一锁定的 **ImageNet-1K（ILSVRC 2012）20% 分层训练集 + 完整 50,000 张验证集** 确定性样本清单与 SHA256 校验元数据（隶属 [dataset/](../README.md) 目录）。

> **重要规范（不可修改）**：本目录所有文件已作为全组唯一数据协议锁死在 `main` 分支中。四位成员无论使用 **Google Colab Pro、本地 RTX 5070 Ti 还是 Kaggle 免费算力**，所有受控实验与交叉复现都必须严格读取本目录下的同一份清单，**禁止私自重新抽样或修改**。

---

## 1. 文件清单与校验信息

| 文件名 | 行数 / 样本数 | 作用与格式 | SHA256 校验值 |
| :--- | :---: | :--- | :--- |
| `classes.txt` | 1,000 | ImageNet-1K 按字典序排列的 1,000 个 Synset ID（`wnid`，对应 `torchvision` 官方类别索引 `0..999`） | `70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15` |
| `train_20pct.txt` | 256,000 | 20% 分层训练子集清单（固定 `seed=42`，每类精确抽取 256 张，共 256,000 张） | `7b103aac1f7b0f0382bce157f7318445207721b872ac72aeb1b153a615d3cd28` |
| `val_50k.txt` | 50,000 | ImageNet-1K **完整 50,000 张验证集**清单（精确映射到对应 `wnid` 与官方类别索引 `0..999`） | `f846e8a291a55268fd9b641606ca033c8de2bbf14b3582b7f8396bb06207d101` |
| `dataset_sha256.json` | - | 抽样随机种子、样本总数、清单 SHA256 及 `.tar` 切片 SHA256 的结构化记录文件 | - |

### 清单行格式示例（Tab 分隔：`<相对路径>\t<类别索引>\t<Synset ID>`）

- `train_20pct.txt`：
  ```text
  train/n01440764/n01440764_10027.JPEG	0	n01440764
  train/n01440764/n01440764_10042.JPEG	0	n01440764
  ```
- `val_50k.txt`：
  ```text
  val/n01751748/ILSVRC2012_val_00000001.JPEG	65	n01751748
  val/n09193705/ILSVRC2012_val_00000002.JPEG	970	n09193705
  ```

---

## 2. 清单来源与数据打包方式

- **清单生成来源（已锁死）**：由官方 ILSVRC2012 元数据按 `seed=42` 分层每类抽取 256 张生成，已提交固定在仓库中，后续不再重新抽样。
- **数据打包主流程（Google Colab → Google Drive → 线下硬盘/网盘下载至 `dataset/tars/`）**：通过 `notebooks/01_colab_pack_and_sanity_check.ipynb`（调用 `scripts/pack_from_hf_colab.py`）严格按照本目录 `val_50k.txt` 与 `train_20pct.txt` 从 HuggingFace `ILSVRC/imagenet-1k` 逐片筛选打包出 `val.tar` 与 `train_00.tar`~`train_04.tar`（共 ~33GB）并上传保存到 Google Drive（详见 [dataset/README.md](../README.md) 与 [docs/COLAB_GUIDE.md](../../docs/COLAB_GUIDE.md)）。

---

## 3. 训练与评估时的调用方式

### 方式一：本地 RTX 5070 Ti（手动把切片放入 `dataset/tars/` 并解压到 `dataset/unpacked/`）
```bash
# 1) 官方预训练权重管线核验（预期 Top-1 ≈ 69.36%，Top-5 ≈ 88.32%）
python eval.py \
  --data-dir dataset/unpacked \
  --val-split-file dataset/splits/val_50k.txt \
  --official-sanity-check

# 2) 启动正式训练
python train.py \
  --config configs/e0_baseline.yaml \
  --data-dir dataset/unpacked \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt
```

### 方式二：Google Colab Pro（从 Google Drive 解压 `.tar` 到 `/content/imagenet_data`）
```bash
python train.py \
  --config configs/e0_baseline.yaml \
  --data-dir /content/imagenet_data \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt
```

### 方式三（成员 B / 成员 D 可选）：Kaggle 免费算力直连内置完整 ImageNet-1K
```bash
python train.py \
  --config configs/e2a_aug_color_erase.yaml \
  --data-dir /kaggle/input/imagenet-object-localization-challenge \
  --kaggle-raw \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt \
  --multi-gpu
```
