# `splits/` 数据划分与校验清单说明

本目录存放全组统一锁定的 **ImageNet-1K（ILSVRC 2012）20% 分层训练集 + 完整 50,000 张验证集** 确定性样本清单与 SHA256 校验元数据。

> **重要规范（不可修改）**：本目录所有文件已作为全组唯一数据协议锁死在 `main` 分支中。三位成员无论使用 **Kaggle 免费算力、Google Colab Pro 还是本地 RTX 5070 Ti**，所有受控实验与交叉复现都必须严格读取本目录下的同一份清单，**禁止私自重新抽样或修改**。

---

## 1. 文件清单与校验信息

| 文件名 | 行数 / 样本数 | 作用与格式 | SHA256 校验值 |
| :--- | :---: | :--- | :--- |
| `classes.txt` | 1,000 | ImageNet-1K 按字典序排列的 1,000 个 Synset ID（`wnid`，对应 `torchvision` 官方类别索引 `0..999`） | `70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15` |
| `train_20pct.txt` | 256,000 | 20% 分层训练子集清单（固定 `seed=42`，每类精确抽取 256 张，共 256,000 张） | `7b103aac1f7b0f0382bce157f7318445207721b872ac72aeb1b153a615d3cd28` |
| `val_50k.txt` | 50,000 | ImageNet-1K **完整 50,000 张验证集**清单（依据 `LOC_val_solution.csv` 精确映射到对应 `wnid` 与类别索引） | `f846e8a291a55268fd9b641606ca033c8de2bbf14b3582b7f8396bb06207d101` |
| `dataset_sha256.json` | - | 抽样随机种子、样本总数及上述清单 SHA256 的结构化记录文件 | - |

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

## 2. 生成方式（可完全复现）

由 Kaggle 内置官方竞赛数据集 `imagenet-object-localization-challenge` 通过本项目脚本 `scripts/build_subset_and_tar.py` 生成：

```bash
python scripts/build_subset_and_tar.py \
  --kaggle-root /kaggle/input/imagenet-object-localization-challenge \
  --splits-dir /kaggle/working/splits \
  --samples-per-class 256 \
  --seed 42 \
  --skip-tar
```

---

## 3. 训练与评估时的调用方式

### 方式一：在 Kaggle 上直连内置完整 ImageNet-1K（免下载、免打包）
```bash
python train.py \
  --config configs/e0_baseline.yaml \
  --data-dir /kaggle/input/imagenet-object-localization-challenge \
  --kaggle-raw \
  --split-file splits/train_20pct.txt \
  --val-split-file splits/val_50k.txt
```

### 方式二：在 Colab Pro / 本地 SSD 上配合解压后的标准目录
```bash
python train.py \
  --config configs/e0_baseline.yaml \
  --data-dir /content/imagenet_data \
  --split-file splits/train_20pct.txt \
  --val-split-file splits/val_50k.txt
```

### 评估管线权威校验（官方预训练权重）
```bash
python eval.py \
  --data-dir /kaggle/input/imagenet-object-localization-challenge \
  --kaggle-raw \
  --val-split-file splits/val_50k.txt \
  --official-sanity-check
```
> 若实测 Top-1 ≈ **69.36%**、Top-5 ≈ **88.32%**，即可确认验证集标签映射与预处理与 `torchvision` 官方实现完全一致。
