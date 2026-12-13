# 成员 D 完整操作流程：从 Google Drive 数据集到 E4a/E4b 实验

本文把 **团队共享的 Google Drive 数据集** 与 **GitHub 仓库** 串成一条完整链路，供成员 D 在本地 Windows 机器上一路走通。

- 数据集（Google Drive）：`imagenet1k_20pct_tar/`
  https://drive.google.com/drive/folders/1a2GLmt2fgM1EmXQluAS7j8zhxCROpxWP?usp=sharing
- 代码仓库（GitHub）：https://github.com/Hero-u/shufflenetv2-imagenet-project
- 你的分支：`feat/member-d-reg-report`
- 你负责：方向 D（Label Smoothing / Dropout 损失正则 + `E0b` 受控对照）+ 数据核验 + 报告统稿 + PPT 排版汇总与 Q&A 协同答辩

---

## 0. 先看磁盘（关键前提）

| 盘符 | 可用空间 | 说明 |
|:---:|---:|---|
| C: | ~1.4 GB | **不够**，绝对不要把数据放这里 |
| D: | ~96 GB | 可用 |
| E: | ~202 GB | **推荐**，空间最充裕 |

数据量：6 个 `.tar` 压缩包约 **33.8 GB**；解压后约 **40 GB**（256,000 张训练图 + 50,000 张验证图）。
所以：**压缩包 + 解压目录合计约 75 GB**，请统一放 E 盘。

> 本机已装好训练环境在 `E:\venvs\shufflenet`，下文命令里的 `python` 可理解为
> `E:\venvs\shufflenet\Scripts\python.exe`（先激活环境则直接用 `python`）。

---

## 1. 克隆代码仓库（已完成则跳过）

```bash
git clone https://github.com/Hero-u/shufflenetv2-imagenet-project.git
cd shufflenetv2-imagenet-project
```

你本地已经在 `C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project`，
且已切到 `feat/member-d-reg-report` 分支。开始任何实验前先同步：

```bash
git checkout feat/member-d-reg-report
git fetch origin
git merge origin/main
```

---

## 2. 下载 Google Drive 的 6 个 tar 包

### 2.1 下载到哪里

统一放 **E 盘**，建议目录：

```
E:\imagenet1k_20pct_tar\
├── train_00.tar  (5.56 GB)
├── train_01.tar  (5.53 GB)
├── train_02.tar  (5.50 GB)
├── train_03.tar  (5.59 GB)
├── train_04.tar  (5.35 GB)
├── val.tar       (6.28 GB)
└── splits\       (校验清单，几 MB)
```

### 2.2 方式一：浏览器手动下载（最稳，推荐）

打开上面的 Google Drive 链接，逐个勾选 6 个 `.tar` 文件 → 右键「下载」。
浏览器下载大文件支持断点续传，断网也不怕。下载后移动到 `E:\imagenet1k_20pct_tar\`。

> 注意：Google Drive 对超大文件夹打包下载经常失败，**逐个文件下载更可靠**。

### 2.3 方式二：gdown 命令行下载（适合无人值守）

已在本机隔离环境装好 `gdown 6.5.2`，路径：
`C:\Users\DELL\.workbuddy\binaries\python\envs\default\Scripts\gdown.exe`

**⚠️ Windows 坑**：不要用 `/e/` 这种 Git Bash 路径传给 gdown，它会被解析成 `C:\e\`（C 盘！）。
必须用 Windows 原生路径 `E:\...`，且用双引号包住。

单个文件下载示例（推荐逐个下，可控）：

```powershell
# 在 PowerShell 中执行（不是 Git Bash）
$GD = "C:\Users\DELL\.workbuddy\binaries\python\envs\default\Scripts\gdown.exe"
& $GD "https://drive.google.com/uc?id=1AaCxtM_GdOsXOhUTvqMLXfW5GvmcYdzC" -O "E:\imagenet1k_20pct_tar\train_00.tar"
```

各文件的 Google Drive ID（从共享文件夹解析得到）：

| 文件 | File ID | 大小 |
|:---|:---|---:|
| train_00.tar | `1AaCxtM_GdOsXOhUTvqMLXfW5GvmcYdzC` | 5.96 GB |
| train_01.tar | `10N-Xt0RVqT6LKf0LBILuUuxItBttrGjp` | 5.53 GB |
| train_02.tar | `1VRpaMJNutJvKy4voT6m3CJI0Pjf2cUA7` | 5.50 GB |
| train_03.tar | `18sd20Zsh_wXnRh61OtSu0mHYi-0Wejg2` | 5.59 GB |
| train_04.tar | `1KBdBt2iitqA8XbXrCKJ0sR4UXkjjNePu` | 5.35 GB |
| val.tar | `1hsHn4bVcXQ1YFz_S39xHYUaKgtiUNALW` | 6.28 GB |

splits 小文件夹（校验清单）的 ID：`1pP9MxL5icdiOxvjlmoOio9d2-UU-GDDP`

> gdown 支持 `--continue` 断点续传；下载中断后加该参数重跑即可。

### 2.4 下载校验清单（必做）

数据集里的 `splits/` 文件夹要和仓库里的 `dataset/splits/` **字节级一致**。下载后核对：

```bash
# 用仓库里锁定的清单作为权威，比对下载来的清单
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project
certutil -hashfile E:\imagenet1k_20pct_tar\splits\train_20pct.txt SHA256
certutil -hashfile dataset\splits\train_20pct.txt SHA256
```

两者 SHA256 应一致（权威值见 `dataset/splits/README.md`）：
- `train_20pct.txt`：`7b103aac1f7b0f0382bce157f7318445207721b872ac72aeb1b153a615d3cd28`
- `val_50k.txt`：`f846e8a291a55268fd9b641606ca033c8de2bbf14b3582b7f8396bb06207d101`
- `classes.txt`：`70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15`

> 如果一致，**直接用仓库里的 `dataset/splits/`**，不要覆盖它（仓库里的是全组唯一权威）。

---

## 3. 校验 tar 包完整性（成员 D 的数据核验职责）

仓库里的 `dataset/splits/dataset_sha256.json` 记录了 6 个 tar 的 SHA256。
解压脚本会自动校验，但也可以先手动抽查：

```powershell
certutil -hashfile E:\imagenet1k_20pct_tar\train_00.tar SHA256
# 对照 dataset\splits\dataset_sha256.json 中 tar_shards_sha256 对应值
```

> 这一步是成员 D「全组数据核验」的核心交付物之一，建议把核验结果记进实验报告。

---

## 4. 把 tar 放进仓库的 dataset/tars/（软链接方式，省 34GB 拷贝）

仓库脚本默认读 `dataset/tars/`。你有两个选择：

**方式 A（省空间，推荐）**：用 Windows 目录联接（junction）把仓库的 `dataset/tars` 指向 E 盘目录，不用复制 34GB：

```powershell
# 先删掉仓库里占位的空 tars 目录（里面有 .gitkeep，先移走）
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project
rmdir dataset\tars
cmd /c mklink /J dataset\tars E:\imagenet1k_20pct_tar
```

**方式 B（简单直接）**：把 6 个 tar 物理复制到 `dataset/tars/`（需要 E 盘再腾 34GB，但 E 盘够）。

> 无论哪种，`.gitignore` 已忽略 `dataset/tars/*.tar`，**绝不会**被 git 提交，放心。

---

## 5. 高速解压到 dataset/unpacked/

在项目根目录执行（Windows 用 PowerShell / Git Bash 均可，注意路径用相对路径）：

```bash
python scripts/unpack_tar_dataset.py \
  --tar-dir dataset/tars \
  --out-dir dataset/unpacked \
  --workers 8 \
  --verify-sha256 dataset/splits/dataset_sha256.json
```

成功标志（脚本最后一行）：
```
Done! Unified dataset ready at dataset/unpacked: total=306000 (train JPEGs=256000, val JPEGs=50000)
```

> 如果 `dataset_sha256.json` 里还没记录 tar 的哈希（TBD），先去掉 `--verify-sha256` 直接解压。

解压后目录结构：
```
dataset/unpacked/
├── train/<wnid>/*.JPEG   # 256,000 张
└── val/<wnid>/*.JPEG     # 50,000 张
```

---

## 6. 安装 Python 依赖 + 校验评估管线

### 6.1 安装依赖（已完成 ✅）

> **重要更正**：本机实际是 **RTX 3060 Laptop GPU**（Ampere，算力 8.6），不是 5070 Ti。
> 因此**不需要** `requirements-rtx5070ti.txt`。环境已装好，详见 `docs/LOCAL_ENV_SETUP.md`。
>
> - 虚拟环境：`E:\venvs\shufflenet`（Python 3.13.6）
> - torch 2.13.0+cu126 / torchvision 0.28.0+cu126
> - GPU 实测可用，项目模型前向通过

如果需要在其他机器重装，参考 `docs/LOCAL_ENV_SETUP.md` 里的 curl 下载法（避免 C 盘爆盘）。
激活环境：

```powershell
E:\venvs\shufflenet\Scripts\Activate.ps1
```

### 6.2 官方预训练权重校验（必做，约 1-2 分钟）

确认数据解压正确、标签映射无误：

```bash
python eval.py \
  --data-dir dataset/unpacked \
  --val-split-file dataset/splits/val_50k.txt \
  --official-sanity-check
```

预期输出：`Top-1 ≈ 69.36%, Top-5 ≈ 88.32%`（`num_samples: 50000`）。
误差在 0.02% 以内说明数据 100% 正常。

---

## 7. 跑成员 D 的实验（E4a / E4b）

**铁律**：从随机初始化（from scratch, `seed=42`）跑满 60 epoch，**禁止**加载 `E0/best.pth` 微调。
每次正式训练前先 `git commit && git push`（避免记录里出现 `-dirty`）。

### 7.1 E4a：Label Smoothing (0.1) —— 你的主实验

```bash
# 提交配置后再训练
git add configs/e4a_label_smoothing.yaml
git commit -m "exp(e4a): configure label smoothing 0.1"
python scripts/fix_git_refs.py    # ← 本机必做（见第 9 节）
git push

# 正式训练
python train.py \
  --config configs/e4a_label_smoothing.yaml \
  --data-dir dataset/unpacked \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt \
  --output-dir ./outputs \
  --num-workers 8
```

### 7.2 E4b：Classifier Dropout (0.2) —— 可选消融

```bash
python train.py \
  --config configs/e4b_dropout_ablation.yaml \
  --data-dir dataset/unpacked \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt \
  --output-dir ./outputs \
  --num-workers 8
```

> 单组 60 epoch 在 RTX 5070 Ti 上约 6-8 小时；Kaggle T4×2 约 4.5-6.5 小时。
> 可加 `--multi-gpu` 多卡，或 `--resume outputs/E4a/last.pth` 断点续训。

### 7.3 实验结束后回传结果

```bash
git add records/experiment_log.csv outputs/E4a/
git commit -m "results(e4a): log E4a 60ep metrics and best.pth"
python scripts/fix_git_refs.py
git push
```

然后在 GitHub 上提 PR：`feat/member-d-reg-report` → `main`，由其他成员交叉复现后再 Merge。

---

## 8. 交叉复现（互验其他成员的实验）

拿到对方的 `best.pth` 后，任意实验一条命令复核：

```bash
python eval.py \
  --config configs/e1a_se_all.yaml \
  --ckpt ./outputs/E1a/best.pth \
  --data-dir dataset/unpacked
```

---

## 9. ⚠️ 本机 Git 特殊坑（每次提交后必做）

本机便携版 Git 写带斜杠的分支引用（`feat/member-d-reg-report`）有 bug：
每次 `git commit` 会删除 loose ref 但不重建，导致 HEAD 停在旧 commit。

**每次 commit 后立刻执行**：

```bash
python scripts/fix_git_refs.py
```

详见 `docs/MEMBER_D_QUICKSTART.md`。

---

## 10. 一图流总览

```
Google Drive 数据集           GitHub 仓库
(6 个 tar, 33.8GB)            (代码 + splits 清单)
        │                            │
   下载到 E:\                    clone + 切分支
        │                            │
   certutil 校验 SHA256  ←→  比对 dataset/splits/
        │                            │
   mklink /J 到 dataset/tars/        │
        │                            │
   unpack_tar_dataset.py 解压到 dataset/unpacked/
        │
   eval.py --official-sanity-check  (Top-1≈69.36%)
        │
   pip install -r requirements-rtx5070ti.txt
        │
   train.py --config configs/e4a_label_smoothing.yaml
        │
   git commit + fix_git_refs.py + push → PR 合并 main
        │
   写报告 + 做 PPT（成员 D 收尾）
```
