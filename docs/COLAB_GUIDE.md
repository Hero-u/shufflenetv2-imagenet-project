# Google Colab Pro 保姆级操作指南（数据打包、官方基模测试、训练与互验）

本指南覆盖在 **Google Colab Pro + Google Drive** 上完成全部流程的每一步操作：
1. **一次性打包**：按仓库已锁死的 `dataset/splits/` 清单，直接在 Colab 中从 HuggingFace `ILSVRC/imagenet-1k` 逐片筛选打包 20% 训练集 + 完整 50k 验证集（共 6 个 `.tar` 文件，~33GB）并存到 **Google Drive**（方便自己下次复用，也方便手动下载或硬盘拷贝到 RTX 5070 Ti 的 `dataset/tars/`）；
2. **官方基模 Top-1 核验**：直接在 Colab 上运行 `eval.py --official-sanity-check`，验证 50,000 张验证集 Top-1 ≈ **69.36%**、Top-5 ≈ **88.32%**；
3. **日常训练与断点续训**：每次开 Colab 花 3–5 分钟把 Drive 里的 `.tar` 解压到 `/content/imagenet_data` 本地高速盘训练，权重和日志自动回存 Google Drive；
4. **跨成员交叉复现**：一行 `eval.py` 在 Colab 上独立核验其他组员的 `best.pth`。

---

## 一、运行前准备工作（一次性，约 3 分钟）

1. **检查 Google Drive 空间**：确保网盘剩余空间 **≥ 40GB**（打包后的 `val.tar` + `train_00..04.tar` 共约 33GB，外加若干 ~10MB 的模型权重与日志）。
2. **申请 HuggingFace ImageNet-1K 访问权限（免费）**：
   - 登录 HuggingFace，打开 [https://huggingface.co/datasets/ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k)；
   - 点击页面上的 **Agree and access repository** 同意 ImageNet 使用协议（自动立即通过）。
3. **创建 HuggingFace Read Token**：
   - 打开 [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → 点击 **Create new token** → 类型选 **Read** → 复制以 `hf_` 开头的字符串；
   - **推荐**：在 Colab 左侧栏点击钥匙图标（**Secrets**）→ 添加一条密钥，名称填 `HF_TOKEN`，值粘贴刚才的 Token，并打开“Notebook 访问权限”开关（这样无需每次手动粘贴，也不会泄露到 Git）。
4. **确认团队 GitHub 仓库**（`https://github.com/Hero-u/shufflenetv2-imagenet-project.git`，确保 `dataset/splits/classes.txt`、`dataset/splits/train_20pct.txt`、`dataset/splits/val_50k.txt`、`dataset/splits/dataset_sha256.json` 都在 `main` 分支里）。

---

## 二、第一次运行：打包数据到 Google Drive + 测官方基模 Top-1

直接把仓库里的 [notebooks/01_colab_pack_and_sanity_check.ipynb](../notebooks/01_colab_pack_and_sanity_check.ipynb) 上传或从 GitHub 打开到 **Google Colab Pro**（建议选 `L4` 或 `A100` GPU），按顺序运行单元格：

### Step 1：挂载 Drive、拉取代码、加载 `HF_TOKEN`（单元格 1–3）
- 单元格 2 中 `REPO_URL` 已预设为 `https://github.com/Hero-u/shufflenetv2-imagenet-project.git`；
- 确认 `!df -h /content /content/drive` 显示 `/content` 有 ≥ 50GB、`/content/drive` 有 ≥ 40GB 剩余空间。
- 注：Colab 只需运行 `pip install -r requirements.txt`（保留 Colab 预装的 GPU PyTorch），**不要**在 Colab 运行 `requirements-rtx5070ti.txt`。

### Step 2：先打包完整 50k 验证集到 Drive，并立即测官方基模 Top-1（单元格 4–5，总计约 4–6 分钟）
单元格 4 会执行：
```bash
python scripts/pack_from_hf_colab.py \
  --stage val \
  --splits-dir dataset/splits \
  --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
  --tmp-dir /content/hf_tmp \
  --also-unpack-val /content/imagenet_data
```
- 只拉取 HuggingFace 上约 ~6.3GB 的 `validation-*.parquet` 分片，按 `dataset/splits/val_50k.txt` 严格匹配 50,000 张图片，生成 `/content/drive/MyDrive/imagenet1k_20pct_tar/val.tar` 并自动清理临时 Parquet 文件，同时解压一份到 `/content/imagenet_data/val`。

紧接着运行单元格 5，直接在 Colab 上校验官方 `torchvision` 预训练 `ShuffleNetV2 x1.0`：
```bash
python eval.py \
  --data-dir /content/imagenet_data \
  --val-split-file dataset/splits/val_50k.txt \
  --official-sanity-check \
  --batch-size 256 \
  --num-workers 4 \
  --save-json /content/drive/MyDrive/imagenet_shufflenetv2_outputs/official_sanity_check.json
```
- **通过标准**：终端输出 **Top-1 ≈ 69.36%，Top-5 ≈ 88.32%**（`num_samples: 50000`）。
- 这一步通过后，说明验证集标签、类别顺序与 224×224 预处理与官方 100% 一致！（截图或保留 `official_sanity_check.json` 写进实验报告第 1 节。）

### Step 3：逐片打包 20% 训练集到 Google Drive（单元格 6，约 20–35 分钟）
```bash
python scripts/pack_from_hf_colab.py \
  --stage train \
  --splits-dir dataset/splits \
  --out-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
  --tmp-dir /content/hf_tmp
```
- **为什么不会爆盘**：脚本通过 `HfApi.list_repo_files()` 动态发现所有 `train-*.parquet` 分片（每个仅 ~500MB），按组每次只下载 1 个 Parquet 分片、用 `pyarrow` 直接提取清单内图片的原始 JPEG 字节写入本地暂存 `.tar` 后**立刻删除该 Parquet 分片**，每凑齐一组（~5.4GB）写成 `train_0i.tar` 存入 Google Drive。全程 Colab 本地盘峰值仅 ~6–8GB。
- **支持断连续传**：每完成 1 个分片会在 Drive 目录生成 `.train_0i.tar.done` 标记。万一中途断连，重新运行同一条命令会自动跳过已完成的 `.tar` 分片！
- 完成后，Google Drive 的 `/MyDrive/imagenet1k_20pct_tar/` 下会整齐存放：
  - `val.tar`（~6.3GB，50,000 张）
  - `train_00.tar` ~ `train_04.tar`（共 ~27GB，256,000 张）
  - `splits/dataset_sha256.json`（含全部 6 个 `.tar` 的 SHA256 校验值）

### Step 4：如何下载或分享给组员？
- **你自己本地下载**：在浏览器打开 Google Drive 的 `imagenet1k_20pct_tar` 文件夹，逐个下载 6 个 `.tar` 文件即可（每个仅 5–6GB，比下载 150GB 原包或百万小文件快无数倍）。
- **分享或线下硬盘拷贝给本地 RTX 5070 Ti**：右键共享 `imagenet1k_20pct_tar` 文件夹链接或用移动硬盘拷贝这 6 个 `.tar` 文件，放入本仓库的 `dataset/tars/` 后按 [dataset/README.md](../dataset/README.md) 解压到 `dataset/unpacked/`，即可保证三端图片 **100% 字节级一致**！
- **别忘了**：把更新后的 `dataset_sha256.json`（含 `tar_shards_sha256`）同步提交回 GitHub `main` 分支的 `dataset/splits/dataset_sha256.json`。

---

## 三、日常训练流程（含首次跑基线 `E0` 的 4 步实操）

> **首次跑共享基线 `E0` 前**：先在本地执行 `git push origin main`，确保 GitHub `main` 是最新干净 commit（无需新建分支，直接用 `BRANCH = "main"` 即可；后续四位成员各自的改进实验再切 `feat/member-a/b/c/d-*` 分支）。`E0` 全组只跑 **1 遍**（已完成：`54.470%`），其他组员无需重跑。

打开 [notebooks/02_colab_train_eval.ipynb](../notebooks/02_colab_train_eval.ipynb)（推荐 GPU 选 `A100`，其次 `L4`）：

1. **挂载 Drive & 拉取代码分支**（单元格 1–2）：跑 `E0` 保持 `BRANCH = "main"`；跑成员改进前务必先将代码与 YAML `git commit && git push` 到对应分支，避免 Commit Hash 带 `-dirty`。
2. **高速解压 `.tar` 到 Colab 本地 SSD**（单元格 3，约 3–5 分钟）：
   ```bash
   python scripts/unpack_tar_dataset.py \
     --tar-dir /content/drive/MyDrive/imagenet1k_20pct_tar \
     --out-dir /content/imagenet_data \
     --workers 8
   ```
   > **铁律**：永远从 `/content/imagenet_data`（Colab 本地 NVMe）训练，**绝不把图片解压在 Google Drive 里直接读取**！已完成过官方基模 69.348% 校验后，**直接跳过单元格 4**。
3. **启动受控训练**（单元格 5）：
   修改 `CONFIG = "configs/e0_baseline.yaml"`（或 `e1a_se_all.yaml` 等），训练结果会自动保存到 Google Drive 的 `/content/drive/MyDrive/imagenet_shufflenetv2_outputs/<实验编号>/`：
   - `best.pth`（约 **18–21 MB**，验证集最高 Top-1 权重）
   - `last.pth`（约 **18–21 MB**，每轮覆盖保存，用于断点续训）
   - `history.csv`（每轮 Train/Val 曲线数据，约 5KB）
   - `summary.json` 与追加写入 `experiment_log.csv`
4. **若训练中途 Colab 断连**：重新打开 Notebook，执行单元格 1–3 解压本地盘数据后，在单元格 5 填写：
   ```python
   RESUME_CKPT = "/content/drive/MyDrive/imagenet_shufflenetv2_outputs/E0/last.pth"
   ```
   运行即可从中断的下一个 epoch 无缝继续，训练累计耗时与最佳精度全部自动继承！
5. **实验结束回传 Git 与最佳权重提交**：
   - 把 Drive 中 `experiment_log.csv` 新增行合并进仓库 `records/experiment_log.csv`，并将精简的 `outputs/<实验编号>/{best.pth,history.csv,summary.json,config_used.yaml}`（`best.pth` 仅约 17.6–20.2 MB，冗余的 `last.pth` 仍由 `.gitignore` 忽略）一起提交推送到 GitHub，方便组员 `git pull` 后直接跑 `eval.py` 交叉复现；
   - **提醒组员**：做改进实验时一律从随机初始化跑满 60 epoch，**切勿加载 `E0/best.pth` 继续微调**。

---

## 四、常见问题排查（FAQ）

- **Q1：运行 `pack_from_hf_colab.py` 报 `401 Unauthorized` 或 `403 Forbidden`？**
  - 检查两件事：① 是否已在网页端打开 `ILSVRC/imagenet-1k` 点击了 **Agree and access repository**；② `HF_TOKEN` 是否是同一账号创建的 Read Token 且前后没有多余空格。
- **Q2：Google Drive 提示空间不足？**
  - 全部 6 个 `.tar` 约需 **33.5GB**。如果个人免费 Drive（15GB）不够，需要升级 Google One（100GB 套餐）或使用学校空间更大的 Google Drive；打包前可先运行 `!df -h /content/drive` 确认。
- **Q3：A100 vs L4 训练 60 epoch 大概多久？**
  - `ShuffleNetV2 x1.0` 在 256,000 张图（224×224，AMP fp16 + `channels_last` + 分段验证，batch size 256，`num_workers=8`）上：A100 约 **1.5–2.3 小时**，L4 约 **3.0–4.2 小时**（带 ResNet-50 教师蒸馏的 E3a/E3b 约增加 35%–40% 耗时）。
- **Q4：如何用 Colab 独立复现评估其他组员（如 5070 Ti 或 Kaggle）的权重？**
  - 把组员的 `best.pth` 放到 Drive，在 `02_colab_train_eval.ipynb` 单元格 3 解压完 `/content/imagenet_data`（或只解压 `val.tar` 仅需 30 秒！）后运行单元格 6 的 `eval.py` 即可，全程无需询问原作者任何细节。
