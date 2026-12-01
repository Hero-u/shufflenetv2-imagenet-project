# `notebooks/` 云端启动器说明（Kaggle & Google Colab Pro）

本目录仅存放**轻量级云端启动 Notebook**，核心模型、数据与训练逻辑全部封装在根目录与 `src/` 的 `.py` 脚本中，从而保证 Git Diff 清晰、Commit Hash 可追溯、三端运行逻辑完全一致。

---

## 文件清单与适用场景

| Notebook 文件 | 适用平台 | 核心用途与用法 |
| :--- | :---: | :--- |
| `01_kaggle_pack_subset.ipynb` | **Kaggle** | **一次性初始化工具**：挂载官方竞赛数据集 `imagenet-object-localization-challenge`，生成锁死的 `splits/` 清单（加 `--skip-tar` 仅占 ~15MB），并用官方预训练 ShuffleNetV2 x1.0 跑通 `eval.py --official-sanity-check` 验证 50k 验证集 Top-1 ≈ 69.36%。 |
| `02_colab_train_eval.ipynb` | **Google Colab Pro** | **Colab Pro 训练与互验启动器**：支持方案 A（通过 Kaggle API 把私有 `.tar` 数据集直拉到 `/content/` 本地高速盘，不占 Google Drive）与方案 C（从 Drive 拷贝 `.tar` 到 `/content/` 解压）。**切勿直接读 Drive 零散小图**；权重与 CSV 日志实时回写到 Drive 防止断连丢失。 |
| `03_kaggle_train_eval.ipynb` | **Kaggle 免费 GPU (T4×2)** | **Kaggle 零下载训练与互验启动器**：直接挂载官方内置 `imagenet-object-localization-challenge` + 仓库 `splits/*.txt`，开启 `--kaggle-raw --multi-gpu` 直接开跑；支持填写 `RESUME_CKPT` 跨 12 小时会话断点续训。 |

---

## 使用前必改项

打开任意 Notebook 后，先修改顶部单元格中的 2–3 个变量：
1. `REPO_URL`：改成你们小组的 GitHub 仓库地址；
2. `BRANCH`：改成你负责的分支（如 `feat/member-a-attention`）；
3. `CONFIG`：改成当前要跑的配置文件（如 `configs/e0_baseline.yaml`）。
