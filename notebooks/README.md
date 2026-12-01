# `notebooks/` 云端启动器说明（Google Colab Pro 为主 + Kaggle 可选）

本目录仅存放**轻量级云端启动 Notebook**，核心模型、数据与训练逻辑全部封装在根目录与 `src/` 的 `.py` 脚本中，从而保证 Git Diff 清晰、Commit Hash 可追溯、三端运行逻辑完全一致。

---

## 文件清单与适用场景

| Notebook 文件 | 适用平台 | 核心用途与用法 |
| :--- | :---: | :--- |
| **`01_colab_pack_and_sanity_check.ipynb`**（推荐首选） | **Google Colab Pro** | **一次性数据打包与官方基模核验入口**：直接读取仓库已锁死的 `dataset/splits/` 清单，动态发现 HuggingFace `ILSVRC/imagenet-1k` 的 Parquet 分片（每片 ~500MB）并逐片筛选打包 `val.tar` + `train_00..04.tar`（共 ~33GB）存入 **Google Drive**（峰值本地盘仅 ~6–8GB、支持断连续传），并在 Colab 上直接跑通 `eval.py --official-sanity-check` 验证 Top-1 ≈ **69.36%**。详细步骤见 [docs/COLAB_GUIDE.md](../docs/COLAB_GUIDE.md)。 |
| **`02_colab_train_eval.ipynb`**（日常主入口） | **Google Colab Pro** | **Colab Pro 日常训练与交叉验证启动器**：默认从 Google Drive 将 6 个 `.tar` 分片并行解压到 `/content/imagenet_data` 本地高速盘（约 3–5 分钟，**切勿直接读 Drive 零散小图**），支持断点续训（`RESUME_CKPT`），权重与日志实时回写到 Drive 防止断连丢失。 |
| `03_kaggle_train_eval.ipynb`（组员可选） | **Kaggle 免费 GPU (T4×2)** | **无卡组员零下载训练与互验启动器**：直接挂载官方内置 `imagenet-object-localization-challenge` + 仓库同一份 `dataset/splits/*.txt`，开启 `--kaggle-raw --multi-gpu` 直接开跑，支持跨 12 小时会话断点续训。 |
| `01_kaggle_pack_subset.ipynb`（已归档） | Kaggle | 仅保留作为最初生成 `dataset/splits/*.txt` 抽样清单的历史留档；数据打包与官方基模测试现已统一在 Colab 的 `01_colab_pack_and_sanity_check.ipynb` 完成。 |

---

## 使用前必改项

打开任意 Notebook 后，先修改顶部单元格中的 2–3 个变量：
1. `REPO_URL`：改成你们小组的 GitHub 仓库地址；
2. `BRANCH`：改成你负责的分支（如 `main` 或 `feat/member-a-attention`）；
3. `CONFIG`：改成当前要跑的配置文件（如 `configs/e0_baseline.yaml`）。
