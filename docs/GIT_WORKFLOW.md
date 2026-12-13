# 4 人 Git 协作与 Commit Hash 记录规范

课程要求“使用 Git 管理代码；每次正式实验必须记录 commit hash；每位成员独立分支演进并支持互验”。请全组严格遵守下述极简流程：

## 1. 仓库初始化（由 1 人执行一次）

```bash
cd shufflenetv2-imagenet-project
git init -b main
git add .
git commit -m "chore: initialize clean ShuffleNetV2 ImageNet-1K project scaffold"
git remote add origin https://github.com/Hero-u/shufflenetv2-imagenet-project.git
git push -u origin main
```

组员克隆仓库：
```bash
git clone https://github.com/Hero-u/shufflenetv2-imagenet-project.git
cd shufflenetv2-imagenet-project
# 云端/通用环境：pip install -r requirements.txt
# 本地 RTX 5070 Ti（CUDA 12.8+/13.0）：pip install -r requirements-rtx5070ti.txt
```

在 Colab Pro 上完成 `.tar` 打包存入 Google Drive 后，把更新了 `tar_shards_sha256` 的 `dataset/splits/dataset_sha256.json` 同步提交回 `main` 分支（注意：**不要修改或重新生成 `classes.txt` / `train_20pct.txt` / `val_50k.txt`**，也**绝不要提交 `dataset/tars/` 或 `dataset/unpacked/` 下的任何大文件**）：
```bash
git add dataset/splits/dataset_sha256.json
git commit -m "data: record SHA256 digests for Colab-packed Google Drive tar shards"
git push origin main
```

## 2. 基线 `E0` 与成员分支命名规范

- **共享基线 `E0`（全组只跑 1 遍，成员 A 已完成）**：直接基于干净 `main` 分支启动训练，结果已合入 `main`。
- **四位成员的改进实验（方向 A/B/C/D 与成员 A/B/C/D 一一对应，必须独立切分支，禁止多人直接向 `main` 强推）**：
  - 成员 A · 刘豪杰（`Hero-u`，方向 A · 结构注意力，已完成）：`git checkout -b feat/member-a-attention`
  - 成员 B · 彭伟鑫（`Milan`，方向 B · 数据增强，已完成）：`git checkout -b feat/member-b-augmentation`
  - 成员 C · 王振宇（`birdCN`，方向 C · 知识蒸馏，已完成）：`git checkout -b feat/member-c-kd`
  - 成员 D · 张鑫炜（`HHH-321`，方向 D · 损失正则 + 报告统稿与 PPT 排版，已完成）：`git checkout -b feat/member-d-reg-report`
- **接力训练原则**：组员切出自己的分支后，直接基于 `main` 的统一 60 epoch 配方**从随机初始化（from scratch）**启动对应 YAML 实验，**绝不加载 `E0/best.pth` 继续微调**。

## 3. 正式实验前的黄金法则（防止 `-dirty` Commit）

`train.py` 会自动读取 `git rev-parse --short HEAD` 并检查工作区是否有未提交修改。跑任何正式实验前务必先提交：
```bash
git status
git add configs/ src/
git commit -m "exp(e1a): configure SE attention across stages 2-4"
git push -u origin feat/member-a-attention
# 此时再在 Colab / Kaggle 中 git pull 并启动 train.py！
```

## 4. 实验结束后回传记录、最佳权重提交与合并 PR

1. **最佳权重 `best.pth` 与日志随分支提交，忽略冗余 `last.pth`**：
   - 每个实验的 `outputs/<exp_id>/best.pth` 仅约 **17.6–20.2 MB**，`.gitignore` 已放行 `outputs/*/best.pth`、`history.csv`、`summary.json`、`config_used.yaml`（并继续屏蔽重复的 `last.pth`），方便组员 `git pull` 后直接跑 `eval.py` 交叉复现；
   - 将新增的 `records/experiment_log.csv` 行、`outputs/<exp_id>/` 产物与图表提交到自己的分支：
   ```bash
   git add records/experiment_log.csv outputs/E1a/best.pth outputs/E1a/history.csv outputs/E1a/summary.json outputs/E1a/config_used.yaml
   git commit -m "results(e1a): log E1a SE attention 60ep metrics and best.pth"
   git push
   ```
2. 在 GitHub 上提 Pull Request 合并到 `main`，由**负责交叉复现的另一位成员**直接运行 `eval.py --ckpt outputs/<exp_id>/best.pth` 核对无误后点击 Merge！
3. GitHub 的提交历史与 PR 记录本身就是课程评分第 4 项（团队分工与可复现性）的最硬核证据。
