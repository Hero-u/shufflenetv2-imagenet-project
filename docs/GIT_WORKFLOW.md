# 3 人 Git 协作与 Commit Hash 记录规范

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

## 2. 分支命名与日常开发

三位成员各自从 `main` 切出功能分支，**禁止三人同时直接往 `main` 强推**：
- 成员 A：`git checkout -b feat/member-a-attention`
- 成员 B：`git checkout -b feat/member-b-reg`
- 成员 C：`git checkout -b feat/member-c-kd`

## 3. 正式实验前的黄金法则（防止 `-dirty` Commit）

`train.py` 会自动读取 `git rev-parse --short HEAD` 并检查工作区是否有未提交修改。跑任何正式实验前务必先提交：
```bash
git status
git add configs/ src/
git commit -m "exp(e1a): configure SE attention across stages 2-4"
git push -u origin feat/member-a-attention
# 此时再在 Colab / Kaggle 中 git pull 并启动 train.py！
```

## 4. 实验结束后回传记录与合并 PR

1. 将本次训练自动生成的 `records/experiment_log.csv` 新增行与精简日志（**不要提交 `.pth` 大权重文件**，权重放到团队共享网盘/Kaggle）提交到自己的分支：
   ```bash
   git add records/experiment_log.csv
   git commit -m "results(e1a): log E1a SE attention 90ep metrics on full 50k val"
   git push
   ```
2. 在 GitHub 上提 Pull Request 合并到 `main`，由**负责交叉复现的另一位成员** Review 并在复核完 `eval.py` 后点击 Merge！
3. GitHub 的提交历史与 PR 记录本身就是课程评分第 4 项（团队分工与可复现性）的最硬核证据。
