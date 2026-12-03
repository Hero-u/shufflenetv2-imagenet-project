# 成员 D 协作速查（Label Smoothing + 报告/PPT）

本文件记录成员 D 本地 Git 环境与日常协作命令，供本人快速查阅。

## 1. 环境已就绪

- Git：`git version 2.55.0.windows.3`
- 凭证助手：`credential.helper = manager`（Git Credential Manager 2.9.0）
  - 首次 push/pull 会弹出 GitHub 登录窗口，登录一次后自动记住
  - **当前状态：GitHub 尚未登录**，push 会卡在认证窗口。需本人完成一次 GitHub 登录（浏览器或设备码方式）后才能上传；无界面环境需改用 Personal Access Token（见下方说明）
- 仓库位置：`C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project`
- 当前分支：`feat/member-d-reg-report`（已追踪 `origin/feat/member-d-reg-report`）

## 2. 身份配置（提交前确认）

当前使用的提交身份：

```bash
git config --global user.name
git config --global user.email
```

> 如与你的真实 GitHub 身份不符，执行（把引号内容换成你的）：
> ```bash
> git config --global user.name "你的名字"
> git config --global user.email "你的邮箱"
> ```

## 3. 每日协作流程

```bash
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project

# 开始前先同步 main 的最新改动到自己的分支
git fetch origin
git merge origin/main

# 改完代码后提交（正式实验前务必先提交，避免 -dirty）
git status
git add <改动文件>
git commit -m "exp(e4a): add label smoothing 0.1 config"
git push

# 实验结束后回传结果
git add records/experiment_log.csv outputs/E4a/
git commit -m "results(e4a): log E4a 60ep metrics and best.pth"
git push
```

## 4. 成员 D 的实验

| 实验 | 配置 | 说明 |
|------|------|------|
| E4a | `configs/e4a_label_smoothing.yaml` | Label Smoothing (epsilon=0.1)，方向 B 主实验 |
| E4b | `configs/e4b_dropout_ablation.yaml` | Classifier Dropout (p=0.2)，可选消融 |

**铁律**：从随机初始化（from scratch, `seed=42`）跑满 60 epoch，**禁止**加载 `E0/best.pth` 微调。

训练示例（本地）：

```bash
python train.py --config configs/e4a_label_smoothing.yaml \
  --data-dir dataset/unpacked --output-dir ./outputs
```

## 5. 提 PR 合并

实验完成后在 GitHub 上提 Pull Request：`feat/member-d-reg-report` → `main`，由另一位成员交叉复现 `eval.py` 后再 Merge。

## 6. 注意事项（本机 Git 特殊情况）

本机的便携版 Git 在写**带斜杠的分支引用**（如 `feat/xxx`）时存在 bug：`git checkout -b` / `git branch` 不会自动创建 `refs/heads/feat/` 目录，导致引用无法落盘。

当前分支引用已手动修复并正常工作。若以后新建 `feat/xxx` 类分支遇到 "孤儿分支"（`git status` 显示所有文件为 A、`git rev-parse HEAD` 报错），按以下方式处理：

```bash
git checkout -f main
mkdir -p .git/refs/heads/feat
git checkout -b feat/你的分支名
# 若 HEAD 仍报错，手动写引用文件：
# echo <main的commit-hash> > .git/refs/heads/feat/你的分支名
```
