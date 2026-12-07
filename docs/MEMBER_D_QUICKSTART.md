# 成员 D 协作速查（Label Smoothing + 报告/PPT）

本文件记录成员 D 本地 Git 环境与日常协作命令，供本人快速查阅。

## 1. 环境已就绪

- Git：`git version 2.55.0.windows.3`
- 凭证助手：`credential.helper = manager`（Git Credential Manager 2.9.0）
  - 首次 push/pull 会弹出 GitHub 登录窗口，登录一次后自动记住
  - **当前状态：GitHub 尚未登录**（无已存凭据）。clone/fetch 走匿名 HTTPS 可用，但 push 必须认证。
  - push 必须在一个**有图形界面、可以弹窗**的终端里做——AI 助手所跑的终端是隐藏进程，弹窗不会出现在屏幕上，会一直卡住。**一键脚本见第 7 节**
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
| E4a | `configs/e4a_label_smoothing.yaml` | Label Smoothing (epsilon=0.1)，方向 D 主实验 |
| E4b | `configs/e4b_dropout_ablation.yaml` | Classifier Dropout (p=0.2)，可选消融 |

**铁律**：从随机初始化（from scratch, `seed=42`）跑满 60 epoch，**禁止**加载 `E0/best.pth` 微调。

训练示例（本地）：

```bash
python train.py --config configs/e4a_label_smoothing.yaml \
  --data-dir dataset/unpacked --output-dir ./outputs
```

## 5. 提 PR 合并

实验完成后在 GitHub 上提 Pull Request：`feat/member-d-reg-report` → `main`，由另一位成员交叉复现 `eval.py` 后再 Merge。

## 6. 重要：本机 Git 带斜杠引用的 bug（每次提交后必做）

本机的便携版 Git 在写**带斜杠的分支引用**（如 `feat/member-d-reg-report`）时有 bug：每次 `git commit` 会删除 loose ref 但不重建，导致 HEAD 停在旧 commit、新 commit 变成 dangling、`git rev-parse HEAD` 报错。

**解决方案：每次 `git commit` 之后，立刻执行一次修复脚本**（已提交在仓库里）：

```bash
git commit -m "..."
python scripts/fix_git_refs.py     # ← 每次提交后必做
git push
```

脚本会从 reflog 读取分支最新 commit，写回 `packed-refs`（按 refname 排序），验证 HEAD 正常。

若遇到"孤儿分支"（`git status` 显示所有文件为 A、`git rev-parse HEAD` 报错），同样先跑一次脚本即可恢复。若脚本无法恢复，再手动处理：

```bash
git checkout -f main
mkdir -p .git/refs/heads/feat
git checkout -b feat/你的分支名
python scripts/fix_git_refs.py
```

## 7. 推送（一键脚本）

push 必须在**你自己的桌面终端**里跑，AI 助手跑会卡在认证（无界面）。已准备好脚本：

- 双击 `C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\push_member_d.cmd`
- 或手动在 Git Bash 里：
  ```bash
  bash "C:/Users/DELL/WorkBuddy/2026-12-03-10-55-21/push_member_d.sh"
  ```

脚本会依次：修复斜杠引用 → 列出待推送提交 → `git push -u origin feat/member-d-reg-report`。
首次运行会弹出 Git Credential Manager 窗口，选 **Sign in with your browser** → 浏览器里点 Authorize → 回到窗口即完成，凭据会被记住，之后 push 不再需要登录。

> 如果弹窗没出现或被关掉：重跑脚本即可。若公司/校园网拦截了弹窗回环，改用 Personal Access Token：
> 在 GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) 生成一个带 `repo` 权限的 token，
> 然后在弹出的窗口里用户名填 GitHub 用户名、密码填这个 token。

## 8. 提 PR 前的自查

```bash
git log --oneline origin/feat/member-d-reg-report..feat/member-d-reg-report  # 确认要推的提交
git diff --stat origin/feat/member-d-reg-report..feat/member-d-reg-report    # 确认改动文件
```

确认无误后再 push，避免把临时文件/大数据误推上去（`.gitignore` 已排除 `dataset/`、`outputs/*.pth` 等）。

