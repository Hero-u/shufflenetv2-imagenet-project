# 数据集就绪与训练启动指南

> 状态更新：**数据集已全部下载、校验、解压完成**，环境已验证可用。
> 本文件记录从"数据到手"到"跑完 E4a"的完整操作与实测数据。

## 一、当前状态（已完成的验证）

### 1. 数据完整性

| 检查项 | 结果 |
|---|---|
| 6 个 tar 分片大小 | ✅ 全部匹配 |
| 6 个 tar 分片 SHA256 | ✅ 全部匹配 `splits/dataset_sha256.json` |
| 解压后 train | ✅ **1000 类 / 256,000 张** |
| 解压后 val | ✅ **1000 类 / 50,000 张** |
| 清单一致性 | ✅ 随机抽样 2000 条，缺失 0 |

数据位置：`E:\imagenet1k_20pct_tar\unpacked\{train,val}`

### 2. 环境

| 项 | 值 |
|---|---|
| Python venv | `E:\venvs\shufflenet` |
| torch | 2.13.0+cu126 |
| torchvision | 0.28.0+cu126 |
| GPU | RTX 3060 Laptop，6.44 GB，sm_86 |
| AMP / channels_last | 均可用 |

> **重要**：必须用 `E:/venvs/shufflenet/Scripts/python.exe`。
> 默认的 `C:\Users\DELL\.workbuddy\binaries\python\envs\default` 里装的是 **torch 2.14.0+cpu**，跑训练会慢 10 倍以上。

### 3. 官方 sanity check（已通过）

用 torchvision 官方预训练权重在完整 50,000 张验证集上评估：

```
top1: 69.358%   （期望 ~69.36%）  ✅
top5: 88.314%   （期望 ~88.32%）  ✅
val_loss: 1.35974
eval_seconds: 240.69
```

**结论：数据、标签映射、预处理、评估流程全部正确。** 报告里可以直接引用这组数字作为"数据管线可信"的证据。

结果文件：`outputs/sanity_check.json`

### 4. 1 epoch 冒烟测试（已通过）

用 E4a 配置跑完整 1 个 epoch：

```
train_loss=6.5020  train_top1=1.07%
val_loss=5.8204    val_top1=2.83%  val_top5=9.73%
epoch_sec=1466.5（约 24.4 分钟）
```

**结论：训练链路完整可用**——数据加载、AMP、优化器、Label Smoothing 损失、验证、checkpoint 保存、CSV 记录、experiment_log 追加，全部正常。

**性能基准（关键）**：

| 项 | 实测 |
|---|---|
| 每 epoch | 约 24.4 分钟（含验证） |
| 训练吞吐 | 约 1.9 it/s（batch=128） |
| 60 epoch 预计 | **约 24 小时** |

## 二、正式训练 E4a 的命令

```bash
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project

E:/venvs/shufflenet/Scripts/python.exe train.py ^
  --config configs/e4a_label_smoothing.yaml ^
  --data-dir E:/imagenet1k_20pct_tar/unpacked ^
  --split-file dataset/splits/train_20pct.txt ^
  --val-split-file dataset/splits/val_50k.txt ^
  --output-dir E:/outputs ^
  --batch-size 128 ^
  --num-workers 4
```

> 用 `^` 续行是 cmd 语法；在 Git Bash 里换成 `\`。
> `--output-dir E:/outputs` 放在 E 盘，避免 C 盘空间不足（C 盘只剩约 4.7 GB）。

**显存说明**：batch=128 时实测占用约 2.4 GB / 6.44 GB，余量充足。如果追求更快，可以试 batch=256，但要注意 60 epoch 的学习率是按 batch=256 调的（config 里 `lr: 0.2`），**改 batch 必须同步调 lr**，否则对比不公平。

## 三、训练前必做的三件事

### 1. 先提交，避免 `-dirty`

冒烟测试日志里出现过：

```
[WARNING] Uncommitted git changes detected! Commit before formal runs for clean traceability.
```

**为什么必须做**：`train.py` 会把当前 git commit 写进 `summary.json` 和 `records/experiment_log.csv`。
如果工作区有未提交的改动，记录的 commit 会变成 `f04d2cd-dirty` 这种带后缀的形式——
别人按这个 commit 拉代码，复现不出你的结果，因为你的改动根本没在 commit 里。

#### 操作步骤

**方式一：一键脚本（推荐，已封装好便携版 Git 的引用修复）**

双击：

```
C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\commit_before_train.cmd
```

脚本会依次做四件事：列出改动 → `git add -A` → `git commit` → 修斜杠引用 → 打印验证结果。

**方式二：手动四条命令**

```bash
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project

# 1. 看有什么改动（确认没有误加的大文件）
git status --short

# 2. 暂存全部改动
git add -A

# 3. 提交
git commit -m "chore: freeze code before E4a 60ep run"

# 4. 修复斜杠分支引用（本机便携版 Git 的 bug，每次 commit 后必跑）
python scripts/fix_git_refs.py
```

#### 怎么确认已经干净了

```bash
git describe --always --dirty
```

- 输出 `f04d2cd` → ✅ **干净，可以开跑**
- 输出 `f04d2cd-dirty` → ❌ 还有未提交改动，回到第 1 步

也可以看：

```bash
git status --porcelain
```

输出为空就说明彻底干净（包括未跟踪文件）。

#### 关于 `.gitignore`

仓库已配置好，以下内容**不会**被提交，不用担心误传：

- `*.tar` / `*.zip` / `*.parquet` —— 数据集压缩包
- `dataset/unpacked/*` —— 解压后的图片
- `outputs/*/last.pth` —— 中间 checkpoint
- `__pycache__/`、`venv/`

但 `outputs/*/best.pth`（约 18-21 MB）、`history.csv`、`summary.json`、`config_used.yaml` 是**会**被跟踪的——这是团队约定，方便交叉复评。

### 2. 确认 `experiment_log.csv` 是干净的

冒烟测试会往 `records/experiment_log.csv` 追加一行 `epochs=1` 的假记录。我已回滚，但你自己跑测试后也要记得清理：

```bash
git checkout -- records/experiment_log.csv
```

### 3. 关掉休眠 / 保持供电

60 epoch 约 24 小时。笔记本务必：
- 插上电源
- 电源计划设为"高性能"
- 关闭睡眠与休眠（`控制面板 → 电源选项`）
- 散热垫垫上，3060 Laptop 长时间满载会降频

## 四、训练过程中的监控

```bash
# 看实时进度
tail -f E:/outputs/E4a/history.csv

# 看 GPU
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv

# 中断后恢复（train.py 支持 --resume）
E:/venvs/shufflenet/Scripts/python.exe train.py \
  --config configs/e4a_label_smoothing.yaml \
  --data-dir E:/imagenet1k_20pct_tar/unpacked \
  --split-file dataset/splits/train_20pct.txt \
  --val-split-file dataset/splits/val_50k.txt \
  --output-dir E:/outputs \
  --batch-size 128 --num-workers 4 \
  --resume E:/outputs/E4a/last.pth
```

## 五、训练完成后

```bash
# 1. 用 best.pth 在完整验证集上复评（确认与训练日志一致）
E:/venvs/shufflenet/Scripts/python.exe eval.py \
  --data-dir E:/imagenet1k_20pct_tar/unpacked \
  --val-split-file dataset/splits/val_50k.txt \
  --ckpt E:/outputs/E4a/best.pth \
  --batch-size 128 \
  --save-json E:/outputs/E4a/eval_best.json

# 2. 把产物拷回仓库（best.pth 约 18 MB，在 GitHub 限制内）
cp E:/outputs/E4a/{best.pth,history.csv,summary.json,config_used.yaml} outputs/E4a/

# 3. 提交结果
git add outputs/E4a records/experiment_log.csv
git commit -m "results(e4a): 60ep label smoothing 0.1 on ImageNet-20pct"
```

## 六、对比基准（写报告用）

| 实验 | Top-1 | Top-5 | 说明 |
|---|---|---|---|
| 官方预训练（sanity） | 69.358% | 88.314% | 全量 ImageNet 训练，仅用于验证数据管线 |
| **E0 基线** | **54.47%** | 77.99% | 20% 子集，60 epoch，train 67.96% → gap 13.5pt |
| E1a（SE 注意力） | 55.482% | 78.684% | 成员 A |
| E1b（ECA 消融） | 53.732% | 77.388% | 成员 A |
| **E4a（Label Smoothing 0.1）** | 待跑 | 待跑 | 成员 D 主实验 |
| E4b（Dropout 0.2） | 待跑 | 待跑 | 成员 D 消融（可选） |

**E4a 的合理预期**：E0 的 train-val gap 有 13.5pt，Label Smoothing 正是针对这个的。若有效，Top-1 应在 55%~56.5%，同时 gap 明显收窄。**报告里务必同时报 gap 变化**，这比单看 Top-1 有说服力得多。

## 七、磁盘管理

E 盘当前：354 GB 已用 / 124 GB 可用。

6 个 tar 共 **36.3 GB**，已验证且解压完成，**可以安全删除**以释放空间：

```bash
# 方式一：用脚本（会先校验解压结果再删）
E:/venvs/shufflenet/Scripts/python.exe scripts/unpack_tars.py \
  --dir E:/imagenet1k_20pct_tar --verify --clean-tars

# 方式二：手动（确认 unpacked 目录完好后再执行）
rm E:/imagenet1k_20pct_tar/train_0*.tar E:/imagenet1k_20pct_tar/val.tar
```

> 建议先留几天，等 E4a 训练确认数据无误再删。

## 八、脚本速查

| 脚本 | 用途 |
|---|---|
| `scripts/verify_tars.py` | 校验 tar 大小 + SHA256 |
| `scripts/unpack_tars.py` | 解压 + 清点 + 可选删除 tar |
| `scripts/set_browser_download_dir.py` | 切换浏览器下载目录 |
| `scripts/fix_git_refs.py` | 修便携版 Git 斜杠分支 bug（每次 commit 后跑） |
