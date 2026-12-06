# 开始训练：逐步操作（含鼠标点击）

> 本文回答一个常见困惑：**GitHub 网页上没有任何按钮能启动训练**。
> 训练是在你自己电脑的终端里跑的，GitHub 只是放代码和文档的地方。

## 一、先澄清：那个 GitHub 页面是干什么的

你打开的这个地址：

```
https://github.com/Hero-u/shufflenetv2-imagenet-project/tree/feat/member-d-reg-report/dataset
```

页面上看到的是 **4 个东西**：

| 看到的内容 | 是什么 | 能做什么 |
|---|---|---|
| `README.md` | 数据集说明文档 | 点开读一读，了解目录规范和三种运行场景 |
| `splits/` 文件夹 | 样本清单（类别表、训练/验证清单、SHA256） | 点进去可以看内容，但**你本地已经有同样的文件了** |
| `tars/` 文件夹 | 只有 `.gitkeep` 占位 | 空的。`.tar` 有几十 GB，永远不会放到 GitHub 上 |
| `unpacked/` 文件夹 | 只有 `.gitkeep` 占位 | 空的。解压后的图片只在本地 |

**结论：这个页面上没有任何"开始训练"的按钮。** 训练不发生在网页上，也不需要从网页下载任何东西——你的数据和解压结果已经在 `E:\imagenet1k_20pct_tar\` 了。

> 顺便说明：远程分支目前还停在旧提交 `c80007b`，所以我写的那些新文档（`docs/DATASET_READY_AND_TRAIN.md` 等）你在 GitHub 上还看不到。推送成功后才会出现。

## 二、真正开始训练：两种方式

### 方式一：双击运行（最省事，推荐）

在文件资源管理器里打开这个目录：

```
C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\
```

找到这个文件，**双击它**：

```
start_training_e4a.cmd
```

**具体操作**：

1. 按 `Win + E` 打开文件资源管理器
2. 在地址栏粘贴 `C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21` 然后回车
3. 找到 `start_training_e4a.cmd`（图标是齿轮/窗口样式）
4. **双击**
5. 弹出黑窗口，显示训练配置摘要
6. 按任意键（或回车）确认开始
7. 窗口会先打印 GPU 和 torch 版本，确认环境正常
8. 然后开始训练，你会看到进度条

**这个窗口不能关。** 关掉 = 训练中断。

> **注意 1：.cmd 脚本必须是纯 ASCII + CRLF 换行。**
> 早期版本因为写入了中文（UTF-8）且用 LF 换行，cmd.exe 按 GBK 逐字节解析时字节错位，
> 会报出一堆 `'xxx' 不是内部或外部命令` 的乱码错误。现已全部重写为纯 ASCII + CRLF。
> 如需自己改脚本，**不要在 .cmd 里写中文**，也不要用编辑器把它存成 LF。

> **注意 2：必须把便携版 Git 加进 PATH。**
> 本机没有系统级 Git，只有 `C:\Users\DELL\.workbuddy\binaries\PortableGit\versions\1.2.0\mingw64\bin\git.exe`。
> 从资源管理器双击 .cmd 时，这个目录**不在 PATH 里**，`train.py` 里的 `get_git_commit()` 会失败，
> 最终 `summary.json` 和 `experiment_log.csv` 记录的 commit 会变成 **`NO_GIT_REPO`**，丢失可追溯性。
> 脚本已在开头加了这一行修复：
> ```bat
> set "PATH=C:\Users\DELL\.workbuddy\binaries\PortableGit\versions\1.2.0\mingw64\bin;%PATH%"
> ```

> **注意 3：启动前确认 commit 已被识别。**
> `scripts/check_env.py` 会打印 `commit : xxxxxxxx`。如果显示 `NO_GIT_REPO` 或直接报 FAIL，
> 说明 PATH 没配好，**不要继续训练**——先修好再跑，否则 24 小时的结果没有可追溯的 commit。

### 方式二：手动敲命令（最稳妥，出问题就用这个）

1. 按 `Win + R`
2. 输入 `cmd`，回车
3. 在黑窗口里依次输入下面两行（每行回车）：

```cmd
cd /d C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project
```

```cmd
E:/venvs/shufflenet/Scripts/python.exe train.py --config configs/e4a_label_smoothing.yaml --data-dir E:/imagenet1k_20pct_tar/unpacked --split-file dataset/splits/train_20pct.txt --val-split-file dataset/splits/val_50k.txt --output-dir E:/outputs --batch-size 128 --num-workers 4
```

> 第二行是一整行，不要断行。上面写法是为了可读性，实际粘贴时是一整条。

## 三、启动后你会看到什么

正常启动的输出长这样（这是实测过的）：

```
=== Experiment E4a: ShuffleNetV2 x1.0 + Label Smoothing (0.1) ===
Device: NVIDIA GeForce RTX 3060 Laptop GPU | AMP: True | channels_last: True | Epochs: 60 (val_freq=5, last_n=10) | Seed: 42 | Commit: df34649
Dataset loaded: train=256,000 images, val=50,000 images (size=224)
Model: shufflenet_v2_x1_0 | attn=none | Params=2.279M
Epoch [1/60] Train:  12%|█▏        | 240/2000 [02:07<15:34, 1.88it/s, loss=6.50, top1=1.07%]
```

**看到 `Epoch [1/60] Train:` 后面进度条在动，就说明训练正常开始了。**

### 关键信息解读

| 这行 | 含义 |
|---|---|
| `Commit: df34649` | ✅ 干净状态。如果显示 `df34649-dirty`，说明有未提交改动 |
| `train=256,000 images` | 训练集加载正确 |
| `Params=2.279M` | 模型参数量，与 E0 一致（Label Smoothing 不改结构） |
| `1.88it/s` | 每秒约 1.9 个 batch，正常 |
| `Epochs: 60` | 总共 60 轮 |

### 时间预期

| 项 | 实测 |
|---|---|
| 每 epoch | 约 24.4 分钟（含验证） |
| **60 epoch** | **约 24 小时** |

## 四、训练期间怎么查看进度

**方法 A：看窗口里的进度条**（最直观）

**方法 B：另开一个 cmd 看日志**

```cmd
type E:\outputs\E4a\history.csv
```

每跑完一个 epoch 会追加一行，例如：

```
epoch,lr,train_loss,train_top1,train_top5,val_loss,val_top1,val_top5,epoch_sec
1,0.200000,6.50198,1.075,4.227,5.82038,2.826,9.728,1466.5
```

**方法 C：看 GPU 状态**

```cmd
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv
```

正常应该是：利用率 90%+，显存约 2.4 GB，温度 70-85℃。

## 五、中断了怎么办

**训练中断不会白跑。** 每次 epoch 结束都会存 `E:\outputs\E4a\last.pth`。

双击这个文件续跑：

```
C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\resume_training_e4a.cmd
```

它会从 `last.pth` 记录的轮次继续，不会从头再来。

## 六、训练完成后的三步

### 第一步：复评 best.pth

```cmd
cd /d C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project
E:/venvs/shufflenet/Scripts/python.exe eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt E:/outputs/E4a/best.pth --batch-size 128 --save-json E:/outputs/E4a/eval_best.json
```

预期输出里 `top1` 应该与 `history.csv` 里 `best_top1` 一致。不一致说明有问题。

### 第二步：把产物拷回仓库

```cmd
copy E:\outputs\E4a\best.pth outputs\E4a\
copy E:\outputs\E4a\history.csv outputs\E4a\
copy E:\outputs\E4a\summary.json outputs\E4a\
copy E:\outputs\E4a\config_used.yaml outputs\E4a\
```

> `last.pth` 不用拷，`.gitignore` 里已经排除了。

### 第三步：提交结果

```cmd
git add outputs/E4a records/experiment_log.csv
git commit -m "results(e4a): 60ep label smoothing 0.1 on ImageNet-20pct"
C:\Users\DELL\.workbuddy\binaries\python\envs\default\Scripts\python.exe scripts\fix_git_refs.py
```

## 七、常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| 报 `CUDA out of memory` | 显存不够 | 把 `--batch-size 128` 改成 `64` |
| 报 `ModuleNotFoundError` | 用错 Python | 确认用的是 `E:\venvs\shufflenet\Scripts\python.exe` |
| 进度条卡在 0% 很久 | 首次读图建缓存 | 正常，等 1-2 分钟 |
| `it/s` 只有 0.2 左右 | 用了 CPU 版 torch | 换 `E:\venvs\shufflenet` 那个解释器 |
| 窗口一关就停 | 训练绑在前台进程 | 别关窗口，或用 `resume_training_e4a.cmd` 续跑 |

## 八、开跑前的最后检查清单

- [ ] 插上电源适配器
- [ ] 电源计划设为"高性能"
- [ ] 关闭睡眠与休眠（控制面板 → 电源选项 → 更改计划设置）
- [ ] 散热垫垫上，出风口不要堵
- [ ] `git describe --always --dirty` 输出没有 `-dirty` 后缀
- [ ] C 盘留出空间（输出写在 E 盘，但系统临时文件在 C 盘）
