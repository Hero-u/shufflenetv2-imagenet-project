# ImageNet-1K 图像分类课程大作业执行蓝图与四人分工指南

> **用途**：可直接发给组员开会对齐目标、认领分工与统一工程规范。  
> **代码仓库**：`https://github.com/Hero-u/shufflenetv2-imagenet-project.git`（云端用 `requirements.txt`，本地 RTX 5070 Ti 用 `requirements-rtx5070ti.txt`）  
> **核心定位**：基于 **ShuffleNetV2 x1.0**，在统一 **ImageNet-1K 20% 分层训练子集（256,000 张）+ 完整 50,000 张验证集（224×224）** 协议上，4 位成员（A / B / C / D）分别一一对应认领四个正交改进方向（**方向 A 特征注意力 / 方向 B 数据增强 / 方向 C 知识蒸馏 / 方向 D 损失正则**，完整覆盖任务书第五节四类参考方向），完成可信基线复现、受控消融、交叉复现、报告统稿与 10 分钟 **4 人分段接力汇报**，满足课程全部评分标准。

---

## 1. 为什么从头重做？（与此前初版的区别）

此前收到的初版存在三处容易被评委质疑的硬伤：
1. **基线偏离标准协议**：采用 56×56 ImageNet64、每类仅 96 张图且无标准数据增强，基线 Top-1 仅 ~7.6%（官方 ShuffleNetV2 224×224 参考在 60.5%–69.4%），难以体现真实复现能力。
2. **改进主线晦涩脱节**：聚焦“1 像素位移 + 共享/并集间隔”等冷门设定，不符合课堂核心知识与低风险、易消融原则。
3. **协作痕迹缺失**：所有实验共用同一个 `commit hash`，分工与交叉复现记录空白。

**我们的新方案优势**：
- **标准 224×224 输入 + 完整 50,000 张 ImageNet-1K 验证集**（符合课题 Q1 明确规定）；
- **评估管线已完成权威校验**：已用 `torchvision` 官方预训练 ShuffleNetV2 x1.0 在 50,000 张验证集实测 **Top-1 = 69.348% / Top-5 = 88.310%**（与官方 69.36% / 88.32% 误差仅 0.014%）；随后全部实验严格以**我们自己从头训练的基线 `E0`（54.470% / 77.990%）** 为唯一对照；
- **真实 4 人分布式协作**：每位成员均拥有与自己编号一一对应的独立改进方向（A↔方向 A、B↔方向 B、C↔方向 C、D↔方向 D）与真实 Git 分支/Commit，完成 4 人循环交叉复现评估，期末采用 **4 人分段接力汇报**（每人主讲各自方向与对应模块，成员 D 兼任全组数据核验、报告统稿与 PPT 排版统一），总工作量高度均衡。

---

## 2. 统一实验协议（全组不可私自修改）

| 项目 | 统一固定配置 | 说明 |
| :--- | :--- | :--- |
| **Baseline 模型** | `torchvision.models.shufflenet_v2_x1_0`（随机初始化，2.28M 参数，0.146 GFLOPs） | 轻量级 CNN 经典标准档，速度极快且通道宽度足够支撑注意力/增强/正则/蒸馏实验 |
| **训练集** | ImageNet-1K **20% 分层子集**（固定 `seed=42`，每类 256 张，共 **256,000 张**） | 由仓库 `dataset/splits/train_20pct.txt` 锁死，三端字节级一致 |
| **验证集** | ImageNet-1K **完整验证集（50,000 张，1,000 类）** | 全部正式结果与消融均在完整 5 万张验证集报告 Top-1 & Top-5 |
| **输入预处理** | 训练：`RandomResizedCrop(224)` + `RandomHorizontalFlip` + ImageNet Normalize<br>验证：`Resize(256)` + `CenterCrop(224)` + ImageNet Normalize | 与 `torchvision` 官方评估协议严格一致 |
| **基础训练配方** | `Epochs = 60`，`Batch Size = 256`，`SGD (momentum=0.9, lr=0.2, wd=4e-5)`，`CosineAnnealingLR` + `3 epoch linear warmup`，`AMP fp16` + `channels_last`，分段验证（前 50 轮每 5 轮验一次、后 10 轮每轮验），`seed = 42` | 贴合 ShuffleNetV2 原论文小 weight decay（4e-5）最佳实践，60 轮共 60,000 次 SGD 更新；单次运行约 1.2–1.8h (5070 Ti) / 1.5–2.3h (Colab A100) / 4.5–6.5h (Kaggle T4×2) |
| **汇报指标** | Top-1 Accuracy（主指标）、Top-5 Accuracy、Params (M)、GFLOPs、训练时长、GPU、Git Commit Hash | 由 `train.py` 与 `eval.py` 自动记录至 `records/experiment_log.csv` |

---

## 3. 整体改进故事线与实验矩阵（A / B / C / D 四方向大满贯）

**核心科学问题**：在有限训练数据（20% ImageNet-1K）下，2.28M 的超轻量网络 ShuffleNetV2 x1.0 面临四大挑战——**通道表征能力受限（方向 A · 成员 A）、有限样本视觉多样性不足与强混合欠拟合权衡（方向 B · 成员 B）、缺乏大模型隐式类别关系监督（方向 C · 成员 C）、以及硬标签过拟合（方向 D · 成员 D）**。四位成员按 A / B / C / D 一一对应负责四个正交方向，单因素受控改进并做消融：

| 实验编号 | 负责角色 | 所属方向（与成员一一对应） | 单一改动说明（相对 E0） | 当前状态 / 实测与预期分析价值 | 配置文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sanity** | 全组共享 | 管线核验 | 仅评估官方预训练权重（不作对照基线） | **已完成**：Colab 实测 **69.348% / 88.310%**，本地 3060L 复测 **69.358% / 88.314%**，证明评估零 Bug | `eval.py --official-sanity-check` |
| **E0** | **成员 A · 刘豪杰 (`Hero-u`)** | Baseline | `ShuffleNetV2 x1.0` 从头训练 60 epoch | **已完成（NVIDIA L4）**：Top-1 = **54.470%** / Top-5 = **77.990%**（`outputs/E0/best.pth`） | `configs/e0_baseline.yaml` |
| **E1a** | **成员 A · 刘豪杰 (`Hero-u`)** | **方向 A：特征表达与注意力** | 在 Stages 2–4 每个 block 后加入 **SE 通道注意力**（`reduction=8`） | **已完成（NVIDIA L4）**：Top-1 = **55.482%**（**+1.012%**）/ Top-5 = **78.684%**（+0.694%），仅增 0.341M 参数 | `configs/e1a_se_all.yaml` |
| **E1b** | **成员 A · 刘豪杰 (`Hero-u`)** | **方向 A 消融** | 改用无降维超轻量 **ECA 注意力**（全网仅增 **72 个参数**） | **已完成（NVIDIA L4）**：Top-1 = **53.732%**（**-0.738%**）/ Top-5 = **77.388%**——高质量诚实负结果：验证了 `channel_shuffle` 打散相邻通道后局部 1D 卷积失效机理 | `configs/e1b_eca_ablation.yaml` |
| **E2a** | **成员 B · 彭伟鑫 (`Milan`)** | **方向 B：数据增强** | 加入温和视觉增强 **ColorJitter(0.2) + RandomErasing(0.25)** | **已完成（Kaggle 2×T4）**：Top-1 = **55.844%**（**+1.374%**）/ Top-5 = **78.850%**（+0.860%），Train–Val 差值由 13.49 个百分点降至 8.55 个百分点 | `configs/e2a_aug_color_erase.yaml` |
| **E2b** | **成员 B · 彭伟鑫 (`Milan`)** | **方向 B 消融** | 改为强样本混合 **Mixup（α=0.4）**（不加 ColorJitter/RE） | **已完成（Kaggle 2×T4）**：Top-1 = **54.578%**（**+0.108%**，几乎持平 E0 且低于 E2a 1.266 个百分点）/ Top-5 = **78.146%**——验证了 2.28M 轻量模型 60 epoch 下的强混合欠拟合边界 | `configs/e2b_mixup_ablation.yaml` |
| **E3a** | **成员 C · 王振宇 (`birdCN`)** | **方向 C：知识蒸馏** | 冻结 `torchvision` 预训练 **ResNet-50 (`IMAGENET1K_V2`)** 教师，施加 **Logits KL 蒸馏**（`T=4.0, α=0.5`） | **已完成（RTX 5070 Ti）**：Top-1 = **54.532%**（**+0.062%**）/ Top-5 = **79.010%**（**+1.020%**）——推理 0 开销，高温使已平滑的 V2 教师分布过度平坦 | `configs/e3a_kd_resnet50.yaml` |
| **E3b** | **成员 C · 王振宇 (`birdCN`)** | **方向 C 消融** | 去除温度平滑，设 **`T=1.0, α=0.5`** | **已完成（RTX 5070 Ti）**：Top-1 = **56.598%**（**+2.128%** 🏆 全场最高）/ Top-5 = **80.084%**（**+2.094%** 🏆）——反直觉核心发现：`IMAGENET1K_V2` 教师在 `T=1` 时已自带适度软分布，直接匹配效果远胜 `T=4` | `configs/e3b_kd_temp1_ablation.yaml` |
| **E3c（探索）** | **成员 C · 王振宇 (`birdCN`)** | **方向 C 温度曲线补全** | 仅将温度设为 **`T=2.0, α=0.5`** | **已完成（RTX 5070 Ti）**：Top-1 = **54.510%**（**+0.040%**）/ Top-5 = **78.936%**（+0.946%）——确认 `T=1 >> T=2 ≈ T=4` 的非单调/陡降温度效应 | `configs/e3c_kd_temp2_exploratory.yaml` |
| **E4a** | **成员 D · 张鑫炜 (`HHH-321`)** | **方向 D：损失与正则化** | 交叉熵引入 **Label Smoothing（ε=0.1）**（`bs=128, lr=0.2`） | **已完成（RTX 3060 Laptop）**：Top-1 = **56.210%**（相对 `E0b` **+0.642% 净增**）/ Top-5 = **79.184%**（+0.376%），本地复评 56.204% | `configs/e4a_label_smoothing.yaml` |
| **E4b** | **成员 D · 张鑫炜 (`HHH-321`)** | **方向 D 消融** | 分类头前引入 **Dropout（p=0.2）**（`bs=128, lr=0.2`） | **已完成（RTX 3060 Laptop）**：Top-1 = **55.748%**（相对 `E0b` **+0.180% 净增**）/ Top-5 = **79.172%**，Val Loss **1.9339 全场最低**、训练-验证差仅 **2.58%** | `configs/e4b_dropout_ablation.yaml` |
| **E0b** | **成员 D · 张鑫炜 (`HHH-321`)** | **方向 D 受控基线** | 纯 Baseline（`bs=128, lr=0.2`） | **已完成（RTX 3060 Laptop）**：Top-1 = **55.568%**（相对 `E0` **+1.098%** 批大小效应）/ Top-5 = **78.808%**，成功剥离 `E4a/E4b` 的小 batch 混淆项 | `configs/e0b_baseline_b128.yaml` |
| **E5（可选）** | 视算力收尾 | 整体融合 | 叠加四方向正向改动（`SE + CJ/RE + LS + KD T=1`） | 待评估（视剩余时间可选执行） | `configs/e5_combined_best.yaml` |

> **学术诚信细节（答辩加分点）**：E3a/E3b 使用官方预训练 ResNet-50 教师时，教师严格冻结且**仅在 20% 训练集图像上前向推理、绝不接触验证集**。我们在报告第 8 节“局限与讨论”中主动指出：教师权重本身源自全量 ImageNet-1K 预训练，因此 KD 增益同时包含“模型容量蒸馏”与“教师隐含的跨数据规模先验”，体现极强的科研严谨性。

---

## 4. 四人工作量平摊、硬件匹配与闭环交叉复现

通过把**实验量**与**基建 / 数据核验 / 报告统稿 / PPT 分段接力汇报**综合权衡，4 位成员的总工作量高度均衡（方向编号与成员编号完全一致）：

| 角色 | 实际设备 | 负责实验（数量） | 实测单组耗时 | 负责的核心工程 / 文档 / 分段汇报职责 | 交叉复现对象 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **成员 A · 刘豪杰（`Hero-u` · 方向 A 结构注意力）** | **Colab Pro (NVIDIA L4)** | `E0` + `E1a` + `E1b`（**3 组，已完成**） | ~6.8–7.0h/组（L4） | 前期仓库搭建、数据打包存 Drive、官方校验、PR 审核与分支合入；**PPT 第 1 段汇报（P1–P4，2.5 min：选型/基线复现 + 方向 A SE/ECA）** | 独立复现评估 **成员 C · 王振宇**（`E3a/E3b/E3c`） |
| **成员 B · 彭伟鑫（`Milan` · 方向 B 数据增强）** | **Kaggle 2×Tesla T4** | `E2a` + `E2b`（**2 组，已完成**） | ~18.3–20.7h/组（分段续训） | 维护 `src/dataset.py` 增强开关、提供方向 B 分析素材与曲线解读；**PPT 第 2 段汇报（P5–P6，2.0 min：方向 B 设计动机 + CJ+RE vs Mixup 剖析）** | 独立复现评估 **成员 A · 刘豪杰**（`E1a/E1b`） |
| **成员 C · 王振宇（`birdCN` · 方向 C 知识蒸馏）** | **本地 RTX 5070 Ti** | `E3a` + `E3b` + `E3c`（**3 组，已完成**） | ~7.0–8.5h/组（含教师前向与验证） | 维护 `src/losses.py` 蒸馏模块、撰写 `docs/member_c_results.md` 与温度探索报告、本地复评；**PPT 第 3 段汇报（P7–P8，2.5 min：方向 C KD 温度机理与参数权衡）** | 独立复现评估 **成员 D · 张鑫炜**（`E4a/E4b`） |
| **成员 D · 张鑫炜（`HHH-321` · 方向 D 损失正则 + 核验/统稿）** | **本地 RTX 3060 Laptop (6GB)** | `E0b` + `E4a` + `E4b`（**3 组，均已完成**） | ~18.9–21.5h/组（`bs=128`） | **全组数据核验总管**（已修复 `train.py` 生效超参落盘、完成本地 sanity check、补跑 `E0b` 消除批大小混淆、完成 `E0/E2a/E2b` 跨成员互验）、**统稿报告与整套 PPT 排版**；**PPT 第 4 段汇报（P9–P11，2.5 min）** | 独立复现评估 **成员 A/B**（`E0/E2a/E2b` 已完成 ✅） |

### 4.1 基线 `E0` 共享与成员接力实验铁律（防踩坑必读）

1. **`E0` 全组只需跑 1 遍，不必每人重复训练**：成员 A 已基于干净 `main` 跑完 `E0`（`54.470% / 77.990%`），全组共用该结果作为唯一受控对照基线。
2. **严禁拿 `E0/best.pth` 继续微调（finetune）**：
   - 成员 B / C / D 做各自改进实验（`E2a/E2b`、`E3a/E3b`、`E4a`）时，**必须同样从随机初始化（from scratch、`seed=42`）跑满 60 epoch**，仅通过切换 `--config configs/e*.yaml` 改变单一受控因素；
   - 若加载已训 60 轮的 `E0` 权重接着练，会变成“基线 60 轮 vs 改进 120 轮”，直接破坏控制变量原则；
   - `outputs/<exp_id>/best.pth` 的用途是**跨设备独立评估复现（`eval.py`）与结题归档**。
3. **模型权重体积与团队共享规范**：
   - `ShuffleNetV2 x1.0` 单个 `best.pth` 仅约 **17.6–20.2 MB**；`history.csv` / `summary.json` 仅 **~3 KB**；
   - 精简的最佳权重 `outputs/<exp_id>/best.pth` 连同 `history.csv`、`summary.json`、`config_used.yaml` 与 `figures/*.png` **直接提交至 GitHub 仓库托管**（冗余的 `last.pth` 继续由 `.gitignore` 忽略），组员 `git pull` 后即可直接运行 `eval.py` 交叉复现。
4. **给组员接力的三项分发清单**：
   - **代码、锁死清单与已训权重**：GitHub `main` 分支（`https://github.com/Hero-u/shufflenetv2-imagenet-project.git`，已含 `outputs/E0/best.pth`、`outputs/E1a/best.pth`、`outputs/E1b/best.pth`）；
   - **34GB `.tar` 切片**：Google Drive `imagenet1k_20pct_tar/` 共享或移动硬盘拷给 RTX 5070 Ti 同学放 `dataset/tars/`（Kaggle 同学零下载直挂内置数据）；
   - **交叉评估验证**：组员拉取仓库后直接用 `python eval.py --ckpt outputs/<exp_id>/best.pth ...` 即可独立复现完整 50k 验证集指标。

---

## 5. 三端数据统一方案（Colab 直接打包存 Google Drive，已完成）

1. **确定性样本清单已锁死在 Git**：仓库 `dataset/splits/` 目录已锁定 `classes.txt`、`train_20pct.txt`（256,000 张）、`val_50k.txt`（50,000 张）与含 6 个 `.tar` 真实 SHA256 的 `dataset_sha256.json`，全组不可修改（详见 [dataset/README.md](./dataset/README.md)）。
2. **三端极速复用方式（100% 字节级一致）**：
   - **Colab Pro**：每次开 `notebooks/02_colab_train_eval.ipynb` 花 3–5 分钟把 Drive 里的 6 个 `.tar` 并行解压到 `/content/imagenet_data` 本地高速盘训练；
   - **本地 RTX 5070 Ti（成员 C）**：把 6 个 `.tar` 切片（共 34GB）手动放入 `dataset/tars/`，打开 `notebooks/04_local_rtx5070ti_train_eval.ipynb` 解压到 `dataset/unpacked/` 后一键开训；
   - **Kaggle 免费 T4×2（成员 B & 成员 D）**：打开 `notebooks/03_kaggle_train_eval.ipynb` 挂载官方内置 `imagenet-object-localization-challenge` + 仓库同一份 `dataset/splits/*.txt`（零下载、图片完全一致）。

---

## 6. 里程碑执行时间线

| 阶段 | 核心目标 | 交付标志 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **第 1 阶段** | 搭建仓库、锁死 `dataset/splits/`、Colab 打包 6 个 `.tar` 存 Drive 并跑通官方基模 Top-1 校验 | 官方校验 Top-1 = 69.348% / Top-5 = 88.310%，Drive 存好 34GB `.tar` | **已完成** |
| **第 2 阶段** | 跑通全组统一基线 **`E0`** 与成员 A 方向 A（**`E1a` + `E1b`**）并推入 `main` | `outputs/E0..E1b/best.pth`、日志、5 张高清图表已上 GitHub | **已完成** |
| **第 3 阶段** | 成员 B（`E2a/E2b`）、成员 C（`E3a/E3b/E3c`）、成员 D（`E0b/E4a/E4b`）各自切分支并行完成 60 epoch 实验并合入 `main` | **11 组完整实验全部落表**（含 `E0b` 受控对照），含各自真实 `commit hash`、`best.pth` 与 5 张终版高清汇总图 | **已完成** |
| **第 4 阶段（进行中）** | 4 人完成闭环跨成员独立 `eval.py` 复现（张鑫炜已完成 `E0/E2a/E2b`，待补其余三组）+ 视算力可选跑 `E5` | `docs/TEAM_ROLES_AND_CROSS_EVAL.md` 填满 4 人真实异机互验数据 | 进行中 |
| **第 5 阶段** | 成员 A/B/C/D 各自核对对应方向素材 → **成员 D 统稿实验报告与统一 PPT 排版 → 4 人分段接力掐表排练（总计 ≤ 9.5 min）** | 打包 Git 仓库链接、实验记录表、分析报告与 PPT 结题提交 | 待开展 |
