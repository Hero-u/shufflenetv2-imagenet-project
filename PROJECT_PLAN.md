# ImageNet-1K 图像分类课程大作业执行蓝图与三人分工指南

> **用途**：可直接发给两位组员开会对齐目标、认领分工与统一工程规范。  
> **核心定位**：基于 **ShuffleNetV2 x1.0**，在统一 **ImageNet-1K 20% 分层训练子集（256,000 张）+ 完整 50,000 张验证集（224×224）** 协议上，完成可信基线复现与“结构注意力 + 正则/增强消融 + 知识蒸馏”黄金三角受控改进，满足课程全部评分标准。

---

## 1. 为什么从头重做？（与此前初版的区别）

此前收到的初版存在三处容易被评委质疑的硬伤：
1. **基线偏离标准协议**：采用 56×56 ImageNet64、每类仅 96 张图且无标准数据增强，基线 Top-1 仅 ~7.6%（官方 ShuffleNetV2 224×224 参考在 60.5%–69.4%），难以体现真实复现能力。
2. **改进主线晦涩脱节**：聚焦“1 像素位移 + 共享/并集间隔”等冷门设定，不符合课堂核心知识与低风险、易消融原则。
3. **协作痕迹缺失**：所有实验共用同一个 `commit hash`，分工与交叉复现记录空白。

**我们的新方案优势**：
- **标准 224×224 输入 + 完整 50,000 张 ImageNet-1K 验证集**（符合课题 Q1 明确规定）；
- **评估管线可核验**：开跑前先用 `torchvision` 官方预训练 ShuffleNetV2 x1.0 跑一遍验证脚本，复现官方 **~69.36% Top-1 / ~88.32% Top-5**，100% 证明验证集标签与预处理零 Bug；随后全部实验严格以**我们自己从头训练的基线 `E0`** 为唯一对照；
- **真实 3 人异构硬件协作**（本地 RTX 5070 Ti + Google Colab Pro + Kaggle 免费算力），独立 Git 分支与 `commit hash`，循环交叉复现验证。

---

## 2. 统一实验协议（全组不可私自修改）

| 项目 | 统一固定配置 | 说明 |
| :--- | :--- | :--- |
| **Baseline 模型** | `torchvision.models.shufflenet_v2_x1_0`（随机初始化，2.28M 参数，0.146 GFLOPs） | 轻量级 CNN 经典标准档，速度极快且通道宽度足够支撑注意力/正则/蒸馏实验 |
| **训练集** | ImageNet-1K **20% 分层子集**（固定 `seed=42`，每类 256 张，共 **256,000 张**） | 由仓库 `splits/train_20pct.txt` 锁死，三端字节级一致 |
| **验证集** | ImageNet-1K **完整验证集（50,000 张，1,000 类）** | 全部正式结果与消融均在完整 5 万张验证集报告 Top-1 & Top-5 |
| **输入预处理** | 训练：`RandomResizedCrop(224)` + `RandomHorizontalFlip` + ImageNet Normalize<br>验证：`Resize(256)` + `CenterCrop(224)` + ImageNet Normalize | 与 `torchvision` 官方评估协议严格一致 |
| **基础训练配方** | `Epochs = 90`，`Batch Size = 256`，`SGD (momentum=0.9, lr=0.2, wd=4e-5)`，`CosineAnnealingLR` + `5 epoch linear warmup`，`AMP fp16`，`seed = 42` | 贴合 ShuffleNetV2 原论文小 weight decay（4e-5）最佳实践；单次运行约 1–1.5h (A100) / 1.5–2h (5070 Ti) / 3.5–4h (Kaggle T4×2) |
| **汇报指标** | Top-1 Accuracy（主指标）、Top-5 Accuracy、Params (M)、GFLOPs、训练时长、GPU、Git Commit Hash | 由 `train.py` 与 `eval.py` 自动记录至 `records/experiment_log.csv` |

---

## 3. 整体改进故事线与实验矩阵（黄金三角）

**核心科学问题**：在有限训练数据（20% ImageNet-1K）下，2.28M 的超轻量网络 ShuffleNetV2 x1.0 面临三大瓶颈——**通道表征能力受限、小容量与有限数据下的正则/增强权衡敏感、缺乏大模型隐式类别关系监督**。三位成员分别从三个正交维度切入，单因素受控改进并做消融：

| 实验编号 | 负责角色 | 所属方向 | 单一改动说明（相对 E0） | 预期效果与分析价值 | 配置文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sanity** | 全组共享 | 管线核验 | 仅评估官方预训练权重（不作对照基线） | 验证 50k 验证集 Top-1 ≈ 69.36%，证明评估零 Bug | `eval.py --official-sanity-check` |
| **E0** | 统筹/基线 | Baseline | `ShuffleNetV2 x1.0` 从头训练 90 epoch | 全组唯一受控对照基线（预期 Top-1 ~48%–54%） | `configs/e0_baseline.yaml` |
| **E1a** | **成员 A** | 方向 D：特征表达 | 在 Stages 2–4 所有 block 后加入 **SE 通道注意力**（`reduction=8`） | 仅增 ~0.34M 参数、几乎零 FLOPs，增强跨通道重标定 | `configs/e1a_se_all.yaml` |
| **E1b** | **成员 A** | 方向 D 消融 | 改用无降维超轻量 **ECA 注意力**（全网仅增 **72 个参数**！）或仅 Stage 4 加 SE（`e1c`） | 消融注意力参数开销与插入位置，量化“参数-精度”权衡 | `configs/e1b_eca_ablation.yaml` |
| **E2a** | **成员 B** | 方向 A/B：正则与增强 | 交叉熵引入 **Label Smoothing（ε=0.1）** | 缓解每类 256 张图时的过拟合，提升泛化与校准度 | `configs/e2a_label_smoothing.yaml` |
| **E2b** | **成员 B** | 方向 A/B 消融/负结果对照 | 引入较强 **Mixup（α=0.4）**（不加 LS） | **极佳的诚实负结果/边界分析候选**：2.28M 轻量模型在强样本混合下易出现欠拟合、训练收敛变慢或掉点，可直接支撑作业 8.4 必报的失败/无提升分析 | `configs/e2b_mixup_ablation.yaml` |
| **E3a** | **成员 C** | 方向 C：知识蒸馏 | 冻结 `torchvision` 预训练 **ResNet-50** 教师，施加 **Logits KL 蒸馏**（`T=4.0, α=0.5`） | **推理阶段 0 额外参数、0 额外 FLOPs**，在 20% 子集上预期提分最显著 | `configs/e3a_kd_resnet50.yaml` |
| **E3b** | **成员 C** | 方向 C 消融 | 去除温度平滑，设 **`T=1.0, α=0.5`**（仅做硬尖锐概率匹配） | 消融温度超参，验证“高温软标签携带类间暗知识”的因果机制 | `configs/e3b_kd_temp1_ablation.yaml` |
| **E4（可选）** | 视算力收尾 | 整体融合 | 叠加三位成员各自验证有效的正向改动（如 `SE + LS + KD`） | 检验正向改动的可叠加性，串联“基线 → 单项改进 → 消融 → 最终集成”闭环 | `configs/e4_combined_best.yaml` |

> **学术诚信细节（答辩加分点）**：E3a/E3b 使用官方预训练 ResNet-50 教师时，教师严格冻结且**仅在 20% 训练集图像上前向推理、绝不接触验证集**。我们在报告第 8 节“局限与讨论”中主动指出：教师权重本身源自全量 ImageNet-1K 预训练，因此 KD 增益同时包含“模型容量蒸馏”与“教师隐含的跨数据规模先验”，体现极强的科研严谨性。

---

## 4. 三人角色认领与异构硬件匹配建议（供开会认领）

你们组现有三类设备：**本地 RTX 5070 Ti (+3060)**、**Google Colab Pro (L4/A100)**、**Kaggle 免费额度 (T4×2, 30h/周)**。建议按算力开销精准认领：

| 角色 | 推荐认领设备 | 负责实验 | 单次耗时预估 | 需负责的工程/文档任务 | 交叉复现对象 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **成员 A（结构改进负责人）** | **Colab Pro** 或 **5070 Ti** | `E0`（或与成员 C 协定）+ `E1a` + `E1b` | A100 ~1.2h/组<br>5070 Ti ~1.8h/组 | 维护 `src/models/`、汇报“选型与基线复现 + 通道注意力改进” | 独立复现评估 **成员 C** 的模型 |
| **成员 B（正则与增强负责人）** | **Kaggle 免费 T4×2**（计算最轻、无教师开销） | `E2a` + `E2b` | Kaggle T4×2 ~3.5–4h/组（总计 ~8h，远低于 30h/周限额） | 维护 `src/losses.py` 中 LS/Mixup、撰写**负结果/欠拟合深度分析**与训练曲线对比 | 独立复现评估 **成员 A** 的模型 |
| **成员 C（知识蒸馏负责人）** | **本地 RTX 5070 Ti**（无时长限制、本地零费用，最适合带教师前向的 KD） | `E3a` + `E3b` +（可选 `E4`） | 5070 Ti ~2.5h/组（含 ResNet-50 教师前向） | 维护 KD 蒸馏模块、主导“参数/FLOPs vs 精度”总结与最终集成实验 | 独立复现评估 **成员 B** 的模型 |

---

## 5. 三端数据统一方案（方案 A 优先 + 方案 C 兜底）

为了彻底避开“Google Drive 直接读 133 万零散小图必卡死”的陷阱，并确保 5070 Ti / Colab Pro / Kaggle 三端使用的图片 **100% 字节级一致**：

1. **一次性打包（在 Kaggle 上完成，约 15 分钟）**：
   - 运行 `notebooks/01_kaggle_pack_subset.ipynb`（调用 `scripts/build_subset_and_tar.py`），直接从 Kaggle 内置的 `imagenet-object-localization-challenge` 中按 `seed=42` 抽取每类 256 张训练图（256,000 张）+ 完整 50,000 张验证图（自动按 `LOC_val_solution.csv` 归类到 1,000 个 synset 文件夹）。
   - 生成约 **33GB** 的 `.tar` 分片（`train_00.tar` ~ `train_07.tar` + `val.tar`）以及确定性清单 `splits/train_20pct.txt`、`splits/val_50k.txt`、`splits/classes.txt` 与 `splits/dataset_sha256.json`。
   - 将 `splits/`（仅几 MB 的文本文件）提交至 GitHub `main` 分支锁死。
2. **三端分发（两手准备，接口完全统一）**：
   - **方案 A（首选：Kaggle 私有数据集，免费额度 100GB）**：将打包好的 ~33GB `.tar` 发布为团队私有 Kaggle Dataset（邀请另两位同学为 Collaborator）。
     - Kaggle 同学：1 键挂载，零下载；
     - Colab Pro 同学：Notebook 开机用 `kaggle datasets download` 直拉到 `/content/` 本地高速盘（约 2–4 分钟），**完全不占 Google Drive 空间**，Drive 只存每组 ~10MB 的 `.pth` 权重和 `.csv` 日志；
     - 5070 Ti 同学：本地运行一次 `kaggle datasets download` + `scripts/unpack_tar_dataset.py` 解压到 SSD 永久复用。
   - **方案 C（兜底：共享网盘传同一份 `.tar` 分片）**：如某位同学访问 Kaggle API 不便，直接将上述完全相同的 9 个 `.tar` 文件传至 Google Drive / 夸克 / 百度网盘，所有人用同一条 `scripts/unpack_tar_dataset.py` 解压，SHA256 完全一致。

---

## 6. 里程碑执行时间线（建议 3–4 周节奏）

| 阶段 | 核心目标 | 交付标志 |
| :--- | :--- | :--- |
| **第 1 阶段（2–3 天）** | 团队开会认领 A/B/C → 建 GitHub 仓库推入本骨架 → Kaggle 完成 20% 子集 + 50k 验证集打包与 `splits/` 入库 → 跑通 `eval.py --official-sanity-check` | 官方 ShuffleNetV2 x1.0 在 50k 验证集上 Top-1 ≈ 69.36%，三端均成功解压数据 |
| **第 2 阶段（3–4 天）** | 跑通全组统一基线 **`E0`**（90 epoch）并记录首个正式 `commit hash` 与训练曲线 | `records/experiment_log.csv` 写入 E0 完整指标，权重上传共享盘 |
| **第 3 阶段（5–7 天）** | 三人并行在各自 Git 分支完成主改进 + 消融（`E1a/E1b`, `E2a/E2b`, `E3a/E3b`）并合并 PR | 7 组必做实验全部落表，含各自真实 `commit hash` 与训练历史 |
| **第 4 阶段（3–4 天）** | 循环交叉复现评估（A 验 C、B 验 A、C 验 B）+ 可选跑 `E4` 三合一实验 + 用 `scripts/plot_results.py` 出图 | `docs/TEAM_ROLES_AND_CROSS_EVAL.md` 填满真实互验数据，图表全部生成 |
| **第 5 阶段（3–4 天）** | 按 `docs/REPORT_OUTLINE.md` 撰写结果分析文档 + 制作 10 分钟汇报 PPT 并掐表排练 2 遍 | 打包代码仓库链接、实验记录表、分析报告与 PPT，确保汇报严格 ≤ 10 分钟 |
