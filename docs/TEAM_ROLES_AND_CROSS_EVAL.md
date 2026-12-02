# 小组分工与交叉复现记录

> 本文件直接对应课程大作业“六、团队协作要求”与“七、7.3 团队分工与协作反思”。请开会认领角色后填写真实姓名、学号、Commit Hash 与交叉复现指标。

## 1. 成员角色认领与实验清单

> **受控接力说明**：全组只需 1 人基于 `main` 跑通 1 遍 `E0` 基线（已完成：`54.470% / 77.990%`）；三位成员在各自 `feat/member-*` 分支做改进实验时，**必须同样从随机初始化跑满 60 epoch**（切勿加载 `E0/best.pth` 微调）。各实验产出的最佳权重 `outputs/<exp_id>/best.pth`（约 17.6–20.2 MB）已直接托管于 GitHub 仓库，专供下方第 2 节独立交叉评估使用。

| 角色 | 姓名与学号 | 使用设备 | 负责的改进方向与依据 | 负责实验编号 | 对应 Git 分支与正式 Commit | 产出权重与日志路径 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 成员 A | Hero-u（待补真实姓名/学号） | Google Colab Pro（NVIDIA L4） | 方向 D：在 ShuffleNetV2 块后引入 SE / ECA 通道注意力并消融参数与通道置换机理 | **E0, E1a, E1b（均已完成）** | `main` & `feat/member-a-attention` / `ff2ea4da2a` | `outputs/E0/best.pth`、`outputs/E1a/best.pth`、`outputs/E1b/best.pth` 及对应 `history.csv` / `summary.json` |
| 成员 B |  | （推荐 Kaggle T4×2） | 方向 A/B：Label Smoothing 缓解有限数据过拟合 vs Mixup 检验轻量网络欠拟合边界 | E2a, E2b | `feat/member-b-reg` / `commit:` |  |
| 成员 C |  | （推荐本地 RTX 5070 Ti） | 方向 C：冻结预训练 ResNet-50 Logits 知识蒸馏与温度 T 消融（推理 0 额外开销） | E3a, E3b, (可选 E4) | `feat/member-c-kd` / `commit:` |  |

---

## 2. 独立交叉复现互验记录

> **课程硬性要求**：每个改进方向，必须由**另一名成员**在不询问实现者的情况下，仅凭 `README.md`、YAML 配置与权重文件跑通完整 50,000 张验证集评估流程。

建议闭环互验顺序：**成员 A 验成员 C → 成员 B 验成员 A → 成员 C 验成员 B**。

| 被复现实验与原作者 | 独立复核人 | 复核设备与日期 | 复核所用 Git Commit 与完整命令 | 原报告 Top-1 / Top-5 (%) | 复核实测 Top-1 / Top-5 (%) | 差异与原因说明 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| E0 (全组基线 / 成员 A) | 待复核 |  | `python eval.py --config configs/e0_baseline.yaml --ckpt outputs/E0/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **54.470 / 77.990** |  | （不同 GPU/cuDNN 浮点误差通常 < 0.02%） |
| E1a (成员 A · +SE) | 成员 B |  | `python eval.py --config configs/e1a_se_all.yaml --ckpt outputs/E1a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **55.482 / 78.684** |  |  |
| E1b (成员 A · +ECA 消融) | 成员 B |  | `python eval.py --config configs/e1b_eca_ablation.yaml --ckpt outputs/E1b/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **53.732 / 77.388** |  |  |
| E2a (成员 B) | 成员 C |  | `python eval.py --config configs/e2a_label_smoothing.yaml --ckpt outputs/E2a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` |  |  |  |
| E3a (成员 C) | 成员 A |  | `python eval.py --config configs/e3a_kd_resnet50.yaml --ckpt outputs/E3a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` |  |  |  |

---

## 3. 团队协作与工程反思（用于报告 7.3.7 与汇报第 5 节）

请结合实际过程如实记录：
1. **统一约定落地情况**：全组如何锁死 20% 训练子集清单（`dataset/splits/train_20pct.txt`）、50k 验证集（`dataset/splits/val_50k.txt`）与评估脚本？在 Colab 上通过 `pack_from_hf_colab.py` 打包至 Google Drive 后，官方预训练权重的 sanity-check 实测 Top-1 / Top-5 是多少？
2. **协作中遇到的最大工程或沟通障碍**：例如（按真实经历填写）如何避免 Google Drive 零散小图 I/O 陷阱（通过 `.tar` 分片 + 本地 `/content/` SSD 解压解决）、异构硬件（Colab Pro A100/L4 / 本地 RTX 5070 Ti CUDA 12.8 / Kaggle 12h 断点续训）如何排障并统一？
3. **跨成员复现的发现与改进**：交叉运行 `eval.py` 时有没有遇到路径/依赖/参数缺失，后来怎么补进 `README.md` 的？
