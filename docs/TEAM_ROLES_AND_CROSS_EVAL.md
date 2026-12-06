# 小组分工与交叉复现记录（4 人 A/B/C/D 协作版）

> 本文件直接对应课程大作业“六、团队协作要求”与“七、7.3 团队分工与协作反思”。请开会认领角色后填写真实姓名、学号、Commit Hash 与交叉复现指标；**由成员 D 统筹核验本表与 `records/experiment_log.csv` 的一致性**。

## 1. 成员角色认领与实验清单（4 人工作量均衡平摊）

> **受控接力说明**：全组只需 1 人基于 `main` 跑通 1 遍 `E0` 基线（已完成：`54.470% / 77.990%`）；四位成员在各自 `feat/member-*` 分支做改进实验时，**必须同样从随机初始化跑满 60 epoch**（切勿加载 `E0/best.pth` 微调）。各实验产出的最佳权重 `outputs/<exp_id>/best.pth`（约 17.6–20.2 MB）已直接托管于 GitHub 仓库，专供下方第 2 节独立交叉评估使用。

| 角色 | 姓名与学号 | 使用设备 | 负责的改进方向与额外统筹职责 | 负责实验编号 | 对应 Git 分支与正式 Commit | 产出权重与日志路径 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 成员 A | Hero-u（待补真实姓名/学号） | Google Colab Pro（NVIDIA L4） | **方向 D（结构注意力）**：SE / ECA 注意力与通道置换机理消融；前期仓库搭建、数据打包存 Drive 与官方校验 | **E0, E1a, E1b（均已完成）** | `main` & `feat/member-a-attention` / `ff2ea4da2a` | `outputs/E0/best.pth`、`outputs/E1a/best.pth`、`outputs/E1b/best.pth` 及对应 `history.csv` / `summary.json` |
| 成员 B |  | Kaggle 免费 T4×2 | **方向 A（数据增强）**：温和视觉增强 `ColorJitter + RandomErasing` vs 强混合 `Mixup(α=0.4)` 欠拟合边界消融 | E2a, E2b | `feat/member-b-augmentation` / `commit:` | `outputs/E2a/best.pth`、`outputs/E2b/best.pth` |
| 成员 C |  | 本地 RTX 5070 Ti | **方向 C（知识蒸馏）**：冻结预训练 ResNet-50 Logits 蒸馏（`T=4`）与温度消融（`T=1`），推理 0 额外开销 | E3a, E3b（+ 可选 E5） | `feat/member-c-kd` / `commit:` | `outputs/E3a/best.pth`、`outputs/E3b/best.pth` |
| 成员 D |  | Kaggle 免费 T4×2（或借用 Colab/5070 Ti） | **方向 B（损失正则）+ 数据核验 + 报告统稿 + PPT 主讲**：独立完成 1 组轻量 `Label Smoothing` 实验；统筹 4 人数据与互验核查、运行 `plot_results.py` 出终图、统稿实验报告并制作主讲 10 分钟 PPT | E4a（必做 1 组，可选 E4b） | `feat/member-d-reg-report` / `commit:` | `outputs/E4a/best.pth` + 终版 `figures/`、分析报告 |

---

## 2. 4 人闭环独立交叉复现互验记录

> **课程硬性要求**：每个改进方向，必须由**另一名成员**在不询问实现者的情况下，仅凭 `README.md`、YAML 配置与权重文件跑通完整 50,000 张验证集评估流程。

4 人闭环互验顺序：**成员 B 验成员 A → 成员 D 验成员 B → 成员 C 验成员 D → 成员 A 验成员 C**（并由成员 D 汇总核对全表无误）。

| 被复现实验与原作者 | 独立复核人 | 复核设备与日期 | 复核所用 Git Commit 与完整命令 | 原报告 Top-1 / Top-5 (%) | 复核实测 Top-1 / Top-5 (%) | 差异与原因说明 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| E0 (全组基线 / 成员 A) | 成员 D（数据核验） | RTX 3060 Laptop 6GB · 2026-12-07 | `4fefea46fc` — `python eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt outputs/E0/best.pth --batch-size 128` | **54.470 / 77.990** | **54.464 / 77.994** | −0.006 / +0.004 pt。浮点累加顺序差异（batch 加权平均 vs 精确计数），远小于 0.02% 阈值，判定一致 ✅ |
| E1a (成员 A · +SE) | 成员 B |  | `python eval.py --config configs/e1a_se_all.yaml --ckpt outputs/E1a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **55.482 / 78.684** |  |  |
| E1b (成员 A · +ECA 消融) | 成员 B |  | `python eval.py --config configs/e1b_eca_ablation.yaml --ckpt outputs/E1b/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **53.732 / 77.388** |  |  |
| E2a / E2b (成员 B · 数据增强) | 成员 D | RTX 3060 Laptop 6GB · 2026-12-07 | `4fefea46fc` — `python eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt outputs/E2a/best.pth`（E2b 同理换路径） | **E2a 55.844 / 78.850**<br>**E2b 54.578 / 78.146** | **E2a 55.834 / 78.848**<br>**E2b 54.582 / 78.138** | E2a −0.010 / −0.002 pt；E2b +0.004 / −0.008 pt。均为浮点累加差异，判定一致 ✅ |
| E3a / E3b (成员 C · 知识蒸馏) | 成员 A |  | `python eval.py --config configs/e3a_kd_resnet50.yaml --ckpt outputs/E3a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` |  |  |  |
| E4a (成员 D · Label Smoothing) | 成员 C |  | `python eval.py --config configs/e4a_label_smoothing.yaml --ckpt outputs/E4a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **56.210 / 79.184** |  |  |

> **成员 D 已完成部分（2026-12-07）**：E0、E2a、E2b 三项独立复评，命令与原始数据见 `outputs/<exp>/eval_crosscheck.json`。
> 三项实测与原报告最大偏差 **0.010 pt**，全部落在浮点误差范围内，**判定复现一致**。
> 同时已核对 `records/experiment_log.csv` 中这三条的 `Top-1` 与 `outputs/<exp>/summary.json` 完全一致（差 0.000）。
>
> 待其他成员完成：E1a/E1b（成员 B）、E3a/E3b（成员 A）、E4a（成员 C）。

---

## 3. 成员 D 数据核验清单（汇总交接前逐项打勾）

- [x] 核对 `records/experiment_log.csv` 中每条记录的 `Top-1 / Top-5 / 参数量 / Commit` 与对应 `outputs/<exp_id>/summary.json` 完全一致（**已完成 E0 / E2a / E2b 三项，差 0.000**；其余待各成员产物合入后复核）；
- [ ] 确认 4 位成员各自至少有 1 个正式独立 Commit（无 `-dirty`）与 1 个完整闭环交叉复现记录；
- [x] 在全部实验合入 `main` 后重新运行 `python scripts/plot_results.py`，确认 `figures/` 下 5 张图全部更新且标签清晰无遮挡（**已于 2026-12-07 刷新，含 E0/E1a/E1b/E2a/E2b/E4a/E4b 共 7 组；E3a/E3b 合入后需再刷一次**）；
- [ ] 收集成员 A / B / C 各自方向的 1 段核心分析素材，统稿最终实验报告与 10 分钟汇报 PPT，提前掐表排练确保 ≤ 9.5 分钟。

---

## 4. 团队协作与工程反思（用于报告 7.3.7 与汇报第 5 节）

请结合实际过程如实记录：
1. **统一约定落地情况**：全组如何锁死 20% 训练子集清单（`dataset/splits/train_20pct.txt`）、50k 验证集（`dataset/splits/val_50k.txt`）与评估脚本？在 Colab 上通过 `pack_from_hf_colab.py` 打包至 Google Drive 后，官方预训练权重的 sanity-check 实测 Top-1 = `69.348%` / Top-5 = `88.310%`。
2. **协作中遇到的最大工程或沟通障碍**：例如（按真实经历填写）如何避免 Google Drive 零散小图 I/O 陷阱、如何从 3 人扩展为 4 人并设计 A/B/C/D 四方向与主讲分工避免“一人跑代码一人写 PPT”的假分工、异构硬件（Colab Pro L4 / 本地 RTX 5070 Ti CUDA 12.8+ / Kaggle T4×2）如何统一环境与核验？
3. **跨成员复现的发现与改进**：交叉运行 `eval.py` 时有没有遇到路径/依赖/参数缺失，后来怎么补进 `README.md` 的？
