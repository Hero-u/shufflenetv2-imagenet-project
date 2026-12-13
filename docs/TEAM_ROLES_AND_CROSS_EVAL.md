# 小组分工与交叉复现记录（4 人 A/B/C/D 协作版）

> 本文件直接对应课程大作业“六、团队协作要求”与“七、7.3 团队分工与协作反思”。已汇总全部 4 位成员的真实姓名、GitHub 账号、真实设备、正式 Commit 与 11 组实验产出；**请各位同学补填学号，并完成第 2.2 节剩余跨成员异机 `eval.py` 复核（由成员 D · 张鑫炜终核）**。

## 1. 成员角色认领与实验清单（4 人 11 组实验全部完成）

> **受控接力说明**：全组共用成员 A 基于干净 `main` 跑通的 `bs=256` 唯一基线 `E0`（`54.470% / 77.990%`），成员 D 在本地 6GB 显存上补跑了 `bs=128` 严控对照基线 `E0b`（`55.568% / 78.808%`）；四位成员在各自 `feat/member-*` 分支均从随机初始化跑满 60 epoch。全部 11 组实验的 `outputs/<exp_id>/best.pth`（17.6–20.2 MB）、`history.csv`、`summary.json`、`config_used.yaml` 已全部合入 GitHub `main` 分支托管。

| 角色 | 真实姓名与 GitHub 账号（可补学号） | 实际使用设备 | 负责的改进方向与额外统筹职责 | 已完成实验编号 | Git 分支与正式 Commit | 产出权重与日志路径 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **成员 A** | **刘豪杰**（`Hero-u`） | Google Colab Pro（NVIDIA L4） | **方向 A（特征表达与通道注意力）**：SE / ECA 注意力与通道置换机理消融；前期仓库搭建、数据打包存 Drive、官方校验、分支合入；**PPT 第 1 段汇报（P1–P4，2.5 min）** | **E0, E1a, E1b**（3 组已完成） | `main` & `feat/member-a-attention` / `ff2ea4da2a` | `outputs/E0..E1b/best.pth` 及对应日志 |
| **成员 B** | **彭伟鑫**（`Milan`） | Kaggle（2×Tesla T4） | **方向 B（数据增强策略）**：温和视觉增强 `ColorJitter + RandomErasing` vs 强混合 `Mixup(α=0.4)` 欠拟合边界消融；**PPT 第 2 段汇报（P5–P6，2.0 min）** | **E2a, E2b**（2 组已完成，PR #2 已合入） | `feat/member-b-augmentation` / `c80007bbad`, `841a6787d7` | `outputs/E2a..E2b/best.pth` 及对应日志 |
| **成员 C** | **王振宇**（`birdCN`） | 本地 NVIDIA GeForce RTX 5070 Ti | **方向 C（知识蒸馏迁移）**：冻结预训练 ResNet-50 (`IMAGENET1K_V2`) Logits 蒸馏与 `T=4/2/1` 完整温度曲线消融，撰写专题分析并完成本地复评；**PPT 第 3 段汇报（P7–P8，2.5 min）** | **E3a, E3b, E3c**（3 组已完成，已合入 `main`） | `feat/member-c-kd` / `841a6787d7`, `701c76e6b4` | `outputs/E3a..E3c/best.pth`、`docs/member_c_*.md` |
| **成员 D** | **张鑫炜**（`HHH-321`） | 本地 NVIDIA GeForce RTX 3060 Laptop (6GB) | **方向 D（损失与正则化）+ 数据核验 + 报告统稿 + PPT 排版**：完成 `Label Smoothing`、`Classifier Dropout` 与 **`E0b (bs=128)` 受控对照基线**、本地官方校验、修复 `train.py` 生效超参落盘并完成 `E0/E2a/E2b` 跨成员互验；**PPT 第 4 段汇报（P9–P11，2.5 min）** | **E0b, E4a, E4b**（3 组均已完成，PR #3/#5/#6 已合入） | `feat/member-d-reg-report` / `7646d59f74`, `e73704ce0b`, `9fc8b4e69c` | `outputs/E0b..E4b/best.pth`、`eval_best.json`、`eval_crosscheck.json` |

---

## 2. 4 人闭环独立交叉复现互验记录

> **课程硬性要求**：每个改进方向，必须由**另一名成员**在不询问实现者的情况下，仅凭 `README.md`、YAML 配置与权重文件跑通完整 50,000 张验证集评估流程。

### 2.1 已完成的自机独立 `eval.py` 复核记录（供对照基准，不可替代下方跨成员互验）

| 实验与设备 | 复核脚本与 Commit | 训练记录 Top-1 / Top-5 (%) | `eval.py` 独立复测 Top-1 / Top-5 (%) | 差异说明 | 留证文件 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 官方 Sanity Check（张鑫炜 · RTX 3060L） | `42675c9811` | 69.348 / 88.310 (Colab) | **69.358 / 88.314** | +0.010 / +0.004（跨硬件 cuDNN 正常浮点差异） | `outputs/sanity_check.json` |
| E3a（王振宇 · RTX 5070 Ti） | `841a6787d7` | 54.532 / 79.010 | **54.544 / 79.016** | +0.012 / +0.006（ep59 `best.pth`） | `docs/member_c_results.md` |
| E3b（王振宇 · RTX 5070 Ti） | `841a6787d7` | 56.598 / 80.084 | **56.586 / 80.086** | -0.012 / +0.002（ep59 `best.pth`） | `docs/member_c_results.md` |
| E3c（王振宇 · RTX 5070 Ti） | `701c76e6b4` | 54.510 / 78.936 | **54.512 / 78.936** | +0.002 / 0.000（ep60 `best.pth`） | `docs/member_c_temperature_followup.md` |
| E4a（张鑫炜 · RTX 3060L） | `77c47b6857-dirty` | 56.210 / 79.184 | **56.204 / 79.180** | -0.006 / -0.004（ep60 `best.pth`） | `outputs/E4a/eval_best.json` |
| E4b（张鑫炜 · RTX 3060L） | `d199e17fa0-dirty` | 55.748 / 79.172 | **55.754 / 79.174** | +0.006 / +0.002（ep59 `best.pth`） | `outputs/E4b/eval_best.json` |
| E0b（张鑫炜 · RTX 3060L） | `8d726e9781` | 55.568 / 78.808 | **55.582 / 78.810** | +0.014 / +0.002（ep60 `best.pth`） | `outputs/E0b/eval_best.json` |

### 2.2 跨成员异机闭环交叉复现互验表（`E0 / E2a / E2b` 已由张鑫炜完成实测！）

4 人闭环互验顺序：**彭伟鑫验 A → 张鑫炜验 B/E0 → 王振宇验 D → 刘豪杰验 C**（全组权重已在 `main` 分支 `outputs/*/best.pth`，`git pull` 后单条 `eval.py` 命令约 2–4 分钟即可跑完）。

| 被复现实验与原作者 | 独立复核人 | 复核设备与日期 | 复核所用 Git Commit 与完整命令 | 原报告 Top-1 / Top-5 (%) | 跨成员复核实测 Top-1 / Top-5 (%) | 差异与原因说明 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **E0** (全组基线 / 刘豪杰) | 成员 D · 张鑫炜 (`HHH-321`) | RTX 3060 Laptop 6GB · 2026-12-07 | `4fefea46fc` · `python eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt outputs/E0/best.pth --batch-size 128 --num-workers 4` | **54.470 / 77.990** | **54.464 / 77.994** | −0.006% / +0.004%；浮点累加顺序差异，远小于 0.02% 阈值，**判定一致** ✅ 留证 `outputs/E0/eval_crosscheck.json` |
| **E1a** (刘豪杰 · +SE) | 成员 B · 彭伟鑫 (`Milan`) | _待填_ | `python eval.py --config configs/e1a_se_all.yaml --ckpt outputs/E1a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **55.482 / 78.684** | _待复测_ | |
| **E1b** (刘豪杰 · +ECA 消融) | 成员 B · 彭伟鑫 (`Milan`) | _待填_ | `python eval.py --config configs/e1b_eca_ablation.yaml --ckpt outputs/E1b/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **53.732 / 77.388** | _待复测_ | |
| **E2a** (彭伟鑫 · +CJ+RE) | 成员 D · 张鑫炜 (`HHH-321`) | RTX 3060 Laptop 6GB · 2026-12-07 | `4fefea46fc` · `python eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt outputs/E2a/best.pth --batch-size 128 --num-workers 4` | **55.844 / 78.850** | **55.834 / 78.848** | −0.010% / −0.002%；浮点累加差异，**判定一致** ✅ 留证 `outputs/E2a/eval_crosscheck.json` |
| **E2b** (彭伟鑫 · +Mixup) | 成员 D · 张鑫炜 (`HHH-321`) | RTX 3060 Laptop 6GB · 2026-12-07 | `4fefea46fc` · `python eval.py --data-dir E:/imagenet1k_20pct_tar/unpacked --val-split-file dataset/splits/val_50k.txt --ckpt outputs/E2b/best.pth --batch-size 128 --num-workers 4` | **54.578 / 78.146** | **54.582 / 78.138** | +0.004% / −0.008%；浮点累加差异，**判定一致** ✅ 留证 `outputs/E2b/eval_crosscheck.json` |
| **E3a** (王振宇 · +KD T=4) | 成员 A · 刘豪杰 (`Hero-u`) | _待填_ | `python eval.py --config configs/e3a_kd_resnet50.yaml --ckpt outputs/E3a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **54.532 / 79.010** | _待复测_ | |
| **E3b** (王振宇 · +KD T=1) | 成员 A · 刘豪杰 (`Hero-u`) | _待填_ | `python eval.py --config configs/e3b_kd_temp1_ablation.yaml --ckpt outputs/E3b/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **56.598 / 80.084** | _待复测_ | |
| **E3c** (王振宇 · +KD T=2) | 成员 A · 刘豪杰 (`Hero-u`) | _待填_ | `python eval.py --config configs/e3c_kd_temp2_exploratory.yaml --ckpt outputs/E3c/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **54.510 / 78.936** | _待复测_ | |
| **E4a** (张鑫炜 · +LS) | 成员 C · 王振宇 (`birdCN`) | _待填_ | `python eval.py --config configs/e4a_label_smoothing.yaml --ckpt outputs/E4a/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **56.210 / 79.184** | _待复测_ | |
| **E4b** (张鑫炜 · +Dropout) | 成员 C · 王振宇 (`birdCN`) | _待填_ | `python eval.py --config configs/e4b_dropout_ablation.yaml --ckpt outputs/E4b/best.pth --data-dir ... --val-split-file dataset/splits/val_50k.txt` | **55.748 / 79.172** | _待复测_ | |

---

## 3. 成员 D 数据核验清单（汇总交接前逐项打勾）

- [x] 核对 `records/experiment_log.csv` 中全部 11 条记录（`E0 / E0b / E1a ~ E4b`，含 `E3c`）的 `Top-1 / Top-5 / 参数量 / Commit` 与对应 `outputs/<exp_id>/summary.json`、`history.csv` 完全一致；
- [x] 补跑并入库 `E0b (bs=128)` 受控基线（`55.568%`），彻底剥离小 batch 效应（`+1.098%`）与方向 D 纯正则净增益（`LS +0.642%` / `Dropout +0.180%`）；
- [x] 在全部 11 组实验合入 `main` 后重新运行 `python scripts/plot_results.py`，确认 `figures/` 下 5 张图已刷新且零遮挡、标签直观；
- [x] 成员 D · 张鑫炜完成 `E0 / E2a / E2b` 跨成员异机复测（均在 `0.01%` 误差内，留证 `eval_crosscheck.json`）；
- [ ] 补全第 1 节学号与第 2.2 节剩余 3 位成员的异机跨成员 `eval.py` 互验实测值（注意使用干净工作区避免 `-dirty`）；
- [ ] 请成员 B · 彭伟鑫核实 `E2a` 在 Kaggle 第 31 轮跨会话续训时 `train_loss` 下探与 `epoch_sec` 提速的具体操作记录；
- [ ] 成员 D · 张鑫炜统稿最终实验报告并统一整套 PPT 视觉排版，4 位成员（刘豪杰 / 彭伟鑫 / 王振宇 / 张鑫炜）按每人至少 2 页的分段接力方案（2.5 + 2.0 + 2.5 + 2.5 = 9.5 min）提前合练掐表确保不超时。

---

## 4. 团队协作与工程反思（用于报告 7.3.7 与汇报第 11 页）

以下为真实协作过程沉淀的核心反思点，可直接写入报告与 PPT：
1. **统一协议与跨硬件一致性落地**：全组锁死 `dataset/splits/train_20pct.txt`（256k）与 `val_50k.txt`（50k）SHA256，在 Colab Pro（L4）、Kaggle（2×T4）、本地 RTX 5070 Ti（CUDA 12.8+）与本地 RTX 3060 Laptop（6GB）四套异构设备上跑通同一份代码库；双端官方预训练校验误差仅 `0.010%`（69.348% vs 69.358%），跨成员异机复测 `E0 / E2a / E2b` 误差均 ≤ `0.010%`。
2. **真实工程排坑与代码演进**：
   - **配置审计漏洞修复**：张鑫炜在 6GB 显存上通过 CLI `--batch-size 128` 跑完 `E4a` 后，发现原始 `train.py` 仅将未覆盖的 YAML 写入 `config_used.yaml` 导致记录偏差，随即提交 `9fc8b4e69c` 修复为落盘“实际生效超参”，并主动新建 `configs/e0b_baseline_b128.yaml` 严控变量；
   - **长训中断与断点治理**：张鑫炜遭遇 Windows Update 强制重启后完成系统事件日志复盘（`docs/E4A_INTERRUPTION_POSTMORTEM.md`）并补充 `scripts/run_with_log.py` 与防覆盖保护；彭伟鑫在 Kaggle 12h 会话限制下完成分段续训；王振宇在第 59 轮后无损续跑第 60 轮并主动加跑 `E3c (T=2)` 补全反直觉温度曲线；
   - **PR 规范与合并治理**：4 位成员分设 `feat/member-a/b/c/d-*` 分支并行开发，所有 PR 顺利合入 `main`，最终由统一核验流程整合 `records/experiment_log.csv`、5 张可读标签图表与 12 页精简版期末汇报 PPT。
