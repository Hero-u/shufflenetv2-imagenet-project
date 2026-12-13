# `docs/` 协作规范、专题实验分析与课程文档说明

本目录存放团队协作规范、交叉复现记录、最终报告/PPT 模板，以及各成员在实操与专题消融中沉淀的排坑复盘文档。

---

## 1. 全组核心协作与结题文档

| 文件名 | 用途 | 当前状态 |
| :--- | :--- | :--- |
| `COLAB_GUIDE.md` | **Google Colab Pro + Google Drive 保姆级实操指南**：HF Token 申请、逐片打包 `.tar` 存 Drive、官方校验与日常训练/续训 | 已完成 |
| `GIT_WORKFLOW.md` | 4 人 Git 分支命名（`feat/member-a/b/c/d-*`）、正式训练前 commit 防 `-dirty`、PR 互审合入流程 | 已完成 |
| `TEAM_ROLES_AND_CROSS_EVAL.md` | 成员 A/B/C/D 角色认领表、自机复评记录、4 人闭环跨成员 `eval.py` 互验表（`E0/E2a/E2b` 已实测）、成员 D 核验清单与协作反思 | 已汇总 11 组实验，待补其余三组异机互验 |
| `REPORT_OUTLINE.md` | 对应任务书 7.3 的完整 8 段式结果分析报告 + 对应第 8 节的 10 分钟 **4 人分段接力汇报** PPT 分页方案（总计 ≤ 9.5 min） | **已填入全部 11 组实测数据（含 `E0b` 批大小解耦）与三组负结果机理分析** |
| `ShuffleNetV2_ImageNet1K_期末汇报_精简版.pptx` | **12 页深圳理工大学（SUAT）紫色主题终版汇报 PPT**（4 人分段接力、每人至少 2 页：刘豪杰 / 彭伟鑫 / 王振宇 / 张鑫炜，含 4 张分方向定制高清图 + 2 张全局汇总图 + Q&A 附录表） | **已完成并逐页渲染核验** |
| `PRESENTATION_SCRIPT.md` | **与 12 页终版 PPT 逐页严格匹配的 4 人分段接力讲稿**（总时长 9 分 20 秒 ≤ 10 分钟，含指向动作、交接话术与 5 道高频评委 Q&A 应答库） | **已完成** |

---

## 2. 成员 C（方向 C · 知识蒸馏）专题实验文档

| 文件名 | 用途 |
| :--- | :--- |
| `member_c_results.md` | `E3a (T=4)` 与 `E3b (T=1)` 的训练明细、50k 本地 `eval.py` 复评结果、参数量与第 59 轮续跑记录 |
| `member_c_temperature_followup.md` | 可选温度探索 `E3c (T=2)` 专题报告，与 `E3a/E3b` 共同验证 `T=1 >> T=2 ≈ T=4` 的温度效应 |

---

## 3. 成员 D（方向 D · 本地 Windows RTX 3060L）工程复盘与实操记录

| 文件名 | 用途 |
| :--- | :--- |
| `E4B_CONFIG_REVIEW.md` | `E4b (+Dropout 0.2)` 跑前配置审读、实现核查（`model.fc` 包装差异）与 Train–Val Gap 预期分析 |
| `E4A_INTERRUPTION_POSTMORTEM.md` | `E4a` 训练期间遭遇 Windows Update 强制重启（事件日志 `Event 1074`）的完整根因复盘与防误覆盖续训方案 |
| `MEMBER_D_FULL_WORKFLOW.md` / `MEMBER_D_QUICKSTART.md` | 成员 D 本地 Windows 环境配置、Google Drive 数据下载、解压与训练完整步骤 |
| `LOCAL_ENV_SETUP.md` / `MANUAL_DATASET_DOWNLOAD.md` / `WHY_DRIVE_BLOCKED.md` / `DATASET_READY_AND_TRAIN.md` / `START_TRAINING_STEPS.md` | 本地环境搭建、国内网络访问 Google Drive 排障、数据集就绪校验（本地官方 Sanity Check `69.358%`）与训练启动记录 |

> 根目录下的 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 为团队立项与总体执行蓝图，配合本目录文档共同构成完整项目交付件。
