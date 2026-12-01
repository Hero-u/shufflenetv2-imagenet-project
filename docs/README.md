# `docs/` 协作规范与课程文档模板说明

本目录存放团队协作、Git 流程、交叉复现记录以及最终分析报告/汇报大纲，直接对应课程大作业的“团队协作要求”“最终提交要求”与“期末汇报要求”。

---

## 文件清单与用法

| 文件名 | 用途 | 何时填写 / 使用 |
| :--- | :--- | :--- |
| `COLAB_GUIDE.md` | **Google Colab Pro + Google Drive 保姆级实操指南**：从申请 HF Token、逐包打包 `.tar` 存 Drive、在 Colab 跑官方基模 Top-1 校验，到日常训练、断点续训与跨成员复现 | **在 Colab 上操作前必读**，按步骤逐节照做即可 |
| `GIT_WORKFLOW.md` | 3 人 Git 分支命名（`feat/member-a/b/c-*`）、正式训练前必须 commit 防 `-dirty`、PR 互审合入流程 | **项目启动阶段**全体成员必读，整个开发周期严格遵守 |
| `TEAM_ROLES_AND_CROSS_EVAL.md` | 成员 A/B/C 角色认领表、循环交叉复现互验记录表（A 验 C / B 验 A / C 验 B）、协作反思模板 | 1. 开会认领分工时填表 1；<br>2. 实验跑完做完交叉 `eval.py` 后填表 2；<br>3. 结题前填写第 3 节协作反思 |
| `REPORT_OUTLINE.md` | 对应任务书 7.3 的 8 段式结果分析报告大纲 + 对应第 8 节的 10 分钟汇报 PPT 分页与时间分配（严格 ≤ 9.5 min） | **结题写报告与做 PPT 阶段**按大纲逐节填入真实实验数据与 `scripts/plot_results.py` 生成的图表 |

> 根目录下的 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 为团队立项与总体执行蓝图，配合本目录三份文档一起使用。
