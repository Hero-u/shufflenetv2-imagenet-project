# `records/` 正式实验记录表说明

本目录存放全组共享的结构化实验记录总表，直接满足课程任务书 **7.2 实验记录表** 全部必填字段要求，也是最终报告、PPT 表格与 `scripts/plot_results.py` 自动作图的唯一权威数据源。

---

## 文件说明

| 文件名 | 说明 |
| :--- | :--- |
| `experiment_log.csv` | **全组统一总表**（16 列标准字段），目前已完整汇总 4 位成员全部 **11 组 60-epoch 实测实验**：**E0（54.470%）**、**E0b（55.568%，`bs=128` 严控对照基线）**、**E1a（55.482%）**、**E1b（53.732%）**、**E2a（55.844%）**、**E2b（54.578%）**、**E3a（54.532%）**、**E3b（56.598% 🏆）**、**E3c（54.510%）**、**E4a（56.210%，vs E0b +0.642%）**、**E4b（55.748%，vs E0b +0.180%）**。 |
| `member_c_temperature_followup.csv` | 成员 C 方向 C 温度探索专题子表（单独摘录 `E0 / E3a / E3b / E3c` 用于对照 `T=1/2/4` 温度曲线，全部 4 行现已并入上方主表 `experiment_log.csv`）。 |

---

## 使用与汇总规范

1. **自动写入**：每次运行 `train.py` 结束时，脚本会自动把本次实验的最佳验证集 Top-1/Top-5、参数量、训练耗时、GPU 型号与当前 Git Commit Hash 追加写入 `--log-csv` 指定的 CSV 文件中（默认即 `records/experiment_log.csv`）。
2. **禁止手动篡改指标**：所有数字必须来自真实训练/评估输出，并与 `outputs/<exp_id>/summary.json`、`history.csv` 核对一致；严禁填入论文官方数字充当自训基线。
3. **多人合并方式**：每次正式实验完成后，把自己新增记录合并到 `records/experiment_log.csv` 并随 PR 提交，按规范顺序（`E0 → E1 → E2 → E3 → E4 → E5`）排列。
4. **一键出图**：在仓库根目录运行 `python scripts/plot_results.py` 即可自动基于本表与 `outputs/*/history.csv` 刷新 `figures/` 下全部 5 张高清图表。
