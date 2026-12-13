# `figures/` 实验可视化图表目录说明

本目录存放由 `scripts/plot_results.py` 基于全组 **11 组完整 60-epoch 实验**（`E0 / E0b / E1a ~ E4b`，含 `E3c`）自动生成的高分辨率实测图表（180 DPI）。所有图表均使用可读的中英文模型名称标签（不含裸编号），并在柱状图上将 `E4a / E4b` 相对同批大小对照基线 `E0b (55.57%)` 标注纯净增益，可直接插入实验报告与 PPT。

## 1. 全组统一汇总图表（按独立用途语义命名，可按页单独复用）

| 文件名 | 内容说明 | 建议嵌入位置 |
| :--- | :--- | :--- |
| `shufflenetv2_accuracy_comparison.png` | 全部 11 组实验 Top-1 / Top-5 柱状对比图（`E4a/E4b` 相对 `E0b` 标净增，其余相对 `E0`） | 报告 4 节 / PPT P10 全组汇总页（张鑫炜） |
| `shufflenetv2_params_vs_top1_tradeoff.png` | 推理参数量 (M) vs Val Top-1 (%) 权衡散点图（突出 2.279M 零推理开销线与 `+SE 2.619M` 权衡） | 报告 5 节 / PPT P8 轻量化权衡页（王振宇） |
| `shufflenetv2_train_loss_curve.png` | 独立 60 epoch 训练目标损失收敛曲线（图例置右外侧零遮挡） | 报告 6 节 / PPT P6 欠拟合边界参考（彭伟鑫） |
| `shufflenetv2_val_top1_curve.png` | 独立 60 epoch 完整 50k 验证集 Top-1 收敛曲线（图例标注各组最佳 Top-1） | 报告 4–5 节 / PPT 消融对比参考 |
| `shufflenetv2_train_val_curves_combined.png` | Train Loss + Val Top-1 双联收敛对比总图（实线=主方案 / 虚线=消融） | 报告 4 节总览 / PPT 附录或机理对比 |

## 2. 专题子目录

- `figures/member_c/`：成员 C 方向 C 知识蒸馏专题对比图（`E0 / E3a / E3b` 独立对照留档）。

## 重新生成命令（若后续追加 `E5` 可一键刷新）

```bash
python scripts/plot_results.py --log-csv records/experiment_log.csv --outputs-dir outputs --fig-dir figures
```
