# `figures/` 实验可视化图表目录说明

本目录存放由 `scripts/plot_results.py` 自动生成的高分辨率实测图表（180 DPI，图例统一使用可读模型名称如 `ShuffleNetV2 x1.0 Baseline`、`+ SE (Stages 2–4, r=8)`、`+ ECA (Stages 2–4, 消融)`，便于直接插入课程实验报告与 10 分钟汇报 PPT）。

## 图表文件索引（按独立用途语义命名，可按页单独复用）

| 文件名 | 内容说明 | 建议嵌入位置 |
| :--- | :--- | :--- |
| `shufflenetv2_accuracy_comparison.png` | Top-1 / Top-5 准确率柱状对比图（带 Baseline 基准线与相对增减百分比） | 报告 4 节 / PPT 关键结果页 |
| `shufflenetv2_train_loss_curve.png` | 独立 60 epoch 训练损失收敛曲线 | 报告 6 节 / PPT 负结果与过拟合分析页 |
| `shufflenetv2_val_top1_curve.png` | 独立 60 epoch 完整 50k 验证集 Top-1 收敛曲线 | 报告 4–5 节 / PPT 消融对比页 |
| `shufflenetv2_train_val_curves_combined.png` | Train Loss + Val Top-1 双联收敛对比总图 | 报告 4 节总览 |
| `shufflenetv2_params_vs_top1_tradeoff.png` | 推理参数量 (M) vs Val Top-1 (%) 权衡散点图 | 报告 5 节 / PPT 轻量化权衡页 |

## 重新生成命令（新增成员 B / C 实验结果后一键刷新）

```bash
python scripts/plot_results.py --log-csv records/experiment_log.csv --outputs-dir outputs --fig-dir figures
```
