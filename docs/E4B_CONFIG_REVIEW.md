# E4b 配置审读：ShuffleNetV2 x1.0 + Classifier Dropout (0.2)

> 审读对象：`configs/e4b_dropout_ablation.yaml`
> 对照基准：`configs/e0_baseline.yaml`、`configs/e4a_label_smoothing.yaml`
> 审读时间：2026-12-03

## 1. 配置本身：干净，单变量

与 E0 逐行 diff，**唯一的实质差异只有一行**：

```yaml
model:
  dropout: 0.2      # E0 为 0.0
```

`loss.label_smoothing` 保持 `0.0`，`augmentation`、`kd`、`train` 全部与 E0 一致。

与 E4a 的差异也是干净的正交关系：

| 实验 | dropout | label_smoothing | 正则来源 |
|---|---|---|---|
| E0 | 0.0 | 0.0 | 无 |
| **E4a** | 0.0 | **0.1** | 标签端（软目标） |
| **E4b** | **0.2** | 0.0 | 特征端（随机丢弃） |

这个设计是对的：E4a 与 E4b 恰好构成"标签正则 vs 特征正则"的对照，而且各自只动一个变量，消融结论可以归因。

## 2. 实现核对：能跑通，但有一处需要注意

`src/models/shufflenetv2.py:125-130`：

```python
if dropout > 0.0:
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
```

- ✅ Dropout 位置正确：在 `fc` **之前**（global pool 之后），是标准做法
- ✅ 只在 `dropout > 0.0` 时替换 `model.fc`，E0 的结构完全不受影响（保证基线可复现）
- ✅ `train.py:277` 和 `eval.py:114` 都读 `model_cfg.get("dropout", 0.0)`，训练与评估口径一致
- ⚠️ **注意**：`model.fc` 从 `nn.Linear` 变成了 `nn.Sequential`。如果后续要加载 E4b 的 `best.pth` 做特征提取或迁移，取权重的写法与 E0 不同：
  - E0：`model.fc.weight`
  - E4b：`model.fc[1].weight`

  评估脚本已适配，但如果写自定义分析脚本要留意。

## 3. 对结果的预期（基于 E0 实际数据）

E0 实测（`outputs/E0/summary.json`）：

| 指标 | E0 基线 |
|---|---|
| best Top-1 | **54.47%** |
| best Top-5 | 77.99% |
| 最优轮次 | 第 60 轮（仍在爬升） |
| 末轮 train Top-1 | 67.96% |
| 末轮 val Top-1 | 54.47% |

**关键信号：train 67.96% vs val 54.47%，gap 高达 13.5 个百分点，且第 60 轮验证精度还在涨。** 这是典型的 20% 子集过拟合——也正是成员 D 这个方向（正则化）选题的立论基础。

由此推断：

- **E4b 单独跑**大概率**略低于** E0（54.47%）。理由：Dropout 0.2 施加在分类头前，在 60 epoch 的短训练里通常还没到"正则收益超过容量损失"的拐点，且 E0 的最优轮就在第 60 轮，说明训练预算偏紧。合理预期区间 **53% ~ 54.5%**。
- **但这不是坏结果**。E4b 的价值在于提供"特征端正则无效/略负"的证据，反衬 E4a（Label Smoothing）的有效性。写报告时这是**加分项**——有阴性对照的消融比只有正结果的更可信。
- 如果 E4b 真的**高于** E0，那说明过拟合确实严重到 Dropout 能压住，需要在报告里解释为什么（结合 train/val gap 的变化幅度）。

> 报告写作建议：不要只报 best Top-1，**同时报 train-val gap 的变化**。E4b 即使 Top-1 略降，如果 gap 明显收窄（比如从 13.5pt 降到 8pt），那"抑制过拟合"的论点依然成立，只是"没转化成精度"。

## 4. 建议补充的两点（可选）

1. **建议同时记录 E4b 的 train/val gap**，作为"正则强度"的二级指标。`history.csv` 里已有 `train_top1` 和 `val_top1` 两列，直接算差值即可，不用改代码。
2. **如果时间允许**，可以考虑加一个 `dropout: 0.1` 的轻量消融（E4b'）。因为 0.2 在短训练里偏激进，0.1 更可能落在"既压 gap 又不掉精度"的甜点区。不过这是可选项，优先级低于把 E4a 跑完。

## 5. 结论

**配置可以直接用，无需修改。** 单变量控制干净、实现正确、与 E4a 构成合理的正交对照。

唯一要在报告里提前想好的是：**E4b 大概率是阴性结果，需要把它写成"有信息量的阴性结果"，而不是失败。**
