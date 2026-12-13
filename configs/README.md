# `configs/` 实验配置文件说明（4 人 A/B/C/D 四方向版）

本目录存放所有受控实验与消融实验的 YAML 配置文件。全组通过切换 `--config configs/<文件名>.yaml` 保证**每次只改变一个主要因素**，其余超参（60 epoch、Batch Size 256、SGD lr=0.2、momentum=0.9、weight_decay=4e-5、CosineAnnealingLR + 3 epoch warmup、分段验证 `val_freq=5` / 最后 10 轮每轮验证、seed=42、输入 224×224）完全一致。

---

## 1. 配置文件清单与 4 人分工对应

| 配置文件 | 实验编号 | 负责角色 | 相对 E0 的唯一受控改动 | 角色定位 |
| :--- | :---: | :---: | :--- | :--- |
| `e0_baseline.yaml` | **E0** | 全组共享（成员 A · 刘豪杰） | 无（标准 `ShuffleNetV2 x1.0` 从头训练，`bs=256`） | 唯一对照基线（已完成：`54.470%`） |
| `e0b_baseline_b128.yaml` | **E0b** | 成员 D · 张鑫炜（受控对照） | 仅将 `batch_size` 从 256 改为 128（`lr=0.2`） | `bs=128` 严控基线（**已完成：`55.568%`**，相对 E0 `+1.098%`，彻底剥离批大小混淆） |
| `e1a_se_all.yaml` | **E1a** | 成员 A · 刘豪杰（方向 A） | 在 `stage2/3/4` 每个块后加入 SE 通道注意力（`reduction=8`） | 方向 A 主改进（已完成：`55.482%`，+1.012%） |
| `e1b_eca_ablation.yaml` | **E1b** | 成员 A · 刘豪杰（方向 A） | 将 SE 替换为无降维 1D 卷积 ECA（全网仅增 72 参数） | 方向 A 消融 / 诚实负结果（已完成：`53.732%`，-0.738%） |
| `e1c_se_stage4_ablation.yaml` | **E1c** | 成员 A · 刘豪杰（方向 A） | 仅在高层语义 `stage4` 加入 SE 注意力 | 方向 A 插入位置消融（可选） |
| `e2a_aug_color_erase.yaml` | **E2a** | 成员 B · 彭伟鑫（方向 B） | 加入温和视觉增强 `ColorJitter(0.2) + RandomErasing(0.25)` | 方向 B 数据增强主改进（已完成：`55.844%`，+1.374%） |
| `e2b_mixup_ablation.yaml` | **E2b** | 成员 B · 彭伟鑫（方向 B） | 加入强样本混合 `Mixup(alpha=0.4)` | 方向 B 消融 / 欠拟合边界（已完成：`54.578%`，+0.108%） |
| `e3a_kd_resnet50.yaml` | **E3a** | 成员 C · 王振宇（方向 C） | 冻结预训练 ResNet-50 教师 Logits 蒸馏（`T=4.0, alpha=0.5`） | 方向 C 主改进，推理零开销（已完成：`54.532%`，+0.062%） |
| `e3b_kd_temp1_ablation.yaml` | **E3b** | 成员 C · 王振宇（方向 C） | 去除温度平滑（`T=1.0, alpha=0.5`） | 方向 C 温度消融 / 全场最佳（已完成：`56.598%`，+2.128% 🏆） |
| `e3c_kd_temp2_exploratory.yaml` | **E3c** | 成员 C · 王振宇（方向 C） | 仅将蒸馏温度设为 `T=2.0, alpha=0.5` | 方向 C 温度曲线补充探索（已完成：`54.510%`，+0.040%） |
| `e4a_label_smoothing.yaml` | **E4a** | 成员 D · 张鑫炜（方向 D） | 交叉熵引入 `Label Smoothing(epsilon=0.1)` | 方向 D 损失正则主改进（已完成：`56.210%`，vs E0b **+0.642% 净增**） |
| `e4b_dropout_ablation.yaml` | **E4b** | 成员 D · 张鑫炜（方向 D） | 分类头前加入 `Dropout(p=0.2)` | 方向 D 特征正则消融（已完成：`55.748%`，vs E0b **+0.180% 净增**，Val Loss 1.934 最低） |
| `e5_combined_best.yaml` | **E5** | 全组集成（可选） | 叠加四方向验证有效的正向改动（跑前关闭无效项，KD 建议用 `T=1.0`） | 正向组合收尾实验（视算力可选） |

---

## 2. 使用方式

在项目根目录传入 `--config` 即可启动对应实验（本地 RTX 5070 Ti 将 `--data-dir` 设为 `dataset/unpacked`，Colab Pro 设为 `/content/imagenet_data`）：
```bash
# 训练
python train.py --config configs/e4a_label_smoothing.yaml --data-dir dataset/unpacked --split-file dataset/splits/train_20pct.txt --val-split-file dataset/splits/val_50k.txt

# 跨成员独立复现评估（也可省略 --config，eval.py 会自动读取 checkpoint 内嵌配置）
python eval.py --config configs/e1a_se_all.yaml --ckpt outputs/E1a/best.pth --data-dir dataset/unpacked --val-split-file dataset/splits/val_50k.txt
```

## 3. 修改规范

- 如需调整超参做新消融，**不要覆盖已有正式配置**，请复制一份新的 YAML 文件（如 `e2c_mixup_02.yaml`）并在开跑前先 `git commit`，确保 `experiment_log.csv` 中的 Commit Hash 与配置文件严格一一对应。
- 正式认领分工后，可把各 YAML 中的 `experiment.member` 字段改为真实成员姓名。
