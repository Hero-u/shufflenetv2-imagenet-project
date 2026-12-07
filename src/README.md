# `src/` 核心训练与评估模块说明

本目录包含项目全部核心 Python 模块，由根目录的 `train.py` 与 `eval.py` 统一调用，实现数据读取、模型构建、受控损失函数与实验日志记录的解耦。

---

## 模块清单与职责

| 文件 / 子目录 | 核心职责 | 关键接口 |
| :--- | :--- | :--- |
| `__init__.py` | 将 `src` 声明为标准 Python 包 | - |
| `dataset.py` | 统一 ImageNet-1K 224×224 数据加载与标准预处理（同时兼容解压后的 ImageFolder 与 Kaggle `--kaggle-raw` 原始目录 + `dataset/splits/*.txt` 清单） | `build_train_transform()`、`build_val_transform()`、`ManifestImageDataset`、`build_datasets()`、`build_val_loader()` |
| `losses.py` | 统一受控损失函数与知识蒸馏教师加载器：覆盖标准 CE（E0）、Mixup（成员 B）、冻结预训练 ResNet-50 Logits KL 蒸馏（成员 C）与 Label Smoothing（成员 D） | `mixup_batch()`、`build_teacher_model()`、`ControlledClassificationLoss` |
| `utils.py` | 工程与复现基础设施：锁死随机种子、自动捕获 Git Commit Hash（含 `-dirty` 检测）、读取 GPU 型号、统计可训练参数量、计算 Top-1/Top-5、自动追加写入 `experiment_log.csv` | `set_seed()`、`get_git_commit()`、`get_gpu_description()`、`count_parameters_m()`、`topk_accuracy()`、`AverageMeter`、`append_experiment_log()` |
| `models/` | ShuffleNetV2 基线封装与方向 A 通道注意力改进模块（详见 [models/README.md](./models/README.md)） | `build_shufflenetv2()`、`SEBlock`、`ECABlock` |

---

## 协作边界约定

- **成员 A** 主要维护 `src/models/`（方向 A：特征表达与通道注意力改进）；
- **成员 B** 主要维护 `src/dataset.py` 中的数据增强开关与 `src/losses.py` 中的 `mixup_batch()`（方向 B：数据增强）；
- **成员 C** 主要维护 `src/losses.py` 中的 `build_teacher_model()` 与 KL 知识蒸馏逻辑（方向 C：知识蒸馏）；
- **成员 D** 主要使用 `src/losses.py` 中的 `label_smoothing` 与 `src/models/shufflenetv2.py` 中的 `dropout` 开关（方向 D：损失与正则化），并负责全组数据核验与图表汇总；
- **验证集预处理 `build_val_transform()` 与评估协议全组锁死，禁止任何成员私自修改。**
