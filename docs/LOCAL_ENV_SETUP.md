# 本机 Python 训练环境说明（成员 D）

## 环境位置

- 虚拟环境：`E:\venvs\shufflenet`（建在 E 盘，因为 C 盘只剩 ~5GB）
- Python：3.13.6
- 激活方式：

```powershell
E:\venvs\shufflenet\Scripts\Activate.ps1
# 或直接用绝对路径
E:\venvs\shufflenet\Scripts\python.exe train.py ...
```

## 已安装版本（实测可用）

| 包 | 版本 | 说明 |
|:---|:---|:---|
| torch | 2.13.0+cu126 | CUDA 12.6，含 cuDNN |
| torchvision | 0.28.0+cu126 | 与 torch 2.13 匹配 |
| numpy | 2.5.5 | |
| pandas | 3.1.2 | |
| matplotlib | 3.11.2 | |
| pillow | 13.0.0 | |
| pyyaml / tqdm / pyarrow / huggingface_hub | 最新 | |

## GPU 实测

- 显卡：**NVIDIA GeForce RTX 3060 Laptop GPU**（Ampere，算力 **8.6**，6GB 显存）
- CUDA 可用：✅ True
- GPU 矩阵运算：✅ 通过
- AMP fp16：✅ 通过
- 项目模型 `build_shufflenetv2` GPU 前向：✅ 输出 (2,1000)，2.28M 参数

> ⚠️ 注意：本机是 **RTX 3060 Laptop**，不是项目文档里写的 RTX 5070 Ti。
> 所以**不需要** `requirements-rtx5070ti.txt`（那个要求 sm_120 + CUDA 12.8+）。
> 用现在的 cu126 环境即可正常训练，训练命令完全一样。

## 安装过程中的两个大坑（已解决，供复现参考）

### 坑 1：C 盘空间不足（只有 1.4GB）

torch CUDA wheel 约 2.5GB，pip 默认下载到 `C:\Users\DELL\AppData\Local\Temp`，直接把 C 盘撑爆（一度只剩 623MB）。

**根因**：Git Bash 里 `export TEMP=E:/tmp` 不会传给 Windows 版 Python/pip，pip 仍用 C 盘系统临时目录。

**解决**：不用 pip 直接装大包，改用 **curl 手动下载 wheel 到 E 盘**，再本地安装：

```bash
cd E:/pip-cache/wheels
curl -L --retry 3 -C - -o "torch-2.13.0+cu126-cp313-cp313-win_amd64.whl" \
  "https://download.pytorch.org/whl/cu126/torch-2.13.0%2Bcu126-cp313-cp313-win_amd64.whl"
E:/venvs/shufflenet/Scripts/python.exe -m pip install "E:/pip-cache/wheels/torch-2.13.0+cu126-cp313-cp313-win_amd64.whl"
```

### 坑 2：Git Bash 路径 `/e/` 被解析成 `C:\e\`

在 Git Bash 里给 Windows 程序传 `/e/xxx` 路径，会被解析成 `C:\e\xxx`（C 盘！）。

**解决**：给 Windows 程序（python/pip/gdown）一律用 `E:/xxx` 或 `E:\xxx`，不要用 `/e/xxx`。

## 版本对应关系备忘

- torch 2.13.x → torchvision 0.28.x
- torch 2.12.x → torchvision 0.27.x
- torch 2.9.x → torchvision 0.24.x

装错会报 `ResolutionImpossible`。

## 磁盘现状

| 盘 | 可用 | 用途 |
|:---:|---:|---|
| C: | ~4.8GB | 系统，不要放数据/环境 |
| D: | ~96GB | 备用 |
| E: | ~193GB | venv + pip 缓存 + 数据集 |

- venv：`E:\venvs\shufflenet`（约 3GB）
- pip wheel 缓存：`E:\pip-cache\wheels`（torch wheel 2.5GB，装完可删）
