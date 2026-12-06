# 数据集手动下载指南（浏览器方案）

> 为什么需要手动下：本机 AI 终端的网络出口被代理限制，**无法访问 Google Drive**（代理返回 502，直连超时）。
> 但你自己的浏览器可以正常打开 Drive，所以改由浏览器下载，AI 负责校验和解压。

## 一、下载这 5 个文件

打开文件夹：
https://drive.google.com/drive/folders/1a2GLmt2fgM1EmXQluAS7j8zhxCROpxWP

逐个点右键 → **下载**：

| 文件名 | 大小 | File ID（可拼直链） |
|---|---|---|
| `train_00.tar` | 5.96 GB | `1AaCxtM_GdOsXOhUTvqMLXfW5GvmcYdzC` |
| `train_01.tar` | 5.94 GB | `10N-Xt0RVqT6LKf0LBILuUuxItBttrGjp` |
| `train_02.tar` | 5.91 GB | `1VRpaMJNutJvKy4voT6m3CJI0Pjf2cUA7` |
| `train_03.tar` | 6.00 GB | `18sd20Zsh_wXnRh61OtSu0mHYi-0Wejg2` |
| `train_04.tar` | 5.75 GB | `1KBdBt2iitqA8XbXrCKJ0sR4UXkjjNePu` |

单个文件直链（在地址栏粘贴即可直接下载）：
```
https://drive.google.com/uc?export=download&id=<把上面的 File ID 填这里>
```

> `val.tar` 已经下好并校验通过，**不用再下**。

## 二、放到指定位置

全部放这里（文件名不能改）：

```
E:\imagenet1k_20pct_tar\
```

最终目录应该是：

```
E:\imagenet1k_20pct_tar\
├── splits\
│   ├── classes.txt
│   ├── dataset_sha256.json
│   ├── train_20pct.txt
│   └── val_50k.txt
├── val.tar          ✅ 已完成
├── train_00.tar     ← 你下
├── train_01.tar     ← 你下
├── train_02.tar     ← 你下
├── train_03.tar     ← 你下
└── train_04.tar     ← 你下
```

## 三、几个必须注意的坑

1. **不要解压浏览器下载下来的文件**。Chrome/Edge 有时会把 `.tar` 识别成可解压格式，下载完自动多解出一层目录，那样 SHA256 必然对不上。如果发现多了一个同名文件夹，删掉它，保留 `.tar` 原文件。

2. **大文件下载中断要能续传**。Chrome 支持断点续传，网络断了重新点下载即可；如果下载出来的文件大小不对（比如只有几百 KB，内容是 HTML 的"无法扫描病毒"提示页），说明拿到的是警告页不是文件，需要重下。

3. **E 盘剩余空间 186 GB**，装这 29.6 GB 完全够用，不用担心。

4. **下载时间参考**：5 个文件共约 29.6 GB，视网络情况通常 1~3 小时。

## 四、下完之后

告诉我一声，我来跑校验：

```bash
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21\shufflenetv2-imagenet-project
python scripts/verify_tars.py --dir E:/imagenet1k_20pct_tar
```

脚本会逐个比对 **文件大小 + SHA256**（对照 `splits/dataset_sha256.json` 里的官方值），全部 6 个通过后才解压。

也可以自己先快速看个大概（只比大小，几秒钟）：

```bash
python scripts/verify_tars.py --dir E:/imagenet1k_20pct_tar --quick
```

## 五、官方 SHA256 对照表（手动核对用）

| 文件 | SHA256 |
|---|---|
| `val.tar` | `9f987ae1b6590a47c4bf1758c0be49be499b928d531a8f0e83e6dd50a4c53ebc` |
| `train_00.tar` | `6d68f5c36e74e031128bf5ab64fd42b009ae4b818856a3da4e7420d5c595dc44` |
| `train_01.tar` | `e29dc6f76517b1585ad8e151526cafe633b01f8c2e00d2f07c4e7d5cc4ab4ff4` |
| `train_02.tar` | `15cdfb6dee772cf4ad34d37754476c7dbb77c32425aac590476aaa75a5f5f238` |
| `train_03.tar` | `aeeb91a6c3b67bc16ff218c9ede329e86558c50db3e42b043e37b0922b5b6571` |
| `train_04.tar` | `997842789c54b7a631ee08b30675a3340cf92e9b798e6a4ca41201fac34f8eb7` |
