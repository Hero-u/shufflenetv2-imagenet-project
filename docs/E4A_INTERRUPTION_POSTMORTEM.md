# E4a 训练中断复盘（2026-12-05 00:46）

## 一、中断事实

| 项 | 值 |
|---|---|
| 启动时间 | 2026-12-04 19:11 |
| 中断时间 | 约 00:46（epoch 19 存盘后） |
| 已完成 | **19 / 60 epoch** |
| 最后状态 | epoch 19 训练完成（train_top1 37.727%），epoch 20 训练中途终止 |
| 最佳结果 | **epoch 15：Top-1 34.456% / Top-5 60.080%** |
| 断点文件 | `last.pth` epoch=19、best_top1=34.456、commit=e53017a927 ✅ 完好 |

## 二、排除的原因（均有证据）

| 怀疑原因 | 检查结果 | 结论 |
|---|---|---|
| 系统重启 | 启动时间 2026-12-03 16:45:52，连续运行 32 小时 | ❌ 未重启 |
| 睡眠 / 休眠 | Power-Troubleshooter 无记录；交流电下 STANDBYIDLE=0（从不睡眠） | ❌ 未睡眠 |
| Python 崩溃 | `CrashDumps` 无 python 条目；Application 日志无 1000/1002 事件 | ❌ 无崩溃转储 |
| 杀毒软件拦截 | Defender 无检测事件，仅有例行健康报告 | ❌ |
| 显卡驱动重置 | 无 `nvlddmkm` / Display 相关事件 | ❌ |
| 磁盘写满 | E 盘剩 123.6 GB（输出目录）；C 盘剩 3.3 GB | ❌ 输出盘未满 |
| 内存耗尽 | 总 15.69 GB，剩 4.87 GB；页面文件峰值仅 2.2 GB | ❌ |

## 三、唯一的异常线索

**C 盘只剩 3.3 GB（98% 满），Windows Update 正在反复尝试把系统从 Win11 23H2 升级到 24H2，且不断失败。**

事件日志证据：

```
00:46:28  Temp 下开始每分钟生成一对 xml_file (NNN).xml  ← UpdateAgent 诊断轮询
00:47:01  Temp 下出现 1.1 MB 的 .tmp 文件
00:49:51  WindowsUpdateClient 事件 20（错误）  0xC190020E  ← 磁盘空间不足
00:50:23  WindowsUpdateClient 事件 19（安装成功）
00:50:32  WindowsUpdateClient 事件 44
```

`0xC190020E` = **"安装无法继续，因为可用磁盘空间不足"**。

时间点（00:46:28 起）与训练死亡高度重合。Windows 的 MoSetup / UpdateAgent 在升级准备阶段会做磁盘扫描和进程协调，**有可能**终止占用资源的进程——但日志中没有直接证据，因此只能作为怀疑项，不能定论。

## 四、最可能的原因

按可能性排序：

1. **控制台窗口被关闭**（点了 X，或不小心关掉）
   - 从资源管理器启动的 `cmd.exe` 窗口关闭时，子进程 `python.exe` 会被一起终止
   - 这种情况**不会**在事件日志留下任何记录——与观察到的现象完全吻合

2. **Python 层抛出异常**
   - 例如 CUDA 错误、数据读取失败、磁盘瞬时写入失败
   - traceback 只输出到控制台，没有落盘，因此丢失
   - 这是本次排查最大的遗憾，也是下面第 5 节要修的问题

3. Windows Update 升级准备阶段的进程协调（有线索但无直接证据）

## 五、已采取的修复

### 1. 训练输出落盘（关键）

新增 `scripts/run_with_log.py`：

```
python scripts/run_with_log.py E:/outputs/E4a/console.log python train.py ...
```

- 同时写控制台和 `E:/outputs/E4a/console.log`
- 使用增量 UTF-8 解码，多字节字符不会被打断
- tqdm 进度条仍然在窗口里正常刷新
- **任何 traceback 都会被完整记录**，下次中断可以直接定位
- 日志末尾记录退出码

### 2. 启动脚本加防误操作保护

`start_training_e4a.cmd` 现在会检测 `last.pth`：

```
WARNING: existing checkpoint found
  E:\outputs\E4a\last.pth
Starting from scratch will TRUNCATE history.csv and overwrite best.pth,
losing all finished epochs of the previous run.
To CONTINUE the previous run, run resume_training_e4a.cmd instead.
Type YES to start over anyway:
```

必须手动输入 `YES` 才会从头开始，避免误点导致前功尽弃。

### 3. 恢复被截断的 history.csv

01:11 有一次**从零开始**的误启动，把 `history.csv` 截断成只有表头、`config_used.yaml` 被覆盖。

已用中断前（01:07）读取到的完整内容恢复全部 19 行记录，并校验可正确解析：

```
解析到 epoch 数: 19
最佳: epoch 15 top1= 34.456 top5= 60.080
最后: epoch 19 train_top1= 37.727
```

## 六、如何续训（重要）

**必须用 `resume_training_e4a.cmd`，绝对不要用 `start_training_e4a.cmd`。**

| 脚本 | 行为 | 用不用 |
|---|---|---|
| `resume_training_e4a.cmd` | 从 `last.pth` 的 epoch 19 继续，跑 20→60 | ✅ **用这个** |
| `start_training_e4a.cmd` | 从 epoch 1 重来，截断 history、覆盖 best.pth | ❌ 千万别用 |

续训预期：剩 41 个 epoch × 约 20.6 分钟 ≈ **14 小时**。

## 七、续训前的建议动作

### 1. 给 C 盘腾空间（强烈建议）

C 盘只剩 3.3 GB，Windows Update 会不停重试升级并失败。至少腾出 15 GB：

```powershell
# 查看 C 盘大目录
Get-ChildItem C:\ -Directory -Force | ForEach-Object {
  [PSCustomObject]@{
    Dir = $_.Name
    GB = [math]::Round((Get-ChildItem $_.FullName -Recurse -File -Force -ErrorAction SilentlyContinue |
         Measure-Object Length -Sum).Sum / 1GB, 2)
  }
} | Sort-Object GB -Descending | Select-Object -First 10
```

常见可清理项：
- `C:\Windows\SoftwareDistribution\Download`（Windows 更新缓存，可安全删除）
- `C:\Users\DELL\AppData\Local\Temp`（临时文件）
- 回收站
- 磁盘清理工具（`cleanmgr`）

### 2. 暂停 Windows 更新

设置 → Windows 更新 → **暂停更新 1 周**。避免训练期间再被升级流程干扰。

### 3. 防止误关窗口

- 训练窗口最小化即可，不要关
- 更稳妥：用 `Win + 左/右` 把窗口固定在屏幕一角，避免误点 X

## 八、下一步

```cmd
cd C:\Users\DELL\WorkBuddy\2026-12-03-10-55-21
resume_training_e4a.cmd        ← 双击这个
```

启动后确认输出里有：

```
Resumed at epoch 20, best_top1=34.46% (epoch 15)
```

看到这行就说明断点接上了。如果显示 `Resumed at epoch 1` 或没有这行，立刻停下告诉我。
