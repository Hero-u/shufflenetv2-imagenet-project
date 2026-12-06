# E4a 训练中断复盘（两次中断，根因已确认）

> **结论先行**：第二次中断（06:17）的根因已确认——**Windows Update 强制重启了电脑**。
> 第一次中断（00:46）虽未重启，但同期 Windows Update 正在反复尝试升级并失败，高度怀疑同源。

---

## 第 2 次中断：06:17 —— 根因确认（Windows Update 强制重启）

### 事实

| 项 | 值 |
|---|---|
| 中断时间 | 2026-12-05 06:17 |
| 已完成 | **33 / 60 epoch**（死在 epoch 34 的 94%） |
| 最佳结果 | **epoch 30：Top-1 43.058% / Top-5 69.212%** |
| 断点文件 | `last.pth` epoch=33、best_top1=43.058 ✅ 完好 |
| 日志表现 | 停在 `1873/2000`，**无 traceback、无 EXIT CODE** → 进程树被外部整体终止 |

### 铁证（事件日志）

```
2026-12-05 06:17:08   User32  Event 1074
  进程 C:\WINDOWS\uus\AMD64\MoUsoCoreWorker.exe (DESKTOP-OSTJP90)
  由于以下原因已代表用户 NT AUTHORITY\SYSTEM 启动计算机 DESKTOP-OSTJP90 的 重启:
  操作系统: Service Pack (计划内)
  原因代码: 0x80020010
  关机类型: 重启

2026-12-05 06:17:11   nvlddmkm  Event 153   ← 关机过程中的驱动报错，不是原因
2026-12-05 06:22:55   系统重新启动完成
```

`MoUsoCoreWorker.exe` 是 **Windows Update Orchestrator（更新协调器）**。
它代表 SYSTEM 主动发起了重启，训练进程随之被终止。

### 为什么日志里没有报错

因为**不是 Python 出错**，而是整个进程树被操作系统在关机流程中终止。
`run_with_log.py` 本身也被杀，所以连 `EXIT CODE` 都没来得及写。

---

## 第 1 次中断：00:46 —— 未重启，但同样指向 Windows Update

| 项 | 值 |
|---|---|
| 中断时间 | 2026-12-05 00:46（epoch 19 存盘后） |
| 已完成 | 19 / 60 epoch |
| 最佳结果 | epoch 15：Top-1 34.456% / Top-5 60.080% |

当时的排查结论（保留）：系统**没有**重启、没有睡眠、没有崩溃转储、没有杀软拦截、没有显卡驱动重置、磁盘和内存都正常。

唯一的异常是 Windows Update：

```
00:46:28  Temp 下开始每分钟生成一对 xml_file (NNN).xml   ← UpdateAgent 诊断轮询
00:49:51  WindowsUpdateClient 事件 20（错误）0xC190020E   ← 磁盘空间不足，升级 24H2 失败
00:50:23  WindowsUpdateClient 事件 19
```

`0xC190020E` = 可用磁盘空间不足。C 盘当时只剩 3.3 GB。

**推测**：虽然那次没重启，但很可能是同一套 Update 机制在 MoSetup 扫描/准备阶段终止了占用资源的进程。
**两次中断都指向 Windows Update。**

---

## 如何避免再次被打断（重要）

### 当前风险

| 项 | 值 | 含义 |
|---|---|---|
| `ActiveHoursStart` / `End` | 10 / 3 | **允许重启的窗口是 03:00–10:00** |
| `PauseUpdatesExpiryTime` | 2025-10-19 | 已过期，更新完全没暂停 |
| 待重启标志 | 无 | 这次更新已装完，但下次扫描到新更新还会再来 |

### 必须手动做（不需要管理员）

**设置 → Windows 更新 → 暂停更新 → 选 1~4 周**

这是唯一可靠的办法。只要更新被暂停，`MoUsoCoreWorker.exe` 就不会再来重启电脑。

### 辅助措施

1. **给 C 盘腾空间**（至少 15 GB）。C 盘只剩 3.4 GB，是 Windows Update 反复失败并重试的根源。
   - `C:\Windows\SoftwareDistribution\Download`（更新缓存，可安全删除）
   - `C:\Users\DELL\AppData\Local\Temp`
   - 回收站、`cleanmgr`
2. **调整"活动时间"**：设置 → Windows 更新 → 高级选项 → 活动时间，覆盖你要训练的时段（最长 18 小时）。
3. **训练期间不要点"立即重启"**，也不要在 Windows 更新页面手动检查更新。

---

## 第 1 次中断的原始记录（保留备查）

## 一、中断事实（第 1 次，00:46）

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
