# 为什么打不开 Google Drive（ERR_CONNECTION_TIMED_OUT）及解决办法

> 现象：浏览器打开 `https://drive.google.com/drive/folders/...` 显示
> **"嗯… 无法访问此页面 / drive.google.com 响应时间太长 / ERR_CONNECTION_TIMED_OUT"**

## 一、原因（已实测确认）

这是**网络层被阻断**，不是浏览器问题、不是文件权限问题、也不是 Google 限流。

在本机做的三组对照实验：

| 测试 | 结果 | 说明 |
|---|---|---|
| DNS 解析 `drive.google.com` | 返回 `75.126.124.162`、`52.175.9.80`、`75.126.33.156`… **每次都不一样** | 典型的 **DNS 污染**：境外域名被投毒返回假 IP |
| `curl https://drive.google.com` 直连 | `Connection timed out after 12s` | 假 IP 上根本没有服务，TCP 握手永远等不到回应 |
| `curl https://github.com`（对照） | **HTTP 200** | 说明本机网络本身是通的 |
| `curl https://baidu.com`（对照） | **HTTP 200** | 同上 |
| 系统代理设置 | `ProxyEnable = 0`（未启用） | 没有代理可用 |

**结论链条**：

```
DNS 被污染 → 拿到一个假 IP → 浏览器向假 IP 发起连接
        → 假 IP 无响应 → 等待 → 超时
        → Chrome/Edge 报 ERR_CONNECTION_TIMED_OUT
```

`响应时间太长`（而不是"拒绝连接"或"找不到服务器"）正是**连接被黑洞丢弃**的典型特征——如果是 DNS 完全解析失败，报的会是 `ERR_NAME_NOT_RESOLVED`。

## 二、为什么之前用脚本也下不动

同一个原因。AI 终端走的网络通道同样出不去，所以：
- 之前判断的"Google Drive 限流"**是错的**
- 那个每 5 分钟探测一次的守护脚本，探测 12 次全部失败，已经停了

## 三、解决办法（按推荐顺序）

### 方案 A：让队友换一个网盘（最省事，推荐）

29.6 GB 的数据放在 Google Drive 上，对国内网络就是个死结。建议跟组里提一句：

> 能不能把 `train_00~04.tar` 传到 **百度网盘 / 阿里云盘 / 夸克网盘**？或者学校的内网 FTP / 实验室共享盘？

国内网盘下载 29.6 GB 通常几小时能搞定，而且不用折腾网络环境。**这是最根本的解法。**

如果队友坚持用 Drive，可以让他们**分享时直接给"直接下载链接"**，你这边只要网络能通就行——但网络不通这个前提没变，所以还是得回到方案 B 或 C。

### 方案 B：使用可用的网络代理

本机系统代理是关闭的（`ProxyEnable=0`）。如果你有可用的代理工具（学校 VPN、实验室专线、合规的加速服务），开启后浏览器就能正常访问 Drive。

开启后验证是否生效：

```bash
curl -o /dev/null -w "HTTP=%{http_code}\n" --max-time 15 https://drive.google.com/
```

返回 `200` 或 `302` 就说明通了。然后直接在浏览器下载即可。

> 注意：开启代理后，**AI 终端可能仍然走它自己的通道**，所以下载这件事还是得你手动在浏览器里做。

### 方案 C：换网络环境

- **手机热点**：部分运营商线路对 Google 的可达性不同，值得一试（成本最低的一次尝试）
- **校园网 / 实验室网络**：有些高校的出口对境外学术资源有专门优化
- **回家/宿舍换宽带**：如果条件允许

判断方法很简单：换个网络后，浏览器能打开 `https://drive.google.com` 就说明这条路通了。

### 方案 D：不用完整数据集，先跑起来（务实做法）

如果你的时间紧张，可以**先用现有数据做能做的事**，不必等 29.6 GB 全部到位：

1. **`val.tar` 已经有了**（6.74 GB，SHA256 已校验通过）。50,000 张验证集是完整的，可以用来：
   - 跑 `eval.py --official-sanity-check` 验证环境与代码（预期 Top-1 ≈ 69.36%）
   - 熟悉评估流程、写评估脚本、准备报告里的评估章节

2. **训练集可以先用公开的替代方案**：
   - `torchvision.datasets.ImageNet` 官方完整版（如果有条件获取）
   - ImageNet-100 / Tiny-ImageNet 等小规模替代集，先把 **E4a / E4b 的代码链路跑通**（确认 Label Smoothing 和 Dropout 的配置生效、日志格式正确），等真数据到了直接换路径重跑

3. **E0 的结果已经在了**（`outputs/E0/`，Top-1 54.47%），报告里可以先写基线章节

这样做的好处是：**等数据的时间不被浪费**，代码和流程先验证完，数据一到就能直接开跑 60 epoch。

## 四、建议的行动顺序

```
今天：      问队友能否换百度网盘（方案 A）
            同时：用 val.tar 跑 sanity check，验证环境（方案 D）
            顺手：试一次手机热点，看 Drive 能不能开（方案 C）

数据到位后：scripts/verify_tars.py 校验 → 解压 → 跑 E4a（60 epoch）
```

## 五、附：验证命令速查

```bash
# 1. 看 DNS 是否被污染（每次解析出的 IP 都不一样 = 污染）
nslookup drive.google.com

# 2. 测能不能连上（超时 = 被阻断）
curl -o /dev/null -w "HTTP=%{http_code}\n" --max-time 15 https://drive.google.com/

# 3. 对照组：确认本机网络本身正常
curl -o /dev/null -w "HTTP=%{http_code}\n" --max-time 10 https://github.com/
```
