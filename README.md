# AI-MAX-395-Inkling2mini — Inkling 2 Mini SQ-20 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Inkling 2 Mini SQ-20 长文档推理后端**（Strata 引擎，文本 + 图片）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Hy4-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4-flash)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[Qwen4-35B-A3B](https://github.com/zhuxiangwei/AI-MAX-395-Qwen4-35B-A3B)。

仓库内容：**推理服务（systemd unit + 生产 config）、模型部署要点、实测性能基线**。

> 已脱敏的公开副本：密钥为占位符，路径为示例。四服务（llama-router / strata-hy4 / strata-inkling / comfyui）共用统一内存/GTT，**互斥**，同一时刻只跑一个；切换需重启整机才能彻底归还 GTT（Inkling 冷启动实测 33 s）。

**占位符约定**：

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录（systemd **user** unit 里也可用 `%h`） |
| `CHANGE_ME_TO_A_RANDOM_SECRET` | config 里的 `api_key`，换成随机密钥 |
| `your-public-host.example` | 允许访问的公网入口域名（`allowed_hosts`） |

---

## 1. 部署前提

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S（**gfx1151**），16C/32T；128 GB LPDDR5X 统一内存（CPU/GPU 共享），推理可用约 124 GB
- **GTT 124 GB**，GRUB 内核参数：
  `amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`
- **ROCm 7.14**（`/opt/rocm/core-7.14`）；系统 Python 3.14.4

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）。

---

## 2. Inkling 2 Mini SQ-20 · Strata

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 | `inkling-2-mini-sq-20`（Inkling-2-Mini-SQv2-20.strata，19.4 G）+ Vision-v2（`Inkling-2-Mini-Vision-v2.strata` 607 M，BF16 无损）。**26 B 物理参数**（24 层 × 3 次循环 = 48 层逻辑访问），19 G SQv2 混合量化 |
| 草稿 | DFlash2（`dflash2.safetensors` 527 M，`drafting=dflash2`） |
| 引擎 | Strata 0.2.25 / `strata-inkling` 0.1.73（HIP/RDNA3，`--native` 二进制，rootfs 专用） |
| 服务 | `strata-inkling.service`（user 级），与 `strata-hy4.service` `Conflicts=` 互斥 |
| ctx / 预算 | 262144（训练上限 512k，外推不可用）/ budget 按档位 = **16384@xhigh**（实测峰值用 16373） |
| 采样 | temp 1.0 / top_p 1.0 / top_k 64 / min_p 0（模型卡默认；Strata 强制 top_k 1–64，**无法像 llama.cpp 那样关闭**，用 64 近似"不截断"） |
| effort | config `high`(0.9) + 请求 `xhigh` → 0.99（最高）。模型卡连续档 0.0–0.99，config 层只接受 none/low/medium/high（默认 **low(0.2)**，编程必须显式拉高） |
| 视觉 | ✅ 图片输入；config `args` 加 `--vision <Vision-v2 路径>`，引擎内置 in-process reader（gfx1151 走 GPU，0.1–0.5 s/图），无需外部 strata-vision 二进制；`/v1/models` 报 `["text","image"]` |
| convcache | **磁盘缓存不支持**（HIP 后端无 hooks，引擎报 "no file is written or read"）；**会话内 KV 前缀复用正常** |
| 目录 | `~/models/strata/` 下按模型分目录：`inkling-2-mini-sq-20/`（权重 + dflash2 + tokenizer + Vision-v2） |

模型 id：`inkling-2-mini-sq-20`（无别名，传错报 `model_not_found`）。

### 2.2 实测性能（628 请求大样本 + 真实 agent 任务）

| 指标 | 值 |
|---|---|
| TG 中位（大样本） | **20.25 t/s**（`answering` 末值，纯 decode） |
| ctx 中位 / 峰值 | 97,755 / 213,089 |
| 真实 agent 任务 | 152 分 / 91 次调用，TG 中位 22.0，峰值 ctx 184K |
| 单轮长文档（133,743 prompt token 冷启动） | PP **884.2 t/s** / TTFT **151.3 s**（四模型最快），TG 17.7 |
| TG 衰减 | 30.6→16.9（−45%，10K→150K） |

**TG 随上下文衰减**（真实 agent 任务，扣除 prefill）：10k 38.1 / 30k 34.8 / 50k 31.4 / 70k 24.9 / 90k 23.6 / 110k 20.1 / 130k 21.9 / 150k 16.7（r=−0.65）。**引用其 TG 必须带上下文长度**：133k 下 17.7，10–60k 为 31–38，140k 以上 16.7。

⚠️ **160K+ 冷读极慢**：40 次 prompt 读取中 38 次缓存命中仅 ~2 s（222–1,493 t/s），2 次冷读 164K→740 s（222 t/s）、161K→244 s（662 t/s），合计占冷读耗时 92%；一次生成仅 142 tok 的请求耗时 749 s，全部耗在冷读。前缀失效后从 token 0 重读。**长文档超过 130K 优先切 Qwen4-35B**（1M ctx、TG 28.5）。

### 2.3 选型定位

Inkling 的 prefill 是四模型最快（884 t/s，TTFT 短 20%）；decode 中等（133k 下 17.7，优于 27B 的 13.1，劣于 Hy4 的 42.6）。适合**长文档单轮冷读取/分析**并控制在 130K 内；日常多轮 agent 用 Qwen4-35B，纯速度短上下文用 Hy4-Flash。

思考 token 是主要成本：生成量中 71–79% 是 thinking；effort 不改变 decode 速度，只改变思考 token 数。

## 3. 服务安装与文件清单

unit 为 **user** 级（装到 `~/.config/systemd/user/`），config 在 `~/Strata/terminal/`：

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `strata-inkling.service` | `~/.config/systemd/user/strata-inkling.service` | 服务 unit（与 hy4 `Conflicts=` 互斥） |
| `strata-inkling-2-mini-sq-20.json` | `~/Strata/terminal/` | 生产 config（脱敏副本） |
| `rocm-wait-devices.sh` | `~/scripts/` | ExecStartPre：开机后 `/dev/kfd`、`/dev/dri/renderD*` 由 udev 延迟数秒创建，显式轮询兜底 |

```bash
systemctl --user daemon-reload
systemctl --user start strata-inkling.service
curl -s http://127.0.0.1:8080/v1/models    # 401 = 活着
```

⚠️ 生产上 `strata-inkling.service` 不一定常驻 enabled/active：切换脚本 `qie_ai strata inkling` 决定四个服务中哪个在跑，同一时刻最多一个。日志：`~/logs/strata/run-inkling.log` + `~/logs/strata/inkling-engine.log`。

⚠️ 日志口径：`done: X tokens in Y s` 的 **Y 含 prefill**，自报 tok/s 是端到端吞吐，不是纯解码速率。

模型权重不入库（体积原因）：从官方渠道获取 `.strata` 权重 + dflash2 + tokenizer + Vision-v2。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14 · Strata 0.2.25 / strata-inkling 0.1.73 · Inkling-2-Mini SQv2-20 @ 256K + DFlash2 + Vision-v2 图片*
