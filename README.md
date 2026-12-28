# AI-MAX-395-Inkling2mini — Inkling 2 Mini SQ-20 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Inkling 2 Mini SQ-20 长文档推理后端**（Strata 引擎，文本 + 图片）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Qwen4-35B-A3B](https://github.com/zhuxiangwei/AI-MAX-395-Qwen4-35B-A3B)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[Mistral-5-Nano](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano)、[Muse-Glimmer-1.5-30B](https://github.com/zhuxiangwei/AI-MAX-395-Muse-Glimmer-1.5-30B)、[Hy4.1-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4.1-flash)、[MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

仓库内容：**推理服务（systemd user unit + 公共启动脚本）、模型部署要点、实测性能基线**。生产 run config 真源在推理机 `~/.config/strata/runs/strata-inkling-2-mini-sq-20.json`，仓库内提供脱敏副本（路径占位、无真实凭据）。

> 本 README 与随附配置文件均已按 2026-12-28 状态更新（Strata 0.2.44 / Control 0.1.96 / inkling 0.1.83 / **1048576 ctx @1M / 客户端 max_tokens 256000**）。`strata-inkling-2-mini-sq-20.json`、`strata-inkling.service` 及公共脚本均为脱敏副本，部署前替换占位符。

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
- **ROCm 7.14.1**（`/opt/rocm/core-7.14`）
- **Strata** 0.2.44 / **Control** 0.1.96（组件内自带 Python 3.12.15）
- **互斥**：llamacpp / comfyui / strata inkling / mistral / glimmer / hy4 / qwen4 共 7 个 target 共用同一块统一内存/GTT，**同一时刻只跑一个**；切换走 `qie_ai strata inkling`，需**整机重启**才能彻底归还 GTT

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）。另需 `amdgpu.no_system_mem_limit=1`。

---

## 2. Inkling 2 Mini SQ-20 · Strata

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 id | `inkling-2-mini-sq-20`（无别名，传错报 `model_not_found`） |
| 权重 | `Inkling-2-Mini-SQv2-20.strata` **19.4 G** + DFlash2 `dflash2.safetensors` **527 M** + Vision-v2 `Inkling-2-Mini-Vision-v2.strata` **607 M**（BF16 无损） |
| 模型结构 | **26 B 物理参数**（24 层 × 3 次循环 = 48 层逻辑访问），19 G SQv2 混合量化 |
| 引擎 | Strata 0.2.44 / Control 0.1.96 / `strata-inkling` **0.1.83**（HIP/RDNA3，`--native` 二进制） |
| 服务 / 切换 | `strata-inkling.service`（user 级，与其余四个 strata unit `Conflicts=` 两两互斥）；`qie_ai strata inkling`，整机重启生效（冷启动实测 33 s） |
| ctx / 预算 | **1048576**（1M，官方窗口上限；2026-12-28 从 524288 拉满，`--max-context 1048576`）/ `reasoning_budget_tokens 131072`；客户端 `max_tokens 256000`（实测未裁剪，131072 思考 + 124928 回复余量） |
| 采样 | temp 1.0 / top_p 1.0 / top_k 64 / min_p 0（Strata 强制 top_k 1–64，无法像 llama.cpp 那样关闭，用 64 近似“不截断”） |
| effort | config `high`(0.9) + 请求 `xhigh` → 0.99（最高） |
| 视觉 | ✅ 图片输入；config `--vision <Vision-v2 路径>`，引擎内置 in-process reader（gfx1151 走 GPU，0.1–0.5 s/图），无需外部 strata-vision 二进制；`/v1/models` 报 `["text","image"]` |
| 草稿 | DFlash2（`--draft dflash2 --draft-beam 1 --draft-adapt`） |
| 会话缓存 | **磁盘 convcache 不支持**（HIP 后端无 hooks，引擎报 “no file is written or read”）；**会话内 KV 前缀复用正常** |
| 权重目录 | `~/models/strata/inkling-2-mini-sq-20/`（权重 + dflash2 + tokenizer + Vision-v2） |
| run config | `~/.config/strata/runs/strata-inkling-2-mini-sq-20.json`（真源在推理机） |

- `strata-inkling.service` 经 `~/scripts/strata-serve.sh --engine strata --config <config> --host 0.0.0.0 --port 8080` 启动；日志 `~/logs/strata/run-inkling.log`。
- ⚠️ **不要在 prefill 中途 kill 服务**：GPU/KFD 状态搞脏后只能整机重启。
- ⚠️ 各 strata unit 的 enabled/active 状态不固定，由 `qie_ai` 切换决定，同一时刻最多一个 enabled。

### 2.2 实测性能

> 以下基线均为 512K 档实测（2026-12-28 拉满 1M 后的长上下文性能待复测）；引用 TG 须带上下文长度。

| 指标 | 值 |
|---|---|
| 单轮长文档（133,743 prompt token 冷启动） | PP **884.2 t/s** / TTFT **151.3 s**（当前四模型最快）/ TG **17.7** |
| 16K 分档总览（12-23 下午） | 94 请求 / 56,304 tokens，加权 TG **15.92**，prompt 中位 97,621 / 最大 238,595，内存 31.2–35.5 GB，截断 0 |
| 16K 分档总览（12-24 夜间） | 134 请求 / 147,509 tokens，加权 TG **11.98**，prompt 中位 276,115 / 最大 366,098，内存 34.4–42.9 GB，截断 0 |
| TG 随上下文（真实 agent，扣除 prefill） | 10k **38.1** / 30k 34.8 / 50k 31.4 / 70k 24.9 / 90k 23.6 / 110k 20.1 / 130k 21.9 / 150k **16.7**（r=−0.65） |
| 夜间高上下文衰减 | 208K 后跌破 11 t/s；320–336K 8.18、352–368K **6.83 t/s**；内存阶梯 27.3→31.2→35.3→42.4 GB（峰值 42.9） |

**引用 TG 必须带上下文长度**：10–60k 为 31–38 t/s，133k 下 17.7，140k 以上 16.7。

⚠️ **160K+ 冷读极慢**：40 次 prompt 读取中 38 次缓存命中仅 ~2 s（222–1,493 t/s）；2 次冷读 164K→740 s（222 t/s）、161K→244 s（662 t/s），合计占冷读耗时 92%。一次仅生成 142 token 的请求耗时 749 s，全部耗在冷读；前缀失效后从 token 0 重读。**长文档超过 130K 优先切 Qwen4-35B（1M ctx）**。

**选型定位**：prefill 最快（884 t/s），适合**长文档单轮冷读取/分析**并控制在 130K 内；decode 中等（133k 下 17.7，优于 27B 的 13.1，劣于 Qwen4）。思考 token 是主要成本（生成量中 71–79% 是 thinking）；effort 不改变 decode 速度，只改变思考 token 数。

> 日志口径：`done: X tokens in Y s` 的 Y 含 prefill，自报 tok/s 是端到端吞吐，不是纯解码速率；Strata 日志无 `prompt eval` 字段。
>
> **12-28 同提示词六模型横评**（391 字 + 同图 1778×789，采用 01:04 补跑的第二把，排除 18:31 首把）：首请求冷读填充 **1393.3 t/s**（9,753 token / 7 s）、纯解码 **~42.5 t/s**（首请求）/ **18.5**（整轮加权，124 请求 / 81,458 tokens / 77.4 min）、忙时内存 **34.3 GB**（峰值 35.4）、峰值 prompt 193,572；零取消零截断。该口径已替代原「五模型短 prompt 纯 decode 基线 34.9 t/s」，与上方长会话加权 TG 不可直接横比。

---

## 3. 安装与文件清单

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `strata-inkling.service` | `~/.config/systemd/user/strata-inkling.service` | user 级服务 unit（与其余四个 strata `Conflicts=` 互斥），经 `strata-serve.sh` 启动 |
| `strata-serve.sh` | `~/scripts/strata-serve.sh` | 读 Control `active.json` 后 exec 活动组件的 `strata serve` |
| `rocm-wait-devices.sh` | `~/scripts/rocm-wait-devices.sh` | ExecStartPre：等待 `/dev/kfd`、`/dev/dri/renderD*` |
| `logrotate-strata` | `~/.config/logrotate/strata` | 轮转 `~/logs/strata/*.log` |
| `strata-inkling-2-mini-sq-20.json` | `~/.config/strata/runs/strata-inkling-2-mini-sq-20.json` | 脱敏 config 副本（真源在推理机；部署前替换占位符并 `chmod 600`） |

```bash
# 推荐：在 WSL 用 qie_ai strata inkling 切换（改自启 + 重启）
curl -s http://127.0.0.1:8080/v1/models    # 401 = 活着
```

日志：`~/logs/strata/run-inkling.log` + `~/logs/strata/inkling-engine.log`。客户端模型名切到 `lan-llm/inkling-2-mini-sq-20`。权重不入库，从官方渠道获取 `.strata` 权重 + dflash2 + tokenizer + Vision-v2。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14.1 · Strata 0.2.44 / Control 0.1.96 / strata-inkling 0.1.83 · Inkling-2-Mini SQv2-20 @ 1M + DFlash2 + Vision-v2*
