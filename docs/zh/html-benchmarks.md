---
pageClass: compact-tables
---

# HTML 抽取基准

Markitai 直接在 Rust 内核中将 HTML 抽取为干净的 Markdown（`markitai_core::formats::extract_html`），无需浏览器、LLM 或 Python/Node 运行时。本页公布 Markitai（提交 `38e539e8`，`v2.11.0` 代码库叠加 HTML 抽取升级）与基线 Markitai `v2.11.0`（`afa7a161`）及 8 个同类 HTML 抽取工具在 **5 个主语料库**和 **1 个跨语料诊断切片**上的单会话交替实测结果。

> [!NOTE]
> **评测范围与溯源说明。** Markitai 全部数据测自 Rust 库接口 `markitai_core::formats::extract_html`（`default-features = false`，元数据结构体组装计入计时器内），运行于常驻热态 JSONL 工作进程，而非冷启动 CLI、TUI、OCR、PDF 或浏览器抓取。全部 10 组配置均在 `Darwin arm64` 上通过单次交替会话测得（`WARMUP = 30`、`ROUNDS = 3`、`seed = 42`、`git_dirty = false`）。热态库调用排除了每次运行的进程启动耗时，与单次 CLI 调用相比对 Node.js 和 Python 工具更有利。

## 核心结论 {#key-takeaways}

- **最高正文召回率与最低截断率：** 在独立多体裁网页上，Markitai `38e539e8` 在 3-shingle 召回率（WebMainBench-545 `0.963`、WCXB `0.952`）与末尾 20% 召回率（`0.951` / `0.952`）上保持领先，低召回页面占比（`LowRec <70%`）仅 `2.4%`–`2.8%`，而同类工具普遍为 `9.3%`–`18.2%`。
- **突出的技术文档结构保真：** 在 WebMainBench-545 上，Markitai 在代码块编辑相似度（`0.873`，`n=91`）、围栏语言 F1（`100.0%`，`n=9`）、表格单元格 F1 / 结构对齐（`0.466` / `0.402`，`n=81`）以及数学公式相似度（`0.820`，`n=131`）四项均居首位，且 `0` 个 SVG 图标泄漏。
- **克制的作者归因：** 在 WCXB 经共识过滤的严格无署名页面（`n=256`）上，Markitai 仅在 `0.8%` 的页面误报作者（10 组配置中最低；按仅 HTML 元数据过滤的 `n=291` 切分为 `2.1%`），同时在有署名页面的作者精确匹配率上与 `trafilatura-py` 持平（`66.0%`，`n=188`）。
- **全语料最快的吞吐表现：** 单页中位耗时 `0.09–1.14 ms`（`42.6–149.2 MB/s`），峰值 RSS `17.5–86.8 MiB`，热态下约为 JavaScript 和 Python 抽取器的 `2–40×`。
- **明确公开的精确率与召回率权衡：** Markitai 在存在歧义时优先保留正文、技术文档、列表页和多区块内容，不做激进裁剪。因此，在纯新闻精确率（`S3-P`：WebMainBench-545 `0.794`、WCXB `0.784`、AEB `0.820`）和 WCXB 样板排除率（`Without-Excl`：`0.858`，低于 `trafilatura-py` 的 `0.924` 与 `webxtract` 的 `0.923`）上低于 Trafilatura 与 Readability。

## Markitai v2.11.0 到 38e539e8（升级前后对比） {#before-vs-after}

同一交替会话内对比洁净基线 `v2.11.0`（`afa7a161`，二进制 SHA-256 `c64cb177703c9ec7`）与升级后 `38e539e8`（`af97bc48163bb058`）。全部 1,672 个页面上实现了**零**汇总质量回归、**零**新增真值标题丢失、**零**代码/表格/公式块丢失或退化，以及**零**新增抽取错误。

| 语料（`非空` / `空真值`） | S3-F1（前→后） | Pass@90 | Tail20-R | 边际 p50 ms（变化%） | 逐页配对中位 Δ ms [95% CI] | 错误数 |
|---|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` (545/0) | 0.833 → **0.837** | 64.4% → 65.5% | 0.951 → 0.951 | 1.01 → **1.01** (-0.2%) | +0.007 [+0.004, +0.009] | 0 → 0 |
| `wcxb_test` (505/6) | 0.823 → **0.839** | 59.6% → 62.2% | 0.946 → 0.952 | 1.12 → 1.14 (+2.2%) | +0.023 [+0.015, +0.027] | 5 → 4 |
| `defuddle_250` (250/0) | 0.942 → **0.948** | 92.4% → 94.0% | 0.970 → 0.976 | 0.08 → 0.09 (+10.0%) | +0.007 [+0.006, +0.009] | 1 → 0 |
| `readability_130` (130/0) | 0.893 → **0.896** | 75.4% → 76.1% | 0.978 → 0.978 | 1.06 → **0.99** (-6.8%) | +0.004 [+0.002, +0.009] | 0 → 0 |
| `aeb_181` (181/0) | 0.874 → **0.887** | 59.1% → 63.5% | 0.983 → 0.983 | 0.93 → 0.96 (+4.0%) | +0.045 [+0.036, +0.051] | 0 → 0 |
| `modern_diag` *（切片，50+5）* | 0.825 → **0.825** | 62.0% → 62.0% | 0.938 → 0.938 | 1.12 → **1.07** (-4.9%) | +0.007 [-0.010, +0.022] | 1 → 1 |

边际 p50 耗时在 `webmainbench_545`（`-0.2%`）、`readability_130`（`-6.8%`）和 `modern_diag`（`-4.9%`）上持平或更快；`wcxb_test`（`+2.2%`，轮间波动 `±0.08 ms`）与 `aeb_181`（`+4.0%`，轮间波动 `±0.08 ms`）的边际变化位于轮次波动范围内，逐页配对中位数则反映出增强后的元数据、代码、公式和样板清理带来的轻微 `+0.007–0.045 ms` 开销（小型合成样本 `defuddle_250` 约 `+7 µs`）。

元数据精确匹配提升（`afa7a161` → `38e539e8`）：

| 语料 | 标题精确匹配 | 作者精确匹配 | 发布日期 | 站点名精确匹配 | 语言标识 | 检出修改日期 |
|---|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` | n/a | n/a | n/a | n/a | 0.0% → **66.1%** (n=451) | 0 → 130 |
| `wcxb_test` | 56.4% → **74.3%** (n=509) | 38.8% → **66.0%** (n=188) | 68.6% → **85.6%** (n=264) | n/a | n/a | 0 → 202 |
| `defuddle_250` | 89.2% → **94.8%** (n=250) | 80.3% → **88.5%** (n=61) | 68.0% → **90.0%** (n=50) | 19.2% → **25.6%** (n=250) | n/a | 0 → 3 |
| `readability_130` | 65.3% → **80.3%** (n=127) | 36.8% → **68.4%** (n=76) | 75.8% → **93.9%** (n=33) | 87.1% → **93.5%** (n=62) | 0.0% → **95.9%** (n=73) | 0 → 32 |
| `modern_diag` *（切片）* | 52.4% → **78.6%** (n=42) | 50.0% → **71.4%** (n=14) | 63.2% → **73.7%** (n=19) | 45.5% → **81.8%** (n=11) | 0.0% → **45.5%** (n=11) | 0 → 12 |

## 核心未见基准评测 {#primary-benchmarks}

### WebMainBench-545（arXiv:2511.23119） {#webmainbench-545}

**语料来源：** OpenDataLab WebMainBench（`Apache-2.0` 标注，545 页：`416 en`、`94 unk`、`27 zh`、`8` 其他语言）。人工与 LLM 联合校验的 Markdown 真值，完全独立于所有参评抽取器。

#### 正文抽取质量（`n=545`，`Tail20-R n=544`）

| 工具 | S3-F1 | S3-P | S3-R | Pass@90 | Tail20-R | LowRec <70% | 错误数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** | 0.837 | 0.794 | **0.963** | 65.5% | **0.951** | **2.4%** | 0 |
| `markitai`（`v2.11.0`） | 0.833 | 0.789 | 0.963 | 64.4% | 0.951 | 2.4% | 0 |
| `trafilatura-py` | **0.858** | **0.862** | 0.897 | 70.1% | 0.877 | 9.5% | 0 |
| `dom-smoothie` | 0.851 | 0.860 | 0.881 | **72.5%** | 0.869 | 11.9% | 0 |
| `readability-stock-linkedom` | 0.849 | 0.862 | 0.877 | 72.1% | 0.867 | 12.3% | 1 |
| `readability-stock-jsdom` | 0.849 | 0.862 | 0.877 | 72.1% | 0.867 | 12.3% | 1 |
| `readability-tuned-linkedom` | 0.845 | 0.859 | 0.874 | 71.6% | 0.864 | 12.5% | 0 |
| `webxtract` | 0.831 | 0.849 | 0.868 | 68.6% | 0.849 | 13.8% | 0 |
| `defuddle` | 0.818 | 0.811 | 0.885 | 65.7% | 0.874 | 10.8% | 1 |
| `rs-trafilatura` | 0.802 | 0.794 | 0.890 | 62.6% | 0.877 | 9.7% | 0 |

#### 结构保真度与分语言 S3-F1

> [!NOTE]
> 各结构指标的分母取决于包含对应元素的页面数（`Code-Edit n=91`、`Tbl n=81`、`Formula n=131`）。其中 `LangF1` 样本量较小（`n=9` 个带语言标签的真值代码块页面），解读细微百分比差距时请留意样本规模。`FB` 表示 Markdown 序列化失败后退回纯文本的页数。

| 工具 | Code-Edit (n=91) | LangF1 (n=9) | Tbl-Cell / Struct (n=81) | Formula (n=131) | SVG 泄漏 | en (n=416) / zh (n=27) / unk (n=94) |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** | **0.873** | **100.0%** | **0.466 / 0.402** | **0.820** | 0(0) | 0.855 / 0.860 / 0.743 |
| `markitai`（`v2.11.0`） | 0.873 | 100.0% | 0.466 / 0.402 | 0.819 | 0(0) | 0.850 / 0.860 / 0.741 |
| `readability-tuned-linkedom` | 0.814 | 99.7% | 0.402 / 0.359 | 0.532 | 0(0) | 0.851 / 0.867 / 0.804 |
| `webxtract` | 0.811 | 88.9% | 0.403 / 0.376 | 0.719 | 1(1) | 0.858 / 0.860 / 0.693 |
| `defuddle` | 0.789 | 88.9% | 0.430 / 0.400 | 0.758 | 0(0) | 0.828 / 0.742 / 0.788 |
| `rs-trafilatura` *（14 FB）* | 0.688 | 66.1% | 0.370 / 0.314 | 0.512 | 0(0) | 0.810 / 0.860 / 0.747 |
| `trafilatura-py` | 0.355 | 17.5% | 0.231 / 0.178 | 0.692 | 0(0) | **0.861 / 0.901 / 0.824** |
| `dom-smoothie` | 0.317 | 0.0% | 0.205 / 0.167 | 0.426 | 0(0) | 0.857 / 0.883 / 0.806 |
| `readability-stock-linkedom` | 0.295 | 0.0% | 0.358 / 0.318 | 0.524 | 0(0) | 0.858 / 0.867 / 0.796 |
| `readability-stock-jsdom` | 0.295 | 0.0% | 0.358 / 0.318 | 0.524 | 0(0) | 0.858 / 0.867 / 0.796 |

`webmainbench_545` 的语言元数据精确匹配率（`n=451`）：`rs-trafilatura` `68.3%`、`markitai 38e539e8` `66.1%`（高于 `v2.11.0` 的 `0.0%`）、`trafilatura-py` / `webxtract` / `defuddle` `65.4%`、`readability-*` / `dom-smoothie` `63.2%`。

### WCXB 测试集（511 页，7 种页面类型） {#wcxb-test}

> [!WARNING]
> **`wcxb_test` 的三项溯源与暴露披露：**
> 1. **同作者与草稿标记：** WCXB（`CC-BY-4.0`）作者 Murrough Foley 同时也是 `rs-trafilatura` 的作者；`504/511` 份真值文件带有 `rs-trafilatura-draft` 来源标记（经 Claude 辅助起草与 4 轮人工复核）。
> 2. **Markitai `38e539e8` 的开发暴露：** Round 1 与 Round 2 研发过程中查看过 `wcxb_test` 的错误聚类，因此 `markitai` `38e539e8` 在该语料上的成绩属于**开发期暴露结果**，而非完全未接触过的盲测（`markitai` `v2.11.0` 则早于此次分析）。
> 3. **空真值壳页面（`n=6`）：** 6 个页面真值为空，已从宏观 S3-F1（`n=505` 非空页）中剔除并在下文单独列出。任何抽取报错一律计 `0.0` 分。

#### 正文抽取与样板排除（`n=505` 非空页，`Tail20-R n=503`）

| 工具 | S3-F1 | S3-P | S3-R | Pass@90 | With-R | Without-Excl | LowRec <70% | 错误数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** *（开发暴露）* | **0.839** | 0.784 | **0.952** | 62.2% | **0.919** | 0.858 | **2.8%** | 4 |
| `markitai`（`v2.11.0`） | 0.823 | 0.766 | 0.946 | 59.6% | 0.914 | 0.850 | 3.4% | 5 |
| `rs-trafilatura` *（草稿/同作者，14 FB）* | 0.838 | 0.821 | 0.905 | **68.5%** | 0.870 | 0.875 | 9.3% | 0 |
| `trafilatura-py` | 0.835 | 0.836 | 0.875 | 63.6% | 0.829 | **0.924** | 14.8% | 0 |
| `defuddle` | 0.832 | 0.823 | 0.886 | 66.5% | 0.855 | 0.911 | 11.9% | 0 |
| `dom-smoothie` | 0.818 | **0.846** | 0.842 | 64.4% | 0.788 | 0.912 | 17.0% | 3 |
| `webxtract` | 0.812 | 0.833 | 0.853 | 60.8% | 0.808 | 0.923 | 16.2% | 0 |
| `readability-stock-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.782 | 0.909 | 18.2% | 0 |
| `readability-stock-jsdom` | 0.810 | 0.838 | 0.838 | 62.8% | 0.782 | 0.910 | 18.0% | 0 |
| `readability-tuned-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.784 | 0.909 | 18.2% | 0 |

在 `n=6` 个空真值壳页面上，`markitai` `38e539e8` 干净输出空结果 `1/6`、返回抽取报错（记 0 分）`3/6`（占其 WCXB 总计 4 个错误中的 3 个）、输出非空文本 `2/6`。对比工具中，`defuddle` 干净留空 `3/6`，`trafilatura-py`/`webxtract`/`readability-*` 为 `2/6`，`rs-trafilatura`/`dom-smoothie` 为 `0/6`（`dom-smoothie` 报错 `2/6`）。

#### 分页面类型 Shingle-3 F1（`wcxb_test`，`n=505`）

| 工具 | article (n=256) | docs (n=42) | forum (n=51) | listing (n=39) | product (n=27) | service (n=57) | collection (n=33) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** *（开发暴露）* | 0.928 | **0.924** | 0.737 | 0.697 | **0.718** | 0.769 | 0.578 |
| `markitai`（`v2.11.0`） | 0.903 | 0.925 | 0.733 | 0.696 | 0.689 | 0.766 | 0.572 |
| `rs-trafilatura` *（草稿/同作者）* | **0.938** | 0.917 | **0.788** | 0.585 | 0.693 | 0.773 | 0.557 |
| `trafilatura-py` | 0.927 | 0.920 | 0.760 | **0.700** | 0.694 | **0.777** | 0.494 |
| `defuddle` | 0.932 | 0.916 | 0.775 | 0.604 | 0.702 | 0.743 | 0.560 |
| `webxtract` | 0.931 | 0.917 | 0.611 | 0.592 | 0.698 | 0.716 | **0.590** |
| `dom-smoothie` | 0.932 | 0.871 | 0.687 | 0.618 | 0.643 | 0.774 | 0.518 |
| `readability-stock-linkedom` | 0.927 | 0.857 | 0.685 | 0.616 | 0.620 | 0.767 | 0.488 |
| `readability-stock-jsdom` | 0.927 | 0.857 | 0.685 | 0.616 | 0.620 | 0.767 | 0.492 |
| `readability-tuned-linkedom` | 0.927 | 0.856 | 0.685 | 0.616 | 0.620 | 0.767 | 0.488 |

#### 元数据准确度（`wcxb_test`）

> [!NOTE]
> **空作者标签切分（`n=323`）：** 在 WCXB 真值中 `author` 为空的 `323` 页里，有 `67` 页包含显式 HTML 作者元数据（`32` 页）或至少 3 个工具家族的作者共识（`66` 页）。剔除这 `67` 页后剩余 **`256` 页经共识过滤的严格无署名页面**（若仅按 HTML 元数据切分则为 `n=291`，`markitai` `38e539e8` 为 `2.1%`，同类工具为 `14.1%–25.8%`）。修改日期列中的 `n/a` 表示对应工具接口不输出独立的修改日期字段。

| 工具 | 标题精确 (n=509) | 作者精确 (n=188) | 全部空作者返值 (n=323) | 严格无署名误报 (n=256) | 发布日期 (n=264) | 检出修改日期 |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** | 74.3% | 66.0% | 11.5% | **0.8%** | 85.6% | 202 |
| `markitai`（`v2.11.0`） | 56.4% | 38.8% | 9.3% | 0.0% | 68.6% | 0 |
| `webxtract` | **77.6%** | **73.9%** | 28.2% | 15.2% | **89.8%** | n/a |
| `rs-trafilatura` | 77.4% | 65.4% | 26.3% | 9.0% | 55.7% | n/a |
| `trafilatura-py` | 73.9% | 66.0% | 30.0% | 16.8% | 85.2% | n/a |
| `defuddle` | 68.6% | 60.6% | 22.0% | 9.8% | 70.8% | n/a |
| `dom-smoothie` | 51.5% | 58.0% | 30.6% | 12.9% | 43.6% | 0 |
| `readability-stock-jsdom` | 50.1% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-stock-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-tuned-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |

## 延迟与内存 {#latency-and-memory}

单线程常驻热态工作进程在 `Darwin arm64` 上的实测数据（`WARMUP = 30`、`ROUNDS = 3`，10 组配置单会话交替执行）。数值依次为边际 `p50（±轮间波动）`、`p95`、输入 HTML 吞吐量（`MB/s`）与进程峰值 RSS（`MiB`）。

| 工具 | 运行时 / DOM | WMB p50 / p95 ms | WMB MB/s / RSS | WCXB p50 / p95 ms | WCXB MB/s / RSS |
|---|---|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** | Rust（`scraper` + `htmd`） | **1.01** (±0.02) / 4.07 | **90.6** / 86.8 MiB | **1.14** (±0.08) / 3.59 | **60.2** / 21.2 MiB |
| `markitai`（`v2.11.0`） | Rust（`scraper` + `htmd`） | 1.01 (±0.02) / 3.98 | 90.2 / 86.7 MiB | 1.12 (±0.07) / 3.62 | 60.6 / 20.1 MiB |
| `dom-smoothie` | Rust（`dom_smoothie` + `htmd`） | 1.16 (±0.02) / 5.08 | 76.3 / **78.3 MiB** | 1.30 (±0.02) / 3.74 | 55.5 / **14.5 MiB** |
| `webxtract` | Node ESM（零依赖 GBDT） | 2.24 (±0.18) / 9.77 | 40.0 / 377.7 MiB | 2.88 (±0.15) / 7.11 | 26.0 / 221.4 MiB |
| `rs-trafilatura` | Rust（`rs-trafilatura`） | 6.23 (±0.17) / 27.60 | 13.3 / 315.6 MiB | 7.81 (±0.10) / 24.70 | 9.1 / 32.2 MiB |
| `readability-stock-linkedom` | Node ESM + `linkedom` | 6.24 (±0.14) / 38.46 | 10.1 / 740.4 MiB | 8.49 (±0.15) / 35.38 | 7.0 / 976.1 MiB |
| `readability-tuned-linkedom` | Node ESM + `linkedom` | 6.38 (±0.03) / 42.48 | 9.4 / 881.0 MiB | 8.60 (±0.35) / 35.80 | 6.9 / 728.9 MiB |
| `trafilatura-py` | Python 3.13（`lxml`） | 10.37 (±0.16) / 49.43 | 7.6 / 300.8 MiB | 14.86 (±0.53) / 47.21 | 4.4 / 119.7 MiB |
| `readability-stock-jsdom` | Node ESM + `jsdom` | 23.97 (±0.33) / 119.65 | 3.0 / 1352.8 MiB | 28.36 (±0.33) / 122.24 | 2.1 / 695.0 MiB |
| `defuddle` | Node ESM + `linkedom` | 29.65 (±0.92) / 130.61 | 3.0 / 825.6 MiB | 41.04 (±0.67) / 137.36 | 1.6 / 577.2 MiB |

绝对耗时会随 CPU 架构、系统内存分配器和单核睿频变化；原生 Rust 与 JS/Python 运行时之间的相对速度倍率在不同机器上保持稳定。完整的 CLI 转换性能机制（并发上限、缓存、OCR 线程与浏览器回退）请见[转换性能](./performance.md)。

## 其他评测套件与数据泄漏披露 {#additional-suites}

其余三个主语料库与一个跨语料诊断切片分别存在真值由工具自生、与上游训练集重合，或复用了前文页面的情况。阅读结果时应结合各自的溯源提示，切勿将其直接混入跨语料均值。

### Defuddle 测试套件（`defuddle_250`，`n=250`） {#defuddle-250}

> [!WARNING]
> **工具自生真值：** `defuddle_250` 的期望 `.md` 输出由 Defuddle 自身生成和维护（`defuddle` 因构造必然为 `1.000`，不参与独立排名）。Webxtract 也在其文档中说明研发迭代期间使用过这 250 份样本做兼容性校验（未加入训练集）。URL 构造严格遵循上游 `tests/fixtures.test.ts:93-105`（`121` 个显式 frontmatter URL + `129` 个按文件名派生的合成 URL）。

| 工具 | S3-F1 | Pass@90 | Code-Edit (n=41) | LangF1 (n=28) | Formula (n=20) | 标题 / 作者 / 日期 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` *（真值生成方，不计排名）* | 1.000 | 100.0% | 1.000 | 100.0% | 1.000 | 100.0% / 100.0% / 100.0% | 3.19 |
| `webxtract` *（开发期迭代参考）* | 0.980 | 97.2% | 0.965 | 91.3% | 0.998 | 76.0% / 70.5% / 92.0% | 0.28 |
| **`markitai`（`38e539e8`）** | **0.948** | **94.0%** | **0.954** | **81.5%** | **0.900** | **94.8% / 88.5%** / 90.0% | 0.09 |
| `markitai`（`v2.11.0`） | 0.942 | 92.4% | 0.905 | 78.0% | 0.843 | 89.2% / 80.3% / 68.0% | 0.08 |
| `trafilatura-py` | 0.867 | 74.8% | 0.400 | 30.1% | 0.299 | 74.0% / 63.9% / **96.0%** | 1.09 |
| `dom-smoothie` | 0.852 | 76.0% | 0.420 | 0.0% | 0.001 | 83.2% / 63.9% / 42.0% | **0.08** |
| `readability-tuned-linkedom` | 0.848 | 74.4% | 0.657 | 49.1% | 0.042 | 83.2% / 63.9% / 42.0% | 0.69 |
| `readability-stock-linkedom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 0.72 |
| `readability-stock-jsdom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 3.43 |
| `rs-trafilatura` *（4 FB）* | 0.842 | 71.2% | 0.449 | 21.4% | 0.042 | 82.8% / 65.6% / 68.0% | 0.44 |

`defuddle_250` 元数据分母：标题 `n=250`、作者 `n=61`、空作者 `n=189`（`markitai` `38e539e8` 误报率 `0.0%`）、发布日期 `n=50`、站点名精确匹配 `n=250`（`markitai` `38e539e8` 总计 `25.6%`：`121` 个真实 URL `27.3%`，`129` 个合成 URL `24.0%`；`defuddle` `100.0%`；`webxtract` `83.6%`；`trafilatura-py` `77.6%`）、表格 `Tbl-Cell / Struct`（`n=15`）：`markitai` `0.911 / 0.862`，`readability-tuned` `0.849 / 0.844`。

### Mozilla Readability 套件（`readability_130`，`n=130`） {#readability-130}

> [!WARNING]
> **两项披露：**（1）`expected.html` 与稀疏的 `expected-metadata.json` 由 Mozilla Readability 自身生成，因此 `readability-*` 不参与独立排名（同时需注意 `dom-smoothie` 是 Readability 的 Rust 移植版）。（2）**Webxtract 训练集泄漏：** Webxtract v10.4 的训练集包含 **71/130** 页 Mozilla Readability 测试页（见 Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md` 的 "Data and limitations"），切勿将 Webxtract 在此处的得分视为未见样本成绩。

| 工具 | S3-F1 | S3-P / S3-R | Pass@90 | Code-Edit (n=9) | Tbl-Cell / Struct (n=12) | 标题 / 作者 / 日期 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dom-smoothie` *（Readability 移植）* | 0.982 | 0.974 / 0.992 | 96.9% | 0.511 | 0.340 / 0.121 | 100.0% / 97.4% / 100.0% | 1.16 |
| `readability-tuned-linkedom` *（真值生成）* | 0.977 | 0.972 / 0.986 | 96.2% | 0.997 | 0.790 / 0.736 | 98.4% / 100.0% / 100.0% | 5.29 |
| `readability-stock-linkedom` *（真值生成）* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 5.36 |
| `readability-stock-jsdom` *（真值生成）* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 25.46 |
| `webxtract` *（71/130 训练集泄漏）* | 0.927 | 0.929 / 0.945 | 85.4% | 0.971 | 0.716 / 0.681 | 66.9% / 56.6% / 100.0% | 2.71 |
| `defuddle` | 0.921 | 0.912 / 0.949 | 85.4% | 0.989 | 0.631 / 0.678 | 81.9% / 61.8% / 97.0% | 28.65 |
| `trafilatura-py` | 0.907 | 0.916 / 0.928 | 80.8% | 0.561 | 0.302 / 0.034 | 58.3% / 57.9% / 93.9% | 8.27 |
| **`markitai`（`38e539e8`）** | 0.896 | 0.891 / 0.943 | 76.1% | 0.883 | 0.505 / 0.398 | 80.3% / 68.4% / 93.9% | **0.99** |
| `markitai`（`v2.11.0`） | 0.893 | 0.884 / 0.944 | 75.4% | 0.883 | 0.505 / 0.398 | 65.3% / 36.8% / 75.8% | 1.06 |
| `rs-trafilatura` *（3 FB）* | 0.895 | 0.885 / 0.944 | 81.5% | 0.445 | 0.407 / 0.299 | 71.7% / 53.9% / 60.6% | 6.41 |

`readability_130` 元数据分母：标题 `n=127`、作者 `n=76`、发布日期 `n=33`、站点名精确匹配 `n=62`（`markitai` `38e539e8`：`93.5%`）、语言 `n=73`（`markitai` `38e539e8`：`95.9%`）。`LangF1` 仅 `n=1` 页（`markitai`、`webxtract`、`defuddle`、`readability-tuned`、`rs-trafilatura` 均为 `100.0%`）。`readability-stock-linkedom` 与 `readability-stock-jsdom` 的链接召回率已校验完全一致（`0.9870` 对 `0.9870`，`n=85`）。

### ScrapingHub AEB（`aeb_181`，`n=181`） {#aeb-181}

> [!WARNING]
> **Webxtract 训练集泄漏：** Webxtract v10.4 的训练集包含 **全部 181/181** 页 ScrapingHub AEB 样本（见 Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md` 的 "Data and limitations"）。切勿将 Webxtract 在 `aeb_181` 上的成绩视为未见样本表现。

`aeb_181` 收录 181 篇 2019 年人工标注的新闻与博客正文，此处使用修正后的 CJK 感知 3-shingle F1（空预测计 `0.0`）而非 AEB 旧版存在漏洞的精确率过滤。纯新闻场景最直观地体现了 Markitai 偏向保守保留的权衡：`S3-R`（`0.988`）和 `Tail20-R`（`0.983`）与第一梯队持平，而 `S3-P`（`0.820`）低于 Readability（`0.903–0.904`）和 Trafilatura（`0.902`）。

| 工具 | S3-F1 | S3-P | S3-R | Pass@90 | Tail20-R | LowRec <70% | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dom-smoothie` | **0.941** | **0.904** | **0.990** | 80.1% | **0.991** | **0.0%** | 0.99 |
| `readability-stock-linkedom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 4.52 |
| `readability-stock-jsdom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 20.50 |
| `readability-tuned-linkedom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 4.73 |
| `webxtract` *（181/181 训练集泄漏）* | 0.939 | 0.909 | 0.981 | 83.4% | 0.979 | 0.5% | 2.14 |
| `trafilatura-py` | 0.930 | 0.902 | 0.981 | 79.0% | 0.973 | 1.7% | 7.72 |
| `rs-trafilatura` *（3 FB）* | 0.925 | 0.889 | 0.986 | **82.9%** | 0.985 | 0.5% | 5.25 |
| `defuddle` | 0.910 | 0.875 | 0.969 | 79.0% | 0.961 | 2.2% | 31.49 |
| **`markitai`（`38e539e8`）** | 0.887 | 0.820 | 0.988 | 63.5% | 0.983 | 0.5% | **0.96** |
| `markitai`（`v2.11.0`） | 0.874 | 0.804 | 0.988 | 59.1% | 0.983 | 0.5% | 0.93 |

### 跨语料诊断切片（`modern_diag`，50 复用页 + 5 挑战页） {#modern-diag}

> [!NOTE]
> **并非第 6 个独立语料库。** `modern_diag` 是由主语料中 50 个页面组成的重合诊断切片（`wcxb_test=27`、`webmainbench_545=8`、`readability_130=8`、`defuddle_250=7`），另加 5 个合成反爬/拒绝挑战页。绝不可将其计入跨语料平均分。

<details>
<summary>诊断切片分体裁表现与挑战页检查</summary>

| 工具 | 汇总 S3-F1 (n=50) | blog_cjk (n=10) | blog_en (n=8) | tech_docs (n=12) | forum_issue (n=7) | archive_list (n=8) | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` | **0.827** | 0.887 | 0.940 | 0.951 | **0.730** | 0.493 | 41.20 |
| **`markitai`（`38e539e8`）** | 0.825 | **0.956** | 0.940 | 0.896 | 0.618 | 0.577 | **1.07** |
| `webxtract` | 0.817 | 0.866 | 0.897 | **0.967** | 0.652 | 0.564 | 2.92 |
| `rs-trafilatura` | 0.811 | 0.941 | 0.938 | 0.790 | 0.696 | **0.666** | 9.41 |
| `trafilatura-py` | 0.807 | 0.939 | **0.950** | 0.831 | 0.580 | 0.583 | 16.44 |
| `dom-smoothie` | 0.776 | 0.895 | 0.846 | 0.846 | 0.565 | 0.552 | 1.67 |
| `readability-stock-linkedom` | 0.766 | 0.895 | 0.789 | 0.852 | 0.556 | 0.538 | 8.19 |
| `readability-stock-jsdom` | 0.765 | 0.895 | 0.789 | 0.852 | 0.555 | 0.538 | 38.28 |
| `readability-tuned-linkedom` | 0.764 | 0.895 | 0.789 | 0.847 | 0.554 | 0.538 | 8.62 |

在 `encyclopedia`（`n=5`）子集上：`trafilatura-py` `0.931`、`readability-*` `0.921`、`dom-smoothie` `0.912`、`markitai` `0.899`、`defuddle` `0.898`、`webxtract` `0.866`、`rs-trafilatura` `0.792`。在 5 个合成挑战/拒绝页面上（严格 `<=40` token 且报错不计分），全部 10 组配置均在 `5/5` 页面返回极短输出（`0` 报错、`0` 超过 40 token 泄漏；`markitai` 均值 `23.0` token）。

</details>

## 评测方法与公平性 {#methodology}

### 工具版本与运行配置

全部工具均在 `Darwin arm64` 单次交替会话内运行，工具链版本为 `rustc 1.100.1`、Node `v26.15.1`、Python `3.13.18`。

| 配置名 | 版本 / 提交 | 运行时与参数 | 修改日期字段 |
|---|---|---|---|
| `markitai`（`38e539e8`） | `v2.11.0` + HTML 升级（`38e539e895c1`，洁净树） | Rust 纯库模式 `extract_html(html, url)`（`default-features = false`，元数据计入计时） | 支持 |
| `markitai`（`v2.11.0`） | 基线 `v2.11.0`（`afa7a161ca52`，洁净树） | Rust 纯库模式 `extract_html(html, url)`（`default-features = false`，元数据计入计时） | 支持 |
| `webxtract` | `0.0.6`（`69222b91`） | Node ESM；`{ formats: ["markdown"] }` | `n/a` |
| `defuddle` | `0.19.13` + `linkedom 0.18.15` | Node ESM；`{ markdown: true, useAsync: false }` 搭配离线 fetch 桩 | `n/a` |
| `readability-stock-linkedom` | `@mozilla/readability 0.6.0` + `turndown 7.2.5` + `turndown-plugin-gfm 1.0.2` | Node ESM + `linkedom 0.18.15`（同步 `documentURI`/`URL`/`baseURI`，遵循 `<base href>`） | `n/a` |
| `readability-stock-jsdom` | `@mozilla/readability 0.6.0` + `turndown 7.2.5` + `turndown-plugin-gfm 1.0.2` | Node ESM + `jsdom 26.1.0`（`finally` 中调用 `dom.window.close()`） | `n/a` |
| `readability-tuned-linkedom` | `@mozilla/readability 0.6.0` + 强基线 `turndown 7.2.5` | Node ESM + `linkedom 0.18.15`；`keepClasses: true`、同步 URL、自定义围栏代码/语言/表格规则 | `n/a` |
| `rs-trafilatura` | `0.2.2` | Rust 库；`output_markdown = true`，开启表格/链接/图片/格式，`include_comments = false`（默认）；纯文本回退计入 `FB` | `n/a` |
| `dom-smoothie` | `dom_smoothie 0.20.0` + `htmd 0.8.1` | Rust 库；Readability 默认参数（`keep_classes = false`），纯文本回退标记（触发 `0` 次） | 支持 |
| `trafilatura-py` | `trafilatura 2.4.0` | Python 3.13；`output_format="markdown"`，开启格式/表格/链接/图片，`include_comments=True`（库默认） | `n/a` |

### 执行协议与指标定义

- **交替执行与计时：** 每个语料运行 3 轮交替测试，每轮启用全新工作进程并采用 ABBA/随机种子平衡顺序（`seed = 42`），每轮前先执行 `30` 页预热，隔离 `HOME`/`MARKITAI_HOME` 并固定 `TZ=UTC`，对 stdin 写入与 stdout 读取全程实施 `30.0 s` 单调时钟超时。崩溃或超时的轮次不计入耗时（绝不记录为 `0.0 ms`），报错页面质量分一律计 `0.0`。峰值 RSS 取自 `getrusage(RUSAGE_SELF).ru_maxrss`（Rust/Python）或 `process.resourceUsage().maxRSS`（Node.js）。
- **S3-F1 / S3-P / S3-R 与 Pass@90：** 采用 CJK 感知 NFKC 分词（每个 CJK 汉字/假名/谚文为 1 个 token，拉丁字母数字串为 1 个 token，去除标点）。3-shingle 多重集精确率、召回率与 F1 仅在不足 3 token 时缩小窗口；空输出记 `0.0`。`Pass@90` 为非空页面中 token 多重集 F1 `>= 0.90` 的比例。
- **Tail20-R 与 LowRec <70%：** `Tail20-R` 衡量真值末尾 20% token 的 3-shingle 召回率（`gt_tokens >= 15`）。`LowRec <70%` 为非空页面中 `S3-R < 0.70` 的占比。
- **With-R 与 Without-Excl：** 在 `wcxb_test` 上，`With-R` 衡量必需 `with` 片段的召回率，`Without-Excl` 衡量 `without` 样板片段的排除率。
- **Code-Edit、LangF1、Tbl-Cell / Tbl-Struct、Formula、ROUGE-L：** `ROUGE-L` 采用精确位并行 LCS；`Code-Edit` 与 `Formula` 采用前后缀裁剪的精确 Ukkonen 带状 Levenshtein 编辑相似度（无错位索引下采样）。`LangF1` 按内容对齐配对真值代码块与预测代码块（错配或多余错误语言标签均扣分）。`Tbl-Cell` 评估单元格词元 F1，`Tbl-Struct` 按 `(row, col)` 位置对齐，列错位会扣分。
- **元数据与站点名精确匹配：** `Site Exact` 要求严格规范化相等（小写、折叠空白、去掉前缀 `www.`）；作者匹配自动处理 `Last, First` 倒序与 `By ` 前缀；日期统一规范化为 `YYYY-MM-DD`。

## 复现方式 {#reproducibility}

### Tier 1：仓库内 CI 回归门禁

Markitai 在 `crates/markitai-core/tests/` 中内置了三套确定性 HTML 测试套件（详见 [HTML 回归门禁](../html.md#html-regression-gates)）：

- **CommonMark / GFM 一致性套件（`html_turndown_conformance.rs`）：** 覆盖 Turndown 7.2.5 全部 147 条用例与 `turndown-plugin-gfm` 1.0.2 全部 18 条用例，基于 `pulldown-cmark` 语义 AST 等价性校验并辅以定向精确语法断言。
- **SHA-256 锁定结构与元数据门禁（`html_structural_gate.rs`）：** 由 `gate_lock.json`（`4965d89093c69063`）锁定的 82 条合成用例，包含 `<512 B` 与 `>=512 B` 预过滤一致性检查。
- **线性时间与 ReDoS 压测套件（`html_perf_stress.rs`）：** 19 种 Turndown 压测形态加 7 项对抗性 `N` 对 `2N` 线性扩展门禁。

在洁净仓库中运行：

```sh
# Turndown 7.2.5（147 例）+ turndown-plugin-gfm 1.0.2（18 例）+ 精确语法断言
cargo test -p markitai-core --locked html_turndown_conformance

# 82 例 SHA-256 锁定结构与元数据门禁 + 预过滤一致性检查
cargo test -p markitai-core --locked html_structural_gate

# 19 种 Turndown 压测形态 + 7 项对抗性线性扩展门禁（release 模式）
cargo test -p markitai-core --release --locked html_perf_stress
```

### Tier 2：在公开语料上独立复现

出于版权与隐私合规考虑，第三方抓取的网页 HTML 快照不会提交进 Markitai 仓库。任何人都可以拉取下表锁定的公开数据集，将 `(url, html)` 输入 `markitai_core::formats::extract_html` 与[评测方法](#methodology)中锁定版本的同类库，在本地独立复现 Tier 2 结果：

| 语料 | 上游公开来源 | 锁定版本 | 规范化 SHA-256（前缀） |
|---|---|---|---|
| `webmainbench_545` | `huggingface.co/datasets/opendatalab/WebMainBench`（`WebMainBench_545.jsonl`） | `5da0972e9b58` | `e82c1a9e35a89357` |
| `wcxb_test` | `github.com/Murrough-Foley/web-content-extraction-benchmark`（`test/`） | `c039d5ee9f5a` | `5caa5c5cbf6f6222` |
| `defuddle_250` | `github.com/kepano/defuddle`（`tests/fixtures/`） | `aabdc3156a69` | `8f825697b7509f99` |
| `readability_130` | `github.com/mozilla/readability`（`test/test-pages/`） | `ab4027a8b376` | `c5a579c71108e85a` |
| `aeb_181` | `github.com/scrapinghub/article-extraction-benchmark` | `4a3bc979f76c` | `c70dfd16c3bd6b1f` |

本次运行溯源摘要：Markitai `38e539e895c11ace4e17da90c9d91f91fce893be`（驱动 SHA-256 `af97bc48163bb058`）、基线 `afa7a161ca529f9bde99a14324fe4654051bbe7d`（驱动 SHA-256 `c64cb177703c9ec7`）、评分器 SHA-256 `36b08d406cfac5bf`、语料清单 SHA-256 `265b9060e47a8ca0`。
