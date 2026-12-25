---
pageClass: compact-tables
---

# HTML 抽取基准

Markitai 直接在 Rust 内核中将 HTML 转为干净的 Markdown，不依赖浏览器、LLM 或 Python/Node 运行时。它优先保留完整正文（包括长文结尾、代码块、表格和公式），即便偶尔也会带入少量导航或相关推荐链接。

> [!NOTE]
> **测试范围：** 全部 10 组配置在 `Darwin arm64` 上通过同一次单线程热态会话预热后交替运行。Markitai 数据测自 Rust 库接口（`extract_html` 及元数据组装）对已保存 HTML 的处理，不含网络下载、浏览器渲染和 CLI 冷启动。

## 先看结论 {#key-takeaways}

- **正文漏得少：** 在独立多体裁语料 WebMainBench（`545` 页）上，Markitai 保留了 **96.3%** 的参考正文片段和 **95.1%** 的文末片段，遗漏较多的页面仅占 **2.4%**（同类工具为 `9.5%–13.8%`）。
- **代码和公式领先：** 在 WebMainBench 上，Markitai 的代码（`0.873`）和公式（`0.820`）保真度均为第一；表格文字（`0.466`）和结构（`0.402`）也居首位，但复杂表格的行列位置仍建议人工核对。
- **每页约 `1 ms`：** WebMainBench 中位数 `1.01 ms`（`90.6 MiB/s`，峰值内存 `86.8 MiB`），WCXB 中位数 `1.14 ms`（`60.2 MiB/s`，峰值内存 `21.2 MiB`），热态下约为 JS 和 Python 工具的 `2×–40×`（`dom-smoothie` 内存略更省）。
- **明确的取舍：** 在纯新闻与博客页面上，Markitai 会比 Trafilatura 或 Readability 保留更多周边杂项（AEB 精确率 `0.820`，低于同行的 `0.902–0.904`；WCXB 无关内容排除率 `0.858`，低于 `0.923–0.924`）。

## 该选哪款工具？ {#which-tool}

| 如果你需要…… | 可以先试 |
|---|---|
| 完整保留长文、技术文档、代码块或公式，且每页约 1 ms | **Markitai** |
| 尽量去掉新闻或博客正文外的周边杂项 | **Trafilatura** 或 **Readability** |
| Rust 下更低的峰值内存占用 | **dom-smoothie** |
| 在 WCXB 上拿到更高的标题、作者、日期命中率（代价是更多误报作者） | **Webxtract** |

说明：改进 Markitai 期间我们查看过 WCXB 上的失败样本，且 WCXB 与 `rs-trafilatura` 出自同一位作者（[详情见下文](#wcxb-test)）。

## 快速对比 {#at-a-glance}

以下四张表每款工具各列一组代表配置（新版 Markitai、Python 版 `trafilatura-py` 与默认 `readability-stock-linkedom`）。标有 `↓` 的列越低越好。展开[完整结果](#primary-benchmarks)可查看全部 10 组配置。

<BenchmarkChart id="html-frontier" />

### 正文保留与杂项控制 {#body-coverage}

测自独立多体裁语料 WebMainBench（`545` 页；文末保留基于符合长度条件的 `544` 页）。

| 工具 | 正文保留 | 文末保留 | 遗漏较多 ↓ | 精确率 | 高度匹配 |
|---|---:|---:|---:|---:|---:|
| **Markitai** | **96.3%** | **95.1%** | **2.4%** | 79.4% | 65.5% |
| Defuddle | 88.5% | 87.4% | 10.8% | 81.1% | 65.7% |
| `dom-smoothie` | 88.1% | 86.9% | 11.9% | 86.0% | **72.5%** |
| Readability | 87.7% | 86.7% | 12.3% | **86.2%** | 72.1% |
| `rs-trafilatura` | 89.0% | 87.7% | 9.7% | 79.4% | 62.6% |
| Trafilatura | 89.7% | 87.7% | 9.5% | **86.2%** | 70.1% |
| Webxtract | 86.8% | 84.9% | 13.8% | 84.9% | 68.6% |

**指标说明：** “正文保留”和“文末保留”衡量全页与末尾 20% 的 3-token 片段召回率；“遗漏较多”指保留率低于 70% 的页面占比；“高度匹配”指词元 F1 达到 `>= 90%` 的页面占比（漏掉正文或混入杂项都会扣分）。

- **无关杂项去除（WCXB，`n=505`）：** Markitai 排除无关样板片段得分为 `0.858`，低于 Trafilatura（`0.924`）和 Webxtract（`0.923`）。
- **新闻与博客（AEB，`n=181`）：** Markitai 精确率为 `0.820`，低于 Trafilatura（`0.902`）、Readability（`0.903`）和 `dom-smoothie`（`0.904`）。

### 代码、表格与公式 {#technical-content}

测自 WebMainBench（`0` 到 `1` 相似度；代码 `n=91`、表格 `n=81`、公式 `n=131`）。

| 工具 | 代码 | 表格文字 | 表格结构 | 公式 |
|---|---:|---:|---:|---:|
| **Markitai** | **0.873** | **0.466** | **0.402** | **0.820** |
| Defuddle | 0.789 | 0.430 | 0.400 | 0.758 |
| `dom-smoothie` | 0.317 | 0.205 | 0.167 | 0.426 |
| Readability | 0.295 | 0.358 | 0.318 | 0.524 |
| `rs-trafilatura` | 0.688 | 0.370 | 0.314 | 0.512 |
| Trafilatura | 0.355 | 0.231 | 0.178 | 0.692 |
| Webxtract | 0.811 | 0.403 | 0.376 | 0.719 |

Markitai 在四项指标上均居首位，但表格结构得分说明复杂 HTML 表格仍需人工核对。若为 Readability 配备自定义 Markdown 转换规则（`readability-tuned-linkedom`），其代码得分可从 `0.295` 提升至 `0.814`（[下文完整表格](#webmainbench-545)）。

### 速度与内存 {#latency-and-memory}

测自 WebMainBench 单线程热态库调用（`n=545`；Defuddle 因 1 页报错计入 `544/545`）。

| 工具 | 中位数 (ms) | p95 (ms) | 吞吐 (MiB/s) | 峰值内存 (MiB) |
|---|---:|---:|---:|---:|
| **Markitai** | **1.01** | **4.07** | **90.6** | 86.8 |
| Defuddle | 29.65 | 130.61 | 3.0 | 825.6 |
| `dom-smoothie` | 1.16 | 5.08 | 76.3 | **78.3** |
| Readability | 6.24 | 38.46 | 10.1 | 740.4 |
| `rs-trafilatura` | 6.23 | 27.60 | 13.3 | 315.6 |
| Trafilatura | 10.37 | 49.43 | 7.6 | 300.8 |
| Webxtract | 2.24 | 9.77 | 40.0 | 377.7 |

在 WCXB（`n=511`）上，Markitai 中位数为 `1.14 ms`（`60.2 MiB/s`，峰值内存 `21.2 MiB`），`dom-smoothie` 为 `1.30 ms`（`55.5 MiB/s`，峰值内存 `14.5 MiB`）。在小型 Defuddle 样本（`n=250`）上，`dom-smoothie` 中位数为 `0.08 ms`，略快于 Markitai 的 `0.09 ms`。

以上耗时均来自单台 `Darwin arm64` 主机，绝对速度会随 CPU 与系统内存分配器变化。完整的 CLI 转换性能机制（并发上限、缓存、OCR 线程与浏览器回退）请见[转换性能](./performance.md)。

### 标题、作者与发布日期 {#metadata}

测自 WCXB（`509` 个标题、`188` 个有署名作者、`264` 个发布日期、`256` 个经共识过滤的无署名页面；详见 [WCXB 背景披露](#wcxb-test)）。

| 工具 | 标题 | 作者 | 发布日期 | 误报作者 ↓ |
|---|---:|---:|---:|---:|
| **Markitai** | 74.3% | 66.0% | 85.6% | **0.8%** |
| Defuddle | 68.6% | 60.6% | 70.8% | 9.8% |
| `dom-smoothie` | 51.5% | 58.0% | 43.6% | 12.9% |
| Readability | 49.9% | 55.9% | 43.6% | 10.5% |
| `rs-trafilatura` | 77.4% | 65.4% | 55.7% | 9.0% |
| Trafilatura | 73.9% | 66.0% | 85.2% | 16.8% |
| Webxtract | **77.6%** | **73.9%** | **89.8%** | 15.2% |

“误报作者”统计 WCXB 参考答案无作者、且排除 `67` 页显式 HTML 作者元数据或 `>=3` 个工具家族共识后的页面：Markitai 在 `2/256` 页（`0.8%`）输出了作者，在同类工具中最低（较 `v2.11.0` 的 `0.0%` 略有上升）。若仅按 HTML 元数据筛选，Markitai 为 `6/291`（`2.1%`），同类工具为 `14.1%–25.8%`。Webxtract 在标题、作者和日期三项正向命中率上领先。

## 相比 v2.11.0 的改进 {#before-vs-after}

在同一次交替测试中，将基线 `v2.11.0`（`afa7a161`）与升级后的 HTML 管线（`38e539e8`）在全部 **5 个主语料库（共 `1,617` 页）** 及 `55` 页诊断切片上逐页对比：

- **标题、作者和发布日期提升 15–32 个百分点：** 在 WCXB 与 Readability 样本上全面提升（例如 WCXB 作者精确匹配从 `38.8%` 升至 `66.0%`，标题从 `56.4%` 升至 `74.3%`，发布日期从 `68.6%` 升至 `85.6%`）。
- **新增网页语言与修改日期识别：** 语言匹配率在 WebMainBench 从 `0.0%` 升至 `66.1%`（`n=451`），在 Readability 样本从 `0.0%` 升至 `95.9%`（`n=73`）；全语料新增修改日期检出。
- **现代样本上的代码和公式更接近原文：** 在 Defuddle 套件上，代码相似度从 `0.905` 升至 `0.954`（`n=41`），公式从 `0.843` 升至 `0.900`（`n=20`）；全部 5 个主语料库的正文 F1 均有提升。
- **报错减少且结构无退步：** 5 个主语料库的总报错数从 `6` 降至 `4`，零新增报错、零新增参考标题丢失、零代码块/表格/公式丢失或退化。
- **相比 `v2.11.0` 的小幅代价：** 无署名页误报作者从 `0.0%` 升至 `0.8%`（共识过滤 `2/256`；按仅 HTML 元数据筛选从 `0.0%` 升至 `2.1%`，`6/291`），有 `2` 个单页的正文召回率下降 `>= 5pp`，逐页配对中位耗时增加 `+0.004–0.045 ms`（AEB 边际 `+4.0%`，小型 Defuddle 样本边际 `+10.0%`，约 `+7 µs`）。

<BenchmarkChart id="html-meta-delta" />

<details>
<summary>完整 v2.11.0 对 38e539e8 审计表（正文、耗时、元数据与回归标记）</summary>

基线 `v2.11.0`（`afa7a161`，驱动 SHA-256 `c64cb177703c9ec7`）对比升级版 `38e539e8`（驱动 SHA-256 `af97bc48163bb058`）。

| 语料（`非空` / `空参考`） | S3-F1（前→后） | Pass@90 | Tail20-R | 边际 p50 ms（变化%） | 逐页配对中位 Δ ms [95% CI] | 变慢/变快 | 错误数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` (545/0) | 0.833 → **0.837** | 64.4% → 65.5% | 0.951 → 0.951 | 1.01 → **1.01** (-0.2%) | +0.007 [+0.004, +0.009] | 312/230 | 0 → 0 |
| `wcxb_test` (505/6) | 0.823 → **0.839** | 59.6% → 62.2% | 0.946 → 0.952 | 1.12 → 1.14 (+2.2%) | +0.023 [+0.015, +0.027] | 340/167 | 5 → 4 |
| `defuddle_250` (250/0) | 0.942 → **0.948** | 92.4% → 94.0% | 0.970 → 0.976 | 0.08 → 0.09 (+10.0%) | +0.007 [+0.006, +0.009] | 217/28 | 1 → 0 |
| `readability_130` (130/0) | 0.893 → **0.896** | 75.4% → 76.1% | 0.978 → 0.978 | 1.06 → **0.99** (-6.8%) | +0.004 [+0.002, +0.009] | 79/47 | 0 → 0 |
| `aeb_181` (181/0) | 0.874 → **0.887** | 59.1% → 63.5% | 0.983 → 0.983 | 0.93 → 0.96 (+4.0%) | +0.045 [+0.036, +0.051] | 128/50 | 0 → 0 |
| `modern_diag` *（切片，50+5）* | 0.825 → **0.825** | 62.0% → 62.0% | 0.938 → 0.938 | 1.12 → **1.07** (-4.9%) | +0.007 [-0.010, +0.022] | 32/23 | 1 → 1 |

边际 p50 耗时在 `webmainbench_545`（`-0.2%`）、`readability_130`（`-6.8%`）和 `modern_diag`（`-4.9%`）上持平或更快；`wcxb_test`（`+2.2%`，轮间波动 `±0.08 ms`）与 `aeb_181`（`+4.0%`，轮间波动 `±0.08 ms`）的边际变化位于轮次波动范围内；回归审计按 3% 相对阈值标记了 `aeb_181`（边际 `+4.0%`，配对 `+0.045 ms`）和 `defuddle_250`（边际 `+10.0%`，配对 `+0.007 ms`）。

元数据精确匹配提升（`afa7a161` → `38e539e8`；“检出修改日期”为检出页数统计，并非参考答案准确率）：

| 语料 | 标题精确匹配 | 作者精确匹配 | 发布日期 | 站点名精确匹配 | 语言标识 | 检出修改日期 |
|---|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` | n/a | n/a | n/a | n/a | 0.0% → **66.1%** (n=451) | 0 → 130 |
| `wcxb_test` | 56.4% → **74.3%** (n=509) | 38.8% → **66.0%** (n=188) | 68.6% → **85.6%** (n=264) | n/a | n/a | 0 → 202 |
| `defuddle_250` | 89.2% → **94.8%** (n=250) | 80.3% → **88.5%** (n=61) | 68.0% → **90.0%** (n=50) | 19.2% → **25.6%** (n=250) | n/a | 0 → 3 |
| `readability_130` | 65.3% → **80.3%** (n=127) | 36.8% → **68.4%** (n=76) | 75.8% → **93.9%** (n=33) | 87.1% → **93.5%** (n=62) | 0.0% → **95.9%** (n=73) | 0 → 32 |
| `aeb_181` | n/a | n/a | n/a | n/a | n/a | 0 → 141 |
| `modern_diag` *（切片）* | 52.4% → **78.6%** (n=42) | 50.0% → **71.4%** (n=14) | 63.2% → **73.7%** (n=19) | 45.5% → **81.8%** (n=11) | 0.0% → **45.5%** (n=11) | 0 → 12 |

**评分器回归审计标记：**
- **汇总质量标记（`wcxb_test`）：** 仅按 HTML 元数据筛选的无署名作者误报率由 `0.0%` 升至 `2.1%`（`6/291`；共识过滤口径为 `0.0%` → `0.8%`，`2/256`）。
- **单页召回率下降 `>= 5pp`（主语料库共 2 页）：** `webmainbench_545` 中 1 个公式页面（`S3-R` `0.851` → `0.757`），以及 `readability_130` 中的 `social-buttons`（`S3-R` `0.396` → `0.202`）。
- **元数据单页增减：** 主语料库中正向修复远多于回退（如 `wcxb_test` 标题 `+93/-2`、作者 `+51/-0`、发布日期 `+48/-3`；`defuddle_250` 标题 `+19/-5`，回退源于去掉站点后缀；`readability_130` 标题 `+26/-7`、作者 `+25/-1`）。

</details>

## 完整结果 {#primary-benchmarks}

展开下方各节，可查看全部 10 组配置、完整分母以及对应数据集的背景披露。

### WebMainBench-545（arXiv:2511.23119） {#webmainbench-545}

<details>
<summary>全部 10 组配置：正文抽取、代码/表格/公式与分语言明细（n=545）</summary>

**语料来源：** OpenDataLab WebMainBench（`Apache-2.0` 标注，`545` 页：`416 en`、`94 unk`、`27 zh`、`8` 其他语言）。人工与 LLM 联合校验的 Markdown 参考正文，完全独立于所有参评抽取器。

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

各结构指标的分母取决于包含对应元素的页面数（`Code-Edit n=91`、`Tbl n=81`、`Formula n=131`）。其中 `LangF1` 样本量较小（`n=9` 个带语言标签的参考代码块页面），解读细微百分比差距时请留意样本规模。`FB` 表示 Markdown 序列化失败后退回纯文本的页数。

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

`webmainbench_545` 的语言元数据精确匹配率（`n=451`）：`rs-trafilatura` `68.3%`、`markitai 38e539e8` `66.1%`（高于 `v2.11.0` 的 `0.0%`）、`trafilatura-py` / `webxtract` / `defuddle` `65.4%`、`readability-*` / `dom-smoothie` `63.2%`。检出修改日期页数（`Modified Found`，无参考准确率字段）：`markitai 38e539e8` `130`、`dom-smoothie` `49`、`markitai v2.11.0` `0`，其余工具 `n/a`。

</details>

### WCXB 测试集（511 页，7 种页面类型） {#wcxb-test}

<details>
<summary>全部 10 组配置：开发使用披露、正文/杂项、7 种页面类型与作者核查（n=511）</summary>

> [!WARNING]
> **`wcxb_test` 的三项背景与使用披露：**
> 1. **同作者与草稿标记：** WCXB（`CC-BY-4.0`）作者 Murrough Foley 同时也是 `rs-trafilatura` 的作者；`504/511` 份参考文件带有 `rs-trafilatura-draft` 来源标记（经 Claude 辅助起草与 4 轮人工复核）。
> 2. **Markitai `38e539e8` 的开发使用情况：** Round 1 与 Round 2 研发过程中查看过 `wcxb_test` 的失败聚类，因此 `markitai` `38e539e8` 在该语料上的成绩属于**开发期看过的样本**，而非完全未接触过的盲测（`markitai` `v2.11.0` 则早于此次分析）。
> 3. **无正文参考的空壳页面（`n=6`）：** 6 个页面参考正文为空，已从宏观 S3-F1（`n=505` 非空页）中剔除并在下文单独列出。任何抽取报错一律计 `0.0` 分。

#### 正文抽取与样板排除（`n=505` 非空页，`Tail20-R n=503`）

| 工具 | S3-F1 | S3-P | S3-R | Pass@90 | With-R | Without-Excl | LowRec <70% | 错误数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** *（开发期看过）* | **0.839** | 0.784 | **0.952** | 62.2% | **0.919** | 0.858 | **2.8%** | 4 |
| `markitai`（`v2.11.0`） | 0.823 | 0.766 | 0.946 | 59.6% | 0.914 | 0.850 | 3.4% | 5 |
| `rs-trafilatura` *（草稿/同作者，14 FB）* | 0.838 | 0.821 | 0.905 | **68.5%** | 0.870 | 0.875 | 9.3% | 0 |
| `trafilatura-py` | 0.835 | 0.836 | 0.875 | 63.6% | 0.829 | **0.924** | 14.8% | 0 |
| `defuddle` | 0.832 | 0.823 | 0.886 | 66.5% | 0.855 | 0.911 | 11.9% | 0 |
| `dom-smoothie` | 0.818 | **0.846** | 0.842 | 64.4% | 0.788 | 0.912 | 17.0% | 3 |
| `webxtract` | 0.812 | 0.833 | 0.853 | 60.8% | 0.808 | 0.923 | 16.2% | 0 |
| `readability-stock-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.782 | 0.909 | 18.2% | 0 |
| `readability-stock-jsdom` | 0.810 | 0.838 | 0.838 | 62.8% | 0.782 | 0.910 | 18.0% | 0 |
| `readability-tuned-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.784 | 0.909 | 18.2% | 0 |

在 `n=6` 个无正文参考的空壳页面上，`markitai` `38e539e8`（与 `v2.11.0`）正确返回空结果 `1/6`、返回抽取报错（记 `0` 分）`3/6`（占 `38e539e8` 在 WCXB 总计 4 个错误中的 3 个）、输出非空文本 `2/6`。对比工具中，`defuddle` 正确留空 `3/6`，`trafilatura-py`/`webxtract`/`readability-*` 为 `2/6`，`rs-trafilatura`/`dom-smoothie` 为 `0/6`（`dom-smoothie` 报错 `2/6`）。

#### 分页面类型 Shingle-3 F1（`wcxb_test`，`n=505`）

| 工具 | article (n=256) | docs (n=42) | forum (n=51) | listing (n=39) | product (n=27) | service (n=57) | collection (n=33) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** *（开发期看过）* | 0.928 | **0.924** | 0.737 | 0.697 | **0.718** | 0.769 | 0.578 |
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

**空作者标签切分（`n=323`）：** 在 WCXB 参考答案中 `author` 为空的 `323` 页里，有 `67` 页包含显式 HTML 作者元数据（`32` 页）或至少 3 个工具家族的作者共识（`66` 页，重合 `31` 页）。剔除这 `67` 页后剩余 **`256` 页经共识过滤的严格无署名页面**（`markitai 38e539e8`：`2/256` = `0.8%`，高于 `v2.11.0` 的 `0/256` = `0.0%`；未过滤全集为 `37/323` = `11.5%`）。若仅按 HTML 元数据切分（`n=291`），`markitai 38e539e8` 为 `6/291` = `2.1%`，同类工具为 `14.1%–25.8%`。修改日期列中的 `n/a` 表示对应工具接口不提供独立的修改日期字段（区别于检出 `0` 页）。

| 工具 | 标题精确 (n=509) | 作者精确 (n=188) | 全部空作者返值 (n=323) | 严格无署名误报 (n=256) | 发布日期 (n=264) | 检出修改日期 |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai`（`38e539e8`）** | 74.3% | 66.0% | 11.5% | 0.8% | 85.6% | 202 |
| `markitai`（`v2.11.0`） | 56.4% | 38.8% | 9.3% | **0.0%** | 68.6% | 0 |
| `webxtract` | **77.6%** | **73.9%** | 28.2% | 15.2% | **89.8%** | n/a |
| `rs-trafilatura` | 77.4% | 65.4% | 26.3% | 9.0% | 55.7% | n/a |
| `trafilatura-py` | 73.9% | 66.0% | 30.0% | 16.8% | 85.2% | n/a |
| `defuddle` | 68.6% | 60.6% | 22.0% | 9.8% | 70.8% | n/a |
| `dom-smoothie` | 51.5% | 58.0% | 30.6% | 12.9% | 43.6% | 0 |
| `readability-stock-jsdom` | 50.1% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-stock-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-tuned-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |

</details>

### 全部配置的速度与内存 {#all-latency-and-memory}

<details>
<summary>全部 10 组配置：耗时、轮间波动、吞吐量与峰值内存（WebMainBench 与 WCXB）</summary>

单线程常驻热态工作进程在 `Darwin arm64` 上的实测数据（`WARMUP = 30`、`ROUNDS = 3`，10 组配置单会话交替执行）。数值依次为边际 `p50（±轮间波动）`、`p95`、输入 HTML 吞吐量（`MiB/s`，按 `bytes / 1,048,576 / s` 计算，原始运行器 JSON 字段名为 `throughput_mb_s`）与进程峰值 RSS（`MiB`）。WMB 全部工具计入 `545/545` 页（`defuddle` 因 1 页报错为 `544/545`），WCXB 全部工具计入 `511/511` 页。

| 工具 | 运行时 / DOM | WMB p50 / p95 ms | WMB MiB/s / RSS | WCXB p50 / p95 ms | WCXB MiB/s / RSS |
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

</details>

## 其他样本与重叠情况 {#additional-suites}

其余三个主语料库与一个跨语料诊断切片分别存在参考答案由工具自生、与上游训练集重合，或复用了前文页面的情况。阅读结果时应结合各自的提示，切勿将其直接混入跨语料均值。

### Defuddle 测试套件（`defuddle_250`，`n=250`） {#defuddle-250}

<details>
<summary>250 份由 Defuddle 自行生成参考答案的样本（全部 10 组配置）</summary>

> [!WARNING]
> **工具自生参考答案：** `defuddle_250` 的期望 `.md` 输出由 Defuddle 自身生成和维护（`defuddle` 因构造必然为 `1.000`，不参与独立排名）。Webxtract 也在其文档中说明研发迭代期间使用过这 250 份样本做兼容性校验（未加入训练集）。URL 构造严格遵循上游 `tests/fixtures.test.ts:93-105`（`121` 个显式 frontmatter URL + `129` 个按文件名派生的合成 URL）。

| 工具 | S3-F1 | Pass@90 | Code-Edit (n=41) | LangF1 (n=28) | Formula (n=20) | 标题 / 作者 / 日期 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` *（参考答案生成方，不计排名）* | 1.000 | 100.0% | 1.000 | 100.0% | 1.000 | 100.0% / 100.0% / 100.0% | 3.19 |
| `webxtract` *（开发期迭代参考）* | 0.980 | 97.2% | 0.965 | 91.3% | 0.998 | 76.0% / 70.5% / 92.0% | 0.28 |
| **`markitai`（`38e539e8`）** | **0.948** | **94.0%** | **0.954** | **81.5%** | **0.900** | **94.8% / 88.5%** / 90.0% | 0.09 |
| `markitai`（`v2.11.0`） | 0.942 | 92.4% | 0.905 | 78.0% | 0.843 | 89.2% / 80.3% / 68.0% | 0.08 |
| `trafilatura-py` | 0.867 | 74.8% | 0.400 | 30.1% | 0.299 | 74.0% / 63.9% / **96.0%** | 1.09 |
| `dom-smoothie` | 0.852 | 76.0% | 0.420 | 0.0% | 0.001 | 83.2% / 63.9% / 42.0% | **0.08** |
| `readability-tuned-linkedom` | 0.848 | 74.4% | 0.657 | 49.1% | 0.042 | 83.2% / 63.9% / 42.0% | 0.69 |
| `readability-stock-linkedom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 0.72 |
| `readability-stock-jsdom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 3.43 |
| `rs-trafilatura` *（4 FB）* | 0.842 | 71.2% | 0.449 | 21.4% | 0.042 | 82.8% / 65.6% / 68.0% | 0.44 |

`defuddle_250` 元数据分母（`Tail20-R n=247`）：标题 `n=250`、作者 `n=61`、空作者 `n=189`（`markitai` `38e539e8` 误报率 `0.0%`）、发布日期 `n=50`、站点名精确匹配 `n=250`（`markitai` `38e539e8` 总计 `25.6%`：`121` 个真实 URL `27.3%`，`129` 个合成 URL `24.0%`；`defuddle` `100.0%`；`webxtract` `83.6%`；`trafilatura-py` `77.6%`）、表格 `Tbl-Cell / Struct`（`n=15`）：`markitai` `0.911 / 0.862`，`readability-tuned` `0.849 / 0.844`。

</details>

### Mozilla Readability 套件（`readability_130`，`n=130`） {#readability-130}

<details>
<summary>130 份 Readability 自生参考样本，其中 71 份用于 Webxtract 训练</summary>

> [!WARNING]
> **两项披露：**（1）`expected.html` 与稀疏的 `expected-metadata.json` 由 Mozilla Readability 自身生成，因此 `readability-*` 不参与独立排名（同时需注意 `dom-smoothie` 是 Readability 的 Rust 移植版）。（2）**Webxtract 训练集泄漏：** Webxtract v10.4 的训练集包含 **71/130** 页 Mozilla Readability 测试页（见 Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md` 的 "Data and limitations"），切勿将 Webxtract 在此处的得分视为未见样本成绩。

| 工具 | S3-F1 | S3-P / S3-R | Pass@90 | Code-Edit (n=9) | Tbl-Cell / Struct (n=12) | 标题 / 作者 / 日期 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dom-smoothie` *（Readability 移植）* | 0.982 | 0.974 / 0.992 | 96.9% | 0.511 | 0.340 / 0.121 | 100.0% / 97.4% / 100.0% | 1.16 |
| `readability-tuned-linkedom` *（参考生成）* | 0.977 | 0.972 / 0.986 | 96.2% | 0.997 | 0.790 / 0.736 | 98.4% / 100.0% / 100.0% | 5.29 |
| `readability-stock-linkedom` *（参考生成）* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 5.36 |
| `readability-stock-jsdom` *（参考生成）* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 25.46 |
| `webxtract` *（71/130 训练集泄漏）* | 0.927 | 0.929 / 0.945 | 85.4% | 0.971 | 0.716 / 0.681 | 66.9% / 56.6% / 100.0% | 2.71 |
| `defuddle` | 0.921 | 0.912 / 0.949 | 85.4% | 0.989 | 0.631 / 0.678 | 81.9% / 61.8% / 97.0% | 28.65 |
| `trafilatura-py` | 0.907 | 0.916 / 0.928 | 80.8% | 0.561 | 0.302 / 0.034 | 58.3% / 57.9% / 93.9% | 8.27 |
| **`markitai`（`38e539e8`）** | 0.896 | 0.891 / 0.943 | 76.1% | 0.883 | 0.505 / 0.398 | 80.3% / 68.4% / 93.9% | **0.99** |
| `markitai`（`v2.11.0`） | 0.893 | 0.884 / 0.944 | 75.4% | 0.883 | 0.505 / 0.398 | 65.3% / 36.8% / 75.8% | 1.06 |
| `rs-trafilatura` *（3 FB）* | 0.895 | 0.885 / 0.944 | 81.5% | 0.445 | 0.407 / 0.299 | 71.7% / 53.9% / 60.6% | 6.41 |

`readability_130` 元数据分母（`Tail20-R n=126`）：标题 `n=127`、作者 `n=76`、发布日期 `n=33`、站点名精确匹配 `n=62`（`markitai` `38e539e8`：`93.5%`）、语言 `n=73`（`markitai` `38e539e8`：`95.9%`）。`LangF1` 仅 `n=1` 页（`markitai`、`webxtract`、`defuddle`、`readability-tuned`、`rs-trafilatura` 均为 `100.0%`）。`readability-stock-linkedom` 与 `readability-stock-jsdom` 的链接召回率已校验完全一致（`0.9870` 对 `0.9870`，`n=85`）。

</details>

### ScrapingHub AEB（`aeb_181`，`n=181`） {#aeb-181}

<details>
<summary>181 篇新闻与博客文章（全部 181 篇用于 Webxtract 训练）</summary>

> [!WARNING]
> **Webxtract 训练集泄漏：** Webxtract v10.4 的训练集包含 **全部 181/181** 页 ScrapingHub AEB 样本（见 Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md` 的 "Data and limitations"）。切勿将 Webxtract 在 `aeb_181` 上的成绩视为未见样本表现。

`aeb_181` 收录 181 篇 2019 年人工标注的新闻与博客正文，此处使用修正后的 CJK 感知 3-shingle F1（空预测计 `0.0`）而非 AEB 旧版存在漏洞的精确率过滤。新闻与博客场景最直观地体现了 Markitai 偏向保守保留的权衡：`S3-R`（`0.988`）和 `Tail20-R`（`0.983`）与第一梯队持平，而 `S3-P`（`0.820`）低于 `dom-smoothie`（`0.904`）、Readability（`0.903`）和 `trafilatura-py`（`0.902`）。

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

</details>

### 跨语料诊断切片（`modern_diag`，50 复用页 + 5 挑战页） {#modern-diag}

<details>
<summary>50 个复用页面与 5 个合成挑战页（单独统计）</summary>

> [!NOTE]
> **并非第 6 个独立语料库。** `modern_diag` 是由主语料中 50 个页面组成的重合诊断切片（`wcxb_test=27`、`webmainbench_545=8`、`readability_130=8`、`defuddle_250=7`），另加 5 个合成反爬/拒绝挑战页。质量指标基于 50 页，计时包含全部 55 页。绝不可将其计入跨语料平均分。

| 工具 | 汇总 S3-F1 (n=50) | blog_cjk (n=10) | blog_en (n=8) | tech_docs (n=12) | forum_issue (n=7) | archive_list (n=8) | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` | **0.827** | 0.887 | 0.940 | 0.951 | **0.730** | 0.493 | 41.20 |
| **`markitai`（`38e539e8`）** | 0.825 | **0.956** | 0.940 | 0.896 | 0.618 | 0.577 | **1.07** |
| `markitai`（`v2.11.0`） | 0.825 | **0.956** | 0.937 | 0.896 | 0.618 | 0.577 | 1.12 |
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

<details>
<summary>工具版本、运行选项与纯文本回退说明</summary>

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
| `rs-trafilatura` | `0.2.2` | Rust 库；`output_markdown = true`，开启表格/链接/图片/格式，`include_comments = false`（默认）；纯文本回退计入 `FB`（WMB / WCXB / Defuddle / Readability / AEB / `modern_diag` 依次为 `14 / 14 / 4 / 3 / 3 / 0`） | `n/a` |
| `dom-smoothie` | `dom_smoothie 0.20.0` + `htmd 0.8.1` | Rust 库；Readability 默认参数（`keep_classes = false`），纯文本回退标记（触发 `0` 次） | 支持 |
| `trafilatura-py` | `trafilatura 2.4.0` | Python 3.13；`output_format="markdown"`，开启格式/表格/链接/图片，`include_comments=True`（库默认） | `n/a` |

</details>

<details>
<summary>执行协议与各项指标定义</summary>

- **纯库范围与热态进程：** Markitai 直接调用 Rust 库接口 `markitai_core::formats::extract_html`（`default-features = false`，元数据结构体组装计入计时器内），运行于常驻热态 JSONL 工作进程，不含 CLI 冷启动、TUI、OCR、PDF 或浏览器抓取。热态常驻进程排除了单次运行的进程启动耗时，与单次 CLI 调用相比对 Node.js 和 Python 工具更有利。
- **交替执行与计时：** 每个语料在 `Darwin arm64` 上运行 3 轮交替测试，每轮启用全新工作进程并采用 ABBA/随机种子平衡顺序（`seed = 42`、`WARMUP = 30`、`ROUNDS = 3`、`git_dirty = false`），隔离 `HOME`/`MARKITAI_HOME` 并固定 `TZ=UTC`，对 stdin 写入与 stdout 读取全程实施 `30.0 s` 单调时钟超时。崩溃或超时的轮次不计入耗时（绝不记录为 `0.0 ms`），报错页面质量分一律计 `0.0`。峰值 RSS 取自 `getrusage(RUSAGE_SELF).ru_maxrss`（Rust/Python）或 `process.resourceUsage().maxRSS`（Node.js）。吞吐量以输入字节数除以 `1,048,576` 计算（`MiB/s`，原始运行器 JSON 字段名为 `throughput_mb_s`）。
- **S3-F1 / S3-P / S3-R 与 Pass@90：** 采用 CJK 感知 NFKC 分词（每个 CJK 汉字/假名/谚文为 1 个 token，拉丁字母数字串为 1 个 token，去除标点）。3-shingle 多重集精确率、召回率与 F1 仅在不足 3 token 时缩小窗口；空输出记 `0.0`。`Pass@90` 为非空页面中 token 多重集 F1 `>= 0.90` 的比例。
- **Tail20-R 与 LowRec <70%：** `Tail20-R` 衡量参考正文末尾 20% token 的 3-shingle 召回率（`gt_tokens >= 15`）。`LowRec <70%` 为非空页面中 `S3-R < 0.70` 的占比（页面任意位置的大幅遗漏）。
- **With-R 与 Without-Excl：** 在 `wcxb_test`（`n=505`）上，`With-R` 衡量必需 `with` 片段的召回率，`Without-Excl` 衡量 `without` 样板片段的排除率。
- **Code-Edit、LangF1、Tbl-Cell / Tbl-Struct、Formula、ROUGE-L：** `ROUGE-L` 采用精确位并行 LCS；`Code-Edit` 与 `Formula` 采用前后缀裁剪的精确 Ukkonen 带状 Levenshtein 编辑相似度（无错位索引下采样）。`LangF1` 按内容对齐配对参考代码块与预测代码块（错配或多余错误语言标签均扣分）。`Tbl-Cell` 评估单元格词元 F1，`Tbl-Struct` 按 `(row, col)` 位置对齐，列错位会扣分。
- **元数据与站点名精确匹配：** `Site Exact` 要求严格规范化相等（小写、折叠空白、去掉前缀 `www.`）；作者匹配自动处理 `Last, First` 倒序与 `By ` 前缀；日期统一规范化为 `YYYY-MM-DD`。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>Tier 1：运行仓库内 CI 回归测试</summary>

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

</details>

<details>
<summary>Tier 2：外部公开数据集、锁定版本与 SHA-256 摘要</summary>

出于版权与隐私合规考虑，第三方抓取的网页 HTML 快照不会提交进 Markitai 仓库。任何人都可以拉取下表锁定的公开数据集，将规范化后的 `(url, html)` 输入 `markitai_core::formats::extract_html` 与[评测方法](#methodology)中锁定版本的同类库，在本地独立复现 Tier 2 结果（完全一致的复现还需保持相同的数据规范化、工作进程框架与评分器逻辑）：

| 语料 | 上游公开来源 | 锁定版本 | 规范化 SHA-256（前缀） |
|---|---|---|---|
| `webmainbench_545` | `huggingface.co/datasets/opendatalab/WebMainBench`（`WebMainBench_545.jsonl`） | `5da0972e9b58` | `e82c1a9e35a89357` |
| `wcxb_test` | `github.com/Murrough-Foley/web-content-extraction-benchmark`（`test/`） | `c039d5ee9f5a` | `5caa5c5cbf6f6222` |
| `defuddle_250` | `github.com/kepano/defuddle`（`tests/fixtures/`） | `aabdc3156a69` | `8f825697b7509f99` |
| `readability_130` | `github.com/mozilla/readability`（`test/test-pages/`） | `ab4027a8b376` | `c5a579c71108e85a` |
| `aeb_181` | `github.com/scrapinghub/article-extraction-benchmark` | `4a3bc979f76c` | `c70dfd16c3bd6b1f` |

完整运行溯源摘要：

```text
markitai_after_commit:  38e539e895c11ace4e17da90c9d91f91fce893be
markitai_before_commit: afa7a161ca529f9bde99a14324fe4654051bbe7d
markitai_after_driver:  af97bc48163bb0582030b93442b723548d9304e3138d75a5507674de15a534c0
markitai_before_driver: c64cb177703c9ec75322854f6982f4398573cf3cdc6272cddd3b84df238de392
scorer_sha256:          36b08d406cfac5bf9b1ca1d14c7df6836d4f68ff56bc3b3bc2c1eb95bff8efac
corpus_manifest_sha256: 265b9060e47a8ca0a47b1fc29039ae635020ba9fe3e420a5dacb0c2e029c661a
```

</details>
