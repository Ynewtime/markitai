---
pageClass: compact-tables
---

# PDF 抽取基准

Markitai 直接在 Rust 内核中将原生数字 PDF 与扫描 PDF 转为干净的 Markdown（内置打补丁的 `pdf-inspector 1.25.2`、38 个 `formats/pdf` 版面与净化模块、`lopdf`、CoreGraphics/`hayro` 渲染以及本地 `qppocr` Metal/CPU 或 macOS Vision OCR），不依赖 Python、Node 或 Java 运行时。它优先保障高 CPU 吞吐、表格/标题/多栏保真度、显式隐藏文本净化（`security.pdf_sanitize`）与单二进制部署，而不是数 GB 的神经网络套件或 VLM 公式重写。

> [!NOTE]
> **测试范围：** 除明确标注为跨会话的历史对照项（`baseline-84fdad67` 的 `markitai-ocr-vision` 行）外，全部配置均在 `Darwin arm64`（18 核、`TZ=UTC`，隔离 `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH`）上通过同一次交替会话运行，覆盖来自 4 个公开基准的 **1,703 份唯一 PDF（`2,484` 页）**（`OpenDataLoader-200`、`Upstage DP-Bench`、`READoc-100`，以及含 `8,413` 条断言并执行 Playwright+KaTeX 公式校验的完整 `olmOCR-Bench`）。洁净 release 二进制 `2c318922`（`41.42 MiB`，`git_dirty=false`）与洁净基线 `84fdad67`、未打补丁的 crates.io `pdf-inspector 1.25.2`（共享引擎披露）、7 个 Tier A CPU 同类工具以及 Tier B GPU/OCR 配置（`docling-mps`、`docling-mps-ocr`、`markitai-ocr-paddle`、`markitai-ocr-vision`）同场对比。后续评审安全与正文保留加固保持 ODL-200 综合分不变（`0.870`），并收紧单页边栏过滤以完整保留编号脚注、发票总额、日期与 `doi:` 引用行（`olmOCR headers_footers` 为 `57.9%`，较 `49.2%` 基线仍提升 `+8.7pp`）。

## 先看结论 {#key-takeaways}

- **`OpenDataLoader-200` 非 Docling 第一（`0.874` / `0.870`）与 `DP-Bench` 领先（`0.874` Tab-F1）：** `markitai-ocr-paddle`（`Metal GPU`）在所有非 Docling 配置中排名第一（综合 **`0.874`**、NID `0.915`、TEDS `0.840`）；纯 CPU 的 `markitai-native` 达到 **`0.870`**（TEDS `0.820`、MHS `0.784`、DP-Bench Tab-F1 **`0.874`**），全面超过 `pymupdf4llm`（`0.863`、TEDS `0.773`），同时平均速度快 **`15.3×`**（`0.0042` 对 `0.0644 s/pg`；热态 p50 快 `21.5×`）、内存低 `2.4×`（`337` 对 `797 MiB`）。
- **完整 `olmOCR-Bench`（`1,403` PDF / `8,413` 断言）全部 9 款 CPU 工具第一：** `markitai-native` 以 **`38.6%`** 总分（8 桶）、**`39.8%`** 数字宏均（5 切分）、**`96.2%`** `baseline` 切分（`1,341/1,394`；合并全部 `1,403` 条 `baseline` 类断言为 `96.0%`）与 **`41.9%`** 匹配 Digital-200 领跑全部 CPU 同类工具——领先 `pymupdf4llm`（`36.6%` / `38.5%` / `37.3%`）且平均速度快 **`17.8×`**（`0.0068` 对 `0.1202 s/pg`），并比未打补丁的 `pdf-inspector-stock` 总分高 **`+6.2pp`**（`long_tiny_text` `+24.9pp`、`baseline` `+15.8pp`、`multi_column` `+7.9pp`）。
- **`READoc-100`（`881` 页）多页吞吐第一：** `markitai-native` 保持 **`376.3 p/s`**（热态 p50 `1.28 ms/pg`、均值 `0.0027 s/pg`、`0` 错误）与 **`0.906` BoW-F1**（较基线 `+0.046`）——比 `pymupdf4llm`（`11.5 p/s`）快 **`32.7×`**，在匹配 `READoc-20` 上比 `docling-mps` 快 **`13.9×`**（严格按同一组 `138` 页重算：`0.0046` 对 `0.0644 s/pg`）；不过 `kreuzberg`（`0.910` NID）和 `docling-mps`（`0.903` NID）在密集多页学术排版上的原始阅读顺序 NID 更高。
- **如实交代 Tier B GPU 神经模型与扫描公式边界：** `docling-mps`（Tier B Apple Silicon MPS GPU、`1,354.7 MiB` / `1.32 GiB` 磁盘体积、`5.11 s` 冷启动）在神经版面质量上领先（ODL-200 `0.887`、Digital-200 `59.4%`、搭配 `rapidocr` 在 `old_scans` 达 `25.5%`）。仅按 `old_scans`（`98` 页）计算，`markitai-ocr-paddle`（`Metal GPU`，`21.5%`、`0.348 s/pg`、`318 ms` 冷启动）与 `markitai-ocr-vision`（`21.5%`、`0.732 s/pg`、`0 MiB` 模型）比 `docling-mps-ocr`（`2.045 s/pg`、`7,408 MiB` RSS）快 **`2.8×–5.9×`**；合并全部 `134` 份扫描 PDF（`98` 页 `old_scans` + `36` 页 `old_scans_math`）的均值为 `0.280` 与 `0.616` 对 `1.782 s/pg`（`2.9×–6.4×`）。所有本地纯文本 OCR 在 `old_scans_math` 上均为 **`0.0%`**（`0/458`，评分要求 LaTeX `$...$`/`$$...$$`），数字版 `arxiv_math` 亦同（仅 `liteparse` 达 `64.4%`）；扫描公式与历史手写草书请使用 `--ocr --llm`。

## 该选哪款工具？ {#which-tool}

| 如果你需要…… | 可以先试 |
|---|---|
| 高速纯 CPU 数字 PDF 转换（`237–376 p/s`、`17.2 ms` 冷启动、`41.4 MiB` 单二进制、无 Python/AGPL）、`olmOCR-1403` CPU 第一、强表格/标题还原与隐藏文本净化 | **Markitai（`native`）** |
| 数字 + 扫描混合 PDF 的高速离线本地 OCR（ODL-200 `0.874`、`318 ms` 冷启动、Metal/CPU 总占用 `84.6 MiB`） | **Markitai（`--ocr`，Paddle）** 或 **macOS Vision**（`0 MiB` 随包模型） |
| 最高 GPU 神经版面与表格精度（ODL-200 `0.887`、Digital-200 `59.4%`、`old_scans` `25.5%`），且可接受 `1.32 GiB` 体积、`~5 s` 冷启动与 `5.9×–52×` 更慢耗时 | **`docling-mps`** *（Tier B GPU）* |
| `READoc-100` 最高多页原始 NID（`0.910`）与低内存（`188 MiB`），且不需要 Markdown 表格还原（ODL TEDS `0.018`） | **`kreuzberg`** |
| 原生数字版 arXiv LaTeX 公式还原（`arxiv_math` `64.4%`），且不需要 Markdown 表格与标题（TEDS/MHS `0.000`） | **`liteparse`** |
| 历史手写草书档案或扫描版 LaTeX 公式（`old_scans_math`） | **Markitai 搭配视觉模型（`--ocr --llm`）** |

**共享引擎与许可披露：** Markitai 内置打补丁的 `pdf-inspector 1.25.2` 与 38 个 `formats/pdf` 模块；下文每个数字分层均同场对比未打补丁的 crates.io `pdf-inspector-stock 1.25.2` 以展示 Markitai 的净增益。`pymupdf4llm` 为 `AGPL-3.0` 许可，仅在隔离的本地 `.venv` 中作为对照运行；Markitai（`LicenseRef-MITNC-1.0`）不含任何 AGPL 或 GPL 依赖。

## 快速对比 {#at-a-glance}

以下四张表列出洁净版 `markitai`（`2c318922`）与同场实测同类工具（标有 `↓` 的列越低越好）。Tier A 仅使用 CPU 且零神经权重；Tier B 使用 GPU 神经版面模型或本地 OCR。展开[完整结果](#full-results)可查看全部配置、基线 `84fdad67` 对比与完整分位数。

### 分层 1：原生数字表格与标题（`OpenDataLoader-200` 与 `DP-Bench`） {#stratum-1-hero}

`OpenDataLoader-200`（`Apache-2.0`）与 `Upstage DP-Bench`（`MIT`）共享完全相同的 `200` 份逐字节一致单页 PDF，但采用不同的参考答案与评分器（纯 Markdown 抽取器在 `DP-Bench` 下使用 `filter_by_gt_area=False`）。

<BenchmarkChart id="pdf-odl-frontier" />

| 工具 | 分层 / 设备 | ODL Overall | ODL NID | ODL TEDS | ODL MHS | DP Tab-F1 | 均值 s/pg ↓ | RSS (MiB) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | B（Metal GPU） | **0.874** | **0.915** | **0.840** | 0.771 | 0.864 | 0.0276 | 956 |
| **`markitai-native`** | A（CPU NEON） | **0.870** | 0.907 | **0.820** | **0.784** | **0.874** | 0.0042 | 337 |
| `pdf-inspector-stock` | A（CPU NEON） | 0.870 | 0.911 | 0.800 | 0.777 | 0.864 | **0.0033** | 175 |
| `pymupdf4llm` | A（CPU） | 0.863 | 0.902 | 0.773 | 0.779 | 0.857 | 0.0644 | 797 |
| `kreuzberg` | A（CPU） | 0.691 | 0.852 | 0.018 | 0.485 | 0.033 | 0.0086 | 94 |
| `markitdown` | A（CPU） | 0.589 | 0.844 | 0.273 | 0.000 | 0.169 | 0.0565 | 304 |
| `pypdf` | A（CPU） | 0.578 | 0.872 | 0.000 | 0.000 | 0.000 | 0.0077 | 129 |
| `liteparse` | A（CPU） | 0.572 | 0.861 | 0.000 | 0.000 | 0.000 | 0.0036 | **91** |
| `pdfplumber` | A（CPU） | 0.562 | 0.846 | 0.000 | 0.000 | 0.000 | 0.0336 | 226 |
| `docling-mps` *（GPU 神经）* | B（MPS GPU） | *0.887* | *0.903* | *0.884* | *0.834* | *0.897* | *0.1702* | *1,277* |

`markitai-native` 比 `docling-mps` 快 **`40.4×`**（`0.0042` 对 `0.1702 s/pg`），比 `pymupdf4llm` 快 **`15.3×`**（`0.0042` 对 `0.0644 s/pg`），同时在 ODL Overall、NID、TEDS（`+0.047`）、Cell-F1（`0.786` 对 `0.628`）、MHS 与 DP-Bench Tab-F1 上全面胜出 `pymupdf4llm`。

### 分层 2：多页原生数字 PDF（`READoc-100`，`881` 页） {#stratum-2-hero}

`100` 份多页 MIT PDF（`50` 份 GitHub 文档 `332` 页 + `50` 份 arXiv 论文 `549` 页；`2` 轮交替测试）。全部 `100` 份参考文档中仅 `1` 份包含可评 TEDS 的表格（`n=1`）。

<BenchmarkChart id="pdf-readoc-speed" />

| 工具 | 全部 NID | BoW-F1 | 全部 MHS | TEDS（`n=1`） | 吞吐 (p/s) ↑ | 热态 p50 (ms/pg) ↓ | RSS (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native`** | 0.834 | 0.906 | 0.485 | 0.227 | **376.3** | **1.28** | 1,850 |
| `pdf-inspector-stock` | 0.830 | 0.888 | 0.526 | 0.000 | 370.2 | 1.45 | 547 |
| `pymupdf4llm` | 0.846 | 0.885 | **0.618** | **0.601** | 11.5 | 59.46 | 1,337 |
| `kreuzberg` | **0.910** | 0.943 | 0.467 | 0.000 | 104.8 | 5.92 | 188 |
| `liteparse` | 0.871 | **0.960** | 0.001 | 0.000 | 254.7 | 2.17 | **187** |
| `pypdf` *（1 错误）* | 0.884 | 0.707 | 0.002 | 0.000 | 112.6 | 5.76 | 248 |

- **匹配 `READoc-20` 对比 `docling-mps`（`10` GitHub + `10` arXiv，`138` 页）：** `docling-mps` 为 `0.903` NID / `0.923` BoW-F1 / `0.676` MHS（`0.0644 s/pg`、`1,906 MiB` 子集 RSS），对比 `markitai-native` `0.805` / `0.884` / `0.497`（严格按同一组 `138` 页重算均值 `0.0046 s/pg`——快 **`13.9×`**）。

### 分层 3：完整 `olmOCR-Bench`（`1,403` PDF）与分层 `Digital-200` {#stratum-3-hero}

全部 `1,403` 份官方 PDF（7 个切分 + 含 `1,394` 条断言的 `baseline` 切分，共 `8,413` 条单元断言，对含 LaTeX 定界符的候选文档执行 Playwright+KaTeX 渲染），另附 SHA-256 锁定的 `Digital-200`（`40 × 5` 数字切分）与 Tier B `docling-mps` 匹配对比。

<BenchmarkChart id="pdf-olmocr-cpu" />

| 工具 | 总分 (8) | 数字宏均 (5) | `multi_column` | `headers_footers` | `table_tests` | `long_tiny_text` | `arxiv_math` | `baseline` (1,394) | Digital-200 | 均值 s/pg ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native`** | **38.6%** | **39.8%** | 57.1% | 60.4% | 46.1% | 35.5% | 0.0% | **96.2%** | **41.9%** | 0.0068 |
| `pymupdf4llm` | 36.6% | 38.5% | **65.6%** | 38.7% | **60.5%** | 27.8% | 0.0% | 87.2% | 37.3% | 0.1202 |
| `pdf-inspector-stock` | 32.4% | 33.1% | 49.2% | **62.1%** | 43.4% | 10.6% | 0.0% | 80.4% | 35.6% | **0.0043** |
| `kreuzberg` | 32.3% | 31.6% | 58.0% | 60.3% | 0.3% | 39.4% | 0.0% | 87.3% | 30.8% | 0.0169 |
| `pypdf` | 30.3% | 28.4% | 54.6% | 39.9% | 0.1% | **47.3%** | 0.0% | 87.3% | 28.3% | 0.0139 |
| `markitdown` | 28.7% | 25.8% | 39.3% | 38.8% | 19.9% | 31.2% | 0.0% | 86.8% | 26.5% | 0.0770 |
| `liteparse` | 28.2% | 25.1% | 10.9% | 32.9% | 0.1% | 17.0% | **64.4%** | 87.3% | 22.0% | 0.0062 |
| `pdfplumber` | 20.0% | 12.0% | 10.0% | 42.2% | 0.1% | 7.7% | 0.0% | 86.8% | 10.2% | 0.0507 |
| `docling-mps` *（Tier B，Digital-200）* | — | — | *75.7%\** | *92.2%\** | *68.9%\** | *60.1%\** | *0.0%\** | *93.5%\** | *59.4%* | *0.3443* |

*\*`docling-mps` 分项通过率与 `0.3443 s/pg` 来自匹配的 `Digital-200` 子集（`baseline` 含 `199` 条断言，子集峰值内存 `2,785 MiB`；对比 `markitai-native` 在 Digital-200 的匹配均值 `0.0066 s/pg` 慢 `52×`）。*

### 分层 4：扫描 PDF（`old_scans` 与 `old_scans_math`）、冷启动与磁盘占用 {#stratum-4-hero}

`old_scans`（`98` 份历史扫描 PDF，`526` 条断言）与 `old_scans_math`（`36` 份扫描公式 PDF，`458` 条公式断言；合并共 `134` 份扫描 PDF）。因 `old_scans_math` 单页耗时显著低于 `old_scans`，下表分别列出 `old_scans`（`98` 页）与合并 `134` 页的平均耗时。磁盘占用按 `二进制/依赖包 + 模型` 的 `MiB` 计（`1,048,576` 字节；同类工具包体积不含 Python/Node 基础运行时）。

| 工具 | 运行设备（已验证） | `old_scans` (526) | `old_scans_math` | `baseline` (134) | 冷首篇 / 热次篇 (ms) ↓ | `old_scans` 98p / 合并 134p (s/pg) ↓ | RSS (MiB) ↓ | 磁盘 (MiB) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | Metal GPU *（4 模型）* | **21.5%** | 0.0% | 89.6% | **318 / 230** | **0.348 / 0.280** | 3,388 | 41.4 + 43.1 |
| **`markitai-ocr-paddle`（CPU）** | NEON CPU | **21.5%** | 0.0% | 89.6% | 495 / 446 | 0.938 / 0.764 | 3,238 | 41.4 + 43.1 |
| **`markitai-ocr-vision`** | Vision ANE/GPU *（子进程）* | **21.5%** | 0.0% | 85.8% | 24,867\* / 534 | 0.732 / 0.616 | 2,629† | **41.4 + 0** |
| `docling-mps-ocr` | MPS + RapidOCR CPU | **25.5%** | 0.0% | **97.8%** | 4,801 / 969 | 2.045 / 1.782 | 7,408 | 849.3 + 505.5 |

*\*Vision 真实冷启动 E5RT 编译采用全新文件名 + 全新临时 `codesign` 实测；缓存二进制冷启动为 `571.4 ms`。†主进程 `RUSAGE_SELF`（Vision 运行于可终止辅助子进程内）。数字样本（`01030000000001.pdf`）冷首篇 / 热次篇：`markitai-native` `17.2 / 2.1 ms`（`41.4 MiB`），对比 `pymupdf4llm` `420.8 / 63.4 ms`（`190.1 MiB`）与 `docling-mps` `5,106.5 / 63.4 ms`（`1,354.7 MiB`）。*

所有本地纯文本 OCR 引擎在 `old_scans_math` 上均为 `0.0%`，因为 `olmOCR-Bench` 的 `MathTest` 要求 LaTeX 定界符（`$...$`/`$$...$$`），且 `old_scans` 包含大量 18/19 世纪手写草书。扫描公式与手写稿件请使用 `--ocr --llm`。独立图片 OCR、免配置 CJK 精度与 SROIE 票据评测见[图片与本地 OCR 基准](./ocr-benchmarks.md)；CLI 并发与缓存机制见[转换性能](./performance.md)。

## 相比基线版本的改进（`84fdad67` → `2c318922`） {#before-vs-after}

在同一次交替会话中，将洁净基线 `84fdad67` 与升级版 `2c318922` 在全部 `1,703` 份唯一 PDF 上逐项对比（`markitai-ocr-vision` 的 `84fdad67` 基线取自先前独立 `baseline-84fdad67` 会话，下文标 `‡`）：

- **`ODL-200` 与 `DP-Bench` 表格及标题大幅跃升：** `markitai-native` 的 ODL Overall 提升 **`+0.020`**（`0.850 → 0.870`）、ODL TEDS **`+0.076`**（`0.744 → 0.820`，反超未打补丁 `pdf-inspector-stock` 的 `0.800`）、ODL MHS **`+0.045`**（`0.739 → 0.784`）、DP-Bench Tab-F1 **`+0.039`**（`0.835 → 0.874`）、DP-Bench TEDS(all) **`+0.063`**（`0.748 → 0.811`）。`markitai-ocr-paddle` 更是提升 **`+0.040`** ODL Overall（`0.834 → 0.874`）、**`+0.158`** TEDS（`0.682 → 0.840`）与 **`+0.140`** DP Tab-F1（`0.724 → 0.864`）。
- **完整 `olmOCR-1403` 升至 CPU 第一（总分 `+2.3pp` / 数字 `+3.7pp` / Digital-200 `+5.5pp`）：** 总分 `36.2% → 38.6%`、数字宏均 `36.1% → 39.8%`、`headers_footers` **`+11.2pp`**（`49.2% → 60.4%`）、`long_tiny_text` **`+4.5pp`**（`31.0% → 35.5%`）、`table_tests` **`+2.9pp`**（`43.2% → 46.1%`）、Digital-200 `36.4% → 41.9%`（`multi_column` 基本持平，`57.4% → 57.1%`，`-0.2pp`）。
- **`READoc-100` BoW-F1 `+0.046` 且 TEDS（`n=1`）`0.000 → 0.227`：** BoW-F1 由 `0.860` 升至 `0.906`，MHS 由 `0.474` 升至 `0.485`，NID 由 `0.832` 升至 `0.834`，同时吞吐保持 `376.3 p/s`（对比 `379.9 p/s` 为 `-1.0%`）；需注意 `READoc-100` 参考集中仅 `1` 份文档含可评 TEDS 的表格（`n=1`）。
- **净化告警总数下降、扫描误判与资源命名修复：** `pdf_sanitize` 告警总数在 ODL-200 由 `37` 降至 `3`（涉及文档 `18 → 3`；因全部 200 份 PDF 未逐篇标注隐藏可见性真值，此处统计的是告警总数而非全集误报率——剩余 3 条告警中 2 条为软遮罩/混合模式未判定提示、1 条省略 2 处隐藏文本，但 ACL 论文 `09f90a8f…` 与深色横幅白字等已人工核实误报均已消除），`olmOCR-1403` 由 `195` 降至 `68`，`READoc-100` 由 `2` 降至 `0`；ODL `ocr-paddle` 深色横幅白字被误强行 OCR 的页数由 `15` 降至 `0`；双重 `.jpg.jpg` 资源路径由 `46` 降至 `0`。对比先前独立的 `baseline-84fdad67` 历史运行（`‡` 跨会话，非终版同场重测），`markitai-ocr-vision` 在 `old_scans` 98 页为 `1.606 → 0.732 s/pg`（合并 134 页 `1.243 → 0.616 s/pg`，通过率 `20.7% → 21.5%`）。
- **极小热态开销与更快冷启动：** 单页热态中位耗时在 ODL-200 增加 `+0.10 ms`（`2.48 → 2.58 ms/pg`）、READoc-100 增加 `+0.04 ms`（`1.24 → 1.28 ms/pg`）、`olmOCR-1403` 增加 `+0.01 ms`（`3.72 → 3.73 ms/pg`），数字样本冷启动则由 `46.0 ms` 降至 **`17.2 ms`**。

<details>
<summary>完整 84fdad67 → 2c318922 与对比 stock pdf-inspector 1.25.2 审计表及定向复核样本</summary>

| 分层与指标 | Stock `1.25.2` | `84fdad67` | `2c318922` | `84fdad67 → 2c318922` | 对比 Stock |
|---|---:|---:|---:|---:|---:|
| ODL-200 Overall（`markitai-native`） | 0.870 | 0.850 | **0.870** | **+0.020** | +0.000 |
| ODL-200 NID / 阅读顺序 | 0.911 | 0.901 | **0.907** | **+0.006** | -0.004 |
| ODL-200 TEDS（表格） | 0.800 | 0.744 | **0.820** | **+0.076** | **+0.020** |
| ODL-200 表格 Cell-F1 | 0.805 | 0.759 | **0.786** | **+0.027** | -0.019 |
| ODL-200 MHS（标题） | 0.777 | 0.739 | **0.784** | **+0.045** | **+0.007** |
| DP-Bench NID（`markitai-native`） | 0.909 | 0.895 | **0.901** | **+0.005** | -0.009 |
| DP-Bench Tab-F1（`markitai-native`） | 0.864 | 0.835 | **0.874** | **+0.039** | **+0.010** |
| DP-Bench TEDS(all)（`markitai-native`） | 0.805 | 0.748 | **0.811** | **+0.063** | **+0.006** |
| ODL-200 Overall（`markitai-ocr-paddle`） | — | 0.834 | **0.874** | **+0.040** | **+0.004** |
| ODL-200 NID / TEDS（`markitai-ocr-paddle`） | — | 0.896 / 0.682 | **0.915 / 0.840** | **+0.019 / +0.158** | **+0.004 / +0.040** |
| DP-Bench Tab-F1 / TEDS(all)（`ocr-paddle`） | — | 0.724 / 0.704 | **0.864 / 0.833** | **+0.140 / +0.129** | +0.000 / **+0.028** |
| READoc-100 全部 NID / BoW-F1 | 0.830 / 0.888 | 0.832 / 0.860 | **0.834 / 0.906** | **+0.002 / +0.046** | **+0.004 / +0.018** |
| READoc-100 全部 MHS / TEDS（`n=1`） | 0.526 / 0.000 | 0.474 / 0.000 | **0.485 / 0.227** | **+0.011 / +0.227** | -0.041 / **+0.227** |
| `olmOCR-1403` 总分 (8) / 数字 (5) | 32.4% / 33.1% | 36.2% / 36.1% | **38.6% / 39.8%** | **+2.3pp / +3.7pp** | **+6.2pp / +6.8pp** |
| `olmOCR-1403` `multi_column` (884) | 49.2% | 57.4% | **57.1%** | -0.2pp | **+7.9pp** |
| `olmOCR-1403` `headers_footers` (760) | 62.1% | 49.2% | **60.4%** | **+11.2pp** | -1.7pp |
| `olmOCR-1403` `table_tests` (1,022) | 43.4% | 43.2% | **46.1%** | **+2.9pp** | **+2.6pp** |
| `olmOCR-1403` `long_tiny_text` (442) | 10.6% | 31.0% | **35.5%** | **+4.5pp** | **+24.9pp** |
| `olmOCR-1403` `baseline` 切分 (1,394) | 80.4% | 96.0% | **96.2%** | **+0.2pp** | **+15.8pp** |
| `olmOCR` Digital-200（`40×5` 匹配） | 35.6% | 36.4% | **41.9%** | **+5.5pp** | **+6.3pp** |
| `olmOCR` `old_scans`（`ocr-paddle` Metal） | — | 20.9% (`ord 13.0%`) | **21.5%** (`ord 13.6%`) | **+0.6pp** (`+0.6pp`) | — |
| `olmOCR` `old_scans`（`ocr-vision` ANE）‡ | — | 20.7%（`1.606` / `1.243 s/pg`）‡ | **21.5%**（`0.732` / `0.616 s/pg`） | **+0.8pp** *（跨会话）*‡ | — |

*‡来自先前独立 `baseline-84fdad67` 会话的历史基线（`2c318922` 终版扫描会话未同场重跑 Vision 基线）；耗时分别列示 `old_scans` 98 页 / 合并 134 页。*

**定向单文档复核（`84fdad67` → `2c318922`，含已知回退样本）：**
- `01030000000018.pdf`（点状目录页）：NID `0.000 → 0.777`、MHS `0.000 → 0.769`（消除误判扫描件报错）。
- `01030000000165.pdf`（填空框线表）：TEDS `0.000 → 0.952`、MHS `0.481 → 0.872`；`01030000000149.pdf`：TEDS `0.000 → 0.953`、NID `0.800 → 0.892`；`01030000000197.pdf`：TEDS `0.741 → 0.850`、MHS `0.448 → 0.954`，但 NID 由 `0.933` 降至 `0.924`（stock `0.971`）；`01030000000058.pdf`：MHS `0.448 → 0.945`；`01030000000147.pdf`：MHS `0.392 → 0.730`。
- 已知回退样本——`01030000000107.pdf`：NID 由 `0.438` 降至 `0.407`（stock `0.441`），MHS 为 `0.000`（对比 stock `0.755`）。
- ACL 论文 `multi_column/09f90a8f…`（已核实净化误报）：`0 chars`（隐藏文本误判报错）→ `432 chars`（正常）；ODL 双重 `.jpg.jpg` 文档数：`46 → 0`；ODL `ocr-paddle` 隐藏文本强制触发 OCR 页数：`15 → 0`；`READoc` `github_200317419.pdf`：`3,510 → 6,616 chars`；`github_161104156.pdf` 一级标题恢复词间空格（`ReproducibleDeepCompressiveSensing` → `Reproducible Deep Compressive Sensing`）。

</details>

## 完整结果 {#full-results}

展开下方各分层可查看全部配置（含基线 `84fdad67`）、次级指标、耗时分位数与体积明细。

### 分层 1：OpenDataLoader-200 与 Upstage DP-Bench（`200` 份共享 PDF） {#stratum-1-full}

<details>
<summary>全部 12 组配置：ODL-200（Overall、NID、NID-S、TEDS、TEDS-S、Cell-F1、MHS）与 DP-Bench（NID、Tab-F1、TEDS）</summary>

Tier A 配置执行 `3` 轮交替热态测试；Tier B（`markitai-ocr-paddle-*`、`docling-mps`）执行 `1` 轮热态测试。`DP-Bench` 使用 `filter_by_gt_area=False`（`200` 份共享 PDF 含 `55` 张参考表格）。

| 工具 | 分层 | ODL Overall | NID / NID-S | TEDS / TEDS-S | Cell-F1 | MHS | DP NID / Tab-F1 / TEDS(all) | 热态 p50/p95 ms/pg | 均值 s/pg | RSS (MiB) | 错/空 | `pdf_sanitize` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `docling-mps` | B | **0.887** | 0.903 / 0.858 | **0.884 / 0.896** | **0.890** | **0.834** | 0.878 / **0.897 / 0.882** | 67.71 / 723.98 | 0.1702 | 1,277.4 | 0/0 | 0 |
| **`markitai-ocr-paddle-2c318922`** | B | 0.874 | **0.915** / 0.899 | 0.840 / 0.892 | 0.809 | 0.771 | 0.896 / 0.864 / 0.833 | 16.62 / 79.76 | 0.0276 | 956.2 | 0/0 | 3 |
| **`markitai-native-2c318922`** | A | 0.870 | 0.907 / 0.896 | 0.820 / 0.867 | 0.786 | 0.784 | 0.901 / 0.874 / 0.811 | 2.58 / 11.24 | 0.0042 | 337.2 | 1/1 | 3 |
| `pdf-inspector-stock` | A | 0.870 | 0.911 / **0.901** | 0.800 / 0.842 | 0.805 | 0.777 | **0.909** / 0.864 / 0.805 | **1.99 / 7.32** | **0.0033** | 174.7 | 0/2 | 0 |
| `pymupdf4llm` | A | 0.863 | 0.902 / 0.884 | 0.773 / 0.811 | 0.628 | 0.779 | 0.892 / 0.857 / 0.780 | 55.50 / 125.73 | 0.0644 | 796.6 | 0/0 | 0 |
| `markitai-native-84fdad67` | A | 0.850 | 0.901 / 0.889 | 0.744 / 0.793 | 0.759 | 0.739 | 0.895 / 0.835 / 0.748 | 2.48 / 10.83 | 0.0040 | 332.7 | 2/2 | 37 |
| `markitai-ocr-paddle-84fdad67` | B | 0.834 | 0.896 / 0.881 | 0.682 / 0.747 | 0.692 | 0.707 | 0.882 / 0.724 / 0.704 | 16.34 / 114.88 | 0.0320 | 1,011.0 | 0/0 | 39 |
| `kreuzberg` | A | 0.691 | 0.852 / 0.816 | 0.018 / 0.020 | 0.017 | 0.485 | 0.828 / 0.033 / 0.012 | 6.45 / 17.99 | 0.0086 | 94.0 | 0/0 | 0 |
| `markitdown` | A | 0.589 | 0.844 / 0.838 | 0.273 / 0.328 | 0.363 | 0.000 | 0.849 / 0.169 / 0.343 | 36.74 / 102.81 | 0.0565 | 304.4 | 0/0 | 0 |
| `pypdf` | A | 0.578 | 0.872 / 0.848 | 0.000 / 0.000 | 0.000 | 0.000 | 0.859 / 0.000 / 0.000 | 5.10 / 12.34 | 0.0077 | 128.8 | 0/0 | 0 |
| `liteparse` | A | 0.572 | 0.861 / 0.840 | 0.000 / 0.000 | 0.000 | 0.000 | 0.849 / 0.000 / 0.000 | 2.75 / 8.21 | 0.0036 | **90.5** | 0/0 | 0 |
| `pdfplumber` | A | 0.562 | 0.846 / 0.825 | 0.000 / 0.000 | 0.000 | 0.000 | 0.832 / 0.000 / 0.000 | 22.20 / 54.88 | 0.0336 | 226.2 | 0/0 | 0 |

</details>

### 分层 2：多页 `READoc-100`（`881` 页）与匹配 `READoc-20` {#stratum-2-full}

<details>
<summary>READoc-100（7 组配置，GitHub 与 arXiv 分项）及 READoc-20 匹配对比 docling-mps（8 组配置）</summary>

#### `READoc-100`（`50` GitHub `332` 页 + `50` arXiv `549` 页 = `881` 页，`2` 轮交替测试）

| 工具 | 全部 NID | 全部 NID-S | 全部 BoW-F1 | 全部 MHS | TEDS（`n=1`） | GitHub NID | arXiv NID | 热态 p50/p95 ms/pg | 均值 s/pg | 页/秒 | RSS (MiB) | 错/空 | `pdf_sanitize` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | 0.834 | 0.846 | 0.906 | 0.485 | 0.227 | 0.861 | 0.807 | 1.28 / 12.97 | 0.0027 | **376.3** | 1,849.7 | 0/0 | 0 |
| `markitai-native-84fdad67` | 0.832 | 0.844 | 0.860 | 0.474 | 0.000 | 0.856 | 0.808 | **1.24** / 12.99 | **0.0026** | 379.9 | 1,849.7 | 0/0 | 2 |
| `pdf-inspector-stock` | 0.830 | 0.854 | 0.888 | 0.526 | 0.000 | 0.848 | 0.812 | 1.45 / **4.58** | 0.0027 | 370.2 | 547.4 | 0/0 | 0 |
| `pymupdf4llm` | 0.846 | 0.848 | 0.885 | **0.618** | **0.601** | 0.865 | 0.826 | 59.46 / 236.47 | 0.0870 | 11.5 | 1,336.9 | 0/0 | 0 |
| `kreuzberg` | **0.910** | **0.911** | 0.943 | 0.467 | 0.000 | **0.970** | **0.851** | 5.92 / 16.13 | 0.0095 | 104.8 | 187.9 | 0/0 | 0 |
| `liteparse` | 0.871 | 0.870 | **0.960** | 0.001 | 0.000 | **0.970** | 0.772 | 2.17 / 10.21 | 0.0039 | 254.7 | **186.6** | 0/0 | 0 |
| `pypdf` | 0.884 | 0.884 | 0.707 | 0.002 | 0.000 | 0.920 | 0.849 | 5.76 / 18.70 | 0.0089 | 112.6 | 247.9 | 1/1 | 0 |

#### `READoc-20` 匹配子集（`10` GitHub + `10` arXiv，`138` 页对比 `docling-mps`）

下表耗时严格按同一组 `138` 页（`READoc-20`）从逐篇记录重算；Tier A 工具峰值内存反映其完整 `READoc-100` 工作进程（`docling-mps` 仅运行于 `READoc-20`）。

| 工具 | 分层 | 全部 NID | 全部 BoW-F1 | 全部 MHS | GitHub NID | arXiv NID | 匹配均值 s/pg | 全程 RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | A | 0.805 | 0.884 | 0.497 | 0.800 | 0.809 | 0.0046 | 1,849.7 |
| `markitai-native-84fdad67` | A | 0.807 | 0.845 | 0.492 | 0.805 | 0.809 | **0.0045** | 1,849.7 |
| `pdf-inspector-stock` | A | 0.810 | 0.887 | 0.533 | 0.810 | 0.810 | 0.0071 | 547.4 |
| `pymupdf4llm` | A | 0.825 | 0.860 | 0.610 | 0.832 | 0.819 | 0.1228 | 1,336.9 |
| `kreuzberg` | A | **0.907** | 0.937 | 0.489 | **0.970** | 0.845 | 0.0160 | 187.9 |
| `liteparse` | A | 0.859 | **0.958** | 0.006 | 0.968 | 0.751 | 0.0054 | **186.6** |
| `pypdf` | A | 0.853 | 0.680 | 0.006 | 0.920 | 0.786 | 0.0144 | 247.9 |
| `docling-mps` | B | 0.903 | 0.923 | **0.676** | 0.944 | **0.863** | 0.0644 | 1,906.3 *（20 页）* |

</details>

### 分层 3：完整 `olmOCR-Bench`（`1,403` PDF）与 `Digital-200` {#stratum-3-full}

<details>
<summary>全部 9 组 Tier A 配置在完整 1,403 PDF（8,413 断言）及全部 10 组配置在 Digital-200 的完整结果</summary>

官方 `olmOCR-Bench` 评分器将所有含 LaTeX 公式定界符的输出送入 Playwright+KaTeX 渲染校验（共路由 `520` 份 `liteparse` 与 `38` 份 `markitai-native` 定界符候选文档；本次归档运行中，评分器运行异常记为断言未通过）。所有 Tier A 配置在 `old_scans_math`（`458` 条断言）上均为 `0.0%`。`baseline` 切分本身含 `1,394` 条断言（`markitai-native-2c318922` 为 `1,341/1,394 = 96.2%`）；另有 `9` 条 `baseline` 类断言分布在 `headers_footers`（`5/7`）与 `table_tests`（`1/2`）中，合并全部 `baseline` 类断言为 `1,347/1,403 = 96.0%`。

#### 完整 `olmOCR-Bench`（`1,403` PDF，`8,413` 断言）

| 工具 | 轮数 | 总分 (8) | 数字 (5) | `multi_column` (884) | `headers_footers` (760) | `table_tests` (1,022) | `long_tiny_text` (442) | `arxiv_math` (2,927) | `old_scans` (526) | `baseline` (1,394) | 热态 p50 ms/pg | 均值 s/pg | RSS (MiB) | 错/空 | `pdf_sanitize` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | 2 | **38.6%** | **39.8%** | 57.1% | 60.4% | 46.1% | 35.5% | 0.0% | 13.1% | **96.2%** | 3.73 | 0.0068 | 1,348.3 | 56/56 | 68 |
| `pymupdf4llm` | 1 | 36.6% | 38.5% | **65.6%** | 38.7% | **60.5%** | 27.8% | 0.0% | 13.3% | 87.2% | 72.94 | 0.1202 | 1,316.2 | 0/180 | 0 |
| `markitai-native-84fdad67` | 2 | 36.2% | 36.1% | 57.4% | 49.2% | 43.2% | 31.0% | 0.0% | 13.1% | 96.0% | 3.72 | 0.0066 | 1,254.2 | 59/59 | 195 |
| `pdf-inspector-stock` | 2 | 32.4% | 33.1% | 49.2% | **62.1%** | 43.4% | 10.6% | 0.0% | 13.3% | 80.4% | **2.82** | **0.0043** | 360.6 | 0/277 | 0 |
| `kreuzberg` | 2 | 32.3% | 31.6% | 58.0% | 60.3% | 0.3% | 39.4% | 0.0% | 13.3% | 87.3% | 12.72 | 0.0169 | 263.8 | 0/178 | 0 |
| `pypdf` | 2 | 30.3% | 28.4% | 54.6% | 39.9% | 0.1% | **47.3%** | 0.0% | 13.3% | 87.3% | 10.88 | 0.0139 | **185.7** | 0/178 | 0 |
| `markitdown` | 1 | 28.7% | 25.8% | 39.3% | 38.8% | 19.9% | 31.2% | 0.0% | 13.3% | 86.8% | 46.64 | 0.0770 | 1,242.3 | 7/185 | 0 |
| `liteparse` | 2 | 28.2% | 25.1% | 10.9% | 32.9% | 0.1% | 17.0% | **64.4%** | 13.3% | 87.3% | 5.61 | 0.0062 | 270.7 | 0/178 | 0 |
| `pdfplumber` | 1 | 20.0% | 12.0% | 10.0% | 42.2% | 0.1% | 7.7% | 0.0% | 13.3% | 86.8% | 35.26 | 0.0507 | 1,124.6 | 7/185 | 0 |

#### 分层 `Digital-200` 子集（`40 × 5` SHA-256 锁定 PDF——Tier A 对比 `docling-mps`）

下表耗时严格按同一组 `200` 份 PDF 从逐篇记录重算（`baseline` 切分含 `199` 条断言）；Tier A 工具峰值内存反映其完整 `1,403` 份 PDF 工作进程（`docling-mps` 仅运行于 `Digital-200`）。

| 工具 | 分层 | 数字宏均 (5) | `multi_column` | `headers_footers` | `table_tests` | `long_tiny_text` | `arxiv_math` | `baseline` (199) | 匹配均值 s/pg | 全程 RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | A | **41.9%** | 58.8% | 56.2% | 55.3% | 39.2% | 0.0% | **96.0%** | 0.0066 | 1,348.3 |
| `pymupdf4llm` | A | 37.3% | 70.3% | 22.7% | 64.4% | 29.3% | 0.0% | 90.5% | 0.1579 | 1,316.2 |
| `markitai-native-84fdad67` | A | 36.4% | 58.8% | 37.5% | 50.2% | 35.5% | 0.0% | **96.0%** | 0.0059 | 1,254.2 |
| `pdf-inspector-stock` | A | 35.6% | 58.1% | 50.8% | 54.3% | 14.7% | 0.0% | 78.9% | **0.0038** | 360.6 |
| `kreuzberg` | A | 30.8% | 56.1% | 53.1% | 1.4% | 43.2% | 0.0% | 90.5% | 0.0231 | 263.8 |
| `pypdf` | A | 28.3% | 58.1% | 25.8% | 0.5% | 57.1% | 0.0% | 90.5% | 0.0149 | **185.7** |
| `markitdown` | A | 26.5% | 46.6% | 32.0% | 15.5% | 38.1% | 0.0% | 89.9% | 0.0776 | 1,242.3 |
| `liteparse` | A | 22.0% | 10.1% | 19.5% | 0.5% | 19.4% | **60.4%** | 90.5% | 0.0070 | 270.7 |
| `pdfplumber` | A | 10.2% | 9.5% | 32.8% | 0.5% | 8.4% | 0.0% | 89.9% | 0.0524 | 1,124.6 |
| `docling-mps` | B | **59.4%** | **75.7%** | **92.2%** | **68.9%** | **60.1%** | 0.0% | 93.5% | 0.3443 | 2,784.6 *（200 页）* |

</details>

### 分层 4：扫描切分（`134` PDF）、冷启动与磁盘占用 {#stratum-4-full}

<details>
<summary>old_scans（98 页）+ old_scans_math（36 页）分项明细及全部 15 组配置的冷启动/体积矩阵</summary>

#### 扫描与退化切分：`old_scans`（`98` PDF，`526` 断言）+ `old_scans_math`（`36` PDF，`458` 断言）

下表耗时与错/空文档数严格按全部 `134` 份扫描 PDF 从逐篇记录重算（另单列 `old_scans` `98` 页均值）；Tier A *（无 OCR）* 对照行的峰值内存反映其完整 `1,403` 份 PDF 工作进程。

| 工具 | 分层 | 运行设备（已验证） | `old_scans` (526) | `present` (279) | `absent` (70) | `order` (177) | `old_scans_math` (458) | `baseline` (134) | `old_scans` 98p s/pg | 134p p50/p95 ms/pg | 134p 均值 s/pg | 全程 RSS (MiB) | 134p 错/空 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `docling-mps-ocr` | B | MPS（版面）+ RapidOCR CPU | **25.5%** | **15.1%** | 92.9% | **15.3%** | 0.0% | **97.8%** | 2.0448 | 1,244.7 / 5,440.4 | 1.7822 | 7,407.7 | 0/0 |
| **`markitai-ocr-paddle-2c318922`** | B | Metal GPU（已验证 `4` 模型） | 21.5% | 14.7% | 68.6% | 13.6% | 0.0% | 89.6% | **0.3479** | **241.2 / 606.4** | **0.2797** | 3,387.5 | 0/0 |
| **`markitai-ocr-paddle-cpu-2c318922`** | B | NEON CPU（`MARKITAI_OCR_DEVICE=cpu`） | 21.5% | 14.7% | 68.6% | 13.6% | 0.0% | 89.6% | 0.9375 | 556.4 / 2,331.0 | 0.7641 | 3,238.1 | 0/0 |
| **`markitai-ocr-vision-2c318922`** | B | macOS Vision ANE/GPU（子进程） | 21.5% | 14.7% | 77.1% | 10.2% | 0.0% | 85.8% | 0.7321 | 495.4 / 1,660.7 | 0.6158 | 2,629.2† | 0/0 |
| `markitai-ocr-paddle-84fdad67` | B | Metal GPU（已验证 `4` 模型） | 20.9% | 14.0% | 68.6% | 13.0% | 0.0% | 90.3% | 0.3321 | 224.7 / 627.3 | 0.2678 | 3,441.3 | 0/0 |
| `markitai-native-2c318922` *（无 OCR）* | A | CPU NEON | 13.1% | 0.0% | 98.6% | 0.0% | 0.0% | 84.3% | 0.0057 | 3.38 / 10.94 | 0.0043 | 1,348.3 *（1,403 页）* | 21/21 |
| `pdf-inspector-stock` *（无 OCR）* | A | CPU NEON | 13.3% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0004 | 0.35 / 0.61 | 0.0004 | 360.6 *（1,403 页）* | 0/134 |
| `pymupdf4llm` *（无 OCR）* | A | CPU | 13.3% | 0.0% | 100.0% | 0.0% | 0.0% | 11.2% | 0.0607 | 57.75 / 247.58 | 0.0851 | 1,316.2 *（1,403 页）* | 0/119 |

#### 冷启动与热态延迟及磁盘占用（`15` 组配置）

磁盘占用单位为 `MiB`（`字节 / 1,048,576`，与 `summary.json` 中原始 `footprints_mb` 字段口径一致）。同类工具依赖包体积不含 Python/Node 基础运行时。

| 工具 | 分层 | 探针 PDF | 冷首篇 (ms) | 热次篇 (ms) | 二进制 / 包 (MiB) | 模型 (MiB) | 说明 |
|---|---|---|---:|---:|---:|---:|---|
| **`markitai-native-2c318922`** | A | `01030000000001.pdf` | **17.2** | **2.1** | 41.42 | 0.00 | 单个静态 Rust 二进制（原生数字 PDF 需 `0 MiB` 模型） |
| `markitai-native-84fdad67` | A | `01030000000001.pdf` | 46.0 | 2.1 | 41.08 | 0.00 | 基线单个静态 Rust 二进制 |
| `pdf-inspector-stock` | A | `01030000000001.pdf` | 29.9 | 2.2 | 9.30 | 0.00 | 未打补丁 `pdf-inspector 1.25.2` Rust 二进制 |
| `pypdf` | A | `01030000000001.pdf` | 74.3 | 5.4 | **3.85** | 0.00 | 纯 Python wheel |
| `pdfplumber` | A | `01030000000001.pdf` | 88.3 | 28.2 | 17.92 | 0.00 | `pdfplumber` + `pdfminer.six` + `pypdfium2` wheels |
| `liteparse` | A | `01030000000001.pdf` | 90.7 | 7.6 | 61.72 | 0.00 | `@llamaindex/liteparse` darwin-arm64 `node_modules` |
| `kreuzberg` | A | `01030000000001.pdf` | 176.0 | 8.9 | 76.70 | 0.00 | `kreuzberg` wheel |
| `pymupdf4llm` | A | `01030000000001.pdf` | 420.8 | 63.4 | 190.14 | 0.00 | `PyMuPDF` + `pymupdf-layout` wheels（`AGPL-3.0`） |
| `markitdown` | A | `01030000000001.pdf` | 797.1 | 47.4 | 92.34 | 0.00 | `markitdown` + `pdfminer.six` + `magika` wheels |
| `docling-mps` | B | `01030000000001.pdf` | 5,106.5 | 63.4 | 849.26 | 505.45 | `docling` + PyTorch/Transformers/RapidOCR + HF 版面/TableFormer 权重 |
| **`markitai-ocr-paddle-2c318922`** | B | `1.pdf` | **318.2** | **230.4** | 41.42 | 43.14 | 隔离 `MARKITAI_HOME` 内 4 个 PP-OCRv6/v5 ONNX 模型（Metal GPU） |
| `markitai-ocr-paddle-84fdad67` | B | `1.pdf` | 308.6 | 216.2 | 41.08 | 43.14 | 基线二进制 + 相同 4 个 ONNX 模型 |
| **`markitai-ocr-paddle-cpu-2c318922`** | B | `1.pdf` | 494.9 | 445.6 | 41.42 | 43.14 | 相同 4 个 ONNX 模型，Apple Silicon NEON CPU |
| **`markitai-ocr-vision-2c318922`** | B | `1.pdf` | 24,867.3\* / 571.4 *（缓存）* | 534.3 | 41.42 | **0.00** | macOS Vision 系统框架（`0 MiB` 随包模型；系统 E5RT 编译缓存） |
| `docling-mps-ocr` | B | `1.pdf` | 4,800.6 | 969.4 | 849.26 | 505.45 | 相同 `docling` 栈开启 RapidOCR |

*\*Vision 真实冷启动 E5RT 编译通过将二进制复制到全新文件名并执行全新临时 `codesign` 实测（绕过 macOS 基于文件名 + CDHash 的 E5RT 缓存）；缓存二进制冷启动为 `571.4 ms`。*

</details>

## 评测方法与公平性 {#methodology}

<details>
<summary>工具版本、许可、运行设备与库 API 配置</summary>

全部工具在 `Darwin arm64`（18 核）单次交替会话内运行，工具链为 `rustc 1.100.1 (20ddd0171 2026-11-25)`、Python `3.13` 与 Node.js，全程隔离 `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH` 并固定 `TZ=UTC`。

| 配置名 | 版本 / 提交 | 许可 | 运行设备与库 API 选项 |
|---|---|---|---|
| `markitai-native-2c318922` | `2c3189225ef6`（`git_dirty=false`） | `LicenseRef-MITNC-1.0` | CPU NEON；`markitai-core` release（`ocr=false`、`llm=false`、`cache=off`、`security.pdf_sanitize=warn`） |
| `markitai-native-84fdad67` | `84fdad67aee8`（`git_dirty=false`） | `LicenseRef-MITNC-1.0` | CPU NEON；基线 `markitai-core` release（`ocr=false`、`llm=false`、`cache=off`、`security.pdf_sanitize=warn`） |
| `markitai-ocr-paddle-2c318922` | `2c3189225ef6`（`qppocr` PP-OCRv6） | `LicenseRef-MITNC-1.0` | Metal GPU（已验证 `4` 模型）；`ocr=true`、`llm=false`、`MARKITAI_OCR_BACKEND=paddle` |
| `markitai-ocr-paddle-cpu-2c318922` | `2c3189225ef6`（`qppocr` PP-OCRv6） | `LicenseRef-MITNC-1.0` | NEON CPU；`ocr=true`、`llm=false`、`MARKITAI_OCR_BACKEND=paddle`、`MARKITAI_OCR_DEVICE=cpu` |
| `markitai-ocr-vision-2c318922` | `2c3189225ef6`（macOS Vision） | `LicenseRef-MITNC-1.0` + macOS | Vision ANE/GPU 辅助子进程；`ocr=true`、`llm=false`、`MARKITAI_OCR_BACKEND=vision` |
| `pdf-inspector-stock` | `pdf-inspector 1.25.2`（crates.io 原版） | MIT | CPU NEON；`pdf_inspector::process_pdf(path)`（`default-features=false`） |
| `pymupdf4llm` | `2.3`（`PyMuPDF 2.3` + `pymupdf-layout 2.3`） | `AGPL-3.0` *（仅本地对照）* | CPU；`to_markdown(path, use_ocr=False)` |
| `kreuzberg` | `4.10.4` | MIT | CPU；`extract_file_sync(path, ExtractionConfig(output_format="markdown"))` |
| `liteparse` | `@llamaindex/liteparse 2.26.0` | Apache-2.0 | CPU；`new LiteParse({ ocrEnabled: false }).parse(path).text` |
| `markitdown` | `0.1.10`（`pdfminer.six 20260107`） | MIT | CPU；`MarkItDown().convert(path).text_content` |
| `pdfplumber` | `0.11.11`（`pdfminer.six 20260107`） | MIT | CPU；逐页 `page.extract_text()` |
| `pypdf` | `7.4.2` | BSD-3-Clause | CPU；`PdfReader(path)` → `page.extract_text()` |
| `docling-mps` | `docling 2.159.2`（`torch 2.16.0`） | MIT | Apple Silicon MPS GPU；`DocumentConverter(do_ocr=False, do_table_structure=True, device=MPS)` |
| `docling-mps-ocr` | `docling 2.159.2` + `rapidocr 3.10.1` | MIT | Apple Silicon MPS 版面 + RapidOCR CPU；`DocumentConverter(do_ocr=True, do_table_structure=True, device=MPS)` |

</details>

<details>
<summary>执行协议、跳过项与指标定义</summary>

- **分层隔离与公平披露：** Tier A 工具仅使用纯 CPU 规则/解析逻辑且零神经权重；Tier B 工具（`docling-mps`、`docling-mps-ocr`、`markitai-ocr-paddle`、`markitai-ocr-vision`）使用 GPU/ANE 神经版面模型或本地 OCR。由于 Markitai 内置打补丁的 `pdf-inspector 1.25.2` 分支及 38 个 `formats/pdf` 模块，每个数字分层均同场评测未打补丁的 crates.io `pdf-inspector-stock 1.25.2`。架构与边界详见[原生 PDF 文本、版面与页面 OCR](../pdf.md)及[本地图片 OCR](../ocr.md)。
- **跳过项与数据排除：** `opendataloader-pdf` 因宿主机未安装 JVM 而跳过；`OmniDocBench v1.5`（`aa1ee96d106d`）因其 HuggingFace 仓库仅提供 `1.1 GB` 的页面 PNG 且含 `0` 份 PDF 文件而不适用（改用 `READoc-100` 多页 MIT PDF 集）。
- **官方评分器与指标：**
  - `OpenDataLoader-200`（`200` 页）：官方评分器计算 `NID` / `NID-S`（阅读顺序归一化编辑距离）、`TEDS` / `TEDS-S`（表格树编辑距离相似度）、`Cell-F1`、`MHS`（Markdown 标题结构）与 `ODL Overall`。
  - `Upstage DP-Bench`（`200` 份共享 PDF，`55` 张参考表格）：官方评分器开启 `filter_by_gt_area=False`，输出 `DP NID`、`DP Tab-F1` 与 `DP TEDS(all)`。
  - `READoc-100`（`100` 份多页 PDF，`881` 页）：官方 GitHub + arXiv 多页参考文本评测 `NID`、`NID-S`、`BoW-F1`、`MHS` 与 `TEDS`（`n=1` 份含表文档），并抽取匹配 `READoc-20`（`138` 页）对比 `docling-mps`。
  - `olmOCR-Bench`（`1,403` 份 PDF，`8,413` 条单元断言）：官方评分器覆盖 7 个切分（`multi_column`、`headers_footers`、`table_tests`、`long_tiny_text`、`arxiv_math`、`old_scans`、`old_scans_math`）与 `1,394` 条断言的 `baseline` 切分（跨切分合并全部 `baseline` 类断言为 `1,403` 条），将含 LaTeX 定界符的候选文档送入 Playwright+KaTeX 校验（本次运行中评分器运行异常计为断言未通过）。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>Tier 1：运行仓库内 CI 回归门禁</summary>

Markitai 在 `crates/markitai-core/tests/pdf_structural_gate.rs` 内置了 8 项确定性合成 PDF 回归测试，全部由 `lopdf` 程序化生成，零第三方版权 PDF、零网络访问。覆盖框线/填空/单栏/单行/三线表保留、表格标题锚点不注入表头单元格、点状目录页免误判扫描件、深色横幅白字 / `/Separation` 专色 / Type 3 字体保留同时拦截真实白底白字/微缩/透明提示注入、图表标题与 25 词长句正文不误升 ATX 标题、单页边栏页码与来源印章保守剥离、嵌入 JPEG 单 `.jpg` 扩展名，以及交替 ABBA `N` 对 `2N` 线程 CPU 时间线性扩展门禁。

```sh
# 8 项合成 PDF 结构、安全与线性扩展 CI 门禁
cargo test -p markitai-core --locked pdf_structural_gate
```

</details>

<details>
<summary>Tier 2：外部公开数据集、锁定版本与 SHA-256 溯源摘要</summary>

第三方 PDF 语料与 AGPL-3.0 对照工具（`pymupdf4llm`）绝不提交至仓库。本地复现 Tier 2 时，在隔离的本地 `.venv` 中安装可选同类工具、拉取下表锁定的公开语料，并将 Markitai 原生 PDF 抽取器与官方评分器同场运行：

| 语料 | 上游公开来源 | 锁定版本 | 许可 | PDF / 页数 | 目录树 SHA-256（前缀） |
|---|---|---|---|---:|---|
| OpenDataLoader Bench | `github.com/opendataloader-project/opendataloader-bench` | `7af1d8f4d0c0` | Apache-2.0 | 200 / 200 | `fdd9ca03d19b` |
| Upstage DP-Bench *（共享 PDF）* | `huggingface.co/datasets/upstage/dp-bench` | `24702c61a2fb` | MIT | 200 / 200 | `fdd9ca03d19b` |
| `olmOCR-Bench`（`7` 切分） | `huggingface.co/datasets/allenai/olmOCR-bench`（`evaluator f7cfe4c22098`） | `54a96a6fb6a2` | ODC-BY-1.0 / Apache-2.0 | 1,403 / 1,403 | `7881c0e3e8fe` |
| `READoc-100`（`50` GH + `50` arXiv） | `huggingface.co/datasets/lazyc/READoc`（`youdotcom/readoc-*-pdfs`） | `782bf954e4d9` | MIT | 100 / 881 | `b60989704a3b` |

完整运行溯源摘要（`Darwin arm64`，`git_dirty=false`）：

```text
markitai_after_commit:      2c3189225ef63174afb982f6ef3cd84083f931f7
markitai_before_commit:     84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:      f4cd40f802eb21d63d598072807e3de8f7738203c0337f49d3d72cd1d761903d
markitai_before_binary:     98dca96a4b347e35f487f5aab8c3b3b4f06bf4cee29cc6a41706b83672ab0635
pdf_inspector_stock_binary: 4e61cdd7ad7edf2c9f2784f56488ac3523d088dd1102c2a06917c29a423c9904
cargo_lock_sha256:          b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
driver_main_sha256:         03ab6e29f9ecab8f9388222beb7f28dad8b1aa0bd1d67246566ae3f45b86aad1
corpus_manifest_sha256:     3755287e7504493497bbd6b6a32d9f64641bd96537c8e6e0b29d333b604554bc
stratified_subset_sha256:   cc0f9ce786780ef2ea5b696f210b5e776ddf2456e0e52e6541a2cce5e6c3b508
```

</details>
