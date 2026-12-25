---
pageClass: compact-tables
---

# PDF 抽取基准

Markitai 在单一 Rust 二进制中将数字原生 PDF 的高速纯 CPU 抽取与扫描件可选本地 OCR（`qppocr` 或 macOS Vision）分开处理。纯 CPU 路径兼具高吞吐与稳健的表格/标题恢复，而 GPU 神经网络版面栈以更高体积与耗时换取更高的版面准确度。

> Tier A 测量无神经网络权重的纯 CPU 抽取，覆盖 `1,703` 份唯一 PDF（`2,484` 页，`Darwin arm64`）；Tier B 涵盖神经版面与本地 OCR，下方逐一标注设备与匹配子集。

## 先看结论 {#key-takeaways}

- **数字文档纯 CPU 准确度居首：** `markitai-native` 在 `OpenDataLoader-200` 获 **0.870**（TEDS `0.820`，DP Tab-F1 `0.874`），在完整 `olmOCR-1403` 获 **38.3%** 总分（数字 `39.4%`），均领先 `pymupdf4llm`（`0.863`、`36.6%`）且平均速度快 `15.5×–18.5×`。
- **多页文档高吞吐：** 在 `READoc-100`（`881` 页）上，`markitai-native` 达 **378.9 页/秒**（p50 `1.26 ms/页`），较 `pymupdf4llm` 快 `32.9×`，在匹配 `READoc-20`（`138` 页）上较 `docling-mps` 快 `13.9×`。
- **神经版面与扫描公式边界：** Tier B GPU `docling-mps` 在版面准确度上领先（ODL-200 `0.887`、匹配 Digital-200 `59.4%`、`old_scans` `25.5%`），所有纯文本本地 OCR 在 `old_scans_math` 上均为 **0/458**。

## 快速对比 {#at-a-glance}

<a id="stratum-1-full"></a>

### 数字文档的表格与标题 {#stratum-1-hero}

<BenchmarkChart id="pdf-odl-frontier" />

`OpenDataLoader-200` 与 `Upstage DP-Bench` 共用 `200` 份字节级相同的 PDF 与各自独立的参考标注；`docling-mps` 采用约 `1.32 GiB` GPU 神经栈，冷启动约 `5.87 s`。

| 工具 | 分层/设备 | TEDS ↑ | MHS ↑ | DP Tab-F1 ↑ | 峰值 RSS MiB ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-native`** | Tier A · CPU NEON | 0.820 | 0.783 | 0.874 | 337 |
| `pdf-inspector-stock` | Tier A · CPU NEON | 0.800 | 0.777 | 0.864 | **175** |
| `pymupdf4llm` | Tier A · CPU | 0.773 | 0.779 | 0.857 | 794 |
| **`markitai-ocr-paddle`** | Tier B · Metal GPU | 0.840 | 0.770 | 0.864 | 957 |
| `docling-mps` | Tier B · MPS GPU | **0.884** | **0.834** | **0.897** | 1,277 |

<a id="stratum-2-full"></a>

### 多页文档吞吐量 {#stratum-2-hero}

<BenchmarkChart id="pdf-readoc-speed" />

`READoc-100` 共 `100` 份文档（`881` 页），其中仅 `1` 份参考文档具备 TEDS 评分表格（`n=1`，`markitai-native` 得 `0.227`）。与 `docling-mps` 的 `13.9×` 速度比严格取自匹配 `READoc-20`（`138` 页：`0.0046` 对 `0.0643 s/pg`）。

<a id="stratum-3-full"></a>

### 完整测试与匹配子集 {#stratum-3-hero}

<BenchmarkChart id="pdf-olmocr-cpu" />

完整纯 CPU 评测覆盖 `1,403` 份 PDF（`8,413` 条断言）；与 `docling-mps` 的 `51.5×` 速度比取自匹配 `Digital-200`（`40 × 5`，`0.0065` 对 `0.3359 s/pg`）。数字 `arxiv_math` 除 `liteparse`（完整 `64.4%` / Digital-200 `60.4%`）外其余工具均为 `0.0%`。

<a id="stratum-4-full"></a>

### 扫描件、启动与磁盘占用 {#stratum-4-hero}

| 引擎 | 设备 | 通过数（526）↑ | 冷启动 ms ↓ | 98 页 s/pg ↓ | 134 页 s/pg ↓ | 磁盘 MiB ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | Metal GPU | 113 (21.5%) | **328** | **0.339** | **0.272** | 41.7 + 43.1 |
| **`markitai-ocr-paddle`** | NEON CPU | 113 (21.5%) | 515 | 0.961 | 0.783 | 41.7 + 43.1 |
| **`markitai-ocr-vision`** | Vision ANE/GPU 辅助进程 | 113 (21.5%) | 24,829\* | 0.719 | 0.606 | **41.7 + 0** |
| `docling-mps-ocr` | MPS + RapidOCR CPU | **134 (25.5%)** | 4,964 | 2.026 | 1.765 | 849.3 + 505.5 |

\*Vision 首次新鲜 CDHash E5RT 编译冷启动（已缓存编译结果的冷启动 `564 ms`）。全流程 RSS 为 `3,384`（Metal）、`3,211`（CPU）、`2,705†`（Vision 协调进程）与 `7,579 MiB`（`docling-mps-ocr`）。数字首文档（`01030000000001.pdf`）冷启动：`markitai-native` `19.4 ms`（`41.7 MiB`）对比 `pymupdf4llm` `501.4 ms`（`190.1 MiB`）与 `docling-mps` `5,869 ms`（`1,354.7 MiB`）；磁盘按 `MiB = 1,048,576 B` 计且不含基础 Python/Node 运行时。

在 `old_scans`（`98` 页）与合并扫描集（`134` 页）上，Markitai OCR 分别比 `docling-mps-ocr` 快 `2.8×–6.0×` 与 `2.9×–6.5×`，但独立印刷体本地 OCR 受限于约 `12–22%` 的手写草书上限且 `old_scans_math` 均得 `0/458`；草书手稿与扫描公式请用 `--ocr --llm`。另见[图片与本地 OCR 基准](./ocr-benchmarks.md)与[转换性能](./performance.md)。

<a id="before-vs-after"></a>

相比 `84fdad67` 基线，`markitai-native` 将 ODL 综合分由 `0.850` 提至 `0.870`、TEDS 由 `0.744` 提至 `0.820`、DP Tab-F1 由 `0.835` 提至 `0.874`、`olmOCR-1403` 由 `36.2%` 提至 `38.3%`（`headers_footers` `+8.9pp`）、`READoc` BoW-F1 由 `0.860` 提至 `0.906`，同时 ODL `pdf_sanitize` 警告由 `37` 降至 `3`、隐藏文本误触发 OCR 页由 `15` 降至 `0`、双 `.jpg.jpg` 路径由 `46` 降至 `0`。

## 该选哪款工具？ {#which-tool}

| 如果你需要 | 可考虑 |
|---|---|
| 高吞吐数字 PDF 抽取 | **Markitai native** |
| 混合 PDF 离线本地 OCR | **Markitai Paddle 或 Vision** |
| 更高神经版面与表格准确度 | `docling-mps` |
| 多页文档原始阅读顺序 | `kreuzberg` |

<a id="full-results"></a>

## 评测方法 {#methodology}

<details>
<summary>测量口径、公平性与数据集限制</summary>

- **执行环境。** `Darwin arm64`（18 核、`TZ=UTC`、隔离 `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH`）单次交替会话，`rustc 1.100.1`、Python `3.13`、Node.js；`cache=off`、`llm=false`；ODL Tier A 跑 `3` 轮（Tier B `1` 轮），READoc-100 跑 `2` 轮，olmOCR-1403 跑 `1–2` 轮。架构见 [PDF 文档架构](../pdf.md)。
- **共享引擎披露。** Markitai 内嵌带补丁的 `pdf-inspector 1.25.2` 与 38 个 `formats/pdf` Rust 模块；同场对比未打补丁的 crates.io `pdf-inspector-stock 1.25.2`（原版在 ODL NID `0.911` 对 `0.908`、Cell-F1 `0.805` 对 `0.786`、READoc MHS `0.526` 对 `0.485` 与 `headers_footers` `62.1%` 对 `58.2%` 上保持小幅领先）。
- **许可边界。** `pymupdf4llm` 为本地隔离的 `AGPL-3.0` 对照工具；Markitai（`LicenseRef-MITNC-1.0`）不打包任何 AGPL/GPL 依赖。
- **分层定义。** Tier A 仅限无神经权重的纯 CPU 抽取；Tier B 含神经版面与本地 OCR（含纯 CPU 运行的 `qppocr` OCR）。
- **工具版本。** Rust：`markitai`（`a26c00f4`、`84fdad67`）、`pdf-inspector 1.25.2`。Python：`pymupdf4llm 2.3`（`PyMuPDF 2.3`）、`kreuzberg 4.10.4`、`markitdown 0.1.10`、`pdfplumber 0.11.11`、`pypdf 7.4.2`、`docling 2.159.2`、`torch 2.16.0`、`rapidocr 3.10.1`。Node：`@llamaindex/liteparse 2.26.0`。
- **ODL 与 DP-Bench。** 共用 `200` 份 PDF（`55` 张 DP 参考表，`filter_by_gt_area=False`），度量阅读顺序 NID、表格树编辑 TEDS、标题层次 MHS 与 DP Tab-F1。
- **READoc。** `50` 份 GitHub（`332` 页）+ `50` 份 arXiv（`549` 页）共 `881` 页；匹配 `READoc-20` 为 `10 + 10` 份（`138` 页）；全集仅 `1` 份文档可测 TEDS（`n=1`）。
- **olmOCR。** 区分 8 桶总分、5 切分数字宏均、`1,394` 条断言的 `baseline` 切分（`96.2%`，`1,341/1,394`）、全集 `1,403` 条 baseline 类型断言（`96.0%`）及匹配 `Digital-200`（`40 × 5`）。
- **公式评分器。** 带 LaTeX 定界符的候选文档（`liteparse` `520` 份、`markitai-native` `38` 份）经 Playwright+KaTeX 渲染校验，`v2.12.0`（`a26c00f4`）运行全程 `0` 异常。
- **匹配子集计时。** 子集均值严格按匹配 `per_doc` 条目重算；Tier A CPU RSS 来自完整套件常驻进程。
- **扫描切分。** `old_scans`（`98` 页）与 `old_scans_math`（`36` 页）分开报告（`98p` 与 `134p`），因公式扫描页耗时更低会拉低合并均值。
- **Vision 口径。** 通过复制新文件名与新鲜 ad-hoc `codesign` 生成全新 CDHash 实测 E5RT 编译（`24,829 ms` 真实冷启动对比 `564 ms` 已缓存）；`†`Vision RSS 为协调进程 `RUSAGE_SELF`，不含可终止辅助子进程。
- **基线说明。** 历史 `markitai-ocr-vision` `baseline-84fdad67` 对比仍属跨会话历史基线（`‡`，未在 `a26c00f4` 同场重跑）。
- **隐藏文本清理。** 评测采用 `security.pdf_sanitize=warn`。PDF 可见性缺乏全量真值标注，余下 ODL 警告包含未决软遮罩/混合模式及已确认隐藏文本，警告数下降本身不能证明准确度。
- **未测项说明。** `opendataloader-pdf` 因宿主机无 JVM 跳过；`OmniDocBench v1.5` 仅分发页面 PNG 未含 PDF。
- **回退项。** ODL 热态 p50 增加 `+0.09 ms`（`2.45 → 2.54 ms/pg`），READoc 增加 `+0.02 ms`（`1.24 → 1.26 ms/pg`）；`olmOCR multi_column` 略降 `-0.1pp`（`57.4% → 57.2%`），`01030000000107.pdf` NID 由 `0.438` 降至 `0.407`。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>CI 门禁、数据集版本与 SHA-256 校验值</summary>

```sh
cargo test -p markitai-core --locked pdf_structural_gate
```

| 语料 | 上游来源 | 固定版本 | 许可 | PDF/页数 | 目录树 SHA-256 前缀 |
|---|---|---|---|---:|---|
| OpenDataLoader Bench | `github.com/opendataloader-project/opendataloader-bench` | `7af1d8f4d0c0` | Apache-2.0 | 200/200 | `fdd9ca03d19b` |
| Upstage DP-Bench | `huggingface.co/datasets/upstage/dp-bench` | `24702c61a2fb` | MIT | 200/200 | `fdd9ca03d19b` |
| `olmOCR-Bench` | `huggingface.co/datasets/allenai/olmOCR-bench`（`f7cfe4c22098`） | `54a96a6fb6a2` | ODC-BY-1.0 / Apache-2.0 | 1,403/1,403 | `7881c0e3e8fe` |
| `READoc-100` | `huggingface.co/datasets/lazyc/READoc` | `782bf954e4d9` | MIT | 100/881 | `b60989704a3b` |

```text
markitai_after_commit:      a26c00f4baf2acc4bc6522405bed1cdb563d7df7
markitai_before_commit:     84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:      8647a9cfb0d65cc32605c742767cdbf723988a78626d58ce266e08f4704f25a1
markitai_before_binary:     98dca96a4b347e35f487f5aab8c3b3b4f06bf4cee29cc6a41706b83672ab0635
pdf_inspector_stock_binary: 4e61cdd7ad7edf2c9f2784f56488ac3523d088dd1102c2a06917c29a423c9904
cargo_lock_sha256:          7fc57a9facb8bc3ce3e5743c73bc0d9c8cf9bc9f8dd1a3beaaf1102d47196ef2
driver_main_sha256:         03ab6e29f9ecab8f9388222beb7f28dad8b1aa0bd1d67246566ae3f45b86aad1
corpus_manifest_sha256:     3755287e7504493497bbd6b6a32d9f64641bd96537c8e6e0b29d333b604554bc
stratified_subset_sha256:   cc0f9ce786780ef2ea5b696f210b5e776ddf2456e0e52e6541a2cce5e6c3b508
```

</details>
