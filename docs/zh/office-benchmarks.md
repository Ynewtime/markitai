---
pageClass: compact-tables
---

# Office 文档转换基准

Markitai 以纯 Rust 原生转换 9 种 Office、OpenDocument 与 RTF 格式（`DOCX`、`PPTX`、`XLSX`、`ODT`、`ODS`、`ODP`、`RTF` 及旧版 `DOC`、`XLS`），无需 Python、Node 或 LibreOffice 运行时。它优先输出 Excel 显示格式数值、显式隐藏内容警告与低延迟原生启动，而非原始 IEEE-754 浮点数转储。

> 基准驱动冷启动测自专用纯库驱动 `markitai-office-bench`（`default-features=false`，`Darwin arm64`）；完整打包 CLI 启动不在本次冷启动口径内。

## 先看结论 {#key-takeaways}

- **9 种格式 `263` 份文档零报错：** 唯一在标准套件（`76`）、`SpreadsheetBench V2`（`60`）与 `jgm/pandoc` 压力套件（`127`）上实现 `0` 报错、`0` 崩溃的工具；`anydoc-stock` 与 `kreuzberg` 在 `3/3` 旧版 `.doc` 均失败，`kreuzberg` 在 DOCX 报错 `1/82`。
- **`6.0–9.1 ms` 基准驱动冷启动（`11–15 MiB` 峰值 RSS）：** 原生 Rust 驱动比 `kreuzberg` 快 `5.7×–8.4×`，比 `markitdown` 快 `45×–48×`，比 `docling`（`1,307–1,340 ms`）快 `144×–183×`。
- **显示精度舍入与原始浮点数的取舍：** Excel 显示格式使 Markitai 原始 `SpreadsheetBench V2` F1（**0.642**）低于 `kreuzberg`（`0.819`），但缓存工作簿文本召回达 `1.0000`，一对一匹配召回率达 `0.9856`（`n=29`）。

## 快速对比 {#at-a-glance}

<a id="real-world-stress"></a><a id="pandoc-torture"></a>

<BenchmarkChart id="office-docx-quality" />

### 电子表格保真度 {#spreadsheetbench-v2}

| 工具 | 原始 F1 ↑ | 工作表完整 ↑ | 文本召回 ↑ | 数值出现率 ↑ | 1:1 召回 ↑ | 公式保留 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Markitai** | 0.642 | **1.000** | **1.0000** | 0.9862 | 0.9856 | **0.613** |
| `anydoc-stock` | 0.678 | 0.583 | 0.9176 | 0.9858 | 0.9856 | 0.000 |
| `kreuzberg` | **0.819** | **1.000** | **1.0000** | **1.0000** | **1.0000** | 0.000 |
| `markitdown` | 0.436 | **1.000** | 0.9894 | 0.9998 | 0.9998 | 0.000 |
| `docling` | 0.649 | 0.255 | 0.9150 | 0.9962 | 0.9962 | 0.000 |

`SpreadsheetBench V2` 样本量：原始 F1 与工作表完整度覆盖全部 `60` 份工作簿，文本召回覆盖 `53` 份纯缓存工作簿，两项数值指标覆盖 `29` 份纯缓存数值工作簿，公式保留覆盖 `7` 份缺失 `<v>` 的未求值公式工作簿。因 `openpyxl(data_only=True)` 导出原始 IEEE-754 浮点数，显示精度舍入会压低 Markitai 相对 `kreuzberg`（`0.819`）的原始词元 F1，而 Markitai 是唯一保留 `=FORMULA` 公式文本的工具。

<a id="cold-and-anydoc-delta"></a>

### 速度与内存 {#latency-and-memory}

<BenchmarkChart id="office-cold-start" />

库调用热态耗时中位数在标准套件为 `0.09–1.54 ms`，在 `SpreadsheetBench V2` 为 `0.65 ms`（`p95 43.2 ms`），工作进程峰值 RSS `110.7 MiB`（对比 `kreuzberg` `1.64 ms` / `p95 33.3 ms` / `118.8 MiB` 与 `docling` `9.30 ms` / `p95 575.9 ms` / `585.8 MiB`）；另见[转换性能](./performance.md)。

<a id="canonical-overview"></a><a id="canonical-suite"></a>

### 相比基线的变化 {#before-vs-after}

<BenchmarkChart id="office-meta-delta" />

在全部 `9` 种标准格式（`76` 份样本）上，Markitai 在 `DOCX`/`ODT`/`ODP`/`RTF`/`DOC`/`XLS` 均达 `1.000` S3-F1，`ODS` 为 `0.892`，OOXML/ODF/RTF 标题与作者元数据精确命中 `70/70`（`100.0%`），Excel 单元格超链接召回 `1.000`（同类均为 `0.000`）；`anydoc-stock` 因省略幻灯片批注、单工作表标题与超链接，在标准 `PPTX`（`0.939` 对 `0.925`）与 `XLSX`（`0.940` 对 `0.924`）上原始 S3-F1 略高。相比同场配对的 `v2.12.0`（`4e8ea104`），`v2.13.0`（`558ca3cf`）在全部 `263` 份文档上实现 `0` 差异，配对单文档中位耗时比为 `0.995×`（全集热态总耗时 `617.86 → 619.22 ms`）。

## 该选哪款工具？ {#which-tool}

| 如果你需要 | 可考虑 |
|---|---|
| 9 格式覆盖与 Excel 显示格式数值 | **Markitai** |
| 电子表格原始 IEEE-754 浮点数 | `kreuzberg` |
| Pandoc 风格出版级 AST | Pandoc |
| 默认丢弃隐藏幻灯片与隐藏工作表 | Docling |

<a id="full-results"></a><a id="hidden-content-policy"></a>

## 评测方法 {#methodology}

<details>
<summary>测量口径、公平性与数据集限制</summary>

- **执行环境。** 单次交替常驻热态进程（`WARM_ROUNDS=3`、`Darwin arm64`、`TZ=UTC`、隔离 `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`）加独立 5 轮进程拉起到退出冷启动实测（`COLD_ROUNDS=5`）。常驻工作进程峰值 RSS 与单文件冷启动 RSS 分开统计。
- **驱动口径。** Markitai 冷启动调用纯库驱动 `markitai-office-bench`（`default-features=false`），未覆盖完整打包 `markitai` CLI。
- **共享引擎。** PPTX 由原生 PresentationML 读取器 `formats/office.rs` 处理；其余 8 种格式内嵌带补丁的 `anydoc 0.2.4` 配合定制渲染（`formats/native.rs`）、OLE2 修复（`compound.rs`）与元数据读取（`formats/office_meta.rs`），同场对比未打补丁的 crates.io `anydoc-stock 0.2.4`。见[已实现读取器](../formats.md#implemented-readers)。
- **标准套件。** `76` 份程序化样本涵盖 `16 DOCX`、`14 PPTX`、`14 XLSX`、`8 ODT`、`6 ODS`、`6 ODP`、`6 RTF`、`3 DOC`、`3 XLS`；元数据评测覆盖 `70` 份 OOXML/ODF/RTF 文档。
- **与原版对比。** 省略单工作表标题（`Sec-Comp 0.214` 对 `1.000`）、超链接（`0.000` 对 `1.000`）与幻灯片批注可减少原始分词偏差，因此 `anydoc-stock` 在标准 `PPTX`（`0.939` 对 `0.925`）、`XLSX`（`0.940` 对 `0.924`）及 `SpreadsheetBench V2`（`0.678` 对 `0.642`）原始 S3-F1 略高。
- **电子表格参考答案。** `openpyxl(data_only=True)` 输出原始 IEEE-754 浮点数并按每表 `400 × 40` 单元格截断；`13/60` 工作簿超过 `400` 行而转换器输出完整工作表。
- **数值匹配。** 在 `n=29` 份纯缓存数值工作簿上，容错数值出现率允许跨文档复用同一数值词元，而一对一匹配召回率（Markitai 与 `anydoc-stock` 同为 `0.9856`）禁止复用；二者均不验证单元格坐标严格对齐。
- **公式切分。** 区分 `53` 份纯缓存工作簿（Markitai S3-F1 `0.668`）与 `7` 份缺失 `<v>` 的公式工作簿（Markitai 以 `0.613` 保留 `=FORMULA` 文本，同类 `0.000`，代价是该子集原始值 F1 为 `0.443`）。
- **Pandoc 参考上限。** `82` 份 DOCX 与 `45` 份 ODT 参考 Markdown 均由 Pandoc 黄金 `.native` AST 生成（Markitai ODT `0.916` 对比 `kreuzberg` `0.872`）；`pandoc*`（`0.981`/`0.982`）仅作参考上限，不计入独立排名。
- **Pandoc 运行与许可。** 仅限本地 GPL-2.0+ 对照；因 `pypandoc-binary 1.17` 附带 x86_64 macOS 二进制，评测将 `PYPANDOC_PANDOC` 指向官方 arm64 `pandoc 3.15`。
- **旧版 DOC 样本。** macOS `textutil` 导出 `canon_doc_02_textedit_table_links.doc` 时移除了 `<a href>` URL 字节（`Link-R = 0.000` 源于导出器）；真实 Word 97 `HYPERLINK` 域与 `Data` 流超链接由 `vendor/anydoc` 单元测试覆盖。
- **隐藏内容策略。** Markitai 跳过 Word `w:vanish`、ODT 隐藏文本与 `tracked_del`，保留 `tracked_ins`，对隐藏幻灯片、批注与非缓存隐藏工作表/行发出警告后保留，并对已确认的 `veryHidden` 插件 XML 缓存（`__FDSCACHE__`、`XLinkMeta`）告警跳过。
- **指标与回退。** 采用 CJK 感知 NFKC 3-shingle F1（`S3-F1`）、工作表完整度（`Sec-Comp`）、文本词召回与归一化精确元数据；相比同场配对的 `v2.12.0`（`4e8ea104`），`v2.13.0`（`558ca3cf`）实现 `0/263` 输出差异与 `0.995×` 配对单文档中位耗时（热态总耗时 `617.86 → 619.22 ms`；驱动冷启动 p50：DOCX `8.35 → 9.08 ms`、PPTX `6.76 → 7.16 ms`、XLSX `7.57 → 7.46 ms`、ODT `7.06 → 6.22 ms`、RTF `6.05 → 5.98 ms`）。上图中历史 `84fdad67` 对比为跨会话历史基线（`‡`）。
- **工具版本。** Rust（`rustc 1.100.1`）：`markitai`（`558ca3cf`，同场配对 `v2.12.0` `4e8ea104`；跨会话 `84fdad67`‡）、`anydoc-stock 0.2.4`。Python（`3.13.18`）/ Haskell：`kreuzberg 4.10.4`、`markitdown 0.1.10`、`docling 2.159.2`、`mammoth 1.13.1` + `markdownify 1.2.4`、`pypandoc-binary 1.17` + `pandoc 3.15`。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>CI 门禁、数据集版本与 SHA-256 校验值</summary>

```sh
cargo test -p markitai-core --locked office_structural_gate
```

| 语料 | 来源 | 固定版本 | 许可 | 清单/参考 SHA-256 前缀 |
|---|---|---|---|---|
| 标准往返套件（`n=76`） | 程序化合成生成器（9 格式） | 评测内置 | CC0-1.0 | `49c80cbb3bd6f17c`（参考） |
| `SpreadsheetBench V2`（`n=60`） | `github.com/KAKA22/SpreadsheetBench-v2`（种子 `20260401`） | `639f0bb8ddcc` | MIT | `17147ef9578cd57c`（压缩包） |
| `jgm/pandoc` 压力套件（`n=127`） | `github.com/jgm/pandoc`（`82` DOCX + `45` ODT） | `94dc4a9f4f27` | GPL-2.0+（仅本地） | `66b00bb2cb21c7c1`（参考） |

```text
markitai_after_commit:   558ca3cf6934e6b080ac0034694d31bdd97cd916
markitai_before_commit:  4e8ea104f01350c7a6bb4c23b87a9f9ab6a357e5
markitai_after_binary:   be8d2736e2c6de067c057dbba2a6652c18d19b9e53616133496f51e4f4c8c083
markitai_before_binary:  67ce1e940390d1e3afb26560f3c30857fda26ca7f3fef74b462b35071326edc6
anydoc_stock_binary:     07bc1a15ad30671ea3493bef9e92dac21647d6f66c8782fa07bd19b62f30235d
cargo_lock_sha256:       d8c6f1c682514281aefaf9892de921af182b8c201db201cd393cec59ab1ebacb
scorer_binary_sha256:    ef028b6550d95f3956f631e30279904ebf871f57e68de649bf239e2b08bf7d65
corpus_manifest_sha256:  a6886bb1b3560a22bb6d1f1b649307aa18dc7ba817b2f7e95713ceabffc72d10
```

</details>
