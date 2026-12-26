---
pageClass: compact-tables
---

# HTML 抽取基准

Markitai 以纯 Rust 原生将已保存 HTML 转为 Markdown，不依赖浏览器、LLM 或 Python/Node 运行时。它优先完整保留长文、结尾、代码块与公式，即使偶尔会残留少量导航或相关链接噪音。

> `Darwin arm64` 单线程三轮交替的 `extract_html` 库调用热态耗时包含元数据打包，不含网络抓取、浏览器渲染与 CLI 启动。

## 先看结论 {#key-takeaways}

- **WebMainBench（`n=545`）正文保留率最高：** Markitai 保留 **96.3%** 参考正文与 `95.1%` 结尾内容，仅 `2.4%` 页面出现大幅漏抽（同类为 `9.5%–13.8%`）。
- **`1 ms` 级热态速度与最高技术内容保真：** 中位耗时 **1.00 ms/页**（`90.2 MiB/s`，`87.2 MiB` 峰值 RSS），且代码（`0.873`）与公式（`0.820`）相似度居 WebMainBench 首位。
- **新闻与博客场景存在明确的噪音取舍：** Markitai 在 AEB 精确率（**0.820** 对 Trafilatura、Readability 与 `dom-smoothie` 的 `0.902–0.904`）和 WCXB 噪音排除率（`0.858` 对 `0.923–0.924`）上落后于激进清洗器。

## 快速对比 {#at-a-glance}

<BenchmarkChart id="html-frontier" />

<a id="technical-content"></a><a id="webmainbench-545"></a>

### 正文保留率 {#body-coverage}

| 工具 | 正文保留 ↑ | 结尾保留 ↑ | 精确率 ↑ | 代码 ↑ | 公式 ↑ |
|---|---:|---:|---:|---:|---:|
| **Markitai** | **96.3%** | **95.1%** | 79.4% | **0.873** | **0.820** |
| Defuddle | 88.5% | 87.4% | 81.1% | 0.789 | 0.758 |
| `dom-smoothie` | 88.1% | 86.9% | 86.0% | 0.317 | 0.426 |
| Readability | 87.7% | 86.7% | **86.2%** | 0.295 | 0.524 |
| `rs-trafilatura` | 89.0% | 87.7% | 79.4% | 0.688 | 0.512 |
| Trafilatura | 89.7% | 87.7% | **86.2%** | 0.355 | 0.692 |
| Webxtract | 86.8% | 84.9% | 84.9% | 0.811 | 0.719 |

独立语料 WebMainBench 样本量：正文 `545`、结尾 `544`、代码 `91`、公式 `131`（采用默认 `readability-stock-linkedom` 与 Python `trafilatura-py`；定制 Turndown 规则可将 `readability-tuned-linkedom` 代码分提升至 `0.814`）。Markitai 的表格文本/布局相似度亦居首（`0.466` / `0.402`，`n=81`），但复杂 HTML 表格仍需复核。

<a id="all-latency-and-memory"></a>

### 速度与内存 {#latency-and-memory}

| 工具 | 中位耗时 ms ↓ | p95 ms ↓ | 吞吐 MiB/s ↑ | 峰值 RSS MiB ↓ |
|---|---:|---:|---:|---:|
| **Markitai** | **1.00** | **4.08** | **90.2** | 87.2 |
| Defuddle | 30.48 | 132.23 | 3.0 | 830.2 |
| `dom-smoothie` | 1.16 | 5.13 | 76.1 | **74.3** |
| Readability | 6.06 | 36.89 | 10.6 | 894.5 |
| `rs-trafilatura` | 6.18 | 27.29 | 13.3 | 316.4 |
| Trafilatura | 10.45 | 48.46 | 7.7 | 295.0 |
| Webxtract | 2.22 | 8.90 | 40.9 | 376.3 |

测自 WebMainBench（`n=545`；Defuddle 因 1 页报错仅计时 `544/545`）。在 WCXB（`n=511`）上，Markitai 中位耗时为 `1.09 ms`（`62.3 MiB/s`，`20.8 MiB` RSS）。CLI 并发、缓存与浏览器回退见[转换性能](./performance.md)。

<a id="metadata"></a>

### 相比基线的变化 {#before-vs-after}

<BenchmarkChart id="html-meta-delta" />

相比同场配对的 `v2.12.0`（`4e8ea104`），`v2.13.0`（`558ca3cf`）在全部 `1,672` 页上实现字节级一致（`0` 处正文与元数据差异），5 份主语料合计墙钟耗时由 `2,041.0 ms` 降至 `2,035.3 ms`（`0.997×`）。相比跨会话历史基线 `v2.11.0`（`afa7a161`‡），WCXB 元数据精确匹配提升 `+17.0` 至 `+27.2pp`，WebMainBench 语言标识由 `0.0%` 升至 `66.1%`，主语料报错由 `6` 降至 `4` 且无新增标题或代码/表格/公式丢失；取舍保持不变，严格无署名作者误报率由 `0.0%` 升至 `0.8%`（共识过滤 `2/256`；仅按 HTML 元数据过滤为 `2.1%`、`6/291`，同类为 `9.0%–16.8%` / `14.1%–25.8%`）。

## 该选哪款工具？ {#which-tool}

| 如果你需要 | 可考虑 |
|---|---|
| 长文、代码与数学公式 | **Markitai** |
| 更干净的新闻与博客正文 | Trafilatura 或 Readability |
| 更低的 Rust 工作进程内存 | `dom-smoothie` |
| 更高的 WCXB 元数据精确命中 | Webxtract（无署名作者误报更高） |

<a id="primary-benchmarks"></a><a id="wcxb-test"></a><a id="additional-suites"></a><a id="defuddle-250"></a><a id="readability-130"></a><a id="aeb-181"></a><a id="modern-diag"></a>

## 评测方法 {#methodology}

<details>
<summary>测量口径、公平性与数据集限制</summary>

- **执行环境。** 常驻热态库调用进程（`default-features=false`）、单线程、3 轮交替、预热 `30` 次、随机种子 `42`、单页超时 `30.0 s`、`TZ=UTC`、隔离 `HOME`/`MARKITAI_HOME`，运行于 `Darwin arm64`（`rustc 1.100.1`、Node `v26.15.1`、Python `3.13.18`）。常驻进程省去了单次拉起开销，相对单次 CLI 运行更利于 Node 与 Python 同类工具。
- **工具配置。** Rust：`markitai`（`558ca3cf`，同场配对 `v2.12.0` `4e8ea104`；跨会话 `v2.11.0` `afa7a161`‡）、`dom_smoothie 0.20.0` + `htmd 0.8.1`（`0` 次纯文本回退）、`rs-trafilatura 0.2.2`（`include_comments=false`，在 WMB/WCXB/Defuddle/Readability/AEB/`modern_diag` 上纯文本回退 `14/14/4/3/3/0` 次）。Node ESM：`webxtract 0.0.6`（`69222b91`）、`defuddle 0.19.13` + `linkedom 0.18.15`、`@mozilla/readability 0.6.0` + `turndown 7.2.5` + `gfm 1.0.2`（`stock-linkedom`、`stock-jsdom 26.1.0` 及开启 `keepClasses` 与定制代码/表格规则的 `tuned-linkedom`）。Python：`trafilatura 2.4.0`（`include_comments=True`）。
- **评分方式。** CJK 感知 NFKC 3-token 多重集精确率/召回率/F1；结尾召回覆盖末尾 20%（参考词元 `>=15`）；报错计 `0.0` 分且失败轮次不计入耗时。代码与公式使用带状编辑相似度，`Tbl-Cell`/`Tbl-Struct` 分别度量单元格词元 F1 与 `(row, col)` 布局对齐。
- **独立参考集。** WebMainBench（`545` 页，Apache-2.0 标注）由人工与 LLM 整理参考 Markdown，独立于所有受测工具。
- **WCXB 开发期暴露。** `v2.11.0` 之后的工程迭代查看过 `wcxb_test` 失败聚类，因此 `558ca3cf` 与 `v2.12.0` 均属开发期间查看过测试样本（`v2.11.0` 基线早于该过程）。WCXB（`CC-BY-4.0`）与 `rs-trafilatura` 同作者，且 `504/511` 份参考带有 `rs-trafilatura-draft` 标记。
- **空参考页。** 6 页空白壳页面不计入 `505` 页 WCXB 正文宏均：Markitai `1/6` 干净留空、`3/6` 报错（`0` 分）、`2/6` 非空输出（对比 `defuddle` `3/6` 干净留空、`trafilatura-py`/`webxtract`/`readability-*` `2/6`、`rs-trafilatura`/`dom-smoothie` `0/6`）。
- **噪音取舍。** Markitai 在 AEB 精确率（`0.820` 对 `0.902–0.904`）与 WCXB 噪音排除率（`0.858` 对 `0.923–0.924`）上低于最强的独立清洗工具。
- **无署名作者误报。** 在 `323` 篇无作者参考的 WCXB 页面中，`67` 篇带有显式 HTML 作者元数据（`32`）或 `>=3` 个工具家族共识（`66`），余下 `256` 篇为严格无署名页（Markitai `0.0% → 0.8%`，`2/256`，同类 `9.0%–16.8%`）。仅按 HTML 元数据过滤（`n=291`）时为 `2.1%`（`6/291`，同类 `14.1%–25.8%`）。
- **Defuddle 套件。** `defuddle_250` 采用工具自身生成的参考答案（独立排名中排除 Defuddle）；Webxtract 开发期亦在其中迭代。Markitai S3-F1 `0.942 → 0.948`、代码 `0.905 → 0.954`、公式 `0.843 → 0.899`。
- **Readability 套件。** `readability_130` 采用工具自身生成的参考答案；`dom-smoothie` 为其 Rust 移植，Webxtract v10.4 训练集包含其中 `71/130` 页。Markitai S3-F1 `0.893 → 0.896`，语言匹配 `0.0% → 95.9%`。
- **AEB 套件。** `aeb_181` 全量 `181/181` 篇落入 Webxtract v10.4 训练集；Markitai S3-F1 `0.874 → 0.887`（`S3-R 0.988`）。
- **诊断切片。** `modern_diag` 复用 `50` 篇主语料页面并加入 `5` 篇合成挑战页（质量 `n=50`、计时 `n=55`，所有工具在挑战页均 `5/5` 返回精简输出），不可计作第六份独立语料。
- **回归汇总。** 相比同场配对的 `v2.12.0`（`4e8ea104`），全部 `1,672` 页零质量/元数据差异且零新增报错；`readability_130`（`1.01 → 1.05 ms`，配对 `+0.009 ms`，位于 `±0.06 ms` 轮间波动内）与 `modern_diag`（`1.05 → 1.16 ms`，配对 `+0.024 ms`，位于 `±0.20 ms` 轮间波动内）的边际 p50 变化处于轮间抖动范围内，WCXB 配对中位耗时则改善 `-0.031 ms`。相比跨会话历史基线 `v2.11.0`（`afa7a161`‡），既有 2 篇单页召回下降 `>=5pp`（`webmainbench_545` `3d05a75c` 公式页 `-0.095` 与 `readability_130` `social-buttons` `-0.194`）保持不变。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>CI 门禁、数据集版本与 SHA-256 校验值</summary>

运行仓库内三套确定性 CI 回归测试（详见 [HTML 回归门禁](../html.md#html-regression-gates)）：

```sh
cargo test -p markitai-core --locked html_turndown_conformance
cargo test -p markitai-core --locked html_structural_gate
cargo test -p markitai-core --release --locked html_perf_stress
```

| 语料 | 上游来源 | 固定版本 | 归一化 SHA-256 前缀 |
|---|---|---|---|
| `webmainbench_545` | `huggingface.co/datasets/opendatalab/WebMainBench` | `5da0972e9b58` | `e82c1a9e35a89357` |
| `wcxb_test` | `github.com/Murrough-Foley/web-content-extraction-benchmark` | `c039d5ee9f5a` | `5caa5c5cbf6f6222` |
| `defuddle_250` | `github.com/kepano/defuddle`（`tests/fixtures/`） | `aabdc3156a69` | `8f825697b7509f99` |
| `readability_130` | `github.com/mozilla/readability`（`test/test-pages/`） | `ab4027a8b376` | `c5a579c71108e85a` |
| `aeb_181` | `github.com/scrapinghub/article-extraction-benchmark` | `4a3bc979f76c` | `c70dfd16c3bd6b1f` |

```text
markitai_after_commit:  558ca3cf6934e6b080ac0034694d31bdd97cd916
markitai_before_commit: 4e8ea104f01350c7a6bb4c23b87a9f9ab6a357e5
markitai_after_driver:  883d0614724c5281515d4125f3ca11bae5163bd0c40b071b05813809275cde8f
markitai_before_driver: ada8608372732f69e6ea9c604854f058f8976969ab35d675b68bd0f4a0a9cdb8
cargo_lock_sha256:      d8c6f1c682514281aefaf9892de921af182b8c201db201cd393cec59ab1ebacb
scorer_sha256:          36b08d406cfac5bf9b1ca1d14c7df6836d4f68ff56bc3b3bc2c1eb95bff8efac
corpus_manifest_sha256: 265b9060e47a8ca0a47b1fc29039ae635020ba9fe3e420a5dacb0c2e029c661a
```

</details>
