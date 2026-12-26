---
pageClass: compact-tables
---

# 其他格式基准

Markitai 以纯 Rust 原生转换 EPUB、电子邮件（`.eml` 与 `.msg`）、Apple `.numbers`、轻量标记（`RST`、`Org`、`TeX`）与结构化数据（`CSV`/`TSV`、`IPYNB`、`JSON`、`XML`、`TXT`）。它注重确定的亚毫秒级速度与严格的输入输出边界，将完整宏展开与出版级 AST 留给专用生态。

> 原生库热态实测（`Darwin arm64`，`rounds=3`）覆盖 `13` 种扩展名共 `317` 份样本；Apple 格式仅支持 `.numbers` 电子表格。

## 先看结论 {#key-takeaways}

- **EPUB 有效集全通过与书脊顺序居首：** Markitai 通过 **42/42** 有效 EPUB（书脊 NID `0.9694`、S3-F1 `0.9300`、OPF 元数据 `0.9940`），总耗时 `90.4 ms`（快 `pypandoc` `34×`、快 `markitdown` `9.5×`）。
- **Apple `.numbers` 高速解码与一项已知边界：** Markitai 通过 **92/93** 有效工作簿（`4/4` 目录包、`52/52` 合并跨度），总耗时快 `numbers-parser` `15.7×`（`135.5` 对 `2,132.3 ms`）且峰值 RSS 低 `3.0×`，仅 `1` 份未支持 IWA 块样本（`issue-32.numbers`）。
- **邮件与结构化数据输出内容检查全通过：** Markitai 通过 `12/12` 合成 `.eml`、`9/9` 有效 `.msg`、`6/6` 标记金丝雀检查与 **5/5** JSON/XML 负例拒绝（p50 `0.027–0.116 ms`），校验范围限于渲染输出而非系统调用追踪。

## 快速对比 {#at-a-glance}

<a id="epub-results"></a>

<BenchmarkChart id="format-epub-numbers" />

<a id="hero-numbers"></a><a id="numbers-results"></a>

Apple `.numbers` 支持 ZIP 归档与目录包，`.pages` 与 `.key` 不支持；参考答案由 `numbers-parser` 自身生成（`134,442` 单元格精确匹配 `0.9464` / 数值等价 `0.9963`；见 [Numbers 支持范围](../numbers.md#scope-and-value-formatting)）。当前覆盖 `92/93` 有效、`12/14` 负例拒绝，可解码两份旧版样本（`pre-bnc.numbers`、`issue-17.numbers`），另有 `1` 份有效样本因未支持 IWA 块报错（`issue-32.numbers`）。

<a id="email-results"></a>

### 电子邮件 {#hero-epub-email}

| 格式/工具 | 邮件头 ↑ | 正文 ↑ | CID 绑定 ↑ | 输出干净 ↑ | p50 ms ↓ |
|---|---:|---:|---:|---:|---:|
| EML · **Markitai** | **1.0000** | **1.0000** | **2/2** | **12/12** | **0.042** |
| EML · `stdlib-email-html2text` | **1.0000** | 0.9583 | 1/2 | 10/12 | 0.361 |
| MSG · **Markitai** | **1.0000** | **1.0000** | **2/2** | **9/9** | **0.116** |
| MSG · `extract-msg` | 0.3448 | 0.6667 | 0/2 | 8/9 | 1.232 |
| MSG · `markitdown` | 0.8966 | 0.2593 | 0/2 | 8/9 | 1.773 |

合成检查覆盖 `12` 份 `.eml` 与 `9` 份有效 `.msg`（另含 `1` 份负例 `.msg`：Markitai 与 `extract-msg` `1/1`，`markitdown` `0/1`）；`.eml` p50 覆盖全部 `92` 份邮件（快于 stdlib `8.6×`）。在 `80` 封 SpamAssassin `easy_ham` 邮件上，Markitai 对 stdlib 参考的 S3-F1 为 `0.9586`。

<a id="markup-structured-results"></a>

### 标记与结构化数据 {#hero-markup-structured}

| 格式 | 样本数 | 主要指标 | 输出/负例检查 | p50 ms ↓ |
|---|---:|---|---|---:|
| `RST` | 6 | `0.8915` S3-F1 | `2/2` 本地包含金丝雀无泄露 | 0.058 |
| `Org` | 6 | `0.8222` S3-F1 | `2/2` 包含/属性抽屉干净 | 0.054 |
| `TeX` | 11 | `0.7215` S3-F1 | `2/2` 本地包含金丝雀无泄露 | 0.064 |
| `CSV/TSV` | 10 | `10/10` 精确 | 有界解析 | 0.042 |
| `IPYNB` | 7 | `1.0000` 词元召回 | `1/1` ANSI/`\r` 清理 | 0.062 |
| `JSON` | 7 | `5/5` 有效精确 | `2/2` 深度上限拒绝 | 0.033 |
| `XML` | 7 | `4/4` 有效精确 | `3/3` XXE/深度拒绝 | 0.043 |
| `TXT` | 11 | `11/11` 精确 | 8 字符集 + BOM 覆盖 | 0.027 |

`pypandoc` 生成 `RST`/`Org`/`TeX` 参考答案（在 RST 泄露 `1/2` 本地金丝雀且 TeX 报错 `1/11`），`nbconvert` 生成 `IPYNB` 参考答案（ANSI 清洗 `0/1`），二者均属工具自身生成的参考上限，不作独立排名。

### 相比基线的变化 {#before-vs-after}

<BenchmarkChart id="format-before-after" />

## 该选哪款工具？ {#which-tool}

| 如果你需要 | 可考虑 |
|---|---|
| 跨多格式高速原生转换 | **Markitai** |
| Numbers 完整兼容与本地化格式 | `numbers-parser` |
| 完整出版级 AST 与宏展开 | Pandoc |
| Jupyter 导出模板生态 | `nbconvert` |

<a id="full-results"></a>

## 评测方法 {#methodology}

<details>
<summary>测量口径、公平性与数据集限制</summary>

- **执行环境。** 热态原生 Rust 库（`default-features=false`），`rounds=3`、`warmup=2`、`TZ=UTC`、隔离 `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`，`Darwin arm64`（`rustc 1.100.1`、Python `3.13.18`）：`markitai`（`558ca3cf`、`84fdad67`）、`anydoc-stock 0.2.4`、`markitdown 0.1.10`、`pypandoc 1.17` + arm64 `pandoc 3.15`、`numbers-parser 4.23.2`、`extract-msg 0.59.0`、`nbconvert 7.18.0`、`docutils 0.23.2`、`html2text 2025.4.15`。跨会话（`‡`）对照 `v2.12.0`（`a26c00f4`）核验确认 `0/317` 输出或元数据差异。见[已实现读取器](../formats.md#implemented-readers)。
- **EPUB。** 带补丁的 `anydoc 0.2.4` 配合 OPF 元数据、`<rootfile>` 过滤与 SVG 书脊支持对比未打补丁 `anydoc-stock 0.2.4`（书脊 NID `0.9694` 对 `0.9002`、S3-F1 `0.9300` 对 `0.8522`、OPF `0.9940` 对 `0.0000`）；原版单文件中位数略快（`0.17` 对 `0.19 ms` p50），而 Markitai 43 份全套总耗时更快（`90.4` 对 `125.7 ms`）。
- **Numbers。** `numbers-parser` 生成自身参考（`93` 有效 + `14` 负例）；`Cell Exact`（`0.9464`）校验精确文本，`Cell Equiv`（`0.9963`）校验数值/日期等价（Markitai 输出原始秒数而非本地化时长文案）。
- **邮件参考集。** `12` 份合成 `.eml` 验证邮件头/正文/CID/安全预期；`80` 封 SpamAssassin `easy_ham` 测对 Python stdlib 参考相似度；`.msg` 含 `9` 份有效与 `1` 份负例。
- **邮件评分器。** `邮件头`在 Markdown 与元数据中做大小写不敏感子串检查；`正文`在 Markdown 中做子串检查；`CID 绑定`统计不超过预期数量的非 `cid:` 图片目标，不验证精确资源映射关联。
- **安全检查范围。** 输出干净与无泄露项验证渲染 Markdown 中不含禁用金丝雀或 `../` 子串，未执行系统调用追踪。
- **标记与笔记本。** `pypandoc` 与 `nbconvert` 均为自生参考上限（`docutils` RST `0.8706`、`pypandoc` IPYNB `0.8788`、`markitdown` JSON/XML 负例拒绝 `0/5`）。
- **许可边界。** `pypandoc`/`pandoc`（GPL-2.0+）与 `extract-msg`/`html2text`（GPL-3.0）仅为本地隔离对照工具，不随 Markitai 分发。
- **负例样本。** 预期拒绝（`.numbers` `12/14` 含 `numbers_invalid-missing`、EPUB `1/1`、`.msg` `1/1`、JSON `2/2`、XML `3/3`）与有效样本意外报错分开计数。
- **性能汇总。** 区分单文件 p50、全套总耗时与峰值 RSS；相比 `84fdad67`，较大套件匹配中位比保持 `0.98×–1.02×`（`epub` `1.01×`、`eml` `0.98×`、`numbers` `1.02×`），`0.1 ms` 以下微样本（`org`、`tex`、`txt`）因表格/抽屉解析与微秒级调度抖动增加 `0.001–0.018 ms`（`1.10×–1.27×`）。另见[转换性能](./performance.md)。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>CI 门禁、数据集版本与 SHA-256 校验值</summary>

```sh
cargo test -p markitai-core --locked mail_numbers_gate
cargo test -p markitai-core --locked markup_structured_gate
```

| 数据集 | 上游来源 | 版本/摘要 | 许可 |
|---|---|---|---|
| Apple `.numbers`（`107`） | `github.com/masaccio/numbers-parser` | `f842a3f1887b` | MIT |
| W3C EPUB 3（`12`） | `github.com/w3c/epub-tests` | `eb2a2eb0ba49` | W3C / CC-BY-4.0 |
| IDPF EPUB（`8`） | `github.com/IDPF/epub-testsuite` | `61b54461cb6f` | BSD-3-Clause |
| Pandoc EPUB/标记/IPYNB | `github.com/jgm/pandoc` | `94dc4a9f4f27` | GPL-2.0+（仅本地） |
| SpamAssassin `easy_ham`（`80`） | Apache SpamAssassin 公开语料 | `2b7b65904bcfcc31`（tar SHA-256） | Apache-2.0 / Public |

```text
markitai_after_commit:   558ca3cf6934e6b080ac0034694d31bdd97cd916
markitai_before_commit:  84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:   89dd6a856f00152ae531f1e7e322edc83e6529db0bf678f931d27376e80bc75e
markitai_before_binary:  8591df56227aac066e826c5a188d46d2f3b81a1c0bcef377110aa8f29c352569
anydoc_stock_binary:     6a94e48a1dfc770ded912f1384b09ddfa3336b488339cc45a02e0d024fee820b
cargo_lock_sha256:       d8c6f1c682514281aefaf9892de921af182b8c201db201cd393cec59ab1ebacb
corpus_manifest_sha256:  9ab8eff96b2c0d56588e543460875a332d079b25ef90606230fa3870077c8a75
```

</details>
