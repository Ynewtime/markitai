---
pageClass: compact-tables
---

# 其他格式基准（EPUB、邮件、Numbers、标记与结构化数据）

Markitai 直接在 Rust 内核中转换 **EPUB**、**邮件**（`.eml` 与 Outlook `.msg`）、**Apple `.numbers`** 电子表格、**轻量标记语言**（`RST`、`Org`、`TeX`）及**结构化数据**（`CSV`/`TSV`、`IPYNB`、`JSON`、`XML`、多编码 `TXT`），无需 Python、Haskell 或 Apple iWork 运行时。它优先保障确定性高速、受控资源上限与严格安全边界（零 XXE、零本地文件包含、零路径穿越），并将复杂宏展开与重型排版 AST 明确留给专用工具链。

> [!NOTE]
> **测试范围：** 全部 `317` 份样本（覆盖 13 种扩展名）在 `Darwin arm64` 上通过同一次单会话交替基准运行（`rounds=3`、`warmup=2`，严格隔离 `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` 并固定 `TZ=UTC`）。洁净树纯库版 `markitai`（`025421bf`，`git_dirty=false`）与基线 `84fdad67`、crates.io 原版 `anydoc-stock 0.2.4`（EPUB 对比）以及隔离 Python/CLI 同行（`markitdown`、`pypandoc`/`pandoc 3.15`、`numbers-parser`、`extract-msg`、`nbconvert`、`docutils`、Python `stdlib-email-html2text`）同场评测。**Apple iWork 支持范围：** 仅支持 **`.numbers` 电子表格**——不支持 `.pages` 与 `.key`。

## 先看结论 {#key-takeaways}

- **EPUB 全部核心指标第一（`42/42` 有效文件全通过）：** 书脊顺序 NID（`0.9694`）、S3-F1（`0.9300`）、标题 F1（`0.9883`）与 OPF 元数据（`0.9940`）均为第一，总耗时比 `anydoc-stock` 快 `1.4×`，比 **`markitdown` 快 `9.9×`**，比 **`pypandoc` 快 `36×`**（`112.3 ms` 对 `4,041.9 ms`）。
- **合成邮件检查 100% 通过且路径穿越零泄漏（`.eml` `92` = `12` 合成 + `80` SpamAssassin；`.msg` `10`）：** 合成样本的邮件头、正文词元与附件检查均达 **`1.0000`**，`2/2` CID 改写与全部合成安全样本输出洁净（`92` 份 `.eml` 中的 **`12/12`** 份合成安全样本、**`9/9`** 份有效 `.msg`；`80` 封 SpamAssassin `easy_ham` 对 Python stdlib 的 S3-F1 为 `0.9586`，评分口径见[评测方法](#methodology)）；在 `.eml` 上比 Python 标准库快 **`8×`**，在 `.msg` 上比 `extract-msg` 快 **`10.7×`**、比 `markitdown` 快 **`15.5×`**。
- **Apple `.numbers`（`107` 份 MIT 样本，仅限 `.numbers`）：比 `numbers-parser` 快 `16×`、内存低 `3×`：** 成功解析 **`92/93`（`98.9%`）** 有效文档、**`4/4`** 目录包、**`92/92`** 精确表格数、**`52/52`** 合并单元格跨度（`14/14` 文件）与 **`0.9963`** 单元格数值等价率（`134,442` 个非空单元格），中位耗时 `0.57 ms`、峰值内存 `172.5 MiB`（对比 Python `numbers-parser` `9.14 ms` / `515.4 MiB`）。
- **标记与结构化数据的输出级安全与负例校验（`65` 份样本）：** 在全部受测本地文件包含样本上输出零金丝雀泄漏（`.. include::`、`#+INCLUDE:`、`\input`/`\include` 各 `2/2`，而默认 `pypandoc` 在 RST 上泄漏本地金丝雀 `1/2`），`3/3` 拒绝 XML XXE/嵌套炸弹、`2/2` 拒绝 JSON 深度超限（`markitdown` 合计 `0/5`），且速度比 Python/Haskell 同行快 **`12.5×–455×`**。
- **同行占优的明确边界：** `numbers-parser` 在自身生成的参考集上达 `93/93` 有效与 `1.0000` 精确格式单元格（含本地化时长格式，Markitai 按秒数输出）；`pypandoc` 在宏密集 TeX/Org/RST 上提供完整 Pandoc AST（在 IPYNB 上为 `0.8788`）；`nbconvert` 提供完整 Jupyter 模板渲染（`1.0000` 参考基线，但保留原始 ANSI/`\r` 进度转义，清理校验 `0/1`）。

## 该选哪款工具？ {#which-tool}

| 如果你需要…… | 可以先试 |
|---|---|
| 单一原生二进制同时处理 EPUB、`.eml`/`.msg`、`.numbers`、`RST`/`Org`/`TeX` 与 `CSV`/`IPYNB`/`JSON`/`XML`/`TXT`，`<1 ms` 中位耗时并带严格 LFI/XXE/穿越防护 | **Markitai** |
| Python 环境下 `100%` 还原 Apple `.numbers` 格式细节（含 `issue-32.numbers` 与本地化时长显示） | **`numbers-parser`** |
| 完整 TeX/Org/RST 出版级 AST 转换或宏展开（可接受每文件 `~31–37 ms` 与 GPL-2.0+） | **`pypandoc` / `pandoc`** |
| 面向复杂 Notebook 输出的完整 Jupyter 模板导出 | **`nbconvert`** |

## 快速对比 {#at-a-glance}

以下三张表对比同一次会话中的新版 `markitai`（`025421bf`）与同类工具。`↓` 越低越好，`↑` 越高越好。`84fdad67 → 025421bf` 复核对比见[相比基线版本的改进](#before-vs-after)，展开[完整结果](#full-results)可查看全部 12 种格式的完整明细表。

<BenchmarkChart id="format-epub-numbers" />

### EPUB（`n=43`）与邮件（`.eml` `n=92` [`12` 合成 + `80` SA]，`.msg` `n=10`） {#hero-epub-email}

| 格式与工具 | 通过/报错 | 负例拒绝 | 核心质量 | CID / 元数据 / 附件 | 安全清洗（合成） | p50 (ms) ↓ | 峰值内存 (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EPUB` **Markitai（`025421bf`）** | **42/0** | 1/1 | **0.9694** NID / **0.9300** S3-F1 | **0.9940** OPF / **0.9883** H-F1 | n/a | 0.27 | 58.0 |
| `EPUB` `anydoc-stock 0.2.4` | 41/1 | 1/1 | 0.9002 NID / 0.8522 S3-F1 | 0.0000 OPF / 0.6827 H-F1 | n/a | **0.23** | **57.8** |
| `EPUB` `markitdown` | 41/1 | 1/1 | 0.7468 NID / 0.7086 S3-F1 | 0.3110 OPF / 0.9832 H-F1 | n/a | 3.72 | 164.4 |
| `EPUB` `pypandoc` | 41/1 | 1/1 | 0.9276 NID / 0.9117 S3-F1 | 0.0000 OPF / 0.7283 H-F1 | n/a | 33.78 | 338.1 |
| `EML` **Markitai（`025421bf`）** | **92/0** | n/a | **1.0000** 头 / **1.0000** 正文 | **2/2** CID / **1.0000** 附件 | **12/12** | **0.062** | **12.9** |
| `EML` `stdlib-email-html2text` | **92/0** | n/a | 1.0000 头 / 0.9583 正文 | 1/2 CID / 1.0000 附件 | 10/12 | 0.499 | 21.4 |
| `MSG` **Markitai（`025421bf`）** | **9/0** | **1/1** | **1.0000** 头 / **1.0000** 正文 | **2/2** CID / **1.0000** 附件 | **9/9** | **0.130** | **12.9** |
| `MSG` `extract-msg` | **9/0** | **1/1** | 0.3448 头 / 0.6667 正文 | 0/2 CID / 1.0000 附件 | 8/9 | 1.392 | 51.2 |
| `MSG` `markitdown` | **9/0** | 0/1 | 0.8966 头 / 0.2593 正文 | 0/2 CID / 0.0000 附件 | 8/9 | 2.015 | 96.4 |

### Apple `.numbers`（`107` 份 MIT 样本；仅支持 `.numbers`） {#hero-numbers}

基于 `masaccio/numbers-parser` 公开样本（`93` 份有效 + `14` 份负例；不支持 `.pages` 与 `.key`）。参考答案由 `numbers-parser` 自身导出。

| 工具 | 有效通过 | 负例拒绝 | 目录包 | 表格数精确 | 单元格精确 / 等价 | 合并跨度 | p50 / p95 (ms) ↓ | 总耗时 (ms) ↓ | 峰值内存 (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Markitai（`025421bf`）** | 92/93 (98.9%) | 12/14* | **4/4** | 92/92 | 0.9464 / 0.9963 | **52/52** (14/14) | **0.57 / 3.23** | **160.1** | **172.5** |
| `numbers-parser 4.23.2` | **93/93 (100.0%)** | **14/14** | **4/4** | **93/93** | **1.0000 / 1.0000** | **52/52** (14/14) | 9.14 / 52.90 | 2,603.1 | 515.4 |

*\*在 14 份负例中，Markitai 拒绝了全部 12 份损坏、加密与缺失元数据的文件包，另成功解码了 2 份 `numbers-parser` 拒绝的早期旧版样本（`pre-bnc.numbers` 与 `issue-17.numbers`）；1 份有效样本（`issue-32.numbers`）返回不支持的 IWA 块类型错误。*

### 轻量标记（`n=23`）与结构化数据（`n=42`） {#hero-markup-structured}

| 格式 | 样本数 | Markitai 质量 | Markitai 安全 / 负例 | Markitai p50 (ms) ↓ | 最强同行参考 | 同行 p50 (ms) ↓ |
|---|---:|---|---|---:|---|---:|
| `RST` | 6 | `0.8915` S3-F1 / `0.9967` H-F1 / `1.0000` 合成 | **`2/2` LFI 拦截** | **0.081** | `docutils` `0.8706`；`pypandoc*` `1.0000` *（LFI `1/2`）* | 5.741 / 36.891 |
| `Org` | 6 | `0.8222` S3-F1 / `0.8491` H-F1 / `1.0000` 合成 | **`2/2` LFI/抽屉清洗** | **0.079** | `pypandoc*` `1.0000`（`2/2` LFI） | 31.398 |
| `TeX` | 11 | `0.7215` S3-F1 / `0.9825` H-F1 / `1.0000` 合成 | **`2/2` LFI 拦截** | **0.090** | `pypandoc*` `1.0000` *（1/11 错，`0.9375` 合成）* | 31.237 |
| `CSV/TSV` | 10 | **`10/10` 精确**（`tr=1.0000`） | 引号与宽度边界保护 | **0.053** | `markitdown` `7/10`（`tr=0.9600`） | 1.944 |
| `IPYNB` | 7 | **`1.0000` TR**、`0.7478` F1、`2/2` 图片 | **`1/1` ANSI/`\r` 清理** | **0.086** | `nbconvert*` `1.0000` *（ANSI `0/1`）*；`pypandoc` `0.8788` | 1.076 / 31.518 |
| `JSON` | 7 | **`5/5` 精确**（`tr=1.0000`） | **`2/2` 深度超限拒绝** | **0.055** | `markitdown` `4/5` *（负例 `0/2`）* | 1.910 |
| `XML` | 7 | **`4/4` 精确**、词内 `_` `1.00` | **`3/3` XXE/深度拒绝** | **0.072** | `markitdown` `3/4` *（负例 `0/3`）* | 2.083 |
| `TXT` | 11 | **`11/11` 精确** *（8 编码 + BOM）* | 截断 BOM 安全保留 | **0.050** | `markitdown` `9/11` | 2.058 |

*\*`pypandoc` 为 `RST`/`Org`/`TeX` S3-F1 的参考基准，`nbconvert` 为 `IPYNB` S3-F1 的参考基准。*

## 相比基线版本的改进（`84fdad67` → `025421bf`） {#before-vs-after}

在同一次交替测试中将基线 `84fdad67` 与升级版 `025421bf` 在全部 `317` 份样本上逐份对比：

- **EPUB 有效通过率 `40/42 → 42/42`（`0` 报错）：** 按 `application/oebps-package+xml` 筛选 `META-INF/container.xml` 的 `<rootfile>` 修复了 `epub_pandoc_rootfile-pdf-first`，新增 `image/svg+xml` 书脊章处理修复了 `epub_w3c_cnt-svg-support`（书脊 NID `0.9678 → 0.9694`，S3-F1 `0.9264 → 0.9300`，峰值内存 `60.4 → 58.0 MiB`）。
- **邮件 `.msg` 正文召回 `0.8148 → 1.0000` 且链接标签去除路径穿越：** 优先选用富文本 `PidTagHtml` 而非占位纯文本 `PidTagBody`（`msg_01`），在 Markdown 头部补齐 `Cc:`，新增递归解析转发邮件 `ATTACH_EMBEDDED_MSG`（method 5，`msg_07`），并对附件展示名执行路径穿越清洗（合成 `.eml` 安全样本 `11/12 → 12/12`，共 `92` 份 `.eml`；有效 `.msg` `8/9 → 9/9`）。
- **Apple `.numbers` `88/93 → 92/93` 有效、`1/4 → 4/4` 目录包、`44/52 → 52/52` 合并单元格：** 在 `vendor/iwork` 中修复双角点 `Some(36)` 合并区间 AST（合并文件 `12/14 → 14/14`），新增受限嵌套 `Index.zip` 容器解包（同时负例拒绝由 `11/14` 升至 `12/14`，正确拦截缺失 `Metadata/Properties.plist`）。
- **标记与结构化格式精度全面跃升：** 剥离 Org `:PROPERTIES:` 属性抽屉（安全 `1/2 → 2/2`，F1 `0.8068 → 0.8222`），将 RST `.. list-table::` / `.. csv-table::` 转为 GFM 表格（`0.8734 → 0.8915`），将跨列/booktabs TeX 表格渲染为干净 HTML `<table>`（`0.6355 → 0.7215`），在 IPYNB 中转换 `text/html` DataFrame 输出（`TR 0.9500 → 1.0000`，F1 `0.7251 → 0.7478`），并取消 XML 词内下划线过度转义（`Product_0`：`0.00 → 1.00`）。
- **耗时基本持平：** 多样本与较大语料组逐份中位耗时比维持在 `0.93×–1.01×`（`ipynb 0.93×`、`eml 0.96×`、`epub 1.00×`、`msg 1.00×`、`numbers 1.01×`、`csv 1.01×`）；`<0.1 ms` 的小型标记与 XML 样本因新增表格/抽屉解析增加 `0.001–0.025 ms`。

<BenchmarkChart id="format-before-after" />

<details>
<summary>完整 84fdad67 → 025421bf 逐样本配对审计表（全部 12 种格式）</summary>

| 格式 | 样本数 | 关键质量变化（`84fdad67` → `025421bf`） | 新增通过/报错 | p50 ms（前 → 后） | 总耗时 ms（前 → 后） | 配对耗时比 | 峰值内存 MiB（前 → 后） |
|---|---:|---|---:|---:|---:|---:|---:|
| `epub` | 43 | 通过 40→**42**/42；NID 0.9678→**0.9694**；S3-F1 0.9264→**0.9300**；OPF 0.9938→**0.9940** | +2 / -0 | 0.269 → 0.266 | 110.8 → 112.3 | 1.00× | 60.4 → **58.0** |
| `eml` | 92 | 通过 92→92/92；正文 1.0000→1.0000；安全 11/12→**12/12** | +0 / -0 | 0.064 → 0.062 | 6.5 → 6.4 | 0.96× | 12.9 → 12.9 |
| `msg` | 10 | 正文 0.8148→**1.0000**；头 1.0000→1.0000；CID 2/2→2/2；安全 8/9→**9/9** | +0 / -0 | 0.131 → 0.130 | 1.2 → 1.2 | 1.00× | 12.6 → 12.9 |
| `numbers` | 107 | 有效 88/93→**92/93**；目录包 1/4→**4/4**；合并 44/52→**52/52**；等价 0.9963→0.9963 | +4 / -1* | 0.543 → 0.566 | 152.3 → 160.1 | 1.01× | 167.2 → 172.5 |
| `rst` | 6 | F1 0.8734→**0.8915**；H-F1 0.9967→0.9967；安全 2/2→**2/2** | +0 / -0 | 0.080 → 0.081 | 0.6 → 0.7 | 1.19× | 9.7 → 9.8 |
| `org` | 6 | F1 0.8068→**0.8222**；H-F1 0.8491→0.8491；安全 1/2→**2/2** | +0 / -0 | 0.074 → 0.079 | 0.6 → 0.6 | 1.04× | 9.1 → 9.2 |
| `tex` | 11 | F1 0.6355→**0.7215**；H-F1 0.9825→0.9825；安全 2/2→**2/2** | +0 / -0 | 0.068 → 0.090 | 1.0 → 1.1 | 1.15× | 9.5 → 9.7 |
| `csv` | 10 | 精确 10/10→10/10 | +0 / -0 | 0.058 → 0.053 | 2.2 → 2.4 | 1.01× | 9.9 → 11.2 |
| `ipynb` | 7 | TR 0.9500→**1.0000**；F1 0.7251→**0.7478**；图片 2/2 | +0 / -0 | 0.093 → 0.086 | 0.6 → 0.7 | 0.93× | 9.7 → 11.1 |
| `json` | 7 | 精确 5/5→5/5；负例 2/2 | +0 / -0 | 0.040 → 0.055 | 3.4 → 3.3 | 1.20× | 15.6 → 14.2 |
| `xml` | 7 | 精确 4/4→4/4；30KB 词内 `_` 0.00→**1.00**；负例 3/3 | +0 / -0 | 0.047 → 0.072 | 0.3 → 0.4 | 1.28× | 9.1 → 9.3 |
| `txt` | 11 | 精确 11/11→11/11 | +0 / -0 | 0.038 → 0.050 | 0.5 → 0.6 | 1.42× | 8.6 → 8.6 |

*\*`-1` 项为负例样本 `numbers_invalid-missing`，现已因缺失 `Metadata/Properties.plist` 被正确拒绝（负例拒绝 `11/14 → 12/14`）。*

</details>

## 完整结果 {#full-results}

展开下方各格式族，可查看全部参评工具的明细指标、延迟分位与峰值内存。

### EPUB（`43` 份样本） {#epub-results}

<details>
<summary>12 份 W3C + 8 份 IDPF + 4 份 Pandoc + 9 份 Gutenberg 中英日 + 10 份合成 EPUB3（全部 5 组配置）</summary>

Markitai 内嵌补丁版 `anydoc 0.2.4` 并补齐 OPF 元数据提取、封面去重、`<ruby>` `base(reading)` 振假名、全书编号脚注与 SVG 书脊处理；与原版 `anydoc-stock 0.2.4` 并列对比可见补丁带来的直接收益（书脊 NID `+0.0692`、S3-F1 `+0.0778`、标题 F1 `+0.3056`、OPF 元数据 `0.0000 → 0.9940`）。

| 工具 | 通过/报错 | 负例拒绝 | 书脊 NID | S3-F1 | 标题 F1 | OPF 元数据 | Gutenberg NID / F1 | W3C/IDPF F1 | p50 ms | p95 ms | 总耗时 ms | 峰值内存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **42/0** | 1/1 | **0.9694** | **0.9300** | **0.9883** | **0.9940** | **0.9998 / 0.9998** | **0.9574** | 0.27 | **15.31** | 112.3 | 58.0 |
| `markitai-baseline-84fdad67` | 40/2 | 1/1 | 0.9678 | 0.9264 | 0.9883 | 0.9938 | 0.9998 / 0.9998 | 0.9549 | 0.27 | 15.14 | **110.8** | 60.4 |
| `anydoc-stock` | 41/1 | 1/1 | 0.9002 | 0.8522 | 0.6827 | 0.0000 | 0.9998 / 0.9998 | 0.9001 | **0.23** | 24.29 | 158.8 | **57.8** |
| `markitdown` | 41/1 | 1/1 | 0.7468 | 0.7086 | 0.9832 | 0.3110 | 0.9996 / 0.9996 | 0.6584 | 3.72 | 133.00 | 1110.2 | 164.4 |
| `pypandoc` | 41/1 | 1/1 | 0.9276 | 0.9117 | 0.7283 | 0.0000 | 0.9754 / 0.9754 | 0.8712 | 33.78 | 305.73 | 4041.9 | 338.1 |

</details>

### 邮件 — `.eml`（`92`）与 Outlook `.msg`（`10`） {#email-results}

<details>
<summary>合成 RFC/CID/编码 + 80 封 SpamAssassin easy_ham（.eml）与 MS-OXMSG CFB（.msg）</summary>

Markitai 的邮件头、CID 绑定、附件与资源上限契约详见[邮件格式说明](../formats.md#email-eml-and-msg)。

#### `.eml`（`92` 份样本：`12` 份合成 + `80` 封 SpamAssassin `easy_ham`）

邮件头、正文词元、CID、附件与安全清洗均运行于 `12` 份合成 `.eml` 样本；`SA F1 对 stdlib` 运行于 `80` 封 SpamAssassin `easy_ham` 邮件（Markitai 为 `0.9586`）。

| 工具 | 通过/报错 | 邮件头（12 合成） | 正文词元（12 合成） | CID 绑定 | 附件召回 | 安全清洗（12 合成） | SA F1 对 stdlib (80) | p50 ms | p95 ms | 总耗时 ms | 峰值内存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **92/0** | **1.0000** | **1.0000** | **2/2** | **1.0000** | **12/12** | 0.9586 | **0.062** | 0.125 | **6.4** | **12.9** |
| `markitai-baseline-84fdad67` | 92/0 | 1.0000 | 1.0000 | 2/2 | 1.0000 | 11/12 | 0.9586 | 0.064 | **0.123** | 6.5 | 12.9 |
| `stdlib-email-html2text` | 92/0 | 1.0000 | 0.9583 | 1/2 | 1.0000 | 10/12 | 1.0000 | 0.499 | 1.017 | 50.2 | 21.4 |

#### `.msg`（`10` 份合成 MS-OXMSG CFB：HTML/纯文本、CID、LZFu `\fromhtml1`、MELA RTF、CJK、嵌套 MSG）

| 工具 | 通过/报错 | 负例拒绝 | 头精确匹配 | 正文词元召回 | CID 绑定 | 附件召回 | 安全清洗 | p50 ms | p95 ms | 峰值内存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **9/0** | **1/1** | **1.0000** | **1.0000** | **2/2** | **1.0000** | **9/9** | **0.130** | 0.188 | 12.9 |
| `markitai-baseline-84fdad67` | 9/0 | 1/1 | 1.0000 | 0.8148 | 2/2 | 1.0000 | 8/9 | 0.131 | **0.186** | **12.6** |
| `extract-msg` | 9/0 | 1/1 | 0.3448 | 0.6667 | 0/2 | 1.0000 | 8/9 | 1.392 | 13.534 | 51.2 |
| `markitdown` | 9/0 | 0/1 | 0.8966 | 0.2593 | 0/2 | 0.0000 | 8/9 | 2.015 | 2.259 | 96.4 |

</details>

### Apple `.numbers`（`107` 份样本；仅限 `.numbers`） {#numbers-results}

<details>
<summary>来自 masaccio/numbers-parser（MIT）的 93 份有效样本与 14 份负例</summary>

> [!NOTE]
> **支持范围：** Markitai 仅支持 **Apple `.numbers` 电子表格**（通过内置 `iwork` 支持 ZIP 与目录包，详见 [Numbers 表格说明](../numbers.md#scope-and-value-formatting)），不支持 Apple `.pages` 与 `.key` 文档。

| 工具 | 有效通过 | 负例拒绝 | 目录包 | 表格数精确 | 单元格精确 | 单元格等价 | 合并跨度 | 合并文件数 | p50 ms | p95 ms | 总耗时 ms | 峰值内存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 92/93 (98.9%) | 12/14 | **4/4** | 92/92 | 0.9464 | 0.9963 | **52/52** | **14/14** | 0.57 | **3.23** | 160.1 | 172.5 |
| `markitai-baseline-84fdad67` | 88/93 (94.6%) | 11/14 | 1/4 | 88/88 | 0.9464 | 0.9963 | 44/52 | 12/14 | **0.54** | 3.40 | **152.3** | **167.2** |
| `numbers-parser` | **93/93 (100.0%)** | **14/14** | **4/4** | **93/93** | **1.0000** | **1.0000** | **52/52** | **14/14** | 9.14 | 52.90 | 2603.1 | 515.4 |

</details>

### 轻量标记（`RST`/`Org`/`TeX`）与结构化数据（`CSV`/`IPYNB`/`JSON`/`XML`/`TXT`） {#markup-structured-results}

<details>
<summary>RST、Org、TeX、CSV/TSV、IPYNB、JSON、XML 与 8 编码 TXT 全量结果表</summary>

安全与回退契约详见[标记语言说明](../formats.md#markup-rst-org-and-tex)与[文档格式说明](../formats.md#implemented-readers)。

#### 轻量标记语言（`RST` `6`、`Org` `6`、`TeX` `11`）

| 格式 | 工具 | 通过/报错 | S3-F1 对 Pandoc | 标题 F1 | 合成召回 | 告警回退 | 安全无泄漏 | p50 ms | p95 ms | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rst` | **`markitai-025421bf`** | 6/0 | 0.8915 | 0.9967 | **1.0000** | **1/1** | **2/2** | 0.081 | 0.192 | 9.8 |
| `rst` | `markitai-baseline-84fdad67` | 6/0 | 0.8734 | 0.9967 | 1.0000 | 1/1 | 2/2 | **0.080** | **0.170** | **9.7** |
| `rst` | `pypandoc` *（参考）* | 6/0 | *1.0000* | *1.0000* | 1.0000 | 0/1 | 1/2 | 36.891 | 55.445 | 118.2 |
| `rst` | `docutils` | 6/0 | 0.8706 | 0.9903 | 1.0000 | 1/1 | 2/2 | 5.741 | 28.194 | 44.7 |
| `org` | **`markitai-025421bf`** | 6/0 | 0.8222 | 0.8491 | **1.0000** | **1/1** | **2/2** | 0.079 | 0.176 | 9.2 |
| `org` | `markitai-baseline-84fdad67` | 6/0 | 0.8068 | 0.8491 | 1.0000 | 1/1 | 1/2 | **0.074** | **0.165** | **9.1** |
| `org` | `pypandoc` *（参考）* | 6/0 | *1.0000* | *1.0000* | 1.0000 | 0/1 | 2/2 | 31.398 | 49.948 | 119.5 |
| `tex` | **`markitai-025421bf`** | **11/0** | 0.7215 | 0.9825 | **1.0000** | **1/1** | **2/2** | 0.090 | **0.193** | 9.7 |
| `tex` | `markitai-baseline-84fdad67` | 11/0 | 0.6355 | 0.9825 | 1.0000 | 1/1 | 2/2 | **0.068** | 0.203 | **9.5** |
| `tex` | `pypandoc` *（参考）* | 10/1 | *1.0000* | *1.0000* | 0.9375 | 1/1 | 2/2 | 31.237 | 43.607 | 118.7 |

#### 结构化数据（`CSV/TSV` `10`、`IPYNB` `7`、`JSON` `7`、`XML` `7`、`TXT` `11`）

| 格式 | 工具 | 通过/报错 | 负例拒绝 | 精确 / 清洗 | 词元召回 / S3-F1 | 图片数 | p50 ms | p95 ms | 总耗时 ms | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `csv` | **`markitai-025421bf`** | 10/0 | n/a | **10/10** | `tr=1.0000` | n/a | **0.053** | 1.096 | 2.4 | 11.2 |
| `csv` | `markitai-baseline-84fdad67` | 10/0 | n/a | 10/10 | `tr=1.0000` | n/a | 0.058 | **0.960** | **2.2** | **9.9** |
| `csv` | `markitdown` | 10/0 | n/a | 7/10 | `tr=0.9600` | n/a | 1.944 | 21.630 | 55.2 | 108.8 |
| `ipynb` | **`markitai-025421bf`** | 7/0 | n/a | **1/1** | `tr=1.0000`, `f1=0.7478` | **2/2** | **0.086** | 0.199 | 0.7 | 11.1 |
| `ipynb` | `markitai-baseline-84fdad67` | 7/0 | n/a | 1/1 | `tr=0.9500`, `f1=0.7251` | 2/2 | 0.093 | **0.130** | **0.6** | **9.7** |
| `ipynb` | `nbconvert` *（参考）* | 7/0 | n/a | 0/1 | `tr=1.0000`, `f1=1.0000` | 2/2 | 1.076 | 1.778 | 7.8 | 72.0 |
| `ipynb` | `pypandoc` | 7/0 | n/a | 1/1 | `tr=0.9000`, `f1=0.8788` | 2/2 | 31.518 | 32.193 | 218.9 | 45.3 |
| `ipynb` | `markitdown` | 7/0 | n/a | 1/1 | `tr=0.4000`, `f1=0.6208` | 1/2 | 2.095 | 2.283 | 14.9 | 96.8 |
| `json` | **`markitai-025421bf`** | 5/0 | **2/2** | **5/5** | `tr=1.0000` | n/a | 0.055 | **2.484** | **3.3** | **14.2** |
| `json` | `markitai-baseline-84fdad67` | 5/0 | 2/2 | 5/5 | `tr=1.0000` | n/a | **0.040** | 2.566 | 3.4 | 15.6 |
| `json` | `markitdown` | 5/0 | 0/2 | 4/5 | `tr=0.9333` | n/a | 1.910 | 10.695 | 20.3 | 99.4 |
| `xml` | **`markitai-025421bf`** | 4/0 | **3/3** | **4/4** | `tr=1.0000` | n/a | 0.072 | **0.163** | 0.4 | 9.3 |
| `xml` | `markitai-baseline-84fdad67` | 4/0 | 3/3 | 4/4 | `tr=1.0000` | n/a | **0.047** | 0.165 | **0.3** | **9.1** |
| `xml` | `markitdown` | 4/0 | 0/3 | 3/4 | `tr=0.9500` | n/a | 2.083 | 3.899 | 10.4 | 98.3 |
| `txt` | **`markitai-025421bf`** | 11/0 | n/a | **11/11** | n/a | n/a | 0.050 | 0.088 | 0.6 | **8.6** |
| `txt` | `markitai-baseline-84fdad67` | 11/0 | n/a | 11/11 | n/a | n/a | **0.038** | **0.074** | **0.5** | **8.6** |
| `txt` | `markitdown` | 11/0 | n/a | 9/11 | n/a | n/a | 2.058 | 2.314 | 23.1 | 98.5 |

</details>

## 评测方法与公平性 {#methodology}

<details>
<summary>工具版本、许可证、隔离协议与指标定义</summary>

全部工具在 `Darwin arm64`（18 核）上通过同一次单会话交替运行（`rounds=3`、`warmup=2`、`TZ=UTC`，隔离 `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`），工具链版本为 `rustc 1.100.1` 与 Python `3.13.18`。

| 工具 | 版本 / 提交 | 运行时与许可证 |
|---|---|---|
| `markitai-025421bf` | `025421bfaee8`（洁净树，`git_dirty=false`） | Rust 纯库模式（`markitai-core`，`default-features=false`），`LicenseRef-MITNC-1.0` |
| `markitai-baseline-84fdad67` | `84fdad67aee8`（洁净树，`git_dirty=false`） | Rust 纯库模式（`markitai-core`，`default-features=false`），`LicenseRef-MITNC-1.0` |
| `anydoc-stock` | `anydoc 0.2.4`（crates.io 原版） | Rust 原生二进制，MIT |
| `markitdown` | `0.1.10` | Python，MIT |
| `pypandoc` | `pypandoc 1.17` + 原生 arm64 `pandoc 3.15` | Python 包装层 + Haskell CLI，GPL-2.0+ *（仅本地对比）* |
| `numbers-parser` | `4.23.2` | Python，MIT |
| `extract-msg` | `0.59.0` + `html2text 2025.4.15` | Python，GPL-3.0 *（仅本地对比）* |
| `nbconvert` | `7.18.0` + `nbformat 5.11.1` | Python，BSD-3-Clause |
| `docutils` | `0.23.2` + `html2text 2025.4.15` | Python，Public Domain / BSD-2 |
| `stdlib-email-html2text` | CPython `3.13.18` + `html2text 2025.4.15` | Python，PSF / GPL-3.0 *（仅本地对比）* |

- **指标定义与评分口径：** `书脊 NID` 衡量 EPUB 章节阅读顺序的归一化编辑距离；`OPF 元数据` 衡量标题/作者/语言/日期覆盖率；`单元格等价` 按数值/日期语义比对而 `单元格精确` 要求逐字一致；`负例拒绝` 统计对损坏、加密、XXE 与嵌套炸弹样本的显式报错。在合成 `.eml`（`92` 份中的 `12` 份）与有效 `.msg`（`9` 份）上，`邮件头` 在渲染后的 Markdown 与元数据中做大小写不敏感子串检查，`正文词元` 在渲染后的 Markdown 中做子串检查，`CID 绑定` 统计非 `cid:` Markdown 图片链接数（上限为预期 CID 数，未校验精确资源映射表），`安全清洗` / `安全无泄漏` 校验渲染后的 Markdown 中不含禁用金丝雀或 `../` 路径穿越子串，而非对文件读取做系统调用拦截。CLI 并发与缓存机制见[转换性能](./performance.md)。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>Tier 1：运行仓库内 CI 回归门禁</summary>

Markitai 在 `crates/markitai-core/tests/` 中内置两套零第三方版权文件、零网络的确定性合成 CI 门禁：

- **`mail_numbers_gate.rs`（5 项测试）：** SHA-256 锁定的 `.eml`/`.msg` 多部分解析、CID、LZFu `\fromhtml1`、嵌套转发 `.msg`、路径穿越展示名清洗、Apple `.numbers` 双角点合并、受限嵌套 `Index.zip` 解包、负例/加密/ZIP 炸弹拒绝及 ABBA 线性扩展门禁。
- **`markup_structured_gate.rs`（9 项测试）：** `IPYNB` HTML DataFrame 优先级/XSS/ANSI/图片、`RST` `list-table`/`csv-table`、`Org` `:PROPERTIES:` 抽屉与标题、`TeX` 跨列表格、3 种标记语言本地金丝雀 LFI 拦截、`CSV`/`TSV` RFC 4180、`JSON` 深度上限、`XML` XXE/实体炸弹/深度上限、8 编码 `TXT` 与 ABBA 线性扩展门禁。

```sh
# 5 项邮件（.eml/.msg）与 Apple .numbers CI 门禁
cargo test -p markitai-core --locked mail_numbers_gate

# 9 项标记（RST/Org/TeX）与结构化数据（CSV/IPYNB/JSON/XML/TXT）CI 门禁
cargo test -p markitai-core --locked markup_structured_gate
```

</details>

<details>
<summary>Tier 2：外部公开数据集、隔离同行与 SHA-256 溯源摘要</summary>

第三方样本及 GPL-2.0+/GPL-3.0 对比同行（`pandoc`、`extract-msg`、`html2text`）绝不提交进仓库。如需本地复现 Tier 2 结果，请在独立隔离的 `.venv` 中安装可选同行工具，并拉取下方锁定的公开语料：

| 数据集 | 上游公开来源 | 锁定版本 / 摘要 | 许可证 |
|---|---|---|---|
| Apple `.numbers`（`107`） | `github.com/masaccio/numbers-parser` | `f842a3f1887b` | MIT |
| W3C EPUB 3 测试集（`12`） | `github.com/w3c/epub-tests` | `eb2a2eb0ba49` | W3C / CC-BY-4.0 |
| IDPF EPUB 测试集（`8`） | `github.com/IDPF/epub-testsuite` | `61b54461cb6f` | BSD-3-Clause |
| Pandoc EPUB / 标记 / IPYNB | `github.com/jgm/pandoc` | `94dc4a9f4f27` | GPL-2.0-or-later *（仅本地）* |
| SpamAssassin `easy_ham`（`80`） | Apache SpamAssassin 公开语料 | `2b7b65904bcfcc31`（tar SHA-256） | Apache-2.0 / Public |

完整运行溯源摘要（`Darwin arm64`）：

```text
markitai_after_commit:   025421bfaee850aa38090c1bfdcf8f80ad3b7e61
markitai_before_commit:  84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:   e9400917ebecf7957f7806dafad93f79e2c4089f7f03e4a440b6736a9c02f27e
markitai_before_binary:  8591df56227aac066e826c5a188d46d2f3b81a1c0bcef377110aa8f29c352569
anydoc_stock_binary:     6a94e48a1dfc770ded912f1384b09ddfa3336b488339cc45a02e0d024fee820b
cargo_lock_sha256:       b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
corpus_manifest_sha256:  9ab8eff96b2c0d56588e543460875a332d079b25ef90606230fa3870077c8a75
```

</details>
