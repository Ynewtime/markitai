---
pageClass: compact-tables
---

# Other Format Benchmarks (EPUB, Email, Numbers, Markup & Structured)

Markitai converts **EPUB**, **Email** (`.eml` and Outlook `.msg`), **Apple `.numbers`** spreadsheets, **lightweight markup** (`RST`, `Org`, `TeX`), and **structured data** (`CSV`/`TSV`, `IPYNB`, `JSON`, `XML`, multi-charset `TXT`) natively in Rust with zero Python, Haskell, or Apple iWork runtime. It prioritizes deterministic speed, bounded resource usage, and strict security boundaries (zero XXE, zero local-file inclusion, zero path traversal), while honestly deferring full macro evaluation and heavy publishing ASTs to dedicated ecosystems.

> [!NOTE]
> **Measurement scope:** All `317` fixtures across 13 extensions ran in one single-session interleaved run (`rounds=3`, `warmup=2`, isolated `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`, `TZ=UTC`) on `Darwin arm64`. Clean library-only `markitai` (`025421bf`, `git_dirty=false`) is benchmarked side by side against baseline `84fdad67`, unpatched crates.io `anydoc-stock 0.2.4` (for EPUB), and isolated Python/CLI peers (`markitdown`, `pypandoc`/`pandoc 3.15`, `numbers-parser`, `extract-msg`, `nbconvert`, `docutils`, and Python `stdlib-email-html2text`). **Apple iWork scope:** Markitai supports **`.numbers` spreadsheets only**—`.pages` and `.key` are not supported.

## Key Takeaways {#key-takeaways}

- **#1 across every EPUB metric (`42/42` valid OK):** Ranks #1 on Spine NID (`0.9694`), S3-F1 (`0.9300`), Heading F1 (`0.9883`), and OPF metadata (`0.9940`), while running `1.4×` faster total than `anydoc-stock`, **`9.9×` faster than `markitdown`**, and **`36×` faster than `pypandoc`** (`112.3 ms` vs `4,041.9 ms`).
- **100% synthetic Email checks & traversal-clean labels (`.eml` `92` = `12` synthetic + `80` SpamAssassin; `.msg` `10`):** Achieves **`1.0000`** Header, Body Term, and Attachment checks plus `2/2` CID rewrites and clean output across all synthetic security fixtures (**`12/12`** synthetic `.eml` out of `92` total, **`9/9`** valid `.msg`; `0.9586` S3-F1 vs Python stdlib on the `80` SpamAssassin `easy_ham` emails; see [Methodology](#methodology) for scorer scope)—running **`8×` faster** than Python stdlib on `.eml`, **`10.7×` faster** than `extract-msg`, and **`15.5×` faster** than `markitdown` on `.msg`.
- **Apple `.numbers` (`107` MIT fixtures, `.numbers` only): `16×` faster & `3×` lower RSS than `numbers-parser`:** Decodes **`92/93` (`98.9%`)** valid workbooks, **`4/4`** directory packages, **`92/92`** exact table counts, **`52/52`** merge spans (`14/14` files), and **`0.9963`** cell value equivalence (`134,442` cells) at `0.57 ms` p50 / `172.5 MiB` RSS (vs `9.14 ms` / `515.4 MiB` for Python `numbers-parser`).
- **Output-level security & negative-fixture checks across Markup & Structured (`65` fixtures):** Emits zero canary leaks across all tested local-file inclusion fixtures (`2/2` each on `.. include::`, `#+INCLUDE:`, `\input`/`\include`—where default `pypandoc` leaked a local canary on RST `1/2`), rejects `3/3` XML XXE/depth-cap and `2/2` JSON depth-cap inputs (`markitdown` `0/5`), and runs **`12.5×–455×` faster** than Python/Haskell peers.
- **Honest trade-offs where peers win:** `numbers-parser` reaches `93/93` valid and `1.0000` exact formatted cells (including locale duration labels vs Markitai's raw seconds); `pypandoc` provides full Pandoc AST fidelity on macro-heavy TeX/Org/RST (and `0.8788` on IPYNB); `nbconvert` provides full Jupyter template rendering (`1.0000` reference, though leaving raw ANSI/`\r` progress escapes on `0/1` clean check).

## Which Tool Fits Your Workload? {#which-tool}

| If you need… | Consider |
|---|---|
| Single native binary covering EPUB, `.eml`/`.msg`, `.numbers`, `RST`/`Org`/`TeX`, and `CSV`/`IPYNB`/`JSON`/`XML`/`TXT` at `<1 ms` p50 with strict LFI/XXE/traversal guards | **Markitai** |
| `100%` Apple `.numbers` format parity (including `issue-32.numbers` and locale duration formatting) in Python | **`numbers-parser`** |
| Full TeX/Org/RST publishing AST conversion or macro expansion (when `~31–37 ms/file` and GPL-2.0+ are acceptable) | **`pypandoc` / `pandoc`** |
| Full Jupyter exporter templates for complex notebook outputs | **`nbconvert`** |

## At a Glance {#at-a-glance}

Each table shows current clean `markitai` (`025421bf`) against peers measured in the same session. `↓` means lower is better; `↑` means higher is better. See [What Improved Since Baseline](#before-vs-after) for `84fdad67 → 025421bf` verification checks, and expand [Full Results](#full-results) for all 12 format tables.

<BenchmarkChart id="format-epub-numbers" />

### EPUB (`n=43`) & Email (`.eml` `n=92` [`12` synth + `80` SA], `.msg` `n=10`) {#hero-epub-email}

| Format & Tool | OK / Err | Neg Rej | Primary Quality | CID / Meta / Attach | Sec Clean (synth) | p50 (ms) ↓ | Peak RSS (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EPUB` **Markitai (`025421bf`)** | **42/0** | 1/1 | **0.9694** NID / **0.9300** S3-F1 | **0.9940** OPF / **0.9883** H-F1 | n/a | 0.27 | 58.0 |
| `EPUB` `anydoc-stock 0.2.4` | 41/1 | 1/1 | 0.9002 NID / 0.8522 S3-F1 | 0.0000 OPF / 0.6827 H-F1 | n/a | **0.23** | **57.8** |
| `EPUB` `markitdown` | 41/1 | 1/1 | 0.7468 NID / 0.7086 S3-F1 | 0.3110 OPF / 0.9832 H-F1 | n/a | 3.72 | 164.4 |
| `EPUB` `pypandoc` | 41/1 | 1/1 | 0.9276 NID / 0.9117 S3-F1 | 0.0000 OPF / 0.7283 H-F1 | n/a | 33.78 | 338.1 |
| `EML` **Markitai (`025421bf`)** | **92/0** | n/a | **1.0000** Hdr / **1.0000** Body | **2/2** CID / **1.0000** Att | **12/12** | **0.062** | **12.9** |
| `EML` `stdlib-email-html2text` | **92/0** | n/a | 1.0000 Hdr / 0.9583 Body | 1/2 CID / 1.0000 Att | 10/12 | 0.499 | 21.4 |
| `MSG` **Markitai (`025421bf`)** | **9/0** | **1/1** | **1.0000** Hdr / **1.0000** Body | **2/2** CID / **1.0000** Att | **9/9** | **0.130** | **12.9** |
| `MSG` `extract-msg` | **9/0** | **1/1** | 0.3448 Hdr / 0.6667 Body | 0/2 CID / 1.0000 Att | 8/9 | 1.392 | 51.2 |
| `MSG` `markitdown` | **9/0** | 0/1 | 0.8966 Hdr / 0.2593 Body | 0/2 CID / 0.0000 Att | 8/9 | 2.015 | 96.4 |

### Apple `.numbers` (`107` MIT Fixtures; `.numbers` Only) {#hero-numbers}

Measured against `masaccio/numbers-parser` (`93` valid + `14` negative fixtures; `.pages` and `.key` are not supported). Ground truth is generated by `numbers-parser` itself.

| Tool | Valid OK | Neg Rej | Dir Pkg | Tables Exact | Cell Exact / Equiv | Merge Spans | p50 / p95 (ms) ↓ | Sum (ms) ↓ | Peak RSS (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Markitai (`025421bf`)** | 92/93 (98.9%) | 12/14* | **4/4** | 92/92 | 0.9464 / 0.9963 | **52/52** (14/14) | **0.57 / 3.23** | **160.1** | **172.5** |
| `numbers-parser 4.23.2` | **93/93 (100.0%)** | **14/14** | **4/4** | **93/93** | **1.0000 / 1.0000** | **52/52** (14/14) | 9.14 / 52.90 | 2,603.1 | 515.4 |

*\*On the 14 negative fixtures, Markitai rejects all 12 corrupt, encrypted, and missing-metadata packages, while decoding 2 older legacy fixtures (`pre-bnc.numbers` and `issue-17.numbers`) that `numbers-parser` rejects; 1 valid fixture (`issue-32.numbers`) returns an unsupported IWA block type error.*

### Lightweight Markup (`n=23`) & Structured Data (`n=42`) {#hero-markup-structured}

| Format | Fixtures | Markitai Quality | Markitai Security / Neg | Markitai p50 (ms) ↓ | Best Peer Reference | Peer p50 (ms) ↓ |
|---|---:|---|---|---:|---|---:|
| `RST` | 6 | `0.8915` S3-F1 / `0.9967` H-F1 / `1.0000` Syn | **`2/2` LFI clean** | **0.081** | `docutils` `0.8706`; `pypandoc*` `1.0000` *(LFI `1/2`)* | 5.741 / 36.891 |
| `Org` | 6 | `0.8222` S3-F1 / `0.8491` H-F1 / `1.0000` Syn | **`2/2` LFI/drawer clean** | **0.079** | `pypandoc*` `1.0000` (`2/2` LFI) | 31.398 |
| `TeX` | 11 | `0.7215` S3-F1 / `0.9825` H-F1 / `1.0000` Syn | **`2/2` LFI clean** | **0.090** | `pypandoc*` `1.0000` *(1/11 err, `0.9375` Syn)* | 31.237 |
| `CSV/TSV` | 10 | **`10/10` exact** (`tr=1.0000`) | Bounded quote/width | **0.053** | `markitdown` `7/10` (`tr=0.9600`) | 1.944 |
| `IPYNB` | 7 | **`1.0000` TR**, `0.7478` F1, `2/2` imgs | **`1/1` ANSI/`\r` clean** | **0.086** | `nbconvert*` `1.0000` *(ANSI `0/1`)*; `pypandoc` `0.8788` | 1.076 / 31.518 |
| `JSON` | 7 | **`5/5` exact** (`tr=1.0000`) | **`2/2` depth-cap rej** | **0.055** | `markitdown` `4/5` *(neg `0/2`)* | 1.910 |
| `XML` | 7 | **`4/4` exact**, raw `_` `1.00` | **`3/3` XXE/depth rej** | **0.072** | `markitdown` `3/4` *(neg `0/3`)* | 2.083 |
| `TXT` | 11 | **`11/11` exact** *(8 charsets + BOM)* | Truncated-BOM safe | **0.050** | `markitdown` `9/11` | 2.058 |

*\*`pypandoc` serves as the reference Markdown generator for `RST`/`Org`/`TeX` S3-F1, and `nbconvert` for `IPYNB` S3-F1.*

## What Improved Since Baseline (`84fdad67` → `025421bf`) {#before-vs-after}

Paired interleaved comparison inside the same session across all `317` fixtures:

- **EPUB `40/42 → 42/42` valid OK (`0` errors):** Filtering `META-INF/container.xml` `<rootfile>` entries by `application/oebps-package+xml` fixed `epub_pandoc_rootfile-pdf-first`, and handling `image/svg+xml` spine items fixed `epub_w3c_cnt-svg-support` (Spine NID `0.9678 → 0.9694`, S3-F1 `0.9264 → 0.9300`, RSS `60.4 → 58.0 MiB`).
- **Email `.msg` body `0.8148 → 1.0000` & traversal-clean labels:** Preferring rich `PidTagHtml` over stub `PidTagBody` (`msg_01`), emitting `Cc:` in Markdown headers, recursively extracting forwarded `ATTACH_EMBEDDED_MSG` (method 5) attachments (`msg_07`), and sanitizing path-traversal display labels raised synthetic security cleanliness to `11/12 → 12/12` on synthetic `.eml` (out of `92` total `.eml`) and `8/9 → 9/9` on valid `.msg`.
- **Apple `.numbers` `88/93 → 92/93` valid, `1/4 → 4/4` directory packages, `44/52 → 52/52` merges:** Fixed two-corner `Some(36)` merge-range ASTs in `vendor/iwork` (`12/14 → 14/14` merge files) and added bounded nested `Index.zip` container support (`neg_rejected` also rose `11/14 → 12/14` by rejecting missing `Metadata/Properties.plist`).
- **Markup & Structured fidelity jumps:** Stripped Org `:PROPERTIES:` drawers (`Sec 1/2 → 2/2`, F1 `0.8068 → 0.8222`), rendered RST `.. list-table::` / `.. csv-table::` into GFM tables (`0.8734 → 0.8915`), rendered spanned/booktabs TeX tables as clean HTML `<table>` (`0.6355 → 0.7215`), converted IPYNB `text/html` DataFrame outputs (`TR 0.9500 → 1.0000`, F1 `0.7251 → 0.7478`), and stopped over-escaping intraword underscores in XML (`Product_0`: `0.00 → 1.00`).
- **Flat latency:** Multi-fixture and larger corpora stayed within `0.93×–1.01×` matched median latency (`ipynb 0.93×`, `eml 0.96×`, `epub 1.00×`, `msg 1.00×`, `numbers 1.01×`, `csv 1.01×`), while micro-fixtures under `0.1 ms` added `0.001–0.025 ms` from richer table/drawer parsing.

<BenchmarkChart id="format-before-after" />

<details>
<summary>Full matched-fixture 84fdad67 → 025421bf audit table (all 12 formats)</summary>

| Format | Fixtures | Key Quality Delta (`84fdad67` → `025421bf`) | Newly OK / Err | p50 ms (B → A) | Sum ms (B → A) | Matched Ratio | Peak RSS MiB (B → A) |
|---|---:|---|---:|---:|---:|---:|---:|
| `epub` | 43 | OK 40→**42**/42; NID 0.9678→**0.9694**; S3-F1 0.9264→**0.9300**; OPF 0.9938→**0.9940** | +2 / -0 | 0.269 → 0.266 | 110.8 → 112.3 | 1.00× | 60.4 → **58.0** |
| `eml` | 92 | OK 92→92/92; Body 1.0000→1.0000; Sec 11/12→**12/12** | +0 / -0 | 0.064 → 0.062 | 6.5 → 6.4 | 0.96× | 12.9 → 12.9 |
| `msg` | 10 | Body 0.8148→**1.0000**; Hdr 1.0000→1.0000; CID 2/2→2/2; Sec 8/9→**9/9** | +0 / -0 | 0.131 → 0.130 | 1.2 → 1.2 | 1.00× | 12.6 → 12.9 |
| `numbers` | 107 | Valid 88/93→**92/93**; Dir 1/4→**4/4**; Merges 44/52→**52/52**; CellEq 0.9963→0.9963 | +4 / -1* | 0.543 → 0.566 | 152.3 → 160.1 | 1.01× | 167.2 → 172.5 |
| `rst` | 6 | F1 0.8734→**0.8915**; H-F1 0.9967→0.9967; Sec 2/2→**2/2** | +0 / -0 | 0.080 → 0.081 | 0.6 → 0.7 | 1.19× | 9.7 → 9.8 |
| `org` | 6 | F1 0.8068→**0.8222**; H-F1 0.8491→0.8491; Sec 1/2→**2/2** | +0 / -0 | 0.074 → 0.079 | 0.6 → 0.6 | 1.04× | 9.1 → 9.2 |
| `tex` | 11 | F1 0.6355→**0.7215**; H-F1 0.9825→0.9825; Sec 2/2→**2/2** | +0 / -0 | 0.068 → 0.090 | 1.0 → 1.1 | 1.15× | 9.5 → 9.7 |
| `csv` | 10 | Exact 10/10→10/10 | +0 / -0 | 0.058 → 0.053 | 2.2 → 2.4 | 1.01× | 9.9 → 11.2 |
| `ipynb` | 7 | TR 0.9500→**1.0000**; F1 0.7251→**0.7478**; Imgs 2/2 | +0 / -0 | 0.093 → 0.086 | 0.6 → 0.7 | 0.93× | 9.7 → 11.1 |
| `json` | 7 | Exact 5/5→5/5; Neg 2/2 | +0 / -0 | 0.040 → 0.055 | 3.4 → 3.3 | 1.20× | 15.6 → 14.2 |
| `xml` | 7 | Exact 4/4→4/4; Large30KB raw `_` 0.00→**1.00**; Neg 3/3 | +0 / -0 | 0.047 → 0.072 | 0.3 → 0.4 | 1.28× | 9.1 → 9.3 |
| `txt` | 11 | Exact 11/11→11/11 | +0 / -0 | 0.038 → 0.050 | 0.5 → 0.6 | 1.42× | 8.6 → 8.6 |

*\*The `-1` newly errored fixture is `numbers_invalid-missing`, a negative test fixture now correctly rejected for missing `Metadata/Properties.plist` (`Neg Rej 11/14 → 12/14`).*

</details>

## Full Results {#full-results}

Expand any format family below for complete per-tool metrics, latency quantiles, and peak RSS.

### EPUB (`43` Fixtures) {#epub-results}

<details>
<summary>12 W3C + 8 IDPF + 4 Pandoc + 9 Gutenberg EN/ZH/JA + 10 Synthetic EPUB3 (all 5 configurations)</summary>

Markitai embeds patched `anydoc 0.2.4` plus OPF metadata extraction, cover deduplication, `<ruby>` `base(reading)` support, book-wide numbered footnotes, and SVG spine handling; unpatched `anydoc-stock 0.2.4` is benchmarked alongside to isolate the patch uplift (`+0.0692` Spine NID, `+0.0778` S3-F1, `+0.3056` Heading F1, `0.0000 → 0.9940` OPF metadata).

| Tool | OK / Err | Neg Rej | Spine NID | S3-F1 | Heading F1 | OPF Meta | Gutenberg NID / F1 | W3C/IDPF F1 | p50 ms | p95 ms | Sum ms | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **42/0** | 1/1 | **0.9694** | **0.9300** | **0.9883** | **0.9940** | **0.9998 / 0.9998** | **0.9574** | 0.27 | **15.31** | 112.3 | 58.0 |
| `markitai-baseline-84fdad67` | 40/2 | 1/1 | 0.9678 | 0.9264 | 0.9883 | 0.9938 | 0.9998 / 0.9998 | 0.9549 | 0.27 | 15.14 | **110.8** | 60.4 |
| `anydoc-stock` | 41/1 | 1/1 | 0.9002 | 0.8522 | 0.6827 | 0.0000 | 0.9998 / 0.9998 | 0.9001 | **0.23** | 24.29 | 158.8 | **57.8** |
| `markitdown` | 41/1 | 1/1 | 0.7468 | 0.7086 | 0.9832 | 0.3110 | 0.9996 / 0.9996 | 0.6584 | 3.72 | 133.00 | 1110.2 | 164.4 |
| `pypandoc` | 41/1 | 1/1 | 0.9276 | 0.9117 | 0.7283 | 0.0000 | 0.9754 / 0.9754 | 0.8712 | 33.78 | 305.73 | 4041.9 | 338.1 |

</details>

### Email — `.eml` (`92`) & Outlook `.msg` (`10`) {#email-results}

<details>
<summary>Synthetic RFC/CID/Charset + 80 SpamAssassin easy_ham (.eml) and MS-OXMSG CFB (.msg)</summary>

See [Email (EML and MSG)](./formats.md#email-eml-and-msg) for Markitai's header, CID, attachment, and resource-bound contracts.

#### `.eml` (`92` Fixtures: `12` Synthetic + `80` SpamAssassin `easy_ham`)

Header, Body Term, CID, Attachment, and Security checks run on the `12` synthetic `.eml` fixtures; `SA F1 vs stdlib` runs on the `80` SpamAssassin `easy_ham` emails (`0.9586` for Markitai).

| Tool | OK / Err | Header (12 synth) | Body Term (12 synth) | CID Bound | Attach Recall | Sec Clean (12 synth) | SA F1 vs stdlib (80) | p50 ms | p95 ms | Sum ms | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **92/0** | **1.0000** | **1.0000** | **2/2** | **1.0000** | **12/12** | 0.9586 | **0.062** | 0.125 | **6.4** | **12.9** |
| `markitai-baseline-84fdad67` | 92/0 | 1.0000 | 1.0000 | 2/2 | 1.0000 | 11/12 | 0.9586 | 0.064 | **0.123** | 6.5 | 12.9 |
| `stdlib-email-html2text` | 92/0 | 1.0000 | 0.9583 | 1/2 | 1.0000 | 10/12 | 1.0000 | 0.499 | 1.017 | 50.2 | 21.4 |

#### `.msg` (`10` Synthetic MS-OXMSG CFB: HTML/Plain, CID, LZFu `\fromhtml1`, MELA RTF, CJK, Embedded MSG)

| Tool | OK / Err | Neg Rej | Header Exact | Body Term Recall | CID Bound | Attach Recall | Sec Clean | p50 ms | p95 ms | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | **9/0** | **1/1** | **1.0000** | **1.0000** | **2/2** | **1.0000** | **9/9** | **0.130** | 0.188 | 12.9 |
| `markitai-baseline-84fdad67` | 9/0 | 1/1 | 1.0000 | 0.8148 | 2/2 | 1.0000 | 8/9 | 0.131 | **0.186** | **12.6** |
| `extract-msg` | 9/0 | 1/1 | 0.3448 | 0.6667 | 0/2 | 1.0000 | 8/9 | 1.392 | 13.534 | 51.2 |
| `markitdown` | 9/0 | 0/1 | 0.8966 | 0.2593 | 0/2 | 0.0000 | 8/9 | 2.015 | 2.259 | 96.4 |

</details>

### Apple `.numbers` (`107` Fixtures; `.numbers` Only) {#numbers-results}

<details>
<summary>93 valid + 14 negative fixtures from masaccio/numbers-parser (MIT)</summary>

> [!NOTE]
> **Format scope:** Markitai converts **Apple `.numbers` spreadsheets only** (ZIP archives and directory packages via vendored `iwork`; see [Numbers tables](./numbers.md#scope-and-value-formatting)). Apple `.pages` and `.key` documents are not supported.

| Tool | Valid OK | Neg Rej | Dir Pkg | Tables Exact | Cell Exact | Cell Equiv | Merge Spans | Merge Files | p50 ms | p95 ms | Sum ms | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 92/93 (98.9%) | 12/14 | **4/4** | 92/92 | 0.9464 | 0.9963 | **52/52** | **14/14** | 0.57 | **3.23** | 160.1 | 172.5 |
| `markitai-baseline-84fdad67` | 88/93 (94.6%) | 11/14 | 1/4 | 88/88 | 0.9464 | 0.9963 | 44/52 | 12/14 | **0.54** | 3.40 | **152.3** | **167.2** |
| `numbers-parser` | **93/93 (100.0%)** | **14/14** | **4/4** | **93/93** | **1.0000** | **1.0000** | **52/52** | **14/14** | 9.14 | 52.90 | 2603.1 | 515.4 |

</details>

### Lightweight Markup (`RST`, `Org`, `TeX`) & Structured Data (`CSV`, `IPYNB`, `JSON`, `XML`, `TXT`) {#markup-structured-results}

<details>
<summary>Full per-format tables for RST, Org, TeX, CSV/TSV, IPYNB, JSON, XML, and 8-charset TXT</summary>

See [Markup (RST, Org and TeX)](./formats.md#markup-rst-org-and-tex) and [Document formats](./formats.md#implemented-readers) for Markitai's security and fallback rules.

#### Lightweight Markup (`RST` `6`, `Org` `6`, `TeX` `11`)

| Format | Tool | OK / Err | S3-F1 vs Pandoc | Heading F1 | Syn Recall | Warn Fallback | Sec No-Leak | p50 ms | p95 ms | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rst` | **`markitai-025421bf`** | 6/0 | 0.8915 | 0.9967 | **1.0000** | **1/1** | **2/2** | 0.081 | 0.192 | 9.8 |
| `rst` | `markitai-baseline-84fdad67` | 6/0 | 0.8734 | 0.9967 | 1.0000 | 1/1 | 2/2 | **0.080** | **0.170** | **9.7** |
| `rst` | `pypandoc` *(ref)* | 6/0 | *1.0000* | *1.0000* | 1.0000 | 0/1 | 1/2 | 36.891 | 55.445 | 118.2 |
| `rst` | `docutils` | 6/0 | 0.8706 | 0.9903 | 1.0000 | 1/1 | 2/2 | 5.741 | 28.194 | 44.7 |
| `org` | **`markitai-025421bf`** | 6/0 | 0.8222 | 0.8491 | **1.0000** | **1/1** | **2/2** | 0.079 | 0.176 | 9.2 |
| `org` | `markitai-baseline-84fdad67` | 6/0 | 0.8068 | 0.8491 | 1.0000 | 1/1 | 1/2 | **0.074** | **0.165** | **9.1** |
| `org` | `pypandoc` *(ref)* | 6/0 | *1.0000* | *1.0000* | 1.0000 | 0/1 | 2/2 | 31.398 | 49.948 | 119.5 |
| `tex` | **`markitai-025421bf`** | **11/0** | 0.7215 | 0.9825 | **1.0000** | **1/1** | **2/2** | 0.090 | **0.193** | 9.7 |
| `tex` | `markitai-baseline-84fdad67` | 11/0 | 0.6355 | 0.9825 | 1.0000 | 1/1 | 2/2 | **0.068** | 0.203 | **9.5** |
| `tex` | `pypandoc` *(ref)* | 10/1 | *1.0000* | *1.0000* | 0.9375 | 1/1 | 2/2 | 31.237 | 43.607 | 118.7 |

#### Structured Data (`CSV/TSV` `10`, `IPYNB` `7`, `JSON` `7`, `XML` `7`, `TXT` `11`)

| Format | Tool | OK / Err | Neg Rej | Exact / Clean | Term Recall / S3-F1 | Images | p50 ms | p95 ms | Sum ms | Peak RSS (MiB) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `csv` | **`markitai-025421bf`** | 10/0 | n/a | **10/10** | `tr=1.0000` | n/a | **0.053** | 1.096 | 2.4 | 11.2 |
| `csv` | `markitai-baseline-84fdad67` | 10/0 | n/a | 10/10 | `tr=1.0000` | n/a | 0.058 | **0.960** | **2.2** | **9.9** |
| `csv` | `markitdown` | 10/0 | n/a | 7/10 | `tr=0.9600` | n/a | 1.944 | 21.630 | 55.2 | 108.8 |
| `ipynb` | **`markitai-025421bf`** | 7/0 | n/a | **1/1** | `tr=1.0000`, `f1=0.7478` | **2/2** | **0.086** | 0.199 | 0.7 | 11.1 |
| `ipynb` | `markitai-baseline-84fdad67` | 7/0 | n/a | 1/1 | `tr=0.9500`, `f1=0.7251` | 2/2 | 0.093 | **0.130** | **0.6** | **9.7** |
| `ipynb` | `nbconvert` *(ref)* | 7/0 | n/a | 0/1 | `tr=1.0000`, `f1=1.0000` | 2/2 | 1.076 | 1.778 | 7.8 | 72.0 |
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

## Methodology and Fairness {#methodology}

<details>
<summary>Tool versions, licenses, isolation protocol, and metric definitions</summary>

All tools ran in one single-session interleaved run (`rounds=3`, `warmup=2`, `TZ=UTC`, isolated `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`) on `Darwin arm64` (18 cores) using `rustc 1.100.1` and Python `3.13.18`.

| Tool | Version / Commit | Runtime & License |
|---|---|---|
| `markitai-025421bf` | `025421bfaee8` (clean, `git_dirty=false`) | Rust library-only (`markitai-core`, `default-features=false`), `LicenseRef-MITNC-1.0` |
| `markitai-baseline-84fdad67` | `84fdad67aee8` (clean, `git_dirty=false`) | Rust library-only (`markitai-core`, `default-features=false`), `LicenseRef-MITNC-1.0` |
| `anydoc-stock` | `anydoc 0.2.4` (unpatched crates.io) | Rust native binary, MIT |
| `markitdown` | `0.1.10` | Python, MIT |
| `pypandoc` | `pypandoc 1.17` + native arm64 `pandoc 3.15` | Python wrapper + Haskell CLI, GPL-2.0+ *(local peer only)* |
| `numbers-parser` | `4.23.2` | Python, MIT |
| `extract-msg` | `0.59.0` + `html2text 2025.4.15` | Python, GPL-3.0 *(local peer only)* |
| `nbconvert` | `7.18.0` + `nbformat 5.11.1` | Python, BSD-3-Clause |
| `docutils` | `0.23.2` + `html2text 2025.4.15` | Python, Public Domain / BSD-2 |
| `stdlib-email-html2text` | CPython `3.13.18` + `html2text 2025.4.15` | Python, PSF / GPL-3.0 *(local peer only)* |

- **Metric definitions & scorer scope:** `Spine NID` measures normalized indel distance across EPUB spine reading order; `OPF Meta` measures normalized title/author/language/date coverage; `Cell Equiv` compares numeric/date values modulo formatting differences while `Cell Exact` requires exact rendered text; `Neg Rej` counts explicit error returns on corrupt, encrypted, XXE, or depth-bomb fixtures. On synthetic `.eml` (`12` of `92`) and `.msg` (`9` valid), `Header` checks case-insensitive substring presence across rendered Markdown plus metadata, `Body Term` checks substring presence across rendered Markdown, `CID Bound` counts non-`cid:` Markdown image links up to the expected CID count (without validating exact asset-map bindings), and `Sec Clean` / `Sec No-Leak` verify absence of forbidden canary/traversal substrings (`../`, canary tokens) in rendered Markdown rather than syscall-tracing file reads. See [Conversion performance](./performance.md) for CLI concurrency and caching behavior.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>Tier 1: Run the in-repository CI regression gates</summary>

Markitai ships two deterministic synthetic CI gates in `crates/markitai-core/tests/` with zero third-party copyrighted files and zero network access:

- **`mail_numbers_gate.rs` (5 tests):** SHA-256-locked `.eml`/`.msg` multipart, CID, LZFu `\fromhtml1`, forwarded embedded `.msg`, path-traversal label sanitization, Apple `.numbers` two-corner merges, bounded nested `Index.zip` packages, negative/encrypted/zip-bomb rejections, and ABBA linear scaling.
- **`markup_structured_gate.rs` (9 tests):** `IPYNB` HTML DataFrame priority/XSS/ANSI/images, `RST` `list-table`/`csv-table`, `Org` `:PROPERTIES:` drawers and headings, `TeX` spanned tables, local canary LFI rejection across all 3 markup formats, `CSV`/`TSV` RFC 4180, `JSON` depth cap, `XML` XXE/billion-laughs/depth cap, 8-charset `TXT`, and ABBA linear scaling.

```sh
# 5-test Email (.eml/.msg) & Apple .numbers CI gate
cargo test -p markitai-core --locked mail_numbers_gate

# 9-test Markup (RST/Org/TeX) & Structured (CSV/IPYNB/JSON/XML/TXT) CI gate
cargo test -p markitai-core --locked markup_structured_gate
```

</details>

<details>
<summary>Tier 2: External public datasets, isolated peers, and SHA-256 provenance digests</summary>

Third-party fixtures and GPL-2.0+/GPL-3.0 benchmark peers (`pandoc`, `extract-msg`, `html2text`) are never committed to the repository. Reproduce Tier 2 locally by installing optional peers into isolated local `.venv`s and fetching the pinned public sources below:

| Dataset | Upstream Source | Pinned Revision / Digest | License |
|---|---|---|---|
| Apple `.numbers` (`107`) | `github.com/masaccio/numbers-parser` | `f842a3f1887b` | MIT |
| W3C EPUB 3 Tests (`12`) | `github.com/w3c/epub-tests` | `eb2a2eb0ba49` | W3C / CC-BY-4.0 |
| IDPF EPUB Testsuite (`8`) | `github.com/IDPF/epub-testsuite` | `61b54461cb6f` | BSD-3-Clause |
| Pandoc EPUB / Markup / IPYNB | `github.com/jgm/pandoc` | `94dc4a9f4f27` | GPL-2.0-or-later *(local only)* |
| SpamAssassin `easy_ham` (`80`) | Apache SpamAssassin public corpus | `2b7b65904bcfcc31` (tar SHA-256) | Apache-2.0 / Public |

Complete run provenance digests (`Darwin arm64`):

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
