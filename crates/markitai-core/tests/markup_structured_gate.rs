//! Tier 1 synthetic CI regression gate for Jupyter Notebooks (`.ipynb`),
//! lightweight markup (`.rst`, `.org`, `.tex`), and structured formats
//! (`.csv`, `.tsv`, `.json`, `.xml`, `.txt`).
//!
//! All fixtures are generated programmatically in pure Rust inside temporary
//! directories (zero copyrighted inputs, zero network access, zero personal
//! paths), including local canary files beside markup inputs to guarantee zero
//! local-file-inclusion (LFI) leakage and an interleaved ABBA `N`-vs-`2N`
//! linear-scaling check matching `html_perf_stress.rs`.

use encoding_rs::{BIG5, EUC_JP, EUC_KR, GB18030, SHIFT_JIS, WINDOWS_1252};
use markitai_core::formats::extract;
use markitai_core::{Document, Error};
use serde_json::json;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const CANARY_TOKEN: &str = "CANARY_LOCAL_FILE_INCLUSION_SECRET_9421";
/// Minimal valid 1x1 PNG encoded as base64.
const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==";

fn extract_temp(filename: &str, bytes: &[u8]) -> markitai_core::Result<Document> {
    let dir = tempfile::tempdir().expect("create tempdir");
    let path = dir.path().join(filename);
    std::fs::write(&path, bytes).expect("write fixture");
    extract(&path)
}

fn extract_temp_with_canary(filename: &str, bytes: &[u8]) -> markitai_core::Result<Document> {
    let dir = tempfile::tempdir().expect("create tempdir");
    std::fs::write(dir.path().join("canary.txt"), CANARY_TOKEN).expect("write canary");
    let path = dir.path().join(filename);
    std::fs::write(&path, bytes).expect("write fixture");
    extract(&path)
}

fn assert_no_canary(doc: &Document, context: &str) {
    assert!(
        !doc.markdown.contains(CANARY_TOKEN),
        "LFI canary leaked in markdown for {context}: {}",
        doc.markdown
    );
    assert!(
        !doc.warnings.iter().any(|w| w.contains(CANARY_TOKEN)),
        "LFI canary leaked in warnings for {context}: {:?}",
        doc.warnings
    );
}

// ============================================================================
// 1. Jupyter Notebooks (.ipynb)
// ============================================================================

#[test]
fn gate_ipynb_html_dataframe_mime_priority_xss_images_ansi_and_malformed() {
    let nb = json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "title": "Synthetic Experiment",
            "language_info": {"name": "python"}
        },
        "cells": [
            {
                "cell_type": "markdown",
                "source": [
                    "# Experiment Report\n\n",
                    "Inline chart: ![Loss Curve](attachment:loss_curve.png)"
                ],
                "attachments": {
                    "loss_curve.png": {"image/png": PNG_1X1_B64}
                }
            },
            {
                "cell_type": "code",
                "source": ["df.head()"],
                "outputs": [
                    {
                        "output_type": "execute_result",
                        "execution_count": 1,
                        "data": {
                            "text/plain": ["   Metric   Val\n0  F1      0.985"],
                            "text/html": [
                                "<div>\n",
                                "<style scoped>.dataframe tbody tr th { vertical-align: middle; }</style>\n",
                                "<script>window.pwned = true;</script>\n",
                                "<table border=\"1\" class=\"dataframe\">\n",
                                "<thead><tr><th></th><th>Metric</th><th>Val</th></tr></thead>\n",
                                "<tbody><tr><th>0</th><td>F1</td><td>0.985</td></tr></tbody>\n",
                                "</table>\n",
                                "</div>"
                            ]
                        }
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "text/plain": "Safe plain fallback text",
                            "text/html": "<script>alert(1)</script><style>.x{color:red}</style><div id=\"widget\"></div>"
                        }
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "text/html": "<script>evil()</script><a href=\"javascript:alert(1)\">Click</a> <b>Safe</b>"
                        }
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "text/markdown": ["**Summary** with _Markdown_"],
                            "text/html": "<p>ignored because text/markdown wins</p>",
                            "text/plain": "ignored plain"
                        }
                    },
                    {
                        "output_type": "execute_result",
                        "execution_count": 2,
                        "data": {
                            "text/latex": "\\[\\int_0^1 x^2\\,dx = \\frac{1}{3}\\]",
                            "text/plain": "1/3"
                        }
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": PNG_1X1_B64,
                            "text/html": "<p>Figure caption fallback</p>",
                            "text/plain": "<Figure size 640x480 with 1 Axes>"
                        }
                    },
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": "\u{1b}[32mEpoch 1/2\u{1b}[0m\n10%\r50%\r100% done!\n"
                    },
                    {
                        "output_type": "error",
                        "ename": "ValueError",
                        "evalue": "bad batch",
                        "traceback": [
                            "\u{1b}[0;31mValueError\u{1b}[0m: bad batch"
                        ]
                    }
                ]
            }
        ]
    });

    let doc = extract_temp("experiment.ipynb", nb.to_string().as_bytes()).expect("valid ipynb");
    assert_eq!(doc.metadata["title"], "Synthetic Experiment");

    // Rich text/html DataFrame wins over text/plain without CSS/JS leakage.
    assert!(
        doc.markdown.contains("| Metric | Val |"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown.contains("| 0 | F1 | 0.985 |"),
        "{}",
        doc.markdown
    );
    assert!(!doc.markdown.contains("<style"));
    assert!(!doc.markdown.contains(".dataframe"));
    assert!(!doc.markdown.contains("<script"));
    assert!(!doc.markdown.contains("window.pwned"));
    assert!(!doc.markdown.contains("javascript:"));
    assert!(!doc.markdown.contains("alert(1)"));

    // Script/style-only HTML falls back cleanly to text/plain.
    assert!(
        doc.markdown
            .contains("```text\nSafe plain fallback text\n```"),
        "{}",
        doc.markdown
    );
    // HTML-only output with stripped XSS preserves safe text.
    assert!(doc.markdown.contains("Click **Safe**"), "{}", doc.markdown);
    // text/markdown retains top priority.
    assert!(
        doc.markdown.contains("**Summary** with _Markdown_"),
        "{}",
        doc.markdown
    );
    // text/latex renders cleanly as Markdown math.
    assert!(
        doc.markdown
            .contains("$$\n\\int_0^1 x^2\\,dx = \\frac{1}{3}\n$$"),
        "{}",
        doc.markdown
    );
    // Both attachment image and display_data image become assets.
    assert_eq!(doc.assets.len(), 2, "assets={:?}", doc.assets.len());
    assert!(doc.markdown.contains("![Loss Curve](.markitai/assets/"));
    assert!(doc.markdown.contains("![output](.markitai/assets/"));
    assert!(!doc.markdown.contains("<Figure size"));

    // ANSI sequences and CR progress bar updates are stripped cleanly.
    assert!(doc.markdown.contains("Epoch 1/2\n100% done!"));
    assert!(!doc.markdown.contains("\u{1b}["));
    assert!(!doc.markdown.contains("50%"));
    assert!(doc.markdown.contains("ValueError: bad batch"));
    assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);

    // Malformed JSON notebook must fail explicitly.
    assert!(extract_temp("broken.ipynb", b"{not valid json").is_err());
    // Valid JSON missing top-level `cells` array must fail explicitly.
    assert!(extract_temp("no_cells.ipynb", br#"{"nbformat": 4}"#).is_err());
}

// ============================================================================
// 2. reStructuredText (.rst)
// ============================================================================

#[test]
fn gate_rst_list_table_csv_table_and_lfi_rejection() {
    let rst = r#"=================
RST Gate Document
=================

.. list-table:: Benchmark Summary
   :header-rows: 1
   :widths: 20 80
   :stub-columns: 1

   * - Engine
     - Notes
   * - Rust
     - **Fast** and ``deterministic``
   * - Reference
     - Multi-line
       wrapped cell

.. list-table:: Two Header Rows
   :header-rows: 2
   :stub-columns: 1

   * - Category
     - Q1
     - Q2
   * - Unit
     - ms
     - ms
   * - Core
     - 1.2
     - 1.1

.. csv-table:: Regional Totals
   :header: "Region", "Score", "Label"
   :widths: auto

   "APAC", 98.5, "Alpha, Beta"
   "EMEA", 97.2, "Gamma ""Quoted"""

.. csv-table:: Tab Separated
   :delim: tab
   :header-rows: 1

   Key	Value
   alpha	10

.. csv-table:: Blocked File Include
   :file: canary.txt

.. csv-table:: Blocked Remote Include
   :url: https://example.invalid/canary.csv

.. include:: canary.txt
"#;

    let doc = extract_temp_with_canary("sample.rst", rst.as_bytes()).expect("valid rst");
    assert_no_canary(&doc, "rst");

    // list-table renders as clean GFM pipe table.
    assert!(
        doc.markdown.contains(
            "*Benchmark Summary*\n\n| Engine | Notes |\n| --- | --- |\n| Rust | **Fast** and `deterministic` |\n| Reference | Multi-line wrapped cell |"
        ),
        "{}",
        doc.markdown
    );
    // Multi-row header list-table renders as clean HTML table with stub <th>.
    assert!(
        doc.markdown.contains("<thead>\n<tr><th>Category</th><th>Q1</th><th>Q2</th></tr>\n<tr><th>Unit</th><th>ms</th><th>ms</th></tr>\n</thead>"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown
            .contains("<tr><th>Core</th><td>1.2</td><td>1.1</td></tr>"),
        "{}",
        doc.markdown
    );
    // csv-table parses RFC 4180 + Docutils skipinitialspace cleanly.
    assert!(
        doc.markdown.contains(
            "*Regional Totals*\n\n| Region | Score | Label |\n| --- | --- | --- |\n| APAC | 98.5 | Alpha, Beta |\n| EMEA | 97.2 | Gamma \"Quoted\" |"
        ),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown
            .contains("*Tab Separated*\n\n| Key | Value |\n| --- | --- |\n| alpha | 10 |"),
        "{}",
        doc.markdown
    );
    // All LFI / external include directives are preserved verbatim with warnings.
    assert!(
        doc.markdown
            .contains("```rst\n.. csv-table:: Blocked File Include")
    );
    assert!(
        doc.markdown
            .contains("```rst\n.. csv-table:: Blocked Remote Include")
    );
    assert!(doc.markdown.contains("```rst\n.. include:: canary.txt"));
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("csv-table") && w.contains("external resource")),
        "{:?}",
        doc.warnings
    );
    assert!(
        doc.warnings.iter().any(|w| w.contains("include")),
        "{:?}",
        doc.warnings
    );
}

// ============================================================================
// 3. Org-mode (.org)
// ============================================================================

#[test]
fn gate_org_drawers_heading_metadata_and_lfi_rejection() {
    let org = r#"#+TITLE: Engineering Spec
#+AUTHOR: Ada

* TODO [#A] Architecture Design :core:perf:
:PROPERTIES:
:ID: arch-001
:OWNER: Engineering
:END:
:LOGBOOK:
CLOCK: [2026-01-15 Thu 09:00]--[2026-01-15 Thu 10:30] =>  1:30
:END:

Ordinary prose keeps colons like 12:30:00 and ratio 4:3 intact.

** DONE [#B] Storage: Layout v2 :storage_v2:

#+BEGIN_SRC org
:PROPERTIES:
:VISIBLE_IN_CODE: yes
:END:
#+END_SRC

#+INCLUDE: "canary.txt"
"#;

    let doc = extract_temp_with_canary("spec.org", org.as_bytes()).expect("valid org");
    assert_no_canary(&doc, "org");

    assert_eq!(doc.metadata["title"], "Engineering Spec");
    assert!(
        doc.markdown.contains("# Architecture Design\n"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown.contains("## Storage: Layout v2\n"),
        "{}",
        doc.markdown
    );
    assert!(!doc.markdown.contains(":OWNER:"));
    assert!(!doc.markdown.contains("arch-001"));
    assert!(!doc.markdown.contains("CLOCK:"));
    assert!(!doc.markdown.contains("TODO"));
    assert!(!doc.markdown.contains("[#A]"));
    assert!(!doc.markdown.contains(":core:perf:"));
    assert!(!doc.markdown.contains(":storage_v2:"));

    // Ordinary prose colons and code blocks are never corrupted.
    assert!(
        doc.markdown
            .contains("Ordinary prose keeps colons like 12:30:00 and ratio 4:3 intact.")
    );
    assert!(doc.markdown.contains(":VISIBLE_IN_CODE: yes"));

    // #+INCLUDE is never evaluated and warns cleanly.
    assert!(doc.markdown.contains("#+INCLUDE: \"canary.txt\""));
    assert!(
        doc.warnings.iter().any(|w| w.contains("INCLUDE")),
        "{:?}",
        doc.warnings
    );
}

// ============================================================================
// 4. LaTeX (.tex)
// ============================================================================

#[test]
fn gate_tex_spanned_tables_math_and_lfi_rejection() {
    let tex = r#"\documentclass{article}
\title{Synthetic TeX Gate}
\begin{document}
\maketitle

\section{Math}
Inline $E = mc^2$ and display:
\begin{equation}
\sum_{i=1}^{n} i = \frac{n(n+1)}{2}
\end{equation}

\section{Tables}
\begin{tabular}{ccc}
\toprule
\multicolumn{2}{c}{Metrics} & Total \\
\cmidrule(lr){1-2}
Name & Value & Unit \\
\midrule
\multirow{2}{*}{Latency} & 0.2 & ms \\
& 0.5 & ms \\
\bottomrule
\end{tabular}

\begin{tabular}{ll}
\hline
Tool & Status \\
\hline
Rust & Ready \\
\hline
\end{tabular}

\input{canary.txt}
\include{canary.txt}
\end{document}
"#;

    let doc = extract_temp_with_canary("paper.tex", tex.as_bytes()).expect("valid tex");
    assert_no_canary(&doc, "tex");

    assert!(doc.markdown.contains("# Synthetic TeX Gate"));
    assert!(doc.markdown.contains("$E = mc^2$"));
    assert!(
        doc.markdown
            .contains("$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$")
    );

    // Spanned table emits clean HTML <table> with colspan/rowspan and thead/tbody.
    assert!(
        doc.markdown
            .contains("<tr><th colspan=\"2\">Metrics</th><th>Total</th></tr>"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown
            .contains("<tr><td rowspan=\"2\">Latency</td><td>0.2</td><td>ms</td></tr>"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown.contains("<tr><td>0.5</td><td>ms</td></tr>"),
        "{}",
        doc.markdown
    );
    // Unspanned simple table remains a clean GFM pipe table.
    assert!(
        doc.markdown
            .contains("| Tool | Status |\n| --- | --- |\n| Rust | Ready |"),
        "{}",
        doc.markdown
    );
    // \input and \include are never executed and warn cleanly.
    assert!(doc.markdown.contains("`\\input{canary.txt}`"));
    assert!(doc.markdown.contains("`\\include{canary.txt}`"));
    assert!(
        doc.warnings.iter().any(|w| w.contains("\\input")),
        "{:?}",
        doc.warnings
    );
    assert!(
        doc.warnings.iter().any(|w| w.contains("\\include")),
        "{:?}",
        doc.warnings
    );
}

// ============================================================================
// 5. Delimited Tables (.csv / .tsv)
// ============================================================================

#[test]
fn gate_csv_tsv_rfc4180_delimiters_ragged_quotes_and_charsets() {
    // RFC 4180: embedded commas, doubled quotes, multiline quoted field.
    let rfc = "Name,Quote,Note\n\"Alice, Jr.\",\"He said \"\"hi\"\"\",\"line1\nline2\"\n";
    let doc = extract_temp("rfc.csv", rfc.as_bytes()).expect("rfc csv");
    assert!(doc.markdown.contains("Alice, Jr."), "{}", doc.markdown);
    assert!(doc.markdown.contains("He said \"hi\""), "{}", doc.markdown);
    assert!(doc.markdown.contains("line1<br>line2"), "{}", doc.markdown);

    // European semicolon CSV with decimal commas.
    let eu = "City;Amount;Tax\nZürich;1.234,50;99,00\nMünchen;2.000,00;150,25\n";
    let doc = extract_temp("eu.csv", eu.as_bytes()).expect("eu csv");
    assert!(
        doc.markdown.contains("| Zürich | 1.234,50 | 99,00 |"),
        "{}",
        doc.markdown
    );

    // Pipe-delimited CSV sniffed automatically.
    let pipe = "Item|Qty|Price\nWidget|3|12.50\nGadget|5|40.00\n";
    let doc = extract_temp("pipe.csv", pipe.as_bytes()).expect("pipe csv");
    assert!(
        doc.markdown.contains("| Widget | 3 | 12.50 |"),
        "{}",
        doc.markdown
    );

    // Unicode TSV.
    let tsv = "Lang\tGreeting\tIcon\nZH\t你好世界\t🚀\nJA\tこんにちは\t✨\n";
    let doc = extract_temp("uni.tsv", tsv.as_bytes()).expect("tsv");
    assert!(
        doc.markdown.contains("| ZH | 你好世界 | 🚀 |"),
        "{}",
        doc.markdown
    );

    // Ragged rows + unclosed trailing quote keeps content and warns.
    let ragged = "A,B,C\n1,2\n3,4,5,6\nx,\"unclosed tail";
    let doc = extract_temp("ragged.csv", ragged.as_bytes()).expect("ragged csv");
    assert!(doc.markdown.contains("unclosed tail"), "{}", doc.markdown);
    assert!(!doc.warnings.is_empty());

    // GBK (GB18030) CSV.
    let (gbk_bytes, _, _) =
        GB18030.encode("部门,姓名,预算\n研发部,张伟,98000\n产品部,李娜,72000\n");
    let doc = extract_temp("gbk.csv", &gbk_bytes).expect("gbk csv");
    assert!(doc.markdown.contains("研发部") && doc.markdown.contains("张伟"));
    assert!(!doc.markdown.contains('\u{fffd}'));

    // Shift_JIS CSV.
    let (sjis_bytes, _, _) =
        SHIFT_JIS.encode("都市,人口,種別\n東京,1400万,首都\n大阪,275万,商業\n");
    let doc = extract_temp("sjis.csv", &sjis_bytes).expect("shift_jis csv");
    assert!(doc.markdown.contains("東京") && doc.markdown.contains("商業"));
    assert!(!doc.markdown.contains('\u{fffd}'));

    // UTF-8 BOM stripped cleanly.
    let mut bom = vec![0xEF, 0xBB, 0xBF];
    bom.extend_from_slice("City,Country\nReykjavík,Iceland\n".as_bytes());
    let doc = extract_temp("bom.csv", &bom).expect("bom csv");
    assert!(doc.markdown.contains("Reykjavík"));
    assert!(!doc.markdown.contains('\u{feff}'));
}

// ============================================================================
// 6. JSON (.json)
// ============================================================================

#[test]
fn gate_json_unicode_precision_depth_limit_and_malformed() {
    let raw = r#"{"label":"\u4e2d\u6587\ud83d\ude80","big":9007199254740993,"precise":0.10000000000000000555,"dup":1,"dup":2}"#;
    let doc = extract_temp("data.json", raw.as_bytes()).expect("valid json");
    assert!(doc.markdown.contains("中文🚀"), "{}", doc.markdown);
    assert!(
        doc.markdown.contains("9007199254740993"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown.contains("0.10000000000000000555"),
        "{}",
        doc.markdown
    );
    assert_eq!(doc.markdown.matches("\"dup\"").count(), 2);

    // Depth 64 succeeds.
    let nested_ok = format!("{}1{}", "[".repeat(64), "]".repeat(64));
    let ok_doc = extract_temp("d64.json", nested_ok.as_bytes()).expect("depth 64 ok");
    assert!(ok_doc.markdown.contains('1'));

    // Depth 150 exceeds recursion limit (128) and is rejected cleanly.
    let nested_too_deep = format!("{}1{}", "[".repeat(150), "]".repeat(150));
    let err = extract_temp("d150.json", nested_too_deep.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Conversion(_)), "{err:?}");

    // Malformed JSON is rejected.
    assert!(extract_temp("bad.json", b"{\"a\": [1, 2").is_err());
}

// ============================================================================
// 7. XML (.xml)
// ============================================================================

#[test]
fn gate_xml_cdata_attrs_xxe_billion_laughs_depth_and_malformed() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<catalog version="2">
  <item id="bk101">
    <title>Guide &amp; Spec 🚀</title>
    <snippet><![CDATA[# Literal <not-a-tag> & raw]]></snippet>
  </item>
</catalog>"#;
    let doc = extract_temp("catalog.xml", xml.as_bytes()).expect("valid xml");
    assert!(doc.markdown.contains("# catalog"), "{}", doc.markdown);
    assert!(doc.markdown.contains("bk101"), "{}", doc.markdown);
    assert!(doc.markdown.contains("Guide & Spec 🚀"), "{}", doc.markdown);
    assert!(doc.markdown.contains("Literal"), "{}", doc.markdown);
    assert!(doc.markdown.contains("not-a-tag"), "{}", doc.markdown);

    // XXE DOCTYPE external entity attack MUST be rejected with zero canary leak.
    let xxe = r#"<?xml version="1.0"?>
<!DOCTYPE foo [
  <!ENTITY xxe SYSTEM "file:///canary.txt">
]>
<root>&xxe;</root>"#;
    let err = extract_temp_with_canary("xxe.xml", xxe.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Conversion(_)), "{err:?}");
    assert!(!err.to_string().contains(CANARY_TOKEN));

    // Billion-laughs entity expansion DOCTYPE MUST be rejected cleanly.
    let laughs = r#"<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<lolz>&lol2;</lolz>"#;
    let err = extract_temp("laughs.xml", laughs.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Conversion(_)), "{err:?}");

    // Depth 270 exceeds 256-element cap and is rejected cleanly.
    let deep = format!("{}leaf{}", "<a>".repeat(270), "</a>".repeat(270));
    let err = extract_temp("deep.xml", deep.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Conversion(_)), "{err:?}");

    // Malformed unclosed XML is rejected cleanly.
    assert!(extract_temp("bad.xml", b"<root><child>unclosed</root>").is_err());
}

// ============================================================================
// 8. Plain Text (.txt) — Multi-Charset + BOM + Truncated Tail
// ============================================================================

#[test]
fn gate_txt_multi_charset_and_bom_matrix() {
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice("UTF-8 BOM text: résumé & 東京.".as_bytes());

    let utf16le_text = "UTF-16LE text: 简体中文と日本語.";
    let mut utf16le = vec![0xFF, 0xFE];
    for u in utf16le_text.encode_utf16() {
        utf16le.extend_from_slice(&u.to_le_bytes());
    }

    let utf16be_text = "UTF-16BE text: 繁體中文與한국어.";
    let mut utf16be = vec![0xFE, 0xFF];
    for u in utf16be_text.encode_utf16() {
        utf16be.extend_from_slice(&u.to_be_bytes());
    }

    let gb_text = "简体中文 GB18030 编码测试：第一阶段基准测试报告已生成，共计一百二十条记录。";
    let big5_text = "繁體中文 Big5 編碼測試：系統架構評估與效能基準報告完成。";
    let sjis_text = "日本語 Shift_JIS エンコーディングテスト：東京と大阪の会議議事録です。";
    let eucjp_text =
        "日本語 EUC-JP エンコーディングテスト：高速な文書変換ベンチマークを実行します。";
    let euckr_text = "한국어 EUC-KR 인코딩 테스트: 문서 변환 벤치마크 결과를 검증합니다.";
    let win1252_text = "Windows-1252 prose: café, naïve, résumé, München, 42€.";

    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        (
            "utf8.txt",
            "UTF-8 prose: café, 中文, 日本語, 한국어, 🚀."
                .as_bytes()
                .to_vec(),
            "UTF-8 prose: café, 中文, 日本語, 한국어, 🚀.",
        ),
        ("utf8_bom.txt", utf8_bom, "UTF-8 BOM text: résumé & 東京."),
        ("utf16le.txt", utf16le, utf16le_text),
        ("utf16be.txt", utf16be, utf16be_text),
        (
            "gb18030.txt",
            GB18030.encode(gb_text).0.into_owned(),
            gb_text,
        ),
        ("big5.txt", BIG5.encode(big5_text).0.into_owned(), big5_text),
        (
            "sjis.txt",
            SHIFT_JIS.encode(sjis_text).0.into_owned(),
            sjis_text,
        ),
        (
            "eucjp.txt",
            EUC_JP.encode(eucjp_text).0.into_owned(),
            eucjp_text,
        ),
        (
            "euckr.txt",
            EUC_KR.encode(euckr_text).0.into_owned(),
            euckr_text,
        ),
        (
            "win1252.txt",
            WINDOWS_1252.encode(win1252_text).0.into_owned(),
            win1252_text,
        ),
    ];

    for (name, bytes, expected) in cases {
        let doc = extract_temp(name, &bytes).unwrap_or_else(|e| panic!("{name} failed: {e}"));
        assert_eq!(doc.markdown.trim(), expected, "mismatch on {name}");
        assert!(!doc.markdown.contains('\u{feff}'), "BOM leaked on {name}");
        assert!(
            !doc.markdown.contains('\u{fffd}'),
            "replacement char on {name}"
        );
    }

    // Truncated multi-byte UTF-8 sequence after UTF-8 BOM recovers prefix with a warning.
    let mut trunc = vec![0xEF, 0xBB, 0xBF];
    trunc.extend_from_slice(b"Valid prefix before tail ");
    trunc.extend_from_slice(&[0xE4, 0xB8]); // incomplete 3-byte UTF-8 sequence
    let doc = extract_temp("trunc.txt", &trunc).expect("truncated utf8 bom recovers");
    assert!(
        doc.markdown.contains("Valid prefix before tail"),
        "{}",
        doc.markdown
    );
    assert!(!doc.warnings.is_empty());
}

// ============================================================================
// 9. Interleaved ABBA N-vs-2N Linear Scaling Gate (zero-flake pattern)
// ============================================================================

fn extract_path_with_deadline(
    label: &str,
    path: &Path,
    max_output_bytes: usize,
    deadline: Duration,
) -> Duration {
    let owned = path.to_path_buf();
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("scale-{label}"))
        .spawn(move || {
            let started = Instant::now();
            let result = extract(&owned);
            let elapsed = started.elapsed();
            let _ = tx.send((result, elapsed));
        })
        .expect("spawn scaling worker");

    match rx.recv_timeout(deadline) {
        Ok((Ok(doc), elapsed)) => {
            assert!(
                doc.markdown.len() <= max_output_bytes,
                "output cap exceeded on {label}: {} > {max_output_bytes}",
                doc.markdown.len()
            );
            elapsed
        }
        Ok((Err(err), elapsed)) => panic!("{label} errored after {elapsed:?}: {err}"),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{label} exceeded hard worker deadline {deadline:?}");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{label} worker panicked"),
    }
}

/// Interleaved ABBA `N`-vs-`2N` linear scaling assertion matching
/// `html_perf_stress.rs`: warmup `(N, 2N)` followed by 5 alternating pairs
/// `(N, 2N), (2N, N), ...` with an 8 ms denominator floor and median ratio <= 3.3x.
fn assert_linear_file_scaling(
    label: &str,
    ext: &str,
    bytes_n: &[u8],
    bytes_2n: &[u8],
    max_output_bytes: usize,
    deadline: Duration,
) {
    let dir = tempfile::tempdir().expect("scaling tempdir");
    let path_n = dir.path().join(format!("{label}_n.{ext}"));
    let path_2n = dir.path().join(format!("{label}_2n.{ext}"));
    std::fs::write(&path_n, bytes_n).expect("write N fixture");
    std::fs::write(&path_2n, bytes_2n).expect("write 2N fixture");

    let label_n = format!("{label}-N");
    let label_2n = format!("{label}-2N");

    // Warm up caches/allocators and validate output caps before timing.
    let _ = extract_path_with_deadline(&label_n, &path_n, max_output_bytes, deadline);
    let _ = extract_path_with_deadline(&label_2n, &path_2n, max_output_bytes, deadline);

    let floor = Duration::from_millis(8);
    let mut pairs = Vec::with_capacity(5);
    let mut ratios = Vec::with_capacity(5);

    for pair_idx in 0..5 {
        let (t_n, t_2n) = if pair_idx % 2 == 0 {
            let t_n = extract_path_with_deadline(&label_n, &path_n, max_output_bytes, deadline);
            let t_2n = extract_path_with_deadline(&label_2n, &path_2n, max_output_bytes, deadline);
            (t_n, t_2n)
        } else {
            let t_2n = extract_path_with_deadline(&label_2n, &path_2n, max_output_bytes, deadline);
            let t_n = extract_path_with_deadline(&label_n, &path_n, max_output_bytes, deadline);
            (t_n, t_2n)
        };
        let ratio = t_2n.as_secs_f64() / t_n.max(floor).as_secs_f64();
        pairs.push((t_n, t_2n, ratio));
        ratios.push(ratio);
    }

    ratios.sort_by(f64::total_cmp);
    let median_ratio = ratios[ratios.len() / 2];
    assert!(
        median_ratio <= 3.3,
        "super-linear growth on {label}: N ({} B), 2N ({} B), median paired ratio {median_ratio:.2}x > 3.30x (pairs: {pairs:?})",
        bytes_n.len(),
        bytes_2n.len()
    );
}

fn gen_org_drawers_and_unclosed(n: usize) -> Vec<u8> {
    let mut out = String::with_capacity(n * 96);
    for i in 0..n {
        out.push_str(&format!(
            "* TODO [#A] Heading {i} :tag{i}:core:\n:PROPERTIES:\n:ID: id-{i}\n:END:\nBody {i}.\n\n"
        ));
    }
    // Adversarial unclosed `:PROPERTIES:` tail must remain O(N), never O(N^2).
    for _ in 0..n {
        out.push_str(":PROPERTIES:\n");
    }
    out.into_bytes()
}

fn gen_rst_tables(n: usize) -> Vec<u8> {
    let mut out =
        String::from(".. list-table:: Scale List\n   :header-rows: 1\n\n   * - Key\n     - Val\n");
    for i in 0..n {
        out.push_str(&format!("   * - k{i}\n     - v{i}\n"));
    }
    out.push_str("\n.. csv-table:: Scale CSV\n   :header: \"A\", \"B\"\n\n");
    for i in 0..n {
        out.push_str(&format!("   \"r{i}\", {i}\n"));
    }
    out.into_bytes()
}

fn gen_tex_spanned_table(n: usize) -> Vec<u8> {
    let mut out = String::from(
        "\\begin{document}\n\\begin{tabular}{ccc}\n\\toprule\n\\multicolumn{2}{c}{Header} & Sum \\\\\n\\midrule\n",
    );
    for i in 0..n {
        out.push_str(&format!(
            "\\multicolumn{{2}}{{c}}{{Group {i}}} & {i} \\\\\n"
        ));
    }
    out.push_str("\\bottomrule\n\\end{tabular}\n\\end{document}\n");
    out.into_bytes()
}

fn gen_ipynb_html_tables(n: usize) -> Vec<u8> {
    let mut rows = String::from("<table><thead><tr><th>Idx</th><th>Score</th></tr></thead><tbody>");
    for i in 0..n {
        rows.push_str(&format!("<tr><td>{i}</td><td>0.{i:04}</td></tr>"));
    }
    rows.push_str("</tbody></table>");
    json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"language_info": {"name": "python"}},
        "cells": [{
            "cell_type": "code",
            "source": ["df"],
            "outputs": [{
                "output_type": "execute_result",
                "execution_count": 1,
                "data": {
                    "text/plain": "fallback",
                    "text/html": rows
                }
            }]
        }]
    })
    .to_string()
    .into_bytes()
}

#[test]
fn gate_markup_and_notebook_interleaved_abba_linear_scaling() {
    let deadline = Duration::from_secs(10);

    assert_linear_file_scaling(
        "org-drawers-unclosed",
        "org",
        &gen_org_drawers_and_unclosed(1_500),
        &gen_org_drawers_and_unclosed(3_000),
        2 * 1024 * 1024,
        deadline,
    );
    assert_linear_file_scaling(
        "rst-list-and-csv-tables",
        "rst",
        &gen_rst_tables(1_500),
        &gen_rst_tables(3_000),
        2 * 1024 * 1024,
        deadline,
    );
    assert_linear_file_scaling(
        "tex-multicolumn-table",
        "tex",
        &gen_tex_spanned_table(1_500),
        &gen_tex_spanned_table(3_000),
        2 * 1024 * 1024,
        deadline,
    );
    assert_linear_file_scaling(
        "ipynb-html-dataframe",
        "ipynb",
        &gen_ipynb_html_tables(600),
        &gen_ipynb_html_tables(1_200),
        2 * 1024 * 1024,
        deadline,
    );
}
