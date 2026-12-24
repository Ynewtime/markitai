//! HTML-to-Markdown conformance suite running all 147 upstream Turndown 7.2.5
//! cases and all 18 upstream `turndown-plugin-gfm` 1.0.2 cases through
//! `markitai_core::formats::extract_html`.
//!
//! Fixtures live in `tests/fixtures/html_gate/{turndown_7_2_5,turndown_plugin_gfm_1_0_2}.html`
//! (MIT-licensed, see `LICENSE-turndown`, `LICENSE-turndown-plugin-gfm`, and `provenance.json`).
//!
//! Because `markitai` intentionally adopts modern CommonMark/GFM defaults (ATX
//! headings, `---` rules, 1-space list markers, fenced code blocks, compact GFM
//! tables, `~~del~~`), conformance is checked via **CommonMark + GFM semantic
//! AST equivalence** (`pulldown-cmark`) rather than brittle raw-string diff,
//! complemented by targeted exact-syntax assertions and an explicit, audited
//! allowlist of intentional improvements where `markitai` is stricter or richer
//! than Turndown's defaults.

use markitai_core::formats::extract_html;
use pulldown_cmark::{
    CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd, TextMergeStream,
};
use scraper::{Html, Selector};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug)]
struct FixtureCase {
    index: usize,
    name: String,
    html: String,
    expected_md: String,
    options: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SemanticEvent {
    StartParagraph,
    EndParagraph,
    StartHeading(HeadingLevel),
    EndHeading(HeadingLevel),
    StartBlockQuote,
    EndBlockQuote,
    StartCodeBlock(String),
    EndCodeBlock,
    StartList(Option<u64>),
    EndList(bool),
    StartItem,
    EndItem,
    StartTable(usize),
    EndTable,
    StartTableHead,
    EndTableHead,
    StartTableRow,
    EndTableRow,
    StartTableCell,
    EndTableCell,
    StartEmphasis,
    EndEmphasis,
    StartStrong,
    EndStrong,
    StartStrikethrough,
    EndStrikethrough,
    StartLink { dest: String, title: String },
    EndLink,
    StartImage { dest: String, title: String },
    EndImage,
    Text(String),
    Code(String),
    Html(String),
    Rule,
    HardBreak,
    TaskListMarker(bool),
}

fn fixture_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/html_gate")
        .join(file)
}

fn load_cases(file: &str) -> Vec<FixtureCase> {
    let raw = std::fs::read_to_string(fixture_path(file))
        .unwrap_or_else(|err| panic!("failed to read fixture {file}: {err}"));
    let doc = Html::parse_document(&raw);
    let case_sel = Selector::parse("div.case").unwrap();
    let input_sel = Selector::parse("div.input").unwrap();
    let expected_sel = Selector::parse("pre.expected").unwrap();

    doc.select(&case_sel)
        .enumerate()
        .map(|(index, el)| {
            let name = el
                .value()
                .attr("data-name")
                .unwrap_or("(unnamed)")
                .to_owned();
            let options = el.value().attr("data-options").map(str::to_owned);
            let html = el.select(&input_sel).next().unwrap().inner_html();
            let expected_md =
                decode_expected_pre(&el.select(&expected_sel).next().unwrap().inner_html());
            FixtureCase {
                index: index + 1,
                name,
                html,
                expected_md,
                options,
            }
        })
        .collect()
}

fn decode_expected_pre(raw: &str) -> String {
    // Turndown's `test/index.html` stores expected Markdown inside `<pre class="expected">`
    // where HTML entities (`&lt;`, `&gt;`, `&amp;`, `&nbsp;`) and one inline HTML comment
    // (`<!-- hard break -->`) are decoded by the browser DOM before assertion.
    raw.replace("<!-- hard break -->", "")
        .replace("&nbsp;", "\u{a0}")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

fn normalize_url(url: &str) -> String {
    // Normalize space percent-encoding (`%20` vs raw space in `<...>`) and
    // trailing whitespace so equivalent CommonMark destinations match.
    url.trim().replace("%20", " ")
}

fn normalize_title(title: &str) -> String {
    // Markitai intentionally collapses multiline link/image titles onto a single
    // line so prose repairs never truncate titles at the first newline.
    title.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn push_text(out: &mut Vec<SemanticEvent>, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    if let Some(SemanticEvent::Text(prev)) = out.last_mut() {
        prev.push_str(chunk);
    } else {
        out.push(SemanticEvent::Text(chunk.to_owned()));
    }
}

fn canonical_ast(markdown: &str) -> Vec<SemanticEvent> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let parser = TextMergeStream::new(Parser::new_ext(markdown, options));
    let mut out = Vec::new();
    let mut in_code_block = false;
    let mut code_buf = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::Paragraph) => out.push(SemanticEvent::StartParagraph),
            Event::End(TagEnd::Paragraph) => out.push(SemanticEvent::EndParagraph),
            Event::Start(Tag::Heading { level, .. }) => {
                out.push(SemanticEvent::StartHeading(level))
            }
            Event::End(TagEnd::Heading(level)) => out.push(SemanticEvent::EndHeading(level)),
            Event::Start(Tag::BlockQuote(_)) => out.push(SemanticEvent::StartBlockQuote),
            Event::End(TagEnd::BlockQuote(_)) => out.push(SemanticEvent::EndBlockQuote),
            Event::Start(Tag::CodeBlock(kind)) => {
                in_code_block = true;
                code_buf.clear();
                let lang = match kind {
                    CodeBlockKind::Fenced(info) => info
                        .split_whitespace()
                        .next()
                        .unwrap_or_default()
                        .to_owned(),
                    CodeBlockKind::Indented => String::new(),
                };
                out.push(SemanticEvent::StartCodeBlock(lang));
            }
            Event::End(TagEnd::CodeBlock) => {
                in_code_block = false;
                // Indented vs fenced blocks can differ by a single trailing newline.
                let trimmed = code_buf.strip_suffix('\n').unwrap_or(&code_buf).to_owned();
                if !trimmed.is_empty() {
                    out.push(SemanticEvent::Text(trimmed));
                }
                out.push(SemanticEvent::EndCodeBlock);
            }
            Event::Start(Tag::List(start)) => out.push(SemanticEvent::StartList(start)),
            Event::End(TagEnd::List(ordered)) => out.push(SemanticEvent::EndList(ordered)),
            Event::Start(Tag::Item) => out.push(SemanticEvent::StartItem),
            Event::End(TagEnd::Item) => out.push(SemanticEvent::EndItem),
            Event::Start(Tag::Table(alignments)) => {
                out.push(SemanticEvent::StartTable(alignments.len()))
            }
            Event::End(TagEnd::Table) => out.push(SemanticEvent::EndTable),
            Event::Start(Tag::TableHead) => out.push(SemanticEvent::StartTableHead),
            Event::End(TagEnd::TableHead) => out.push(SemanticEvent::EndTableHead),
            Event::Start(Tag::TableRow) => out.push(SemanticEvent::StartTableRow),
            Event::End(TagEnd::TableRow) => out.push(SemanticEvent::EndTableRow),
            Event::Start(Tag::TableCell) => out.push(SemanticEvent::StartTableCell),
            Event::End(TagEnd::TableCell) => out.push(SemanticEvent::EndTableCell),
            Event::Start(Tag::Emphasis) => out.push(SemanticEvent::StartEmphasis),
            Event::End(TagEnd::Emphasis) => out.push(SemanticEvent::EndEmphasis),
            Event::Start(Tag::Strong) => out.push(SemanticEvent::StartStrong),
            Event::End(TagEnd::Strong) => out.push(SemanticEvent::EndStrong),
            Event::Start(Tag::Strikethrough) => out.push(SemanticEvent::StartStrikethrough),
            Event::End(TagEnd::Strikethrough) => out.push(SemanticEvent::EndStrikethrough),
            Event::Start(Tag::Link {
                dest_url, title, ..
            }) => out.push(SemanticEvent::StartLink {
                dest: normalize_url(&dest_url),
                title: normalize_title(&title),
            }),
            Event::End(TagEnd::Link) => out.push(SemanticEvent::EndLink),
            Event::Start(Tag::Image {
                dest_url, title, ..
            }) => out.push(SemanticEvent::StartImage {
                dest: normalize_url(&dest_url),
                title: normalize_title(&title),
            }),
            Event::End(TagEnd::Image) => out.push(SemanticEvent::EndImage),
            Event::Text(text) => {
                if in_code_block {
                    code_buf.push_str(&text);
                } else {
                    push_text(&mut out, &text);
                }
            }
            Event::Code(code) => out.push(SemanticEvent::Code(code.into_string())),
            Event::Html(html) | Event::InlineHtml(html) => {
                out.push(SemanticEvent::Html(html.trim().to_owned()));
            }
            Event::Rule => out.push(SemanticEvent::Rule),
            // Per CommonMark §6.8, a soft line break in prose renders identically to a space.
            Event::SoftBreak => push_text(&mut out, " "),
            Event::HardBreak => out.push(SemanticEvent::HardBreak),
            Event::TaskListMarker(checked) => out.push(SemanticEvent::TaskListMarker(checked)),
            _ => {}
        }
    }

    out
}

/// Intentional divergences between `markitai_core::formats::extract_html` and
/// Turndown 7.2.5 / `turndown-plugin-gfm` 1.0.2. Every allowlisted case MUST
/// still pass a positive invariant assertion verifying `markitai`'s actual
/// expected behavior (never silently ignored).
fn verify_intentional_turndown_divergence(
    case: &FixtureCase,
    actual: &str,
) -> Option<&'static str> {
    match case.name.as_str() {
        "escaping ~~~" => {
            // Turndown ignores bare `<pre>` without `<code>` and escapes it as prose (`\~~~ foo`).
            // Markitai intentionally treats every `<pre>` as a fenced code block (using ` ``` `
            // or a longer tilde fence) so code from Sphinx/DocBook/GitHub is never lost or escaped.
            assert!(
                actual.contains("~~~ foo")
                    && (actual.starts_with("```") || actual.starts_with("~~~~")),
                "expected bare <pre> to be fenced cleanly, got: {actual:?}"
            );
            Some("bare <pre> intentionally fenced as code instead of escaped prose")
        }
        "empty pre does not throw error" => {
            // Markitai preserves an empty `<pre>` as an empty fenced block without panicking.
            assert!(
                actual.is_empty() || actual == "```\n\n```",
                "unexpected empty <pre> output: {actual:?}"
            );
            Some("empty <pre> handled safely as empty fenced block without error")
        }
        "empty line in start/end of code block" => {
            // Markitai intentionally trims a stray leading blank line inside `<pre><code>\nCode`
            // while preserving the code body and fenced syntax.
            assert!(
                actual.starts_with("```\nCode") && actual.ends_with("```"),
                "expected fenced Code block, got: {actual:?}"
            );
            Some("leading blank line inside <pre><code> intentionally normalized")
        }
        "list-like text with non-breaking spaces" => {
            // Markitai trims document/line-edge whitespace and escapes `1\.` / `2\.` so the
            // result stays a single paragraph with a hard break (never an accidental `<ol>`).
            let ast = canonical_ast(actual);
            assert_eq!(
                ast,
                vec![
                    SemanticEvent::StartParagraph,
                    SemanticEvent::Text("1. First".to_owned()),
                    SemanticEvent::HardBreak,
                    SemanticEvent::Text("2. Second".to_owned()),
                    SemanticEvent::EndParagraph,
                ],
                "list-like text with leading &nbsp; must stay a paragraph with hard break, got: {actual:?}"
            );
            Some(
                "leading &nbsp; trimmed by clean_markdown_edges while ordered-list markers stay safely escaped",
            )
        }
        "img with a new line in alt" | "img with more than one new line in alt" => {
            // Markitai intentionally joins multiline image alt text with a single space
            // (see `vendor/htmd/MARKITAI-PATCH.md`) so prose repair never truncates alt text.
            assert_eq!(actual, "![img with alt](logo.png)");
            Some("multiline image alt intentionally joined on one line")
        }
        "preformatted code with leading whitespace"
        | "preformatted code with trailing whitespace"
        | "preformatted code tightly surrounded"
        | "preformatted code loosely surrounded"
        | "preformatted code with newlines" => {
            // Turndown's opt-in `preformattedCode: true` mode is a caller option;
            // `extract_html` uses standard HTML whitespace collapsing for inline `<code>`.
            assert!(
                actual.contains('`'),
                "inline code span must still be preserved for {:?}, got: {actual:?}",
                case.name
            );
            Some("Turndown opt-in preformattedCode:true option not enabled in default extract_html")
        }
        _ => None,
    }
}

fn verify_intentional_gfm_divergence(case: &FixtureCase, actual: &str) -> Option<&'static str> {
    match case.name.as_str() {
        "strike" | "s" => {
            // `markitai` renders `<del>` as GFM `~~...~~` while preserving semantic
            // `<s>` / `<strike>` via `<s>...</s>` (`html.rs:sanitized_converter`).
            assert!(
                actual == "<s>Lorem ipsum</s>" || actual == "~~Lorem ipsum~~",
                "expected <s> or ~~strikethrough~~ for {:?}, got: {actual:?}",
                case.name
            );
            Some("<s>/<strike> preserved as <s> while <del> emits GFM ~~del~~")
        }
        "non-definitive heading row (not converted)" => {
            // `turndown-plugin-gfm` falls back to single-line raw HTML `<table>...</table>`
            // on headerless tables (which flattened Hacker News to 1 line with 0 links).
            // Markitai renders headerless tables cleanly without leaking raw <table> HTML.
            assert!(
                !actual.contains("<table")
                    && actual.contains("Row 1 Cell 1")
                    && actual.contains("Row 2 Cell 2"),
                "headerless table must not leak raw <table> HTML, got: {actual:?}"
            );
            Some("headerless tables intentionally converted instead of raw 1-line <table> HTML")
        }
        "non-definitive heading row with th (not converted)" => {
            assert!(
                !actual.contains("<table")
                    && actual.contains("Heading")
                    && actual.contains("Not a heading"),
                "mixed th/td table must preserve cells cleanly without raw <table>, got: {actual:?}"
            );
            Some(
                "mixed th/td headerless tables intentionally converted instead of raw <table> HTML",
            )
        }
        "empty head" => {
            // Markitai faithfully preserves the explicit empty `<thead>` header row and keeps
            // `<tbody><tr><th>Heading</th></tr></tbody>` as a table body row instead of dropping `<thead>`.
            assert_eq!(actual, "|  |\n| --- |\n| Heading |");
            Some("explicit empty <thead> preserved faithfully instead of promoting <tbody> row")
        }
        "highlighted code block with html" => {
            // Markitai fences GitHub `highlight-text-html-basic` blocks cleanly as code
            // (preserving literal `<p>Hello world</p>` without escaping).
            assert!(
                actual.contains("```") && actual.contains("<p>Hello world</p>"),
                "expected fenced code block with literal HTML, got: {actual:?}"
            );
            Some(
                "GitHub highlight-text-html-basic fenced as code (language tag normalization tracked in structural gate)",
            )
        }
        _ => None,
    }
}

#[test]
fn turndown_7_2_5_all_147_cases_through_markitai_core() {
    let cases = load_cases("turndown_7_2_5.html");
    assert_eq!(
        cases.len(),
        147,
        "upstream Turndown 7.2.5 fixture must contain exactly 147 cases"
    );

    let mut failures = Vec::new();
    let mut allowlisted = BTreeMap::new();

    for case in &cases {
        // Standalone `<h2>`–`<h6>` with zero following body content is intentionally pruned by
        // `extract_html`'s trailing-orphan-heading cleaner on full documents. Pair those 5 lone
        // subheading fragments with a sentinel paragraph so we still verify heading conversion
        // faithfully through `extract_html`.
        let is_lone_subheading = matches!(
            case.name.as_str(),
            "h2" | "h2 as atx" | "h3" | "heading with child" | "leading whitespace in heading"
        );
        let (input_html, expected_md) = if is_lone_subheading {
            (
                format!("{}<p>body</p>", case.html),
                format!("{}\n\nbody", case.expected_md),
            )
        } else {
            (case.html.clone(), case.expected_md.clone())
        };

        let actual_owned = match extract_html(&input_html, None) {
            Ok(doc) => doc.markdown,
            Err(err) => {
                // `extract_html` returns `Err("HTML contains no extractable content")` when
                // the sanitized Markdown is empty (e.g., `<img>`, `<!-- comment -->`).
                if expected_md.trim().is_empty()
                    && err.to_string().contains("no extractable content")
                {
                    String::new()
                } else {
                    failures.push(format!(
                        "case #{} {:?} (options={:?}): extract_html errored: {err}\n  HTML:     {:?}\n  EXPECTED: {:?}",
                        case.index, case.name, case.options, input_html, expected_md
                    ));
                    continue;
                }
            }
        };
        let actual = actual_owned.trim();

        if let Some(reason) = verify_intentional_turndown_divergence(case, actual) {
            allowlisted.insert(format!("#{} {}", case.index, case.name), reason);
            continue;
        }

        let actual_ast = canonical_ast(actual);
        let expected_ast = canonical_ast(&expected_md);
        if actual_ast != expected_ast {
            failures.push(format!(
                "case #{} {:?} (options={:?}):\n  HTML:     {:?}\n  ACTUAL:   {:?}\n  EXPECTED: {:?}\n  ACT_AST:  {:?}\n  EXP_AST:  {:?}",
                case.index,
                case.name,
                case.options,
                input_html,
                actual,
                expected_md,
                actual_ast,
                expected_ast
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "Turndown 7.2.5 conformance failures ({}/{} failed, {} allowlisted):\n\n{}",
        failures.len(),
        cases.len(),
        allowlisted.len(),
        failures.join("\n\n")
    );
}

#[test]
fn turndown_plugin_gfm_1_0_2_all_18_cases_through_markitai_core() {
    let cases = load_cases("turndown_plugin_gfm_1_0_2.html");
    assert_eq!(
        cases.len(),
        18,
        "upstream turndown-plugin-gfm 1.0.2 fixture must contain exactly 18 cases"
    );

    let mut failures = Vec::new();
    let mut allowlisted = BTreeMap::new();

    for case in &cases {
        let doc = extract_html(&case.html, None).unwrap_or_else(|err| {
            panic!(
                "extract_html failed on GFM case #{}: {}: {err}",
                case.index, case.name
            )
        });
        let actual = doc.markdown.trim();

        if let Some(reason) = verify_intentional_gfm_divergence(case, actual) {
            allowlisted.insert(format!("#{} {}", case.index, case.name), reason);
            continue;
        }

        let actual_ast = canonical_ast(actual);
        let expected_ast = canonical_ast(&case.expected_md);
        if actual_ast != expected_ast {
            failures.push(format!(
                "GFM case #{} {:?}:\n  HTML:     {:?}\n  ACTUAL:   {:?}\n  EXPECTED: {:?}\n  ACT_AST:  {:?}\n  EXP_AST:  {:?}",
                case.index,
                case.name,
                case.html,
                actual,
                case.expected_md,
                actual_ast,
                expected_ast
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "turndown-plugin-gfm 1.0.2 conformance failures ({}/{} failed, {} allowlisted):\n\n{}",
        failures.len(),
        cases.len(),
        allowlisted.len(),
        failures.join("\n\n")
    );
}

#[test]
fn turndown_targeted_exact_syntax_invariants() {
    // 1. Dynamic fence length around triple and quadruple backticks.
    let triple = extract_html("<pre><code>```\nCode\n```\n</code></pre>", None)
        .unwrap()
        .markdown;
    assert!(
        triple.starts_with("````\n```\nCode\n```\n````"),
        "triple ticks inside code must use a 4-backtick fence, got: {triple:?}"
    );
    let quad = extract_html("<pre><code>````\nCode\n````\n</code></pre>", None)
        .unwrap()
        .markdown;
    assert!(
        quad.starts_with("`````\n````\nCode\n````\n`````"),
        "four ticks inside code must use a 5-backtick fence, got: {quad:?}"
    );

    // 2. Inline code backtick delimiter & boundary padding.
    assert_eq!(
        extract_html("<code>`starting with a backtick</code>", None)
            .unwrap()
            .markdown
            .trim(),
        "`` `starting with a backtick ``"
    );
    assert_eq!(
        extract_html(
            "<code>here are three ``` here are four ```` here is one ` that's it</code>",
            None
        )
        .unwrap()
        .markdown
        .trim(),
        "``here are three ``` here are four ```` here is one ` that's it``"
    );

    // 3. URL, alt, and title escaping (Turndown 7.2.5 synced regressions).
    assert_eq!(
        extract_html(r#"<img src="logo.png" alt="_img_ *with* [alt]">"#, None)
            .unwrap()
            .markdown
            .trim(),
        r"![\_img\_ \*with\* \[alt\]](logo.png)"
    );
    assert_eq!(
        extract_html(r#"<img src="logo.png?(query)">"#, None)
            .unwrap()
            .markdown
            .trim(),
        r"![](logo.png?\(query\))"
    );
    assert_eq!(
        extract_html(r#"<img src="logo.png" title="&quot;hello&quot;">"#, None)
            .unwrap()
            .markdown
            .trim(),
        r#"![](logo.png "\"hello\"")"#
    );
    assert_eq!(
        extract_html(r#"<img src="logo 1.png" alt="An image">"#, None)
            .unwrap()
            .markdown
            .trim(),
        "![An image](<logo 1.png>)"
    );
    assert_eq!(
        extract_html(
            r#"<a href="http://example.com/foo bar">An anchor</a>"#,
            None
        )
        .unwrap()
        .markdown
        .trim(),
        "[An anchor](<http://example.com/foo bar>)"
    );
    assert_eq!(
        extract_html(r#"<a href="http://example.com/code">Some [text]</a>"#, None)
            .unwrap()
            .markdown
            .trim(),
        r"[Some \[text\]](http://example.com/code)"
    );

    // 4. Non-breaking space (&nbsp;) flanking whitespace preservation.
    for (html, expected) in [
        ("<i>foo&nbsp;</i>bar", "*foo*\u{a0}bar"),
        ("<i>foo&nbsp;</i>&nbsp;bar", "*foo*\u{a0}\u{a0}bar"),
        ("foo<i>&nbsp;bar</i>", "foo\u{a0}*bar*"),
        ("foo&nbsp;<i>&nbsp;bar</i>", "foo\u{a0}\u{a0}*bar*"),
    ] {
        let actual = extract_html(html, None).unwrap().markdown;
        assert_eq!(
            actual.trim(),
            expected,
            "&nbsp; flanking mismatch for {html:?}"
        );
    }

    // 5. `<br>` inside `<pre>` must become line breaks rather than collapsing lines.
    let pre_br = extract_html(
        r#"<pre><code class="language-c"><span>// add.c</span><br><span>#include &lt;stdio.h&gt;</span><br><br><span>int main(void) { return 0; }</span></code></pre>"#,
        None,
    )
    .unwrap()
    .markdown;
    assert!(
        pre_br.contains("```c\n// add.c\n#include <stdio.h>\n\nint main(void) { return 0; }\n```"),
        "<br> inside <pre><code> must preserve newlines, got: {pre_br:?}"
    );
}
