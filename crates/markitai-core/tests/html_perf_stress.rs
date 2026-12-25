//! Linear-time & ReDoS performance stress suite porting all 19 deterministic
//! cases from Turndown 7.2.5 `bench/cases.js` (MIT, Dom Christie) plus
//! deterministic Round 1/2 feature-path and adversarial O(N)-vs-O(2N) scaling
//! generators against `markitai_core::formats::extract_html`.
//!
//! - All 19 Turndown bench shapes + `round12_feature_paths_linear_scale` run on
//!   every test invocation.
//! - The 7 adversarial scaling tests (`adversarial_*`) always execute their
//!   generators in smoke mode on baseline trees and enforce strict linear N-vs-2N
//!   growth ratios, explicit output-byte caps, and isolated worker-thread
//!   deadlines whenever `ENFORCE_ADVERSARIAL_SCALING` is `true` or
//!   `MARKITAI_STRICT_PERF_GATE=1` is set in the environment.

use crate::fixture_io::{
    SCALING_ABBA_PAIRS, assert_linear_cpu_ratios, calibrate_scaling_batch_iters, measure_thread_cpu,
};
use markitai_core::Document;
use markitai_core::formats::extract_html;
use std::sync::mpsc;
use std::time::Duration;

/// Coordinator flips this to `true` immediately after merging the Codex/Claude
/// P0/P1 fix branches (mirroring `strict_upgrades` in `gate_lock.json`).
/// Local runs can also force strict mode with `MARKITAI_STRICT_PERF_GATE=1`.
const ENFORCE_ADVERSARIAL_SCALING: bool = true;

fn strict_perf_gate() -> bool {
    ENFORCE_ADVERSARIAL_SCALING
        || std::env::var("MARKITAI_STRICT_PERF_GATE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

const WORDS: &[&str] = &[
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
    "enim",
    "ad",
    "minim",
    "veniam",
];

fn text(seed: usize, count: usize) -> String {
    let mut out = String::with_capacity(count * 7);
    for i in 0..count {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(WORDS[(seed * 7 + i * 3) % WORDS.len()]);
    }
    out
}

fn times(count: usize, mut f: impl FnMut(usize) -> String) -> String {
    let mut out = String::new();
    for i in 0..count {
        out.push_str(&f(i));
    }
    out
}

fn section(i: usize) -> String {
    format!(
        "<h2>Section {i}</h2>\n\
         <p>{t0} <a href=\"https://example.com/{i}\">a link</a>, \
         <em>emphasis</em>, <strong>strong</strong> and <code>code()</code>. {t1}</p>\n\
         <ul><li>{t2}</li><li>{t3}<ul><li>nested {t4}</li></ul></li><li>{t5}</li></ul>\n\
         <blockquote><p>{t6}</p></blockquote>\n\
         <pre><code class=\"language-js\">function f{i} () {{\n  return {i} * 2\n}}\n</code></pre>\n\
         <p>1. *star* _under_ [brackets] # hash - dash + plus `tick` {t7}<br>second line</p>\n\
         <ol><li>{t8}</li><li>{t9}</li></ol>\n\
         <hr>\n\
         <p><img src=\"https://example.com/{i}.png\" alt=\"image {i}\"> {t10}</p>\n",
        t0 = text(i, 30),
        t1 = text(i + 1, 20),
        t2 = text(i, 5),
        t3 = text(i + 2, 8),
        t4 = text(i, 3),
        t5 = text(i + 3, 6),
        t6 = text(i + 4, 15),
        t7 = text(i + 5, 10),
        t8 = text(i, 4),
        t9 = text(i + 1, 4),
        t10 = text(i + 6, 12),
    )
}

fn article(sections: usize) -> String {
    format!(
        "<article><header><h1>Title</h1><p>By <a href=\"/me\">someone</a></p></header>{}</article>",
        times(sections, |i| format!("<section>{}</section>", section(i)))
    )
}

fn email(rows: usize) -> String {
    format!(
        "<table width=\"100%\"><tr><td><table width=\"600\" align=\"center\">{}</table></td></tr></table>",
        times(rows, |i| {
            format!(
                "<tr><td style=\"padding:8px\"><p><strong>{}</strong></p>\
                 <p>{} <a href=\"https://example.com/{i}\">Read more</a></p></td>\
                 <td><img src=\"https://example.com/{i}.png\" alt=\"\"></td></tr>",
                text(i, 3),
                text(i + 1, 25),
            )
        })
    )
}

fn wide(children: usize) -> String {
    format!(
        "<div>{}</div>",
        times(children, |i| format!("<p>{}</p>", text(i, 6)))
    )
}

fn nested(depth: usize) -> String {
    let mut out = times(depth, |i| format!("<div>{}", text(i, 3)));
    for _ in 0..depth {
        out.push_str("</div>");
    }
    out
}

/// Run `extract_html` on an isolated worker thread with a hard wall-clock
/// deadline so a stalled or exponentially blowing-up extraction fails cleanly
/// instead of hanging the entire test binary.
fn extract_with_deadline(
    label: &str,
    html: String,
    url: Option<&str>,
    deadline: Duration,
) -> (Document, Duration) {
    let url_owned = url.map(str::to_owned);
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("perf-{label}"))
        .spawn(move || {
            let (result, elapsed) =
                measure_thread_cpu(|| extract_html(&html, url_owned.as_deref()));
            let _ = tx.send((result, elapsed));
        })
        .expect("spawn perf worker thread");

    match rx.recv_timeout(deadline) {
        Ok((Ok(doc), elapsed)) => (doc, elapsed),
        Ok((Err(err), elapsed)) => {
            panic!("extract_html errored on {label} after {elapsed:?}: {err}");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("extract_html exceeded hard worker deadline {deadline:?} on {label}");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("perf worker thread panicked on {label}");
        }
    }
}

/// Run `extract_html` on a single input, verifying the output-byte cap and
/// hard worker-thread deadline.
fn run_bounded_trial(
    label: &str,
    html: &str,
    url: Option<&str>,
    max_output_bytes: usize,
    deadline: Duration,
) -> (Document, Duration) {
    let (doc, elapsed) = extract_with_deadline(label, html.to_owned(), url, deadline);
    assert!(
        doc.markdown.len() <= max_output_bytes,
        "output byte cap exceeded on {label}: {} bytes > cap {max_output_bytes} bytes (input {} bytes)",
        doc.markdown.len(),
        html.len()
    );
    (doc, elapsed)
}

/// Run `extract_html` `iters` times on an isolated worker thread with a hard
/// wall-clock deadline, returning the last document and total thread CPU time.
fn run_bounded_batch(
    label: &str,
    html: &str,
    url: Option<&str>,
    iters: usize,
    max_output_bytes: usize,
    deadline: Duration,
) -> Duration {
    let html_owned = html.to_owned();
    let url_owned = url.map(str::to_owned);
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("perf-{label}"))
        .spawn(move || {
            let (result, elapsed) = measure_thread_cpu(|| {
                let mut last_len = 0usize;
                for _ in 0..iters {
                    match extract_html(&html_owned, url_owned.as_deref()) {
                        Ok(doc) => last_len = doc.markdown.len(),
                        Err(err) => return Err(err),
                    }
                }
                Ok(last_len)
            });
            let _ = tx.send((result, elapsed));
        })
        .expect("spawn perf worker thread");

    match rx.recv_timeout(deadline) {
        Ok((Ok(out_len), elapsed)) => {
            assert!(
                out_len <= max_output_bytes,
                "output byte cap exceeded on {label}: {out_len} bytes > cap {max_output_bytes} bytes (input {} bytes)",
                html.len()
            );
            elapsed
        }
        Ok((Err(err), elapsed)) => {
            panic!("extract_html errored on {label} after {elapsed:?}: {err}");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("extract_html exceeded hard worker deadline {deadline:?} on {label}");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("perf worker thread panicked on {label}");
        }
    }
}

/// Assert that doubling input size from `N` to `2N` stays within a linear
/// growth ceiling, obeys explicit output-byte caps on both sizes, and finishes
/// inside per-trial worker deadlines.
///
/// Uses a warmup `(N, 2N)` pair, calibrates a shared batch iteration count via
/// [`calibrate_scaling_batch_iters`] so `t_n` clears the platform denominator
/// floor without clipping, then collects `SCALING_ABBA_PAIRS` (7) interleaved
/// ABBA pairs `(N, 2N), (2N, N), ...` validated via [`assert_linear_cpu_ratios`].
fn assert_linear_scaling(
    label: &str,
    html_n: &str,
    html_2n: &str,
    url: Option<&str>,
    max_output_bytes: usize,
    deadline: Duration,
) {
    let label_n = format!("{label}-N");
    let label_2n = format!("{label}-2N");

    // Warm up allocator/caches and enforce output caps before timed pairs.
    let _ = run_bounded_trial(&label_n, html_n, url, max_output_bytes, deadline);
    let _ = run_bounded_trial(&label_2n, html_2n, url, max_output_bytes, deadline);

    let batch_iters = calibrate_scaling_batch_iters(|iters| {
        run_bounded_batch(&label_n, html_n, url, iters, max_output_bytes, deadline)
    });

    // Measure `SCALING_ABBA_PAIRS` interleaved ABBA pairs with per-thread CPU
    // time using the calibrated batch iteration count for both N and 2N.
    let mut samples = Vec::with_capacity(SCALING_ABBA_PAIRS);
    for pair_idx in 0..SCALING_ABBA_PAIRS {
        let pair = if pair_idx % 2 == 0 {
            let t_n = run_bounded_batch(
                &label_n,
                html_n,
                url,
                batch_iters,
                max_output_bytes,
                deadline,
            );
            let t_2n = run_bounded_batch(
                &label_2n,
                html_2n,
                url,
                batch_iters,
                max_output_bytes,
                deadline,
            );
            (t_n, t_2n)
        } else {
            let t_2n = run_bounded_batch(
                &label_2n,
                html_2n,
                url,
                batch_iters,
                max_output_bytes,
                deadline,
            );
            let t_n = run_bounded_batch(
                &label_n,
                html_n,
                url,
                batch_iters,
                max_output_bytes,
                deadline,
            );
            (t_n, t_2n)
        };
        samples.push(pair);
    }

    assert_linear_cpu_ratios(label, html_n.len(), html_2n.len(), &samples);
}

struct StressCase {
    group: &'static str,
    name: &'static str,
    html: String,
    max_duration: Duration,
    required_substrings: &'static [&'static str],
}

fn all_19_turndown_bench_cases() -> Vec<StressCase> {
    // Generous ceilings designed for unoptimized debug CI builds while still
    // reliably failing on quadratic or catastrophic regex backtracking.
    let typical_budget = Duration::from_secs(5);
    let large_budget = Duration::from_secs(30);
    let crafted_budget = Duration::from_secs(5);

    vec![
        // typical (5)
        StressCase {
            group: "typical",
            name: "tiny",
            html: "<p>Hello <strong>world</strong>!</p>".to_owned(),
            max_duration: typical_budget,
            required_substrings: &["Hello **world**!"],
        },
        StressCase {
            group: "typical",
            name: "small",
            html: section(0),
            max_duration: typical_budget,
            required_substrings: &["## Section 0", "```js", "function f0 ()"],
        },
        StressCase {
            group: "typical",
            name: "email",
            html: email(20),
            max_duration: typical_budget,
            required_substrings: &["Read more", "https://example.com/19"],
        },
        StressCase {
            group: "typical",
            name: "article-10",
            html: article(10),
            max_duration: typical_budget,
            required_substrings: &["# Title", "## Section 0", "## Section 9"],
        },
        StressCase {
            group: "typical",
            name: "article-50",
            html: article(50),
            max_duration: typical_budget,
            required_substrings: &["# Title", "## Section 0", "## Section 49"],
        },
        // reported (4)
        StressCase {
            group: "reported",
            name: "flat-1000",
            html: times(1000, section),
            max_duration: large_budget,
            required_substrings: &["## Section 0", "## Section 999"],
        },
        StressCase {
            group: "reported",
            name: "wide-1k",
            html: wide(1_000),
            max_duration: typical_budget,
            required_substrings: &["lorem"],
        },
        StressCase {
            group: "reported",
            name: "wide-4k",
            html: wide(4_000),
            max_duration: large_budget,
            required_substrings: &["lorem"],
        },
        StressCase {
            group: "reported",
            name: "wide-16k",
            html: wide(16_000),
            max_duration: large_budget,
            required_substrings: &["lorem"],
        },
        // stress (7)
        StressCase {
            group: "stress",
            name: "article-1000",
            html: article(1000),
            max_duration: large_budget,
            required_substrings: &["# Title", "## Section 0", "## Section 999"],
        },
        StressCase {
            group: "stress",
            name: "inline-16k",
            html: format!(
                "<p>{}</p>",
                times(16_000, |i| format!("<b>{}</b> {} ", text(i, 1), text(i, 2)))
            ),
            max_duration: large_budget,
            required_substrings: &["**lorem**"],
        },
        StressCase {
            group: "stress",
            name: "list-8k",
            html: format!(
                "<ul>{}</ul>",
                times(8_000, |i| format!("<li>{}</li>", text(i, 5)))
            ),
            max_duration: large_budget,
            required_substrings: &["* lorem"],
        },
        StressCase {
            group: "stress",
            name: "email-2k",
            html: email(2_000),
            max_duration: large_budget,
            required_substrings: &["https://example.com/0", "https://example.com/1999"],
        },
        StressCase {
            group: "stress",
            name: "deep-500",
            html: nested(500),
            max_duration: typical_budget,
            required_substrings: &["lorem"],
        },
        StressCase {
            group: "stress",
            name: "pre-20k",
            html: format!(
                "<pre><code>{}</code></pre>",
                times(20_000, |i| format!("let x{i} = {i} // {}\n", text(i, 4)))
            ),
            max_duration: large_budget,
            required_substrings: &["let x0 = 0", "let x19999 = 19999"],
        },
        StressCase {
            group: "stress",
            name: "escape-2k",
            html: times(2_000, |i| {
                format!(
                    "<p>1. *a* _b_ **c** [d](e) # f - g + h &gt; i `j` ~~k~~ {} 2) _l_</p>",
                    text(i, 4)
                )
            }),
            max_duration: large_budget,
            required_substrings: &[r"\*a\*", r"\_b\_"],
        },
        // crafted (3) — ReDoS / backtracking regressions
        StressCase {
            group: "crafted",
            name: "pre-ws-20k",
            html: format!("<pre>a{}b</pre>", " ".repeat(20_000)),
            max_duration: crafted_budget,
            required_substrings: &["a", "b"],
        },
        StressCase {
            group: "crafted",
            name: "nbsp-20k",
            html: format!("<p>a{}b</p>", "&nbsp;".repeat(20_000)),
            max_duration: crafted_budget,
            required_substrings: &["a", "b"],
        },
        StressCase {
            group: "crafted",
            name: "code-br-20k",
            html: format!("<p>x<code><br>{}</code></p>", "a".repeat(20_000)),
            max_duration: crafted_budget,
            required_substrings: &["x", "aaaaaaaaaa"],
        },
    ]
}

#[test]
fn turndown_bench_19_linear_time_and_redos_stress_cases() {
    let cases = all_19_turndown_bench_cases();
    assert_eq!(
        cases.len(),
        19,
        "must cover all 19 Turndown bench/cases.js shapes"
    );

    for case in &cases {
        let (doc, elapsed) = extract_with_deadline(
            &format!("{}/{}", case.group, case.name),
            case.html.clone(),
            None,
            case.max_duration,
        );

        assert!(
            !doc.markdown.trim().is_empty(),
            "empty markdown output for {}/{}",
            case.group,
            case.name
        );
        for needle in case.required_substrings {
            assert!(
                doc.markdown.contains(needle),
                "output for {}/{} missing expected substring {needle:?} (len={})",
                case.group,
                case.name,
                doc.markdown.len()
            );
        }
        assert!(
            elapsed <= case.max_duration,
            "possible quadratic/ReDoS blowup on {}/{}: took {:?} > budget {:?} (input {} bytes)",
            case.group,
            case.name,
            elapsed,
            case.max_duration,
            case.html.len()
        );
    }
}

/// Non-adversarial Round 1/2 rich-document generator exercising `<meta>`,
/// JSON-LD `@graph`, `<time>`, MathJax CHTML, Sphinx/Highlight.js/Shiki code
/// blocks, and VitePress/Docusaurus/MDN callouts at N vs 2N scale. Runs on
/// every test invocation.
fn rich_round12_document(blocks: usize) -> String {
    let body = times(blocks, |i| {
        format!(
            "<section>\
               <h2>Unit {i}</h2>\
               <p>Published on <time datetime=\"2026-01-15\">Jan 15, 2026</time>: {prose}</p>\
               <p>Formula <mjx-container jax=\"CHTML\"><mjx-math><mjx-mfrac><mjx-frac>\
                 <mjx-num><mjx-mi>a</mjx-mi></mjx-num><mjx-den><mjx-mn>{n}</mjx-mn></mjx-den>\
               </mjx-frac></mjx-mfrac></mjx-math></mjx-container></p>\
               <div class=\"highlight-python3\"><div class=\"highlight\"><pre>\
                 <span class=\"k\">def</span> <span class=\"nf\">f_{i}</span>(x): return x + {i}\
               </pre></div></div>\
               <div class=\"tip custom-block\"><p class=\"custom-block-title\">TIP</p>\
                 <p>Callout note {i} with concise guidance.</p></div>\
             </section>",
            prose = text(i, 12),
            n = i + 2,
        )
    });
    format!(
        "<!doctype html><html lang=\"en\"><head>\
         <title>Rich Round 1/2 Scaling Guide | Example Engineering</title>\
         <meta property=\"og:site_name\" content=\"Example Engineering\">\
         <meta name=\"author\" content=\"Ada Lovelace\">\
         <meta property=\"article:published_time\" content=\"2026-01-15T09:00:00Z\">\
         <script type=\"application/ld+json\">{{\
           \"@context\":\"https://schema.org\",\
           \"@graph\":[\
             {{\"@type\":\"Article\",\"headline\":\"Rich Round 1/2 Scaling Guide\",\"author\":{{\"@id\":\"https://example.test/#a1\"}}}},\
             {{\"@type\":\"Person\",\"@id\":\"https://example.test/#a1\",\"name\":\"Ada Lovelace\"}}\
           ]\
         }}</script>\
         </head><body><main><article><h1>Rich Round 1/2 Scaling Guide</h1>{body}</article></main></body></html>"
    )
}

#[test]
fn round12_feature_paths_linear_scale() {
    let html_n = rich_round12_document(40);
    let html_2n = rich_round12_document(80);
    assert_linear_scaling(
        "round12-feature-paths",
        &html_n,
        &html_2n,
        Some("https://example.test/guide"),
        512 * 1024,
        Duration::from_secs(10),
    );
}

// ============================================================================
// Deterministic Adversarial O(N) vs O(2N) Scaling Generators (Codex P0-1,
// P1-3, P1-4, P2-2 + Claude P0, P1)
// ============================================================================

fn gen_author_long_run(len: usize) -> String {
    format!(
        "<!doctype html><html><head><meta name=\"author\" content=\"{}\"></head>\
         <body><article><h1>Author Scale</h1><p>Body paragraph.</p></article></body></html>",
        "A".repeat(len)
    )
}

fn gen_author_many_names(count: usize) -> String {
    let names = (0..count)
        .map(|i| format!("Author{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "<!doctype html><html><head><meta name=\"author\" content=\"{names}\"></head>\
         <body><article><h1>Many Authors</h1><p>Body paragraph.</p></article></body></html>"
    )
}

fn gen_title_repeated_suffix(repeats: usize) -> String {
    format!(
        "<!doctype html><html><head>\
         <meta property=\"og:site_name\" content=\"Foo\">\
         <title>Title{}</title></head>\
         <body><article><h1>Title</h1><p>Body paragraph.</p></article></body></html>",
        " | Foo".repeat(repeats)
    )
}

fn gen_cjk_date_repeated_year(repeats: usize) -> String {
    format!(
        "<!doctype html><html lang=\"zh-CN\"><head>\
         <meta property=\"article:published_time\" content=\"{}\"></head>\
         <body><article><h1>Date Scale</h1><p>Body paragraph.</p></article></body></html>",
        "2000年".repeat(repeats)
    )
}

fn gen_jsonld_repeated_person_refs(n: usize) -> String {
    // Total HTML size is O(n): one Person node with O(n) structured fields plus
    // n tiny `@id` refs. Cloning the target map on each ref does O(n^2) work;
    // borrowing stays O(n).
    let extra_fields = (0..n / 2)
        .map(|i| format!(r#""f{i}":"value-{i}-padding-text""#))
        .collect::<Vec<_>>()
        .join(",");
    let ref_list = (0..n)
        .map(|_| r#"{"@id":"https://example.test/#person-heavy"}"#)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "<!doctype html><html><head><title>JSON-LD Ref Scale</title>\
         <script type=\"application/ld+json\">{{\
           \"@context\":\"https://schema.org\",\
           \"@graph\":[\
             {{\"@type\":\"Article\",\"headline\":\"JSON-LD Ref Scale\",\"author\":[{ref_list}]}},\
             {{\"@type\":\"Person\",\"@id\":\"https://example.test/#person-heavy\",\"name\":\"Ada Lovelace\",{extra_fields}}}\
           ]\
         }}</script></head>\
         <body><article><h1>JSON-LD Ref Scale</h1><p>Body paragraph.</p></article></body></html>"
    )
}

fn gen_mjx_nested_mfrac(depth: usize) -> String {
    format!(
        "<!doctype html><html><head><title>MJX Fraction Scale</title></head><body><article>\
         <h1>MJX Fraction Scale</h1><p>Formula: \
         <mjx-container jax=\"CHTML\"><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></mjx-container></p>\
         </article></body></html>",
        "<mjx-mfrac><mjx-num><mjx-den>".repeat(depth),
        "</mjx-den></mjx-num></mjx-mfrac>".repeat(depth),
    )
}

fn gen_mjx_nested_munderover(depth: usize) -> String {
    format!(
        "<!doctype html><html><head><title>MJX Limits Scale</title></head><body><article>\
         <h1>MJX Limits Scale</h1><p>Formula: \
         <mjx-container jax=\"CHTML\"><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></mjx-container></p>\
         </article></body></html>",
        "<mjx-munderover><mjx-base><mjx-under><mjx-over>".repeat(depth),
        "</mjx-over></mjx-under></mjx-base></mjx-munderover>".repeat(depth),
    )
}

fn gen_unclosed_math_annotations(count: usize) -> String {
    // Leading 520 spaces guarantee `prefilter_to_tendril` activates (>= 512 bytes).
    format!(
        "{}<!doctype html><html><head><title>Unclosed Annotation Scale</title></head><body>\
         <p>Body paragraph.</p><math>{}</math></body></html>",
        " ".repeat(520),
        "<annotation encoding=\"text/tex\">x".repeat(count),
    )
}

fn gen_inactive_tabpanels(count: usize) -> String {
    // Use `<i role="tab">` (surviving the `<button>` prefilter) and place all
    // tabpanels inside `<main><article>` so `chrome()` evaluates every panel's
    // `facts.is_inactive_tabpanel()` membership check (O(N^2) with `Vec`, O(N)
    // with `HashSet`). Include >220 distinct prose words inside `<article>` so
    // `from_tree_inner` stays on the strict extraction path instead of running
    // the `< 200`-word relaxed fallback pass twice over all `count` panels.
    let tabs = times(count, |i| {
        format!("<i role=tab aria-selected=false aria-controls=t{i:05}></i>")
    });
    let panels = times(count, |i| format!("<b role=tabpanel id=y{i:05}></b>"));
    let lead_prose = times(6, |i| {
        format!("<p>Overview section {i}: {}.</p>", text(i + 1, 36))
    });
    format!(
        "<!doctype html><html><head><title>Tabpanel Scale</title></head><body>\
         <div role=tablist>\
           <i role=tab aria-selected=true aria-controls=active></i>\
           <i role=tab aria-selected=false aria-controls=history></i>\
           {tabs}\
         </div>\
         <main><article>\
           <h1>Tabpanel Scale</h1>\
           <p>Opening paragraph introducing the multi-panel document layout cleanly.</p>\
           {lead_prose}\
           <div role=tabpanel id=active><p>Active panel content.</p></div>\
           <div role=tabpanel id=history><p>Inactive auxiliary panel text.</p></div>\
           {panels}\
           <p>Closing paragraph confirming the outer article remained the extraction root.</p>\
         </article></main></body></html>"
    )
}

#[test]
fn adversarial_metadata_author_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc_run, _) = extract_with_deadline(
            "smoke-author-long-run",
            gen_author_long_run(256),
            None,
            deadline,
        );
        assert!(doc_run.markdown.contains("Body paragraph."));
        let (doc_names, _) = extract_with_deadline(
            "smoke-author-many-names",
            gen_author_many_names(50),
            None,
            deadline,
        );
        assert!(doc_names.markdown.contains("Body paragraph."));
        return;
    }

    assert_linear_scaling(
        "adversarial-author-long-run",
        &gen_author_long_run(24_000),
        &gen_author_long_run(48_000),
        None,
        64 * 1024,
        deadline,
    );
    assert_linear_scaling(
        "adversarial-author-many-names",
        &gen_author_many_names(2_500),
        &gen_author_many_names(5_000),
        None,
        64 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_title_suffix_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc, _) = extract_with_deadline(
            "smoke-title-suffix",
            gen_title_repeated_suffix(40),
            None,
            deadline,
        );
        assert!(doc.markdown.contains("Body paragraph."));
        return;
    }

    assert_linear_scaling(
        "adversarial-title-suffix",
        &gen_title_repeated_suffix(1_200),
        &gen_title_repeated_suffix(2_400),
        None,
        64 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_cjk_date_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc, _) = extract_with_deadline(
            "smoke-cjk-date",
            gen_cjk_date_repeated_year(80),
            None,
            deadline,
        );
        assert!(doc.markdown.contains("Body paragraph."));
        return;
    }

    assert_linear_scaling(
        "adversarial-cjk-date",
        &gen_cjk_date_repeated_year(14_000),
        &gen_cjk_date_repeated_year(28_000),
        None,
        64 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_jsonld_ref_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc, _) = extract_with_deadline(
            "smoke-jsonld-ref",
            gen_jsonld_repeated_person_refs(20),
            Some("https://example.test/jsonld"),
            deadline,
        );
        assert!(doc.markdown.contains("Body paragraph."));
        return;
    }

    assert_linear_scaling(
        "adversarial-jsonld-ref",
        &gen_jsonld_repeated_person_refs(800),
        &gen_jsonld_repeated_person_refs(1_600),
        Some("https://example.test/jsonld"),
        64 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_mjx_nested_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc_frac, _) =
            extract_with_deadline("smoke-mjx-mfrac", gen_mjx_nested_mfrac(5), None, deadline);
        assert!(doc_frac.markdown.contains("MJX Fraction Scale"));
        let (doc_lim, _) = extract_with_deadline(
            "smoke-mjx-munderover",
            gen_mjx_nested_munderover(4),
            None,
            deadline,
        );
        assert!(doc_lim.markdown.contains("MJX Limits Scale"));
        return;
    }

    // Both malformed nested `<mjx-mfrac>` (Codex P0-1) and `<mjx-munderover>`
    // (Claude P0) MUST obey a strict output-byte cap (`<= 32 KiB`) and linear
    // scaling rather than 2^N / 3^N expansion.
    assert_linear_scaling(
        "adversarial-mjx-nested-mfrac",
        &gen_mjx_nested_mfrac(12),
        &gen_mjx_nested_mfrac(24),
        None,
        32 * 1024,
        deadline,
    );
    assert_linear_scaling(
        "adversarial-mjx-nested-munderover",
        &gen_mjx_nested_munderover(10),
        &gen_mjx_nested_munderover(20),
        None,
        32 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_unclosed_annotation_scale() {
    let deadline = Duration::from_secs(5);
    if !strict_perf_gate() {
        let (doc, _) = extract_with_deadline(
            "smoke-unclosed-annotation",
            gen_unclosed_math_annotations(80),
            None,
            deadline,
        );
        assert!(doc.markdown.contains("Body paragraph."));
        return;
    }

    assert_linear_scaling(
        "adversarial-unclosed-annotation",
        &gen_unclosed_math_annotations(2_000),
        &gen_unclosed_math_annotations(4_000),
        None,
        64 * 1024,
        deadline,
    );
}

#[test]
fn adversarial_inactive_tabpanel_scale() {
    let deadline = Duration::from_secs(5);
    let check_output = |doc: &Document| {
        assert!(doc.markdown.contains("Active panel content."));
        assert!(doc.markdown.contains("Opening paragraph introducing"));
        assert!(doc.markdown.contains("Closing paragraph confirming"));
        assert!(!doc.markdown.contains("Inactive auxiliary panel text."));
        assert!(
            doc.markdown.split_whitespace().count() >= 220,
            "article prose must stay above the 200-word relaxed-fallback threshold (got {} words)",
            doc.markdown.split_whitespace().count()
        );
    };
    if !strict_perf_gate() {
        let (doc, _) = extract_with_deadline(
            "smoke-inactive-tabpanel",
            gen_inactive_tabpanels(80),
            Some("https://example.test/tabs"),
            deadline,
        );
        check_output(&doc);
        return;
    }

    let html_n = gen_inactive_tabpanels(1_500);
    let html_2n = gen_inactive_tabpanels(3_000);
    let (doc, _) = run_bounded_trial(
        "adversarial-inactive-tabpanel-check",
        &html_n,
        Some("https://example.test/tabs"),
        512 * 1024,
        Duration::from_secs(10),
    );
    check_output(&doc);

    assert_linear_scaling(
        "adversarial-inactive-tabpanel",
        &html_n,
        &html_2n,
        Some("https://example.test/tabs"),
        512 * 1024,
        Duration::from_secs(10),
    );
}
