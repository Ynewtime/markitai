//! Linear-time & ReDoS performance stress suite porting all 19 deterministic
//! cases from Turndown 7.2.5 `bench/cases.js` (MIT, Dom Christie) against
//! `markitai_core::formats::extract_html`.
//!
//! Upper bounds are deliberately generous for debug CI builds while still
//! immediately catching quadratic O(N^2) DOM traversal or catastrophic regex
//! backtracking regressions on pathological inputs (`wide-16k`, `deep-500`,
//! `pre-20k`, `pre-ws-20k`, `nbsp-20k`, `code-br-20k`, `inline-16k`, `list-8k`).

use markitai_core::formats::extract_html;
use std::time::{Duration, Instant};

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
        let started = Instant::now();
        let doc = extract_html(&case.html, None).unwrap_or_else(|err| {
            panic!(
                "extract_html errored on {}/{}: {err}",
                case.group, case.name
            )
        });
        let elapsed = started.elapsed();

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
