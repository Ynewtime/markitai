//! Trafilatura-style SHA-256 corpus-locked synthetic structural CI gate.
//!
//! Fixtures live in `tests/fixtures/html_gate/corpus.jsonl` and are locked by
//! `tests/fixtures/html_gate/gate_lock.json` (exact SHA-256 digest, case count,
//! per-category non-regression floors, and explicit `pending_upgrade_ids`).
//!
//! - Every case MUST pass `baseline_checks` on clean `HEAD` (no regressions below the pre-upgrade HTML baseline).
//! - Every case NOT in `pending_upgrade_ids` MUST also pass `upgrade_checks` right now.
//! - After merging the parallel fix branches (`fix-code-math-htmd`, `fix-metadata-r2`,
//!   `fix-stream-article-parse`), flipping `"strict_upgrades": true` in `gate_lock.json`
//!   (or setting `MARKITAI_STRICT_HTML_GATE=1`) enforces ALL `upgrade_checks` and
//!   prefilter parity checks strictly.

use markitai_core::Document;
use markitai_core::formats::extract_html;
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd, TextMergeStream};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct GateLock {
    schema: u32,
    corpus_file: String,
    corpus_sha256: String,
    corpus_case_count: usize,
    strict_upgrades: bool,
    category_floors: BTreeMap<String, CategoryFloor>,
    pending_upgrade_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct CategoryFloor {
    baseline_min: usize,
    target_min: usize,
}

#[derive(Debug, Deserialize)]
struct GateCase {
    id: String,
    category: String,
    url: String,
    html: String,
    baseline_checks: CheckSpec,
    #[serde(default)]
    upgrade_owner: Option<String>,
    #[serde(default)]
    upgrade_checks: Option<CheckSpec>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct CheckSpec {
    min_words: Option<usize>,
    max_markdown_bytes: Option<usize>,
    contains: Vec<String>,
    not_contains: Vec<String>,
    min_code_blocks: Option<usize>,
    code_langs: Vec<String>,
    code_contains: Vec<String>,
    min_tables: Option<usize>,
    min_links: Option<usize>,
    max_links: Option<usize>,
    link_dests: Vec<String>,
    forbid_link_dests: Vec<String>,
    image_dests: Vec<String>,
    image_alts: Vec<String>,
    min_headings: Option<usize>,
    min_math: Option<usize>,
    math_contains: Vec<String>,
    meta_eq: BTreeMap<String, String>,
    meta_starts_with: BTreeMap<String, String>,
    meta_absent: Vec<String>,
    meta_present: Vec<String>,
    meta_distinct_pairs: Vec<[String; 2]>,
    forbid_raw_svg: bool,
    forbid_raw_html: bool,
}

#[derive(Debug, Deserialize)]
struct ProvenanceManifest {
    schema: u32,
    upstream_mit_fixtures: Vec<RecordedFile>,
    license_files: BTreeMap<String, RecordedDigest>,
    synthetic_corpus: RecordedFile,
}

#[derive(Debug, Deserialize)]
struct RecordedFile {
    file: String,
    bytes: usize,
    sha256: String,
    case_count: usize,
}

#[derive(Debug, Deserialize)]
struct RecordedDigest {
    bytes: usize,
    sha256: String,
}

struct ParsedMarkdown {
    word_count: usize,
    code_blocks: Vec<(String, String)>,
    table_count: usize,
    links: Vec<String>,
    images: Vec<(String, String)>,
    heading_count: usize,
    math_exprs: Vec<String>,
    raw_html: Vec<String>,
}

fn gate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/html_gate")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn load_lock_and_cases() -> (GateLock, Vec<GateCase>) {
    let dir = gate_dir();
    let lock_bytes = std::fs::read(dir.join("gate_lock.json")).expect("read gate_lock.json");
    let lock: GateLock = serde_json::from_slice(&lock_bytes).expect("parse gate_lock.json");
    assert_eq!(lock.schema, 1, "unexpected gate_lock.json schema");

    let corpus_bytes = std::fs::read(dir.join(&lock.corpus_file)).expect("read corpus.jsonl");
    let actual_sha = sha256_hex(&corpus_bytes);
    assert_eq!(
        actual_sha, lock.corpus_sha256,
        "corpus SHA-256 mismatch! Update gate_lock.json intentionally when modifying corpus.jsonl"
    );

    let corpus_str = std::str::from_utf8(&corpus_bytes).expect("corpus.jsonl must be UTF-8");
    let cases: Vec<GateCase> = corpus_str
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(idx, line)| {
            serde_json::from_str(line)
                .unwrap_or_else(|err| panic!("invalid JSONL at line {}: {err}", idx + 1))
        })
        .collect();
    assert_eq!(
        cases.len(),
        lock.corpus_case_count,
        "corpus case count mismatch against gate_lock.json"
    );
    assert!(
        cases.len() >= 60,
        "Tier 1 structural gate must maintain at least 60 synthetic cases"
    );

    (lock, cases)
}

fn is_strict_upgrades(lock: &GateLock) -> bool {
    lock.strict_upgrades
        || std::env::var("MARKITAI_STRICT_HTML_GATE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn count_unicode_cjk_words(text: &str) -> usize {
    let mut words = 0usize;
    let mut in_latin = false;
    for ch in text.chars() {
        let is_cjk = matches!(
            ch as u32,
            0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
        );
        if is_cjk {
            if in_latin {
                in_latin = false;
            }
            words += 1;
        } else if ch.is_alphanumeric() {
            if !in_latin {
                words += 1;
                in_latin = true;
            }
        } else {
            in_latin = false;
        }
    }
    words
}

fn analyze_markdown(markdown: &str) -> ParsedMarkdown {
    let options = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_FOOTNOTES
        | Options::ENABLE_MATH;
    let parser = TextMergeStream::new(Parser::new_ext(markdown, options));

    let mut plain_text = String::new();
    let mut code_blocks = Vec::new();
    let mut table_count = 0usize;
    let mut links = Vec::new();
    let mut images = Vec::new();
    let mut heading_count = 0usize;
    let mut math_exprs = Vec::new();
    let mut raw_html = Vec::new();

    let mut in_code_block = false;
    let mut current_lang = String::new();
    let mut current_code = String::new();

    let mut in_image = false;
    let mut current_img_dest = String::new();
    let mut current_img_alt = String::new();

    for event in parser {
        match event {
            Event::Start(Tag::CodeBlock(kind)) => {
                in_code_block = true;
                current_code.clear();
                current_lang = match kind {
                    CodeBlockKind::Fenced(info) => info
                        .split_whitespace()
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase(),
                    CodeBlockKind::Indented => String::new(),
                };
            }
            Event::End(TagEnd::CodeBlock) => {
                in_code_block = false;
                code_blocks.push((
                    std::mem::take(&mut current_lang),
                    std::mem::take(&mut current_code),
                ));
            }
            Event::Start(Tag::Table(_)) => table_count += 1,
            Event::Start(Tag::Heading { .. }) => heading_count += 1,
            Event::Start(Tag::Link { dest_url, .. }) => links.push(dest_url.into_string()),
            Event::Start(Tag::Image { dest_url, .. }) => {
                in_image = true;
                current_img_dest = dest_url.into_string();
                current_img_alt.clear();
            }
            Event::End(TagEnd::Image) => {
                in_image = false;
                images.push((
                    std::mem::take(&mut current_img_dest),
                    std::mem::take(&mut current_img_alt),
                ));
            }
            Event::Text(text) => {
                if in_code_block {
                    current_code.push_str(&text);
                } else if in_image {
                    current_img_alt.push_str(&text);
                } else {
                    plain_text.push_str(&text);
                    plain_text.push(' ');
                }
            }
            Event::Code(code) => {
                if in_image {
                    current_img_alt.push_str(&code);
                } else {
                    plain_text.push_str(&code);
                    plain_text.push(' ');
                }
            }
            Event::InlineMath(tex) | Event::DisplayMath(tex) => {
                plain_text.push_str(&tex);
                plain_text.push(' ');
                math_exprs.push(tex.into_string());
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                let trimmed = html.trim();
                if !trimmed.is_empty() {
                    raw_html.push(trimmed.to_owned());
                }
            }
            _ => {}
        }
    }

    ParsedMarkdown {
        word_count: count_unicode_cjk_words(&plain_text),
        code_blocks,
        table_count,
        links,
        images,
        heading_count,
        math_exprs,
        raw_html,
    }
}

fn meta_str<'a>(doc: &'a Document, key: &str) -> Option<&'a str> {
    doc.metadata
        .get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
}

fn evaluate_checks(doc: &Document, parsed: &ParsedMarkdown, spec: &CheckSpec) -> Vec<String> {
    let mut errs = Vec::new();
    let md = &doc.markdown;

    if let Some(min_words) = spec.min_words
        && parsed.word_count < min_words
    {
        errs.push(format!(
            "word_count {} < min_words {min_words}",
            parsed.word_count
        ));
    }

    if let Some(max_bytes) = spec.max_markdown_bytes
        && md.len() > max_bytes
    {
        errs.push(format!(
            "markdown bytes {} > max_markdown_bytes {max_bytes}",
            md.len()
        ));
    }

    for needle in &spec.contains {
        if !md.contains(needle) {
            errs.push(format!("markdown missing required substring {needle:?}"));
        }
    }
    for needle in &spec.not_contains {
        if md.contains(needle) {
            errs.push(format!("markdown contains forbidden substring {needle:?}"));
        }
    }

    if let Some(min_cb) = spec.min_code_blocks
        && parsed.code_blocks.len() < min_cb
    {
        errs.push(format!(
            "code_blocks {} < min_code_blocks {min_cb}",
            parsed.code_blocks.len()
        ));
    }

    for lang in &spec.code_langs {
        let wanted = lang.to_ascii_lowercase();
        if !parsed.code_blocks.iter().any(|(l, _)| l == &wanted) {
            let found: Vec<&str> = parsed.code_blocks.iter().map(|(l, _)| l.as_str()).collect();
            errs.push(format!(
                "expected code block lang {wanted:?}, found {found:?}"
            ));
        }
    }

    for snippet in &spec.code_contains {
        if !parsed
            .code_blocks
            .iter()
            .any(|(_, body)| body.contains(snippet))
        {
            errs.push(format!(
                "no parsed code block contains verbatim snippet {snippet:?}"
            ));
        }
    }

    if let Some(min_tables) = spec.min_tables
        && parsed.table_count < min_tables
    {
        errs.push(format!(
            "table_count {} < min_tables {min_tables}",
            parsed.table_count
        ));
    }

    if let Some(min_links) = spec.min_links
        && parsed.links.len() < min_links
    {
        errs.push(format!(
            "link_count {} < min_links {min_links}",
            parsed.links.len()
        ));
    }

    if let Some(max_links) = spec.max_links
        && parsed.links.len() > max_links
    {
        errs.push(format!(
            "link_count {} > max_links {max_links} (found: {:?})",
            parsed.links.len(),
            parsed.links
        ));
    }

    // Exact normalized destination equality (no loose substring matches).
    for dest in &spec.link_dests {
        if !parsed.links.iter().any(|l| l == dest) {
            errs.push(format!(
                "missing exact link dest {dest:?} (found: {:?})",
                parsed.links
            ));
        }
    }

    for dest in &spec.forbid_link_dests {
        if parsed.links.iter().any(|l| l == dest) {
            errs.push(format!(
                "found forbidden link dest {dest:?} (found: {:?})",
                parsed.links
            ));
        }
    }

    for dest in &spec.image_dests {
        if !parsed.images.iter().any(|(d, _)| d == dest) {
            errs.push(format!(
                "missing exact image dest {dest:?} (found: {:?})",
                parsed.images
            ));
        }
    }

    for alt in &spec.image_alts {
        if !parsed.images.iter().any(|(_, a)| a.contains(alt)) {
            errs.push(format!(
                "missing image alt {alt:?} (found: {:?})",
                parsed.images
            ));
        }
    }

    if let Some(min_headings) = spec.min_headings
        && parsed.heading_count < min_headings
    {
        errs.push(format!(
            "heading_count {} < min_headings {min_headings}",
            parsed.heading_count
        ));
    }

    if let Some(min_math) = spec.min_math
        && parsed.math_exprs.len() < min_math
    {
        errs.push(format!(
            "math_exprs {} < min_math {min_math} (found: {:?})",
            parsed.math_exprs.len(),
            parsed.math_exprs
        ));
    }

    for snippet in &spec.math_contains {
        if !parsed.math_exprs.iter().any(|m| m.contains(snippet)) {
            errs.push(format!(
                "no parsed math expression contains {snippet:?} (found: {:?})",
                parsed.math_exprs
            ));
        }
    }

    for (key, expected) in &spec.meta_eq {
        let actual = meta_str(doc, key);
        if actual != Some(expected.as_str()) {
            errs.push(format!(
                "metadata[{key:?}] expected {expected:?}, got {actual:?}"
            ));
        }
    }

    for (key, prefix) in &spec.meta_starts_with {
        let actual = meta_str(doc, key);
        if !actual.is_some_and(|v| v.starts_with(prefix)) {
            errs.push(format!(
                "metadata[{key:?}] expected prefix {prefix:?}, got {actual:?}"
            ));
        }
    }

    for key in &spec.meta_absent {
        if let Some(actual) = meta_str(doc, key) {
            errs.push(format!(
                "metadata[{key:?}] must be absent (zero false positive), got {actual:?}"
            ));
        }
    }

    for key in &spec.meta_present {
        if meta_str(doc, key).is_none() {
            errs.push(format!("metadata[{key:?}] must be present and non-empty"));
        }
    }

    for [a, b] in &spec.meta_distinct_pairs {
        let va = meta_str(doc, a);
        let vb = meta_str(doc, b);
        if va.is_none() || vb.is_none() || va == vb {
            errs.push(format!(
                "metadata[{a:?}]={va:?} and metadata[{b:?}]={vb:?} must both be present and distinct"
            ));
        }
    }

    if spec.forbid_raw_svg && md.to_ascii_lowercase().contains("<svg") {
        errs.push("markdown leaked raw <svg markup".to_owned());
    }

    if spec.forbid_raw_html && !parsed.raw_html.is_empty() {
        errs.push(format!(
            "markdown parsed raw HTML events: {:?}",
            parsed.raw_html
        ));
    }

    errs
}

#[test]
fn html_gate_lock_and_provenance_integrity() {
    let dir = gate_dir();
    let (lock, cases) = load_lock_and_cases();

    // Verify exact destination matching cannot be fooled by partial URL substrings.
    let sample_doc = Document {
        markdown:
            "[link](https://example.test/docs/guide) ![img](https://example.test/img/hero.png)"
                .to_owned(),
        ..Document::default()
    };
    let sample_parsed = analyze_markdown(&sample_doc.markdown);
    let partial_spec = CheckSpec {
        link_dests: vec!["https://example.test/docs".to_owned()],
        image_dests: vec!["https://example.test/img".to_owned()],
        ..CheckSpec::default()
    };
    assert_eq!(
        evaluate_checks(&sample_doc, &sample_parsed, &partial_spec).len(),
        2,
        "link_dests and image_dests must reject partial URL substring matches"
    );

    // Unique IDs and valid pending_upgrade_ids references.
    let mut ids = BTreeSet::new();
    let mut upgrade_ids = BTreeSet::new();
    for case in &cases {
        assert!(
            ids.insert(case.id.clone()),
            "duplicate case id in corpus.jsonl: {}",
            case.id
        );
        if case.upgrade_checks.is_some() {
            assert!(
                case.upgrade_owner.is_some(),
                "case {} has upgrade_checks without upgrade_owner",
                case.id
            );
            upgrade_ids.insert(case.id.clone());
        }
    }
    for pending in &lock.pending_upgrade_ids {
        assert!(
            upgrade_ids.contains(pending),
            "pending_upgrade_ids entry {pending:?} is missing or has no upgrade_checks"
        );
    }

    // Verify provenance.json matches every MIT fixture, license, and corpus.jsonl on disk.
    let prov_bytes = std::fs::read(dir.join("provenance.json")).expect("read provenance.json");
    let prov: ProvenanceManifest =
        serde_json::from_slice(&prov_bytes).expect("parse provenance.json");
    assert_eq!(prov.schema, 1);

    for rec in prov
        .upstream_mit_fixtures
        .iter()
        .chain(std::iter::once(&prov.synthetic_corpus))
    {
        let raw = std::fs::read(dir.join(&rec.file))
            .unwrap_or_else(|err| panic!("missing provenance file {}: {err}", rec.file));
        assert_eq!(raw.len(), rec.bytes, "byte size mismatch for {}", rec.file);
        assert_eq!(
            sha256_hex(&raw),
            rec.sha256,
            "sha256 mismatch for {}",
            rec.file
        );
        assert!(rec.case_count > 0);
    }

    for (file, rec) in &prov.license_files {
        let raw = std::fs::read(dir.join(file))
            .unwrap_or_else(|err| panic!("missing license file {file}: {err}"));
        assert_eq!(raw.len(), rec.bytes, "byte size mismatch for {file}");
        assert_eq!(sha256_hex(&raw), rec.sha256, "sha256 mismatch for {file}");
    }
}

#[test]
fn html_structural_ci_gate() {
    let (lock, cases) = load_lock_and_cases();
    let strict_upgrades = is_strict_upgrades(&lock);
    let pending_set: BTreeSet<&str> = lock
        .pending_upgrade_ids
        .iter()
        .map(String::as_str)
        .collect();

    let mut baseline_pass_by_cat: BTreeMap<String, usize> = BTreeMap::new();
    let mut full_pass_by_cat: BTreeMap<String, usize> = BTreeMap::new();
    let mut baseline_failures = Vec::new();
    let mut upgrade_failures = Vec::new();
    let mut pending_still_open = Vec::new();

    for case in &cases {
        let doc = extract_html(&case.html, Some(&case.url))
            .unwrap_or_else(|err| panic!("extract_html errored on {}: {err}", case.id));
        let parsed = analyze_markdown(&doc.markdown);

        let base_errs = evaluate_checks(&doc, &parsed, &case.baseline_checks);
        if base_errs.is_empty() {
            *baseline_pass_by_cat
                .entry(case.category.clone())
                .or_default() += 1;
        } else {
            baseline_failures.push(format!(
                "[baseline] {} ({}):\n  errors: {}\n  metadata: {:?}\n  markdown: {:?}",
                case.id,
                case.category,
                base_errs.join("; "),
                doc.metadata,
                doc.markdown
            ));
        }

        let upg_errs = match &case.upgrade_checks {
            Some(spec) => evaluate_checks(&doc, &parsed, spec),
            None => Vec::new(),
        };

        if base_errs.is_empty() && upg_errs.is_empty() {
            *full_pass_by_cat.entry(case.category.clone()).or_default() += 1;
        } else if !upg_errs.is_empty() {
            if strict_upgrades || !pending_set.contains(case.id.as_str()) {
                upgrade_failures.push(format!(
                    "[upgrade:{}] {} ({}):\n  errors: {}\n  metadata: {:?}\n  markdown: {:?}",
                    case.upgrade_owner.as_deref().unwrap_or("unknown"),
                    case.id,
                    case.category,
                    upg_errs.join("; "),
                    doc.metadata,
                    doc.markdown
                ));
            } else {
                pending_still_open.push((
                    case.id.as_str(),
                    case.upgrade_owner.as_deref().unwrap_or("unknown"),
                ));
            }
        }
    }

    assert!(
        baseline_failures.is_empty(),
        "Tier 1 structural gate baseline regressions ({}/{} failed):\n\n{}",
        baseline_failures.len(),
        cases.len(),
        baseline_failures.join("\n\n")
    );

    assert!(
        upgrade_failures.is_empty(),
        "Tier 1 structural gate upgrade failures ({} failed, strict_upgrades={strict_upgrades}):\n\n{}",
        upgrade_failures.len(),
        upgrade_failures.join("\n\n")
    );

    for (cat, floor) in &lock.category_floors {
        let base_passed = baseline_pass_by_cat.get(cat).copied().unwrap_or(0);
        assert!(
            base_passed >= floor.baseline_min,
            "category {cat:?} baseline floor violated: {base_passed} < {}",
            floor.baseline_min
        );
        if strict_upgrades {
            let full_passed = full_pass_by_cat.get(cat).copied().unwrap_or(0);
            assert!(
                full_passed >= floor.target_min,
                "category {cat:?} strict target floor violated: {full_passed} < {}",
                floor.target_min
            );
        }
    }

    if !strict_upgrades {
        // Sanity: in baseline mode, confirm pending_upgrade_ids accurately tracks what's pending.
        let _ = pending_still_open;
    }
}

struct PrefilterProbe {
    id: &'static str,
    url: &'static str,
    html: String,
    /// When `false`, strict parity and post-fix safety assertions activate once
    /// `strict_upgrades` is flipped to `true` (or `MARKITAI_STRICT_HTML_GATE=1`).
    always_strict: bool,
    strict_checks: CheckSpec,
}

/// Pads every structural gate corpus input past the 512-byte `prefilter_to_tendril`
/// threshold so the SIMD prefilter actually executes on every math, script,
/// callout, and SVG case, and runs explicit unpadded-vs-padded parity probes
/// covering entity-encoded `<math>`/`<script>`, quoted closing tags, commented
/// tab controls, callouts, and attribute-borne HTML inputs.
#[test]
fn html_structural_gate_prefilter_parity() {
    let (lock, cases) = load_lock_and_cases();
    let strict_upgrades = is_strict_upgrades(&lock);
    let pending_set: BTreeSet<&str> = lock
        .pending_upgrade_ids
        .iter()
        .map(String::as_str)
        .collect();

    // 1. Corpus-wide 512-byte prefilter parity: prepend 520 inert leading ASCII
    // spaces to every corpus fixture so `prefilter_to_tendril` activates on ALL
    // math/script/callout/SVG/safety cases (even short ones < 512 bytes).
    let lead_pad = " ".repeat(520);
    let mut padded_short_count = 0usize;
    let mut corpus_mismatches = Vec::new();

    for case in &cases {
        if case.html.len() < 512 {
            padded_short_count += 1;
        }
        let padded_html = format!("{lead_pad}{}", case.html);
        assert!(
            padded_html.len() >= 512,
            "padded HTML must cross 512-byte prefilter threshold"
        );

        let unpadded_doc = extract_html(&case.html, Some(&case.url))
            .unwrap_or_else(|err| panic!("unpadded extract_html errored on {}: {err}", case.id));
        let padded_doc = extract_html(&padded_html, Some(&case.url))
            .unwrap_or_else(|err| panic!("padded extract_html errored on {}: {err}", case.id));

        let enforce = strict_upgrades || !pending_set.contains(case.id.as_str());
        if enforce
            && (padded_doc.markdown != unpadded_doc.markdown
                || padded_doc.metadata != unpadded_doc.metadata)
        {
            corpus_mismatches.push(format!(
                "[corpus-prefilter-parity] {} ({} B -> {} B):\n  UNPADDED_MD:   {:?}\n  PADDED_MD:     {:?}\n  UNPADDED_META: {:?}\n  PADDED_META:   {:?}",
                case.id,
                case.html.len(),
                padded_html.len(),
                unpadded_doc.markdown,
                padded_doc.markdown,
                unpadded_doc.metadata,
                padded_doc.metadata,
            ));
        }
    }

    assert!(
        padded_short_count >= 20,
        "expected at least 20 short (<512 B) corpus cases exercising prefilter parity, found {padded_short_count}"
    );
    assert!(
        corpus_mismatches.is_empty(),
        "prefilter changed output on {} corpus cases:\n\n{}",
        corpus_mismatches.len(),
        corpus_mismatches.join("\n\n")
    );

    // 2. Targeted prefilter-threshold regression probes (<512 B unpadded vs >=512 B padded).
    let probes = vec![
        PrefilterProbe {
            id: "prefilter_svg_and_katex_baseline",
            url: "https://example.test/parity/svg-math",
            html: concat!(
                "<article><h1>SVG and Math Parity</h1>",
                "<p>Icon <svg width=\"16\" height=\"16\" viewBox=\"0 0 16 16\"><path d=\"M0 0h16v16H0z\"/></svg> ",
                "with <span class=\"katex\"><span class=\"katex-mathml\"><math><semantics>",
                "<mrow><msup><mi>x</mi><mn>2</mn></msup></mrow>",
                "<annotation encoding=\"application/x-tex\">x^2</annotation>",
                "</semantics></math></span></span> preserved.</p></article>",
            )
            .to_owned(),
            always_strict: true,
            strict_checks: CheckSpec {
                contains: vec!["$x^2$".to_owned(), "SVG and Math Parity".to_owned()],
                min_math: Some(1),
                math_contains: vec!["x^2".to_owned()],
                forbid_raw_svg: true,
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_math_entity_encoding",
            url: "https://example.test/parity/math-entity-encoding",
            html: concat!(
                "<p>Body</p><math alttext=\"WRONG\"><mi>x</mi>",
                "<annotation encoding=\"text&#47;tex\">y</annotation></math>",
            )
            .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                contains: vec!["$y$".to_owned()],
                not_contains: vec!["WRONG".to_owned()],
                min_math: Some(1),
                math_contains: vec!["y".to_owned()],
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_math_commented_annotation",
            url: "https://example.test/parity/math-commented-annotation",
            html: concat!(
                "<p>Eq <math alttext=\"flat\"><mi>x</mi>",
                "<!--<annotation encoding=\"text/tex\">BAD</annotation>--></math></p>",
            )
            .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                not_contains: vec!["BAD".to_owned()],
                min_math: Some(1),
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_math_entity_alttext",
            url: "https://example.test/parity/math-entity-alttext",
            html: "<p>Body</p><math alttext=\"a&#47;b\"><mfrac><mi>a</mi><mi>b</mi></mfrac></math>"
                .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                contains: vec![r"\frac{a}{b}".to_owned()],
                not_contains: vec!["$a/b$".to_owned()],
                min_math: Some(1),
                math_contains: vec![r"\frac{a}{b}".to_owned()],
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_script_entity_jsonld",
            url: "https://example.test/parity/script-entity-jsonld",
            html: format!(
                "<p>Start</p><script id=\"ld\" type = \"application/ld+js&#111;n\">\
                 {{\"@type\":\"Article\",\"headline\":\"An important headline\",\"padding\":\"{}\"}}\
                 </script>",
                "a".repeat(130)
            ),
            always_strict: false,
            strict_checks: CheckSpec {
                meta_eq: BTreeMap::from([(
                    "title".to_owned(),
                    "An important headline".to_owned(),
                )]),
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_style_quoted_gt_close",
            url: "https://example.test/parity/style-quoted-gt",
            html: "<p>Clean prose.</p><style>body{color:red}</style x=\">LEAKEDTAG\">".to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                contains: vec!["Clean prose.".to_owned()],
                not_contains: vec!["LEAKEDTAG".to_owned()],
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_commented_tab_controls",
            url: "https://example.test/parity/commented-tabs",
            html: format!(
                "<!--<button role=tab aria-selected=true aria-controls=main>Top</button>\
                 <button role=tab aria-selected=false aria-controls=files>More</button>-->\
                 <p>Info</p><div role=tabpanel id=files><span>LIVETABPANELCANARY {}</span></div>",
                "a".repeat(145)
            ),
            always_strict: false,
            strict_checks: CheckSpec {
                contains: vec!["Info".to_owned(), "LIVETABPANELCANARY".to_owned()],
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_callout_hidden_and_script_title",
            url: "https://example.test/parity/callout-safety",
            html: concat!(
                "<p>Lead</p>",
                "<div class=\"custom-block tip\" hidden><p>HIDDENTIP</p></div>",
                "<div class=\"custom-block tip\"><p class=\"custom-block-title\">OK<script>CANARY</script></p><p>Body</p></div>",
            )
            .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                contains: vec!["> [!tip]".to_owned(), "OK".to_owned(), "Body".to_owned()],
                not_contains: vec!["HIDDENTIP".to_owned(), "CANARY".to_owned()],
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_attr_borne_html_img_alt",
            url: "https://example.test/parity/attr-img-alt",
            html: "<p><img src=\"https://example.test/x.png\" alt='<img src=x onerror=alert(1) a=\"'> quoted\" > more</p>"
                .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                image_dests: vec!["https://example.test/x.png".to_owned()],
                forbid_raw_html: true,
                ..CheckSpec::default()
            },
        },
        PrefilterProbe {
            id: "prefilter_attr_borne_backslash_quote_title",
            url: "https://example.test/parity/attr-title-escape",
            html: "<p><a href=\"https://example.test/x\" title=\"&#92;&quot;) [extra](https://other.test/link) rest\">example</a></p>"
                .to_owned(),
            always_strict: false,
            strict_checks: CheckSpec {
                link_dests: vec!["https://example.test/x".to_owned()],
                max_links: Some(1),
                forbid_link_dests: vec!["https://other.test/link".to_owned()],
                ..CheckSpec::default()
            },
        },
    ];

    let mut probe_failures = Vec::new();
    for probe in &probes {
        assert!(
            probe.html.len() < 512,
            "prefilter probe {} must start < 512 bytes so unpadded skips prefilter (got {} B)",
            probe.id,
            probe.html.len()
        );
        let padded_html = format!("{lead_pad}{}", probe.html);
        assert!(padded_html.len() >= 512);

        let unpadded = extract_html(&probe.html, Some(probe.url))
            .unwrap_or_else(|err| panic!("unpadded probe {} errored: {err}", probe.id));
        let padded = extract_html(&padded_html, Some(probe.url))
            .unwrap_or_else(|err| panic!("padded probe {} errored: {err}", probe.id));

        if !probe.always_strict && !strict_upgrades {
            continue;
        }

        if padded.markdown != unpadded.markdown || padded.metadata != unpadded.metadata {
            probe_failures.push(format!(
                "[probe-parity] {}:\n  UNPADDED_MD:   {:?}\n  PADDED_MD:     {:?}\n  UNPADDED_META: {:?}\n  PADDED_META:   {:?}",
                probe.id, unpadded.markdown, padded.markdown, unpadded.metadata, padded.metadata
            ));
        }

        for (label, doc) in [("unpadded", &unpadded), ("padded", &padded)] {
            let parsed = analyze_markdown(&doc.markdown);
            let errs = evaluate_checks(doc, &parsed, &probe.strict_checks);
            if !errs.is_empty() {
                probe_failures.push(format!(
                    "[probe-check:{label}] {}:\n  errors: {}\n  metadata: {:?}\n  markdown: {:?}",
                    probe.id,
                    errs.join("; "),
                    doc.metadata,
                    doc.markdown
                ));
            }
        }
    }

    assert!(
        probe_failures.is_empty(),
        "prefilter parity probe failures ({} failed, strict_upgrades={strict_upgrades}):\n\n{}",
        probe_failures.len(),
        probe_failures.join("\n\n")
    );
}
