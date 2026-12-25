//! Structured and heuristic HTML page metadata extraction:
//! relaxed JSON-LD (`@graph`/`@id`, control chars, HTML entities),
//! placeholder/brand hygiene, 3-tier CJK-aware title cleaning,
//! multi-source author extraction with guarded pre-pruning DOM fallbacks,
//! strict published-vs-modified multi-locale date parsing, BCP-47 language,
//! and description extraction.

use super::{Attribute, Landmarks, is_hidden, plain};
use chrono::{DateTime, Datelike};
use scraper::{ElementRef, Html, Node};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use url::Url;

const ARTICLE_TYPES: &[&str] = &[
    "Article",
    "BlogPosting",
    "NewsArticle",
    "TechArticle",
    "SocialMediaPosting",
    "ScholarlyArticle",
    "Report",
    "OpinionNewsArticle",
    "AnalysisNewsArticle",
    "ReportageNewsArticle",
    "LiveBlogPosting",
    "DiscussionForumPosting",
    "Posting",
];

const WEBPAGE_TYPES: &[&str] = &["WebPage", "ItemPage", "CollectionPage"];

const NON_TITLE_TYPES: &[&str] = &[
    "WebSite",
    "Organization",
    "NewsMediaOrganization",
    "Corporation",
    "EducationalOrganization",
    "GovernmentOrganization",
    "LocalBusiness",
    "Brand",
    "Person",
    "BreadcrumbList",
    "ListItem",
    "ImageObject",
    "VideoObject",
    "SearchAction",
    "ReadAction",
    "Comment",
    "Offer",
    "AggregateRating",
];

const BRAND_NOISE_WORDS: &[&str] = &[
    "the",
    "blog",
    "engineering",
    "tech",
    "technical",
    "official",
    "docs",
    "documentation",
    "wiki",
    "news",
    "journal",
    "website",
    "home",
    "homepage",
    "博客",
    "官网",
    "文档",
];

const SITE_INDICATORS: &[&str] = &[
    "blog",
    "engineering",
    "developer",
    "developers",
    "tech",
    "technical",
    "technology",
    "talk",
    "talks",
    "lab",
    "labs",
    "news",
    "journal",
    "insights",
    "docs",
    "documentation",
    "manual",
    "reference",
    "wiki",
    "wikipedia",
    "magazine",
    "press",
    "dev",
    "io",
    "website",
    "site",
    "portal",
];

const CJK_SITE_INDICATORS: &[&str] = &[
    "博客",
    "文档",
    "百科",
    "官网",
    "周刊",
    "社区",
    "专栏",
    "日报",
    "新闻",
    "技术",
    "中文网",
    "开发者",
    "官方",
];

const META_PUBLISHED_KEYS: &[&str] = &[
    "article:published_time",
    "article:published",
    "og:published_time",
    "publishdate",
    "publish_date",
    "pubdate",
    "datepublished",
    "dc.date.issued",
    "dc:date.issued",
    "dc.date.created",
    "dcterms.created",
    "dcterms.issued",
    "datecreated",
    "published_at",
    "parsely-pub-date",
    "sailthru.date",
    "citation_publication_date",
    "citation_online_date",
    "dc.date",
    "dc:date",
    "date",
];

const META_MODIFIED_KEYS: &[&str] = &[
    "article:modified_time",
    "article:modified",
    "og:updated_time",
    "og:modified_time",
    "datemodified",
    "last-modified",
    "dcterms.modified",
    "dc.date.modified",
    "revised",
];

/// Extracted page metadata ready to insert into `Document.metadata`.
pub(super) struct PageMetadata {
    pub title: Option<String>,
    pub author: Option<String>,
    pub site: Option<String>,
    pub published: Option<String>,
    pub modified: Option<String>,
    pub description: Option<String>,
    pub language: Option<String>,
    pub jsonld_documents: Vec<Value>,
}

// ---------------------------------------------------------------------------
// HTML entity decoding & text hygiene
// ---------------------------------------------------------------------------

/// Decode HTML5 numeric (`&#123;`, `&#x1F62D;`) and common named entities.
/// Out-of-range, NUL (`&#x0;`), and surrogate code points map to U+FFFD per
/// the HTML5 character reference specification; invalid references (e.g.
/// `&#xg;`) are left untouched.
pub(super) fn unescape_html_entities(input: &str) -> Cow<'_, str> {
    if !input.contains('&') {
        return Cow::Borrowed(input);
    }
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut last = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'&' {
            i += 1;
            continue;
        }
        let Some(semi_rel) = bytes[i + 1..bytes.len().min(i + 34)]
            .iter()
            .position(|&b| b == b';')
        else {
            i += 1;
            continue;
        };
        let end = i + 1 + semi_rel;
        let body = &input[i + 1..end];
        if let Some(decoded) = decode_entity_body(body) {
            out.push_str(&input[last..i]);
            out.push_str(decoded.as_ref());
            i = end + 1;
            last = i;
        } else {
            i += 1;
        }
    }
    if last == 0 {
        return Cow::Borrowed(input);
    }
    out.push_str(&input[last..]);
    Cow::Owned(out)
}

fn decode_entity_body(body: &str) -> Option<Cow<'static, str>> {
    if let Some(rest) = body.strip_prefix('#') {
        if rest.is_empty() {
            return None;
        }
        let code_point: Option<u32> =
            if let Some(hex) = rest.strip_prefix('x').or_else(|| rest.strip_prefix('X')) {
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                u32::from_str_radix(hex, 16).ok()
            } else {
                if !rest.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                rest.parse::<u32>().ok()
            };
        let ch = match code_point {
            None | Some(0) | Some(0xD800..=0xDFFF) => '\u{FFFD}',
            Some(cp @ 0x80..=0x9F) => html5_c1_char(cp),
            Some(cp) if cp > 0x10_FFFF => '\u{FFFD}',
            Some(cp) => char::from_u32(cp).unwrap_or('\u{FFFD}'),
        };
        return Some(Cow::Owned(ch.to_string()));
    }
    named_entity(body).map(Cow::Borrowed)
}

fn html5_c1_char(cp: u32) -> char {
    match cp {
        0x80 => '\u{20AC}',
        0x82 => '\u{201A}',
        0x83 => '\u{0192}',
        0x84 => '\u{201E}',
        0x85 => '\u{2026}',
        0x86 => '\u{2020}',
        0x87 => '\u{2021}',
        0x88 => '\u{02C6}',
        0x89 => '\u{2030}',
        0x8A => '\u{0160}',
        0x8B => '\u{2039}',
        0x8C => '\u{0152}',
        0x8E => '\u{017D}',
        0x91 => '\u{2018}',
        0x92 => '\u{2019}',
        0x93 => '\u{201C}',
        0x94 => '\u{201D}',
        0x95 => '\u{2022}',
        0x96 => '\u{2013}',
        0x97 => '\u{2014}',
        0x98 => '\u{02DC}',
        0x99 => '\u{2122}',
        0x9A => '\u{0161}',
        0x9B => '\u{203A}',
        0x9C => '\u{0153}',
        0x9E => '\u{017E}',
        0x9F => '\u{0178}',
        _ => char::from_u32(cp).unwrap_or('\u{FFFD}'),
    }
}

fn named_entity(name: &str) -> Option<&'static str> {
    Some(match name {
        "amp" | "AMP" => "&",
        "lt" | "LT" => "<",
        "gt" | "GT" => ">",
        "quot" | "QUOT" => "\"",
        "apos" => "'",
        "nbsp" => " ",
        "ensp" => "\u{2002}",
        "emsp" => "\u{2003}",
        "thinsp" => "\u{2009}",
        "shy" => "",
        "ndash" => "–",
        "mdash" => "—",
        "hellip" => "…",
        "lsquo" => "‘",
        "rsquo" => "’",
        "sbquo" => "‚",
        "ldquo" => "“",
        "rdquo" => "”",
        "bdquo" => "„",
        "laquo" => "«",
        "raquo" => "»",
        "lsaquo" => "‹",
        "rsaquo" => "›",
        "bull" => "•",
        "middot" => "·",
        "copy" | "COPY" => "©",
        "reg" | "REG" => "®",
        "trade" => "™",
        "times" => "×",
        "divide" => "÷",
        "plusmn" => "±",
        "deg" => "°",
        "euro" => "€",
        "pound" => "£",
        "yen" => "¥",
        "cent" => "¢",
        "sect" => "§",
        "para" => "¶",
        "dagger" => "†",
        "Dagger" => "‡",
        "permil" => "‰",
        "prime" => "′",
        "Prime" => "″",
        "frasl" => "⁄",
        "Agrave" => "À",
        "Aacute" => "Á",
        "Acirc" => "Â",
        "Atilde" => "Ã",
        "Auml" => "Ä",
        "Aring" => "Å",
        "AElig" => "Æ",
        "Ccedil" => "Ç",
        "Egrave" => "È",
        "Eacute" => "É",
        "Ecirc" => "Ê",
        "Euml" => "Ë",
        "Igrave" => "Ì",
        "Iacute" => "Í",
        "Icirc" => "Î",
        "Iuml" => "Ï",
        "Ntilde" => "Ñ",
        "Ograve" => "Ò",
        "Oacute" => "Ó",
        "Ocirc" => "Ô",
        "Otilde" => "Õ",
        "Ouml" => "Ö",
        "Oslash" => "Ø",
        "Ugrave" => "Ù",
        "Uacute" => "Ú",
        "Ucirc" => "Û",
        "Uuml" => "Ü",
        "Yacute" => "Ý",
        "szlig" => "ß",
        "agrave" => "à",
        "aacute" => "á",
        "acirc" => "â",
        "atilde" => "ã",
        "auml" => "ä",
        "aring" => "å",
        "aelig" => "æ",
        "ccedil" => "ç",
        "egrave" => "è",
        "eacute" => "é",
        "ecirc" => "ê",
        "euml" => "ë",
        "igrave" => "ì",
        "iacute" => "í",
        "icirc" => "î",
        "iuml" => "ï",
        "ntilde" => "ñ",
        "ograve" => "ò",
        "oacute" => "ó",
        "ocirc" => "ô",
        "otilde" => "õ",
        "ouml" => "ö",
        "oslash" => "ø",
        "ugrave" => "ù",
        "uacute" => "ú",
        "ucirc" => "û",
        "uuml" => "ü",
        "yacute" => "ý",
        "yuml" => "ÿ",
        "OElig" => "Œ",
        "oelig" => "œ",
        "Scaron" => "Š",
        "scaron" => "š",
        "Yuml" => "Ÿ",
        _ => return None,
    })
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Collapse NBSP and ASCII/Unicode whitespace without decoding HTML entities.
/// Used for text already decoded once by `html5ever` (`<title>`, `<h1>`, DOM text)
/// or already cleaned upstream, preventing accidental double-decoding of literal
/// entity mentions such as `"What is &amp;nbsp; in HTML?"`.
fn normalize_whitespace_text(raw: &str) -> String {
    if !raw.contains('\u{00A0}') {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && !trimmed
                .bytes()
                .any(|b| matches!(b, b'\n' | b'\r' | b'\t' | 0x0B | 0x0C))
            && !trimmed.contains("  ")
            && (trimmed.is_ascii() || !trimmed.chars().any(|c| c != ' ' && c.is_whitespace()))
        {
            return trimmed.to_owned();
        }
    }
    raw.replace('\u{00A0}', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Decode HTML entities once (for `<script type="application/ld+json">` RAWTEXT
/// strings, which `html5ever` does not entity-decode) and normalize whitespace.
fn clean_meta_text(raw: &str) -> String {
    if !raw.contains('&') {
        return normalize_whitespace_text(raw);
    }
    let decoded = unescape_html_entities(raw);
    normalize_whitespace_text(&decoded)
}

/// Clean `<meta content="...">` attribute values (already decoded once by `html5ever`).
/// Decodes numeric character references (`&#x1F62D;`, `&#128557;`) and CMS double-encoded
/// entities (`&quot;`, `&mdash;`, etc.), while preserving literal HTML-entity documentation
/// mentions flanked by whitespace (e.g. `"What is &nbsp; in HTML?"`).
fn clean_meta_attr_text(raw: &str) -> String {
    let bounded = truncate_utf8(raw, 16_384);
    if !bounded.contains('&') {
        return normalize_whitespace_text(bounded);
    }
    let bytes = bounded.as_bytes();
    let mut out = String::with_capacity(bounded.len());
    let mut i = 0usize;
    let mut last = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'&' {
            i += 1;
            continue;
        }
        let Some(semi_rel) = bytes[i + 1..bytes.len().min(i + 34)]
            .iter()
            .position(|&b| b == b';')
        else {
            i += 1;
            continue;
        };
        let end = i + 1 + semi_rel;
        let body = &bounded[i + 1..end];
        // Preserve whitespace-flanked literal HTML entity names like `"What is &nbsp; in HTML?"`.
        let is_literal_html_entity_mention =
            matches!(body, "nbsp" | "lt" | "LT" | "gt" | "GT" | "amp" | "AMP")
                && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                && bytes.get(end + 1).is_none_or(|&b| {
                    b.is_ascii_whitespace() || matches!(b, b'?' | b'!' | b'.' | b',' | b')')
                });
        if !is_literal_html_entity_mention && let Some(decoded) = decode_entity_body(body) {
            out.push_str(&bounded[last..i]);
            out.push_str(decoded.as_ref());
            i = end + 1;
            last = i;
            continue;
        }
        i += 1;
    }
    if last == 0 {
        return normalize_whitespace_text(bounded);
    }
    out.push_str(&bounded[last..]);
    normalize_whitespace_text(&out)
}

/// True when `trimmed` contains one or more CMS template tokens (`{{...}}`,
/// `${...}`, `<%...%>`, `{%...%}`) and NO alphanumeric text remains outside them.
/// Preserves technical titles like `"How to use ${var} expansion in Bash"` and
/// `"Escaping {{ mustache }} tags in Vue"`.
fn is_only_template_placeholders(trimmed: &str) -> bool {
    if trimmed.len() > 512 {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut found_token = false;
    let mut has_outside_alnum = false;
    while i < bytes.len() {
        let opener: Option<(&str, &str)> = if trimmed[i..].starts_with("{{") {
            Some(("{{", "}}"))
        } else if trimmed[i..].starts_with("${") {
            Some(("${", "}"))
        } else if trimmed[i..].starts_with("<%") {
            Some(("<%", "%>"))
        } else if trimmed[i..].starts_with("{%") {
            Some(("{%", "%}"))
        } else {
            None
        };
        if let Some((open, close)) = opener {
            let body_start = i + open.len();
            let search_end = (body_start + 80).min(bytes.len());
            let mut valid_end = search_end;
            while valid_end > body_start && !trimmed.is_char_boundary(valid_end) {
                valid_end -= 1;
            }
            if let Some(rel) = trimmed[body_start..valid_end].find(close) {
                found_token = true;
                i = body_start + rel + close.len();
                continue;
            }
        }
        let ch = trimmed[i..].chars().next().unwrap();
        if ch.is_alphanumeric() {
            has_outside_alnum = true;
            if found_token {
                return false;
            }
        }
        i += ch.len_utf8();
    }
    found_token && !has_outside_alnum
}

/// Whether a string is an unresolved CMS template literal (e.g. `{{title}}`,
/// `#author.fullName`, `#author.fullName}`, `${name}`) or contains no letters
/// or digits (e.g. `. .`, `-`, `_`, `...`).
pub(super) fn is_placeholder_value(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return true;
    }
    if !trimmed.chars().any(char::is_alphanumeric) {
        return true;
    }
    if is_only_template_placeholders(trimmed) {
        return true;
    }
    // Single-brace whole-value template like `{author}` or `{page.title}`.
    if trimmed.len() <= 128
        && let Some(inner) = trimmed.strip_prefix('{').and_then(|r| r.strip_suffix('}'))
    {
        let inner = inner.trim();
        if !inner.is_empty()
            && inner
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'$'))
        {
            return true;
        }
    }
    // `#a.b` or `#author.fullName}` — note a plain hashtag like `#TidyTuesday week 12` stays valid.
    if trimmed.len() <= 128
        && let Some(rest) = trimmed.strip_prefix('#')
    {
        let body = rest.strip_suffix('}').unwrap_or(rest);
        if is_dotted_identifier(body) {
            return true;
        }
    }
    false
}

/// Stricter placeholder check for non-title fields (author, site, date, language)
/// where curly braces never appear in genuine values.
fn is_strict_placeholder(s: &str) -> bool {
    is_placeholder_value(s) || s.contains('{') || s.contains('}')
}

fn is_dotted_identifier(s: &str) -> bool {
    let mut segments = s.split('.');
    let Some(first) = segments.next() else {
        return false;
    };
    let valid_first = first
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'$')
        && first
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$');
    if !valid_first {
        return false;
    }
    let mut count = 0usize;
    for seg in segments {
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        {
            return false;
        }
        count += 1;
    }
    count >= 1
}

/// Whether a metadata value is a web address, which names a page, not a person.
pub(super) fn web_address(value: &str) -> bool {
    let value = value.trim();
    value.starts_with("//") || (value.contains("://") && !value.contains(char::is_whitespace))
}

/// A title's letters and digits in lower case: what two spellings of one title
/// share (`Rust (programming language) - Wikipedia`, `Rust (programming language)`).
pub(super) fn comparable(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF // Hiragana & Katakana
            | 0x3400..=0x4DBF // CJK Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xAC00..=0xD7AF // Hangul Syllables
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
            | 0x20000..=0x2A6DF // CJK Extension B
    )
}

/// CJK-aware word/unit count: each ASCII/Latin word counts as 1 unit and each
/// pair of CJK ideographs/kana/hangul counts as 1 unit (ceil), so short CJK
/// titles and site names are never miscounted as 1 word.
fn cjk_aware_units(s: &str) -> usize {
    let mut units = 0usize;
    let mut in_latin = false;
    let mut cjk = 0usize;
    for ch in s.chars() {
        if is_cjk(ch) {
            if in_latin {
                units += 1;
                in_latin = false;
            }
            cjk += 1;
        } else if ch.is_alphanumeric() {
            in_latin = true;
        } else if in_latin {
            units += 1;
            in_latin = false;
        }
    }
    if in_latin {
        units += 1;
    }
    units + cjk.div_ceil(2)
}

/// Whether `candidate` merely echoes the site name, author name, or bare domain
/// label (e.g., brand-only `og:title`).
pub(super) fn is_site_identifier(
    candidate: &str,
    author_norm: Option<&str>,
    site_norm: Option<&str>,
    domain_norm: Option<&str>,
) -> bool {
    let norm = candidate.trim().to_lowercase();
    if norm.is_empty() {
        return true;
    }
    if site_norm.is_some_and(|s| !s.is_empty() && norm == s) {
        return true;
    }
    if author_norm.is_some_and(|a| !a.is_empty() && norm == a) {
        return true;
    }
    if let Some(dom) = domain_norm.filter(|d| !d.is_empty()) {
        let cand_alnum: String = norm
            .chars()
            .filter(|ch| ch.is_ascii_alphanumeric())
            .collect();
        if !cand_alnum.is_empty() && cand_alnum == dom {
            return true;
        }
    }
    false
}

fn domain_label(source_url: Option<&Url>) -> Option<String> {
    let host = source_url?.host_str()?.trim_end_matches('.');
    let host = host
        .strip_prefix("www.")
        .or_else(|| host.strip_prefix("WWW."))
        .unwrap_or(host);
    let stem = host.rsplit_once('.').map_or(host, |(left, _)| left);
    let label: String = stem
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    (!label.is_empty()).then_some(label)
}

// ---------------------------------------------------------------------------
// Meta tag lookups (supporting space-separated property/name tokens)
// ---------------------------------------------------------------------------

#[inline]
fn attr_matches_key(attr_value: &str, key: &str) -> bool {
    let trimmed = attr_value.trim();
    if trimmed.len() == key.len() {
        return trimmed.eq_ignore_ascii_case(key);
    }
    trimmed.len() > key.len()
        && trimmed.as_bytes().iter().any(u8::is_ascii_whitespace)
        && trimmed
            .split_ascii_whitespace()
            .any(|token| token.len() == key.len() && token.eq_ignore_ascii_case(key))
}

fn meta_key_index(element: ElementRef<'_>, keys: &[&str], limit: usize) -> Option<usize> {
    let mut best = limit;
    for (attr_name, attr_val) in &element.value().attrs {
        if attr_name.prefix.is_some() || !attr_name.ns.is_empty() {
            continue;
        }
        let local = &*attr_name.local;
        if local != "property" && local != "name" && local != "itemprop" {
            continue;
        }
        let val = attr_val.trim();
        if val.is_empty() {
            continue;
        }
        let has_ws = val.as_bytes().iter().any(u8::is_ascii_whitespace);
        if !has_ws {
            let vlen = val.len();
            for (idx, &key) in keys[..best].iter().enumerate() {
                if vlen == key.len() && val.eq_ignore_ascii_case(key) {
                    best = idx;
                    if best == 0 {
                        return Some(0);
                    }
                    break;
                }
            }
        } else {
            for (idx, &key) in keys[..best].iter().enumerate() {
                if val
                    .split_ascii_whitespace()
                    .any(|token| token.len() == key.len() && token.eq_ignore_ascii_case(key))
                {
                    best = idx;
                    if best == 0 {
                        return Some(0);
                    }
                    break;
                }
            }
        }
    }
    (best < limit).then_some(best)
}

fn meta_matches(element: ElementRef<'_>, key: &str) -> bool {
    meta_key_index(element, &[key], 1).is_some()
}

/// First non-empty, non-placeholder `content` of a `<meta>` whose `property`,
/// `name`, or `itemprop` matches one of `keys` (tried in `keys` order).
pub(super) fn meta(metas: &[ElementRef<'_>], keys: &[&str]) -> Option<String> {
    if metas.is_empty() || keys.is_empty() {
        return None;
    }
    let mut best_idx = keys.len();
    let mut best_val: Option<String> = None;
    for &element in metas {
        let Some(idx) = meta_key_index(element, keys, best_idx) else {
            continue;
        };
        let Some(raw) = element.value().attribute("content") else {
            continue;
        };
        let cleaned = clean_meta_attr_text(raw);
        if cleaned.is_empty() || is_placeholder_value(&cleaned) {
            continue;
        }
        best_idx = idx;
        best_val = Some(cleaned);
        if best_idx == 0 {
            break;
        }
    }
    best_val
}

fn meta_all(metas: &[ElementRef<'_>], keys: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    for key in keys {
        for &element in metas {
            if meta_matches(element, key)
                && let Some(raw) = element.value().attribute("content")
            {
                let cleaned = clean_meta_attr_text(raw);
                if !cleaned.is_empty() && !is_placeholder_value(&cleaned) {
                    found.push(cleaned);
                }
            }
        }
        if !found.is_empty() {
            break;
        }
    }
    found
}

fn meta_http_equiv(metas: &[ElementRef<'_>], key: &str) -> Option<String> {
    for &element in metas {
        if element
            .value()
            .attribute("http-equiv")
            .is_some_and(|v| attr_matches_key(v, key))
            && let Some(raw) = element.value().attribute("content")
        {
            let cleaned = clean_meta_attr_text(raw);
            if !cleaned.is_empty() && !is_placeholder_value(&cleaned) {
                return Some(cleaned);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Relaxed JSON-LD parsing, @graph flattening & cross-block @id resolution
// ---------------------------------------------------------------------------

fn escape_raw_controls_in_json_strings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    for ch in text.chars() {
        if in_str {
            if esc {
                out.push(ch);
                esc = false;
            } else if ch == '\\' {
                out.push(ch);
                esc = true;
            } else if ch == '"' {
                out.push(ch);
                in_str = false;
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else if ch == '\t' {
                out.push_str("\\t");
            } else if (ch as u32) < 0x20 {
                out.push(' ');
            } else {
                out.push(ch);
            }
        } else {
            if ch == '"' {
                in_str = true;
            }
            if (ch as u32) < 0x20 && !matches!(ch, '\n' | '\r' | '\t') {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
    out
}

/// Remove trailing commas before `}` or `]` outside JSON string literals.
fn strip_trailing_commas(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if in_str {
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += ch_len;
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
            i += ch_len;
            continue;
        }
        if ch == ',' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += ch_len;
    }
    out
}

fn strip_comment_or_cdata_wrapper(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(inner) = s.strip_prefix("<!--").and_then(|r| r.strip_suffix("-->")) {
        s = inner.trim();
    }
    if let Some(inner) = s
        .strip_prefix("//<![CDATA[")
        .or_else(|| s.strip_prefix("/*<![CDATA[*/"))
        .or_else(|| s.strip_prefix("<![CDATA["))
    {
        s = inner
            .trim()
            .strip_suffix("//]]>")
            .or_else(|| inner.trim().strip_suffix("/*]]>*/"))
            .or_else(|| inner.trim().strip_suffix("]]>"))
            .unwrap_or(inner)
            .trim();
    }
    s
}

pub(super) fn parse_json_relaxed(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }
    let escaped = escape_raw_controls_in_json_strings(trimmed);
    if let Ok(value) = serde_json::from_str::<Value>(&escaped) {
        return Some(value);
    }
    let unwrapped = strip_comment_or_cdata_wrapper(trimmed);
    let cleaned = strip_trailing_commas(&escape_raw_controls_in_json_strings(unwrapped));
    if let Ok(value) = serde_json::from_str::<Value>(&cleaned) {
        return Some(value);
    }
    if unwrapped.contains("&quot;") || unwrapped.contains("&#34;") || unwrapped.contains("&#x22;") {
        let decoded = unescape_html_entities(unwrapped);
        let decoded_cleaned = strip_trailing_commas(&escape_raw_controls_in_json_strings(&decoded));
        if let Ok(value) = serde_json::from_str::<Value>(&decoded_cleaned) {
            return Some(value);
        }
    }
    None
}

fn normalize_types(raw_type: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    let push_one = |s: &str, out: &mut Vec<String>| {
        let t = s.trim();
        let t = t.rsplit('/').next().unwrap_or(t);
        let t = t.rsplit(':').next().unwrap_or(t).trim();
        if !t.is_empty() && !out.iter().any(|existing| existing == t) {
            out.push(t.to_owned());
        }
    };
    match raw_type {
        Some(Value::String(s)) => push_one(s, &mut out),
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    push_one(s, &mut out);
                }
            }
        }
        _ => {}
    }
    out
}

fn is_article_type(types: &[String]) -> bool {
    types
        .iter()
        .any(|t| ARTICLE_TYPES.iter().any(|k| t.eq_ignore_ascii_case(k)))
}

fn is_webpage_type(types: &[String]) -> bool {
    types
        .iter()
        .any(|t| WEBPAGE_TYPES.iter().any(|k| t.eq_ignore_ascii_case(k)))
}

fn is_non_title_type(types: &[String]) -> bool {
    !types.is_empty()
        && !is_article_type(types)
        && !is_webpage_type(types)
        && types
            .iter()
            .all(|t| NON_TITLE_TYPES.iter().any(|k| t.eq_ignore_ascii_case(k)))
}

fn value_is_empty(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(arr) => arr.is_empty(),
        _ => false,
    }
}

struct JsonLd {
    documents: Vec<Value>,
    id_index: HashMap<String, Map<String, Value>>,
}

impl JsonLd {
    fn parse(scripts: &[ElementRef<'_>]) -> Self {
        fn collect(value: Value, documents: &mut Vec<Value>, depth: usize) {
            if depth > 64 {
                return;
            }
            match value {
                Value::Object(mut object) => {
                    let graph = object.remove("@graph");
                    documents.push(Value::Object(object));
                    if let Some(graph) = graph {
                        collect(graph, documents, depth + 1);
                    }
                }
                Value::Array(values) => {
                    for value in values {
                        collect(value, documents, depth + 1);
                    }
                }
                _ => {}
            }
        }
        fn index_ids(value: &Value, index: &mut HashMap<String, Map<String, Value>>, depth: usize) {
            const INDEXED_KEYS: &[&str] =
                &["@type", "name", "givenName", "familyName", "alternateName"];
            if depth > 25 {
                return;
            }
            match value {
                Value::Array(items) => {
                    for item in items {
                        index_ids(item, index, depth + 1);
                    }
                }
                Value::Object(map) => {
                    if let Some(id) = map
                        .get("@id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                    {
                        let entry = index.entry(id.to_owned()).or_default();
                        for &k in INDEXED_KEYS {
                            if let Some(v) = map.get(k)
                                && (!entry.contains_key(k)
                                    || (value_is_empty(&entry[k]) && !value_is_empty(v)))
                            {
                                entry.insert(k.to_owned(), v.clone());
                            }
                        }
                    }
                    for v in map.values() {
                        if v.is_object() || v.is_array() {
                            index_ids(v, index, depth + 1);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut documents = Vec::new();
        let mut id_index = HashMap::new();
        for &script in scripts {
            let is_jsonld = script.value().attribute("type").is_some_and(|kind| {
                kind.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/ld+json")
            });
            if !is_jsonld {
                continue;
            }
            let raw = script.text().collect::<String>();
            if let Some(value) = parse_json_relaxed(&raw) {
                index_ids(&value, &mut id_index, 0);
                collect(value, &mut documents, 0);
            }
        }
        if documents.len() > 1 {
            documents.sort_by_key(|doc| {
                let Some(map) = doc.as_object() else {
                    return 3u8;
                };
                let types = normalize_types(map.get("@type"));
                if is_article_type(&types) {
                    0u8
                } else if is_webpage_type(&types) {
                    1u8
                } else {
                    2u8
                }
            });
        }
        Self {
            documents,
            id_index,
        }
    }

    /// Iterate documents in pre-sorted priority order: Article-typed -> WebPage-typed -> others.
    fn prioritized(&self) -> impl Iterator<Item = &Map<String, Value>> {
        self.documents.iter().filter_map(Value::as_object)
    }

    /// Borrow field `key` from `map`, falling back to the `@id`-indexed node
    /// when `map`'s own entry is absent or empty (zero cloning).
    fn resolved_field<'a>(&'a self, map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
        let own = map.get(key);
        if let Some(v) = own
            && !value_is_empty(v)
        {
            return Some(v);
        }
        if let Some(id) = map
            .get("@id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            && let Some(target) = self.id_index.get(id)
            && let Some(v) = target.get(key)
        {
            if !value_is_empty(v) {
                return Some(v);
            }
            return own.or(Some(v));
        }
        own
    }

    fn extract_str(val: &Value) -> Option<String> {
        match val {
            Value::String(s) => {
                let cleaned = clean_meta_text(s);
                (!cleaned.is_empty() && !is_placeholder_value(&cleaned)).then_some(cleaned)
            }
            Value::Array(items) => items.iter().find_map(Self::extract_str),
            Value::Object(map) => ["@value", "name", "text"]
                .iter()
                .filter_map(|k| map.get(*k))
                .find_map(Self::extract_str),
            _ => None,
        }
    }

    fn text_field(&self, key: &str, skip_non_title: bool) -> Option<String> {
        for map in self.prioritized() {
            if skip_non_title {
                let types = normalize_types(map.get("@type"));
                if is_non_title_type(&types) {
                    continue;
                }
            }
            if let Some(val) = map.get(key)
                && let Some(text) = Self::extract_str(val)
            {
                return Some(text);
            }
        }
        None
    }

    fn headline(&self) -> Option<String> {
        self.text_field("headline", true)
    }

    fn title_name(&self) -> Option<String> {
        self.text_field("name", true)
    }

    fn description(&self) -> Option<String> {
        self.text_field("description", true)
    }

    fn in_language(&self) -> Option<String> {
        for map in self.prioritized() {
            let Some(val) = map.get("inLanguage") else {
                continue;
            };
            let raw = match val {
                Value::String(s) => Some(s.as_str()),
                Value::Object(obj) => obj
                    .get("alternateName")
                    .or_else(|| obj.get("name"))
                    .and_then(Value::as_str),
                Value::Array(arr) => arr.iter().find_map(|item| match item {
                    Value::String(s) => Some(s.as_str()),
                    Value::Object(obj) => obj
                        .get("alternateName")
                        .or_else(|| obj.get("name"))
                        .and_then(Value::as_str),
                    _ => None,
                }),
                _ => None,
            };
            if let Some(lang) = raw.and_then(normalize_lang_code) {
                return Some(lang);
            }
        }
        None
    }

    fn publisher_name(&self) -> Option<String> {
        let extract_org = |val: &Value| -> Option<String> {
            match val {
                Value::String(s) => {
                    let name = clean_meta_text(s);
                    (!name.is_empty() && !web_address(&name) && !is_strict_placeholder(&name))
                        .then_some(name)
                }
                Value::Object(obj) => {
                    let raw = self
                        .resolved_field(obj, "name")
                        .and_then(Self::extract_str)?;
                    (!web_address(&raw) && !is_strict_placeholder(&raw)).then_some(raw)
                }
                Value::Array(items) => items.iter().find_map(|item| match item {
                    Value::String(s) => {
                        let name = clean_meta_text(s);
                        (!name.is_empty() && !web_address(&name) && !is_strict_placeholder(&name))
                            .then_some(name)
                    }
                    Value::Object(obj) => {
                        let raw = self
                            .resolved_field(obj, "name")
                            .and_then(Self::extract_str)?;
                        (!web_address(&raw) && !is_strict_placeholder(&raw)).then_some(raw)
                    }
                    _ => None,
                }),
                _ => None,
            }
        };
        for map in self.prioritized() {
            if let Some(pub_val) = map.get("publisher")
                && let Some(name) = extract_org(pub_val)
            {
                return Some(name);
            }
        }
        for doc in &self.documents {
            let Some(map) = doc.as_object() else {
                continue;
            };
            let types = normalize_types(map.get("@type"));
            if types.iter().any(|t| t.eq_ignore_ascii_case("WebSite"))
                && let Some(name) = map.get("name").and_then(Self::extract_str)
                && !web_address(&name)
                && !is_strict_placeholder(&name)
                && cjk_aware_units(&name) <= 8
            {
                return Some(name);
            }
        }
        for map in self.prioritized() {
            for key in ["sourceOrganization", "isPartOf"] {
                if let Some(val) = map.get(key)
                    && let Some(name) = extract_org(val)
                    && cjk_aware_units(&name) <= 8
                {
                    return Some(name);
                }
            }
        }
        None
    }

    fn author_names_from_value(
        &self,
        value: &Value,
        seen_ids: &mut HashSet<String>,
        depth: usize,
    ) -> Vec<String> {
        if depth > 6 {
            return Vec::new();
        }
        let usable = |raw: &str| {
            let name = clean_meta_text(raw);
            (!name.is_empty() && !web_address(&name) && !is_strict_placeholder(&name))
                .then_some(name)
        };
        let has_person_type = |raw_type: Option<&Value>| -> bool {
            let check = |s: &str| {
                let t = s.trim();
                let t = t.rsplit('/').next().unwrap_or(t);
                let t = t.rsplit(':').next().unwrap_or(t).trim();
                t.eq_ignore_ascii_case("Person")
            };
            match raw_type {
                Some(Value::String(s)) => check(s),
                Some(Value::Array(items)) => items.iter().any(|v| v.as_str().is_some_and(check)),
                _ => false,
            }
        };
        let is_person = |val: &Value| -> bool {
            let Some(obj) = val.as_object() else {
                return false;
            };
            has_person_type(self.resolved_field(obj, "@type"))
        };
        match value {
            Value::String(name) => usable(name).into_iter().collect(),
            Value::Object(object) => {
                if let Some(id) = object.get("@id").and_then(Value::as_str).map(str::trim)
                    && !id.is_empty()
                    && !seen_ids.insert(id.to_owned())
                {
                    return Vec::new();
                }
                if let Some(raw_name) = self.resolved_field(object, "name") {
                    match raw_name {
                        Value::String(s) => {
                            if let Some(n) = usable(s) {
                                return vec![n];
                            }
                        }
                        Value::Array(arr) => {
                            let names: Vec<String> = arr
                                .iter()
                                .filter_map(Self::extract_str)
                                .filter_map(|s| usable(&s))
                                .take(10)
                                .collect();
                            if !names.is_empty() {
                                return names;
                            }
                        }
                        Value::Object(_) => {
                            if let Some(s) = Self::extract_str(raw_name)
                                && let Some(n) = usable(&s)
                            {
                                return vec![n];
                            }
                        }
                        _ => {}
                    }
                }
                let gn = self
                    .resolved_field(object, "givenName")
                    .and_then(Self::extract_str);
                let fn_ = self
                    .resolved_field(object, "familyName")
                    .and_then(Self::extract_str);
                if gn.is_some() || fn_.is_some() {
                    let combined = [gn, fn_]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if let Some(n) = usable(&combined) {
                        return vec![n];
                    }
                }
                if let Some(alt) = self
                    .resolved_field(object, "alternateName")
                    .and_then(Self::extract_str)
                    && let Some(n) = usable(&alt)
                {
                    return vec![n];
                }
                Vec::new()
            }
            Value::Array(values) => {
                let mut person_items: Vec<&Value> = Vec::new();
                for item in values {
                    if is_person(item) {
                        person_items.push(item);
                    }
                }
                let all_refs: Vec<&Value>;
                let slice: &[&Value] = if !person_items.is_empty() {
                    &person_items
                } else {
                    all_refs = values.iter().collect();
                    &all_refs
                };
                let mut names = Vec::new();
                let mut seen_norm: HashSet<String> = HashSet::new();
                for &item in slice {
                    if names.len() >= 10 {
                        break;
                    }
                    for name in self.author_names_from_value(item, seen_ids, depth + 1) {
                        if names.len() >= 10 {
                            break;
                        }
                        if seen_norm.insert(normalize_author_key(&name)) {
                            names.push(name);
                        }
                    }
                }
                names
            }
            _ => Vec::new(),
        }
    }

    fn author(&self) -> Option<String> {
        for map in self.prioritized() {
            let types = normalize_types(map.get("@type"));
            if types.iter().any(|t| t.eq_ignore_ascii_case("Comment")) {
                continue;
            }
            for key in ["author", "creator"] {
                if let Some(val) = map.get(key) {
                    let mut seen = HashSet::new();
                    let mut names = self.author_names_from_value(val, &mut seen, 0);
                    if !names.is_empty() {
                        names.truncate(10);
                        return Some(names.join(", "));
                    }
                }
            }
        }
        None
    }

    fn date_published(&self, dmy_default: bool) -> Option<String> {
        for key in ["datePublished", "dateCreated"] {
            for map in self.prioritized() {
                let types = normalize_types(map.get("@type"));
                if types.iter().any(|t| t.eq_ignore_ascii_case("Comment")) {
                    continue;
                }
                if let Some(val) = map.get(key)
                    && let Some(raw) = Self::extract_str(val)
                    && let Some(parsed) = parse_structured_date_for_locale(&raw, dmy_default)
                {
                    return Some(parsed);
                }
            }
        }
        None
    }

    fn date_modified(&self, dmy_default: bool) -> Option<String> {
        for map in self.prioritized() {
            let types = normalize_types(map.get("@type"));
            if types.iter().any(|t| t.eq_ignore_ascii_case("Comment")) {
                continue;
            }
            if let Some(val) = map.get("dateModified")
                && let Some(raw) = Self::extract_str(val)
                && let Some(parsed) = parse_structured_date_for_locale(&raw, dmy_default)
            {
                return Some(parsed);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Title extraction & 3-tier CJK-aware site-suffix stripping
// ---------------------------------------------------------------------------

fn norm_compare_joined(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_word = false;
    for ch in s.chars() {
        if is_cjk(ch) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            in_word = false;
        } else if ch.is_alphanumeric() {
            if !in_word && !out.is_empty() {
                out.push(' ');
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            in_word = true;
        } else {
            in_word = false;
        }
    }
    out
}

fn strip_brand_noise(joined: &str) -> Cow<'_, str> {
    if !joined.split(' ').any(|w| BRAND_NOISE_WORDS.contains(&w)) {
        return Cow::Borrowed(joined);
    }
    let mut out = String::with_capacity(joined.len());
    for word in joined.split(' ') {
        if word.is_empty() || BRAND_NOISE_WORDS.contains(&word) {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    Cow::Owned(out)
}

fn acronym_of(s: &str) -> String {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Precomputed normalized forms of a known site name so repeated suffix/prefix
/// matching in `clean_title_detailed` avoids recomputing site normalization and
/// heap allocations on every separator.
struct PreparedSiteName<'a> {
    raw: &'a str,
    joined: String,
    padded_joined: String,
    brand_stripped: String,
    acronym: String,
    compact: String,
    compact_chars: usize,
}

impl<'a> PreparedSiteName<'a> {
    fn new(site_name: &'a str) -> Self {
        let joined = norm_compare_joined(site_name);
        if joined.is_empty() {
            return Self {
                raw: site_name,
                joined,
                padded_joined: String::new(),
                brand_stripped: String::new(),
                acronym: String::new(),
                compact: String::new(),
                compact_chars: 0,
            };
        }
        let mut padded_joined = String::with_capacity(joined.len() + 2);
        padded_joined.push(' ');
        padded_joined.push_str(&joined);
        padded_joined.push(' ');
        let brand_stripped = strip_brand_noise(&joined).into_owned();
        let acronym = acronym_of(site_name);
        let compact = comparable(site_name);
        let compact_chars = compact.chars().count();
        Self {
            raw: site_name,
            joined,
            padded_joined,
            brand_stripped,
            acronym,
            compact,
            compact_chars,
        }
    }

    /// Strict prefix matcher: requires a full normalized match (exact words,
    /// brand-noise-stripped words, or exact acronym) so a geographic/partial word
    /// like `"New York"` in `"New York - A Travel Guide"` is never stripped against
    /// `"The New York Times"`.
    fn matches_prefix(&self, seg: &str) -> bool {
        if self.joined.is_empty() {
            return false;
        }
        if seg.eq_ignore_ascii_case(self.raw) {
            return true;
        }
        let sn = norm_compare_joined(seg);
        if sn.is_empty() {
            return false;
        }
        if sn == self.joined {
            return true;
        }
        if !self.brand_stripped.is_empty() {
            let sc = strip_brand_noise(&sn);
            if !sc.is_empty() && sc.as_ref() == self.brand_stripped {
                return true;
            }
        }
        if self.acronym.len() >= 2 {
            let seg_compact = comparable(seg);
            if seg_compact.len() >= 2
                && seg_compact.bytes().all(|b| b.is_ascii_alphanumeric())
                && seg_compact == self.acronym
            {
                return true;
            }
        }
        false
    }

    fn matches_name(&self, seg: &str) -> bool {
        if self.joined.is_empty() {
            return false;
        }
        if seg.eq_ignore_ascii_case(self.raw) {
            return true;
        }
        let sn = norm_compare_joined(seg);
        if sn.is_empty() {
            return false;
        }
        if sn == self.joined {
            return true;
        }
        if !self.brand_stripped.is_empty() {
            let sc = strip_brand_noise(&sn);
            if !sc.is_empty() && sc.as_ref() == self.brand_stripped {
                return true;
            }
        }
        let seg_has_cjk = seg.chars().any(is_cjk);
        let seg_compact = (self.acronym.len() >= 2 || seg_has_cjk).then(|| comparable(seg));
        if let Some(ref sc) = seg_compact
            && sc.len() >= 2
            && sc.bytes().all(|b| b.is_ascii_alphanumeric())
            && *sc == self.acronym
        {
            return true;
        }
        if cjk_aware_units(seg) <= 5 {
            if seg_has_cjk {
                let seg_c = seg_compact.as_deref().unwrap_or("");
                if seg_c.chars().count() >= 2
                    && self.compact_chars >= 2
                    && (self.compact.contains(seg_c) || seg_c.contains(&self.compact))
                {
                    return true;
                }
            } else if sn.bytes().filter(|&b| b != b' ').take(2).count() >= 2 {
                let mut padded_sn = String::with_capacity(sn.len() + 2);
                padded_sn.push(' ');
                padded_sn.push_str(&sn);
                padded_sn.push(' ');
                if self.padded_joined.contains(&padded_sn)
                    || padded_sn.contains(&self.padded_joined)
                {
                    return true;
                }
            }
        }
        false
    }
}

fn matches_site_name(seg: &str, site_name: &str) -> bool {
    PreparedSiteName::new(site_name).matches_name(seg)
}

fn is_spelled_ordinal_or_numeral(word: &str) -> bool {
    matches!(
        word,
        "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "thirteen"
            | "fourteen"
            | "fifteen"
            | "sixteen"
            | "seventeen"
            | "eighteen"
            | "nineteen"
            | "twenty"
            | "first"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "final"
            | "finale"
            | "i"
            | "ii"
            | "iii"
            | "iv"
            | "v"
            | "vi"
            | "vii"
            | "viii"
            | "ix"
            | "x"
            | "xi"
            | "xii"
            | "a"
            | "b"
            | "c"
    )
}

fn is_not_site_subtitle(seg: &str) -> bool {
    let trimmed = seg.trim();
    if trimmed.is_empty() {
        return true;
    }
    // CJK chapter/guide/part subtitles
    if trimmed.starts_with('第')
        && (trimmed.contains('章')
            || trimmed.contains('节')
            || trimmed.contains("部分")
            || trimmed.contains('篇')
            || trimmed.contains('讲'))
    {
        return true;
    }
    if matches!(
        trimmed,
        "概览" | "简介" | "总结" | "教程" | "指南" | "入门" | "常见问题" | "更新日志"
    ) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let mut words_it = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty());
    let first_word = words_it.next().unwrap_or("");
    let second_word = words_it.next().unwrap_or("");
    let last_word = words_it
        .next_back()
        .or_else(|| (!second_word.is_empty()).then_some(second_word))
        .unwrap_or(first_word);
    let rest_after_first = lower
        .get(first_word.len()..)
        .unwrap_or("")
        .trim_start_matches(['.', ' ', ':', '-']);
    let starts_with_digits = |s: &str| s.bytes().next().is_some_and(|b| b.is_ascii_digit());
    if matches!(
        first_word,
        "part"
            | "chapter"
            | "episode"
            | "vol"
            | "volume"
            | "book"
            | "section"
            | "act"
            | "season"
            | "lesson"
            | "lecture"
            | "module"
            | "unit"
            | "day"
            | "week"
            | "step"
    ) && (starts_with_digits(rest_after_first) || is_spelled_ordinal_or_numeral(second_word))
    {
        return true;
    }
    if !has_site_indicator(trimmed)
        && matches!(
            first_word,
            "jan"
                | "january"
                | "feb"
                | "february"
                | "mar"
                | "march"
                | "apr"
                | "april"
                | "may"
                | "jun"
                | "june"
                | "jul"
                | "july"
                | "aug"
                | "august"
                | "sep"
                | "sept"
                | "september"
                | "oct"
                | "october"
                | "nov"
                | "november"
                | "dec"
                | "december"
                | "overview"
                | "introduction"
                | "intro"
                | "summary"
                | "conclusion"
                | "faq"
                | "guide"
                | "tutorial"
                | "tutorials"
                | "walkthrough"
                | "update"
                | "updates"
                | "updated"
                | "revised"
                | "edition"
                | "version"
                | "appendix"
                | "epilogue"
                | "prologue"
                | "preface"
                | "foreword"
                | "afterword"
                | "recap"
                | "examples"
                | "benchmark"
                | "benchmarks"
                | "comparison"
                | "explained"
                | "demystified"
                | "revisited"
                | "unpacked"
                | "breakdown"
                | "analysis"
                | "timeline"
                | "checklist"
                | "tips"
                | "tricks"
                | "how"
                | "why"
                | "what"
                | "when"
                | "where"
        )
    {
        return true;
    }
    if matches!(first_word, "q1" | "q2" | "q3" | "q4")
        && rest_after_first
            .get(..4)
            .is_some_and(|y| y.bytes().all(|b| b.is_ascii_digit()))
    {
        return true;
    }
    if first_word.len() == 4
        && first_word.bytes().all(|b| b.is_ascii_digit())
        && (first_word.starts_with("19") || first_word.starts_with("20"))
    {
        return true;
    }
    for prefix in [
        "release note",
        "release notes",
        "a deep dive",
        "deep dive",
        "an introduction",
        "what's new",
        "whats new",
        "a retrospective",
        "a guide",
        "a travel guide",
        "a complete guide",
    ] {
        if lower == prefix || lower.starts_with(&format!("{prefix} ")) {
            return true;
        }
    }
    // Trailing editorial subtitle cues (e.g. `"Performance Compared"`, `"A Travel Guide"`,
    // `"Memory Safety Explained"`), unless the segment carries an explicit site indicator
    // like `"MIT Technology Review"`.
    !has_site_indicator(trimmed)
        && matches!(
            last_word,
            "compared"
                | "explained"
                | "revisited"
                | "demystified"
                | "unpacked"
                | "analyzed"
                | "tested"
                | "benchmarked"
                | "solved"
                | "fixed"
                | "updated"
                | "illustrated"
                | "annotated"
                | "simplified"
                | "decoded"
                | "explored"
                | "examined"
                | "tutorial"
                | "walkthrough"
                | "overview"
                | "summary"
                | "introduction"
                | "recap"
                | "checklist"
                | "tips"
                | "examples"
                | "guide"
                | "faq"
        )
}

fn has_site_indicator(seg: &str) -> bool {
    let trimmed = seg.trim();
    if CJK_SITE_INDICATORS.iter().any(|kw| trimmed.contains(kw)) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    for tld in [".com", ".dev", ".io", ".org", ".net", ".ai", ".co"] {
        if let Some(pos) = lower.find(tld) {
            let after = lower.as_bytes().get(pos + tld.len()).copied();
            if pos > 0
                && lower.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && !after.is_some_and(|b| b.is_ascii_alphanumeric())
            {
                return true;
            }
        }
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| SITE_INDICATORS.contains(&w))
}

/// Versioned documentation suffix like `"Python 3.13.2 documentation"`,
/// `"PostgreSQL 17 Documentation"`, `"Rust 1.85 Docs"`, `"Django 5.1 manual"`.
fn is_versioned_doc_suffix(seg: &str) -> bool {
    let trimmed = seg.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let has_doc_word = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| matches!(w, "documentation" | "docs" | "manual" | "reference"));
    let has_version = trimmed.split_whitespace().any(|tok| {
        let tok = tok.strip_prefix('v').unwrap_or(tok);
        tok.bytes().next().is_some_and(|b| b.is_ascii_digit())
            && tok.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    });
    (has_doc_word && has_version)
        || (has_doc_word
            && trimmed.split_whitespace().count() <= 4
            && !is_not_site_subtitle(trimmed))
}

fn looks_like_brand_token(segment: &str) -> bool {
    let seg = segment.trim();
    if seg.is_empty() || seg.chars().count() > 45 || is_not_site_subtitle(seg) {
        return false;
    }
    if seg.ends_with(['!', '?', '！', '？']) {
        return false;
    }
    if is_versioned_doc_suffix(seg) || has_site_indicator(seg) {
        return true;
    }
    // CJK right-side tokens on dash separators require an explicit site indicator
    // (or known site/h1 match) so CJK dash subtitles are never truncated.
    if seg.chars().any(is_cjk) {
        return false;
    }
    let words: Vec<&str> = seg.split_whitespace().collect();
    (1..=2).contains(&words.len())
        && words.iter().all(|w| {
            w.chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                && !w.ends_with(['?', '!', '.'])
        })
}

fn is_valid_title_suffix_site(segment: &str) -> bool {
    let seg = segment.trim();
    if seg.is_empty()
        || seg.chars().count() < 2
        || seg.chars().count() > 45
        || is_strict_placeholder(seg)
        || web_address(seg)
        || is_not_site_subtitle(seg)
        || seg.ends_with(['.', '!', '?', '。', '！', '？'])
        || cjk_aware_units(seg) > 4
        || seg.split_whitespace().count() > 4
    {
        return false;
    }
    // Reject versioned doc suffixes (`Python 3.13.2 documentation`) and generic section names.
    let lower = seg.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "documentation"
            | "docs"
            | "manual"
            | "reference"
            | "home"
            | "homepage"
            | "index"
            | "archive"
            | "search"
            | "login"
            | "sign in"
            | "register"
            | "updated"
    ) {
        return false;
    }
    if lower.starts_with("updated ") || lower.starts_with("revised ") {
        return false;
    }
    let has_doc_word = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| matches!(w, "documentation" | "manual" | "reference"));
    let has_version = seg.split_whitespace().any(|tok| {
        let tok = tok.strip_prefix('v').unwrap_or(tok);
        tok.bytes().next().is_some_and(|b| b.is_ascii_digit())
            && tok.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    });
    !(has_doc_word && has_version)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SepKind {
    Strong,
    Dash,
    Slash,
}

#[derive(Clone, Copy, Debug)]
struct SepHit {
    start: usize,
    end: usize,
    kind: SepKind,
}

/// Find all title separator occurrences in `title`, sorted left-to-right.
fn find_title_separators(title: &str) -> Vec<SepHit> {
    let bytes = title.as_bytes();
    let mut hits = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            // Spaced ` | ` or tight `|` flanked by CJK characters (e.g. `深入理解 Rust|掘金`).
            if b == b'|' {
                let prev_space = i > 0 && bytes[i - 1] == b' ';
                let next_space = bytes.get(i + 1) == Some(&b' ');
                let matched = (prev_space && next_space)
                    || (!prev_space && title[..i].chars().next_back().is_some_and(is_cjk))
                    || (!next_space && title[i + 1..].chars().next().is_some_and(is_cjk));
                if matched {
                    let start = if prev_space { i - 1 } else { i };
                    let end = if next_space { i + 2 } else { i + 1 };
                    hits.push(SepHit {
                        start,
                        end,
                        kind: SepKind::Strong,
                    });
                    i = end;
                    continue;
                }
            } else if b == b' ' {
                // Spaced separators (` <sep> `).
                let rest = &bytes[i + 1..];
                let matched: Option<(usize, SepKind)> = match rest.first().copied() {
                    Some(b':') if rest.starts_with(b":: ") => Some((3, SepKind::Strong)),
                    Some(b'-') if rest.starts_with(b"-- ") => Some((3, SepKind::Dash)),
                    Some(b'-') if rest.starts_with(b"- ") => Some((2, SepKind::Dash)),
                    Some(b'/') if rest.starts_with(b"/ ") => Some((2, SepKind::Slash)),
                    Some(0xC2) if rest.starts_with("» ".as_bytes()) => {
                        Some(("» ".len(), SepKind::Strong))
                    }
                    Some(0xC2) if rest.starts_with("· ".as_bytes()) => {
                        Some(("· ".len(), SepKind::Strong))
                    }
                    Some(0xE2) if rest.starts_with("• ".as_bytes()) => {
                        Some(("• ".len(), SepKind::Strong))
                    }
                    Some(0xE2) if rest.starts_with("— ".as_bytes()) => {
                        Some(("— ".len(), SepKind::Dash))
                    }
                    Some(0xE2) if rest.starts_with("– ".as_bytes()) => {
                        Some(("– ".len(), SepKind::Dash))
                    }
                    _ => None,
                };
                if let Some((pat_len, kind)) = matched {
                    let end = i + 1 + pat_len;
                    hits.push(SepHit {
                        start: i,
                        end,
                        kind,
                    });
                    i = end;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        // Fullwidth vertical bar `｜` (U+FF5C), with optional surrounding spaces.
        if b == 0xEF && bytes[i..].starts_with("｜".as_bytes()) {
            let mut start = i;
            while start > 0 && bytes[start - 1] == b' ' {
                start -= 1;
            }
            let mut end = i + '｜'.len_utf8();
            while end < bytes.len() && bytes[end] == b' ' {
                end += 1;
            }
            hits.push(SepHit {
                start,
                end,
                kind: SepKind::Strong,
            });
            i = end;
            continue;
        }
        // Tight en-dash or em-dash preceded by non-whitespace and followed by space
        // (`\S[–—]\s+`, e.g. `Lodge Cast Iron– Shop in the Kitchen`).
        if b == 0xE2
            && i > 0
            && (bytes[i..].starts_with("–".as_bytes()) || bytes[i..].starts_with("—".as_bytes()))
            && title[..i]
                .chars()
                .next_back()
                .is_some_and(|c| !c.is_whitespace())
        {
            let dash_len = '–'.len_utf8();
            if bytes.get(i + dash_len) == Some(&b' ') {
                let mut end = i + dash_len + 1;
                while end < bytes.len() && bytes[end] == b' ' {
                    end += 1;
                }
                hits.push(SepHit {
                    start: i,
                    end,
                    kind: SepKind::Dash,
                });
                i = end;
                continue;
            }
        }
        let ch = title[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    hits
}

fn may_have_title_separator(title: &str) -> bool {
    title.contains('|')
        || title.contains('｜')
        || title.contains(" - ")
        || title.contains("— ")
        || title.contains("– ")
        || title.contains(" -- ")
        || title.contains(" · ")
        || title.contains(" • ")
        || title.contains(" :: ")
        || title.contains(" » ")
        || title.contains(" / ")
}

struct CleanedTitle {
    title: String,
    stripped_site: Option<String>,
}

fn truncate_title_300(mut title: String) -> Option<String> {
    if let Some((end, _)) = title.char_indices().nth(300) {
        title.truncate(end);
        if let Some(boundary) = title.rfind(' ').filter(|index| *index > 0) {
            title.truncate(boundary);
        }
        title.push('…');
    }
    (!title.is_empty()).then_some(title)
}

fn looks_like_strong_site_segment(segment: &str, domain_norm: Option<&str>) -> bool {
    let seg = segment.trim();
    if seg.is_empty()
        || seg.chars().count() > 45
        || is_not_site_subtitle(seg)
        || seg.ends_with(['!', '?', '！', '？'])
    {
        return false;
    }
    if has_site_indicator(seg) || looks_like_brand_token(seg) {
        return true;
    }
    if let Some(dom) = domain_norm.filter(|d| !d.is_empty()) {
        let rc = comparable(seg);
        if !rc.is_empty() && (rc == dom || rc.contains(dom)) {
            return true;
        }
    }
    if seg.chars().any(is_cjk) {
        return true;
    }
    // 1..=4 word Title-Case brand/publication names (e.g., "The New York Times").
    let words: Vec<&str> = seg.split_whitespace().collect();
    if !(1..=4).contains(&words.len()) {
        return false;
    }
    let minor = |w: &str| {
        matches!(
            w.to_ascii_lowercase().as_str(),
            "the" | "of" | "in" | "on" | "at" | "for" | "and" | "&" | "de" | "la" | "le"
        )
    };
    words.iter().enumerate().all(|(idx, &w)| {
        !w.ends_with(['.', '?', '!'])
            && ((idx > 0 && minor(w))
                || w.chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
    })
}

fn clean_title_detailed(
    value: &str,
    site: Option<&str>,
    heading_cmp: Option<&str>,
    domain_norm: Option<&str>,
) -> Option<CleanedTitle> {
    let raw_title = normalize_whitespace_text(value);
    if raw_title.is_empty() || is_placeholder_value(&raw_title) {
        return None;
    }

    if !may_have_title_separator(&raw_title) {
        return truncate_title_300(raw_title).map(|title| CleanedTitle {
            title,
            stripped_site: None,
        });
    }

    let hits = find_title_separators(&raw_title);
    if hits.is_empty() {
        return truncate_title_300(raw_title).map(|title| CleanedTitle {
            title,
            stripped_site: None,
        });
    }

    // Track active slice `[start_byte..end_byte]` and separator window `hits[h_lo..h_hi]`
    // so repeated suffix/prefix stripping is strictly O(N) with zero rescans or copies.
    let mut start_byte = 0usize;
    let mut end_byte = raw_title.len();
    let mut h_lo = 0usize;
    let mut h_hi = hits.len();
    let mut stripped_site: Option<String> = None;

    let matches_h1 = |s: &str| {
        heading_cmp.is_some_and(|hc| {
            !hc.is_empty() && s.len() <= hc.len().saturating_mul(4) + 64 && comparable(s) == hc
        })
    };

    // Tier 1: Known site name (case-insensitive, brand-noise-stripped, fuzzy/acronym)
    // + breadcrumb stripping (e.g. "CORS - HTTP | MDN" -> "CORS").
    if let Some(site_raw) = site {
        let site_clean = normalize_whitespace_text(site_raw);
        if !site_clean.is_empty()
            && !raw_title.eq_ignore_ascii_case(&site_clean)
            && cjk_aware_units(&site_clean) <= 8
        {
            let prepared_site = PreparedSiteName::new(&site_clean);
            let mut stripped_suffix_sep: Option<SepKind> = None;
            while h_lo < h_hi {
                let cur = raw_title[start_byte..end_byte].trim();
                if matches_h1(cur) {
                    break;
                }
                let last = hits[h_hi - 1];
                let left = raw_title[start_byte..last.start].trim();
                let right = raw_title[last.end..end_byte].trim();
                if !left.is_empty()
                    && !right.is_empty()
                    && left.chars().nth(1).is_some()
                    && prepared_site.matches_name(right)
                {
                    end_byte = last.start;
                    h_hi -= 1;
                    stripped_suffix_sep = Some(last.kind);
                    continue;
                }
                let first = hits[h_lo];
                let prefix = raw_title[start_byte..first.start].trim();
                let rest = raw_title[first.end..end_byte].trim();
                if !prefix.is_empty()
                    && !rest.is_empty()
                    && rest.chars().nth(1).is_some()
                    && prepared_site.matches_prefix(prefix)
                {
                    start_byte = first.end;
                    h_lo += 1;
                    continue;
                }
                break;
            }
            // Strip short category breadcrumbs left between the article title and
            // a stripped site suffix (e.g. "CORS - HTTP | MDN" -> "CORS").
            if let Some(suffix_kind) = stripped_suffix_sep {
                while h_lo < h_hi {
                    let cur = raw_title[start_byte..end_byte].trim();
                    if matches_h1(cur) {
                        break;
                    }
                    let last = hits[h_hi - 1];
                    let left = raw_title[start_byte..last.start].trim();
                    let seg = raw_title[last.end..end_byte].trim();
                    let breadcrumb_allowed = suffix_kind == SepKind::Strong || (h_hi - h_lo) >= 2;
                    if breadcrumb_allowed
                        && !left.is_empty()
                        && left.chars().nth(1).is_some()
                        && !seg.is_empty()
                        && cjk_aware_units(seg) <= 3
                        && !is_not_site_subtitle(seg)
                        && !seg.ends_with(['.', '?', '!'])
                        && !seg.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                    {
                        end_byte = last.start;
                        h_hi -= 1;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    // P2-4 guard: if the current title matches `<h1>` verbatim after normalization,
    // do not strip its right side as a generic site suffix in Tiers 1b/2/3.
    let h1_corroborated = matches_h1(raw_title[start_byte..end_byte].trim());

    // Tier 1b: Explicit versioned doc suffixes ("3. Intro — Python 3.13.2 documentation").
    if !h1_corroborated && h_lo < h_hi {
        let last = hits[h_hi - 1];
        let left = raw_title[start_byte..last.start].trim();
        let right = raw_title[last.end..end_byte].trim();
        if left.chars().nth(1).is_some() && is_versioned_doc_suffix(right) {
            end_byte = last.start;
            h_hi -= 1;
        }
    }

    // Tier 2: Strong separators (`|`, `::`, `»`, `·`, `•`, `｜`) with CJK-aware
    // length checks, site/brand verification, and `NOT_SITE_SUBTITLE` guard.
    if h_lo < h_hi && !matches_h1(raw_title[start_byte..end_byte].trim()) {
        let active = &hits[h_lo..h_hi];
        let first_strong_rel = active.iter().position(|h| h.kind == SepKind::Strong);
        let last_strong_rel = active.iter().rposition(|h| h.kind == SepKind::Strong);
        if let (Some(f_rel), Some(l_rel)) = (first_strong_rel, last_strong_rel) {
            let last = active[l_rel];
            let left = raw_title[start_byte..last.start].trim();
            let right = raw_title[last.end..end_byte].trim();
            let left_u = cjk_aware_units(left);
            let right_u = cjk_aware_units(right);
            if !left.is_empty()
                && !right.is_empty()
                && looks_like_strong_site_segment(right, domain_norm)
                && right.chars().count() <= 45
                && right_u <= 5
                && (left_u >= 2 || left.chars().nth(9).is_some() || is_placeholder_value(left))
            {
                if stripped_site.is_none() && is_valid_title_suffix_site(right) {
                    stripped_site = Some(right.to_owned());
                }
                end_byte = last.start;
                h_hi = h_lo + l_rel;
            } else {
                let first = active[f_rel];
                let prefix = raw_title[start_byte..first.start].trim();
                let rest = raw_title[first.end..end_byte].trim();
                let prefix_u = cjk_aware_units(prefix);
                let rest_u = cjk_aware_units(rest);
                if !prefix.is_empty()
                    && !rest.is_empty()
                    && looks_like_strong_site_segment(prefix, domain_norm)
                    && prefix.chars().count() <= 25
                    && prefix_u <= 3
                    && rest_u >= 4
                    && !prefix.ends_with(['?', '!', ':', '？', '！', '：'])
                    && (has_site_indicator(prefix)
                        || prefix.chars().count() * 2 <= rest.chars().count())
                {
                    if stripped_site.is_none() && is_valid_title_suffix_site(prefix) {
                        stripped_site = Some(prefix.to_owned());
                    }
                    start_byte = first.end;
                    h_lo += f_rel + 1;
                }
            }
        }
    }

    // Tier 3: Dash separators (` - `, ` — `, ` – `, ` -- `, `\S– `, `\S— `) when right
    // side is brand-like and left side is a substantive title.
    if h_lo < h_hi && !matches_h1(raw_title[start_byte..end_byte].trim()) {
        let active = &hits[h_lo..h_hi];
        if let Some(l_rel) = active.iter().rposition(|h| h.kind == SepKind::Dash) {
            let last = active[l_rel];
            let left = raw_title[start_byte..last.start].trim();
            let right = raw_title[last.end..end_byte].trim();
            let left_u = cjk_aware_units(left);
            let explicit_site_right = !is_not_site_subtitle(right)
                && (has_site_indicator(right)
                    || domain_norm.is_some_and(|d| {
                        let rc = comparable(right);
                        !rc.is_empty() && (rc == d || rc.contains(d))
                    }));
            let left_ok = if explicit_site_right {
                left.chars().nth(1).is_some()
            } else {
                left_u >= 3 || left.chars().filter(|&c| is_cjk(c)).count() >= 6
            };
            if !left.is_empty()
                && !right.is_empty()
                && left_ok
                && (explicit_site_right || looks_like_brand_token(right))
            {
                if stripped_site.is_none() && is_valid_title_suffix_site(right) {
                    stripped_site = Some(right.to_owned());
                }
                end_byte = last.start;
            }
        }
    }

    let final_slice = raw_title[start_byte..end_byte].trim().to_owned();
    if is_placeholder_value(&final_slice) {
        return None;
    }
    truncate_title_300(final_slice).map(|title| CleanedTitle {
        title,
        stripped_site,
    })
}

pub(super) fn clean_title(value: &str, site: Option<&str>) -> Option<String> {
    clean_title_detailed(value, site, None, None).map(|r| r.title)
}

/// Whether a JSON-LD `headline` is a short description instead of a page title
/// (e.g., Wikipedia's `headline` is the short article description).
fn headline_describes_instead(
    headline: &str,
    heading: Option<&str>,
    titles: [Option<&str>; 2],
) -> bool {
    let headline = comparable(headline);
    let heading = heading.map(comparable).unwrap_or_default();
    let titles: Vec<String> = titles
        .into_iter()
        .flatten()
        .map(comparable)
        .filter(|title| !title.is_empty())
        .collect();
    let related = |a: &str, b: &str| a.contains(b) || b.contains(a);
    !headline.is_empty()
        && !heading.is_empty()
        && titles.iter().any(|title| related(&heading, title))
        && !related(&headline, &heading)
        && titles.iter().all(|title| !related(&headline, title))
}

/// If `title` opens with `candidate` (`<h1>` or `headline`) followed by a
/// separator and a trailing site/brand segment, return `(stripped_title, stripped_site)`.
/// Dash separators require the trailing segment to look brand-like (or match
/// `site`/`domain`) so genuine subtitles like `"Article - a retrospective"` stay intact.
fn strip_using_heading(
    title: &str,
    candidates: &[Option<String>],
    site: Option<&str>,
    domain_norm: Option<&str>,
) -> Option<(String, Option<String>)> {
    let hits = find_title_separators(title);
    if hits.is_empty() {
        return None;
    }
    for cand in candidates.iter().flatten() {
        let cand = normalize_whitespace_text(cand);
        if cand.is_empty() || is_placeholder_value(&cand) {
            continue;
        }
        let cand_cmp = comparable(&cand);
        if cand_cmp.is_empty() {
            continue;
        }
        for &hit in &hits {
            let left = title[..hit.start].trim();
            let right = title[hit.end..].trim();
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let left_cmp = comparable(left);
            if left_cmp.len() > cand_cmp.len() {
                break;
            }
            if left_cmp != cand_cmp {
                continue;
            }
            let right_is_site = hit.kind == SepKind::Strong && !is_not_site_subtitle(right)
                || site.is_some_and(|s| matches_site_name(right, s))
                || domain_norm.is_some_and(|d| {
                    let rc = comparable(right);
                    !rc.is_empty() && (rc == d || rc.contains(d))
                })
                || looks_like_brand_token(right)
                || (right.chars().any(is_cjk)
                    && right.chars().count() <= 12
                    && !is_not_site_subtitle(right)
                    && hit.kind == SepKind::Strong);
            if right_is_site {
                let fallback_site = is_valid_title_suffix_site(right).then(|| right.to_owned());
                return Some((left.to_owned(), fallback_site));
            }
        }
    }
    None
}

fn page_title(
    page: &Landmarks<'_>,
    jsonld: &JsonLd,
    site: Option<&str>,
    author: Option<&str>,
    source_url: Option<&Url>,
) -> (Option<String>, Option<String>) {
    let document_title = page
        .title
        .map(|el| normalize_whitespace_text(&plain(el)))
        .filter(|s| !s.is_empty() && !is_placeholder_value(s));
    let heading = page
        .heading
        .map(|el| normalize_whitespace_text(&plain(el)))
        .filter(|s| !s.is_empty() && !is_placeholder_value(s));
    let og_title = meta(&page.metas, &["og:title"]);
    let social = og_title
        .clone()
        .or_else(|| meta(&page.metas, &["twitter:title"]));
    let meta_title = meta(
        &page.metas,
        &[
            "title",
            "dc.title",
            "dc:title",
            "dcterms.title",
            "parsely-title",
            "sailthru.title",
        ],
    );
    let headline = jsonld.headline().filter(|hl| {
        !headline_describes_instead(
            hl,
            heading.as_deref(),
            [document_title.as_deref(), social.as_deref()],
        )
    });
    let schema_name = jsonld.title_name();

    let site_norm = site.map(|s| s.trim().to_lowercase());
    let author_norm = author.map(|a| a.trim().to_lowercase());
    let domain_norm = domain_label(source_url);
    let heading_cmp = heading.as_deref().map(comparable).filter(|s| !s.is_empty());

    // Capture any clean site suffix stripped from `<title>` when structured `site` is absent.
    let mut title_suffix_site: Option<String> = None;
    let doc_cleaned = document_title.as_deref().and_then(|dt| {
        let res = clean_title_detailed(dt, site, heading_cmp.as_deref(), domain_norm.as_deref())?;
        if site.is_none() && title_suffix_site.is_none() {
            title_suffix_site = res.stripped_site.clone();
        }
        Some(res.title)
    });
    if site.is_none()
        && title_suffix_site.is_none()
        && let Some(dt) = document_title.as_deref()
        && let Some((_, stripped)) = strip_using_heading(
            dt,
            &[headline.clone(), heading.clone()],
            site,
            domain_norm.as_deref(),
        )
    {
        title_suffix_site = stripped;
    }

    // Round 2 Consensus Rule: when BOTH `<h1>` and `og:title` exist, normalize
    // identically, are substantive (>= 2 CJK-aware units), contain no title
    // separator, and are not site identifiers, prefer `clean_title(og:title)`
    // over SEO-stuffed `<title>` or JSON-LD.
    if let (Some(h1), Some(og)) = (heading.as_deref(), og_title.as_deref())
        && let Some(hc) = heading_cmp.as_deref()
        && comparable(og) == hc
        && cjk_aware_units(h1) >= 2
        && !may_have_title_separator(h1)
        && !may_have_title_separator(og)
        && !is_site_identifier(
            h1,
            author_norm.as_deref(),
            site_norm.as_deref(),
            domain_norm.as_deref(),
        )
        && !is_site_identifier(
            og,
            author_norm.as_deref(),
            site_norm.as_deref(),
            domain_norm.as_deref(),
        )
        && let Some(cleaned_og) = clean_title(og, site)
    {
        return (Some(cleaned_og), title_suffix_site);
    }

    // Preserve existing precedence: JSON-LD headline -> JSON-LD article/webpage name ->
    // <title> -> og:title/twitter:title -> meta title/sailthru.title -> <h1>.
    // Skip site-identifier-only values unless every candidate is an identifier.
    let mut cleaned_candidates: Vec<String> = Vec::new();
    for cand in [headline.as_deref(), schema_name.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Some(res) =
            clean_title_detailed(cand, site, heading_cmp.as_deref(), domain_norm.as_deref())
        {
            cleaned_candidates.push(res.title);
        }
    }
    if let Some(dt) = doc_cleaned {
        cleaned_candidates.push(dt);
    }
    for cand in [social.as_deref(), meta_title.as_deref(), heading.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Some(res) =
            clean_title_detailed(cand, site, heading_cmp.as_deref(), domain_norm.as_deref())
        {
            cleaned_candidates.push(res.title);
        }
    }
    if cleaned_candidates.is_empty() {
        return (None, title_suffix_site);
    }
    let mut title = cleaned_candidates
        .iter()
        .find(|c| {
            !is_site_identifier(
                c,
                author_norm.as_deref(),
                site_norm.as_deref(),
                domain_norm.as_deref(),
            )
        })
        .cloned()
        .unwrap_or_else(|| cleaned_candidates[0].clone());

    // Recover truncated headline ending in `…` or `...`.
    if let Some(prefix) = title
        .strip_suffix('…')
        .or_else(|| title.strip_suffix("..."))
    {
        let prefix = prefix.trim_end();
        if let Some(candidate) = [
            document_title.as_deref(),
            social.as_deref(),
            heading.as_deref(),
        ]
        .into_iter()
        .flatten()
        .filter_map(|value| {
            clean_title_detailed(value, site, heading_cmp.as_deref(), domain_norm.as_deref())
                .map(|r| r.title)
        })
        .find(|value| {
            !value.ends_with('…')
                && !value.ends_with("...")
                && value.len() > title.len()
                && value.starts_with(prefix)
        }) {
            title = candidate;
        }
    }

    // Tier 3b: Strip trailing site segment when `title` starts with `<h1>` or `headline`
    // (unless the full title already matches `<h1>`).
    if !heading_cmp
        .as_deref()
        .is_some_and(|hc| comparable(&title) == hc)
        && let Some((stripped, stripped_site)) =
            strip_using_heading(&title, &[headline, heading], site, domain_norm.as_deref())
    {
        if site.is_none() && title_suffix_site.is_none() {
            title_suffix_site = stripped_site;
        }
        return (Some(stripped), title_suffix_site);
    }

    (Some(title), title_suffix_site)
}

// ---------------------------------------------------------------------------
// Author extraction (meta + JSON-LD + guarded pre-pruning DOM fallback)
// ---------------------------------------------------------------------------

fn invert_last_first(name: &str) -> String {
    let trimmed = name.trim();
    if let Some((last, first)) = trimmed.split_once(',') {
        // Only invert single-comma `"Last, First"` (not `"A, B, C"` or `"Jr."`).
        if !first.contains(',') {
            let last = last.trim();
            let first = first.trim();
            let suffix = matches!(
                first.to_ascii_lowercase().as_str(),
                "jr" | "jr." | "sr" | "sr." | "ii" | "iii" | "iv" | "phd" | "ph.d." | "md" | "m.d."
            );
            if !last.is_empty() && !first.is_empty() && !suffix {
                return format!("{first} {last}");
            }
        }
    }
    trimmed.to_owned()
}

fn strip_urls_inline(s: &str) -> String {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let bare = tok.trim_matches(['(', ')', '<', '>', '[', ']']);
        if bare.starts_with("http://") || bare.starts_with("https://") || bare.starts_with("www.") {
            continue;
        }
        out.push(tok);
    }
    out.join(" ")
}

fn starts_with_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let pb = prefix.as_bytes();
    let sb = s.as_bytes();
    if sb.len() >= pb.len() && sb[..pb.len()].eq_ignore_ascii_case(pb) {
        Some(&s[pb.len()..])
    } else {
        None
    }
}

fn normalize_author_key(name: &str) -> String {
    name.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn strip_by_prefix(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let next = if let Some(rest) = starts_with_ignore_ascii_case(cur, "written by ") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "posted by ") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "authored by ") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "written by")
            && rest.chars().next().is_some_and(char::is_uppercase)
        {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "posted by")
            && rest.chars().next().is_some_and(char::is_uppercase)
        {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "authored by")
            && rest.chars().next().is_some_and(char::is_uppercase)
        {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "by ") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "by: ") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "authors:") {
            rest.trim()
        } else if let Some(rest) = starts_with_ignore_ascii_case(cur, "author:") {
            rest.trim()
        } else if let Some(rest) = cur
            .strip_prefix("作者：")
            .or_else(|| cur.strip_prefix("作者:"))
        {
            rest.trim()
        } else if let Some(rest) = cur.strip_prefix("文/").or_else(|| cur.strip_prefix("文／")) {
            rest.trim()
        } else {
            break;
        };
        cur = next;
    }
    cur
}

fn is_generic_author_label(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.len() > 32 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "author"
            | "authors"
            | "by"
            | "written by"
            | "about the author"
            | "about the authors"
            | "admin"
            | "administrator"
            | "unknown"
            | "anonymous"
            | "guest"
            | "editorial"
            | "editor"
            | "share"
            | "subscribe"
            | "comments"
            | "comment"
            | "read more"
            | "home"
            | "blog"
            | "news"
            | "docs"
            | "documentation"
            | "updated"
            | "published"
            | "edit"
            | "作者"
            | "编辑"
            | "管理员"
            | "匿名"
            | "未知"
    )
}

fn piece_looks_like_organization(piece: &str) -> bool {
    piece
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            let tl = tok.to_ascii_lowercase();
            matches!(
                tl.as_str(),
                "for"
                    | "of"
                    | "department"
                    | "centers"
                    | "center"
                    | "centre"
                    | "centres"
                    | "institute"
                    | "institutes"
                    | "association"
                    | "foundation"
                    | "university"
                    | "college"
                    | "school"
                    | "press"
                    | "news"
                    | "board"
                    | "commission"
                    | "committee"
                    | "council"
                    | "ministry"
                    | "bureau"
                    | "agency"
                    | "authority"
                    | "office"
                    | "service"
                    | "services"
                    | "administration"
                    | "corporation"
                    | "corp"
                    | "inc"
                    | "llc"
                    | "ltd"
                    | "limited"
                    | "group"
                    | "company"
                    | "co"
                    | "partners"
                    | "associates"
                    | "labs"
                    | "laboratory"
                    | "laboratories"
                    | "research"
                    | "society"
                    | "federation"
                    | "union"
                    | "league"
                    | "academy"
                    | "museum"
                    | "library"
                    | "hospital"
                    | "clinic"
                    | "health"
                    | "bank"
                    | "trust"
                    | "fund"
                    | "network"
                    | "media"
                    | "publishing"
                    | "publications"
                    | "editorial"
                    | "team"
                    | "staff"
                    | "editors"
                    | "government"
                    | "national"
                    | "international"
                    | "federal"
                    | "state"
                    | "global"
                    | "world"
                    | "united"
                    | "american"
                    | "british"
                    | "european"
                    | "disease"
                    | "control"
                    | "prevention"
                    | "science"
                    | "technology"
                    | "engineering"
                    | "medicine"
                    | "economics"
                    | "studies"
                    | "journal"
                    | "review"
                    | "times"
                    | "post"
                    | "herald"
                    | "tribune"
                    | "chronicle"
                    | "gazette"
                    | "standard"
            )
        })
}

fn looks_like_person_name_part(part: &str) -> bool {
    let trimmed = part.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 60 {
        return false;
    }
    if trimmed.chars().any(is_cjk) {
        let len = trimmed.chars().count();
        return (2..=5).contains(&len);
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.is_empty() || words.len() > 5 {
        return false;
    }
    words.iter().all(|w| {
        let bare = w.trim_matches(['.', ',']);
        !bare.is_empty()
            && (NAME_PARTICLES.contains(&bare.to_ascii_lowercase().as_str())
                || bare.chars().next().is_some_and(char::is_uppercase))
    })
}

/// Split a single comma/semicolon author clause on `" and "` / `" & "` ONLY when
/// it represents multiple personal co-authors — never corrupting organization
/// names like `"Centers for Disease Control and Prevention"` or `"Johnson & Johnson"`.
fn split_coauthor_conjunctions(piece: &str) -> Vec<&str> {
    if piece_looks_like_organization(piece) {
        return vec![piece];
    }
    let bytes = piece.as_bytes();
    let mut parts: Vec<&str> = Vec::new();
    let mut used_amp = false;
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            if i + 5 <= bytes.len() && bytes[i..i + 5].eq_ignore_ascii_case(b" and ") {
                parts.push(piece[seg_start..i].trim());
                i += 5;
                seg_start = i;
                continue;
            }
            if i + 3 <= bytes.len() && &bytes[i..i + 3] == b" & " {
                parts.push(piece[seg_start..i].trim());
                used_amp = true;
                i += 3;
                seg_start = i;
                continue;
            }
        }
        let ch = piece[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    if parts.is_empty() {
        return vec![piece];
    }
    parts.push(piece[seg_start..].trim());
    if parts
        .iter()
        .any(|p| p.is_empty() || !looks_like_person_name_part(p))
    {
        return vec![piece];
    }
    // Reject identical repeated tokens (e.g. `"Johnson & Johnson"`).
    if parts.len() == 2 && parts[0].eq_ignore_ascii_case(parts[1]) {
        return vec![piece];
    }
    let word_counts: Vec<usize> = parts
        .iter()
        .map(|p| {
            if p.chars().any(is_cjk) {
                2
            } else {
                p.split_whitespace().count()
            }
        })
        .collect();
    // `" & "` between single words (`"Johnson & Johnson"`, `"Barnes & Noble"`) is a brand/firm name.
    if used_amp && word_counts.iter().any(|&c| c < 2) {
        return vec![piece];
    }
    // If any side is a multi-word name, require all sides to be multi-word person names
    // (guards against `"X Y Z and SingleNoun"`).
    if word_counts.iter().any(|&c| c >= 2) && word_counts.iter().any(|&c| c < 2) {
        return vec![piece];
    }
    parts
}

pub(super) fn clean_author_string(raw: &str) -> Option<String> {
    let bounded = truncate_utf8(raw, 8_192);
    let decoded = normalize_whitespace_text(bounded);
    if decoded.is_empty() || is_strict_placeholder(&decoded) {
        return None;
    }
    let no_urls = strip_urls_inline(&decoded);
    let stripped = strip_by_prefix(&no_urls);
    // Strip trailing dangling separators.
    let stripped = stripped
        .trim()
        .trim_end_matches(['-', '–', '—', '|', ',', ';', ':'])
        .trim();
    if stripped.is_empty() || web_address(stripped) || is_strict_placeholder(stripped) {
        return None;
    }
    // Split on `, `, `;`, `、`, then split personal co-authors on ` and ` / ` & `
    // while deduplicating exact normalized names only and capping at 10 authors.
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for raw_piece in stripped.split([',', ';', '、']) {
        if names.len() >= 10 {
            break;
        }
        let mut piece = raw_piece.trim();
        if !names.is_empty() {
            if let Some(after) = starts_with_ignore_ascii_case(piece, "and ") {
                piece = after.trim();
            } else if let Some(after) = piece.strip_prefix("& ") {
                piece = after.trim();
            }
        }
        if piece.is_empty() {
            continue;
        }
        for sub in split_coauthor_conjunctions(piece) {
            if names.len() >= 10 {
                break;
            }
            let part = strip_by_prefix(sub.trim())
                .trim()
                .trim_end_matches(['-', '–', '—', '|'])
                .trim();
            if part.is_empty()
                || web_address(part)
                || is_strict_placeholder(part)
                || is_generic_author_label(part)
            {
                continue;
            }
            if seen.insert(normalize_author_key(part)) {
                names.push(part.to_owned());
            }
        }
    }
    (!names.is_empty()).then(|| names.join(", "))
}

fn is_bare_domain_or_staff_handle(
    candidate: &str,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> bool {
    let trimmed = candidate.trim();
    if trimmed.is_empty() || trimmed.contains(char::is_whitespace) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_all_lower = trimmed == lower;
    let alnum: String = lower
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect();
    if alnum.is_empty() {
        return false;
    }
    // Generic all-lowercase `*staff` CMS accounts (e.g. `iiestaff`).
    if is_all_lower && alnum.ends_with("staff") && alnum.len() <= 24 {
        return true;
    }
    if let Some(dom) = domain_norm.filter(|d| !d.is_empty()) {
        if alnum == dom {
            return true;
        }
        if is_all_lower
            && alnum.len() >= 4
            && dom.starts_with(&alnum)
            && dom.len() <= alnum.len() + 4
        {
            return true;
        }
    }
    if is_all_lower && let Some(site) = site_norm.filter(|s| !s.is_empty()) {
        let site_alnum: String = site
            .chars()
            .filter(|ch| ch.is_ascii_alphanumeric())
            .collect();
        if !site_alnum.is_empty() && alnum == site_alnum {
            return true;
        }
    }
    false
}

fn twitter_label_author(
    metas: &[ElementRef<'_>],
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    let mut labels: Vec<(&str, String)> = Vec::new();
    let mut data: Vec<(&str, String)> = Vec::new();
    for &el in metas {
        let mut matched_label: Option<&str> = None;
        let mut matched_data: Option<&str> = None;
        for (attr_name, attr_val) in &el.value().attrs {
            if attr_name.prefix.is_some() || !attr_name.ns.is_empty() {
                continue;
            }
            let local = &*attr_name.local;
            if local != "name" && local != "property" {
                continue;
            }
            let key = attr_val.trim();
            if key.len() > "twitter:label".len()
                && key.as_bytes()[.."twitter:label".len()].eq_ignore_ascii_case(b"twitter:label")
            {
                let idx = &key["twitter:label".len()..];
                if idx.bytes().all(|b| b.is_ascii_digit()) {
                    matched_label = Some(idx);
                    break;
                }
            } else if key.len() > "twitter:data".len()
                && key.as_bytes()[.."twitter:data".len()].eq_ignore_ascii_case(b"twitter:data")
            {
                let idx = &key["twitter:data".len()..];
                if idx.bytes().all(|b| b.is_ascii_digit()) {
                    matched_data = Some(idx);
                    break;
                }
            }
        }
        if matched_label.is_none() && matched_data.is_none() {
            continue;
        }
        let Some(raw_content) = el.value().attribute("content") else {
            continue;
        };
        let content = clean_meta_attr_text(raw_content);
        if content.is_empty() || is_strict_placeholder(&content) {
            continue;
        }
        if let Some(idx) = matched_label {
            if !labels.iter().any(|(k, _)| *k == idx) {
                labels.push((idx, content));
            }
        } else if let Some(idx) = matched_data {
            data.push((idx, content));
        }
    }
    for (idx, value) in data {
        if let Some((_, label)) = labels.iter().find(|(k, _)| *k == idx) {
            let lbl = label
                .trim()
                .trim_end_matches(':')
                .trim()
                .to_ascii_lowercase();
            if matches!(lbl.as_str(), "written by" | "author" | "authors" | "by")
                && let Some(cleaned) = clean_author_string(&value)
                && !is_bare_domain_or_staff_handle(&cleaned, domain_norm, site_norm)
            {
                return Some(cleaned);
            }
        }
    }
    None
}

#[inline]
fn ends_with_ignore_ascii_case(s: &str, suffix: &[u8]) -> bool {
    s.len() >= suffix.len() && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

#[inline]
fn token_is_comment_zone(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    let Some(&b0) = bytes.first() else {
        return false;
    };
    match b0.to_ascii_lowercase() {
        b'c' => {
            if tok.len() < 7 {
                return false;
            }
            if tok.eq_ignore_ascii_case("comment") || tok.eq_ignore_ascii_case("comments") {
                return true;
            }
            if (bytes.len() > 8 && bytes[..8].eq_ignore_ascii_case(b"comment-"))
                || (bytes.len() > 9 && bytes[..9].eq_ignore_ascii_case(b"comments-"))
            {
                return !(tok.eq_ignore_ascii_case("comments-open")
                    || tok.eq_ignore_ascii_case("comments-closed")
                    || tok.eq_ignore_ascii_case("comments-link")
                    || tok.eq_ignore_ascii_case("comments-count")
                    || tok.eq_ignore_ascii_case("comment-count"));
            }
            false
        }
        b'd' => tok.len() == 13 && tok.eq_ignore_ascii_case("disqus_thread"),
        b'r' => tok.len() == 7 && tok.eq_ignore_ascii_case("respond"),
        _ => false,
    }
}

#[inline]
fn token_is_related_or_sidebar_zone(tok: &str, allow_elementor_widget: bool) -> bool {
    let bytes = tok.as_bytes();
    let len = bytes.len();
    if len < 3 {
        return false;
    }
    let matched_prefix = match bytes[0].to_ascii_lowercase() {
        b'a' => {
            tok.eq_ignore_ascii_case("author-bio")
                || tok.eq_ignore_ascii_case("authorbio")
                || tok.eq_ignore_ascii_case("author-box")
                || tok.eq_ignore_ascii_case("about-author")
                || tok.eq_ignore_ascii_case("about-the-author")
                || tok.eq_ignore_ascii_case("article-card")
        }
        b'b' => {
            tok.eq_ignore_ascii_case("bio")
                || tok.eq_ignore_ascii_case("blog-sidebar")
                || tok.eq_ignore_ascii_case("breadcrumb")
                || tok.eq_ignore_ascii_case("breadcrumbs")
        }
        b'l' => tok.eq_ignore_ascii_case("left-sidebar") || tok.eq_ignore_ascii_case("left-rail"),
        b'm' => {
            tok.eq_ignore_ascii_case("main-sidebar")
                || (len >= 12 && bytes[..12].eq_ignore_ascii_case(b"more-stories"))
        }
        b'n' => {
            tok.eq_ignore_ascii_case("nav")
                || tok.eq_ignore_ascii_case("navbar")
                || tok.eq_ignore_ascii_case("navigation")
                || tok.eq_ignore_ascii_case("newsletter")
        }
        b'p' => {
            tok.eq_ignore_ascii_case("promo")
                || tok.eq_ignore_ascii_case("promo-card")
                || tok.eq_ignore_ascii_case("pager")
                || tok.eq_ignore_ascii_case("pagination")
                || tok.eq_ignore_ascii_case("post-card")
                || tok.eq_ignore_ascii_case("post-sidebar")
                || tok.eq_ignore_ascii_case("page-sidebar")
                || tok.eq_ignore_ascii_case("primary-sidebar")
                || tok.eq_ignore_ascii_case("p-breadcrumbs")
                || tok.eq_ignore_ascii_case("p-breadcrumbs--parent")
                || tok.eq_ignore_ascii_case("penci-sidebar-content")
        }
        b'r' => {
            tok.eq_ignore_ascii_case("related")
                || tok.eq_ignore_ascii_case("recommended")
                || tok.eq_ignore_ascii_case("right-sidebar")
                || tok.eq_ignore_ascii_case("right-rail")
                || tok.eq_ignore_ascii_case("related-card")
                || (len >= 8
                    && (bytes[..8].eq_ignore_ascii_case(b"related-")
                        || bytes[..8].eq_ignore_ascii_case(b"related_")))
                || (len >= 12
                    && (bytes[..12].eq_ignore_ascii_case(b"recommended-")
                        || bytes[..12].eq_ignore_ascii_case(b"recommended_")))
                || (len >= 9 && bytes[..9].eq_ignore_ascii_case(b"read-next"))
        }
        b's' => {
            tok.eq_ignore_ascii_case("sidebar")
                || tok.eq_ignore_ascii_case("side-bar")
                || tok.eq_ignore_ascii_case("sidebar-wrapper")
                || tok.eq_ignore_ascii_case("sidebar-content")
                || tok.eq_ignore_ascii_case("sidebar-inner")
                || tok.eq_ignore_ascii_case("sidebar-container")
                || tok.eq_ignore_ascii_case("sidebar-widget")
                || tok.eq_ignore_ascii_case("secondary-sidebar")
                || tok.eq_ignore_ascii_case("suggested")
                || (len >= 10
                    && (bytes[..10].eq_ignore_ascii_case(b"suggested-")
                        || bytes[..10].eq_ignore_ascii_case(b"suggested_")))
        }
        b't' => {
            tok.eq_ignore_ascii_case("teaser")
                || tok.eq_ignore_ascii_case("teasers")
                || tok.eq_ignore_ascii_case("teaser-card")
                || tok.eq_ignore_ascii_case("testimonial")
                || tok.eq_ignore_ascii_case("testimonials")
        }
        b'u' => len >= 7 && bytes[..7].eq_ignore_ascii_case(b"up-next"),
        b'w' => {
            tok.eq_ignore_ascii_case("widget")
                || tok.eq_ignore_ascii_case("widgets")
                || tok.eq_ignore_ascii_case("widget-area")
                || (len >= 7
                    && (bytes[..7].eq_ignore_ascii_case(b"widget-")
                        || bytes[..7].eq_ignore_ascii_case(b"widget_")))
        }
        _ => false,
    };
    if matched_prefix {
        return true;
    }
    if len >= 7 {
        match bytes[len - 1].to_ascii_lowercase() {
            b'd' => {
                ends_with_ignore_ascii_case(tok, b"-related")
                    || ends_with_ignore_ascii_case(tok, b"_related")
            }
            b't' => {
                ends_with_ignore_ascii_case(tok, b"_widget")
                    || (ends_with_ignore_ascii_case(tok, b"-widget")
                        && (!allow_elementor_widget
                            || !tok.eq_ignore_ascii_case("elementor-widget")))
            }
            _ => false,
        }
    } else {
        false
    }
}

#[inline]
fn token_is_site_footer_zone(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    let len = bytes.len();
    if !(6..=13).contains(&len) {
        return false;
    }
    match bytes[0].to_ascii_lowercase() {
        b'f' => tok.eq_ignore_ascii_case("footer"),
        b's' => tok.eq_ignore_ascii_case("site-footer"),
        b'p' => tok.eq_ignore_ascii_case("page-footer"),
        b'g' => tok.eq_ignore_ascii_case("global-footer"),
        b'm' => tok.eq_ignore_ascii_case("main-footer"),
        _ => false,
    }
}

#[inline]
fn is_article_meta_class_token(tok: &str) -> bool {
    let len = tok.len();
    if !(4..=12).contains(&len) {
        return false;
    }
    tok.eq_ignore_ascii_case("post-meta")
        || tok.eq_ignore_ascii_case("entry-meta")
        || tok.eq_ignore_ascii_case("article-meta")
        || tok.eq_ignore_ascii_case("meta")
        || tok.eq_ignore_ascii_case("byline")
}

fn has_article_meta_class(el: ElementRef<'_>) -> bool {
    el.value().class_names().any(is_article_meta_class_token)
}

#[inline]
fn is_hidden_class_token(c: &str) -> bool {
    let bytes = c.as_bytes();
    let Some(&b0) = bytes.first() else {
        return false;
    };
    match b0.to_ascii_lowercase() {
        b'h' => c.len() == 6 && c.eq_ignore_ascii_case("hidden"),
        b'u' => c.len() == 8 && c.eq_ignore_ascii_case("u-hidden"),
        b'd' => c.len() == 6 && c.eq_ignore_ascii_case("d-none"),
        b'v' => c.len() == 15 && c.eq_ignore_ascii_case("visually-hidden"),
        b's' => {
            (c.len() == 7 && c.eq_ignore_ascii_case("sr-only"))
                || (c.len() == 18 && c.eq_ignore_ascii_case("screen-reader-text"))
        }
        _ => false,
    }
}

#[inline]
fn is_non_article_itemtype_val(itemtype: &str) -> bool {
    for part in itemtype.split_ascii_whitespace() {
        let name = part.rsplit('/').next().unwrap_or(part);
        let name = name.rsplit(':').next().unwrap_or(name);
        if matches!(
            name,
            "Review"
                | "AggregateRating"
                | "Comment"
                | "Answer"
                | "Question"
                | "QAPage"
                | "DiscussionForumPosting"
                | "Product"
                | "Offer"
                | "BreadcrumbList"
                | "ListItem"
        ) {
            return true;
        }
    }
    false
}

#[inline]
fn is_forum_post_container_token(c: &str) -> bool {
    let bytes = c.as_bytes();
    let Some(&b0) = bytes.first() else {
        return false;
    };
    match b0.to_ascii_lowercase() {
        b'i' => c.len() == 14 && c.eq_ignore_ascii_case("itemdiscussion"),
        b'd' => c.len() == 16 && c.eq_ignore_ascii_case("discussionheader"),
        b'm' => {
            (c.len() == 11 && c.eq_ignore_ascii_case("messagelist"))
                || (c.len() == 13 && c.eq_ignore_ascii_case("message--post"))
        }
        b'w' => c.len() == 11 && c.eq_ignore_ascii_case("wpforo-post"),
        b't' => c.len() == 10 && c.eq_ignore_ascii_case("topic-post"),
        b'f' => c.len() == 10 && c.eq_ignore_ascii_case("forum-post"),
        b'j' => c.len() == 7 && c.eq_ignore_ascii_case("js-post"),
        b'q' => c.len() == 8 && c.eq_ignore_ascii_case("qa-topic"),
        b'p' => c.len() == 9 && c.eq_ignore_ascii_case("post-wrap"),
        _ => false,
    }
}

#[inline]
fn author_class_group_idx(c: &str) -> Option<usize> {
    let bytes = c.as_bytes();
    let &b0 = bytes.first()?;
    match b0.to_ascii_lowercase() {
        b'p' => {
            if c.len() == 8 && c.eq_ignore_ascii_case("p-author") {
                Some(0)
            } else if c.len() == 11 && c.eq_ignore_ascii_case("post-author") {
                Some(1)
            } else {
                None
            }
        }
        b'a' => {
            if c.len() == 11 && c.eq_ignore_ascii_case("author-name") {
                Some(1)
            } else if c.len() == 6 && c.eq_ignore_ascii_case("author") {
                Some(3)
            } else {
                None
            }
        }
        b'e' => (c.len() == 12 && c.eq_ignore_ascii_case("entry-author")).then_some(1),
        b'b' => (c.len() == 6 && c.eq_ignore_ascii_case("byline")).then_some(2),
        _ => None,
    }
}

/// Whether `el` starts an excluded metadata subtree that should be pruned in O(1)
/// during pre-order DFS (or rejected during shallow ancestor checks).
fn is_excluded_zone_element(
    el: ElementRef<'_>,
    in_article_or_main: bool,
    allow_elementor_widget: bool,
) -> bool {
    if is_hidden(el) {
        return true;
    }
    let val = el.value();
    let tag = val.name();
    if matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "template"
            | "nav"
            | "form"
            | "pre"
            | "code"
            | "blockquote"
            | "svg"
            | "math"
    ) {
        return true;
    }
    if let Some(role) = val.attribute("role") {
        let r = role.trim();
        if r.eq_ignore_ascii_case("navigation")
            || r.eq_ignore_ascii_case("complementary")
            || r.eq_ignore_ascii_case("contentinfo")
            || (!in_article_or_main && r.eq_ignore_ascii_case("banner"))
        {
            return true;
        }
    }
    if tag == "aside" {
        // Allow `<aside class="post-meta">` inside `<article>` / `<main>` (Shopify/blog templates).
        if !(in_article_or_main && has_article_meta_class(el)) {
            return true;
        }
    }
    if tag == "footer" && !in_article_or_main {
        return true;
    }
    // Root & primary landmarks carry page-layout classes like `sidebar-right`, `has-sidebar`,
    // `comments-open`; never exclude the whole document from those.
    if matches!(tag, "html" | "body" | "main" | "article") {
        return false;
    }
    for attr in ["class", "id"] {
        if let Some(attr_val) = val.attribute(attr) {
            for tok in attr_val.split_ascii_whitespace() {
                if token_is_comment_zone(tok)
                    || token_is_related_or_sidebar_zone(tok, allow_elementor_widget)
                    || (!in_article_or_main && token_is_site_footer_zone(tok))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Ancestor check used ONLY for small pre-collected sets (`landmarks.times`, `h1` siblings).
fn in_excluded_metadata_zone_inner(element: ElementRef<'_>, allow_elementor_widget: bool) -> bool {
    let mut chain: Vec<ElementRef<'_>> = std::iter::once(element)
        .chain(element.ancestors().filter_map(ElementRef::wrap))
        .collect();
    chain.reverse();
    let mut in_article_or_main = false;
    for anc in chain {
        if is_excluded_zone_element(anc, in_article_or_main, allow_elementor_widget) {
            return true;
        }
        if matches!(anc.value().name(), "article" | "main") {
            in_article_or_main = true;
        }
    }
    false
}

fn in_excluded_author_zone(element: ElementRef<'_>) -> bool {
    in_excluded_metadata_zone_inner(element, false)
}

fn in_excluded_date_zone(element: ElementRef<'_>) -> bool {
    in_excluded_metadata_zone_inner(element, true)
}

#[inline]
fn is_explicit_date_class_token(c: &str) -> bool {
    let bytes = c.as_bytes();
    let len = bytes.len();
    if len < 4 {
        return false;
    }
    let exact = match bytes[0].to_ascii_lowercase() {
        b'a' => {
            c.eq_ignore_ascii_case("article-date") || c.eq_ignore_ascii_case("author__meta-date")
        }
        b'b' => {
            c.eq_ignore_ascii_case("blog-date") || c.eq_ignore_ascii_case("bbp-reply-post-date")
        }
        b'c' => c.eq_ignore_ascii_case("cc-date") || c.eq_ignore_ascii_case("contributors-date"),
        b'd' => {
            c.eq_ignore_ascii_case("date")
                || c.eq_ignore_ascii_case("date-header")
                || c.eq_ignore_ascii_case("detail-dates")
                || c.eq_ignore_ascii_case("date-single-post")
        }
        b'e' => c.eq_ignore_ascii_case("entry-date"),
        b'm' => {
            c.eq_ignore_ascii_case("meta-date")
                || c.eq_ignore_ascii_case("mntl-attribution__item-date")
        }
        b'p' => {
            c.eq_ignore_ascii_case("post-date")
                || c.eq_ignore_ascii_case("publish-date")
                || c.eq_ignore_ascii_case("published-date")
        }
        b's' => c.eq_ignore_ascii_case("submitted"),
        _ => false,
    };
    if exact {
        return true;
    }
    // CSS-module pattern `<prefix>_date__<hash>` (case-insensitive).
    if len >= 9 && memchr::memchr(b'_', bytes).is_some() {
        for (i, w) in bytes.windows(7).enumerate() {
            if w.eq_ignore_ascii_case(b"_date__") && i > 0 && i + 7 < len {
                return true;
            }
        }
    }
    false
}

fn element_has_updated_class(el: ElementRef<'_>) -> bool {
    el.value().class_names().any(|c| {
        let lower = c.to_ascii_lowercase();
        lower.contains("updated") || lower.contains("modified") || lower == "lastmod"
    })
}

/// Collect visible text of `el` up to `max_bytes`, returning `None` immediately if
/// the subtree exceeds `max_bytes` (O(1) bailout on large body containers).
fn visible_text_bounded(el: ElementRef<'_>, max_bytes: usize) -> Option<String> {
    let mut raw = String::new();
    let mut stack: Vec<_> = el.children().rev().collect();
    let mut nodes_seen = 0usize;
    while let Some(node) = stack.pop() {
        nodes_seen += 1;
        if nodes_seen > 256 {
            return None;
        }
        match node.value() {
            Node::Text(t) => {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    if !raw.is_empty() && !raw.ends_with(' ') && t.starts_with(char::is_whitespace)
                    {
                        raw.push(' ');
                    }
                    raw.push_str(trimmed);
                    if t.ends_with(char::is_whitespace) {
                        raw.push(' ');
                    }
                    if raw.len() > max_bytes {
                        return None;
                    }
                } else if !raw.is_empty() && !raw.ends_with(' ') {
                    raw.push(' ');
                }
            }
            Node::Element(v) => {
                if matches!(
                    v.name(),
                    "script" | "style" | "noscript" | "svg" | "template"
                ) {
                    continue;
                }
                if let Some(child_el) = ElementRef::wrap(node)
                    && !is_hidden(child_el)
                {
                    if matches!(v.name(), "br" | "p" | "div" | "li") && !raw.ends_with(' ') {
                        raw.push(' ');
                    }
                    stack.extend(node.children().rev());
                }
            }
            _ => {}
        }
    }
    Some(normalize_whitespace_text(&raw))
}

fn looks_like_reading_time(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("min read")
        || lower.contains("minute read")
        || lower.contains("minutes read")
        || lower.contains("reading time")
        || lower.contains("mins read")
}

fn strip_date_label_prefix(s: &str) -> &str {
    let trimmed = s.trim();
    let lower = trimmed.to_ascii_lowercase();
    for prefix in [
        "last updated on",
        "last modified on",
        "last updated",
        "last modified",
        "published on",
        "posted on",
        "updated on",
        "modified on",
        "edited on",
        "created on",
        "written on",
        "published",
        "posted",
        "updated",
        "modified",
        "edited",
        "created",
        "revised",
        "date",
    ] {
        if let Some(after) = lower.strip_prefix(prefix) {
            let rest = &trimmed[trimmed.len() - after.len()..];
            if rest.is_empty() || rest.starts_with([' ', ':', '-', '–', '—', '|']) {
                return rest.trim_start_matches([' ', ':', '-', '–', '—', '|']);
            }
        }
    }
    for prefix in [
        "最后更新于",
        "最后修改于",
        "更新时间",
        "发布时间",
        "最后更新",
        "最后修改",
        "发布于",
        "发表于",
        "更新于",
        "修改于",
        "公開日",
        "更新日",
        "日期",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim_start_matches([' ', ':', '：', '-', '–', '—', '|']);
        }
    }
    trimmed
}

fn looks_like_ui_count_or_relative_time(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    // CJK count patterns like `20条评论`, `100次阅读`, `5分钟前`.
    if trimmed.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
        let rest = trimmed.trim_start_matches(|c: char| {
            c.is_ascii_digit() || matches!(c, ',' | '.' | '+' | 'k' | 'K' | 'm' | 'M' | ' ')
        });
        if matches!(
            rest,
            "条评论"
                | "评论"
                | "个回答"
                | "回答"
                | "条回复"
                | "回复"
                | "次阅读"
                | "次浏览"
                | "阅读"
                | "人关注"
                | "人赞同"
                | "点赞"
                | "分钟前"
                | "小时前"
                | "天前"
                | "周前"
                | "个月前"
                | "年前"
        ) {
            return true;
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if !(2..=4).contains(&words.len()) {
        return false;
    }
    let first = words[0].trim_end_matches(['+', 'k', 'K', 'm', 'M', ',']);
    let first_is_num = !first.is_empty()
        && first
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b',' | b'.'));
    if !first_is_num {
        return false;
    }
    let second = words[1].trim_end_matches(['.', ',']).to_ascii_lowercase();
    if words.len() == 2 {
        return matches!(
            second.as_str(),
            "reply"
                | "replies"
                | "comment"
                | "comments"
                | "view"
                | "views"
                | "like"
                | "likes"
                | "share"
                | "shares"
                | "vote"
                | "votes"
                | "upvote"
                | "upvotes"
                | "answer"
                | "answers"
                | "post"
                | "posts"
                | "read"
                | "reads"
                | "follower"
                | "followers"
                | "following"
                | "topic"
                | "topics"
                | "thread"
                | "threads"
                | "member"
                | "members"
                | "item"
                | "items"
                | "result"
                | "results"
                | "point"
                | "points"
                | "star"
                | "stars"
                | "reaction"
                | "reactions"
                | "bookmark"
                | "bookmarks"
                | "download"
                | "downloads"
                | "min"
                | "mins"
                | "minute"
                | "minutes"
                | "hr"
                | "hrs"
                | "hour"
                | "hours"
                | "day"
                | "days"
                | "week"
                | "weeks"
                | "month"
                | "months"
                | "year"
                | "years"
        );
    }
    let last = words[words.len() - 1]
        .trim_end_matches(['.', ','])
        .to_ascii_lowercase();
    last == "ago" || last == "read"
}

fn is_cjk_chapter_heading(s: &str) -> bool {
    let Some(rest) = s.trim().strip_prefix('第') else {
        return false;
    };
    let mut saw_num = false;
    for ch in rest.chars() {
        if ch.is_ascii_digit()
            || matches!(
                ch,
                '０'
                    ..='９'
                        | '一'
                        | '二'
                        | '三'
                        | '四'
                        | '五'
                        | '六'
                        | '七'
                        | '八'
                        | '九'
                        | '十'
                        | '百'
                        | '千'
                        | '万'
                        | '两'
                        | '零'
                        | '〇'
            )
        {
            saw_num = true;
            continue;
        }
        return saw_num
            && matches!(
                ch,
                '章' | '节' | '回' | '话' | '篇' | '卷' | '讲' | '部' | '集'
            );
    }
    false
}

fn looks_like_lowercase_prose_phrase(s: &str) -> bool {
    let mut words = s.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    if words.next().is_none() {
        return false;
    }
    if !first.chars().next().is_some_and(|c| c.is_ascii_lowercase()) {
        return false;
    }
    let clean_first = first.trim_matches(|c: char| !c.is_ascii_alphabetic());
    if clean_first.len() >= 5 && clean_first.ends_with("ing") {
        return true;
    }
    matches!(
        clean_first,
        "send"
            | "click"
            | "help"
            | "improve"
            | "edit"
            | "view"
            | "read"
            | "share"
            | "learn"
            | "see"
            | "get"
            | "open"
            | "close"
            | "sign"
            | "log"
            | "join"
            | "follow"
            | "subscribe"
            | "download"
            | "upload"
            | "submit"
            | "report"
            | "contact"
            | "about"
            | "more"
            | "back"
            | "next"
            | "prev"
            | "previous"
            | "for"
            | "with"
            | "from"
            | "into"
            | "to"
            | "on"
            | "in"
            | "at"
            | "of"
            | "the"
            | "a"
            | "an"
            | "this"
            | "that"
            | "these"
            | "those"
            | "our"
            | "your"
            | "my"
            | "we"
            | "you"
            | "how"
            | "why"
            | "what"
            | "when"
            | "where"
    )
}

/// Validate a heuristic DOM author candidate strictly to avoid false positives
/// on uncredited docs, UI labels, dates, or body sentences.
fn valid_dom_author_candidate(
    raw: &str,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    let cleaned = clean_author_string(raw)?;
    if cleaned.chars().count() < 2 || cleaned.chars().count() > 80 {
        return None;
    }
    if cjk_aware_units(&cleaned) > 8 {
        return None;
    }
    if looks_like_reading_time(&cleaned)
        || (cleaned.contains('@') && !cleaned.starts_with('@'))
        || cleaned.ends_with("...")
        || cleaned.ends_with('…')
        || cleaned.contains(':')
        || cleaned.contains('：')
        || is_cjk_chapter_heading(&cleaned)
        || looks_like_ui_count_or_relative_time(&cleaned)
        || looks_like_lowercase_prose_phrase(&cleaned)
        || is_bare_domain_or_staff_handle(&cleaned, domain_norm, site_norm)
    {
        return None;
    }
    // Reject if the string (after stripping date labels like "Published " / "Updated ") is a date
    // or relative time expression.
    let without_date_label = strip_date_label_prefix(&cleaned);
    if without_date_label.is_empty() || looks_like_ui_count_or_relative_time(without_date_label) {
        return None;
    }
    if let Some(m) = extract_date_mentions(without_date_label).into_iter().next()
        && m.raw_match.len() * 3 >= without_date_label.len() * 2
    {
        return None;
    }
    // Reject prose sentences (ending in sentence punctuation with >= 4 words).
    if cleaned.ends_with(['.', '!', '?', '。', '！', '？'])
        && cleaned.split_whitespace().count() >= 4
    {
        return None;
    }
    // Reject purely numeric strings.
    if cleaned
        .chars()
        .all(|c| c.is_ascii_digit() || c.is_whitespace() || c.is_ascii_punctuation())
    {
        return None;
    }
    Some(cleaned)
}

fn dom_author_name_from_element(
    el: ElementRef<'_>,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    // Reject large structural wrappers (e.g. author bio cards with headings/lists/multi-p).
    let mut p_long = 0usize;
    let mut desc_count = 0usize;
    for desc in el.descendants().skip(1).filter_map(ElementRef::wrap) {
        desc_count += 1;
        if desc_count > 64 {
            return None;
        }
        let tag = desc.value().name();
        if matches!(
            tag,
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "table" | "pre" | "ul" | "ol" | "blockquote"
        ) {
            return None;
        }
        if tag == "p"
            && visible_text_bounded(desc, 200).is_none_or(|t| t.split_whitespace().count() > 10)
        {
            p_long += 1;
            if p_long >= 2 {
                return None;
            }
        }
    }
    // Prefer explicit nested `[itemprop="name"]` (including `<meta itemprop="name">`).
    for desc in el.descendants().skip(1).filter_map(ElementRef::wrap) {
        if desc
            .value()
            .attribute("itemprop")
            .is_some_and(|v| attr_matches_key(v, "name"))
        {
            let text = if desc.value().name() == "meta" {
                desc.value()
                    .attribute("content")
                    .map(clean_meta_attr_text)
                    .unwrap_or_default()
            } else {
                visible_text_bounded(desc, 160).unwrap_or_default()
            };
            if let Some(valid) = valid_dom_author_candidate(&text, domain_norm, site_norm) {
                return Some(valid);
            }
        }
    }
    let full = visible_text_bounded(el, 320)?;
    if full.is_empty() {
        return None;
    }
    // Author cards often wrap name + role/date; prefer a short inner `a`/`span`/`p`
    // when the container holds extra text beyond the child.
    if full.chars().count() > 40 || full.contains('·') || full.contains('|') {
        for desc in el.descendants().skip(1).filter_map(ElementRef::wrap) {
            if matches!(desc.value().name(), "a" | "span" | "p")
                && !is_hidden(desc)
                && let Some(child_text) = visible_text_bounded(desc, 120)
                && child_text.chars().count() >= 2
                && child_text.chars().count() <= 50
                && child_text != full
                && let Some(valid) = valid_dom_author_candidate(&child_text, domain_norm, site_norm)
            {
                return Some(valid);
            }
        }
    }
    valid_dom_author_candidate(&full, domain_norm, site_norm)
}

const BYLINE_STOPWORDS: &[&str] = &[
    "default",
    "design",
    "using",
    "running",
    "clicking",
    "adding",
    "setting",
    "contrast",
    "comparison",
    "definition",
    "convention",
    "far",
    "now",
    "then",
    "way",
    "the",
    "this",
    "that",
    "these",
    "those",
    "a",
    "an",
    "all",
    "creating",
    "passing",
    "calling",
    "making",
    "following",
    "configuring",
    "installing",
    "writing",
    "reading",
    "combining",
    "checking",
    "selecting",
    "example",
    "itself",
    "hand",
    "default,",
];

const NAME_PARTICLES: &[&str] = &[
    "de", "del", "della", "di", "da", "du", "la", "le", "van", "von", "der", "den", "ter", "al",
    "el", "bin", "ibn", "and", "&",
];

fn extract_explicit_byline_text(
    text: &str,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    let trimmed = normalize_whitespace_text(text);
    if trimmed.is_empty() || trimmed.chars().count() > 100 {
        return None;
    }
    // Check explicit prefixes: "By ...", "Written by ...", "作者：...", "文/..."
    let lower = trimmed.to_ascii_lowercase();
    let after = if lower.starts_with("written by ") {
        &trimmed["written by ".len()..]
    } else if lower.starts_with("by ") {
        &trimmed["by ".len()..]
    } else if let Some(rest) = trimmed
        .strip_prefix("作者：")
        .or_else(|| trimmed.strip_prefix("作者:"))
    {
        rest
    } else {
        trimmed
            .strip_prefix("文/")
            .or_else(|| trimmed.strip_prefix("文／"))?
    };
    // Trim trailing metadata after separator (`By Jane Doe · March 15, 2024`, `By Jane Doe | 5 min read`).
    let mut name_part = after.trim();
    for sep in [" · ", " • ", " | ", " — ", " – ", " - ", " on ", " / "] {
        if let Some((left, right)) = name_part.split_once(sep) {
            let right_is_meta = !extract_date_mentions(right).is_empty()
                || looks_like_reading_time(right)
                || right.trim().len() <= 30;
            if right_is_meta && !left.trim().is_empty() {
                name_part = left.trim();
                break;
            }
        }
    }
    if name_part.is_empty() || name_part.chars().count() > 60 {
        return None;
    }
    if name_part.contains(['?', '!', ';', '(', ')']) {
        return None;
    }
    // Reject prose clauses like "By default, Python uses UTF-8."
    if name_part.chars().any(is_cjk) {
        let char_count = name_part.chars().count();
        if !(2..=12).contains(&char_count) || name_part.ends_with(['。', '，']) {
            return None;
        }
        return valid_dom_author_candidate(name_part, domain_norm, site_norm);
    }
    let words: Vec<&str> = name_part.split_whitespace().collect();
    if words.is_empty() || words.len() > 6 {
        return None;
    }
    let first_lower = words[0].to_ascii_lowercase();
    if BYLINE_STOPWORDS.contains(&first_lower.as_str()) {
        return None;
    }
    // Every non-particle Latin word must start with uppercase (guards against sentences).
    let looks_like_person_names = words.iter().all(|w| {
        let bare = w.trim_matches([',', '.']);
        if bare.is_empty() {
            return false;
        }
        let wl = bare.to_ascii_lowercase();
        if NAME_PARTICLES.contains(&wl.as_str()) {
            return true;
        }
        // Reject trailing period unless single-letter initial (`J.`) or `Jr.`/`Sr.`.
        if w.ends_with('.') && bare.len() > 1 && !matches!(wl.as_str(), "jr" | "sr" | "dr") {
            return false;
        }
        bare.chars().next().is_some_and(char::is_uppercase)
    });
    if !looks_like_person_names {
        return None;
    }
    valid_dom_author_candidate(name_part, domain_norm, site_norm)
}

fn is_large_structural_sibling(el: ElementRef<'_>) -> bool {
    matches!(
        el.value().name(),
        "article" | "main" | "section" | "table" | "pre" | "form" | "nav"
    )
}

fn extract_byline_from_el(
    el: ElementRef<'_>,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    if is_large_structural_sibling(el) || in_excluded_author_zone(el) {
        return None;
    }
    // O(1) bailout on large body containers (e.g. `<div id="bodyContent">` right after `<h1>`).
    let own = visible_text_bounded(el, 320)?;
    if own.chars().count() <= 100
        && let Some(name) = extract_explicit_byline_text(&own, domain_norm, site_norm)
    {
        return Some(name);
    }
    let mut visited = 0usize;
    for desc in el.descendants().skip(1).filter_map(ElementRef::wrap) {
        visited += 1;
        if visited > 16 {
            break;
        }
        if matches!(
            desc.value().name(),
            "p" | "span" | "address" | "div" | "em" | "li"
        ) && !is_hidden(desc)
            && let Some(text) = visible_text_bounded(desc, 160)
            && text.chars().count() <= 100
            && let Some(name) = extract_explicit_byline_text(&text, domain_norm, site_norm)
        {
            return Some(name);
        }
    }
    None
}

fn looks_like_author_profile_href(href_lower: &str) -> bool {
    [
        "/author/",
        "/authors/",
        "/user/",
        "/users/",
        "/profile/",
        "/profiles/",
        "/member/",
        "/members/",
        "/people/",
        "/writer/",
        "/writers/",
        "/contributor/",
        "/contributors/",
        "/by/",
    ]
    .iter()
    .any(|seg| href_lower.contains(seg))
}

fn looks_like_clean_person_link_text(text: &str) -> bool {
    if text.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    if text.chars().any(is_cjk) {
        let len = text.chars().count();
        return (2..=4).contains(&len) && !is_cjk_chapter_heading(text);
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    (2..=4).contains(&words.len())
        && words.iter().all(|w| {
            let bare = w.trim_matches([',', '.']);
            !bare.is_empty()
                && (NAME_PARTICLES.contains(&bare.to_ascii_lowercase().as_str())
                    || bare.chars().next().is_some_and(char::is_uppercase))
        })
}

fn h1_adjacent_author(
    landmarks: &Landmarks<'_>,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    let h1 = landmarks.heading.filter(|el| !is_hidden(*el))?;
    let mut sib = h1.next_siblings().find_map(ElementRef::wrap);
    for _ in 0..3 {
        let Some(el) = sib else {
            break;
        };
        sib = el.next_siblings().find_map(ElementRef::wrap);
        if is_large_structural_sibling(el) || in_excluded_author_zone(el) {
            continue;
        }
        let Some(text) = visible_text_bounded(el, 320) else {
            continue;
        };
        if text.chars().count() <= 100
            && let Some(by) = extract_explicit_byline_text(&text, domain_norm, site_norm)
        {
            return Some(by);
        }
        if let Some(by) = extract_byline_from_el(el, domain_norm, site_norm) {
            return Some(by);
        }
        if text.chars().count() < 200 && !extract_date_mentions(&text).is_empty() {
            let mut links = Vec::new();
            let mut seen = 0usize;
            for n in el.descendants().filter_map(ElementRef::wrap) {
                seen += 1;
                if seen > 32 {
                    break;
                }
                if n.value().name() == "a" && !is_hidden(n) {
                    links.push(n);
                    if links.len() > 1 {
                        break;
                    }
                }
            }
            if links.len() == 1 {
                let href_raw = links[0].value().attribute("href").unwrap_or("").trim();
                let href = href_raw.to_ascii_lowercase();
                let bad_href = href.is_empty()
                    || href.starts_with('#')
                    || href.starts_with("javascript:")
                    || [
                        "/tag/",
                        "/tags/",
                        "/category/",
                        "/categories/",
                        "/topic/",
                        "/topics/",
                        "/blob/",
                        "/edit/",
                        "/pull",
                        "/issues",
                        "/chapter",
                    ]
                    .iter()
                    .any(|seg| href.contains(seg));
                if !bad_href
                    && let Some(link_text) = visible_text_bounded(links[0], 120)
                    && extract_date_mentions(&link_text).is_empty()
                    && (looks_like_author_profile_href(&href)
                        || looks_like_clean_person_link_text(&link_text))
                    && let Some(name) =
                        valid_dom_author_candidate(&link_text, domain_norm, site_norm)
                {
                    return Some(name);
                }
            }
        }
    }
    // Check previous siblings of `h1` and immediate header wrapper siblings (without repeating `h1`'s next siblings).
    for prev in h1.prev_siblings().filter_map(ElementRef::wrap).take(2) {
        if let Some(by) = extract_byline_from_el(prev, domain_norm, site_norm) {
            return Some(by);
        }
    }
    if let Some(parent) = h1
        .parent()
        .and_then(ElementRef::wrap)
        .filter(|p| matches!(p.value().name(), "header" | "div" | "section"))
    {
        for prev in parent.prev_siblings().filter_map(ElementRef::wrap).take(2) {
            if let Some(by) = extract_byline_from_el(prev, domain_norm, site_norm) {
                return Some(by);
            }
        }
        for next in parent.next_siblings().filter_map(ElementRef::wrap).take(2) {
            if let Some(by) = extract_byline_from_el(next, domain_norm, site_norm) {
                return Some(by);
            }
        }
    }
    None
}

/// Structured-only author lookup (meta tags + JSON-LD + Twitter labels). Zero DOM walks.
fn structured_author(
    landmarks: &Landmarks<'_>,
    jsonld: &JsonLd,
    domain_norm: Option<&str>,
    site_norm: Option<&str>,
) -> Option<String> {
    // 1. High-signal single-value author meta tags (`author` first to preserve precedence).
    if let Some(raw) = meta(
        &landmarks.metas,
        &[
            "author",
            "sailthru.author",
            "parsely-author",
            "byl",
            "authorList",
        ],
    ) && !web_address(&raw)
        && let Some(cleaned) = clean_author_string(&raw)
    {
        return Some(cleaned);
    }

    // 2. Multi-value research / Dublin Core meta tags (`"Last, First"` inversion).
    for keys in [
        &["citation_author"][..],
        &["dc.creator", "dc:creator", "dcterms.creator"][..],
    ] {
        let values = meta_all(&landmarks.metas, keys);
        if !values.is_empty() {
            let mut names = Vec::new();
            for v in values {
                if web_address(&v) || is_strict_placeholder(&v) {
                    continue;
                }
                let inverted = invert_last_first(&v);
                if let Some(cleaned) = clean_author_string(&inverted) {
                    for part in cleaned.split(", ") {
                        if !names.iter().any(|e: &String| e.eq_ignore_ascii_case(part)) {
                            names.push(part.to_owned());
                        }
                    }
                }
            }
            if !names.is_empty() {
                names.truncate(10);
                return Some(names.join(", "));
            }
        }
    }

    // 3. JSON-LD `author` / `creator`.
    if let Some(author) = jsonld.author() {
        return Some(author);
    }

    // 4. `article:author` meta tag (non-URL) and Twitter label/data pairs.
    if let Some(raw) = meta(&landmarks.metas, &["article:author"])
        && !web_address(&raw)
        && let Some(cleaned) = clean_author_string(&raw)
    {
        return Some(cleaned);
    }
    twitter_label_author(&landmarks.metas, domain_norm, site_norm)
}

const AUTHOR_CLASS_GROUPS: &[&[&str]] = &[
    &["p-author"],
    &["author-name", "post-author", "entry-author"],
    &["byline"],
    &["author"],
];

struct DomFallbackScan<'a> {
    rel_authors: Vec<ElementRef<'a>>,
    rel_overflow: bool,
    itemprop_authors: Vec<ElementRef<'a>>,
    itemprop_overflow: bool,
    class_authors: [Vec<ElementRef<'a>>; 4],
    class_overflow: [bool; 4],
    microdata_published: Option<String>,
    microdata_pub_in_forum: bool,
    microdata_modified: Option<String>,
    text_time_published: Option<String>,
    text_time_modified: Option<String>,
    class_date_published: Option<String>,
    class_date_modified: Option<String>,
}

#[derive(Clone, Copy)]
struct DfsFlags {
    in_article_or_main: bool,
    in_author_excluded_zone: bool,
    in_non_article_itemscope: bool,
    in_forum_container: bool,
    in_hidden_class: bool,
    linked_to_other_page: bool,
    author_class_mask: u8,
}

impl<'a> DomFallbackScan<'a> {
    /// Single pruned pre-order explicit-stack DFS over `<body>` collecting all needed
    /// DOM fallback metadata in one pass with zero `ancestors()` walks.
    fn run(
        document: &'a Html,
        need_author: bool,
        need_pub: bool,
        need_mod: bool,
        source_url: Option<&Url>,
        dmy_default: bool,
    ) -> Self {
        let mut scan = Self {
            rel_authors: Vec::new(),
            rel_overflow: false,
            itemprop_authors: Vec::new(),
            itemprop_overflow: false,
            class_authors: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            class_overflow: [false; 4],
            microdata_published: None,
            microdata_pub_in_forum: false,
            microdata_modified: None,
            text_time_published: None,
            text_time_modified: None,
            class_date_published: None,
            class_date_modified: None,
        };

        let root = document.root_element();
        let start = if root.value().name() == "body" {
            root
        } else {
            root.child_elements()
                .find(|el| el.value().name() == "body")
                .unwrap_or(root)
        };

        let mut stack: Vec<(ElementRef<'a>, DfsFlags)> = Vec::with_capacity(64);
        stack.push((
            start,
            DfsFlags {
                in_article_or_main: false,
                in_author_excluded_zone: false,
                in_non_article_itemscope: false,
                in_forum_container: false,
                in_hidden_class: false,
                linked_to_other_page: false,
                author_class_mask: 0,
            },
        ));

        let need_dates = need_pub || need_mod;
        let mut visited = 0usize;
        const MAX_DFS_ELEMENTS: usize = 25_000;

        'dfs: while let Some((el, mut flags)) = stack.pop() {
            visited += 1;
            if visited > MAX_DFS_ELEMENTS {
                break;
            }
            let val = el.value();
            let tag = val.name();
            if matches!(
                tag,
                "script"
                    | "style"
                    | "noscript"
                    | "template"
                    | "nav"
                    | "form"
                    | "pre"
                    | "code"
                    | "blockquote"
                    | "svg"
                    | "math"
            ) || (tag == "footer" && !flags.in_article_or_main)
            {
                continue;
            }

            if val.attrs.is_empty() {
                if tag == "dialog" || tag == "aside" {
                    continue;
                }
                if matches!(tag, "article" | "main") {
                    flags.in_article_or_main = true;
                }
                if need_dates
                    && tag == "time"
                    && !flags.linked_to_other_page
                    && !flags.in_non_article_itemscope
                    && ((need_pub && scan.text_time_published.is_none())
                        || (need_mod && scan.text_time_modified.is_none()))
                    && let Some(text) = visible_text_bounded(el, 64)
                    && let Some(date) = parse_structured_date_for_locale(&text, dmy_default)
                {
                    if time_is_modified_marker(el) {
                        if need_mod && scan.text_time_modified.is_none() {
                            scan.text_time_modified = Some(date);
                        }
                    } else if need_pub && scan.text_time_published.is_none() {
                        scan.text_time_published = Some(date);
                    }
                }
                let children_start = stack.len();
                for child in el.children() {
                    if let Some(child_el) = ElementRef::wrap(child) {
                        stack.push((child_el, flags));
                    }
                }
                stack[children_start..].reverse();
                continue;
            }

            // Single-pass attribute scan: avoids 10+ repeated `val.attribute(...)` lookups per element.
            let mut class_val: Option<&str> = None;
            let mut id_val: Option<&str> = None;
            let mut role_val: Option<&str> = None;
            let mut itemtype_val: Option<&str> = None;
            let mut itemprop_val: Option<&str> = None;
            let mut rel_val: Option<&str> = None;
            let mut href_val: Option<&str> = None;
            let mut has_datetime = false;
            let mut has_style = false;
            let mut has_open = false;
            for (key, attr_v) in &val.attrs {
                if key.prefix.is_some() || !key.ns.is_empty() {
                    continue;
                }
                match &*key.local {
                    "hidden" => continue 'dfs,
                    "style" => has_style = true,
                    "open" => has_open = true,
                    "class" if class_val.is_none() => class_val = Some(&**attr_v),
                    "id" if id_val.is_none() => id_val = Some(&**attr_v),
                    "role" if role_val.is_none() => role_val = Some(&**attr_v),
                    "itemtype" if itemtype_val.is_none() => itemtype_val = Some(&**attr_v),
                    "itemprop" if itemprop_val.is_none() => itemprop_val = Some(&**attr_v),
                    "rel" if rel_val.is_none() => rel_val = Some(&**attr_v),
                    "href" if href_val.is_none() => href_val = Some(&**attr_v),
                    "datetime" => has_datetime = true,
                    _ => {}
                }
            }

            if (tag == "dialog" && !has_open) || (has_style && is_hidden(el)) {
                continue;
            }
            if let Some(role) = role_val {
                let r = role.trim();
                if r.eq_ignore_ascii_case("navigation")
                    || r.eq_ignore_ascii_case("complementary")
                    || r.eq_ignore_ascii_case("contentinfo")
                    || (!flags.in_article_or_main && r.eq_ignore_ascii_case("banner"))
                {
                    continue;
                }
            }
            if tag == "aside"
                && !(flags.in_article_or_main
                    && class_val.is_some_and(|c| {
                        c.split_ascii_whitespace().any(is_article_meta_class_token)
                    }))
            {
                continue;
            }

            let check_zone_attrs = !matches!(tag, "html" | "body" | "main" | "article");
            let mut author_excluded = false;
            let mut matched_author_mask = 0u8;
            let mut matched_date_class = false;
            let is_date_tag =
                need_dates && matches!(tag, "p" | "span" | "div" | "li" | "h2" | "h3" | "small");

            if check_zone_attrs && let Some(id) = id_val {
                for tok in id.split_ascii_whitespace() {
                    if token_is_comment_zone(tok)
                        || token_is_related_or_sidebar_zone(tok, true)
                        || (!flags.in_article_or_main && token_is_site_footer_zone(tok))
                    {
                        continue 'dfs;
                    }
                    if need_author
                        && !flags.in_author_excluded_zone
                        && tok.eq_ignore_ascii_case("elementor-widget")
                    {
                        author_excluded = true;
                    }
                }
            }

            if let Some(cls) = class_val {
                for tok in cls.split_ascii_whitespace() {
                    if check_zone_attrs {
                        if token_is_comment_zone(tok)
                            || token_is_related_or_sidebar_zone(tok, true)
                            || (!flags.in_article_or_main && token_is_site_footer_zone(tok))
                        {
                            continue 'dfs;
                        }
                        if need_author
                            && !flags.in_author_excluded_zone
                            && tok.eq_ignore_ascii_case("elementor-widget")
                        {
                            author_excluded = true;
                        }
                    }
                    if !flags.in_hidden_class && is_hidden_class_token(tok) {
                        flags.in_hidden_class = true;
                    }
                    if !flags.in_forum_container && is_forum_post_container_token(tok) {
                        flags.in_forum_container = true;
                    }
                    if need_author && let Some(group_idx) = author_class_group_idx(tok) {
                        matched_author_mask |= 1u8 << group_idx;
                    }
                    if is_date_tag && !matched_date_class && is_explicit_date_class_token(tok) {
                        matched_date_class = true;
                    }
                }
            }

            if author_excluded {
                flags.in_author_excluded_zone = true;
                if !need_dates {
                    continue;
                }
            }

            if matches!(tag, "article" | "main") {
                flags.in_article_or_main = true;
            }
            if !flags.in_non_article_itemscope
                && itemtype_val.is_some_and(is_non_article_itemtype_val)
            {
                flags.in_non_article_itemscope = true;
            }
            // Only parse `<a href>` when date extraction is active AND `<a>`
            // itself carries `itemprop` or wraps child elements (98% of links
            // are plain text leaves whose `linked_to_other_page` flag is dead).
            if need_dates
                && tag == "a"
                && !flags.linked_to_other_page
                && let Some(href) = href_val
                && (itemprop_val.is_some()
                    || el.children().any(|c| matches!(c.value(), Node::Element(_))))
                && is_linked_to_other_page_href(href, source_url)
            {
                flags.linked_to_other_page = true;
            }

            if need_author && !flags.in_author_excluded_zone {
                if !scan.rel_overflow
                    && matches!(tag, "a" | "address")
                    && rel_val.is_some_and(|r| attr_matches_key(r, "author"))
                {
                    if scan.rel_authors.len() >= 3 {
                        scan.rel_overflow = true;
                    } else {
                        scan.rel_authors.push(el);
                    }
                }
                if !scan.itemprop_overflow
                    && tag != "meta"
                    && !flags.in_non_article_itemscope
                    && !flags.in_hidden_class
                    && itemprop_val.is_some_and(|ip| attr_matches_key(ip, "author"))
                {
                    if scan.itemprop_authors.len() >= 5 {
                        scan.itemprop_overflow = true;
                    } else {
                        scan.itemprop_authors.push(el);
                    }
                }
                if matched_author_mask != 0
                    && !flags.in_non_article_itemscope
                    && !flags.in_forum_container
                    && !flags.in_hidden_class
                {
                    for group_idx in 0..AUTHOR_CLASS_GROUPS.len() {
                        let bit = 1u8 << group_idx;
                        if (matched_author_mask & bit) == 0
                            || scan.class_overflow[group_idx]
                            || (flags.author_class_mask & bit) != 0
                        {
                            continue;
                        }
                        flags.author_class_mask |= bit;
                        if scan.class_authors[group_idx].len() >= 3 {
                            scan.class_overflow[group_idx] = true;
                        } else {
                            scan.class_authors[group_idx].push(el);
                        }
                    }
                }
            }

            if need_dates
                && !flags.linked_to_other_page
                && !flags.in_non_article_itemscope
                && tag != "meta"
                && let Some(ip) = itemprop_val
            {
                if need_pub
                    && scan.microdata_published.is_none()
                    && (attr_matches_key(ip, "datePublished")
                        || attr_matches_key(ip, "dateCreated"))
                    && let Some(date) = extract_element_date(el, dmy_default)
                {
                    scan.microdata_published = Some(date);
                    scan.microdata_pub_in_forum = flags.in_forum_container;
                }
                if need_mod
                    && scan.microdata_modified.is_none()
                    && attr_matches_key(ip, "dateModified")
                {
                    scan.microdata_modified = extract_element_date(el, dmy_default);
                }
            }

            if ((need_pub && scan.text_time_published.is_none())
                || (need_mod && scan.text_time_modified.is_none()))
                && tag == "time"
                && !has_datetime
                && !flags.linked_to_other_page
                && !flags.in_non_article_itemscope
                && let Some(text) = visible_text_bounded(el, 64)
                && let Some(date) = parse_structured_date_for_locale(&text, dmy_default)
            {
                if time_is_modified_marker(el) {
                    if need_mod && scan.text_time_modified.is_none() {
                        scan.text_time_modified = Some(date);
                    }
                } else if need_pub && scan.text_time_published.is_none() {
                    scan.text_time_published = Some(date);
                }
            }

            if matched_date_class
                && ((need_pub && scan.class_date_published.is_none())
                    || (need_mod && scan.class_date_modified.is_none()))
                && !flags.linked_to_other_page
                && !flags.in_non_article_itemscope
                && !flags.in_hidden_class
                && let Some(text) = visible_text_bounded(el, 160)
                && text.chars().count() <= 120
                && !has_deadline_or_event_cue(&text)
            {
                let el_updated = element_has_updated_class(el);
                let mentions = extract_date_mentions_with_options(
                    &text,
                    dmy_default,
                    MIN_TEXT_YEAR,
                    MAX_TEXT_YEAR,
                );
                for mention in &mentions {
                    if is_prose_sentence_without_date_cue(&text, &mentions) {
                        continue;
                    }
                    if el_updated || mention.has_updated_cue {
                        if need_mod && scan.class_date_modified.is_none() {
                            scan.class_date_modified = Some(mention.iso.clone());
                        }
                    } else if need_pub && scan.class_date_published.is_none() {
                        scan.class_date_published = Some(mention.iso.clone());
                    }
                }
            }

            // Early exit when only dates were needed and all requested date slots are filled.
            if !need_author
                && (!need_pub || scan.microdata_published.is_some())
                && (!need_mod || scan.microdata_modified.is_some())
            {
                break;
            }

            // Push child elements in reverse order to visit pre-order left-to-right.
            let children_start = stack.len();
            for child in el.children() {
                if let Some(child_el) = ElementRef::wrap(child) {
                    stack.push((child_el, flags));
                }
            }
            stack[children_start..].reverse();
        }

        scan
    }

    fn resolve_author(
        &self,
        landmarks: &Landmarks<'_>,
        domain_norm: Option<&str>,
        site_norm: Option<&str>,
    ) -> Option<String> {
        // 1. Short-circuit on `a[rel~="author"]` / `address[rel~="author"]` (1..=3 matches).
        if !self.rel_overflow && !self.rel_authors.is_empty() {
            let mut names = Vec::new();
            let mut seen = HashSet::new();
            for &el in &self.rel_authors {
                if let Some(text) = visible_text_bounded(el, 160)
                    && let Some(name) = valid_dom_author_candidate(&text, domain_norm, site_norm)
                    && seen.insert(normalize_author_key(&name))
                {
                    names.push(name);
                }
            }
            if !names.is_empty() {
                return Some(names.join(", "));
            }
        }

        // 2. Microdata `[itemprop="author"]` (1..=5 matches).
        if !self.itemprop_overflow && !self.itemprop_authors.is_empty() {
            let mut names = Vec::new();
            let mut seen = HashSet::new();
            for &el in &self.itemprop_authors {
                if let Some(name) = dom_author_name_from_element(el, domain_norm, site_norm)
                    && seen.insert(normalize_author_key(&name))
                {
                    names.push(name);
                }
            }
            if !names.is_empty() {
                return Some(names.join(", "));
            }
        }

        // 3. Capped class-based author/byline selectors (`max_matches <= 3` per group).
        for group_idx in 0..AUTHOR_CLASS_GROUPS.len() {
            if self.class_overflow[group_idx] || self.class_authors[group_idx].is_empty() {
                continue;
            }
            let mut names = Vec::new();
            let mut seen = HashSet::new();
            for &el in &self.class_authors[group_idx] {
                if let Some(name) = dom_author_name_from_element(el, domain_norm, site_norm)
                    && seen.insert(normalize_author_key(&name))
                {
                    names.push(name);
                }
            }
            if !names.is_empty() {
                return Some(names.join(", "));
            }
        }

        // 4. Bounded `h1`-adjacent byline scan.
        h1_adjacent_author(landmarks, domain_norm, site_norm)
    }
}

fn extract_element_date(el: ElementRef<'_>, dmy_default: bool) -> Option<String> {
    for attr in ["content", "datetime", "title"] {
        if let Some(val) = el.value().attribute(attr)
            && let Some(parsed) = parse_structured_date_for_locale(val, dmy_default)
        {
            return Some(parsed);
        }
    }
    let text = visible_text_bounded(el, 96)?;
    parse_structured_date_for_locale(&text, dmy_default)
}

// ---------------------------------------------------------------------------
// Zero-dependency multi-locale date parser & published/modified extraction
// ---------------------------------------------------------------------------

const MIN_STRUCTURED_YEAR: i32 = 1900;
const MAX_STRUCTURED_YEAR: i32 = 2100;
const MIN_TEXT_YEAR: i32 = 1990;
const MAX_TEXT_YEAR: i32 = 2100;
const MIN_EPOCH_S: i64 = 631_152_000; // 1990-01-01T00:00:00Z
const MAX_EPOCH_S: i64 = 4_102_444_799; // 2099-12-31T23:59:59Z

fn is_leap_year(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn validate_ymd(year: i32, month: u32, day: u32, min_year: i32, max_year: i32) -> Option<String> {
    if year < min_year || year > max_year || !(1..=12).contains(&month) {
        return None;
    }
    if day == 0 || day > days_in_month(year, month) {
        return None;
    }
    Some(format!("{year:04}-{month:02}-{day:02}"))
}

fn expand_two_digit_year(raw: &str, min_year: i32, max_year: i32) -> Option<i32> {
    let y = raw.parse::<i32>().ok()?;
    if raw.len() == 4 {
        (min_year..=max_year).contains(&y).then_some(y)
    } else if raw.len() == 2 {
        if (0..=35).contains(&y) {
            Some(2000 + y)
        } else if (90..=99).contains(&y) {
            Some(1900 + y)
        } else {
            None
        }
    } else {
        None
    }
}

fn month_number(word: &str) -> Option<u32> {
    let lower = word.trim_end_matches('.').to_lowercase();
    Some(match lower.as_str() {
        "january" | "jan" | "janvier" | "janv" | "januar" | "jänner" | "enero" | "ene" => 1,
        "february" | "feb" | "février" | "fevrier" | "févr" | "fevr" | "fév" | "fev"
        | "februar" | "febrero" => 2,
        "march" | "mar" | "mars" | "märz" | "maerz" | "mrz" | "marzo" => 3,
        "april" | "apr" | "avril" | "avr" | "abril" => 4,
        "may" | "mai" | "mayo" => 5,
        "june" | "jun" | "juin" | "juni" | "junio" => 6,
        "july" | "jul" | "juillet" | "juil" | "juli" | "julio" => 7,
        "august" | "aug" | "août" | "aout" | "agosto" => 8,
        "september" | "sept" | "sep" | "septembre" | "septiembre" | "setiembre" => 9,
        "october" | "oct" | "octobre" | "oktober" | "okt" | "octubre" => 10,
        "november" | "nov" | "novembre" | "noviembre" => 11,
        "december" | "dec" | "décembre" | "decembre" | "déc" | "dezember" | "dez" | "diciembre"
        | "dic" => 12,
        _ => return None,
    })
}

fn strip_day_ordinal(tok: &str) -> &str {
    let t = tok.trim_end_matches(['.', ',']);
    for suffix in ["st", "nd", "rd", "th", "er", "ST", "ND", "RD", "TH", "ER"] {
        if let Some(stem) = t.strip_suffix(suffix)
            && !stem.is_empty()
            && stem.bytes().all(|b| b.is_ascii_digit())
        {
            return stem;
        }
    }
    t
}

#[derive(Debug, Clone)]
pub(super) struct DateMention {
    pub iso: String,
    pub raw_match: String,
    pub has_updated_cue: bool,
}

fn has_updated_cue_around(
    text: &str,
    start: usize,
    end: usize,
    prev_end: Option<usize>,
    next_start: Option<usize>,
) -> bool {
    let window_start = text[..start]
        .char_indices()
        .rev()
        .nth(48)
        .map_or(0, |(idx, _)| idx)
        .max(prev_end.unwrap_or(0));
    let before = text[window_start..start].to_lowercase();
    let pub_cue = [
        "published",
        "posted",
        "written",
        "created",
        "publié",
        "publie",
        "veröffentlicht",
        "publicado",
        "发布于",
        "发表于",
    ]
    .iter()
    .any(|kw| before.contains(kw));
    let upd_kws = [
        "updated",
        "modified",
        "edited",
        "revised",
        "mis à jour",
        "mise à jour",
        "mis a jour",
        "aktualisiert",
        "actualizado",
        "更新于",
        "修改于",
        "最后修改",
        "最终更新",
        "更新日",
    ];
    if upd_kws.iter().any(|kw| before.contains(kw)) {
        return true;
    }
    // Only inspect trailing context when no subsequent date mention follows
    // (so `December 3, 2025. Updated: December 7, 2025` never marks the first date updated).
    if next_start.is_none() && !pub_cue {
        let after_end = text[end..]
            .char_indices()
            .nth(24)
            .map_or(text.len(), |(idx, _)| end + idx);
        let after = text[end..after_end].to_lowercase();
        if upd_kws.iter().any(|kw| after.contains(kw)) {
            return true;
        }
    }
    false
}

fn parse_epoch(raw: &str) -> Option<String> {
    let s = raw.trim();
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs = if s.len() == 10 {
        let v = s.parse::<i64>().ok()?;
        if !(MIN_EPOCH_S..=MAX_EPOCH_S).contains(&v) {
            return None;
        }
        v
    } else if s.len() == 13 {
        let ms = s.parse::<i64>().ok()?;
        let v = ms / 1000;
        if !(MIN_EPOCH_S..=MAX_EPOCH_S).contains(&v) {
            return None;
        }
        v
    } else {
        return None;
    };
    let dt = DateTime::from_timestamp(secs, 0)?;
    Some(dt.format("%Y-%m-%d").to_string())
}

fn valid_iso_timezone_offset(tz: &str) -> bool {
    let b = tz.as_bytes();
    if b.is_empty() || !matches!(b[0], b'+' | b'-') {
        return false;
    }
    let rest = &tz[1..];
    let rb = rest.as_bytes();
    if rb.len() == 2 && rb.iter().all(u8::is_ascii_digit) {
        let hh: u32 = rest.parse().unwrap_or(99);
        return hh <= 23;
    }
    if rb.len() == 4 && rb.iter().all(u8::is_ascii_digit) {
        let hh: u32 = rest[..2].parse().unwrap_or(99);
        let mm: u32 = rest[2..4].parse().unwrap_or(99);
        return hh <= 23 && mm <= 59;
    }
    if rb.len() == 5
        && rb[..2].iter().all(u8::is_ascii_digit)
        && rb[2] == b':'
        && rb[3..5].iter().all(u8::is_ascii_digit)
    {
        let hh: u32 = rest[..2].parse().unwrap_or(99);
        let mm: u32 = rest[3..5].parse().unwrap_or(99);
        return hh <= 23 && mm <= 59;
    }
    false
}

/// Parse an ISO 8601 date or timestamp string (preserving valid ISO spelling
/// such as `2026-02-03` or `2026-02-03T10:00:00Z` when valid, or returning
/// `None` if any date, clock, or timezone component is invalid). Also accepts
/// structured `YYYY-MM` when `allow_ym` is true.
fn validate_iso_prefix(raw: &str, min_year: i32, max_year: i32, allow_ym: bool) -> Option<String> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 7
        || !bytes[..4].iter().all(u8::is_ascii_digit)
        || bytes[4] != b'-'
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let year: i32 = s[..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    if year < min_year || year > max_year || !(1..=12).contains(&month) {
        return None;
    }
    if bytes.len() == 7 {
        return allow_ym.then(|| s.to_owned());
    }
    if bytes[7] != b'-' || bytes.len() < 10 || !bytes[8..10].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let day: u32 = s[8..10].parse().ok()?;
    validate_ymd(year, month, day, min_year, max_year)?;
    if bytes.len() == 10 {
        return Some(s.to_owned());
    }
    // Strictly validate ISO 8601 time suffix (`T...` or ` HH:MM...`).
    let sep = bytes[10];
    if !matches!(sep, b'T' | b't' | b' ')
        || bytes.len() < 16
        || !bytes[11..13].iter().all(u8::is_ascii_digit)
        || bytes[13] != b':'
        || !bytes[14..16].iter().all(u8::is_ascii_digit)
        || s.contains('\n')
        || s.contains('\r')
    {
        return None;
    }
    let hh: u32 = s[11..13].parse().ok()?;
    let mm: u32 = s[14..16].parse().ok()?;
    if hh > 23 || mm > 59 {
        return None;
    }
    let mut pos = 16usize;
    if bytes.get(pos) == Some(&b':') {
        if pos + 3 > bytes.len() || !bytes[pos + 1..pos + 3].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let ss: u32 = s[pos + 1..pos + 3].parse().ok()?;
        if ss > 60 {
            return None;
        }
        pos += 3;
        if matches!(bytes.get(pos), Some(b'.' | b',')) {
            pos += 1;
            let frac_len = bytes[pos..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if !(1..=9).contains(&frac_len) {
                return None;
            }
            pos += frac_len;
        }
    }
    let tail = &s[pos..];
    if tail.is_empty() || tail == "Z" || tail == "z" {
        return Some(s.to_owned());
    }
    let tz = tail.strip_prefix(' ').unwrap_or(tail);
    if tz == "UTC" || tz == "GMT" || valid_iso_timezone_offset(tz) {
        return Some(s.to_owned());
    }
    None
}

/// True when `s` starts with an ISO date followed by an explicit timestamp
/// separator (`T`/`t`) or an invalid clock `HH:MM` after space, so malformed
/// timestamps like `2024-02-10T99:90` or `2024-02-10 99:90` are rejected
/// instead of silently falling back to the date prefix.
fn looks_like_malformed_iso_timestamp(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() <= 10
        || !bytes[..4].iter().all(u8::is_ascii_digit)
        || bytes[4] != b'-'
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || bytes[7] != b'-'
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return false;
    }
    if matches!(bytes[10], b'T' | b't') {
        return true;
    }
    if bytes[10] == b' '
        && bytes.len() >= 16
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[13] == b':'
        && bytes[14..16].iter().all(u8::is_ascii_digit)
    {
        let hh: u32 = s[11..13].parse().unwrap_or(99);
        let mm: u32 = s[14..16].parse().unwrap_or(99);
        if hh > 23 || mm > 59 {
            return true;
        }
        if bytes.get(16) == Some(&b':')
            && bytes.len() >= 19
            && bytes[17..19].iter().all(u8::is_ascii_digit)
        {
            let ss: u32 = s[17..19].parse().unwrap_or(99);
            if ss > 60 {
                return true;
            }
        }
    }
    false
}

fn split_three_parts(s: &str, sep: char) -> Option<[&str; 3]> {
    let mut it = s.split(sep);
    let a = it.next()?;
    let b = it.next()?;
    let c = it.next()?;
    if it.next().is_some() {
        return None;
    }
    Some([a, b, c])
}

/// Extract date mentions from arbitrary text across ISO, RFC 2822, EN/FR/DE/ES
/// spelled months, CJK (`2024年3月15日`, `2024년 3월 15일`), dot dates, and
/// numeric slash dates. Pure Rust, strictly O(N) on pathological inputs.
pub(super) fn extract_date_mentions(text: &str) -> Vec<DateMention> {
    extract_date_mentions_with_options(text, false, MIN_TEXT_YEAR, MAX_TEXT_YEAR)
}

fn extract_date_mentions_with_options(
    text: &str,
    dmy_default: bool,
    min_year: i32,
    max_year: i32,
) -> Vec<DateMention> {
    if text.len() < 6 || !text.bytes().any(|b| b.is_ascii_digit()) {
        return Vec::new();
    }
    const MAX_PER_PASS: usize = 16;
    // (priority, start, end, iso)
    let mut cands: Vec<(u8, usize, usize, String)> = Vec::new();
    let bytes = text.as_bytes();

    // 1. ISO date/datetime (`YYYY-MM-DD` / `YYYY/MM/DD`) and dot YMD (`YYYY.MM.DD`).
    let mut i = 0usize;
    let mut pass1_hits = 0usize;
    while i + 8 <= bytes.len() && pass1_hits < MAX_PER_PASS {
        if bytes[i].is_ascii_digit()
            && (i == 0
                || !bytes[i - 1].is_ascii_alphanumeric()
                    && !matches!(bytes[i - 1], b'_' | b'.' | b'/' | b'-' | b':'))
            && i + 4 < bytes.len()
            && bytes[i..i + 4].iter().all(u8::is_ascii_digit)
            && matches!(bytes[i + 4], b'-' | b'/' | b'.')
        {
            let sep = bytes[i + 4];
            let rest = &text[i + 5..];
            let m_len = rest.bytes().take_while(u8::is_ascii_digit).count();
            if (1..=2).contains(&m_len) && rest.as_bytes().get(m_len) == Some(&sep) {
                let d_rest = &rest[m_len + 1..];
                let d_len = d_rest.bytes().take_while(u8::is_ascii_digit).count();
                if (1..=2).contains(&d_len) {
                    let end = i + 5 + m_len + 1 + d_len;
                    let after_ok = bytes.get(end).is_none_or(|&b| {
                        !b.is_ascii_alphanumeric() && !matches!(b, b'_' | b'/' | b'-' | b'.')
                    });
                    if after_ok
                        && let (Ok(y), Ok(m), Ok(d)) = (
                            text[i..i + 4].parse::<i32>(),
                            rest[..m_len].parse::<u32>(),
                            d_rest[..d_len].parse::<u32>(),
                        )
                        && let Some(iso) = validate_ymd(y, m, d, min_year, max_year)
                    {
                        let prio = if sep == b'.' { 5 } else { 1 };
                        cands.push((prio, i, end, iso));
                        pass1_hits += 1;
                        i = end;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    // 2. CJK dates: `YYYY年M月D日` (Chinese/Japanese) and `YYYY년 M월 D일` (Korean).
    // Strictly O(N): inspects only local adjacent digits after each year marker.
    if text.contains('年') || text.contains('년') {
        let mut pass2_hits = 0usize;
        for (y_sep, m_sep, d_sep) in [('年', '月', '日'), ('년', '월', '일')] {
            let mut search = 0usize;
            while pass2_hits < MAX_PER_PASS
                && let Some(rel) = text[search..].find(y_sep)
            {
                let y_pos = search + rel;
                let y_end = y_pos + y_sep.len_utf8();
                let before = text[..y_pos].trim_end();
                let bb = before.as_bytes();
                let mut matched_end: Option<usize> = None;
                if bb.len() >= 4
                    && bb[bb.len() - 4..].iter().all(u8::is_ascii_digit)
                    && (bb.len() == 4 || !bb[bb.len() - 5].is_ascii_digit())
                {
                    let after_y = text[y_end..].trim_start();
                    let m_len = after_y.bytes().take_while(u8::is_ascii_digit).count();
                    if (1..=2).contains(&m_len) {
                        let after_m_digits = after_y[m_len..].trim_start();
                        if let Some(after_m) = after_m_digits.strip_prefix(m_sep) {
                            let after_m_ws = after_m.trim_start();
                            let d_len = after_m_ws.bytes().take_while(u8::is_ascii_digit).count();
                            if (1..=2).contains(&d_len) {
                                let after_d_digits = after_m_ws[d_len..].trim_start();
                                if let Some(after_d) = after_d_digits.strip_prefix(d_sep)
                                    && let (Ok(y), Ok(m), Ok(d)) = (
                                        before[bb.len() - 4..].parse::<i32>(),
                                        after_y[..m_len].parse::<u32>(),
                                        after_m_ws[..d_len].parse::<u32>(),
                                    )
                                    && let Some(iso) = validate_ymd(y, m, d, min_year, max_year)
                                {
                                    let start = before.len() - 4;
                                    let end = text.len() - after_d.len();
                                    cands.push((2, start, end, iso));
                                    pass2_hits += 1;
                                    matched_end = Some(end);
                                }
                            }
                        }
                    }
                }
                search = matched_end.unwrap_or(y_end);
            }
        }
    }

    // 3. Tokenized scan for spelled months (EN/FR/DE/ES), RFC 2822, dot DMY, numeric slash.
    let mut tokens: Vec<(usize, usize, &str)> = Vec::new();
    let mut t_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let sep = ch.is_whitespace() || matches!(ch, ',' | ';' | '(' | ')' | '[' | ']' | '|');
        if sep {
            if let Some(s) = t_start.take() {
                tokens.push((s, idx, &text[s..idx]));
            }
        } else if t_start.is_none() {
            t_start = Some(idx);
        }
    }
    if let Some(s) = t_start {
        tokens.push((s, text.len(), &text[s..]));
    }

    let mut pass3_hits = 0usize;
    for idx in 0..tokens.len() {
        if pass3_hits >= MAX_PER_PASS {
            break;
        }
        let (ts, te, tok) = tokens[idx];

        // 3a. Spelled month patterns.
        if let Some(mon) = month_number(tok) {
            // Month-first: `Month DD[,] YYYY`
            if idx + 2 < tokens.len() {
                let d_tok = strip_day_ordinal(tokens[idx + 1].2);
                let y_tok = tokens[idx + 2]
                    .2
                    .trim_end_matches(|c: char| !c.is_ascii_digit());
                if (1..=2).contains(&d_tok.len())
                    && d_tok.bytes().all(|b| b.is_ascii_digit())
                    && y_tok.len() == 4
                    && y_tok.bytes().all(|b| b.is_ascii_digit())
                    && let (Ok(d), Ok(y)) = (d_tok.parse::<u32>(), y_tok.parse::<i32>())
                    && let Some(iso) = validate_ymd(y, mon, d, min_year, max_year)
                {
                    cands.push((3, ts, tokens[idx + 2].1, iso));
                    pass3_hits += 1;
                }
            }
            // Day-first: `DD [de] Month [de] YYYY` (also handles RFC 2822 `15 Mar 2024`)
            let prev_idx = if idx >= 2 && tokens[idx - 1].2.eq_ignore_ascii_case("de") {
                Some(idx - 2)
            } else if idx >= 1 {
                Some(idx - 1)
            } else {
                None
            };
            let next_idx = if idx + 2 < tokens.len() && tokens[idx + 1].2.eq_ignore_ascii_case("de")
            {
                Some(idx + 2)
            } else if idx + 1 < tokens.len() {
                Some(idx + 1)
            } else {
                None
            };
            if let (Some(pi), Some(ni)) = (prev_idx, next_idx) {
                let d_tok = strip_day_ordinal(tokens[pi].2);
                let y_tok = tokens[ni].2.trim_end_matches(|c: char| !c.is_ascii_digit());
                if (1..=2).contains(&d_tok.len())
                    && d_tok.bytes().all(|b| b.is_ascii_digit())
                    && y_tok.len() == 4
                    && y_tok.bytes().all(|b| b.is_ascii_digit())
                    && let (Ok(d), Ok(y)) = (d_tok.parse::<u32>(), y_tok.parse::<i32>())
                    && let Some(iso) = validate_ymd(y, mon, d, min_year, max_year)
                {
                    cands.push((3, tokens[pi].0, tokens[ni].1, iso));
                    pass3_hits += 1;
                }
            }
            // Year-first: `YYYY Month DD`
            if idx >= 1 && idx + 1 < tokens.len() {
                let y_tok = tokens[idx - 1].2.trim_matches(',');
                let d_tok = strip_day_ordinal(tokens[idx + 1].2);
                if y_tok.len() == 4
                    && y_tok.bytes().all(|b| b.is_ascii_digit())
                    && (1..=2).contains(&d_tok.len())
                    && d_tok.bytes().all(|b| b.is_ascii_digit())
                    && let (Ok(y), Ok(d)) = (y_tok.parse::<i32>(), d_tok.parse::<u32>())
                    && let Some(iso) = validate_ymd(y, mon, d, min_year, max_year)
                {
                    cands.push((4, tokens[idx - 1].0, tokens[idx + 1].1, iso));
                    pass3_hits += 1;
                }
            }
        }

        // 3b. Dot DMY (`DD.MM.YYYY`) and numeric slash (`MM/DD/YYYY` or `DD/MM/YYYY`).
        let clean_tok = tok.trim_end_matches(['.', ',']);
        if clean_tok.len() <= 10
            && clean_tok.contains('.')
            && let Some(parts_dot) = split_three_parts(clean_tok, '.')
            && (1..=2).contains(&parts_dot[0].len())
            && (1..=2).contains(&parts_dot[1].len())
            && parts_dot[2].len() == 4
            && parts_dot
                .iter()
                .all(|p| p.bytes().all(|b| b.is_ascii_digit()))
            && let (Ok(d), Ok(m), Ok(y)) = (
                parts_dot[0].parse::<u32>(),
                parts_dot[1].parse::<u32>(),
                parts_dot[2].parse::<i32>(),
            )
            && let Some(iso) = validate_ymd(y, m, d, min_year, max_year)
        {
            cands.push((5, ts, te, iso));
            pass3_hits += 1;
        }

        if clean_tok.len() <= 10
            && clean_tok.contains('/')
            && let Some(parts_slash) = split_three_parts(clean_tok, '/')
            && (1..=2).contains(&parts_slash[0].len())
            && (1..=2).contains(&parts_slash[1].len())
            && matches!(parts_slash[2].len(), 2 | 4)
            && parts_slash
                .iter()
                .all(|p| p.bytes().all(|b| b.is_ascii_digit()))
            && let (Ok(a), Ok(b), Some(y)) = (
                parts_slash[0].parse::<u32>(),
                parts_slash[1].parse::<u32>(),
                expand_two_digit_year(parts_slash[2], min_year, max_year),
            )
        {
            let eu_ctx = dmy_default
                || (idx > 0
                    && matches!(
                        tokens[idx - 1].2.to_ascii_lowercase().as_str(),
                        "le" | "du" | "am" | "vom" | "el" | "publié" | "publie" | "par"
                    ));
            let iso = if a > 12 && (1..=12).contains(&b) {
                validate_ymd(y, b, a, min_year, max_year)
            } else if b > 12 && (1..=12).contains(&a) {
                validate_ymd(y, a, b, min_year, max_year)
            } else if (1..=12).contains(&a) && (1..=12).contains(&b) {
                if eu_ctx {
                    validate_ymd(y, b, a, min_year, max_year)
                } else {
                    validate_ymd(y, a, b, min_year, max_year)
                }
            } else {
                None
            };
            if let Some(iso) = iso {
                cands.push((6, ts, te, iso));
                pass3_hits += 1;
            }
        }
    }

    if cands.is_empty() {
        return Vec::new();
    }
    // Sort by priority asc, match span length desc, position asc; drop overlaps.
    cands.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| (b.2 - b.1).cmp(&(a.2 - a.1)))
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut chosen: Vec<(u8, usize, usize, String)> = Vec::new();
    for c in cands {
        if chosen.iter().any(|ch| !(c.2 <= ch.1 || c.1 >= ch.2)) {
            continue;
        }
        chosen.push(c);
    }
    chosen.sort_by_key(|c| c.1);
    let len = chosen.len();
    chosen
        .iter()
        .enumerate()
        .map(|(i, (_, s, e, iso))| {
            let prev_end = (i > 0).then(|| chosen[i - 1].2);
            let next_start = (i + 1 < len).then(|| chosen[i + 1].1);
            DateMention {
                iso: iso.clone(),
                raw_match: text[*s..*e].to_owned(),
                has_updated_cue: has_updated_cue_around(text, *s, *e, prev_end, next_start),
            }
        })
        .collect()
}

/// Parse a structured date attribute (`meta`, JSON-LD, `time[datetime]`, `abbr[title]`).
/// Valid ISO 8601 strings (and `YYYY-MM`) keep their clean spelling; RFC 2822,
/// localized strings, and Unix epochs normalize to `YYYY-MM-DD`.
#[cfg(test)]
pub(super) fn parse_structured_date(raw: &str) -> Option<String> {
    parse_structured_date_for_locale(raw, false)
}

fn parse_structured_date_for_locale(raw: &str, dmy_default: bool) -> Option<String> {
    let trimmed = normalize_whitespace_text(raw);
    if trimmed.is_empty() || is_strict_placeholder(&trimmed) {
        return None;
    }
    if let Some(iso) = validate_iso_prefix(&trimmed, MIN_STRUCTURED_YEAR, MAX_STRUCTURED_YEAR, true)
    {
        return Some(iso);
    }
    if looks_like_malformed_iso_timestamp(&trimmed) {
        return None;
    }
    if let Some(epoch) = parse_epoch(&trimmed) {
        return Some(epoch);
    }
    // RFC 2822 via chrono (e.g., `Tue, 03 Feb 2026 05:00:00 +0900`): preserve
    // the local calendar date on explicit offset timestamps rather than shifting
    // across UTC midnight.
    if trimmed.len() <= 80
        && let Ok(dt) = DateTime::parse_from_rfc2822(&trimmed)
    {
        let local = dt.date_naive();
        let y = local.year();
        if (MIN_STRUCTURED_YEAR..=MAX_STRUCTURED_YEAR).contains(&y) {
            return Some(local.format("%Y-%m-%d").to_string());
        }
    }
    extract_date_mentions_with_options(
        &trimmed,
        dmy_default,
        MIN_STRUCTURED_YEAR,
        MAX_STRUCTURED_YEAR,
    )
    .into_iter()
    .next()
    .map(|m| m.iso)
}

fn prefers_dmy_dates(lang: Option<&str>) -> bool {
    let Some(lang) = lang else {
        return false;
    };
    let mut parts = lang.split('-');
    let primary = parts.next().unwrap_or("");
    if primary.eq_ignore_ascii_case("en") {
        return parts.any(|sub| {
            sub.eq_ignore_ascii_case("GB")
                || sub.eq_ignore_ascii_case("AU")
                || sub.eq_ignore_ascii_case("NZ")
                || sub.eq_ignore_ascii_case("IE")
        });
    }
    matches!(
        primary.to_ascii_lowercase().as_str(),
        "fr" | "de" | "es" | "it" | "pt" | "nl"
    )
}

/// Last-resort fallback: extract bounded `/YYYY/MM/DD/` or `/YYYY-MM-DD/` from
/// `url.path()` only (never query params, fragments, or embedded numeric IDs).
fn extract_url_path_date(url: &Url) -> Option<String> {
    let path = url.path();
    let bounded = if path.len() > 512 {
        let mut end = 512;
        while end > 0 && !path.is_char_boundary(end) {
            end -= 1;
        }
        &path[..end]
    } else {
        path
    };
    let segs: Vec<&str> = bounded.split('/').filter(|s| !s.is_empty()).collect();
    // 1. `/YYYY/MM/DD/` path segments.
    for win in segs.windows(3) {
        let [ys, ms, ds] = [win[0], win[1], win[2]];
        if ys.len() == 4
            && ms.len() == 2
            && ds.len() == 2
            && ys.bytes().all(|b| b.is_ascii_digit())
            && ms.bytes().all(|b| b.is_ascii_digit())
            && ds.bytes().all(|b| b.is_ascii_digit())
            && let (Ok(y), Ok(m), Ok(d)) = (ys.parse::<i32>(), ms.parse::<u32>(), ds.parse::<u32>())
            && let Some(iso) = validate_ymd(y, m, d, MIN_TEXT_YEAR, MAX_TEXT_YEAR)
        {
            return Some(iso);
        }
    }
    // 2. Bounded `YYYY-MM-DD` within a path segment (`/` / `-` / `_` / `.` boundaries).
    for seg in segs {
        let b = seg.as_bytes();
        if b.len() < 10 {
            continue;
        }
        let mut i = 0usize;
        while i + 10 <= b.len() {
            let before_ok = i == 0 || matches!(b[i - 1], b'-' | b'_');
            let after_ok = i + 10 == b.len() || matches!(b[i + 10], b'-' | b'_' | b'.');
            if before_ok
                && after_ok
                && b[i..i + 4].iter().all(u8::is_ascii_digit)
                && b[i + 4] == b'-'
                && b[i + 5..i + 7].iter().all(u8::is_ascii_digit)
                && b[i + 7] == b'-'
                && b[i + 8..i + 10].iter().all(u8::is_ascii_digit)
                && let (Ok(y), Ok(m), Ok(d)) = (
                    seg[i..i + 4].parse::<i32>(),
                    seg[i + 5..i + 7].parse::<u32>(),
                    seg[i + 8..i + 10].parse::<u32>(),
                )
                && let Some(iso) = validate_ymd(y, m, d, MIN_TEXT_YEAR, MAX_TEXT_YEAR)
            {
                return Some(iso);
            }
            i += 1;
        }
    }
    None
}

fn strip_pagination_or_post_suffix(path: &str) -> &str {
    let mut cur = path.trim_end_matches('/');
    while let Some((head, tail)) = cur.rsplit_once('/') {
        let tail_lower = tail.to_ascii_lowercase();
        let is_paged_seg = tail_lower
            .strip_prefix("page-")
            .or_else(|| tail_lower.strip_prefix("post-"))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if is_paged_seg {
            cur = head;
            continue;
        }
        if !tail.is_empty()
            && tail.bytes().all(|b| b.is_ascii_digit())
            && let Some((head2, prev)) = head.rsplit_once('/')
            && (prev.eq_ignore_ascii_case("page") || prev.eq_ignore_ascii_case("p"))
        {
            cur = head2;
            continue;
        }
        break;
    }
    cur
}

/// Defuddle #295 guard: true when an `<a href>` points to a DIFFERENT page
/// (including any external host/origin or a different path on the same origin).
/// Only same-page links, pagination variants (`/page-2`, `/page/2`, `/post-123`),
/// same-origin author-profile links (`/author/...`), and fragment links are exempt.
fn is_linked_to_other_page_href(href: &str, page_url: Option<&Url>) -> bool {
    let Some(current) = page_url else {
        return false;
    };
    let href = href.trim();
    if href.is_empty() || href.starts_with('#') || href.starts_with("javascript:") {
        return false;
    }
    let Ok(target) = current.join(href) else {
        return false;
    };
    if target.origin() != current.origin() {
        return true;
    }
    let target_norm = strip_pagination_or_post_suffix(target.path());
    let current_norm = strip_pagination_or_post_suffix(current.path());
    if target_norm == current_norm {
        return false;
    }
    // Same-origin author/profile links in article headers sometimes wrap both author name and `<time>`.
    let target_path_lower = target.path().to_ascii_lowercase();
    !looks_like_author_profile_href(&target_path_lower)
}

fn is_linked_to_other_page(el: ElementRef<'_>, page_url: Option<&Url>) -> bool {
    let Some(current) = page_url else {
        return false;
    };
    let Some(anchor) = el
        .ancestors()
        .filter_map(ElementRef::wrap)
        .find(|n| n.value().name() == "a" && n.value().attribute("href").is_some())
    else {
        return false;
    };
    is_linked_to_other_page_href(
        anchor.value().attribute("href").unwrap_or(""),
        Some(current),
    )
}

fn time_is_modified_marker(el: ElementRef<'_>) -> bool {
    let v = el.value();
    if v.attribute("itemprop")
        .is_some_and(|ip| attr_matches_key(ip, "dateModified"))
    {
        return true;
    }
    if v.class_names().any(|c| {
        let cl = c.to_ascii_lowercase();
        cl.contains("updated") || cl.contains("modified") || cl == "lastmod"
    }) {
        return true;
    }
    // Check immediate parent's bounded text prefix before this `<time>`.
    if let Some(parent) = el.parent().and_then(ElementRef::wrap) {
        let mut before = String::new();
        for child in parent.children() {
            if child.id() == el.id() {
                break;
            }
            if let Node::Text(t) = child.value() {
                before.push_str(t);
            } else if let Some(cel) = ElementRef::wrap(child) {
                match visible_text_bounded(cel, 80) {
                    Some(txt) => before.push_str(&txt),
                    None => return false,
                }
            }
            if before.len() > 80 {
                return false;
            }
        }
        let lower = before.trim().to_ascii_lowercase();
        if !lower.is_empty()
            && lower.len() <= 64
            && ["updated", "modified", "edited", "revised", "更新", "修改"]
                .iter()
                .any(|kw| lower.contains(kw))
            && !["published", "posted", "created", "发布", "发表"]
                .iter()
                .any(|kw| lower.contains(kw))
        {
            return true;
        }
    }
    false
}

fn inspect_landmark_time_el(
    el: ElementRef<'_>,
    source_url: Option<&Url>,
    dmy_default: bool,
    published: &mut Option<String>,
    modified: &mut Option<String>,
) {
    if in_excluded_date_zone(el) || is_linked_to_other_page(el, source_url) {
        return;
    }
    let parsed = el
        .value()
        .attribute("datetime")
        .and_then(|v| parse_structured_date_for_locale(v, dmy_default))
        .or_else(|| {
            let text = visible_text_bounded(el, 64)?;
            parse_structured_date_for_locale(&text, dmy_default)
        });
    let Some(date) = parsed else {
        return;
    };
    if time_is_modified_marker(el) {
        if modified.is_none() {
            *modified = Some(date);
        }
    } else if published.is_none() {
        *published = Some(date);
    }
}

fn landmark_time_dates(
    landmarks: &Landmarks<'_>,
    source_url: Option<&Url>,
    dmy_default: bool,
) -> (Option<String>, Option<String>) {
    let mut published = None;
    let mut modified = None;
    let mut after_pub_budget = 4usize;

    for &time_el in &landmarks.times {
        let had_pub = published.is_some();
        inspect_landmark_time_el(
            time_el,
            source_url,
            dmy_default,
            &mut published,
            &mut modified,
        );
        if published.is_some() && modified.is_some() {
            break;
        }
        if had_pub {
            after_pub_budget = after_pub_budget.saturating_sub(1);
            if after_pub_budget == 0 {
                break;
            }
        }
    }
    (published, modified)
}

fn has_deadline_or_event_cue(text: &str) -> bool {
    let lower = text.to_lowercase();
    for cjk in [
        "截止",
        "截至",
        "到期",
        "报名时间",
        "活动时间",
        "开始时间",
        "结束时间",
    ] {
        if lower.contains(cjk) {
            return true;
        }
    }
    for phrase in [
        "register by",
        "apply by",
        "submit by",
        "valid until",
        "valid through",
        "effective from",
        "effective date",
    ] {
        if lower.contains(phrase) {
            return true;
        }
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "close"
                    | "closes"
                    | "closed"
                    | "closing"
                    | "deadline"
                    | "deadlines"
                    | "due"
                    | "start"
                    | "starts"
                    | "starting"
                    | "end"
                    | "ends"
                    | "ending"
                    | "until"
                    | "through"
                    | "thru"
                    | "expire"
                    | "expires"
                    | "expired"
                    | "expiration"
                    | "expiring"
                    | "event"
                    | "events"
                    | "scheduled"
                    | "upcoming"
                    | "begins"
                    | "opens"
            )
        })
}

fn has_explicit_pub_or_update_cue(text: &str) -> bool {
    let lower = text.to_lowercase();
    for cjk in [
        "发布", "发表", "更新", "修改", "公開", "投稿", "作成", "日付",
    ] {
        if lower.contains(cjk) {
            return true;
        }
    }
    for phrase in [
        "post time",
        "mis à jour",
        "mise à jour",
        "mis a jour",
        "last modified",
        "last updated",
    ] {
        if lower.contains(phrase) {
            return true;
        }
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "published"
                    | "republished"
                    | "posted"
                    | "updated"
                    | "modified"
                    | "edited"
                    | "revised"
                    | "created"
                    | "written"
                    | "date"
                    | "dated"
                    | "publié"
                    | "publie"
                    | "veröffentlicht"
                    | "aktualisiert"
                    | "publicado"
                    | "actualizado"
            )
        })
}

fn non_date_residue_words(text: &str, mentions: &[DateMention]) -> usize {
    let mut rem = text.to_owned();
    for m in mentions {
        if let Some(pos) = rem.find(&m.raw_match) {
            rem.replace_range(pos..pos + m.raw_match.len(), " ");
        }
    }
    let mut words = 0usize;
    for tok in rem.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '·' | '•' | '|' | '-' | '–' | '—' | ',' | '.' | '/' | ':' | '(' | ')'
            )
    }) {
        if tok.is_empty() {
            continue;
        }
        let tl = tok.to_ascii_lowercase();
        // Ignore weekday names, clock times, timezone abbreviations, and reading-time labels.
        if matches!(
            tl.as_str(),
            "mon"
                | "monday"
                | "tue"
                | "tues"
                | "tuesday"
                | "wed"
                | "wednesday"
                | "thu"
                | "thur"
                | "thurs"
                | "thursday"
                | "fri"
                | "friday"
                | "sat"
                | "saturday"
                | "sun"
                | "sunday"
                | "am"
                | "pm"
                | "utc"
                | "gmt"
                | "est"
                | "edt"
                | "pst"
                | "pdt"
                | "cst"
                | "cdt"
                | "cet"
                | "cest"
                | "bst"
                | "at"
                | "on"
                | "min"
                | "mins"
                | "minute"
                | "minutes"
                | "read"
                | "reading"
                | "time"
        ) || tok.bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        words += cjk_aware_units(tok).max(1);
    }
    words
}

fn is_prose_sentence_without_date_cue(text: &str, mentions: &[DateMention]) -> bool {
    let trimmed = text.trim();
    trimmed.ends_with(['.', '!', '?', '。', '！', '？'])
        && !has_explicit_pub_or_update_cue(trimmed)
        && non_date_residue_words(trimmed, mentions) >= 3
}

/// Require positive metadata evidence for `h1`-adjacent text so arbitrary prose
/// sentences (like `<p>Applications close on July 8, 2025.</p>`) are never
/// promoted to `published`.
fn is_plausible_h1_date_text(text: &str, mentions: &[DateMention], is_time_el: bool) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || has_deadline_or_event_cue(trimmed) {
        return false;
    }
    let residue = non_date_residue_words(trimmed, mentions);
    let ends_sentence = trimmed.ends_with(['.', '!', '?', '。', '！', '？']);

    // 1. Standalone date (or date + weekday/time/reading-time).
    if residue == 0 || (residue <= 1 && !ends_sentence) {
        return true;
    }

    // 2. Semantic `<time>` element with concise text.
    if is_time_el && residue <= 3 && !ends_sentence {
        return true;
    }

    // 3. Explicit publication/update cue (still rejecting long narrative sentences).
    if has_explicit_pub_or_update_cue(trimmed) {
        return !ends_sentence || residue <= 8;
    }

    // 4. Explicit byline or separator-delimited metadata strip (`By Jane Doe · March 15, 2025`).
    if !ends_sentence {
        let starts_byline = starts_with_ignore_ascii_case(trimmed, "by ").is_some()
            || starts_with_ignore_ascii_case(trimmed, "written by ").is_some()
            || starts_with_ignore_ascii_case(trimmed, "posted by ").is_some()
            || trimmed.starts_with("作者")
            || trimmed.starts_with("文/")
            || trimmed.starts_with("文／");
        if starts_byline && residue <= 8 {
            return true;
        }
        let has_meta_sep = trimmed.contains(" · ")
            || trimmed.contains(" • ")
            || trimmed.contains(" | ")
            || trimmed.contains(" — ")
            || trimmed.contains(" – ")
            || trimmed.contains(" / ");
        if has_meta_sep && residue <= 6 {
            return true;
        }
    }

    false
}

struct H1DateState<'a> {
    source_url: Option<&'a Url>,
    dmy_default: bool,
    need_pub: bool,
    need_mod: bool,
    published: Option<String>,
    modified: Option<String>,
}

impl H1DateState<'_> {
    fn is_done(&self) -> bool {
        (!self.need_pub || self.published.is_some()) && (!self.need_mod || self.modified.is_some())
    }

    fn record_mentions(&mut self, mentions: Vec<DateMention>) {
        for mention in mentions {
            if mention.has_updated_cue {
                if self.need_mod && self.modified.is_none() {
                    self.modified = Some(mention.iso);
                }
            } else if self.need_pub && self.published.is_none() {
                self.published = Some(mention.iso);
            }
        }
    }
}

fn scan_h1_sibling_dates(el: ElementRef<'_>, children_only: bool, state: &mut H1DateState<'_>) {
    if is_large_structural_sibling(el)
        || in_excluded_date_zone(el)
        || is_linked_to_other_page(el, state.source_url)
    {
        return;
    }
    // O(1) bailout on large body containers right after `<h1>`, or pure-ASCII
    // siblings containing zero digits (cannot hold any date expression).
    let Some(full_text) = visible_text_bounded(el, 320) else {
        return;
    };
    if full_text.is_ascii() && !full_text.bytes().any(|b| b.is_ascii_digit()) {
        return;
    }
    let mut visited = 0usize;
    for child in el.descendants().filter_map(ElementRef::wrap) {
        visited += 1;
        if visited > 24 {
            break;
        }
        if !matches!(child.value().name(), "p" | "time" | "span" | "em" | "li")
            || is_hidden(child)
            || is_linked_to_other_page(child, state.source_url)
        {
            continue;
        }
        let Some(text) = visible_text_bounded(child, 200) else {
            continue;
        };
        if text.chars().count() > 200 {
            continue;
        }
        let mentions = extract_date_mentions_with_options(
            &text,
            state.dmy_default,
            MIN_TEXT_YEAR,
            MAX_TEXT_YEAR,
        );
        if mentions.is_empty()
            || !is_plausible_h1_date_text(&text, &mentions, child.value().name() == "time")
        {
            continue;
        }
        state.record_mentions(mentions);
    }
    if !children_only && !state.is_done() && full_text.chars().count() <= 300 {
        let mentions = extract_date_mentions_with_options(
            &full_text,
            state.dmy_default,
            MIN_TEXT_YEAR,
            MAX_TEXT_YEAR,
        );
        if !mentions.is_empty()
            && is_plausible_h1_date_text(&full_text, &mentions, el.value().name() == "time")
        {
            state.record_mentions(mentions);
        }
    }
}

fn h1_adjacent_dates(
    landmarks: &Landmarks<'_>,
    source_url: Option<&Url>,
    dmy_default: bool,
    need_pub: bool,
    need_mod: bool,
) -> (Option<String>, Option<String>) {
    let Some(h1) = landmarks.heading.filter(|el| !is_hidden(*el)) else {
        return (None, None);
    };
    let mut state = H1DateState {
        source_url,
        dmy_default,
        need_pub,
        need_mod,
        published: None,
        modified: None,
    };

    for next in h1.next_siblings().filter_map(ElementRef::wrap).take(3) {
        scan_h1_sibling_dates(next, false, &mut state);
        if state.is_done() {
            break;
        }
    }
    if !state.is_done() {
        for prev in h1.prev_siblings().filter_map(ElementRef::wrap).take(3) {
            scan_h1_sibling_dates(prev, true, &mut state);
            if state.is_done() {
                break;
            }
        }
    }
    (state.published, state.modified)
}

// ---------------------------------------------------------------------------
// BCP-47 language & description extraction
// ---------------------------------------------------------------------------

/// Map deprecated ISO 639-1 and common ISO 639-2 codes to canonical BCP-47
/// primary language subtags (IANA Language Subtag Registry preferred values).
fn canonicalize_primary_lang(code: &str) -> &str {
    match code {
        "iw" => "he",
        "in" => "id",
        "ji" => "yi",
        "jw" => "jv",
        "mo" => "ro",
        "eng" => "en",
        "zho" | "chi" => "zh",
        "jpn" => "ja",
        "kor" => "ko",
        "fra" | "fre" => "fr",
        "deu" | "ger" => "de",
        "spa" => "es",
        "ita" => "it",
        "por" => "pt",
        "nld" | "dut" => "nl",
        "rus" => "ru",
        "ara" => "ar",
        "hin" => "hi",
        "heb" => "he",
        "ind" => "id",
        "pol" => "pl",
        "tur" => "tr",
        "vie" => "vi",
        "tha" => "th",
        "swe" => "sv",
        "nor" => "no",
        "dan" => "da",
        "fin" => "fi",
        "ces" | "cze" => "cs",
        "ell" | "gre" => "el",
        "ukr" => "uk",
        other => other,
    }
}

/// Strictly validate and normalize a BCP-47 language tag (RFC 5646) to
/// canonical casing (`en_US` -> `en-US`, `zh_hans_cn` -> `zh-Hans-CN`,
/// `eng` -> `en`, `iw` -> `he`, `x-private` -> `x-private`). Rejects empty
/// subtags (`en--US`), dangling singletons (`en-x`, `en-u`), duplicates, and
/// placeholders.
pub(super) fn normalize_lang_code(raw: &str) -> Option<String> {
    let first = raw.split([',', ';']).next()?.trim();
    if first.is_empty() || first.len() > 64 || is_strict_placeholder(first) {
        return None;
    }
    let parts: Vec<&str> = first.split(['-', '_']).collect();
    if parts.is_empty()
        || parts
            .iter()
            .any(|p| p.is_empty() || p.len() > 8 || !p.bytes().all(|b| b.is_ascii_alphanumeric()))
    {
        return None;
    }

    let mut normalized = Vec::with_capacity(parts.len());

    // Standalone private-use tag: `x` 1*("-" 1*8alphanum)
    if parts[0].eq_ignore_ascii_case("x") {
        if parts.len() < 2 {
            return None;
        }
        for sub in &parts {
            normalized.push(sub.to_ascii_lowercase());
        }
        return Some(normalized.join("-"));
    }

    // Primary language subtag: 2..=3 ASCII letters (ISO 639-1/2/3), canonicalized.
    let primary = parts[0];
    if !(2..=3).contains(&primary.len()) || !primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let primary_lower = primary.to_ascii_lowercase();
    normalized.push(canonicalize_primary_lang(&primary_lower).to_owned());

    let mut i = 1usize;

    // Optional extlang subtags: up to 3 subtags of 3 ASCII letters (only when primary is 2..=3).
    let mut extlang_count = 0usize;
    while i < parts.len()
        && extlang_count < 3
        && parts[i].len() == 3
        && parts[i].bytes().all(|b| b.is_ascii_alphabetic())
    {
        normalized.push(parts[i].to_ascii_lowercase());
        i += 1;
        extlang_count += 1;
    }

    // Optional script subtag: 4 ASCII letters -> Titlecase.
    if i < parts.len() && parts[i].len() == 4 && parts[i].bytes().all(|b| b.is_ascii_alphabetic()) {
        let mut chars = parts[i].chars();
        let mut title = String::with_capacity(4);
        if let Some(c) = chars.next() {
            title.push(c.to_ascii_uppercase());
        }
        for c in chars {
            title.push(c.to_ascii_lowercase());
        }
        normalized.push(title);
        i += 1;
    }

    // Optional region subtag: 2 ASCII letters (UPPERCASE) or 3 ASCII digits.
    if i < parts.len()
        && ((parts[i].len() == 2 && parts[i].bytes().all(|b| b.is_ascii_alphabetic()))
            || (parts[i].len() == 3 && parts[i].bytes().all(|b| b.is_ascii_digit())))
    {
        normalized.push(parts[i].to_ascii_uppercase());
        i += 1;
    }

    // Zero or more variant subtags: 5..=8 alnum or (digit + 3 alnum), no duplicates.
    let mut seen_variants: HashSet<String> = HashSet::new();
    while i < parts.len() {
        let sub = parts[i];
        let is_variant =
            (5..=8).contains(&sub.len()) || (sub.len() == 4 && sub.as_bytes()[0].is_ascii_digit());
        if !is_variant {
            break;
        }
        let lower = sub.to_ascii_lowercase();
        if !seen_variants.insert(lower.clone()) {
            return None;
        }
        normalized.push(lower);
        i += 1;
    }

    // Zero or more extension subtags: singleton (non-'x') 1*("-" 2*8alphanum).
    let mut seen_singletons: HashSet<u8> = HashSet::new();
    while i < parts.len() {
        let sub = parts[i];
        if sub.len() != 1 || sub.eq_ignore_ascii_case("x") {
            break;
        }
        let singleton = sub.as_bytes()[0].to_ascii_lowercase();
        if !seen_singletons.insert(singleton) {
            return None;
        }
        normalized.push((singleton as char).to_string());
        i += 1;
        let mut ext_subs = 0usize;
        while i < parts.len() && (2..=8).contains(&parts[i].len()) {
            normalized.push(parts[i].to_ascii_lowercase());
            i += 1;
            ext_subs += 1;
        }
        if ext_subs == 0 {
            return None;
        }
    }

    // Optional private-use suffix: "x" 1*("-" 1*8alphanum).
    if i < parts.len() && parts[i].eq_ignore_ascii_case("x") {
        normalized.push("x".to_owned());
        i += 1;
        if i >= parts.len() {
            return None;
        }
        while i < parts.len() {
            normalized.push(parts[i].to_ascii_lowercase());
            i += 1;
        }
    }

    if i != parts.len() {
        return None;
    }

    Some(normalized.join("-"))
}

fn rss_alternate_site(landmarks: &Landmarks<'_>, page_title: Option<&str>) -> Option<String> {
    for &el in &landmarks.assets {
        let v = el.value();
        if v.name() != "link" {
            continue;
        }
        let Some(rel) = v.attribute("rel") else {
            continue;
        };
        if !attr_matches_key(rel, "alternate") {
            continue;
        }
        let Some(kind) = v.attribute("type") else {
            continue;
        };
        let mime = kind.split(';').next().unwrap_or("").trim();
        if !mime.eq_ignore_ascii_case("application/rss+xml")
            && !mime.eq_ignore_ascii_case("application/atom+xml")
        {
            continue;
        }
        let Some(raw_title) = v.attribute("title") else {
            continue;
        };
        let cleaned = normalize_whitespace_text(raw_title);
        if cleaned.is_empty()
            || cleaned.chars().count() < 2
            || cleaned.chars().count() > 60
            || cjk_aware_units(&cleaned) > 8
            || is_strict_placeholder(&cleaned)
            || web_address(&cleaned)
        {
            continue;
        }
        if page_title.is_some_and(|pt| pt.eq_ignore_ascii_case(&cleaned)) {
            continue;
        }
        let has_feed_noise = cleaned.contains('»')
            || cleaned
                .to_ascii_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| {
                    matches!(
                        tok,
                        "rss" | "atom" | "feed" | "feeds" | "comment" | "comments" | "syndication"
                    )
                });
        if has_feed_noise {
            continue;
        }
        return Some(cleaned);
    }
    None
}

fn html_element_lang(document: &Html) -> Option<String> {
    let root = document.root_element();
    let html_el = if root.value().name() == "html" {
        Some(root)
    } else {
        root.child_elements().find(|el| el.value().name() == "html")
    }?;
    html_el
        .value()
        .attribute("lang")
        .or_else(|| html_el.value().attribute("xml:lang"))
        .or_else(|| {
            // Namespaced `xml:lang` parsed under XHTML/XML namespace.
            html_el
                .value()
                .attrs
                .iter()
                .find(|(k, _)| &*k.local == "lang" && k.prefix.as_deref() == Some("xml"))
                .map(|(_, v)| &**v)
        })
        .and_then(normalize_lang_code)
}

pub(super) fn document_language(document: &Html, metas: &[ElementRef<'_>]) -> Option<String> {
    html_element_lang(document)
        .or_else(|| {
            meta_http_equiv(metas, "content-language").and_then(|v| normalize_lang_code(&v))
        })
        .or_else(|| {
            meta(metas, &["content-language", "og:locale"]).and_then(|v| normalize_lang_code(&v))
        })
}

fn page_description(landmarks: &Landmarks<'_>, jsonld: &JsonLd) -> Option<String> {
    meta(
        &landmarks.metas,
        &[
            "description",
            "og:description",
            "twitter:description",
            "dc.description",
            "dc:description",
            "dcterms.description",
            "sailthru.description",
        ],
    )
    .or_else(|| jsonld.description())
}

// ---------------------------------------------------------------------------
// Top-level orchestrator
// ---------------------------------------------------------------------------

pub(super) fn extract(
    document: &Html,
    landmarks: &Landmarks<'_>,
    source_url: Option<&Url>,
    is_substack: bool,
) -> PageMetadata {
    let jsonld = JsonLd::parse(&landmarks.scripts);

    let effective_url = source_url.cloned().or_else(|| {
        landmarks
            .canonical
            .and_then(|node| node.value().attribute("href"))
            .and_then(|href| Url::parse(href.trim()).ok())
            .or_else(|| {
                meta(&landmarks.metas, &["og:url", "twitter:url"])
                    .and_then(|u| Url::parse(u.trim()).ok())
            })
    });

    // Resolve document language early for locale-aware DD/MM/YYYY disambiguation.
    let doc_lang = document_language(document, &landmarks.metas);
    let dmy_default = prefers_dmy_dates(doc_lang.as_deref());
    let language = doc_lang.or_else(|| jsonld.in_language());

    // 1. Resolve structured `site` BEFORE `page_author` / `page_title`.
    let structured_site = meta(&landmarks.metas, &["og:site_name", "application-name"])
        .filter(|s| !is_strict_placeholder(s))
        .or_else(|| jsonld.publisher_name())
        .or_else(|| is_substack.then(|| "Substack".to_owned()));
    let site_norm = structured_site.as_deref().map(|s| s.trim().to_lowercase());
    let domain_norm = domain_label(effective_url.as_ref());

    // 2. Structured-only pass (meta + JSON-LD + pre-collected `landmarks.times`): ZERO full-DOM walks.
    let mut author = structured_author(
        landmarks,
        &jsonld,
        domain_norm.as_deref(),
        site_norm.as_deref(),
    );
    let mut published = meta(&landmarks.metas, META_PUBLISHED_KEYS)
        .and_then(|v| parse_structured_date_for_locale(&v, dmy_default))
        .or_else(|| jsonld.date_published(dmy_default));
    let mut modified = meta(&landmarks.metas, META_MODIFIED_KEYS)
        .and_then(|v| parse_structured_date_for_locale(&v, dmy_default))
        .or_else(|| {
            meta_http_equiv(&landmarks.metas, "last-modified")
                .and_then(|v| parse_structured_date_for_locale(&v, dmy_default))
        })
        .or_else(|| jsonld.date_modified(dmy_default));

    let mut time_pub: Option<String> = None;
    let mut time_mod: Option<String> = None;
    if (published.is_none() || modified.is_none()) && !landmarks.times.is_empty() {
        let (tp, tm) = landmark_time_dates(landmarks, effective_url.as_ref(), dmy_default);
        time_pub = tp;
        time_mod = tm;
    }

    // 3. Single pruned pre-order DFS over `<body>` ONLY when `author`, `published`,
    //    or `modified` (when the document actually contains a modified-date DOM hint)
    //    still needs DOM fallback.
    let need_dom_author = author.is_none();
    let need_dom_pub = published.is_none() && time_pub.is_none();
    let need_dom_mod = modified.is_none() && time_mod.is_none();
    if need_dom_author || need_dom_pub || (need_dom_mod && landmarks.has_dom_date_modified_hint) {
        let scan = DomFallbackScan::run(
            document,
            need_dom_author,
            published.is_none(),
            need_dom_mod,
            effective_url.as_ref(),
            dmy_default,
        );
        if need_dom_author {
            author = scan.resolve_author(landmarks, domain_norm.as_deref(), site_norm.as_deref());
        }
        if published.is_none() {
            published = if scan.microdata_pub_in_forum {
                time_pub
                    .take()
                    .or(scan.microdata_published)
                    .or(scan.text_time_published)
                    .or(scan.class_date_published)
            } else {
                scan.microdata_published
                    .or(time_pub.take())
                    .or(scan.text_time_published)
                    .or(scan.class_date_published)
            };
        }
        if modified.is_none() {
            modified = scan
                .microdata_modified
                .or(time_mod.take())
                .or(scan.text_time_modified)
                .or(scan.class_date_modified);
        }
    } else {
        if published.is_none() {
            published = time_pub;
        }
        if modified.is_none() {
            modified = time_mod;
        }
    }

    // Bounded `h1`-adjacent date scan if `published` or `modified` is still unresolved.
    if published.is_none() || modified.is_none() {
        let (h1_pub, h1_mod) = h1_adjacent_dates(
            landmarks,
            effective_url.as_ref(),
            dmy_default,
            published.is_none(),
            modified.is_none(),
        );
        if published.is_none() {
            published = h1_pub;
        }
        if modified.is_none() {
            modified = h1_mod;
        }
    }

    // Last-resort URL path date fallback (`/YYYY/MM/DD/` or `/YYYY-MM-DD/`).
    if published.is_none()
        && let Some(url) = effective_url.as_ref()
    {
        published = extract_url_path_date(url);
    }

    // 4. Resolve `title` with 3-tier site-suffix & heading-prefix stripping on structured `site`.
    let (title, title_suffix_site) = page_title(
        landmarks,
        &jsonld,
        structured_site.as_deref(),
        author.as_deref(),
        effective_url.as_ref(),
    );

    // 5. Fallback `site` (after `page_title` finishes on structured `site`):
    //    stripped `<title>` site suffix or RSS/Atom `<link rel="alternate" title="...">`.
    //    Never copy `author` into `site`; keep bare domain in `metadata["domain"]`.
    let site = structured_site
        .or(title_suffix_site)
        .or_else(|| rss_alternate_site(landmarks, title.as_deref()));

    // 6. Resolve `description`.
    let description = page_description(landmarks, &jsonld);

    PageMetadata {
        title,
        author,
        site,
        published,
        modified,
        description,
        language,
        jsonld_documents: jsonld.documents,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::html::extract_html;

    // -----------------------------------------------------------------------
    // 1. Relaxed JSON-LD & HTML entity unescaping (incl. 005-unescape-html-entities)
    // -----------------------------------------------------------------------

    #[test]
    fn unescape_html_entities_matches_readability_005_fixture() {
        let html = r#"<!DOCTYPE html><html><head>
            <meta property="dc:description og:description" content="&amp;#xg; &amp;#x1F62D; &amp;#128557; &amp;#xFFFFFFFF; &amp;#x0;"/>
        </head><body><p>Test</p></body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(
            doc.metadata["description"],
            "&#xg; \u{1F62D} \u{1F62D} \u{FFFD} \u{FFFD}"
        );
    }

    #[test]
    fn relaxed_jsonld_handles_controls_comments_cdata_trailing_commas_entities_and_cross_block_ids()
    {
        let html = r#"<!DOCTYPE html><html><head>
            <script type="application/ld+json; charset=utf-8">
            <!--
            {
              "@context": "https://www.schema.org",
              "@type": ["https://www.schema.org/NewsArticle", "Article"],
              "headline": "Line one
with raw newline &amp; &quot;quotes&quot;",
              "author": {"@id": "https://example.test/#author-1"},
              "datePublished": "2025-04-10",
              "dateModified": "2025-04-12",
              "inLanguage": "en_US",
              "description": "Schema summary &mdash; clean.",
            }
            -->
            </script>
            <script type="application/ld+json">
            <![CDATA[
            {
              "@graph": [
                {
                  "@id": "https://example.test/#author-1",
                  "@type": "http://www.schema.org/Person",
                  "givenName": "Grace",
                  "familyName": "Hopper",
                }
              ]
            }
            ]]>
            </script>
        </head><body><main><p>Article body text.</p></main></body></html>"#;
        let doc = extract_html(html, Some("https://example.test/post")).unwrap();
        assert_eq!(
            doc.metadata["title"],
            "Line one with raw newline & \"quotes\""
        );
        assert_eq!(doc.metadata["author"], "Grace Hopper");
        assert_eq!(doc.metadata["published"], "2025-04-10");
        assert_eq!(doc.metadata["modified"], "2025-04-12");
        assert_eq!(doc.metadata["language"], "en-US");
        assert_eq!(doc.metadata["description"], "Schema summary — clean.");
    }

    #[test]
    fn relaxed_jsonld_decodes_entity_encoded_json_and_creator_field() {
        let html = r#"<!DOCTYPE html><html><head>
            <script type="application/ld+json">
            {&quot;@type&quot;:&quot;BlogPosting&quot;,&quot;headline&quot;:&quot;Encoded JSON&quot;,&quot;creator&quot;:{&quot;@type&quot;:&quot;Person&quot;,&quot;name&quot;:&quot;Linus Torvalds&quot;},&quot;dateCreated&quot;:&quot;2024-06-01&quot;}
            </script>
        </head><body><p>Body</p></body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(doc.metadata["title"], "Encoded JSON");
        assert_eq!(doc.metadata["author"], "Linus Torvalds");
        assert_eq!(doc.metadata["published"], "2024-06-01");
    }

    #[test]
    fn trailing_comma_stripper_preserves_commas_inside_json_strings() {
        let raw = r#"{"headline": "Keep [, ] and {, } intact", "author": "Ada",}"#;
        let parsed = parse_json_relaxed(raw).unwrap();
        assert_eq!(parsed["headline"], "Keep [, ] and {, } intact");
        assert_eq!(parsed["author"], "Ada");
    }

    // -----------------------------------------------------------------------
    // 2. Metadata hygiene (placeholders & site identifiers)
    // -----------------------------------------------------------------------

    #[test]
    fn placeholder_values_are_rejected_across_all_fields() {
        assert!(is_placeholder_value("{{title}}"));
        assert!(is_placeholder_value("{{ author.name }}"));
        assert!(is_placeholder_value("#a.b"));
        assert!(is_placeholder_value("#author.fullName}"));
        assert!(is_placeholder_value("#author.fullName"));
        assert!(is_placeholder_value(". ."));
        assert!(is_placeholder_value("---"));
        assert!(is_placeholder_value("___"));
        assert!(is_placeholder_value("${site.name}"));
        assert!(is_placeholder_value("{title}"));
        // Real hashtag and code titles are preserved.
        assert!(!is_placeholder_value("#TidyTuesday week 12"));
        assert!(!is_placeholder_value("Understanding {} in Rust"));

        let html = r##"<!DOCTYPE html><html><head>
            <title>{{page.title}}</title>
            <meta property="og:title" content="Actual Article Title">
            <meta name="author" content="#author.fullName}">
            <meta name="dc.creator" content="Turing, Alan">
            <meta property="og:site_name" content=". .">
            <meta name="description" content="---">
            <meta property="og:description" content="Real description.">
        </head><body><p>Body text.</p></body></html>"##;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(doc.metadata["title"], "Actual Article Title");
        assert_eq!(doc.metadata["author"], "Alan Turing");
        assert!(!doc.metadata.contains_key("site"));
        assert_eq!(doc.metadata["description"], "Real description.");
    }

    #[test]
    fn brand_only_og_title_is_skipped_in_favor_of_real_title_or_h1() {
        let html = r#"<!DOCTYPE html><html><head>
            <meta property="og:site_name" content="Example">
            <meta property="og:title" content="Example">
            <title>Example</title>
        </head><body><main><h1>How Compilers Optimize Loops</h1><p>Body text here.</p></main></body></html>"#;
        let doc = extract_html(html, Some("https://example.com/posts/loops")).unwrap();
        assert_eq!(doc.metadata["title"], "How Compilers Optimize Loops");
    }

    // -----------------------------------------------------------------------
    // 3. 3-tier site-suffix stripping (Latin + CJK + docs + breadcrumbs)
    // -----------------------------------------------------------------------

    #[test]
    fn title_three_tier_stripping_handles_mdn_python_postgres_cjk_and_subtitles() {
        // Tier 1: fuzzy site name + breadcrumb stripping (MDN).
        let mdn = r#"<html><head>
            <meta property="og:site_name" content="MDN Web Docs">
            <title>CORS - HTTP | MDN</title>
        </head><body><h1>CORS</h1><p>Body</p></body></html>"#;
        assert_eq!(extract_html(mdn, None).unwrap().metadata["title"], "CORS");

        // Tier 1: JSON-LD publisher resolves BEFORE page_title and strips suffix case-insensitively.
        let pub_html = r#"<html><head>
            <title>Memory Safety Explained - The Acme Engineering Blog</title>
            <script type="application/ld+json">{"@type":"Article","publisher":{"@type":"Organization","name":"Acme"}}</script>
        </head><body><p>Body</p></body></html>"#;
        assert_eq!(
            extract_html(pub_html, None).unwrap().metadata["title"],
            "Memory Safety Explained"
        );

        // Tier 1b: versioned doc suffix without og:site_name.
        let py = r#"<html><head>
            <title>3. An Informal Introduction to Python — Python 3.13.2 documentation</title>
        </head><body><h1>3. An Informal Introduction to Python</h1><p>Body</p></body></html>"#;
        assert_eq!(
            extract_html(py, None).unwrap().metadata["title"],
            "3. An Informal Introduction to Python"
        );

        // Tier 2: CJK strong separators (`｜` and `|`), never broken by ASCII word count!
        let cjk = r#"<html><head>
            <title>深入理解Rust异步编程模型｜少数派</title>
        </head><body><p>正文内容。</p></body></html>"#;
        assert_eq!(
            extract_html(cjk, None).unwrap().metadata["title"],
            "深入理解Rust异步编程模型"
        );

        // Tier 2 guard: NOT_SITE_SUBTITLE prevents stripping "Part 2" / "Guide" / "Overview" / CJK chapters.
        assert_eq!(
            clean_title("Building a Database | Part 2", None).as_deref(),
            Some("Building a Database | Part 2")
        );
        assert_eq!(
            clean_title("Kubernetes Networking | Overview", None).as_deref(),
            Some("Kubernetes Networking | Overview")
        );
        assert_eq!(
            clean_title("深入理解编译原理｜第二章", None).as_deref(),
            Some("深入理解编译原理｜第二章")
        );

        // Tier 3: Dash brand token stripped, lowercase subtitle preserved, CJK subtitle preserved.
        assert_eq!(
            clean_title("Zero-Copy Parsing in Modern Rust — Cloudflare", None).as_deref(),
            Some("Zero-Copy Parsing in Modern Rust")
        );
        assert_eq!(
            clean_title("深入理解 Rust — 内存安全与并发模型", None).as_deref(),
            Some("深入理解 Rust — 内存安全与并发模型")
        );
        assert_eq!(
            clean_title("深入理解 Rust — 掘金技术社区", None).as_deref(),
            Some("深入理解 Rust")
        );

        // H1 prefix match works across dash separators when right side is brand-like,
        // while keeping lowercase subtitles intact.
        let pg = r#"<html><head><title>SELECT — PostgreSQL 17 Documentation</title></head><body><h1>SELECT</h1><p>Body</p></body></html>"#;
        assert_eq!(extract_html(pg, None).unwrap().metadata["title"], "SELECT");
    }

    // -----------------------------------------------------------------------
    // 4. Author extraction & uncredited-page false-positive protection
    // -----------------------------------------------------------------------

    #[test]
    fn author_extraction_covers_academic_meta_dom_rel_microdata_byline_and_cleaning() {
        // citation_author with "Last, First" inversion and multiple authors.
        let paper = r#"<html><head>
            <meta name="citation_author" content="Vaswani, Ashish">
            <meta name="citation_author" content="Shazeer, Noam">
        </head><body><p>Attention.</p></body></html>"#;
        assert_eq!(
            extract_html(paper, None).unwrap().metadata["author"],
            "Ashish Vaswani, Noam Shazeer"
        );

        // parsely-author / sailthru.author / byl with clean_author_string ("By ", URL, " and ").
        let blog = r#"<html><head>
            <meta name="byl" content="By Alice Smith (https://example.test/alice) and Bob Jones">
        </head><body><p>Body.</p></body></html>"#;
        assert_eq!(
            extract_html(blog, None).unwrap().metadata["author"],
            "Alice Smith, Bob Jones"
        );

        // Pre-pruning DOM fallback: rel="author" short-circuits bio containers.
        let rel = r#"<html><body>
            <article>
                <header><h1>Post</h1><a rel="author" href="/u/ada">Ada Lovelace</a></header>
                <p>Article prose here.</p>
                <div class="author">Ada Lovelace is a mathematician who wrote extensive notes.</div>
            </article>
        </body></html>"#;
        assert_eq!(
            extract_html(rel, None).unwrap().metadata["author"],
            "Ada Lovelace"
        );

        // Microdata [itemprop="author"] prefers nested [itemprop="name"].
        let micro = r#"<html><body>
            <article>
                <div itemprop="author" itemscope itemtype="https://schema.org/Person">
                    <span itemprop="name">Ken Thompson</span>
                    <span class="role">Distinguished Engineer</span>
                </div>
                <p>Unix design notes.</p>
            </article>
        </body></html>"#;
        assert_eq!(
            extract_html(micro, None).unwrap().metadata["author"],
            "Ken Thompson"
        );

        // h1-adjacent "By ..." byline.
        let byline = r#"<html><body>
            <article>
                <h1>Inside the Allocator</h1>
                <p>By Jane Doe · March 15, 2025</p>
                <p>Substantive technical prose follows here.</p>
            </article>
        </body></html>"#;
        let doc = extract_html(byline, None).unwrap();
        assert_eq!(doc.metadata["author"], "Jane Doe");
        assert_eq!(doc.metadata["published"], "2025-03-15");
    }

    #[test]
    fn uncredited_technical_docs_return_no_author_zero_false_positives() {
        // Tech docs with "By default..." after <h1>, comment authors, footer, many .author cards.
        let doc_html = r#"<!DOCTYPE html><html lang="en">
            <head><title>UTF-8 Mode — Python 3.13.2 documentation</title></head>
            <body>
                <nav><a rel="author" href="/about">About</a></nav>
                <main>
                    <h1>Python UTF-8 Mode</h1>
                    <p>By default, Python uses UTF-8 for source files and standard streams.</p>
                    <p>By using this flag, legacy encodings are overridden cleanly.</p>
                    <section class="related">
                        <div class="author">Suggested Author 1</div>
                    </section>
                    <section class="comments">
                        <div class="author">Commenter One</div>
                        <div class="author">Commenter Two</div>
                    </section>
                </main>
                <footer><span class="author">Python Software Foundation</span></footer>
            </body></html>"#;
        let doc =
            extract_html(doc_html, Some("https://docs.python.org/3/library/os.html")).unwrap();
        assert!(
            !doc.metadata.contains_key("author"),
            "expected no false-positive author, got {:?}",
            doc.metadata.get("author")
        );
        assert_eq!(doc.metadata["language"], "en");
        assert_eq!(doc.metadata["title"], "UTF-8 Mode");
    }

    #[test]
    fn parsely_dc_title_en_dash_and_header_date_above_h1_work() {
        let parsely = r#"<html><head>
            <meta name="parsely-title" content="Parse.ly Headline" />
            <meta name="parsely-pub-date" content="2024-04-20T04:20:00.000Z" />
            <meta name="parsely-author" content="Jane Doe" />
        </head><body><article><h1>Body Heading</h1><p>Body text.</p></article></body></html>"#;
        let doc = extract_html(parsely, None).unwrap();
        assert_eq!(doc.metadata["title"], "Parse.ly Headline");
        assert_eq!(doc.metadata["author"], "Jane Doe");
        assert_eq!(doc.metadata["published"], "2024-04-20T04:20:00.000Z");

        assert_eq!(
            clean_title("Lorem ipsum dolor sit amet – My website", None).as_deref(),
            Some("Lorem ipsum dolor sit amet")
        );

        // Date above <h1> with canonical URL guarding related-post <time> even without base_url.
        let above = r#"<html><head>
            <link rel="canonical" href="https://example.com/blog/current/">
            <title>Current Story</title>
        </head><body><main>
            <div class="suggested"><a href="/blog/other/"><time datetime="2026-01-01">Jan 1, 2026</time></a></div>
            <article>
                <div class="header"><p>May 22, 2026</p><a href="/news/">News</a></div>
                <h1>Current Story</h1>
                <p>Substantive story text.</p>
            </article>
        </main></body></html>"#;
        let doc = extract_html(above, None).unwrap();
        assert_eq!(doc.metadata["published"], "2026-05-22");
    }

    // -----------------------------------------------------------------------
    // 5. Published vs Modified dates, <time> card guard & multi-locale parser
    // -----------------------------------------------------------------------

    #[test]
    fn published_and_modified_stay_strictly_separated() {
        // Modified-only page must NOT contaminate `published`.
        let mod_only = r#"<html><head>
            <meta property="article:modified_time" content="2026-04-01T12:00:00Z">
            <meta property="og:updated_time" content="2026-04-02T00:00:00Z">
        </head><body><main><h1>Docs Page</h1><p>Content.</p></main></body></html>"#;
        let doc = extract_html(mod_only, None).unwrap();
        assert!(
            !doc.metadata.contains_key("published"),
            "{:?}",
            doc.metadata
        );
        assert_eq!(doc.metadata["modified"], "2026-04-01T12:00:00Z");

        // Both published and modified present.
        let both = r#"<html><head>
            <meta name="publishDate" content="2024-03-15">
            <meta name="last-modified" content="Tue, 20 Aug 2024 08:30:00 GMT">
        </head><body><p>Body</p></body></html>"#;
        let doc = extract_html(both, None).unwrap();
        assert_eq!(doc.metadata["published"], "2024-03-15");
        assert_eq!(doc.metadata["modified"], "2024-08-20");
    }

    #[test]
    fn time_inside_related_post_link_card_never_hijacks_published() {
        let html = r#"<html><body>
            <main>
                <div class="related-bar">
                    <a href="/blog/other-post"><time datetime="2026-01-01">Jan 1, 2026</time> Other Post</a>
                </div>
                <article>
                    <h1>Current Article</h1>
                    <a href="/blog/current-post"><time datetime="2025-07-19">July 19, 2025</time></a>
                    <blockquote><time datetime="1999-12-31">Old quote date</time></blockquote>
                    <p>Body text.</p>
                </article>
            </main>
        </body></html>"#;
        let doc = extract_html(html, Some("https://example.com/blog/current-post")).unwrap();
        assert_eq!(doc.metadata["published"], "2025-07-19");
    }

    #[test]
    fn multi_locale_date_parser_supports_iso_rfc2822_en_fr_de_es_cjk_and_epochs() {
        assert_eq!(
            parse_structured_date("2024-03-15").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("2024-03-15T09:30:00Z").as_deref(),
            Some("2024-03-15T09:30:00Z")
        );
        assert_eq!(
            parse_structured_date("Fri, 15 Mar 2024 10:00:00 GMT").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("March 15, 2024").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("1er avril 2024").as_deref(),
            Some("2024-04-01")
        );
        assert_eq!(
            parse_structured_date("15. März 2024").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("15 de marzo de 2024").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("2024年3月15日").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("2024년 3월 15일").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("1710460800").as_deref(),
            Some("2024-03-15")
        );
        assert_eq!(
            parse_structured_date("1710460800000").as_deref(),
            Some("2024-03-15")
        );
        // Invalid calendar dates (e.g. Feb 30, duration) rejected.
        assert_eq!(parse_structured_date("2024-02-30"), None);
        assert_eq!(parse_structured_date("PT2H"), None);

        // CJK date adjacent to <h1>.
        let cjk = r#"<html lang="zh_hans_cn"><body>
            <article>
                <h1>深入理解 Rust 内存模型</h1>
                <p>2024年3月15日</p>
                <p>正文内容。</p>
            </article>
        </body></html>"#;
        let doc = extract_html(cjk, None).unwrap();
        assert_eq!(doc.metadata["published"], "2024-03-15");
        assert_eq!(doc.metadata["language"], "zh-Hans-CN");
    }

    // -----------------------------------------------------------------------
    // 6. Language normalization & description fallbacks
    // -----------------------------------------------------------------------

    #[test]
    fn language_normalizes_bcp47_from_html_meta_og_locale_and_jsonld() {
        assert_eq!(normalize_lang_code("en_US").as_deref(), Some("en-US"));
        assert_eq!(normalize_lang_code("zh-hans").as_deref(), Some("zh-Hans"));
        assert_eq!(normalize_lang_code("ZH_CN").as_deref(), Some("zh-CN"));
        assert_eq!(
            normalize_lang_code("fr-FR, fr;q=0.9").as_deref(),
            Some("fr-FR")
        );
        assert_eq!(normalize_lang_code("{{lang}}"), None);

        let html = r#"<html><head>
            <meta http-equiv="Content-Language" content="ja_JP">
        </head><body><p>本文</p></body></html>"#;
        assert_eq!(
            extract_html(html, None).unwrap().metadata["language"],
            "ja-JP"
        );

        let og_loc = r#"<html><head>
            <meta property="og:locale" content="zh_TW">
        </head><body><p>內容</p></body></html>"#;
        assert_eq!(
            extract_html(og_loc, None).unwrap().metadata["language"],
            "zh-TW"
        );
    }

    #[test]
    fn abbr_itemprop_date_published_and_dc_description_are_extracted() {
        let html = r#"<html><head>
            <meta name="dc.description" content="Dublin Core summary.">
        </head><body><article>
            <h1>Entry</h1>
            <abbr itemprop="datePublished" title="2023-11-05">Nov 5</abbr>
            <p>Body text.</p>
        </article></body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(doc.metadata["published"], "2023-11-05");
        assert_eq!(doc.metadata["description"], "Dublin Core summary.");
    }

    #[test]
    fn document_metadata_populates_all_fields_and_output_preserves_frontmatter_contract() {
        let html = r#"<!DOCTYPE html><html lang="zh_CN"><head>
            <title>深入理解 Rust — 掘金技术社区</title>
            <link rel="canonical" href="https://example.test/posts/rust">
            <meta name="author" content="林同学">
            <meta property="og:site_name" content="掘金技术社区">
            <meta property="article:published_time" content="2025-05-01">
            <meta property="article:modified_time" content="2025-05-03">
            <meta name="description" content="关于 Rust 内存模型的笔记。">
        </head><body><main><article><h1>深入理解 Rust</h1><p>正文内容。</p></article></main></body></html>"#;
        let url = "https://example.test/posts/rust";
        let mut doc = extract_html(html, Some(url)).unwrap();
        for (k, expected) in [
            ("title", "深入理解 Rust"),
            ("author", "林同学"),
            ("site", "掘金技术社区"),
            ("published", "2025-05-01"),
            ("modified", "2025-05-03"),
            ("description", "关于 Rust 内存模型的笔记。"),
            ("language", "zh-CN"),
            ("canonical_url", url),
            ("source", url),
            ("domain", "example.test"),
            ("converter", "native-html"),
        ] {
            assert_eq!(doc.metadata[k], expected, "key {k}");
        }
        let cfg = crate::config::defaults();
        let out = crate::output::prepare(url, "rust", &mut doc, &cfg);
        assert_eq!(out.frontmatter["published"], "2025-05-01");
        assert_eq!(out.frontmatter["modified"], "2025-05-03");
        // Existing URL frontmatter exclusions (`language`, `description`) remain untouched.
        assert!(!out.frontmatter.contains_key("language"));
        assert!(!out.frontmatter.contains_key("description"));
        let rendered = crate::output::render(&out.frontmatter, &out.markdown).unwrap();
        let pub_pos = rendered.find("published:").unwrap();
        let mod_pos = rendered.find("modified:").unwrap();
        let canon_pos = rendered.find("canonical_url:").unwrap();
        assert!(pub_pos < mod_pos && mod_pos < canon_pos, "{rendered}");
    }

    // -----------------------------------------------------------------------
    // 7. Polish guards: uncredited author FPs, paginated/layout dates & bounded scan
    // -----------------------------------------------------------------------

    #[test]
    fn dom_author_guards_reject_date_bylines_counts_prose_chapters_and_bare_domains() {
        // Date-labeled byline ("Published May 22, 2026") must not become author.
        let date_byline = r#"<!DOCTYPE html><html><head><title>Release Notes</title></head>
            <body><main><article>
                <h1>Release Notes</h1>
                <p class="byline">Published May 22, 2026</p>
                <p>Substantive release details follow here.</p>
            </article></main></body></html>"#;
        let doc = extract_html(date_byline, Some("https://example.test/posts/release")).unwrap();
        assert!(!doc.metadata.contains_key("author"), "{:?}", doc.metadata);
        assert_eq!(doc.metadata["published"], "2026-05-22");

        // UI counts ("20 replies"), lowercase verb/gerund prose ("sending a Pull Request"),
        // CJK chapter headings ("第8937章 君临剑道大成"), truncated handles, and colon taglines.
        for bad in [
            "Published May 22, 2026",
            "Last updated: 2025-04-01",
            "发布于 2025年11月08日",
            "20 replies",
            "16803 views",
            "4 years ago",
            "20条评论",
            "sending a Pull Request",
            "using this option",
            "第8937章 君临剑道大成",
            "第三十二回 英雄大会",
            "Alexanders...",
            "Example Brand: Blog & Podcast",
        ] {
            assert_eq!(
                valid_dom_author_candidate(bad, Some("example"), None),
                None,
                "expected `{bad}` to be rejected as DOM author"
            );
        }

        // Bare single-token domain stem & lowercase *staff handles are rejected,
        // while multi-word personal blog names matching domain stay accepted.
        assert_eq!(
            valid_dom_author_candidate("acmehealth", Some("acmehealth"), None),
            None
        );
        assert_eq!(
            valid_dom_author_candidate("acmedev", Some("acmedevai"), None),
            None
        );
        assert_eq!(
            valid_dom_author_candidate("acmestaff", Some("acme"), None),
            None
        );
        assert_eq!(
            valid_dom_author_candidate("Ada Lovelace", Some("adalovelace"), None).as_deref(),
            Some("Ada Lovelace")
        );
        assert_eq!(
            valid_dom_author_candidate("Posted byDamien Walter", Some("example"), None).as_deref(),
            Some("Damien Walter")
        );

        // Microdata [itemprop="author"] inside Review / QAPage / hidden forum wrapper is ignored.
        let qa_and_review = r#"<!DOCTYPE html><html><head><title>Q&amp;A Thread</title></head>
            <body><main itemscope itemtype="https://schema.org/QAPage">
                <h1>How to tune buffers?</h1>
                <div itemprop="mainEntity" itemscope itemtype="https://schema.org/Question">
                    <span itemprop="author" itemscope itemtype="https://schema.org/Person">
                        <span itemprop="name">asker42</span>
                    </span>
                </div>
                <div itemprop="suggestedAnswer" itemscope itemtype="https://schema.org/Answer">
                    <span itemprop="author" itemscope itemtype="https://schema.org/Person">
                        <span itemprop="name">helper99</span>
                    </span>
                </div>
                <div itemscope itemtype="https://schema.org/Review">
                    <span itemprop="author" itemscope itemtype="https://schema.org/Person">
                        <span itemprop="name">Reviewer One</span>
                    </span>
                </div>
                <div class="ItemDiscussion"><span class="Author">forumuser</span></div>
            </main></body></html>"#;
        let qa_doc = extract_html(qa_and_review, Some("https://example.test/q/1")).unwrap();
        assert!(
            !qa_doc.metadata.contains_key("author"),
            "QAPage/Review/forum posters must not leak into article author: {:?}",
            qa_doc.metadata
        );

        // H1 followed by a huge <article> containing "by sending a Pull Request" at the bottom
        // must bail out in O(1) and never treat the CTA link as an author.
        let docs_cta = r#"<!DOCTYPE html><html><head><title>Generics</title></head>
            <body>
                <h1>Generics</h1>
                <article>
                    <p>Long technical handbook chapter body.</p>
                    <div class="bottom"><p>Help improve these pages <a href="https://github.com/org/repo/blob/main/doc.md">by sending a Pull Request</a></p></div>
                </article>
            </body></html>"#;
        let docs_doc = extract_html(docs_cta, Some("https://example.test/docs/generics")).unwrap();
        assert!(
            !docs_doc.metadata.contains_key("author"),
            "{:?}",
            docs_doc.metadata
        );

        // CJK novel header with `<em>作者：...</em>` and chapter link next to date picks real author,
        // never the chapter title link.
        let cjk_novel = r#"<!DOCTYPE html><html lang="zh-CN"><head><title>示例作品</title></head>
            <body><main>
                <h1>示例作品</h1>
                <div class="msg">
                    <em>作者：青衫客</em>
                    <em>更新时间：2025-05-20</em>
                    <em>最新章节：<a href="/book/1/999.html">第8937章 君临剑道大成</a></em>
                </div>
                <p>章节简介内容。</p>
            </main></body></html>"#;
        let novel_doc = extract_html(cjk_novel, Some("https://example.test/book/1/")).unwrap();
        assert_eq!(novel_doc.metadata["author"], "青衫客");
    }

    #[test]
    fn published_dates_survive_pagination_layout_classes_article_footers_and_profile_links() {
        // 1. Paginated forum thread (`/page-2`) linking back to thread root (`/threads/slug.1/`).
        let paged = r#"<!DOCTYPE html><html class="layout-classic sidebar-right"><head><title>Tips</title></head>
            <body><div class="p-body-header">
                <h1>Tips</h1>
                <a href="/threads/tips.155405/"><time datetime="2016-03-08T06:39:12-0800">Mar 8, 2016</time></a>
            </div><p>Thread replies.</p></body></html>"#;
        let d_paged = extract_html(
            paged,
            Some("https://forum.example.test/threads/tips.155405/page-2"),
        )
        .unwrap();
        assert_eq!(d_paged.metadata["published"], "2016-03-08T06:39:12-0800");

        // 2. `<article><footer class="entry-footer">` with published & updated `<time>` elements.
        let art_footer = r#"<!DOCTYPE html><html><head><title>Post</title></head>
            <body><main><article>
                <h1>Post</h1>
                <p>Body prose.</p>
                <footer class="entry-footer">
                    <span class="posted-on">
                        <a href="https://example.test/blog/post/">
                            <time class="entry-date published" datetime="2024-01-08T10:07:06-05:00">Jan 8, 2024</time>
                            <time class="updated" datetime="2025-12-14T10:38:59-05:00">Dec 14, 2025</time>
                        </a>
                    </span>
                </footer>
            </article></main></body></html>"#;
        let d_footer = extract_html(art_footer, Some("https://example.test/blog/post/")).unwrap();
        assert_eq!(d_footer.metadata["published"], "2024-01-08T10:07:06-05:00");
        assert_eq!(d_footer.metadata["modified"], "2025-12-14T10:38:59-05:00");

        // 3. `<article>...<aside class="post-meta"><time>` inside article header.
        let art_aside = r#"<!DOCTYPE html><html><head><title>Guide</title></head>
            <body><article>
                <h1>Guide</h1>
                <aside class="post-meta"><time datetime="2023-09-01T18:27:56Z">Sep 1, 2023</time></aside>
                <p>Body prose.</p>
            </article></body></html>"#;
        let d_aside = extract_html(art_aside, Some("https://example.test/blog/guide")).unwrap();
        assert_eq!(d_aside.metadata["published"], "2023-09-01T18:27:56Z");

        // 4. Layout wrapper with `penci_sidebar` class must not exclude article `<time>`.
        let layout_cls = r#"<!DOCTYPE html><html><head><title>Photo Guide</title></head>
            <body><div class="container penci_sidebar"><div id="main"><article>
                <h1>Photo Guide</h1>
                <time class="entry-date published" datetime="2019-06-13T19:16:25-04:00">June 13, 2019</time>
                <p>Body prose.</p>
            </article></div></div></body></html>"#;
        let d_layout = extract_html(layout_cls, Some("https://example.test/blog/photo")).unwrap();
        assert_eq!(d_layout.metadata["published"], "2019-06-13T19:16:25-04:00");

        // 5. Author profile link wrapping header `<time>` (Framer/modern blog headers).
        let profile_wrap = r#"<!DOCTYPE html><html><head><title>Design Notes</title></head>
            <body><main><article>
                <h1>Design Notes</h1>
                <a href="./author/jane-doe"><span>Jane Doe</span><time datetime="2025-11-15T00:00:00.000Z">Nov 15, 2025</time></a>
                <p>Body prose.</p>
            </article></main></body></html>"#;
        let d_prof =
            extract_html(profile_wrap, Some("https://example.test/blog/design-notes")).unwrap();
        assert_eq!(d_prof.metadata["published"], "2025-11-15T00:00:00.000Z");

        // 6. Related-post card link STILL blocked from hijacking `published`.
        let related_still_blocked = r#"<!DOCTYPE html><html><head><title>Current</title></head>
            <body><main>
                <a href="/blog/older-post"><time datetime="2020-01-01">Jan 1, 2020</time></a>
                <article><h1>Current</h1><p>Body.</p></article>
            </main></body></html>"#;
        let d_rel = extract_html(
            related_still_blocked,
            Some("https://example.test/blog/current"),
        )
        .unwrap();
        assert!(!d_rel.metadata.contains_key("published"));
    }

    // -----------------------------------------------------------------------
    // 8. Round 2 Codex + Claude Joint Review Regressions & Target 3 Upgrades
    // -----------------------------------------------------------------------

    #[test]
    fn p1_1_jsonld_article_body_escapes_markdown_and_raw_html_for_strict_and_repaired_json() {
        use pulldown_cmark::{Event, Options, Parser, Tag};

        let filler = "text ".repeat(45);
        for (label, trailing) in [("strict", ""), ("repaired", ",")] {
            let html = format!(
                r#"<!DOCTYPE html><html><head>
                <script type="application/ld+json">
                {{"@type":"Article",
                  "headline":"Read [me](javascript:alert(1)) <img src=x onerror=1>",
                  "articleBody":"[example](javascript:void) \\[escaped](javascript:void) <b>raw</b> &lt;script&gt;alert(1)&lt;/script&gt; {filler}"{trailing}}}
                </script>
                </head><body><p>Body</p></body></html>"#
            );
            let doc = extract_html(&html, Some("https://example.test/article")).unwrap();
            assert!(
                !doc.markdown.contains("[example](javascript:void)"),
                "{label}: raw markdown link leaked: {}",
                doc.markdown
            );
            assert!(
                !doc.markdown.contains("<b>raw</b>"),
                "{label}: raw HTML leaked: {}",
                doc.markdown
            );
            assert!(
                !doc.markdown.contains("<script>"),
                "{label}: decoded script tag leaked: {}",
                doc.markdown
            );

            // Parse rendered Markdown with CommonMark/GFM: must contain ZERO links, images, or HTML events.
            let parser = Parser::new_ext(&doc.markdown, Options::all());
            for event in parser {
                match event {
                    Event::Start(Tag::Link { dest_url, .. }) => {
                        panic!("{label}: unexpected Markdown link emitted: {dest_url}");
                    }
                    Event::Start(Tag::Image { dest_url, .. }) => {
                        panic!("{label}: unexpected Markdown image emitted: {dest_url}");
                    }
                    Event::Html(raw) | Event::InlineHtml(raw) => {
                        panic!("{label}: unexpected raw HTML event emitted: {raw}");
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn p1_3_metadata_paths_stay_linear_on_pathological_author_title_date_and_jsonld_inputs() {
        use std::time::Instant;

        // Generous enough to avoid debug-build wall-clock flakes under 4-core
        // parallel nextest contention while still catching genuine O(N^2)
        // regressions (which take 5-30+ seconds on these inputs in debug).
        const LINEAR_BUDGET_MS: u128 = 2_000;

        // 1. 1 MB author meta tag.
        let huge_author = format!(
            r#"<!DOCTYPE html><html><head><meta name="author" content="{}"></head><body><p>End</p></body></html>"#,
            "A".repeat(1_000_000)
        );
        let t0 = Instant::now();
        let _ = extract_html(&huge_author, None).unwrap();
        assert!(
            t0.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "1MB author took {:?}",
            t0.elapsed()
        );

        // 2. 10,000 comma-separated author names (~116 KB).
        let many_names = (0..10_000)
            .map(|i| format!("Author {i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let t1 = Instant::now();
        let cleaned = clean_author_string(&many_names).unwrap();
        assert!(
            t1.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "10k comma authors took {:?}",
            t1.elapsed()
        );
        assert_eq!(cleaned.split(", ").count(), 10);

        // 3. Repeated "By " prefix (5,000x).
        let by_spam = format!("{}Ada Lovelace", "By ".repeat(5_000));
        let t_by = Instant::now();
        let _ = clean_author_string(&by_spam);
        assert!(
            t_by.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "5k By-prefix took {:?}",
            t_by.elapsed()
        );

        // 4. 48 KB repeated title suffix (" | Foo" * 8000): exact and brand-noise site names.
        let huge_title = format!("Title{}", " | Foo".repeat(8_000));
        let t2 = Instant::now();
        assert_eq!(
            clean_title(&huge_title, Some("Foo")).as_deref(),
            Some("Title")
        );
        assert!(
            t2.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "48KB repeated title suffix took {:?}",
            t2.elapsed()
        );
        let t2_brand = Instant::now();
        assert_eq!(
            clean_title(&huge_title, Some("Foo Blog")).as_deref(),
            Some("Title")
        );
        assert!(
            t2_brand.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "48KB repeated title suffix (brand-noise site) took {:?}",
            t2_brand.elapsed()
        );

        // 5. Pathological CJK date input ("2000年" * 5000) and repeated ISO dates.
        let cjk_spam = "2000年".repeat(5_000);
        let t3 = Instant::now();
        assert_eq!(parse_structured_date(&cjk_spam), None);
        assert!(
            t3.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "5k CJK year spam took {:?}",
            t3.elapsed()
        );

        let iso_spam = "2024-01-01 ".repeat(2_000);
        let t_iso = Instant::now();
        let mentions = extract_date_mentions(&iso_spam);
        assert!(!mentions.is_empty());
        assert!(
            t_iso.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "2k repeated ISO dates took {:?}",
            t_iso.elapsed()
        );

        // 6. 2,000 JSON-LD @id references to one 40 KB Person node (zero cloning).
        let refs = (0..2_000)
            .map(|_| r#"{"@id":"https://example.test/#big-person"}"#)
            .collect::<Vec<_>>()
            .join(",");
        let big_bio = "x".repeat(40_000);
        let jsonld_html = format!(
            r#"<!DOCTYPE html><html><head><script type="application/ld+json">
            {{"@graph":[
              {{"@id":"https://example.test/#big-person","@type":"Person","name":"Ada Lovelace","description":"{big_bio}"}},
              {{"@type":"Article","headline":"Scale Test","author":[{refs}]}}
            ]}}
            </script></head><body><p>Body</p></body></html>"#
        );
        let t4 = Instant::now();
        let doc = extract_html(&jsonld_html, None).unwrap();
        assert_eq!(doc.metadata["author"], "Ada Lovelace");
        assert!(
            t4.elapsed().as_millis() < LINEAR_BUDGET_MS,
            "2k JSON-LD @id refs took {:?}",
            t4.elapsed()
        );
    }

    #[test]
    fn prepared_site_name_and_separator_scanner_cover_all_variants() {
        // Punctuation-only site names never match, even when equal verbatim.
        let punct = PreparedSiteName::new("---");
        assert!(!punct.matches_prefix("---"));
        assert!(!punct.matches_name("---"));

        // Exact / case-insensitive / brand-noise / acronym / word-substring matching.
        let nyt = PreparedSiteName::new("The New York Times");
        assert!(nyt.matches_prefix("the new york times"));
        assert!(nyt.matches_prefix("New York Times"));
        assert!(nyt.matches_prefix("TNYT"));
        assert!(!nyt.matches_prefix("New York"));
        assert!(nyt.matches_name("New York"));
        assert!(!nyt.matches_name("Yorker"));

        let acme = PreparedSiteName::new("Acme Engineering Blog");
        assert!(acme.matches_prefix("Acme"));
        assert!(acme.matches_name("The Acme Tech Blog"));

        // CJK substring matching.
        let cjk = PreparedSiteName::new("少数派官方");
        assert!(cjk.matches_name("少数派"));
        assert!(!cjk.matches_name("少"));
        assert!(matches_site_name("少数派", "少数派官方"));

        // All separator kinds recognized by `find_title_separators`.
        for (sample, expected_kind) in [
            ("Alpha | Beta", SepKind::Strong),
            ("Alpha :: Beta", SepKind::Strong),
            ("Alpha » Beta", SepKind::Strong),
            ("Alpha · Beta", SepKind::Strong),
            ("Alpha • Beta", SepKind::Strong),
            ("深入理解 Rust|掘金", SepKind::Strong),
            ("深入理解｜少数派", SepKind::Strong),
            ("Alpha -- Beta", SepKind::Dash),
            ("Alpha — Beta", SepKind::Dash),
            ("Alpha – Beta", SepKind::Dash),
            ("Alpha - Beta", SepKind::Dash),
            ("Cast Iron– Shop", SepKind::Dash),
            ("Cast Iron— Shop", SepKind::Dash),
            ("Alpha / Beta", SepKind::Slash),
        ] {
            let hits = find_title_separators(sample);
            assert_eq!(hits.len(), 1, "expected 1 separator in `{sample}`");
            assert_eq!(hits[0].kind, expected_kind, "wrong kind for `{sample}`");
        }
    }

    #[test]
    fn p1_10_known_author_does_not_suppress_dom_date_modified() {
        // Microdata dateModified when both author and published meta exist.
        let with_author = r#"<!DOCTYPE html><html><head>
            <meta name="author" content="Ada Lovelace">
            <meta property="article:published_time" content="2020-01-01">
        </head><body><p>Body</p>
            <span itemprop="dateModified" content="2022-02-02">2022-02-02</span>
        </body></html>"#;
        let without_author = r#"<!DOCTYPE html><html><head>
            <meta property="article:published_time" content="2020-01-01">
        </head><body><p>Body</p>
            <span itemprop="dateModified" content="2022-02-02">2022-02-02</span>
        </body></html>"#;
        let d1 = extract_html(with_author, None).unwrap();
        let d2 = extract_html(without_author, None).unwrap();
        assert_eq!(d1.metadata["published"], "2020-01-01");
        assert_eq!(d1.metadata["modified"], "2022-02-02");
        assert_eq!(d2.metadata["modified"], "2022-02-02");

        // Text-only <time class="updated"> without datetime attribute.
        let text_time_mod = r#"<!DOCTYPE html><html><head>
            <meta name="author" content="Ada Lovelace">
            <meta property="article:published_time" content="2020-01-01">
        </head><body><article><h1>Notes</h1>
            <time class="updated">March 10, 2024</time>
            <p>Body</p></article></body></html>"#;
        let d3 = extract_html(text_time_mod, None).unwrap();
        assert_eq!(d3.metadata["published"], "2020-01-01");
        assert_eq!(d3.metadata["modified"], "2024-03-10");

        // h1-adjacent Updated cue when published & author are already known.
        let h1_mod = r#"<!DOCTYPE html><html><head>
            <meta name="author" content="Ada Lovelace">
            <meta property="article:published_time" content="2020-01-01">
        </head><body><article><h1>Notes</h1>
            <p>Updated: April 18, 2025</p>
            <p>Body</p></article></body></html>"#;
        let d4 = extract_html(h1_mod, None).unwrap();
        assert_eq!(d4.metadata["published"], "2020-01-01");
        assert_eq!(d4.metadata["modified"], "2025-04-18");
    }

    #[test]
    fn p1_11_prose_deadline_and_event_sentences_are_never_promoted_to_published() {
        for prose in [
            "Applications close on July 8, 2025.",
            "Registration closes August 15, 2025.",
            "Submissions are due by October 1, 2025.",
            "The application deadline is November 12, 2025.",
            "The workshop starts on September 3, 2025 and ends September 5, 2025.",
            "This discount expires on December 31, 2025.",
            "Offer valid through June 30, 2025.",
            "Polls remain open until May 1, 2025.",
            "Please register by April 10, 2025.",
            "Join us for our annual event on July 8, 2025.",
            "We migrated our storage cluster on March 15, 2024 to lower latency.",
        ] {
            let html = format!(
                r#"<!DOCTYPE html><html><head><meta name="author" content="Ada Lovelace"></head>
                <body><article><h1>Notice</h1><p>{prose}</p><p>Body text.</p></article></body></html>"#
            );
            let doc = extract_html(&html, None).unwrap();
            assert!(
                !doc.metadata.contains_key("published"),
                "deadline/prose sentence `{prose}` falsely promoted to published: {:?}",
                doc.metadata.get("published")
            );
        }

        // Positive cues and standalone dates still extract cleanly.
        for valid in [
            "<p>July 8, 2025</p>",
            "<p>Published on July 8, 2025.</p>",
            "<p>By Ada Lovelace · July 8, 2025</p>",
        ] {
            let html = format!(
                r#"<!DOCTYPE html><html><body><article><h1>Notice</h1>{valid}<p>Body text.</p></article></body></html>"#
            );
            let doc = extract_html(&html, None).unwrap();
            assert_eq!(
                doc.metadata.get("published").and_then(Value::as_str),
                Some("2025-07-08"),
                "expected valid date from `{valid}`"
            );
        }
    }

    #[test]
    fn p2_3_and_claude_author_dedup_keeps_coauthors_and_preserves_organizations() {
        // Distinct co-authors sharing prefix/substring names must all survive.
        assert_eq!(
            clean_author_string("Ann Lee and Ann Lee Smith").as_deref(),
            Some("Ann Lee, Ann Lee Smith")
        );
        assert_eq!(
            clean_author_string("李明、李明辉").as_deref(),
            Some("李明, 李明辉")
        );
        assert_eq!(
            clean_author_string("Jon Snow, Jon Snowden").as_deref(),
            Some("Jon Snow, Jon Snowden")
        );
        assert_eq!(
            clean_author_string("王芳、王芳华").as_deref(),
            Some("王芳, 王芳华")
        );
        // Exact case/whitespace duplicates still collapse.
        assert_eq!(
            clean_author_string("Ann Lee, ann   lee").as_deref(),
            Some("Ann Lee")
        );
        // Organization & firm names with "and" / "&" must stay intact.
        assert_eq!(
            clean_author_string("Centers for Disease Control and Prevention").as_deref(),
            Some("Centers for Disease Control and Prevention")
        );
        assert_eq!(
            clean_author_string("Department of Health and Human Services").as_deref(),
            Some("Department of Health and Human Services")
        );
        assert_eq!(
            clean_author_string("Johnson & Johnson").as_deref(),
            Some("Johnson & Johnson")
        );
        assert_eq!(
            clean_author_string("Procter & Gamble").as_deref(),
            Some("Procter & Gamble")
        );
        // Real multi-word personal co-authors with "&" and Oxford comma still split.
        assert_eq!(
            clean_author_string("Alice Smith & Bob Jones").as_deref(),
            Some("Alice Smith, Bob Jones")
        );
        assert_eq!(
            clean_author_string("Alice Smith, Bob Jones, and Carol White").as_deref(),
            Some("Alice Smith, Bob Jones, Carol White")
        );

        // DOM .author elements with prefix-overlapping names keep both co-authors.
        let dom_html = r#"<!DOCTYPE html><html><body><article><h1>Paper</h1>
            <span class="author">Ann Lee</span>
            <span class="author">Ann Lee Smith</span>
            <p>Body prose.</p>
        </article></body></html>"#;
        let doc = extract_html(dom_html, None).unwrap();
        assert_eq!(doc.metadata["author"], "Ann Lee, Ann Lee Smith");
    }

    #[test]
    fn p2_4_and_claude_title_corroboration_subtitles_templates_and_single_entity_decode() {
        // P2-4: h1-corroborated titles with separators keep their full text.
        let cjk_h1 = r#"<html><head><title>三国演义｜赤壁之战</title></head>
            <body><h1>三国演义｜赤壁之战</h1><p>Text</p></body></html>"#;
        assert_eq!(
            extract_html(cjk_h1, None).unwrap().metadata["title"],
            "三国演义｜赤壁之战"
        );

        let latin_h1 = r#"<html><head><title>Foo | Bar</title></head>
            <body><h1>Foo | Bar</h1><p>Text</p></body></html>"#;
        assert_eq!(
            extract_html(latin_h1, None).unwrap().metadata["title"],
            "Foo | Bar"
        );

        // Tier 1 strips known site suffix, then stops when remaining matches h1!
        let h1_plus_site = r#"<html><head>
            <meta property="og:site_name" content="某网站">
            <title>三国演义｜赤壁之战 - 某网站</title>
        </head><body><h1>三国演义｜赤壁之战</h1><p>Text</p></body></html>"#;
        assert_eq!(
            extract_html(h1_plus_site, None).unwrap().metadata["title"],
            "三国演义｜赤壁之战"
        );

        // Claude #54-3: real title subtitles and partial site-name prefixes stay intact.
        assert_eq!(
            clean_title("The Long Road Home — Part One", None).as_deref(),
            Some("The Long Road Home — Part One")
        );
        assert_eq!(
            clean_title("Rust vs Go | Performance Compared", None).as_deref(),
            Some("Rust vs Go | Performance Compared")
        );
        assert_eq!(
            clean_title("Apartments for Sale | Updated 2025", None).as_deref(),
            Some("Apartments for Sale | Updated 2025")
        );
        assert_eq!(
            clean_title("New York - A Travel Guide", Some("The New York Times")).as_deref(),
            Some("New York - A Travel Guide")
        );

        // Claude #54-2: programming titles mentioning template syntax are preserved,
        // while pure template placeholders are still rejected.
        for title in [
            "How to use ${var} expansion in Bash",
            "Escaping {{ mustache }} tags in Vue",
            "What does <%= mean in ERB?",
            "Using {% block %} in Jinja2",
        ] {
            assert!(!is_placeholder_value(title), "should keep `{title}`");
            let html = format!(
                r#"<html><head><title>{title}</title></head><body><p>Body text.</p></body></html>"#
            );
            assert_eq!(extract_html(&html, None).unwrap().metadata["title"], title);
        }
        assert!(is_placeholder_value("{{title}} | {{site}}"));
        assert!(is_placeholder_value("<%= title %>"));
        assert_eq!(clean_title("{{title}} | Example Site", None), None);

        // Claude #54-6: do not double-decode HTML entities in <title> or literal <meta>.
        let entity_title = r#"<html><head>
            <title>What is &amp;nbsp; in HTML?</title>
        </head><body><p>Body</p></body></html>"#;
        assert_eq!(
            extract_html(entity_title, None).unwrap().metadata["title"],
            "What is &nbsp; in HTML?"
        );
        let entity_og = r#"<html><head>
            <meta property="og:title" content="What is &amp;nbsp; in HTML?">
        </head><body><p>Body</p></body></html>"#;
        assert_eq!(
            extract_html(entity_og, None).unwrap().metadata["title"],
            "What is &nbsp; in HTML?"
        );
    }

    #[test]
    fn p2_5_structured_date_validation_historical_strict_time_and_local_tz() {
        // Historical pre-1970 structured dates accepted and never replaced by body <time>.
        let hist = r#"<!DOCTYPE html><html><head>
            <meta property="article:published_time" content="1969-07-21">
        </head><body><article>
            <time datetime="2021-03-03">March 3, 2021</time>
            <p>Apollo 11 archive text.</p>
        </article></body></html>"#;
        let doc = extract_html(hist, None).unwrap();
        assert_eq!(doc.metadata["published"], "1969-07-21");

        assert_eq!(
            parse_structured_date("1969-07-20").as_deref(),
            Some("1969-07-20")
        );
        assert_eq!(
            parse_structured_date("1900-01-01").as_deref(),
            Some("1900-01-01")
        );
        assert_eq!(
            parse_structured_date("2099-12-31").as_deref(),
            Some("2099-12-31")
        );
        assert_eq!(
            parse_structured_date("2024-02-10T23:59:60Z").as_deref(),
            Some("2024-02-10T23:59:60Z")
        );

        // Invalid ISO times and timezone offsets must be strictly rejected.
        for bad in [
            "2024-02-10T99:90",
            "2024-02-10 99:90",
            "2024-02-10T24:00:00Z",
            "2024-02-10T12:60:00Z",
            "2024-02-10T12:30:61Z",
            "2024-02-10T12:30:00+25:00",
            "2024-02-10T12:30:00+08:99",
            "2024-02-10T12:30:00.Z",
        ] {
            assert_eq!(
                parse_structured_date(bad),
                None,
                "invalid timestamp `{bad}` must be rejected"
            );
        }

        // RFC 2822 explicit offset preserves local calendar date (+0900 must not shift to Feb 2).
        assert_eq!(
            parse_structured_date("Tue, 03 Feb 2026 05:00:00 +0900").as_deref(),
            Some("2026-02-03")
        );
    }

    #[test]
    fn p2_6_cross_origin_linked_time_cannot_hijack_published() {
        let html = r#"<!DOCTYPE html><html><head><title>Story</title></head><body>
            <a href="https://other.test/story"><time datetime="2022-02-02">Other</time></a>
            <time datetime="2025-01-01">Mine</time>
            <p>Body</p>
        </body></html>"#;
        let doc = extract_html(html, Some("https://example.test/story")).unwrap();
        assert_eq!(doc.metadata["published"], "2025-01-01");

        // External author link is also cross-origin and must not bypass the guard.
        let ext_only = r#"<!DOCTYPE html><html><head><title>Story</title></head><body>
            <a href="https://other.test/author/bob"><time datetime="2022-02-02">Other</time></a>
            <p>Body</p>
        </body></html>"#;
        let doc2 = extract_html(ext_only, Some("https://example.test/story")).unwrap();
        assert!(!doc2.metadata.contains_key("published"));
    }

    #[test]
    fn p2_7_and_claude_bcp47_strict_validation_private_use_and_iso639_2_mapping() {
        // Malformed tags rejected.
        for bad in [
            "en-x",
            "en--US",
            "-en",
            "en-",
            "en-u",
            "en-u-a",
            "en-US-GB",
            "en-u-ca-u-tz",
            "x",
            "x-",
            "english",
        ] {
            assert_eq!(
                normalize_lang_code(bad),
                None,
                "expected malformed tag `{bad}` to be rejected"
            );
        }

        // Valid private-use, extensions, variants, and ISO 639-2 / deprecated mappings.
        for (raw, expected) in [
            ("x-private", "x-private"),
            ("X-Custom-1", "x-custom-1"),
            ("en-x-custom", "en-x-custom"),
            ("en-US-u-ca-gregory", "en-US-u-ca-gregory"),
            ("de-CH-1996", "de-CH-1996"),
            ("es-419", "es-419"),
            ("eng", "en"),
            ("eng-GB", "en-GB"),
            ("iw", "he"),
            ("iw-IL", "he-IL"),
            ("in", "id"),
            ("ji", "yi"),
            ("zho-hans-cn", "zh-Hans-CN"),
            ("chi-TW", "zh-TW"),
            ("jpn", "ja"),
            ("fra-FR", "fr-FR"),
            ("fre", "fr"),
            ("deu", "de"),
            ("ger", "de"),
            ("spa", "es"),
        ] {
            assert_eq!(
                normalize_lang_code(raw).as_deref(),
                Some(expected),
                "raw `{raw}`"
            );
        }
    }

    #[test]
    fn target3_elementor_dom_date_classes_forum_precedence_locale_slash_and_url_date() {
        // 1. Elementor widget exempted for dates while author exclusion stays intact.
        let elementor = r#"<!DOCTYPE html><html><head><title>Elementor Post</title></head>
            <body><main>
                <div class="elementor-widget elementor-widget-post-info">
                    <ul>
                        <li itemprop="datePublished"><time>February 9th, 2024</time></li>
                        <li class="author">Widget Label</li>
                    </ul>
                </div>
                <p>Body prose.</p>
            </main></body></html>"#;
        let d_elem = extract_html(elementor, Some("https://example.test/post")).unwrap();
        assert_eq!(d_elem.metadata["published"], "2024-02-09");
        assert!(
            !d_elem.metadata.contains_key("author"),
            "Elementor author exclusion must stay intact: {:?}",
            d_elem.metadata.get("author")
        );

        // 2. Bounded DOM date-class collection (standard + CSS module + multi-date + deadline guard).
        let dom_dates = r#"<!DOCTYPE html><html><head><title>Article</title></head>
            <body><main>
                <p class="date">Applications close on July 8, 2025.</p>
                <div class="post-date">December 3, 2025. Updated: December 7, 2025</div>
                <p>Body prose.</p>
            </main></body></html>"#;
        let d_cls = extract_html(dom_dates, None).unwrap();
        assert_eq!(d_cls.metadata["published"], "2025-12-03");
        assert_eq!(d_cls.metadata["modified"], "2025-12-07");

        let css_mod = r#"<!DOCTYPE html><html><head><title>Article</title></head>
            <body><main><article>
                <h1>Article</h1>
                <p class="ForefrontArticle_date__0aODL">07 April 2026</p>
                <p>Body prose.</p>
            </article></main></body></html>"#;
        assert_eq!(
            extract_html(css_mod, None).unwrap().metadata["published"],
            "2026-04-07"
        );

        // 3. Forum header <time> beats reply itemprop="datePublished" (wcxb:5073).
        let forum = r#"<!DOCTYPE html><html><head><title>Thread</title></head><body>
            <div class="p-body-header">
                <h1>Sailing Notes</h1>
                <time datetime="2022-10-25T14:50:15-0700">Oct 25, 2022</time>
            </div>
            <article class="message message--post js-post">
                <time itemprop="datePublished" datetime="2022-10-26T08:18:40-0700">Oct 26, 2022</time>
                <p>Reply content here.</p>
            </article>
        </body></html>"#;
        let d_forum =
            extract_html(forum, Some("https://forum.example.test/threads/1/page-3")).unwrap();
        assert_eq!(d_forum.metadata["published"], "2022-10-25T14:50:15-0700");

        // 4. Locale-aware DD/MM/YYYY slash-date disambiguation.
        for (lang, expected) in [
            ("en-GB", "2026-03-12"),
            ("en-AU", "2026-03-12"),
            ("en-NZ", "2026-03-12"),
            ("en-IE", "2026-03-12"),
            ("fr", "2026-03-12"),
            ("de-DE", "2026-03-12"),
            ("es", "2026-03-12"),
            ("it", "2026-03-12"),
            ("pt-BR", "2026-03-12"),
            ("nl", "2026-03-12"),
            ("en-US", "2026-12-03"),
            ("en", "2026-12-03"),
        ] {
            let html = format!(
                r#"<!DOCTYPE html><html lang="{lang}"><head><title>News</title></head>
                <body><main><span class="post-date">12/03/2026</span><p>Body</p></main></body></html>"#
            );
            let doc = extract_html(&html, None).unwrap();
            assert_eq!(
                doc.metadata.get("published").and_then(Value::as_str),
                Some(expected),
                "lang `{lang}`"
            );
        }

        // 5. URL path date last-resort fallback (never query params or numeric IDs).
        let bare_body = "<!DOCTYPE html><html><head><title>Story</title></head><body><p>Body prose.</p></body></html>";
        assert_eq!(
            extract_html(
                bare_body,
                Some("https://example.test/story/news/2018/01/23/headline/12345/")
            )
            .unwrap()
            .metadata["published"],
            "2018-01-23"
        );
        assert_eq!(
            extract_html(
                bare_body,
                Some("https://example.test/blog/2025-04-15-launch-notes")
            )
            .unwrap()
            .metadata["published"],
            "2025-04-15"
        );
        assert!(
            !extract_html(
                bare_body,
                Some("https://example.test/article?date=2025-04-15")
            )
            .unwrap()
            .metadata
            .contains_key("published")
        );
        assert!(
            !extract_html(bare_body, Some("https://example.test/items/20250415"))
                .unwrap()
                .metadata
                .contains_key("published")
        );
    }

    #[test]
    fn target3_title_consensus_tight_dash_brand_guard_and_site_fallback() {
        // 6a. h1 == og:title consensus beats SEO-stuffed <title>.
        let consensus = r#"<!DOCTYPE html><html><head>
            <title>The Best Cheap Laptops Under $500 for 2026 | Wirecutter</title>
            <meta property="og:title" content="The Best Cheap Laptops Under $500">
        </head><body><main>
            <h1>The Best Cheap Laptops Under $500</h1>
            <p>Review body.</p>
        </main></body></html>"#;
        let d_cons =
            extract_html(consensus, Some("https://wirecutter.example.test/laptops")).unwrap();
        assert_eq!(
            d_cons.metadata["title"],
            "The Best Cheap Laptops Under $500"
        );
        assert_eq!(d_cons.metadata["site"], "Wirecutter");

        // 6b. Tight en/em-dash separator (`\S[–—]\s+`).
        let tight_dash = r#"<!DOCTYPE html><html><head>
            <title>Lodge Cast Iron– Shop in the Kitchen</title>
        </head><body><main>
            <h1>Lodge Cast Iron</h1>
            <p>Cast iron skillet review.</p>
        </main></body></html>"#;
        let d_dash = extract_html(tight_dash, Some("https://shopinthekitchen.com/lodge")).unwrap();
        assert_eq!(d_dash.metadata["title"], "Lodge Cast Iron");
        assert_eq!(d_dash.metadata["site"], "Shop in the Kitchen");

        // 6c. Brand-token guard rejects `!` and `?` endings.
        assert_eq!(
            clean_title(
                "Lupita Nyong'o's $150K Pearl Oscar Dress -- STOLEN!!!",
                None
            )
            .as_deref(),
            Some("Lupita Nyong'o's $150K Pearl Oscar Dress -- STOLEN!!!")
        );
        assert_eq!(
            clean_title("Will Rust Replace C++ — Really?", None).as_deref(),
            Some("Will Rust Replace C++ — Really?")
        );

        // 7. Site fallback: stripped title suffix and RSS/Atom alternate link, never author.
        let suffix_site = r#"<!DOCTYPE html><html><head>
            <title>Firewall Architecture - Socket Blog</title>
        </head><body><main><p>Body prose.</p></main></body></html>"#;
        let d_suf = extract_html(suffix_site, None).unwrap();
        assert_eq!(d_suf.metadata["title"], "Firewall Architecture");
        assert_eq!(d_suf.metadata["site"], "Socket Blog");

        let rss_site = r#"<!DOCTYPE html><html><head>
            <title>Zero Emissions Computing</title>
            <link rel="alternate" type="application/rss+xml" title="Comments Feed" href="/comments/feed/">
            <link rel="alternate" type="application/rss+xml" title="12 Grams of Carbon" href="/feed.xml">
        </head><body><main><p>Body prose.</p></main></body></html>"#;
        let d_rss = extract_html(rss_site, Some("https://carbon.example.test/post")).unwrap();
        assert_eq!(d_rss.metadata["site"], "12 Grams of Carbon");

        let author_never_site = r#"<!DOCTYPE html><html><head>
            <title>Standalone Note</title>
            <meta name="author" content="Jane Smith">
        </head><body><main><p>Body prose.</p></main></body></html>"#;
        let d_auth = extract_html(author_never_site, Some("https://notes.example.test/1")).unwrap();
        assert_eq!(d_auth.metadata["author"], "Jane Smith");
        assert!(!d_auth.metadata.contains_key("site"));
    }

    #[test]
    fn modified_date_dom_hint_preserves_microdata_and_text_time_when_author_and_published_exist() {
        // Both `author` and `published` are resolved from `<meta>`, yet DOM
        // `[itemprop="dateModified"]` MUST still be extracted via the hint gate.
        let microdata_mod = r#"<!DOCTYPE html><html><head>
            <title>Guide</title>
            <meta name="author" content="Ada Lovelace">
            <meta property="article:published_time" content="2025-01-10">
        </head><body><main><article>
            <h1>Guide</h1>
            <span itemprop="dateModified" content="2025-07-04">July 4, 2025</span>
            <p>Detailed technical content.</p>
        </article></main></body></html>"#;
        let d_micro = extract_html(microdata_mod, Some("https://docs.example.test/guide")).unwrap();
        assert_eq!(d_micro.metadata["author"], "Ada Lovelace");
        assert_eq!(d_micro.metadata["published"], "2025-01-10");
        assert_eq!(d_micro.metadata["modified"], "2025-07-04");

        // Text-only `<time class="updated">` without `datetime` MUST also be extracted.
        let text_time_mod = r#"<!DOCTYPE html><html><head>
            <title>Release Notes</title>
            <meta name="author" content="Grace Hopper">
            <meta property="article:published_time" content="2025-02-01">
        </head><body><main><article>
            <h1>Release Notes</h1>
            <p>Updated <time class="updated">2025-08-15</time></p>
            <p>Detailed release notes body.</p>
        </article></main></body></html>"#;
        let d_time = extract_html(text_time_mod, Some("https://docs.example.test/rel")).unwrap();
        assert_eq!(d_time.metadata["author"], "Grace Hopper");
        assert_eq!(d_time.metadata["published"], "2025-02-01");
        assert_eq!(d_time.metadata["modified"], "2025-08-15");
    }
}
