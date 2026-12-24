//! Structured and heuristic HTML page metadata extraction:
//! relaxed JSON-LD (`@graph`/`@id`, control chars, HTML entities),
//! placeholder/brand hygiene, 3-tier CJK-aware title cleaning,
//! multi-source author extraction with guarded pre-pruning DOM fallbacks,
//! strict published-vs-modified multi-locale date parsing, BCP-47 language,
//! and description extraction.

use super::{Attribute, Landmarks, is_hidden, plain};
use chrono::DateTime;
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

fn clean_meta_text(raw: &str) -> String {
    if !raw.contains('&') && !raw.contains('\u{00A0}') {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && !trimmed
                .bytes()
                .any(|b| matches!(b, b'\n' | b'\r' | b'\t' | 0x0B | 0x0C))
            && !trimmed.contains("  ")
            && !trimmed.chars().any(|c| c != ' ' && c.is_whitespace())
        {
            return trimmed.to_owned();
        }
    }
    let decoded = unescape_html_entities(raw);
    decoded
        .replace('\u{00A0}', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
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
    if trimmed.contains("{{")
        || trimmed.contains("}}")
        || trimmed.contains("${")
        || trimmed.contains("<%")
        || trimmed.contains("{%")
    {
        return true;
    }
    // Single-brace whole-value template like `{author}` or `{page.title}`.
    if let Some(inner) = trimmed.strip_prefix('{').and_then(|r| r.strip_suffix('}')) {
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
    if let Some(rest) = trimmed.strip_prefix('#') {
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

fn attr_matches_key(attr_value: &str, key: &str) -> bool {
    let trimmed = attr_value.trim();
    trimmed.eq_ignore_ascii_case(key)
        || trimmed
            .split_ascii_whitespace()
            .any(|token| token.eq_ignore_ascii_case(key))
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
        for (idx, &key) in keys[..best].iter().enumerate() {
            if attr_matches_key(val, key) {
                best = idx;
                if best == 0 {
                    return Some(0);
                }
                break;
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
        let cleaned = clean_meta_text(raw);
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
                let cleaned = clean_meta_text(raw);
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
            let cleaned = clean_meta_text(raw);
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
                        index
                            .entry(id.to_owned())
                            .and_modify(|existing| {
                                for (k, v) in map {
                                    if !existing.contains_key(k)
                                        || (value_is_empty(&existing[k]) && !value_is_empty(v))
                                    {
                                        existing.insert(k.clone(), v.clone());
                                    }
                                }
                            })
                            .or_insert_with(|| map.clone());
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

    fn resolve_object<'a>(&'a self, map: &'a Map<String, Value>) -> Cow<'a, Map<String, Value>> {
        let Some(id) = map
            .get("@id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return Cow::Borrowed(map);
        };
        let Some(target) = self.id_index.get(id) else {
            return Cow::Borrowed(map);
        };
        let mut merged = target.clone();
        for (k, v) in map {
            if !value_is_empty(v) || !merged.contains_key(k) {
                merged.insert(k.clone(), v.clone());
            }
        }
        Cow::Owned(merged)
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
                    let resolved = self.resolve_object(obj);
                    let raw = resolved.get("name").and_then(Self::extract_str)?;
                    (!web_address(&raw) && !is_strict_placeholder(&raw)).then_some(raw)
                }
                Value::Array(items) => items.iter().find_map(|item| match item {
                    Value::String(s) => {
                        let name = clean_meta_text(s);
                        (!name.is_empty() && !web_address(&name) && !is_strict_placeholder(&name))
                            .then_some(name)
                    }
                    Value::Object(obj) => {
                        let resolved = self.resolve_object(obj);
                        let raw = resolved.get("name").and_then(Self::extract_str)?;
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
        let is_person = |val: &Value| -> bool {
            let Some(obj) = val.as_object() else {
                return false;
            };
            let resolved = self.resolve_object(obj);
            normalize_types(resolved.get("@type"))
                .iter()
                .any(|t| t.eq_ignore_ascii_case("Person"))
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
                let resolved = self.resolve_object(object);
                if let Some(raw_name) = resolved.get("name") {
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
                let gn = resolved.get("givenName").and_then(Self::extract_str);
                let fn_ = resolved.get("familyName").and_then(Self::extract_str);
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
                if let Some(alt) = resolved.get("alternateName").and_then(Self::extract_str)
                    && let Some(n) = usable(&alt)
                {
                    return vec![n];
                }
                Vec::new()
            }
            Value::Array(values) => {
                let has_person = values.iter().any(is_person);
                let mut names = Vec::new();
                for item in values.iter().filter(|v| !has_person || is_person(v)) {
                    for name in self.author_names_from_value(item, seen_ids, depth + 1) {
                        if !names
                            .iter()
                            .any(|existing: &String| existing.eq_ignore_ascii_case(&name))
                        {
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

    fn date_published(&self) -> Option<String> {
        for key in ["datePublished", "dateCreated"] {
            for map in self.prioritized() {
                let types = normalize_types(map.get("@type"));
                if types.iter().any(|t| t.eq_ignore_ascii_case("Comment")) {
                    continue;
                }
                if let Some(val) = map.get(key)
                    && let Some(raw) = Self::extract_str(val)
                    && let Some(parsed) = parse_structured_date(&raw)
                {
                    return Some(parsed);
                }
            }
        }
        None
    }

    fn date_modified(&self) -> Option<String> {
        for map in self.prioritized() {
            let types = normalize_types(map.get("@type"));
            if types.iter().any(|t| t.eq_ignore_ascii_case("Comment")) {
                continue;
            }
            if let Some(val) = map.get("dateModified")
                && let Some(raw) = Self::extract_str(val)
                && let Some(parsed) = parse_structured_date(&raw)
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

fn norm_compare_words(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if is_cjk(ch) {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            words.push(ch.to_string());
        } else if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn strip_brand_noise(words: &[String]) -> String {
    words
        .iter()
        .filter(|w| !BRAND_NOISE_WORDS.contains(&w.as_str()))
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
}

fn acronym_of(s: &str) -> String {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn matches_site_name(seg: &str, site_name: &str) -> bool {
    let seg_words = norm_compare_words(seg);
    let site_words = norm_compare_words(site_name);
    if seg_words.is_empty() || site_words.is_empty() {
        return false;
    }
    let sn = seg_words.join(" ");
    let sit = site_words.join(" ");
    if sn == sit {
        return true;
    }
    let sc = strip_brand_noise(&seg_words);
    let stc = strip_brand_noise(&site_words);
    if !sc.is_empty() && !stc.is_empty() && sc == stc {
        return true;
    }
    // Acronym match (e.g., "MDN" vs "Mozilla Developer Network").
    let seg_compact = comparable(seg);
    if seg_compact.len() >= 2
        && seg_compact.bytes().all(|b| b.is_ascii_alphanumeric())
        && seg_compact == acronym_of(site_name)
    {
        return true;
    }
    let seg_units = cjk_aware_units(seg);
    if seg_units <= 5 {
        let seg_has_cjk = seg.chars().any(is_cjk);
        if seg_has_cjk {
            let seg_c = comparable(seg);
            let site_c = comparable(site_name);
            if seg_c.chars().count() >= 2
                && site_c.chars().count() >= 2
                && (site_c.contains(&seg_c) || seg_c.contains(&site_c))
            {
                return true;
            }
        } else if seg_compact.len() >= 2 {
            let padded_sn = format!(" {sn} ");
            let padded_sit = format!(" {sit} ");
            if padded_sit.contains(&padded_sn) || padded_sn.contains(&padded_sit) {
                return true;
            }
        }
    }
    false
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
    let first_word = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .next()
        .unwrap_or("");
    let rest_after_first = lower
        .get(first_word.len()..)
        .unwrap_or("")
        .trim_start_matches(['.', ' ', ':', '-']);
    let starts_with_digits = |s: &str| s.bytes().next().is_some_and(|b| b.is_ascii_digit());
    if matches!(
        first_word,
        "part" | "chapter" | "episode" | "vol" | "volume"
    ) && starts_with_digits(rest_after_first)
    {
        return true;
    }
    if matches!(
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
            | "update"
            | "updates"
    ) {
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
    ] {
        if lower == prefix || lower.starts_with(&format!("{prefix} ")) {
            return true;
        }
    }
    false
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
                && !w.ends_with('?')
                && !w.ends_with('.')
        })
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
        // Fullwidth vertical bar `｜` (U+FF5C), with optional surrounding spaces.
        if title[i..].starts_with('｜') {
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
        // Tight `|` when flanked by CJK characters (e.g. `深入理解 Rust|掘金`).
        if bytes[i] == b'|' {
            let prev = title[..i].chars().next_back();
            let next = title[i + 1..].chars().next();
            let spaced = prev == Some(' ') && next == Some(' ');
            let cjk_flanked = prev.is_some_and(is_cjk) || next.is_some_and(is_cjk);
            if spaced || cjk_flanked {
                let start = if prev == Some(' ') { i - 1 } else { i };
                let end = if next == Some(' ') { i + 2 } else { i + 1 };
                hits.push(SepHit {
                    start,
                    end,
                    kind: SepKind::Strong,
                });
                i = end;
                continue;
            }
        }
        // Spaced separators (` <sep> `).
        if bytes[i] == b' ' {
            let rest = &title[i + 1..];
            let matched: Option<(&str, SepKind)> = [
                (":: ", SepKind::Strong),
                ("» ", SepKind::Strong),
                ("· ", SepKind::Strong),
                ("• ", SepKind::Strong),
                ("-- ", SepKind::Dash),
                ("— ", SepKind::Dash),
                ("– ", SepKind::Dash),
                ("- ", SepKind::Dash),
                ("/ ", SepKind::Slash),
            ]
            .into_iter()
            .find(|(pat, _)| rest.starts_with(pat));
            if let Some((pat, kind)) = matched {
                let end = i + 1 + pat.len();
                hits.push(SepHit {
                    start: i,
                    end,
                    kind,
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
        || title.contains(" — ")
        || title.contains(" – ")
        || title.contains(" -- ")
        || title.contains(" · ")
        || title.contains(" • ")
        || title.contains(" :: ")
        || title.contains(" » ")
        || title.contains(" / ")
}

pub(super) fn clean_title(value: &str, site: Option<&str>) -> Option<String> {
    let mut title = clean_meta_text(value);
    if title.is_empty() || is_placeholder_value(&title) {
        return None;
    }

    if !may_have_title_separator(&title) {
        if let Some((end, _)) = title.char_indices().nth(300) {
            title.truncate(end);
            if let Some(boundary) = title.rfind(' ').filter(|index| *index > 0) {
                title.truncate(boundary);
            }
            title.push('…');
        }
        return (!title.is_empty()).then_some(title);
    }

    // Tier 1: Known site name (case-insensitive, brand-noise-stripped, fuzzy/acronym)
    // + breadcrumb stripping (e.g. "CORS - HTTP | MDN" -> "CORS").
    if let Some(site_raw) = site {
        let site_clean = clean_meta_text(site_raw);
        if !site_clean.is_empty()
            && !title.eq_ignore_ascii_case(&site_clean)
            && cjk_aware_units(&site_clean) <= 8
        {
            let mut stripped_suffix_sep: Option<SepKind> = None;
            loop {
                let hits = find_title_separators(&title);
                if hits.is_empty() {
                    break;
                }
                let mut changed = false;
                // Check suffix first.
                let last = hits[hits.len() - 1];
                let left = title[..last.start].trim();
                let right = title[last.end..].trim();
                if !left.is_empty()
                    && !right.is_empty()
                    && left.chars().count() >= 2
                    && matches_site_name(right, &site_clean)
                {
                    title = left.to_owned();
                    stripped_suffix_sep = Some(last.kind);
                    continue;
                }
                // Check prefix.
                let first = hits[0];
                let prefix = title[..first.start].trim();
                let rest = title[first.end..].trim();
                if !prefix.is_empty()
                    && !rest.is_empty()
                    && rest.chars().count() >= 2
                    && matches_site_name(prefix, &site_clean)
                {
                    title = rest.to_owned();
                    changed = true;
                }
                if !changed {
                    break;
                }
            }
            // Strip short category breadcrumbs left between the article title and
            // a stripped site suffix (e.g. "CORS - HTTP | MDN" -> "CORS").
            if let Some(suffix_kind) = stripped_suffix_sep {
                loop {
                    let hits = find_title_separators(&title);
                    if hits.is_empty() {
                        break;
                    }
                    let last = hits[hits.len() - 1];
                    let left = title[..last.start].trim();
                    let seg = title[last.end..].trim();
                    let breadcrumb_allowed = suffix_kind == SepKind::Strong || hits.len() >= 2;
                    if breadcrumb_allowed
                        && !left.is_empty()
                        && left.chars().count() >= 2
                        && !seg.is_empty()
                        && cjk_aware_units(seg) <= 3
                        && !is_not_site_subtitle(seg)
                        && !seg.ends_with(['.', '?', '!'])
                        && !seg.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                    {
                        title = left.to_owned();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    // Tier 1b: Explicit versioned doc suffixes ("3. Intro — Python 3.13.2 documentation").
    {
        let hits = find_title_separators(&title);
        if let Some(&last) = hits.last() {
            let left = title[..last.start].trim();
            let right = title[last.end..].trim();
            if left.chars().count() >= 2 && is_versioned_doc_suffix(right) {
                title = left.to_owned();
            }
        }
    }

    // Tier 2: Strong separators (`|`, `::`, `»`, `·`, `•`, `｜`) with CJK-aware
    // length checks and `NOT_SITE_SUBTITLE` guard.
    {
        let hits: Vec<SepHit> = find_title_separators(&title)
            .into_iter()
            .filter(|h| h.kind == SepKind::Strong)
            .collect();
        if !hits.is_empty() {
            let last = hits[hits.len() - 1];
            let left = title[..last.start].trim();
            let right = title[last.end..].trim();
            let left_u = cjk_aware_units(left);
            let right_u = cjk_aware_units(right);
            if !left.is_empty()
                && !right.is_empty()
                && !is_not_site_subtitle(right)
                && right.chars().count() <= 45
                && right_u <= 5
                && (left_u >= 2 || left.chars().count() >= 10)
            {
                title = left.to_owned();
            } else {
                let first = hits[0];
                let prefix = title[..first.start].trim();
                let rest = title[first.end..].trim();
                let prefix_u = cjk_aware_units(prefix);
                let rest_u = cjk_aware_units(rest);
                if !prefix.is_empty()
                    && !rest.is_empty()
                    && !is_not_site_subtitle(prefix)
                    && prefix.chars().count() <= 25
                    && prefix_u <= 3
                    && rest_u >= 4
                    && !prefix.ends_with(['?', '!', ':', '？', '！', '：'])
                    && (has_site_indicator(prefix)
                        || prefix.chars().count() * 2 <= rest.chars().count())
                {
                    title = rest.to_owned();
                }
            }
        }
    }

    // Tier 3: Dash separators (` - `, ` — `, ` – `, ` -- `) when right side is
    // brand-like and left side is a substantive title.
    {
        let hits: Vec<SepHit> = find_title_separators(&title)
            .into_iter()
            .filter(|h| h.kind == SepKind::Dash)
            .collect();
        if let Some(&last) = hits.last() {
            let left = title[..last.start].trim();
            let right = title[last.end..].trim();
            let left_u = cjk_aware_units(left);
            if !left.is_empty()
                && !right.is_empty()
                && (left_u >= 3 || left.chars().filter(|&c| is_cjk(c)).count() >= 6)
                && looks_like_brand_token(right)
            {
                title = left.to_owned();
            }
        }
    }

    // Enforce 300-character bound (preserving existing behavior).
    if let Some((end, _)) = title.char_indices().nth(300) {
        title.truncate(end);
        if let Some(boundary) = title.rfind(' ').filter(|index| *index > 0) {
            title.truncate(boundary);
        }
        title.push('…');
    }
    (!title.is_empty()).then_some(title)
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
/// separator and a trailing site/brand segment, return `candidate`.
/// Dash separators require the trailing segment to look brand-like (or match
/// `site`/`domain`) so genuine subtitles like `"Article - a retrospective"` stay intact.
fn strip_using_heading(
    title: &str,
    candidates: &[Option<String>],
    site: Option<&str>,
    domain_norm: Option<&str>,
) -> Option<String> {
    let hits = find_title_separators(title);
    if hits.is_empty() {
        return None;
    }
    for cand in candidates.iter().flatten() {
        let cand = clean_meta_text(cand);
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
            if comparable(left) != cand_cmp {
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
                return Some(left.to_owned());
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
) -> Option<String> {
    let document_title = page
        .title
        .map(|el| clean_meta_text(&plain(el)))
        .filter(|s| !s.is_empty() && !is_placeholder_value(s));
    let heading = page
        .heading
        .map(|el| clean_meta_text(&plain(el)))
        .filter(|s| !s.is_empty() && !is_placeholder_value(s));
    let social = meta(&page.metas, &["og:title", "twitter:title"]);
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

    // Preserve existing precedence: JSON-LD headline -> JSON-LD article/webpage name ->
    // <title> -> og:title/twitter:title -> meta title/sailthru.title -> <h1>.
    // Skip site-identifier-only values unless every candidate is an identifier.
    let raw_candidates = [
        headline.clone(),
        schema_name,
        document_title.clone(),
        social.clone(),
        meta_title,
        heading.clone(),
    ];
    let cleaned_candidates: Vec<String> = raw_candidates
        .into_iter()
        .flatten()
        .filter_map(|v| clean_title(&v, site))
        .collect();
    if cleaned_candidates.is_empty() {
        return None;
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
        .filter_map(|value| clean_title(value, site))
        .find(|value| {
            !value.ends_with('…')
                && !value.ends_with("...")
                && value.len() > title.len()
                && value.starts_with(prefix)
        }) {
            title = candidate;
        }
    }

    // Tier 3b: Strip trailing site segment when `title` starts with `<h1>` or `headline`.
    if let Some(stripped) =
        strip_using_heading(&title, &[headline, heading], site, domain_norm.as_deref())
    {
        return Some(stripped);
    }

    Some(title)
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

fn strip_by_prefix(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let lower = cur.to_ascii_lowercase();
        let next = if lower.starts_with("written by ") {
            cur["written by ".len()..].trim()
        } else if lower.starts_with("posted by ") {
            cur["posted by ".len()..].trim()
        } else if lower.starts_with("authored by ") {
            cur["authored by ".len()..].trim()
        } else if lower.starts_with("written by")
            && cur["written by".len()..]
                .chars()
                .next()
                .is_some_and(char::is_uppercase)
        {
            cur["written by".len()..].trim()
        } else if lower.starts_with("posted by")
            && cur["posted by".len()..]
                .chars()
                .next()
                .is_some_and(char::is_uppercase)
        {
            cur["posted by".len()..].trim()
        } else if lower.starts_with("authored by")
            && cur["authored by".len()..]
                .chars()
                .next()
                .is_some_and(char::is_uppercase)
        {
            cur["authored by".len()..].trim()
        } else if lower.starts_with("by ") {
            cur["by ".len()..].trim()
        } else if lower.starts_with("by: ") {
            cur["by: ".len()..].trim()
        } else if lower.starts_with("authors:") {
            cur["authors:".len()..].trim()
        } else if lower.starts_with("author:") {
            cur["author:".len()..].trim()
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
    let lower = name.trim().to_ascii_lowercase();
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

pub(super) fn clean_author_string(raw: &str) -> Option<String> {
    let decoded = clean_meta_text(raw);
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
    // Split on `, `, `;`, `、`, ` and `, ` & ` while deduplicating.
    let normalized = replace_word_conjunction(stripped);
    let mut names: Vec<String> = Vec::new();
    for piece in normalized.split([',', ';', '、']) {
        let part = strip_by_prefix(piece.trim())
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
        if !names
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(part))
        {
            names.push(part.to_owned());
        }
    }
    if names.len() > 1 {
        let snapshot = names.clone();
        names.retain(|a| {
            !snapshot
                .iter()
                .any(|b| b != a && a.len() > b.len() && a.contains(b.as_str()))
        });
    }
    names.truncate(10);
    (!names.is_empty()).then(|| names.join(", "))
}

fn replace_word_conjunction(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while !rest.is_empty() {
        let lower = rest.to_ascii_lowercase();
        if let Some(after) = lower.strip_prefix(" and ") {
            out.push_str(", ");
            rest = &rest[rest.len() - after.len()..];
            continue;
        }
        if let Some(after) = rest.strip_prefix(" & ") {
            out.push_str(", ");
            rest = after;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    out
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
        let content = clean_meta_text(raw_content);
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

fn token_is_comment_zone(tok: &str) -> bool {
    if matches!(
        tok,
        "comment"
            | "comments"
            | "comment-list"
            | "comment-body"
            | "comment-meta"
            | "comment-metadata"
            | "comment-author"
            | "comment-author-info"
            | "comment-form"
            | "comment-form-author"
            | "comment-respond"
            | "comments-area"
            | "comments-section"
            | "comments-wrapper"
            | "disqus_thread"
            | "respond"
    ) {
        return true;
    }
    if (tok.starts_with("comment-") || tok.starts_with("comments-"))
        && !matches!(
            tok,
            "comments-open"
                | "comments-closed"
                | "comments-link"
                | "comments-count"
                | "comment-count"
        )
    {
        return true;
    }
    false
}

fn token_is_related_or_sidebar_zone(tok: &str) -> bool {
    if matches!(
        tok,
        "related"
            | "recommended"
            | "suggested"
            | "teaser"
            | "teasers"
            | "promo"
            | "newsletter"
            | "testimonial"
            | "testimonials"
            | "sidebar"
            | "side-bar"
            | "left-sidebar"
            | "right-sidebar"
            | "sidebar-wrapper"
            | "sidebar-content"
            | "sidebar-inner"
            | "sidebar-container"
            | "sidebar-widget"
            | "blog-sidebar"
            | "post-sidebar"
            | "page-sidebar"
            | "main-sidebar"
            | "primary-sidebar"
            | "secondary-sidebar"
            | "penci-sidebar-content"
            | "widget"
            | "widgets"
            | "widget-area"
            | "right-rail"
            | "left-rail"
            | "nav"
            | "navbar"
            | "navigation"
            | "breadcrumb"
            | "breadcrumbs"
            | "p-breadcrumbs"
            | "p-breadcrumbs--parent"
            | "pagination"
            | "pager"
            | "bio"
            | "author-bio"
            | "authorbio"
            | "author-box"
            | "about-author"
            | "about-the-author"
            | "post-card"
            | "article-card"
            | "related-card"
            | "promo-card"
            | "teaser-card"
    ) {
        return true;
    }
    tok.starts_with("related-")
        || tok.starts_with("related_")
        || tok.ends_with("-related")
        || tok.ends_with("_related")
        || tok.starts_with("recommended-")
        || tok.starts_with("recommended_")
        || tok.starts_with("suggested-")
        || tok.starts_with("suggested_")
        || tok.starts_with("more-stories")
        || tok.starts_with("read-next")
        || tok.starts_with("up-next")
        || tok.starts_with("widget-")
        || tok.starts_with("widget_")
        || tok.ends_with("-widget")
        || tok.ends_with("_widget")
}

fn token_is_site_footer_zone(tok: &str) -> bool {
    matches!(
        tok,
        "footer" | "site-footer" | "page-footer" | "global-footer" | "main-footer"
    )
}

fn has_article_meta_class(el: ElementRef<'_>) -> bool {
    el.value().class_names().any(|c| {
        let lower = c.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "post-meta" | "entry-meta" | "article-meta" | "meta" | "byline"
        )
    })
}

fn has_hidden_class(el: ElementRef<'_>) -> bool {
    el.value().class_names().any(|c| {
        c.eq_ignore_ascii_case("hidden")
            || c.eq_ignore_ascii_case("u-hidden")
            || c.eq_ignore_ascii_case("d-none")
            || c.eq_ignore_ascii_case("visually-hidden")
            || c.eq_ignore_ascii_case("sr-only")
            || c.eq_ignore_ascii_case("screen-reader-text")
    })
}

fn is_non_article_itemscope(el: ElementRef<'_>) -> bool {
    let Some(itemtype) = el.value().attribute("itemtype") else {
        return false;
    };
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

fn is_forum_post_container(el: ElementRef<'_>) -> bool {
    el.value().class_names().any(|c| {
        let lower = c.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "itemdiscussion"
                | "discussionheader"
                | "messagelist"
                | "wpforo-post"
                | "message--post"
                | "topic-post"
                | "forum-post"
                | "js-post"
                | "qa-topic"
                | "post-wrap"
        )
    })
}

/// Whether `el` starts an excluded metadata subtree that should be pruned in O(1)
/// during pre-order DFS (or rejected during shallow ancestor checks).
fn is_excluded_zone_element(el: ElementRef<'_>, in_article_or_main: bool) -> bool {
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
            for raw_tok in attr_val.split_ascii_whitespace() {
                let tok = raw_tok.to_ascii_lowercase();
                if token_is_comment_zone(&tok)
                    || token_is_related_or_sidebar_zone(&tok)
                    || (!in_article_or_main && token_is_site_footer_zone(&tok))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Ancestor check used ONLY for small pre-collected sets (`landmarks.times`, `h1` siblings).
fn in_excluded_metadata_zone(element: ElementRef<'_>) -> bool {
    let mut chain: Vec<ElementRef<'_>> = std::iter::once(element)
        .chain(element.ancestors().filter_map(ElementRef::wrap))
        .collect();
    chain.reverse();
    let mut in_article_or_main = false;
    for anc in chain {
        if is_excluded_zone_element(anc, in_article_or_main) {
            return true;
        }
        if matches!(anc.value().name(), "article" | "main") {
            in_article_or_main = true;
        }
    }
    false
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
    Some(clean_meta_text(&raw))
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
                    .map(clean_meta_text)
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
    let trimmed = clean_meta_text(text);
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
    if is_large_structural_sibling(el) || in_excluded_metadata_zone(el) {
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
        if is_large_structural_sibling(el) || in_excluded_metadata_zone(el) {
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
    microdata_modified: Option<String>,
    text_time_published: Option<String>,
    text_time_modified: Option<String>,
}

#[derive(Clone, Copy)]
struct DfsFlags {
    in_article_or_main: bool,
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
    ) -> Self {
        let mut scan = Self {
            rel_authors: Vec::new(),
            rel_overflow: false,
            itemprop_authors: Vec::new(),
            itemprop_overflow: false,
            class_authors: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            class_overflow: [false; 4],
            microdata_published: None,
            microdata_modified: None,
            text_time_published: None,
            text_time_modified: None,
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
                in_non_article_itemscope: false,
                in_forum_container: false,
                in_hidden_class: false,
                linked_to_other_page: false,
                author_class_mask: 0,
            },
        ));

        let mut visited = 0usize;
        const MAX_DFS_ELEMENTS: usize = 25_000;

        while let Some((el, mut flags)) = stack.pop() {
            visited += 1;
            if visited > MAX_DFS_ELEMENTS {
                break;
            }
            if is_excluded_zone_element(el, flags.in_article_or_main) {
                continue;
            }
            let val = el.value();
            let tag = val.name();
            if matches!(tag, "article" | "main") {
                flags.in_article_or_main = true;
            }
            if !flags.in_non_article_itemscope && is_non_article_itemscope(el) {
                flags.in_non_article_itemscope = true;
            }
            if !flags.in_forum_container && is_forum_post_container(el) {
                flags.in_forum_container = true;
            }
            if !flags.in_hidden_class && has_hidden_class(el) {
                flags.in_hidden_class = true;
            }
            if tag == "a"
                && !flags.linked_to_other_page
                && let Some(href) = val.attribute("href")
                && is_linked_to_other_page_href(href, source_url)
            {
                flags.linked_to_other_page = true;
            }

            if need_author {
                if !scan.rel_overflow
                    && matches!(tag, "a" | "address")
                    && val
                        .attribute("rel")
                        .is_some_and(|r| attr_matches_key(r, "author"))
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
                    && val
                        .attribute("itemprop")
                        .is_some_and(|ip| attr_matches_key(ip, "author"))
                {
                    if scan.itemprop_authors.len() >= 5 {
                        scan.itemprop_overflow = true;
                    } else {
                        scan.itemprop_authors.push(el);
                    }
                }
                if !flags.in_non_article_itemscope
                    && !flags.in_forum_container
                    && !flags.in_hidden_class
                    && val.attribute("class").is_some()
                {
                    for (group_idx, group) in AUTHOR_CLASS_GROUPS.iter().enumerate() {
                        let bit = 1u8 << group_idx;
                        if scan.class_overflow[group_idx] || (flags.author_class_mask & bit) != 0 {
                            continue;
                        }
                        if val
                            .class_names()
                            .any(|c| group.iter().any(|target| c.eq_ignore_ascii_case(target)))
                        {
                            flags.author_class_mask |= bit;
                            if scan.class_authors[group_idx].len() >= 3 {
                                scan.class_overflow[group_idx] = true;
                            } else {
                                scan.class_authors[group_idx].push(el);
                            }
                        }
                    }
                }
            }

            if (need_pub || need_mod)
                && !flags.linked_to_other_page
                && !flags.in_non_article_itemscope
                && tag != "meta"
                && let Some(ip) = val.attribute("itemprop")
            {
                if need_pub
                    && scan.microdata_published.is_none()
                    && (attr_matches_key(ip, "datePublished")
                        || attr_matches_key(ip, "dateCreated"))
                {
                    scan.microdata_published = extract_element_date(el);
                }
                if need_mod
                    && scan.microdata_modified.is_none()
                    && attr_matches_key(ip, "dateModified")
                {
                    scan.microdata_modified = extract_element_date(el);
                }
            }

            if need_pub
                && scan.text_time_published.is_none()
                && tag == "time"
                && !flags.linked_to_other_page
                && val.attribute("datetime").is_none()
                && let Some(text) = visible_text_bounded(el, 64)
                && let Some(date) = parse_structured_date(&text)
            {
                if time_is_modified_marker(el) {
                    if scan.text_time_modified.is_none() {
                        scan.text_time_modified = Some(date);
                    }
                } else {
                    scan.text_time_published = Some(date);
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
            for &el in &self.rel_authors {
                if let Some(text) = visible_text_bounded(el, 160)
                    && let Some(name) = valid_dom_author_candidate(&text, domain_norm, site_norm)
                    && !names.iter().any(|e: &String| e.eq_ignore_ascii_case(&name))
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
            for &el in &self.itemprop_authors {
                if let Some(name) = dom_author_name_from_element(el, domain_norm, site_norm)
                    && !names.iter().any(|e: &String| e.eq_ignore_ascii_case(&name))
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
            for &el in &self.class_authors[group_idx] {
                if let Some(name) = dom_author_name_from_element(el, domain_norm, site_norm)
                    && !names.iter().any(|e: &String| e.eq_ignore_ascii_case(&name))
                {
                    names.push(name);
                }
            }
            if !names.is_empty() {
                if names.len() > 1 {
                    let snap = names.clone();
                    names.retain(|a| {
                        !snap
                            .iter()
                            .any(|b| b != a && a.len() > b.len() && a.contains(b.as_str()))
                    });
                }
                return Some(names.join(", "));
            }
        }

        // 4. Bounded `h1`-adjacent byline scan.
        h1_adjacent_author(landmarks, domain_norm, site_norm)
    }
}

fn extract_element_date(el: ElementRef<'_>) -> Option<String> {
    for attr in ["content", "datetime", "title"] {
        if let Some(val) = el.value().attribute(attr)
            && let Some(parsed) = parse_structured_date(val)
        {
            return Some(parsed);
        }
    }
    let text = visible_text_bounded(el, 96)?;
    parse_structured_date(&text)
}

// ---------------------------------------------------------------------------
// Zero-dependency multi-locale date parser & published/modified extraction
// ---------------------------------------------------------------------------

const MIN_STRUCTURED_YEAR: i32 = 1970;
const MIN_TEXT_YEAR: i32 = 1990;
const MAX_YEAR: i32 = 2035;
const MIN_EPOCH_S: i64 = 631_152_000; // 1990-01-01T00:00:00Z
const MAX_EPOCH_S: i64 = 2_082_758_399; // 2035-12-31T23:59:59Z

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

fn validate_ymd(year: i32, month: u32, day: u32, min_year: i32) -> Option<String> {
    if year < min_year || year > MAX_YEAR || !(1..=12).contains(&month) {
        return None;
    }
    if day == 0 || day > days_in_month(year, month) {
        return None;
    }
    Some(format!("{year:04}-{month:02}-{day:02}"))
}

fn expand_two_digit_year(raw: &str) -> Option<i32> {
    let y = raw.parse::<i32>().ok()?;
    if raw.len() == 4 {
        (MIN_TEXT_YEAR..=MAX_YEAR).contains(&y).then_some(y)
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

fn has_updated_cue_around(text: &str, start: usize, end: usize) -> bool {
    let before_start = text[..start]
        .char_indices()
        .rev()
        .nth(48)
        .map_or(0, |(idx, _)| idx);
    let before = text[before_start..start].to_lowercase();
    let after_end = text[end..]
        .char_indices()
        .nth(24)
        .map_or(text.len(), |(idx, _)| end + idx);
    let after = text[end..after_end].to_lowercase();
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
    upd_kws.iter().any(|kw| before.contains(kw))
        || (!pub_cue && upd_kws.iter().any(|kw| after.contains(kw)))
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

/// Parse an ISO 8601 date or timestamp string (preserving valid ISO spelling
/// such as `2026-02-03` or `2026-02-03T10:00:00Z` when valid, or returning
/// `None` if invalid). Also accepts structured `YYYY-MM` (matching existing
/// `<time datetime="2026-03">` handling).
fn validate_iso_prefix(raw: &str, min_year: i32, allow_ym: bool) -> Option<String> {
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
    if year < min_year || year > MAX_YEAR || !(1..=12).contains(&month) {
        return None;
    }
    if bytes.len() == 7 {
        return allow_ym.then(|| s.to_owned());
    }
    if bytes[7] != b'-' || bytes.len() < 10 || !bytes[8..10].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let day: u32 = s[8..10].parse().ok()?;
    validate_ymd(year, month, day, min_year)?;
    if bytes.len() == 10 {
        return Some(s.to_owned());
    }
    // Accept ISO 8601 time suffix (`T...` or ` HH:MM...`).
    let sep = bytes[10];
    if matches!(sep, b'T' | b't' | b' ')
        && bytes.len() >= 16
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[13] == b':'
        && bytes[14..16].iter().all(u8::is_ascii_digit)
        && !s.contains('\n')
        && !s.contains('\r')
    {
        // Reject trailing prose after timestamp (`2026-02-03 10:00 by Alice` -> normalize to date).
        let tail = &s[11..];
        let pure_time = tail.bytes().all(|b| {
            b.is_ascii_digit() || matches!(b, b':' | b'.' | b'+' | b'-' | b'Z' | b'z' | b' ')
        }) || tail.ends_with("UTC")
            || tail.ends_with("GMT");
        if pure_time {
            return Some(s.to_owned());
        }
    }
    None
}

/// Extract date mentions from arbitrary text across ISO, RFC 2822, EN/FR/DE/ES
/// spelled months, CJK (`2024年3月15日`, `2024년 3월 15일`), dot dates, and
/// numeric slash dates. Pure Rust, zero regex compilation overhead on non-date text.
pub(super) fn extract_date_mentions(text: &str) -> Vec<DateMention> {
    if text.len() < 6 || !text.bytes().any(|b| b.is_ascii_digit()) {
        return Vec::new();
    }
    // (priority, start, end, iso)
    let mut cands: Vec<(u8, usize, usize, String)> = Vec::new();
    let bytes = text.as_bytes();

    // 1. ISO date/datetime (`YYYY-MM-DD` / `YYYY/MM/DD`) and dot YMD (`YYYY.MM.DD`).
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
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
                        && let Some(iso) = validate_ymd(y, m, d, MIN_TEXT_YEAR)
                    {
                        let prio = if sep == b'.' { 5 } else { 1 };
                        cands.push((prio, i, end, iso));
                        i = end;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    // 2. CJK dates: `YYYY年M月D日` (Chinese/Japanese) and `YYYY년 M월 D일` (Korean).
    if text.contains('年') || text.contains('년') {
        for (y_sep, m_sep, d_sep) in [('年', '月', '日'), ('년', '월', '일')] {
            let mut search = 0usize;
            while let Some(rel) = text[search..].find(y_sep) {
                let y_pos = search + rel;
                let before = text[..y_pos].trim_end();
                let y_digits: String = before
                    .chars()
                    .rev()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                let after_y = &text[y_pos + y_sep.len_utf8()..];
                if y_digits.len() == 4
                    && let Some(m_rel) = after_y.find(m_sep)
                {
                    let m_str = after_y[..m_rel].trim();
                    let after_m = &after_y[m_rel + m_sep.len_utf8()..];
                    if (1..=2).contains(&m_str.len())
                        && m_str.bytes().all(|b| b.is_ascii_digit())
                        && let Some(d_rel) = after_m.find(d_sep)
                    {
                        let d_str = after_m[..d_rel].trim();
                        if (1..=2).contains(&d_str.len())
                            && d_str.bytes().all(|b| b.is_ascii_digit())
                            && let (Ok(y), Ok(m), Ok(d)) = (
                                y_digits.parse::<i32>(),
                                m_str.parse::<u32>(),
                                d_str.parse::<u32>(),
                            )
                            && let Some(iso) = validate_ymd(y, m, d, MIN_TEXT_YEAR)
                        {
                            let start = before.len() - 4;
                            let end = y_pos
                                + y_sep.len_utf8()
                                + m_rel
                                + m_sep.len_utf8()
                                + d_rel
                                + d_sep.len_utf8();
                            cands.push((2, start, end, iso));
                        }
                    }
                }
                search = y_pos + y_sep.len_utf8();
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

    for idx in 0..tokens.len() {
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
                    && let Some(iso) = validate_ymd(y, mon, d, MIN_TEXT_YEAR)
                {
                    cands.push((3, ts, tokens[idx + 2].1, iso));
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
                    && let Some(iso) = validate_ymd(y, mon, d, MIN_TEXT_YEAR)
                {
                    cands.push((3, tokens[pi].0, tokens[ni].1, iso));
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
                    && let Some(iso) = validate_ymd(y, mon, d, MIN_TEXT_YEAR)
                {
                    cands.push((4, tokens[idx - 1].0, tokens[idx + 1].1, iso));
                }
            }
        }

        // 3b. Dot DMY (`DD.MM.YYYY`) and numeric slash (`MM/DD/YYYY` or `DD/MM/YYYY`).
        let clean_tok = tok.trim_end_matches(['.', ',']);
        let parts_dot: Vec<&str> = clean_tok.split('.').collect();
        if parts_dot.len() == 3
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
            && let Some(iso) = validate_ymd(y, m, d, MIN_TEXT_YEAR)
        {
            cands.push((5, ts, te, iso));
        }

        let parts_slash: Vec<&str> = clean_tok.split('/').collect();
        if parts_slash.len() == 3
            && (1..=2).contains(&parts_slash[0].len())
            && (1..=2).contains(&parts_slash[1].len())
            && matches!(parts_slash[2].len(), 2 | 4)
            && parts_slash
                .iter()
                .all(|p| p.bytes().all(|b| b.is_ascii_digit()))
            && let (Ok(a), Ok(b), Some(y)) = (
                parts_slash[0].parse::<u32>(),
                parts_slash[1].parse::<u32>(),
                expand_two_digit_year(parts_slash[2]),
            )
        {
            let eu_ctx = idx > 0
                && matches!(
                    tokens[idx - 1].2.to_ascii_lowercase().as_str(),
                    "le" | "du" | "am" | "vom" | "el" | "publié" | "publie" | "par"
                );
            let iso = if a > 12 && (1..=12).contains(&b) {
                validate_ymd(y, b, a, MIN_TEXT_YEAR)
            } else if b > 12 && (1..=12).contains(&a) {
                validate_ymd(y, a, b, MIN_TEXT_YEAR)
            } else if (1..=12).contains(&a) && (1..=12).contains(&b) {
                if eu_ctx {
                    validate_ymd(y, b, a, MIN_TEXT_YEAR)
                } else {
                    validate_ymd(y, a, b, MIN_TEXT_YEAR)
                }
            } else {
                None
            };
            if let Some(iso) = iso {
                cands.push((6, ts, te, iso));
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
    chosen
        .into_iter()
        .map(|(_, s, e, iso)| DateMention {
            iso,
            raw_match: text[s..e].to_owned(),
            has_updated_cue: has_updated_cue_around(text, s, e),
        })
        .collect()
}

/// Parse a structured date attribute (`meta`, JSON-LD, `time[datetime]`, `abbr[title]`).
/// Valid ISO 8601 strings (and `YYYY-MM`) keep their clean spelling; RFC 2822,
/// localized strings, and Unix epochs normalize to `YYYY-MM-DD`.
pub(super) fn parse_structured_date(raw: &str) -> Option<String> {
    let trimmed = clean_meta_text(raw);
    if trimmed.is_empty() || is_strict_placeholder(&trimmed) {
        return None;
    }
    if let Some(iso) = validate_iso_prefix(&trimmed, MIN_STRUCTURED_YEAR, true) {
        return Some(iso);
    }
    if let Some(epoch) = parse_epoch(&trimmed) {
        return Some(epoch);
    }
    // RFC 2822 via chrono (e.g., `Tue, 15 Mar 2024 10:00:00 GMT`).
    if let Ok(dt) = DateTime::parse_from_rfc2822(&trimmed) {
        let utc = dt.naive_utc().date();
        let y = utc.format("%Y").to_string().parse::<i32>().ok()?;
        if (MIN_STRUCTURED_YEAR..=MAX_YEAR).contains(&y) {
            return Some(utc.format("%Y-%m-%d").to_string());
        }
    }
    extract_date_mentions(&trimmed)
        .into_iter()
        .next()
        .map(|m| m.iso)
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

/// Defuddle #295 guard: true when an `<a href>` points to a DIFFERENT page on
/// the SAME site (e.g., a related/suggested-post card). Same-page links,
/// pagination variants (`/page-2`, `/page/2`, `/post-123`), author-profile links
/// wrapping header metadata, fragment links, and external links are kept.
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
        return false;
    }
    let target_norm = strip_pagination_or_post_suffix(target.path());
    let current_norm = strip_pagination_or_post_suffix(current.path());
    if target_norm == current_norm {
        return false;
    }
    // Author/profile links in article headers sometimes wrap both author name and `<time>`.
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
    published: &mut Option<String>,
    modified: &mut Option<String>,
) {
    if in_excluded_metadata_zone(el) || is_linked_to_other_page(el, source_url) {
        return;
    }
    let parsed = el
        .value()
        .attribute("datetime")
        .and_then(parse_structured_date)
        .or_else(|| {
            let text = visible_text_bounded(el, 64)?;
            parse_structured_date(&text)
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
) -> (Option<String>, Option<String>) {
    let mut published = None;
    let mut modified = None;
    let mut after_pub_budget = 4usize;

    for &time_el in &landmarks.times {
        let had_pub = published.is_some();
        inspect_landmark_time_el(time_el, source_url, &mut published, &mut modified);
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

fn scan_h1_sibling_dates(
    el: ElementRef<'_>,
    children_only: bool,
    source_url: Option<&Url>,
    published: &mut Option<String>,
    modified: &mut Option<String>,
) {
    if is_large_structural_sibling(el)
        || in_excluded_metadata_zone(el)
        || is_linked_to_other_page(el, source_url)
    {
        return;
    }
    // O(1) bailout on large body containers right after `<h1>`.
    let Some(full_text) = visible_text_bounded(el, 320) else {
        return;
    };
    let mut visited = 0usize;
    for child in el.descendants().filter_map(ElementRef::wrap) {
        visited += 1;
        if visited > 24 {
            break;
        }
        if !matches!(child.value().name(), "p" | "time" | "span" | "em" | "li")
            || is_hidden(child)
            || is_linked_to_other_page(child, source_url)
        {
            continue;
        }
        let Some(text) = visible_text_bounded(child, 200) else {
            continue;
        };
        if text.chars().count() > 200 {
            continue;
        }
        for mention in extract_date_mentions(&text) {
            if mention.has_updated_cue {
                if modified.is_none() {
                    *modified = Some(mention.iso);
                }
            } else if published.is_none() {
                *published = Some(mention.iso);
            }
        }
    }
    if !children_only && published.is_none() && full_text.chars().count() <= 300 {
        for mention in extract_date_mentions(&full_text) {
            if mention.has_updated_cue {
                if modified.is_none() {
                    *modified = Some(mention.iso);
                }
            } else if published.is_none() {
                *published = Some(mention.iso);
            }
        }
    }
}

fn h1_adjacent_dates(
    landmarks: &Landmarks<'_>,
    source_url: Option<&Url>,
) -> (Option<String>, Option<String>) {
    let Some(h1) = landmarks.heading.filter(|el| !is_hidden(*el)) else {
        return (None, None);
    };
    let mut published = None;
    let mut modified = None;

    for next in h1.next_siblings().filter_map(ElementRef::wrap).take(3) {
        scan_h1_sibling_dates(next, false, source_url, &mut published, &mut modified);
        if published.is_some() {
            break;
        }
    }
    if published.is_none() {
        for prev in h1.prev_siblings().filter_map(ElementRef::wrap).take(3) {
            scan_h1_sibling_dates(prev, true, source_url, &mut published, &mut modified);
            if published.is_some() {
                break;
            }
        }
    }
    (published, modified)
}

// ---------------------------------------------------------------------------
// BCP-47 language & description extraction
// ---------------------------------------------------------------------------

/// Normalize a language code to canonical BCP-47 casing (`en_US` -> `en-US`,
/// `zh_hans_cn` -> `zh-Hans-CN`, `ja` -> `ja`). Rejects junk/placeholders.
pub(super) fn normalize_lang_code(raw: &str) -> Option<String> {
    let first = raw.split([',', ';']).next()?.trim();
    if first.is_empty() || first.len() > 35 || is_strict_placeholder(first) {
        return None;
    }
    let parts: Vec<&str> = first.split(['-', '_']).filter(|p| !p.is_empty()).collect();
    let primary = *parts.first()?;
    if !(2..=3).contains(&primary.len()) || !primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let mut normalized = Vec::with_capacity(parts.len());
    normalized.push(primary.to_ascii_lowercase());
    for (idx, sub) in parts.iter().enumerate().skip(1) {
        if sub.len() > 8 || !sub.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        if sub.len() == 4 && sub.bytes().all(|b| b.is_ascii_alphabetic()) {
            // Script subtag (e.g. Hans, Hant, Latn) -> Titlecase.
            let mut chars = sub.chars();
            let mut title = String::with_capacity(4);
            if let Some(c) = chars.next() {
                title.push(c.to_ascii_uppercase());
            }
            for c in chars {
                title.push(c.to_ascii_lowercase());
            }
            normalized.push(title);
        } else if idx >= 1
            && ((sub.len() == 2 && sub.bytes().all(|b| b.is_ascii_alphabetic()))
                || (sub.len() == 3 && sub.bytes().all(|b| b.is_ascii_digit())))
            && normalized.last().is_some_and(|prev| prev.len() != 1)
        {
            // Region subtag (e.g. US, CN, TW, 419) -> UPPERCASE.
            normalized.push(sub.to_ascii_uppercase());
        } else {
            normalized.push(sub.to_ascii_lowercase());
        }
    }
    Some(normalized.join("-"))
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

fn page_language(document: &Html, landmarks: &Landmarks<'_>, jsonld: &JsonLd) -> Option<String> {
    document_language(document, &landmarks.metas).or_else(|| jsonld.in_language())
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

    // 1. Resolve `site` BEFORE `page_author` / `page_title`.
    let site = meta(&landmarks.metas, &["og:site_name", "application-name"])
        .filter(|s| !is_strict_placeholder(s))
        .or_else(|| jsonld.publisher_name())
        .or_else(|| is_substack.then(|| "Substack".to_owned()));
    let site_norm = site.as_deref().map(|s| s.trim().to_lowercase());
    let domain_norm = domain_label(effective_url.as_ref());

    // 2. Structured-only pass (meta + JSON-LD + pre-collected `landmarks.times`): ZERO full-DOM walks.
    let mut author = structured_author(
        landmarks,
        &jsonld,
        domain_norm.as_deref(),
        site_norm.as_deref(),
    );
    let mut published = meta(&landmarks.metas, META_PUBLISHED_KEYS)
        .and_then(|v| parse_structured_date(&v))
        .or_else(|| jsonld.date_published());
    let mut modified = meta(&landmarks.metas, META_MODIFIED_KEYS)
        .and_then(|v| parse_structured_date(&v))
        .or_else(|| {
            meta_http_equiv(&landmarks.metas, "last-modified")
                .and_then(|v| parse_structured_date(&v))
        })
        .or_else(|| jsonld.date_modified());

    let mut time_pub: Option<String> = None;
    let mut time_mod: Option<String> = None;
    if (published.is_none() || modified.is_none()) && !landmarks.times.is_empty() {
        let (tp, tm) = landmark_time_dates(landmarks, effective_url.as_ref());
        time_pub = tp;
        time_mod = tm;
    }

    // 3. Single pruned pre-order DFS over `<body>` ONLY when `author` or `published` still needs DOM fallback.
    let need_dom_author = author.is_none();
    let need_dom_pub = published.is_none() && time_pub.is_none();
    let need_dom_mod = modified.is_none() && time_mod.is_none();
    if need_dom_author || need_dom_pub {
        let scan = DomFallbackScan::run(
            document,
            need_dom_author,
            published.is_none(),
            need_dom_mod,
            effective_url.as_ref(),
        );
        if need_dom_author {
            author = scan.resolve_author(landmarks, domain_norm.as_deref(), site_norm.as_deref());
        }
        if published.is_none() {
            published = scan
                .microdata_published
                .or(time_pub.take())
                .or(scan.text_time_published);
        }
        if modified.is_none() {
            modified = scan
                .microdata_modified
                .or(time_mod.take())
                .or(scan.text_time_modified);
        }
    } else {
        if published.is_none() {
            published = time_pub;
        }
        if modified.is_none() {
            modified = time_mod;
        }
    }

    // Bounded `h1`-adjacent date scan if `published` is still unresolved.
    if published.is_none() {
        let (h1_pub, h1_mod) = h1_adjacent_dates(landmarks, effective_url.as_ref());
        published = h1_pub;
        if modified.is_none() {
            modified = h1_mod;
        }
    }

    // 4. Resolve `title` with 3-tier site-suffix & heading-prefix stripping.
    let title = page_title(
        landmarks,
        &jsonld,
        site.as_deref(),
        author.as_deref(),
        effective_url.as_ref(),
    );

    // 5. Resolve `description` and BCP-47 `language`.
    let description = page_description(landmarks, &jsonld);
    let language = page_language(document, landmarks, &jsonld);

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
}
