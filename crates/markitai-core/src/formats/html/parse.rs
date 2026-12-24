//! HTML parsing with a bound on element nesting.
//!
//! html5ever's tree builder looks through its stack of open elements for
//! most start tags (whether a `p` is open in scope, for one), so a document
//! of thousands of nested elements costs time quadratic in its depth.
//! Chromium attaches elements past depth 512 to the element at that depth;
//! here, start tags past [`MAX_OPEN`] open elements are dropped before the
//! tree builder sees them, with the end tags that close them, and their text
//! stays in the element at the limit. Content that deep is rendered as plain
//! text anyway (see `MAX_DEPTH`).
//!
//! The depth is followed from the tokens with the parser's own rules for the
//! common cases: end tags close through the elements the parser closes
//! through, and `p`, list items, table cells and rows, options and headings
//! close the way the parser closes them. Elements the parser closes in other
//! ways are counted as still open, so the count errs on the deep side;
//! elements the parser adds on its own (an implied `tbody`, reopened
//! formatting) keep its stack within a small multiple of the limit.

use html5ever::tendril::StrTendril;
use html5ever::tokenizer::{
    BufferQueue, Tag, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer, TokenizerOpts,
};
use html5ever::tree_builder::{TreeBuilder, TreeBuilderOpts, TreeSink};
use html5ever::{LocalName, QualName, TokenizerResult, local_name, ns};
use memchr::{memchr, memmem};
use scraper::{Html, HtmlTreeSink};
#[cfg(test)]
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;

/// Open elements a document keeps; deeper start tags are dropped.
pub(crate) const MAX_OPEN: usize = 512;

/// `source` as a document, as `Html::parse_document` reads it, nesting
/// bounded.
pub(crate) fn document(source: &str) -> Html {
    let builder = TreeBuilder::new(
        HtmlTreeSink::new(Html::new_document()),
        TreeBuilderOpts::default(),
    );
    run(
        Tokenizer::new(Bounded::new(builder), TokenizerOpts::default()),
        source,
    )
}

/// `source` as a document for Markdown extraction: runs the SIMD extraction
/// pre-filter to strip `<style>` sheets, ordinary HTML comments, pure-icon
/// `<svg>` internals, TeX-annotated `<math>` presentation trees, and non-data
/// executable `<script>` bodies before `html5ever` tokenization.
pub(crate) fn document_for_extraction(source: &str) -> Html {
    let builder = TreeBuilder::new(
        HtmlTreeSink::new(Html::new_document()),
        TreeBuilderOpts::default(),
    );
    let tokenizer = Tokenizer::new(Bounded::new(builder), TokenizerOpts::default());
    match prefilter_to_tendril(source) {
        Some(tendril) => run_tendril(tokenizer, tendril),
        None => run(tokenizer, source),
    }
}

#[inline]
fn is_tag_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'>' | b'/')
}

#[inline]
fn starts_with_tag_ci(bytes: &[u8], tag: &[u8]) -> bool {
    bytes.len() > tag.len()
        && bytes[..tag.len()].eq_ignore_ascii_case(tag)
        && is_tag_delim(bytes[tag.len()])
}

/// Scan from after a tag's name (`start`, pointing at whitespace, `/`, or `>`)
/// to its closing `>`, following HTML5 attribute-value quoting rules so `>`
/// inside quoted attribute values (e.g. `</style x=">TAG">`) never prematurely
/// terminates the tag.
#[inline]
fn find_tag_end_from(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let len = bytes.len();
    while i < len {
        // Before attribute name: skip ASCII whitespace and `/`.
        while i < len && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= len {
            return None;
        }
        if bytes[i] == b'>' {
            return Some(i);
        }
        // Per HTML5, the first character of an attribute name is always part of
        // the name (even `=` or a stray quote), ending at whitespace, `/`, `>`, or `=`.
        i += 1;
        while i < len && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'/' | b'>' | b'=')
        {
            i += 1;
        }
        // After attribute name: skip ASCII whitespace.
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            return None;
        }
        if bytes[i] != b'=' {
            continue;
        }
        // Before attribute value: skip `=` and ASCII whitespace.
        i += 1;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            return None;
        }
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let val_start = i + 1;
            let q_limit = (val_start + 24).min(len);
            let mut q = val_start;
            while q < q_limit && bytes[q] != b {
                q += 1;
            }
            if q < q_limit {
                i = q + 1;
            } else {
                let end_rel = memchr(b, &bytes[q..])?;
                i = q + end_rel + 1;
            }
        } else if b == b'>' {
            return Some(i);
        } else {
            // Unquoted attribute value: advance until ASCII whitespace or `>`
            // so `="` inside an unquoted value cannot start a quoted string.
            i += 1;
            while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                i += 1;
            }
        }
    }
    None
}

/// Find the closing `>` of an opening tag starting at `start` (pointing at `<`),
/// following HTML5 attribute-value quoting rules: quotes only start immediately
/// after `=` (plus optional ASCII whitespace), so stray quotes such as
/// `<style type="text/css"">` never swallow the document.
#[inline]
fn find_tag_end(bytes: &[u8], start: usize) -> Option<usize> {
    // Fast path: skip the tag name inline. Most HTML tags (`<p>`, `<b>`, `<li>`,
    // `<div>`, `<td>`, `<tr>`, `<h2>`, `<br/>`) carry no attributes at all.
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'>' {
            return Some(i);
        }
        if b == b'/' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                return Some(i + 1);
            }
            break;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            break;
        }
        i += 1;
    }
    find_tag_end_from(bytes, i)
}

/// Find the end of an HTML5 comment starting at `lt` (where `bytes[lt..lt+4] == b"<!--"`).
/// Handles the abrupt-closing forms `<!-->` and `<!--->` as well as `-->` and `--!>`.
/// Returns `(body_end, after_comment)`.
fn find_comment_end(bytes: &[u8], lt: usize) -> Option<(usize, usize)> {
    let body_start = lt + 4;
    if body_start >= bytes.len() {
        return None;
    }
    if bytes[body_start] == b'>' {
        return Some((body_start, body_start + 1));
    }
    if body_start + 1 < bytes.len() && bytes[body_start] == b'-' && bytes[body_start + 1] == b'>' {
        return Some((body_start, body_start + 2));
    }
    let mut pos = body_start;
    while pos + 2 < bytes.len() {
        let rel = memmem::find(&bytes[pos..], b"--")?;
        let at = pos + rel;
        if let Some(&after_dashes) = bytes.get(at + 2) {
            if after_dashes == b'>' {
                return Some((at, at + 3));
            }
            if after_dashes == b'!' && bytes.get(at + 3) == Some(&b'>') {
                return Some((at, at + 4));
            }
        }
        pos = at + 1;
    }
    None
}

/// Find the closing `</script>` tag following HTML5 script-data, script-data-escaped
/// (`<!-- ... -->`), and script-data-double-escaped (`<script ...></script>` inside
/// `<!-- ... -->`) tokenizer states. Returns `(close_tag_start, after_close_gt)`.
fn find_script_end(bytes: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut pos = from;
    let mut escaped = false;
    let mut double_escaped = false;
    while pos < bytes.len() {
        let next_pos = if escaped {
            memchr::memchr2(b'<', b'-', &bytes[pos..])
        } else {
            memchr(b'<', &bytes[pos..])
        };
        let rel = next_pos?;
        let at = pos + rel;
        if bytes[at] == b'-' {
            if at + 2 < bytes.len() && bytes[at + 1] == b'-' && bytes[at + 2] == b'>' {
                escaped = false;
                double_escaped = false;
                pos = at + 3;
            } else {
                pos = at + 1;
            }
            continue;
        }
        // `bytes[at] == b'<'`
        if !escaped
            && at + 3 < bytes.len()
            && bytes[at + 1] == b'!'
            && bytes[at + 2] == b'-'
            && bytes[at + 3] == b'-'
        {
            escaped = true;
            pos = at + 4;
            continue;
        }
        if escaped
            && !double_escaped
            && at + 8 <= bytes.len()
            && bytes[at + 1..at + 7].eq_ignore_ascii_case(b"script")
            && is_tag_delim(bytes[at + 7])
        {
            double_escaped = true;
            pos = at + 7;
            continue;
        }
        if at + 9 <= bytes.len()
            && bytes[at + 1] == b'/'
            && bytes[at + 2..at + 8].eq_ignore_ascii_case(b"script")
        {
            let after_name = at + 8;
            let delim = bytes[after_name];
            if delim == b'>' || delim.is_ascii_whitespace() || delim == b'/' {
                if double_escaped {
                    double_escaped = false;
                    pos = after_name;
                    continue;
                }
                if delim == b'>' {
                    return Some((at, after_name + 1));
                }
                if let Some(gt) = find_tag_end_from(bytes, after_name) {
                    return Some((at, gt + 1));
                }
                return None;
            }
        }
        pos = at + 1;
    }
    None
}

/// Find the byte offset of the first case-insensitive closing tag `</tag...>`
/// in `bytes[from..]`. Returns `(close_tag_start, after_close_gt)`.
fn find_closing_tag_ci(bytes: &[u8], from: usize, tag: &[u8]) -> Option<(usize, usize)> {
    let mut pos = from;
    let min_len = 2 + tag.len() + 1;
    while pos + min_len <= bytes.len() {
        let rel = memchr(b'<', &bytes[pos..])?;
        let lt = pos + rel;
        if lt + min_len <= bytes.len()
            && bytes[lt + 1] == b'/'
            && bytes[lt + 2..lt + 2 + tag.len()].eq_ignore_ascii_case(tag)
        {
            let after_name = lt + 2 + tag.len();
            if bytes[after_name] == b'>' {
                return Some((lt, after_name + 1));
            }
            if bytes[after_name].is_ascii_whitespace() || bytes[after_name] == b'/' {
                if let Some(gt) = find_tag_end_from(bytes, after_name) {
                    return Some((lt, gt + 1));
                }
                return None;
            }
        }
        pos = lt + 1;
    }
    None
}

#[inline]
fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let first_lo = needle[0].to_ascii_lowercase();
    let first_hi = needle[0].to_ascii_uppercase();
    let limit = haystack.len() - needle.len() + 1;
    let mut i = 0;
    while i < limit {
        let next = if first_lo == first_hi {
            memchr(first_lo, &haystack[i..limit])
        } else {
            memchr::memchr2(first_lo, first_hi, &haystack[i..limit])
        };
        let Some(rel) = next else {
            return false;
        };
        let pos = i + rel;
        if haystack[pos..pos + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
        i = pos + 1;
    }
    false
}

/// Check if an opening `<math ...>` tag carries a trustworthy non-empty `alttext`
/// attribute that can safely replace the MathML presentation tree without losing
/// structure. Matches `super::math::is_trustworthy_latex_attribute`.
fn math_has_trustworthy_alttext(open_tag: &[u8], inner: &[u8]) -> bool {
    let Some(val) = extract_attr_value(open_tag, b"alttext") else {
        return false;
    };
    // Defer entity-encoded `alttext` (e.g. `a&#47;b`) to `html5ever` so raw `&`
    // never tricks `is_trustworthy_latex_attribute` into accepting flat text.
    if memchr(b'&', val).is_some() {
        return false;
    }
    let Ok(text) = std::str::from_utf8(val) else {
        return false;
    };
    let has_complex = contains_ascii_ci(inner, b"<mfrac")
        || contains_ascii_ci(inner, b"<msqrt")
        || contains_ascii_ci(inner, b"<mroot")
        || contains_ascii_ci(inner, b"<msub")
        || contains_ascii_ci(inner, b"<msup")
        || contains_ascii_ci(inner, b"<msubsup")
        || contains_ascii_ci(inner, b"<munder")
        || contains_ascii_ci(inner, b"<mover")
        || contains_ascii_ci(inner, b"<munderover")
        || contains_ascii_ci(inner, b"<mtable")
        || contains_ascii_ci(inner, b"<mmultiscripts");
    super::math::is_trustworthy_latex_attribute(text, has_complex)
}

enum TexAnnotation<'a> {
    Found(&'a [u8]),
    /// Entity-encoded `encoding`, unclosed `<annotation>`, nested markup, or
    /// entity-only body: defer the whole `<math>` element to `html5ever` rather
    /// than falling through to `alttext` or rescans.
    Ambiguous,
    None,
}

/// Whether `body` contains at least one non-whitespace byte outside HTML
/// character references (`&...;`). Ensures entity-only bodies like `&nbsp;`
/// defer to `html5ever` while preserving real TeX bodies containing `&amp;`.
fn has_visible_non_entity_byte(body: &[u8]) -> bool {
    let mut i = 0;
    while i < body.len() {
        let b = body[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'&'
            && let Some(semi) = memchr(b';', &body[i + 1..body.len().min(i + 34)])
            && semi > 0
            && body[i + 1..i + 1 + semi]
                .iter()
                .all(|c| c.is_ascii_alphanumeric() || *c == b'#')
        {
            i = i + 1 + semi + 1;
            continue;
        }
        return true;
    }
    false
}

/// Extract the `<annotation encoding="application/x-tex">...</annotation>` slice
/// from a `<math>` inner body if present and unambiguous (strictly O(N)).
/// Matches the exact encoding allowlist checked by `math_expression` in `html.rs`.
fn extract_tex_annotation(inner: &[u8]) -> TexAnnotation<'_> {
    let mut pos = 0;
    let mut cached_close: Option<(usize, usize)> = None;
    while pos + 12 < inner.len() {
        let Some(rel) = memchr(b'<', &inner[pos..]) else {
            return TexAnnotation::None;
        };
        let lt = pos + rel;
        if starts_with_tag_ci(&inner[lt + 1..], b"annotation") {
            let Some(gt) = find_tag_end(inner, lt) else {
                return TexAnnotation::Ambiguous;
            };
            let open = &inner[lt..=gt];
            if let Some(enc) = extract_attr_value(open, b"encoding").map(|enc| enc.trim_ascii()) {
                if memchr(b'&', enc).is_some() {
                    return TexAnnotation::Ambiguous;
                }
                let is_tex = enc.eq_ignore_ascii_case(b"application/x-tex")
                    || enc.eq_ignore_ascii_case(b"application/x-latex")
                    || enc.eq_ignore_ascii_case(b"text/tex");
                if is_tex {
                    let close = if let Some((cs, ce)) = cached_close
                        && gt < cs
                    {
                        Some((cs, ce))
                    } else {
                        let found = find_closing_tag_ci(inner, gt + 1, b"annotation");
                        cached_close = found;
                        found
                    };
                    let Some((close_start, close_end)) = close else {
                        // Unclosed `<annotation>`: bail immediately so repeated
                        // unclosed `<annotation>` tags scan strictly in O(N).
                        return TexAnnotation::Ambiguous;
                    };
                    let body = &inner[gt + 1..close_start];
                    if memchr(b'<', body).is_some() {
                        return TexAnnotation::Ambiguous;
                    }
                    if body.iter().any(|b| !b.is_ascii_whitespace()) {
                        if memchr(b'&', body).is_some() && !has_visible_non_entity_byte(body) {
                            return TexAnnotation::Ambiguous;
                        }
                        return TexAnnotation::Found(&inner[lt..close_end]);
                    }
                    pos = close_end;
                    continue;
                }
            }
            pos = gt + 1;
        } else {
            pos = lt + 1;
        }
    }
    TexAnnotation::None
}

enum BalancedClose {
    Found(usize),
    DepthExceeded,
    Eof,
}

/// Find a balanced closing tag `</tag>` for an element opened at `after_open`
/// (allowing nested `<tag ...>` / `</tag>` up to depth 64). Returns the byte
/// offset right after the matching `>`, or distinguishes depth overflow from EOF
/// so callers can memoize missing closers in strictly linear time.
fn find_balanced_closing_tag_ci(bytes: &[u8], after_open: usize, tag: &[u8]) -> BalancedClose {
    let mut pos = after_open;
    let mut depth = 1usize;
    let min_close = 2 + tag.len() + 1;
    while pos + min_close <= bytes.len() {
        let Some(rel) = memchr(b'<', &bytes[pos..]) else {
            return BalancedClose::Eof;
        };
        let lt = pos + rel;
        if lt + 2 >= bytes.len() {
            return BalancedClose::Eof;
        }
        if bytes[lt + 1] == b'!' {
            if lt + 4 <= bytes.len() && bytes[lt + 2] == b'-' && bytes[lt + 3] == b'-' {
                let Some((_, after)) = find_comment_end(bytes, lt) else {
                    return BalancedClose::Eof;
                };
                pos = after;
                continue;
            }
            let Some(gt_rel) = memchr(b'>', &bytes[lt + 2..]) else {
                return BalancedClose::Eof;
            };
            pos = lt + 2 + gt_rel + 1;
            continue;
        }
        if bytes[lt + 1] == b'/' {
            if lt + min_close <= bytes.len()
                && bytes[lt + 2..lt + 2 + tag.len()].eq_ignore_ascii_case(tag)
            {
                let after_name = lt + 2 + tag.len();
                let end_gt = if bytes[after_name] == b'>' {
                    after_name + 1
                } else if bytes[after_name].is_ascii_whitespace() || bytes[after_name] == b'/' {
                    let Some(gt) = find_tag_end_from(bytes, after_name) else {
                        return BalancedClose::Eof;
                    };
                    gt + 1
                } else {
                    pos = lt + 2;
                    continue;
                };
                depth -= 1;
                if depth == 0 {
                    return BalancedClose::Found(end_gt);
                }
                pos = end_gt;
                continue;
            }
        } else if starts_with_tag_ci(&bytes[lt + 1..], tag) {
            if let Some(gt) = find_tag_end(bytes, lt) {
                if bytes[gt.saturating_sub(1)] != b'/' {
                    depth += 1;
                    if depth > 64 {
                        return BalancedClose::DepthExceeded;
                    }
                }
                pos = gt + 1;
                continue;
            }
            return BalancedClose::Eof;
        } else if bytes[lt + 1].is_ascii_alphabetic() {
            let rest = &bytes[lt + 1..];
            let Some(gt) = find_tag_end(bytes, lt) else {
                return BalancedClose::Eof;
            };
            if starts_with_tag_ci(rest, b"script") {
                let Some((_, after)) = find_script_end(bytes, gt + 1) else {
                    return BalancedClose::Eof;
                };
                pos = after;
                continue;
            }
            if starts_with_tag_ci(rest, b"plaintext") {
                return BalancedClose::Eof;
            }
            const RAW_TAGS: &[&[u8]] = &[
                b"style",
                b"textarea",
                b"title",
                b"xmp",
                b"noscript",
                b"iframe",
                b"noembed",
                b"noframes",
            ];
            if let Some(&raw) = RAW_TAGS.iter().find(|raw| starts_with_tag_ci(rest, raw)) {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, raw) else {
                    return BalancedClose::Eof;
                };
                pos = after;
                continue;
            }
            pos = gt + 1;
            continue;
        }
        pos = lt + 2;
    }
    BalancedClose::Eof
}

/// Extract the unquoted or quoted ASCII value of `attr_name` from an opening tag,
/// strictly respecting HTML5 attribute-value quoting boundaries so text inside
/// another attribute's value can never masquerade as an attribute.
fn extract_attr_value<'a>(open_tag: &'a [u8], attr_name: &[u8]) -> Option<&'a [u8]> {
    if attr_name.is_empty() || open_tag.len() <= attr_name.len() + 2 {
        return None;
    }
    let len = open_tag.len();
    let mut i = 1usize;
    // Skip tag name.
    while i < len && !is_tag_delim(open_tag[i]) {
        i += 1;
    }
    while i < len {
        // Skip whitespace and stray `/`.
        while i < len && (open_tag[i].is_ascii_whitespace() || open_tag[i] == b'/') {
            i += 1;
        }
        if i >= len || open_tag[i] == b'>' {
            return None;
        }
        let name_start = i;
        // Consume the first character as part of the attribute name (per HTML5,
        // even `=` at the start of an attribute name is part of the name).
        i += 1;
        while i < len
            && !open_tag[i].is_ascii_whitespace()
            && !matches!(open_tag[i], b'=' | b'/' | b'>')
        {
            i += 1;
        }
        let name = &open_tag[name_start..i];
        while i < len && open_tag[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || open_tag[i] != b'=' {
            continue;
        }
        i += 1;
        while i < len && open_tag[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || open_tag[i] == b'>' {
            return None;
        }
        let q = open_tag[i];
        let val = if q == b'"' || q == b'\'' {
            let val_start = i + 1;
            let end_rel = memchr(q, &open_tag[val_start..])?;
            i = val_start + end_rel + 1;
            &open_tag[val_start..val_start + end_rel]
        } else {
            let val_start = i;
            while i < len && !open_tag[i].is_ascii_whitespace() && open_tag[i] != b'>' {
                i += 1;
            }
            &open_tag[val_start..i]
        };
        if name.eq_ignore_ascii_case(attr_name) {
            return Some(val);
        }
    }
    None
}

/// Whether a `role="tabpanel"` id names an auxiliary UI tab (matching `article.rs`).
fn is_aux_tabpanel_id(id: &[u8]) -> bool {
    id.split(|b| !b.is_ascii_alphanumeric()).any(|tok| {
        const AUX: &[&[u8]] = &[
            b"history",
            b"files",
            b"security",
            b"metadata",
            b"toc",
            b"pref",
            b"prefs",
            b"popular",
            b"trending",
            b"comments",
            b"related",
        ];
        AUX.iter().any(|kw| tok.eq_ignore_ascii_case(kw))
    })
}

/// Collect `(active_tab_ids, inactive_tab_ids, has_active_tab)` in a single
/// tag-aware pass over the document, strictly skipping HTML comments, raw-text
/// elements (`<script>`, `<style>`, `<textarea>`, `<title>`, `<xmp>`,
/// `<noscript>`, `<iframe>`, `<noembed>`, `<noframes>`, `<plaintext>`), and
/// inert/code subtrees (`<template>`, `<pre>`, `<code>`) so commented-out or
/// script-embedded tab controls can never delete live tabpanels.
fn collect_tab_controls(
    bytes: &[u8],
) -> (
    std::collections::HashSet<&[u8]>,
    std::collections::HashSet<&[u8]>,
    bool,
) {
    let mut active = std::collections::HashSet::new();
    let mut inactive = std::collections::HashSet::new();
    let mut has_active_tab = false;
    let mut inert_depth = 0usize;
    let mut pos = 0usize;
    while pos + 2 < bytes.len() {
        let Some(rel) = memchr(b'<', &bytes[pos..]) else {
            break;
        };
        let lt = pos + rel;
        if lt + 2 >= bytes.len() {
            break;
        }
        let next = bytes[lt + 1];
        if next == b'!' {
            if lt + 4 <= bytes.len() && bytes[lt + 2] == b'-' && bytes[lt + 3] == b'-' {
                let Some((_, after)) = find_comment_end(bytes, lt) else {
                    break;
                };
                pos = after;
                continue;
            }
            let Some(gt_rel) = memchr(b'>', &bytes[lt + 2..]) else {
                break;
            };
            pos = lt + 2 + gt_rel + 1;
            continue;
        }
        if next == b'/' {
            let rest = &bytes[lt + 2..];
            if inert_depth > 0
                && (starts_with_tag_ci(rest, b"template")
                    || starts_with_tag_ci(rest, b"pre")
                    || starts_with_tag_ci(rest, b"code"))
            {
                inert_depth -= 1;
            }
            if bytes[lt + 2].is_ascii_alphabetic() {
                let mut j = lt + 2;
                while j < bytes.len() && !is_tag_delim(bytes[j]) {
                    j += 1;
                }
                let Some(gt) = find_tag_end_from(bytes, j) else {
                    break;
                };
                pos = gt + 1;
            } else {
                let Some(gt_rel) = memchr(b'>', &bytes[lt + 2..]) else {
                    break;
                };
                pos = lt + 2 + gt_rel + 1;
            }
            continue;
        }
        if !next.is_ascii_alphabetic() {
            pos = lt + 1;
            continue;
        }
        let Some(gt) = find_tag_end(bytes, lt) else {
            break;
        };
        let rest = &bytes[lt + 1..];
        let first_lo = next.to_ascii_lowercase();
        let self_closing = bytes[gt.saturating_sub(1)] == b'/';
        match first_lo {
            b's' if starts_with_tag_ci(rest, b"script") => {
                let Some((_, after)) = find_script_end(bytes, gt + 1) else {
                    break;
                };
                pos = after;
                continue;
            }
            b's' if starts_with_tag_ci(rest, b"style") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"style") else {
                    break;
                };
                pos = after;
                continue;
            }
            b't' if starts_with_tag_ci(rest, b"textarea") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"textarea") else {
                    break;
                };
                pos = after;
                continue;
            }
            b't' if starts_with_tag_ci(rest, b"title") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"title") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'x' if starts_with_tag_ci(rest, b"xmp") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"xmp") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noscript") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noscript") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'i' if starts_with_tag_ci(rest, b"iframe") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"iframe") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noembed") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noembed") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noframes") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noframes") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'p' if starts_with_tag_ci(rest, b"plaintext") => break,
            b't' if starts_with_tag_ci(rest, b"template") => {
                if !self_closing {
                    inert_depth += 1;
                }
                pos = gt + 1;
                continue;
            }
            b'p' if starts_with_tag_ci(rest, b"pre") => {
                if !self_closing {
                    inert_depth += 1;
                }
                pos = gt + 1;
                continue;
            }
            b'c' if starts_with_tag_ci(rest, b"code") => {
                if !self_closing {
                    inert_depth += 1;
                }
                pos = gt + 1;
                continue;
            }
            _ => {}
        }
        if inert_depth == 0 {
            let tag = &bytes[lt..=gt];
            if contains_ascii_ci(tag, b"aria-selected")
                && let Some(sel) = extract_attr_value(tag, b"aria-selected")
            {
                let s = sel.trim_ascii();
                let is_tab = extract_attr_value(tag, b"role")
                    .is_some_and(|r| r.trim_ascii().eq_ignore_ascii_case(b"tab"));
                let panel_id = extract_attr_value(tag, b"aria-controls")
                    .map(|v| v.trim_ascii())
                    .filter(|id| !id.is_empty() && id.len() <= 96 && memchr(b'&', id).is_none());
                if s.eq_ignore_ascii_case(b"true") {
                    if is_tab {
                        has_active_tab = true;
                    }
                    if let Some(id) = panel_id {
                        active.insert(id);
                    }
                } else if is_tab
                    && s.eq_ignore_ascii_case(b"false")
                    && let Some(id) = panel_id
                {
                    inactive.insert(id);
                }
            }
        }
        pos = gt + 1;
    }
    if !has_active_tab {
        inactive.clear();
    } else {
        // Any panel also controlled by an active tab is never inactive.
        inactive.retain(|id| !active.contains(id));
    }
    let has_live_active = has_active_tab || !active.is_empty();
    (active, inactive, has_live_active)
}

/// Whether `inner` contains a `<p>` element holding >= 10 non-link prose words
/// (ignoring HTML tags and `<a>...</a>` link text), preventing the prefilter
/// from stripping real prose tabs (e.g. a museum `#history` tab) while still
/// stripping UI card/file-table panels (e.g. PyPI `#files`/`#history`).
fn has_prose_paragraph(inner: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 3 < inner.len() {
        let Some(rel) = memchr(b'<', &inner[pos..]) else {
            return false;
        };
        let lt = pos + rel;
        if lt + 2 >= inner.len() {
            return false;
        }
        if starts_with_tag_ci(&inner[lt + 1..], b"p") {
            let Some(gt) = find_tag_end(inner, lt) else {
                return false;
            };
            let Some((close_start, after)) = find_closing_tag_ci(inner, gt + 1, b"p") else {
                return true;
            };
            // Count words outside tags and `<a>...</a>` inside `<p>...</p>`.
            let body = &inner[gt + 1..close_start];
            let mut words = 0usize;
            let mut in_word = false;
            let mut in_link = false;
            let mut j = 0usize;
            while j < body.len() {
                let b = body[j];
                if b == b'<' {
                    in_word = false;
                    if j + 2 < body.len() && body[j + 1] == b'/' {
                        if starts_with_tag_ci(&body[j + 2..], b"a") {
                            in_link = false;
                        }
                        if body[j + 2].is_ascii_alphabetic() {
                            let mut k = j + 2;
                            while k < body.len() && !is_tag_delim(body[k]) {
                                k += 1;
                            }
                            if let Some(end_gt) = find_tag_end_from(body, k) {
                                j = end_gt + 1;
                                continue;
                            }
                        } else if let Some(gt_rel) = memchr(b'>', &body[j + 2..]) {
                            j = j + 2 + gt_rel + 1;
                            continue;
                        }
                        break;
                    } else if j + 1 < body.len() && body[j + 1].is_ascii_alphabetic() {
                        if starts_with_tag_ci(&body[j + 1..], b"a") {
                            in_link = true;
                        }
                        if let Some(end_gt) = find_tag_end(body, j) {
                            j = end_gt + 1;
                            continue;
                        }
                        break;
                    }
                    j += 1;
                    continue;
                }
                if !in_link {
                    if b < 0x80 {
                        if b.is_ascii_alphanumeric() || b == b'_' {
                            if !in_word {
                                in_word = true;
                                words += 1;
                                if words >= 10 {
                                    return true;
                                }
                            }
                        } else {
                            in_word = false;
                        }
                    } else {
                        let width = match b {
                            0xc2..=0xdf => 2,
                            0xe0..=0xef => 3,
                            0xf0..=0xf4 => 4,
                            _ => 0,
                        };
                        if width > 0
                            && j + width <= body.len()
                            && let Ok(s) = std::str::from_utf8(&body[j..j + width])
                            && let Some(ch) = s.chars().next()
                        {
                            let is_cjk = matches!(
                                ch as u32,
                                0x3040..=0x30ff
                                    | 0x3400..=0x4dbf
                                    | 0x4e00..=0x9fff
                                    | 0xac00..=0xd7af
                                    | 0xf900..=0xfaff
                                    | 0x20000..=0x2a6df
                            );
                            if is_cjk {
                                words += 1;
                                if words >= 10 {
                                    return true;
                                }
                                in_word = false;
                            } else if ch.is_alphanumeric() {
                                if !in_word {
                                    in_word = true;
                                    words += 1;
                                    if words >= 10 {
                                        return true;
                                    }
                                }
                            } else {
                                in_word = false;
                            }
                            j += width;
                            continue;
                        }
                        in_word = false;
                    }
                }
                j += 1;
            }
            pos = after;
            continue;
        }
        if inner[lt + 1].is_ascii_alphabetic() {
            let Some(gt) = find_tag_end(inner, lt) else {
                return false;
            };
            pos = gt + 1;
            continue;
        }
        pos = lt + 2;
    }
    false
}

/// Single-pass check whether a chrome block (`<nav>`, print-hidden `<aside>`,
/// `<header role="banner">`, `<footer role="contentinfo">`, or inactive
/// tabpanel) is safe to strip before `html5ever`. Rejects blocks containing
/// `<main`, `<article`, `<h1`, `<script`, `<template`, optional `<pre` or
/// `<h2..h6`, or React streaming SSR slot ids (`id="B:`/`id="S:`/`id="P:`).
fn is_safe_chrome_block_opts(inner: &[u8], forbid_pre: bool, forbid_any_heading: bool) -> bool {
    let mut pos = 0usize;
    while pos + 2 < inner.len() {
        let Some(rel) = memchr(b'<', &inner[pos..]) else {
            break;
        };
        let lt = pos + rel;
        if lt + 2 >= inner.len() {
            break;
        }
        let b1 = inner[lt + 1].to_ascii_lowercase();
        let rest = &inner[lt + 1..];
        match b1 {
            b'm' if starts_with_tag_ci(rest, b"main") => return false,
            b'a' if starts_with_tag_ci(rest, b"article") => return false,
            b's' if starts_with_tag_ci(rest, b"script") => return false,
            b't' if starts_with_tag_ci(rest, b"template") => return false,
            b'p' if forbid_pre && starts_with_tag_ci(rest, b"pre") => return false,
            b'h' if rest.len() >= 3
                && is_tag_delim(rest[2])
                && (rest[1] == b'1' || (forbid_any_heading && matches!(rest[1], b'2'..=b'6'))) =>
            {
                return false;
            }
            b'd' if starts_with_tag_ci(rest, b"div") => {
                // Reject React/Next streaming SSR swap containers (`<div hidden id="S:0">`).
                if let Some(gt) = find_tag_end(inner, lt) {
                    if let Some(id) = extract_attr_value(&inner[lt..=gt], b"id")
                        && id.len() >= 2
                        && matches!(id[0], b'B' | b'S' | b'P')
                        && id[1] == b':'
                    {
                        return false;
                    }
                    pos = gt + 1;
                    continue;
                }
                break;
            }
            _ => {}
        }
        if inner[lt + 1].is_ascii_alphabetic() {
            if let Some(gt) = find_tag_end(inner, lt) {
                pos = gt + 1;
                continue;
            }
            break;
        }
        pos = lt + 2;
    }
    true
}

#[inline]
fn is_safe_chrome_block(inner: &[u8]) -> bool {
    is_safe_chrome_block_opts(inner, false, false)
}

/// Single-pass inspection of `<svg>` inner markup: returns `(has_nested_svg, is_pure_icon)`.
fn inspect_svg_inner(inner: &[u8], aria_hidden: bool) -> (bool, bool) {
    let mut has_text_or_title = false;
    let mut pos = 0usize;
    while pos + 4 < inner.len() {
        let Some(rel) = memchr(b'<', &inner[pos..]) else {
            break;
        };
        let lt = pos + rel;
        if lt + 4 >= inner.len() {
            break;
        }
        let rest = &inner[lt + 1..];
        match rest[0].to_ascii_lowercase() {
            b's' if starts_with_tag_ci(rest, b"svg") => {
                return (true, false);
            }
            b't' if starts_with_tag_ci(rest, b"text")
                || starts_with_tag_ci(rest, b"tspan")
                || (!aria_hidden && starts_with_tag_ci(rest, b"title")) =>
            {
                has_text_or_title = true;
            }
            b'f' if starts_with_tag_ci(rest, b"foreignobject") => {
                has_text_or_title = true;
            }
            _ => {}
        }
        pos = lt + 2;
    }
    (false, !has_text_or_title)
}

/// Whether an inline `<script>` tag can be safely skipped before HTML parsing.
/// Preserves ALL JSON/LD/math/hydration/streaming scripts and any script with
/// `src`, `data-*`, entity-encoded/non-JS `type`, or data-bearing `id` attributes.
fn is_skippable_script(open_tag: &[u8], body: &[u8]) -> bool {
    if body.len() < 128 {
        return false;
    }
    // Keep any script with `src`, `data-`, or raw JSON/math-tex markers.
    if extract_attr_value(open_tag, b"src").is_some()
        || contains_ascii_ci(open_tag, b"data-")
        || contains_ascii_ci(open_tag, b"json")
        || contains_ascii_ci(open_tag, b"math/tex")
    {
        return false;
    }
    // Keep any script whose `type` contains HTML entities (e.g.
    // `type = "application/ld+js&#111;n"`) or is not a standard executable JS type.
    if let Some(ty) = extract_attr_value(open_tag, b"type") {
        if memchr(b'&', ty).is_some() {
            return false;
        }
        let mime = ty.split(|&b| b == b';').next().unwrap_or(ty).trim_ascii();
        let is_js_type = mime.is_empty()
            || mime.eq_ignore_ascii_case(b"module")
            || mime.eq_ignore_ascii_case(b"text/javascript")
            || mime.eq_ignore_ascii_case(b"application/javascript")
            || mime.eq_ignore_ascii_case(b"text/ecmascript")
            || mime.eq_ignore_ascii_case(b"application/ecmascript")
            || mime.eq_ignore_ascii_case(b"text/x-javascript")
            || mime.eq_ignore_ascii_case(b"application/x-javascript")
            || mime.eq_ignore_ascii_case(b"text/javascript1.0")
            || mime.eq_ignore_ascii_case(b"text/javascript1.1")
            || mime.eq_ignore_ascii_case(b"text/javascript1.2")
            || mime.eq_ignore_ascii_case(b"text/javascript1.3")
            || mime.eq_ignore_ascii_case(b"text/javascript1.4")
            || mime.eq_ignore_ascii_case(b"text/javascript1.5");
        if !is_js_type {
            return false;
        }
    }
    // Preserve scripts whose `id` looks like embedded state/data (e.g. `js-initialData`,
    // `__NEXT_DATA__`, `initial-state`, `preloads-json`, `markitai-*`), while allowing
    // ordinary JS/analytics bundles with arbitrary ids (e.g. `id="gu"`, `id="google_analytics"`)
    // to be filtered by `KEEP_RE`.
    if let Some(id) = extract_attr_value(open_tag, b"id") {
        let is_data_id = contains_ascii_ci(id, b"data")
            || contains_ascii_ci(id, b"state")
            || contains_ascii_ci(id, b"initial")
            || contains_ascii_ci(id, b"preload")
            || contains_ascii_ci(id, b"markitai")
            || contains_ascii_ci(id, b"next")
            || contains_ascii_ci(id, b"nuxt")
            || contains_ascii_ci(id, b"apollo")
            || contains_ascii_ci(id, b"remix")
            || contains_ascii_ci(id, b"props")
            || contains_ascii_ci(id, b"json")
            || contains_ascii_ci(id, b"hydrat");
        if is_data_id {
            return false;
        }
    }
    // Single-pass Aho-Corasick / Teddy SIMD scan for all hydration, embedded
    // article JSON, and React/Next/TanStack streaming SSR swap markers.
    // Note: React Fizz slot IDs are quoted hex (`"B:0"`, `"S:1"`, `"P:2"`),
    // never bare `P:`/`S:` (which falsely match every `http:`/`https:` URL in JS).
    static KEEP_RE: std::sync::OnceLock<regex::bytes::Regex> = std::sync::OnceLock::new();
    let re = KEEP_RE.get_or_init(|| {
        regex::bytes::Regex::new(
            r#"_preloads|__INITIAL_STATE__|initialState|ytInitial|initialData|videoDetails|captionTracks|video\.twimg\.com|video_info|NEXT_DATA|__next_f|\$R\[|\$RC|\$RS|\$RX|tsr|body_html|bodyHTML|articleBody|window\.__|getElementById|replaceChild|insertBefore|render_data|SSR_DATA|NUXT|APOLLO|partnereventstore|issueViewer|pullRequestsLayout|tweet_results|NoteTweet|msg_title|\bct\s*=\s*["']?\d{9,10}|["'](?:B|S|P):[0-9a-fA-F]"#,
        )
        .expect("static keep-script regex")
    });
    !re.is_match(body)
}

/// Single-pass SIMD extraction pre-filter that removes non-content bloat
/// (`<style>`, balanced `<nav>`/`<select>`/header-banner/contentinfo-footer,
/// ordinary HTML comments, icon `<svg>` internals, TeX-annotated `<math>`
/// MathML trees, inactive auxiliary tabpanels, `<clipboard-copy>`, pure
/// executable non-data `<script>` bodies, non-essential `<link>` tags, and
/// leaf LaTeXML `ltx_text` spans) before `html5ever` runs.
/// Writes directly into a `StrTendril` (zero second copy) and returns `None`
/// with zero allocation when unchanged.
fn prefilter_to_tendril(source: &str) -> Option<StrTendril> {
    let bytes = source.as_bytes();
    if bytes.len() < 512 {
        return None;
    }

    static TABPANEL_FINDER: std::sync::OnceLock<memmem::Finder<'static>> =
        std::sync::OnceLock::new();
    let maybe_tabpanels = TABPANEL_FINDER
        .get_or_init(|| memmem::Finder::new(b"tabpanel"))
        .find(bytes)
        .is_some()
        && (memmem::find(bytes, b"aria-selected=\"true\"").is_some()
            || memmem::find(bytes, b"aria-selected='true'").is_some()
            || memmem::find(bytes, b"aria-selected=true").is_some())
        && (memmem::find(bytes, b"aria-selected=\"false\"").is_some()
            || memmem::find(bytes, b"aria-selected='false'").is_some()
            || memmem::find(bytes, b"aria-selected=false").is_some());
    let (active_tabs, inactive_tabs, has_live_active_tab) = if maybe_tabpanels {
        collect_tab_controls(bytes)
    } else {
        (
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
            false,
        )
    };
    let maybe_tabpanels = maybe_tabpanels && has_live_active_tab;
    let check_divs = maybe_tabpanels || memmem::find(bytes, b"data-preloaded").is_some();
    // LaTeXML documents declare `LaTeXML` or `ltx_` classes in the opening `<head>`/`<body>`.
    let head_prefix = &bytes[..bytes.len().min(8192)];
    let maybe_ltx_text = memmem::find(head_prefix, b"LaTeXML").is_some()
        || memmem::find(head_prefix, b"ltx_").is_some();

    let mut out: Option<StrTendril> = None;
    let new_buf =
        |len: usize| -> StrTendril { StrTendril::with_capacity(len.min(u32::MAX as usize) as u32) };
    let mut copy_from = 0usize;
    let mut pos = 0usize;
    let mut protected_depth: usize = 0;

    // Per-tag missing-closer bitmask: once a closer search hits EOF, never rescan
    // the remainder of the document for that tag (guarantees strictly O(n) runtime).
    const NO_SELECT: u32 = 1 << 0;
    const NO_NAV: u32 = 1 << 1;
    const NO_CLIPBOARD: u32 = 1 << 2;
    const NO_BUTTON: u32 = 1 << 3;
    const NO_HEADER: u32 = 1 << 4;
    const NO_FOOTER: u32 = 1 << 5;
    const NO_DIV: u32 = 1 << 6;
    const NO_SECTION: u32 = 1 << 7;
    const NO_SVG: u32 = 1 << 8;
    const NO_MATH: u32 = 1 << 9;
    let mut no_closer: u32 = 0;
    let mut cached_select_close: Option<(usize, usize)> = None;
    let mut cached_button_close: Option<(usize, usize)> = None;
    let mut cached_svg_close: Option<(usize, usize)> = None;
    let mut cached_math_close: Option<(usize, usize)> = None;
    let next_closer = |from: usize,
                       tag: &[u8],
                       no_closer: &mut u32,
                       bit: u32,
                       cache: &mut Option<(usize, usize)>|
     -> Option<(usize, usize)> {
        if (*no_closer & bit) != 0 {
            return None;
        }
        if let Some((cs, after)) = *cache {
            if from <= cs {
                return Some((cs, after));
            }
            *cache = None;
        }
        match find_closing_tag_ci(bytes, from, tag) {
            Some(found) => {
                *cache = Some(found);
                Some(found)
            }
            None => {
                *no_closer |= bit;
                None
            }
        }
    };

    while pos < bytes.len() {
        let Some(rel) = memchr(b'<', &bytes[pos..]) else {
            break;
        };
        let lt = pos + rel;
        if lt + 2 >= bytes.len() {
            break;
        }
        let next = bytes[lt + 1];

        // Closing tags `</...>`: update protected depth and skip to closing `>`.
        if next == b'/' {
            if protected_depth > 0 {
                let rest = &bytes[lt + 2..];
                if starts_with_tag_ci(rest, b"pre") || starts_with_tag_ci(rest, b"code") {
                    protected_depth -= 1;
                }
            }
            if bytes[lt + 2].is_ascii_alphabetic() {
                let mut j = lt + 2;
                while j < bytes.len() && !is_tag_delim(bytes[j]) {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'>' {
                    pos = j + 1;
                } else {
                    let Some(gt) = find_tag_end_from(bytes, j) else {
                        break;
                    };
                    pos = gt + 1;
                }
            } else {
                let Some(gt_rel) = memchr(b'>', &bytes[lt + 2..]) else {
                    break;
                };
                pos = lt + 2 + gt_rel + 1;
            }
            continue;
        }

        // Markup declarations / HTML5 comments (`<!-- ... -->`, `<!-->`, `<!--->`, `--!>`).
        if next == b'!' {
            if lt + 4 <= bytes.len() && bytes[lt + 2] == b'-' && bytes[lt + 3] == b'-' {
                let Some((body_end, after)) = find_comment_end(bytes, lt) else {
                    // Unclosed HTML5 comment consumes to EOF.
                    break;
                };
                if protected_depth == 0 {
                    let comment_body = &bytes[lt + 4..body_end];
                    let keep = comment_body.starts_with(b"$")
                        || comment_body.starts_with(b"/")
                        || (lt < 4096 && contains_ascii_ci(comment_body, b"saved from url="));
                    if !keep && after - lt >= 12 {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        copy_from = after;
                    }
                }
                pos = after;
                continue;
            }
            let Some(gt_rel) = memchr(b'>', &bytes[lt + 2..]) else {
                break;
            };
            pos = lt + 2 + gt_rel + 1;
            continue;
        }

        // Non-tag `<` (e.g. `a < b`, `<?xml ...>`): advance past `<`.
        if !next.is_ascii_alphabetic() {
            pos = lt + 1;
            continue;
        }

        // Locate the real end of every opening tag once up front (strictly O(n),
        // prevents markup inside quoted attributes from ever being seen as tags).
        let Some(gt) = find_tag_end(bytes, lt) else {
            break;
        };
        let rest = &bytes[lt + 1..];
        let first_lo = next.to_ascii_lowercase();
        let self_closing = bytes[gt.saturating_sub(1)] == b'/';

        // HTML5 raw-text / RCDATA elements MUST be scanned to their real closing
        // tag regardless of `protected_depth` or trailing `/` (HTML5 ignores `/`
        // on `<script/>`, `<style/>`, `<textarea/>`, `<title/>`, etc., and `<pre>`/
        // `<code>` are normal elements where `<style>` still opens raw-text mode).
        match first_lo {
            b's' if starts_with_tag_ci(rest, b"script") => {
                let Some((close_start, after)) = find_script_end(bytes, gt + 1) else {
                    break;
                };
                if protected_depth == 0 {
                    let open_tag = &bytes[lt..=gt];
                    let body = &bytes[gt + 1..close_start];
                    if is_skippable_script(open_tag, body) {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        copy_from = after;
                    }
                }
                pos = after;
                continue;
            }
            b's' if starts_with_tag_ci(rest, b"style") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"style") else {
                    break;
                };
                if protected_depth == 0 {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    copy_from = after;
                }
                pos = after;
                continue;
            }
            b't' if starts_with_tag_ci(rest, b"textarea") => {
                let Some((close_start, after)) = find_closing_tag_ci(bytes, gt + 1, b"textarea")
                else {
                    break;
                };
                if protected_depth == 0 && close_start.saturating_sub(gt + 1) >= 32 {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    buf.push_slice("<textarea></textarea>");
                    copy_from = after;
                }
                pos = after;
                continue;
            }
            b't' if starts_with_tag_ci(rest, b"title") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"title") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'x' if starts_with_tag_ci(rest, b"xmp") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"xmp") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noscript") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noscript") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'i' if starts_with_tag_ci(rest, b"iframe") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"iframe") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noembed") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noembed") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'n' if starts_with_tag_ci(rest, b"noframes") => {
                let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"noframes") else {
                    break;
                };
                pos = after;
                continue;
            }
            b'p' if starts_with_tag_ci(rest, b"plaintext") => {
                // HTML5 PLAINTEXT consumes the remainder of the document verbatim.
                break;
            }
            b'p' if starts_with_tag_ci(rest, b"pre") => {
                if !self_closing {
                    protected_depth += 1;
                }
                pos = gt + 1;
                continue;
            }
            b'c' if starts_with_tag_ci(rest, b"code") => {
                if !self_closing {
                    protected_depth += 1;
                }
                pos = gt + 1;
                continue;
            }
            _ => {}
        }

        if protected_depth > 0 {
            pos = gt + 1;
            continue;
        }

        match first_lo {
            b's' if starts_with_tag_ci(rest, b"select") => {
                if !self_closing
                    && let Some((close_start, after)) = next_closer(
                        gt + 1,
                        b"select",
                        &mut no_closer,
                        NO_SELECT,
                        &mut cached_select_close,
                    )
                {
                    let inner = &bytes[gt + 1..close_start];
                    if inner.len() >= 32
                        && !contains_ascii_ci(inner, b"<select")
                        && !contains_ascii_ci(inner, b"<script")
                    {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        // Preserve empty `<select></select>` so parent `<form>` stays an entry box.
                        buf.push_slice("<select></select>");
                        copy_from = after;
                        pos = after;
                        continue;
                    }
                }
            }
            b'n' if starts_with_tag_ci(rest, b"nav") => {
                if !self_closing && (no_closer & NO_NAV) == 0 {
                    match find_balanced_closing_tag_ci(bytes, gt + 1, b"nav") {
                        BalancedClose::Found(after) => {
                            let inner = &bytes[gt + 1..after];
                            if inner.len() >= 64 && is_safe_chrome_block(inner) {
                                let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                buf.push_slice(&source[copy_from..lt]);
                                // Keep empty `<nav></nav>` so HTML5 implied `</p>` before `<nav>` still triggers.
                                buf.push_slice("<nav></nav>");
                                copy_from = after;
                                pos = after;
                                continue;
                            }
                        }
                        BalancedClose::Eof => no_closer |= NO_NAV,
                        BalancedClose::DepthExceeded => {}
                    }
                }
            }
            b'c' if starts_with_tag_ci(rest, b"clipboard-copy") => {
                if self_closing {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    copy_from = gt + 1;
                } else if (no_closer & NO_CLIPBOARD) == 0 {
                    if let Some((_, after)) = find_closing_tag_ci(bytes, gt + 1, b"clipboard-copy")
                    {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        copy_from = after;
                        pos = after;
                        continue;
                    }
                    no_closer |= NO_CLIPBOARD;
                }
            }
            b'b' if starts_with_tag_ci(rest, b"button") => {
                if !self_closing
                    && let Some((close_start, after)) = next_closer(
                        gt + 1,
                        b"button",
                        &mut no_closer,
                        NO_BUTTON,
                        &mut cached_button_close,
                    )
                {
                    let open_tag = &bytes[lt..=gt];
                    let inner = &bytes[gt + 1..close_start];
                    if (inner.len() >= 48 || open_tag.len() >= 64)
                        && !contains_ascii_ci(inner, b"<button")
                        && !contains_ascii_ci(open_tag, b"copy")
                        && !contains_ascii_ci(inner, b"copy")
                        && !contains_ascii_ci(inner, b"subscribe")
                        && !contains_ascii_ci(inner, b"follow")
                        && is_safe_chrome_block(inner)
                    {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        buf.push_slice("<button></button>");
                        copy_from = after;
                        pos = after;
                        continue;
                    }
                }
            }
            b'i' if starts_with_tag_ci(rest, b"input") => {
                let open_tag = &bytes[lt..=gt];
                if open_tag.len() >= 48
                    && extract_attr_value(open_tag, b"type")
                        .is_some_and(|t| t.trim_ascii().eq_ignore_ascii_case(b"hidden"))
                {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    copy_from = gt + 1;
                }
            }
            b's' if maybe_ltx_text && starts_with_tag_ci(rest, b"span") => {
                let open_tag = &bytes[lt..=gt];
                if open_tag.len() >= 32
                    && !self_closing
                    && memmem::find(open_tag, b"ltx_text").is_some()
                    && !contains_ascii_ci(open_tag, b"ltx_note")
                    && !contains_ascii_ci(open_tag, b"ltx_tag")
                    && !contains_ascii_ci(open_tag, b"ltx_math")
                    && !contains_ascii_ci(open_tag, b"ltx_bib")
                    && !contains_ascii_ci(open_tag, b"ltx_dropcap")
                    && !contains_ascii_ci(open_tag, b"hidden")
                    && !contains_ascii_ci(open_tag, b"display:none")
                    && !contains_ascii_ci(open_tag, b"display: none")
                    && !contains_ascii_ci(open_tag, b"sr-only")
                    && !contains_ascii_ci(open_tag, b"role=")
                    && let Some(next_lt_rel) = memchr(b'<', &bytes[gt + 1..])
                {
                    let close_start = gt + 1 + next_lt_rel;
                    if next_lt_rel <= 256
                        && close_start + 7 <= bytes.len()
                        && bytes[close_start + 1] == b'/'
                        && bytes[close_start + 2..close_start + 6].eq_ignore_ascii_case(b"span")
                        && bytes[close_start + 6] == b'>'
                    {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        buf.push_slice(&source[gt + 1..close_start]);
                        copy_from = close_start + 7;
                        pos = close_start + 7;
                        continue;
                    }
                }
            }
            b't' if maybe_ltx_text && starts_with_tag_ci(rest, b"td") => {
                let open_tag = &bytes[lt..=gt];
                if open_tag.len() >= 32
                    && !self_closing
                    && memmem::find(open_tag, b"ltx_td").is_some()
                    && !contains_ascii_ci(open_tag, b"colspan")
                    && !contains_ascii_ci(open_tag, b"rowspan")
                    && !contains_ascii_ci(open_tag, b"scope")
                    && !contains_ascii_ci(open_tag, b"headers")
                    && !contains_ascii_ci(open_tag, b"hidden")
                    && !contains_ascii_ci(open_tag, b"display:none")
                    && !contains_ascii_ci(open_tag, b"display: none")
                {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    buf.push_slice("<td>");
                    copy_from = gt + 1;
                }
            }
            b'a' if maybe_ltx_text && starts_with_tag_ci(rest, b"a") => {
                let open_tag = &bytes[lt..=gt];
                if open_tag.len() >= 256
                    && memmem::find(open_tag, b"data:text/plain;base64,").is_some()
                {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    buf.push_slice("<a>");
                    copy_from = gt + 1;
                }
            }
            b'l' if starts_with_tag_ci(rest, b"link") => {
                let open_tag = &bytes[lt..=gt];
                if open_tag.len() >= 24
                    && !contains_ascii_ci(open_tag, b"canonical")
                    && !contains_ascii_ci(open_tag, b"alternate")
                    && !contains_ascii_ci(open_tag, b"substack")
                    && !contains_ascii_ci(open_tag, b"mastodon")
                    && !contains_ascii_ci(open_tag, b"amphtml")
                {
                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                    buf.push_slice(&source[copy_from..lt]);
                    copy_from = gt + 1;
                }
            }
            b'h' if starts_with_tag_ci(rest, b"header") => {
                let open_tag = &bytes[lt..=gt];
                if !self_closing
                    && (no_closer & NO_HEADER) == 0
                    && extract_attr_value(open_tag, b"role")
                        .is_some_and(|r| r.trim_ascii().eq_ignore_ascii_case(b"banner"))
                {
                    match find_balanced_closing_tag_ci(bytes, gt + 1, b"header") {
                        BalancedClose::Found(after) => {
                            let inner = &bytes[gt + 1..after];
                            if inner.len() >= 64 && is_safe_chrome_block_opts(inner, false, true) {
                                let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                buf.push_slice(&source[copy_from..lt]);
                                copy_from = after;
                                pos = after;
                                continue;
                            }
                        }
                        BalancedClose::Eof => no_closer |= NO_HEADER,
                        BalancedClose::DepthExceeded => {}
                    }
                }
            }
            b'f' if starts_with_tag_ci(rest, b"footer") => {
                let open_tag = &bytes[lt..=gt];
                if !self_closing
                    && (no_closer & NO_FOOTER) == 0
                    && extract_attr_value(open_tag, b"role")
                        .is_some_and(|r| r.trim_ascii().eq_ignore_ascii_case(b"contentinfo"))
                {
                    match find_balanced_closing_tag_ci(bytes, gt + 1, b"footer") {
                        BalancedClose::Found(after) => {
                            let inner = &bytes[gt + 1..after];
                            if inner.len() >= 64 && is_safe_chrome_block_opts(inner, false, false) {
                                let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                buf.push_slice(&source[copy_from..lt]);
                                copy_from = after;
                                pos = after;
                                continue;
                            }
                        }
                        BalancedClose::Eof => no_closer |= NO_FOOTER,
                        BalancedClose::DepthExceeded => {}
                    }
                }
            }
            b'd' if check_divs && starts_with_tag_ci(rest, b"div") => {
                let open_tag = &bytes[lt..=gt];
                if !self_closing && (no_closer & NO_DIV) == 0 {
                    // Discourse's giant `<div id="data-preloaded" data-preloaded="{250KB JSON}"></div>`
                    // is an empty shell container that Markitai never inspects.
                    if open_tag.len() >= 1024
                        && memmem::find(open_tag, b"data-preloaded").is_some()
                        && extract_attr_value(open_tag, b"id")
                            .is_some_and(|v| v.trim_ascii() == b"data-preloaded")
                    {
                        match find_balanced_closing_tag_ci(bytes, gt + 1, b"div") {
                            BalancedClose::Found(after) => {
                                let inner = &bytes[gt + 1..after];
                                if inner.len() <= 32 {
                                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                    buf.push_slice(&source[copy_from..lt]);
                                    copy_from = after;
                                    pos = after;
                                    continue;
                                }
                            }
                            BalancedClose::Eof => no_closer |= NO_DIV,
                            BalancedClose::DepthExceeded => {}
                        }
                    } else if maybe_tabpanels {
                        let is_inactive_aux_tabpanel = contains_ascii_ci(open_tag, b"tabpanel")
                            && extract_attr_value(open_tag, b"role")
                                .is_some_and(|r| r.trim_ascii().eq_ignore_ascii_case(b"tabpanel"))
                            && extract_attr_value(open_tag, b"id")
                                .map(|v| v.trim_ascii())
                                .is_some_and(|id| {
                                    is_aux_tabpanel_id(id) && inactive_tabs.contains(id)
                                });
                        let is_inactive_project_tab = !is_inactive_aux_tabpanel
                            && memmem::find(open_tag, b"data-project-tabs-target=\"content\"")
                                .is_some()
                            && extract_attr_value(open_tag, b"tabindex")
                                .is_some_and(|v| v.trim_ascii() == b"-1")
                            && extract_attr_value(open_tag, b"role").is_none()
                            && extract_attr_value(open_tag, b"id")
                                .map(|v| v.trim_ascii())
                                .is_some_and(|id| !active_tabs.contains(id));
                        if is_inactive_aux_tabpanel || is_inactive_project_tab {
                            match find_balanced_closing_tag_ci(bytes, gt + 1, b"div") {
                                BalancedClose::Found(after) => {
                                    let inner = &bytes[gt + 1..after];
                                    if inner.len() >= 128
                                        && is_safe_chrome_block_opts(inner, true, false)
                                        && (is_inactive_project_tab || !has_prose_paragraph(inner))
                                    {
                                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                        buf.push_slice(&source[copy_from..lt]);
                                        copy_from = after;
                                        pos = after;
                                        continue;
                                    }
                                }
                                BalancedClose::Eof => no_closer |= NO_DIV,
                                BalancedClose::DepthExceeded => {}
                            }
                        }
                    }
                }
            }
            b's' if maybe_tabpanels && starts_with_tag_ci(rest, b"section") => {
                let open_tag = &bytes[lt..=gt];
                if !self_closing
                    && (no_closer & NO_SECTION) == 0
                    && contains_ascii_ci(open_tag, b"tabpanel")
                    && extract_attr_value(open_tag, b"role")
                        .is_some_and(|r| r.trim_ascii().eq_ignore_ascii_case(b"tabpanel"))
                    && let Some(id) = extract_attr_value(open_tag, b"id")
                        .map(|v| v.trim_ascii())
                        .filter(|id| is_aux_tabpanel_id(id))
                    && inactive_tabs.contains(id)
                {
                    match find_balanced_closing_tag_ci(bytes, gt + 1, b"section") {
                        BalancedClose::Found(after) => {
                            let inner = &bytes[gt + 1..after];
                            if inner.len() >= 128
                                && is_safe_chrome_block_opts(inner, true, false)
                                && !has_prose_paragraph(inner)
                            {
                                let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                buf.push_slice(&source[copy_from..lt]);
                                copy_from = after;
                                pos = after;
                                continue;
                            }
                        }
                        BalancedClose::Eof => no_closer |= NO_SECTION,
                        BalancedClose::DepthExceeded => {}
                    }
                }
            }
            b's' if starts_with_tag_ci(rest, b"svg") => {
                if !self_closing
                    && let Some((close_start, after)) = next_closer(
                        gt + 1,
                        b"svg",
                        &mut no_closer,
                        NO_SVG,
                        &mut cached_svg_close,
                    )
                {
                    let open_tag = &bytes[lt..=gt];
                    let inner = &bytes[gt + 1..close_start];
                    let aria_hidden = contains_ascii_ci(open_tag, b"aria-hidden=\"true\"")
                        || contains_ascii_ci(open_tag, b"aria-hidden='true'")
                        || contains_ascii_ci(open_tag, b"aria-hidden=true");
                    let (has_nested_svg, is_pure_icon) = inspect_svg_inner(inner, aria_hidden);
                    if inner.len() >= 32
                        && is_pure_icon
                        && !contains_ascii_ci(open_tag, b"aria-label")
                    {
                        let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                        buf.push_slice(&source[copy_from..lt]);
                        buf.push_slice("<svg></svg>");
                        copy_from = after;
                        pos = after;
                        continue;
                    }
                    // Skip scanning inside non-stripped SVGs for `<style>`/etc.
                    if !has_nested_svg {
                        pos = after;
                        continue;
                    }
                }
            }
            b'm' if starts_with_tag_ci(rest, b"math") && !self_closing => {
                if let Some((close_start, after)) = next_closer(
                    gt + 1,
                    b"math",
                    &mut no_closer,
                    NO_MATH,
                    &mut cached_math_close,
                ) {
                    let open_tag = &bytes[lt..=gt];
                    let inner = &bytes[gt + 1..close_start];
                    let alttext_has_entity = extract_attr_value(open_tag, b"alttext")
                        .is_some_and(|v| memchr(b'&', v).is_some());
                    if inner.len() >= 32
                        && !alttext_has_entity
                        && !contains_ascii_ci(inner, b"<math")
                        && memmem::find(inner, b"<!--").is_none()
                    {
                        match extract_tex_annotation(inner) {
                            TexAnnotation::Found(ann) => {
                                let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                buf.push_slice(&source[copy_from..=gt]);
                                // `ann` is a subslice of `inner`, which is a subslice of `source`.
                                let ann_offset = ann.as_ptr() as usize - bytes.as_ptr() as usize;
                                buf.push_slice(&source[ann_offset..ann_offset + ann.len()]);
                                buf.push_slice("</math>");
                                copy_from = after;
                                pos = after;
                                continue;
                            }
                            TexAnnotation::Ambiguous => {}
                            TexAnnotation::None => {
                                if math_has_trustworthy_alttext(open_tag, inner) {
                                    let buf = out.get_or_insert_with(|| new_buf(bytes.len()));
                                    buf.push_slice(&source[copy_from..=gt]);
                                    buf.push_slice("</math>");
                                    copy_from = after;
                                    pos = after;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        // Always advance past the real closing `>` of the tag (never into attributes).
        pos = gt + 1;
    }

    out.map(|mut buf| {
        buf.push_slice(&source[copy_from..]);
        buf
    })
}

#[cfg(test)]
#[allow(dead_code)]
fn prefilter_html(source: &str) -> Cow<'_, str> {
    match prefilter_to_tendril(source) {
        None => Cow::Borrowed(source),
        Some(t) => Cow::Owned(t.to_string()),
    }
}

/// `source` as a fragment in a `body`, as `Html::parse_fragment` reads it,
/// nesting bounded.
pub(crate) fn fragment(source: &str) -> Html {
    let sink = HtmlTreeSink::new(Html::new_fragment());
    let context = html5ever::tree_builder::create_element(
        &sink,
        QualName::new(None, ns!(html), local_name!("body")),
        Vec::new(),
    );
    let builder = TreeBuilder::new_for_fragment(sink, context, None, TreeBuilderOpts::default());
    let options = TokenizerOpts {
        initial_state: Some(builder.tokenizer_state_for_context_elem(false)),
        ..TokenizerOpts::default()
    };
    run(Tokenizer::new(Bounded::new(builder), options), source)
}

type Builder = TreeBuilder<<HtmlTreeSink as TreeSink>::Handle, HtmlTreeSink>;

fn run(tokenizer: Tokenizer<Bounded<Builder>>, source: &str) -> Html {
    run_tendril(tokenizer, StrTendril::from_slice(source))
}

fn run_tendril(tokenizer: Tokenizer<Bounded<Builder>>, tendril: StrTendril) -> Html {
    let input = BufferQueue::default();
    input.push_back(tendril);
    while !matches!(tokenizer.feed(&input), TokenizerResult::Done) {}
    tokenizer.end();
    tokenizer.sink.inner.sink.finish()
}

/// A token sink that passes tokens on, without start tags past the limit.
struct Bounded<S> {
    inner: S,
    open: RefCell<Open>,
}

impl<S> Bounded<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            open: RefCell::new(Open {
                elements: Vec::with_capacity(64),
                dropped: HashMap::new(),
                ..Open::default()
            }),
        }
    }
}

impl<S: TokenSink> TokenSink for Bounded<S> {
    type Handle = S::Handle;

    fn process_token(&self, token: Token, line_number: u64) -> TokenSinkResult<S::Handle> {
        if let Token::TagToken(tag) = &token {
            let mut open = self.open.borrow_mut();
            let keep = match tag.kind {
                TagKind::StartTag => open.start(tag),
                TagKind::EndTag => open.end(tag),
            };
            drop(open);
            if !keep {
                return TokenSinkResult::Continue;
            }
        }
        self.inner.process_token(token, line_number)
    }

    fn end(&self) {
        self.inner.end();
    }

    fn adjusted_current_node_present_but_not_in_html_namespace(&self) -> bool {
        self.inner
            .adjusted_current_node_present_but_not_in_html_namespace()
    }
}

/// The elements counted open, and the start tags dropped whose end tags are
/// still to come. Exact per-kind counts keep `close_implied` O(1) when none
/// of the target elements is currently open (eliminating O(depth^2) scans on
/// deeply nested `<div>` trees and redundant stack scans on wide documents).
#[derive(Default)]
struct Open {
    elements: Vec<Element>,
    dropped: HashMap<LocalName, usize>,
    p_count: u16,
    li_count: u16,
    dd_dt_count: u16,
    td_th_count: u16,
    tr_count: u16,
    table_sec_count: u16,
    button_count: u16,
    foreign_count: u16,
}

struct Element {
    name: LocalName,
    /// An SVG or MathML element.
    foreign: bool,
}

impl Open {
    #[inline]
    fn adjust_counts(&mut self, element: &Element, delta: i32) {
        if element.foreign {
            self.foreign_count = (self.foreign_count as i32 + delta) as u16;
            return;
        }
        match &*element.name {
            "p" => self.p_count = (self.p_count as i32 + delta) as u16,
            "li" => self.li_count = (self.li_count as i32 + delta) as u16,
            "dd" | "dt" => self.dd_dt_count = (self.dd_dt_count as i32 + delta) as u16,
            "td" | "th" => self.td_th_count = (self.td_th_count as i32 + delta) as u16,
            "tr" => self.tr_count = (self.tr_count as i32 + delta) as u16,
            "thead" | "tbody" | "tfoot" => {
                self.table_sec_count = (self.table_sec_count as i32 + delta) as u16;
            }
            "button" => self.button_count = (self.button_count as i32 + delta) as u16,
            _ => {}
        }
    }

    #[inline]
    fn push_el(&mut self, element: Element) {
        self.adjust_counts(&element, 1);
        self.elements.push(element);
    }

    #[inline]
    fn pop_el(&mut self) {
        if let Some(el) = self.elements.pop() {
            self.adjust_counts(&el, -1);
        }
    }

    #[inline]
    fn truncate_el(&mut self, new_len: usize) {
        while self.elements.len() > new_len {
            self.pop_el();
        }
    }

    /// Counts a start tag; false when it is dropped.
    fn start(&mut self, tag: &Tag) -> bool {
        let name = &*tag.name;
        if matches!(name, "html" | "head" | "body" | "frameset") {
            return true;
        }
        let in_foreign = self.foreign_count > 0
            && self
                .elements
                .last()
                .is_some_and(|top| top.foreign && !integration_point(&top.name));
        let foreign = if in_foreign && breaks_out(tag) {
            // The parser leaves foreign content for these.
            while self
                .elements
                .last()
                .is_some_and(|top| top.foreign && !integration_point(&top.name))
            {
                self.pop_el();
            }
            false
        } else {
            in_foreign || matches!(name, "svg" | "math")
        };
        if !foreign {
            // Fast path: common inline/void/text formatting tags never imply-close
            // any open element in HTML5, avoiding `close_implied` dispatch on 60%+ of tags.
            if !matches!(
                name,
                "span"
                    | "a"
                    | "em"
                    | "strong"
                    | "b"
                    | "i"
                    | "code"
                    | "sup"
                    | "sub"
                    | "small"
                    | "time"
                    | "img"
                    | "br"
                    | "meta"
                    | "link"
                    | "source"
                    | "input"
                    | "label"
                    | "abbr"
                    | "cite"
            ) {
                self.close_implied(name);
            }
        }
        let pushed = if foreign {
            !tag.self_closing
        } else {
            !void(name)
        };
        if !pushed {
            return true;
        }
        // Raw text holds no tags, so it never deepens the document; dropping
        // its start tag would read a script as markup.
        if self.elements.len() >= MAX_OPEN && !raw_text(name) {
            *self.dropped.entry(tag.name.clone()).or_default() += 1;
            return false;
        }
        self.push_el(Element {
            name: tag.name.clone(),
            foreign,
        });
        true
    }

    /// Counts an end tag; false when it closes a dropped start tag.
    fn end(&mut self, tag: &Tag) -> bool {
        if !self.dropped.is_empty()
            && let Some(count) = self.dropped.get_mut(&tag.name)
            && *count > 0
        {
            *count -= 1;
            return false;
        }
        // Fast path: well-formed closing tag matches the top of the open stack.
        if self.elements.last().is_some_and(|top| top.name == tag.name) {
            self.pop_el();
            return true;
        }
        let name = &*tag.name;
        // A special element's end tag closes through anything up to a scope
        // boundary; any other closes through elements that are not special.
        let special_end = special(name);
        let position = self.elements.iter().rposition(|element| {
            element.name == tag.name
                || if special_end {
                    scope_boundary(&element.name)
                } else {
                    special(&element.name) && !element.foreign
                }
        });
        if let Some(position) = position
            && self.elements[position].name == tag.name
        {
            self.truncate_el(position);
        }
        true
    }

    /// The elements a start tag `name` closes before it opens, as the parser
    /// closes them.
    fn close_implied(&mut self, name: &str) {
        if self.p_count > 0 && closes_p(name) {
            self.close_in_scope("p", |element| {
                scope_boundary(element) || element == "button"
            });
        }
        match name {
            "li" if self.li_count > 0 => self.close_in_scope("li", |element| {
                special(element) && !matches!(element, "address" | "div" | "p")
            }),
            "dd" | "dt" if self.dd_dt_count > 0 => {
                self.close_either("dd", "dt", |element| {
                    special(element) && !matches!(element, "address" | "div" | "p")
                });
            }
            "td" | "th" if self.td_th_count > 0 => self.close_either("td", "th", table_boundary),
            "tr" if self.tr_count > 0 => self.close_in_scope("tr", table_boundary),
            "thead" | "tbody" | "tfoot" if self.table_sec_count > 0 => {
                if let Some(position) = self.find(
                    |element| matches!(element, "thead" | "tbody" | "tfoot"),
                    table_boundary,
                ) {
                    self.truncate_el(position);
                }
            }
            "button" if self.button_count > 0 => self.close_in_scope("button", scope_boundary),
            "option" => self.close_top(&["option"]),
            "optgroup" => self.close_top(&["option", "optgroup"]),
            "rb" | "rp" | "rt" | "rtc" => self.close_top(&["rb", "rp", "rt", "rtc"]),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                self.close_top(&["h1", "h2", "h3", "h4", "h5", "h6"]);
            }
            _ => {}
        }
    }

    fn close_in_scope(&mut self, name: &str, boundary: impl Fn(&str) -> bool) {
        if let Some(position) = self.find(|element| element == name, boundary) {
            self.truncate_el(position);
        }
    }

    fn close_either(&mut self, first: &str, second: &str, boundary: impl Fn(&str) -> bool) {
        if let Some(position) = self.find(|element| element == first || element == second, boundary)
        {
            self.truncate_el(position);
        }
    }

    fn close_top(&mut self, names: &[&str]) {
        if self
            .elements
            .last()
            .is_some_and(|top| !top.foreign && names.contains(&&*top.name))
        {
            self.pop_el();
        }
    }

    /// The nearest open HTML element `wanted` accepts, unless `boundary`
    /// stops the search first.
    fn find(
        &self,
        wanted: impl Fn(&str) -> bool,
        boundary: impl Fn(&str) -> bool,
    ) -> Option<usize> {
        for (position, element) in self.elements.iter().enumerate().rev() {
            if !element.foreign && wanted(&element.name) {
                return Some(position);
            }
            if boundary(&element.name) {
                return None;
            }
        }
        None
    }
}

fn void(name: &str) -> bool {
    matches!(
        name,
        "area"
            | "base"
            | "basefont"
            | "bgsound"
            | "br"
            | "col"
            | "embed"
            | "frame"
            | "hr"
            | "image"
            | "img"
            | "input"
            | "keygen"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn raw_text(name: &str) -> bool {
    matches!(
        name,
        "script"
            | "style"
            | "textarea"
            | "title"
            | "xmp"
            | "iframe"
            | "noembed"
            | "noframes"
            | "noscript"
            | "plaintext"
    )
}

/// Start tags that close an open `p` first.
fn closes_p(name: &str) -> bool {
    matches!(
        name,
        "address"
            | "article"
            | "aside"
            | "blockquote"
            | "center"
            | "details"
            | "dialog"
            | "dir"
            | "div"
            | "dl"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hgroup"
            | "hr"
            | "listing"
            | "main"
            | "menu"
            | "nav"
            | "ol"
            | "p"
            | "plaintext"
            | "pre"
            | "search"
            | "section"
            | "summary"
            | "ul"
            | "xmp"
            | "li"
            | "dd"
            | "dt"
    )
}

/// The elements a search for an open element in scope stops at.
fn scope_boundary(name: &str) -> bool {
    matches!(
        name,
        "applet"
            | "caption"
            | "html"
            | "table"
            | "td"
            | "th"
            | "marquee"
            | "object"
            | "template"
            | "mi"
            | "mo"
            | "mn"
            | "ms"
            | "mtext"
            | "annotation-xml"
            | "foreignobject"
            | "desc"
            | "title"
    )
}

fn table_boundary(name: &str) -> bool {
    matches!(name, "table" | "html" | "template")
}

/// Foreign elements whose children are read as HTML.
fn integration_point(name: &str) -> bool {
    matches!(
        name,
        "foreignobject" | "desc" | "title" | "mi" | "mo" | "mn" | "ms" | "mtext" | "annotation-xml"
    )
}

/// HTML start tags that end foreign content (`font` only with these
/// attributes).
fn breaks_out(tag: &Tag) -> bool {
    if &*tag.name == "font" {
        return tag
            .attrs
            .iter()
            .any(|attr| matches!(&*attr.name.local, "color" | "face" | "size"));
    }
    matches!(
        &*tag.name,
        "b" | "big"
            | "blockquote"
            | "body"
            | "br"
            | "center"
            | "code"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "em"
            | "embed"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "head"
            | "hr"
            | "i"
            | "img"
            | "li"
            | "listing"
            | "menu"
            | "meta"
            | "nobr"
            | "ol"
            | "p"
            | "pre"
            | "ruby"
            | "s"
            | "small"
            | "span"
            | "strong"
            | "strike"
            | "sub"
            | "sup"
            | "table"
            | "tt"
            | "u"
            | "ul"
            | "var"
    )
}

/// The parser's special elements (HTML, and the foreign ones it treats so).
fn special(name: &str) -> bool {
    scope_boundary(name)
        || void(name)
        || raw_text(name)
        || closes_p(name)
        || matches!(
            name,
            "body"
                | "button"
                | "colgroup"
                | "frameset"
                | "head"
                | "select"
                | "tbody"
                | "tfoot"
                | "thead"
                | "tr"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The deepest chain of elements in a parsed tree.
    fn depth(html: &Html) -> usize {
        let mut deepest = 0;
        let mut pending = vec![(html.tree.root(), 0usize)];
        while let Some((node, level)) = pending.pop() {
            deepest = deepest.max(level);
            pending.extend(node.children().map(|child| (child, level + 1)));
        }
        deepest
    }

    #[test]
    fn documents_within_the_limit_parse_as_the_parser_reads_them() {
        for source in [
            "<!doctype html><title>T</title><p>One<p>Two<div>Block</div><ul><li>a<li>b</ul>",
            "<table><tr><td>1<td>2<tr><td>3</table><dl><dt>x<dd>y<dt>z</dl>",
            "<p><b>bold <i>both</b> italic</i> plain</p><select><option>1<option>2</select>",
            "<svg><g><path d='M0'/><circle r='1'/></g><foreignObject><div>html</div></foreignObject></svg><p>after",
            "<math><mi>x</mi><mo>=</mo></math><h1>One<h2>Two</h2><button>a<button>b</button>",
            "<script>if (a < b) { document.write('<div><div>') }</script><div><span>open</div>text",
            "<ruby>漢<rt>kan<rt>ji</ruby><textarea><b>raw</b></textarea><table><td>implied",
        ] {
            assert_eq!(
                document(source).html(),
                Html::parse_document(source).html(),
                "{source}"
            );
            assert_eq!(
                fragment(source).html(),
                Html::parse_fragment(source).html(),
                "{source}"
            );
        }
    }

    #[test]
    fn deep_nesting_stops_at_the_limit_and_keeps_its_text() {
        let depth_of = |source: &str| depth(&document(source));
        let deep = format!(
            "{}innermost{}",
            "<div>".repeat(5_000),
            "</div>".repeat(5_000)
        );
        let parsed = document(&deep);
        assert!(depth(&parsed) <= MAX_OPEN + 4, "{}", depth(&parsed));
        assert!(parsed.html().contains("innermost"));
        // Nesting that only looks shallow to a simpler count: an end tag
        // that crosses a block closes nothing, and SVG closed past many
        // children leaves self-closing tags as HTML.
        let crossed = "<span><div></span>".repeat(5_000);
        assert!(depth_of(&crossed) <= 2 * MAX_OPEN, "{}", depth_of(&crossed));
        let after_svg = format!(
            "<svg>{}</svg>{}",
            "<g>".repeat(600),
            "<x-item/>".repeat(5_000)
        );
        assert!(
            depth_of(&after_svg) <= 2 * MAX_OPEN,
            "{}",
            depth_of(&after_svg)
        );
        let tables = "<table><td>".repeat(3_000);
        assert!(depth_of(&tables) <= 4 * MAX_OPEN, "{}", depth_of(&tables));
        // Text after the dropped elements' end tags is back in place.
        let closed = format!(
            "{}deep{}<p>after</p>",
            "<i>".repeat(2_000),
            "</i>".repeat(2_000)
        );
        let parsed = document(&closed);
        assert!(
            parsed.html().contains("<p>after</p>"),
            "{}",
            parsed.html().len()
        );
    }

    #[test]
    fn prefilter_strips_non_content_bloat_and_preserves_content_and_data() {
        let padding = "x".repeat(400);
        let html = format!(
            r#"<!-- saved from url=(0024)https://example.com/post -->
            <!-- ordinary long comment that carries zero content {padding} -->
            <html><head>
            <link rel="stylesheet" href="/assets/app.css?v=12345678901234567890">
            <link rel="canonical" href="https://example.com/post">
            <style>.a {{ color: red; }} /* {padding} */</style>
            <script>function analytics() {{ return "{padding}"; }}</script>
            <script>window.__INITIAL_STATE__ = {{"title":"Keep Me","pad":"{padding}"}};</script>
            </head><body>
            <header role="banner"><div class="logo">Site Masthead {padding}</div></header>
            <nav><a href="/">Home</a><a href="/about">About</a><span>{padding}</span></nav>
            <a role="tab" aria-selected="true" aria-controls="description">Desc</a>
            <a role="tab" aria-selected="false" aria-controls="history">Hist</a>
            <a role="tab" aria-selected="false" aria-controls="linux-tab">Linux</a>
            <main><article>
            <h1>Real Title</h1>
            <!--$--><p>Streamed paragraph</p><!--/$-->
            <div id="description" role="tabpanel"><p>Active panel content.</p></div>
            <div id="history" role="tabpanel"><ul><li>Old release 1.0 {padding}</li></ul></div>
            <div id="linux-tab" role="tabpanel"><pre>sudo apt install foo {padding}</pre></div>
            <div id="data-preloaded" data-preloaded="{padding}{padding}{padding}"></div>
            <clipboard-copy value="copy payload {padding}">Copy</clipboard-copy>
            <button class="icon-btn" aria-label="React"><svg aria-hidden="true"><path d="M0 0 {padding}"/></svg></button>
            <button class="copy-btn">Copy code {padding}</button>
            <textarea name="body">Draft duplicate text {padding}</textarea>
            <input type="hidden" name="authenticity_token" value="{padding}">
            <svg width="24" height="24"><path d="M1 1 L2 2 {padding}"/></svg>
            <svg width="200" height="100"><text>Diagram Label {padding}</text></svg>
            <math alttext="E = mc^2"><mrow><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></mrow></math>
            <math><semantics><mrow><mi>a</mi><mo>+</mo><mi>b</mi></mrow><annotation encoding="application/x-tex">a + b</annotation></semantics></math>
            <pre><code>&lt;style&gt;kept inside pre {padding}&lt;/style&gt;<nav>kept in pre {padding}</nav></code></pre>
            </article></main>
            <aside class="d-print-none"><p>Sidebar {padding}</p></aside>
            <footer role="contentinfo"><p>Copyright footer {padding}</p></footer>
            </body></html>"#
        );
        let filtered = prefilter_html(&html);
        // Preserved essentials
        assert!(filtered.contains("saved from url="));
        assert!(filtered.contains("rel=\"canonical\""));
        assert!(filtered.contains("window.__INITIAL_STATE__"));
        assert!(filtered.contains("<!--$-->"));
        assert!(filtered.contains("Active panel content."));
        assert!(
            filtered.contains("sudo apt install foo"),
            "code tabpanel must survive"
        );
        assert!(filtered.contains("Copy code"), "copy button must survive");
        assert!(
            filtered.contains("<button></button>"),
            "collapsed button keeps tag for poll detection"
        );
        assert!(
            filtered.contains("<textarea></textarea>"),
            "collapsed textarea keeps tag for form detection"
        );
        assert!(
            filtered.contains("Diagram Label"),
            "SVG with <text> must survive"
        );
        assert!(filtered.contains(r#"alttext="E = mc^2""#));
        assert!(filtered.contains("a + b"));
        assert!(
            filtered.contains("<nav>kept in pre"),
            "markup inside <pre> must never be stripped"
        );
        // Stripped bloat
        assert!(!filtered.contains("ordinary long comment"));
        assert!(!filtered.contains("assets/app.css"));
        assert!(!filtered.contains("color: red"));
        assert!(!filtered.contains("function analytics"));
        assert!(!filtered.contains("Site Masthead"));
        assert!(!filtered.contains("Old release 1.0"));
        assert!(!filtered.contains("data-preloaded"));
        assert!(!filtered.contains("copy payload"));
        assert!(!filtered.contains("Draft duplicate text"));
        assert!(!filtered.contains("authenticity_token"));
        assert!(
            filtered.contains("Sidebar"),
            "print-hidden containers stay for article.rs size-capped pruning"
        );
        assert!(!filtered.contains("Copyright footer"));
        assert!(!filtered.contains("<mrow>"));
    }

    #[test]
    fn prefilter_unwraps_latexml_leaf_spans_and_strips_ltx_td_attrs() {
        let padding = "x".repeat(400);
        let html = format!(
            r#"<!doctype html><html><head><meta name="generator" content="LaTeXML"></head><body>
            <article class="ltx_document"><p>{padding}</p>
            <span id="lst1.1" class="ltx_text ltx_font_typewriter" style="font-size:80%;">return</span>
            <span class="ltx_note"><sup class="ltx_note_mark">1</sup><span class="ltx_note_content">Footnote</span></span>
            <table><tr><td id="S1.T1.1" class="ltx_td ltx_align_center" style="padding:4pt;">42</td>
            <td id="S1.T1.2" class="ltx_td" colspan="2">Wide</td></tr></table>
            </article></body></html>"#
        );
        let filtered = prefilter_html(&html);
        assert!(filtered.contains("return"));
        assert!(
            !filtered.contains("lst1.1"),
            "leaf ltx_text span should unwrap"
        );
        assert!(filtered.contains("ltx_note"), "ltx_note must never unwrap");
        assert!(
            filtered.contains("<td>42</td>"),
            "plain ltx_td attrs should collapse"
        );
        assert!(
            filtered.contains(r#"colspan="2""#),
            "colspan td must stay intact"
        );
    }

    #[test]
    fn prefilter_handles_opus56_p0_and_p1_edge_cases_in_linear_time() {
        let pad = "Real article prose sentence that stays intact. ".repeat(14);

        // P0-1: `aria-controls` inside text/code after a closed tag must never loop.
        let p0_1 = format!(
            r#"<!doctype html><html><body>
            <a role="tab" aria-selected="true" aria-controls="a">A</a>
            <a role="tab" aria-selected="false" aria-controls="b">B</a>
            <div role="tabpanel" id="a"><p>{pad}</p></div>
            <code>aria-controls</code>
            <script>var x = el.getAttribute('aria-controls');</script>
            </body></html>"#
        );
        let f1 = prefilter_html(&p0_1);
        assert!(f1.contains("Real article prose sentence"));

        // P0-2: Markup inside quoted attribute values must never be parsed as tags.
        let p0_2 = format!(
            r#"<!doctype html><html><head><meta name="description" content="Auto-resize a <textarea> and <style>"></head>
            <body><article><p>{pad}</p></article>
            <form><textarea>Draft comment that is long enough to collapse cleanly here.</textarea></form>
            </body></html>"#
        );
        let f2 = prefilter_html(&p0_2);
        assert!(
            f2.contains("Real article prose sentence"),
            "article must not be eaten by <textarea> inside meta content"
        );
        assert!(f2.contains("<textarea></textarea>"));

        // P0-3: Self-closing `<script/>` and `<style/>` stay open per HTML5.
        let p0_3 = format!(
            r#"<!doctype html><html><head>
            <script src="a.js"/><script>{}</script>
            </head><body><article><p>{pad}</p></article></body></html>"#,
            "/* analytics payload */ ".repeat(10)
        );
        let f3 = prefilter_html(&p0_3);
        let doc3 = super::super::extract_html(&f3, Some("https://example.com/p03")).unwrap();
        assert!(
            doc3.markdown.contains("Real article prose sentence"),
            "article after <script/> + <script>...</script> must survive:\n{}",
            doc3.markdown
        );

        // P0-4: Unclosed `<pre '`, `<style>`, `<!--` repeated must finish in linear time.
        let adversarial = format!(
            "{}{}{}",
            "<pre '".repeat(2000),
            "<style>".repeat(500),
            "<!--".repeat(500)
        );
        let start = std::time::Instant::now();
        let _ = prefilter_html(&adversarial);
        assert!(
            start.elapsed() < std::time::Duration::from_millis(500),
            "unclosed tags took {:?}",
            start.elapsed()
        );

        // P1-9: HTML5 comment endings `<!-->`, `<!--->`, `--!>`.
        let p1_9 = format!(
            r#"<!doctype html><html><body>
            <!--><p>After abrupt 1 {pad}</p>
            <!---><p>After abrupt 2</p>
            <!-- normal comment with bang --!><p>After bang</p>
            <!-- trailing comment -->
            </body></html>"#
        );
        let f9 = prefilter_html(&p1_9);
        assert!(f9.contains("After abrupt 1"));
        assert!(f9.contains("After abrupt 2"));
        assert!(f9.contains("After bang"));

        // P2-1, P2-2, P2-4, P2-5: `<select></select>`, `<nav></nav>`, stray quote, TeX encoding.
        let p2 = format!(
            r#"<!doctype html><html><head><style type="text/css"">body {{ color: red; }}</style></head>
            <body><p>First.{pad}<nav>{}</nav>Second.</p>
            <form><label>Sort by</label><select>{}</select></form>
            <math><mrow><mi>x</mi></mrow><annotation encoding="application/x-tex; charset=utf-8">x</annotation></math>
            </body></html>"#,
            "<a href='/x'>Nav Link Item</a>".repeat(6),
            "<option value='1'>Option Number One</option>".repeat(4)
        );
        let fp2 = prefilter_html(&p2);
        assert!(fp2.contains("<nav></nav>"), "nav keeps empty element");
        assert!(
            fp2.contains("<select></select>"),
            "select keeps empty element"
        );
        assert!(
            fp2.contains("<mrow>"),
            "MathML with non-exact charset encoding must not be stripped"
        );
    }

    #[test]
    fn prefilter_skips_url_js_and_non_data_ids_while_preserving_hydration_and_cjk_tabpanels() {
        let pad =
            "Real article prose sentence with enough words to fill out the document. ".repeat(12);
        let url_js = format!(
            "var cfg = {{ api: 'https://cdn.example.test/v1', fallback: 'http://cdn.example.test/v1' }}; {}",
            "/* analytics */ ".repeat(12)
        );
        let fizz_js = format!(
            "window.$RC = function(){{}}; var slot = \"B:0\"; {}",
            "/* react fizz payload */ ".repeat(8)
        );
        let init_state_js = format!(
            "window.__INITIAL_STATE__ = {{ title: 'Kept' }}; {}",
            "/* state */ ".repeat(12)
        );
        let html = format!(
            r#"<!doctype html><html><head>
            <script id="google_analytics">{url_js}</script>
            <script>{url_js}</script>
            <script>{fizz_js}</script>
            <script>{init_state_js}</script>
            <script id="js-initialData">{url_js}</script>
            <script id="__NEXT_DATA__" type="application/json">{{"props":{{}}}}</script>
            </head><body>
            <a role="tab" aria-selected="true" aria-controls="main-tab">Main</a>
            <a role="tab" aria-selected="false" aria-controls="history">History</a>
            <div id="main-tab" role="tabpanel"><p>{pad}</p></div>
            <div id="history" role="tabpanel"><p>这段历史介绍包含超过十个中文汉字因此必须保留</p></div>
            </body></html>"#
        );
        let filtered = prefilter_html(&html);
        assert!(
            !filtered.contains("id=\"google_analytics\""),
            "ordinary non-data script with URLs should be skipped"
        );
        assert!(
            filtered.contains("slot = \"B:0\""),
            "React Fizz streaming slot script must be preserved"
        );
        assert!(
            filtered.contains("__INITIAL_STATE__"),
            "hydration initial state script must be preserved"
        );
        assert!(
            filtered.contains("id=\"js-initialData\""),
            "data-bearing script id must be preserved"
        );
        assert!(
            filtered.contains("id=\"__NEXT_DATA__\""),
            "__NEXT_DATA__ script must be preserved"
        );
        assert!(
            filtered.contains("这段历史介绍"),
            "CJK prose tabpanel must be preserved by CJK-aware has_prose_paragraph"
        );

        // Long non-ASCII punctuation-only `<p>` (< 10 words) and invalid trailing UTF-8
        // must decode per codepoint in O(1) (linear overall time).
        let long_non_ascii = format!("<p>{}</p>", "—·•…".repeat(8000));
        let start = std::time::Instant::now();
        assert!(!has_prose_paragraph(long_non_ascii.as_bytes()));
        assert!(
            start.elapsed() < std::time::Duration::from_millis(200),
            "has_prose_paragraph took {:?} on 96 KB non-ASCII punctuation",
            start.elapsed()
        );
        let mut with_bad_tail = b"<p>\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95\xe5\x86\x85\xe5\xae\xb9\xe8\xb6\x85\xe8\xbf\x87\xe5\x8d\x81\xe5\xad\x97".to_vec();
        with_bad_tail.push(0xff);
        with_bad_tail.extend_from_slice(b"</p>");
        assert!(has_prose_paragraph(&with_bad_tail));
    }

    #[test]
    fn codex_p1_4_p1_5_p2_1_and_wechat_prefilter_parity() {
        let pad = " ".repeat(540);

        // P1-4a: Entity-encoded `<annotation encoding="text&#47;tex">` must match unpadded.
        let math_enc_ann = r#"<p>Body</p><math alttext="WRONG"><mi>x</mi><annotation encoding="text&#47;tex">y</annotation></math>"#;
        let md_short = super::super::extract_html(math_enc_ann, None)
            .unwrap()
            .markdown;
        let md_padded = super::super::extract_html(&format!("{pad}{math_enc_ann}"), None)
            .unwrap()
            .markdown;
        assert_eq!(md_short, md_padded);
        assert!(md_padded.contains("$y$"), "got:\n{md_padded}");
        assert!(!md_padded.contains("WRONG"), "got:\n{md_padded}");

        // P1-4b: Commented-out TeX `<annotation>` must never be promoted.
        let math_comment_ann = r#"<p>Eq <math alttext="flat"><mi>x</mi><!--<annotation encoding="text/tex">BAD</annotation>--></math></p>"#;
        let md_short = super::super::extract_html(math_comment_ann, None)
            .unwrap()
            .markdown;
        let md_padded = super::super::extract_html(&format!("{pad}{math_comment_ann}"), None)
            .unwrap()
            .markdown;
        assert_eq!(md_short, md_padded);
        assert!(md_padded.contains("$flat$"), "got:\n{md_padded}");
        assert!(!md_padded.contains("BAD"), "got:\n{md_padded}");

        // P1-4c: Entity-encoded flat fraction `alttext="a&#47;b"` must preserve `<mfrac>`.
        let math_enc_alt =
            r#"<p>Body</p><math alttext="a&#47;b"><mfrac><mi>a</mi><mi>b</mi></mfrac></math>"#;
        let md_short = super::super::extract_html(math_enc_alt, None)
            .unwrap()
            .markdown;
        let md_padded = super::super::extract_html(&format!("{pad}{math_enc_alt}"), None)
            .unwrap()
            .markdown;
        assert_eq!(md_short, md_padded);
        assert!(md_padded.contains(r"\frac{a}{b}"), "got:\n{md_padded}");

        // P1-4d: Repeated unclosed `<annotation encoding="text/tex">` must run in strictly O(N).
        let unclosed_anns = format!(
            "{pad}<math>{}</math>",
            r#"<annotation encoding="text/tex">"#.repeat(4000)
        );
        let start = std::time::Instant::now();
        let _ = prefilter_html(&unclosed_anns);
        assert!(
            start.elapsed() < std::time::Duration::from_millis(200),
            "unclosed annotations took {:?}",
            start.elapsed()
        );

        // P1-5a: Spaced `=` and entity-encoded `type` on JSON-LD `<script>` must survive.
        let ld_padding = "a".repeat(140);
        let jsonld_html = format!(
            r#"<p>Start</p><script id="ld" type = "application/ld+js&#111;n">{{"@type":"Article","headline":"An important headline","padding":"{ld_padding}"}}</script>"#
        );
        let short_doc = super::super::extract_html(&jsonld_html, None).unwrap();
        let padded_doc = super::super::extract_html(&format!("{pad}{jsonld_html}"), None).unwrap();
        assert_eq!(
            padded_doc.metadata.get("title").and_then(|v| v.as_str()),
            Some("An important headline")
        );
        assert_eq!(
            short_doc.metadata.get("title"),
            padded_doc.metadata.get("title")
        );

        // P1-5b: Quoted `>` inside `</style ...>` and `</script ...>` closing tags must not leak.
        let quoted_style = format!(r#"{pad}<p>Body</p><style>zzz</style x=">TAG">"#);
        let style_md = super::super::extract_html(&quoted_style, None)
            .unwrap()
            .markdown;
        assert!(
            !style_md.contains("TAG"),
            "style closing tag leaked:\n{style_md}"
        );

        let quoted_script = format!(
            r#"{pad}<p>Body</p><script>{}</script x=">SCRIPTTAG">"#,
            "var a = 1; ".repeat(20)
        );
        let script_md = super::super::extract_html(&quoted_script, None)
            .unwrap()
            .markdown;
        assert!(
            !script_md.contains("SCRIPTTAG"),
            "script closing tag leaked:\n{script_md}"
        );

        // P2-1: Commented-out and script-embedded tab controls must not delete live tabpanels.
        let long_canary = "a".repeat(150);
        for wrapper in [
            "<!--\n<button role=tab aria-selected=true aria-controls=main>Top</button>\n<button role=tab aria-selected=false aria-controls=files>More</button>\n-->",
            "<script>var s = '<button role=tab aria-selected=true aria-controls=main>Top</button><button role=tab aria-selected=false aria-controls=files>More</button>';</script>",
            "<style>/* <button role=tab aria-selected=true aria-controls=main>Top</button><button role=tab aria-selected=false aria-controls=files>More</button> */</style>",
        ] {
            let tab_html = format!(
                r#"{pad}{wrapper}<p>Info</p><div role=tabpanel id=files><span>CANARY {long_canary}</span></div>"#
            );
            let tab_md = super::super::extract_html(&tab_html, None)
                .unwrap()
                .markdown;
            assert!(
                tab_md.contains("CANARY"),
                "live tabpanel deleted by inert control ({wrapper}):\n{tab_md}"
            );
        }

        // Claude P2: WeChat script >= 128B setting `msg_title` and `ct` must survive prefiltering.
        let wechat_pad = "/* padding */ ".repeat(14);
        let wechat_html = format!(
            r#"<!doctype html><html><head>
            <script>var msg_title = 'WeChat Script Title'; var ct = "1531324000"; {wechat_pad}</script>
            </head><body>
            <div id="img-content"><div id="js_content" style="visibility:hidden"><p>WeChat article body paragraph with substantial text content here.</p></div></div>
            </body></html>"#
        );
        let wechat_filtered = prefilter_html(&wechat_html);
        assert!(
            wechat_filtered.contains("msg_title"),
            "WeChat metadata script was stripped by prefilter"
        );
        let wechat_doc =
            super::super::extract_html(&wechat_html, Some("https://mp.weixin.qq.com/s/test"))
                .unwrap();
        assert_eq!(
            wechat_doc.metadata.get("title").and_then(|v| v.as_str()),
            Some("WeChat Script Title")
        );
        assert_eq!(
            wechat_doc
                .metadata
                .get("published")
                .and_then(|v| v.as_str()),
            Some("2018-07-11T23:46:40+08:00")
        );
    }
}
