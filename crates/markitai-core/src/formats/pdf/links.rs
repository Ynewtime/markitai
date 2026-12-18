//! Link annotations over a page's text runs.
//!
//! A `/Link` annotation is a box on the page with an action; the text it
//! covers is ordinary page text. The runs a link covers become link items
//! (`ItemType::Link`, which the page reader also gives a run that is link
//! styling) carrying a Markdown destination, which the layout pass renders as
//! `[text](target)`. Only web and mail addresses are carried; the underline a
//! browser draws under any link is its styling, not emphasis, and is dropped.
use super::super::geometry::Frame;
use lopdf::{Document, Object, ObjectId};
use pdf_inspector::{TextItem, types::ItemType};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// A link annotation's box on the page, with its target when Markdown may
/// carry it.
pub(super) struct LinkBox {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    target: Option<Arc<str>>,
}

impl LinkBox {
    /// The boxes of a page's link annotation items.
    pub(super) fn collect(items: &[TextItem]) -> Vec<Self> {
        items
            .iter()
            .filter_map(|item| {
                let ItemType::Link(uri) = &item.item_type else {
                    return None;
                };
                let (x0, x1) = (
                    item.x.min(item.x + item.width),
                    item.x.max(item.x + item.width),
                );
                let (y0, y1) = (
                    item.y.min(item.y + item.height),
                    item.y.max(item.y + item.height),
                );
                [x0, x1, y0, y1]
                    .iter()
                    .all(|n| n.is_finite())
                    .then(|| Self {
                        x0,
                        y0,
                        x1,
                        y1,
                        target: target(uri),
                    })
            })
            .collect()
    }

    /// Whether the middle of `item`'s height is inside the box.
    fn on_line(&self, item: &TextItem) -> bool {
        let middle = item.y + item.height / 2.;
        middle >= self.y0 - 1. && middle <= self.y1 + 1.
    }

    /// How much of `item`'s width the box covers.
    fn overlap(&self, item: &TextItem) -> f32 {
        (item.x + item.width).min(self.x1 + 1.) - item.x.max(self.x0 - 1.)
    }

    /// Whether this link targets an internal PDF fragment anchor (`#pdf-...`).
    fn is_internal(&self) -> bool {
        self.target
            .as_deref()
            .is_some_and(|uri| uri.starts_with("#pdf-"))
    }
}

/// Whether `uri` is a validated internal PDF fragment anchor emitted by
/// [`extract_internal_links`] (`#pdf-<slug>`).
fn is_internal_anchor(uri: &str) -> bool {
    let Some(rest) = uri.strip_prefix("#pdf-") else {
        return false;
    };
    (1..=80).contains(&rest.len())
        && rest
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The destination a link annotation's URI may carry into Markdown: a web or
/// mail address, written as a link destination
/// ([`crate::formats::link_destination`]), or a validated internal PDF anchor
/// (`#pdf-...`). Another scheme (`javascript:`, `file:`, `data:`), a relative
/// or local reference and a URI holding control characters or other white
/// space carry none.
pub(super) fn target(uri: &str) -> Option<Arc<str>> {
    let uri = uri.trim();
    if is_internal_anchor(uri) {
        return Some(uri.into());
    }
    let (scheme, rest) = uri.split_once(':')?;
    let allowed = match scheme.to_ascii_lowercase().as_str() {
        "http" | "https" => rest.len() > 2 && rest.starts_with("//"),
        "mailto" => rest.contains('@'),
        _ => false,
    };
    if !allowed {
        return None;
    }
    if uri
        .chars()
        .any(|ch| ch != ' ' && (ch.is_control() || ch.is_whitespace()))
    {
        return None;
    }
    Some(crate::formats::link_destination(uri).into())
}

/// A printed address broken at a line boundary, without a PDF link
/// annotation. Require a path, a filename or a query on the next line,
/// and never append the next sentence to a bare domain. Do not guess
/// credentials, literal whitespace, or punctuation within a URL.
pub(super) fn wrapped_address(above: &str, below: &str) -> Option<(usize, usize, Arc<str>)> {
    let above = above.trim_end();
    if !above.ends_with(['/', '?', '&']) {
        return None;
    }
    // Bound reverse scans even for many short lines in a huge paragraph.
    let offset = above.ceil_char_boundary(above.len().saturating_sub(2048));
    let suffix = &above[offset..];
    let at = offset + suffix.rfind("https://").max(suffix.rfind("http://"))?;
    let left = &above[at..];
    if left.len() > 2048
        || left.contains(char::is_whitespace)
        || above[..at].ends_with(|c: char| {
            c.is_ascii_alphanumeric()
                || matches!(c, '=' | '"' | '\'' | '<' | '/' | '_' | '\\' | '@' | '`')
        })
    {
        return None;
    }
    let raw = below.trim_start();
    let tail = raw
        .split_whitespace()
        .next()?
        .trim_end_matches(['.', ',', ';', ':', '。', '，', '、', '；']);
    if tail.is_empty()
        || tail.len() > 2048
        || tail.ends_with(['-', '/', '?', '&', '=', '%', '#'])
        || tail.contains("://")
        || tail.split('/').any(|s| matches!(s, "." | ".."))
        || !tail.starts_with(|c: char| c.is_ascii_alphanumeric())
        || !tail
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-._~/&?=%#+".contains(&c))
    {
        return None;
    }
    let file = tail.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty()
            && (2..=8).contains(&ext.len())
            && ext.bytes().all(|c| c.is_ascii_alphanumeric())
    });
    let query = tail
        .split_once('=')
        .is_some_and(|(name, val)| !name.is_empty() && !val.is_empty());
    let valid = if left.ends_with(['?', '&']) {
        query
    } else if left.ends_with("://") {
        tail.contains('/')
    } else {
        file || (tail.contains('/') && query)
    };
    if !valid {
        return None;
    }
    let url = format!("{left}{tail}");
    if url.contains(['\\', '<', '>', '(', ')', '[', ']', '"', '\'', '`', '@']) {
        return None;
    }
    let parsed = url::Url::parse(&url).ok()?;
    if !parsed.has_host()
        || !parsed.host_str()?.contains('.')
        || crate::fetch::credential_material(&parsed)
    {
        return None;
    }
    Some((at, below.len() - raw.len() + tail.len(), target(&url)?))
}

/// Mark the runs `links` cover. A run belongs to a link when the middle of
/// its height is inside the link's box and four fifths of its width overlap
/// it; punctuation ending the run outside the box (`see the [manual].`)
/// stays outside the link. A run only partly inside links (a sentence the
/// extractor merged with its linked words) is split at word boundaries:
/// a word belongs to the link holding its middle and half its width, and
/// sentence punctuation and unpaired quotation marks or brackets at either
/// end of the linked words stay outside. Where the words stand inside the run
/// is estimated from typical glyph widths, as the extractor keeps no glyph
/// positions; the split is made only when the words placed in each link span
/// most of its box (they overlap by half their union), so a run the estimate
/// cannot place keeps its text unlinked. A run whose underline the links
/// explain (four fifths of its width under links, with targets or without)
/// loses the underline: it is link styling.
pub(super) fn apply(items: &mut Vec<TextItem>, links: &[LinkBox]) {
    if links.is_empty() {
        return;
    }
    let mut output = Vec::with_capacity(items.len());
    for mut item in std::mem::take(items) {
        let on_line: Vec<&LinkBox> = links
            .iter()
            .filter(|link| link.on_line(&item) && link.overlap(&item) > 0.)
            .collect();
        if on_line.is_empty() || item.width <= 0. || !item.width.is_finite() {
            output.push(item);
            continue;
        }
        if covered(&item, &on_line) >= item.width * 0.8 {
            item.is_underline = false;
        }
        let targets: Vec<&LinkBox> = on_line
            .into_iter()
            .filter(|link| link.target.is_some())
            .collect();
        if targets.is_empty() {
            output.push(item);
            continue;
        }
        let full = targets
            .iter()
            .enumerate()
            .map(|(index, link)| (index, link.overlap(&item)))
            .filter(|(_, overlap)| *overlap >= item.width * 0.8)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index);
        let owners = match full {
            Some(index) => Some(whole(&item, targets[index], index)),
            None => words(&item, &targets),
        };
        match owners {
            Some(owners) => output.extend(pieces(item, &owners, &targets)),
            None => output.push(item),
        }
    }
    *items = output;
}

/// The width under the union of `links` within `item`.
fn covered(item: &TextItem, links: &[&LinkBox]) -> f32 {
    let mut spans: Vec<(f32, f32)> = links
        .iter()
        .map(|link| {
            (
                item.x.max(link.x0 - 1.),
                (item.x + item.width).min(link.x1 + 1.),
            )
        })
        .filter(|(start, end)| end > start)
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total = 0.;
    let mut reach = f32::NEG_INFINITY;
    for (start, end) in spans {
        let start = start.max(reach);
        if end > start {
            total += end - start;
        }
        reach = reach.max(end);
    }
    total
}

/// Relative advance of a character, in thousandths of an em: Helvetica's
/// widths for ASCII, an em for wide East Asian characters and an average
/// letter otherwise. Proportional faces differ in detail, but much less
/// than all characters from one another.
fn advance(c: char) -> f32 {
    match c {
        ' ' | '!' | ',' | '.' | '/' | ':' | ';' | 'I' | '[' | ']' | 'f' | 't' | '\\' => 278.,
        'i' | 'j' | 'l' | '\'' | '|' => 222.,
        '"' => 355.,
        '(' | ')' | '-' | 'r' | '`' => 333.,
        '*' => 389.,
        '+' | '<' | '=' | '>' | '~' => 584.,
        'm' | 'M' => 833.,
        'w' => 722.,
        'W' => 944.,
        '@' => 1015.,
        '%' => 889.,
        '&' | 'A' | 'B' | 'E' | 'K' | 'P' | 'S' | 'V' | 'X' | 'Y' => 667.,
        'C' | 'D' | 'H' | 'N' | 'R' | 'U' => 722.,
        'F' | 'T' | 'Z' => 611.,
        'G' | 'O' | 'Q' => 778.,
        'J' | 'c' | 'k' | 's' | 'v' | 'x' | 'y' | 'z' => 500.,
        'L' => 556.,
        '\u{2014}' => 1000.,
        '\u{2013}' | '\u{00b7}' | '\u{2026}' => 556.,
        '\u{2018}' | '\u{2019}' => 222.,
        '\u{201c}' | '\u{201d}' => 333.,
        c if is_wide(c) => 1000.,
        _ => 556.,
    }
}

/// Characters an East Asian face sets an em wide.
fn is_wide(c: char) -> bool {
    matches!(c as u32, 0x1100..=0x115F | 0x2E80..=0xA4CF | 0xAC00..=0xD7A3 | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF00..=0xFF60 | 0xFFE0..=0xFFE6 | 0x20000..=0x3FFFD)
}

/// Each character boundary's estimated position in `item` (one more than
/// its characters).
fn positions(item: &TextItem) -> Vec<f32> {
    let mut total = 0.;
    let mut sums = vec![0.];
    for c in item.text.chars() {
        total += advance(c);
        sums.push(total);
    }
    let scale = if total > 0. { item.width / total } else { 0. };
    sums.into_iter().map(|sum| item.x + sum * scale).collect()
}

/// Sentence punctuation that follows a link rather than ending its text.
fn trailing(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | ';' | ':' | '!' | '?' | '\u{2026}' | '\u{00b7}' | '\u{2014}' | '\u{2013}'
    )
}

/// The opening mark a closing quotation mark or bracket pairs with.
fn opener(c: char) -> Option<char> {
    match c {
        ')' => Some('('),
        ']' => Some('['),
        '}' => Some('{'),
        '\u{201d}' => Some('\u{201c}'),
        '\u{2019}' => Some('\u{2018}'),
        '\u{00bb}' => Some('\u{00ab}'),
        '"' => Some('"'),
        _ => None,
    }
}

/// The closing mark an opening quotation mark or bracket pairs with.
fn closer(c: char) -> Option<char> {
    match c {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        '\u{201c}' => Some('\u{201d}'),
        '\u{2018}' => Some('\u{2019}'),
        '\u{00ab}' => Some('\u{00bb}'),
        '"' => Some('"'),
        _ => None,
    }
}

/// Unlink the punctuation at either end of the characters `owners` gives
/// link `index`, from `start` to `end`: trailing sentence punctuation, and a
/// quotation mark or bracket whose partner is not inside. `keep` says whether
/// a character may stay linked anyway (the box covers it).
fn trim(
    chars: &[char],
    owners: &mut [Option<usize>],
    (start, end): (usize, usize),
    keep: &dyn Fn(usize) -> bool,
) {
    // Whether `mark`, paired with `partner`, has no partner inside the span.
    let unpaired = |span: &[char], mark: char, partner: char| {
        let count = |c: char| span.iter().filter(|&&x| x == c).count();
        if mark == partner {
            count(mark) % 2 == 1
        } else {
            count(partner) < count(mark)
        }
    };
    let mut end = end;
    while end > start {
        let c = chars[end - 1];
        let lone = opener(c).is_some_and(|open| unpaired(&chars[start..end], c, open));
        if !(trailing(c) || lone) || keep(end - 1) {
            break;
        }
        owners[end - 1] = None;
        end -= 1;
    }
    let mut first = start;
    while first < end {
        let c = chars[first];
        let lone = closer(c).is_some_and(|close| unpaired(&chars[first..end], c, close));
        if !lone || keep(first) {
            break;
        }
        owners[first] = None;
        first += 1;
    }
}

/// Owners for a run a link covers as a whole: every character, except
/// punctuation at either end that lies outside the box.
fn whole(item: &TextItem, link: &LinkBox, index: usize) -> Vec<Option<usize>> {
    let chars: Vec<char> = item.text.chars().collect();
    let at = positions(item);
    let mut owners = vec![Some(index); chars.len()];
    let inside = |i: usize| {
        let middle = (at[i] + at[i + 1]) / 2.;
        middle >= link.x0 && middle <= link.x1
    };
    let (start, end) = span(&chars);
    trim(&chars, &mut owners, (start, end), &inside);
    owners
}

/// The first and last non-white characters (end exclusive).
fn span(chars: &[char]) -> (usize, usize) {
    let start = chars.iter().position(|c| !c.is_whitespace()).unwrap_or(0);
    let end = chars
        .iter()
        .rposition(|c| !c.is_whitespace())
        .map_or(start, |i| i + 1);
    (start, end)
}

/// Owners for a run links cover in part: each word in the link holding its
/// middle and half its width (see [`apply`]); `None` when no word is placed
/// in a link or a link's words do not span its box.
fn words(item: &TextItem, links: &[&LinkBox]) -> Option<Vec<Option<usize>>> {
    let chars: Vec<char> = item.text.chars().collect();
    let at = positions(item);
    let mut ranges: Vec<(usize, usize, Option<usize>)> = Vec::new();
    let is_delim = |c: char| {
        matches!(
            c,
            '[' | ']' | '(' | ')' | ',' | ';' | '.' | ':' | '-' | '\u{2013}'
        )
    };
    let mut index = 0;
    while index < chars.len() {
        if chars[index].is_whitespace() {
            index += 1;
            continue;
        }
        let start = index;
        while index < chars.len() && !chars[index].is_whitespace() {
            index += 1;
        }
        let (left, right) = (at[start], at[index]);
        let middle = (left + right) / 2.;
        let owner = links.iter().position(|link| {
            let inside = right.min(link.x1) - left.max(link.x0);
            middle >= link.x0 - 1. && middle <= link.x1 + 1. && inside * 2. >= right - left
        });
        let subdivide = match owner {
            None => true,
            Some(o) => links[o].is_internal() && (links[o].x1 - links[o].x0) <= 28.0,
        };
        if subdivide && chars[start..index].iter().any(|&c| is_delim(c)) {
            // Subdivide bracketed/delimited tokens such as `[5].`, `[1,2]`,
            // or `[1-3]` so narrow citation link boxes match the inner number.
            let mut sub = start;
            while sub < index {
                let seg_start = sub;
                let delim = is_delim(chars[sub]);
                while sub < index && is_delim(chars[sub]) == delim {
                    sub += 1;
                }
                let seg_owner = if delim {
                    None
                } else {
                    let (sl, sr) = (at[seg_start], at[sub]);
                    let sm = (sl + sr) / 2.;
                    links.iter().position(|link| {
                        let inside = sr.min(link.x1) - sl.max(link.x0);
                        sm >= link.x0 - 1. && sm <= link.x1 + 1. && inside * 2. >= sr - sl
                    })
                };
                ranges.push((seg_start, sub, seg_owner));
            }
        } else {
            ranges.push((start, index, owner));
        }
    }
    // Proportional font estimation (Helvetica advances vs e.g. Computer Modern)
    // can drift ~3-10pt in the middle of a long line — negligible for a 60pt
    // word link, but larger than a 6pt citation digit `[5]` or `[10]`. Match
    // still-unassigned narrow internal links monotonically against nearby
    // short citation/reference tokens within bounded line-position drift.
    let narrow_drift = |link: &LinkBox| -> f32 {
        if item.width > 40.0 {
            let cx = (link.x0 + link.x1) / 2.0;
            let t = ((cx - item.x) / item.width).clamp(0.0, 1.0);
            (4.0 * t * (1.0 - t) * item.width * 0.06).clamp(3.5, 14.0)
        } else {
            3.5
        }
    };
    let mut drift_matched: HashSet<usize> = HashSet::new();
    let mut unmatched_narrow: Vec<usize> = links
        .iter()
        .enumerate()
        .filter(|(idx, link)| {
            link.is_internal()
                && (link.x1 - link.x0) <= 28.0
                && !ranges.iter().any(|r| r.2 == Some(*idx))
        })
        .map(|(idx, _)| idx)
        .collect();
    if !unmatched_narrow.is_empty() {
        unmatched_narrow.sort_by(|&a, &b| links[a].x0.total_cmp(&links[b].x0));
        let mut min_range = 0usize;
        for link_idx in unmatched_narrow {
            let link = links[link_idx];
            let lw = (link.x1 - link.x0).max(1.0);
            let lc = (link.x0 + link.x1) / 2.0;
            let max_drift = narrow_drift(link);
            let best = (min_range..ranges.len())
                .filter_map(|ri| {
                    let (rs, re, owner) = ranges[ri];
                    if owner.is_some() {
                        return None;
                    }
                    let token = &chars[rs..re];
                    if token.is_empty()
                        || token.len() > 8
                        || token.iter().all(|&c| is_delim(c) || c.is_whitespace())
                    {
                        return None;
                    }
                    let has_num = token.iter().any(|c| {
                        c.is_ascii_digit()
                            || matches!(c, '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹')
                    });
                    let bracket_adjacent = (rs > 0 && is_delim(chars[rs - 1]))
                        || (re < chars.len() && is_delim(chars[re]));
                    if !has_num && !bracket_adjacent {
                        return None;
                    }
                    let (sl, sr) = (at[rs], at[re]);
                    if sr - sl > lw * 2.2 + 4.0 {
                        return None;
                    }
                    let dist = ((sl + sr) / 2.0 - lc).abs();
                    (dist <= max_drift).then_some((ri, dist))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((ri, _)) = best {
                ranges[ri].2 = Some(link_idx);
                drift_matched.insert(link_idx);
                min_range = ri + 1;
            }
        }
    }
    // A word of punctuation alone belongs to a link when both sides belong to
    // that link (e.g. `2.3` or `1-3` subdivided at `.` / `-`), and drops out
    // otherwise.
    for number in 0..ranges.len() {
        let (start, end, owner) = ranges[number];
        if chars[start..end].iter().all(|c| !c.is_alphanumeric()) {
            let before = number.checked_sub(1).and_then(|n| ranges[n].2);
            let after = ranges.get(number + 1).and_then(|r| r.2);
            if before.is_some() && before == after {
                ranges[number].2 = before;
            } else if owner.is_some() {
                ranges[number].2 = None;
            }
        }
    }
    if ranges.iter().all(|r| r.2.is_none()) {
        return None;
    }
    let mut owners: Vec<Option<usize>> = vec![None; chars.len()];
    for (number, &(start, end, owner)) in ranges.iter().enumerate() {
        owners[start..end].fill(owner);
        // The spaces after a word go with it.
        let next = ranges.get(number + 1).map_or(chars.len(), |r| r.0);
        if ranges.get(number + 1).is_some_and(|r| r.2 == owner) {
            owners[end..next].fill(owner);
        }
    }
    // Each link's words, trimmed, must span most of its box. If a single
    // internal citation fails validation, drop only that citation instead of
    // discarding unrelated external links on the same line.
    for (number, link) in links.iter().enumerate() {
        let Some(start) = owners.iter().position(|o| *o == Some(number)) else {
            continue;
        };
        let end = owners
            .iter()
            .rposition(|o| *o == Some(number))
            .map_or(start, |i| i + 1);
        let clear_owner = |owners: &mut [Option<usize>]| {
            for slot in owners.iter_mut() {
                if *slot == Some(number) {
                    *slot = None;
                }
            }
        };
        if owners[start..end].iter().any(|o| *o != Some(number)) {
            if link.is_internal() {
                clear_owner(&mut owners);
                continue;
            }
            // One link's words with another's between: no clear reading.
            return None;
        }
        trim(&chars, &mut owners, (start, end), &|_| false);
        let Some(start) = owners.iter().position(|o| *o == Some(number)) else {
            continue;
        };
        let end = owners
            .iter()
            .rposition(|o| *o == Some(number))
            .map_or(start, |i| i + 1);
        let (left, right) = (at[start], at[end]);
        if drift_matched.contains(&number) || (link.is_internal() && (link.x1 - link.x0) <= 28.0) {
            let dist = ((left + right) / 2.0 - (link.x0 + link.x1) / 2.0).abs();
            if dist > narrow_drift(link) {
                clear_owner(&mut owners);
                continue;
            }
        } else {
            let common = right.min(link.x1) - left.max(link.x0);
            let union = right.max(link.x1) - left.min(link.x0);
            if union <= 0. || common * 2. < union {
                if link.is_internal() {
                    clear_owner(&mut owners);
                    continue;
                }
                return None;
            }
        }
    }
    if owners.iter().all(Option::is_none) {
        return None;
    }
    Some(owners)
}

/// `item` cut where the owner of its characters changes, each piece a link
/// item of its owner's target or text as before. A piece keeps the spaces
/// after its text; geometry follows the estimated positions.
fn pieces(item: TextItem, owners: &[Option<usize>], links: &[&LinkBox]) -> Vec<TextItem> {
    // Spaces between pieces take the owner before them, except at the end
    // of a link, where they leave it.
    let chars: Vec<(usize, char)> = item.text.char_indices().collect();
    let mut owners = owners.to_vec();
    for i in 1..owners.len() {
        if chars[i].1.is_whitespace() && owners[i].is_some() && owners[i] != owners[i - 1] {
            owners[i] = owners[i - 1];
        }
    }
    let target = |owner: Option<usize>| owner.and_then(|o| links[o].target.as_ref());
    let first = owners.first().copied().flatten();
    if owners.iter().all(|o| *o == first) {
        let mut item = item;
        if let Some(target) = target(first) {
            item.item_type = ItemType::Link(target.to_string());
        }
        return vec![item];
    }
    let at = positions(&item);
    let byte = |index: usize| chars.get(index).map_or(item.text.len(), |c| c.0);
    let mut output = Vec::new();
    let mut start = 0;
    for index in 1..=owners.len() {
        if index < owners.len() && owners[index] == owners[start] {
            continue;
        }
        let mut piece = item.clone();
        piece.text = item.text[byte(start)..byte(index)].to_owned();
        piece.x = at[start];
        piece.width = at[index] - at[start];
        if let Some(target) = target(owners[start]) {
            piece.item_type = ItemType::Link(target.to_string());
        }
        output.push(piece);
        start = index;
    }
    output
}

/// A destination anchor to inject on a destination page's Markdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct DestAnchor {
    pub(in super::super) slug: String,
    pub(in super::super) line_text: String,
}

/// Extracted internal PDF `/GoTo` / `/Dest` links ready to flow through
/// [`apply`] and anchor injection.
#[derive(Default)]
pub(in super::super) struct InternalLinks {
    pub(in super::super) link_items: Vec<TextItem>,
    pub(in super::super) anchors: BTreeMap<u32, Vec<DestAnchor>>,
    pub(in super::super) outline: super::Outline,
}

#[derive(Clone, Copy, Debug)]
struct DestTarget {
    page: u32,
    x: Option<f32>,
    y: Option<f32>,
}

// A bookmark and a link to the same spot may differ by a fraction of a
// point after serialization. Keep the column as well as the page and height.
type BookmarkSpot = (u32, Option<i32>, i32);

impl DestTarget {
    fn spot(self) -> Option<BookmarkSpot> {
        let y = self.y.filter(|y| y.is_finite())?;
        let x = self.x.filter(|x| x.is_finite()).map(|x| x.round() as i32);
        Some((self.page, x, y.round() as i32))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum DestIdentity {
    Named(Vec<u8>),
    Explicit { page: u32, line_index: usize },
}

const MAX_DEST_NODES: usize = 4096;
const MAX_NAMED_DESTS: usize = 4096;
const MAX_NAME_PAIRS: usize = 16_384;
const MAX_DEST_KEY_BYTES: usize = 512;
const MAX_ANNOT_VISITS: usize = 16_384;
const MAX_INTERNAL_LINKS: usize = 4096;
const MAX_ANCHOR_LINE_CHARS: usize = 160;

fn resolve_obj<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    match obj {
        Object::Reference(id) => doc.get_object(*id).ok(),
        direct => Some(direct),
    }
}

fn pdf_num(obj: &Object) -> Option<f32> {
    match obj {
        Object::Real(v) if v.is_finite() => Some(*v),
        Object::Integer(v) => Some(*v as f32),
        _ => None,
    }
}

fn pdf_raw_key(obj: &Object) -> Option<Vec<u8>> {
    let bytes = match obj {
        Object::String(bytes, _) => bytes,
        Object::Name(bytes) => bytes,
        _ => return None,
    };
    (bytes.len() <= MAX_DEST_KEY_BYTES).then(|| bytes.clone())
}

fn parse_dest(
    doc: &Document,
    obj: &Object,
    page_by_id: &HashMap<ObjectId, u32>,
) -> Option<DestTarget> {
    let resolved = resolve_obj(doc, obj)?;
    let arr = match resolved {
        Object::Array(a) => a,
        Object::Dictionary(d) => {
            let inner = d.get(b"D").ok()?;
            resolve_obj(doc, inner)?.as_array().ok()?
        }
        _ => return None,
    };
    let first = arr.first()?;
    let page = match first {
        Object::Reference(id) => *page_by_id.get(id)?,
        Object::Integer(idx) => u32::try_from(*idx).ok()?.checked_add(1)?,
        _ => return None,
    };
    let fit = arr.get(1).and_then(|o| o.as_name().ok());
    let (x, y) = match fit {
        Some(b"XYZ") => (arr.get(2).and_then(pdf_num), arr.get(3).and_then(pdf_num)),
        Some(b"FitH" | b"FitBH") => (None, arr.get(2).and_then(pdf_num)),
        Some(b"FitV" | b"FitBV") => (arr.get(2).and_then(pdf_num), None),
        Some(b"FitR") => (arr.get(2).and_then(pdf_num), arr.get(5).and_then(pdf_num)),
        _ => (None, None),
    };
    Some(DestTarget { page, x, y })
}

struct NameTreeBudget {
    nodes: usize,
    pairs: usize,
    visited_ids: HashSet<ObjectId>,
}

fn walk_name_tree(
    doc: &Document,
    node_obj: &Object,
    page_by_id: &HashMap<ObjectId, u32>,
    out: &mut HashMap<Vec<u8>, DestTarget>,
    depth: usize,
    budget: &mut NameTreeBudget,
) {
    if depth > 32
        || budget.nodes >= MAX_DEST_NODES
        || budget.pairs >= MAX_NAME_PAIRS
        || out.len() >= MAX_NAMED_DESTS
    {
        return;
    }
    // Charge every attempted node visit before early returns so repeated or
    // malformed indirect references cannot bypass the traversal budget.
    budget.nodes += 1;
    if let Object::Reference(id) = node_obj
        && !budget.visited_ids.insert(*id)
    {
        return;
    }
    let Some(Object::Dictionary(node)) = resolve_obj(doc, node_obj) else {
        return;
    };
    if let Ok(names_obj) = node.get(b"Names") {
        let visit_names = match names_obj {
            Object::Reference(id) => budget.visited_ids.insert(*id),
            _ => true,
        };
        if visit_names && let Some(Object::Array(pairs)) = resolve_obj(doc, names_obj) {
            for [key_obj, val_obj] in pairs.as_chunks::<2>().0 {
                if budget.pairs >= MAX_NAME_PAIRS || out.len() >= MAX_NAMED_DESTS {
                    break;
                }
                budget.pairs += 1;
                if let Some(key) = pdf_raw_key(key_obj)
                    && let Some(dest) = parse_dest(doc, val_obj, page_by_id)
                {
                    out.entry(key).or_insert(dest);
                }
            }
        }
    }
    if depth < 32
        && let Ok(kids_obj) = node.get(b"Kids")
    {
        let visit_kids = match kids_obj {
            Object::Reference(id) => budget.visited_ids.insert(*id),
            _ => true,
        };
        if visit_kids && let Some(Object::Array(kids)) = resolve_obj(doc, kids_obj) {
            for kid in kids {
                if budget.nodes >= MAX_DEST_NODES
                    || budget.pairs >= MAX_NAME_PAIRS
                    || out.len() >= MAX_NAMED_DESTS
                {
                    break;
                }
                walk_name_tree(doc, kid, page_by_id, out, depth + 1, budget);
            }
        }
    }
}

fn collect_named_dests(
    doc: &Document,
    page_by_id: &HashMap<ObjectId, u32>,
) -> HashMap<Vec<u8>, DestTarget> {
    let mut out = HashMap::new();
    let Ok(catalog) = doc.catalog() else {
        return out;
    };
    let mut budget = NameTreeBudget {
        nodes: 0,
        pairs: 0,
        visited_ids: HashSet::new(),
    };
    if let Ok(names_obj) = catalog.get(b"Names")
        && let Some(Object::Dictionary(names_dict)) = resolve_obj(doc, names_obj)
        && let Ok(dests_obj) = names_dict.get(b"Dests")
    {
        walk_name_tree(doc, dests_obj, page_by_id, &mut out, 0, &mut budget);
    }
    if let Ok(dests_obj) = catalog.get(b"Dests")
        && let Some(Object::Dictionary(dests_dict)) = resolve_obj(doc, dests_obj)
    {
        for (key, val) in dests_dict.iter() {
            if budget.pairs >= MAX_NAME_PAIRS || out.len() >= MAX_NAMED_DESTS {
                break;
            }
            budget.pairs += 1;
            if key.len() <= MAX_DEST_KEY_BYTES
                && let Some(dest) = parse_dest(doc, val, page_by_id)
            {
                out.entry(key.clone()).or_insert(dest);
            }
        }
    }
    out
}

/// Deterministic safe ASCII base slug `pdf-<id>` (`<= 76` chars total so a
/// disambiguating `-N` suffix still stays within the 80-char anchor cap).
fn base_dest_slug(name: Option<&[u8]>, dest: DestTarget) -> String {
    if let Some(raw_bytes) = name {
        let raw = String::from_utf8_lossy(raw_bytes);
        let mut slug = String::from("pdf-");
        let mut last_dash = true;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                last_dash = false;
            } else if !last_dash {
                slug.push('-');
                last_dash = true;
            }
            if slug.len() >= 72 {
                break;
            }
        }
        while slug.ends_with('-') {
            slug.pop();
        }
        if slug.len() > 4 {
            return slug;
        }
    }
    match (dest.x, dest.y) {
        (Some(x), Some(y)) if x.is_finite() && y.is_finite() => {
            format!(
                "pdf-p{}-x{}-y{}",
                dest.page,
                x.round().max(0.0) as u32,
                y.round().max(0.0) as u32
            )
        }
        (_, Some(y)) if y.is_finite() => {
            format!("pdf-p{}-y{}", dest.page, y.round().max(0.0) as u32)
        }
        _ => format!("pdf-p{}", dest.page),
    }
}

fn allocate_slug(
    identity: DestIdentity,
    name: Option<&[u8]>,
    dest: DestTarget,
    slug_by_identity: &mut HashMap<DestIdentity, String>,
    used_slugs: &mut HashSet<String>,
) -> (String, bool) {
    if let Some(existing) = slug_by_identity.get(&identity) {
        return (existing.clone(), false);
    }
    let base = base_dest_slug(name, dest);
    let slug = if used_slugs.insert(base.clone()) {
        base
    } else {
        let mut suffix = 2u32;
        loop {
            let tail = format!("-{suffix}");
            let max_prefix = 84usize.saturating_sub(tail.len());
            let mut prefix = base[..base.len().min(max_prefix)].to_owned();
            while prefix.ends_with('-') && prefix.len() > 4 {
                prefix.pop();
            }
            let candidate = format!("{prefix}{tail}");
            if used_slugs.insert(candidate.clone()) {
                break candidate;
            }
            suffix += 1;
        }
    };
    slug_by_identity.insert(identity, slug.clone());
    (slug, true)
}

struct PageLine {
    x0: f32,
    x1: f32,
    y: f32,
    prefix: String,
}

fn bounded_line_prefix(runs: &[&TextItem]) -> String {
    let mut text = String::new();
    let mut chars = 0usize;
    for item in runs {
        let s = item.text.trim();
        if s.is_empty() {
            continue;
        }
        if !text.is_empty() && chars < MAX_ANCHOR_LINE_CHARS {
            text.push(' ');
            chars += 1;
        }
        for ch in s.chars() {
            if chars >= MAX_ANCHOR_LINE_CHARS {
                return text;
            }
            text.push(ch);
            chars += 1;
        }
    }
    text
}

fn page_text_lines(items: &[TextItem]) -> BTreeMap<u32, Vec<PageLine>> {
    let mut by_page: BTreeMap<u32, Vec<&TextItem>> = BTreeMap::new();
    for item in items {
        if matches!(item.item_type, ItemType::Text)
            && item.rotation.abs() <= 5.0
            && !item.text.trim().is_empty()
            && item.x.is_finite()
            && item.y.is_finite()
            && item.width.is_finite()
        {
            by_page.entry(item.page).or_default().push(item);
        }
    }
    let mut result = BTreeMap::new();
    for (page, mut runs) in by_page {
        runs.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
        let mut groups: Vec<(f32, Vec<&TextItem>)> = Vec::new();
        for run in runs {
            if let Some(last) = groups.last_mut()
                && (last.0 - run.y).abs() <= 2.5
            {
                last.1.push(run);
            } else {
                groups.push((run.y, vec![run]));
            }
        }
        let mut lines = Vec::new();
        for (y, mut row) in groups {
            row.sort_by(|a, b| a.x.total_cmp(&b.x));
            // Split horizontally separated multi-column segments on the same baseline
            // so a right-column jump never resolves to the left column.
            let mut segments: Vec<(f32, f32, Vec<&TextItem>)> = Vec::new();
            for item in row {
                let ix0 = item.x;
                let ix1 = item.x + item.width.max(0.0);
                let gap_limit = (item.font_size.max(8.0) * 2.5).max(24.0);
                if let Some(seg) = segments.last_mut()
                    && ix0 - seg.1 <= gap_limit
                {
                    seg.1 = seg.1.max(ix1);
                    seg.2.push(item);
                } else {
                    segments.push((ix0, ix1, vec![item]));
                }
            }
            for (x0, x1, seg_runs) in segments {
                let prefix = bounded_line_prefix(&seg_runs);
                if prefix.chars().filter(|c| c.is_alphanumeric()).count() >= 3 {
                    lines.push(PageLine { x0, x1, y, prefix });
                }
            }
        }
        result.insert(page, lines);
    }
    result
}

/// Some producers target the whitespace above a heading, or the first line
/// of an illustration (often verbatim code). Prefer a unique matching visible
/// title or numbered caption. Never insert anything into the code itself.
fn labelled_target_line(
    dest: DestTarget,
    frame: Option<&Frame>,
    lines: &[PageLine],
    title: Option<&str>,
    name: Option<&[u8]>,
) -> Option<usize> {
    let figure = name
        .and_then(|n| n.strip_prefix(b"figure-"))
        .filter(|n| !n.is_empty() && n.len() <= 9 && n.iter().all(u8::is_ascii_digit));
    if title.is_none() && figure.is_none() {
        return None;
    }
    let y = dest.y.filter(|y| y.is_finite())? - frame.map_or(0., |f| f.y);
    let x = dest
        .x
        .filter(|x| x.is_finite())
        .map(|x| x - frame.map_or(0., |f| f.x));
    let start = lines.partition_point(|l| l.y > y + 1.);
    let mut matches = lines
        .iter()
        .enumerate()
        .skip(start)
        .take_while(|(_, l)| figure.is_some() || l.y >= y - 48.)
        .filter(|(_, l)| x.is_none_or(|x| x >= l.x0 - 36. && x <= l.x1 + 24.))
        .filter(|(_, l)| {
            if let Some(number) = figure {
                return l
                    .prefix
                    .strip_prefix("Figure ")
                    .and_then(|s| s.split_once(':'))
                    .is_some_and(|(s, _)| s.trim().as_bytes() == number);
            }
            title.is_some_and(|t| super::heading_key(l.prefix.chars()) == t)
        });
    let (index, _) = matches.next()?;
    matches.next().is_none().then_some(index)
}

fn resolve_target_line(
    dest: DestTarget,
    dest_frame: Option<&Frame>,
    dest_lines: &[PageLine],
) -> Option<usize> {
    let fx = dest_frame.map_or(0.0, |f| f.x);
    let fy = dest_frame.map_or(0.0, |f| f.y);
    let tx = dest.x.filter(|v| v.is_finite()).map(|raw_x| raw_x - fx);
    let x_matches = |l: &PageLine, x: f32| x >= l.x0 - 36.0 && x <= l.x1 + 24.0;

    let Some(raw_y) = dest.y.filter(|v| v.is_finite()) else {
        // Page-level destination without vertical coordinate: pick top line
        // unless multiple columns compete without X, or X misses the line.
        let top_y = dest_lines.first()?.y;
        let top_row: Vec<(usize, &PageLine)> = dest_lines
            .iter()
            .enumerate()
            .filter(|(_, l)| (l.y - top_y).abs() <= 2.5)
            .collect();
        if let Some(tx) = tx {
            return top_row
                .into_iter()
                .filter(|(_, l)| x_matches(l, tx))
                .min_by(|a, b| (a.1.x0 - tx).abs().total_cmp(&(b.1.x0 - tx).abs()))
                .map(|(idx, _)| idx);
        }
        return (top_row.len() == 1).then_some(top_row[0].0);
    };
    let ty = raw_y - fy;
    // PDF `/XYZ x top zoom` names the top edge of the target object (LaTeX
    // hyperref places `top` ~10-16pt above the target baseline, often just a
    // few points below the preceding entry's last baseline). Restrict strictly
    // to baselines at or below `ty + 1.0` so we never jump to a prior entry.
    // page_text_lines orders baselines from top to bottom.
    let start = dest_lines.partition_point(|l| l.y > ty + 1.0);
    let mut vertical_hits: Vec<(usize, &PageLine)> = dest_lines
        .iter()
        .enumerate()
        .skip(start)
        .take_while(|(_, l)| l.y >= ty - 28.0)
        .collect();
    if vertical_hits.is_empty() {
        return None;
    }
    // When an explicit X coordinate is present, require horizontal compatibility
    // so a right-column jump never resolves to a lone left-column line.
    if let Some(tx) = tx {
        vertical_hits.retain(|(_, l)| x_matches(l, tx));
        if vertical_hits.is_empty() {
            return None;
        }
    }
    let best_y = vertical_hits
        .iter()
        .map(|(_, l)| l.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_row: Vec<(usize, &PageLine)> = vertical_hits
        .into_iter()
        .filter(|(_, l)| (best_y - l.y).abs() <= 2.5)
        .collect();
    if best_row.len() == 1 {
        return Some(best_row[0].0);
    }
    let tx = tx?;
    best_row
        .into_iter()
        .min_by(|a, b| (a.1.x0 - tx).abs().total_cmp(&(b.1.x0 - tx).abs()))
        .map(|(idx, _)| idx)
}

fn decode_pdf_text_bytes(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[hi, lo]| u16::from_be_bytes([hi, lo]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(bytes).into_owned()
    }
}

fn is_footnote_mark_text(s: &str) -> bool {
    let trimmed = s.trim();
    !trimmed.is_empty()
        && trimmed.chars().count() <= 3
        && trimmed.chars().all(|c| {
            c.is_ascii_digit()
                || matches!(
                    c,
                    '⁰' | '¹'
                        | '²'
                        | '³'
                        | '⁴'
                        | '⁵'
                        | '⁶'
                        | '⁷'
                        | '⁸'
                        | '⁹'
                        | '*'
                        | '†'
                        | '‡'
                        | '§'
                )
        })
}

fn is_raised_or_symbol_mark(item: &TextItem) -> bool {
    let trimmed = item.text.trim();
    if !is_footnote_mark_text(trimmed) {
        return false;
    }
    item.baseline_shift > 0.5
        || trimmed.chars().any(|c| {
            matches!(
                c,
                '⁰' | '¹'
                    | '²'
                    | '³'
                    | '⁴'
                    | '⁵'
                    | '⁶'
                    | '⁷'
                    | '⁸'
                    | '⁹'
                    | '*'
                    | '†'
                    | '‡'
                    | '§'
            )
        })
}

fn is_same_page_footnote_mark(
    annot: &lopdf::Dictionary,
    doc: &Document,
    page_runs: &[&TextItem],
    rx: f32,
    ry: f32,
    rw: f32,
    rh: f32,
) -> bool {
    if rw > 12.0 {
        return false;
    }
    if let Ok(contents_obj) = annot.get(b"Contents")
        && let Some(Object::String(bytes, _)) = resolve_obj(doc, contents_obj)
        && is_footnote_mark_text(&decode_pdf_text_bytes(bytes))
    {
        return true;
    }
    let (x0, x1) = (rx - 1.5, rx + rw + 1.5);
    let (y0, y1) = (ry - 1.5, ry + rh + 1.5);
    let mut saw_contained = false;
    for item in page_runs {
        let cy = item.y + item.height * 0.5;
        if cy < y0 || cy > y1 {
            continue;
        }
        // Only inspect runs largely contained inside the narrow box so adjacent
        // prose words (`word.³`) do not mask a superscript footnote mark, and
        // require raised/symbol evidence so normal-baseline numeric references
        // (`See Table` + `1`) stay linked.
        if item.x < x0 || item.x + item.width > x1 {
            continue;
        }
        saw_contained = true;
        if !is_raised_or_symbol_mark(item) {
            return false;
        }
    }
    saw_contained
}

/// Read local, page-addressed bookmarks using the same bounded destination
/// index as links. Walk sibling chains iteratively: a broken child or a cycle
/// must not prevent the other chapters from being read. Only the layout pass
/// can decide if the line to which a bookmark refers is actually visible.
fn outline(
    doc: &Document,
    pages: &HashMap<ObjectId, u32>,
    names: &HashMap<Vec<u8>, DestTarget>,
    titles: &mut HashMap<BookmarkSpot, String>,
) -> super::Outline {
    let mut out = super::Outline::default();
    let Some(root) = doc
        .catalog()
        .ok()
        .and_then(|catalog| doc.get_dict_in_dict(catalog, b"Outlines").ok())
        .and_then(|tree| tree.get(b"First").ok())
    else {
        return out;
    };
    let mut stack = vec![(root, 1usize)];
    let mut seen = HashSet::new();
    while let Some((obj, level)) = stack.pop() {
        if seen.len() >= MAX_DEST_NODES {
            break;
        }
        let Ok(id) = obj.as_reference() else { continue };
        if !seen.insert(id) {
            continue;
        }
        let Ok(node) = doc.get_dictionary(id) else {
            continue;
        };
        if let Ok(next) = node.get(b"Next") {
            stack.push((next, level));
        }
        if level < 16
            && let Ok(first) = node.get(b"First")
        {
            stack.push((first, level + 1));
        }
        let dest = if let Ok(action) = doc.get_dict_in_dict(node, b"A") {
            if action.get(b"S").and_then(Object::as_name).ok() != Some(b"GoTo".as_slice()) {
                continue;
            }
            action.get(b"D")
        } else {
            node.get(b"Dest")
        };
        let Some(dest) = dest.ok().and_then(|obj| resolve_obj(doc, obj)) else {
            continue;
        };
        let Some(target) =
            parse_dest(doc, dest, pages).or_else(|| names.get(&pdf_raw_key(dest)?).copied())
        else {
            continue;
        };
        let Some(title) = node
            .get(b"Title")
            .ok()
            .and_then(|obj| resolve_obj(doc, obj))
        else {
            continue;
        };
        if title.as_str().is_ok_and(|s| s.len() <= MAX_DEST_KEY_BYTES)
            && let Ok(text) = lopdf::decode_text_string(title)
        {
            out.add(target.page, &text, level);
            if let Some(spot) = target.spot() {
                let key = super::heading_key(text.chars());
                if key.chars().any(char::is_alphabetic) {
                    titles
                        .entry(spot)
                        .and_modify(|old| {
                            if *old != key {
                                old.clear();
                            }
                        })
                        .or_insert(key);
                }
            }
        }
    }
    out
}

/// Extract internal PDF `/Link` annotations (`/GoTo` and `/Dest`) across the
/// document and resolve each destination to its target page's text line.
pub(in super::super) fn extract_internal_links(
    doc: &Document,
    page_ids: &BTreeMap<u32, ObjectId>,
    page_frames: &BTreeMap<u32, Frame>,
    items: &[TextItem],
) -> InternalLinks {
    let mut out = InternalLinks::default();
    let page_by_id: HashMap<ObjectId, u32> = page_ids.iter().map(|(&num, &id)| (id, num)).collect();
    let named_dests = collect_named_dests(doc, &page_by_id);
    let mut titles = HashMap::new();
    out.outline = outline(doc, &page_by_id, &named_dests, &mut titles);
    // Most PDFs have no internal links. Group and sort their positioned
    // text only if we have a local destination to resolve.
    let lines_by_page = std::cell::OnceCell::new();
    let text_by_page = std::cell::LazyCell::new(|| {
        let mut text_by_page: HashMap<u32, Vec<&TextItem>> = HashMap::new();
        for item in items {
            if matches!(item.item_type, ItemType::Text)
                && !item.text.trim().is_empty()
                && item.x.is_finite()
                && item.y.is_finite()
                && item.width.is_finite()
                && item.height.is_finite()
            {
                text_by_page.entry(item.page).or_default().push(item);
            }
        }
        text_by_page
    });
    let mut slug_by_identity: HashMap<DestIdentity, String> = HashMap::new();
    let mut used_slugs: HashSet<String> = HashSet::new();
    let mut annot_visits = 0usize;

    for (&page_num, &page_id) in page_ids {
        if out.link_items.len() >= MAX_INTERNAL_LINKS || annot_visits >= MAX_ANNOT_VISITS {
            break;
        }
        let Some(frame) = page_frames.get(&page_num) else {
            continue;
        };
        let Ok(page_dict) = doc.get_dictionary(page_id) else {
            continue;
        };
        let Ok(annots_obj) = page_dict.get(b"Annots") else {
            continue;
        };
        let Some(Object::Array(annots)) = resolve_obj(doc, annots_obj) else {
            continue;
        };

        for annot_ref in annots {
            if out.link_items.len() >= MAX_INTERNAL_LINKS || annot_visits >= MAX_ANNOT_VISITS {
                break;
            }
            annot_visits += 1;
            let Some(Object::Dictionary(annot)) = resolve_obj(doc, annot_ref) else {
                continue;
            };
            if annot.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Link") {
                continue;
            }
            let Some(Object::Array(rect_arr)) =
                annot.get(b"Rect").ok().and_then(|o| resolve_obj(doc, o))
            else {
                continue;
            };
            if rect_arr.len() < 4 {
                continue;
            }
            let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                pdf_num(&rect_arr[0]),
                pdf_num(&rect_arr[1]),
                pdf_num(&rect_arr[2]),
                pdf_num(&rect_arr[3]),
            ) else {
                continue;
            };

            // Determine destination from `/A` (`/S /GoTo`) or `/Dest`.
            let mut dest_name: Option<Vec<u8>> = None;
            let mut dest_target: Option<DestTarget> = None;
            if let Ok(a_obj) = annot.get(b"A")
                && let Some(Object::Dictionary(action)) = resolve_obj(doc, a_obj)
            {
                let action_type = action.get(b"S").and_then(Object::as_name).ok();
                if action_type == Some(b"URI") {
                    continue;
                }
                if action_type == Some(b"GoTo")
                    && let Ok(d_obj) = action.get(b"D")
                {
                    if let Some(key) = resolve_obj(doc, d_obj).and_then(pdf_raw_key) {
                        dest_target = named_dests.get(&key).copied();
                        dest_name = Some(key);
                    } else {
                        dest_target = parse_dest(doc, d_obj, &page_by_id);
                    }
                }
            } else if let Ok(d_obj) = annot.get(b"Dest") {
                if let Some(key) = resolve_obj(doc, d_obj).and_then(pdf_raw_key) {
                    dest_target = named_dests.get(&key).copied();
                    dest_name = Some(key);
                } else {
                    dest_target = parse_dest(doc, d_obj, &page_by_id);
                }
            }

            let Some(dest) = dest_target else {
                continue;
            };
            let Some(dest_lines) = lines_by_page
                .get_or_init(|| page_text_lines(items))
                .get(&dest.page)
            else {
                continue;
            };
            let dest_frame = page_frames.get(&dest.page);
            let title = dest
                .spot()
                .and_then(|spot| titles.get(&spot))
                .map(String::as_str)
                .filter(|s| !s.is_empty());
            let Some(target_idx) =
                labelled_target_line(dest, dest_frame, dest_lines, title, dest_name.as_deref())
                    .or_else(|| resolve_target_line(dest, dest_frame, dest_lines))
            else {
                continue;
            };
            let target_line = &dest_lines[target_idx];

            let rx = x1.min(x2) - frame.x;
            let ry = y1.min(y2) - frame.y;
            let rw = (x2 - x1).abs();
            let rh = (y2 - y1).abs();
            if ![rx, ry, rw, rh].iter().all(|v| v.is_finite()) || rw <= 0.0 || rh <= 0.0 {
                continue;
            }
            // Skip unnamed same-page footnote micro-links (e.g. LibreOffice's
            // bidirectional superscript <-> footnote number links) while keeping
            // legitimate same-page explicit cross-references and opposite-column jumps.
            if dest.page == page_num
                && dest_name.is_none()
                && is_same_page_footnote_mark(
                    annot,
                    doc,
                    text_by_page.get(&page_num).map_or(&[], Vec::as_slice),
                    rx,
                    ry,
                    rw,
                    rh,
                )
            {
                continue;
            }
            // Do not link a line back onto itself on the same page & column,
            // while allowing cross-column jumps on the same baseline.
            if dest.page == page_num
                && (target_line.y - ry).abs() <= 14.0
                && rx + rw >= target_line.x0 - 24.0
                && rx <= target_line.x1 + 24.0
            {
                continue;
            }

            let identity = match &dest_name {
                Some(raw) => DestIdentity::Named(raw.clone()),
                None => DestIdentity::Explicit {
                    page: dest.page,
                    line_index: target_idx,
                },
            };
            let (slug, is_new) = allocate_slug(
                identity,
                dest_name.as_deref(),
                dest,
                &mut slug_by_identity,
                &mut used_slugs,
            );
            if is_new {
                out.anchors.entry(dest.page).or_default().push(DestAnchor {
                    slug: slug.clone(),
                    line_text: target_line.prefix.clone(),
                });
            }
            let uri = format!("#{slug}");
            out.link_items.push(TextItem {
                text: uri.clone(),
                x: rx,
                y: ry,
                width: rw,
                height: rh,
                font: String::new(),
                font_tag: String::new(),
                legacy_symbol_rewrite: false,
                font_size: 0.0,
                page: page_num,
                is_bold: false,
                is_italic: false,
                font_weight: None,
                bold_source: None,
                fixed_pitch: None,
                fill_color: None,
                stroke_color: None,
                render_mode: None,
                is_underline: false,
                is_strikeout: false,
                rotation: 0.0,
                advance_known: false,
                item_type: ItemType::Link(uri),
                mcid: None,
                baseline_shift: 0.0,
            });
        }
    }
    out
}

fn anchor_letters(s: &str) -> Vec<char> {
    s.chars()
        .filter_map(|c| {
            super::super::radicals::ideograph(c)
                .or_else(|| c.is_alphanumeric().then_some(c))
                .map(|ch| ch.to_ascii_lowercase())
        })
        .collect()
}

fn is_pipe_separator_row(trimmed: &str) -> bool {
    trimmed.starts_with('|')
        && trimmed
            .bytes()
            .all(|b| matches!(b, b'|' | b'-' | b':' | b' ' | b'\t'))
        && trimmed.contains('-')
}

fn strip_blockquote_prefix(line: &str) -> &str {
    let mut s = line;
    loop {
        let trimmed = s.trim_start_matches(' ');
        if s.len() - trimmed.len() >= 4 {
            break;
        }
        let Some(after) = trimmed.strip_prefix('>') else {
            break;
        };
        s = after.strip_prefix(' ').unwrap_or(after);
    }
    s
}

/// Merge overlapping or adjacent byte ranges into a sorted, disjoint vector.
fn push_merged_span(spans: &mut Vec<std::ops::Range<usize>>, range: std::ops::Range<usize>) {
    if range.start >= range.end {
        return;
    }
    if let Some(last) = spans.last_mut()
        && range.start <= last.end
    {
        last.end = last.end.max(range.end);
    } else {
        spans.push(range);
    }
}

/// Extract CommonMark byte spans of code blocks (and optionally inline code
/// spans) using `pulldown-cmark` so fenced code inside lists, continuation
/// indents, blockquotes, tabs, and indented code blocks are all handled
/// strictly according to the CommonMark spec.
fn markdown_code_spans(markdown: &str, include_inline: bool) -> Vec<std::ops::Range<usize>> {
    use pulldown_cmark::{Event, Options, Parser, Tag};
    let mut spans = Vec::new();
    let mut in_code_block = false;
    for (event, range) in Parser::new_ext(markdown, Options::ENABLE_TABLES).into_offset_iter() {
        match event {
            Event::Start(Tag::CodeBlock(_)) => {
                in_code_block = true;
                push_merged_span(&mut spans, range);
            }
            Event::End(pulldown_cmark::TagEnd::CodeBlock) => {
                in_code_block = false;
                push_merged_span(&mut spans, range);
            }
            Event::Text(_) if in_code_block => {
                push_merged_span(&mut spans, range);
            }
            Event::Code(_) if include_inline => {
                push_merged_span(&mut spans, range);
            }
            _ => {}
        }
    }
    spans
}

fn overlaps_any_span(spans: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    if spans.is_empty() || start >= end {
        return false;
    }
    let idx = spans.partition_point(|r| r.end <= start);
    spans.get(idx).is_some_and(|r| r.start < end)
}

fn strictly_inside_span(spans: &[std::ops::Range<usize>], pos: usize) -> bool {
    let idx = spans.partition_point(|r| r.end <= pos);
    spans.get(idx).is_some_and(|r| r.start < pos && pos < r.end)
}

fn anchor_insertion_rel_offset(line: &str) -> Option<usize> {
    let mut pos = line.bytes().take_while(|&b| b == b' ').count();

    // Preserve blockquote prefixes (`> ` / `> > `) so blockquotes never split.
    while line[pos..].starts_with('>') {
        pos += 1;
        if line[pos..].starts_with(' ') {
            pos += 1;
        }
        while line[pos..].starts_with(' ') && !line[pos..].starts_with("    ") {
            pos += 1;
        }
    }
    let rest = &line[pos..];

    // Pipe-table rows place the anchor cleanly inside the opening cell so the
    // table is never split in half; separator rows are skipped.
    if let Some(after) = rest.strip_prefix('|') {
        if is_pipe_separator_row(rest.trim()) {
            return None;
        }
        return Some(pos + 1 + after.bytes().take_while(|&b| b == b' ').count());
    }

    // ATX headings (`# Heading`) place the anchor right after `# ` so no
    // empty paragraph is inserted above the heading and TOC labels stay clean.
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && rest[hashes..].starts_with(' ') {
        let ws = rest[hashes..].bytes().take_while(|&b| b == b' ').count();
        return Some(pos + hashes + ws);
    }

    // List items place the anchor right after the list marker.
    let marker_len = if rest.starts_with("- ") || rest.starts_with("* ") || rest.starts_with("+ ") {
        2
    } else {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=9).contains(&digits) && rest[digits..].starts_with(". ") {
            digits + 2
        } else {
            0
        }
    };
    Some(pos + marker_len)
}

struct IndexedLine {
    offset: usize,
    letters: Vec<char>,
}

struct PageIndex {
    lines: Vec<IndexedLine>,
    by_prefix: HashMap<[char; 3], Vec<usize>>,
}

/// Build a single-pass normalized line index for one page's Markdown, skipping
/// all CommonMark code blocks, multiline inline-code continuations, comments,
/// standalone images, and pipe-table separator rows.
fn index_page_lines(markdown: &str) -> PageIndex {
    let mut lines = Vec::new();
    let mut by_prefix: HashMap<[char; 3], Vec<usize>> = HashMap::new();
    let code_blocks = markdown_code_spans(markdown, false);
    let all_code = markdown_code_spans(markdown, true);
    let mut offset = 0usize;
    for raw_line in markdown.split_inclusive('\n') {
        let line_offset = offset;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let line_content_end = line_offset + line.len();
        offset += raw_line.len();
        if overlaps_any_span(&code_blocks, line_offset, line_content_end) {
            continue;
        }
        let Some(rel_insert) = anchor_insertion_rel_offset(line) else {
            continue;
        };
        if strictly_inside_span(&all_code, line_offset + rel_insert) {
            continue;
        }
        let inner = strip_blockquote_prefix(line);
        let trimmed = inner.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("<!--")
            || trimmed.starts_with("![")
            || is_pipe_separator_row(trimmed)
        {
            continue;
        }
        let mut clean = trimmed;
        while let Some(rest) = clean.strip_prefix("<a id=\"pdf-") {
            if let Some(end) = rest.find("</a>") {
                clean = rest[end + 4..].trim_start();
            } else {
                break;
            }
        }
        let letters = anchor_letters(clean);
        if letters.len() >= 3 {
            let key = [letters[0], letters[1], letters[2]];
            let idx = lines.len();
            lines.push(IndexedLine {
                offset: line_offset,
                letters,
            });
            by_prefix.entry(key).or_default().push(idx);
        }
    }
    PageIndex { lines, by_prefix }
}

fn find_indexed_anchor_offset(index: &PageIndex, target_line: &str) -> Option<usize> {
    let wanted = anchor_letters(target_line);
    if wanted.len() < 3 {
        return None;
    }
    let needle = &wanted[..wanted.len().min(36)];
    let key = [needle[0], needle[1], needle[2]];
    if let Some(candidates) = index.by_prefix.get(&key) {
        for &idx in candidates {
            let line = &index.lines[idx];
            if line.letters.len() >= needle.len() && line.letters.starts_with(needle) {
                return Some(line.offset);
            }
        }
    }
    if needle.len() >= 10 {
        for line in index.lines.iter().take(512) {
            if line.letters.len() >= needle.len()
                && line.letters.windows(needle.len()).any(|w| w == needle)
            {
                return Some(line.offset);
            }
        }
    }
    None
}

fn insert_anchor_at(markdown: &mut String, line_offset: usize, slug: &str) -> bool {
    let tag = format!("<a id=\"{slug}\"></a>");
    let line_end = markdown[line_offset..]
        .find('\n')
        .map_or(markdown.len(), |i| line_offset + i);
    let line = &markdown[line_offset..line_end];
    let Some(rel) = anchor_insertion_rel_offset(line) else {
        return false;
    };
    markdown.insert_str(line_offset + rel, &tag);
    true
}

fn collect_referenced_pdf_slugs(markdown: &str, out: &mut HashSet<String>) {
    use pulldown_cmark::{Event, LinkType, Options, Parser, Tag};
    for event in Parser::new_ext(markdown, Options::ENABLE_TABLES) {
        if let Event::Start(Tag::Link {
            link_type: LinkType::Inline,
            dest_url,
            ..
        }) = event
            && is_internal_anchor(&dest_url)
            && let Some(slug) = dest_url.strip_prefix('#')
        {
            out.insert(slug.to_owned());
        }
    }
}

/// Remove any inline `[label](#pdf-<slug>)` links whose `<slug>` was not placed,
/// using `pulldown-cmark` link spans so code blocks, inline code, and bracketed
/// code labels such as `[`arr[0]`](#pdf-...)` all follow CommonMark strictly.
fn unwrap_dangling_pdf_links(markdown: &str, placed: &HashSet<String>) -> String {
    use pulldown_cmark::{Event, LinkType, Options, Parser, Tag};
    if !markdown.contains("](#pdf-") {
        return markdown.to_owned();
    }
    let mut replacements: Vec<(usize, usize, &str)> = Vec::new();
    for (event, range) in Parser::new_ext(markdown, Options::ENABLE_TABLES).into_offset_iter() {
        // A linked label can split one italic caption in two. Removing just
        // the link in [*Figure 1*](...)*: text* would expose a literal "**".
        // Join only adjacent emphasis spans confirmed by the Markdown parser.
        if matches!(event, Event::Start(Tag::Emphasis))
            && let Some((_, end, label)) = replacements.last_mut()
            && *end == range.start
            && markdown[range.clone()].starts_with('*')
            && let Some(inner) = label.strip_prefix('*').and_then(|s| s.strip_suffix('*'))
            && !inner.is_empty()
            && !inner.contains(['*', '\\', '\n', '`'])
            && !inner.starts_with(char::is_whitespace)
            && !inner.ends_with(char::is_whitespace)
        {
            *label = &label[..label.len() - 1];
            *end += 1;
        }
        if let Event::Start(Tag::Link {
            link_type: LinkType::Inline,
            dest_url,
            ..
        }) = event
            && is_internal_anchor(&dest_url)
            && let Some(slug) = dest_url.strip_prefix('#')
            && !placed.contains(slug)
            && let Some(raw) = markdown.get(range.start..range.end)
            && let Some(rest) = raw.strip_prefix('[')
            && let Some(label) = rest.strip_suffix(&format!("]({dest_url})"))
            && replacements
                .last()
                .is_none_or(|&(_, prev_end, _)| range.start >= prev_end)
        {
            replacements.push((range.start, range.end, label));
        }
    }
    if replacements.is_empty() {
        return markdown.to_owned();
    }
    let mut out = String::with_capacity(markdown.len());
    let mut cursor = 0usize;
    for (start, end, label) in replacements {
        out.push_str(&markdown[cursor..start]);
        out.push_str(label);
        cursor = end;
    }
    out.push_str(&markdown[cursor..]);
    out
}

/// Inject `<a id="pdf-..."></a>` target anchors on destination pages for
/// anchors actually referenced in the output, and unwrap any `#pdf-...` links
/// whose target anchor could not be placed.
pub(in super::super) fn inject_anchors_and_clean(
    pages: &mut [(u32, &mut String)],
    anchors: &BTreeMap<u32, Vec<DestAnchor>>,
) {
    let mut referenced: HashSet<String> = HashSet::new();
    for (_, markdown) in pages.iter() {
        if markdown.contains("](#pdf-") {
            collect_referenced_pdf_slugs(markdown, &mut referenced);
        }
    }
    if referenced.is_empty() {
        return;
    }
    let mut placed: HashSet<String> = HashSet::new();
    for (page_num, markdown) in pages.iter_mut() {
        let Some(page_anchors) = anchors.get(page_num) else {
            continue;
        };
        let wanted: Vec<&DestAnchor> = page_anchors
            .iter()
            .filter(|a| referenced.contains(&a.slug))
            .collect();
        if wanted.is_empty() {
            continue;
        }
        // Index each page once, then apply insertions from highest offset to
        // lowest so earlier line offsets stay invariant.
        let indexed = index_page_lines(markdown);
        let mut pending: Vec<(usize, &str)> = Vec::new();
        for anchor in wanted {
            if let Some(offset) = find_indexed_anchor_offset(&indexed, &anchor.line_text) {
                pending.push((offset, &anchor.slug));
            }
        }
        pending.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (offset, slug) in pending {
            if insert_anchor_at(markdown, offset, slug) {
                placed.insert(slug.to_owned());
            }
        }
    }
    if placed.len() == referenced.len() {
        return;
    }
    for (_, markdown) in pages.iter_mut() {
        if markdown.contains("](#pdf-") {
            **markdown = unwrap_dangling_pdf_links(markdown, &placed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(text: &str, x: f32, width: f32) -> TextItem {
        TextItem {
            text: text.into(),
            x,
            y: 700.,
            width,
            height: 12.,
            font: "Helvetica".into(),
            font_tag: "F1".into(),
            legacy_symbol_rewrite: false,
            font_size: 12.,
            page: 1,
            is_bold: false,
            is_italic: false,
            font_weight: None,
            bold_source: None,
            fixed_pitch: Some(false),
            fill_color: None,
            stroke_color: None,
            render_mode: None,
            is_underline: false,
            is_strikeout: false,
            rotation: 0.,
            advance_known: true,
            item_type: ItemType::Text,
            mcid: None,
            baseline_shift: 0.,
        }
    }

    fn link(x0: f32, x1: f32, uri: &str) -> LinkBox {
        LinkBox {
            x0,
            y0: 697.,
            x1,
            y1: 711.,
            target: target(uri),
        }
    }

    /// The pieces' texts with their targets.
    fn read(items: &[TextItem]) -> Vec<(String, Option<String>)> {
        items
            .iter()
            .map(|item| {
                let target = match &item.item_type {
                    ItemType::Link(target) => Some(target.clone()),
                    _ => None,
                };
                (item.text.clone(), target)
            })
            .collect()
    }

    #[test]
    fn only_web_and_mail_targets_are_carried() {
        assert_eq!(
            target("https://example.com/a b(c)").as_deref(),
            Some("https://example.com/a%20b%28c%29")
        );
        assert_eq!(
            target("https://example.com/a\\_b<c>").as_deref(),
            Some("https://example.com/a\\\\_b%3Cc%3E")
        );
        assert_eq!(
            target(" mailto:a@example.com ").as_deref(),
            Some("mailto:a@example.com")
        );
        for uri in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,x",
            "/relative/page",
            "#section",
            "https:",
            "http://exa\nmple.com",
            "mailto:nobody",
        ] {
            assert_eq!(target(uri), None, "{uri}");
        }
    }

    #[test]
    fn a_run_inside_a_link_becomes_a_link_item_and_loses_its_underline() {
        let mut item = run("link text", 100., 40.);
        item.is_underline = true;
        let mut items = vec![run("Second ", 60., 38.), item];
        apply(&mut items, &[link(99.5, 140.5, "https://example.com/x")]);
        assert_eq!(
            read(&items),
            [
                ("Second ".into(), None),
                ("link text".into(), Some("https://example.com/x".into()))
            ]
        );
        assert!(!items[1].is_underline);
    }

    #[test]
    fn a_link_without_a_carried_target_only_drops_the_underline() {
        let mut item = run("Home", 72., 29.);
        item.is_underline = true;
        let mut items = vec![item];
        apply(&mut items, &[link(72., 101.3, "javascript:void(0)")]);
        assert_eq!(read(&items), [("Home".into(), None)]);
        assert!(!items[0].is_underline);
    }

    #[test]
    fn punctuation_after_a_link_stays_outside_it() {
        // "Uncategorized." with the box ending before the full stop.
        let item = run("Uncategorized.", 100., 80.);
        let mut items = vec![item];
        apply(
            &mut items,
            &[link(100., 77. + 100. - 2., "https://example.com/c")],
        );
        assert_eq!(
            read(&items),
            [
                ("Uncategorized".into(), Some("https://example.com/c".into())),
                (".".into(), None)
            ]
        );
    }

    #[test]
    fn linked_words_inside_a_merged_run_are_split_out() {
        // "See this report for supporting analysis." with the box over
        // "this report", placed by the glyph widths the estimate uses.
        let text = "See this report for supporting analysis.";
        let item = run(text, 0., 240.);
        let at = positions(&item);
        let (start, end) = (4, 15);
        let mut items = vec![item];
        apply(
            &mut items,
            &[link(at[start], at[end], "https://example.com/report")],
        );
        assert_eq!(
            read(&items),
            [
                ("See ".into(), None),
                (
                    "this report".into(),
                    Some("https://example.com/report".into())
                ),
                (" for supporting analysis.".into(), None),
            ]
        );
        // The pieces keep the run's extent between them.
        assert!((items[0].x - 0.).abs() < 1e-3);
        let last = &items[2];
        assert!((last.x + last.width - 240.).abs() < 1e-3);
    }

    #[test]
    fn a_comma_after_linked_words_is_not_linked() {
        let text = "I work at Voodoo, a French company";
        let item = run(text, 0., 200.);
        let at = positions(&item);
        let mut items = vec![item];
        // The box covers "Voodoo" only.
        apply(&mut items, &[link(at[10], at[16], "http://voodoo.io/")]);
        assert_eq!(
            read(&items),
            [
                ("I work at ".into(), None),
                ("Voodoo".into(), Some("http://voodoo.io/".into())),
                (", a French company".into(), None),
            ]
        );
    }

    #[test]
    fn a_box_the_words_do_not_span_leaves_the_run_unlinked() {
        // A box over a sliver of one long word: no word is half inside.
        let item = run("Supercalifragilistic expialidocious", 0., 200.);
        let mut items = vec![item];
        apply(&mut items, &[link(50., 60., "https://example.com/")]);
        assert_eq!(
            read(&items),
            [("Supercalifragilistic expialidocious".into(), None)]
        );
        // A box much wider than the word it holds is no reading either.
        let item = run("a b c", 0., 30.);
        let mut items = vec![item];
        apply(&mut items, &[link(10., 200., "https://example.com/")]);
        assert_eq!(read(&items), [("a b c".into(), None)]);
    }

    #[test]
    fn internal_anchor_targets_are_validated() {
        assert_eq!(
            target("#pdf-cite-calo2015robotics").as_deref(),
            Some("#pdf-cite-calo2015robotics")
        );
        assert_eq!(target("#pdf-p5-y588").as_deref(), Some("#pdf-p5-y588"));
        assert_eq!(target("#pdf-"), None);
        assert_eq!(target("#other"), None);
        assert_eq!(target("#pdf-Upper"), None);
        assert_eq!(target("#pdf-bad_slug"), None);
    }

    #[test]
    fn bracketed_citation_digits_match_even_with_proportional_drift() {
        // Simulate a long merged Computer Modern line whose narrow citation
        // boxes sit ~4pt shifted from Helvetica advance estimates.
        let text = "Evidence from computing hardware [7], task performance [8], and labor [9].";
        let item = run(text, 85., 400.);
        let at = positions(&item);
        let idx7 = text.find('7').unwrap();
        let idx8 = text.find('8').unwrap();
        let idx9 = text.find('9').unwrap();
        let links = [
            link(at[idx7] + 3.5, at[idx7 + 1] + 4.5, "#pdf-cite-7"),
            link(at[idx8] + 4.0, at[idx8 + 1] + 5.0, "#pdf-cite-8"),
            link(at[idx9] + 3.0, at[idx9 + 1] + 4.0, "#pdf-cite-9"),
        ];
        let mut items = vec![item];
        apply(&mut items, &links);
        let linked: Vec<(String, String)> = read(&items)
            .into_iter()
            .filter_map(|(t, u)| u.map(|u| (t, u)))
            .collect();
        assert_eq!(
            linked,
            [
                ("7".into(), "#pdf-cite-7".into()),
                ("8".into(), "#pdf-cite-8".into()),
                ("9".into(), "#pdf-cite-9".into()),
            ]
        );
    }

    #[test]
    fn internal_goto_links_extract_and_inject_anchors_cleanly() {
        use lopdf::{Dictionary, StringFormat, dictionary};

        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let p2_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        });
        let dest_obj = doc.add_object(dictionary! {
            "D" => vec![
                Object::Reference(p2_id),
                Object::Name(b"XYZ".to_vec()),
                Object::Real(85.0),
                Object::Real(588.0),
                Object::Null,
            ],
        });
        let annot_id = doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Link",
            "Rect" => vec![200.into(), 700.into(), 208.into(), 710.into()],
            "A" => dictionary! {
                "S" => "GoTo",
                "D" => Object::String(b"cite.demo2026".to_vec(), StringFormat::Literal),
            },
        });
        let p1_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Annots" => vec![Object::Reference(annot_id)],
        });
        let dests_tree = doc.add_object(dictionary! {
            "Names" => vec![
                Object::String(b"cite.demo2026".to_vec(), StringFormat::Literal),
                Object::Reference(dest_obj),
            ],
        });
        let names = doc.add_object(dictionary! {
            "Dests" => dests_tree,
        });
        let mut pages_dict = Dictionary::new();
        pages_dict.set("Type", "Pages");
        pages_dict.set(
            "Kids",
            vec![Object::Reference(p1_id), Object::Reference(p2_id)],
        );
        pages_dict.set("Count", 2);
        doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
            "Names" => names,
        });
        doc.trailer.set("Root", catalog_id);

        let mut page_ids = BTreeMap::new();
        page_ids.insert(1, p1_id);
        page_ids.insert(2, p2_id);
        let mut page_frames = BTreeMap::new();
        let frame = Frame {
            x: 0.0,
            y: 0.0,
            width: 600.0,
            height: 800.0,
        };
        page_frames.insert(1, frame);
        page_frames.insert(2, frame);

        // Preceding ref's last line sits just 5pt above dest.y=588 (593),
        // while the actual destination line sits below dest.y at 574.
        let mut prev_ref = run("[4] Previous reference last line.", 85., 200.);
        prev_ref.page = 2;
        prev_ref.y = 593.0;
        let mut target_ref = run("[5] Demo Author. Target paper title.", 85., 200.);
        target_ref.page = 2;
        target_ref.y = 574.0;

        let internal =
            extract_internal_links(&doc, &page_ids, &page_frames, &[prev_ref, target_ref]);
        assert_eq!(internal.link_items.len(), 1);
        assert!(matches!(
            &internal.link_items[0].item_type,
            ItemType::Link(u) if u == "#pdf-cite-demo2026"
        ));
        let p2_anchors = internal.anchors.get(&2).expect("page 2 anchor");
        assert_eq!(p2_anchors.len(), 1);
        assert_eq!(p2_anchors[0].slug, "pdf-cite-demo2026");
        assert!(p2_anchors[0].line_text.contains("Demo Author"));

        // Inject referenced anchors, keep headings clean, and unwrap dangling links.
        let mut md1 = "See \\[[5](#pdf-cite-demo2026)\\] and \\[[9](#pdf-missing)\\].".to_string();
        let mut md2 = "## References\n\n\\[4\\] Previous reference last line.\n\n\\[5\\] Demo Author. Target paper title.".to_string();
        let mut pages = vec![(1, &mut md1), (2, &mut md2)];
        inject_anchors_and_clean(&mut pages, &internal.anchors);
        assert_eq!(md1, "See \\[[5](#pdf-cite-demo2026)\\] and \\[9\\].");
        assert!(md2.contains("<a id=\"pdf-cite-demo2026\"></a>\\[5\\] Demo Author."));
        assert!(!md2.contains("<a id=\"pdf-cite-demo2026\"></a>\\[4\\]"));
    }

    #[test]
    fn internal_citation_does_not_suppress_external_link_on_same_line() {
        let text = "See example.org and [5].";
        let item = run(text, 50., 160.);
        let at = positions(&item);
        let dom_start = text.find("example.org").unwrap();
        let dom_end = dom_start + "example.org".len();
        let idx5 = text.find('5').unwrap();
        let links = [
            link(at[dom_start], at[dom_end], "https://example.org/"),
            link(at[idx5], at[idx5 + 1], "#pdf-cite-5"),
        ];
        let mut items = vec![item];
        apply(&mut items, &links);
        let linked: Vec<(String, String)> = read(&items)
            .into_iter()
            .filter_map(|(t, u)| u.map(|u| (t, u)))
            .collect();
        assert_eq!(
            linked,
            [
                ("example.org".into(), "https://example.org/".into()),
                ("5".into(), "#pdf-cite-5".into()),
            ]
        );
    }

    #[test]
    fn distinct_destinations_never_alias_slugs() {
        let mut slug_by_identity = HashMap::new();
        let mut used = HashSet::new();
        let d1 = DestTarget {
            page: 2,
            x: Some(85.0),
            y: Some(500.0),
        };
        let d2 = DestTarget {
            page: 3,
            x: Some(85.0),
            y: Some(500.0),
        };
        let (s1, new1) = allocate_slug(
            DestIdentity::Named(b"A.B".to_vec()),
            Some(b"A.B"),
            d1,
            &mut slug_by_identity,
            &mut used,
        );
        let (s2, new2) = allocate_slug(
            DestIdentity::Named(b"a-b".to_vec()),
            Some(b"a-b"),
            d2,
            &mut slug_by_identity,
            &mut used,
        );
        let (s1_again, new1_again) = allocate_slug(
            DestIdentity::Named(b"A.B".to_vec()),
            Some(b"A.B"),
            d1,
            &mut slug_by_identity,
            &mut used,
        );
        assert!(new1);
        assert!(new2);
        assert!(!new1_again);
        assert_eq!(s1, "pdf-a-b");
        assert_eq!(s2, "pdf-a-b-2");
        assert_eq!(s1_again, s1);
        assert!(is_internal_anchor(&format!("#{s2}")));
    }

    #[test]
    fn removing_a_missing_target_joins_the_two_halves_of_an_italic_caption() {
        let src = "[*Figure 7*](#pdf-f7)*: output*";
        let mut placed = HashSet::new();
        assert_eq!(
            unwrap_dangling_pdf_links(src, &placed),
            "*Figure 7: output*"
        );
        assert_eq!(
            unwrap_dangling_pdf_links("[*A*](#pdf-f7)* 2", &placed),
            "*A** 2"
        );
        assert_eq!(
            unwrap_dangling_pdf_links("[**B**](#pdf-f7) *C*", &placed),
            "**B** *C*"
        );
        placed.insert("pdf-f7".to_owned());
        assert_eq!(unwrap_dangling_pdf_links(src, &placed), src);
    }

    #[test]
    fn bookmarks_and_numbered_captions_disambiguate_whitespace_and_code_targets() {
        let line = |y, text: &str| PageLine {
            x0: 60.,
            x1: 255.,
            y,
            prefix: text.to_owned(),
        };
        let target = DestTarget {
            page: 2,
            x: Some(60.),
            y: Some(600.5),
        };
        let mut lines = vec![
            line(621., "1.2. Test cases"),
            line(600., "End of preceding paragraph."),
            line(565., "1.2. Test cases"),
            line(475., "Figure 11: a distinct example"),
            line(320., "Figure 1: the matching example"),
        ];
        let title = super::super::heading_key("1.2. Test cases".chars());
        let find = |lines: &[PageLine], title, name| {
            labelled_target_line(target, None, lines, title, name)
        };
        assert_eq!(find(&lines, Some(&title), None), Some(2));
        assert_eq!(find(&lines, Some("unrelated"), None), None);
        assert_eq!(find(&lines, None, Some(b"figure-1")), Some(4));
        assert_eq!(find(&lines, None, Some(b"figure-2")), None);
        lines.push(line(255., "Figure 1: ambiguous"));
        assert_eq!(find(&lines, None, Some(b"figure-1")), None);
        lines[2].x0 = 300.;
        lines[2].x1 = 495.;
        assert_eq!(find(&lines, Some(&title), None), None);
    }

    #[test]
    fn multi_column_dest_resolves_to_correct_column() {
        let mut left = run("[1] Left Column Author.", 60., 160.);
        left.page = 2;
        left.y = 574.0;
        let mut right = run("[2] Right Column Author.", 320., 160.);
        right.page = 2;
        right.y = 574.0;
        let lines = page_text_lines(&[left, right]);
        let p2 = lines.get(&2).unwrap();
        assert_eq!(
            p2.len(),
            2,
            "two columns on same baseline must stay separate"
        );

        let frame = Frame {
            x: 0.0,
            y: 0.0,
            width: 600.0,
            height: 800.0,
        };
        let target_right_idx = resolve_target_line(
            DestTarget {
                page: 2,
                x: Some(320.0),
                y: Some(588.0),
            },
            Some(&frame),
            p2,
        )
        .expect("right column target");
        assert!(p2[target_right_idx].prefix.contains("Right Column Author"));

        // Without X on an ambiguous multi-column baseline, decline instead of guessing.
        assert!(
            resolve_target_line(
                DestTarget {
                    page: 2,
                    x: None,
                    y: Some(588.0),
                },
                Some(&frame),
                p2,
            )
            .is_none()
        );

        // Incompatible X must NOT fall back to a lone left-column line.
        let lone_left = &p2[0..1];
        assert!(
            resolve_target_line(
                DestTarget {
                    page: 2,
                    x: Some(320.0),
                    y: Some(588.0),
                },
                Some(&frame),
                lone_left,
            )
            .is_none()
        );
    }

    #[test]
    fn internal_link_over_dotted_or_hyphenated_ref_preserves_external_link() {
        let text = "See example.org and 2.3 [1-3].";
        let item = run(text, 50., 220.);
        let at = positions(&item);
        let dom_start = text.find("example.org").unwrap();
        let dom_end = dom_start + "example.org".len();
        let sec_start = text.find("2.3").unwrap();
        let sec_end = sec_start + "2.3".len();
        let rng_start = text.find("1-3").unwrap();
        let rng_end = rng_start + "1-3".len();
        let links = [
            link(at[dom_start], at[dom_end], "https://example.org/"),
            link(at[sec_start], at[sec_end], "#pdf-sec-2-3"),
            link(at[rng_start], at[rng_end], "#pdf-cite-1-3"),
        ];
        let mut items = vec![item];
        apply(&mut items, &links);
        let linked: Vec<(String, String)> = read(&items)
            .into_iter()
            .filter_map(|(t, u)| u.map(|u| (t, u)))
            .collect();
        assert_eq!(
            linked,
            [
                ("example.org".into(), "https://example.org/".into()),
                ("2.3".into(), "#pdf-sec-2-3".into()),
                ("1-3".into(), "#pdf-cite-1-3".into()),
            ]
        );
    }

    #[test]
    fn anchor_injection_skips_code_fences_and_preserves_quotes_and_tables() {
        let mut anchors = BTreeMap::new();
        anchors.insert(
            2,
            vec![
                DestAnchor {
                    slug: "pdf-in-code".into(),
                    line_text: "let secret_code_target = 42;".into(),
                },
                DestAnchor {
                    slug: "pdf-in-qcode".into(),
                    line_text: "quoted_fence_target_value".into(),
                },
                DestAnchor {
                    slug: "pdf-in-indent".into(),
                    line_text: "indented_code_block_target".into(),
                },
                DestAnchor {
                    slug: "pdf-in-quote".into(),
                    line_text: "Quoted theorem statement".into(),
                },
                DestAnchor {
                    slug: "pdf-in-table".into(),
                    line_text: "Row Alpha Value".into(),
                },
            ],
        );
        let mut md1 = "Refs: [code](#pdf-in-code), [qf](#pdf-in-qcode), [ind](#pdf-in-indent), [quote](#pdf-in-quote), [row](#pdf-in-table).\n\n```\n[untouched](#pdf-in-code)\n```".to_string();
        let mut md2 = "```rust\nlet secret_code_target = 42;\n```\n\n> ```\n> quoted_fence_target_value\n> ```\n\n    indented_code_block_target\n\n> Quoted theorem statement\n\n| Name | Metric |\n| --- | --- |\n| Row Alpha Value | 99 |".to_string();
        let mut pages = vec![(1, &mut md1), (2, &mut md2)];
        inject_anchors_and_clean(&mut pages, &anchors);

        // Code blocks (plain fence, quoted fence, indented) received no anchors and unwrapped links.
        assert!(!md2.contains("pdf-in-code"));
        assert!(!md2.contains("pdf-in-qcode"));
        assert!(!md2.contains("pdf-in-indent"));
        assert!(md1.contains("Refs: code, qf, ind, [quote](#pdf-in-quote), [row](#pdf-in-table)."));
        assert!(md1.contains("```\n[untouched](#pdf-in-code)\n```"));
        // Blockquote kept leading `> ` intact.
        assert!(md2.contains("> <a id=\"pdf-in-quote\"></a>Quoted theorem statement"));
        // Pipe table row anchor placed inside first cell without splitting the table.
        assert!(md2.contains("| <a id=\"pdf-in-table\"></a>Row Alpha Value | 99 |"));
        assert!(!md2.contains("<a id=\"pdf-in-table\"></a>\n\n|"));
    }

    #[test]
    fn anchor_injection_skips_heading_indented_code_and_quoted_backticks_in_fence() {
        let mut anchors = BTreeMap::new();
        anchors.insert(
            2,
            vec![
                DestAnchor {
                    slug: "pdf-after-heading".into(),
                    line_text: "Example indented code target".into(),
                },
                DestAnchor {
                    slug: "pdf-after-quote-ticks".into(),
                    line_text: "Still inside outer fence target".into(),
                },
                DestAnchor {
                    slug: "pdf-in-list-fence".into(),
                    line_text: "List item fenced code target".into(),
                },
            ],
        );
        let mut md1 =
            "See [a](#pdf-after-heading), [b](#pdf-after-quote-ticks), and [c](#pdf-in-list-fence)."
                .to_string();
        let mut md2 = "## Heading\n    Example indented code target\n\n```\n> ```\nStill inside outer fence target\n```\n\n- ```rust\n  List item fenced code target\n  ```".to_string();
        let mut pages = vec![(1, &mut md1), (2, &mut md2)];
        inject_anchors_and_clean(&mut pages, &anchors);
        assert!(!md2.contains("pdf-after-heading"));
        assert!(!md2.contains("pdf-after-quote-ticks"));
        assert!(!md2.contains("pdf-in-list-fence"));
        assert_eq!(md1, "See a, b, and c.");

        // Also cover ordered-list continuation fences, quoted fences inside lists,
        // tab-indented list fences, nested list fences, and inline code spans.
        let list_anchors = BTreeMap::from([(
            2,
            vec![DestAnchor {
                slug: "pdf-list".into(),
                line_text: "List item fenced code target".into(),
            }],
        )]);
        for (open, prefix) in [
            ("10. Example\n    ```rust", "    "),
            ("- > ```rust", "  > "),
            ("-\t```rust", "    "),
            ("- - ```rust", "    "),
        ] {
            let mut src = "See [a](#pdf-list) and `[keep](#pdf-list)`.".to_string();
            let mut dst = format!("{open}\n{prefix}List item fenced code target\n{prefix}```");
            let orig_dst = dst.clone();
            inject_anchors_and_clean(&mut [(1, &mut src), (2, &mut dst)], &list_anchors);
            assert_eq!(dst, orig_dst, "must not inject anchor into {open:?}");
            assert_eq!(src, "See a and `[keep](#pdf-list)`.");
        }

        // Clickable code-styled link labels (including bracketed code such as
        // ``[`arr[0]`](#pdf-list)``) place their anchor when present and unwrap
        // cleanly when missing, while multiline inline code never gets anchors.
        for label in ["foo", "arr[0]", "T[]", "[foo](#pdf-label)"] {
            let mut src_ok = format!("See [`{label}`](#pdf-list).");
            let mut dst_ok = "List item fenced code target".to_string();
            inject_anchors_and_clean(&mut [(1, &mut src_ok), (2, &mut dst_ok)], &list_anchors);
            assert_eq!(src_ok, format!("See [`{label}`](#pdf-list)."));
            assert_eq!(
                dst_ok,
                "<a id=\"pdf-list\"></a>List item fenced code target"
            );

            let mut src_miss = format!("See [`{label}`](#pdf-list).");
            let mut dst_miss = "Some `code\nList item fenced code target`.".to_string();
            let orig_miss = dst_miss.clone();
            inject_anchors_and_clean(&mut [(1, &mut src_miss), (2, &mut dst_miss)], &list_anchors);
            assert_eq!(dst_miss, orig_miss);
            assert_eq!(src_miss, format!("See `{label}`."));
        }
    }

    #[test]
    fn same_page_explicit_cross_column_link_is_preserved() {
        use lopdf::{Dictionary, dictionary};

        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let p1_id = doc.new_object_id();

        // Normal-baseline 6pt digit `"1"` after `"See Table "` jumping to the right column.
        let cross_col_annot = doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Link",
            "Rect" => vec![114.into(), 570.into(), 120.into(), 584.into()],
            "Dest" => vec![
                Object::Reference(p1_id),
                Object::Name(b"XYZ".to_vec()),
                Object::Real(320.0),
                Object::Real(588.0),
                Object::Null,
            ],
        });
        // Raised superscript footnote mark jumping to bottom of page.
        let footnote_annot = doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Link",
            "Rect" => vec![150.into(), 570.into(), 156.into(), 582.into()],
            "Dest" => vec![
                Object::Reference(p1_id),
                Object::Name(b"XYZ".to_vec()),
                Object::Real(60.0),
                Object::Real(120.0),
                Object::Null,
            ],
        });
        doc.objects.insert(
            p1_id,
            Object::Dictionary(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
                "Annots" => vec![Object::Reference(cross_col_annot), Object::Reference(footnote_annot)],
            }),
        );
        let mut pages_dict = Dictionary::new();
        pages_dict.set("Type", "Pages");
        pages_dict.set("Kids", vec![Object::Reference(p1_id)]);
        pages_dict.set("Count", 1);
        doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        let mut page_ids = BTreeMap::new();
        page_ids.insert(1, p1_id);
        let mut page_frames = BTreeMap::new();
        page_frames.insert(
            1,
            Frame {
                x: 0.0,
                y: 0.0,
                width: 600.0,
                height: 800.0,
            },
        );

        let mut left_label = run("See Table", 60., 50.);
        left_label.y = 574.0;
        let mut left_num = run("1", 114., 6.);
        left_num.y = 574.0;
        let mut fn_mark = run("1", 150., 6.);
        fn_mark.y = 574.0;
        fn_mark.baseline_shift = 4.0;
        let mut right_target = run("Table 1: Opposite column summary.", 320., 180.);
        right_target.y = 574.0;
        let mut fn_target = run("1 Footnote explanation at page bottom.", 60., 200.);
        fn_target.y = 106.0;

        let internal = extract_internal_links(
            &doc,
            &page_ids,
            &page_frames,
            &[left_label, left_num, fn_mark, right_target, fn_target],
        );
        assert_eq!(
            internal.link_items.len(),
            1,
            "normal-baseline numeric cross-column ref must stay while raised footnote mark is skipped"
        );
        let p1_anchors = internal.anchors.get(&1).expect("page 1 anchor");
        assert_eq!(p1_anchors.len(), 1);
        assert!(p1_anchors[0].line_text.contains("Opposite column summary"));
    }
}
