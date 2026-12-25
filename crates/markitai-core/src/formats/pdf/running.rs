//! Running page headers and footers.
//!
//! A conference name, a journal title or a chapter title printed at the top
//! of the pages, or a document's title printed at their foot, is page
//! furniture, like the page number the page reader already removes. Each
//! page's Markdown would otherwise open or end with it. A header or footer
//! is recognized from the Markdown of the pages it marks and confirmed by
//! where it is printed; nothing else is removed.
use super::geometry;
use lopdf::ObjectId;
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

/// The band at the top or the foot of a page, as a fraction of its height,
/// in which a running header or footer is printed (a fifth, as Python
/// markitai 1.3.0 takes page chrome).
const BAND: f32 = 0.2;
/// The baseline difference within which two pages' lines stand at the same
/// height.
const SAME_HEIGHT: f32 = 1.5;
/// Characters a header's text has, without its page number.
const LENGTH: std::ops::RangeInclusive<usize> = 8..=160;

/// The text a page's first block shows, for comparison with other pages':
/// emphasis, underline and escapes removed, white space collapsed, and
/// digits and separators at either end (a running page number) trimmed.
/// `None` when the block is no candidate: more than one line, a heading,
/// list item, quotation, table, code fence, image or HTML block, or text
/// outside [`LENGTH`].
fn key(block: &str) -> Option<String> {
    let block = block.trim();
    if block.contains('\n')
        || block.starts_with(['#', '|', '>', '`', '!', '<', '['])
        || ["- ", "* ", "+ "]
            .iter()
            .any(|marker| block.starts_with(marker))
        || block.starts_with(|c: char| c.is_ascii_digit())
            && block
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .starts_with(['.', ')'])
    {
        return None;
    }
    let plain = block
        .replace("**", "")
        .replace("<u>", "")
        .replace("</u>", "")
        .replace(['*', '\\'], "");
    let plain = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    let separators = |c: char| c.is_ascii_digit() || c.is_whitespace() || "|·•–—-/".contains(c);
    let core = plain
        .trim_start_matches(separators)
        .trim_end_matches(separators);
    // Other numbers in the line (a chapter's, `Page 3 of 9`) change from
    // page to page too.
    (LENGTH.contains(&core.chars().count()) && core.chars().any(char::is_alphabetic))
        .then(|| core.replace(|c: char| c.is_ascii_digit(), "#"))
}

/// A page number in the forms the page reader leaves (it removes `3`,
/// `- 3 -` and `Page 3 of 9`): `3 / 9`, `第 3 页`, `第3页，共9页`, `共9页 第3页`,
/// `3 页`, `— 3 —`.
static FOLIO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:[-–—~·•]\s*\d{1,4}\s*[-–—~·•]|\d{1,4}\s*/\s*\d{1,4}|\d{1,4}\s*[页頁]|第\s*\d{1,4}\s*[页頁](?:\s*[,，、/]?\s*共\s*\d{1,4}\s*[页頁])?|共\s*\d{1,4}\s*[页頁]\s*[,，、]?\s*第\s*\d{1,4}\s*[页頁])$",
    )
    .expect("folio pattern")
});

/// The block or line as a page number, white space removed, when it is one.
fn folio(text: &str) -> Option<String> {
    let plain = text.replace("**", "").replace(['*', '\\'], "");
    let plain = plain.trim();
    (!plain.contains('\n') && FOLIO.is_match(plain))
        .then(|| plain.chars().filter(|c| !c.is_whitespace()).collect())
}

/// Each page's first block of Markdown: the page's text up to its first
/// blank line.
fn first_block(markdown: &str) -> &str {
    let text = markdown.trim_start();
    text.split("\n\n").next().unwrap_or(text)
}

/// Each page's last block of Markdown: the page's text after its last blank
/// line.
fn last_block(markdown: &str) -> &str {
    let text = markdown.trim_end();
    text.rsplit("\n\n").next().unwrap_or(text)
}

/// Where a running line is printed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Edge {
    Top,
    Bottom,
}

/// Narrow outer margin strip (as a fraction of page height) used for
/// conservative single-page running header/footer/folio filtering.
const SINGLE_PAGE_BAND: f32 = 0.12;
/// Minimum non-whitespace body characters that must remain on a page before
/// conservative single-page margin furniture is stripped.
const SINGLE_PAGE_MIN_BODY: usize = 120;

/// Single-page unambiguous page numbers / folios (extending `FOLIO` with
/// `Page N`, `Page N of M`, `Página N / M`, `Seite N`, `p. N`, standalone
/// page numbers `1..=1899` and lowercase Roman folios `i..xxxix`).
static SINGLE_PAGE_FOLIO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:(?:page|página|pagina|seite|p\.|pp\.|s\.)\s*[:.]?\s*\d{1,4}(?:\s*(?:of|de|von|/)\s*\d{1,4})?(?:\s*[-–—]\s*\d{1,4})?|[-–—~·•|]\s*\d{1,4}\s*[-–—~·•|]|\d{1,4}\s*/\s*\d{1,4}|[ivxlcdm]{1,6})$",
    )
    .expect("single-page folio pattern")
});

/// Unambiguous patent/document control IDs printed in a top/bottom margin
/// (`US 6,592,066 B1`, `EP 1 234 567 A1`).
static PATENT_ID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:US|EP|WO)\s+\d[\d,\s]{4,12}\s+[A-Z]\d?$").expect("patent pattern")
});

/// Journal citation footer/header carrying a publication year and page range
/// or volume/issue notation (`Strat. Mgmt. J., 21: 1105–1121 (2000)`,
/// `Inf. Fischwirtsch. 47(2), 2000`, `Vol. 12, No. 3`, `Res Publica 2004/1 | 81`).
static JOURNAL_META: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:\b(?:19|20)\d{2}\b.*\b\d{1,4}\s*[-–—]\s*\d{1,4}\b|\b\d{1,4}\s*[-–—]\s*\d{1,4}\b.*\b(?:19|20)\d{2}\b|\b\d{1,3}\(\d{1,3}\)\s*,?\s*(?:19|20)\d{2}\b|\b(?:vol\.|v\.\s*\d|no\.|n\.\s*\d|yıl:|sayı:|issue\s+\d).*\b(?:19|20)\d{2}\b|\b(?:19|20)\d{2}/\d{1,2}\s*\|)",
    )
    .expect("journal meta pattern")
});

/// Standalone URL/domain in an outer margin (`www.bulletphysics.org`,
/// `https://example.org/paper`).
static MARGIN_URL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:\d{1,3}\s+)?(?:https?://\S+|www\.[a-z0-9][a-z0-9.-]+\.[a-z]{2,}\S*)$")
        .expect("margin url pattern")
});

/// Inline Markdown link `[label](url)` unwrapped to `label` for comparison
/// against raw printed PDF text.
static MD_LINK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\([^\)]+\)").expect("md link pattern"));

fn strip_markdown_decorations(text: &str) -> String {
    let trimmed = text.trim();
    let without_heading = if let Some(rest) = trimmed.strip_prefix('#') {
        let rest = rest.trim_start_matches('#');
        rest.strip_prefix(' ').unwrap_or(trimmed)
    } else {
        trimmed
    };
    let unwrapped = MD_LINK.replace_all(without_heading, "$1");
    unwrapped
        .replace("**", "")
        .replace("<u>", "")
        .replace("</u>", "")
        .replace("<sup>", "")
        .replace("</sup>", "")
        .replace("<sub>", "")
        .replace("</sub>", "")
        .replace(['*', '\\'], "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn alnum_signature(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_standalone_single_page_folio(plain: &str) -> bool {
    let trimmed = plain.trim();
    if trimmed.is_empty() || trimmed.len() > 40 {
        return false;
    }
    if FOLIO.is_match(trimmed) {
        return true;
    }
    // Plain Arabic page number 1..=1899 (exclude 4-digit calendar years 1900..=2199).
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return trimmed
            .parse::<u32>()
            .is_ok_and(|n| (1..=1899).contains(&n));
    }
    // Supplement folio (`S77`, `e12`).
    if trimmed.len() >= 2
        && trimmed.len() <= 5
        && trimmed.starts_with(['S', 's', 'e'])
        && trimmed[1..].bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // Lowercase Roman numeral folio (ii, iv, ix, xiv, xxiv, etc.).
    if trimmed.len() <= 6
        && trimmed
            .bytes()
            .all(|b| matches!(b, b'i' | b'v' | b'x' | b'l'))
        && trimmed != "i"
    {
        return true;
    }
    SINGLE_PAGE_FOLIO.is_match(trimmed) && !trimmed.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_provenance_or_stamp_chrome(plain: &str) -> bool {
    let lower = plain.to_ascii_lowercase();
    if lower.len() > 360 {
        return false;
    }
    const MARKERS: &[&str] = &[
        "downloaded from ",
        "downloaded by ",
        "this content downloaded from",
        "téléchargé depuis ",
        "telecharge depuis ",
        "download and read ",
        "please cite this article",
        "to cite this article",
        "how to cite",
        "journal homepage:",
        "contents lists available at",
        "available online at ",
        "first published as ",
        "via free access",
        "all rights reserved",
        "single-user license",
        "for personal use only",
        "authorized licensed use",
        "reproduced with permission",
        "reprinted with permission",
        "published by elsevier",
        "published by springer",
        "john wiley & sons",
        "taylor & francis",
        "oxford university press",
        "cambridge university press",
        "sage publications",
        "copyright ©",
        "copyright (c)",
        "copyright 19",
        "copyright 20",
        "© 19",
        "© 20",
        "issn ",
        "e-issn",
        "doi:",
        "doi.org/",
        "arxiv:",
        "fecha de revisión",
        "data de edição:",
        "certificado de publicación",
        "este documento será custodiado",
        "código seguro de verificación",
        "verificable en ",
    ];
    if MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    if lower.contains("order #") && lower.contains("order date") {
        return true;
    }
    if lower.contains("pdf file :") && lower.contains("page") {
        return true;
    }
    if PATENT_ID.is_match(plain.trim()) || MARGIN_URL.is_match(plain.trim()) {
        return true;
    }
    false
}

/// Collect the isolated margin strip at `edge` (one or more tightly-spaced
/// lines all within [`SINGLE_PAGE_BAND`]) along with the remaining page items.
fn extreme_margin_strip<'a>(
    edge: Edge,
    items: &'a [pdf_inspector::TextItem],
    frame: &geometry::Frame,
) -> Option<(
    Vec<&'a pdf_inspector::TextItem>,
    Vec<&'a pdf_inspector::TextItem>,
)> {
    let (mut strip, mut rest) = extreme_line(edge, items, frame)?;
    let in_band = |y: f32| match edge {
        Edge::Top => y >= frame.height * (1.0 - SINGLE_PAGE_BAND),
        Edge::Bottom => y <= frame.height * SINGLE_PAGE_BAND,
    };
    if !in_band(strip[0].y) {
        return None;
    }
    // Absorb up to 2 tightly adjacent wrapped margin lines (e.g., 2-line
    // copyright + journal citation footer or Elsevier citation banner) that
    // also lie inside the outer margin band.
    let mut lines_absorbed = 1usize;
    while lines_absorbed < 3 && !rest.is_empty() {
        let strip_inner_y = match edge {
            Edge::Top => strip.iter().map(|i| i.y).fold(f32::INFINITY, f32::min),
            Edge::Bottom => strip.iter().map(|i| i.y).fold(f32::NEG_INFINITY, f32::max),
        };
        let strip_size = strip
            .iter()
            .map(|i| i.font_size)
            .fold(0.0f32, f32::max)
            .max(1.0);
        let next_y = match edge {
            Edge::Top => rest.iter().map(|i| i.y).fold(f32::NEG_INFINITY, f32::max),
            Edge::Bottom => rest.iter().map(|i| i.y).fold(f32::INFINITY, f32::min),
        };
        if !in_band(next_y) || (next_y - strip_inner_y).abs() > strip_size * 1.65 {
            break;
        }
        let mut next_line = Vec::new();
        let mut still_rest = Vec::new();
        for &item in &rest {
            if (item.y - next_y).abs() <= item.font_size.max(strip_size) * 0.35 {
                next_line.push(item);
            } else {
                still_rest.push(item);
            }
        }
        if next_line.is_empty() || still_rest.is_empty() {
            break;
        }
        strip.extend(next_line);
        rest = still_rest;
        lines_absorbed += 1;
    }
    Some((strip, rest))
}

fn strip_text(items: &[&pdf_inspector::TextItem]) -> String {
    let mut ordered = items.to_vec();
    ordered.sort_by(|a, b| {
        let dy = b.y - a.y;
        if dy.abs() <= a.font_size.max(b.font_size).max(1.0) * 0.35 {
            a.x.total_cmp(&b.x)
        } else {
            b.y.total_cmp(&a.y)
        }
    });
    ordered
        .iter()
        .map(|i| i.text.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a single-page edge block positioned strictly in the outer margin
/// strip is unambiguous running chrome (never a document title, section
/// heading, body paragraph, or content footnote).
fn is_single_page_margin_chrome(
    edge: Edge,
    block: &str,
    items: &[pdf_inspector::TextItem],
    frame: &geometry::Frame,
) -> bool {
    let trimmed = block.trim();
    if trimmed.is_empty()
        || trimmed.starts_with(['|', '>', '`', '!'])
        || trimmed.starts_with("<a ")
        || trimmed.starts_with("<table")
        || ["- ", "* ", "+ "]
            .iter()
            .any(|marker| trimmed.starts_with(marker))
    {
        return false;
    }
    let plain = strip_markdown_decorations(trimmed);
    if plain.is_empty() || plain.len() > 360 {
        return false;
    }
    let Some((strip, rest)) = extreme_margin_strip(edge, items, frame) else {
        return false;
    };
    let rest_chars: usize = rest
        .iter()
        .map(|i| i.text.chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    if rest_chars < SINGLE_PAGE_MIN_BODY {
        return false;
    }
    let body = body_size(rest.iter().copied());
    if body <= 0.0 {
        return false;
    }
    let line_max_size = strip.iter().map(|i| i.font_size).fold(0.0f32, f32::max);
    // Never strip a line set clearly larger than body text (titles / headings).
    let max_allowed = match edge {
        Edge::Top => body * 1.04,
        Edge::Bottom => body * 1.05,
    };
    if line_max_size > max_allowed {
        return false;
    }
    let size = line_max_size.max(1.0);
    let inner_y = match edge {
        Edge::Top => strip.iter().map(|i| i.y).fold(f32::INFINITY, f32::min),
        Edge::Bottom => strip.iter().map(|i| i.y).fold(f32::NEG_INFINITY, f32::max),
    };
    let gap = rest
        .iter()
        .map(|i| (i.y - inner_y).abs())
        .fold(f32::INFINITY, f32::min);
    let apart = gap >= pitch(&rest).map_or(size * 1.75, |p| p * 1.3);
    if !apart {
        return false;
    }
    // Verify the Markdown block corresponds to the isolated margin strip.
    let printed = strip_markdown_decorations(&strip_text(&strip));
    let plain_sig = alnum_signature(&plain);
    let printed_sig = alnum_signature(&printed);
    if plain_sig.is_empty() || printed_sig.is_empty() {
        return false;
    }
    let matches_strip = plain == printed
        || plain_sig == printed_sig
        || (printed_sig.len() >= 8
            && (plain_sig.starts_with(&printed_sig)
                || plain_sig.ends_with(&printed_sig)
                || printed_sig.starts_with(&plain_sig)
                || printed_sig.ends_with(&plain_sig)));
    if !matches_strip {
        return false;
    }
    // Category A: standalone page number / folio in outer margin strip.
    if !trimmed.contains('\n') && is_standalone_single_page_folio(&plain) {
        return true;
    }
    // Category B: unambiguous download / provenance / citation / copyright /
    // arXiv / patent / URL margin stamp.
    if is_provenance_or_stamp_chrome(&plain) {
        return true;
    }
    // Category C: journal metadata line in outer margin strip (`Strat. Mgmt. J.,
    // 21: 1105–1121 (2000)`, `Res Publica 2004/1 | 81`).
    let well_apart = gap >= pitch(&rest).map_or(size * 1.9, |p| p * 1.5);
    if well_apart && JOURNAL_META.is_match(&plain) && plain.len() <= 200 {
        return true;
    }
    // Category D: single-line running header/footer in the outermost 11% margin
    // strip carrying an edge folio (`1116 K. M. Eisenhardt and J. A. Martin`,
    // `xxiv Research handbook...`, `Facultad Nacional S77`, `6 Malte Hagener`).
    let in_outer_11 = match edge {
        Edge::Top => inner_y >= frame.height * 0.89,
        Edge::Bottom => inner_y <= frame.height * 0.11,
    };
    if !in_outer_11 || trimmed.contains('\n') || !well_apart || plain.len() > 160 {
        return false;
    }
    let smaller = strip.iter().all(|i| i.font_size < body * 0.96);
    let all_italic = strip.iter().all(|i| i.is_italic);
    let underlined = trimmed.contains("<u>");
    let has_wide_gutter = strip.windows(2).any(|w| {
        (w[0].y - w[1].y).abs() <= size * 0.35 && w[1].x - (w[0].x + w[0].width) >= size * 2.0
    });
    let first_tok = plain.split_whitespace().next().unwrap_or("");
    let last_tok = plain.split_whitespace().last().unwrap_or("");
    let edge_folio = |tok: &str| {
        tok.parse::<u32>().is_ok_and(|n| (2..=9999).contains(&n))
            || (tok.len() >= 2
                && tok.len() <= 5
                && tok.starts_with(['S', 's', 'e', 'A', 'B'])
                && tok[1..].bytes().all(|b| b.is_ascii_digit()))
            || (tok.len() <= 6
                && tok.bytes().all(|b| matches!(b, b'i' | b'v' | b'x' | b'l'))
                && tok != "i")
    };
    let has_folio = edge_folio(first_tok) || edge_folio(last_tok);
    has_folio
        && plain.chars().any(char::is_alphabetic)
        && (smaller || all_italic || has_wide_gutter || underlined || plain.contains(" | "))
}

/// The pages whose Markdown opens with a running header (`Edge::Top`) or
/// ends with a running footer (`Edge::Bottom`); see [`key`] for the text
/// compared. Such a line opens (or ends) two pages with text or more, and on
/// each page where it is removed it is the page's topmost (or bottommost)
/// text, all of it on one baseline in the top (or bottom) [`BAND`] of the
/// page and smaller than the body text, or, for a footer set apart from the
/// text above it, at the height of the same footer on another page; `position` reads those pages'
/// positioned text. A page number in a form the page reader leaves
/// ([`folio`]) goes from any page where it is that line. On single-page PDFs
/// (or pages with unambiguous provenance/folio margin stamps), conservative
/// margin-band filtering removes isolated page chrome without touching titles
/// or body text. A page whose position is not known (rotated, or not in
/// `frames`) keeps its text.
pub(super) fn marked(
    edge: Edge,
    pages: &[(u32, &str)],
    frames: &BTreeMap<u32, geometry::Frame>,
    position: &dyn Fn(&HashSet<u32>) -> Vec<pdf_inspector::TextItem>,
) -> HashSet<u32> {
    if pages.is_empty() {
        return HashSet::new();
    }
    if pages.len() == 1 {
        let (number, markdown) = pages[0];
        let Some(frame) = frames.get(&number) else {
            return HashSet::new();
        };
        let block = match edge {
            Edge::Top => first_block(markdown),
            Edge::Bottom => last_block(markdown),
        };
        let trimmed = block.trim();
        let plain = strip_markdown_decorations(trimmed);
        // Fast pre-check before querying positioned text: skip obviously normal
        // long paragraphs, tables, lists, and code blocks.
        if plain.is_empty()
            || plain.len() > 360
            || trimmed.starts_with(['|', '>', '`', '!'])
            || trimmed.starts_with("<a ")
            || trimmed.starts_with("<table")
        {
            return HashSet::new();
        }
        let items: Vec<pdf_inspector::TextItem> = position(&HashSet::from([number]))
            .into_iter()
            .filter(|item| {
                item.page == number
                    && matches!(item.item_type, pdf_inspector::types::ItemType::Text)
                    && !item.text.trim().is_empty()
            })
            .collect();
        return if is_single_page_margin_chrome(edge, block, &items, frame) {
            HashSet::from([number])
        } else {
            HashSet::new()
        };
    }
    let mut by_key: HashMap<String, Vec<u32>> = HashMap::new();
    // A page number goes on any page where it is printed alone in the band.
    let mut folios: HashMap<u32, String> = HashMap::new();
    for &(number, markdown) in pages {
        let block = match edge {
            Edge::Top => first_block(markdown),
            Edge::Bottom => last_block(markdown),
        };
        if let Some(key) = key(block) {
            by_key.entry(key).or_default().push(number);
        } else if let Some(folio) = folio(block) {
            folios.insert(number, folio);
        }
    }
    let enough = |count: usize| count >= 2;
    by_key.retain(|_, numbers| enough(numbers.len()));
    if by_key.is_empty() && folios.is_empty() {
        return HashSet::new();
    }
    let candidates: HashSet<u32> = by_key
        .values()
        .flatten()
        .chain(folios.keys())
        .copied()
        .collect();
    let mut items_by_page: BTreeMap<u32, Vec<pdf_inspector::TextItem>> = BTreeMap::new();
    for item in position(&candidates) {
        if matches!(item.item_type, pdf_inspector::types::ItemType::Text)
            && !item.text.trim().is_empty()
        {
            items_by_page.entry(item.page).or_default().push(item);
        }
    }
    // A page that holds little besides the line (a page of pictures) is
    // measured against the body text of the other pages.
    let document_body = body_size(items_by_page.values().flatten());
    let mut stripped = HashSet::new();
    for (line, numbers) in by_key {
        // Each page's printed line: its height and whether it is set smaller
        // than the body text.
        let printed: Vec<(u32, f32, bool, bool)> = numbers
            .into_iter()
            .filter_map(|number| {
                let (frame, items) = (frames.get(&number)?, items_by_page.get(&number)?);
                let (y, small, apart) = printed_at(edge, items, frame, &line, document_body)?;
                Some((number, y, small, apart))
            })
            .collect();
        // A footer may be set at the body size when it stands apart from
        // the text above it and at the same height on another page; a header
        // must be smaller (a paragraph can open every page).
        let confirmed: Vec<u32> = printed
            .iter()
            .filter(|(number, y, small, apart)| {
                *small
                    || (edge == Edge::Bottom
                        && *apart
                        && printed.iter().any(|(other, other_y, _, _)| {
                            other != number && (other_y - y).abs() <= SAME_HEIGHT
                        }))
            })
            .map(|(number, _, _, _)| *number)
            .collect();
        if enough(confirmed.len()) {
            stripped.extend(confirmed);
        }
    }
    for (number, shown) in folios {
        if let (Some(frame), Some(items)) = (frames.get(&number), items_by_page.get(&number))
            && extreme_line(edge, items, frame)
                .is_some_and(|(line, _)| folio(&line_text(&line)).as_ref() == Some(&shown))
        {
            stripped.insert(number);
        }
    }
    stripped
}

/// The topmost (or bottommost) line of a page, when it lies in the page's
/// top (or bottom) [`BAND`], and the page's other items.
fn extreme_line<'a>(
    edge: Edge,
    items: &'a [pdf_inspector::TextItem],
    frame: &geometry::Frame,
) -> Option<(
    Vec<&'a pdf_inspector::TextItem>,
    Vec<&'a pdf_inspector::TextItem>,
)> {
    let text = items.iter().filter(|item| {
        matches!(item.item_type, pdf_inspector::types::ItemType::Text)
            && !item.text.trim().is_empty()
    });
    let at = text
        .clone()
        .map(|item| item.y)
        .fold(None, |at: Option<f32>, y| {
            Some(at.map_or(y, |at| match edge {
                Edge::Top => at.max(y),
                Edge::Bottom => at.min(y),
            }))
        })?;
    let inside = match edge {
        Edge::Top => at >= frame.height * (1. - BAND),
        Edge::Bottom => at <= frame.height * BAND,
    };
    if !at.is_finite() || !inside {
        return None;
    }
    let (mut line, rest): (Vec<_>, Vec<_>) =
        text.partition(|item| (item.y - at).abs() <= item.font_size.max(1.) * 0.2);
    line.sort_by(|a, b| a.x.total_cmp(&b.x));
    Some((line, rest))
}

/// A numbered line at the very bottom can bridge two otherwise independent
/// columns. Wait for opposite outside folios and the exact same text at
/// the opposite end on at least three pages. Also require the middle part
/// to recur: never suppress a one-off note in this band.
pub(super) fn facing_feet<'a>(
    pages: &'a BTreeMap<u32, Vec<pdf_inspector::TextItem>>,
    geometry: &BTreeMap<u32, geometry::PageGeometry>,
) -> Vec<&'a pdf_inspector::TextItem> {
    let mut found = Vec::new();
    if pages.len() < 3 {
        return found;
    }
    let mut groups = HashMap::<_, Vec<_>>::new();
    for (&page, items) in pages {
        let Some((frame, ..)) = geometry.get(&page) else {
            continue;
        };
        let Some((mut line, mut rest)) = extreme_line(Edge::Bottom, items, frame) else {
            continue;
        };
        let mut wrap = None;
        if let [tail] = &*line
            && tail.y < frame.height * 0.055
            && tail.font_size > 0.
            && (tail.x + tail.width * 0.5 - frame.width * 0.5).abs() < frame.width * 0.08
            && tail.text.chars().any(char::is_alphabetic)
            && tail.text.len() <= 96
        {
            let top = rest
                .iter()
                .map(|i| i.y)
                .reduce(f32::min)
                .unwrap_or(f32::INFINITY);
            if (0.9..=1.5).contains(&((top - tail.y) / tail.font_size)) {
                wrap = Some(*tail);
                (line, rest) = rest
                    .into_iter()
                    .partition(|t| (t.y - top).abs() < t.font_size * 0.2);
                line.sort_by(|a, b| a.x.total_cmp(&b.x));
            }
        }
        if line.len() < 2
            || line.len() > 10
            || rest.is_empty()
            || line[0].y > frame.height * 0.08
            || line[0].x > frame.width * 0.2
            || line
                .last()
                .is_none_or(|t| t.x + t.width < frame.width * 0.8)
        {
            continue;
        }
        let size = line.iter().map(|t| t.font_size).fold(1., f32::max);
        if rest.iter().any(|i| i.y - line[0].y < 1.5 * size)
            || line
                .windows(2)
                .filter(|p| p[1].x - p[0].x - p[0].width > 3. * size)
                .count()
                < 2.min(line.len() - 1)
                && wrap.is_none()
        {
            continue;
        }
        let first = line[0].text.trim();
        let last = line[line.len() - 1].text.trim();
        let (right, label) = if first.parse::<u32>() == Ok(page) {
            (false, last)
        } else if last.parse::<u32>() == Ok(page) {
            (true, first)
        } else {
            continue;
        };
        let mut middle = line_text(&line[1..line.len() - 1]);
        if let Some(tail) = wrap {
            if line.len() < 3
                || tail.x < line[0].x + line[0].width
                || tail.x + tail.width > line[line.len() - 1].x
            {
                continue;
            }
            middle.push(' ');
            middle.push_str(&tail.text);
            line.push(tail);
        }
        if !LENGTH.contains(&label.chars().count())
            || !label.chars().any(char::is_alphabetic)
            || middle.len() > 192
            || (!middle.is_empty() && !middle.chars().any(char::is_alphabetic))
        {
            continue;
        }
        groups
            .entry((label, (line[0].y / 2.).round() as i32))
            .or_default()
            .push((middle, right, line));
    }
    for group in groups.into_values() {
        if group.len() < 3
            || !group.iter().any(|(_, right, _)| *right)
            || !group.iter().any(|(_, right, _)| !*right)
        {
            continue;
        }
        let mut counts = HashMap::new();
        for (middle, _, _) in &group {
            *counts.entry(middle).or_insert(0usize) += 1;
        }
        for (middle, _, line) in &group {
            if counts[middle] >= 2 {
                found.extend(line.iter().copied());
            }
        }
    }
    found
}

/// A running line can look like three prose columns separated by large
/// gaps. Identify the first run of such lines for the layout pass. This
/// does not remove any text: the final Markdown still goes through `marked`.
pub(super) fn split_margins<'a>(
    pages: &'a BTreeMap<u32, Vec<pdf_inspector::TextItem>>,
    geometry: &BTreeMap<u32, geometry::PageGeometry>,
) -> Vec<&'a pdf_inspector::TextItem> {
    let mut found = Vec::new();
    if pages.len() < 2 {
        return found;
    }
    for edge in [Edge::Top, Edge::Bottom] {
        let mut groups = HashMap::<String, Vec<&pdf_inspector::TextItem>>::new();
        for (page, items) in pages {
            let Some((frame, ..)) = geometry.get(page) else {
                continue;
            };
            let Some((line, rest)) = extreme_line(edge, items, frame) else {
                continue;
            };
            if line.len() < 3 || rest.is_empty() {
                continue;
            }
            let size = line.iter().map(|i| i.font_size).fold(1., f32::max);
            if line
                .windows(2)
                .filter(|p| p[1].x - p[0].x - p[0].width > 3. * size)
                .count()
                >= 2
                && rest.iter().all(|i| (i.y - line[0].y).abs() > 1.5 * size)
                && let Some(k) = key(&line_text(&line))
            {
                groups.entry(k).or_default().push(line[0]);
            }
        }
        for mut runs in groups.into_values() {
            runs.sort_by(|a, b| a.y.total_cmp(&b.y));
            for pair in runs.windows(2) {
                if pair[1].y - pair[0].y <= SAME_HEIGHT {
                    found.extend_from_slice(pair);
                }
            }
        }
    }
    found
}

/// A line's text, its items in reading order.
fn line_text(line: &[&pdf_inspector::TextItem]) -> String {
    line.iter()
        .map(|item| item.text.trim())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The size most of a page's characters are set in.
fn body_size<'a>(items: impl IntoIterator<Item = &'a pdf_inspector::TextItem>) -> f32 {
    let mut sizes: BTreeMap<i32, usize> = BTreeMap::new();
    for item in items {
        *sizes
            .entry((item.font_size * 10.).round() as i32)
            .or_default() += item.text.chars().filter(|c| !c.is_whitespace()).count();
    }
    sizes
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map_or(0., |(size, _)| size as f32 / 10.)
}

/// The baseline of the topmost (or bottommost) text of a page when that is
/// `shown`, on one baseline in the page's top (or bottom) band, whether it
/// is set smaller than the page's body text, and whether it stands apart
/// from the page's other text. A page with less text
/// besides the line than the line itself is measured against
/// `document_body`.
fn printed_at(
    edge: Edge,
    items: &[pdf_inspector::TextItem],
    frame: &geometry::Frame,
    shown: &str,
    document_body: f32,
) -> Option<(f32, bool, bool)> {
    let (line, rest) = extreme_line(edge, items, frame)?;
    let letters = |items: &[&pdf_inspector::TextItem]| {
        items
            .iter()
            .map(|item| item.text.chars().filter(|c| !c.is_whitespace()).count())
            .sum::<usize>()
    };
    let body = if letters(&rest) > letters(&line) {
        body_size(items)
    } else {
        document_body
    };
    let small = line.iter().all(|item| item.font_size < body * 0.95);
    // A line at the body size must stand apart from the text beside it, as
    // page chrome does: further from it than the page's lines are from each
    // other (its median baseline pitch), or two of its sizes when the page
    // has no run of lines to measure.
    let size = line
        .iter()
        .map(|item| item.font_size)
        .fold(0f32, f32::max)
        .max(1.);
    let gap = rest
        .iter()
        .map(|item| (item.y - line[0].y).abs())
        .fold(f32::INFINITY, f32::min);
    let apart = gap >= pitch(&rest).map_or(size * 2., |pitch| pitch * 1.4);
    key(&line_text(&line))
        .is_some_and(|key| same_line(&key, shown))
        .then(|| (line[0].y, small, apart))
}

/// The median distance between the baselines of consecutive lines of
/// `items`, when there are a few lines close enough to be running text.
fn pitch(items: &[&pdf_inspector::TextItem]) -> Option<f32> {
    let mut baselines: Vec<f32> = items.iter().map(|item| item.y).collect();
    baselines.sort_by(|a, b| b.total_cmp(a));
    baselines.dedup_by(|a, b| (*a - *b).abs() <= 1.);
    let mut gaps: Vec<f32> = baselines
        .windows(2)
        .map(|pair| pair[0] - pair[1])
        .filter(|gap| *gap > 0. && *gap < 60.)
        .collect();
    if gaps.len() < 3 {
        return None;
    }
    gaps.sort_by(f32::total_cmp);
    Some(gaps[gaps.len() / 2])
}

/// Whether the key of a printed line is `shown`, the key of the Markdown
/// block: the same text, or that text with the `Page N` the page reader
/// removed from the block (`Page 3 Publication 501 (2025)`).
fn same_line(printed: &str, shown: &str) -> bool {
    printed == shown
        || [printed.strip_prefix(shown), printed.strip_suffix(shown)]
            .into_iter()
            .flatten()
            .any(|rest| {
                let rest = rest.trim_matches(|c: char| c.is_whitespace() || "|·•–—-/#".contains(c));
                rest.eq_ignore_ascii_case("page") || rest.eq_ignore_ascii_case("p.")
            })
}

/// Remove the first (`Edge::Top`) or last (`Edge::Bottom`) block of
/// `markdown` (see [`marked`]).
pub(super) fn strip(edge: Edge, markdown: &mut String) {
    *markdown = match edge {
        Edge::Top => match markdown.trim_start().split_once("\n\n") {
            Some((_, rest)) => rest.trim_start().to_owned(),
            None => String::new(),
        },
        Edge::Bottom => match markdown.trim_end().rsplit_once("\n\n") {
            Some((rest, _)) => rest.trim_end().to_owned(),
            None => String::new(),
        },
    };
}

/// The visible page box of each listed page, for [`marked`].
pub(super) fn frames(
    pdf: &lopdf::Document,
    page_ids: &BTreeMap<u32, ObjectId>,
    pages: &[u32],
) -> BTreeMap<u32, geometry::Frame> {
    pages
        .iter()
        .filter_map(|&number| {
            let id = page_ids.get(&number)?;
            geometry::frame(pdf, *id).map(|frame| (number, frame))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_key_ignores_its_page_number_and_styling() {
        assert_eq!(
            key("Proc. of the Conference on Probes 2026").as_deref(),
            Some("Proc. of the Conference on Probes")
        );
        assert_eq!(
            key("**Chapter 3 — Methods** | 17").as_deref(),
            Some("Chapter # — Methods")
        );
        for block in [
            "# A heading",
            "- an item",
            "1. an item",
            "|a|b|",
            "line one\nline two",
            "42",
            "Short",
        ] {
            assert_eq!(key(block), None, "{block}");
        }
    }

    #[test]
    fn a_printed_line_may_keep_the_page_number_its_block_lost() {
        let shown = key("**Publication 501 (2025)**").unwrap();
        assert!(same_line(
            &key("Page 3 Publication 501 (2025)").unwrap(),
            &shown
        ));
        assert!(same_line(
            &key("Publication 501 (2025) Page 4").unwrap(),
            &shown
        ));
        assert!(!same_line(
            &key("Draft Publication 501 (2025)").unwrap(),
            &shown
        ));
    }

    #[test]
    fn page_numbers_the_reader_leaves_are_recognized() {
        for text in [
            "3 / 9",
            "第 3 页",
            "第3页，共9页",
            "共 9 页 第 3 页",
            "— 3 —",
            "**12 页**",
        ] {
            assert!(folio(text).is_some(), "{text}");
        }
        assert_eq!(folio("第 3 页").as_deref(), Some("第3页"));
        for text in [
            "3/9 of the budget",
            "第三章",
            "Page 3 explains it",
            "1 / 2 cup",
            "2026",
        ] {
            assert!(folio(text).is_none(), "{text}");
        }
    }

    #[test]
    fn strip_removes_only_the_first_or_the_last_block() {
        let mut markdown = "Running head\n\nFirst paragraph.\n\nSecond.".to_owned();
        strip(Edge::Top, &mut markdown);
        assert_eq!(markdown, "First paragraph.\n\nSecond.");
        strip(Edge::Bottom, &mut markdown);
        assert_eq!(markdown, "First paragraph.");
        let mut alone = "Running head".to_owned();
        strip(Edge::Top, &mut alone);
        assert_eq!(alone, "");
        let mut alone = "Running foot\n".to_owned();
        strip(Edge::Bottom, &mut alone);
        assert_eq!(alone, "");
    }
}
