//! Page furniture beside an article's body.
//!
//! [`beside_body`] reads the content region of a full page as running text: the
//! body is the innermost element holding three fifths of the region's text
//! (words outside links and headings), and what stands beside it without saying
//! much is page furniture. The evidence is how much text a block holds, how it
//! is made (links, headings, pictures, code, dates) and where it stands; short
//! marks (a reading time, a count of likes) are read from their words, and only
//! a featured comment inside the body is known by its class name.

use super::Attribute;
use super::article::{
    chrome_id, discarded, featured_comment, feed_link, first_heading, furniture,
    has_non_widget_furniture, heading, id_matches_substring, is_hash_link, name_word,
    non_link_words_capped, note, structured_page, teaser,
};
use super::facts::Facts;
use scraper::{ElementRef, Node};
use std::collections::HashSet;

/// The body must have this many words of running text ...
const MIN_BODY: usize = 70;
/// ... in at least this many runs as long as a paragraph.
const MIN_PARAGRAPHS: usize = 2;
const MIN_PARAGRAPH: usize = 14;
/// Blocks after the body are furniture below this many words together ...
const MAX_AFTER: usize = 50;
/// ... and when they hold under a third of the body's.
const AFTER_SHARE: usize = 3;
/// A leading block says no more than a label ...
const MAX_LABEL: usize = 2;
/// ... and a table of data more than a row of links.
const MAX_NAV_TABLE: usize = 4;
/// A short label above the title, in words.
const MAX_EYEBROW: usize = 4;
/// A clock above the title shows at least two times of day ...
const MIN_CLOCKS: usize = 2;
/// ... in at most this many words for each.
const MAX_CLOCK_WORDS: usize = 8;
/// A row of links after the body's last text.
const MIN_LINKS: usize = 2;
const MIN_TAIL: usize = 25;
/// A mark of the page (a reading time, a counter) in words ...
const MAX_MARK: usize = 6;
/// ... and in characters.
const MAX_MARK_CHARS: usize = 48;
/// A breadcrumb trail has fewer links than this, and the page it ends on at
/// most this many words.
const MAX_CRUMBS: usize = 6;
const MAX_CRUMB_PAGE: usize = 12;
/// An author's card, in words.
const MAX_CARD: usize = 80;
/// A sentence introducing what follows it with a colon, in words.
const MIN_INTRO: usize = 5;

/// Whether a heading's text labels the article's own supporting matter: notes,
/// sources, an appendix. Such a section is content wherever it stands.
pub(super) fn scholarly_label(text: &str) -> bool {
    let trimmed = text.trim().trim_end_matches(':');
    if trimmed.is_empty() || trimmed.len() > 20 || !trimmed.is_ascii() {
        return false;
    }
    let mut buf = [0u8; 20];
    for (dst, &src) in buf.iter_mut().zip(trimmed.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    let label = std::str::from_utf8(&buf[..trimmed.len()]).unwrap_or_default();
    matches!(
        label,
        "references"
            | "notes"
            | "footnotes"
            | "endnotes"
            | "bibliography"
            | "sources"
            | "citations"
            | "works cited"
            | "acknowledgements"
            | "acknowledgments"
            | "appendix"
    )
}

/// Zero-allocation check whether an element's heading text is a scholarly label.
fn element_has_scholarly_label(element: ElementRef<'_>) -> bool {
    let mut buf = [0u8; 48];
    short_ascii_label(element, &mut buf).is_some_and(scholarly_label)
}

/// One element of the region with what lies beneath it.
struct Mass<'a> {
    element: ElementRef<'a>,
    parent: Option<usize>,
    /// Words of running text, outside links and headings.
    text: usize,
    /// Words of all text.
    total: usize,
    /// Links.
    links: usize,
    /// Runs of running text as long as a paragraph.
    paragraphs: usize,
    /// Code, math, a note or a table of data: content, never furniture.
    keep: bool,
    /// A table read as data; it is content only when it says more than a row of
    /// navigation links.
    grid: bool,
    /// A heading not inside a link: the title of what follows.
    title: bool,
    /// A picture, a video or a date: something to see, not only to read.
    media: bool,
    /// Words of running text in the element's own text, outside its children.
    own: usize,
    /// The index after the element's last descendant.
    end: usize,
    /// A `time` element.
    dated: bool,
    /// A picture.
    picture: bool,
    /// A link to the article's author (`rel=author`, `itemprop=author`).
    author: bool,
    /// Inside a paragraph, a list item, a table, a heading, a quote or code,
    /// where a short text is part of the sentence or cell around it.
    inline: bool,
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn has_path_segment(href: &str, segments: &[&str]) -> bool {
    let trimmed = href.trim();
    let path = trimmed
        .split_once("://")
        .map_or(trimmed, |(_, rest)| {
            rest.split_once('/').map_or("", |(_, p)| p)
        })
        .split(['?', '#'])
        .next()
        .unwrap_or("");
    path.split('/')
        .any(|seg| segments.iter().any(|s| seg.eq_ignore_ascii_case(s)))
}

/// Zero-allocation normalized short ASCII text extractor into a stack buffer.
fn short_ascii_label<'b>(element: ElementRef<'_>, buf: &'b mut [u8; 48]) -> Option<&'b str> {
    let mut len = 0usize;
    let mut need_space = false;
    for chunk in element.text() {
        for &b in chunk.as_bytes() {
            if b.is_ascii_whitespace() {
                if len > 0 {
                    need_space = true;
                }
                continue;
            }
            if !b.is_ascii() {
                return None;
            }
            if need_space {
                if len >= buf.len() {
                    return None;
                }
                buf[len] = b' ';
                len += 1;
                need_space = false;
            }
            if len >= buf.len() {
                return None;
            }
            buf[len] = b.to_ascii_lowercase();
            len += 1;
        }
    }
    (len > 0).then(|| std::str::from_utf8(&buf[..len]).unwrap_or_default())
}

fn element_has_footer_name(element: ElementRef<'_>) -> bool {
    if name_word(element, &["footer", "lastmod", "feedback"]) {
        return true;
    }
    let value = element.value();
    if value.attrs.is_empty() {
        return false;
    }
    const PATTERNS: [&[u8]; 5] = [
        b"page-meta",
        b"post-meta",
        b"article-footer",
        b"doc-footer",
        b"pre-footer",
    ];
    if value
        .attribute("class")
        .is_some_and(|v| PATTERNS.iter().any(|p| contains_ascii_ci(v, p)))
    {
        return true;
    }
    chrome_id(element).is_some_and(|id| PATTERNS.iter().any(|p| id_matches_substring(id, p)))
}

fn element_has_cta_name(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if value.attrs.is_empty() {
        return false;
    }
    const PATTERNS: [&[u8]; 2] = [b"call-to-action", b"recipe-cta"];
    if value
        .attribute("class")
        .is_some_and(|v| PATTERNS.iter().any(|p| contains_ascii_ci(v, p)))
    {
        return true;
    }
    chrome_id(element).is_some_and(|id| PATTERNS.iter().any(|p| id_matches_substring(id, p)))
}

fn is_docs_footer_heading(label: &str) -> bool {
    let norm = label
        .trim()
        .trim_end_matches([':', '?', '!'])
        .to_ascii_lowercase();
    norm == "feedback"
        || norm == "contribute"
        || norm == "page information"
        || norm == "about this page"
        || norm.starts_with("help improve")
        || norm.starts_with("was this page helpful")
        || norm.starts_with("is this page helpful")
}

fn is_supporting_section(element: ElementRef<'_>) -> bool {
    first_heading(element).is_some_and(|h| {
        let label = super::plain(h)
            .trim()
            .trim_end_matches(':')
            .to_ascii_lowercase();
        scholarly_label(&label)
            || matches!(
                label.as_str(),
                "see also" | "further reading" | "external links"
            )
    })
}

/// Lazily collected link/widget signals for a single trailing candidate block
/// (never computed eagerly on every DOM node during `Region::scan`).
#[derive(Default)]
struct TrailingSignals {
    rel_tag_links: usize,
    path_tag_links: usize,
    author_links: usize,
    has_bio_cta: bool,
    docs_action_links: usize,
    forge_commit_links: usize,
    has_feedback_control: bool,
    has_local_author_name: bool,
    has_local_footer_name: bool,
}

fn scan_trailing_signals(element: ElementRef<'_>) -> TrailingSignals {
    let mut sig = TrailingSignals::default();
    let check_name_el = |el: ElementRef<'_>, sig: &mut TrailingSignals| {
        if !sig.has_local_author_name && name_word(el, &["author", "authors", "bio", "byline"]) {
            sig.has_local_author_name = true;
        }
        if !sig.has_local_footer_name && element_has_footer_name(el) {
            sig.has_local_footer_name = true;
        }
    };
    check_name_el(element, &mut sig);
    // Also check direct wrapper children (e.g. `<section id="foot"><div class="article-footer__inner">`,
    // `<div class="has-odd-items"><div class="wp-block-tc23-author-card">`), but NOT arbitrary
    // descendant heading slugs (`<h2 id="negative-feedback">`).
    for child in element.child_elements() {
        if matches!(child.value().name(), "div" | "section" | "aside" | "footer") {
            check_name_el(child, &mut sig);
        }
    }

    let mut label_buf = [0u8; 48];
    for node in element.descendants().filter_map(ElementRef::wrap) {
        let value = node.value();
        let tag = value.name();
        if !sig.has_feedback_control
            && (matches!(tag, "button" | "fieldset")
                || (tag.contains('-') && (tag.ends_with("-feedback") || tag.ends_with("-button")))
                || (tag == "template"
                    && (value.attribute("shadowrootmode").is_some()
                        || value.attribute("shadowroot").is_some())))
        {
            sig.has_feedback_control = true;
        }
        if tag != "a" {
            continue;
        }
        let Some(href) = value.attribute("href") else {
            continue;
        };
        let rel = value.attribute("rel");
        if rel.is_some_and(|r| {
            r.split_ascii_whitespace()
                .any(|t| t.eq_ignore_ascii_case("tag"))
        }) {
            sig.rel_tag_links += 1;
            sig.path_tag_links += 1;
        } else if has_path_segment(
            href,
            &["tag", "tags", "topic", "topics", "category", "categories"],
        ) {
            sig.path_tag_links += 1;
        }

        let label = short_ascii_label(node, &mut label_buf);
        let is_bio_label = label.is_some_and(|l| matches!(l, "view bio" | "read bio" | "full bio"));
        if is_bio_label {
            sig.has_bio_cta = true;
        }
        if value.attribute("itemprop") == Some("author")
            || rel.is_some_and(|r| {
                r.split_ascii_whitespace()
                    .any(|t| t.eq_ignore_ascii_case("author"))
            })
            || has_path_segment(
                href,
                &["author", "authors", "writer", "writers", "contributors"],
            )
            || is_bio_label
        {
            sig.author_links += 1;
        }

        let explicit_docs_label = label.is_some_and(|l| {
            matches!(
                l,
                "view this page on github"
                    | "edit this page"
                    | "edit this page on github"
                    | "edit on github"
                    | "report a problem"
                    | "report a problem with this content"
                    | "report an issue"
                    | "learn how to contribute"
                    | "suggest an edit"
                    | "improve this page"
                    | "view source"
            )
        });
        if explicit_docs_label {
            sig.docs_action_links += 1;
        } else {
            let trimmed = href.trim();
            let is_forge = contains_ascii_ci(trimmed, b"github.com/")
                || contains_ascii_ci(trimmed, b"gitlab.com/");
            if is_forge {
                if contains_ascii_ci(trimmed, b"/edit/")
                    || contains_ascii_ci(trimmed, b"/issues/new")
                {
                    sig.docs_action_links += 1;
                } else if contains_ascii_ci(trimmed, b"/commit/") {
                    sig.forge_commit_links += 1;
                }
            }
        }
    }
    sig
}

/// The elements of a region in document order, each before its descendants.
struct Region<'a> {
    nodes: Vec<Mass<'a>>,
}

/// Elements whose text is a sentence, a cell or code: what stands inside them
/// is part of that text, never a mark of the page by itself.
fn sentence_or_cell(element: ElementRef<'_>) -> bool {
    heading(element)
        || matches!(
            element.value().name(),
            "p" | "li"
                | "dt"
                | "dd"
                | "table"
                | "caption"
                | "figcaption"
                | "blockquote"
                | "pre"
                | "code"
        )
}

impl<'a> Region<'a> {
    /// Measure every element of `root` that is not itself left out of a page.
    fn scan(facts: &Facts, root: ElementRef<'a>) -> Self {
        let mut region = Self {
            nodes: Vec::with_capacity(256),
        };
        let mut text_tenths: Vec<usize> = Vec::with_capacity(256);
        // (element, parent, plain_weight [10=prose, 7=#hash anchor, 0=link/heading], inline)
        let mut stack = vec![(root, None, 10usize, false)];
        while let Some((element, parent, plain_weight, inline)) = stack.pop() {
            if discarded(facts, element) && parent.is_some() {
                continue;
            }
            let index = region.nodes.len();
            let value = element.value();
            let name = value.name();
            let is_heading = heading(element);
            let has_href = name == "a" && value.attribute("href").is_some();
            let title = is_heading && plain_weight == 10;
            let next_weight = if is_heading {
                0
            } else if has_href {
                if plain_weight == 10 && is_hash_link(element) {
                    // Discount in-page `#hash` anchors at 0.3× link density (0.7× prose credit)
                    // so cross-reference blocks in technical docs are not dropped as nav chrome.
                    7
                } else {
                    0
                }
            } else {
                plain_weight
            };
            let next_inline = inline || sentence_or_cell(element);
            let (mut tenths, mut total, mut paragraphs, mut own) = (0usize, 0, 0, 0);
            if name == "pre" {
                let words: usize = element.text().map(super::count_words).sum();
                total = words;
                if next_weight == 10 {
                    tenths = words.saturating_mul(10);
                    own = words;
                }
            } else {
                for child in element.children() {
                    match child.value() {
                        Node::Text(run) => {
                            let words = super::count_words(run);
                            total += words;
                            if next_weight == 10 {
                                tenths = tenths.saturating_add(words.saturating_mul(10));
                                own += words;
                                paragraphs += usize::from(words >= MIN_PARAGRAPH);
                            } else if next_weight == 7 {
                                tenths = tenths.saturating_add(words.saturating_mul(7));
                            }
                        }
                        Node::Element(_) if next_inline => {
                            if let Some(child_el) = ElementRef::wrap(child)
                                && let Some(leaf_text) =
                                    super::article::folded_inline_leaf_text(child_el)
                                && !leaf_text.is_empty()
                            {
                                let words = super::count_words(leaf_text);
                                total += words;
                                if next_weight == 10 {
                                    tenths = tenths.saturating_add(words.saturating_mul(10));
                                    own = own.max(words);
                                    paragraphs += usize::from(words >= MIN_PARAGRAPH);
                                } else if next_weight == 7 {
                                    tenths = tenths.saturating_add(words.saturating_mul(7));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let author = !value.attrs.is_empty()
                && (value.attribute("itemprop") == Some("author")
                    || (name == "a"
                        && value.attribute("rel").is_some_and(|rel| {
                            rel.split_ascii_whitespace()
                                .any(|token| token.eq_ignore_ascii_case("author"))
                        })));
            text_tenths.push(tenths);
            region.nodes.push(Mass {
                element,
                parent,
                text: 0,
                total,
                links: usize::from(has_href),
                paragraphs,
                keep: matches!(name, "pre" | "math")
                    || (name == "dl"
                        && element
                            .descendants()
                            .skip(1)
                            .filter_map(ElementRef::wrap)
                            .any(|n| n.value().name() == "code"))
                    || note(facts, element)
                    || (is_heading && element_has_scholarly_label(element)),
                grid: name == "table" && {
                    let (_, rows) = super::table_rows(element);
                    super::table_grid(element, &rows, true)
                },
                title,
                media: matches!(
                    name,
                    "time" | "img" | "picture" | "figure" | "video" | "audio" | "canvas"
                ),
                own,
                end: index + 1,
                dated: name == "time",
                picture: matches!(name, "img" | "picture"),
                author,
                inline,
            });
            // MathML and `<pre>` subtrees can hold tens of thousands of token
            // nodes and are always kept atomically (`keep: true`); never scan
            // them for page furniture. Inside `sentence_or_cell`, attribute-less
            // inline formatting leaves were already folded into `Mass` above.
            if !matches!(name, "math" | "pre") {
                for child in element.children().rev() {
                    if let Some(child_el) = ElementRef::wrap(child)
                        && !(next_inline
                            && super::article::folded_inline_leaf_text(child_el).is_some())
                    {
                        stack.push((child_el, Some(index), next_weight, next_inline));
                    }
                }
            }
        }
        // Children follow their parent, so each subtree is complete on its turn.
        for index in (0..region.nodes.len()).rev() {
            let tenths = text_tenths[index];
            region.nodes[index].text = tenths / 10;
            if index == 0 {
                break;
            }
            if region.nodes[index].grid && region.nodes[index].text > MAX_NAV_TABLE {
                region.nodes[index].keep = true;
            }
            let Some(parent) = region.nodes[index].parent else {
                continue;
            };
            text_tenths[parent] = text_tenths[parent].saturating_add(tenths);
            let (total, links, paragraphs, end) = {
                let node = &region.nodes[index];
                (node.total, node.links, node.paragraphs, node.end)
            };
            let (keep, title, media, dated, picture, author) = {
                let node = &region.nodes[index];
                (
                    node.keep,
                    node.title,
                    node.media,
                    node.dated,
                    node.picture,
                    node.author,
                )
            };
            let parent = &mut region.nodes[parent];
            parent.total += total;
            parent.links += links;
            parent.paragraphs += paragraphs;
            parent.end = parent.end.max(end);
            parent.keep |= keep;
            parent.title |= title;
            parent.media |= media;
            parent.dated |= dated;
            parent.picture |= picture;
            parent.author |= author;
        }
        region
    }

    /// An element's children: the first follows it, and each next one starts
    /// where the subtree of the one before ends.
    fn children(&self, parent: usize) -> impl Iterator<Item = usize> + '_ {
        let end = self.nodes[parent].end;
        let mut next = parent + 1;
        std::iter::from_fn(move || {
            (next < end).then(|| {
                let child = next;
                next = self.nodes[child].end;
                child
            })
        })
    }

    /// From the region's root down to the body: each element holds three fifths
    /// of its parent's running text.
    fn chain(&self) -> Vec<usize> {
        let mut chain = vec![0];
        let mut current = 0;
        while let Some(next) = self
            .children(current)
            .find(|child| self.nodes[*child].text * 5 >= self.nodes[current].text * 3)
        {
            chain.push(next);
            current = next;
        }
        chain
    }

    /// Typed trailing/spine cluster pruning that runs BEFORE `around()`'s
    /// `MAX_AFTER` word budget so recognized semantic clusters (Taxonomy tags,
    /// Author bio cards, Docs footers, Recipe/Newsletter CTAs) are pruned cleanly
    /// without poisoning the fallback budget for neighboring siblings, and so
    /// multi-section docs (MDN, Kubernetes) without a single 60% `chain` child
    /// get the exact same tail pruning.
    fn trailing_clusters(
        &self,
        facts: &Facts,
        chain: &[usize],
        authors: &[String],
        allow_other_clusters: bool,
        found: &mut Vec<ElementRef<'a>>,
    ) -> HashSet<usize> {
        let mut pruned = HashSet::new();
        let region_total = self.nodes.first().map_or(0, |n| n.total);
        let h1_lower = self
            .nodes
            .iter()
            .find(|n| n.element.value().name() == "h1" && n.title)
            .map(|n| super::plain(n.element).to_ascii_lowercase())
            .unwrap_or_default();
        let authors_lower: Vec<String> = authors
            .iter()
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| a.len() >= 3)
            .collect();

        // Scope A: trailing siblings at each level along `chain` (after the body branch).
        for pair in chain.windows(2) {
            let siblings: Vec<usize> = self.children(pair[0]).collect();
            let Some(at) = siblings.iter().position(|child| *child == pair[1]) else {
                continue;
            };
            for pos in (at + 1)..siblings.len() {
                let sib = siblings[pos];
                let prev = siblings[pos - 1];
                if !pruned.contains(&prev) && introduces(facts, self.nodes[prev].element) {
                    continue;
                }
                if self.is_typed_trailing_cluster(
                    sib,
                    chain,
                    region_total,
                    &authors_lower,
                    &h1_lower,
                    allow_other_clusters,
                ) {
                    pruned.insert(sib);
                    found.push(self.nodes[sib].element);
                }
            }
        }

        // Scope B: right-to-left scan along the trailing edge of `body` AND `root`
        // (for multi-section docs like MDN where `layout__header` holds >=60% of
        // text while `layout__body` holds the trailing footer, and recipe cards
        // whose final nested child is a review CTA).
        let body = *chain.last().unwrap_or(&0);
        self.prune_trailing_edge(
            facts,
            body,
            0,
            chain,
            region_total,
            &authors_lower,
            &h1_lower,
            allow_other_clusters,
            &mut pruned,
            found,
        );
        if body != 0 {
            self.prune_trailing_edge(
                facts,
                0,
                0,
                chain,
                region_total,
                &authors_lower,
                &h1_lower,
                allow_other_clusters,
                &mut pruned,
                found,
            );
        }
        pruned
    }

    #[allow(clippy::too_many_arguments)]
    fn prune_trailing_edge(
        &self,
        facts: &Facts,
        container: usize,
        depth: usize,
        chain: &[usize],
        region_total: usize,
        authors_lower: &[String],
        h1_lower: &str,
        allow_other_clusters: bool,
        pruned: &mut HashSet<usize>,
        found: &mut Vec<ElementRef<'a>>,
    ) {
        if depth > 5 || is_supporting_section(self.nodes[container].element) {
            return;
        }
        let children: Vec<usize> = self.children(container).collect();
        if children.len() < 2 {
            if let Some(&only) = children.first() {
                let tag = self.nodes[only].element.value().name();
                if matches!(tag, "div" | "section" | "article" | "main") {
                    self.prune_trailing_edge(
                        facts,
                        only,
                        depth + 1,
                        chain,
                        region_total,
                        authors_lower,
                        h1_lower,
                        allow_other_clusters,
                        pruned,
                        found,
                    );
                }
            }
            return;
        }
        let mut saw_trailing_match = false;
        for pos in (0..children.len()).rev() {
            let child = children[pos];
            if pruned.contains(&child) {
                continue;
            }
            let node = &self.nodes[child];
            // Skip empty spacers, rules, and textless icon-only share bars at the trailing edge.
            if node.total == 0 && !node.picture && !node.keep {
                continue;
            }
            if is_supporting_section(node.element) {
                break;
            }
            // Never prune a trailing block introduced by a preceding colon sentence.
            let introduced_by_prev = pos > 0
                && !pruned.contains(&children[pos - 1])
                && introduces(facts, self.nodes[children[pos - 1]].element);
            if !introduced_by_prev
                && self.is_typed_trailing_cluster(
                    child,
                    chain,
                    region_total,
                    authors_lower,
                    h1_lower,
                    allow_other_clusters,
                )
            {
                pruned.insert(child);
                found.push(node.element);
                saw_trailing_match = true;
                continue;
            }
            // If this is the rightmost substantive container and we haven't exited the
            // tail yet, inspect its own trailing children (e.g. a recipe card whose
            // final block is a review CTA, or a doc wrapper ending in a footer).
            if !saw_trailing_match
                && matches!(
                    node.element.value().name(),
                    "div" | "section" | "article" | "main"
                )
            {
                self.prune_trailing_edge(
                    facts,
                    child,
                    depth + 1,
                    chain,
                    region_total,
                    authors_lower,
                    h1_lower,
                    allow_other_clusters,
                    pruned,
                    found,
                );
            }
            break;
        }
    }

    fn is_typed_trailing_cluster(
        &self,
        idx: usize,
        chain: &[usize],
        region_total: usize,
        authors_lower: &[String],
        h1_lower: &str,
        allow_other_clusters: bool,
    ) -> bool {
        let node = &self.nodes[idx];
        // Never prune kept blocks or oversized blocks.
        if node.keep || node.total == 0 || node.total > 180 {
            return false;
        }
        // On prose-less stub/index pages (`!allow_other_clusters`), `chain()` can
        // descend into a trailing `Last modified ...` footer simply because it is
        // the only non-heading text on the page. Still prune it as long as a real
        // title remains outside it.
        let in_chain = chain.contains(&idx);
        let stub_footer_chain = in_chain
            && !allow_other_clusters
            && idx != 0
            && self.nodes[0].title
            && (0..self.nodes.len())
                .any(|i| (i < idx || i >= node.end) && heading(self.nodes[i].element));
        if in_chain && !stub_footer_chain {
            return false;
        }
        let sig = scan_trailing_signals(node.element);
        // Docs footers may dominate short stub/index pages (e.g. Kubernetes generated
        // index pages), provided removing the footer still leaves at least a title.
        if (region_total == 0 || node.total < region_total)
            && self.is_docs_footer_cluster(idx, &sig)
        {
            return true;
        }
        if !allow_other_clusters || in_chain {
            return false;
        }
        // All other trailing clusters must stay under 40% of the page's total words.
        if region_total > 0 && node.total * 5 >= region_total * 2 {
            return false;
        }
        self.is_taxonomy_cluster(idx, &sig, region_total)
            || self.is_author_card(idx, &sig, authors_lower, h1_lower)
            || self.is_trailing_cta_cluster(idx)
    }

    /// Universal taxonomy/tag pill cluster (`rel="tag"` >= 2, or explicit taxonomy
    /// heading/label like "Topics" / "Tags" / "Related topics" paired with taxonomy
    /// links and no explanatory prose). Never deletes unlabeled lists purely for `/tag/`
    /// paths (such as GitHub `/releases/tag/v1`).
    fn is_taxonomy_cluster(&self, idx: usize, sig: &TrailingSignals, region_total: usize) -> bool {
        let node = &self.nodes[idx];
        if node.keep
            || node.paragraphs > 0
            || node.picture
            || node.links < 2
            || node.links > 40
            || node.total == 0
            || node.total > 80
            || node.text > 6
            || (region_total > 0 && node.total * 3 > region_total)
        {
            return false;
        }
        // Standard W3C semantic `rel="tag"` covering >= 80% of links.
        if sig.rel_tag_links >= 2 && sig.rel_tag_links * 5 >= node.links * 4 {
            return true;
        }
        // Explicit taxonomy heading/label ("Topics", "Tags", "Related topics", "Categories")
        // paired with at least 1 taxonomy link and short link labels.
        let heading_label = first_heading(node.element)
            .map(super::plain)
            .unwrap_or_else(|| {
                node.element
                    .child_elements()
                    .next()
                    .filter(|c| matches!(c.value().name(), "p" | "span" | "div" | "strong" | "dt"))
                    .map(super::plain)
                    .unwrap_or_default()
            });
        let norm = heading_label
            .trim()
            .trim_end_matches(':')
            .to_ascii_lowercase();
        let is_tax_label = matches!(
            norm.as_str(),
            "topics" | "tags" | "related topics" | "categories" | "filed under" | "tagged"
        );
        is_tax_label && sig.path_tag_links >= 1 && node.total <= node.links * 4 + 4
    }

    /// Universal author biography card: requires S/B author link identity plus
    /// corroborating structure (avatar, local author/bio naming, or metadata author
    /// match) AND actual biography prose (or explicit "View Bio" CTA). Vetoed on
    /// lists (`ul`/`ol`/`dl`), supporting-reference sections, and biography pages.
    fn is_author_card(
        &self,
        idx: usize,
        sig: &TrailingSignals,
        authors_lower: &[String],
        h1_lower: &str,
    ) -> bool {
        let node = &self.nodes[idx];
        if matches!(node.element.value().name(), "ul" | "ol" | "dl")
            || node.keep
            || node.dated
            || node.paragraphs > 4
            || node.total < 8
            || node.total > 180
            || !(node.author || sig.author_links > 0)
        {
            return false;
        }
        // Require actual biography prose (a paragraph-long run) or an explicit
        // bio CTA with >= 12 words; never drop a link list that merely holds an
        // icon and a `/author/` link (e.g. Wikipedia External links -> LibriVox).
        if node.paragraphs == 0 && !(sig.has_bio_cta && node.total >= 12) {
            return false;
        }
        // Veto if the block contains a heading that isn't an author-bio heading.
        if node.title {
            let ok_heading = (idx..node.end)
                .map(|i| self.nodes[i].element)
                .filter(|el| heading(*el))
                .all(|h| {
                    let t = super::plain(h).trim().to_ascii_lowercase();
                    matches!(
                        t.as_str(),
                        "about the author" | "about the authors" | "author" | "authors"
                    ) || authors_lower.contains(&t)
                });
            if !ok_heading {
                return false;
            }
        }
        let lower_text = super::plain(node.element).to_ascii_lowercase();
        let matches_meta_author = authors_lower.iter().any(|a| lower_text.contains(a));
        // Veto on biography pages whose title itself names the author.
        if matches_meta_author
            && !h1_lower.is_empty()
            && authors_lower.iter().any(|a| h1_lower.contains(a))
        {
            return false;
        }
        node.picture || sig.has_local_author_name || matches_meta_author
    }

    /// Universal documentation page footer / feedback / contribution card
    /// (MDN "Help improve MDN", Kubernetes "Last modified ... commit", VitePress/Docusaurus
    /// "Edit this page / Last updated"). Requires >= 2 independent signals, rejects
    /// ordinary section headings (e.g. `<h2 id="negative-feedback">Negative feedback</h2>`),
    /// and vetoes substantial non-footer prose paragraphs.
    fn is_docs_footer_cluster(&self, idx: usize, sig: &TrailingSignals) -> bool {
        let node = &self.nodes[idx];
        if node.keep || node.total == 0 || node.total > 140 {
            return false;
        }
        // Any heading inside a docs footer must be a feedback/contribute/page-info heading.
        if node.title {
            let ok_heading = (idx..node.end)
                .map(|i| self.nodes[i].element)
                .filter(|el| heading(*el))
                .all(|h| is_docs_footer_heading(&super::plain(h)));
            if !ok_heading {
                return false;
            }
        }
        let text = super::plain(node.element);
        let lower = text.to_ascii_lowercase();
        let has_last_modified = (lower.contains("last modified")
            || lower.contains("last updated")
            || lower.contains("page updated"))
            && contains_date(&text);
        let has_repo_link =
            sig.docs_action_links > 0 || (has_last_modified && sig.forge_commit_links > 0);
        let has_footer_name = sig.has_local_footer_name;
        let has_feedback = sig.has_feedback_control
            && (lower.contains("was this page helpful")
                || lower.contains("help improve")
                || lower.contains("found a typo")
                || lower.contains("give feedback")
                || lower.contains("is this page helpful"));

        let triggered = (has_repo_link && (has_last_modified || has_feedback || has_footer_name))
            || (has_last_modified && has_footer_name && node.total <= 45)
            || (has_feedback && (has_last_modified || has_footer_name));
        if !triggered {
            return false;
        }
        // Veto if the block contains any non-footer prose paragraph (prevents
        // wrapping a short docs page's sole content paragraph together with its
        // trailing `Last modified` line inside one `<div>`).
        for inner in &self.nodes[idx..node.end] {
            let el = inner.element;
            if el.value().name() == "p" && inner.text >= 3 {
                let pt = super::plain(el).trim().to_ascii_lowercase();
                let is_footer_sentence = pt.starts_with("this page was last modified")
                    || pt.starts_with("last modified")
                    || pt.starts_with("last updated")
                    || pt.starts_with("page updated")
                    || pt.starts_with("was this page helpful")
                    || pt.starts_with("is this page helpful")
                    || pt.starts_with("thanks for")
                    || pt.starts_with("thank you for")
                    || pt.starts_with("found a ")
                    || pt.starts_with("help improve")
                    || pt.starts_with("give feedback")
                    || pt.starts_with("send feedback")
                    || pt.starts_with("share your feedback")
                    || pt.starts_with("edit this page")
                    || pt.starts_with("view this page")
                    || pt.starts_with("report a problem")
                    || pt.starts_with("have a question")
                    || pt.starts_with("need help")
                    || pt.starts_with("rate this")
                    || pt.starts_with("learn how to contribute")
                    || pt.starts_with("see a typo")
                    || pt.starts_with("suggest an edit");
                if !is_footer_sentence {
                    return false;
                }
            }
        }
        true
    }

    /// Short trailing social/review CTA box (e.g. recipe card "Have you tried this recipe?
    /// Leave a rating and review below, or take a photo and tag it on Instagram...").
    /// Vetoed if the candidate itself OR any descendant is a list, table, code, quote,
    /// heading, picture, or structural section.
    fn is_trailing_cta_cluster(&self, idx: usize) -> bool {
        let node = &self.nodes[idx];
        if node.keep
            || node.dated
            || node.title
            || node.picture
            || node.total == 0
            || node.total > 50
            || node.paragraphs > 1
        {
            return false;
        }
        if (idx..node.end).any(|i| {
            matches!(
                self.nodes[i].element.value().name(),
                "ul" | "ol" | "dl" | "table" | "pre" | "blockquote" | "article" | "section"
            )
        }) {
            return false;
        }
        let lower = super::plain(node.element).to_ascii_lowercase();
        let has_review_cta = lower.contains("have you tried this recipe")
            || lower.contains("leave a rating and review")
            || (lower.contains("tag it on instagram") && node.total <= 40);
        has_review_cta || (element_has_cta_name(node.element) && node.total <= 35)
    }

    /// Siblings of the elements on the way to the body: before it, a block that
    /// is only a link or a label (a banner, a back link, a breadcrumb trail)
    /// and no title, date or picture; after it, what holds few words together.
    /// Replies that repeat the post they follow stay, and so does the block
    /// right after the body when the body introduces it with a colon or when
    /// it is a conclusion of plain prose.
    fn around(
        &self,
        facts: &Facts,
        chain: &[usize],
        pruned: &HashSet<usize>,
        found: &mut Vec<ElementRef<'a>>,
    ) {
        let last = *chain.last().unwrap_or(&0);
        let body = self.nodes[last].text;
        // The first non-pruned block after the body, from its own level outwards.
        let next = chain.windows(2).rev().find_map(|pair| {
            let siblings: Vec<usize> = self.children(pair[0]).collect();
            let at = siblings.iter().position(|child| *child == pair[1])?;
            siblings[at + 1..].iter().copied().find(|child| {
                let node = &self.nodes[*child];
                !pruned.contains(child) && (node.total > 0 || node.links > 0 || node.media)
            })
        });
        let introduced = next.is_some() && introduces(facts, self.nodes[last].element);
        // A list indexing multiple named destinations inside the body
        // belongs with its data. Resolve it against the selected region
        // only, and build the target set once if a list needs it.
        let targets = std::cell::OnceCell::new();
        let index_of_data = |node: &Mass<'a>| {
            if node.links < 2 || !matches!(node.element.value().name(), "ol" | "ul") {
                return false;
            }
            let body_targets = targets.get_or_init(|| {
                self.nodes[last..self.nodes[last].end]
                    .iter()
                    .filter_map(|n| super::semantic::legacy_target(n.element))
                    .collect::<std::collections::HashSet<_>>()
            });
            node.element
                .descendants()
                .filter_map(ElementRef::wrap)
                .filter(|e| e.value().name() == "a")
                .all(|e| {
                    e.value()
                        .attribute("href")
                        .and_then(super::semantic::fragment)
                        .is_some_and(|id| body_targets.contains(id))
                })
        };
        for pair in chain.windows(2) {
            let siblings: Vec<usize> = self.children(pair[0]).collect();
            let at = siblings
                .iter()
                .position(|child| *child == pair[1])
                .unwrap_or_default();
            // Never drop bare inline links/spans that are part of direct text
            // prose inside the parent container (e.g. LWN brief notices with
            // `"The <a href=...>7.3.10</a>, <a href=...>6.18.69</a> updates"`).
            let parent_has_direct_text = self.nodes[pair[0]].element.children().any(
                |c| matches!(c.value(), Node::Text(t) if t.chars().any(|ch| ch.is_alphanumeric())),
            );
            let is_inline_prose_node = |node: &Mass<'_>| {
                parent_has_direct_text
                    && matches!(
                        node.element.value().name(),
                        "a" | "span"
                            | "em"
                            | "strong"
                            | "code"
                            | "b"
                            | "i"
                            | "sup"
                            | "sub"
                            | "cite"
                            | "abbr"
                            | "time"
                            | "small"
                            | "mark"
                    )
            };
            found.extend(
                siblings[..at]
                    .iter()
                    .map(|child| &self.nodes[*child])
                    .filter(|node| {
                        node.links > 0
                            && node.text <= MAX_LABEL
                            && !node.keep
                            && !node.title
                            && !node.media
                            && !index_of_data(node)
                            && !is_inline_prose_node(node)
                    })
                    .map(|node| node.element),
            );
            let pair1_is_section = self.nodes[pair[1]].element.value().name() == "section";
            let (named, after): (Vec<usize>, Vec<usize>) = siblings[at + 1..]
                .iter()
                .copied()
                .filter(|child| {
                    if pruned.contains(child) {
                        return false;
                    }
                    let child_node = &self.nodes[*child];
                    !(self.repeats(pair[1], *child)
                        || (Some(*child) == next
                            && (introduced
                                || (self.conclusion(*child) && !furniture(child_node.element)))))
                })
                .partition(|child| furniture(self.nodes[*child].element));
            // A block named as furniture (`article-footer`, `share-bar`,
            // `newsletter`) goes unless it is a substantial body block that
            // only matched the generic layout word `widget` (e.g. Elementor).
            found.extend(
                named
                    .iter()
                    .map(|child| &self.nodes[*child])
                    .filter(|node| {
                        if node.keep {
                            return false;
                        }
                        let only_generic_widget = node.paragraphs >= 2
                            && node.text >= 80
                            && name_word(node.element, &["widget"])
                            && !has_non_widget_furniture(node.element);
                        !only_generic_widget
                    })
                    .map(|node| node.element),
            );
            // Include titled sibling `<section>` nodes in `words` so exempting
            // them from deletion cannot make neighboring siblings drop below
            // `MAX_AFTER` (e.g. Docker API docs).
            let words: usize = after.iter().map(|child| self.nodes[*child].text).sum();
            if words <= MAX_AFTER && words * AFTER_SHARE <= body {
                for (pos, &child) in after.iter().enumerate() {
                    let node = &self.nodes[child];
                    if node.keep || is_inline_prose_node(node) {
                        continue;
                    }
                    if pair1_is_section && node.element.value().name() == "section" && node.title {
                        continue;
                    }
                    // Preserve a section heading that introduces a kept block
                    // (e.g. `<h2>Re-exports</h2><dl>...</dl>` in rustdoc).
                    if node.title
                        && !trailing_chrome_heading(&super::plain(node.element))
                        && after
                            .get(pos + 1)
                            .is_some_and(|&next_idx| self.nodes[next_idx].keep)
                    {
                        continue;
                    }
                    found.push(node.element);
                }
            }
        }
    }

    /// Before the region's first running text, the site's banner (see
    /// [`Region::site_banner`]).
    fn banner(&self, names: &[String], found: &mut Vec<ElementRef<'a>>) {
        for index in 1..self.nodes.len() {
            if self.site_banner(index, names) {
                found.push(self.nodes[index].element);
                return;
            }
            if self.nodes[index].own > 0 {
                return;
            }
        }
    }

    /// The site's banner: a block with the site's search box or a link to its
    /// feed (or a top-of-page masthead whose sole heading links to `/`), no
    /// running text, and one heading that is the site's name.
    fn site_banner(&self, block: usize, names: &[String]) -> bool {
        let node = &self.nodes[block];
        if names.is_empty() || node.keep || node.paragraphs > 0 || node.text > MAX_LABEL {
            return false;
        }
        let element = node.element;
        let mut headings = (block..node.end)
            .map(|index| self.nodes[index].element)
            .filter(|inner| heading(*inner));
        let Some(title) = headings.next() else {
            return false;
        };
        if headings.next().is_some() {
            return false;
        }
        let text = super::plain(title);
        if !names.iter().any(|name| name == text.trim()) {
            return false;
        }
        let tools = element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|inner| match inner.value().name() {
                "form" => true,
                "input" => inner.value().attribute("type") == Some("search"),
                "a" => feed_link(inner),
                _ => inner.value().attribute("role") == Some("search"),
            });
        if tools {
            return true;
        }
        // Top-of-page masthead without a search form: e.g. `<div id="smallhead">
        // <h1><a href="/">Site Name</a></h1><a href="/newsletters/">Newsletter</a></div>`.
        // Only strip when another heading follows after the masthead so we never drop
        // the sole title of a homepage, index page, or script-rendered shell.
        !node.media
            && node.links <= 3
            && title.value().name() == "h1"
            && (node.end..self.nodes.len()).any(|i| heading(self.nodes[i].element))
            && title.child_elements().any(|c| {
                c.value().name() == "a"
                    && c.value()
                        .attribute("href")
                        .is_some_and(|href| href.trim() == "/")
            })
    }

    /// A reply after the post it follows in a thread: the same element with
    /// the same first class (or a plain `article`, the element of a comment),
    /// both dated, the reply with words of its own besides its date and not a
    /// teaser of another page.
    fn repeats(&self, post: usize, reply: usize) -> bool {
        fn class<'a>(node: &Mass<'a>) -> Option<&'a str> {
            node.element
                .value()
                .attribute("class")
                .and_then(|class| class.split_ascii_whitespace().next())
        }
        let (first, next) = (&self.nodes[post], &self.nodes[reply]);
        first.element.value().name() == next.element.value().name()
            && class(first) == class(next)
            && (class(first).is_some() || first.element.value().name() == "article")
            && first.dated
            && next.dated
            && !teaser(next.element)
            && self.says_more_than_a_date(reply)
    }

    /// Whether a block has running text of its own outside its `time`s.
    fn says_more_than_a_date(&self, block: usize) -> bool {
        let mut index = block;
        while index < self.nodes[block].end {
            let node = &self.nodes[index];
            if node.element.value().name() == "time" {
                index = node.end;
            } else if node.own > 0 {
                return true;
            } else {
                index += 1;
            }
        }
        false
    }

    /// A conclusion: plain prose with a paragraph-long run, with or without a
    /// heading, and without the links, pictures or dates that a bio, a call
    /// to action or a related post would show.
    fn conclusion(&self, block: usize) -> bool {
        let node = &self.nodes[block];
        node.paragraphs > 0 && node.links == 0 && !node.media
    }

    /// Marks of the page beside the article's prose:
    ///
    /// - anywhere off the way to the body, a block whose whole text is a
    ///   reading time or a count of likes, views, shares or comments, unless
    ///   it is a list item, a cell or part of a sentence;
    /// - before the body's first paragraph, a breadcrumb trail (a list of
    ///   links ending on the page's own name) and a block that only repeats an
    ///   earlier date;
    /// - outside the body, an author's card: a picture, a link to the author
    ///   and a sentence about them, without a heading or a date.
    fn marks(&self, chain: &[usize], found: &mut Vec<ElementRef<'a>>) {
        let body = *chain.last().unwrap_or(&0);
        // The body's lede ends at its first paragraph-long run of prose.
        let lede = (body..self.nodes[body].end)
            .find(|index| self.nodes[*index].own >= MIN_PARAGRAPH)
            .unwrap_or(body);
        let mut dates: Vec<&str> = Vec::new();
        let mut index = 1;
        while index < self.nodes.len() {
            let node = &self.nodes[index];
            if chain.contains(&index) {
                index += 1;
                continue;
            }
            let outside = index < body || index >= self.nodes[body].end;
            let mark = if self.mark(index) || (index < lede && self.crumbs(index)) {
                Some(index)
            } else if index < lede
                && node.element.value().name() == "time"
                && let Some(date) = node
                    .element
                    .value()
                    .attribute("datetime")
                    .and_then(|stamp| stamp.trim().get(..10))
            {
                if dates.contains(&date) {
                    self.date_line(index, chain)
                } else {
                    dates.push(date);
                    None
                }
            } else if outside && self.card(index) {
                Some(self.smallest_card(index))
            } else {
                None
            };
            match mark {
                Some(mark) => {
                    found.push(self.nodes[mark].element);
                    index = self.nodes[mark].end.max(index + 1);
                }
                None => index += 1,
            }
        }
    }

    /// A block whose whole text is a reading time or a counter.
    fn mark(&self, index: usize) -> bool {
        let node = &self.nodes[index];
        if node.total == 0
            || node.total > MAX_MARK
            || node.inline
            || node.keep
            || node.title
            || node.media
            || (sentence_or_cell(node.element) && node.element.value().name() != "p")
            // Every reading time and counter has a number.
            || !node
                .element
                .text()
                .any(|text| text.bytes().any(|byte| byte.is_ascii_digit()))
        {
            return false;
        }
        let text = super::plain(node.element);
        text.len() <= MAX_MARK_CHARS && {
            let words = label_words(&text);
            let words: Vec<&str> = words.iter().map(String::as_str).collect();
            reading_time(&words) || counter(&words) || rating_summary(&words)
        }
    }

    /// A breadcrumb trail: a list of two to five steps, each a single link,
    /// that ends on the page's own name as plain text.
    fn crumbs(&self, list: usize) -> bool {
        let node = &self.nodes[list];
        if !matches!(node.element.value().name(), "ul" | "ol") || node.inline || node.media {
            return false;
        }
        let steps: Vec<usize> = self.children(list).collect();
        let Some((page, links)) = steps.split_last() else {
            return false;
        };
        let page = &self.nodes[*page];
        (MIN_LINKS..MAX_CRUMBS).contains(&links.len())
            && steps
                .iter()
                .all(|step| self.nodes[*step].element.value().name() == "li")
            && links.iter().all(|step| {
                let step = &self.nodes[*step];
                step.links == 1 && step.text == 0
            })
            && page.links == 0
            && page.text > 0
            && page.total <= MAX_CRUMB_PAGE
    }

    /// The block that holds nothing but a repeated date, when it is a block
    /// of its own and not part of a byline.
    fn date_line(&self, time: usize, chain: &[usize]) -> Option<usize> {
        let words = self.nodes[time].total;
        let mut line = time;
        while let Some(parent) = self.nodes[line].parent
            && self.nodes[parent].total == words
            && !chain.contains(&parent)
        {
            line = parent;
        }
        super::block_tag(self.nodes[line].element.value().name()).then_some(line)
    }

    /// An author's card: a picture, a link to the author and a sentence about
    /// them, in few words, without a heading, a date or kept content.
    fn card(&self, index: usize) -> bool {
        let node = &self.nodes[index];
        node.author
            && node.picture
            && node.paragraphs > 0
            && node.total <= MAX_CARD
            && !node.title
            && !node.dated
            && !node.keep
    }

    /// The innermost card inside a card (the card, not the wrapper of the
    /// page's front matter around it).
    fn smallest_card(&self, mut index: usize) -> usize {
        while let Some(inner) = self.children(index).find(|child| self.card(*child)) {
            index = inner;
        }
        index
    }

    /// Inside the body, a featured comment (a block named as a top, featured,
    /// hot, best or pinned comment) with the article's own prose both before
    /// and after it: a reader's comment set into the article, not the page's
    /// discussion or a page about comments.
    fn featured(&self, body: usize, found: &mut Vec<ElementRef<'a>>) {
        let end = self.nodes[body].end;
        let mut blocks: Vec<usize> = Vec::new();
        let mut index = body + 1;
        while index < end {
            let el = self.nodes[index].element;
            if !el.value().attrs.is_empty() && featured_comment(el) {
                blocks.push(index);
                index = self.nodes[index].end;
            } else {
                index += 1;
            }
        }
        if blocks.is_empty() {
            return;
        }
        let prose = |index: usize| {
            self.nodes[index].own > 0
                && !blocks
                    .iter()
                    .any(|block| (*block..self.nodes[*block].end).contains(&index))
        };
        for &block in &blocks {
            if (body + 1..block).any(prose) && (self.nodes[block].end..end).any(prose) {
                found.push(self.nodes[block].element);
            }
        }
    }

    /// A label above the page's title (a category, a kicker): a short block of
    /// words without digits or punctuation that makes a sentence, right before
    /// the first `h1` in its container. Also handles a short bare-link `<h1>`
    /// kicker immediately preceding the real `<h1>` article title (e.g. Go Blog's
    /// `<h1 class="small"><a href="/blog/">The Go Blog</a></h1>` before `<h1>Title</h1>`).
    fn eyebrow(&self, found: &mut Vec<ElementRef<'a>>) {
        let Some(mut title) = self
            .nodes
            .iter()
            .position(|node| node.element.value().name() == "h1")
            .filter(|title| self.nodes[*title].title)
        else {
            return;
        };
        let Some(parent) = self.nodes[title].parent else {
            return;
        };
        let siblings: Vec<usize> = self.children(parent).collect();
        if let Some(pos) = siblings.iter().position(|&child| child == title)
            && let Some(&next_sibling) = siblings.get(pos + 1)
            && self.nodes[next_sibling].element.value().name() == "h1"
            && self.nodes[next_sibling].title
        {
            let first = &self.nodes[title];
            let label = super::plain(first.element);
            let single_link_text = first
                .element
                .descendants()
                .filter_map(ElementRef::wrap)
                .find(|el| el.value().name() == "a")
                .map(super::plain)
                .unwrap_or_default();
            if first.links == 1
                && first.total > 0
                && first.total <= MAX_EYEBROW
                && !first.keep
                && !first.media
                && !label.is_empty()
                && label == single_link_text
                && !label.chars().any(|ch| ch.is_ascii_digit())
                && !label.contains(['.', '?', '!', ':', ';', ','])
            {
                found.push(first.element);
                title = next_sibling;
            }
        }
        for &sibling in siblings
            .iter()
            .rev()
            .skip_while(|child| **child != title)
            .skip(1)
        {
            let node = &self.nodes[sibling];
            let label = super::plain(node.element);
            if node.total == 0
                || node.total > MAX_EYEBROW
                || node.keep
                || node.title
                || node.media
                || label.chars().any(|ch| ch.is_ascii_digit())
                || label.contains(['.', '?', '!', ':', ';', ','])
            {
                break;
            }
            found.push(node.element);
        }
    }

    /// Before the page's title, a clock: a block of two or more times of day
    /// with a few words for each and a short label (a live page's "Current
    /// time in" widget for several cities), and no sentence, link, picture or
    /// kept content.
    fn clocks(&self, found: &mut Vec<ElementRef<'a>>) {
        let Some(title) = self
            .nodes
            .iter()
            .position(|node| node.element.value().name() == "h1" && node.title)
        else {
            return;
        };
        let mut index = 1;
        while index < title {
            let node = &self.nodes[index];
            if node.end > title {
                // Around the title: its own blocks come later.
                index += 1;
                continue;
            }
            // Cheap pre-checks before allocating `super::plain(node.element)`.
            if node.total == 0
                || node.links > 0
                || node.paragraphs > 0
                || node.keep
                || node.title
                || node.picture
                || !node
                    .element
                    .text()
                    .any(|t| memchr::memchr(b':', t.as_bytes()).is_some())
            {
                index = node.end;
                continue;
            }
            let has_media = node
                .element
                .descendants()
                .filter_map(ElementRef::wrap)
                .any(|inner| {
                    matches!(
                        inner.value().name(),
                        "video" | "audio" | "canvas" | "figure"
                    )
                });
            if has_media {
                index = node.end;
                continue;
            }
            let times = times_of_day(&super::plain(node.element));
            if times < MIN_CLOCKS {
                index = node.end;
            } else if node.total <= times * MAX_CLOCK_WORDS + MAX_EYEBROW {
                found.push(node.element);
                index = node.end;
            } else {
                index += 1;
            }
        }
    }

    /// Inside the body, what follows its last running text, code or picture and
    /// is a row of links with at most a label: tags, related posts, previous
    /// and next. A paragraph or a list is text however short, a heading
    /// starts a section that stays, and a row that a sentence ending with a
    /// colon introduces is the article's.
    fn tail(&self, facts: &Facts, body: usize, found: &mut Vec<ElementRef<'a>>) {
        let node = &self.nodes[body];
        if node.text < MIN_TAIL
            || node.paragraphs < MIN_PARAGRAPHS
            || !matches!(
                node.element.value().name(),
                "article" | "main" | "section" | "div" | "body"
            )
        {
            return;
        }
        let mut tail = Vec::new();
        let mut sealed = false;
        let mut blocks = self.children(body).peekable();
        // The block of text right before, which may introduce a row.
        let mut text = None;
        for child in node.element.children() {
            match child.value() {
                Node::Text(run) if run.chars().any(|ch| !ch.is_whitespace()) => {
                    tail.clear();
                    sealed = false;
                    text = None;
                }
                Node::Element(_) => {
                    let Some(&index) = blocks.peek() else {
                        continue;
                    };
                    if self.nodes[index].element.id() != child.id() {
                        continue;
                    }
                    blocks.next();
                    let block = &self.nodes[index];
                    let sentence = matches!(
                        block.element.value().name(),
                        "p" | "ul" | "ol" | "dl" | "blockquote"
                    );
                    if block.text > MAX_LABEL
                        || (sentence && block.text > 0)
                        || block.keep
                        || block.media
                    {
                        tail.clear();
                        sealed = false;
                        text = (!block.keep).then_some(block.element);
                    } else if block.title {
                        tail.clear();
                        sealed = true;
                        text = None;
                    } else if !sealed && !sentence && block.links >= MIN_LINKS {
                        if text.take().is_some_and(|text| introduces(facts, text)) {
                            tail.clear();
                        } else {
                            tail.push(block.element);
                        }
                    }
                }
                _ => {}
            }
        }
        found.extend(tail);
    }
}

/// Whether an element ends with a sentence that ends with a colon: an
/// introduction to what follows it. A label ("Related:", "Tags:") is not one.
fn introduces(facts: &Facts, element: ElementRef<'_>) -> bool {
    let mut stack: Vec<_> = element.children().collect();
    while let Some(node) = stack.pop() {
        match node.value() {
            Node::Text(text) => {
                let text = text.trim_end();
                if text.is_empty() {
                    continue;
                }
                if !text.ends_with([':', '：']) {
                    return false;
                }
                // The words of the line that ends there: back to a line break
                // or the start of its block.
                let mut words = super::count_words(text);
                let mut at = node;
                loop {
                    for sibling in at.prev_siblings() {
                        match sibling.value() {
                            Node::Text(text) => words += super::count_words(text),
                            Node::Element(value)
                                if value.name() == "br" || super::block_tag(value.name()) =>
                            {
                                return words >= MIN_INTRO;
                            }
                            Node::Element(_) => {
                                words += ElementRef::wrap(sibling)
                                    .map_or(0, |inline| super::count_words(&super::plain(inline)));
                            }
                            _ => {}
                        }
                    }
                    match at.parent() {
                        Some(parent)
                            if parent.id() != element.id()
                                && ElementRef::wrap(parent).is_some_and(|parent| {
                                    !super::block_tag(parent.value().name())
                                }) =>
                        {
                            at = parent;
                        }
                        _ => return words >= MIN_INTRO,
                    }
                }
            }
            Node::Element(_) => {
                if let Some(child) = ElementRef::wrap(node)
                    && !discarded(facts, child)
                {
                    stack.extend(child.children());
                }
            }
            _ => {}
        }
    }
    false
}

/// The words of a short label, lowercased: letters and digits split apart
/// (`8min` → `8`, `min`), a number keeping its separators (`1,234`, `1.2`).
fn label_words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut digits = false;
    for ch in text.chars().flat_map(char::to_lowercase) {
        let numeric = ch.is_ascii_digit() || (digits && matches!(ch, '.' | ','));
        if !(numeric || ch.is_alphanumeric()) {
            digits = false;
            words.push(String::new());
            continue;
        }
        match words.last_mut() {
            Some(word) if !word.is_empty() && numeric == digits => word.push(ch),
            _ => words.push(ch.to_string()),
        }
        digits = numeric;
    }
    words
        .into_iter()
        .map(|word| word.trim_end_matches(['.', ',']).to_owned())
        .filter(|word| !word.is_empty())
        .collect()
}

/// The names a page's `<title>` and `og:site_name` give its site: the whole
/// title, its first and last parts around a separator (`Post - Site`, `Site | Post`),
/// and any explicit site name from metadata.
fn site_names(title: Option<&str>, site: Option<&str>) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(site) = site.map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        && !site.is_empty()
    {
        names.push(site);
    }
    if let Some(title) = title.map(|title| title.split_whitespace().collect::<Vec<_>>().join(" "))
        && !title.is_empty()
    {
        names.push(title.clone());
        for separator in [" - ", " | ", " – ", " — ", " · ", " :: ", "｜", " » "] {
            if let Some((first, _)) = title.split_once(separator) {
                names.push(first.trim().to_owned());
            }
            if let Some((_, last)) = title.rsplit_once(separator) {
                names.push(last.trim().to_owned());
            }
        }
    }
    names.retain(|name| !name.is_empty());
    names
}

/// How many times of day (`2:45`, `14:05`) a text shows: one or two digits,
/// a colon and two digits, with no digit or colon on either side.
fn times_of_day(text: &str) -> usize {
    let bytes = text.as_bytes();
    let digit = |at: usize| bytes.get(at).is_some_and(u8::is_ascii_digit);
    let mut count = 0;
    for (at, byte) in bytes.iter().enumerate() {
        if *byte != b':' || !digit(at + 1) || !digit(at + 2) {
            continue;
        }
        let hours = (1..=2)
            .take_while(|back| at >= *back && digit(at - back))
            .count();
        let before = at.checked_sub(hours + 1).map(|before| bytes[before]);
        let after = bytes.get(at + 3).copied();
        if hours > 0
            && !before.is_some_and(|byte| byte.is_ascii_digit() || byte == b':')
            && !after.is_some_and(|byte| byte.is_ascii_digit() || byte == b':')
        {
            count += 1;
        }
    }
    count
}

/// A reading time: "8 min read", "5-minute read", "Reading time: 3 minutes".
fn reading_time(words: &[&str]) -> bool {
    let number = |word: &str| word.len() <= 3 && word.bytes().all(|byte| byte.is_ascii_digit());
    let unit = |word: &str| matches!(word, "min" | "mins" | "minute" | "minutes");
    match words {
        [count, per, read] => number(count) && unit(per) && matches!(*read, "read" | "reading"),
        ["reading" | "read", "time", count, per] => number(count) && unit(per),
        _ => false,
    }
}

/// A counter: "9 Likes", "1.2K views", "3,456 shares", "12 comments".
fn counter(words: &[&str]) -> bool {
    // A number keeps its separators only after a digit (see `label_words`).
    let number = |word: &str| {
        word.bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'.' | b','))
    };
    let (count, what) = match words {
        [count, what] => (*count, *what),
        [count, "k" | "m", what] => (*count, *what),
        _ => return false,
    };
    number(count)
        && matches!(
            what,
            "like" | "likes" | "view" | "views" | "share" | "shares" | "comment" | "comments"
        )
}

/// A standalone rating summary mark: "4.77 from 294 reviews", "4.8 out of 5 stars".
/// Avoids ambiguous vote counts like "3 of 5 votes".
fn rating_summary(words: &[&str]) -> bool {
    let number = |word: &str| {
        !word.is_empty()
            && word
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'.' | b','))
    };
    match words {
        [score, "from", count, what] => {
            number(score)
                && number(count)
                && matches!(*what, "review" | "reviews" | "rating" | "ratings")
        }
        [score, "out", "of", max, what] => {
            number(score) && number(max) && matches!(*what, "star" | "stars")
        }
        _ => false,
    }
}

/// The region's last block when it is a list of picks on other sites under
/// its own heading (affiliate picks, a product roundup), as the reference
/// removes it: a heading followed by a list of two or more items, each mostly
/// the text of links to another host than the page's, with no text after the
/// list. A heading that names the article's sources or further reading keeps
/// its list. Without the page's host nothing is removed.
pub(super) fn trailing_picks<'a>(
    root: ElementRef<'a>,
    page: Option<&url::Url>,
) -> Vec<ElementRef<'a>> {
    let Some(host) = page.and_then(url::Url::host_str) else {
        return Vec::new();
    };
    let site = |host: &str| host.trim_start_matches("www.").to_ascii_lowercase();
    let page_host = site(host);
    let has_text = |element: ElementRef<'_>| element.text().any(|text| !text.trim().is_empty());
    for heading in root
        .descendants()
        .filter_map(ElementRef::wrap)
        .filter(|element| matches!(element.value().name(), "h2" | "h3" | "h4" | "h5" | "h6"))
    {
        let Some(list) = heading
            .next_siblings()
            .find_map(ElementRef::wrap)
            .filter(|list| matches!(list.value().name(), "ul" | "ol"))
        else {
            continue;
        };
        let label = super::plain(heading).trim().to_lowercase();
        if scholarly_label(&label)
            || ["see also", "further reading", "external links"].contains(&label.as_str())
        {
            continue;
        }
        let items: Vec<ElementRef<'_>> = list
            .child_elements()
            .filter(|item| item.value().name() == "li")
            .collect();
        if items.len() < 2 {
            continue;
        }
        // Nothing with text after the list, up to the region's root.
        let mut level = list;
        let mut trailing = false;
        while level != root {
            if level
                .next_siblings()
                .filter_map(ElementRef::wrap)
                .any(has_text)
            {
                trailing = true;
                break;
            }
            match level.parent().and_then(ElementRef::wrap) {
                Some(parent) => level = parent,
                None => break,
            }
        }
        if trailing {
            continue;
        }
        let picks = items.iter().all(|item| {
            let links: Vec<ElementRef<'_>> = item
                .descendants()
                .filter_map(ElementRef::wrap)
                .filter(|link| link.value().name() == "a")
                .filter(|link| link.value().attribute("href").is_some())
                .collect();
            let elsewhere = |link: &ElementRef<'_>| {
                link.value()
                    .attribute("href")
                    .and_then(|href| page.and_then(|page| page.join(href.trim()).ok()))
                    .and_then(|url| url.host_str().map(site))
                    .is_some_and(|host| host != page_host)
            };
            let item_text = super::plain(*item).trim().chars().count();
            let link_text: usize = links
                .iter()
                .map(|link| super::plain(*link).trim().chars().count())
                .sum();
            !links.is_empty() && links.iter().all(elsewhere) && link_text * 5 >= item_text * 3
        });
        if picks {
            return vec![heading, list];
        }
    }
    Vec::new()
}

/// Blocks of a full page's content region that are furniture beside the body.
///
/// The body is the innermost element holding three fifths of the region's
/// running text, and it must read as an article (enough words, at least two
/// paragraph-long runs). Then, on the way from the region's root to the body:
///
/// - a leading block that is only a link or a two-word label, with no title,
///   date or picture, is a banner or a breadcrumb and goes; a lede or a byline
///   stays;
/// - the siblings after it go when together they hold under fifty words and a
///   third of the body's: a subscribe box, a call to action, related-post
///   cards, an author bio; replies repeating the post they follow, and a
///   conclusion or a list the body introduces right after it, stay.
///
/// Marks of the page (see [`Region::marks`]) and a featured comment set into
/// the body (see [`Region::featured`]) go as well. A block with code, math, a
/// note, a section of notes or sources, or a table of data (more than a row of
/// links) always stays. A short label right above the first `h1`, and a row of
/// links after the body's last text (see [`Region::tail`]), go too. A region
/// without such a body keeps everything.
pub(super) fn beside_body<'a>(
    facts: &Facts,
    root: ElementRef<'a>,
    title: Option<&str>,
    site: Option<&str>,
    authors: &[String],
) -> Vec<ElementRef<'a>> {
    if structured_page(root) {
        return Vec::new();
    }
    let region = Region::scan(facts, root);
    let chain = region.chain();
    let body = chain.last().copied().unwrap_or(0);
    let mut found = Vec::new();
    let has_body =
        region.nodes[body].paragraphs >= MIN_PARAGRAPHS && region.nodes[body].text >= MIN_BODY;
    let allow_other_clusters = has_body || region.nodes[0].text >= 20 || region.nodes[0].keep;
    let pruned = if allow_other_clusters || region.nodes[0].total >= 2 {
        region.trailing_clusters(facts, &chain, authors, allow_other_clusters, &mut found)
    } else {
        HashSet::new()
    };
    if has_body {
        region.around(facts, &chain, &pruned, &mut found);
        region.marks(&chain, &mut found);
        region.featured(body, &mut found);
    }
    if region.nodes[0].paragraphs >= MIN_PARAGRAPHS {
        region.eyebrow(&mut found);
        region.clocks(&mut found);
    }
    region.banner(&site_names(title, site), &mut found);
    region.tail(facts, body, &mut found);
    found
}

/// Whether a heading label names a trailing non-content section (related links,
/// comments, subscribe CTA, author bio) rather than real article prose.
pub(super) fn trailing_chrome_heading(label: &str) -> bool {
    let trimmed = label
        .trim()
        .trim_end_matches([':', '：', '!', '！', '—', '–', '-', '·', '•'])
        .trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    if !trimmed.is_ascii() {
        let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        return matches!(
            compact.as_str(),
            "相关阅读"
                | "相關閱讀"
                | "相关新闻"
                | "相關新聞"
                | "相关文章"
                | "相關文章"
                | "延伸阅读"
                | "延伸閱讀"
                | "热门推荐"
                | "熱門推薦"
                | "猜你喜欢"
                | "猜你喜歡"
                | "精彩推荐"
                | "精彩推薦"
                | "更多推荐"
                | "更多推薦"
                | "関連記事"
                | "おすすめ記事"
                | "人気記事"
        );
    }
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    let mut need_space = false;
    for &b in trimmed.as_bytes() {
        if b.is_ascii_whitespace() {
            if len > 0 {
                need_space = true;
            }
            continue;
        }
        if need_space {
            if len >= buf.len() {
                return false;
            }
            buf[len] = b' ';
            len += 1;
            need_space = false;
        }
        if len >= buf.len() {
            return false;
        }
        buf[len] = b.to_ascii_lowercase();
        len += 1;
    }
    let norm = std::str::from_utf8(&buf[..len]).unwrap_or_default();
    if norm.is_empty() || scholarly_label(norm) {
        return false;
    }
    matches!(
        norm,
        "related"
            | "related posts"
            | "related articles"
            | "related stories"
            | "related reads"
            | "related reading"
            | "related content"
            | "related topics"
            | "read next"
            | "up next"
            | "recommended"
            | "recommended posts"
            | "recommended articles"
            | "recommended stories"
            | "recommended for you"
            | "you might also like"
            | "you may also like"
            | "you could also like"
            | "more stories"
            | "more articles"
            | "most read"
            | "most popular"
            | "about the author"
            | "about the authors"
            | "subscribe"
            | "subscribe now"
            | "sign up"
            | "follow us"
            | "share this"
            | "share this article"
            | "share this post"
            | "stay updated"
            | "stay connected"
            | "join our newsletter"
            | "leave a comment"
            | "leave a reply"
            | "comments"
            | "tags"
            | "categories"
    ) || norm.starts_with("more from ")
        || norm.starts_with("more on ")
        || norm.starts_with("more in ")
}

/// Cascade-remove a trailing chrome section in a flat DOM (`<h2>Related</h2>`
/// followed by siblings directly inside `<article>`/`<main>`). Requires at least
/// 60 words of prose before the heading and no real multi-paragraph section after it.
pub(super) fn trailing_chrome_sections<'a>(
    facts: &Facts,
    root: ElementRef<'a>,
) -> Vec<ElementRef<'a>> {
    if structured_page(root) {
        return Vec::new();
    }
    // Check `root` plus its dominant direct content wrapper (e.g. `<article>`
    // containing `<header>` + `<section class="blog-post-content">` + empty `<footer>`).
    let mut containers = vec![root];
    let direct: Vec<ElementRef<'a>> = root
        .child_elements()
        .filter(|el| !facts.hidden(*el))
        .collect();
    if direct.len() == 1
        && matches!(
            direct[0].value().name(),
            "article" | "div" | "section" | "main"
        )
    {
        containers.push(direct[0]);
    } else if direct.len() > 1 && direct.len() <= 8 {
        let mut best: Option<(ElementRef<'a>, usize)> = None;
        let mut total_direct = 0usize;
        for &child in &direct {
            let w = super::count_element_words_capped(child, 500);
            total_direct += w;
            if matches!(child.value().name(), "article" | "div" | "section" | "main")
                && best.is_none_or(|(_, bw)| w > bw)
            {
                best = Some((child, w));
            }
        }
        if let Some((dominant, bw)) = best
            && bw >= 60
            && bw * 5 >= total_direct * 3
        {
            containers.push(dominant);
        }
    }

    let is_generic_section_heading = |heading: &str| {
        let norm = heading
            .trim()
            .trim_end_matches([':', '—', '-', '·', '•'])
            .trim()
            .to_ascii_lowercase();
        matches!(norm.as_str(), "comments" | "tags" | "categories")
            || norm.starts_with("more on ")
            || norm.starts_with("more in ")
    };

    for container in containers {
        let children: Vec<ElementRef<'a>> = container
            .child_elements()
            .filter(|el| !facts.hidden(*el))
            .collect();
        // Find the first child index with at least 60 preceding words without
        // counting words past the threshold.
        let mut preceding_words = 0usize;
        let mut first_eligible = children.len();
        for (idx, child) in children.iter().enumerate() {
            if preceding_words >= 60 {
                first_eligible = idx;
                break;
            }
            preceding_words += super::count_element_words_capped(*child, 60 - preceding_words);
        }
        if first_eligible >= children.len() {
            continue;
        }

        // Single-pass right-to-left suffix scan: each sibling subtree is
        // inspected at most once.
        // - Flat headings (and heading-only wrappers like `<div><h2>Comments</h2></div>`)
        //   cascade through to the end when no protected content follows.
        // - Self-contained trailing wrapper containers (e.g. BBC's nested
        //   `<div>...<h2>Related topics</h2><ul>...</ul></div>`) are removed
        //   individually without cascading onto unrelated subsequent siblings.
        let mut suffix_hard_protected = false;
        let mut suffix_has_major_block = false;
        let mut suffix_total_words = 0usize;
        let mut suffix_prose_words = 0usize;
        let mut suffix_max_p_non_link = 0usize;
        let mut earliest_match: Option<usize> = None;
        let mut wrapper_matches: Vec<(usize, ElementRef<'a>)> = Vec::new();
        let is_author_section_heading = |heading: &str| {
            let norm = heading
                .trim()
                .trim_end_matches([':', '!', '—', '–', '-'])
                .trim()
                .to_ascii_lowercase();
            matches!(norm.as_str(), "about the author" | "about the authors")
        };
        let is_author_name_subheading = |el: ElementRef<'_>, parent_tag: &str| -> bool {
            let sub_tag = el.value().name();
            let level = |t: &str| t.as_bytes().get(1).copied().unwrap_or(b'9');
            if !matches!(sub_tag, "h3" | "h4" | "h5" | "h6") || level(sub_tag) <= level(parent_tag)
            {
                return false;
            }
            let text = super::plain(el);
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.len() > 48 {
                return false;
            }
            let lower = trimmed.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "acknowledgements"
                    | "acknowledgments"
                    | "references"
                    | "notes"
                    | "footnotes"
                    | "conclusion"
                    | "appendix"
                    | "credits"
                    | "license"
                    | "summary"
                    | "further reading"
                    | "see also"
                    | "errata"
                    | "updates"
                    | "changelog"
                    | "faq"
                    | "glossary"
                    | "bibliography"
                    | "resources"
                    | "next steps"
                    | "related"
                    | "comments"
            ) {
                return false;
            }
            let words: Vec<&str> = trimmed.split_whitespace().collect();
            (2..=4).contains(&words.len())
                && words.iter().all(|w| {
                    w.chars()
                        .next()
                        .is_some_and(|c| c.is_uppercase() || !c.is_ascii())
                })
        };
        let mut author_ranges: Vec<(usize, usize)> = Vec::new();

        for idx in (first_eligible..children.len()).rev() {
            let child = children[idx];
            let tag = child.value().name();
            if matches!(tag, "h2" | "h3" | "h4" | "h5" | "h6") {
                let heading_text = super::plain(child);
                if !suffix_hard_protected && trailing_chrome_heading(&heading_text) {
                    let generic_heading = is_generic_section_heading(&heading_text);
                    if !(generic_heading && suffix_max_p_non_link >= 15) {
                        earliest_match = Some(idx);
                    }
                } else if is_author_section_heading(&heading_text) {
                    // Multi-author bio footers (e.g. `<h2>About the authors</h2>
                    // <footer><h3>Name</h3><p>Bio...</p>...</footer>`) hold sub-headings
                    // and bio paragraphs, but MUST stop before any non-author section
                    // heading (e.g. `<h3>Acknowledgements</h3>`).
                    let mut end = idx + 1;
                    let mut range_words = 0usize;
                    let mut range_ok = true;
                    while end < children.len() {
                        let sib = children[end];
                        let sib_tag = sib.value().name();
                        if matches!(sib_tag, "h2" | "h3" | "h4" | "h5" | "h6") {
                            if !is_author_name_subheading(sib, tag) {
                                break;
                            }
                        } else if matches!(
                            sib_tag,
                            "pre" | "table" | "blockquote" | "figure" | "main" | "article"
                        ) {
                            range_ok = false;
                            break;
                        } else if sib
                            .descendants()
                            .skip(1)
                            .filter_map(ElementRef::wrap)
                            .any(|d| {
                                matches!(d.value().name(), "pre" | "table" | "blockquote")
                                    || (matches!(
                                        d.value().name(),
                                        "h2" | "h3" | "h4" | "h5" | "h6"
                                    ) && sib_tag != "footer"
                                        && !is_author_name_subheading(d, tag))
                            })
                        {
                            break;
                        }
                        range_words += super::count_element_words_capped(sib, 401 - range_words);
                        if range_words > 400 {
                            range_ok = false;
                            break;
                        }
                        end += 1;
                    }
                    if range_ok && end > idx + 1 {
                        author_ranges.push((idx, end));
                    }
                }
            }

            let wrapped_heading = matches!(tag, "div" | "section" | "aside")
                .then(|| first_heading(child))
                .flatten()
                .filter(|h| matches!(h.value().name(), "h2" | "h3" | "h4" | "h5" | "h6"))
                .and_then(|h| {
                    let label = super::plain(h);
                    trailing_chrome_heading(&label).then_some((h, label))
                });

            // Once flat-suffix pruning (including multi-author bio pruning) is
            // impossible, skip any sibling that isn't itself a wrapped chrome container.
            if suffix_hard_protected
                && (suffix_has_major_block || suffix_total_words > 400)
                && wrapped_heading.is_none()
            {
                if idx * 4 < children.len() * 3 {
                    break;
                }
                continue;
            }

            let mut child_hard_protected = false;
            let mut child_has_major_block = false;
            let mut child_prose_words = 0usize;
            let mut child_max_p_non_link = 0usize;
            let child_is_teaser = tag == "article" && teaser(child);
            for node in child
                .descendants()
                .filter_map(ElementRef::wrap)
                .filter(|n| !facts.hidden(*n))
            {
                let t = node.value().name();
                if matches!(t, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") {
                    let in_teaser = child_is_teaser
                        || node
                            .ancestors()
                            .filter_map(ElementRef::wrap)
                            .take_while(|a| *a != child)
                            .any(|a| {
                                a.value().name() == "a"
                                    || (a.value().name() == "article" && teaser(a))
                            })
                        || node.child_elements().any(|c| {
                            c.value().name() == "a" && c.value().attribute("href").is_some()
                        }) && node.children().all(|c| match c.value() {
                            Node::Text(t) => t.trim().is_empty(),
                            Node::Element(e) => e.name() == "a",
                            _ => true,
                        });
                    if !in_teaser && !trailing_chrome_heading(&super::plain(node)) {
                        child_hard_protected = true;
                        if matches!(t, "h1" | "h2") {
                            child_has_major_block = true;
                            break;
                        }
                    }
                }
                if matches!(t, "pre" | "table" | "blockquote" | "math")
                    || (t == "article" && !teaser(node))
                {
                    child_hard_protected = true;
                    child_has_major_block = true;
                    break;
                }
                if t == "p" {
                    // Check leading "for more " without allocating `plain(node)`.
                    let starts_for_more = {
                        let mut pbuf = [0u8; 9];
                        let mut plen = 0usize;
                        let mut need_sp = false;
                        'scan: for chunk in node.text() {
                            for &b in chunk.as_bytes() {
                                if b.is_ascii_whitespace() {
                                    if plen > 0 {
                                        need_sp = true;
                                    }
                                    continue;
                                }
                                if need_sp {
                                    if plen >= 9 {
                                        break 'scan;
                                    }
                                    pbuf[plen] = b' ';
                                    plen += 1;
                                    need_sp = false;
                                }
                                if plen >= 9 {
                                    break 'scan;
                                }
                                pbuf[plen] = b.to_ascii_lowercase();
                                plen += 1;
                            }
                        }
                        plen == 9 && &pbuf == b"for more "
                    };
                    if starts_for_more {
                        continue;
                    }
                    let non_link = non_link_words_capped(node, 45);
                    child_prose_words += non_link;
                    if non_link > child_max_p_non_link {
                        child_max_p_non_link = non_link;
                    }
                    if non_link >= 45 || child_prose_words >= 45 {
                        child_hard_protected = true;
                    }
                }
            }
            if !child_has_major_block && suffix_total_words <= 400 {
                let remaining = 401 - suffix_total_words;
                suffix_total_words = suffix_total_words
                    .saturating_add(super::count_element_words_capped(child, remaining));
            }
            if child_has_major_block {
                suffix_has_major_block = true;
            }

            if let Some((heading_el, ref label)) = wrapped_heading {
                let generic_heading = is_generic_section_heading(label);
                let heading_words = super::count_element_words_capped(heading_el, 64);
                let total_words = super::count_element_words_capped(child, heading_words + 1);
                let heading_only_wrapper = total_words <= heading_words;
                if heading_only_wrapper {
                    // Treat `<div><h2>Comments</h2></div>` identically to a flat `<h2>`.
                    if !suffix_hard_protected && !(generic_heading && suffix_max_p_non_link >= 15) {
                        earliest_match = Some(idx);
                    }
                    continue;
                }
                if !child_hard_protected && !(generic_heading && child_max_p_non_link >= 15) {
                    // Self-contained wrapper container: remove only `child`, never
                    // cascading onto unrelated subsequent siblings.
                    wrapper_matches.push((idx, child));
                    continue;
                }
            }

            if child_hard_protected {
                suffix_hard_protected = true;
                if (suffix_has_major_block || suffix_total_words > 400)
                    && idx * 4 < children.len() * 3
                {
                    break;
                }
                continue;
            }
            suffix_prose_words += child_prose_words;
            if child_max_p_non_link > suffix_max_p_non_link {
                suffix_max_p_non_link = child_max_p_non_link;
            }
            if suffix_prose_words >= 45 {
                suffix_hard_protected = true;
                if (suffix_has_major_block || suffix_total_words > 400)
                    && idx * 4 < children.len() * 3
                {
                    break;
                }
            }
        }

        if earliest_match.is_some() || !wrapper_matches.is_empty() || !author_ranges.is_empty() {
            let mut removed = Vec::new();
            let cascade_from = earliest_match.unwrap_or(children.len());
            if let Some(idx) = earliest_match {
                if idx > 0 {
                    let prev = children[idx - 1];
                    let prev_tag = prev.value().name();
                    if prev_tag == "hr" {
                        removed.push(prev);
                    } else if matches!(prev_tag, "p" | "div") {
                        let pt = super::plain(prev).trim().to_ascii_lowercase();
                        if super::count_words(&pt) <= 20
                            && (pt.starts_with("for more on ") || pt.starts_with("for more about "))
                        {
                            removed.push(prev);
                        }
                    }
                }
                removed.extend_from_slice(&children[idx..]);
            }
            for (start, end) in author_ranges {
                let clipped_end = end.min(cascade_from);
                if start < clipped_end {
                    removed.extend_from_slice(&children[start..clipped_end]);
                }
            }
            for (idx, w) in wrapper_matches {
                if idx < cascade_from {
                    removed.push(w);
                }
            }
            return removed;
        }
    }
    Vec::new()
}

/// Whether `text` contains a concrete calendar date (`March 24, 2026`, `24 March 2026`,
/// `2026-04-07`), matching month names on word boundaries with an accompanying day and year.
fn contains_date(text: &str) -> bool {
    // ISO-like `YYYY-MM-DD` or `YYYY/MM/DD`
    let bytes = text.as_bytes();
    if bytes.len() >= 10 {
        for i in 0..=bytes.len() - 10 {
            let s = &bytes[i..i + 10];
            if s[0..4].iter().all(u8::is_ascii_digit)
                && (s[4] == b'-' || s[4] == b'/')
                && s[5..7].iter().all(u8::is_ascii_digit)
                && s[7] == s[4]
                && s[8..10].iter().all(u8::is_ascii_digit)
            {
                return true;
            }
        }
    }
    // CJK date (`2026年4月7日`)
    if text.contains('年') && text.contains('月') && text.contains('日') {
        return true;
    }
    const MONTHS: &[&str] = &[
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    ];
    let is_month = |t: &str| MONTHS.iter().any(|m| t.eq_ignore_ascii_case(m));
    let is_day = |t: &str| {
        let stripped = t
            .get(..t.len().saturating_sub(2))
            .filter(|_| {
                let suf = &t[t.len().saturating_sub(2)..];
                suf.eq_ignore_ascii_case("st")
                    || suf.eq_ignore_ascii_case("nd")
                    || suf.eq_ignore_ascii_case("rd")
                    || suf.eq_ignore_ascii_case("th")
            })
            .unwrap_or(t);
        stripped.parse::<u32>().is_ok_and(|d| (1..=31).contains(&d))
    };
    let is_year = |t: &str| {
        t.len() == 4
            && t.bytes().all(|b| b.is_ascii_digit())
            && (t.starts_with("19") || t.starts_with("20"))
    };
    let mut prev: Option<&str> = None;
    let mut cur: Option<&str> = None;
    for next in text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
    {
        if let (Some(p), Some(c)) = (prev, cur)
            && ((is_month(p) && is_day(c) && is_year(next))
                || (is_day(p) && is_month(c) && is_year(next)))
        {
            return true;
        }
        prev = cur;
        cur = Some(next);
    }
    false
}

/// Whether `lower` carries an explicit publication, update, or byline cue
/// distinguishing a document metadata line from ordinary prose mentioning a date.
fn has_publication_or_byline_cue(lower: &str) -> bool {
    const ASCII_CUES: &[&str] = &[
        "by",
        "published",
        "posted",
        "updated",
        "modified",
        "edited",
        "written",
        "authored",
        "created",
        "date",
        "author",
        "authors",
        "staff",
        "correspondent",
    ];
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| ASCII_CUES.contains(&tok))
    {
        return true;
    }
    const CJK_CUES: &[&str] = &[
        "发布",
        "發表",
        "更新",
        "作者",
        "编辑",
        "編輯",
        "投稿",
        "阅读",
        "閱讀",
        "分钟",
        "分鐘",
        "公開",
        "更新日",
    ];
    CJK_CUES.iter().any(|cue| lower.contains(cue))
}

/// Whether `lower` mentions a deadline, schedule, or event context rather than
/// article publication metadata (e.g. `"Applications close on July 8, 2025."`).
fn has_deadline_or_event_cue(lower: &str) -> bool {
    const ASCII_CUES: &[&str] = &[
        "close",
        "closes",
        "closed",
        "closing",
        "deadline",
        "deadlines",
        "due",
        "expire",
        "expires",
        "expired",
        "expiration",
        "end",
        "ends",
        "ending",
        "begin",
        "begins",
        "start",
        "starts",
        "open",
        "opens",
        "opening",
        "effective",
        "until",
        "before",
        "submit",
        "submission",
        "submissions",
        "application",
        "applications",
        "apply",
        "register",
        "registration",
        "scheduled",
        "maintenance",
        "outage",
        "deprecated",
        "deprecation",
        "sunset",
        "eol",
        "conference",
        "summit",
        "workshop",
        "webinar",
        "meeting",
        "event",
        "takes",
        "will",
        "must",
        "please",
    ];
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| ASCII_CUES.contains(&tok))
    {
        return true;
    }
    const CJK_CUES: &[&str] = &[
        "截止", "结束", "結束", "生效", "报名", "報名", "提交", "申请", "申請", "关闭", "關閉",
        "开始", "開始", "维护", "維護", "停机", "停機",
    ];
    CJK_CUES.iter().any(|cue| lower.contains(cue))
}

/// Whether `el` carries an explicit metadata/byline/date class, id, or itemprop.
fn has_explicit_metadata_attr(el: ElementRef<'_>) -> bool {
    let val = el.value();
    if val.attribute("itemprop").is_some_and(|v| {
        v.split_ascii_whitespace().any(|tok| {
            tok.eq_ignore_ascii_case("datePublished")
                || tok.eq_ignore_ascii_case("dateModified")
                || tok.eq_ignore_ascii_case("author")
        })
    }) {
        return true;
    }
    val.attribute("class")
        .into_iter()
        .chain(val.attribute("id"))
        .flat_map(|v| {
            v.split(|c: char| c.is_ascii_whitespace() || matches!(c, '-' | '_' | '.' | ':'))
        })
        .any(|tok| {
            [
                "meta",
                "byline",
                "dateline",
                "date",
                "timestamp",
                "published",
                "updated",
                "author",
                "readtime",
            ]
            .iter()
            .any(|kw| tok.eq_ignore_ascii_case(kw))
        })
}

/// Whether a short element looks purely like a metadata/date/byline/read-time block.
fn looks_like_metadata_child(el: ElementRef<'_>) -> bool {
    if el
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|n| {
            matches!(
                n.value().name(),
                "h1" | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "pre"
                    | "table"
                    | "ul"
                    | "ol"
                    | "blockquote"
                    | "figure"
                    | "img"
                    | "picture"
                    | "video"
                    | "svg"
                    | "math"
            )
        })
    {
        return false;
    }
    let text = super::plain(el);
    let trimmed = text.trim();
    let word_count = super::count_words(trimmed);
    if trimmed.is_empty() || trimmed.len() > 240 || word_count > 25 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if has_deadline_or_event_cue(&lower) {
        return false;
    }
    let has_pub_cue = has_publication_or_byline_cue(&lower);
    let ends_with_sentence_punct = trimmed
        .chars()
        .next_back()
        .is_some_and(|c| matches!(c, '.' | '!' | '?' | '。' | '！' | '？'));
    // Preserve complete prose sentences under `<h1>` (e.g. short notice/deadline
    // or opening news sentences) unless they carry an explicit publication/byline
    // cue and stay compact.
    if ends_with_sentence_punct && (word_count >= 12 || !has_pub_cue) {
        return false;
    }
    let mut has_time_tag = false;
    let mut time_words = 0usize;
    let mut has_author_link = false;
    for n in el.descendants().filter_map(ElementRef::wrap) {
        let name = n.value().name();
        if matches!(name, "time" | "relative-time") {
            has_time_tag = true;
            time_words = time_words.saturating_add(super::count_element_words(n));
        } else if name == "a"
            && n.value().attribute("rel").is_some_and(|r| {
                r.split_ascii_whitespace()
                    .any(|tok| tok.eq_ignore_ascii_case("author"))
            })
        {
            has_author_link = true;
        }
    }
    let is_read_time = lower.contains("min read") || lower.contains("minute read");
    if !(has_time_tag || contains_date(trimmed) || is_read_time) {
        return false;
    }
    // For a bare `<p>` without metadata attributes and >= 5 words, require a
    // positive metadata signal (publication/byline cue, read-time, compact
    // separator, `rel="author"`, or a `<time>` covering most of the line) so
    // unpunctuated prose clauses mentioning dates stay intact.
    if el.value().name() == "p" && word_count >= 5 && !has_explicit_metadata_attr(el) {
        let has_meta_sep = trimmed.contains('|')
            || trimmed.contains('·')
            || trimmed.contains('•')
            || trimmed.contains('—')
            || trimmed.contains('–');
        let time_covers_line =
            has_time_tag && time_words.saturating_mul(5) >= word_count.saturating_mul(3);
        if !(has_pub_cue || is_read_time || has_meta_sep || has_author_link || time_covers_line) {
            return false;
        }
    }
    true
}

/// A short date/byline block immediately after `<h1>` when `author` or `published`
/// is already captured in frontmatter (adapted from Defuddle's `removeMetadataBlock`
/// and `removeHeroHeader`).
pub(super) fn h1_metadata_block<'a>(facts: &Facts, root: ElementRef<'a>) -> Vec<ElementRef<'a>> {
    if structured_page(root) {
        return Vec::new();
    }
    let Some(h1) = root
        .descendants()
        .filter_map(ElementRef::wrap)
        .find(|el| el.value().name() == "h1" && !facts.hidden(*el))
    else {
        return Vec::new();
    };
    let mut removed = Vec::new();
    // 1. Check immediate siblings right after `<h1>` (Defuddle's `removeMetadataBlock`).
    let mut sibling = h1.next_siblings().find_map(ElementRef::wrap);
    for _ in 0..2 {
        let Some(el) = sibling else {
            break;
        };
        sibling = el.next_siblings().find_map(ElementRef::wrap);
        if facts.hidden(el) || !matches!(el.value().name(), "div" | "p" | "header" | "section") {
            continue;
        }
        if looks_like_metadata_child(el) {
            removed.push(el);
            break;
        }
    }

    // 2. Hero-header wrapper pruning: when `<h1>` and a `<time>` share a low-prose
    // hero wrapper (`< 30` non-heading words, with real content outside the wrapper),
    // prune only the wrapper's metadata/date/byline children while keeping `<h1>`,
    // subtitles, and lead figures/images intact.
    if let Some(wrapper) = h1
        .ancestors()
        .filter_map(ElementRef::wrap)
        .take_while(|anc| anc.id() != root.id())
        .find(|anc| {
            matches!(anc.value().name(), "header" | "div" | "section")
                && anc
                    .descendants()
                    .filter_map(ElementRef::wrap)
                    .any(|n| matches!(n.value().name(), "time" | "relative-time"))
        })
    {
        let has_rich_content = wrapper
            .descendants()
            .skip(1)
            .filter_map(ElementRef::wrap)
            .any(|n| {
                matches!(
                    n.value().name(),
                    "pre"
                        | "table"
                        | "blockquote"
                        | "ul"
                        | "ol"
                        | "figure"
                        | "img"
                        | "picture"
                        | "video"
                        | "svg"
                        | "math"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                ) || (n.value().name() == "p" && super::count_element_words_capped(n, 18) >= 18)
            });
        if !has_rich_content {
            let h1_words = super::count_element_words(h1);
            let wrapper_words = super::count_element_words_capped(wrapper, h1_words + 30);
            if wrapper_words.saturating_sub(h1_words) < 30
                && super::count_element_words_capped(root, wrapper_words + 16) > wrapper_words + 15
            {
                for child in wrapper.child_elements() {
                    if child.id() == h1.id()
                        || child
                            .descendants()
                            .filter_map(ElementRef::wrap)
                            .any(|d| d.id() == h1.id())
                    {
                        continue;
                    }
                    if looks_like_metadata_child(child)
                        && !removed.iter().any(|r| r.id() == child.id())
                    {
                        removed.push(child);
                    }
                }
            }
        }
    }

    removed
}

#[cfg(test)]
mod tests {
    use super::super::article::select;
    use super::*;
    use scraper::Html;

    /// `words` words of running text.
    fn prose(words: usize) -> String {
        (0..words)
            .map(|index| format!("word{index}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Three paragraphs of running text: an article's body.
    fn body() -> String {
        format!(
            "<p>{}</p><p>{}</p><p>{}</p>",
            prose(40),
            prose(40),
            prose(40)
        )
    }

    /// The ids of the elements left out of the page's content region.
    fn left_out(html: &str) -> Vec<String> {
        let document = Html::parse_document(html);
        let facts = Facts::new(document.root_element());
        let mut ids = beside_body(&facts, select(&document, &facts), None, None, &[])
            .into_iter()
            .map(|element| {
                element
                    .value()
                    .attribute("id")
                    .unwrap_or(element.value().name())
                    .to_owned()
            })
            .collect::<Vec<_>>();
        ids.sort();
        ids
    }

    #[test]
    fn blocks_after_the_body_that_say_little_are_furniture() {
        let ids = left_out(&format!(
            r##"<body><div><div class="post"><h1>Title</h1>{}</div>
            <div id="bio"><h3>About the author</h3><p>Jane writes about databases.</p><a href="/jane">More</a></div>
            <div id="plea"><p>Subscribe to our newsletter for updates.</p></div>
            <div id="cards"><article><h3><a href="/a">Other post</a></h3></article><article><h3><a href="/b">Another post</a></h3></article></div></div></body>"##,
            body()
        ));
        assert_eq!(ids, ["bio", "cards", "plea"]);
    }

    #[test]
    fn blocks_after_the_body_named_as_furniture_go_however_much_they_say() {
        let ids = left_out(&format!(
            r##"<body><div><div class="post"><h1>Title</h1>{}</div>
            <section id="footer" class="article-footer"><h2>Help improve the docs</h2><p>{}</p></section>
            <div id="comments"><p>{}</p></div>
            <div id="more"><p>{}</p></div>
            <div class="footnotes" id="notes"><p>{}</p></div></div></body>"##,
            body().repeat(3),
            prose(40),
            prose(80),
            prose(60),
            prose(30)
        ));
        assert_eq!(ids, ["comments", "footer"]);
    }

    #[test]
    fn what_follows_the_body_stays_when_it_says_much() {
        // Over fifty words together, though a small share of a long body ...
        let long = left_out(&format!(
            r#"<body><div><div class="post">{}</div><div id="more"><p>{}</p></div></div></body>"#,
            body().repeat(2),
            prose(60)
        ));
        assert!(long.is_empty(), "{long:?}");
        // ... or over a third of a short body's (a link keeps the block from
        // reading as a conclusion).
        let short = |after: usize| {
            format!(
                r#"<body><div><div class="post"><p>{}</p><p>{}</p></div><div id="more"><p>{} <a href="/x">x</a></p></div></div></body>"#,
                prose(40),
                prose(40),
                prose(after)
            )
        };
        assert!(left_out(&short(30)).is_empty());
        assert_eq!(left_out(&short(20)), ["more"]);
    }

    #[test]
    fn code_math_notes_and_data_tables_after_the_body_stay() {
        let table = "<table><tr><th>Year</th><th>Total</th></tr><tr><td>2024</td><td>10 apples and pears</td></tr><tr><td>2025</td><td>12 apples and pears</td></tr></table>";
        for kept in [
            "<pre>let x = 1;</pre>",
            r#"<div class="footnotes"><p>Note one.</p></div>"#,
            "<section><h2>References</h2><p>Smith 2020.</p></section>",
            "<section><h2>Notes:</h2><p>An aside.</p></section>",
            table,
        ] {
            let ids = left_out(&format!(
                r#"<body><div><div class="post">{}</div><div id="rest">{kept}</div></div></body>"#,
                body()
            ));
            assert!(ids.is_empty(), "{kept}: {ids:?}");
        }
        let ids = left_out(&format!(
            r#"<body><div><div class="post">{}</div><div id="rest"><p>Written by Jane.</p></div></div></body>"#,
            body()
        ));
        assert_eq!(ids, ["rest"]);
    }

    #[test]
    fn local_lists_resolving_to_the_data_stay_beside_the_report() {
        let ids = left_out(&format!(
            r##"<body><div><ol id="labels"><li><a href="#day">Day</a></li><li><a href="#night">Night</a></li></ol>
            <ol id="other"><li><a href="#day">Day</a></li><li><a href="/news">News</a></li></ol>
            <div class="post">{}<a name="day"></a><table><tr><td>5</td></tr></table>
            <a id="night"></a><table><tr><td>6</td></tr></table></div></div></body>"##,
            body()
        ));
        assert_eq!(ids, ["other"]);
    }

    #[test]
    fn a_table_of_links_is_navigation_but_a_table_of_data_is_content() {
        let nav = r#"<table><tr><td>Previous:</td><td><a href="/a">The last essay about things</a></td></tr><tr><td>Next:</td><td><a href="/b">The next essay about things</a></td></tr></table>"#;
        let ids = left_out(&format!(
            r#"<body><div><div class="post">{}</div><div id="nav">{nav}</div></div></body>"#,
            body()
        ));
        assert_eq!(ids, ["nav"]);
        let data = r#"<table><tr><td>Region</td><td>Sales</td></tr><tr><td>North America</td><td>Grew strongly</td></tr><tr><td>Europe</td><td>Held steady</td></tr></table>"#;
        let ids = left_out(&format!(
            r#"<body><div><div class="post">{}</div><div id="data">{data}</div></div></body>"#,
            body()
        ));
        assert!(ids.is_empty(), "{ids:?}");
    }

    #[test]
    fn before_the_body_only_a_banner_or_label_goes_and_the_title_and_lede_stay() {
        let ids = left_out(&format!(
            r##"<body><div><a id="banner" href="/event"><div>You are invited to the launch event</div></a>
            <div id="crumbs"><a href="/">Home</a> / <a href="/blog">Blog</a></div>
            <div id="title"><h1>Title</h1></div>
            <div id="series"><a href="/s">Series</a><h2>Part one</h2></div>
            <div id="read">Read <a href="/x">this</a> before you start the article</div>
            <div id="sponsor">Sponsored</div>
            <div id="hero"><img src="hero.jpg" alt=""></div>
            <div id="date"><a href="/d"><time>May 1</time></a></div>
            <p id="lede">A short lede that sums up the article in one line.</p>
            <div class="post">{}</div></div></body>"##,
            body()
        ));
        assert_eq!(ids, ["banner", "crumbs"]);
    }

    #[test]
    fn a_closing_list_of_picks_on_other_sites_is_furniture() {
        let page = url::Url::parse("https://www.example.com/2026/03/16/new-product").unwrap();
        let picks = |heading: &str, items: &str, after: &str| {
            let html = format!(
                r#"<body><article><h1>New product</h1>{}<h3>{heading}</h3><ul>{items}</ul>{after}</article></body>"#,
                body()
            );
            let document = Html::parse_document(&html);
            let root = document
                .select(&super::super::selector("article"))
                .next()
                .unwrap();
            trailing_picks(root, Some(&page))
                .into_iter()
                .map(|element| element.value().name().to_owned())
                .collect::<Vec<_>>()
        };
        let shop = r#"<li><a href="https://shop.example/1">Earbuds (<b>$209</b>)</a></li><li><a href="https://shop.example/4">Tracker</a> (<a href="https://shop.example/4a">1-pack</a> / <a href="https://shop.example/4b">4-pack</a>)</li>"#;
        assert_eq!(picks("Best accessories", shop, ""), ["h3", "ul"]);
        // Sources, links within the site, prose items, a single item and a list
        // that text follows are the article's.
        assert!(picks("Sources", shop, "").is_empty());
        assert!(picks("Further reading", shop, "").is_empty());
        assert!(
            picks(
                "More",
                r#"<li><a href="/a">A</a></li><li><a href="https://example.com/b">B</a></li>"#,
                ""
            )
            .is_empty()
        );
        assert!(picks("Tools", r#"<li><a href="https://a.example">A</a>, which parses every format we tried</li><li><a href="https://b.example">B</a></li>"#, "").is_empty());
        assert!(
            picks(
                "Picks",
                r#"<li><a href="https://shop.example/1">One</a></li>"#,
                ""
            )
            .is_empty()
        );
        assert!(picks("Picks", shop, "<p>Prices may change.</p>").is_empty());
        // Without the page's host nothing is removed.
        let document =
            Html::parse_document(&format!("<article><h3>Picks</h3><ul>{shop}</ul></article>"));
        assert!(trailing_picks(document.root_element(), None).is_empty());
    }

    #[test]
    fn the_site_banner_before_the_content_is_furniture() {
        let banner = |title: &str, header: &str| {
            let html = format!(
                r#"<html><head><title>{title}</title></head><body><div id="container"><div id="header">{header}</div><div id="content"><h2>A post</h2>{}</div></div></body></html>"#,
                body()
            );
            let document = Html::parse_document(&html);
            let facts = Facts::new(document.root_element());
            beside_body(&facts, select(&document, &facts), Some(title), None, &[])
                .into_iter()
                .filter_map(|element| element.value().attribute("id").map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let tools = r#"<form action="/search"><input type="text" name="q"></form><div><a href="/feed.html" title="Feed"><img src="/rss.png"></a></div>"#;
        assert_eq!(
            banner(
                "阮一峰的网络日志",
                &format!("<h1>阮一峰的网络日志</h1>{tools}")
            ),
            ["header"]
        );
        assert_eq!(
            banner("A post | My Blog", &format!("<h1>My Blog</h1>{tools}")),
            ["header"]
        );
        // A heading that is not the site's name, a banner without the site's
        // search or feed, and one with a sentence are kept.
        assert!(banner("My Blog", &format!("<h1>Annual report</h1>{tools}")).is_empty());
        assert!(banner("My Blog", "<h1>My Blog</h1><p>Hi</p>").is_empty());
        assert!(
            banner(
                "My Blog",
                &format!("<h1>My Blog</h1><p>Notes on systems programming, written weekly since the spring of 2004 by one person.</p>{tools}")
            )
            .is_empty()
        );
    }

    #[test]
    fn a_clock_of_several_cities_above_the_title_is_furniture() {
        let page = |before: &str| {
            format!(
                r#"<body><article>{before}<div><h1>Live updates</h1>{}</div></article></body>"#,
                body()
            )
        };
        assert_eq!(
            left_out(&page(
                r#"<div id="clock"><div>Current time in</div><div><div><p><span>City A</span>2:45 a.m. April 8</p></div>
                <div><p><span>Город Б</span>14:15 8 апреля</p></div></div></div>"#
            )),
            ["clock"]
        );
        // One time is a dateline; times in a sentence, beside a picture, in
        // a long block or in a ratio are content.
        for kept in [
            "<p>April 8, 2026, 2:45 a.m.</p>",
            "<p>Doors open at 7:00 and the show starts at 8:00, as announced.</p>",
            r#"<figure><img src="/map.png" width="600" height="400"><figcaption>City A 2:45, City B 2:15</figcaption></figure>"#,
            "<div><p>Score 3:2 then 3:3 after a long and eventful second half of play</p></div>",
            "<p>Ratio 10:100:1000 and 2:45</p>",
        ] {
            assert!(left_out(&page(kept)).is_empty(), "{kept}");
        }
    }

    #[test]
    fn a_short_label_of_words_above_the_first_title_is_an_eyebrow() {
        let page = |before: &str| {
            format!(
                r#"<body><div>{before}<h1>Title</h1>{}</div></body>"#,
                body()
            )
        };
        assert_eq!(
            left_out(&page(r#"<p id="kicker">Blog post</p>"#)),
            ["kicker"]
        );
        assert_eq!(
            left_out(&page(
                r#"<div id="tag"><span>Product</span><span>News</span></div>"#
            )),
            ["tag"]
        );
        // The run of labels right above the title, no further.
        assert_eq!(
            left_out(&page(
                r#"<p>Earlier paragraph that is not a label at all, so it stays.</p><p id="a">Opinion</p><p id="b">Science</p>"#
            )),
            ["a", "b"]
        );
        // A date, a sentence or a long label is content.
        for kept in [
            "<p>May 22, 2026</p>",
            "<p>22 May 2026</p>",
            "<p>Part 2</p>",
            "<p>Breaking news.</p>",
            "<p>Update: what happened today</p>",
            "<p>A rather long introduction above</p>",
        ] {
            assert!(left_out(&page(kept)).is_empty(), "{kept}");
        }
    }

    #[test]
    fn a_row_of_links_after_the_last_text_of_the_body_is_furniture() {
        let page = |tail: &str| {
            format!(
                r#"<html><body><article><h1>Title</h1>{}{tail}</article></body></html>"#,
                body()
            )
        };
        let tags = r#"<div id="tags"><a href="/t/a">a</a> <a href="/t/b">b</a> <a href="/t/c">c</a></div>"#;
        assert_eq!(left_out(&page(tags)), ["tags"]);
        // A row of related-post paragraphs with dots between.
        let related = r#"<section id="rel"><p><a href="/x">First</a> · <a href="/t/x">x</a></p><p><a href="/y">Second</a> · <a href="/t/y">y</a></p></section>"#;
        assert_eq!(left_out(&page(related)), ["rel"]);
        // A label is not an introduction, but a sentence ending with a colon is.
        assert_eq!(left_out(&page(&format!("<p>Tags:</p>{tags}"))), ["tags"]);
        let formats = format!("<p>Download the report in these formats:</p>{tags}");
        assert!(left_out(&page(&formats)).is_empty());
        // A labelled section, a paragraph, a list, one link and mid-body links stay.
        for kept in [
            format!("<h2>Links</h2>{tags}"),
            r#"<p>See also: <a href="/a">a</a>, <a href="/b">b</a>, <a href="/c">c</a></p>"#
                .to_owned(),
            r#"<ul><li><a href="/a">a</a></li><li><a href="/b">b</a></li></ul>"#.to_owned(),
            r#"<div><a href="/a">Download the full report</a></div>"#.to_owned(),
            format!("{tags}<p>{}</p>", prose(20)),
            format!("{tags} and the text goes on here"),
        ] {
            assert!(left_out(&page(&kept)).is_empty(), "{kept}");
        }
    }

    #[test]
    fn without_a_dominant_article_body_everything_stays() {
        // Sibling articles of equal weight, a short body, an introduction with
        // a list of links, and a page of one long paragraph.
        let equal = format!(
            r#"<body><main><article>{}</article><article>{}</article><div id="x"><p>Short.</p></div></main></body>"#,
            body(),
            body()
        );
        assert!(left_out(&equal).is_empty());
        let short = r#"<body><div><div><p>Two short lines.</p><p>Nothing more.</p></div><div id="x"><a href="/a">a</a> <a href="/b">b</a></div></div></body>"#;
        assert!(left_out(short).is_empty());
        // Two paragraphs that are too few words, one paragraph that is enough.
        let links = r#"<div id="x"><a href="/a">a</a> <a href="/b">b</a></div>"#;
        let thin = format!(
            "<body><div><div><p>{}</p><p>{}</p></div>{links}</div></body>",
            prose(20),
            prose(20)
        );
        assert!(left_out(&thin).is_empty());
        let single = format!(
            "<body><div><div><p>{}</p></div>{links}</div></body>",
            prose(100)
        );
        assert!(left_out(&single).is_empty());
        let intro = format!(
            r#"<body><div><div><p>{}</p></div><div id="x"><ul><li><a href="/a">a</a></li><li><a href="/b">b</a></li></ul></div></div></body>"#,
            prose(60)
        );
        assert!(left_out(&intro).is_empty());
    }

    #[test]
    fn repository_readmes_and_issue_pages_have_their_own_boundary() {
        let issue = format!(
            r#"<body><div data-testid="issue-viewer-container"><div class="post">{}</div><div id="bio"><p>Little.</p></div></div></body>"#,
            body()
        );
        assert!(left_out(&issue).is_empty());
    }

    #[test]
    fn replies_repeating_the_post_they_follow_stay() {
        let post = |class: &str, text: &str| {
            format!(
                r#"<div class="{class}"><p>by <a href="/u">ann</a> <time datetime="2026-03-01">Mar 1</time></p><div>{text}</div></div>"#
            )
        };
        let thread = |replies: &str| {
            format!(
                r#"<body><main><div class="topic">{}{replies}</div></main></body>"#,
                post("post bg2", &body())
            )
        };
        // Short replies after a long first post, alternating classes.
        let replies = format!(
            "{}{}",
            post("post bg1", "Thanks, the first bus helps."),
            post("post bg2", "Does route 7 still stop here?")
        );
        assert!(left_out(&thread(&replies)).is_empty());
        // Plain comment articles after the article.
        let comments = format!(
            r#"<body><main><article><time datetime="2026-01-01">Jan 1</time>{}</article><article><time datetime="2026-01-02">Jan 2</time><p>Nice post.</p></article></main></body>"#,
            body()
        );
        assert!(left_out(&comments).is_empty());
        // Without dates, a block of the same class is a call to action, and a
        // dated teaser of another page is a related post.
        let cta = format!(
            r#"<body><main><div class="mt-8">{}</div><div class="mt-8" id="cta"><p>Subscribe to our newsletter.</p></div></main></body>"#,
            body()
        );
        assert_eq!(left_out(&cta), ["cta"]);
        let teaser = format!(
            r#"<body><main><div class="topic">{}<div class="post" id="t"><h3><a href="/other">Other post</a></h3><time datetime="2026-01-02">Jan 2</time><p>A summary.</p></div></div></main></body>"#,
            post("post", &body())
        );
        assert_eq!(left_out(&teaser), ["t"]);
        // Another element, another first class, or no words of its own.
        for other in [
            r#"<section class="post" id="o"><time datetime="2026-01-02">Jan 2</time><p>Reply.</p></section>"#,
            r#"<div class="note" id="o"><time datetime="2026-01-02">Jan 2</time><p>Reply.</p></div>"#,
            r#"<div class="post" id="o"><time datetime="2026-01-02">Jan 2</time><a href="/x">Link</a></div>"#,
        ] {
            assert_eq!(left_out(&thread(other)), ["o"], "{other}");
        }
        // Blocks without a class are not posts (only plain `article`s are).
        let plain = format!(
            r#"<body><main><div><time datetime="2026-01-01">Jan 1</time>{}</div><div id="o"><time datetime="2026-01-02">Jan 2</time><p>Subscribe to our newsletter.</p></div></main></body>"#,
            body()
        );
        assert_eq!(left_out(&plain), ["o"]);
    }

    #[test]
    fn a_conclusion_or_a_list_the_body_introduces_stays() {
        let page = |intro: &str, after: &str| {
            format!(
                r#"<body><main><div class="intro">{}{intro}</div>{after}<div id="tail-links"><a href="/s">Share</a> <a href="/t">Post</a></div></main></body>"#,
                body()
            )
        };
        let list = r#"<ul id="list"><li><a href="/a">On schedules</a></li><li><a href="/b">On maps</a></li></ul>"#;
        // A sentence ending with a colon introduces the list after it.
        assert_eq!(
            left_out(&page("<p>Here are the notes I wrote this year:</p>", list)),
            ["tail-links"]
        );
        // A label is not a sentence; a list after other text is not introduced.
        for intro in [
            "<p><b>Related:</b></p>",
            "<p>Related posts:</p>",
            "<p>Here are my notes.</p>",
        ] {
            assert_eq!(
                left_out(&page(intro, list)),
                ["list", "tail-links"],
                "{intro}"
            );
        }
        // A line of its own after a break is a label too.
        assert_eq!(
            left_out(&page(
                "<p>The essay ends here.<br><br><b>Related:</b></p>",
                list
            )),
            ["list", "tail-links"]
        );
        // A conclusion of plain prose right after the body stays, under a
        // heading or not ...
        for conclusion in [
            format!(
                r#"<div id="end"><h2>Conclusion</h2><p>{}</p></div>"#,
                prose(20)
            ),
            format!(r#"<p id="end">{}</p>"#, prose(16)),
        ] {
            assert_eq!(
                left_out(&page("", &conclusion)),
                ["tail-links"],
                "{conclusion}"
            );
        }
        // ... but not a short line, a bio with a link or picture, or prose
        // that does not follow the body directly.
        for (after, gone) in [
            (
                "<p id=\"end\">Thanks for reading.</p>".to_owned(),
                vec!["end", "tail-links"],
            ),
            (
                format!(
                    r#"<div id="end"><p>{}</p><a href="/jane">Jane</a></div>"#,
                    prose(20)
                ),
                vec!["end", "tail-links"],
            ),
            (
                format!(
                    r#"<div id="end"><img src="jane.jpg"><p>{}</p></div>"#,
                    prose(20)
                ),
                vec!["end", "tail-links"],
            ),
        ] {
            assert_eq!(left_out(&page("", &after)), gone, "{after}");
        }
        let late = format!(
            r#"<body><main><div>{}</div><div id="tail-links"><a href="/s">Share</a> <a href="/t">Post</a></div><p id="end">{}</p></main></body>"#,
            body(),
            prose(16)
        );
        assert_eq!(left_out(&late), ["end", "tail-links"]);
    }

    #[test]
    fn marks_of_the_page_are_furniture_and_text_about_them_is_not() {
        let page = |marks: &str| {
            format!(
                r#"<body><article><h1>Title</h1>{marks}{}</article></body>"#,
                body()
            )
        };
        let gone = left_out(&page(
            r#"<div id="read">8 min read</div><div id="likes"><div><img src="a.png"></div><div id="count"><a>9 Likes</a></div></div>
            <div class="meta"><span>By Jane</span> <span id="views">1.2K views</span></div><p id="time">Reading time: 3 minutes</p>"#,
        ));
        assert_eq!(gone, ["count", "read", "time", "views"]);
        // A list item, a cell, a heading, a sentence and other durations stay.
        for kept in [
            "<ul><li>13 likes</li><li>4 shares</li></ul>",
            "<table><tr><td>Views</td><td>12 views</td></tr><tr><td>Likes</td><td>9 likes</td></tr></table>",
            "<h2>5 min read</h2>",
            "<div><h2>5 min read</h2></div>",
            "<p>It is an 8 min read at most.</p>",
            "<p>The phrase <span>8 min read</span> appears in headers.</p>",
            "<div>Prep time: 5 minutes</div>",
            "<div>9 Lives</div>",
        ] {
            assert!(left_out(&page(kept)).is_empty(), "{kept}");
        }
        // Without an article body nothing is a mark: an index lists read times.
        let index = r#"<body><main><div><h3><a href="/a">A</a></h3><span>5 min read</span></div><div><h3><a href="/b">B</a></h3><span>8 min read</span></div></main></body>"#;
        assert!(left_out(index).is_empty());
    }

    #[test]
    fn short_labels_are_read_as_words() {
        assert_eq!(label_words("· 8min read"), ["8", "min", "read"]);
        assert_eq!(label_words("1.2K Views"), ["1.2", "k", "views"]);
        assert_eq!(
            label_words("Reading time: 3 minutes."),
            ["reading", "time", "3", "minutes"]
        );
        let words = |text: &str| label_words(text);
        let read = |text: &str| {
            let words = words(text);
            reading_time(&words.iter().map(String::as_str).collect::<Vec<_>>())
        };
        let count = |text: &str| {
            let words = words(text);
            counter(&words.iter().map(String::as_str).collect::<Vec<_>>())
        };
        for yes in [
            "8 min read",
            "5-minute read",
            "12 mins read",
            "Read time: 4 min",
        ] {
            assert!(read(yes), "{yes}");
        }
        for no in [
            "8 min",
            "read 8 min",
            "1000 min read",
            "3 pages read",
            "Prep time: 5 minutes",
        ] {
            assert!(!read(no), "{no}");
        }
        for yes in [
            "9 Likes",
            "1 comment",
            "3,456 shares",
            "12k views",
            "1.2M Views",
        ] {
            assert!(count(yes), "{yes}");
        }
        for no in [
            "Likes",
            "9 lives",
            "nine likes",
            "9 likes today",
            "v2 likes",
        ] {
            assert!(!count(no), "{no}");
        }
    }

    #[test]
    fn a_breadcrumb_trail_above_the_text_is_furniture() {
        let trail = r#"<ul id="trail"><li><a href="/">Home</a></li><li><a href="/archive">Posts</a></li><li>I took a job in an unexpected industry</li></ul>"#;
        let page = |before: &str, after: &str| {
            format!(r#"<body><main>{before}{}{after}</main></body>"#, body())
        };
        assert_eq!(
            left_out(&page(
                &format!(r#"<div data-block="nav">{trail}</div>"#),
                ""
            )),
            ["trail"]
        );
        for kept in [
            // Every step a link, a step with words of its own, a long last step.
            r#"<ul><li><a href="/">Home</a></li><li><a href="/p">Posts</a></li><li><a href="/p/x">This</a></li></ul>"#,
            r#"<ul><li><a href="/">Home</a></li><li><a href="/p">Posts</a></li><li><a href="/p/x">This</a> page</li></ul>"#,
            r#"<ul><li><a href="/">Home</a> and more</li><li><a href="/p">Posts</a></li><li>This</li></ul>"#,
            r#"<ul><li><a href="/">Home</a></li><li><a href="/p">Posts</a></li><li>A step that goes on for far too many words to be the name of a page</li></ul>"#,
            // One link only.
            r#"<ul><li><a href="/">Home</a></li><li>This</li></ul>"#,
        ] {
            assert!(left_out(&page(kept, "")).is_empty(), "{kept}");
        }
        // After the first paragraph a list of steps is the article's.
        assert!(left_out(&page("", trail)).is_empty());
    }

    #[test]
    fn a_date_repeated_around_the_title_is_written_once() {
        let page = |lede: &str| {
            format!(
                r#"<body><article><time datetime="2025-01-15">January 15, 2025</time><h1>Title</h1>{lede}{}</article></body>"#,
                body()
            )
        };
        assert_eq!(
            left_out(&page(
                r#"<p id="again"><i><time datetime="2025-01-15T09:00">15 Jan, 2025</time></i></p>"#
            )),
            ["again"]
        );
        for kept in [
            // Another date, a date in a byline, a date after the first paragraph.
            r#"<p><time datetime="2025-01-16">Updated January 16, 2025</time></p>"#,
            r#"<p>By Jane, <time datetime="2025-01-15">15 Jan</time></p>"#,
        ] {
            assert!(left_out(&page(kept)).is_empty(), "{kept}");
        }
        let late = format!(
            r#"<body><article><time datetime="2025-01-15">January 15, 2025</time><h1>Title</h1>{}<p><time datetime="2025-01-15">15 Jan</time></p></article></body>"#,
            body()
        );
        assert!(left_out(&late).is_empty());
    }

    #[test]
    fn an_authors_card_beside_the_body_is_furniture() {
        let bio = "I write about distributed systems, storage and performance, and I like to share what I learn.";
        let page = |front: &str| {
            format!(
                r#"<body><main><h1>Title</h1><section><p>A short abstract.</p><p>07 April 2026</p>{front}</section><section>{}</section></main></body>"#,
                body()
            )
        };
        let card = format!(
            r#"<div class="grid"><div id="card"><div><a href="/jane"><img src="jane.jpg" alt="Jane"></a></div><address><a href="/jane" rel="author">Jane Doe</a></address><div><p>{bio}</p></div></div></div>"#
        );
        assert_eq!(left_out(&page(&card)), ["card"]);
        for kept in [
            // A byline (with an avatar or not), a dek beside a byline, a card
            // with a heading or a date.
            r#"<p>By <a href="/jane" rel="author">Jane Doe</a></p>"#.to_owned(),
            r#"<div><img src="jane.jpg"><a href="/jane" rel="author">Jane Doe</a></div>"#
                .to_owned(),
            format!(
                r#"<div><p>{bio}</p><p>By <a href="/jane" rel="author">Jane Doe</a></p></div>"#
            ),
            format!(
                r#"<div><h3>About Jane</h3><img src="jane.jpg"><a href="/jane" rel="author">Jane Doe</a><p>{bio}</p></div>"#
            ),
            format!(
                r#"<div><img src="jane.jpg"><a href="/jane" rel="author">Jane Doe</a> <time datetime="2026-04-07">Apr 7</time><p>{bio}</p></div>"#
            ),
            // A lead picture with a long caption names no author.
            format!(r#"<div><img src="hero.jpg"><p>{bio}</p></div>"#),
        ] {
            assert!(left_out(&page(&kept)).is_empty(), "{kept}");
        }
        // Inside the body a card is the article's.
        let inside = format!(
            r#"<body><main><h1>Title</h1><div><p>{}</p>{card}<p>{}</p><p>{}</p></div></main></body>"#,
            prose(40),
            prose(40),
            prose(40)
        );
        assert!(left_out(&inside).is_empty());
    }

    #[test]
    fn a_featured_comment_set_into_the_body_is_furniture() {
        let comment = |class: &str| {
            format!(
                r##"<div class="{class}"><h2 class="{class}__heading">Top comment by</h2><span>Liked by 28 people</span><p>I can't believe they kept it secret!</p><a href="#comments">View all comments</a></div>"##
            )
        };
        let page = |inner: &str| {
            format!(
                r#"<body><article><h1>Title</h1><p>{}</p>{inner}<p>{}</p><p>{}</p></article></body>"#,
                prose(40),
                prose(40),
                prose(40)
            )
        };
        for class in [
            "top-comment",
            "hotComment",
            "featured_comments",
            "pinned-comment",
            "featured-comments__list",
        ] {
            assert_eq!(left_out(&page(&comment(class))), ["div"], "{class}");
        }
        // An ordinary comment block, and a featured one opening or ending the
        // article.
        assert!(left_out(&page(&comment("comment"))).is_empty());
        for (before, after) in [(String::new(), body()), (body(), String::new())] {
            let edge = format!(
                r#"<body><article><h1>Title</h1>{before}{}{after}</article></body>"#,
                comment("top-comment")
            );
            assert!(left_out(&edge).is_empty(), "{edge}");
        }
        // A page of featured comments is about them.
        let pick = format!(r#"<div class="top-comment"><p>{}</p></div>"#, prose(40));
        let picks = format!(
            r#"<body><main><h1>Top comments</h1><p>Our editors picked these.</p>{}</main></body>"#,
            pick.repeat(3)
        );
        assert!(left_out(&picks).is_empty());
    }

    #[test]
    fn labels_of_notes_and_sources_are_scholarly() {
        for label in ["References", " Notes: ", "WORKS CITED", "Appendix"] {
            assert!(scholarly_label(label), "{label}");
        }
        for other in ["Related articles", "See also", "Notes on style"] {
            assert!(!scholarly_label(other), "{other}");
        }
    }

    #[test]
    fn titled_trailing_content_sections_survive_beside_larger_section() {
        let html = format!(
            r#"<body><main>
                <section class="content-section"><h2>Constructor</h2><p>{}</p></section>
                <section class="content-section"><h2>Instance properties</h2><p>{}</p><p>{}</p><p>{}</p></section>
                <section class="content-section"><h2>Instance methods</h2><p>Inherits methods from Event.</p></section>
                <section class="content-section"><h2>Specifications</h2><p>CSS Animations Level 1.</p></section>
            </main></body>"#,
            prose(25),
            prose(45),
            prose(45),
            prose(45),
        );
        assert!(
            left_out(&html).is_empty(),
            "titled trailing <section> elements must not be dropped beside a larger <section>"
        );
    }

    #[test]
    fn linked_site_kicker_h1_before_real_h1_is_dropped_as_eyebrow() {
        let page = format!(
            r#"<body><main><div class="Article">
                <h1 id="kicker" class="small"><a href="/blog/">The Go Blog</a></h1>
                <h1 id="title">WASI support in Go</h1>
                {}
            </div></main></body>"#,
            body()
        );
        assert_eq!(left_out(&page), ["kicker"]);
    }

    #[test]
    fn trailing_taxonomy_and_long_author_card_are_pruned_before_budget() {
        let page = format!(
            r#"<html><head><meta name="author" content="Anthony Ha"></head><body><main>
                <h1>AI Policy Update</h1>
                <div class="entry-content">{}</div>
                <div id="topics"><p>Topics</p><div>
                    <a href="/category/ai/" rel="tag">AI</a>,
                    <a href="/tag/policy/" rel="tag">Policy</a>,
                    <a href="/tag/safety/" rel="tag">Safety</a>
                </div></div>
                <div id="author-wrap"><div class="author-card">
                    <img src="anthony.jpg" alt="Anthony Ha">
                    <p>Anthony Ha is a veteran reporter covering technology, startups, policy, and engineering teams across the country for more than fifteen years. Previously he worked as a senior editor at several publications and led editorial strategy at a venture firm. He lives in New York City and writes weekly columns on industry trends.</p>
                    <a href="/author/anthony-ha/">View Bio</a>
                </div></div>
            </main></body>"#,
            body()
        );
        let md = super::super::extract_html(&page, Some("https://example.com/2026/12/ai/"))
            .unwrap()
            .markdown;
        assert!(!md.contains("Topics"), "got:\n{md}");
        assert!(!md.contains("View Bio"), "got:\n{md}");
        assert!(!md.contains("Anthony Ha is a veteran"), "got:\n{md}");
    }

    #[test]
    fn docs_footer_lastmod_and_nested_bbc_related_topics_are_pruned_universally() {
        let k8s_page = format!(
            r#"<html><body><main><div class="td-content">
                <h1>Managing Resources</h1>
                {}
                <div class="td-page-meta__lastmod">Last modified April 13, 2026 at 8:16 PM PST:
                    <a href="https://github.com/kubernetes/website/commit/0f7d5b66bf">Update docs (0f7d5b66bf)</a>
                </div>
            </div></main></body>"#,
            body()
        );
        let k8s_md = super::super::extract_html(&k8s_page, Some("https://kubernetes.io/docs/a/"))
            .unwrap()
            .markdown;
        assert!(!k8s_md.contains("Last modified April 13"), "got:\n{k8s_md}");

        let bbc_page = format!(
            r#"<html><body><main><article>
                <h1>Chip Industry Outlook</h1>
                {}
                <div><div><div><div><div><h2>Related topics</h2></div><ul>
                    <li><a href="/news/topics/abc">Semiconductors</a></li>
                    <li><a href="/news/topics/def">Artificial intelligence</a></li>
                    <li><a href="/news/world/asia">Asia</a></li>
                </ul></div></div></div></div>
            </article></main></body>"#,
            body()
        );
        let bbc_md = super::super::extract_html(&bbc_page, Some("https://www.bbc.com/news/1"))
            .unwrap()
            .markdown;
        assert!(!bbc_md.contains("Related topics"), "got:\n{bbc_md}");
    }

    #[test]
    fn recipe_utility_noise_and_affiliate_disclosure_are_cleaned() {
        let page = format!(
            r##"<html><body><main><article>
                <h1>Chocolate Cookies</h1>
                <a href="#recipe">Jump to Recipe</a>
                <div>4.77 from 294 reviews</div>
                {}
                <p><em>When you purchase through links in our articles, <a href="/standards">we may earn a small commission</a>. This does not affect our editorial independence.</em></p>
                <div class="recipe-card">
                    <a href="/wprm_print/cookies">Print Recipe</a>
                    <a href="https://www.pinterest.com/pin/create/bookmarklet/?url=x">Pin Recipe</a>
                    <a href="#commentform">Leave a Review</a>
                    <ul><li><input type="checkbox"><label><span class="sr-only">▢ </span></label> 1 cup sugar</li></ul>
                    <div class="wprm-call-to-action"><span>Have you tried this recipe?</span> Leave a rating and review below, or tag it on Instagram.</div>
                </div>
            </article></main></body>"##,
            body()
        );
        let md = super::super::extract_html(&page, Some("https://example.com/cookies/"))
            .unwrap()
            .markdown;
        assert!(md.contains("1 cup sugar"), "got:\n{md}");
        assert!(!md.contains("Jump to Recipe"), "got:\n{md}");
        assert!(!md.contains("294 reviews"), "got:\n{md}");
        assert!(!md.contains("earn a small commission"), "got:\n{md}");
        assert!(!md.contains("Print Recipe"), "got:\n{md}");
        assert!(!md.contains("Pin Recipe"), "got:\n{md}");
        assert!(!md.contains("Leave a Review"), "got:\n{md}");
        assert!(!md.contains('▢'), "got:\n{md}");
        assert!(!md.contains("Have you tried this recipe"), "got:\n{md}");
    }

    #[test]
    fn trailing_teaser_article_cards_do_not_block_related_section_pruning() {
        let page = format!(
            r#"<html><body><main><article>
                <h1>Release Notes</h1>
                {}
                <h2>Related Posts</h2>
                <div class="cards">
                    <article><a href="/other-1"><h3>First Other Post</h3></a><p>Brief teaser summary.</p></article>
                    <article><h3><a href="/other-2">Second Other Post</a></h3><p>Another teaser summary.</p></article>
                </div>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&page, Some("https://example.com/notes/"))
            .unwrap()
            .markdown;
        assert!(!md.contains("Related Posts"), "got:\n{md}");
        assert!(!md.contains("First Other Post"), "got:\n{md}");
        assert!(!md.contains("Second Other Post"), "got:\n{md}");
    }

    #[test]
    fn codex_review_regression_guards_preserve_legitimate_trailing_content() {
        // P1 #1: External links list with icons and a `/author/` link must NOT be dropped as an author card.
        let ext_links = format!(
            r#"<html><body><main><article>
                <h1>Brothers Grimm</h1>
                {}
                <h2>External links</h2>
                <ul>
                    <li><img src="librivox.png" alt="LibriVox"> <a href="https://librivox.org/author/4098">Works by Brothers Grimm</a></li>
                    <li><img src="gutenberg.png" alt="Gutenberg"> <a href="https://gutenberg.org/ebooks/2591">Grimms' Fairy Tales</a></li>
                </ul>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(
            &ext_links,
            Some("https://en.wikipedia.org/wiki/Brothers_Grimm"),
        )
        .unwrap()
        .markdown;
        assert!(md.contains("Works by Brothers Grimm"), "got:\n{md}");

        // P1 #3: Wrapped generic heading `<div><h2>Comments</h2></div>` followed by prose must NOT drop the prose.
        let wrapped_heading = format!(
            r#"<html><body><main><article>
                <h1>Rust Docs</h1>
                {}
                <div><h2>Comments</h2></div>
                <p>In Rust, doc comments start with three slashes and are compiled into HTML documentation automatically for every public item in the crate.</p>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&wrapped_heading, Some("https://example.com/rust"))
            .unwrap()
            .markdown;
        assert!(
            md.contains("doc comments start with three slashes"),
            "got:\n{md}"
        );

        // P1 #4: A pruned author card must NOT consume the conclusion exemption of a following paragraph.
        let conclusion_after_bio = format!(
            r#"<html><head><meta name="author" content="Ada Lovelace"></head><body><main><article>
                <div class="body">{}</div>
                <div class="author-card">
                    <img src="ada.jpg" alt="Ada">
                    <p>Ada Lovelace writes extensively on analytical engines, algorithms, and scientific computing systems for international journals.</p>
                    <a href="/author/ada">View Bio</a>
                </div>
                <p>These measurements confirm that batching cuts tail latency dramatically across every workload we tested in production.</p>
            </article></main></body>"#,
            body()
        );
        let md =
            super::super::extract_html(&conclusion_after_bio, Some("https://example.com/post"))
                .unwrap()
                .markdown;
        assert!(!md.contains("View Bio"), "got:\n{md}");
        assert!(
            md.contains("batching cuts tail latency dramatically"),
            "got:\n{md}"
        );

        // P1 #5: Release tag list introduced by a colon sentence must NOT be dropped as taxonomy.
        let release_tags = format!(
            r#"<html><body><main><article>
                <h1>Downloads</h1>
                {}
                <p>Download the two supported releases:</p>
                <ul>
                    <li><a href="/repo/releases/tag/v1">Version 1</a></li>
                    <li><a href="/repo/releases/tag/v2">Version 2</a></li>
                </ul>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&release_tags, Some("https://example.com/dl"))
            .unwrap()
            .markdown;
        assert!(
            md.contains("Version 1") && md.contains("Version 2"),
            "got:\n{md}"
        );

        // P1 #6a: Section with `<h2 id="negative-feedback">` and GitHub `/blob/` code link must NOT be dropped as DocsFooter.
        let neg_feedback = format!(
            r#"<html><body><main><article>
                <h1>Control Theory</h1>
                {}
                <section>
                    <h2 id="negative-feedback">Negative feedback</h2>
                    <p>Compare the response with <a href="https://github.com/org/repo/blob/main/control.rs">the implementation</a>.</p>
                </section>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&neg_feedback, Some("https://example.com/control"))
            .unwrap()
            .markdown;
        assert!(
            md.contains("Negative feedback") && md.contains("the implementation"),
            "got:\n{md}"
        );

        // P1 #6b: Ordered list containing a `.call-to-action` link must NOT be dropped as TrailingCta.
        let cta_in_ol = format!(
            r#"<html><body><main><article>
                <h1>Troubleshooting</h1>
                {}
                <ol>
                    <li>Turn off power.</li>
                    <li><a class="call-to-action" href="/reset">Reset the device</a></li>
                </ol>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&cta_in_ol, Some("https://example.com/troubleshoot"))
            .unwrap()
            .markdown;
        assert!(
            md.contains("Turn off power") && md.contains("Reset the device"),
            "got:\n{md}"
        );

        // P2: Standalone "3 of 5 votes" must NOT be stripped as a rating summary.
        let votes = format!(
            r#"<html><body><main><article>
                <h1>Committee Decision</h1>
                {}
                <div>3 of 5 votes</div>
            </article></main></body>"#,
            body()
        );
        let md = super::super::extract_html(&votes, Some("https://example.com/vote"))
            .unwrap()
            .markdown;
        assert!(md.contains("3 of 5 votes"), "got:\n{md}");
    }

    #[test]
    fn multi_author_footer_og_site_masthead_and_stub_docs_footer_are_pruned() {
        // Multi-author "About the authors" trailing footer inside a dominant wrapper.
        let aws_style = format!(
            r#"<html><body><main><article>
                <header><h1>Scaling Distributed Builds</h1></header>
                <section class="blog-post-content">
                    <p>{}</p>
                    <h2>About the authors</h2>
                    <footer>
                        <h3>Alice Smith</h3>
                        <p>Alice is a principal engineer focused on distributed systems and cloud infrastructure across regions.</p>
                        <h3>Bob Jones</h3>
                        <p>Bob is a senior solutions architect helping teams migrate workloads cleanly.</p>
                    </footer>
                </section>
            </article></main></body>"#,
            "This paragraph explains our architecture and performance benchmarks in detail. "
                .repeat(12)
        );
        let md = super::super::extract_html(&aws_style, Some("https://aws.amazon.com/blogs/post"))
            .unwrap()
            .markdown;
        assert!(md.contains("Scaling Distributed Builds"), "got:\n{md}");
        assert!(!md.contains("About the authors"), "got:\n{md}");
        assert!(!md.contains("Alice Smith"), "got:\n{md}");

        // Site banner masthead matching `og:site_name` (`<h1><a href="/">Site Name</a></h1>`).
        let masthead = format!(
            r#"<html><head><meta property="og:site_name" content="Simon Willison's Weblog"></head><body>
                <div id="content">
                    <h1><a href="/">Simon Willison's Weblog</a></h1>
                    <h2>SQLite Tips</h2>
                    <p>{}</p>
                </div>
            </body></html>"#,
            "SQLite supports WAL mode, expression indexes, and strict tables cleanly. ".repeat(10)
        );
        let md2 =
            super::super::extract_html(&masthead, Some("https://simonwillison.net/2026/tip/"))
                .unwrap()
                .markdown;
        assert!(md2.contains("SQLite Tips"), "got:\n{md2}");
        assert!(!md2.contains("Simon Willison's Weblog"), "got:\n{md2}");

        // Short stub docs page whose only trailing content is a Feedback/Last modified footer.
        let stub = r#"<html><body><main>
            <h1>Kubeadm Generated</h1>
            <div class="feedback--container">
                <h2>Feedback</h2>
                <p>Was this page helpful?</p>
                <button>Yes</button><button>No</button>
                <p>Last modified January 10, 2026 at 12:00 PM: <a href="https://github.com/kubernetes/website/commit/abc1234">commit</a></p>
            </div>
        </main></body>"#;
        let md3 = super::super::extract_html(stub, Some("https://kubernetes.io/docs/stub/"))
            .unwrap()
            .markdown;
        assert!(md3.contains("# Kubeadm Generated"), "got:\n{md3}");
        assert!(!md3.contains("Was this page helpful"), "got:\n{md3}");
    }

    #[test]
    fn hash_anchors_and_delimiterless_ids_preserve_docs_and_non_footer_blocks() {
        let doc = Html::parse_document(
            r##"<html><body><main>
                <div id="feedbackloop">
                    <h2>Feedback Loop</h2>
                    <p>This section explains feedback loops in control theory.</p>
                </div>
                <h2 id="footer">Footer Architecture</h2>
                <div id="hash-list">
                    <a href="#a">Alpha overview</a>
                    <a href="#b">Beta overview</a>
                    <a href="#c">Gamma overview</a>
                    <a href="#d">Delta overview</a>
                    <a href="#e">Epsilon overview</a>
                </div>
            </main></body>"##,
        );
        let facts = Facts::new(doc.root_element());
        let region = Region::scan(&facts, doc.root_element());
        let hash_node = region
            .nodes
            .iter()
            .find(|n| n.element.value().attribute("id") == Some("hash-list"))
            .expect("hash-list node");
        // 10 words inside `#hash` links receive 0.7× running-text credit (7 words).
        assert_eq!(hash_node.total, 10);
        assert_eq!(hash_node.text, 7);

        let fb_el = region
            .nodes
            .iter()
            .find(|n| n.element.value().attribute("id") == Some("feedbackloop"))
            .expect("feedbackloop")
            .element;
        assert!(!element_has_footer_name(fb_el));
        assert!(!element_has_cta_name(fb_el));

        let heading_el = region
            .nodes
            .iter()
            .find(|n| {
                n.element.value().name() == "h2"
                    && n.element.value().attribute("id") == Some("footer")
            })
            .expect("h2#footer")
            .element;
        assert!(!element_has_footer_name(heading_el));

        // Claude P2: single-word `#hash` links accumulate tenths (5 * 7 = 35 -> 3 words, not 0).
        let single_word_hash = Html::parse_document(
            r##"<html><body><main><div id="single-hash">
                <a href="#a">Alpha</a>
                <a href="#b">Beta</a>
                <a href="#c">Gamma</a>
                <a href="#d">Delta</a>
                <a href="#e">Epsilon</a>
            </div></main></body>"##,
        );
        let sw_facts = Facts::new(single_word_hash.root_element());
        let sw_region = Region::scan(&sw_facts, single_word_hash.root_element());
        let sw_node = sw_region
            .nodes
            .iter()
            .find(|n| n.element.value().attribute("id") == Some("single-hash"))
            .expect("single-hash node");
        assert_eq!(sw_node.total, 5);
        assert_eq!(sw_node.text, 3);
    }

    #[test]
    fn codex_p1_11_deadline_prose_under_h1_is_preserved_and_cjk_trailing_related_is_pruned() {
        // Codex P1-11: short deadline prose sentence under `<h1>` must never be deleted.
        let deadline_page = r#"<html><head><meta name="author" content="Ada Lovelace"></head><body>
            <article>
                <h1>Notice</h1>
                <p>Applications close on July 8, 2025.</p>
                <p>Body paragraph explaining eligibility criteria and review timelines.</p>
            </article>
        </body></html>"#;
        let md = super::super::extract_html(deadline_page, Some("https://example.test/notice"))
            .unwrap()
            .markdown;
        assert!(
            md.contains("Applications close on July 8, 2025."),
            "deadline prose sentence under h1 was pruned:\n{md}"
        );

        // Unpunctuated deadline/event lines and CJK deadlines are also preserved,
        // while compact byline/publish-date metadata lines are still pruned.
        let deadline_variants = r#"<html><head><meta name="author" content="Ada Lovelace"></head><body>
            <article>
                <h1>Submission Call</h1>
                <p>Deadline: July 8, 2025</p>
                <p>Body content continues with full submission formatting instructions.</p>
            </article>
        </body></html>"#;
        let md_var =
            super::super::extract_html(deadline_variants, Some("https://example.test/call"))
                .unwrap()
                .markdown;
        assert!(md_var.contains("Deadline: July 8, 2025"), "got:\n{md_var}");

        let real_byline = r#"<html><head><meta name="author" content="Ada Lovelace"></head><body>
            <article>
                <h1>Release Announcement</h1>
                <p>By Ada Lovelace · July 8, 2025</p>
                <p>This release introduces incremental indexing and lower memory overhead.</p>
            </article>
        </body></html>"#;
        let md_byline =
            super::super::extract_html(real_byline, Some("https://example.test/release"))
                .unwrap()
                .markdown;
        assert!(
            !md_byline.contains("By Ada Lovelace"),
            "compact byline/date metadata under h1 should still prune:\n{md_byline}"
        );
        assert!(
            md_byline.contains("incremental indexing"),
            "got:\n{md_byline}"
        );

        // T2-4: CJK trailing related headings prune link lists after >= 60 words,
        // while preserving real multi-paragraph prose if it follows.
        let zh_body = "在现代分布式存储系统的架构设计中，数据一致性、故障恢复速度与尾延迟控制共同决定了服务可用性。我们在多个生产集群中验证了基于日志结构的快照复制机制，显著降低了跨机房同步带宽开销。".repeat(2);
        for heading in [
            "相关阅读",
            "延伸阅读：",
            "热门推荐",
            "関連記事",
            "おすすめ記事",
        ] {
            let cjk_page = format!(
                r#"<html><body><main><article>
                    <h1>系统架构演进</h1>
                    <p>{zh_body}</p>
                    <h2>{heading}</h2>
                    <ul>
                        <li><a href="/a">上一篇：内存管理实践</a></li>
                        <li><a href="/b">下一篇：网络协议栈调优</a></li>
                    </ul>
                </article></main></body>"#
            );
            let cjk_md =
                super::super::extract_html(&cjk_page, Some("https://example.test/zh/arch"))
                    .unwrap()
                    .markdown;
            assert!(cjk_md.contains("系统架构演进"), "got:\n{cjk_md}");
            assert!(
                !cjk_md.contains("上一篇：内存管理实践"),
                "CJK trailing related ({heading}) was not pruned:\n{cjk_md}"
            );
        }
    }
}
