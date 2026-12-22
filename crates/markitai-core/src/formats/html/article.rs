use super::Attribute;
use super::facts::{Fact, Facts};
use scraper::{ElementRef, Html, Node};

fn token(element: ElementRef<'_>, attribute: &str, expected: &str) -> bool {
    any_token(element, attribute, &[expected])
}

/// Whether a word of the attribute is one of `expected`, in any case, reading
/// the attribute once.
fn any_token(element: ElementRef<'_>, attribute: &str, expected: &[&str]) -> bool {
    element.value().attribute(attribute).is_some_and(|value| {
        value.split_ascii_whitespace().any(|part| {
            expected
                .iter()
                .any(|expected| part.eq_ignore_ascii_case(expected))
        })
    })
}

/// Whether a class word or the id is one of `names`. The attributes are read
/// once per element, not once per name: the lists are long and every element
/// of a page is asked several times.
fn named(element: ElementRef<'_>, names: &[&str]) -> bool {
    let value = element.value();
    if value.attrs.is_empty() {
        return false;
    }
    let mut class = None;
    let mut id = None;
    for (key, val) in &value.attrs {
        if key.prefix.is_none() && key.ns.is_empty() {
            match &*key.local {
                "class" if class.is_none() => class = Some(&**val),
                "id" if id.is_none() => id = Some(&**val),
                _ => {}
            }
        }
    }
    class
        .into_iter()
        .flat_map(str::split_ascii_whitespace)
        .chain(id)
        .any(|word| names.iter().any(|name| word.eq_ignore_ascii_case(name)))
}

pub(super) fn note(facts: &Facts, element: ElementRef<'_>) -> bool {
    facts.remember(element, Fact::Note, || {
        if element.value().attrs.is_empty() {
            return false;
        }
        if super::note_context(facts, element) {
            return true;
        }
        let mut role = None;
        let mut class = None;
        let mut id = None;
        for (key, val) in &element.value().attrs {
            if key.prefix.is_none() && key.ns.is_empty() {
                match &*key.local {
                    "role" if role.is_none() => role = Some(&**val),
                    "class" if class.is_none() => class = Some(&**val),
                    "id" if id.is_none() => id = Some(&**val),
                    _ => {}
                }
            }
        }
        role.is_some_and(|r| {
            r.split_ascii_whitespace().any(|part| {
                [
                    "doc-footnote",
                    "doc-endnote",
                    "doc-endnotes",
                    "doc-bibliography",
                ]
                .iter()
                .any(|expected| part.eq_ignore_ascii_case(expected))
            })
        }) || class
            .into_iter()
            .flat_map(str::split_ascii_whitespace)
            .chain(id)
            .any(|word| {
                [
                    "footnotes",
                    "endnotes",
                    "sidenote",
                    "sidenotes",
                    "footnote-content",
                    "footnoteContent",
                ]
                .iter()
                .any(|name| word.eq_ignore_ascii_case(name))
            })
    })
}

fn ancillary(facts: &Facts, element: ElementRef<'_>) -> bool {
    if element.value().name() == "aside" || note(facts, element) {
        return true;
    }
    if !matches!(element.value().name(), "div" | "section" | "ul" | "ol") {
        return false;
    }
    first_heading(element).is_some_and(|heading| {
        let mut length = 0usize;
        let label = heading.text().try_fold(String::new(), |mut label, part| {
            length = length.saturating_add(part.len());
            if length > 64 {
                return None;
            }
            label.push_str(part);
            Some(label)
        });
        label.is_some_and(|label| {
            let label = label.trim();
            label.eq_ignore_ascii_case("footnotes") || label.eq_ignore_ascii_case("endnotes")
        })
    })
}

pub(super) fn heading(element: ElementRef<'_>) -> bool {
    matches!(
        element.value().name(),
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
    )
}

pub(super) fn first_heading(mut element: ElementRef<'_>) -> Option<ElementRef<'_>> {
    // A heading may be wrapped for layout (including React/CSS-in-JS nested
    // spacers), but arbitrary descendant headings do not label their outer page.
    for _ in 0..6 {
        if heading(element) {
            return Some(element);
        }
        if !matches!(element.value().name(), "div" | "section" | "aside") {
            return None;
        }
        let mut first = None;
        for child in element.children() {
            match child.value() {
                Node::Text(text) if !text.trim().is_empty() => return None,
                Node::Element(_) => {
                    let child = ElementRef::wrap(child)?;
                    if super::is_hidden(child) {
                        continue;
                    }
                    first = Some(child);
                    break;
                }
                _ => {}
            }
        }
        element = first?;
    }
    heading(element).then_some(element)
}

fn related_heading(element: ElementRef<'_>) -> bool {
    let Some(heading) = first_heading(element) else {
        return false;
    };
    let mut label = String::new();
    for part in heading.text() {
        if label.len().saturating_add(part.len()) > 100 {
            return false;
        }
        label.push_str(part);
    }
    let label = label.split_whitespace().collect::<Vec<_>>().join(" ");
    [
        "related stories",
        "related posts",
        "related articles",
        "recommended stories",
        "recommended posts",
        "read next",
    ]
    .iter()
    .any(|expected| label.eq_ignore_ascii_case(expected))
}

fn card(element: ElementRef<'_>) -> bool {
    let name = element.value().name();
    let marked = named(
        element,
        &[
            "card",
            "o-card",
            "story-card",
            "post-card",
            "recommendation-card",
        ],
    );
    if !marked && !matches!(name, "article" | "a") {
        return false;
    }
    let mut stack = vec![(element, 0)];
    let mut linked = false;
    let mut title_or_image = false;
    while let Some((node, depth)) = stack.pop() {
        if depth > 5 {
            return false;
        }
        if super::is_hidden(node) {
            continue;
        }
        let tag = node.value().name();
        if !marked && matches!(tag, "p" | "pre" | "table" | "blockquote") {
            return false;
        }
        linked |= tag == "a" && outward(node);
        title_or_image |= heading(node) || tag == "img";
        stack.extend(node.child_elements().map(|child| (child, depth + 1)));
    }
    linked && title_or_image
}

fn related_cards(facts: &Facts, element: ElementRef<'_>) -> bool {
    if !related_heading(element) {
        return false;
    }
    let mut count = 0;
    let mut stack = vec![(element, 0)];
    while let Some((node, depth)) = stack.pop() {
        if depth > 6 {
            return false;
        }
        if super::is_hidden(node) || heading(node) {
            continue;
        }
        if node != element && card(node) {
            count += 1;
            continue;
        }
        if matches!(node.value().name(), "p" | "pre" | "table" | "blockquote") || note(facts, node)
        {
            return false;
        }
        // Unlabelled prose beside cards belongs to the article, not a widget.
        if node
            .children()
            .any(|child| matches!(child.value(), Node::Text(text) if !text.trim().is_empty()))
        {
            return false;
        }
        stack.extend(node.child_elements().map(|child| (child, depth + 1)));
    }
    count >= 2
}

/// Whether a page's framework classes hide an element as defuddle reads them:
/// `hidden` or `invisible`, also behind a variant (`md:hidden`, a site's own
/// `not-machine:hidden`), Bulma's `is-hidden`, Bootstrap's `d-none` or a
/// CSS-module `isHidden-…` name or a BEM `hidden` modifier
/// (`feedback--response__hidden`, `menu--hidden`; not `visually--hidden` or
/// `overflow--hidden`), unless a responsive class shows it again
/// (`hidden md:block`, `d-none d-lg-flex`). Arbitrary variants
/// (`[&_.x]:hidden`) target other elements. Fragments (books, email) come
/// without the site's style sheet, so this is full-page chrome only.
fn hidden_class(element: ElementRef<'_>) -> bool {
    let Some(classes) = element.value().attribute("class") else {
        return false;
    };
    if classes.len() < 6
        || (!contains_ascii_ci(classes, b"hidden")
            && !contains_ascii_ci(classes, b"invisible")
            && !contains_ascii_ci(classes, b"d-none"))
    {
        return false;
    }
    let mut hidden = false;
    for class in classes.split_ascii_whitespace() {
        // Bootstrap shows a `d-none` element again at a breakpoint (`d-md-block`).
        if let Some(utility) = class.strip_prefix("d-")
            && let Some((breakpoint, shown)) = utility.split_once('-')
            && matches!(breakpoint, "sm" | "md" | "lg" | "xl" | "xxl")
            && shown != "none"
        {
            return false;
        }
        if let Some((variant, utility)) = class.split_once(':')
            && (matches!(variant, "sm" | "md" | "lg" | "xl" | "2xl")
                || ((variant.starts_with("min-[") || variant.starts_with("max-["))
                    && variant.ends_with(']')))
            && ["block", "flex", "grid", "inline", "table", "contents"]
                .iter()
                .any(|shown| utility.starts_with(shown))
        {
            return false;
        }
        if class.contains('[') {
            continue;
        }
        let bare = class.rsplit(':').next().unwrap_or(class);
        let module = bare
            .strip_prefix("is")
            .map(|rest| rest.strip_prefix(['-', '_']).unwrap_or(rest))
            .and_then(|rest| {
                rest.strip_prefix("Hidden")
                    .or_else(|| rest.strip_prefix("hidden"))
            })
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(['-', '_']));
        let modifier = ["--hidden", "__hidden"].iter().any(|suffix| {
            bare.strip_suffix(suffix).is_some_and(|block| {
                let block = block.to_ascii_lowercase();
                !block.is_empty()
                    && !["visually", "overflow", "overflow-x", "overflow-y", "sr"]
                        .iter()
                        .any(|kind| block.ends_with(kind))
            })
        });
        hidden |= matches!(bare, "hidden" | "invisible" | "d-none") || module || modifier;
    }
    hidden
}

/// Whether a link leads to a site's feed: an RSS or Atom document or the
/// page that offers it (`/feed`, `/feed.xml`, `/rss`, `/atom.xml`,
/// `/index.xml`, `/feed.html`, a `.rss` or `.atom` file, a `feeds.` host, or
/// a `type` that names RSS or Atom).
pub(super) fn feed_link(link: ElementRef<'_>) -> bool {
    if link.value().attribute("type").is_some_and(|kind| {
        let kind = kind.to_ascii_lowercase();
        kind.contains("rss") || kind.contains("atom")
    }) {
        return true;
    }
    let Some(href) = link.value().attribute("href") else {
        return false;
    };
    let href = href.trim().to_ascii_lowercase();
    let without_scheme = href
        .split_once("://")
        .map_or(href.as_str(), |(_, rest)| rest);
    let (host, path) = if href.contains("://") {
        without_scheme
            .split_once('/')
            .map_or((without_scheme, ""), |(host, path)| (host, path))
    } else {
        ("", without_scheme)
    };
    let path = path.split(['?', '#']).next().unwrap_or("");
    let last = path.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let (stem, extension) = last.split_once('.').unwrap_or((last, ""));
    host.starts_with("feeds.")
        || matches!(extension, "rss" | "atom")
        || (matches!(stem, "feed" | "feeds" | "rss" | "atom" | "index")
            && matches!(extension, "" | "xml" | "html")
            && (stem != "index" || extension == "xml"))
}

/// A link to the site's feed that shows only a picture (an RSS icon).
fn feed_icon(element: ElementRef<'_>) -> bool {
    element.value().name() == "a"
        && (element.value().attribute("href").is_some()
            || element.value().attribute("type").is_some())
        && super::count_element_words_capped(element, 1) == 0
        && feed_link(element)
}

/// The most words a poll's prompt has ("Was this page helpful?").
const MAX_PROMPT: usize = 12;

/// A poll: a block of two or more buttons (`Yes`, `No`, a row of stars) as
/// children or grandchildren and only a short prompt and a heading besides,
/// without a link, a picture or kept content. Its buttons are not written,
/// and the question alone asks for nothing.
fn poll(facts: &Facts, element: ElementRef<'_>) -> bool {
    let button =
        |node: ElementRef<'_>| node.value().name() == "button" || token(node, "role", "button");
    let mut buttons = 0usize;
    'outer: for child in element.child_elements() {
        if button(child) {
            buttons += 1;
            continue;
        }
        let cn = child.value().name();
        if matches!(
            cn,
            "a" | "img"
                | "picture"
                | "svg"
                | "video"
                | "audio"
                | "iframe"
                | "pre"
                | "code"
                | "table"
                | "math"
                | "ul"
                | "ol"
                | "blockquote"
                | "figure"
        ) && !facts.hidden(child)
            && !hidden_class(child)
        {
            return false;
        }
        if button(child) {
            buttons += 1;
            if buttons >= 2 {
                break;
            }
            continue;
        }
        for grand in child.child_elements() {
            if button(grand) {
                buttons += 1;
                if buttons >= 2 {
                    break 'outer;
                }
            }
        }
    }
    if buttons < 2 {
        return false;
    }
    let mut words = 0;
    let mut stack: Vec<_> = element.children().collect();
    while let Some(node) = stack.pop() {
        match node.value() {
            Node::Text(text) => {
                words += super::count_words(text);
                if words > MAX_PROMPT {
                    return false;
                }
            }
            Node::Element(value) => {
                let Some(child) = ElementRef::wrap(node) else {
                    continue;
                };
                if button(child) || facts.hidden(child) || hidden_class(child) {
                    continue;
                }
                if matches!(
                    value.name(),
                    "a" | "img"
                        | "picture"
                        | "svg"
                        | "video"
                        | "audio"
                        | "iframe"
                        | "pre"
                        | "code"
                        | "table"
                        | "math"
                        | "ul"
                        | "ol"
                        | "blockquote"
                        | "figure"
                ) {
                    return false;
                }
                stack.extend(child.children());
            }
            _ => {}
        }
    }
    true
}

/// Math keeps its hidden accessible copies (MathML beside a rendering).
fn contains_math(element: ElementRef<'_>) -> bool {
    element
        .descendants()
        .filter_map(ElementRef::wrap)
        .any(|node| {
            node.value().name() == "math"
                || node.value().attribute("data-mathml").is_some()
                || token(node, "class", "katex-mathml")
        })
}

/// Full-page chrome only. Fragment conversion must leave this policy disabled:
/// the same table of contents can be essential text in a book or email.
pub(super) fn excluded(facts: &Facts, element: ElementRef<'_>) -> bool {
    facts.remember(element, Fact::Excluded, || chrome(facts, element))
}

/// The interface text GitHub's issue viewer (Primer) writes among the
/// discussion: tooltips, the signed-out banner ("Sign up for free to join this
/// conversation on GitHub. Already have an account? Sign in to comment"), the
/// links that send a signed-out reader to sign in (`New issue`) and the labels
/// of buttons that are not drawn (`Copy link`, `Issue body actions`,
/// `Reactions are currently unavailable`). The state, labels, opener and date
/// around them are content and stay.
fn github_chrome(
    element: ElementRef<'_>,
    class_attr: Option<&str>,
    href_attr: Option<&str>,
) -> bool {
    const LABELS: [&str; 3] = [
        "Copy link",
        "Issue body actions",
        "Reactions are currently unavailable",
    ];
    // CSS-module class names end in a hash that changes with the build.
    if class_attr.is_some_and(|classes| {
        classes.len() >= 21
            && memchr::memchr(b'-', classes.as_bytes()).is_some()
            && (classes.contains("SignedOutBanner-module__signedOutBanner")
                || classes.contains("prc-TooltipV2-Tooltip"))
            && classes.split_ascii_whitespace().any(|class| {
                class.starts_with("SignedOutBanner-module__signedOutBanner")
                    || class.starts_with("prc-TooltipV2-Tooltip")
            })
    }) {
        return true;
    }
    let in_viewer = || {
        element
            .ancestors()
            .filter_map(ElementRef::wrap)
            .any(|ancestor| {
                ancestor.value().attribute("data-testid") == Some("issue-viewer-container")
            })
    };
    // A link that asks a signed-out reader to sign in (`New issue`, `Sign in
    // to comment`).
    if element.value().name() == "a"
        && href_attr.is_some_and(|href| {
            ["/login?return_to=", "/signup?return_to="]
                .iter()
                .any(|path| href.contains(path))
        })
    {
        return in_viewer();
    }
    let mut children = element.children();
    let (Some(only), None) = (children.next(), children.next()) else {
        return false;
    };
    let Node::Text(text) = only.value() else {
        return false;
    };
    let trimmed = text.trim();
    matches!(trimmed.as_bytes().first(), Some(b'C' | b'I' | b'R'))
        && LABELS.contains(&trimmed)
        && in_viewer()
}

/// A `header` that is the page's banner, not the head of an article: its
/// nearest sectioning ancestor is the body (or it says `role="banner"`), and
/// no heading in it has text outside a link (a site's name linked to its home
/// page is a logo; a page title written in the banner stays with it).
fn banner(header: ElementRef<'_>) -> bool {
    let page = token(header, "role", "banner")
        || header
            .ancestors()
            .filter_map(ElementRef::wrap)
            .find(|ancestor| {
                matches!(
                    ancestor.value().name(),
                    "article"
                        | "section"
                        | "aside"
                        | "nav"
                        | "main"
                        | "figure"
                        | "blockquote"
                        | "body"
                ) || token(*ancestor, "role", "main")
            })
            .is_some_and(|ancestor| ancestor.value().name() == "body");
    page && !header
        .descendants()
        .filter_map(ElementRef::wrap)
        .filter(|element| heading(*element))
        .any(|heading| unlinked_text(heading))
}

/// Whether an element has text of its own outside links.
fn unlinked_text(element: ElementRef<'_>) -> bool {
    element.children().any(|child| match child.value() {
        Node::Text(text) => !text.trim().is_empty(),
        Node::Element(value) if value.name() != "a" => {
            ElementRef::wrap(child).is_some_and(unlinked_text)
        }
        _ => false,
    })
}

/// Screen-reader link annotations like `(opens in a new tab)` or `external link`
/// inside an `<a>` tag.
fn link_annotation(element: ElementRef<'_>, is_sr: bool) -> bool {
    if !is_sr
        || !element
            .ancestors()
            .filter_map(ElementRef::wrap)
            .any(|ancestor| ancestor.value().name() == "a")
    {
        return false;
    }
    let raw: String = element.text().collect();
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| {
            matches!(c, '(' | ')' | '[' | ']' | ',' | '.' | '-' | '–' | '—' | ':')
        })
        .trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    let norm: String = trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "opens in new tab"
            | "opens in a new tab"
            | "link opens in new tab"
            | "link opens in a new tab"
            | "opens in new window"
            | "opens in a new window"
            | "link opens in new window"
            | "link opens in a new window"
            | "new tab"
            | "new window"
            | "external"
            | "external link"
            | "external site"
            | "external website"
    )
}

/// Decorative ballot-box screen-reader glyph (e.g. `<span class="sr-only">▢</span>`
/// inside a `<label>` paired with a custom `<input type="checkbox">`). Restricted
/// strictly to checkbox box glyphs adjacent to a checkbox control so meaningful
/// screen-reader symbols (`−`, `±`, `✓`, currency signs) are never removed.
fn decorative_sr_symbol(element: ElementRef<'_>, is_sr: bool) -> bool {
    if !is_sr {
        return false;
    }
    let mut ch_opt: Option<char> = None;
    for chunk in element.text() {
        for ch in chunk.chars() {
            if ch.is_whitespace() {
                continue;
            }
            if ch_opt.is_some() || !matches!(ch, '▢' | '☐' | '☑' | '☒') {
                return false;
            }
            ch_opt = Some(ch);
        }
    }
    if ch_opt.is_none() {
        return false;
    }
    element
        .ancestors()
        .skip(1)
        .take(3)
        .filter_map(ElementRef::wrap)
        .any(|anc| {
            anc.child_elements().any(|child| {
                child.value().name() == "input"
                    && child
                        .value()
                        .attribute("type")
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("checkbox"))
            })
        })
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &[u8]) -> bool {
    let bytes = haystack.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() {
        return false;
    }
    let first_lo = needle[0].to_ascii_lowercase();
    let first_hi = needle[0].to_ascii_uppercase();
    let limit = bytes.len() - needle.len() + 1;
    let mut i = 0;
    while i < limit {
        let next = if first_lo == first_hi {
            memchr::memchr(first_lo, &bytes[i..limit])
        } else {
            memchr::memchr2(first_lo, first_hi, &bytes[i..limit])
        };
        let Some(rel) = next else {
            return false;
        };
        let pos = i + rel;
        if bytes[pos..pos + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
        i = pos + 1;
    }
    false
}

#[inline]
fn contains_word_ci(lower: &str, word: &str) -> bool {
    let bytes = lower.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = lower[start..].find(word) {
        let abs = start + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = abs + wlen >= bytes.len() || !bytes[abs + wlen].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Short standalone affiliate/commission disclosure block
/// (e.g. "When you purchase through links in our articles, we may earn a small commission.").
fn affiliate_disclosure(element: ElementRef<'_>) -> bool {
    let tag = element.value().name();
    if !matches!(tag, "p" | "div" | "aside") {
        return false;
    }
    // Reject structural wrapper containers immediately before touching text.
    if element.child_elements().any(|child| {
        matches!(
            child.value().name(),
            "p" | "div"
                | "h1"
                | "h2"
                | "h3"
                | "h4"
                | "h5"
                | "h6"
                | "ul"
                | "ol"
                | "table"
                | "pre"
                | "code"
                | "blockquote"
                | "img"
                | "picture"
                | "video"
                | "figure"
                | "article"
                | "section"
                | "math"
        )
    }) {
        return false;
    }
    // Single-pass zero-allocation prefilter: check length <= 420 bytes and
    // look for leading bytes of "commission", "affiliate", or "qualifying".
    let mut len = 0usize;
    let mut candidate = false;
    for chunk in element.text() {
        len = len.saturating_add(chunk.len());
        if len > 420 {
            return false;
        }
        if !candidate {
            candidate = contains_ascii_ci(chunk, b"commission")
                || contains_ascii_ci(chunk, b"affiliate")
                || contains_ascii_ci(chunk, b"qualifying");
        }
    }
    if !candidate || len < 24 {
        return false;
    }
    let mut buf = String::with_capacity(len);
    for chunk in element.text() {
        buf.push_str(chunk);
    }
    let word_count = super::count_words(&buf);
    if !(6..=48).contains(&word_count) {
        return false;
    }
    let lower = buf.to_ascii_lowercase();
    let matched = lower.contains("we may earn a small commission")
        || lower.contains("may earn a small commission")
        || lower.contains("we may earn a commission")
        || lower.contains("may earn a commission")
        || lower.contains("we earn a small commission")
        || lower.contains("earn an affiliate commission")
        || lower.contains("receive a small commission")
        || lower.contains("earn from qualifying purchases")
        || (lower.contains("affiliate link")
            && (contains_word_ci(&lower, "commission")
                || lower.contains("no extra cost")
                || lower.contains("we earn")
                || lower.contains("may earn")));
    if !matched {
        return false;
    }
    !element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "p" | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "ul"
                    | "ol"
                    | "table"
                    | "pre"
                    | "code"
                    | "blockquote"
                    | "img"
                    | "picture"
                    | "video"
                    | "figure"
                    | "article"
                    | "section"
                    | "math"
            )
        })
}

/// Standalone print/pin/share utility action link (e.g. "Print Recipe", "Pin Recipe").
/// Checks actual host/path (never query values) and requires standalone placement so
/// inline prose links labeled "Print" or "Share" are never stripped.
fn utility_action_link(element: ElementRef<'_>, href_attr: Option<&str>) -> bool {
    let Some(href) = href_attr.map(str::trim) else {
        return false;
    };
    let without_query = href.split(['?', '#']).next().unwrap_or("");
    let without_scheme = without_query
        .split_once("://")
        .map_or(without_query, |(_, rest)| rest);
    let is_action_url = contains_ascii_ci(without_query, b"/wprm_print/") || {
        let trimmed = without_scheme
            .strip_prefix("www.")
            .or_else(|| without_scheme.strip_prefix("WWW."))
            .unwrap_or(without_scheme);
        let starts = |prefix: &[u8]| {
            trimmed.len() >= prefix.len()
                && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix)
        };
        starts(b"pinterest.com/pin/create")
            || starts(b"facebook.com/sharer")
            || starts(b"twitter.com/intent/tweet")
            || starts(b"linkedin.com/sharearticle")
    };
    if !is_action_url {
        return false;
    }
    if element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "img" | "picture" | "h1" | "h2" | "h3" | "p"
            )
        })
    {
        return false;
    }
    // Require standalone placement: never strip an inline link embedded in a sentence.
    if let Some(parent) = element.parent().and_then(ElementRef::wrap)
        && matches!(
            parent.value().name(),
            "p" | "li" | "td" | "th" | "blockquote" | "dd" | "figcaption"
        )
        && parent
            .children()
            .any(|c| matches!(c.value(), Node::Text(t) if t.chars().any(char::is_alphanumeric)))
    {
        return false;
    }
    let mut buf = [0u8; 24];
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
                return false;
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
    }
    let norm = std::str::from_utf8(&buf[..len]).unwrap_or_default();
    matches!(
        norm,
        "print" | "print recipe" | "pin" | "pin recipe" | "pin it" | "share" | "tweet"
    )
}

/// Print-only inline QR code widget (`data:image/...` QR image inside an explicit
/// print/recipe QR widget with zero surrounding prose). Never removes ordinary
/// linked QR images such as event tickets (`<img src="/tickets/entry.png">`).
fn print_qr_widget(
    element: ElementRef<'_>,
    class_attr: Option<&str>,
    id_attr: Option<&str>,
) -> bool {
    if !matches!(element.value().name(), "span" | "div" | "a") {
        return false;
    }
    let has_qr_widget_name = class_attr.into_iter().chain(id_attr).any(|v| {
        contains_ascii_ci(v, b"wprm-qr-code")
            || ((contains_ascii_ci(v, b"qr-code") || contains_ascii_ci(v, b"qrcode"))
                && (contains_ascii_ci(v, b"print") || contains_ascii_ci(v, b"recipe")))
    });
    if !has_qr_widget_name || super::count_element_words_capped(element, 1) > 0 {
        return false;
    }
    let mut saw_data_qr_img = false;
    for node in element.descendants().skip(1).filter_map(ElementRef::wrap) {
        match node.value().name() {
            "img" => {
                let src = node.value().attribute("src").unwrap_or_default();
                if src.len() >= 11 && src.as_bytes()[..11].eq_ignore_ascii_case(b"data:image/") {
                    saw_data_qr_img = true;
                } else {
                    return false;
                }
            }
            "a" | "span" | "div" | "picture" | "source" => {}
            _ => return false,
        }
    }
    saw_data_qr_img
}

/// Skip-to-content or back-to-top utility anchor (`<a href="#main-content">Skip to main content</a>`).
fn skip_link(element: ElementRef<'_>, href_attr: Option<&str>) -> bool {
    let Some(href) = href_attr.map(str::trim) else {
        return false;
    };
    if !href.starts_with('#') {
        return false;
    }
    let is_skip_target = [
        "#top",
        "#content",
        "#main",
        "#main-content",
        "#site-content",
        "#page-header",
        "#skip-to-content",
        "#primary",
        "#recipe",
        "#commentform",
        "#respond",
        "#comments",
    ]
    .iter()
    .any(|target| href.eq_ignore_ascii_case(target))
        || (href.len() >= 22
            && href.as_bytes()[..22].eq_ignore_ascii_case(b"#wprm-recipe-container"));
    if !is_skip_target {
        return false;
    }
    let mut buf = [0u8; 48];
    let mut len = 0usize;
    let mut need_space = false;
    let mut word_count = 0usize;
    for chunk in element.text() {
        for &b in chunk.as_bytes() {
            if b.is_ascii_whitespace() {
                if len > 0 {
                    need_space = true;
                }
                continue;
            }
            if !b.is_ascii() {
                return false;
            }
            if len == 0 {
                word_count = 1;
            } else if need_space {
                word_count += 1;
                if word_count > 6 || len >= buf.len() {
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
    }
    if len == 0 {
        return false;
    }
    let text = std::str::from_utf8(&buf[..len]).unwrap_or_default();
    text.starts_with("skip to ")
        || text.starts_with("jump to ")
        || matches!(
            text,
            "back to top"
                | "return to top"
                | "go to top"
                | "top"
                | "scroll to top"
                | "leave a review"
                | "leave a comment"
                | "leave a reply"
        )
}

/// Whether `element` contains any document-body block that should never be
/// stripped as a breadcrumb/pagination/boilerplate leaf.
fn has_body_block(element: ElementRef<'_>) -> bool {
    element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "h1" | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "p"
                    | "table"
                    | "pre"
                    | "blockquote"
                    | "article"
                    | "img"
                    | "picture"
                    | "video"
                    | "figure"
                    | "math"
            )
        })
}

/// Like `has_body_block` but allows a short label heading (`<h2>Related topics</h2>`)
/// inside a pure topic-tag link list container.
fn has_body_block_except_heading(element: ElementRef<'_>) -> bool {
    element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "p" | "table"
                    | "pre"
                    | "blockquote"
                    | "article"
                    | "img"
                    | "picture"
                    | "video"
                    | "figure"
                    | "math"
            )
        })
}

/// Breadcrumb navigation bar (`<ads-breadcrumbs>`, Schema.org `BreadcrumbList`,
/// `[aria-label*="breadcrumb"]`, or `.breadcrumb`/`.breadcrumbs` list without body blocks).
fn breadcrumb_bar(element: ElementRef<'_>) -> bool {
    let tag = element.value().name();
    if tag == "ads-breadcrumbs" {
        return !has_body_block(element) && words(element) <= 40;
    }
    if !matches!(tag, "nav" | "div" | "ol" | "ul" | "section") {
        return false;
    }
    let is_schema = element
        .value()
        .attribute("itemtype")
        .is_some_and(|v| v.to_ascii_lowercase().ends_with("breadcrumblist"));
    let is_aria = element
        .value()
        .attribute("aria-label")
        .is_some_and(|v| v.to_ascii_lowercase().contains("breadcrumb"));
    let is_named = element
        .value()
        .attribute("class")
        .into_iter()
        .flat_map(str::split_ascii_whitespace)
        .chain(element.value().attribute("id"))
        .any(|w| w.eq_ignore_ascii_case("breadcrumb") || w.eq_ignore_ascii_case("breadcrumbs"));
    if !(is_schema || is_aria || is_named) {
        return false;
    }
    !has_body_block(element)
        && words(element) <= 40
        && element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| node.value().name() == "a")
}

/// Pagination strip (`.pagination`, `.pager`, `[aria-label*="pagination"]`) without body blocks.
fn pagination_bar(element: ElementRef<'_>) -> bool {
    if !matches!(
        element.value().name(),
        "nav" | "div" | "section" | "ul" | "ol"
    ) {
        return false;
    }
    let is_aria = element
        .value()
        .attribute("aria-label")
        .is_some_and(|v| v.to_ascii_lowercase().contains("pagination"));
    let is_named = element
        .value()
        .attribute("class")
        .into_iter()
        .flat_map(str::split_ascii_whitespace)
        .chain(element.value().attribute("id"))
        .any(|w| {
            [
                "pagination",
                "pager",
                "page-navigation",
                "post-navigation",
                "posts-navigation",
                "nav-links",
            ]
            .iter()
            .any(|name| w.eq_ignore_ascii_case(name))
        });
    if !(is_aria || is_named) {
        return false;
    }
    !has_body_block(element)
        && words(element) <= 40
        && element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| node.value().name() == "a")
}

/// Pure UI boilerplate leaf (adapted from Defuddle's `content-patterns.ts`):
/// standalone "Loading...", "Leave a reply", "Copy link", or bare social counter ("42 Likes").
fn boilerplate_ui_leaf(element: ElementRef<'_>) -> bool {
    let tag = element.value().name();
    if !matches!(tag, "p" | "div" | "span") {
        return false;
    }
    // Reject structural container `<div>`s immediately before touching text.
    if tag == "div"
        && element.child_elements().any(|child| {
            matches!(
                child.value().name(),
                "div"
                    | "p"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "ul"
                    | "ol"
                    | "table"
                    | "pre"
                    | "code"
                    | "blockquote"
                    | "img"
                    | "picture"
                    | "video"
                    | "figure"
                    | "article"
                    | "section"
                    | "math"
                    | "a"
            )
        })
    {
        return false;
    }
    // Zero-allocation fast path: normalize trimmed text directly into a stack
    // buffer with a pure ASCII byte loop, rejecting on the first 1-2 characters
    // if they cannot open any known UI boilerplate phrase or social counter.
    let mut buf = [0u8; 256];
    let mut len = 0usize;
    let mut need_space = false;
    for chunk in element.text() {
        if chunk.is_ascii() {
            for &raw_b in chunk.as_bytes() {
                if raw_b.is_ascii_whitespace() {
                    if len > 0 {
                        need_space = true;
                    }
                    continue;
                }
                let b = raw_b.to_ascii_lowercase();
                if len == 0 {
                    if !matches!(
                        b,
                        b'0'..=b'9' | b',' | b'a' | b'c' | b'l' | b'o' | b'p' | b'r' | b's' | b't'
                    ) {
                        return false;
                    }
                } else {
                    if need_space {
                        if len + 1 > 220 {
                            return false;
                        }
                        buf[len] = b' ';
                        len += 1;
                        need_space = false;
                    }
                    if len == 1 {
                        // Reject the vast majority of English prose openings after 2 bytes.
                        let ok2 = matches!(
                            (buf[0], b),
                            (b'0'..=b'9' | b',', _)
                                | (b'a', b' ' | b'f' | b'u')
                                | (b'c', b'o')
                                | (b'l', b'e' | b'i' | b'o')
                                | (b'o', b'r')
                                | (b'p', b'i')
                                | (b'r', b'e')
                                | (b's', b'h' | b'i')
                                | (b't', b'h')
                        );
                        if !ok2 {
                            return false;
                        }
                    } else if len == 2
                        && buf[0] == b't'
                        && buf[1] == b'h'
                        && !matches!(b, b'a' | b'i')
                    {
                        // Reject `"the ..."` immediately on byte 3.
                        return false;
                    }
                }
                if len + 1 > 220 {
                    return false;
                }
                buf[len] = b;
                len += 1;
            }
            continue;
        }
        for ch in chunk.chars() {
            if ch.is_whitespace() {
                if len > 0 {
                    need_space = true;
                }
                continue;
            }
            if len == 0 {
                let valid_first = matches!(
                    ch,
                    '0'..='9'
                        | ','
                        | 'a'
                        | 'A'
                        | 'c'
                        | 'C'
                        | 'l'
                        | 'L'
                        | 'o'
                        | 'O'
                        | 'p'
                        | 'P'
                        | 'r'
                        | 'R'
                        | 's'
                        | 'S'
                        | 't'
                        | 'T'
                        | '©'
                );
                if !valid_first {
                    return false;
                }
            } else if need_space {
                if len + 1 > 220 {
                    return false;
                }
                buf[len] = b' ';
                len += 1;
                need_space = false;
            }
            if ch.is_ascii() {
                if len + 1 > 220 {
                    return false;
                }
                buf[len] = (ch as u8).to_ascii_lowercase();
                len += 1;
            } else {
                let mut enc = [0u8; 4];
                let s = ch.encode_utf8(&mut enc);
                if len + s.len() > 220 {
                    return false;
                }
                buf[len..len + s.len()].copy_from_slice(s.as_bytes());
                len += s.len();
            }
        }
    }
    if len == 0 {
        return false;
    }
    // SAFETY: `buf[..len]` was written exclusively from ASCII bytes and `char::encode_utf8`.
    let norm = std::str::from_utf8(&buf[..len]).unwrap_or_default();
    let matched = if matches!(
        norm,
        "loading..."
            | "loading…"
            | "leave a comment"
            | "leave a reply"
            | "share this article"
            | "share this post"
            | "copy link"
            | "copied!"
            | "copied to clipboard"
            | "sign in to comment"
            | "log in to comment"
            | "listen to this article"
            | "listen to this story"
            | "audio version"
            | "read our comment policy"
            | "pinned"
    ) {
        true
    } else {
        let word_count = norm.split(' ').count();
        if word_count <= 32
            && (norm.starts_with("this article originally appeared in ")
                || norm.starts_with("this story originally appeared in ")
                || norm.starts_with("this piece originally appeared in ")
                || norm.starts_with("a version of this article appeared in ")
                || norm.starts_with("a version of this story appeared in ")
                || norm.starts_with("originally published in ")
                || norm.starts_with("originally published on ")
                || norm.starts_with("originally appeared in ")
                || norm.starts_with("originally appeared on ")
                || norm.starts_with("thank you for being part of our community")
                || norm.starts_with("thank you for joining our community")
                || (norm.starts_with("affiliate links")
                    && (norm.contains("earn") || norm.contains("commission")))
                || (word_count <= 16
                    && (norm.starts_with("© ")
                        || norm.starts_with("©20")
                        || norm.starts_with("copyright ©")
                        || norm.starts_with("copyright 20")
                        || norm.starts_with("copyright 19"))))
        {
            true
        } else if len <= 64 {
            // Pure social engagement counter: `<digits> likes|comments|shares|retweets|reposts|restacks`.
            let mut parts = norm.split(' ');
            matches!(
                (parts.next(), parts.next(), parts.next()),
                (Some(num), Some(unit), None)
                    if !num.is_empty()
                        && num.bytes().all(|b| b.is_ascii_digit() || b == b',')
                        && matches!(
                            unit,
                            "like"
                                | "likes"
                                | "comment"
                                | "comments"
                                | "share"
                                | "shares"
                                | "retweet"
                                | "retweets"
                                | "repost"
                                | "reposts"
                                | "restack"
                                | "restacks"
                        )
            )
        } else {
            false
        }
    };
    if !matched {
        return false;
    }
    !element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "a" | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "p"
                    | "ul"
                    | "ol"
                    | "table"
                    | "pre"
                    | "code"
                    | "blockquote"
                    | "img"
                    | "picture"
                    | "video"
                    | "figure"
                    | "article"
                    | "section"
                    | "math"
            )
        })
}

fn chrome(facts: &Facts, element: ElementRef<'_>) -> bool {
    let value = element.value();
    let tag_name = value.name();
    let has_attrs = !value.attrs.is_empty();
    if has_attrs {
        if hidden_class(element) && !contains_math(element) {
            return true;
        }
        let is_sr = super::screen_reader_label(element);
        // Visually-hidden landmark subheadings (e.g. GitHub's `<h2 class="prc-src-InternalVisuallyHidden-...">Repository navigation</h2>`,
        // `<h2 class="sr-only">Footer navigation</h2>`) are navigation landmarks, never article headings.
        if is_sr && matches!(tag_name, "h2" | "h3" | "h4" | "h5" | "h6") && !contains_math(element)
        {
            return true;
        }
        if is_sr && (link_annotation(element, true) || decorative_sr_symbol(element, true)) {
            return true;
        }
    }
    if boilerplate_ui_leaf(element) || affiliate_disclosure(element) {
        return true;
    }
    if !has_attrs {
        if github_chrome(element, None, None) {
            return true;
        }
        if tag_name == "header" {
            return banner(element);
        }
        if tag_name == "dialog" {
            return subscription_dialog(element);
        }
        if tag_name.contains('-')
            && tag_name.ends_with("-button")
            && element
                .descendants()
                .filter_map(ElementRef::wrap)
                .any(|node| node.value().name() == "button")
            && !element
                .descendants()
                .filter_map(ElementRef::wrap)
                .any(|node| {
                    matches!(
                        node.value().name(),
                        "h1" | "h2"
                            | "h3"
                            | "h4"
                            | "h5"
                            | "h6"
                            | "p"
                            | "table"
                            | "ul"
                            | "ol"
                            | "article"
                    )
                })
        {
            return true;
        }
        if !matches!(
            tag_name,
            "div" | "section" | "aside" | "nav" | "ul" | "ol" | "ads-breadcrumbs"
        ) || note(facts, element)
        {
            return false;
        }
        if tag_name == "ads-breadcrumbs" && breadcrumb_bar(element) {
            return true;
        }
        return poll(facts, element)
            || language_switcher(element)
            || share_bar(element)
            || promo_box(element)
            || subscription_dialog(element)
            || (matches!(tag_name, "div" | "section" | "aside") && related_cards(facts, element));
    }
    let mut role_attr = None;
    let mut has_popover = false;
    let mut has_ad_wrapper = false;
    let mut class_attr = None;
    let mut id_attr = None;
    let mut href_attr = None;
    let mut data_testid = None;
    let mut data_component = None;
    let mut data_print_layout = None;
    let mut data_block = None;
    let mut aria_label = None;
    let mut aria_hidden = false;
    let mut tabindex = None;
    for (key, val) in &value.attrs {
        if key.prefix.is_none() && key.ns.is_empty() {
            match &*key.local {
                "role" if role_attr.is_none() => role_attr = Some(&**val),
                "popover" => has_popover = true,
                "data-ad-wrapper" => has_ad_wrapper = true,
                "class" if class_attr.is_none() => class_attr = Some(&**val),
                "id" if id_attr.is_none() => id_attr = Some(&**val),
                "href" if href_attr.is_none() => href_attr = Some(&**val),
                "data-testid" | "data-test-id" | "data-test" | "data-qa" | "data-cy"
                    if data_testid.is_none() =>
                {
                    data_testid = Some(&**val);
                }
                "data-component" | "data-component-name" if data_component.is_none() => {
                    data_component = Some(&**val);
                }
                "data-print-layout" if data_print_layout.is_none() => {
                    data_print_layout = Some(&**val);
                }
                "data-block" if data_block.is_none() => data_block = Some(&**val),
                "aria-label" if aria_label.is_none() => aria_label = Some(&**val),
                "aria-hidden" if val.trim().eq_ignore_ascii_case("true") => aria_hidden = true,
                "tabindex" if tabindex.is_none() => tabindex = Some(val.trim()),
                _ => {}
            }
        }
    }
    // Elements that are both hidden from assistive tech (`aria-hidden="true"`) and
    // removed from keyboard navigation (`tabindex="-1"`), such as BBC's sticky
    // duplicate `PinnableTitle` or lightbox overlay links, are decorative UI chrome.
    // Limit to links, empty elements, or short non-prose labels so inactive carousel
    // slides (e.g. Slick `.slick-slide`) carrying real paragraphs/steps are preserved.
    if aria_hidden
        && tabindex == Some("-1")
        && !contains_math(element)
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| {
                matches!(
                    node.value().name(),
                    "img" | "picture" | "figure" | "table" | "pre"
                )
            })
    {
        if tag_name == "a" {
            return true;
        }
        let has_prose_block = element
            .descendants()
            .skip(1)
            .filter_map(ElementRef::wrap)
            .any(|node| matches!(node.value().name(), "p" | "ul" | "ol" | "blockquote" | "dl"));
        if !has_prose_block && capped_words(element, 21) <= 20 {
            return true;
        }
    }
    // Inactive ARIA `role="tabpanel"` whose controlling `role="tab"` has
    // `aria-selected="false"` in an active tab group AND whose panel is an
    // auxiliary/UI section (e.g. PyPI `#history`/`#files`/`#security`/`#metadata`,
    // RFC `#toc-tab-pane`/`#pref-tab-pane`, Guardian `#tabs-popular-*`).
    // Technical documentation tabs (with `<pre>`) and prose tabs (containing
    // real `<p>` body paragraphs, e.g. a museum `#history` tab) are preserved.
    if role_attr.is_some_and(|r| r.trim().eq_ignore_ascii_case("tabpanel"))
        && let Some(id) = id_attr.map(str::trim).filter(|id| !id.is_empty())
        && facts.is_inactive_tabpanel(element, id)
    {
        let aux_panel_id = id.split(|c: char| !c.is_ascii_alphanumeric()).any(|tok| {
            [
                "history", "files", "security", "metadata", "toc", "pref", "prefs", "popular",
                "trending", "comments", "related",
            ]
            .iter()
            .any(|kw| tok.eq_ignore_ascii_case(kw))
        });
        let has_code_or_prose = element
            .descendants()
            .skip(1)
            .filter_map(ElementRef::wrap)
            .any(|d| {
                d.value().name() == "pre"
                    || (d.value().name() == "p" && non_link_words_capped(d, 12) >= 12)
            });
        if aux_panel_id && !has_code_or_prose {
            return true;
        }
    }
    if tag_name == "a" && (skip_link(element, href_attr) || utility_action_link(element, href_attr))
    {
        return true;
    }
    if print_qr_widget(element, class_attr, id_attr) {
        return true;
    }
    if matches!(
        tag_name,
        "ads-breadcrumbs" | "nav" | "div" | "ol" | "ul" | "section"
    ) && breadcrumb_bar(element)
    {
        return true;
    }
    if role_attr.is_some_and(|r| {
        r.split_ascii_whitespace()
            .any(|part| part.eq_ignore_ascii_case("tooltip"))
    }) {
        return true;
    }
    // Print-hidden elements, ad wrappers, and voiceover/dismiss controls.
    if data_print_layout.is_some_and(|v| v.eq_ignore_ascii_case("hide"))
        || data_block.is_some_and(|v| v.eq_ignore_ascii_case("donotprint"))
        || has_ad_wrapper
        || aria_label.is_some_and(|label| {
            let trimmed = label.trim();
            trimmed.eq_ignore_ascii_case("voiceover player")
                || ((trimmed.eq_ignore_ascii_case("dismiss")
                    || trimmed.eq_ignore_ascii_case("close"))
                    && !has_body_block(element))
        })
    {
        return true;
    }
    if data_component.is_some_and(|v| {
        matches!(
            v,
            "ButtonCreateButton"
                | "DigestPostEmbed"
                | "SubscribeWidgetToDOM"
                | "newsletter-signup"
                | "share-buttons"
                | "related-posts"
                | "cookie-banner"
        )
    }) {
        return true;
    }
    if class_attr.is_some_and(|c| c.contains("digestPostEmbed")) {
        return true;
    }
    // A popover is hidden until a script opens it (the browser's own style
    // sheet hides it), and a page's tooltips are written so.
    if has_popover || github_chrome(element, class_attr, href_attr) {
        return true;
    }
    let any_name = |pred: fn(&str) -> bool| {
        class_attr
            .into_iter()
            .flat_map(str::split_ascii_whitespace)
            .chain(id_attr)
            .any(pred)
    };
    if (class_attr.is_some() || id_attr.is_some()) && any_name(is_global_chrome_name) {
        return true;
    }
    // Print-hidden utility classes (`d-print-none`, `no-print`, `print-hidden`,
    // `hide-print`, `u-hide-print`): only match exact class tokens and cap size
    // so an on-screen article wrapped in a print-hidden container is never lost.
    if class_attr.is_some_and(|cls| {
        cls.split_ascii_whitespace().any(|w| {
            w.eq_ignore_ascii_case("d-print-none")
                || w.eq_ignore_ascii_case("no-print")
                || w.eq_ignore_ascii_case("print-hidden")
                || w.eq_ignore_ascii_case("hide-print")
                || w.eq_ignore_ascii_case("u-hide-print")
        })
    }) && !matches!(tag_name, "main" | "article" | "body" | "html")
        && !element
            .descendants()
            .skip(1)
            .filter_map(ElementRef::wrap)
            .any(|d| matches!(d.value().name(), "main" | "article" | "h1"))
        && non_link_words_capped(element, 40) < 40
    {
        return true;
    }
    if tag_name == "header" {
        return banner(element);
    }
    if feed_icon(element) {
        return true;
    }
    // Custom interactive button web components (e.g. `<mdn-button>`,
    // `<mdn-language-always-redirect-button>`) whose flattened declarative
    // shadow DOM wraps a `<button>` control leave stray slot labels behind
    // once `<button>` is stripped. Drop them like native `<button>` controls
    // when they carry no document blocks.
    if tag_name.contains('-')
        && tag_name.ends_with("-button")
        && element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| node.value().name() == "button")
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| {
                matches!(
                    node.value().name(),
                    "h1" | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "p"
                        | "table"
                        | "ul"
                        | "ol"
                        | "article"
                )
            })
    {
        return true;
    }
    if tag_name == "dialog" {
        return subscription_dialog(element);
    }
    if !matches!(tag_name, "div" | "section" | "aside" | "nav" | "ul" | "ol")
        || note(facts, element)
    {
        return false;
    }
    if role_attr.is_some_and(|r| {
        r.split_ascii_whitespace().any(|part| {
            part.eq_ignore_ascii_case("doc-toc")
                || part.eq_ignore_ascii_case("navigation")
                || (part.eq_ignore_ascii_case("complementary")
                    && words(element) <= 120
                    && !element
                        .descendants()
                        .skip(1)
                        .filter_map(ElementRef::wrap)
                        .any(|d| matches!(d.value().name(), "pre" | "table" | "math")))
        })
    }) || poll(facts, element)
    {
        return true;
    }
    if language_switcher(element)
        || share_bar(element)
        || promo_box(element)
        || subscription_dialog(element)
        || pagination_bar(element)
    {
        return true;
    }
    if (class_attr.is_some() || id_attr.is_some()) && any_name(is_block_chrome_name) {
        return true;
    }
    if (class_attr.is_some() || id_attr.is_some())
        && any_name(|w| {
            w.len() >= 3
                && matches!(w.as_bytes()[0], b't' | b'T' | b'a' | b'A')
                && (w.eq_ignore_ascii_case("toc")
                    || w.eq_ignore_ascii_case("toc-container")
                    || w.eq_ignore_ascii_case("table-of-contents")
                    || w.eq_ignore_ascii_case("article-toc"))
        })
        && element
            .child_elements()
            .any(|child| matches!(child.value().name(), "ul" | "ol"))
    {
        return true;
    }
    if data_testid.is_some_and(|value| {
        matches!(
            value,
            "issue-metadata-sticky"
                | "issue-viewer-metadata-container"
                | "issue-viewer-metadata-pane"
                | "comment-header-right-side-items"
                | "load-more-posts"
                | "newsletter-signup"
                | "share-buttons"
                | "related-posts"
                | "cookie-banner"
        ) || (value == "topic-list"
            && !has_body_block_except_heading(element)
            && has_sibling_prose(element))
    }) || (data_block.is_some_and(|v| v.eq_ignore_ascii_case("topicList"))
        && !has_body_block_except_heading(element)
        && has_sibling_prose(element))
    {
        return true;
    }
    matches!(tag_name, "div" | "section" | "aside") && related_cards(facts, element)
}

/// Count whitespace-separated words inside `element`, stopping once `cap` is reached.
fn capped_words(element: ElementRef<'_>, cap: usize) -> usize {
    let mut words = 0usize;
    for text in element.text() {
        for _ in text.split_whitespace() {
            words += 1;
            if words >= cap {
                return words;
            }
        }
    }
    words
}

/// Count words outside `<a>` links inside `element`, stopping once `cap` is reached.
fn non_link_words_capped(element: ElementRef<'_>, cap: usize) -> usize {
    let mut words = 0usize;
    let mut stack: Vec<_> = element.children().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        match node.value() {
            scraper::Node::Text(t) => {
                for _ in t.split_whitespace() {
                    words += 1;
                    if words >= cap {
                        return words;
                    }
                }
            }
            scraper::Node::Element(el) => {
                if matches!(
                    el.name(),
                    "a" | "script" | "style" | "noscript" | "template"
                ) {
                    continue;
                }
                let start = stack.len();
                stack.extend(node.children());
                stack[start..].reverse();
            }
            _ => {}
        }
    }
    words
}

/// Whether the container holding `element` (walking up to `<main>`/`<article>`/`<body>`)
/// has substantive prose outside `element`, preventing a dedicated topics index page
/// from losing its sole list.
fn has_sibling_prose(element: ElementRef<'_>) -> bool {
    let mut current = element;
    for _ in 0..4 {
        let Some(parent) = current.parent().and_then(ElementRef::wrap) else {
            break;
        };
        for sibling in parent.child_elements() {
            if sibling.id() == current.id() {
                continue;
            }
            if sibling.value().name() == "p" && non_link_words_capped(sibling, 5) >= 5 {
                return true;
            }
            if sibling
                .descendants()
                .filter_map(ElementRef::wrap)
                .any(|d| d.value().name() == "p" && non_link_words_capped(d, 5) >= 5)
            {
                return true;
            }
        }
        if matches!(parent.value().name(), "main" | "article" | "body") {
            break;
        }
        current = parent;
    }
    false
}

#[inline]
fn is_global_chrome_name(word: &str) -> bool {
    let Some(&first) = word.as_bytes().first() else {
        return false;
    };
    match first.to_ascii_lowercase() {
        b'a' => word.eq_ignore_ascii_case("ambox"),
        b'c' => word.eq_ignore_ascii_case("contentSub"),
        b'g' => word.eq_ignore_ascii_case("gh-header-sticky"),
        b'j' => word.eq_ignore_ascii_case("jump-to-nav"),
        b'm' => {
            word.eq_ignore_ascii_case("mw-editsection")
                || word.eq_ignore_ascii_case("mw-jump-link")
                || word.eq_ignore_ascii_case("mw-portlet-lang")
        }
        b'n' => word.eq_ignore_ascii_case("noprint"),
        b'p' => word.eq_ignore_ascii_case("printfooter") || word.eq_ignore_ascii_case("p-lang-btn"),
        b's' => word.eq_ignore_ascii_case("siteSub"),
        _ => false,
    }
}

#[inline]
fn is_block_chrome_name(word: &str) -> bool {
    let Some(&first) = word.as_bytes().first() else {
        return false;
    };
    match first.to_ascii_lowercase() {
        b'a' => word.eq_ignore_ascii_case("article-share"),
        b'c' => {
            word.eq_ignore_ascii_case("cta-section")
                || word.eq_ignore_ascii_case("cookie-banner")
                || word.eq_ignore_ascii_case("cookie-consent-banner")
                || word.eq_ignore_ascii_case("cookie-notice")
                || word.eq_ignore_ascii_case("cookie-consent")
        }
        b'd' => word.eq_ignore_ascii_case("discussion-sidebar"),
        b'e' => {
            word.eq_ignore_ascii_case("extra-services") || word.eq_ignore_ascii_case("endorsers")
        }
        b'g' => word.eq_ignore_ascii_case("gdpr-banner"),
        b'j' => {
            word.eq_ignore_ascii_case("jp-relatedposts")
                || word.eq_ignore_ascii_case("js-clipboard-copy")
        }
        b'l' => {
            word.eq_ignore_ascii_case("Layout-sidebar") || word.eq_ignore_ascii_case("labstabs")
        }
        b'n' => {
            word.eq_ignore_ascii_case("newsletter-signup")
                || word.eq_ignore_ascii_case("newsletter-form")
                || word.eq_ignore_ascii_case("newsletter-box")
        }
        b'p' => {
            word.eq_ignore_ascii_case("post-related")
                || word.eq_ignore_ascii_case("post-subscribe")
                || word.eq_ignore_ascii_case("post-share")
        }
        b'r' => {
            word.eq_ignore_ascii_case("related-posts")
                || word.eq_ignore_ascii_case("related-articles")
                || word.eq_ignore_ascii_case("related-stories")
                || word.eq_ignore_ascii_case("recommended-posts")
                || word.eq_ignore_ascii_case("recommended-articles")
                || word.eq_ignore_ascii_case("read-next")
        }
        b's' => {
            word.eq_ignore_ascii_case("subscribe-widget")
                || word.eq_ignore_ascii_case("subscription-widget")
                || word.eq_ignore_ascii_case("subscription-widget-wrap")
                || word.eq_ignore_ascii_case("subscription-box")
                || word.eq_ignore_ascii_case("subscribe-form")
                || word.eq_ignore_ascii_case("share-buttons")
                || word.eq_ignore_ascii_case("share-bar")
                || word.eq_ignore_ascii_case("social-share")
                || word.eq_ignore_ascii_case("sharing-buttons")
                || word.eq_ignore_ascii_case("share-tools")
        }
        b'z' => word.eq_ignore_ascii_case("zeroclipboard-container"),
        _ => false,
    }
}

fn words(element: ElementRef<'_>) -> usize {
    element.text().flat_map(str::split_whitespace).count()
}

/// The words of a class or id name, split at `-`, `_` and spaces.
pub(super) fn name_words(element: ElementRef<'_>) -> impl Iterator<Item = &str> {
    let value = element.value();
    value
        .attribute("class")
        .into_iter()
        .chain(value.attribute("id"))
        .flat_map(|value| value.split(|c: char| c.is_ascii_whitespace() || matches!(c, '-' | '_')))
        .filter(|word| !word.is_empty())
}

pub(super) fn name_word(element: ElementRef<'_>, words: &[&str]) -> bool {
    name_words(element).any(|word| words.iter().any(|name| word.eq_ignore_ascii_case(name)))
}

/// A list of the page in other languages, known by HTML's `hreflang` ("this
/// link is the page in that language") rather than a site's class names: at
/// least three such links and four in five of the list's links, named in a
/// few words each (a median of four at most: language names), with at most
/// three words outside them. A page whose content is the list (a language
/// portal, over half its words) keeps it, and so do prose naming a few
/// translations and a reading list of foreign-language articles.
fn language_list(element: ElementRef<'_>) -> bool {
    if !matches!(element.value().name(), "ul" | "ol") {
        return false;
    }
    let links = element
        .descendants()
        .filter_map(ElementRef::wrap)
        .filter(|node| node.value().name() == "a")
        .collect::<Vec<_>>();
    let marked = links
        .iter()
        .filter(|link| {
            link.value()
                .attribute("hreflang")
                .is_some_and(|value| !value.trim().is_empty())
        })
        .count();
    if marked < 3 || marked * 5 < links.len() * 4 {
        return false;
    }
    let mut sizes = links.iter().map(|link| words(*link)).collect::<Vec<_>>();
    sizes.sort_unstable();
    let total = words(element);
    if sizes[(sizes.len() - 1) / 2] > 4 || total - sizes.iter().sum::<usize>().min(total) > 3 {
        return false;
    }
    let page = element
        .ancestors()
        .filter_map(ElementRef::wrap)
        .find(|ancestor| ancestor.value().name() == "body")
        .map_or(total, words);
    total * 2 <= page
}

/// A language switcher: such a list, or the largest wrapper that adds only
/// the switcher's own controls to it (the dropdown's checkbox, a "33
/// languages" label, an "Edit links" link: at most eight words and two links,
/// and no heading, paragraph, picture, table, code or quotation). The walk
/// stops at the first thing a switcher's controls would not hold, so asking a
/// large block costs little.
fn language_switcher(element: ElementRef<'_>) -> bool {
    struct Controls {
        words: usize,
        links: usize,
        lists: usize,
        nodes: usize,
    }
    fn walk(element: ElementRef<'_>, found: &mut Controls) -> bool {
        for child in element.children() {
            found.nodes += 1;
            if found.nodes > 2_000 {
                return false;
            }
            if let Node::Text(text) = child.value() {
                found.words += text.split_whitespace().count();
                if found.words > 8 {
                    return false;
                }
                continue;
            }
            let Some(child) = ElementRef::wrap(child) else {
                continue;
            };
            match child.value().name() {
                "ul" | "ol" if language_list(child) => found.lists += 1,
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "img" | "picture" | "video"
                | "audio" | "iframe" | "table" | "pre" | "blockquote" | "figure" => return false,
                "script" | "style" | "template" => {}
                name => {
                    if name == "a" {
                        found.links += 1;
                        if found.links > 2 {
                            return false;
                        }
                    }
                    if !walk(child, found) {
                        return false;
                    }
                }
            }
        }
        true
    }
    if language_list(element) {
        return true;
    }
    let mut found = Controls {
        words: 0,
        links: 0,
        lists: 0,
        nodes: 0,
    };
    walk(element, &mut found) && found.lists > 0
}

/// A row of share buttons: a block named for sharing whose few words (eight
/// at most) are all the labels of its links and buttons.
fn share_bar(element: ElementRef<'_>) -> bool {
    if !name_word(
        element,
        &["share", "shares", "sharing", "sharebar", "social"],
    ) {
        return false;
    }
    let mut labels = 0;
    for node in element.descendants() {
        if let Node::Text(text) = node.value() {
            let count = text.split_whitespace().count();
            if count == 0 {
                continue;
            }
            let labelled = node
                .ancestors()
                .take_while(|ancestor| ancestor.id() != element.id())
                .filter_map(ElementRef::wrap)
                .any(|ancestor| matches!(ancestor.value().name(), "a" | "button"));
            if !labelled {
                return false;
            }
            labels += count;
        }
    }
    (1..=8).contains(&labels)
}

/// A short promotion box (under 30 words, no heading) named as one: a
/// newsletter or subscription offer, an advertisement, a sponsor's note.
fn promo_box(element: ElementRef<'_>) -> bool {
    name_word(
        element,
        &[
            "promo",
            "promotion",
            "promotional",
            "newsletter",
            "subscribe",
            "signup",
            "advert",
            "advertisement",
            "sponsor",
            "sponsored",
        ],
    ) && words(element) < 30
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(heading)
}

/// Dialogs can be the content (examples, notices, transcripts). Only
/// discard a short one with an explicit subscription action.
fn subscription_dialog(element: ElementRef<'_>) -> bool {
    (element.value().name() == "dialog" || token(element, "role", "dialog"))
        && words(element) < 30
        && element.text().map(str::len).sum::<usize>() < 512
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|e| matches!(e.value().name(), "table" | "pre" | "blockquote" | "article"))
        && element.descendants().filter_map(ElementRef::wrap).any(|e| {
            e.value().name() == "button"
                && e.text().any(|t| {
                    let action = t.trim();
                    matches!(
                        action,
                        "订阅" | "訂閱" | "订阅简报" | "訂閱電子報" | "購読する"
                    ) || action.eq_ignore_ascii_case("subscribe")
                        || action.eq_ignore_ascii_case("subscribe now")
                })
        })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Other,
    Main,
    Content,
    Readme,
    Discussion,
}

fn kind(element: ElementRef<'_>) -> Kind {
    let tag = element.value().name();
    if element.value().attribute("data-testid") == Some("issue-viewer-container") {
        return Kind::Discussion;
    }
    if tag == "article"
        && token(element, "class", "markdown-body")
        && token(element, "class", "entry-content")
        && token(element, "itemprop", "text")
    {
        return Kind::Readme;
    }
    if tag == "main" || token(element, "role", "main") {
        return Kind::Main;
    }
    if tag == "article"
        || token(element, "itemprop", "articleBody")
        || token(element, "role", "article")
        || (matches!(tag, "div" | "section")
            && (element.value().attribute("data-pagefind-body").is_some()
                || named(
                    element,
                    &[
                        "article",
                        "article-body",
                        "article-content",
                        "article-text",
                        "entry-content",
                        "post-content",
                        "post-body",
                        "blog-post-content",
                        "story-body",
                        "story-content",
                        // The rest of defuddle's specific entry points.
                        "js-article-content",
                        "article_post",
                        "article-wrapper",
                        "content-article",
                        "instapaper_body",
                    ],
                )))
    {
        return Kind::Content;
    }
    Kind::Other
}

/// A page whose content region has its own precise boundary (a repository
/// README, a complete issue) and needs no reading of its furniture.
pub(super) fn structured_page(root: ElementRef<'_>) -> bool {
    matches!(kind(root), Kind::Readme | Kind::Discussion)
}

/// Hidden, page chrome, or never page text (see [`super::boxes::left_out`]).
pub(super) fn discarded(facts: &Facts, element: ElementRef<'_>) -> bool {
    facts.hidden(element) || excluded(facts, element) || super::boxes::left_out(element)
}

/// Words of class and id names that mark page furniture around an article:
/// recommendation and share rails, newsletter and cookie boxes, tables of
/// contents, disclaimers. They only weigh the choice of region; nothing is
/// removed for its name.
#[inline]
fn is_furniture_word(word: &str) -> bool {
    let bytes = word.as_bytes();
    let len = bytes.len();
    if !(3..=15).contains(&len) {
        return false;
    }
    match bytes[0].to_ascii_lowercase() {
        b'a' => {
            (len == 6 && word.eq_ignore_ascii_case("advert"))
                || (len == 13 && word.eq_ignore_ascii_case("advertisement"))
        }
        b'b' => {
            (len == 10 && word.eq_ignore_ascii_case("breadcrumb"))
                || (len == 11 && word.eq_ignore_ascii_case("breadcrumbs"))
        }
        b'c' => {
            (len == 6 && word.eq_ignore_ascii_case("cookie"))
                || (len == 7
                    && (word.eq_ignore_ascii_case("cookies")
                        || word.eq_ignore_ascii_case("comment")))
                || (len == 8 && word.eq_ignore_ascii_case("comments"))
        }
        b'd' => {
            (len == 10 && word.eq_ignore_ascii_case("disclaimer"))
                || (len == 11 && word.eq_ignore_ascii_case("disclaimers"))
        }
        b'f' => len == 6 && word.eq_ignore_ascii_case("footer"),
        b'n' => {
            (len == 9 && word.eq_ignore_ascii_case("nocontent"))
                || (len == 10 && word.eq_ignore_ascii_case("newsletter"))
                || (len == 11 && word.eq_ignore_ascii_case("newsletters"))
        }
        b'p' => {
            (len == 5 && word.eq_ignore_ascii_case("promo"))
                || (len == 10 && word.eq_ignore_ascii_case("pagination"))
        }
        b'r' => {
            (len == 7 && word.eq_ignore_ascii_case("related"))
                || (len == 9 && word.eq_ignore_ascii_case("recommend"))
                || (len == 11 && word.eq_ignore_ascii_case("recommended"))
                || (len == 15 && word.eq_ignore_ascii_case("recommendations"))
        }
        b's' => match len {
            5 => word.eq_ignore_ascii_case("share"),
            6 => word.eq_ignore_ascii_case("social") || word.eq_ignore_ascii_case("signup"),
            7 => {
                word.eq_ignore_ascii_case("sharing")
                    || word.eq_ignore_ascii_case("sponsor")
                    || word.eq_ignore_ascii_case("sidebar")
            }
            9 => word.eq_ignore_ascii_case("subscribe") || word.eq_ignore_ascii_case("sponsored"),
            12 => word.eq_ignore_ascii_case("subscription"),
            _ => false,
        },
        b't' => len == 3 && word.eq_ignore_ascii_case("toc"),
        b'w' => len == 6 && word.eq_ignore_ascii_case("widget"),
        _ => false,
    }
}

/// Whether a class or id name carries any furniture word OTHER than the
/// generic layout word `widget` (used to avoid stripping Elementor-style
/// `elementor-widget-*` multi-paragraph body blocks on class name alone).
pub(super) fn has_non_widget_furniture(element: ElementRef<'_>) -> bool {
    name_words(element).any(|word| !word.eq_ignore_ascii_case("widget") && is_furniture_word(word))
}

/// Whether a class or id name, split into words at `-`, `_` and spaces,
/// names page furniture.
pub(super) fn furniture(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if value.attrs.is_empty() {
        return false;
    }
    for (key, val) in &value.attrs {
        if key.prefix.is_none()
            && key.ns.is_empty()
            && matches!(&*key.local, "class" | "id")
            && val
                .split(|c: char| c.is_ascii_whitespace() || matches!(c, '-' | '_'))
                .any(is_furniture_word)
        {
            return true;
        }
    }
    false
}

/// Whether a class or id names a featured comment set into an article: a top,
/// featured, hot, best or pinned comment, in any spelling (`top-comment`,
/// `hotComment`, `featured_comments`, the BEM block of `top-comment__body`).
pub(super) fn featured_comment(element: ElementRef<'_>) -> bool {
    ["class", "id"]
        .iter()
        .filter_map(|attribute| element.value().attribute(attribute))
        .filter(|val| val.contains("omment"))
        .flat_map(str::split_ascii_whitespace)
        .any(|token| {
            let block = token.split("__").next().unwrap_or(token);
            if block.len() > 32 || !block.contains("omment") {
                return false;
            }
            let name: String = block
                .chars()
                .filter(|ch| !matches!(ch, '-' | '_'))
                .map(|ch| ch.to_ascii_lowercase())
                .collect();
            name.strip_suffix("comments")
                .or_else(|| name.strip_suffix("comment"))
                .is_some_and(|kind| matches!(kind, "top" | "featured" | "hot" | "best" | "pinned"))
        })
}

/// Whether an article is a teaser card: its title is a link to another page
/// (a linked heading, or a heading inside a link).
pub(super) fn teaser(element: ElementRef<'_>) -> bool {
    // A teaser card is a brief preview card, never a full multi-section article
    // that happens to carry a linked kicker heading (such as Go Blog's
    // `<h1 class="small"><a href="/blog/">The Go Blog</a></h1>` above 30 KB of prose).
    if super::count_element_words_capped(element, 121) > 120 {
        return false;
    }
    let mut heading_count = 0usize;
    let mut has_outward_heading = false;
    for node in element.descendants().filter_map(ElementRef::wrap) {
        if heading(node) {
            heading_count += 1;
            if heading_count > 2 {
                return false;
            }
            if !has_outward_heading
                && (node.select(&TEASER_LINK).next().is_some()
                    || node
                        .ancestors()
                        .filter_map(ElementRef::wrap)
                        .take_while(|parent| *parent != element)
                        .any(|parent| parent.value().name() == "a" && outward(parent)))
                && node.select(&TEASER_LINK).all(outward)
            {
                has_outward_heading = true;
            }
        }
    }
    has_outward_heading
}

/// A link to another page, not a fragment of this one.
fn outward(link: ElementRef<'_>) -> bool {
    link.value().attribute("href").is_some_and(|href| {
        let href = href.trim();
        !href.is_empty() && !href.starts_with('#') && !href.starts_with("javascript:")
    })
}

static TEASER_LINK: std::sync::LazyLock<scraper::Selector> =
    std::sync::LazyLock::new(|| scraper::Selector::parse("a[href]").expect("static selector"));

/// In-page tables of contents under `root`: each outermost list whose links
/// all point to headings of the page, with no other text than numbering,
/// taken together with the wrappers that hold nothing else than a short
/// title for it, and with a pair of rules framing it. The headings already
/// carry that structure, and the links would not resolve in Markdown.
pub(super) fn contents<'a>(root: ElementRef<'a>, document: ElementRef<'a>) -> Vec<ElementRef<'a>> {
    const MIN_LINKS: usize = 3;
    // The page's heading targets, read for the first list that could be a
    // table of contents (most pages have none).
    let mut targets = None;
    let mut lists = Vec::new();
    for list in root.descendants().filter_map(ElementRef::wrap) {
        if !matches!(list.value().name(), "ul" | "ol")
            || list
                .ancestors()
                .filter_map(ElementRef::wrap)
                .any(|parent| matches!(parent.value().name(), "ul" | "ol" | "li"))
        {
            continue;
        }
        // Every link names a fragment, and the other text is numbering.
        let mut fragments = Vec::new();
        let fragment_links = list.descendants().all(|node| match node.value() {
            Node::Element(element) if element.name() == "a" => {
                let fragment = element
                    .attribute("href")
                    .and_then(|href| href.trim().strip_prefix('#'));
                fragments.extend(fragment);
                fragment.is_some()
            }
            Node::Text(text) => {
                !text.chars().any(char::is_alphabetic)
                    || node
                        .ancestors()
                        .filter_map(ElementRef::wrap)
                        .take_while(|parent| *parent != list)
                        .any(|parent| parent.value().name() == "a")
            }
            _ => true,
        });
        if !fragment_links || fragments.len() < MIN_LINKS {
            continue;
        }
        let targets = targets.get_or_insert_with(|| heading_targets(document));
        if !fragments
            .iter()
            .all(|fragment| targets.contains(decoded(fragment).as_ref()))
        {
            continue;
        }
        lists.push(list);
    }
    let mut found: Vec<ElementRef<'a>> = Vec::new();
    for list in lists.iter().copied() {
        let mut wrapper = list;
        while let Some(parent) = wrapper.parent().and_then(ElementRef::wrap) {
            if parent == root
                || matches!(parent.value().name(), "body" | "html" | "main" | "article")
            {
                break;
            }
            let titles_only = parent
                .children()
                .filter(|child| child.id() != wrapper.id())
                .all(|child| match child.value() {
                    Node::Text(text) => text.trim().is_empty(),
                    // A title, or another part of the same contents
                    // ("Contents", its list, "Sidebars", their list).
                    Node::Element(_) => ElementRef::wrap(child).is_some_and(|element| {
                        super::is_hidden(element)
                            || contents_title(element)
                            || lists.contains(&element)
                    }),
                    _ => true,
                });
            if !titles_only {
                break;
            }
            wrapper = parent;
        }
        let rule = |element: Option<ElementRef<'a>>| {
            element.filter(|element| element.value().name() == "hr")
        };
        if found.contains(&wrapper) {
            continue;
        }
        if let (Some(before), Some(after)) = (
            rule(wrapper.prev_siblings().find_map(ElementRef::wrap)),
            rule(wrapper.next_siblings().find_map(ElementRef::wrap)),
        ) {
            found.extend([before, after]);
        }
        found.push(wrapper);
    }
    found
}

/// The ids and anchor names of the page that label a heading: on the heading,
/// around it, or on an empty element right before it.
fn heading_targets(document: ElementRef<'_>) -> std::collections::HashSet<&str> {
    let mut targets = std::collections::HashSet::new();
    for node in document.descendants().filter_map(ElementRef::wrap) {
        let value = node.value();
        let Some(id) = value.attribute("id").or_else(|| {
            (value.name() == "a")
                .then(|| value.attribute("name"))
                .flatten()
        }) else {
            continue;
        };
        let labels_heading = heading(node)
            || node
                .ancestors()
                .filter_map(ElementRef::wrap)
                .take(4)
                .any(heading)
            || first_heading(node).is_some()
            || (node.text().all(|text| text.trim().is_empty())
                && node
                    .next_siblings()
                    .find_map(ElementRef::wrap)
                    .is_some_and(heading));
        if labels_heading {
            targets.insert(id);
        }
    }
    targets
}

/// A table of contents' title: a few words without links to other places,
/// images, lists or tables ("Contents", a hide toggle).
fn contents_title(element: ElementRef<'_>) -> bool {
    const MAX_WORDS: usize = 6;
    element
        .text()
        .flat_map(str::split_whitespace)
        .nth(MAX_WORDS)
        .is_none()
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(|node| {
                matches!(node.value().name(), "img" | "ul" | "ol" | "table")
                    || (node.value().name() == "a" && outward(node))
            })
}

/// A link fragment with `%XX` escapes decoded, as ids are compared unescaped.
fn decoded(fragment: &str) -> std::borrow::Cow<'_, str> {
    if !fragment.contains('%') {
        return fragment.into();
    }
    let bytes = fragment.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let hex = |offset: usize| {
            bytes
                .get(index + offset)
                .and_then(|byte| (*byte as char).to_digit(16))
        };
        if bytes[index] == b'%'
            && let (Some(high), Some(low)) = (hex(1), hex(2))
        {
            output.push((high * 16 + low) as u8);
            index += 3;
        } else {
            output.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&output).into_owned().into()
}

struct Scored<'a> {
    element: ElementRef<'a>,
    parent: Option<usize>,
    content_parent: Option<usize>,
    end: usize,
    score: usize,
    /// Score inside furniture-named subtrees and links, counted once per
    /// outermost one: what is never an introduction or a conclusion.
    furniture: usize,
    has_h1: bool,
    kind: Kind,
}

/// Choose one coherent content region. Scoring is accumulated once per DOM node;
/// nested main/article candidates never rescan their complete text subtrees.
pub(super) fn select<'a>(document: &'a Html, facts: &Facts) -> ElementRef<'a> {
    let mut nodes: Vec<Scored<'_>> = Vec::new();
    let mut stack = vec![(document.root_element(), None, None, false)];
    let mut body = None;
    while let Some((element, parent, content_parent, ancillary_parent)) = stack.pop() {
        if discarded(facts, element) {
            continue;
        }
        let index = nodes.len();
        let kind = kind(element);
        let ancillary = ancillary_parent || ancillary(facts, element);
        let score = if ancillary {
            0
        } else if matches!(element.value().name(), "math" | "pre") {
            // Treat MathML equations and syntax-highlighted `<pre>` blocks as
            // atomic scored leaves without pushing tens of thousands of `<mrow>`
            // or token `<span>` nodes onto `nodes`.
            element
                .text()
                .map(|text| text.trim().len())
                .fold(0usize, usize::saturating_add)
        } else {
            element
                .children()
                .filter_map(|child| match child.value() {
                    Node::Text(text) => Some(text.trim().len()),
                    _ => None,
                })
                .fold(0usize, usize::saturating_add)
                .saturating_add(if element.value().name() == "p" { 40 } else { 0 })
        };
        nodes.push(Scored {
            element,
            parent,
            content_parent,
            end: index + 1,
            score,
            furniture: 0,
            has_h1: !ancillary
                && element.value().name() == "h1"
                && element.text().any(|t| !t.trim().is_empty()),
            kind,
        });
        if element.value().name() == "body" {
            body = Some(index);
        }
        if matches!(element.value().name(), "math" | "pre") {
            continue;
        }
        let content_parent = if matches!(kind, Kind::Content | Kind::Readme | Kind::Discussion) {
            Some(index)
        } else {
            content_parent
        };
        stack.extend(
            element
                .children()
                .rev()
                .filter_map(ElementRef::wrap)
                .map(|child| (child, Some(index), content_parent, ancillary)),
        );
    }
    for index in (0..nodes.len()).rev() {
        // Children come after their parent, so each subtree is complete here.
        if furniture(nodes[index].element) || nodes[index].element.value().name() == "a" {
            nodes[index].furniture = nodes[index].score;
        }
        if let Some(parent) = nodes[index].parent {
            nodes[parent].score = nodes[parent].score.saturating_add(nodes[index].score);
            nodes[parent].furniture = nodes[parent]
                .furniture
                .saturating_add(nodes[index].furniture);
            nodes[parent].has_h1 |= nodes[index].has_h1;
            nodes[parent].end = nodes[parent].end.max(nodes[index].end);
        }
    }
    let Some(fallback) = body.or_else(|| (!nodes.is_empty()).then_some(0)) else {
        return document.root_element();
    };
    let root = nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.kind == Kind::Main && node.score > 0)
        .max_by_key(|(_, node)| node.score)
        .map_or(fallback, |(index, _)| index);
    let in_root = |index: usize| index >= root && index < nodes[root].end;
    // Explicit repository documentation and the complete issue viewer keep
    // their content together; an isolated comment's markdown-body or a small
    // embedded repo card nested inside a larger `<article>` is not one.
    if let Some((_, node)) = nodes
        .iter()
        .enumerate()
        .filter(|(index, node)| {
            in_root(*index)
                && node.score > 0
                && matches!(node.kind, Kind::Readme | Kind::Discussion)
                && node.content_parent.is_none_or(|parent| {
                    !in_root(parent)
                        || nodes[parent].score.saturating_mul(2) <= node.score.saturating_mul(3)
                })
        })
        .max_by_key(|(_, node)| node.score)
    {
        return node.element;
    }
    let candidates: Vec<&Scored<'_>> = nodes
        .iter()
        .enumerate()
        .filter(|(index, node)| {
            in_root(*index)
                && node.kind == Kind::Content
                && node.score > 0
                && node.content_parent.is_none_or(|parent| !in_root(parent))
        })
        .map(|(_, node)| node)
        .collect();
    // Portfolios, indexes and discussion pages need all sibling articles;
    // teaser cards linking to other articles beside one article do not.
    let (teasers, articles): (Vec<&Scored<'_>>, Vec<&Scored<'_>>) = candidates
        .iter()
        .copied()
        .partition(|node| node.score < 1200 && teaser(node.element));
    let (candidate, teaser_score) = match (articles.as_slice(), candidates.len()) {
        (_, 0) => return nodes[root].element,
        (_, 1) => (candidates[0], 0),
        ([article], _) => (*article, teasers.iter().map(|node| node.score).sum()),
        _ => return nodes[root].element,
    };
    // Keep substantial introductions/conclusions outside the named region;
    // furniture-named rails and boxes outside it are not such text.
    let outside = nodes[root].score.saturating_sub(candidate.score);
    let outside_furniture = nodes[root]
        .furniture
        .saturating_sub(candidate.furniture)
        .saturating_add(teaser_score);
    let weighed = candidate
        .score
        .saturating_add(outside.saturating_sub(outside_furniture));
    // If an explicit `<main>` holds the document's only `<h1>` outside a
    // nested `<article>` (common editorial/GOV.UK layout), keep `<main>` so
    // the page title is not discarded, provided `<main>` is not mostly
    // furniture outside the article.
    if nodes[root].kind == Kind::Main
        && !candidate.has_h1
        && nodes[root].has_h1
        && outside_furniture.saturating_mul(2) <= candidate.score
    {
        return nodes[root].element;
    }
    if candidate.score.saturating_mul(5) >= weighed.saturating_mul(3) {
        candidate.element
    } else {
        nodes[root].element
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scraper::Selector;

    fn excluded(element: ElementRef<'_>) -> bool {
        super::excluded(&Facts::new(element), element)
    }

    fn select(document: &Html) -> ElementRef<'_> {
        super::select(document, &Facts::new(document.root_element()))
    }

    fn element<'a>(document: &'a Html, query: &str) -> ElementRef<'a> {
        document
            .select(&Selector::parse(query).unwrap())
            .next()
            .unwrap()
    }

    #[test]
    fn names_match_whole_class_words_and_ids_in_any_case() {
        let document = Html::parse_document(
            "<main><p>Body text.</p><div class='Widget RELATED-POSTS'><p>x</p></div>\
             <div id='SiteSub'>From Wikipedia</div><div class='related-postsx'><p>y</p></div>\
             <div id='related-posts extra'><p>z</p></div></main>",
        );
        assert!(excluded(element(&document, ".Widget")));
        assert!(excluded(element(&document, "#SiteSub")));
        assert!(!excluded(element(&document, ".related-postsx")));
        // An id is one name, not words.
        assert!(!excluded(element(&document, "main > div:last-child")));
    }

    fn prose(n: usize) -> String {
        (0..n)
            .map(|i| format!("<p>Paragraph {i} explains how small services cooperate over plain HTTP interfaces in a larger system.</p>"))
            .collect()
    }

    #[test]
    fn language_switchers_go_with_their_controls_but_prose_and_reading_lists_stay() {
        let languages = ["Deutsch", "Français", "Español", "日本語", "中文"]
            .iter()
            .enumerate()
            .map(|(i, name)| {
                format!(r#"<li><a href="/l{i}/guide" hreflang="x{i}">{name}</a></li>"#)
            })
            .collect::<String>();
        let document = Html::parse_document(&format!(
            r#"<body><main><article><h1>Guide</h1>
            <div id="picker"><input type="checkbox"><label>5 languages</label><ul id="langs">{languages}</ul><a href="/edit">Edit links</a></div>
            {}<p id="mentions">Also in <a href="/de" hreflang="de">German</a>, <a href="/fr" hreflang="fr">French</a> and <a href="/es" hreflang="es">Spanish</a>.</p>
            <ul id="reading"><li><a href="/a" hreflang="de">Eine Einführung in kleine Dienste und Teams</a> — an essay</li><li><a href="/b" hreflang="fr">Les petits services expliqués aux équipes</a> — an overview</li><li><a href="/c" hreflang="es">Servicios pequeños y equipos de producto</a> — a survey</li></ul>
            <div id="section"><h2>More</h2><ul>{languages}</ul></div></article></main></body>"#,
            prose(3)
        ));
        assert!(excluded(element(&document, "#picker")));
        assert!(excluded(element(&document, "#langs")));
        assert!(!excluded(element(&document, "#mentions")));
        assert!(!excluded(element(&document, "#reading")));
        // A heading beside the list is not a control of it.
        assert!(!excluded(element(&document, "#section")));
        assert!(!excluded(element(&document, "article")));
        // A page whose content is the list of languages keeps it.
        let portal = Html::parse_document(&format!(
            "<body><main><h1>Choose a language</h1><ul>{languages}</ul></main></body>"
        ));
        assert!(!excluded(element(&portal, "ul")));
    }

    #[test]
    fn share_bars_promo_boxes_and_the_mediawiki_print_footer_are_page_chrome() {
        let document = Html::parse_document(&format!(
            r#"<body><main><article>{}
            <div class="share-bar" id="bar"><a href="/s/1">Tweet</a> <button>Share</button></div>
            <div class="share-price" id="price"><p>Shares rose four percent after the report.</p></div>
            <div class="social" id="social-prose">Write to us; we read every <a href="/m">letter</a>.</div>
            <aside class="promo" id="promo"><p>Subscribe now!</p></aside>
            <aside class="newsletter" id="long-promo"><h3>Our letter</h3><p>Weekly notes.</p></aside>
            <aside class="sidebar" id="pullout"><p>A pull-out box that the article sets among its own paragraphs, written as prose about service size and team ownership over a long time.</p></aside>
            <div class="printfooter" id="footer">Retrieved from "<a href="https://wiki.example/w?oldid=1">https://wiki.example/w?oldid=1</a>"</div>
            </article></main></body>"#,
            prose(3)
        ));
        assert!(excluded(element(&document, "#bar")));
        assert!(excluded(element(&document, "#promo")));
        assert!(excluded(element(&document, "#footer")));
        assert!(!excluded(element(&document, "#price")));
        assert!(!excluded(element(&document, "#social-prose")));
        assert!(!excluded(element(&document, "#long-promo")));
        assert!(!excluded(element(&document, "#pullout")));
    }

    #[test]
    fn related_cards_need_both_label_and_repeated_card_structure() {
        let document = Html::parse_document(
            r#"<main><section id="widget"><div><h3>Related Posts</h3></div><div><a href="/one"><article><h3>One</h3><span>3 min</span></article></a></div><div><a href="/two"><article><h3>Two</h3></article></a></div></section><section id="prose"><h2>Related Posts</h2><p>Our article compares publishing systems.</p><a href="/one"><h3>Study one</h3></a><a href="/two"><h3>Study two</h3></a></section><section id="ordinary"><h2>Recommended architecture</h2><a href="/one"><h3>One</h3></a><a href="/two"><h3>Two</h3></a></section></main>"#,
        );
        assert!(excluded(element(&document, "#widget")));
        assert!(!excluded(element(&document, "#prose")));
        assert!(!excluded(element(&document, "#ordinary")));
        assert!(!excluded(element(&document, "main")));
    }

    #[test]
    fn inline_story_widget_does_not_hide_surrounding_article() {
        let document = Html::parse_document(
            r#"<main><article id="story"><p>Opening narrative.</p><div class="injected-story-block"><h2>Related Stories</h2><div class="story-list"><article class="o-card"><a href="/one"><img src="one.png"></a><h3><a href="/one">One</a></h3></article><article class="o-card"><h3><a href="/two">Two</a></h3></article></div></div><p>Concluding evidence.</p></article></main>"#,
        );
        assert_eq!(select(&document).value().attribute("id"), Some("story"));
        assert!(excluded(element(&document, ".injected-story-block")));
        assert!(!excluded(element(&document, "#story")));
    }

    #[test]
    fn embedded_markdown_body_card_inside_larger_article_does_not_hijack_selection() {
        let body = prose(8);
        let document = Html::parse_document(&format!(
            r#"<body><main><article id="article-show-container"><h1>Help us build a resource API</h1>{body}<div class="ltag_github-readme-tag"><article class="markdown-body entry-content" itemprop="text"><h2>Repo</h2><p>Short readme card.</p></article></div><p>Closing call for contributors.</p></article></main></body>"#
        ));
        assert_eq!(
            select(&document).value().attribute("id"),
            Some("article-show-container")
        );
    }

    #[test]
    fn a_github_page_sidebar_is_page_chrome() {
        let document = Html::parse_document(
            r#"<body><div class="Layout-main"><p>The issue.</p></div><div class="Layout-sidebar"><div class="sidebar-section"><p>Subscribe</p></div></div></body>"#,
        );
        assert!(excluded(element(&document, ".Layout-sidebar")));
        assert!(!excluded(element(&document, ".Layout-main")));
    }

    #[test]
    fn a_feedback_poll_and_its_hidden_answer_are_page_chrome() {
        let page = |widget: &str| {
            format!(
                r#"<html><body><main><h1>Overview</h1><p>Kubernetes is a portable, extensible, open source platform for managing containerized workloads and services.</p>{widget}</main></body></html>"#
            )
        };
        let markdown = |widget: &str| {
            super::super::extract_html(&page(widget), Some("https://kubernetes.io/docs/a/"))
                .unwrap()
                .markdown
        };
        let body = "# Overview\n\nKubernetes is a portable, extensible, open source platform for managing containerized workloads and services.";
        assert_eq!(
            markdown(
                r#"<div id="pre-footer"><h2>Feedback</h2><p class="feedback--prompt">Was this page helpful?</p><button class="feedback--yes">Yes</button><button class="feedback--no">No</button>
                <p class="feedback--response feedback--response__hidden">Thanks for the feedback. Ask it on <a href="https://stackoverflow.com">Stack Overflow</a>.</p></div>"#
            ),
            body
        );
        // A BEM `hidden` modifier hides wherever it stands.
        assert_eq!(
            markdown(r#"<p class="notice notice--hidden">Saved.</p>"#),
            body
        );
        // Screen-reader text and overflow utilities are not hidden; a block of
        // buttons with a link, or with a sentence, is the article's.
        for kept in [
            r#"<p class="u-visually--hidden">Table of results</p>"#,
            r#"<p class="text overflow--hidden">Clipped caption</p>"#,
            r#"<div><p>Try the demo:</p><button>Run</button><button>Reset</button><a href="/demo">Open the demo</a></div>"#,
            r#"<div><p>Pressing either button below restarts the whole cluster and drops every running workload on it.</p><button>Run</button><button>Reset</button></div>"#,
        ] {
            assert_ne!(markdown(kept), body, "{kept}");
        }
    }

    #[test]
    fn an_icon_linking_to_the_feed_is_page_chrome() {
        let feed = |href: &str| {
            let document = Html::parse_fragment(&format!(r#"<a href="{href}">x</a>"#));
            feed_link(element(&document, "a"))
        };
        for href in [
            "/feed.html?utm_source=",
            "/feed/",
            "https://example.com/rss.xml",
            "/atom.xml",
            "/index.xml",
            "/posts.rss",
            "https://feeds.feedburner.com/ruanyifeng",
        ] {
            assert!(feed(href), "{href}");
        }
        for href in [
            "/feedback",
            "/index.html",
            "/news/rss-explained",
            "/docs/atomics",
        ] {
            assert!(!feed(href), "{href}");
        }
        let document = Html::parse_fragment(
            r#"<p><a id="icon" href="/feed.xml"><img src="/rss.png"></a> <a id="text" href="/feed.xml">Subscribe by RSS</a></p>"#,
        );
        assert!(excluded(element(&document, "#icon")));
        assert!(!excluded(element(&document, "#text")));
    }

    #[test]
    fn arxiv_abstract_services_and_lab_tools_are_page_chrome() {
        let page = r#"<html><body><main><div id="abs-outer"><div class="leftcolumn"><h1 class="title">Attention Is All You Need</h1>
            <blockquote class="abstract">The dominant sequence transduction models are based on complex recurrent networks.</blockquote></div>
            <div class="extra-services"><div class="full-text"><h2>Access Paper:</h2><ul><li><a href="/pdf/1">View PDF</a></li></ul></div>
            <div class="bookmarks"><a href="http://www.bibsonomy.org/x"><img src="/bibsonomy.png" alt="BibSonomy"></a></div></div>
            <div id="labstabs"><div class="labstabs" role="tablist"><label>Bibliographic Tools</label><h1>Bibliographic and Citation Tools</h1>
            <input type="checkbox"><span>Bibliographic Explorer Toggle</span></div></div>
            <div class="endorsers"><a href="/auth/show-endorsers/1">Which authors of this paper are endorsers?</a></div></div></main></body></html>"#;
        let markdown = super::super::extract_html(page, Some("https://arxiv.org/abs/1"))
            .unwrap()
            .markdown;
        assert_eq!(
            markdown,
            "# Attention Is All You Need\n\n> The dominant sequence transduction models are based on complex recurrent networks."
        );
    }

    #[test]
    fn furniture_rails_do_not_keep_the_page_around_a_named_article() {
        // A short article beside long recommendation, newsletter and
        // disclaimer rails: the rails are not an introduction to keep.
        let rail = "Recommended reading about other subjects entirely. ".repeat(12);
        let document = Html::parse_document(&format!(
            r#"<body><div class="js-article-content" id="story"><h2>Section</h2><p>The article itself is short.</p></div><div class="recommended-footer"><p>{rail}</p></div><div class="newsletter-box"><p>{rail}</p></div><div class="site-disclaimers"><p>{rail}</p></div></body>"#
        ));
        assert_eq!(select(&document).value().attribute("id"), Some("story"));
        // The same rails' text in unnamed blocks is page text to keep.
        let document = Html::parse_document(&format!(
            r#"<body><div class="js-article-content" id="story"><h2>Section</h2><p>The article itself is short.</p></div><div><p>{rail}</p></div></body>"#
        ));
        assert_eq!(select(&document).value().name(), "body");
    }

    #[test]
    fn the_page_banner_is_chrome_but_a_header_with_a_title_or_inside_an_article_is_not() {
        let document = Html::parse_document(
            r#"<body><header id="site"><h1><a href="/">Site Name</a></h1><p>Business</p><ul><li>Login</li></ul></header>
            <header id="titled"><h1>The Page Title</h1></header>
            <div><header id="nested"><span>Menu</span></header></div>
            <main><header id="in-main"><span>Posted today</span></header></main>
            <article><header id="article-head"><span>By Jane</span></header><p>Text.</p></article>
            <div role="banner" id="role-div">Banner</div>
            <header role="banner" id="role"><h2><span>Logo</span> <a href="/">Home</a></h2></header></body>"#,
        );
        assert!(excluded(element(&document, "#site")));
        assert!(excluded(element(&document, "#nested")));
        assert!(!excluded(element(&document, "#titled")));
        assert!(!excluded(element(&document, "#in-main")));
        assert!(!excluded(element(&document, "#article-head")));
        assert!(!excluded(element(&document, "#role")));
    }

    #[test]
    fn framework_classes_that_hide_an_element_are_chrome_unless_shown_again() {
        let document = Html::parse_document(
            r#"<body><div id="bulma" class="box is-hidden">a</div><div id="module" class="isHidden-x1">b</div>
            <div id="bs" class="d-none">c</div><div id="bs-shown" class="d-none d-lg-flex">d</div>
            <div id="bs-hidden-lg" class="d-block d-lg-none">e</div><div id="hidden-word" class="is-hiddenish">f</div></body>"#,
        );
        assert!(excluded(element(&document, "#bulma")));
        assert!(excluded(element(&document, "#module")));
        assert!(excluded(element(&document, "#bs")));
        assert!(!excluded(element(&document, "#bs-shown")));
        assert!(!excluded(element(&document, "#bs-hidden-lg")));
        assert!(!excluded(element(&document, "#hidden-word")));
    }

    #[test]
    fn a_comment_thread_does_not_keep_the_page_around_an_article() {
        let thread = "<li><p>A reader's comment that says quite a lot about the article.</p></li>"
            .repeat(30);
        let document = Html::parse_document(&format!(
            r#"<body><div><article id="story"><h1>Post</h1><p>The article is a few sentences long and says what it says.</p></article>
            <section id="comments"><ul>{thread}</ul></section></div></body>"#
        ));
        assert_eq!(select(&document).value().attribute("id"), Some("story"));
        // A thread page without a named article keeps its comments.
        let document = Html::parse_document(&format!(
            r#"<body><div id="post"><h1>Post</h1><p>A question.</p></div><section id="comments"><ul>{thread}</ul></section></body>"#
        ));
        assert_eq!(select(&document).value().name(), "body");
    }

    #[test]
    fn a_notice_to_wikipedia_editors_is_chrome() {
        let document = Html::parse_document(
            r#"<main><div class="mw-parser-output"><table class="box-Primary_sources plainlinks metadata ambox ambox-content"><tr><td>This article relies excessively on references to primary sources.</td></tr></table><table class="infobox"><tr><th>Developed by</th><td>John Gruber</td></tr></table><p>Markdown is a markup language.</p></div></main>"#,
        );
        assert!(excluded(element(&document, ".ambox")));
        assert!(!excluded(element(&document, ".infobox")));
    }

    #[test]
    fn site_menus_do_not_keep_the_page_around_a_short_named_article() {
        let menu: String = (0..40)
            .map(|index| {
                format!("<li><a href=\"/section/{index}\">Section number {index}</a></li>")
            })
            .collect();
        let document = Html::parse_document(&format!(
            r#"<body><div class="global-nav"><ul>{menu}</ul></div><div class="article" id="story"><h1>Review</h1><p>A short review of a book.</p></div></body>"#
        ));
        assert_eq!(select(&document).value().attribute("id"), Some("story"));
        // The same words as prose outside the article are page text to keep.
        let prose = "Section number one introduces the story. ".repeat(20);
        let document = Html::parse_document(&format!(
            r#"<body><div><p>{prose}</p></div><div class="article" id="story"><h1>Review</h1><p>A short review of a book.</p></div></body>"#
        ));
        assert_eq!(select(&document).value().name(), "body");
    }

    #[test]
    fn plain_article_names_and_nocontent_rails_choose_the_article() {
        let rail = "Other stories from this site this week. ".repeat(12);
        for name in ["article", "article-text"] {
            let document = Html::parse_document(&format!(
                r#"<body><div class="hero"><a href="/story">Story</a></div><div class="{name}" id="story"><p>The article itself is short.</p></div><div class="panel nocontent"><p>{rail}</p></div></body>"#
            ));
            assert_eq!(
                select(&document).value().attribute("id"),
                Some("story"),
                "{name}"
            );
        }
    }

    #[test]
    fn portfolio_and_multiple_top_level_articles_are_not_reduced_to_one_card() {
        for wrapper in ["main", "body"] {
            let document = Html::parse_document(&format!(
                "<{wrapper}><h1>Career</h1><article><h2>Engineering</h2><p>First career.</p></article><article><h2>Research</h2><p>Second career with longer text.</p></article></{wrapper}>"
            ));
            assert_eq!(select(&document).value().name(), wrapper);
        }
    }

    #[test]
    fn teaser_cards_beside_one_article_do_not_keep_the_page() {
        // An unlabeled grid of cards linking to other articles.
        let body = "The article explains the subject in some detail. ".repeat(8);
        let summary = "A summary of another article on this site. ".repeat(3);
        let cards = |href: &str| {
            (1..=3)
                .map(|n| {
                    format!(r#"<article><a href="{href}{n}"><figure></figure><h2>Other {n}</h2></a><section><p>{summary}</p></section></article>"#)
                })
                .collect::<String>()
        };
        let page = |cards: &str| {
            Html::parse_document(&format!(
                r#"<main><article id="story"><p>{body}</p></article><div class="list"><div>{cards}</div></div></main>"#
            ))
        };
        assert_eq!(
            select(&page(&cards("/article/"))).value().attribute("id"),
            Some("story")
        );
        // Cards linking within this page, and a second full article, are
        // sibling content to keep.
        assert_eq!(select(&page(&cards("#part"))).value().name(), "main");
        let second = format!(r#"<article><h2>Second</h2><p>{summary}</p></article>"#);
        assert_eq!(
            select(&page(&format!("{}{second}", cards("/article/"))))
                .value()
                .name(),
            "main"
        );
    }

    #[test]
    fn main_with_page_h1_above_headingless_article_is_kept() {
        let body = prose(4);
        let document = Html::parse_document(&format!(
            r#"<main><div class="page-title"><h1>UK bank holidays</h1></div><section><article><h2>Upcoming</h2>{body}</article></section></main>"#
        ));
        assert_eq!(select(&document).value().name(), "main");
    }

    #[test]
    fn custom_button_web_components_wrapping_button_are_chrome() {
        let document = Html::parse_document(
            r#"<main><mdn-language-always-redirect-button><button><span></span></button>Always switch to English</mdn-language-always-redirect-button><p>Body.</p></main>"#,
        );
        assert!(excluded(element(
            &document,
            "mdn-language-always-redirect-button"
        )));
    }

    #[test]
    fn named_content_excludes_independent_cta_without_losing_heading() {
        let document = Html::parse_document(
            "<main><section class='blog-post-content'><h1>Release</h1><p>Full release details.</p></section><section class='cta-section'><h2>Work with us</h2><p>Subscribe for updates.</p></section></main>",
        );
        assert!(token(select(&document), "class", "blog-post-content"));
        assert!(excluded(element(&document, ".cta-section")));
        let article = Html::parse_document(
            "<main><article><header><h1>Title outside content wrapper</h1></header><div class='entry-content'><p>Body.</p></div></article></main>",
        );
        assert_eq!(select(&article).value().name(), "article");
    }

    #[test]
    fn substantive_outside_prose_and_link_only_content_survive() {
        let document = Html::parse_document(
            "<main><p>A substantial independent introduction explains every example on this page.</p><article><p>One short example.</p></article><p>The conclusions compare the examples and record independent findings.</p></main>",
        );
        assert_eq!(select(&document).value().name(), "main");
        let links = Html::parse_document(
            "<article><h1>Reading list</h1><ul><li><a href='/one'>Study one</a></li><li><a href='/two'>Study two</a></li></ul></article>",
        );
        assert_eq!(select(&links).value().name(), "article");
        assert!(!excluded(element(&links, "ul")));
    }

    #[test]
    fn external_notes_and_asides_do_not_outweigh_a_short_explicit_article() {
        for notes in [
            "<div class='page__footnotes'><h3>Footnotes</h3><p>First lengthy definition.</p><ul><li>Evidence and further details.</li></ul><p>Second lengthy definition.</p></div>",
            "<section role='doc-endnotes'><p>First lengthy definition.</p><p>Second lengthy definition.</p></section>",
        ] {
            let document = Html::parse_document(&format!(
                "<article id='short'><p>A<sup>1</sup> and B<sup>2</sup>.</p></article><aside><p>Unrelated advertising exceeds the short article.</p><p>More advertising.</p></aside>{notes}"
            ));
            assert_eq!(select(&document).value().attribute("id"), Some("short"));
        }
    }

    #[test]
    fn ancillary_scoring_does_not_delete_article_asides_or_aside_only_pages() {
        let document = Html::parse_document(
            "<main><article><p>Claim.</p><aside><p>An essential caveat within the article.</p></aside></article></main>",
        );
        assert_eq!(select(&document).value().name(), "article");
        assert!(!excluded(element(&document, "aside")));
        let aside = Html::parse_document("<aside><p>The only content on this page.</p></aside>");
        assert_eq!(select(&aside).value().name(), "body");
        assert!(!excluded(element(&aside, "aside")));
    }

    #[test]
    fn github_readme_has_positive_evidence_and_comment_bodies_are_not_candidates() {
        let document = Html::parse_document(
            "<main><div><p>Repository file listing and controls dominate the surrounding layout.</p></div><article class='markdown-body entry-content' itemprop='text'><h1>README</h1><p>Install the package.</p></article></main>",
        );
        assert_eq!(
            select(&document).value().attribute("itemprop"),
            Some("text")
        );
        let discussion = Html::parse_document(
            "<main><p>Repository controls.</p><div data-testid='issue-viewer-container'><h1>Issue title</h1><div class='markdown-body'><p>Problem.</p></div><div class='react-comments-container'><div class='markdown-body'><p>Maintainer's solution.</p></div></div><div data-testid='issue-viewer-metadata-container'>Sidebar controls</div></div></main>",
        );
        assert_eq!(
            select(&discussion).value().attribute("data-testid"),
            Some("issue-viewer-container")
        );
        assert!(!excluded(element(&discussion, ".react-comments-container")));
        assert!(excluded(element(
            &discussion,
            "[data-testid='issue-viewer-metadata-container']"
        )));
    }

    #[test]
    fn hidden_content_cannot_win_selection_and_notes_override_widget_labels() {
        let document = Html::parse_document(
            "<div hidden><article><p>A long hidden candidate must not displace the visible document.</p></article></div><main><p>Visible.</p></main><section role='doc-endnotes' class='related-posts'><p>Referenced note.</p></section>",
        );
        assert_eq!(select(&document).value().name(), "main");
        assert!(!excluded(element(&document, "[role='doc-endnotes']")));
    }

    #[test]
    fn a_tooltip_labels_a_control_and_is_not_page_text() {
        let document = Html::parse_document(
            r#"<body><span><button aria-label="Save"></button><div role="tooltip">Save to Photos</div></span></body>"#,
        );
        assert!(excluded(element(&document, "[role='tooltip']")));
        assert!(!excluded(element(&document, "span")));
    }

    #[test]
    fn navigation_discussion_and_toc_heading_are_not_chrome_by_words_alone() {
        let document = Html::parse_document(
            "<article><h1>Navigation and subscriptions</h1><section id='toc'><h2>Table of contents design</h2><p>Navigation is an accessibility feature.</p></section><div class='comments'><p>Discuss subscribe widgets here.</p></div><aside class='toc-container'><h2>Contents</h2><ol><li><a href='#toc'>Design</a></li></ol></aside></article>",
        );
        assert!(!excluded(element(&document, "#toc")));
        assert!(!excluded(element(&document, ".comments")));
        assert!(excluded(element(&document, ".toc-container")));
    }

    #[test]
    fn defuddle_inspired_chrome_prunes_breadcrumbs_pagination_skip_links_and_ui_leaves() {
        let document = Html::parse_document(
            r##"<body>
                <a id="skip" href="#main-content">Skip to main content</a>
                <a id="real-anchor" href="#main-content">Read the main architecture notes</a>
                <nav id="crumb" aria-label="Breadcrumb"><ol><li><a href="/">Home</a></li><li><a href="/docs">Docs</a></li></ol></nav>
                <div id="pager" class="pagination"><a href="/p/1">Previous</a><a href="/p/3">Next</a></div>
                <div id="prose-pager" class="pagination"><p>Pagination algorithms divide results into pages.</p><a href="/docs">See docs</a></div>
                <p id="loading">Loading...</p>
                <span id="likes">42 Likes</span>
                <p id="prose-likes">The article received 42 likes from readers.</p>
                <div id="copy" class="js-clipboard-copy">Copy</div>
            </body>"##,
        );
        assert!(excluded(element(&document, "#skip")));
        assert!(!excluded(element(&document, "#real-anchor")));
        assert!(excluded(element(&document, "#crumb")));
        assert!(excluded(element(&document, "#pager")));
        assert!(!excluded(element(&document, "#prose-pager")));
        assert!(excluded(element(&document, "#loading")));
        assert!(excluded(element(&document, "#likes")));
        assert!(!excluded(element(&document, "#prose-likes")));
        assert!(excluded(element(&document, "#copy")));
    }

    #[test]
    fn full_article_with_linked_kicker_heading_beats_prevnext_sibling() {
        let prose = "This paragraph explains how the new streaming JSON encoder and decoder improve performance and ergonomics across production services. ".repeat(15);
        let document = Html::parse_document(&format!(
            r#"<body><main><div id="content">
                <div class="Article" data-slug="/blog/jsonv2">
                    <h1 class="small"><a href="/blog/">The Go Blog</a></h1>
                    <h1>A new Go API for JSON</h1>
                    <h2>Introduction</h2>
                    <p>{prose}</p>
                </div>
                <div class="Article prevnext">
                    <p><b>Next article:</b> <a href="/blog/next">Next Post</a></p>
                </div>
            </div></main></body>"#
        ));
        let chosen = select(&document);
        let chosen_text: String = chosen.text().collect();
        assert!(
            chosen_text.contains("A new Go API for JSON")
                && chosen_text.contains("streaming JSON encoder"),
            "full article must not be dropped in favor of tiny prevnext sibling; got: {chosen_text}"
        );
    }

    #[test]
    fn mdn_article_footer_feedback_card_is_cleaned_universally() {
        // Long multi-section MDN page
        let body = prose(4);
        let page = format!(
            r#"<html><body><main><article>
                <h1>AesCtrParams</h1>
                <section>{body}</section>
                <section><h2>See also</h2><ul><li><a href="/docs/a">SubtleCrypto.encrypt()</a></li></ul></section>
                <section id="foot"><div class="article-footer__inner">
                    <h2 id="feedback">Help improve MDN</h2>
                    <mdn-content-feedback locale="en-US">Was this page helpful to you?</mdn-content-feedback>
                    <p>This page was last modified on Dec 15, 2025 by MDN contributors.</p>
                    <a href="https://github.com/mdn/content">View this page on GitHub</a>
                </div></section>
            </article></main></body>"#
        );
        let md = super::super::extract_html(
            &page,
            Some("https://developer.mozilla.org/en-US/docs/Web/API/AesCtrParams"),
        )
        .unwrap()
        .markdown;
        assert!(md.contains("SubtleCrypto.encrypt()"));
        assert!(!md.contains("Help improve MDN"), "got:\n{md}");
        assert!(!md.contains("Was this page helpful"), "got:\n{md}");
        assert!(!md.contains("View this page on GitHub"), "got:\n{md}");

        // Short MDN stub page where the footer is >40% of total words
        let short_page = r#"<html><body><main><article>
            <h1>AesCtrParams</h1>
            <p>The AesCtrParams dictionary represents the object passed into encrypt() when using AES-CTR mode in Web Crypto.</p>
            <section id="foot"><div class="article-footer__inner">
                <h2 id="feedback">Help improve MDN</h2>
                <mdn-content-feedback locale="en-US">Was this page helpful to you?</mdn-content-feedback>
                <p>This page was last modified on Dec 15, 2025 by MDN contributors.</p>
                <a href="https://github.com/mdn/content">View this page on GitHub</a>
            </div></section>
        </article></main></body>"#;
        let short_md = super::super::extract_html(
            short_page,
            Some("https://developer.mozilla.org/en-US/docs/Web/API/AesCtrParams"),
        )
        .unwrap()
        .markdown;
        assert!(short_md.contains("AesCtrParams dictionary"));
        assert!(
            !short_md.contains("Help improve MDN"),
            "short got:\n{short_md}"
        );
        assert!(
            !short_md.contains("View this page on GitHub"),
            "short got:\n{short_md}"
        );
    }

    #[test]
    fn affiliate_qr_sr_and_action_link_guards_preserve_legitimate_content() {
        let page = r#"<html><body><main><article>
            <h1>Order Guide</h1>
            <p>Learn how affiliate links work in our tutorial.</p>
            <p>Sales representatives earn a commission on every completed sale.</p>
            <p>You can <a href="https://twitter.com/intent/tweet?text=hi">Share</a> this guide with your team.</p>
            <div class="qr-code"><img src="/tickets/entry.png" alt="Admission QR code"></div>
            <p><span class="sr-only">−</span>5 degrees</p>
        </article></main></body>"#;
        let md = super::super::extract_html(page, Some("https://example.com/guide/"))
            .unwrap()
            .markdown;
        assert!(md.contains("Learn how affiliate links work"), "got:\n{md}");
        assert!(
            md.contains("Sales representatives earn a commission"),
            "got:\n{md}"
        );
        assert!(md.contains("[Share]("), "got:\n{md}");
        assert!(md.contains("Admission QR code"), "got:\n{md}");
        assert!(md.contains("−"), "got:\n{md}");
    }

    #[test]
    fn aria_hidden_tabindex_print_hidden_pagefind_topic_list_and_tabpanels() {
        let doc = Html::parse_document(
            r##"<html><body>
                <div class="lang-dropdown"><select><option>EN</option></select></div>
                <div data-pagefind-body>
                    <h1>Git Reference</h1>
                    <h2 id="sticky" aria-hidden="true" tabindex="-1">Git Reference</h2>
                    <a id="lightbox" aria-hidden="true" tabindex="-1" href="#img-1"></a>
                    <div id="print-jobs" class="u-hide-print"><p>Jobs widget</p></div>
                    <footer id="dev-foot" class="print-hidden"><p>Actions</p></footer>
                    <div id="topics" data-block="topicList"><div data-testid="topic-list"><h2>Related topics</h2><ul><li><a href="/t/a">A</a></li></ul></div></div>
                    <a role="tab" aria-selected="true" aria-controls="desc">Desc</a>
                    <a role="tab" aria-selected="false" aria-controls="history">History</a>
                    <a role="tab" aria-selected="false" aria-controls="linux-install">Linux</a>
                    <div id="desc" role="tabpanel"><p>Main package description with real prose.</p></div>
                    <div id="history" role="tabpanel"><p>Release 0.1</p></div>
                    <div id="linux-install" role="tabpanel"><pre>curl -LO https://example.com/bin</pre></div>
                </div>
            </body></html>"##,
        );
        let chosen = select(&doc);
        assert!(chosen.value().attribute("data-pagefind-body").is_some());
        assert!(excluded(element(&doc, "#sticky")));
        assert!(excluded(element(&doc, "#lightbox")));
        assert!(excluded(element(&doc, "#print-jobs")));
        assert!(excluded(element(&doc, "#dev-foot")));
        assert!(excluded(element(&doc, "#topics")));
        assert!(!excluded(element(&doc, "#desc")));
        assert!(excluded(element(&doc, "#history")));
        assert!(!excluded(element(&doc, "#linux-install")));
    }
}
