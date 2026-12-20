//! Use ordinary Markdown headings as internal destinations where the PDF
//! supplies a visible title. This also works in readers that escape HTML.
//! Unlabelled paragraph targets have no Markdown equivalent and stay exact.
use super::layout::links::{citation_label, is_internal_anchor};
use pulldown_cmark::{Event, LinkType, Options, Parser, Tag, TagEnd};
use std::collections::{BTreeMap, HashMap};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// The heading-ID convention used by GitHub-style readers. Punctuation
/// vanishes, but spaces, existing hyphens and underscores remain distinct.
/// Keep the collision counter for *each* emitted ID, including suffixed ones.
#[derive(Default)]
struct Headings(HashMap<String, usize>);

impl Headings {
    fn next(&mut self, text: &str) -> String {
        let mut base = text.to_lowercase();
        base.retain(|c| {
            matches!(c, ' ' | '-' | '_')
                || matches!(
                    c.general_category_group(),
                    GeneralCategoryGroup::Letter
                        | GeneralCategoryGroup::Number
                        | GeneralCategoryGroup::Mark
                )
        });
        let base = base.replace(' ', "-");
        let mut next = self.0.get(&base).copied().unwrap_or_default();
        let mut id = base.clone();
        while self.0.contains_key(&id) {
            next += 1;
            id = format!("{base}-{next}");
        }
        self.0.insert(base, next);
        self.0.entry(id.clone()).or_default();
        id
    }
}

fn anchors(text: &str) -> (&str, &str) {
    let mut rest = text;
    while let Some((name, tail)) = rest
        .strip_prefix("<a id=\"")
        .and_then(|s| s.split_once("\"></a>"))
    {
        if name.len() > 84 || !is_internal_anchor(&format!("#{name}")) {
            break;
        }
        rest = tail;
    }
    text.split_at(text.len() - rest.len())
}

fn heading(line: &str) -> Option<(&str, &str)> {
    let (prefix, title) = line.split_once(' ')?;
    ((1..=6).contains(&prefix.len()) && prefix.bytes().all(|b| b == b'#'))
        .then_some((prefix, title))
}

fn reference(line: &str) -> Option<(&str, &str)> {
    let (label, entry) = line.strip_prefix("**[")?.split_once("]** ")?;
    (citation_label(label) && !entry.is_empty()).then_some((label, entry))
}

// Some handbooks use linked run-in headings (a bold term followed
// by plain prose on the same line). Keep a separate heading only if
// the PDF supplied a destination and the label is a complete phrase.
fn definition(text: &str) -> Option<(&str, &str)> {
    let stars = if text.starts_with("***") { "***" } else { "**" };
    let (label, tail) = text.strip_prefix(stars)?.split_once(stars)?;
    if !(3..=128).contains(&label.len())
        || label.contains(['*', '[', ']', '<', '>', '\x60'])
        || !label.starts_with(char::is_alphanumeric)
        || !label.ends_with(['.', '?', ':'])
        || (!tail.is_empty() && !tail.starts_with(' '))
    {
        return None;
    }
    Some((label, tail.trim_start()))
}
fn numbered_caption(text: &str) -> Option<String> {
    let (key, rest) = text.split_once(". **")?;
    let (kind, num) = key.split_once(' ')?;
    let caption = rest.strip_suffix("**")?;
    (matches!(kind, "Figure" | "Table")
        && num
            .split('-')
            .all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()))
        && !caption.is_empty()
        && !caption.contains('*'))
    .then(|| format!("{key}. {caption}"))
}

fn caption(text: &str) -> Option<&str> {
    let plain = text.strip_prefix('*')?.strip_suffix('*')?;
    let label = plain.split_once(':').map_or(plain, |(label, _)| label);
    let (kind, n) = label.split_once(' ')?;
    (matches!(kind, "Table" | "Figure") && !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .then_some(plain)
}

// A hanging indent in the bibliography can put the rest of one citation
// in a second paragraph. Require the closing URL and never cross an actual
// section, page, list, caption, code block or subsequent reference.
fn continuation(text: &str, lines: &[&str]) -> usize {
    if text.ends_with('.') || lines.first() != Some(&"") {
        return 0;
    }
    let Some(next) = lines.get(1) else { return 0 };
    if next.is_empty()
        || next.starts_with(['#', '|', '<', '*', '-', ' ', '>', '~', '!', '+'])
        || next.starts_with('\u{60}')
        || next.len() > 2048
    {
        return 0;
    }
    if next.contains("](https://") || next.contains("](http://") {
        2
    } else {
        0
    }
}

// A linked bibliography record has a printed author line and a
// publication year, followed by the title. Reuse that label as the
// destination instead of displaying an HTML id in plain Markdown.
fn author_year(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with(char::is_uppercase) {
        return None;
    }
    for (i, _) in text.match_indices(". ").take(128) {
        if i > 960 {
            break;
        }
        let tail = &text[i + 2..];
        let linked = tail
            .strip_prefix('[')
            .filter(|s| s.contains("](https://") || s.contains("](http://"));
        let Some((year, rest)) = linked.unwrap_or(tail).split_once(". ") else {
            continue;
        };
        let digits = year
            .strip_suffix(|c: char| c.is_ascii_lowercase())
            .unwrap_or(year);
        if digits.len() == 4
            && digits
                .parse::<u16>()
                .is_ok_and(|v| (1400..=2199).contains(&v))
            && !rest.is_empty()
            && !text[..i].contains(['[', ']', '<', '>', '|', '*', '`'])
        {
            if linked.is_some() {
                return Some((&text[..=i], tail));
            }
            return Some((&text[..i + 2 + year.len() + 1], rest));
        }
    }
    None
}

fn prepare(source: &str) -> String {
    let lines: Vec<_> = source.split('\n').collect();
    let mut ranges = Parser::new_ext(source, Options::ENABLE_TABLES)
        .into_offset_iter()
        .filter_map(|(event, span)| {
            matches!(event, Event::Start(Tag::CodeBlock(_)) | Event::Code(_)).then_some(span)
        })
        .peekable();
    let mut out = String::with_capacity(source.len());
    let mut references: Option<usize> = None;
    let mut level = 1;
    let mut at = 0;
    let mut skip = 0;
    for (i, &line) in lines.iter().enumerate() {
        let offset = at;
        at += line.len() + 1;
        if skip > 0 {
            skip -= 1;
            continue;
        }
        if i > 0 {
            out.push('\n');
        }
        while ranges.peek().is_some_and(|r| r.end <= offset) {
            ranges.next();
        }
        if ranges.peek().is_some_and(|r| r.start <= offset) {
            out.push_str(line);
            continue;
        }
        if let Some((hash, title)) = heading(line) {
            level = hash.len();
            let (place, name) = anchors(title);
            if matches!(
                name.trim_matches('*'),
                "References" | "Bibliography" | "Works Cited" | "Literature Cited"
            ) {
                references = Some(hash.len());
            } else if references.is_some_and(|ref_level| hash.len() <= ref_level)
                || name.starts_with("Appendix ")
            {
                references = None;
            }
            if let Some(simple) = name.strip_prefix("**").and_then(|s| s.strip_suffix("**"))
                && !simple.is_empty()
                && !simple.contains("**")
                && !simple.ends_with('#')
            {
                out.push_str(hash);
                out.push(' ');
                out.push_str(place);
                out.push_str(simple);
                continue;
            }
        }
        let (place, name) = anchors(line);
        if !place.is_empty() {
            let subheading = "#".repeat((level + 1).min(6));
            if references.is_some()
                && let Some((label, tail)) = author_year(name)
            {
                out.push_str(&format!("{subheading} {place}{label}\n\n{tail}"));
                continue;
            }
            // A page or column may break between authors or just before
            // the year. Only accept a complete, strictly delimited record.
            // A page boundary must stay in place for page attribution.
            // Leave any further co-authors with the year on the next page.
            if references.is_some()
                && name.ends_with(',')
                && name.len() < 768
                && lines
                    .get(i + 2)
                    .is_some_and(|m| m.starts_with("<!-- Page number: "))
                && lines.get(i + 4).and_then(|s| author_year(s)).is_some()
            {
                out.push_str(&format!("{subheading} {place}{name}"));
                continue;
            }
            if references.is_some()
                && name.ends_with([',', '.'])
                && name.len() < 768
                && lines.get(i + 1) == Some(&"")
                && let Some(next) = lines.get(i + 2)
                && next.len() < 4096
                && !next.starts_with(['<', '|', '#', ' ', '*', '-'])
                && (name.ends_with(',') || next.starts_with(|c: char| c.is_ascii_digit()))
                && let joined = format!("{name} {next}")
                && let Some((label, tail)) = author_year(&joined)
                && label.len() > name.len()
            {
                out.push_str(&format!("{subheading} {place}{label}\n\n{tail}"));
                skip = 2;
                continue;
            }
            if let Some((label, entry)) = reference(name) {
                out.push_str(&format!("{subheading} {place}[{label}]\n\n{entry}"));
                skip = continuation(entry, &lines[i + 1..]);
                if skip > 0 {
                    // A wrap in a DOI or before a capitalized compound is not a word gap.
                    if !((entry.ends_with('/')
                        && entry
                            .rsplit_once(char::is_whitespace)
                            .is_some_and(|(_, p)| p.starts_with("10.")))
                        || (entry.ends_with('-')
                            && lines[i + skip].split_whitespace().next().is_some_and(|w| {
                                w.len() >= 2 && w.chars().all(|c| c.is_ascii_uppercase())
                            })))
                    {
                        out.push(' ');
                    }
                    out.push_str(lines[i + skip]);
                }
                continue;
            }
            if let Some((label, tail)) = definition(name) {
                out.push_str(&format!("{subheading} {place}{label}"));
                if !tail.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(tail);
                }
                continue;
            }
            if let Some((mark, text)) = name.split_once(' ')
                && let Some(n) = ["¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"]
                    .iter()
                    .position(|s| s == &mark)
                && !text.is_empty()
            {
                out.push_str(&format!("{subheading} {place}[{}]\n\n{text}", n + 1));
                continue;
            }
            if let Some((label, tail)) = name.split_once(": ")
                && let Some((kind, num)) = label.split_once(' ')
                && matches!(kind, "Figure" | "Table")
                && (1..=4).contains(&num.len())
                && num.bytes().all(|b| b.is_ascii_digit())
                && !tail.is_empty()
            {
                out.push_str(&format!("{subheading} {place}{label}:\n\n{tail}"));
                continue;
            }
            if let Some(label) = numbered_caption(name) {
                out.push_str(&format!("{subheading} {place}{label}"));
                continue;
            }
            // A wrapped caption may link its last words to the
            // caption itself. Drop just that self-link, keeping the words.
            if let Some((left, right)) = name.rsplit_once(" [*")
                && let Some(first) = caption(left)
                && let Some((tail, dest)) = right
                    .strip_suffix(')')
                    .and_then(|v| v.split_once("*](#pdf-"))
                && !tail.is_empty()
                && !tail.contains(['*', '[', ']'])
                && !dest.is_empty()
                && dest.len() <= 256
                && place.contains(&format!("<a id=\"pdf-{dest}\"></a>"))
            {
                out.push_str(&format!("{subheading} {place}{first} {tail}"));
                continue;
            }
            if let Some(label) = caption(name) {
                out.push_str(&format!("{subheading} {place}{label}"));
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

/// Use parsed offsets so code, quoted tags, image destinations and escaped
/// link examples are never rewritten by a global substitution.
pub(super) fn portable_links(markdown: &mut String) {
    if !markdown.contains("<a id=\"pdf-") || !markdown.contains("](#pdf-") {
        return;
    }
    let source = prepare(markdown);
    let mut headings = Headings::default();
    let mut ids = HashMap::new();
    let mut links = Vec::new();
    let mut edits = BTreeMap::<usize, (usize, String)>::new();
    let mut current = None;
    let mut in_heading = false;
    let mut title = String::new();
    for (event, span) in Parser::new_ext(
        &source,
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH,
    )
    .into_offset_iter()
    {
        let raw = &source[span.clone()];
        match event {
            Event::Start(Tag::Heading { .. }) => {
                title.clear();
                in_heading = true;
                current = heading(raw).map(|(hash, t)| {
                    let (targets, _) = anchors(t);
                    let at = span.start + hash.len() + 1;
                    (at, targets)
                });
            }
            Event::Text(text) | Event::Code(text) if in_heading => title.push_str(&text),
            Event::End(TagEnd::Heading(_)) => {
                in_heading = false;
                let slug = headings.next(&title);
                if let Some((start, targets)) = current.take()
                    && !targets.is_empty()
                    && !slug.is_empty()
                {
                    for name in targets
                        .split("<a id=\"")
                        .skip(1)
                        .filter_map(|t| t.strip_suffix("\"></a>"))
                    {
                        ids.insert(name, (format!("#{slug}"), title.clone()));
                    }
                    edits.insert(start, (start + targets.len(), String::new()));
                }
            }
            Event::Start(Tag::Link {
                link_type: LinkType::Inline,
                dest_url,
                ..
            }) => {
                if let Some((label, url)) = raw.strip_prefix('[').and_then(|s| s.rsplit_once("]("))
                    && let Some(url) = url.strip_suffix(')')
                    && url == dest_url.as_ref()
                {
                    links.push((span, label, url));
                }
            }
            _ => {}
        }
    }
    let mut last_end = 0;
    for (i, (span, label, url)) in links.iter().enumerate() {
        if span.start < last_end {
            continue;
        }
        let mut range = span.clone();
        let mut replacement = None;
        if let Some((target, title)) = url.strip_prefix('#').and_then(|name| ids.get(name)) {
            let (part, value) = precise_link(&source, range.clone(), target, Some(title));
            let overlaps_prior = part.start < last_end
                || edits
                    .range(..=part.start)
                    .next_back()
                    .is_some_and(|(_, (end, _))| *end > part.start);
            if overlaps_prior {
                replacement = Some(format!("[{label}]({target})"));
            } else {
                replacement = Some(value);
                range = part;
            }
        } else if url.contains("#section-") {
            let (part, value) = precise_link(&source, range.clone(), url, None);
            let overlaps_prior = part.start < last_end
                || edits
                    .range(..=part.start)
                    .next_back()
                    .is_some_and(|(_, (end, _))| *end > part.start);
            if !overlaps_prior && value != source[part.clone()] {
                replacement = Some(value);
                range = part;
            }
        } else if label.starts_with(r"\<") {
            if !label.ends_with('>')
                && let Some(after) = source[range.end..].strip_prefix(" >")
                && !after.starts_with('>')
                && let Some(value) = printed_uri(&format!("{label}>"), url)
            {
                range.end += 2;
                last_end = range.end;
                edits.insert(range.start, (range.end, value));
                continue;
            }
            replacement = printed_uri(label, url);
            if replacement.is_none()
                && let Some((next, shown, href)) = links.get(i + 1)
                && url == href
                && next.start >= range.end
                && next.start - range.end <= 4
                && source[range.end..next.start].trim().is_empty()
                && let Some(value) = printed_uri(&format!("{label}{shown}"), url)
            {
                range.end = next.end;
                replacement = Some(value);
            }
        }
        if let Some(value) = replacement {
            last_end = range.end;
            edits.insert(range.start, (range.end, value));
        }
    }
    *markdown = apply_edits(&source, edits);
}

fn apply_edits(source: &str, edits: BTreeMap<usize, (usize, String)>) -> String {
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0;
    for (start, (end, value)) in edits {
        if start < cursor {
            continue;
        }
        out.push_str(&source[cursor..start]);
        out.push_str(&value);
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    out
}

/// A hyperlink box can start in the middle of a dotted section number.
/// The destination itself must confirm every digit before the link moves.
fn precise_link(
    source: &str,
    span: std::ops::Range<usize>,
    target: &str,
    heading: Option<&str>,
) -> (std::ops::Range<usize>, String) {
    let raw = &source[span.clone()];
    let label = raw
        .strip_prefix('[')
        .and_then(|s| s.rsplit_once("]("))
        .map_or("", |(label, _)| label);
    let after = &source[span.end..];
    if let Some(title) = heading {
        if title.starts_with('[')
            && title.ends_with(']')
            && citation_label(&title[1..title.len() - 1])
            && title != label
            && title
                .chars()
                .filter(|c| !c.is_whitespace())
                .eq(label.chars().filter(|c| !c.is_whitespace()))
        {
            return (span, format!("[{title}]({target})"));
        }
        if label.bytes().all(|b| b.is_ascii_digit()) && !label.is_empty() && label.len() <= 10 {
            let word = title
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches('.');
            if let Some(prefix) = word.strip_suffix(label)
                && prefix.ends_with('.')
                && prefix.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                && source[..span.start].ends_with(prefix)
            {
                let start = span.start - prefix.len();
                if !source[..start].ends_with(|c: char| c.is_alphanumeric() || c == '.') {
                    return (start..span.end, format!("[{word}]({target})"));
                }
            }
        }
        if matches!(label, "Table" | "Figure" | "Section")
            && let Some(suffix) = title.strip_prefix(label)
            && let Some(number) = suffix.split_whitespace().next()
            && let n = number.trim_end_matches([':', '.'])
            && n.bytes().all(|b| b == b'.' || b.is_ascii_digit())
            && !n.is_empty()
            && after.starts_with(&format!(" {n}"))
            && let rest_after = &after[n.len() + 1..]
            && !rest_after.starts_with(|c: char| c.is_ascii_digit())
            && !rest_after
                .strip_prefix('.')
                .is_some_and(|tail| tail.starts_with(|c: char| c.is_ascii_digit() || c == '['))
        {
            return (
                span.start..span.end + 1 + n.len(),
                format!("[{label} {n}]({target})"),
            );
        }
    }
    if let Some((_, number)) = target.rsplit_once("#section-")
        && number.len() <= 32
        && number.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && let Some(shown) = label.strip_prefix("Section ")
    {
        if shown.strip_suffix(" of") == Some(number) {
            return (span, format!("[Section {number}]({target}) of"));
        }
        if let Some(suffix) = number.strip_prefix(shown)
            && suffix.starts_with('.')
            && after.starts_with(suffix)
            && let rest_after = &after[suffix.len()..]
            && !rest_after.starts_with(|c: char| c.is_ascii_digit())
            && !rest_after
                .strip_prefix('.')
                .is_some_and(|tail| tail.starts_with(|c: char| c.is_ascii_digit() || c == '['))
        {
            return (
                span.start..span.end + suffix.len(),
                format!("[Section {number}]({target})"),
            );
        }
    }
    (span, format!("[{label}]({target})"))
}

/// Preserve a visibly bracketed URL. Join its fragments only when *every*
/// printed non-space character is accounted for by the original destination.
fn printed_uri(label: &str, target: &str) -> Option<String> {
    if !target.starts_with("https://") && !target.starts_with("http://") {
        return None;
    }
    let inner = label.strip_prefix(r"\<")?.strip_suffix('>')?;
    let flat: String = inner.chars().filter(|c| !c.is_whitespace()).collect();
    if flat.replace(r"\_", "_").replace(r"\*", "*") != target {
        return None;
    }
    Some(format!(r"\<[{}]({target})>", flat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_caption_unlinks_its_own_name_only() {
        let mut text = "## Steps\n\n[Table 1](#pdf-tab)\n\n<a id=\"pdf-tab\"></a>*Table 1: First* [*Value*](#pdf-tab)".to_owned();
        portable_links(&mut text);
        assert!(text.ends_with("### Table 1: First Value"));
        assert!(text.contains("[Table 1](#table-1-first-value)"));
        let different = "<a id=\"pdf-tab\"></a>*Table 1: First* [*Value*](#pdf-next)";
        assert_eq!(prepare(different), different);
    }

    #[test]
    fn only_linked_run_in_definitions_become_subheadings() {
        let mut md="## Travel\n\n[rule](#pdf-terms) and [rates](#pdf-rates)\n\n<a id=\"pdf-terms\"></a>***Travel rules.*** Follow the rules.\n\n<a id=\"pdf-rates\"></a>Table 3-1. **Rates**\n\n**Travel rules.** A second definition.\n\n\x60**Sample.** Unchanged.\x60".to_owned();
        portable_links(&mut md);
        assert_eq!(
            md,
            "## Travel\n\n[rule](#travel-rules) and [rates](#table-3-1-rates)\n\n### Travel rules.\n\nFollow the rules.\n\n### Table 3-1. Rates\n\n**Travel rules.** A second definition.\n\n\x60**Sample.** Unchanged.\x60"
        );
        assert_eq!(definition("**unrelated** emphasis."), None);
        assert_eq!(definition("**Name** and **Date.** First."), None);
    }

    #[test]
    fn heading_aliases_collisions_and_verbatim_blocks() {
        let input = r##"## **Hello, 世界!**

## <a id="pdf-a"></a><a id="pdf-b"></a>**Hello, 世界!**

## <a id="pdf-c"></a>Hello 世界-1

[old](#pdf-a) [alias](#pdf-b) [next](#pdf-c)

    ## <a id="pdf-ignore"></a>Code

    [ignore](#pdf-a)"##;
        let mut result = input.to_string();
        portable_links(&mut result);
        assert_eq!(
            result,
            r##"## Hello, 世界!

## Hello, 世界!

## Hello 世界-1

[old](#hello-世界-1) [alias](#hello-世界-1) [next](#hello-世界-1-1)

    ## <a id="pdf-ignore"></a>Code

    [ignore](#pdf-a)"##
        );
    }

    #[test]
    fn preserve_the_visible_reference_and_keep_ambiguous_targets() {
        let mut input = r##"## Sources

<a id="pdf-label"></a>**[A/2]** First,

last. [\<https://ex.](https://ex.org)[org>](https://ex.org)

<a id="pdf-body"></a>Body text

[[A/ 2]](#pdf-label) and [elsewhere](#pdf-body)"##
            .to_owned();
        portable_links(&mut input);
        assert!(
            input.contains("### [A/2]\n\nFirst, last. \\<[https://ex.org](https://ex.org)>"),
            "{input}"
        );
        assert!(input.contains("[[A/2]](#a2)"));
        assert!(input.contains("<a id=\"pdf-body\"></a>Body text"));
        assert!(input.contains("[elsewhere](#pdf-body)"));
        assert_eq!(printed_uri(r"\<bad url>", "https://example.org/"), None);
    }

    #[test]
    fn widen_only_if_the_destinations_number_matches() {
        let mut input = r##"## <a id="pdf-topic"></a>2.3. Map

See 2.[3](#pdf-topic), not 4.[3](#pdf-topic), [Section 4](https://example.org/#section-4.5).5."##
            .to_owned();
        portable_links(&mut input);
        assert!(input.contains("[2.3](#23-map), not 4.[3](#23-map), [Section 4.5](https://example.org/#section-4.5)."),"{input}");
    }

    #[test]
    fn bibliography_years_and_captions_make_readable_link_targets() {
        let mut md = concat!(
            "# Title\n\nSee [2018a](#pdf-ab) and Table [8](#pdf-data).\n\n",
            "<a id=\"pdf-data\"></a>Table 8: Two labels.\n\n",
            "## References\n\n<a id=\"pdf-ab\"></a>J. Smith and A. Roe. 2018a. Example. *Journal*."
        )
        .to_owned();
        portable_links(&mut md);
        assert!(md.contains("[2018a](#j-smith-and-a-roe-2018a)"), "{md}");
        assert!(md.contains("Table [8](#table-8)"), "{md}");
        assert!(md.contains("### J. Smith and A. Roe. 2018a.\n\nExample. *Journal*."));
        assert!(!md.contains("<a id"));
        assert!(author_year("A paper. 123456. Not a date").is_none());
        assert!(author_year("An author. 2017.").is_none());
    }

    #[test]
    fn printed_url_can_end_just_outside_the_rectangle() {
        let mut md = String::from(
            "## <a id=\"pdf-doc\"></a>Doc\n\n[details](#pdf-doc) [\\<https://example.org/t\\_1](https://example.org/t_1) >. [\\<https://a.com](https://b.com) >.",
        );
        portable_links(&mut md);
        assert!(
            md.contains("\\<[https://example.org/t\\_1](https://example.org/t_1)>."),
            "{md}"
        );
        assert!(md.contains("[\\<https://a.com](https://b.com) >."));
    }

    #[test]
    fn adjacent_links_never_leave_dead_pdf_anchor_and_sibling_headings_exit_references() {
        let mut md = concat!(
            "Summary\n---\n\n",
            "## <a id=\"pdf-sum\"></a>Summary\n\n",
            "## <a id=\"pdf-s1\"></a>Section 1\n\n",
            "## <a id=\"pdf-s12\"></a>1.2 Details\n\n",
            "See [Summary](#pdf-sum) and [Section](#pdf-s1) 1.[2](#pdf-s12).\n\n",
            "## References\n\n",
            "<a id=\"pdf-r1\"></a>A. Roe. 2020. Paper.\n\n",
            "## Acknowledgements\n\n",
            "<a id=\"pdf-bio\"></a>Jane Doe. 2021. She helped with experiments.\n\n",
            "Back to [Roe](#pdf-r1) and [note](#pdf-bio)."
        )
        .to_owned();
        portable_links(&mut md);
        // Setext heading `Summary` must count so the second `## Summary` becomes `#summary-1`.
        assert!(md.contains("[Summary](#summary-1)"), "{md}");
        // Neither `[Section](#pdf-s1)` nor `[2](#pdf-s12)` may drop its rewrite or mis-widen over `1.2`.
        assert!(!md.contains("#pdf-s1"), "{md}");
        assert!(!md.contains("#pdf-s12"), "{md}");
        assert!(
            md.contains("[Section](#section-1) [1.2](#12-details)."),
            "{md}"
        );
        // Sibling `## Acknowledgements` exits `references` mode so Jane Doe's bio is not split into a heading.
        assert!(
            !md.contains("### <a id=\"pdf-bio\"></a>Jane Doe. 2021."),
            "{md}"
        );
        assert!(
            md.contains("<a id=\"pdf-bio\"></a>Jane Doe. 2021. She helped with experiments."),
            "{md}"
        );
    }
}
