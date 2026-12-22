//! The `word_count` of a document's front matter: the words a reader sees.
//!
//! The count is of the Markdown as written out, not of its source text: link
//! and picture addresses, picture descriptions, comments, HTML tags,
//! reference definitions and code-fence languages are not words. Each CJK
//! character is one word. Other text is counted by word, and a contraction
//! (`don’t`), a hyphenated word, an identifier, a decimal (`5.5`), a grouped
//! number (`490,074`) or a written-out address is one.
//!
//! HTML extraction has its own faster, coarser counter for its thresholds
//! (`formats::heuristic_word_count`); the two are not interchangeable.

use crate::output_profiles::html_entity;
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd, TextMergeStream};
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

/// Words a reader sees in a Markdown body.
pub(crate) fn count_markdown(markdown: &str) -> usize {
    let options = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_FOOTNOTES;
    let mut counter = WordCounter::default();
    let mut picture = 0usize;
    let mut code_block = false;
    let mut hidden_html: Option<&'static str> = None;
    let mut in_wiki_image = false;
    // The lines of an HTML block arrive one by one; a tag can span them.
    let mut html_block: Option<String> = None;
    // Merged, because `_`, `*` or an escape splits a word into several events.
    for event in TextMergeStream::new(Parser::new_ext(markdown, options)) {
        match event {
            Event::Start(Tag::Image { .. }) => picture += 1,
            Event::End(TagEnd::Image) => {
                picture = picture.saturating_sub(1);
                counter.boundary();
            }
            _ if picture > 0 => {}
            Event::Start(Tag::HtmlBlock) => {
                counter.boundary();
                hidden_html = None;
                in_wiki_image = false;
                html_block = Some(String::new());
            }
            Event::End(TagEnd::HtmlBlock) => {
                if let Some(html) = html_block.take() {
                    counter.push_html(&html);
                }
                counter.boundary();
            }
            Event::Html(html) | Event::InlineHtml(html) => match &mut html_block {
                Some(block) => block.push_str(&html),
                None => {
                    if !in_wiki_image {
                        counter.push_inline_html(&html, &mut hidden_html);
                    }
                }
            },
            Event::Text(_) if hidden_html.is_some() => {}
            Event::Code(_) if hidden_html.is_some() => {}
            Event::Text(text) if code_block => counter.push_str(&text),
            Event::Text(text) => counter.push_prose(&text, &mut in_wiki_image),
            Event::Code(text) => {
                if !in_wiki_image {
                    counter.push_str(&text);
                }
            }
            // Inline markup does not end a word: `**Claude**’s` is one.
            Event::Start(Tag::Emphasis | Tag::Strong | Tag::Strikethrough | Tag::Link { .. })
            | Event::End(
                TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough | TagEnd::Link,
            ) => {}
            Event::Start(Tag::CodeBlock(_)) => {
                counter.boundary();
                hidden_html = None;
                in_wiki_image = false;
                code_block = true;
            }
            Event::End(TagEnd::CodeBlock) => {
                counter.boundary();
                code_block = false;
            }
            // Blocks, table cells, breaks, rules, footnote and task marks.
            _ => {
                counter.boundary();
                hidden_html = None;
                in_wiki_image = false;
            }
        }
    }
    counter.words
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum State {
    #[default]
    Outside,
    /// In a word, after a letter.
    Letter,
    /// In a word, after a digit.
    Digit,
    /// After a mark that continues the word if a letter or digit follows.
    Joiner,
    /// After a comma that continues a number if a digit follows.
    DigitComma,
    /// Inside a decomposed Hangul Jamo syllable (leading L, or L+V, or L+V+T).
    HangulL,
    HangulV,
    HangulT,
}

#[derive(Default)]
struct WordCounter {
    words: usize,
    state: State,
}

impl WordCounter {
    fn boundary(&mut self) {
        self.state = State::Outside;
    }

    fn push_str(&mut self, text: &str) {
        let mut rest = text;
        while let Some(ch) = rest.chars().next() {
            if matches!(ch, 'h' | 'H')
                && self.state == State::Outside
                && let Some(length) = bare_url_len(rest)
            {
                self.words += 1;
                rest = &rest[length..];
                continue;
            }
            self.push_char(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }

    /// Text outside code, where `[[target|label]]` is a wikilink (the
    /// `obsidian` profile writes them) and `![[target|caption]]` a picture.
    /// The parser's own wikilink option is not used: it takes the citation
    /// `[[1]](address)` for a wikilink followed by a visible address.
    /// `in_wiki_image` tracks embeds whose caption contains inline emphasis
    /// or code events spanning multiple Markdown text events.
    fn push_prose(&mut self, text: &str, in_wiki_image: &mut bool) {
        let mut rest = text;
        if *in_wiki_image {
            let Some(close) = rest.find("]]") else {
                return;
            };
            *in_wiki_image = false;
            self.boundary();
            rest = &rest[close + 2..];
        }
        while let Some(open) = rest.find("[[") {
            let is_image = rest[..open].ends_with('!');
            let Some(length) = rest[open + 2..].find("]]") else {
                if is_image {
                    self.push_str(&rest[..open - 1]);
                    self.boundary();
                    *in_wiki_image = true;
                    return;
                }
                break;
            };
            let inner = &rest[open + 2..open + 2 + length];
            if is_image {
                self.push_str(&rest[..open - 1]);
                self.boundary();
            } else {
                self.push_str(&rest[..open]);
                self.push_str(inner.split_once('|').map_or(inner, |(_, label)| label));
            }
            rest = &rest[open + 2 + length + 2..];
        }
        self.push_str(rest);
    }

    /// Handle one `Event::InlineHtml`, tracking `<script>` / `<style>` spans
    /// that begin in one inline HTML event and close in a later one.
    fn push_inline_html(&mut self, html: &str, hidden: &mut Option<&'static str>) {
        if let Some(tag) = *hidden {
            if let Some(end) = closing_tag(html, tag) {
                *hidden = None;
                self.boundary();
                if end < html.len() {
                    self.push_inline_html(&html[end..], hidden);
                }
            }
            return;
        }
        let mut rest = html;
        let mut tags_end = true;
        while let Some(at) = rest.find(['<', '&']) {
            self.push_str(&rest[..at]);
            rest = &rest[at..];
            if rest.starts_with('&') {
                if let Some((length, characters)) = html_entity(rest) {
                    for ch in characters.into_iter().filter(|ch| *ch != '\0') {
                        self.push_char(ch);
                    }
                    rest = &rest[length..];
                } else {
                    self.boundary();
                    rest = &rest[1..];
                }
                continue;
            }
            if let Some(comment) = rest.strip_prefix("<!--") {
                self.boundary();
                let Some(end) = comment.find("-->") else {
                    return;
                };
                rest = &comment[end + 3..];
                continue;
            }
            let name = tags_end.then(|| tag_name(rest)).flatten();
            let Some((name, closing)) = name else {
                self.boundary();
                rest = &rest[1..];
                continue;
            };
            if is_boundary_html_tag(name) {
                self.boundary();
            }
            let Some(end) = tag_end(rest) else {
                tags_end = false;
                rest = &rest[1..];
                continue;
            };
            rest = &rest[end..];
            let raw = ["script", "style"]
                .into_iter()
                .find(|raw| !closing && name.eq_ignore_ascii_case(raw));
            if let Some(raw) = raw {
                if let Some(close_end) = closing_tag(rest, raw) {
                    rest = &rest[close_end..];
                } else {
                    *hidden = Some(raw);
                    return;
                }
            }
        }
        self.push_str(rest);
    }

    /// The visible text of one HTML block or inline tag, in linear time: no
    /// tags, comments, scripts or styles, character references decoded.
    fn push_html(&mut self, html: &str) {
        let mut rest = html;
        // Once a tag has no end, no later one is looked for.
        let mut tags_end = true;
        while let Some(at) = rest.find(['<', '&']) {
            self.push_str(&rest[..at]);
            rest = &rest[at..];
            if rest.starts_with('&') {
                if let Some((length, characters)) = html_entity(rest) {
                    for ch in characters.into_iter().filter(|ch| *ch != '\0') {
                        self.push_char(ch);
                    }
                    rest = &rest[length..];
                } else {
                    self.boundary();
                    rest = &rest[1..];
                }
                continue;
            }
            if let Some(comment) = rest.strip_prefix("<!--") {
                self.boundary();
                let Some(end) = comment.find("-->") else {
                    return;
                };
                rest = &comment[end + 3..];
                continue;
            }
            let name = tags_end.then(|| tag_name(rest)).flatten();
            let Some((name, closing)) = name else {
                // A lone `<`, as in `a < b`.
                self.boundary();
                rest = &rest[1..];
                continue;
            };
            if is_boundary_html_tag(name) {
                self.boundary();
            }
            let Some(end) = tag_end(rest) else {
                tags_end = false;
                rest = &rest[1..];
                continue;
            };
            rest = &rest[end..];
            let hidden = ["script", "style"]
                .into_iter()
                .find(|hidden| !closing && name.eq_ignore_ascii_case(hidden));
            if let Some(hidden) = hidden {
                let Some(end) = closing_tag(rest, hidden) else {
                    return;
                };
                rest = &rest[end..];
            }
        }
        self.push_str(rest);
    }

    fn push_char(&mut self, ch: char) {
        match ch {
            'a'..='z' | 'A'..='Z' => self.letter(),
            '0'..='9' => self.digit(),
            '\'' | '-' | '_' | '.' | '@' | '\u{2010}' | '\u{2011}' | '\u{2019}' => {
                self.state = match self.state {
                    State::Letter | State::Digit => State::Joiner,
                    _ => State::Outside,
                };
            }
            ',' if self.state == State::Digit => self.state = State::DigitComma,
            // Soft hyphens and joiners are invisible inside a word.
            '\u{AD}' | '\u{200C}' | '\u{200D}' | '\u{2060}' => {}
            // Halfwidth Katakana voiced/semi-voiced sound marks attach to the preceding kana.
            '\u{FF9E}' | '\u{FF9F}' => {}
            _ if ch.is_ascii() => self.boundary(),
            // Decomposed Hangul Jamo (NFD): L+V(+T) forms one syllable word, matching NFC.
            '\u{1100}'..='\u{115F}' | '\u{A960}'..='\u{A97C}' => {
                self.words += 1;
                self.state = State::HangulL;
            }
            '\u{1160}'..='\u{11A7}' | '\u{D7B0}'..='\u{D7C6}' => {
                if self.state != State::HangulL {
                    self.words += 1;
                }
                self.state = State::HangulV;
            }
            '\u{11A8}'..='\u{11FF}' | '\u{D7CB}'..='\u{D7FB}' => {
                if !matches!(self.state, State::HangulV | State::HangulT) {
                    self.words += 1;
                }
                self.state = State::HangulT;
            }
            _ if is_cjk(ch) => {
                self.words += 1;
                self.boundary();
            }
            // An accent belongs to the letter before it and starts no word.
            _ if is_combining_mark(ch) => {
                if matches!(self.state, State::Joiner | State::DigitComma) {
                    self.boundary();
                }
            }
            _ if ch.is_numeric() => self.digit(),
            _ if ch.is_alphabetic() => self.letter(),
            _ => self.boundary(),
        }
    }

    fn letter(&mut self) {
        self.words += usize::from(matches!(
            self.state,
            State::Outside | State::DigitComma | State::HangulL | State::HangulV | State::HangulT
        ));
        self.state = State::Letter;
    }

    fn digit(&mut self) {
        self.words += usize::from(matches!(
            self.state,
            State::Outside | State::HangulL | State::HangulV | State::HangulT
        ));
        self.state = State::Digit;
    }
}

/// If `text` begins with a bare `http://` or `https://` URL (case-insensitive),
/// return its byte length so the URL counts as a single word rather than one
/// word per path segment. Keeps balanced `(...)` inside URLs intact.
fn bare_url_len(text: &str) -> Option<usize> {
    let scheme_len = if text.len() >= 8 && text.as_bytes()[..8].eq_ignore_ascii_case(b"https://") {
        8
    } else if text.len() >= 7 && text.as_bytes()[..7].eq_ignore_ascii_case(b"http://") {
        7
    } else {
        return None;
    };
    let after_scheme = &text[scheme_len..];
    let mut end = scheme_len;
    let mut has_host_char = false;
    let mut paren_depth = 0usize;
    for (rel, ch) in after_scheme.char_indices() {
        if ch == '(' {
            paren_depth += 1;
        } else if ch == ')' {
            if paren_depth == 0 {
                break;
            }
            paren_depth -= 1;
        } else if ch.is_whitespace()
            || is_cjk(ch)
            || matches!(
                ch,
                '<' | '>' | '"' | '\'' | '`' | ']' | '}' | '\u{3000}'..='\u{303F}'
                    | '\u{FF00}'..='\u{FFEF}'
            )
        {
            break;
        }
        if ch.is_alphanumeric() {
            has_host_char = true;
        }
        end = scheme_len + rel + ch.len_utf8();
    }
    has_host_char.then_some(end)
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch.general_category(),
        GeneralCategory::NonspacingMark | GeneralCategory::SpacingMark
    )
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3005 // 々
            | 0x3007 // 〇
            | 0x3041..=0x3096 // Hiragana letters
            | 0x309D..=0x309F // Hiragana iteration marks & digraph
            | 0x30A1..=0x30FA // Katakana letters (excludes middle dot U+30FB & double hyphen U+30A0)
            | 0x30FC..=0x30FF // Katakana prolonged sound mark & digraph
            | 0x31F0..=0x31FF // Katakana Phonetic Extensions
            | 0xFF66..=0xFF9D // Halfwidth Katakana letters
            | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xAC00..=0xD7AF // Hangul Syllables
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
            | 0x20000..=0x2A6DF // CJK Extension B
            | 0x2A700..=0x2EBEF // CJK Extensions C–F
            | 0x2F800..=0x2FA1F // CJK Compatibility Ideographs Supplement
            | 0x30000..=0x323AF // CJK Extensions G–I
    )
}

fn is_boundary_html_tag(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "address"
            | "article"
            | "aside"
            | "audio"
            | "blockquote"
            | "br"
            | "caption"
            | "dd"
            | "details"
            | "div"
            | "dl"
            | "dt"
            | "figcaption"
            | "figure"
            | "footer"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hr"
            | "iframe"
            | "img"
            | "input"
            | "li"
            | "main"
            | "nav"
            | "ol"
            | "p"
            | "pre"
            | "script"
            | "section"
            | "style"
            | "summary"
            | "svg"
            | "table"
            | "tbody"
            | "td"
            | "tfoot"
            | "th"
            | "thead"
            | "tr"
            | "ul"
            | "video"
    )
}

/// The name of the HTML tag `text` starts with, and whether it is a closing one.
fn tag_name(text: &str) -> Option<(&str, bool)> {
    let rest = text.strip_prefix('<')?;
    let (rest, closing) = match rest.strip_prefix('/') {
        Some(rest) => (rest, true),
        None => (rest, false),
    };
    if !rest.starts_with(|ch: char| ch.is_ascii_alphabetic()) {
        return None;
    }
    let end = rest
        .find(|ch: char| !ch.is_ascii_alphanumeric() && ch != '-')
        .unwrap_or(rest.len());
    rest[end..]
        .starts_with(|ch: char| ch == '>' || ch == '/' || ch.is_ascii_whitespace())
        .then_some((&rest[..end], closing))
}

/// Length of the tag `text` starts with: to the first `>` outside quotes.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (index, byte) in text.bytes().enumerate() {
        match (quote, byte) {
            (Some(open), _) if open == byte => quote = None,
            (None, b'"' | b'\'') => quote = Some(byte),
            (None, b'>') => return Some(index + 1),
            _ => {}
        }
    }
    None
}

/// The offset just past the first `</name>`, in any letter case.
fn closing_tag(text: &str, name: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(found) = text[from..].find("</") {
        let start = from + found + 2;
        // Bytes: the characters after `</` can be of any width.
        let after = text.as_bytes().get(start..start + name.len());
        if after.is_some_and(|after| after.eq_ignore_ascii_case(name.as_bytes())) {
            let rest = &text[start + name.len()..];
            let blank = rest.len() - rest.trim_ascii_start().len();
            if rest[blank..].starts_with('>') {
                return Some(start + name.len() + blank + 1);
            }
        }
        from = start;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_plain(text: &str) -> usize {
        let mut counter = WordCounter::default();
        counter.push_str(text);
        counter.words
    }

    #[test]
    fn excludes_markdown_link_and_image_destinations() {
        let md = "When Anthropic co-founder Sam McCandlish [announced new restrictions Friday](https://www.anthropic.com/news/expanding-safeguards-ai-research) around how the company’s models can be used.\n\n![Getty photo](https://techcrunch.com/wp-content/uploads/2026/10/GettyImages-2295579000.jpg?resize=1200,800)";
        // Visible words: When(1) Anthropic(2) co-founder(3) Sam(4) McCandlish(5)
        // announced(6) new(7) restrictions(8) Friday(9) around(10) how(11) the(12)
        // company’s(13) models(14) can(15) be(16) used(17). Image alt & URL excluded.
        assert_eq!(count_markdown(md), 17);
    }

    #[test]
    fn excludes_reference_definitions_wikilink_images_comments_and_fences() {
        let md = "\
<!-- Page number: 1 -->

# Report Title

Read the [docs][ref] and check [[assets/guide.pdf|the guide]].

![[assets/chart.png|Quarterly revenue chart]]

```typescript
const total_count = 42;
```

- [x] Ship release[^1]

[ref]: https://example.com/very/long/reference/url/path \"Reference Title\"
[^1]: Verified today.

<!-- Page images for reference -->
<!-- ![Page 1](.markitai/screenshots/report.pdf.page0001.jpg) -->
";
        // Report(1) Title(2)
        // Read(3) the(4) docs(5) and(6) check(7) the(8) guide(9)
        // const(10) total_count(11) 42(12)
        // Ship(13) release(14)
        // Verified(15) today(16)
        assert_eq!(count_markdown(md), 16);
    }

    #[test]
    fn keeps_contractions_hyphens_numbers_identifiers_and_unicode_marks_intact() {
        assert_eq!(count_plain("don't Anthropic’s they’ll isn’t"), 4);
        assert_eq!(
            count_plain("co-founder anti-competitive self-improvement"),
            3
        );
        assert_eq!(count_plain("foo--bar 60–90 Opus—one VC/podcaster/Trump"), 9);
        assert_eq!(count_plain("5.5 490,074 v2.0.1 Node.js U.S. end. Next"), 7);
        assert_eq!(count_plain("snake_case __init__ ___ --- '...'"), 2);
        assert_eq!(count_plain("caf\u{00e9} cafe\u{0301}"), 2); // NFC and NFD café
        assert_eq!(count_plain("が か\u{3099}"), 2); // NFC and NFD hiragana
        assert_eq!(count_plain("emoji 🎉🚀 between"), 2);
    }

    #[test]
    fn counts_cjk_extensions_and_mixed_prose_accurately() {
        assert_eq!(count_plain("中文 字数 and English"), 6);
        assert_eq!(count_plain("Rust编程语言"), 5);
        assert_eq!(count_plain("ティム・スウィーニー"), 9); // middle dot excluded
        assert_eq!(count_plain("日々の記録 2026年"), 7); // 々 counted, 2026 one word, 年 one word
        assert_eq!(count_plain("𠀀𪜀𰀀"), 3); // CJK Extensions B, C, G
        assert_eq!(count_plain("한국어 문장입니다"), 8);
    }

    #[test]
    fn counts_bare_and_autolink_urls_as_single_words() {
        assert_eq!(
            count_markdown("See <https://example.com/2026/12/19/a-long-slug> for details."),
            4
        );
        assert_eq!(
            count_markdown("See https://example.com/2026/12/19/a-long-slug for details."),
            4
        );
        assert_eq!(
            count_markdown(
                "[https://x.com/TimSweeneyEpic/status/2134307728604484042](https://x.com/TimSweeneyEpic/status/2134307728604484042)"
            ),
            1
        );
        assert_eq!(count_markdown("请访问https://example.com/path查看"), 6);
    }

    #[test]
    fn handles_html_blocks_comments_entities_and_inline_markup() {
        let md = "\
<table><tr><td>Hello&nbsp;World</td><td>don&#39;t</td></tr></table>
<style>.hero { background: url(https://cdn.example.com/a/b/c.png); }</style>
<script>const ignored = 'not prose';</script>
<!-- multiline
comment ignored
-->

**Anthropic**’s <b>un</b>believable <a id=\"top\"></a> H<sub>2</sub>O<br>Next";
        // Hello(1) World(2) don't(3) Anthropic’s(4) unbelievable(5) H2O(6) Next(7)
        assert_eq!(count_markdown(md), 7);
    }

    #[test]
    fn preserves_word_boundaries_across_markdown_tables() {
        let md = "| Name | Value |\n|---|---|\n| alpha | 100 |\n| beta | 200 |\n";
        assert_eq!(count_markdown(md), 6);
    }

    #[test]
    fn html_scanning_never_splits_a_character() {
        // `&` or `</` followed by multi-byte text, at every byte alignment.
        for pad in ["", "a", "ab", "abc"] {
            let entity = format!("<div>R&{pad}中文中文中文中文中文</div>\n");
            assert!(count_markdown(&entity) >= 10, "{entity}");
            let style = format!("<style>{pad}</中文中文中文</style>\n");
            assert_eq!(count_markdown(&style), 0, "{style}");
            let script = format!("<script>{pad}</é中文中文</script>\n");
            assert_eq!(count_markdown(&script), 0, "{script}");
        }
    }

    #[test]
    fn a_tag_written_over_several_lines_has_no_words() {
        let md =
            "<div\n  class=\"hero banner\"\n  data-note=\"one two three\">\nVisible text\n</div>\n";
        assert_eq!(count_markdown(md), 2);
    }

    #[test]
    fn bracketed_citation_links_count_their_label_only() {
        assert_eq!(count_markdown("Fact[[1]](https://example.com/a/b/c)."), 2);
        assert_eq!(
            count_markdown("Fact [[12]](../notes/long-page_name.html#cite) end"),
            3
        );
    }

    #[test]
    fn a_bare_url_with_markup_characters_is_one_word() {
        assert_eq!(
            count_markdown("See https://example.com/a_b_c/d*e/f~g?x=1&y=2 now"),
            3
        );
    }

    #[test]
    fn inline_markup_escapes_and_invisible_characters_do_not_split_a_word() {
        assert_eq!(
            count_markdown("un**believ**able snake\\_case Zu\u{AD}sammen"),
            3
        );
        assert_eq!(
            count_markdown("[Claude](https://a.test/x)’s me@example.com"),
            2
        );
        assert_eq!(
            count_markdown("r&eacute;sum&eacute; and <b>r&eacute;sum&eacute;</b>"),
            3
        );
    }

    #[test]
    fn code_keeps_double_brackets_as_code() {
        assert_eq!(count_markdown("```sh\nif [[ $a || $b ]]; then\n```"), 4);
    }

    #[test]
    fn unfinished_html_takes_linear_time() {
        // Each shape is quadratic if every `<` scans to the end again.
        for unit in ["<a \"\"", "<a '", "<!-", "<style", "</", "&"] {
            let html = format!("<div>{}", unit.repeat(200_000));
            let start = std::time::Instant::now();
            count_markdown(&html);
            assert!(start.elapsed().as_secs() < 5, "{unit}");
        }
    }

    #[test]
    fn uppercase_url_nfd_hangul_and_inline_raw_elements_count_accurately() {
        assert_eq!(count_markdown("See HTTPS://EXAMPLE.COM/a/b/c now"), 3);
        // NFD Hangul "한글" (2 syllables = 6 Jamo code points) matches NFC count of 2.
        let nfd = "\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF}";
        assert_eq!(count_markdown(nfd), 2);
        // Inline <script> whose body spans across multiple inline events is ignored.
        assert_eq!(
            count_markdown("Before <script>var a = *not_prose*;</script> after"),
            2
        );
        // Embedded wikilink ![[img.png]] spanning emphasis markers does not count as words.
        assert_eq!(count_markdown("Before ![[my_image_file.png]] after"), 2);
    }
}
