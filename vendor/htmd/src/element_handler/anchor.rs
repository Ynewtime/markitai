use std::{borrow::Cow, cell::RefCell};

use crate::{
    Element, ElementHandler,
    element_handler::{HandlerResult, Handlers},
    options::{LinkReferenceStyle, LinkStyle},
    serialize_if_faithful,
    text_util::{StripWhitespace, TrimDocumentWhitespace, concat_strings},
};

pub(super) struct AnchorElementHandler {}

impl AnchorElementHandler {
    thread_local! {
        static LINKS: RefCell<Vec<String>> = const { RefCell::new(vec![]) };
    }
}

impl ElementHandler for AnchorElementHandler {
    fn append(&self) -> Option<String> {
        AnchorElementHandler::LINKS.with(|links| {
            let mut links = links.borrow_mut();
            if links.is_empty() {
                return None;
            }
            let content_len: usize = links.iter().map(String::len).sum();
            let mut result = String::with_capacity(content_len + links.len() + 3);
            result.push_str("\n\n");
            for (index, link) in links.iter().enumerate() {
                if index > 0 {
                    result.push('\n');
                }
                result.push_str(link);
            }
            result.push_str("\n\n");
            links.clear();
            Some(result)
        })
    }

    fn handle(&self, handlers: &dyn Handlers, element: Element) -> Option<HandlerResult> {
        let mut link: Option<&str> = None;
        let mut title: Option<&str> = None;
        // markitai: scraper's (name-ordered) attributes.
        for (name, value) in element.attrs.iter() {
            let name = &name.local;
            if name == "href" {
                link = Some(value)
            } else if name == "title" {
                title = Some(value);
            } else {
                // This is an attribute which can't be translated to Markdown.
                serialize_if_faithful!(handlers, element, 0);
            }
        }

        let Some(link) = link else {
            return Some(handlers.walk_children(element.node));
        };

        // Handle new lines in title
        let title = title.map(process_title);

        let link = escape_link_destination(link);

        let content = handlers.walk_children(element.node).content;
        let md = match handlers.options().link_style {
            LinkStyle::Inlined => {
                self.build_inlined_anchor(&content, &link, title.as_deref(), false)
            }
            LinkStyle::InlinedPreferAutolinks => {
                self.build_inlined_anchor(&content, &link, title.as_deref(), true)
            }
            LinkStyle::Referenced => self.build_referenced_anchor(
                &content,
                &link,
                title,
                &handlers.options().link_reference_style,
            ),
        };

        Some(md.into())
    }
}

impl AnchorElementHandler {
    pub(super) fn new() -> Self {
        Self {}
    }

    fn build_inlined_anchor(
        &self,
        content: &str,
        link: &str,
        title: Option<&str>,
        prefer_autolinks: bool,
    ) -> String {
        if prefer_autolinks && content == link {
            let mut result = String::with_capacity(link.len() + 2);
            result.push('<');
            result.push_str(link);
            result.push('>');
            return result;
        }

        let has_spaces_in_link = link.contains(' ');
        let (content, _) = content.strip_leading_document_whitespace();
        let (content, trailing_whitespace) = content.strip_trailing_document_whitespace();
        let title_len = title.map_or(0, |t| t.len() + 3);
        let trailing_len = trailing_whitespace.map_or(0, str::len);
        let wrapper_len = if has_spaces_in_link { 2 } else { 0 };
        let mut result = String::with_capacity(
            content.len() + link.len() + title_len + trailing_len + wrapper_len + 4,
        );
        result.push('[');
        result.push_str(content);
        result.push_str("](");
        if has_spaces_in_link {
            result.push('<');
        }
        result.push_str(link);
        if has_spaces_in_link {
            result.push('>');
        }
        if let Some(title) = title {
            result.push_str(" \"");
            result.push_str(title);
            result.push('"');
        }
        result.push(')');
        if let Some(trailing_whitespace) = trailing_whitespace {
            result.push_str(trailing_whitespace);
        }
        result
    }

    fn build_referenced_anchor(
        &self,
        content: &str,
        link: &str,
        title: Option<String>,
        style: &LinkReferenceStyle,
    ) -> String {
        AnchorElementHandler::LINKS.with(|links| {
            let title = title
                .as_deref()
                .map_or(String::new(), |t| format!(" \"{t}\""));
            // markitai: wrap referenced destinations containing spaces in `<...>`
            // per CommonMark link reference definitions (matching inlined links).
            let has_spaces_in_link = link.contains(' ');
            let destination = if has_spaces_in_link {
                concat_strings!("<", link, ">")
            } else {
                link.to_string()
            };
            let (current, append) = match style {
                LinkReferenceStyle::Full => {
                    let index = (links.borrow().len() + 1).to_string();
                    (
                        concat_strings!("[", content, "][", index, "]"),
                        concat_strings!("[", index, "]: ", destination, title),
                    )
                }
                LinkReferenceStyle::Collapsed => (
                    concat_strings!("[", content, "][]"),
                    concat_strings!("[", content, "]: ", destination, title),
                ),
                LinkReferenceStyle::Shortcut => (
                    concat_strings!("[", content, "]"),
                    concat_strings!("[", content, "]: ", destination, title),
                ),
            };
            links.borrow_mut().push(append);
            current
        })
    }
}

fn escape_link_destination(link: &str) -> Cow<'_, str> {
    // markitai: a backslash is escaped too, or `a\_b` would read as `a_b`.
    if !link.contains(['(', ')', '\\']) {
        return Cow::Borrowed(link);
    }

    let mut escaped = String::with_capacity(link.len());
    for ch in link.chars() {
        match ch {
            '(' => escaped.push_str("\\("),
            ')' => escaped.push_str("\\)"),
            '\\' => escaped.push_str("\\\\"),
            _ => escaped.push(ch),
        }
    }
    Cow::Owned(escaped)
}

fn process_title(text: &str) -> String {
    escape_title_text(text, '\n')
}

/// markitai: escape literal backslashes before double quotes so a title ending
/// in `\` or containing `\"` cannot terminate a CommonMark double-quoted title
/// and inject extra Markdown destinations. Splits on `\r` as well as `\n` so
/// bare CR characters cannot create blank lines inside a title.
pub(super) fn escape_title_text(text: &str, line_sep: char) -> String {
    let mut result = String::with_capacity(text.len());
    let mut wrote_any = false;

    for line in text.split(['\n', '\r']) {
        let line = line.trim_document_whitespace();
        if line.is_empty() {
            continue;
        }
        if wrote_any {
            result.push(line_sep);
        }
        for ch in line.chars() {
            if matches!(ch, '\\' | '"') {
                result.push('\\');
            }
            result.push(ch);
        }
        wrote_any = true;
    }

    result
}

#[cfg(test)]
mod tests {
    use crate::{
        HtmlToMarkdown,
        options::{LinkReferenceStyle, LinkStyle, Options},
    };

    #[test]
    fn title_escapes_backslashes_before_quotes_in_inlined_and_referenced_links() {
        let payload = r#"<a href="https://example.test/x" title="&#92;&quot;) [extra](https://evil.example) rest">example</a>"#;
        assert_eq!(
            crate::convert(payload).unwrap(),
            r#"[example](https://example.test/x "\\\") [extra](https://evil.example) rest")"#,
        );

        let trailing = r#"<a href="https://example.test/x" title="ends with &#92;">example</a>"#;
        assert_eq!(
            crate::convert(trailing).unwrap(),
            r#"[example](https://example.test/x "ends with \\")"#,
        );

        let multi = r#"<a href="https://example.test/x" title="a&#92;&#92;&quot;b">example</a>"#;
        assert_eq!(
            crate::convert(multi).unwrap(),
            r#"[example](https://example.test/x "a\\\\\"b")"#,
        );

        for style in [
            LinkReferenceStyle::Full,
            LinkReferenceStyle::Collapsed,
            LinkReferenceStyle::Shortcut,
        ] {
            let converter = HtmlToMarkdown::builder()
                .options(Options {
                    link_style: LinkStyle::Referenced,
                    link_reference_style: style,
                    ..Default::default()
                })
                .build();
            let md = converter.convert(payload).unwrap();
            assert!(
                md.contains(
                    r#": https://example.test/x "\\\") [extra](https://evil.example) rest""#
                ),
                "{md}"
            );
        }

        // Bare carriage returns cannot inject blank lines inside a title.
        let cr = r#"<a href="https://example.test/x" title="a&#13;&#13;b">example</a>"#;
        assert_eq!(
            crate::convert(cr).unwrap(),
            "[example](https://example.test/x \"a\nb\")",
        );
    }
}
