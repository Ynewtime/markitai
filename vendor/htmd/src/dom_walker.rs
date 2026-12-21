// markitai: walks the scraper tree through the conversion's `Walker`, which
// records the merges upstream made by editing its `Rc` tree (`can_combine`
// moved there).
use phf::phf_set;
use scraper::Node;
use std::borrow::Cow;

use crate::{
    Element, NodeRef,
    element_handler::{Handler, Walker},
};

use super::{
    options::TranslationMode,
    text_util::{
        TrimDocumentWhitespace, compress_whitespace, index_of_markdown_ordered_item_dot,
        is_markdown_atx_heading,
    },
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Leading {
    Keep,
    /// Suppress an initial collapsed space in a block's text.
    Spaces,
    /// The start of a streamed wrapper's trimmed body, across child boundaries.
    Whitespace,
}

impl Leading {
    pub(crate) fn for_parent(is_block: bool) -> Self {
        if is_block { Self::Spaces } else { Self::Keep }
    }

    fn trim(self, text: &str) -> &str {
        if self == Self::Whitespace {
            text.trim_start()
        } else {
            text
        }
    }
}

pub(crate) fn walk_node(
    node: NodeRef<'_>,
    output: &mut String,
    handlers: &Walker<'_>,
    parent_tag: Option<&str>,
    leading: Leading,
    is_pre: bool,
) -> bool {
    let mut markdown_translated = true;
    match node.value() {
        // markitai: a fragment root (a parsed fragment) walks as a document.
        Node::Document | Node::Fragment => {
            let _ = walk_children(node, output, handlers, Leading::Spaces, false);
            trim_output_end(output);
        }

        Node::Text(_) => {
            let text = handlers.text(node);
            if is_pre {
                if parent_tag == Some("pre") && text.starts_with(['`', '~']) {
                    output.push('\\');
                }
                output.push_str(leading.trim(&text));
            } else {
                append_text(output, &text, leading);
            }
        }

        Node::Element(element) => {
            // Visit this element.
            let tag = element.name();
            let attrs = &element.attrs;
            let registered = handlers.handlers.by_tag.get(tag);
            let handler = registered.and_then(|handlers| handlers.last()).copied();
            let child_pre =
                || is_pre || (parent_tag.is_none() && crate::element_handler::is_inside_pre(node));

            if matches!(handler, Some(Handler::BlockWrapper)) {
                walk_block_wrapper(node, output, handlers, tag, child_pre());
                // Like HandlerResult::from(String), even with HTML children.
                return true;
            }

            if tag == "span"
                && handlers.handlers.options.translation_mode == TranslationMode::Pure
                && registered.is_some_and(|handlers| handlers.len() == 1)
                && !is_math_span(attrs)
            {
                let is_pre = child_pre();
                // A span around a single text node needs no child buffer.
                // Read through the walker to include any merged siblings.
                if let Some(child) = node.first_child()
                    && child.next_sibling().is_none()
                    && child.value().is_text()
                {
                    let text = handlers.text(child);
                    if is_pre {
                        output.push_str(leading.trim(text.trim_matches('\n')));
                    } else {
                        let leading = if leading == Leading::Spaces {
                            Leading::Keep
                        } else {
                            leading
                        };
                        append_text(output, &text, leading);
                    }
                    return true;
                }
                let mut content = String::new();
                let markdown_translated =
                    walk_children(node, &mut content, handlers, Leading::Keep, is_pre);
                let end = content.trim_end_matches('\n').len();
                content.truncate(end);
                if content.starts_with('\n') {
                    append_normalized_slice(
                        output,
                        leading.trim(content.trim_start_matches('\n')),
                        is_pre,
                    );
                } else {
                    append_normalized_content(output, content, is_pre, leading);
                }
                return markdown_translated;
            }

            if handlers.handlers.options.translation_mode == TranslationMode::Pure
                && handler.is_none()
            {
                let mut content = String::new();
                let is_pre = child_pre();
                let markdown_translated = walk_children(
                    node,
                    &mut content,
                    handlers,
                    Leading::for_parent(is_block_element(tag)),
                    is_pre,
                );
                append_normalized_content(output, content, is_pre, leading);
                return markdown_translated;
            }

            let res = handlers.handle_element(
                handler,
                Element {
                    node,
                    tag,
                    attrs,
                    markdown_translated: true,
                    skipped_handlers: 0,
                },
            );

            if let Some(res) = res {
                markdown_translated = res.markdown_translated;
                append_normalized_content(output, res.content, is_pre, leading);
            }
        }

        Node::Comment(comment) => {
            if handlers.handlers.options.translation_mode == TranslationMode::Faithful {
                output.push_str("<!--");
                output.push_str(&comment.comment);
                output.push_str("-->");
            }
        }
        Node::Doctype(_) => {}
        Node::ProcessingInstruction(_) => unreachable!(),
    }

    markdown_translated
}

fn is_math_span(attrs: &scraper::node::Attributes) -> bool {
    attrs.len() == 1
        && attrs.iter().next().is_some_and(|(name, value)| {
            &*name.local == "class"
                && matches!(value.as_ref(), "math math-inline" | "math math-display")
        })
}

fn is_plain_text(text: &str) -> bool {
    let mut previous_was_space = false;
    for byte in text.bytes() {
        match byte {
            b'\\' | b'*' | b'_' | b'`' | b'[' | b']' | b'<' => return false,
            b' ' => {
                if previous_was_space {
                    return false;
                }
                previous_was_space = true;
            }
            b'\t' | b'\n' | b'\r' | 0x0C => return false,
            _ => previous_was_space = false,
        }
    }

    true
}

/// The prefix leaves two line feeds immediately before the body. While
/// the body is empty, joining or collapsing whitespace can only affect
/// bytes that trim_start would discard. Once text arrives the usual
/// sibling rules apply, and only the body's suffix needs truncating.
pub(crate) fn walk_block_wrapper(
    node: NodeRef<'_>,
    output: &mut String,
    handlers: &Walker<'_>,
    tag: &str,
    is_pre: bool,
) {
    let first = output.is_empty();
    if !output.ends_with('\n') {
        output.push_str("\n\n");
    } else if !output.ends_with("\n\n") {
        output.push('\n');
    }
    let start = output.len();
    let is_pre = is_pre || matches!(tag, "pre" | "code");
    walk_children(node, output, handlers, Leading::Whitespace, is_pre);
    let end = start + output[start..].trim_end().len();
    output.truncate(end);
    // An empty wrapper's four newlines are one run, normalized as a
    // whole unless this is the first result in an empty buffer.
    if first || end > start {
        output.push_str("\n\n");
    }
}

pub(crate) fn walk_children(
    node: NodeRef<'_>,
    output: &mut String,
    handlers: &Walker<'_>,
    mut leading: Leading,
    is_pre: bool,
    // Return value: `markdown_translated`.
) -> bool {
    // Combine similar adjacent blocks.
    // markitai: recorded by the walker rather than edited into the tree.
    handlers.combine_children(node);

    let tag = crate::node_util::get_node_tag_name(node);
    let mut markdown_translated = true;
    for child in handlers.children(node) {
        let is_block = match child.value() {
            Node::Element(element) => is_block_element(element.name()),
            _ => false,
        };

        if is_block {
            // Trim trailing spaces for the previous element
            trim_output_end_spaces(output);
        }

        let output_len = output.len();

        markdown_translated &= walk_node(child, output, handlers, tag, leading, is_pre);

        if output.len() > output_len {
            // Something was appended, update the flag
            leading = Leading::for_parent(is_block);
        }
    }

    markdown_translated
}

/// Normalizes content before adding to output by:
/// 1. Collapsing excessive newlines (max 2 consecutive newlines)
/// 2. Collapsing adjacent spaces between inline elements (when not in pre context)
fn append_normalized_content(output: &mut String, content: String, is_pre: bool, leading: Leading) {
    if output.is_empty() {
        *output = content;
    } else {
        append_normalized_slice(output, leading.trim(&content), is_pre);
    }
}

fn append_normalized_slice(output: &mut String, content: &str, is_pre: bool) {
    // Only skip the overlapping prefix. Removing it from an owned String
    // would shift the whole child subtree before copying it into output.
    let content = if content.starts_with('\n') {
        let available = if output.ends_with("\n\n") {
            0
        } else if output.ends_with('\n') {
            1
        } else {
            2
        };
        let leading = content.len() - content.trim_start_matches('\n').len();
        &content[leading.saturating_sub(available)..]
    } else if !is_pre && output.ends_with(' ') {
        content.strip_prefix(' ').unwrap_or(content)
    } else {
        content
    };
    output.push_str(content);
}

fn trim_output_end(output: &mut String) {
    let trimmed_len = output.trim_end_document_whitespace().len();
    output.truncate(trimmed_len);
}

fn trim_output_end_spaces(output: &mut String) {
    let trimmed_len = output.trim_end_matches(' ').len();
    output.truncate(trimmed_len);
}

/// Append non-preformatted text. Structural Markdown escapes depend on the
/// original prefix: "1. " starts a list, but "1.\t" and " 1. " do not.
fn append_text(output: &mut String, text: &str, leading: Leading) {
    let Some(&first) = text.as_bytes().first() else {
        return;
    };
    let escape_at = match first {
        b'=' | b'~' | b'>' => Some(0),
        b'-' | b'+' if text.as_bytes().get(1) == Some(&b' ') => Some(0),
        b'#' if is_markdown_atx_heading(text) => Some(0),
        b'0'..=b'9' => index_of_markdown_ordered_item_dot(text),
        _ => None,
    };

    // Indentation between elements often makes up an entire text node.
    // Collapse it without allocating a temporary single-space String.
    let text = if leading == Leading::Whitespace {
        // Structural escapes are decided on the original prefix above.
        text.trim_start()
    } else if first.is_ascii_whitespace() {
        if leading == Leading::Keep && !output.ends_with(' ') {
            output.push(' ');
        }
        text.trim_ascii_start()
    } else {
        text
    };
    if text.is_empty() {
        return;
    }
    if escape_at.is_none() && is_plain_text(text) {
        output.push_str(text);
        return;
    }

    // The part before a structural escape has no whitespace or Markdown
    // specials, so the byte offset survives whitespace compression.
    let text = compress_whitespace(text);
    output.reserve(text.len() + 8);
    let text = if let Some(index) = escape_at {
        output.push_str(&text[..index]);
        output.push('\\');
        &text[index..]
    } else {
        text.as_ref()
    };

    // Write unchanged UTF-8 runs directly into the destination.
    let before = output.len();
    let mut start = 0;
    for (index, byte) in text.bytes().enumerate() {
        if matches!(byte, b'\\' | b'*' | b'_' | b'`' | b'[' | b']') {
            output.push_str(&text[start..index]);
            output.push('\\');
            start = index;
        }
    }
    output.push_str(&text[start..]);

    // HTML escaping must follow Markdown escaping so its inserted
    // backslashes aren't escaped again. Only rewrite affected nodes.
    if let Cow::Owned(escaped) = crate::html_escape::escape_html(Cow::Borrowed(&output[before..])) {
        output.truncate(before);
        output.push_str(&escaped);
    }
}

// This is taken from the
// [CommonMark spec](https://spec.commonmark.org/0.31.2/#html-blocks).
static BLOCK_ELEMENTS: phf::Set<&'static str> = phf_set! {
    "address",
    "article",
    "aside",
    "base",
    "basefont",
    "blockquote",
    "body",
    "caption",
    "center",
    "col",
    "colgroup",
    "dd",
    "details",
    "dialog",
    "dir",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "frame",
    "frameset",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "head",
    "header",
    "hr",
    "html",
    "iframe",
    "legend",
    "li",
    "link",
    "main",
    "menu",
    "menuitem",
    "nav",
    "noframes",
    "ol",
    "optgroup",
    "option",
    "p",
    "param",
    "pre",
    "script",
    "search",
    "section",
    "style",
    "summary",
    "table",
    "tbody",
    "td",
    "textarea",
    "tfoot",
    "th",
    "thead",
    "title",
    "tr",
    "track",
    "ul",
};

pub(crate) fn is_block_element(tag: &str) -> bool {
    BLOCK_ELEMENTS.contains(tag)
}

#[cfg(test)]
mod tests {
    use super::{Leading, append_text};

    #[test]
    fn text_escapes_use_the_original_prefix_before_collapsing_whitespace() {
        for (input, expected) in [
            ("2½.  *item* \t<tag>", r"2½\. \*item\* \<tag>"),
            ("2.\titem", "2. item"),
            (" \t# heading", "# heading"),
            ("# heading", r"\# heading"),
            ("<![CDATA[π]]>", r"<!\[CDATA\[π\]\]>"),
            ("\n\t\u{000b}\u{a0} \u{000c}é", "\u{000b}\u{a0} é"),
        ] {
            let mut output = String::new();
            append_text(&mut output, input, Leading::Spaces);
            assert_eq!(output, expected, "{input:?}");
        }
    }

    #[test]
    fn single_text_spans_join_at_spaces_and_preserve_preformatted_content() {
        let html = "<p>a <span>\n\tb*</span>  c</p><pre>x<span>\n  *raw*  \n</span>y</pre>";
        assert_eq!(crate::convert(html).unwrap(), "a b\\* c\n\nx  *raw*  y");
    }
}
