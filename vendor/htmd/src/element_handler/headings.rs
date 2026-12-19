use crate::{
    Element,
    element_handler::{HandlerResult, Handlers},
    options::HeadingStyle,
    serialize_if_faithful,
    text_util::TrimDocumentWhitespace,
};

pub(super) fn headings_handler(handlers: &dyn Handlers, element: Element) -> Option<HandlerResult> {
    serialize_if_faithful!(handlers, element, 0);
    let level = element.tag.chars().nth(1).unwrap() as u32 - '0' as u32;
    let content = handlers.walk_children(element.node).content;
    let content = content.trim_document_whitespace();
    let content = content.trim_matches('\n');

    let mut result = String::from("\n\n");
    if (level == 1 || level == 2) && handlers.options().heading_style == HeadingStyle::Setex {
        // Use the Setext heading style for h1 and h2
        result.push_str(content);
        result.push('\n');
        let ch = if level == 1 { "=" } else { "-" };
        result.push_str(&ch.repeat(content.chars().count()));
        result.push_str("\n\n");
    } else {
        result.push_str(&"#".repeat(level as usize));
        result.push(' ');
        // Inside an ATX heading (`# ...`), a leading `1. ` can never start an
        // ordered list, so undo the list-marker dot escape added by the text
        // walker while leaving literally written `1\. ` (`1\\. `) intact.
        let bytes = content.as_bytes();
        let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        if (1..=9).contains(&digits) && content[digits..].starts_with("\\. ") {
            result.push_str(&content[..digits]);
            result.push_str(&content[digits + 1..]);
        } else {
            result.push_str(content);
        }
        result.push_str("\n\n");
    }
    Some(result.into())
}
