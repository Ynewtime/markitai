use crate::{
    Element,
    element_handler::{HandlerResult, Handlers},
    node_util::{get_node_tag_name, get_parent_node},
    options::BulletListMarker,
    serialize_if_faithful,
    text_util::{TrimDocumentWhitespace, concat_strings, indent_text_except_first_line},
};

pub(super) fn list_item_handler(
    handlers: &dyn Handlers,
    element: Element,
) -> Option<HandlerResult> {
    serialize_if_faithful!(handlers, element, 0);
    let content = handlers.walk_children(element.node).content;
    let content = content.trim_start_document_whitespace();
    if let Some(parent) = get_parent_node(element.node)
        && get_node_tag_name(parent) == Some("ol")
    {
        // Marker will be added in the ol handler.
        return Some(concat_strings!("\n", content, "\n").into());
    }

    let marker = match handlers.options().bullet_list_marker {
        BulletListMarker::Asterisk => '*',
        BulletListMarker::Dash => '-',
    };
    let spacing = usize::from(handlers.options().ul_bullet_spacing);
    let mut item = String::with_capacity(2 + spacing + content.len());
    item.push('\n');
    item.push(marker);
    item.extend(std::iter::repeat_n(' ', spacing));
    if content.contains('\n') {
        item.push_str(&indent_text_except_first_line(content, 1 + spacing, true));
    } else {
        item.push_str(content.trim_end_document_whitespace());
    }
    Some(item.into())
}
