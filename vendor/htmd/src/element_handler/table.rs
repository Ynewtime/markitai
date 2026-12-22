use crate::element_handler::element_util::serialize_element;
use crate::element_handler::{Element, HandlerResult, Handlers};
use crate::node_util::{get_node_children, get_node_tag_name, get_parent_node};
use crate::options::TranslationMode;
use crate::serialize_if_faithful;
use crate::text_util::{TrimDocumentWhitespace, concat_strings};
// markitai: reads the scraper tree; children come through `Handlers`.
use crate::NodeRef;
use scraper::Node;

/// Handler for table elements.
///
/// Converts HTML tables to Markdown tables using the pipe syntax:
/// ```text
/// | Header1 | Header2 |
/// | ------- | ------- |
/// | Cell1   | Cell2   |
/// ```
pub(crate) fn table_handler(handlers: &dyn Handlers, element: Element) -> Option<HandlerResult> {
    serialize_if_faithful!(handlers, element, 0);
    if handlers.options().translation_mode == TranslationMode::Pure
        && (!has_explicit_headers(handlers, element.node) || is_inside_table_cell(element.node))
    {
        return handlers.fallback(element);
    }

    // All child table elements must be markdown translated to markdown
    // translate the table in faithful mode.
    // We track markdown translation status manually because we iterate children
    let mut all_children_translated = true;

    // We only need content if we fail to parse the table structure
    // But for now, let's just grab it lazily if needed?
    // Actually, the original code used content.trim().is_empty() check.
    // Let's try to parse first.

    // Extract table rows
    let mut captions: Vec<String> = Vec::new();
    let mut headers: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut has_thead = false;

    // Extract rows and headers from the table structure
    if let Node::Element(_) = element.node.value() {
        for child in get_node_children(handlers, element.node) {
            if let Node::Element(child_element) = child.value() {
                let tag_name = child_element.name();

                match tag_name {
                    "caption" => {
                        if let Some(res) = handlers.handle(child) {
                            captions.push(res.content.trim_document_whitespace().to_string());
                        }
                    }
                    "thead" => {
                        let tr = handlers
                            .node_children(child)
                            .into_iter()
                            .find(|it| get_node_tag_name(*it).is_some_and(|tag| tag == "tr"));

                        let row_node = match tr {
                            Some(tr) => tr,
                            None => child,
                        };

                        has_thead = true;
                        let (cells, translated) = extract_row_cells(handlers, row_node, "th");
                        headers = cells;
                        all_children_translated &= translated;
                        if headers.is_empty() {
                            let (cells, translated) = extract_row_cells(handlers, row_node, "td");
                            headers = cells;
                            all_children_translated &= translated;
                        }
                    }
                    "tbody" | "tfoot" => {
                        for row_node in get_node_children(handlers, child) {
                            if let Node::Element(row) = row_node.value()
                                && row.name() == "tr"
                            {
                                // If no thead is found, use the first th row as header
                                if !has_thead && headers.is_empty() {
                                    let (cells, translated) =
                                        extract_row_cells(handlers, row_node, "th");
                                    headers = cells;
                                    all_children_translated &= translated;
                                    has_thead = !headers.is_empty();

                                    if has_thead {
                                        continue;
                                    }
                                }

                                let (row_cells, translated) =
                                    extract_row_cells(handlers, row_node, "td");
                                all_children_translated &= translated;
                                if !row_cells.is_empty() {
                                    rows.push(row_cells);
                                }
                            }
                        }
                    }
                    "tr" => {
                        // If no thead is found, use the first row as headers
                        if !has_thead && headers.is_empty() {
                            let (cells, translated) = extract_row_cells(handlers, child, "th");
                            headers = cells;
                            all_children_translated &= translated;
                            if headers.is_empty() {
                                let (cells, translated) = extract_row_cells(handlers, child, "td");
                                if !cells.is_empty() {
                                    headers = cells;
                                    all_children_translated &= translated;
                                }
                            }
                            has_thead = !headers.is_empty();
                        } else {
                            let (row_cells, translated) = extract_row_cells(handlers, child, "td");
                            all_children_translated &= translated;
                            if !row_cells.is_empty() {
                                rows.push(row_cells);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if handlers.options().translation_mode == TranslationMode::Faithful && !all_children_translated
    {
        return Some(HandlerResult {
            content: serialize_element(handlers, &element),
            markdown_translated: false,
        });
    }

    // If we didn't find any rows or cells, just return the content as-is
    if rows.is_empty() && headers.is_empty() {
        let content = handlers.walk_children(element.node).content;
        let content = content.trim_matches('\n');
        if content.is_empty() {
            return None;
        }
        return Some(concat_strings!("\n\n", content, "\n\n").into());
    }

    // Determine the number of columns by finding the max column count
    let num_columns = headers
        .len()
        .max(rows.iter().map(|row| row.len()).max().unwrap_or(0));

    if num_columns == 0 {
        let content = handlers.walk_children(element.node).content;
        let content = content.trim_matches('\n');
        if content.is_empty() {
            return None;
        }
        return Some(concat_strings!("\n\n", content, "\n\n").into());
    }

    // Build the Markdown table
    let mut table_md = String::from("\n\n");

    for caption in captions {
        table_md.push_str(&caption);
        table_md.push('\n');
    }

    const MAX_TABLE_PADDING_CHARS: usize = 65_536;
    let col_widths = compute_column_widths(&headers, &rows, num_columns);
    let total_rows = rows.len().saturating_add(usize::from(!headers.is_empty()));
    let row_width_sum: usize = col_widths.iter().copied().fold(0usize, usize::saturating_add);
    let compact = total_rows.saturating_mul(row_width_sum) > MAX_TABLE_PADDING_CHARS;
    let zero_widths = vec![0usize; num_columns];
    let pad_widths: &[usize] = if compact { &zero_widths } else { &col_widths };

    if !headers.is_empty() {
        append_row(&mut table_md, &headers, pad_widths);
        table_md.push('|');
        for &width in &col_widths {
            table_md.push(' ');
            let dashes = if compact { 3 } else { width };
            table_md.extend(std::iter::repeat_n('-', dashes));
            table_md.push_str(" |");
        }
        table_md.push('\n');
    }
    for row in rows {
        append_row(&mut table_md, &row, pad_widths);
    }

    table_md.push('\n');
    Some(table_md.into())
}

fn has_explicit_headers(handlers: &dyn Handlers, node: NodeRef<'_>) -> bool {
    fn visit(handlers: &dyn Handlers, node: NodeRef<'_>, is_root: bool) -> bool {
        for child in get_node_children(handlers, node) {
            if let Node::Element(element) = child.value() {
                let tag_name = element.name();
                if !is_root && tag_name == "table" {
                    continue;
                }
                if matches!(tag_name, "th" | "thead") {
                    return true;
                }
            }

            if visit(handlers, child, false) {
                return true;
            }
        }

        false
    }

    visit(handlers, node, true)
}

fn is_inside_table_cell(node: NodeRef<'_>) -> bool {
    let mut current = get_parent_node(node);

    while let Some(parent) = current {
        if get_node_tag_name(parent).is_some_and(|tag| matches!(tag, "td" | "th")) {
            return true;
        }
        current = get_parent_node(parent);
    }

    false
}

/// Extract cells from a row node
fn extract_row_cells(
    handlers: &dyn Handlers,
    row_node: NodeRef<'_>,
    cell_tag: &str,
) -> (Vec<String>, bool) {
    let mut cells = Vec::new();
    let mut all_translated = true;

    for cell_node in get_node_children(handlers, row_node) {
        if let Node::Element(cell) = cell_node.value()
            && cell.name() == cell_tag
        {
            let Some(res) = handlers.handle(cell_node) else {
                continue;
            };
            if !res.markdown_translated {
                all_translated = false;
            }
            cells.push(res.content);
        }
    }

    (cells, all_translated)
}

/// Column widths use the original trimmed cells. Padding uses the number
/// of characters actually written, after expanding pipes and folding lines.
fn append_row(output: &mut String, row: &[String], col_widths: &[usize]) {
    output.push('|');
    for (i, &width) in col_widths.iter().enumerate() {
        let cell = row.get(i).map_or("", |s| s.trim_document_whitespace());
        output.push(' ');
        let mut written = cell.chars().count();
        let mut start = 0;
        for (idx, byte) in cell.bytes().enumerate() {
            let replacement = match byte {
                b'\n' => " ",
                b'\r' => "",
                b'|' => "&#124;",
                _ => continue,
            };
            output.push_str(&cell[start..idx]);
            output.push_str(replacement);
            written = written - 1 + replacement.len();
            start = idx + 1;
        }
        output.push_str(&cell[start..]);
        output.extend(std::iter::repeat_n(' ', width.saturating_sub(written)));
        output.push_str(" |");
    }
    output.push('\n');
}

fn compute_column_widths(
    headers: &[String],
    rows: &[Vec<String>],
    num_columns: usize,
) -> Vec<usize> {
    let mut widths = vec![0; num_columns];
    for (i, header) in headers.iter().enumerate() {
        widths[i] = header.trim_document_whitespace().chars().count();
    }
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(num_columns) {
            let len = cell.trim_document_whitespace().chars().count();
            if len > widths[i] {
                widths[i] = len;
            }
        }
    }
    widths
}

#[cfg(test)]
mod tests {
    use super::{append_row, compute_column_widths};

    #[test]
    fn padding_uses_rendered_lengths_but_widths_use_unescaped_cells() {
        let row = vec!["\t猫|x \n".into(), " a\r\nb ".into(), "é".into()];
        let widths = compute_column_widths(&row, &[], 4);
        assert_eq!(widths, [3, 4, 1, 0]);
        let mut output = String::new();
        append_row(&mut output, &row, &widths);
        assert_eq!(output, "| 猫&#124;x | a b  | é |  |\n");
    }
}
