use crate::{
    Element,
    element_handler::{HandlerResult, Handlers},
    serialize_if_faithful,
    text_util::{JoinOnStringIterator, TrimDocumentWhitespace, concat_strings},
};

pub(super) fn img_handler(handlers: &dyn Handlers, element: Element) -> Option<HandlerResult> {
    let mut link: Option<String> = None;
    let mut alt: Option<String> = None;
    let mut title: Option<String> = None;
    // markitai: scraper's attributes come in name order, so of `href` and
    // `src` (both the link) `src` wins whatever the source order.
    for (name, value) in element.attrs.iter() {
        let name = &name.local;
        if name == "href" {
            link = Some(value.to_string())
        } else if name == "src" {
            link = Some(value.to_string());
        } else if name == "alt" {
            alt = Some(value.to_string());
        } else if name == "title" {
            title = Some(value.to_string());
        } else {
            serialize_if_faithful!(handlers, element, 0);
        }
    }

    link.as_ref()?;

    // markitai: the lines of an alt text or title are one sentence wrapped in
    // the source, so they join with a space (upstream kept the line breaks,
    // which end an image's text at its first line once the output is
    // repaired as prose), and an empty title is no title: `![](a.png "")`
    // carries nothing. Markdown inline syntax in alt text (`\`, `*`, `_`,
    // `` ` ``, `[`, `]`) is escaped so brackets and emphasis markers cannot
    // break CommonMark image parsing.
    let process_alt = |text: String| {
        let mut escaped = String::with_capacity(text.len());
        let mut wrote_any = false;
        for line in text.lines() {
            let line = line.trim_document_whitespace();
            if line.is_empty() {
                continue;
            }
            if wrote_any {
                escaped.push(' ');
            }
            for ch in line.chars() {
                if matches!(ch, '\\' | '*' | '_' | '`' | '[' | ']') {
                    escaped.push('\\');
                }
                escaped.push(ch);
            }
            wrote_any = true;
        }
        escaped
    };

    let process_title = |text: String| {
        text.lines()
            .map(|line| line.trim_document_whitespace().replace('"', "\\\""))
            .filter(|line| !line.is_empty())
            .join(" ")
    };

    // Handle new lines and Markdown escapes in alt
    let alt = alt.map(process_alt);

    // Handle new lines in title
    let title = title.map(process_title).filter(|title| !title.is_empty());

    // markitai: a backslash is escaped first, or `a\_b` would read as `a_b`.
    let link = link.map(|text| {
        text.replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)")
    });

    let has_spaces_in_link = link.as_ref().is_some_and(|link| link.contains(' '));

    let md = concat_strings!(
        "![",
        alt.as_ref().unwrap_or(&String::new()),
        "](",
        if has_spaces_in_link { "<" } else { "" },
        link.as_ref().unwrap_or(&String::new()),
        if has_spaces_in_link { ">" } else { "" },
        title
            .as_ref()
            .map_or(String::new(), |t| concat_strings!(" \"", t, "\"")),
        ")"
    );
    Some(md.into())
}
