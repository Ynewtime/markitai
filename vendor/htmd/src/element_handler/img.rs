use crate::{
    Element,
    element_handler::{HandlerResult, Handlers},
    serialize_if_faithful,
    text_util::{TrimDocumentWhitespace, concat_strings},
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
    // carries nothing. Markdown inline syntax and HTML tag openers in alt text
    // (`\`, `*`, `_`, `` ` ``, `[`, `]`, `<`) are escaped so brackets, emphasis
    // markers, or raw `<img ...>` HTML tags cannot break CommonMark image
    // parsing or inject live HTML into downstream renderers.
    let process_alt = |text: String| {
        let mut escaped = String::with_capacity(text.len());
        let mut wrote_any = false;
        for line in text.split(['\n', '\r']) {
            let line = line.trim_document_whitespace();
            if line.is_empty() {
                continue;
            }
            if wrote_any {
                escaped.push(' ');
            }
            for ch in line.chars() {
                if matches!(ch, '\\' | '*' | '_' | '`' | '[' | ']' | '<') {
                    escaped.push('\\');
                }
                escaped.push(ch);
            }
            wrote_any = true;
        }
        escaped
    };

    // Handle new lines and Markdown escapes in alt
    let alt = alt.map(process_alt);

    // Handle new lines and backslash/quote escapes in title
    let title = title
        .map(|text| super::anchor::escape_title_text(&text, ' '))
        .filter(|title| !title.is_empty());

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

#[cfg(test)]
mod tests {
    #[test]
    fn img_title_escapes_backslashes_before_quotes() {
        let payload = r#"<img src="https://example.test/a.png" alt="pic" title="&#92;&quot;) [extra](https://evil.example) rest">"#;
        assert_eq!(
            crate::convert(payload).unwrap(),
            r#"![pic](https://example.test/a.png "\\\") [extra](https://evil.example) rest")"#,
        );

        let trailing = r#"<img src="https://example.test/a.png" alt="pic" title="trail&#92;">"#;
        assert_eq!(
            crate::convert(trailing).unwrap(),
            r#"![pic](https://example.test/a.png "trail\\")"#,
        );

        let multiline = "<img src=\"a.png\" alt=\"pic\" title=\"line1&#92;\n&quot;line2\">";
        assert_eq!(
            crate::convert(multiline).unwrap(),
            r#"![pic](a.png "line1\\ \"line2")"#,
        );
    }

    #[test]
    fn img_alt_escapes_html_tag_openers_for_single_and_double_quoted_attributes() {
        let single_quoted =
            r#"<img src="x.png" alt='<img src=x onerror=alert(1) a="'> quoted" > more"#;
        let md_single = crate::convert(single_quoted).unwrap();
        assert!(
            md_single.starts_with(r#"![\<img src=x onerror=alert(1) a="](x.png)"#),
            "{md_single}"
        );
        assert!(!md_single.contains("![<img"), "{md_single}");

        let double_quoted =
            r#"<img src="x.png" alt="<img src=x onerror=alert(1) a='"> quoted' > more"#;
        let md_double = crate::convert(double_quoted).unwrap();
        assert!(
            md_double.starts_with(r#"![\<img src=x onerror=alert(1) a='](x.png)"#),
            "{md_double}"
        );
        assert!(!md_double.contains("![<img"), "{md_double}");
    }
}
