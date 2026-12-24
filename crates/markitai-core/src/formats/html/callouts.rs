//! Callouts and alerts as Obsidian-style blockquotes, as the reference's web
//! extraction renders them: Obsidian callouts, GitHub alerts, Docusaurus
//! admonitions, VitePress custom blocks, MDN notecards, Bootstrap alerts,
//! callout asides and Hugo/Docsy admonitions.
use super::Attribute;
use scraper::{ElementRef, Node};

const ADMONITION_TYPES: [&str; 14] = [
    "info",
    "warning",
    "note",
    "tip",
    "danger",
    "caution",
    "important",
    "abstract",
    "success",
    "question",
    "failure",
    "bug",
    "example",
    "quote",
];

const VITEPRESS_TYPES: [&str; 7] = [
    "tip", "info", "warning", "danger", "details", "caution", "note",
];

const MDN_NOTECARD_TYPES: [&str; 4] = ["note", "warning", "deprecated", "experimental"];

pub(super) struct Callout<'a> {
    pub kind: String,
    pub fold: &'static str,
    pub title: String,
    /// Whose children form the body; its own hidden state is the fold state.
    pub content: ElementRef<'a>,
    /// A title element inside the body that the marker replaces.
    pub omit: Option<ElementRef<'a>>,
}

fn classes<'a>(element: ElementRef<'a>) -> impl Iterator<Item = &'a str> {
    element
        .value()
        .attribute("class")
        .unwrap_or("")
        .split_whitespace()
}

fn has_class(element: ElementRef<'_>, class: &str) -> bool {
    classes(element).any(|value| value == class)
}

/// `prefix` followed by word characters at the start of a class, as the
/// reference's `re.match(r"prefix(\w+)")` reads it.
fn class_suffix<'a>(class: &'a str, prefix: &str, ignore_case: bool) -> Option<&'a str> {
    let head = class.get(..prefix.len())?;
    let matches = if ignore_case {
        head.eq_ignore_ascii_case(prefix)
    } else {
        head == prefix
    };
    if !matches {
        return None;
    }
    let rest = &class[prefix.len()..];
    let end = rest
        .char_indices()
        .find(|(_, ch)| !(ch.is_alphanumeric() || *ch == '_'))
        .map_or(rest.len(), |(index, _)| index);
    (end > 0).then(|| &rest[..end])
}

fn descendants_with_class<'a>(
    element: ElementRef<'a>,
    wanted: &'a [&'a str],
) -> impl Iterator<Item = ElementRef<'a>> + 'a {
    element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .filter(move |node| wanted.iter().any(|class| has_class(*node, class)))
}

/// Visible text pieces, each stripped, joined by `separator`.
fn text(element: ElementRef<'_>, separator: &str) -> String {
    element
        .descendants()
        .filter_map(|node| match node.value() {
            Node::Text(text) => Some(text.trim()),
            _ => None,
        })
        .filter(|piece| !piece.is_empty())
        .collect::<Vec<_>>()
        .join(separator)
}

fn obsidian(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if element.value().name() != "div" || !has_class(element, "callout") {
        return None;
    }
    let kind = element.value().attribute("data-callout")?;
    let content = element
        .children()
        .filter_map(ElementRef::wrap)
        .find(|child| child.value().name() == "div" && has_class(*child, "callout-content"))?;
    let kind = if !kind.is_empty()
        && kind
            .chars()
            .all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '-')
    {
        kind.to_owned()
    } else {
        "note".to_owned()
    };
    let title = descendants_with_class(element, &["callout-title-inner"])
        .next()
        .map(|title| text(title, " "))
        .unwrap_or_default();
    let fold = match element.value().attribute("data-callout-fold") {
        Some("-") => "-",
        Some("+") => "+",
        _ if has_class(element, "is-collapsed") => "-",
        _ if has_class(element, "is-collapsible") => "+",
        _ => "",
    };
    Some(Callout {
        kind,
        fold,
        title,
        content,
        omit: None,
    })
}

fn github(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "markdown-alert") {
        return None;
    }
    let kind = classes(element)
        .find_map(|class| class_suffix(class, "markdown-alert-", false))
        .map_or("note".to_owned(), str::to_lowercase);
    Some(Callout {
        kind,
        fold: "",
        title: String::new(),
        content: element,
        omit: descendants_with_class(element, &["markdown-alert-title"]).next(),
    })
}

fn bootstrap(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "alert") {
        return None;
    }
    let kind = classes(element)
        .find_map(|class| {
            class_suffix(class, "alert-", false).filter(|kind| *kind != "dismissible")
        })
        .map_or("note".to_owned(), str::to_lowercase);
    Some(Callout {
        kind,
        fold: "",
        title: String::new(),
        content: element,
        omit: descendants_with_class(element, &["alert-heading", "alert-title"]).next(),
    })
}

fn aside(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if element.value().name() != "aside"
        || !element
            .value()
            .attribute("class")
            .is_some_and(|value| value.to_lowercase().contains("callout"))
    {
        return None;
    }
    let kind = classes(element)
        .find_map(|class| class_suffix(class, "callout-", true))
        .map_or("note".to_owned(), str::to_lowercase);
    Some(Callout {
        kind,
        fold: "",
        title: String::new(),
        content: element,
        omit: None,
    })
}

fn admonition(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "admonition") || element.value().attribute("data-callout").is_some() {
        return None;
    }
    let kind = classes(element)
        .find(|class| ADMONITION_TYPES.contains(class))
        .unwrap_or("note")
        .to_owned();
    let title = descendants_with_class(element, &["admonition-title"]).next();
    let content = descendants_with_class(element, &["admonition-content"])
        .next()
        .or_else(|| descendants_with_class(element, &["details-content"]).next())
        .unwrap_or(element);
    Some(Callout {
        kind,
        fold: "",
        // Source whitespace is kept: the reference's piece-joining would read
        // `Helpful <em>tip</em>` as `Helpfultip`.
        title: title
            .map(|title| {
                title
                    .text()
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default(),
        content,
        omit: title,
    })
}

fn normalized_title_text(element: ElementRef<'_>) -> String {
    element
        .text()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn docusaurus_heading_class(class: &str) -> bool {
    class == "admonition-heading"
        || class == "admonition-title"
        || class.starts_with("admonitionHeading_")
}

fn docusaurus_content_class(class: &str) -> bool {
    class == "admonition-content" || class.starts_with("admonitionContent_")
}

fn docusaurus(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "theme-admonition") {
        return None;
    }
    let kind = classes(element)
        .find_map(|class| {
            class_suffix(class, "theme-admonition-", false)
                .or_else(|| class_suffix(class, "admonition-", false))
        })
        .map_or("note".to_owned(), str::to_lowercase);
    let heading = element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .find(|node| classes(*node).any(docusaurus_heading_class));
    let content = element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .find(|node| classes(*node).any(docusaurus_content_class))
        .unwrap_or(element);
    let title = heading.map(normalized_title_text).unwrap_or_default();
    Some(Callout {
        kind,
        fold: "",
        title,
        content,
        omit: heading,
    })
}

fn vitepress(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "custom-block") {
        return None;
    }
    let kind = classes(element)
        .find(|class| VITEPRESS_TYPES.contains(class))?
        .to_owned();
    let title_el = descendants_with_class(element, &["custom-block-title"])
        .next()
        .or_else(|| {
            (element.value().name() == "details").then(|| {
                element
                    .child_elements()
                    .find(|child| child.value().name() == "summary")
            })?
        });
    let title = title_el.map(normalized_title_text).unwrap_or_default();
    Some(Callout {
        kind,
        fold: "",
        title,
        content: element,
        omit: title_el,
    })
}

fn mdn_notecard(element: ElementRef<'_>) -> Option<Callout<'_>> {
    if !has_class(element, "notecard") {
        return None;
    }
    let kind = classes(element)
        .find(|class| MDN_NOTECARD_TYPES.contains(class))
        .unwrap_or("note")
        .to_owned();
    let title_el = descendants_with_class(element, &["notecard-title"]).next();
    let title = title_el.map(normalized_title_text).unwrap_or_default();
    Some(Callout {
        kind,
        fold: "",
        title,
        content: element,
        omit: title_el,
    })
}

pub(super) fn detect(element: ElementRef<'_>) -> Option<Callout<'_>> {
    // Every kind is known by a class, or by its element (an aside); the
    // classes are read once for an element of none of them.
    if element.value().name() != "aside" {
        let raw = element.value().attribute("class")?;
        if !(raw.contains("callout")
            || raw.contains("alert")
            || raw.contains("admonition")
            || raw.contains("custom-block")
            || raw.contains("notecard"))
        {
            return None;
        }
        if !classes(element).any(|class| {
            matches!(
                class,
                "callout"
                    | "markdown-alert"
                    | "theme-admonition"
                    | "custom-block"
                    | "notecard"
                    | "alert"
                    | "admonition"
            )
        }) {
            return None;
        }
    }
    obsidian(element)
        .or_else(|| github(element))
        .or_else(|| docusaurus(element))
        .or_else(|| vitepress(element))
        .or_else(|| mdn_notecard(element))
        .or_else(|| bootstrap(element))
        .or_else(|| aside(element))
        .or_else(|| admonition(element))
}

/// Whether `element` is the title a surrounding callout's marker replaces.
pub(super) fn replaced_title(element: ElementRef<'_>) -> bool {
    let is_candidate = if element.value().name() == "summary" {
        true
    } else {
        let Some(raw) = element.value().attribute("class") else {
            return false;
        };
        if !(raw.contains("title") || raw.contains("heading") || raw.contains("Heading")) {
            return false;
        }
        classes(element).any(|class| {
            matches!(
                class,
                "markdown-alert-title"
                    | "alert-heading"
                    | "alert-title"
                    | "admonition-title"
                    | "custom-block-title"
                    | "notecard-title"
            ) || docusaurus_heading_class(class)
        })
    };
    is_candidate
        && element
            .ancestors()
            .filter_map(ElementRef::wrap)
            .find_map(detect)
            .is_some_and(|callout| callout.omit == Some(element))
}

/// The marker line: `[!type]fold Title`, the title defaulting to the
/// capitalized type.
pub(super) fn marker_title(callout: &Callout<'_>) -> String {
    if !callout.title.is_empty() {
        return callout.title.clone();
    }
    let mut chars = callout.kind.chars();
    chars.next().map_or(String::new(), |first| {
        first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::super::extract_html;

    #[test]
    fn docusaurus_theme_admonitions_map_types_and_preserve_body() {
        let html = r#"<main>
            <div class="theme-admonition theme-admonition-tip admonition_xJq3 alert alert--success">
                <div class="admonitionHeading_Gvgb"><span class="admonitionIcon_Rf37"><svg></svg></span>Pro Tip</div>
                <div class="admonitionContent_BuS1"><p>Use incremental builds for speed.</p></div>
            </div>
            <div class="theme-admonition admonition-caution">
                <div class="admonition-heading">Caution</div>
                <p>Watch memory usage.</p>
            </div>
            <div class="theme-admonition admonition-note"><p>Note body.</p></div>
            <div class="theme-admonition admonition-info"><p>Info body.</p></div>
            <div class="theme-admonition admonition-warning"><p>Warning body.</p></div>
            <div class="theme-admonition admonition-danger">
                <p>Irreversible operation.</p>
            </div>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(
            md.contains("> [!tip] Pro Tip\n>\n> Use incremental builds for speed."),
            "{md}"
        );
        assert!(
            md.contains("> [!caution] Caution\n>\n> Watch memory usage."),
            "{md}"
        );
        assert_eq!(md.matches("Caution").count(), 1, "{md}");
        assert!(md.contains("> [!note] Note\n>\n> Note body."), "{md}");
        assert!(md.contains("> [!info] Info\n>\n> Info body."), "{md}");
        assert!(
            md.contains("> [!warning] Warning\n>\n> Warning body."),
            "{md}"
        );
        assert!(
            md.contains("> [!danger] Danger\n>\n> Irreversible operation."),
            "{md}"
        );
    }

    #[test]
    fn vitepress_custom_blocks_including_details_preserve_content() {
        let html = r#"<main>
            <div class="tip custom-block">
                <p class="custom-block-title">TIP</p>
                <p>VitePress supports Vue components.</p>
            </div>
            <div class="info custom-block">
                <p class="custom-block-title">INFO</p>
                <p>Helpful context.</p>
            </div>
            <div class="warning custom-block">
                <p class="custom-block-title">Custom Warning</p>
                <p>Check your config.</p>
            </div>
            <div class="danger custom-block">
                <p>Do not expose secrets.</p>
            </div>
            <details class="details custom-block">
                <summary>Click me to view</summary>
                <p>Expanded details body.</p>
            </details>
            <div class="custom-block"><p>Plain unrelated block stays normal prose.</p></div>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(
            md.contains("> [!tip] TIP\n>\n> VitePress supports Vue components."),
            "{md}"
        );
        assert!(md.contains("> [!info] INFO\n>\n> Helpful context."), "{md}");
        assert!(
            md.contains("> [!warning] Custom Warning\n>\n> Check your config."),
            "{md}"
        );
        assert_eq!(md.matches("Custom Warning").count(), 1, "{md}");
        assert!(
            md.contains("> [!danger] Danger\n>\n> Do not expose secrets."),
            "{md}"
        );
        assert!(
            md.contains("> [!details] Click me to view\n>\n> Expanded details body."),
            "{md}"
        );
        assert_eq!(md.matches("Click me to view").count(), 1, "{md}");
        assert!(
            md.contains("\n\nPlain unrelated block stays normal prose."),
            "{md}"
        );
    }

    #[test]
    fn mdn_notecards_convert_to_callouts_without_dropping_content() {
        let html = r#"<main>
            <div class="notecard note"><p><strong>Note:</strong> Available in Web Workers.</p></div>
            <div class="notecard warning"><p><strong>Warning:</strong> Avoid blocking calls.</p></div>
            <div class="notecard deprecated"><p><strong>Deprecated:</strong> Use the newer API.</p></div>
            <div class="notecard experimental"><p><strong>Experimental:</strong> Subject to change.</p></div>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(
            md.contains("> [!note] Note\n>\n> **Note:** Available in Web Workers."),
            "{md}"
        );
        assert!(
            md.contains("> [!warning] Warning\n>\n> **Warning:** Avoid blocking calls."),
            "{md}"
        );
        assert!(
            md.contains("> [!deprecated] Deprecated\n>\n> **Deprecated:** Use the newer API."),
            "{md}"
        );
        assert!(
            md.contains(
                "> [!experimental] Experimental\n>\n> **Experimental:** Subject to change."
            ),
            "{md}"
        );
    }
}
