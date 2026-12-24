//! Recover code from display-oriented syntax highlighters without executing UI.
use super::{Attribute, Out};
use crate::{Error, Result};
use scraper::{ElementRef, Node};
use std::cell::OnceCell;
use std::collections::HashSet;

const MAX_DEPTH: usize = 256;
type CodeTarget<'a> = (ElementRef<'a>, usize);

fn has_class(element: ElementRef<'_>, name: &str) -> bool {
    element.value().class_names().any(|class| class == name)
}
fn any_class(element: ElementRef<'_>, names: &[&str]) -> bool {
    element
        .value()
        .class_names()
        .any(|class| names.contains(&class))
}

// Split actual declarations, not semicolons inside CSS strings or functions.
fn property(style: &str, wanted: &str) -> Option<String> {
    let mut declarations = Vec::new();
    let mut current = String::new();
    let mut chars = style.chars().peekable();
    let mut quote = None;
    let mut depth = 0usize;
    while let Some(ch) = chars.next() {
        if let Some(delimiter) = quote {
            current.push(ch);
            if ch == '\\' {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else if ch == delimiter {
                quote = None;
            }
        } else if ch == '\\' {
            current.push(ch);
            if let Some(next) = chars.next() {
                current.push(next);
            }
        } else if ch == '/' && chars.peek() == Some(&'*') {
            chars.next();
            while let Some(next) = chars.next() {
                if next == '*' && chars.peek() == Some(&'/') {
                    chars.next();
                    break;
                }
            }
            current.push(' ');
        } else if matches!(ch, '\'' | '"') {
            quote = Some(ch);
            current.push(ch);
        } else if ch == '(' {
            depth += 1;
            current.push(ch);
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            current.push(ch);
        } else if ch == ';' && depth == 0 {
            declarations.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    declarations.push(current);
    declarations
        .into_iter()
        .filter_map(|declaration| {
            let (key, value) = declaration.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(wanted)
                .then(|| value.trim().to_ascii_lowercase())
        })
        .next_back()
}
fn style_is(element: ElementRef<'_>, property_name: &str, values: &[&str]) -> bool {
    element
        .value()
        .attribute("style")
        .filter(|style| {
            style.len() >= property_name.len()
                && style
                    .as_bytes()
                    .windows(property_name.len())
                    .any(|w| w.eq_ignore_ascii_case(property_name.as_bytes()))
        })
        .and_then(|style| property(style, property_name))
        .is_some_and(|value| {
            let keyword = match value.split_once('!') {
                Some((keyword, priority)) if priority.trim() == "important" => keyword.trim(),
                Some(_) => return false,
                None => value.trim(),
            };
            values.contains(&keyword)
        })
}
fn digits(element: ElementRef<'_>) -> bool {
    let mut number = false;
    for text in element.text() {
        for ch in text.chars() {
            if ch.is_ascii_digit() {
                number = true;
            } else if !ch.is_whitespace() {
                return false;
            }
        }
    }
    number
}
fn gutter(element: ElementRef<'_>) -> bool {
    any_class(
        element,
        &[
            "gutter",
            "rouge-gutter",
            "cm-gutters",
            "cm-gutter",
            "CodeMirror-gutters",
            "CodeMirror-gutter-wrapper",
            "linenos",
            "linenodiv",
            "line-numbers-rows",
            "line-numbers-wrapper",
            // GitHub's file excerpt draws its numbers from an attribute.
            "blob-num",
            // Highlight.js line-number plugin (`highlightjs-line-numbers.js`).
            "hljs-ln-numbers",
            "hljs-ln-n",
        ],
    ) || (any_class(
        element,
        &[
            "lnt",
            "ln",
            "lineno",
            "linenumber",
            "line-number",
            "CodeMirror-linenumber",
            "react-syntax-highlighter-line-number",
        ],
    ) && digits(element))
}
fn control(element: ElementRef<'_>) -> bool {
    super::is_hidden(element)
        || matches!(
            element.value().name(),
            "script"
                | "style"
                | "button"
                | "input"
                | "select"
                | "textarea"
                | "iframe"
                | "object"
                | "embed"
                | "template"
                | "noscript"
                | "svg"
        )
        || element.value().attribute("role").is_some_and(|role| {
            matches!(
                role,
                "button" | "toolbar" | "listbox" | "option" | "tooltip"
            )
        })
        || any_class(
            element,
            &[
                "code__header",
                "code-header",
                "CodeBlock-header",
                "code-toolbar",
                "copy-button",
                "copy-code-button",
                "rehype-pretty-copy",
                "hover-container",
                "hover-info",
                "twoslash-popup-container",
            ],
        )
        || element.value().attribute("data-floating-buttons").is_some()
        || element.value().attribute("data-fade-overlay").is_some()
}
fn excluded(element: ElementRef<'_>) -> bool {
    control(element) || gutter(element)
}
/// A button inside a highlighted line is a word of the code that the page made
/// interactive: Twoslash (nodejs.org, the TypeScript and Vue docs) wraps each
/// identifier that has a type popup in `<button class="twoslash-hover">`. Its
/// text is code; copy buttons and toolbars sit outside the lines.
fn line_word(element: ElementRef<'_>) -> bool {
    let value = element.value();
    (value.name() == "button" || value.attribute("role") == Some("button"))
        && !super::is_hidden(element)
        && element
            .descendants()
            .filter_map(ElementRef::wrap)
            .skip(1)
            .all(|inner| !matches!(inner.value().name(), "button" | "svg" | "img"))
}
fn excluded_in(element: ElementRef<'_>, in_line: bool) -> bool {
    excluded(element) && !(in_line && line_word(element))
}
fn visible_between(element: ElementRef<'_>, root: ElementRef<'_>) -> bool {
    !element
        .ancestors()
        .filter_map(ElementRef::wrap)
        .take_while(|parent| *parent != root)
        .any(excluded)
}
fn code_mirror(element: ElementRef<'_>) -> bool {
    element
        .value()
        .attribute("class")
        .is_some_and(|c| c.contains("cm-content") || c.contains("CodeMirror-code"))
        && any_class(element, &["cm-content", "CodeMirror-code"])
}
fn styled_block(element: ElementRef<'_>) -> bool {
    element.value().name() == "code"
        && (style_is(element, "white-space", &["pre", "pre-wrap", "break-spaces"])
            || (has_class(element, "block") && any_class(element, &["lean", "hl"])))
}
fn code_line_table(element: ElementRef<'_>, cell_class: &str) -> bool {
    if element.value().name() != "table" {
        return false;
    }
    let row_has_cell = |row: ElementRef<'_>| {
        row.value().name() == "tr"
            && row
                .child_elements()
                .any(|cell| cell.value().name() == "td" && has_class(cell, cell_class))
    };
    element
        .child_elements()
        .any(|child| match child.value().name() {
            "tr" => row_has_cell(child),
            "tbody" | "thead" | "tfoot" => child.child_elements().any(row_has_cell),
            _ => false,
        })
}
/// GitHub's embedded file excerpt (a permalink to lines of a file in an issue
/// or a comment): a table with a row per line, the line's code in
/// `td.blob-code` beside its `td.blob-num`.
fn blob_table(element: ElementRef<'_>) -> bool {
    code_line_table(element, "blob-code")
}
/// Highlight.js line-number table (`td.hljs-ln-code` beside `td.hljs-ln-numbers`).
fn hljs_ln_table(element: ElementRef<'_>) -> bool {
    code_line_table(element, "hljs-ln-code")
}
/// JetBrains Writerside bare `<div class="code-block" data-lang="...">` without
/// an inner `<pre>` or block prose elements.
fn writerside_block(element: ElementRef<'_>) -> bool {
    if element.value().name() != "div"
        || !has_class(element, "code-block")
        || element
            .value()
            .attribute("data-lang")
            .and_then(safe_language)
            .is_none()
    {
        return false;
    }
    !element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| {
            matches!(
                node.value().name(),
                "pre"
                    | "p"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "ul"
                    | "ol"
                    | "table"
                    | "blockquote"
                    | "article"
                    | "section"
                    | "main"
                    | "nav"
                    | "header"
                    | "footer"
                    | "figure"
            ) || code_mirror(node)
        })
}
fn target(element: ElementRef<'_>) -> bool {
    element.value().name() == "pre"
        || code_mirror(element)
        || styled_block(element)
        || blob_table(element)
        || hljs_ln_table(element)
        || writerside_block(element)
}
fn has_language_class(element: ElementRef<'_>) -> bool {
    element.value().classes().any(|class| {
        class
            .strip_prefix("language-")
            .and_then(safe_language)
            .is_some()
            || class
                .strip_prefix("highlight-source-")
                .and_then(|rest| github_scope_language("source", rest))
                .is_some()
            || class
                .strip_prefix("highlight-text-")
                .and_then(|rest| github_scope_language("text", rest))
                .is_some()
            || class
                .strip_prefix("highlight-")
                .and_then(sphinx_highlight_language)
                .is_some()
    })
}
pub(super) fn explicit_wrapper(element: ElementRef<'_>) -> bool {
    matches!(element.value().name(), "div" | "figure" | "table" | "code")
        && (any_class(
            element,
            &[
                "highlight",
                "chroma",
                "highlighter-rouge",
                "lntable",
                "rouge-table",
                "highlighttable",
                "expressive-code",
                "code-block",
                "CodeBlock",
                "cm-editor",
                "CodeMirror",
                // MediaWiki's SyntaxHighlight (`mw-highlight-lang-rust`).
                "mw-highlight",
                // VitePress adaptive Shiki theme wrapper.
                "vp-adaptive-theme",
                // WordPress SyntaxHighlighter / Gutenberg code wrappers.
                "syntaxhighlighter",
                "wp-block-syntaxhighlighter-code",
                "wp-block-code",
            ],
        ) || (element.value().name() == "div"
            && element
                .value()
                .classes()
                .any(|class| class.to_ascii_lowercase().contains("prismjs")))
            || (matches!(element.value().name(), "div" | "figure") && has_language_class(element))
            || element
                .value()
                .attribute("data-rehype-pretty-code-figure")
                .is_some()
            || (element.value().name() == "code"
                && element
                    .descendants()
                    .filter_map(ElementRef::wrap)
                    .any(|child| child.value().name() == "pre")))
}
fn language_label(raw: &str) -> Option<String> {
    let raw = raw.trim().to_ascii_lowercase();
    let name = match raw.as_str() {
        "c++" => "cpp",
        "c#" => "csharp",
        "python3" | "python2" | "py3" => "python",
        "node.js" | "nodejs" => "javascript",
        "shell" | "shell script" => "bash",
        "plain text" | "plaintext" => "text",
        other => other,
    };
    matches!(
        name,
        "bash"
            | "sh"
            | "zsh"
            | "fish"
            | "python"
            | "py"
            | "javascript"
            | "js"
            | "typescript"
            | "ts"
            | "java"
            | "kotlin"
            | "kt"
            | "rust"
            | "rs"
            | "go"
            | "cpp"
            | "csharp"
            | "cs"
            | "c"
            | "ruby"
            | "rb"
            | "php"
            | "swift"
            | "scala"
            | "sql"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "xml"
            | "html"
            | "css"
            | "tsx"
            | "jsx"
            | "text"
            | "lean"
            | "nasm"
            | "markdown"
            | "md"
            | "diff"
            | "dockerfile"
            | "powershell"
            | "graphql"
            | "lua"
            | "perl"
            | "haskell"
            | "elixir"
            | "dart"
            | "http"
            | "ini"
            | "rst"
    )
    .then(|| name.to_owned())
}
fn is_known_code_language(raw: &str) -> bool {
    if language_label(raw).is_some() {
        return true;
    }
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "ts" | "js"
            | "py"
            | "rs"
            | "rb"
            | "yml"
            | "md"
            | "kt"
            | "cs"
            | "zig"
            | "nix"
            | "hcl"
            | "terraform"
            | "proto"
            | "protobuf"
            | "scss"
            | "less"
            | "sass"
            | "vue"
            | "svelte"
            | "objc"
            | "makefile"
            | "cmake"
            | "ini"
            | "conf"
            | "nginx"
            | "vim"
            | "awk"
            | "ocaml"
            | "clojure"
            | "erlang"
            | "julia"
            | "fortran"
            | "groovy"
            | "latex"
            | "tex"
            | "asm"
            | "wasm"
            | "wat"
            | "solidity"
            | "shell"
            | "console"
            | "http"
            | "csv"
            | "tsv"
            | "svg"
            | "glsl"
            | "wgsl"
            | "hlsl"
            | "cuda"
            | "ziglang"
            | "bat"
            | "cmd"
            | "ps1"
            | "r"
            | "matlab"
            | "lisp"
            | "scheme"
            | "racket"
            | "fsharp"
            | "fs"
            | "nim"
            | "crystal"
            | "gleam"
            | "typst"
    )
}
pub(super) fn safe_language(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty()
        || raw.len() > 64
        || !raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_+.#-".contains(&byte))
    {
        return None;
    }
    Some(language_label(raw).unwrap_or_else(|| raw.to_ascii_lowercase()))
}
/// Normalize GitHub Linguist TextMate scope suffixes after `highlight-source-`
/// or `highlight-text-` (e.g. `highlight-text-html-basic` -> `html`,
/// `highlight-source-js-jsx` -> `jsx`, `highlight-source-shell` -> `bash`).
fn github_scope_language(kind: &str, raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    let mapped = match (kind, lower.as_str()) {
        ("text", "html-basic" | "html-handlebars" | "html-twig") => Some("html"),
        ("text", "html-php") => Some("php"),
        ("text", "html-erb") => Some("erb"),
        ("text", "html-vue") => Some("vue"),
        ("text", "html-markdown" | "md") => Some("markdown"),
        ("text", "tex-latex" | "tex") => Some("latex"),
        ("text", "plain") => Some("text"),
        ("source", "js-jsx") => Some("jsx"),
        ("source", "ts-tsx") => Some("tsx"),
        ("source", "gfm") => Some("markdown"),
        ("source", "shell-session" | "shell") => Some("bash"),
        ("source", "dosbatch" | "batchfile") => Some("batch"),
        _ => None,
    };
    if let Some(lang) = mapped {
        return Some(lang.to_owned());
    }
    if let Some(lang) = language_label(&lower) {
        return Some(lang);
    }
    if is_known_code_language(&lower) {
        return Some(lower);
    }
    // For compound TextMate scopes like `html-php` or `xml-xsl`, check the more
    // specific trailing segment first, then the leading segment.
    if let Some((head, tail)) = lower.split_once('-') {
        if let Some(lang) = language_label(tail) {
            return Some(lang);
        }
        if is_known_code_language(tail) {
            return Some(tail.to_owned());
        }
        if let Some(lang) = language_label(head) {
            return Some(lang);
        }
        if is_known_code_language(head) {
            return Some(head.to_owned());
        }
    }
    safe_language(&lower)
}

/// Extract a known Sphinx/Pygments language from `highlight-<lang>` while
/// ignoring non-language classes like `highlight-default`, `highlight-none`,
/// `highlight-line`, or `highlight-wrapper`.
fn sphinx_highlight_language(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "pycon" | "python3" | "python2" | "py3" => Some("python".to_owned()),
        "shell-session" | "sh-session" => Some("bash".to_owned()),
        "restructuredtext" => Some("rst".to_owned()),
        "c++" => Some("cpp".to_owned()),
        "c#" => Some("csharp".to_owned()),
        "postgresql" | "mysql" | "sqlite3" | "plpgsql" => Some("sql".to_owned()),
        "doscon" => Some("batch".to_owned()),
        _ => language_label(&lower).or_else(|| is_known_code_language(&lower).then_some(lower)),
    }
}

fn is_code_or_highlighter_element(element: ElementRef<'_>) -> bool {
    matches!(element.value().name(), "pre" | "code")
        || explicit_wrapper(element)
        || code_mirror(element)
        || blob_table(element)
        || hljs_ln_table(element)
        || writerside_block(element)
}

fn language_attribute(element: ElementRef<'_>) -> Option<String> {
    for key in [
        "data-code-block-lang",
        "data-language",
        "data-lang",
        "language",
    ] {
        if let Some(value) = element.value().attribute(key).and_then(safe_language) {
            return Some(value);
        }
    }
    // `lang-*` on a generic non-code wrapper (e.g. `<div class="lang-cs">` for
    // a Czech page container or `<div class="lang-de">`) is usually a BCP-47
    // document locale class, not a syntax-highlighter tag. Only accept `lang-*`
    // directly on `<code>`/`<pre>` or confirmed highlighter wrappers.
    let allow_lang_prefix = is_code_or_highlighter_element(element);
    for class in element.value().classes() {
        // MediaWiki's SyntaxHighlight writes `mw-highlight-lang-rust` on the
        // wrapper around the `pre`.
        if let Some(value) = class
            .strip_prefix("language-")
            .or_else(|| {
                allow_lang_prefix
                    .then(|| class.strip_prefix("lang-"))
                    .flatten()
            })
            .or_else(|| class.strip_prefix("mw-highlight-lang-"))
            .and_then(safe_language)
        {
            return Some(value);
        }
        if let Some(value) = class
            .strip_prefix("highlight-source-")
            .and_then(|rest| github_scope_language("source", rest))
        {
            return Some(value);
        }
        if let Some(value) = class
            .strip_prefix("highlight-text-")
            .and_then(|rest| github_scope_language("text", rest))
        {
            return Some(value);
        }
        if let Some(value) = class
            .strip_prefix("highlight-")
            .and_then(sphinx_highlight_language)
        {
            return Some(value);
        }
    }
    if let Some(value) = brush_language(element) {
        return Some(value);
    }
    if (matches!(element.value().name(), "pre" | "code")
        || any_class(element, &["highlighter-rouge", "highlight"]))
        && let Some(value) = element.value().attribute("lang").and_then(safe_language)
    {
        return Some(value);
    }
    if any_class(element, &["highlight", "hl", "hljs", "syntaxhighlighter"]) {
        return element.value().classes().find_map(|class| {
            if matches!(
                class,
                "highlight" | "hl" | "hljs" | "syntaxhighlighter" | "nogutter"
            ) {
                return None;
            }
            language_label(class)
                .or_else(|| is_known_code_language(class).then(|| class.to_ascii_lowercase()))
        });
    }
    None
}
/// The language SyntaxHighlighter-style classes name: `class="brush: js"`, also
/// `brush:js` and `brush: js; gutter: false` (MDN writes its blocks so).
fn brush_language(element: ElementRef<'_>) -> Option<String> {
    let mut words = element.value().attribute("class")?.split_ascii_whitespace();
    while let Some(word) = words.next() {
        let Some(rest) = word
            .get(.."brush:".len())
            .filter(|prefix| prefix.eq_ignore_ascii_case("brush:"))
            .map(|_| &word["brush:".len()..])
        else {
            continue;
        };
        let name = if rest.is_empty() { words.next()? } else { rest };
        return safe_language(name.trim_end_matches(';'));
    }
    None
}
/// The longest text [`language_label`] knows ("shell script").
const MAX_LABEL: usize = 12;

fn copy_header_language(element: ElementRef<'_>) -> Option<String> {
    // Single-pass DFS: bail out immediately once non-control text exceeds
    // MAX_LABEL (12 bytes), avoiding full-subtree scans on large 2-child divs.
    let mut text = String::new();
    let mut saw_button = element.value().name() == "button";
    let mut stack: Vec<(_, bool)> = element
        .children()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|n| (n, false))
        .collect();
    while let Some((node, excluded)) = stack.pop() {
        match node.value() {
            Node::Text(value) => {
                if !excluded {
                    text.push_str(value);
                    if !value.trim().is_empty() && text.trim().len() > MAX_LABEL {
                        return None;
                    }
                }
            }
            Node::Element(el) => {
                let Some(el_ref) = ElementRef::wrap(node) else {
                    continue;
                };
                let name = el.name();
                if name == "svg" {
                    continue;
                }
                if name == "math" {
                    // Visible MathML beside a button is substantive content, never a
                    // plain language-only copy header.
                    if !excluded {
                        return None;
                    }
                    continue;
                }
                if name == "button" {
                    saw_button = true;
                }
                let next_excluded = excluded || control(el_ref) || target(el_ref);
                if next_excluded && saw_button {
                    continue;
                }
                let children: Vec<_> = node.children().collect();
                for child in children.into_iter().rev() {
                    stack.push((child, next_excluded));
                }
            }
            _ => {}
        }
    }
    saw_button.then(|| language_label(&text)).flatten()
}
fn header_with_copy(element: ElementRef<'_>) -> bool {
    copy_header_language(element).is_some()
}
fn isolated_header(element: ElementRef<'_>) -> bool {
    header_with_copy(element)
        && !element
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(target)
}
/// A `div` holding a code block and a bar with its language and a copy
/// button, above it (X's Articles) or below it (nodejs.org's `CodeBox`, whose
/// CSS-module classes carry no fixed name).
fn inferred_wrapper(element: ElementRef<'_>) -> bool {
    if element.value().name() != "div" {
        return false;
    }
    let mut children = element.child_elements();
    let (Some(first), Some(second), None) = (children.next(), children.next(), children.next())
    else {
        return false;
    };
    let holds_code = |content: ElementRef<'_>| {
        content
            .descendants()
            .filter_map(ElementRef::wrap)
            .any(target)
    };
    (header_with_copy(first) && holds_code(second))
        || (isolated_header(second) && holds_code(first))
}

/// A language's name with the spellings a label and a class give it reduced to
/// one (`JS`, `javascript`, `Node.js`).
fn canonical_language(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    let name = language_label(&lower).unwrap_or(lower);
    match name.as_str() {
        "js" => "javascript",
        "ts" => "typescript",
        "py" => "python",
        "rs" => "rust",
        "yml" => "yaml",
        other => other,
    }
    .to_owned()
}

/// Whether an element is a label above a code block that only repeats the
/// block's language, such as MDN's `<div class="example-header"><span
/// class="language-name">js</span></div>` before `<pre class="brush: js">`: the
/// fence names the language, and the label would be a stray line before it. Only
/// a `div` or `span` whose own or inner class hints at a label (`language-name`,
/// `example-header`) is read, and its short text must be the language the
/// block that follows it has; a heading or paragraph that names a language is
/// the page's own text.
pub(super) fn repeats_language(element: ElementRef<'_>) -> bool {
    if !matches!(element.value().name(), "div" | "span") {
        return false;
    }
    // The next thing is a code block: only blank text between.
    let mut next = None;
    for node in element.next_siblings() {
        match node.value() {
            Node::Comment(_) => {}
            Node::Text(text) if text.trim().is_empty() => {}
            Node::Element(_) => {
                next = ElementRef::wrap(node);
                break;
            }
            _ => return false,
        }
    }
    let Some(next) = next.filter(|next| target(*next) || explicit_wrapper(*next)) else {
        return false;
    };
    let mut label = String::new();
    for text in element.text() {
        label.push_str(text);
        if label.trim().len() > 2 * MAX_LABEL {
            return false;
        }
    }
    let label = label.trim();
    if label.is_empty() || label.split_whitespace().count() > 2 {
        return false;
    }
    let hinted = std::iter::once(element)
        .chain(element.descendants().filter_map(ElementRef::wrap))
        .any(|node| {
            node.value().classes().any(|class| {
                let class = class.to_ascii_lowercase();
                ["language", "lang", "header", "label"]
                    .iter()
                    .any(|hint| class.contains(hint))
            })
        });
    if !hinted {
        return false;
    }
    let scope = LanguageScope::new(next);
    let language = if target(next) {
        code_language(next, &scope)
    } else {
        match confirmed_targets(next, 0) {
            Ok(Some(targets)) => targets
                .first()
                .and_then(|(block, _)| code_language(*block, &scope)),
            _ => None,
        }
    };
    language.is_some_and(|language| canonical_language(&language) == canonical_language(label))
}

fn collect_targets<'a>(
    element: ElementRef<'a>,
    depth: usize,
    targets: &mut Vec<CodeTarget<'a>>,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Conversion(
            "HTML code nesting exceeds 256 elements".into(),
        ));
    }
    if excluded(element) {
        return Ok(());
    }
    if target(element) {
        // Some gutters use a normal <pre> containing only marked line numbers.
        let only_gutter = digits(element)
            && element
                .descendants()
                .filter_map(ElementRef::wrap)
                .any(gutter);
        if !only_gutter {
            targets.push((element, depth));
        }
        return Ok(());
    }
    for child in element.child_elements() {
        collect_targets(child, depth + 1, targets)?;
    }
    Ok(())
}
/// A standalone language badge inside an explicit code wrapper, such as
/// VitePress's `<span class="lang">ts</span>` beside `<button class="copy">`.
fn lang_badge(element: ElementRef<'_>) -> Option<String> {
    if !matches!(element.value().name(), "span" | "div")
        || super::is_hidden(element)
        || !any_class(element, &["lang", "language-name", "code-lang"])
        || element.child_elements().next().is_some()
    {
        return None;
    }
    let mut text = String::new();
    let mut saw_non_ws = false;
    for piece in element.text() {
        let s = if saw_non_ws {
            piece
        } else {
            let t = piece.trim_start();
            if t.is_empty() {
                continue;
            }
            saw_non_ws = true;
            t
        };
        if text.len() + s.len() > 4 * MAX_LABEL
            && text.trim_end().len() + s.trim_end().len() > 2 * MAX_LABEL
        {
            return None;
        }
        text.push_str(s);
    }
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > 2 * MAX_LABEL {
        return None;
    }
    language_label(trimmed).or_else(|| safe_language(trimmed))
}
fn only_code_and_controls(
    element: ElementRef<'_>,
    is_target: &impl Fn(ElementRef<'_>) -> bool,
    depth: usize,
) -> Result<bool> {
    if depth > MAX_DEPTH {
        return Err(Error::Conversion(
            "HTML code nesting exceeds 256 elements".into(),
        ));
    }
    if is_target(element)
        || excluded(element)
        || isolated_header(element)
        || lang_badge(element).is_some()
    {
        return Ok(true);
    }
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            if !only_code_and_controls(child, is_target, depth + 1)? {
                return Ok(false);
            }
        } else if let Node::Text(text) = child.value()
            && !text.trim().is_empty()
        {
            return Ok(false);
        }
    }
    Ok(true)
}
// Sibling targets share container hints, including the absence of a header.
// Keep resolution lazy so explicit code languages never require a scope scan.
struct LanguageScope<'a> {
    element: ElementRef<'a>,
    attribute: OnceCell<Option<String>>,
    header: OnceCell<Option<String>>,
}
impl<'a> LanguageScope<'a> {
    fn new(element: ElementRef<'a>) -> Self {
        Self {
            element,
            attribute: OnceCell::new(),
            header: OnceCell::new(),
        }
    }
    fn attribute(&self) -> Option<&str> {
        self.attribute
            .get_or_init(|| language_attribute(self.element))
            .as_deref()
    }
    fn header(&self) -> Option<&str> {
        self.header
            .get_or_init(|| {
                self.element
                    .descendants()
                    .filter_map(ElementRef::wrap)
                    .find_map(copy_header_language)
                    .or_else(|| {
                        (self.element.value().name() != "pre")
                            .then(|| self.element.child_elements().find_map(lang_badge))
                            .flatten()
                    })
            })
            .as_deref()
    }
}
fn code_language(root: ElementRef<'_>, scope: &LanguageScope<'_>) -> Option<String> {
    // The code's own attributes outrank container labels.
    for node in root.descendants().filter_map(ElementRef::wrap) {
        if node.value().name() == "code"
            && visible_between(node, root)
            && let Some(language) = language_attribute(node)
        {
            return Some(language);
        }
    }
    let mut passed_scope = false;
    for node in std::iter::once(root).chain(root.ancestors().filter_map(ElementRef::wrap).take(8)) {
        if matches!(node.value().name(), "article" | "main" | "body" | "html") {
            break;
        }
        if node == scope.element {
            if let Some(language) = scope.attribute() {
                return Some(language.to_owned());
            }
            passed_scope = true;
            continue;
        }
        if let Some(language) = language_attribute(node)
            && (!passed_scope || is_known_code_language(&language))
        {
            return Some(language);
        }
    }
    if root != scope.element
        && let Some(language) = scope.attribute()
    {
        return Some(language.to_owned());
    }
    if let Some(language) = scope.header() {
        return Some(language.to_owned());
    }
    // CodeMirror embeds its language label above the actual editor contents.
    if root
        .descendants()
        .filter_map(ElementRef::wrap)
        .any(code_mirror)
    {
        for element in root.descendants().filter_map(ElementRef::wrap) {
            if element.child_elements().next().is_none()
                && !control(element)
                && !element
                    .ancestors()
                    .filter_map(ElementRef::wrap)
                    .any(code_mirror)
                && let Some(language) = language_label(&element.text().collect::<String>())
            {
                return Some(language);
            }
        }
    }
    None
}
fn paired_gutter(element: ElementRef<'_>) -> Option<ElementRef<'_>> {
    let mut children = element.child_elements();
    let (Some(first), Some(_), None) = (children.next(), children.next(), children.next()) else {
        return None;
    };
    if !digits(first) {
        return None;
    }
    let flex =
        has_class(element, "flex-row") || style_is(element, "display", &["flex", "inline-flex"]);
    let marked = gutter(first)
        || style_is(first, "user-select", &["none"])
        || style_is(first, "-webkit-user-select", &["none"])
        || any_class(first, &["text-end", "text-right"]);
    (flex && marked).then_some(first)
}
fn row(element: ElementRef<'_>) -> bool {
    any_class(
        element,
        &[
            "line",
            "cm-line",
            "CodeMirror-line",
            "ec-line",
            "cm-editor",
            "CodeMirror",
        ],
    ) || code_mirror(element)
        || (element.value().name() == "tr"
            && element
                .child_elements()
                .any(|cell| any_class(cell, &["blob-code", "hljs-ln-code"])))
        || element.value().attribute("data-line").is_some()
        || paired_gutter(element).is_some()
        || (element.value().name() == "div"
            && element
                .child_elements()
                .any(|child| has_class(child, "CodeMirror-line")))
}
fn text_content(
    element: ElementRef<'_>,
    output: &mut String,
    depth: usize,
    block_lines: bool,
) -> Result<()> {
    line_text(element, output, depth, false, block_lines)
}
fn line_text(
    element: ElementRef<'_>,
    output: &mut String,
    depth: usize,
    in_line: bool,
    block_lines: bool,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Conversion(
            "HTML code nesting exceeds 256 elements".into(),
        ));
    }
    if excluded_in(element, in_line) {
        return Ok(());
    }
    if element.value().name() == "br" {
        output.push('\n');
        return Ok(());
    }
    let skip = paired_gutter(element);
    let has_block_child = block_lines
        && element.child_elements().any(|child| {
            Some(child) != skip
                && !excluded_in(child, in_line)
                && !isolated_header(child)
                && matches!(child.value().name(), "div" | "p")
        });
    let mut saw_row = false;
    let mut previous_ends_line = false;
    let mut gap_has_line = false;
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            if Some(child) == skip || excluded_in(child, in_line) || isolated_header(child) {
                continue;
            }
            let is_block_line = block_lines && matches!(child.value().name(), "div" | "p");
            if row(child) || is_block_line {
                let mut text = String::new();
                // A sole BR in an editable CodeMirror line is a cursor placeholder.
                let placeholder = has_class(child, "cm-line")
                    && child.child_elements().count() == 1
                    && child
                        .child_elements()
                        .next()
                        .is_some_and(|v| v.value().name() == "br")
                    && child.text().all(|text| text.is_empty());
                if !placeholder {
                    line_text(child, &mut text, depth + 1, true, block_lines)?;
                }
                if saw_row && !previous_ends_line && !gap_has_line {
                    output.push('\n');
                }
                output.push_str(&text);
                saw_row = true;
                previous_ends_line = text.ends_with('\n');
                gap_has_line = false;
            } else {
                let start = output.len();
                line_text(child, output, depth + 1, in_line, block_lines)?;
                if output[start..].contains('\n') {
                    gap_has_line = true;
                }
            }
        } else if let Node::Text(text) = child.value() {
            // Text directly in a table's structure is the markup's layout,
            // which a browser does not draw. Likewise, whitespace-only text
            // nodes directly between block-level line children (`<div>`/`<p>`)
            // inside a Writerside container are HTML formatting, not code
            // indentation belonging to the following line.
            if (matches!(
                element.value().name(),
                "table" | "thead" | "tbody" | "tfoot" | "tr"
            ) || has_block_child)
                && text.trim().is_empty()
            {
                continue;
            }
            if has_block_child && saw_row && !previous_ends_line && !gap_has_line {
                output.push('\n');
            }
            output.push_str(text);
            if has_block_child {
                saw_row = true;
                previous_ends_line = text.ends_with('\n');
                gap_has_line = false;
            } else if text.contains('\n') {
                gap_has_line = true;
            }
        }
    }
    Ok(())
}
/// A target's code text and language.
fn render_target(
    root: ElementRef<'_>,
    scope: &LanguageScope<'_>,
    depth: usize,
) -> Result<(String, Option<String>)> {
    let mut editors = root
        .descendants()
        .filter_map(ElementRef::wrap)
        .filter(|node| code_mirror(*node) && !excluded(*node) && visible_between(*node, root));
    let first_editor = editors.next();
    let sole_editor = first_editor.filter(|_| editors.next().is_none());
    // Narrowing to an editor is safe only when everything else is confirmed UI.
    // Otherwise retain the whole pre, including peripheral text or other editors.
    let content = if let Some(editor) = sole_editor
        && only_code_and_controls(root, &|node| node == editor, depth)?
    {
        editor
    } else {
        root
    };
    let skipped_depth = if content == root {
        0
    } else {
        1 + content
            .ancestors()
            .take_while(|node| node.id() != root.id())
            .count()
    };
    let is_writerside = writerside_block(root);
    let mut text = String::new();
    text_content(content, &mut text, depth + skipped_depth, is_writerside)?;
    if blob_table(root) || is_writerside {
        text = excerpt_lines(text.trim_matches(|c| c == '\n' || c == '\r'));
    }
    Ok((text, code_language(root, scope)))
}

fn common_ascii_ws_prefix<'a>(a: &'a str, b: &str) -> &'a str {
    let len = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    &a[..len]
}

/// A file excerpt's lines without the space the excerpt's cells add around
/// them: trailing ASCII whitespace, and the common leading ASCII indentation
/// prefix shared by all non-empty lines. Multi-byte UTF-8 whitespace (such as
/// U+3000 IDEOGRAPHIC SPACE) is never sliced mid-character or silently dropped.
fn excerpt_lines(text: &str) -> String {
    let lines: Vec<&str> = text
        .lines()
        .map(|line| line.trim_end_matches([' ', '\t', '\r']))
        .collect();
    let indent = lines
        .iter()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let len = line
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            &line[..len]
        })
        .reduce(common_ascii_ws_prefix)
        .unwrap_or("");
    lines
        .iter()
        .map(|line| {
            if line.is_empty() {
                ""
            } else {
                line.strip_prefix(indent).unwrap_or(line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn confirmed_targets(element: ElementRef<'_>, depth: usize) -> Result<Option<Vec<CodeTarget<'_>>>> {
    let value = element.value();
    let name = value.name();
    if !matches!(name, "pre" | "code" | "table" | "div" | "figure")
        && !value
            .attribute("class")
            .is_some_and(|c| c.contains("cm-content") || c.contains("CodeMirror-code"))
    {
        return Ok(None);
    }
    let is_target = target(element);
    if !is_target && !explicit_wrapper(element) && !inferred_wrapper(element) {
        return Ok(None);
    }
    let mut targets = Vec::new();
    collect_targets(element, depth, &mut targets)?;
    if targets.is_empty() {
        return Ok(None);
    }
    if !is_target {
        let target_ids = targets
            .iter()
            .map(|(target, _)| target.id())
            .collect::<HashSet<_>>();
        if !only_code_and_controls(element, &|node| target_ids.contains(&node.id()), depth)? {
            return Ok(None);
        }
    }
    Ok(Some(targets))
}

/// Shared structural classifier for the earlier footnote and math inference pass.
pub(super) fn is_block(element: ElementRef<'_>) -> bool {
    confirmed_targets(element, 0).is_ok_and(|targets| targets.is_some())
}

/// Serialize a confirmed block as literal code, leaving other DOM nodes untouched.
pub(super) fn render(element: ElementRef<'_>, output: &mut Out, depth: usize) -> Result<bool> {
    let Some(targets) = confirmed_targets(element, depth)? else {
        return Ok(false);
    };
    // Read every target first: malformed/deep markup must not leave a
    // half-written block.
    let scope = LanguageScope::new(element);
    let blocks = targets
        .into_iter()
        .map(|(target, target_depth)| render_target(target, &scope, target_depth))
        .collect::<Result<Vec<_>>>()?;
    for (text, language) in blocks {
        // A line break that opens the code is the markup's, not a blank first
        // line: the parser drops it right after `<pre>`, and pages that
        // write it after `<code>` or a highlighter's span mean the same.
        let text = text
            .strip_prefix("\r\n")
            .or_else(|| text.strip_prefix('\n'))
            .unwrap_or(&text);
        output.start("pre");
        output.start("code");
        if let Some(language) = language {
            output.attribute("class", &format!("language-{language}"));
        }
        output.text(text);
        output.end("code");
        output.end("pre");
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scraper::{Html, Selector};
    fn normalized(source: &str, selector: &str) -> (bool, String) {
        let html = Html::parse_fragment(source);
        let element = html
            .select(&Selector::parse(selector).unwrap())
            .next()
            .unwrap();
        let mut output = Out::markup();
        let handled = render(element, &mut output, 0).unwrap();
        (handled, output.into_markup())
    }
    fn code(source: &str, selector: &str) -> String {
        let (handled, html) = normalized(source, selector);
        assert!(handled, "{source}");
        html
    }
    fn text(source: &str, selector: &str) -> String {
        let clean = code(source, selector);
        Html::parse_fragment(&clean)
            .select(&Selector::parse("code").unwrap())
            .next()
            .unwrap()
            .text()
            .collect()
    }

    #[test]
    fn ordinary_inline_code_prose_and_mixed_highlights_are_not_captured() {
        for (source, selector) in [
            ("<p>Use <code>return 1</code> today.</p>", "p"),
            ("<code class='language-rust'>x</code>", "code"),
            (
                "<div class='highlight'><p>Explanation</p><pre>x</pre></div>",
                "div",
            ),
            ("<div class='code-block'>This is prose.</div>", "div"),
        ] {
            assert_eq!(normalized(source, selector), (false, String::new()));
        }
    }
    #[test]
    fn literal_links_entities_tabs_and_blank_lines_survive_without_html_attributes() {
        let output = code(
            "<pre data-language='Rust' onclick='x()'><code>\tlet x = <a href='javascript:evil()'>a &amp; b</a>;\n\n&lt;script&gt;literal&lt;/script&gt;\n</code></pre>",
            "pre",
        );
        assert_eq!(
            output,
            "<pre><code class=\"language-rust\">\tlet x = a &amp; b;\n\n&lt;script&gt;literal&lt;/script&gt;\n</code></pre>"
        );
    }
    #[test]
    fn chroma_table_removes_only_the_number_column() {
        let source = "<div class='highlight'><table class='lntable'><tr><td class='lntd'><pre><code><span class='lnt'>1\n</span><span class='lnt'>2\n</span></code></pre></td><td class='lntd'><pre><code data-lang='go'><span class='line'><span class='cl'>package main\n</span></span><span class='line'><span class='cl'>\n</span></span><span class='line'><span class='cl'>var n = 123\n</span></span></code></pre></td></tr></table></div>";
        assert_eq!(
            code(source, ".highlight"),
            "<pre><code class=\"language-go\">package main\n\nvar n = 123\n</code></pre>"
        );
    }
    #[test]
    fn inline_number_gutters_do_not_remove_numeric_code_tokens() {
        let source = "<pre><code class='language-python'><span style='display:flex'><span style='user-select:none'>10</span><span>answer = <span class='mi'>42</span>\n</span></span><span style='display:flex'><span style='user-select:none'>11</span><span>\n</span></span><span style='display:flex'><span style='user-select:none'>12</span><span>print(answer)</span></span></code></pre>";
        assert_eq!(text(source, "pre"), "answer = 42\n\nprint(answer)");
        assert_eq!(
            text(
                "<pre><span style='display:flex'><span style='--user-select:none;content:&quot;;user-select:none&quot;'>123</span><span> + 4</span></span></pre>",
                "pre"
            ),
            "123 + 4"
        );
    }
    #[test]
    fn pygments_and_react_numbers_preserve_all_original_line_breaks() {
        let source = "<pre><code><span class='lineno'>8</span>first\n<span class='linenumber react-syntax-highlighter-line-number'>9</span>\n<span class='lineno'>10</span>  <span class='mi'>11</span>\n</code></pre>";
        assert_eq!(text(source, "pre"), "first\n\n  11\n");
    }
    #[test]
    fn line_spans_handle_missing_separators_empty_rows_and_explicit_br() {
        assert_eq!(
            text(
                "<pre><code><span data-line>a</span><span data-line></span><span data-line>b</span></code></pre>",
                "pre"
            ),
            "a\n\nb"
        );
        assert_eq!(
            text(
                "<pre><span class='line'>a</span><br><span class='line'></span><br><span class='line'>b</span><br></pre>",
                "pre"
            ),
            "a\n\nb\n"
        );
        assert_eq!(
            text(
                "<pre><span class='line'>a\n</span><span class='line'>\n</span><span class='line'>b\n</span></pre>",
                "pre"
            ),
            "a\n\nb\n"
        );
    }
    #[test]
    fn codemirror_content_excludes_editor_chrome_and_recovers_language() {
        let source = "<pre><div><div><span>Python</span><button>Run</button></div><div class='cm-editor'><div class='cm-gutters'>1 2 3</div><div class='cm-content'><div class='cm-line'>x = 1</div><div class='cm-line'><br></div><div class='cm-line'>print(x)</div></div></div></div></pre>";
        assert_eq!(
            code(source, "pre"),
            "<pre><code class=\"language-python\">x = 1\n\nprint(x)</code></pre>"
        );
    }
    #[test]
    fn nested_code_pre_and_expressive_flex_rows_become_one_block() {
        let source = "<code class='language-typescript'>\n <pre><div class='flex-row'><span class='text-end'>1</span><div>type X = {</div></div><div class='flex-row'><span class='text-end'>2</span><div>  n: number</div></div><div class='flex-row'><span class='text-end'>3</span><div>}</div></div></pre>\n</code>";
        assert_eq!(
            code(source, "code"),
            "<pre><code class=\"language-typescript\">type X = {\n  n: number\n}</code></pre>"
        );
        assert_eq!(
            text(
                "<pre><code><div class='ec-line'><div class='gutter'>1</div><div class='code'>a</div></div><div class='ec-line'><div class='gutter'>2</div><div class='code'>b</div></div></code></pre>",
                "pre"
            ),
            "a\nb"
        );
    }
    #[test]
    fn shiki_rehype_and_mintlify_keep_language_and_strip_only_controls() {
        let source = "<div class='code-block' language='tsx'><div data-floating-buttons><button>Copy</button><span>Copy</span></div><pre class='shiki'><code language='tsx'><span class='line'>&lt;Thing</span>\n<span class='line'>  n={42} /&gt;</span>\n<button class='rehype-pretty-copy'>Copy</button><style>bad CSS</style></code></pre><div data-fade-overlay>overlay</div></div>";
        assert_eq!(
            code(source, ".code-block"),
            "<pre><code class=\"language-tsx\">&lt;Thing\n  n={42} /&gt;\n</code></pre>"
        );
    }
    #[test]
    fn react_header_requires_a_language_and_a_copy_control() {
        assert_eq!(
            code(
                "<div><div><span>Java</span><button>Copy</button></div><div><pre><code class='language-java'>class A {}</code></pre></div></div>",
                "div"
            ),
            "<pre><code class=\"language-java\">class A {}</code></pre>"
        );
        assert!(
            !normalized(
                "<div><div>Explanation<button>Copy</button></div><pre>code</pre></div>",
                "div"
            )
            .0
        );
    }
    #[test]
    fn a_markdown_header_is_a_label_and_the_opening_line_break_is_markup() {
        // X's Article code block: a `markdown` header with a copy button, and
        // code that opens with a line break inside a highlighter's span.
        assert_eq!(
            code(
                "<div><div><div><span>markdown</span></div><div><button aria-label='Copy to clipboard'></button></div></div><pre><code class='language-markdown'><span>\nvault/\n  notes/</span></code></pre></div>",
                "div"
            ),
            "<pre><code class=\"language-markdown\">vault/\n  notes/</code></pre>"
        );
        // Only one break is the markup's; a second is a blank first line.
        assert_eq!(
            code("<pre><code>\r\n\n  x</code></pre>", "pre"),
            "<pre><code>\n  x</code></pre>"
        );
    }
    #[test]
    fn a_footer_with_the_language_and_a_copy_button_is_not_code_or_prose() {
        // nodejs.org's CodeBox: CSS-module classes, the language and a copy
        // button in a bar after the block.
        let source = "<div class='fFLmHq_root'><pre class='fFLmHq_content shiki language-cjs'><code><span class='line'>const http = require('node:http');</span></code></pre><div class='fFLmHq_footer'><span class='fFLmHq_language'>JavaScript</span><button type='button'><svg></svg>Copy to clipboard</button></div></div>";
        assert_eq!(
            code(source, "div"),
            "<pre><code class=\"language-cjs\">const http = require('node:http');</code></pre>"
        );
        // A bar after the block that says more than a language is the page's.
        let banner = "<div><pre>x</pre><div><span>Run this in your terminal</span><button>Copy</button></div></div>";
        assert!(!normalized(banner, "div").0);
    }
    #[test]
    fn a_copy_header_names_its_language_in_at_most_the_longest_label() {
        // The longest label, in pieces between blank text and controls.
        let header = |label: &str| {
            format!(
                "<div><div>\n  <span>{label}</span>\n  <button>Copy code</button>\n</div><pre>x</pre></div>"
            )
        };
        let source = header("Shell <b>Script</b>");
        assert_eq!(
            code(&source, "div"),
            "<pre><code class=\"language-bash\">x</code></pre>"
        );
        // A banner that starts with a language name is not a label.
        for longer in ["Shell Script!", "Rust tips and tricks"] {
            assert!(!normalized(&header(longer), "div").0, "{longer}");
        }
    }
    #[test]
    fn hidden_and_executable_nodes_never_enter_code_but_escaped_examples_do() {
        let source = "<pre><code>start<span hidden>secret</span><script>execute()</script><template>secret2</template><span style='visibility:hidden'>secret3</span><button>Copy</button><span class='hover-container'>metadata</span> &lt;script&gt;example&lt;/script&gt;</code></pre>";
        assert_eq!(text(source, "pre"), "start <script>example</script>");
    }
    /// Twoslash (nodejs.org) wraps identifiers with type popups in buttons
    /// inside the highlighted lines: they are code. A copy button beside the
    /// lines, a hidden one and a popup's type text are not.
    #[test]
    fn a_button_inside_a_code_line_is_code_text() {
        let source = "<pre class='shiki twoslash language-cjs'><button class='copy'>Copy</button><code>\
            <span class='line'><span>const {</span><span> </span><span><button class='twoslash-hover'>createServer</button></span><span> } = </span>\
            <span><button data-state='closed' class='twoslash-hover'><span class='twoslash-popup-container'>function require(id: string): any</span>require</button></span><span>('node:http');</span></span>\n\
            <span class='line'><span>const </span><span role='button'>port</span><span> = 3000;</span><button hidden>secret</button></span></code></pre>";
        assert_eq!(
            text(source, "pre"),
            "const { createServer } = require('node:http');\nconst port = 3000;"
        );
    }
    #[test]
    fn language_attributes_are_bounded_and_html_safe() {
        assert_eq!(
            code(
                "<pre data-language='&quot; onclick=evil'><code class='language-rust'>x</code></pre>",
                "pre"
            ),
            "<pre><code class=\"language-rust\">x</code></pre>"
        );
        assert_eq!(
            code("<pre data-language='&quot; onclick=evil'>x</pre>", "pre"),
            "<pre><code>x</code></pre>"
        );
    }
    #[test]
    fn deep_code_fails_atomically_instead_of_recursing_without_a_bound() {
        let source = format!(
            "<pre>{}x{}</pre>",
            "<span>".repeat(300),
            "</span>".repeat(300)
        );
        let html = Html::parse_fragment(&source);
        let element = html
            .select(&Selector::parse("pre").unwrap())
            .next()
            .unwrap();
        let mut output = Out::markup();
        output.text("already written");
        assert!(render(element, &mut output, 0).is_err());
        assert_eq!(output.into_markup(), "already written");
    }
    #[test]
    fn classifier_and_walker_share_block_boundaries_and_global_depth_budget() {
        let html = Html::parse_fragment(
            "<div class='cm-editor'><div class='cm-content'><div class='cm-line'>1</div></div></div><div class='highlight'><p>prose</p><pre>x</pre></div>",
        );
        let editor = html
            .select(&Selector::parse(".cm-editor").unwrap())
            .next()
            .unwrap();
        assert!(is_block(editor));
        let mixed = html
            .select(&Selector::parse(".highlight").unwrap())
            .next()
            .unwrap();
        assert!(!is_block(mixed));
        let mut output = Out::markup();
        assert!(render(editor, &mut output, 255).is_err());
        assert!(output.markup.is_empty());
        assert!(render(editor, &mut output, 250).unwrap());
    }
    #[test]
    fn pygments_table_gutters_and_code_numbers_have_distinct_ownership() {
        let source = "<table class='highlighttable'><tr><td class='linenos'><div class='linenodiv'><pre>1\n2</pre></div></td><td class='code'><div class='highlight'><pre><span class='mi'>123</span> + 4\n5</pre></div></td></tr></table>";
        assert_eq!(text(source, "table"), "123 + 4\n5");
        assert_eq!(code(source, "table").matches("<pre>").count(), 1);
        for style in [
            r"content:x\;user-select:none",
            "user-select:none !bogus",
            "--user-select:none",
            "content:';user-select:none'",
            "/* user-select:none; */color:red",
        ] {
            let source = format!(
                "<pre><span style='display:flex'><span style=\"{style}\">123</span><span> + 4</span></span></pre>"
            );
            assert_eq!(text(&source, "pre"), "123 + 4", "{style}");
        }
    }
    #[test]
    fn codemirror_five_wrapped_rows_preserve_blanks_without_gutter_text() {
        let source = "<div class='CodeMirror'><div class='CodeMirror-gutters'>123</div><div class='CodeMirror-code'><div><div class='CodeMirror-gutter-wrapper'><div class='CodeMirror-linenumber'>1</div></div><pre class='CodeMirror-line'><span>first</span></pre></div><div><div class='CodeMirror-gutter-wrapper'>2</div><pre class='CodeMirror-line'></pre></div><div><div class='CodeMirror-gutter-wrapper'>3</div><pre class='CodeMirror-line'><span>last</span></pre></div></div></div>";
        assert_eq!(text(source, ".CodeMirror"), "first\n\nlast");
    }
    #[test]
    fn multiple_codemirror_contents_and_peripheral_code_are_not_dropped() {
        let source = "<pre><div class='cm-content'><div class='cm-line'>first()</div></div><div class='cm-content'><div class='cm-line'>second()</div></div></pre>";
        assert_eq!(text(source, "pre"), "first()\nsecond()");
        let source = "<pre>prefix()\n<div class='cm-content'><div class='cm-line'>middle()</div></div>\nsuffix()</pre>";
        assert_eq!(text(source, "pre"), "prefix()\nmiddle()\nsuffix()");
        let source = "<pre><div><span>Python</span><button>Copy</button></div><div class='cm-editor'><div class='cm-content'><div class='cm-line'>first()</div></div></div><div class='cm-editor'><div class='cm-content'><div class='cm-line'>second()</div></div></div></pre>";
        assert_eq!(text(source, "pre"), "first()\nsecond()");
    }
    #[test]
    fn hidden_editor_preview_cannot_replace_the_visible_content() {
        let source = "<pre><div class='cm-content' hidden><div class='cm-line'>secret</div></div><div class='cm-content'><div class='cm-line'>visible</div></div></pre>";
        assert_eq!(text(source, "pre"), "visible");
    }
    #[test]
    fn consecutive_editor_breaks_survive_both_html_code_and_markdown_rendering() {
        let source = "<pre><div class='cm-content'>first()<br><br><br>second()</div></pre>";
        let cleaned = code(source, "pre");
        assert_eq!(cleaned, "<pre><code>first()\n\n\nsecond()</code></pre>");
        assert_eq!(
            super::super::render_sanitized(&cleaned).unwrap(),
            "```\nfirst()\n\n\nsecond()\n```"
        );
    }

    #[test]
    fn wide_sibling_blocks_keep_order_text_and_nearest_language_precedence() {
        let mut source = String::from(
            "<div class='highlight'><div><span>Java</span><button>Copy</button></div>",
        );
        let mut expected = String::new();
        for index in 0..512 {
            let body = format!("block_{index}()\n\n  42  ");
            let (opening, closing, language) = match index % 4 {
                0 => (
                    "<pre data-language='Python'><code data-lang='Rust'>",
                    "</code></pre>",
                    "rust",
                ),
                1 => (
                    "<pre data-language='Python'><code>",
                    "</code></pre>",
                    "python",
                ),
                2 => (
                    "<section data-lang='Go'><pre><code>",
                    "</code></pre></section>",
                    "go",
                ),
                _ => ("<pre><code>", "</code></pre>", "java"),
            };
            source.push_str(opening);
            source.push_str(&body);
            source.push_str(closing);
            expected.push_str(&format!(
                "<pre><code class=\"language-{language}\">{body}</code></pre>"
            ));
        }
        source.push_str("</div>");
        assert_eq!(code(&source, ".highlight"), expected);
    }

    #[test]
    fn wide_unlabelled_blocks_do_not_invent_a_shared_language_or_drop_a_sibling() {
        for count in [1, 32, 512] {
            let mut source = String::from("<div class='highlight'>");
            let mut expected = String::new();
            for index in 0..count {
                source.push_str(&format!("<pre>item_{index} &lt; {count}</pre>"));
                expected.push_str(&format!(
                    "<pre><code>item_{index} &lt; {count}</code></pre>"
                ));
            }
            source.push_str("</div>");
            assert_eq!(code(&source, ".highlight"), expected);
        }
    }

    #[test]
    fn scope_attributes_precede_headers_and_first_header_still_wins() {
        let source = "<div class='highlight' data-language='typescript'><div><span>Java</span><button>Copy</button></div><pre>x</pre><pre><code class='language-rust'>y</code></pre></div>";
        assert_eq!(
            code(source, ".highlight"),
            "<pre><code class=\"language-typescript\">x</code></pre><pre><code class=\"language-rust\">y</code></pre>"
        );
        let source = "<div class='highlight'><div><span>Python</span><button>Copy</button></div><div><span>Rust</span><button>Copy</button></div><pre>x</pre><pre>y</pre></div>";
        assert_eq!(
            code(source, ".highlight"),
            "<pre><code class=\"language-python\">x</code></pre><pre><code class=\"language-python\">y</code></pre>"
        );
    }

    #[test]
    fn ordinary_wide_prose_and_third_sibling_do_not_become_editor_wrappers() {
        let mut source = String::from("<div>");
        for index in 0..512 {
            source.push_str(&format!("<p>Ordinary paragraph {index}.</p>"));
        }
        source.push_str("</div>");
        assert_eq!(normalized(&source, "div"), (false, String::new()));
        assert_eq!(
            normalized(
                "<div><div>Rust<button>Copy</button></div><pre>x</pre><p>Keep this explanation.</p></div>",
                "div"
            ),
            (false, String::new())
        );
        assert_eq!(
            text(
                "<pre><span style='display:flex'><span style='user-select:none'>1</span><span> + </span><span>2</span></span></pre>",
                "pre"
            ),
            "1 + 2"
        );
        // Visible MathML beside a Copy button is substantive content, never a language-only copy header.
        assert_eq!(
            normalized(
                "<div><div>Rust<math><mi>x</mi></math><button>Copy</button></div><pre>fn main() {}</pre></div>",
                "div"
            ),
            (false, String::new())
        );
    }

    #[test]
    fn vitepress_shiki_wrapper_recovers_language_and_strips_copy_and_lang_controls() {
        let source = r#"<div class="language-ts" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">ts</span><pre class="shiki shiki-themes github-light github-dark twoslash lsp" style="--shiki-light:#24292e"><code><span class="line"><span>import.meta.hot?.accept()</span></span></code></pre></div>"#;
        assert_eq!(
            code(source, "div"),
            "<pre><code class=\"language-ts\">import.meta.hot?.accept()</code></pre>"
        );
        // Active tab in a VitePress code group.
        let active = r#"<div class="language-js active" dir="ltr"><button title="Copy code" class="copy"></button><span class="lang">js</span><pre class="shiki"><code><span class="line">export default {}</span></code></pre></div>"#;
        assert_eq!(
            code(active, "div"),
            "<pre><code class=\"language-js\">export default {}</code></pre>"
        );
        // Adaptive theme wrapper without a `language-*` class falls back to `<span class="lang">`.
        let adaptive = r#"<div class="vp-adaptive-theme"><button class="copy"></button><span class="lang">bash</span><pre class="shiki"><code><span class="line">npm run dev</span></code></pre></div>"#;
        assert_eq!(
            code(adaptive, "div"),
            "<pre><code class=\"language-bash\">npm run dev</code></pre>"
        );
        // Ordinary prose or mixed content inside `div.language-*` is never captured.
        assert_eq!(
            normalized(
                "<div class='language-ts'><p>Explanation</p><pre>const x = 1</pre></div>",
                "div"
            ),
            (false, String::new())
        );
        assert_eq!(
            normalized(
                "<div class='language-en'><p>Ordinary prose.</p></div>",
                "div"
            ),
            (false, String::new())
        );
    }

    #[test]
    fn direct_pre_target_recovers_language_from_ancestor_highlight_source_wrapper() {
        let source = r#"<article><div class="highlight highlight-source-ts"><pre><code>const answer: number = 42;</code></pre></div></article>"#;
        assert_eq!(
            code(source, "pre"),
            "<pre><code class=\"language-ts\">const answer: number = 42;</code></pre>"
        );
    }

    #[test]
    fn sphinx_highlight_lang_recovers_python_c_bash_sql_rust_and_ignores_default() {
        let py = r#"<div class="highlight-python3 notranslate"><div class="highlight"><pre><span></span><span class="gp">&gt;&gt;&gt; </span><span class="mi">2</span> <span class="o">+</span> <span class="mi">2</span>
<span class="go">4</span></pre></div></div>"#;
        assert_eq!(
            code(py, ".highlight-python3"),
            "<pre><code class=\"language-python\">&gt;&gt;&gt; 2 + 2\n4</code></pre>"
        );
        // Also works when targeting the inner `.highlight` or `<pre>` directly.
        assert_eq!(
            code(py, ".highlight"),
            "<pre><code class=\"language-python\">&gt;&gt;&gt; 2 + 2\n4</code></pre>"
        );

        for (cls, expected_lang) in [
            ("highlight-c", "c"),
            ("highlight-bash", "bash"),
            ("highlight-sql", "sql"),
            ("highlight-rust", "rust"),
            ("highlight-pycon", "python"),
        ] {
            let src = format!(
                r#"<div class="{cls} notranslate"><div class="highlight"><pre>sample()</pre></div></div>"#
            );
            assert_eq!(
                code(&src, &format!(".{cls}")),
                format!("<pre><code class=\"language-{expected_lang}\">sample()</code></pre>"),
                "{cls}"
            );
        }

        // Non-language Sphinx classes like `highlight-default` / `highlight-none` must not emit a bogus language.
        for non_lang in ["highlight-default", "highlight-none", "highlight-wrapper"] {
            let src = format!(
                r#"<div class="{non_lang}"><div class="highlight"><pre>plain text</pre></div></div>"#
            );
            assert_eq!(
                code(&src, ".highlight"),
                "<pre><code>plain text</code></pre>",
                "{non_lang}"
            );
        }
    }

    #[test]
    fn highlightjs_bare_classes_and_line_number_tables_are_supported() {
        assert_eq!(
            code(
                r#"<pre><code class="hljs python">def f(): pass</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-python\">def f(): pass</code></pre>"
        );
        assert_eq!(
            code(
                r#"<pre class="hljs rust"><code>fn main() {}</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-rust\">fn main() {}</code></pre>"
        );
        assert_eq!(
            code(
                r#"<pre><code class="hljs js">const x = 1;</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-js\">const x = 1;</code></pre>"
        );
        assert_eq!(
            code(
                r#"<pre><code class="hljs python3">print(1)</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-python\">print(1)</code></pre>"
        );
        assert_eq!(
            code(
                r#"<pre><code class="hljs nohighlight">plain</code></pre>"#,
                "pre"
            ),
            "<pre><code>plain</code></pre>"
        );

        // Highlight.js line-number table inside `<pre><code>`.
        let ln_table = r#"<pre><code class="hljs python"><table class="hljs-ln"><tbody>
            <tr>
                <td class="hljs-ln-line hljs-ln-numbers" data-line-number="1"><div class="hljs-ln-n" data-line-number="1">1</div></td>
                <td class="hljs-ln-line hljs-ln-code" data-line-number="1">def hello():</td>
            </tr>
            <tr>
                <td class="hljs-ln-line hljs-ln-numbers" data-line-number="2"><div class="hljs-ln-n" data-line-number="2">2</div></td>
                <td class="hljs-ln-line hljs-ln-code" data-line-number="2">    return 42</td>
            </tr>
        </tbody></table></code></pre>"#;
        assert_eq!(
            code(ln_table, "pre"),
            "<pre><code class=\"language-python\">def hello():\n    return 42</code></pre>"
        );
        // Standalone Highlight.js line-number table (without outer `<pre>`) and empty CSS-only number cells.
        let standalone_ln = r#"<table class="hljs-ln language-rust"><tbody>
            <tr>
                <td class="hljs-ln-line hljs-ln-numbers" data-line-number="1"><div class="hljs-ln-n" data-line-number="1"></div></td>
                <td class="hljs-ln-line hljs-ln-code" data-line-number="1">fn main() {</td>
            </tr>
            <tr>
                <td class="hljs-ln-line hljs-ln-numbers" data-line-number="2"><div class="hljs-ln-n" data-line-number="2"></div></td>
                <td class="hljs-ln-line hljs-ln-code" data-line-number="2">    println!("hi");</td>
            </tr>
            <tr>
                <td class="hljs-ln-line hljs-ln-numbers" data-line-number="3"><div class="hljs-ln-n" data-line-number="3"></div></td>
                <td class="hljs-ln-line hljs-ln-code" data-line-number="3">}</td>
            </tr>
        </tbody></table>"#;
        assert_eq!(
            code(standalone_ln, "table"),
            "<pre><code class=\"language-rust\">fn main() {\n    println!(&quot;hi&quot;);\n}</code></pre>"
        );
    }

    #[test]
    fn writerside_bare_code_block_and_prismjs_wrappers_are_captured() {
        let writerside = "<div class=\"code-block\" data-lang=\"http\">GET https://api.example.com/items\n\n> {%\n    console.log(response.status)\n%}</div>";
        assert_eq!(
            code(writerside, ".code-block"),
            "<pre><code class=\"language-http\">GET https://api.example.com/items\n\n&gt; {%\n    console.log(response.status)\n%}</code></pre>"
        );
        // End-to-end extraction on a full page preserves the fenced Writerside block.
        let full_doc = super::super::extract_html(
            &format!("<main><article><h1>API</h1><p>Example:</p>{writerside}</article></main>"),
            None,
        )
        .unwrap();
        assert!(
            full_doc
                .markdown
                .contains("```http\nGET https://api.example.com/items"),
            "{}",
            full_doc.markdown
        );
        // Bare `div.code-block` without `data-lang` stays ordinary content.
        assert_eq!(
            normalized("<div class=\"code-block\">This is prose.</div>", "div"),
            (false, String::new())
        );

        let prism = r#"<div class="wp-prismjs-container"><div class="code-toolbar"><button>Copy</button></div><pre class="language-rust"><code>let x = 1;</code></pre></div>"#;
        assert_eq!(
            code(prism, ".wp-prismjs-container"),
            "<pre><code class=\"language-rust\">let x = 1;</code></pre>"
        );
    }

    #[test]
    fn github_compound_highlight_scope_classes_normalize_cleanly() {
        for (cls, expected_lang) in [
            ("highlight highlight-text-html-basic", "html"),
            ("highlight highlight-source-shell", "bash"),
            ("highlight highlight-source-js", "js"),
            ("highlight highlight-source-js-jsx", "jsx"),
            ("highlight highlight-text-html-php", "php"),
            ("highlight highlight-text-plain", "text"),
            ("highlight highlight-source-c++", "cpp"),
        ] {
            let src = format!(r#"<div class="{cls}"><pre>snippet</pre></div>"#);
            assert_eq!(
                code(&src, ".highlight"),
                format!("<pre><code class=\"language-{expected_lang}\">snippet</code></pre>"),
                "{cls}"
            );
        }
    }

    #[test]
    fn writerside_dedentation_preserves_multibyte_utf8_whitespace_and_div_line_breaks() {
        // U+3000 IDEOGRAPHIC SPACE on the second line must never be sliced at a
        // 1-byte ASCII offset and silently dropped.
        let utf8_ws =
            "<div class=\"code-block\" data-lang=\"python\"> x = 1\n\u{3000}return x</div>";
        assert_eq!(text(utf8_ws, ".code-block"), " x = 1\n\u{3000}return x");
        let full_utf8 =
            super::super::extract_html(&format!("<main><article>{utf8_ws}</article></main>"), None)
                .unwrap();
        assert!(
            full_utf8
                .markdown
                .contains("```python\n x = 1\n\u{3000}return x\n```"),
            "{}",
            full_utf8.markdown
        );

        // Shared leading ASCII indentation is still stripped safely before U+3000.
        let shared_ascii =
            "<div class=\"code-block\" data-lang=\"python\">  x = 1\n  \u{3000}return x</div>";
        assert_eq!(text(shared_ascii, ".code-block"), "x = 1\n\u{3000}return x");

        // Mixed tabs and spaces do not strip mismatched indentation.
        assert_eq!(excerpt_lines("\tfoo\n    bar"), "\tfoo\n    bar");
        assert_eq!(excerpt_lines("\t\tfoo\n\tbar"), "\tfoo\nbar");

        // Direct `<div>` line children inside Writerside emit line breaks instead
        // of concatenating onto a single line.
        let div_lines = "<div class=\"code-block\" data-lang=\"python\"><div>if x:</div><div>    f()</div></div>";
        assert_eq!(text(div_lines, ".code-block"), "if x:\n    f()");
        let full_divs = super::super::extract_html(
            &format!("<main><article>{div_lines}</article></main>"),
            None,
        )
        .unwrap();
        assert!(
            full_divs
                .markdown
                .contains("```python\nif x:\n    f()\n```"),
            "{}",
            full_divs.markdown
        );

        // Pretty-printed `<div>` line children with syntax spans and empty blank
        // lines preserve exact code indentation and blank lines.
        let pretty_divs = "<div class=\"code-block\" data-lang=\"python\">\n  <div><span>if</span> x:</div>\n  <div></div>\n  <div>    f()</div>\n</div>";
        assert_eq!(text(pretty_divs, ".code-block"), "if x:\n\n    f()");
    }

    #[test]
    fn bcp47_locale_classes_on_non_code_wrappers_do_not_tag_code_blocks() {
        // Czech (`lang-cs`), German (`lang-de`), Japanese (`lang-ja`), etc. on
        // ordinary page containers must not label inner code as C# or another language.
        for locale in [
            "lang-cs", "lang-de", "lang-fr", "lang-es", "lang-ja", "lang-zh", "lang-en",
        ] {
            let html = format!(
                r#"<html><body><main><div class="{locale}"><pre><code>ls -la</code></pre></div></main></body></html>"#
            );
            let doc = super::super::extract_html(&html, None).unwrap();
            assert!(
                doc.markdown.contains("```\nls -la\n```"),
                "locale={locale} md={}",
                doc.markdown
            );
        }

        // `lang-cs` directly on `<code>`, `<pre>`, or a confirmed highlighter wrapper still works.
        assert_eq!(
            code(
                r#"<pre><code class="lang-cs">var x = 1;</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-cs\">var x = 1;</code></pre>"
        );
        assert_eq!(
            code(
                r#"<pre class="lang-cs"><code>var x = 1;</code></pre>"#,
                "pre"
            ),
            "<pre><code class=\"language-cs\">var x = 1;</code></pre>"
        );
        assert_eq!(
            code(
                r#"<div class="highlight lang-cs"><pre><code>var x = 1;</code></pre></div>"#,
                ".highlight"
            ),
            "<pre><code class=\"language-cs\">var x = 1;</code></pre>"
        );
    }
}
