//! MathML, MathJax v3 CHTML, LaTeX image, and math/image Markdown safety helpers.
use super::{Attribute, Out, has_any_class, has_class, selector};
use crate::{Error, Result};
use scraper::{ElementRef, Html, Node};
use std::borrow::Cow;
use unicode_normalization::UnicodeNormalization;

/// MathML / CHTML nesting read at most; a deeper formula is kept as plain text.
pub(super) const MAX_MATH_DEPTH: usize = 64;

const MATHML_NODE_NAMES: &[&str] = &[
    "annotation",
    "maction",
    "math",
    "menclose",
    "merror",
    "mfenced",
    "mfrac",
    "mi",
    "mlabeledtr",
    "mmultiscripts",
    "mn",
    "mo",
    "mover",
    "mpadded",
    "mphantom",
    "mprescripts",
    "mroot",
    "mrow",
    "ms",
    "mspace",
    "msqrt",
    "mstyle",
    "msub",
    "msubsup",
    "msup",
    "mtable",
    "mtd",
    "mtext",
    "mtr",
    "munder",
    "munderover",
    "none",
    "semantics",
];

const COMPLEX_MATHML_NODE_NAMES: &[&str] = &[
    "menclose",
    "mfrac",
    "mlabeledtr",
    "mmultiscripts",
    "mover",
    "mroot",
    "msqrt",
    "msub",
    "msubsup",
    "msup",
    "mtable",
    "mtd",
    "mtr",
    "munder",
    "munderover",
];

const MJX_DROP_TAGS: &[&str] = &[
    "mjx-nstrut",
    "mjx-dstrut",
    "mjx-strut",
    "mjx-line",
    "mjx-spacer",
    "mjx-break",
    "mjx-mark",
    "mjx-surd",
];

pub(super) fn tex_script(element: ElementRef<'_>) -> Option<bool> {
    if element.value().name() != "script" {
        return None;
    }
    let mut parts = element.value().attribute("type")?.split(';');
    if !parts.next()?.trim().eq_ignore_ascii_case("math/tex") {
        return None;
    }
    Some(parts.any(|part| {
        part.split_once('=').is_some_and(|(key, value)| {
            key.trim().eq_ignore_ascii_case("mode") && value.trim().eq_ignore_ascii_case("display")
        })
    }))
}

pub(super) fn math_symbol(value: &str) -> String {
    let symbol = match value {
        "α" => r"\alpha",
        "β" => r"\beta",
        "γ" => r"\gamma",
        "δ" => r"\delta",
        "ε" => r"\epsilon",
        "ζ" => r"\zeta",
        "η" => r"\eta",
        "θ" => r"\theta",
        "ι" => r"\iota",
        "κ" => r"\kappa",
        "λ" => r"\lambda",
        "μ" => r"\mu",
        "ν" => r"\nu",
        "ξ" => r"\xi",
        "π" => r"\pi",
        "ρ" => r"\rho",
        "σ" => r"\sigma",
        "τ" => r"\tau",
        "υ" => r"\upsilon",
        "ϕ" => r"\phi",
        "φ" => r"\varphi",
        "χ" => r"\chi",
        "ψ" => r"\psi",
        "ω" => r"\omega",
        "Γ" => r"\Gamma",
        "Δ" => r"\Delta",
        "Θ" => r"\Theta",
        "Λ" => r"\Lambda",
        "Ξ" => r"\Xi",
        "Π" => r"\Pi",
        "Σ" => r"\Sigma",
        "Φ" => r"\Phi",
        "Ψ" => r"\Psi",
        "Ω" => r"\Omega",
        "≠" => r"\neq",
        "≤" => r"\leq",
        "≥" => r"\geq",
        "≈" => r"\approx",
        "≡" => r"\equiv",
        "∝" => r"\propto",
        "∼" => r"\sim",
        "≃" => r"\simeq",
        "≅" => r"\cong",
        "≪" => r"\ll",
        "≫" => r"\gg",
        "±" => r"\pm",
        "∓" => r"\mp",
        "×" => r"\times",
        "÷" => r"\div",
        "∞" => r"\infty",
        "∑" => r"\sum",
        "∏" => r"\prod",
        "∫" => r"\int",
        "∮" => r"\oint",
        "∂" => r"\partial",
        "∇" => r"\nabla",
        "→" => r"\rightarrow",
        "←" => r"\leftarrow",
        "⇒" => r"\Rightarrow",
        "⇐" => r"\Leftarrow",
        "↦" => r"\mapsto",
        "∈" => r"\in",
        "∉" => r"\notin",
        "⊂" => r"\subset",
        "⊃" => r"\supset",
        "⊆" => r"\subseteq",
        "⊇" => r"\supseteq",
        "∪" => r"\cup",
        "∩" => r"\cap",
        "∧" => r"\wedge",
        "∨" => r"\vee",
        "¬" => r"\neg",
        "∅" => r"\emptyset",
        "∀" => r"\forall",
        "∃" => r"\exists",
        "⟹" => r"\implies",
        "⟸" => r"\impliedby",
        "⟺" => r"\iff",
        "⟨" => r"\langle",
        "⟩" => r"\rangle",
        "⌊" => r"\lfloor",
        "⌋" => r"\rfloor",
        "⌈" => r"\lceil",
        "⌉" => r"\rceil",
        "⋯" => r"\cdots",
        "…" => r"\ldots",
        "⋅" | "·" => r"\cdot",
        "⋆" => r"\star",
        "∗" => r"\ast",
        "∘" => r"\circ",
        "⊕" => r"\oplus",
        "⊗" => r"\otimes",
        "⊥" => r"\perp",
        "∥" => r"\parallel",
        "†" => r"\dagger",
        "′" => "'",
        "″" => "''",
        "−" => "-",
        "\u{2061}" | "\u{2062}" | "\u{2063}" | "\u{2064}" => "",
        _ => value,
    };
    symbol.to_owned()
}

fn accent_command(raw: &str) -> Option<&'static str> {
    match raw.trim() {
        "˙" | "̇" => Some("dot"),
        "¨" | "̈" => Some("ddot"),
        "¯" | "‾" => Some("overline"),
        "^" | "̂" => Some("hat"),
        "~" | "̃" | "˜" => Some("tilde"),
        "→" | "⃗" => Some("vec"),
        "⏞" => Some("overbrace"),
        _ => None,
    }
}

fn escape_math_text(text: &str) -> String {
    let mut escaped = String::new();
    for character in text.chars() {
        match character {
            '\\' => escaped.push_str(r"\textbackslash{}"),
            '{' | '}' | '$' | '&' | '%' | '#' | '_' => {
                escaped.push('\\');
                escaped.push(character);
            }
            '^' => escaped.push_str(r"\textasciicircum{}"),
            '~' => escaped.push_str(r"\textasciitilde{}"),
            _ => escaped.push(character),
        }
    }
    format!(r"\text{{{escaped}}}")
}

fn inert_math_node(name: &str) -> bool {
    matches!(
        name,
        "script" | "style" | "annotation-xml" | "iframe" | "object" | "embed" | "template"
    )
}

fn math_text(element: ElementRef<'_>, depth: usize) -> Result<String> {
    if inert_math_node(element.value().name()) {
        return Ok(String::new());
    }
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let mut result = String::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            result.push_str(&math_text(child, depth + 1)?);
        } else if let Node::Text(text) = child.value() {
            result.push_str(text);
        }
    }
    Ok(result)
}

/// Strip a single balanced outer pair of parentheses from a rendered equation
/// tag (`(1)`, `\text{(1)}`, `\text{(} \star \text{)}`), so `\tag{...}` emits
/// clean single parentheses instead of `((1))`.
fn strip_outer_tag_parens(raw: &str) -> String {
    let s = raw.trim();
    if let Some(inner) = s
        .strip_prefix(r"\text{(}")
        .and_then(|rest| rest.strip_suffix(r"\text{)}"))
    {
        return inner.trim().to_owned();
    }
    if let Some(inner) = s
        .strip_prefix(r"\text{(")
        .and_then(|rest| rest.strip_suffix(r")}"))
    {
        return inner.trim().to_owned();
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|rest| rest.strip_suffix(')')) {
        return inner.trim().to_owned();
    }
    s.to_owned()
}

fn format_labeled_row(label: &str, content_cells: &[String]) -> String {
    let content = content_cells
        .iter()
        .filter(|part| !part.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" & ");
    let tag = strip_outer_tag_parens(label);
    if content.is_empty() {
        return tag;
    }
    if tag.is_empty() {
        return content;
    }
    format!(r"{content} \tag{{{tag}}}")
}

pub(super) fn mathml(element: ElementRef<'_>, depth: usize) -> Result<String> {
    if inert_math_node(element.value().name()) {
        return Ok(String::new());
    }
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let name = element.value().name();
    let children = element.child_elements().collect::<Vec<_>>();

    // Single-row `<mtable><mlabeledtr><mtd>label</mtd><mtd>eq</mtd></mlabeledtr></mtable>`
    // (MathJax `\tag{...}`) is a single tagged equation, not a matrix or aligned
    // system: render it horizontally with a right-side `\tag{...}`.
    if name == "mtable" {
        let rows: Vec<_> = children
            .iter()
            .copied()
            .filter(|child| matches!(child.value().name(), "mtr" | "mlabeledtr"))
            .collect();
        if rows.len() == 1 && rows[0].value().name() == "mlabeledtr" {
            let cells: Vec<_> = rows[0]
                .child_elements()
                .filter(|child| child.value().name() == "mtd")
                .collect();
            if cells.len() >= 2 {
                let label = mathml(cells[0], depth + 2)?;
                let mut content_cells = Vec::with_capacity(cells.len() - 1);
                for &cell in &cells[1..] {
                    content_cells.push(mathml(cell, depth + 2)?);
                }
                return Ok(format_labeled_row(&label, &content_cells));
            }
        }
    }

    let mut parts = Vec::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            if !matches!(child.value().name(), "annotation" | "annotation-xml") {
                parts.push(mathml(child, depth + 1)?);
            }
        } else if let Node::Text(text) = child.value()
            && !text.trim().is_empty()
        {
            parts.push(text.trim().to_owned());
        }
    }
    let joined = parts
        .iter()
        .filter(|part| !part.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let text = if matches!(name, "mi" | "mn" | "mo" | "mtext" | "ms") {
        math_text(element, depth)?
    } else {
        String::new()
    };
    let text = text.trim();
    let at = |index: usize| parts.get(index).map(String::as_str).unwrap_or("");
    Ok(match name {
        "semantics" => parts.into_iter().next().unwrap_or_default(),
        "annotation" | "annotation-xml" | "none" | "mprescripts" => String::new(),
        "mi" if text.chars().count() > 1 && text.chars().all(char::is_alphabetic) => {
            format!(r"\mathrm{{{text}}}")
        }
        "mi" | "mn" | "mo" => math_symbol(text),
        "mtext" | "ms" => escape_math_text(text),
        "mspace" => r"\;".into(),
        "msup" if parts.len() >= 2 => format!("{}^{{{}}}", at(0), at(1)),
        "msub" if parts.len() >= 2 => format!("{}_{{{}}}", at(0), at(1)),
        "msubsup" if parts.len() >= 3 => format!("{}_{{{}}}^{{{}}}", at(0), at(1), at(2)),
        "mfrac" if parts.len() >= 2 => format!(r"\frac{{{}}}{{{}}}", at(0), at(1)),
        "msqrt" => format!(r"\sqrt{{{joined}}}"),
        "mroot" if parts.len() >= 2 => format!(r"\sqrt[{}]{{{}}}", at(1), at(0)),
        "mover" if parts.len() >= 2 => {
            let raw = children
                .get(1)
                .map(|element| math_text(*element, depth + 1))
                .transpose()?
                .unwrap_or_default();
            accent_command(&raw).map_or_else(
                || format!(r"\overset{{{}}}{{{}}}", at(1), at(0)),
                |accent| format!("\\{accent}{{{}}}", at(0)),
            )
        }
        "munder" if parts.len() >= 2 => format!(r"\underset{{{}}}{{{}}}", at(1), at(0)),
        "munderover" if parts.len() >= 3 => format!("{}_{{{}}}^{{{}}}", at(0), at(1), at(2)),
        "mtable" => format!(r"\begin{{aligned}}{}\end{{aligned}}", parts.join(r" \\ ")),
        "mtr" => parts.join(" & "),
        "mlabeledtr" if parts.len() >= 2 => format_labeled_row(at(0), &parts[1..]),
        "mlabeledtr" => parts.join(" & "),
        "mfenced" => {
            let open = element.value().attribute("open").unwrap_or("(");
            let close = element.value().attribute("close").unwrap_or(")");
            let separators = element
                .value()
                .attribute("separators")
                .unwrap_or(",")
                .chars()
                .filter(|ch| !ch.is_whitespace())
                .collect::<Vec<_>>();
            let mut content = String::new();
            for (index, part) in parts.iter().enumerate() {
                if index > 0 && !separators.is_empty() {
                    content.push(separators[(index - 1).min(separators.len() - 1)]);
                    content.push(' ');
                }
                content.push_str(part);
            }
            let delimiter = |value: &str| match value {
                "" => ".".into(),
                "{" => r"\{".into(),
                "}" => r"\}".into(),
                value => math_symbol(value),
            };
            format!(
                r"\left{}{content}\right{}",
                delimiter(open),
                delimiter(close)
            )
        }
        "menclose" if element.value().attribute("notation") == Some("top") => {
            format!(r"\overline{{{joined}}}")
        }
        "mphantom" => format!(r"\phantom{{{joined}}}"),
        _ => joined,
    })
}

// --- MathJax v3 CHTML (`mjx-*`) -> LaTeX reconstruction ---------------------

/// Fold Mathematical Alphanumeric Symbols (`𝑧`, `𝜎`, …) via NFKC and drop
/// invisible math operators (U+2061..=U+2064).
fn normalize_math_glyphs(input: &str) -> String {
    input
        .nfkc()
        .filter(|ch| !matches!(ch, '\u{2061}'..='\u{2064}'))
        .collect()
}

fn mjx_char_text(element: ElementRef<'_>) -> String {
    let raw: String = element.text().collect();
    let normalized = normalize_math_glyphs(&raw);
    if !normalized.is_empty() {
        return normalized;
    }
    // CSS-only MathJax v3 CHTML encodes glyphs in class `mjx-c<HEX>` (e.g.
    // `mjx-c1D467` for U+1D467) with an empty `<mjx-c>` element.
    for class in element.value().classes() {
        if let Some(hex) = class.strip_prefix("mjx-c")
            && !hex.is_empty()
            && hex.len() <= 6
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
            && let Ok(code) = u32::from_str_radix(hex, 16)
            && let Some(ch) = char::from_u32(code)
        {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            return normalize_math_glyphs(s);
        }
    }
    String::new()
}

fn mjx_token_text(element: ElementRef<'_>, depth: usize) -> Result<String> {
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let name = element.value().name();
    if inert_math_node(name) || MJX_DROP_TAGS.contains(&name) {
        return Ok(String::new());
    }
    if name == "mjx-c" {
        return Ok(mjx_char_text(element));
    }
    let mut out = String::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            out.push_str(&mjx_token_text(child, depth + 1)?);
        } else if let Node::Text(text) = child.value() {
            out.push_str(&normalize_math_glyphs(text));
        }
    }
    Ok(out)
}

fn mjx_direct_child<'a>(element: ElementRef<'a>, tag: &str) -> Option<ElementRef<'a>> {
    element
        .child_elements()
        .find(|child| child.value().name() == tag)
}

fn is_mjx_opaque_boundary(tag: &str) -> bool {
    matches!(
        tag,
        "mjx-mfrac"
            | "mjx-msqrt"
            | "mjx-mroot"
            | "mjx-msub"
            | "mjx-msup"
            | "mjx-msubsup"
            | "mjx-mtable"
    )
}

/// Find a CHTML structural role element (`mjx-num`, `mjx-den`, `mjx-base`,
/// `mjx-under`, `mjx-over`, `mjx-box`, `mjx-root`) belonging to `root` without
/// descending into nested unrelated structures.
fn find_mjx_role<'a>(
    root: ElementRef<'a>,
    wanted: &str,
    stop_on_limits: bool,
) -> Option<ElementRef<'a>> {
    let mut stack: Vec<ElementRef<'a>> = root.child_elements().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        let tag = node.value().name();
        if tag == wanted {
            return Some(node);
        }
        if is_mjx_opaque_boundary(tag)
            || (stop_on_limits && matches!(tag, "mjx-munder" | "mjx-mover" | "mjx-munderover"))
        {
            continue;
        }
        let children: Vec<_> = node.child_elements().collect();
        for child in children.into_iter().rev() {
            stack.push(child);
        }
    }
    None
}

fn join_parts(parts: Vec<String>) -> String {
    parts
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn mjx_children(
    element: ElementRef<'_>,
    depth: usize,
    skip: Option<ElementRef<'_>>,
) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for child in element.child_elements() {
        if Some(child) == skip {
            continue;
        }
        out.extend(mjx_node(child, depth + 1)?);
    }
    Ok(out)
}

fn mjx_node(element: ElementRef<'_>, depth: usize) -> Result<Vec<String>> {
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let tag = element.value().name();
    if inert_math_node(tag) || MJX_DROP_TAGS.contains(&tag) {
        return Ok(Vec::new());
    }
    if tag == "mjx-c" {
        let text = mjx_char_text(element);
        let sym = math_symbol(text.trim());
        return Ok(if sym.is_empty() {
            Vec::new()
        } else {
            vec![sym]
        });
    }
    let Some(name) = tag.strip_prefix("mjx-") else {
        return Ok(Vec::new());
    };

    match name {
        "mi" => {
            let text = mjx_token_text(element, depth)?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            if trimmed.chars().count() > 1 && trimmed.chars().all(char::is_alphabetic) {
                Ok(vec![format!(r"\mathrm{{{trimmed}}}")])
            } else {
                let sym = math_symbol(trimmed);
                Ok(if sym.is_empty() {
                    Vec::new()
                } else {
                    vec![sym]
                })
            }
        }
        "mn" | "mo" => {
            let text = mjx_token_text(element, depth)?;
            let sym = math_symbol(text.trim());
            Ok(if sym.is_empty() {
                Vec::new()
            } else {
                vec![sym]
            })
        }
        "mtext" | "ms" => {
            let text = mjx_token_text(element, depth)?;
            let trimmed = text.trim();
            Ok(if trimmed.is_empty() {
                Vec::new()
            } else {
                vec![escape_math_text(trimmed)]
            })
        }
        "mspace" => Ok(vec![r"\;".into()]),
        "mfrac" => {
            let num = find_mjx_role(element, "mjx-num", true)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            let den = find_mjx_role(element, "mjx-den", true)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            if num.is_empty() && den.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![format!(r"\frac{{{num}}}{{{den}}}")])
            }
        }
        "msqrt" => {
            let target = find_mjx_role(element, "mjx-box", true).unwrap_or(element);
            let inner = join_parts(mjx_children(target, depth + 1, None)?);
            Ok(if inner.is_empty() {
                Vec::new()
            } else {
                vec![format!(r"\sqrt{{{inner}}}")]
            })
        }
        "mroot" => {
            let index = find_mjx_role(element, "mjx-root", true)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            let radicand = find_mjx_role(element, "mjx-box", true)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            if radicand.is_empty() {
                Ok(Vec::new())
            } else if index.is_empty() {
                Ok(vec![format!(r"\sqrt{{{radicand}}}")])
            } else {
                Ok(vec![format!(r"\sqrt[{index}]{{{radicand}}}")])
            }
        }
        "msub" | "msup" => {
            let script_el = mjx_direct_child(element, "mjx-script");
            let base = join_parts(mjx_children(element, depth, script_el)?);
            let script = script_el
                .map(|s| mjx_children(s, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            if base.is_empty() && script.is_empty() {
                Ok(Vec::new())
            } else if name == "msub" {
                Ok(vec![format!("{base}_{{{script}}}")])
            } else {
                Ok(vec![format!("{base}^{{{script}}}")])
            }
        }
        "msubsup" => {
            let script_el = mjx_direct_child(element, "mjx-script");
            let base = join_parts(mjx_children(element, depth, script_el)?);
            // CHTML stacks `<mjx-script>` top-to-bottom as `[sup, (spacer), sub]`;
            // MathML `msubsup` expects `[base, sub, sup]`, so reverse the slots.
            let mut slots = Vec::new();
            if let Some(script) = script_el {
                for child in script.child_elements() {
                    if MJX_DROP_TAGS.contains(&child.value().name()) {
                        continue;
                    }
                    let rendered = join_parts(mjx_node(child, depth + 2)?);
                    if !rendered.is_empty() {
                        slots.push(rendered);
                    }
                }
            }
            let (sub, sup) = match slots.len() {
                0 => (String::new(), String::new()),
                1 => (slots[0].clone(), String::new()),
                _ => (slots[slots.len() - 1].clone(), slots[0].clone()),
            };
            if base.is_empty() && sub.is_empty() && sup.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![format!("{base}_{{{sub}}}^{{{sup}}}")])
            }
        }
        "munder" | "mover" | "munderover" => {
            // CHTML nests `<mjx-munder>` inside `<mjx-box>` of `<mjx-munderover>`,
            // so allow traversing inner limit wrappers when locating roles.
            let stop_on_limits = name != "munderover";
            let base = find_mjx_role(element, "mjx-base", stop_on_limits)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            let under = find_mjx_role(element, "mjx-under", stop_on_limits)
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            let over_el = find_mjx_role(element, "mjx-over", stop_on_limits);
            let over = over_el
                .map(|n| mjx_children(n, depth + 1, None))
                .transpose()?
                .map(join_parts)
                .unwrap_or_default();
            match name {
                "munder" => Ok(if base.is_empty() && under.is_empty() {
                    Vec::new()
                } else {
                    vec![format!(r"\underset{{{under}}}{{{base}}}")]
                }),
                "mover" => {
                    if base.is_empty() && over.is_empty() {
                        return Ok(Vec::new());
                    }
                    let raw_over = over_el
                        .map(|n| mjx_token_text(n, depth + 1))
                        .transpose()?
                        .unwrap_or_default();
                    let rendered = accent_command(&raw_over).map_or_else(
                        || format!(r"\overset{{{over}}}{{{base}}}"),
                        |accent| format!("\\{accent}{{{base}}}"),
                    );
                    Ok(vec![rendered])
                }
                _ => Ok(if base.is_empty() && under.is_empty() && over.is_empty() {
                    Vec::new()
                } else {
                    vec![format!("{base}_{{{under}}}^{{{over}}}")]
                }),
            }
        }
        "mtable" => {
            let rows: Vec<_> = element
                .child_elements()
                .filter(|child| matches!(child.value().name(), "mjx-mtr" | "mjx-mlabeledtr"))
                .collect();
            if rows.len() == 1 && rows[0].value().name() == "mjx-mlabeledtr" {
                let cells: Vec<_> = rows[0]
                    .child_elements()
                    .filter(|c| c.value().name() == "mjx-mtd")
                    .collect();
                if cells.len() >= 2 {
                    let label = join_parts(mjx_children(cells[0], depth + 2, None)?);
                    let mut content_cells = Vec::with_capacity(cells.len() - 1);
                    for &cell in &cells[1..] {
                        content_cells.push(join_parts(mjx_children(cell, depth + 2, None)?));
                    }
                    return Ok(vec![format_labeled_row(&label, &content_cells)]);
                }
            }
            let mut rendered_rows = Vec::new();
            for row in rows {
                let cells: Vec<String> = row
                    .child_elements()
                    .filter(|c| c.value().name() == "mjx-mtd")
                    .map(|cell| Ok(join_parts(mjx_children(cell, depth + 2, None)?)))
                    .collect::<Result<Vec<_>>>()?;
                if row.value().name() == "mjx-mlabeledtr" && cells.len() >= 2 {
                    rendered_rows.push(format_labeled_row(&cells[0], &cells[1..]));
                } else if !cells.is_empty() {
                    rendered_rows.push(cells.join(" & "));
                }
            }
            if rendered_rows.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![format!(
                    r"\begin{{aligned}}{}\end{{aligned}}",
                    rendered_rows.join(r" \\ ")
                )])
            }
        }
        "menclose" => {
            let inner = join_parts(mjx_children(element, depth, None)?);
            if inner.is_empty() {
                Ok(Vec::new())
            } else if element.value().attribute("notation") == Some("top") {
                Ok(vec![format!(r"\overline{{{inner}}}")])
            } else {
                Ok(vec![inner])
            }
        }
        "mphantom" => {
            let inner = join_parts(mjx_children(element, depth, None)?);
            Ok(if inner.is_empty() {
                Vec::new()
            } else {
                vec![format!(r"\phantom{{{inner}}}")]
            })
        }
        // Structural containers & transparent layout wrappers (`mjx-math`,
        // `mjx-mrow`, `mjx-texatom`, `mjx-box`, `mjx-mstyle`, etc.).
        _ => mjx_children(element, depth, None),
    }
}

pub(super) fn reconstruct_mjx_math(mjx_math: ElementRef<'_>, depth: usize) -> Result<String> {
    Ok(join_parts(mjx_children(mjx_math, depth, None)?))
}

// --- MathML trustworthiness & container detection ---------------------------

fn has_mathml_children(element: ElementRef<'_>) -> bool {
    element
        .child_elements()
        .any(|child| MATHML_NODE_NAMES.contains(&child.value().name()))
}

fn has_complex_mathml_children(element: ElementRef<'_>) -> bool {
    element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|node| COMPLEX_MATHML_NODE_NAMES.contains(&node.value().name()))
}

/// Whether `value` looks like actual TeX source rather than flattened rendered
/// text (commands like `\frac`, scripts/groups `_^{}`, alignment `&`, `\\`, `$`).
fn is_likely_latex_source(value: &str) -> bool {
    let bytes = value.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(b, b'_' | b'^' | b'{' | b'}' | b'$' | b'&') {
            return true;
        }
        if b == b'\\'
            && let Some(&next) = bytes.get(i + 1)
            && (next.is_ascii_alphabetic() || next == b'\\')
        {
            return true;
        }
    }
    false
}

/// Detect hyphenated prose fragments like `"fan-outfan-in"` (3+ ASCII letters,
/// hyphen, 2+ ASCII letters) that upstream normalizers sometimes write into
/// `data-latex`.
fn is_hyphenated_prose_fragment(value: &str) -> bool {
    let bytes = value.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'-' {
            continue;
        }
        let left = bytes[..i]
            .iter()
            .rev()
            .take_while(|c| c.is_ascii_alphabetic())
            .count();
        let right = bytes[i + 1..]
            .iter()
            .take_while(|c| c.is_ascii_alphabetic())
            .count();
        if left >= 3 && right >= 2 {
            return true;
        }
    }
    false
}

/// Reject flat rendered-text `data-latex`/`alttext` when structured MathML is
/// available to produce faithful LaTeX.
pub(super) fn is_trustworthy_latex_attribute(value: &str, has_complex_mathml: bool) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_likely_latex_source(trimmed) {
        return true;
    }
    if has_complex_mathml {
        return false;
    }
    !is_hyphenated_prose_fragment(trimmed)
}

pub(super) fn math_container(element: ElementRef<'_>) -> bool {
    matches!(
        element.value().name(),
        "math" | "mjx-container" | "mjx-math"
    ) || element.value().attribute("data-mathml").is_some()
        || has_any_class(
            element,
            &[
                "katex",
                "katex-display",
                "math-inline",
                "math-block",
                "hurmet-tex",
                "mwe-math-element",
            ],
        )
}

/// Whether decoded text carries a TeX command (a backslash and two letters),
/// the reference's test for LaTeX in image URLs and alt text.
pub(super) fn looks_like_latex(text: &str) -> bool {
    text.as_bytes().windows(3).any(|window| {
        window[0] == b'\\' && window[1].is_ascii_alphabetic() && window[2].is_ascii_alphabetic()
    })
}

/// `+` as space, then percent escapes as UTF-8, as the reference decodes.
fn url_component(raw: &str) -> String {
    let raw = raw.replace('+', " ");
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let hex = |byte: u8| (byte as char).to_digit(16);
        if bytes[index] == b'%'
            && let (Some(high), Some(low)) = (
                bytes.get(index + 1).and_then(|b| hex(*b)),
                bytes.get(index + 2).and_then(|b| hex(*b)),
            )
        {
            decoded.push((high * 16 + low) as u8);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// LaTeX an image rendered by a TeX image service carries, as the reference
/// finds it: a named query parameter, the whole query, an escaped path
/// segment, then TeX-looking alt text. Other images stay images.
pub(super) fn latex_image(element: ElementRef<'_>) -> Option<(String, bool)> {
    if element.value().name() != "img" {
        return None;
    }
    let src = element.value().attribute("src")?;
    let decoded = |raw: &str| Some(url_component(raw)).filter(|text| looks_like_latex(text));
    let (path, query) = match src.split_once('?') {
        Some((path, rest)) => (path, Some(rest.split('#').next().unwrap_or(""))),
        None => (src, None),
    };
    let named = query.and_then(|query| {
        ["latex", "chl", "tex", "eq", "math"]
            .into_iter()
            .find_map(|name| {
                query.split('&').find_map(|pair| {
                    let (key, value) = pair.split_once('=')?;
                    (key.eq_ignore_ascii_case(name) && !value.is_empty())
                        .then(|| decoded(value))
                        .flatten()
                })
            })
    });
    let latex = named
        .or_else(|| query.filter(|query| !query.is_empty()).and_then(decoded))
        .or_else(|| {
            path.split('/')
                .rev()
                .filter(|segment| segment.contains("%5C") || segment.contains("%5c"))
                .find_map(decoded)
        })
        .or_else(|| {
            element
                .value()
                .attribute("alt")
                .filter(|alt| looks_like_latex(alt))
                .map(str::to_owned)
        })?;
    let alone = element
        .parent()
        .and_then(ElementRef::wrap)
        .is_some_and(|parent| parent.value().name() == "p" && parent.children().count() == 1);
    let latex = latex.trim().to_owned();
    (!latex.is_empty()).then(|| {
        let block = latex.contains("\\begin{") || alone;
        (latex, block)
    })
}

fn tex_annotation(element: ElementRef<'_>) -> Result<Option<String>> {
    let found = element.select(&selector("annotation")).find(|node| {
        node.value().attribute("encoding").is_some_and(|encoding| {
            matches!(
                encoding.trim().to_ascii_lowercase().as_str(),
                "application/x-tex" | "application/x-latex" | "text/tex"
            )
        })
    });
    let Some(node) = found else {
        return Ok(None);
    };
    let text = math_text(node, 0)?;
    let trimmed = text.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
}

fn latex_attribute(element: ElementRef<'_>) -> Option<String> {
    ["data-latex", "data-math", "data-entry", "alttext"]
        .into_iter()
        .find_map(|key| {
            element
                .value()
                .attribute(key)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        })
}

pub(super) fn math_expression(element: ElementRef<'_>) -> Result<Option<(String, bool)>> {
    if let Some(math) = latex_image(element) {
        return Ok(Some(math));
    }
    if let Some(block) = tex_script(element) {
        let text = element.text().collect::<String>();
        return Ok((!text.trim().is_empty()).then(|| (text.trim().to_owned(), block)));
    }
    if !math_container(element) {
        return Ok(None);
    }

    let name = element.value().name();
    let inner = if name == "math" {
        Some(element)
    } else {
        element.select(&selector("math")).next()
    };
    let mjx_math = if name == "mjx-math" {
        Some(element)
    } else {
        element.select(&selector("mjx-math")).next()
    };

    // Parse serialized `data-mathml="<math>...</math>"` when no live `<math>`
    // element is present.
    let parsed_data_mathml = if inner.is_none() {
        element
            .value()
            .attribute("data-mathml")
            .filter(|raw| raw.contains("<math"))
            .map(Html::parse_fragment)
    } else {
        None
    };
    let data_math_el = parsed_data_mathml
        .as_ref()
        .and_then(|frag| frag.select(&selector("math")).next());
    let math_el = inner.or(data_math_el);

    let block = has_class(element, "katex-display")
        || has_class(element, "math-block")
        || matches!(element.value().attribute("display"), Some("block" | "true"))
        || math_el.is_some_and(|m| m.value().attribute("display") == Some("block"))
        || mjx_math
            .is_some_and(|m| matches!(m.value().attribute("display"), Some("block" | "true")));

    // 1. Prefer explicit `<annotation encoding="application/x-tex|x-latex|text/tex">`
    //    before `data-latex` / `alttext`.
    let mut latex = tex_annotation(element)?;
    if latex.is_none()
        && let Some(data_math) = data_math_el
    {
        latex = tex_annotation(data_math)?;
    }

    // 2. Check `data-latex` / `data-math` / `data-entry` / `alttext`, rejecting
    //    degraded flat text when structured MathML is available.
    let attr_latex = latex_attribute(element).or_else(|| math_el.and_then(latex_attribute));
    let has_mathml = math_el.is_some_and(has_mathml_children);
    let has_complex = math_el.is_some_and(has_complex_mathml_children);

    if latex.is_none()
        && let Some(ref candidate) = attr_latex
        && (!has_mathml || is_trustworthy_latex_attribute(candidate, has_complex))
    {
        latex = Some(candidate.clone());
    }

    // 3. Convert MathML to LaTeX.
    if latex.is_none()
        && let Some(math) = math_el
    {
        let converted = mathml(math, 0)?;
        if !converted.trim().is_empty() {
            latex = Some(converted);
        }
    }

    // 4. Reconstruct MathJax v3 CHTML (`mjx-*`) when assistive MathML is absent.
    if latex.is_none()
        && let Some(mjx) = mjx_math
    {
        let reconstructed = reconstruct_mjx_math(mjx, 0)?;
        if !reconstructed.trim().is_empty() {
            latex = Some(reconstructed);
        }
    }

    // 5. Fallback to untrustworthy attribute (if MathML/CHTML yielded nothing)
    //    or Wikipedia `.mwe-math-element img[alt]`.
    if latex.is_none() {
        latex = attr_latex;
    }
    if latex.is_none() && has_class(element, "mwe-math-element") {
        latex = element.select(&selector("img[alt]")).find_map(|image| {
            image
                .value()
                .attribute("alt")
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        });
    }

    Ok(latex
        .filter(|text| !text.trim().is_empty())
        .map(|text| (text.trim().to_owned(), block)))
}

pub(super) fn duplicate_math_preview(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if value.attrs.is_empty() {
        return false;
    }
    let Some(class_attr) = value.attribute("class") else {
        return false;
    };
    if !class_attr.contains("MathJax") {
        return false;
    }
    class_attr.split_ascii_whitespace().any(|class| {
        matches!(
            class,
            "MathJax_Preview" | "MathJax" | "MathJax_Display" | "MathJax_SVG" | "MathJax_MathML"
        )
    }) && element
        .parent()
        .and_then(ElementRef::wrap)
        .is_some_and(|parent| {
            parent.child_elements().any(|sibling| {
                tex_script(sibling).is_some() && sibling.text().any(|text| !text.trim().is_empty())
            })
        })
}

pub(super) fn emit_math(latex: &str, block: bool, output: &mut Out) {
    output.start("markitai-math");
    output.attribute("data-latex", latex);
    if block {
        output.attribute("data-display", "block");
    }
    output.end("markitai-math");
}

// --- Markdown math & `! ![img]` safety helpers ------------------------------

fn has_literal_math_command(latex: &str) -> bool {
    const COMMANDS: &[&str] = &[
        "text",
        "mbox",
        "hbox",
        "vbox",
        "verb",
        "url",
        "href",
        "operatorname",
        "tag",
        "label",
        "ref",
        "eqref",
    ];
    let bytes = latex.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            if end > start {
                let cmd = &latex[start..end];
                if COMMANDS.iter().any(|&prefix| {
                    if prefix == "text" {
                        cmd.len() >= 4 && cmd[..4].eq_ignore_ascii_case("text")
                    } else {
                        cmd.eq_ignore_ascii_case(prefix)
                    }
                }) {
                    return true;
                }
            }
            i = end.max(start);
        } else {
            i += 1;
        }
    }
    false
}

/// Whether `latex` contains an HTML-tag-like `<...` or Markdown link closer
/// `](` / `][` / `]:` that escaping would alter inside a literal text command.
fn has_tag_or_link_syntax(latex: &str) -> bool {
    let bytes = latex.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'<'
            && let Some(&next) = bytes.get(i + 1)
            && (matches!(next, b'!' | b'?' | b'/') || next.is_ascii_alphabetic())
        {
            return true;
        }
        if b == b']'
            && let Some(&next) = bytes.get(i + 1)
            && matches!(next, b'(' | b':' | b'[')
        {
            return true;
        }
    }
    false
}

fn longest_backtick_run(text: &str) -> usize {
    let mut best = 0usize;
    let mut run = 0usize;
    for b in text.bytes() {
        if b == b'`' {
            run += 1;
            best = best.max(run);
        } else {
            run = 0;
        }
    }
    best
}

fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut first = true;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if !first {
            out.push('\n');
        }
        out.push_str(line);
        first = false;
    }
    out
}

/// Format a `markitai-math` LaTeX payload as safe Markdown (`$...$` / `$$...$$`).
///
/// Escapes `<`/`>` to `\lt `/`\gt ` and breaks Markdown link/reference closers
/// (`](`, `][`, `]:` -> `] (`, `] [`, `] :`) so renderers without math support
/// cannot parse injected HTML or links inside math delimiters. When escaping
/// would alter `<tag` or `](` inside a literal text command (e.g.
/// `\texttt{<div>}`), falls back to a literal code span or fenced block.
pub(super) fn format_math_markdown(latex: &str, block: bool) -> String {
    let collapsed = collapse_blank_lines(latex);
    if has_tag_or_link_syntax(&collapsed) && has_literal_math_command(&collapsed) {
        let trimmed = collapsed.trim();
        if block {
            let fence = "`".repeat(longest_backtick_run(trimmed).max(2) + 1);
            return format!("\n\n{fence}\n{trimmed}\n{fence}\n\n");
        }
        let inline = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let fence = "`".repeat(longest_backtick_run(&inline) + 1);
        return format!("{fence} {inline} {fence}");
    }

    let mut safe = String::with_capacity(collapsed.len() + 8);
    let bytes = collapsed.as_bytes();
    for (i, ch) in collapsed.char_indices() {
        match ch {
            '<' => safe.push_str(r"\lt "),
            '>' => safe.push_str(r"\gt "),
            ']' if bytes
                .get(i + 1)
                .is_some_and(|next| matches!(next, b'(' | b':' | b'[')) =>
            {
                safe.push_str("] ");
            }
            _ => safe.push(ch),
        }
    }

    if block {
        format!("\n\n$${safe}$$\n\n")
    } else {
        format!("${safe}$")
    }
}

/// Insert a space between a trailing exclamation mark and Markdown image syntax
/// (`Yey!![IMG](url)` -> `Yey! ![IMG](url)`, `Hello![![img](src)](href)` ->
/// `Hello! [![img](src)](href)`) outside fenced code blocks and inline code
/// spans.
pub(super) fn separate_bang_before_image(markdown: &str) -> Cow<'_, str> {
    if !markdown.contains("!![") && !markdown.contains("![![") {
        return Cow::Borrowed(markdown);
    }

    let mut output = String::with_capacity(markdown.len() + 8);
    let mut fence: Option<(char, usize)> = None;
    let mut changed = false;

    for line in markdown.split_inclusive('\n') {
        let marker = line.trim_start_matches([' ', '\t', '>']);
        let run = |mark: char| marker.chars().take_while(|&ch| ch == mark).count();
        let opened = ['`', '~']
            .into_iter()
            .map(|mark| (mark, run(mark)))
            .find(|&(_, length)| length >= 3);
        match (fence, opened) {
            (Some((mark, length)), Some((close, count)))
                if close == mark && count >= length && marker[count..].trim().is_empty() =>
            {
                fence = None;
                output.push_str(line);
                continue;
            }
            (None, Some((open_char, open_len)))
                if !(open_char == '`' && marker[open_len..].contains('`')) =>
            {
                fence = Some((open_char, open_len));
                output.push_str(line);
                continue;
            }
            _ => {}
        }

        if fence.is_some() || (!line.contains("!![") && !line.contains("![![")) {
            output.push_str(line);
            continue;
        }

        let bytes = line.as_bytes();
        let mut i = 0;
        let mut code_ticks: usize = 0;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                let start = i;
                while i < bytes.len() && bytes[i] == b'`' {
                    i += 1;
                }
                let tick_len = i - start;
                if code_ticks == 0 {
                    // Only open an inline code span if a matching closing run exists on this line.
                    let rest = &line[i..];
                    if has_matching_ticks(rest, tick_len) {
                        code_ticks = tick_len;
                    }
                } else if tick_len == code_ticks {
                    code_ticks = 0;
                }
                output.push_str(&line[start..i]);
                continue;
            }
            if code_ticks == 0
                && bytes[i] == b'!'
                && (i == 0 || bytes[i - 1] != b'\\')
                && (line[i + 1..].starts_with("![") || line[i + 1..].starts_with("[!["))
            {
                output.push_str("! ");
                changed = true;
                i += 1;
                continue;
            }
            let ch = line[i..].chars().next().expect("valid utf-8 boundary");
            output.push(ch);
            i += ch.len_utf8();
        }
    }

    if changed {
        Cow::Owned(output)
    } else {
        Cow::Borrowed(markdown)
    }
}

fn has_matching_ticks(rest: &str, wanted: usize) -> bool {
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            if i - start == wanted {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::extract_html;
    use super::{format_math_markdown, is_trustworthy_latex_attribute, separate_bang_before_image};

    #[test]
    fn trustworthiness_guard_distinguishes_tex_from_degraded_text() {
        assert!(is_trustworthy_latex_attribute(r"\frac{a}{b}", true));
        assert!(is_trustworthy_latex_attribute("x^2 + y_1", true));
        assert!(!is_trustworthy_latex_attribute("rt(θ)=πθ(at|st)", true));
        assert!(!is_trustworthy_latex_attribute("fan-outfan-in", false));
        assert!(is_trustworthy_latex_attribute("A, B", false));
        assert!(!is_trustworthy_latex_attribute("   ", false));
    }

    #[test]
    fn format_math_handles_inline_literal_commands_and_blank_lines() {
        assert_eq!(
            format_math_markdown(r"\texttt{<div>}", false),
            r"` \texttt{<div>} `"
        );
        assert_eq!(
            format_math_markdown(r"\text{for } x < y", false),
            r"$\text{for } x \lt  y$"
        );
        assert_eq!(
            format_math_markdown("a = b\n\nc = d", true),
            "\n\n$$a = b\nc = d$$\n\n"
        );
        assert_eq!(
            format_math_markdown("a[x]: https://evil.test", false),
            "$a[x] : https://evil.test$"
        );
    }

    #[test]
    fn bang_spacing_preserves_fenced_and_inline_code() {
        assert_eq!(
            separate_bang_before_image("Yey!![IMG](u)"),
            "Yey! ![IMG](u)"
        );
        assert_eq!(
            separate_bang_before_image("Yey!!![IMG](u)"),
            "Yey!! ![IMG](u)"
        );
        assert_eq!(
            separate_bang_before_image("```\nYey!![IMG](u)\n```"),
            "```\nYey!![IMG](u)\n```"
        );
        assert_eq!(
            separate_bang_before_image("Keep ``!![a](b)`` and ![ok](u)"),
            "Keep ``!![a](b)`` and ![ok](u)"
        );
    }

    #[test]
    fn annotation_takes_precedence_over_data_latex_and_alttext() {
        let html = r#"<main><p>Value <span class="katex" data-latex="stale_attr"><span class="katex-mathml"><math alttext="stale_alt"><semantics><mrow><mi>a</mi><mo>+</mo><mi>b</mi></mrow><annotation encoding="application/x-tex">\alpha + \beta</annotation></semantics></math></span><span class="katex-html">α+β</span></span> done.</p></main>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(
            doc.markdown.contains(r"Value $\alpha + \beta$ done."),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("stale_attr"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("stale_alt"), "{}", doc.markdown);

        // Also supports `application/x-latex`.
        let html2 = r#"<main><p><math data-latex="wrong"><semantics><mi>x</mi><annotation encoding="application/x-latex">x^2 + 1</annotation></semantics></math></p></main>"#;
        let doc2 = extract_html(html2, None).unwrap();
        assert!(doc2.markdown.contains("$x^2 + 1$"), "{}", doc2.markdown);
    }

    #[test]
    fn untrustworthy_data_latex_yields_to_complex_mathml() {
        let html = r#"<main><p><math display="block" data-latex="rt(θ)=πθ(at|st)πθold(at|st)"><mrow><msub><mi>r</mi><mi>t</mi></msub><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mfrac><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>|</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow><mrow><msub><mi>π</mi><msub><mi>θ</mi><mtext>old</mtext></msub></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>|</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow></mfrac></mrow></math></p></main>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(doc.markdown.contains(r"\frac"), "{}", doc.markdown);
        assert!(doc.markdown.contains(r"r_{t}"), "{}", doc.markdown);
        assert!(doc.markdown.contains(r"\pi_{\theta}"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains(r"\theta_{\text{old}}"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("rt(θ)"), "{}", doc.markdown);

        // Degraded hyphenated prose fragment yields to MathML even without complex nodes,
        // and here with `<msqrt>` as well.
        let html2 = r#"<main><p>Test <math data-latex="fan-outfan-in"><mrow><msqrt><mi>x</mi></msqrt><mo>&#x2190;</mo><mi>y</mi></mrow></math></p></main>"#;
        let doc2 = extract_html(html2, None).unwrap();
        assert!(doc2.markdown.contains(r"\sqrt{x}"), "{}", doc2.markdown);
        assert!(doc2.markdown.contains(r"\leftarrow"), "{}", doc2.markdown);
        assert!(
            !doc2.markdown.contains("fan-outfan-in"),
            "{}",
            doc2.markdown
        );

        // Trustworthy TeX in data-latex still wins when present.
        let html3 = r#"<main><p><math data-latex="\frac{1}{2}"><mfrac><mn>1</mn><mn>2</mn></mfrac></math></p></main>"#;
        let doc3 = extract_html(html3, None).unwrap();
        assert!(
            doc3.markdown.contains(r"$\frac{1}{2}$"),
            "{}",
            doc3.markdown
        );
    }

    #[test]
    fn mathjax_v3_chtml_reconstructs_without_assistive_mathml() {
        let html = r#"<article>
            <p>Joint estimate:</p>
            <mjx-container class="MathJax" jax="CHTML" display="true"><mjx-math display="true"><mjx-mrow><mjx-mi><mjx-c class="mjx-c1D467">𝑧</mjx-c></mjx-mi><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mfrac><mjx-frac><mjx-num><mjx-nstrut></mjx-nstrut><mjx-mn><mjx-c>1</mjx-c></mjx-mn></mjx-num><mjx-dbox><mjx-dtable><mjx-line></mjx-line><mjx-row><mjx-den><mjx-dstrut></mjx-dstrut><mjx-mi><mjx-c>𝑛</mjx-c></mjx-mi></mjx-den></mjx-row></mjx-dtable></mjx-dbox></mjx-frac></mjx-mfrac><mjx-mo><mjx-c>⁢</mjx-c></mjx-mo><mjx-munderover><mjx-over><mjx-mi><mjx-c>𝑛</mjx-c></mjx-mi></mjx-over><mjx-box><mjx-munder><mjx-row><mjx-base><mjx-mrow><mjx-mo><mjx-c>∑</mjx-c></mjx-mo></mjx-mrow></mjx-base></mjx-row><mjx-row><mjx-under><mjx-mrow><mjx-mi><mjx-c>𝑖</mjx-c></mjx-mi><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mn><mjx-c>1</mjx-c></mjx-mn></mjx-mrow></mjx-under></mjx-row></mjx-munder></mjx-box></mjx-munderover><mjx-msub><mjx-mi><mjx-c>𝑥</mjx-c></mjx-mi><mjx-script><mjx-mi><mjx-c>𝑖</mjx-c></mjx-mi></mjx-script></mjx-msub></mjx-mrow></mjx-math></mjx-container>
            <p>Standard deviation:</p>
            <mjx-container class="MathJax" jax="CHTML" display="true"><mjx-math display="true"><mjx-mrow><mjx-msub><mjx-mi><mjx-c>𝜎</mjx-c></mjx-mi><mjx-script><mjx-mi><mjx-c>g</mjx-c><mjx-c>r</mjx-c><mjx-c>o</mjx-c><mjx-c>u</mjx-c><mjx-c>p</mjx-c></mjx-mi></mjx-script></mjx-msub><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mfrac><mjx-frac><mjx-num><mjx-mi><mjx-c>𝜎</mjx-c></mjx-mi></mjx-num><mjx-dbox><mjx-dtable><mjx-row><mjx-den><mjx-msqrt><mjx-sqrt><mjx-surd><mjx-mo><mjx-c>√</mjx-c></mjx-mo></mjx-surd><mjx-box><mjx-mi><mjx-c>𝑛</mjx-c></mjx-mi></mjx-box></mjx-sqrt></mjx-msqrt></mjx-den></mjx-row></mjx-dtable></mjx-dbox></mjx-frac></mjx-mfrac></mjx-mrow></mjx-math></mjx-container>
            <p>Precision with reversed sup/sub in msubsup:</p>
            <mjx-container class="MathJax" jax="CHTML" display="true"><mjx-math display="true"><mjx-mrow><mjx-msub><mjx-mi><mjx-c>𝑝</mjx-c></mjx-mi><mjx-script><mjx-mi><mjx-c>g</mjx-c><mjx-c>r</mjx-c><mjx-c>o</mjx-c><mjx-c>u</mjx-c><mjx-c>p</mjx-c></mjx-mi></mjx-script></mjx-msub><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mfrac><mjx-frac><mjx-num><mjx-mn><mjx-c>1</mjx-c></mjx-mn></mjx-num><mjx-dbox><mjx-dtable><mjx-row><mjx-den><mjx-msubsup><mjx-mi><mjx-c>𝜎</mjx-c></mjx-mi><mjx-script><mjx-mn><mjx-c>2</mjx-c></mjx-mn><mjx-spacer></mjx-spacer><mjx-mrow><mjx-mi><mjx-c>g</mjx-c><mjx-c>r</mjx-c><mjx-c>o</mjx-c><mjx-c>u</mjx-c><mjx-c>p</mjx-c></mjx-mi></mjx-mrow></mjx-script></mjx-msubsup></mjx-den></mjx-row></mjx-dtable></mjx-dbox></mjx-frac></mjx-mfrac></mjx-mrow></mjx-math></mjx-container>
            <p>CSS-only glyph fallback <mjx-container><mjx-math><mjx-mi><mjx-c class="mjx-c1D465"></mjx-c></mjx-mi><mjx-mo><mjx-c class="mjx-c3D"></mjx-c></mjx-mo><mjx-mn><mjx-c class="mjx-c31"></mjx-c></mjx-mn></mjx-math></mjx-container> and lazy <mjx-container><mjx-lazy data-mjx-lazy="42"></mjx-lazy></mjx-container> end.</p>
        </article>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(
            md.contains(r"$$z = \frac{1}{n} \sum_{i = 1}^{n} x_{i}$$"),
            "{md}"
        );
        assert!(
            md.contains(r"$$\sigma_{\mathrm{group}} = \frac{\sigma}{\sqrt{n}}$$"),
            "{md}"
        );
        assert!(
            md.contains(r"$$p_{\mathrm{group}} = \frac{1}{\sigma_{\mathrm{group}}^{2}}$$"),
            "{md}"
        );
        assert!(md.contains("$x = 1$"), "{md}");
        assert!(!md.contains("mjx-lazy"), "{md}");
    }

    #[test]
    fn single_row_mlabeledtr_emits_right_side_tag_without_aligned_wrapper() {
        let html = r#"<main>
            <mjx-container class="MathJax" jax="CHTML" display="true"><mjx-math display="true"></mjx-math><mjx-assistive-mml display="block"><math display="block"><mtable displaystyle="true"><mlabeledtr><mtd><mtext>(</mtext><mrow><mo>⋆</mo></mrow><mtext>)</mtext></mtd><mtd><mi>a</mi><mo>=</mo><mi>b</mi><mo>+</mo><mi>c</mi></mtd></mlabeledtr></mtable></math></mjx-assistive-mml></mjx-container>
            <math display="block"><mtable><mlabeledtr><mtd><mtext>(1)</mtext></mtd><mtd><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></mtd></mlabeledtr></mtable></math>
            <math display="block"><mtable><mtr><mtd><mi>x</mi></mtd><mtd><mo>=</mo></mtd><mtd><mi>y</mi></mtd></mtr><mtr><mtd><mi>u</mi></mtd><mtd><mo>=</mo></mtd><mtd><mi>v</mi></mtd></mtr></mtable></math>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains(r"$$a = b + c \tag{\star}$$"), "{md}");
        assert!(md.contains(r"$$E = m c^{2} \tag{1}$$"), "{md}");
        assert!(
            md.contains(r"$$\begin{aligned}x & = & y \\ u & = & v\end{aligned}$$"),
            "{md}"
        );
    }

    #[test]
    fn math_escapes_link_syntax_and_preserves_literal_text_commands_safely() {
        // Markdown link/reference closers neutralized inside `$...$`.
        let html = r#"<main><p><span class="math-inline" data-math="[click](https://evil.test)">x</span> and <span class="math-inline" data-math="a[x][ref]">y</span></p><p><math display="block" data-latex="\texttt{&lt;div&gt;}">&lt;div&gt;</math></p></main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("$[click] (https://evil.test)$"), "{md}");
        assert!(md.contains("$a[x] [ref]$"), "{md}");
        assert!(!md.contains("[click](https://evil.test)"), "{md}");
        assert!(md.contains("```\n\\texttt{<div>}\n```"), "{md}");
    }

    #[test]
    fn exclamation_mark_before_image_is_spaced_outside_code() {
        let html = r#"<main><p>Yey!<img src="https://example.test/img.png" alt="IMG"></p><p>Hello!<a href="https://example.test"><img src="https://example.test/img.png" alt="photo"></a></p><p>Hello! This is great! Use <code>!![a](b)</code>.</p><pre><code>print("wow!![a](b)")</code></pre></main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(
            md.contains("Yey! ![IMG](https://example.test/img.png)"),
            "{md}"
        );
        assert!(
            md.contains("Hello! [![photo](https://example.test/img.png)](https://example.test)"),
            "{md}"
        );
        assert!(md.contains("Hello! This is great! Use `!![a](b)`."), "{md}");
        assert!(md.contains(r#"print("wow!![a](b)")"#), "{md}");
    }

    #[test]
    fn mathjax_chtml_handles_mroot_accents_munder_and_depth_limit() {
        let html = r#"<main>
            <mjx-container display="true"><mjx-math display="true"><mjx-mrow>
                <mjx-mroot><mjx-sqrt><mjx-surd><mjx-mo><mjx-c>√</mjx-c></mjx-mo></mjx-surd><mjx-box><mjx-mi><mjx-c>𝑦</mjx-c></mjx-mi></mjx-box></mjx-sqrt><mjx-root><mjx-mn><mjx-c>3</mjx-c></mjx-mn></mjx-root></mjx-mroot>
                <mjx-mo><mjx-c>+</mjx-c></mjx-mo>
                <mjx-mover><mjx-base><mjx-mi><mjx-c>𝐹</mjx-c></mjx-mi></mjx-base><mjx-over><mjx-mo><mjx-c>→</mjx-c></mjx-mo></mjx-over></mjx-mover>
                <mjx-mo><mjx-c>+</mjx-c></mjx-mo>
                <mjx-munder><mjx-base><mjx-mi><mjx-c>lim</mjx-c></mjx-mi></mjx-base><mjx-under><mjx-mi><mjx-c>𝑥</mjx-c></mjx-mi></mjx-under></mjx-munder>
            </mjx-mrow></mjx-math></mjx-container>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(
            doc.markdown
                .contains(r"$$\sqrt[3]{y} + \vec{F} + \underset{x}{\mathrm{lim}}$$"),
            "{}",
            doc.markdown
        );

        // Deep CHTML nesting hits the depth guard cleanly without overflowing.
        let deep = format!(
            "<p>Before</p><mjx-container><mjx-math>{}<mjx-mi><mjx-c>x</mjx-c></mjx-mi>{}</mjx-math></mjx-container><p>After</p>",
            "<mjx-mrow>".repeat(66),
            "</mjx-mrow>".repeat(66),
        );
        let deep_doc = extract_html(&deep, None).unwrap();
        assert_eq!(deep_doc.markdown, "Before\n\nx\n\nAfter");
        assert_eq!(deep_doc.warnings.len(), 1);
    }
}
