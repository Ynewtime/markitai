//! MathML, MathJax v3 CHTML, LaTeX image, and math/image Markdown safety helpers.
use super::{Attribute, Out, has_any_class, has_class, selector};
use crate::{Error, Result};
use scraper::{ElementRef, Html, Node};
use std::borrow::Cow;
use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;

/// MathML / CHTML nesting read at most; a deeper formula is kept as plain text.
pub(super) const MAX_MATH_DEPTH: usize = 64;
/// Maximum DOM elements visited while reconstructing a single formula.
const MAX_MATH_NODES: usize = 16_384;
/// Maximum LaTeX bytes emitted while reconstructing a single formula.
const MAX_MATH_OUTPUT_BYTES: usize = 65_536;

/// Shared traversal, output-byte, role-disjointness, and tag budget for one formula.
struct MathBudget {
    nodes_visited: usize,
    output_bytes: usize,
    claimed_roles: HashSet<usize>,
    tag_emitted: bool,
}

impl MathBudget {
    fn new() -> Self {
        Self {
            nodes_visited: 0,
            output_bytes: 0,
            claimed_roles: HashSet::new(),
            tag_emitted: false,
        }
    }

    fn visit_node(&mut self) -> Result<()> {
        self.nodes_visited += 1;
        if self.nodes_visited > MAX_MATH_NODES {
            return Err(Error::Conversion(format!(
                "Math traversal exceeds {MAX_MATH_NODES} nodes"
            )));
        }
        Ok(())
    }

    fn reserve_bytes(&mut self, bytes: usize) -> Result<()> {
        self.output_bytes = self.output_bytes.saturating_add(bytes);
        if self.output_bytes > MAX_MATH_OUTPUT_BYTES {
            return Err(Error::Conversion(format!(
                "Math output exceeds {MAX_MATH_OUTPUT_BYTES} bytes"
            )));
        }
        Ok(())
    }

    fn check_len(&self, total_len: usize) -> Result<()> {
        if total_len > MAX_MATH_OUTPUT_BYTES {
            return Err(Error::Conversion(format!(
                "Math output exceeds {MAX_MATH_OUTPUT_BYTES} bytes"
            )));
        }
        Ok(())
    }

    /// Claim exclusive ownership of a structural role subtree so no CHTML role
    /// node can ever be rendered twice in one formula.
    fn claim_role(&mut self, element: ElementRef<'_>) -> Result<()> {
        if !self
            .claimed_roles
            .insert(super::facts::position(element.id()))
        {
            return Err(Error::Conversion(
                "Duplicate MathJax CHTML structural role subtree".into(),
            ));
        }
        Ok(())
    }
}

/// Bounded visible plain-text fallback for formulas that exceed depth/node/byte
/// budgets or have malformed structure. Runs iteratively (no recursion), skips
/// inert/hidden subtrees, and caps output to `MAX_MATH_OUTPUT_BYTES`.
pub(super) fn fallback_visible_text(element: ElementRef<'_>) -> String {
    let mut text = String::new();
    let mut stack: Vec<_> = element
        .children()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut visited = 0usize;
    while let Some(node) = stack.pop() {
        visited += 1;
        if visited > MAX_MATH_NODES || text.len() >= MAX_MATH_OUTPUT_BYTES {
            break;
        }
        match node.value() {
            Node::Text(value) => {
                let remaining = MAX_MATH_OUTPUT_BYTES.saturating_sub(text.len());
                if value.len() <= remaining {
                    text.push_str(value);
                } else {
                    let mut end = remaining;
                    while end > 0 && !value.is_char_boundary(end) {
                        end -= 1;
                    }
                    text.push_str(&value[..end]);
                    break;
                }
            }
            Node::Element(_) => {
                let Some(el) = ElementRef::wrap(node) else {
                    continue;
                };
                let name = el.value().name();
                if inert_math_node(name) || MJX_DROP_TAGS.contains(&name) || super::is_hidden(el) {
                    continue;
                }
                if name == "mjx-c" {
                    let glyph = mjx_char_text(el);
                    let remaining = MAX_MATH_OUTPUT_BYTES.saturating_sub(text.len());
                    if glyph.len() <= remaining {
                        text.push_str(&glyph);
                    } else {
                        let mut end = remaining;
                        while end > 0 && !glyph.is_char_boundary(end) {
                            end -= 1;
                        }
                        text.push_str(&glyph[..end]);
                        break;
                    }
                    continue;
                }
                if super::block_tag(name) && !text.is_empty() && !text.ends_with(' ') {
                    text.push(' ');
                }
                let children: Vec<_> = el.children().collect();
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }
    text
}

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

fn math_text(element: ElementRef<'_>, depth: usize, budget: &mut MathBudget) -> Result<String> {
    if inert_math_node(element.value().name()) {
        return Ok(String::new());
    }
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    budget.visit_node()?;
    let mut result = String::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            result.push_str(&math_text(child, depth + 1, budget)?);
        } else if let Node::Text(text) = child.value() {
            budget.reserve_bytes(text.len())?;
            budget.check_len(result.len().saturating_add(text.len()))?;
            result.push_str(text);
        }
    }
    Ok(result)
}

/// Bounded check for a single-glyph accent inside a MathML `<mover>` child,
/// stopping immediately once non-whitespace text exceeds 4 bytes or a complex
/// MathML container is encountered.
fn math_accent_command(
    element: ElementRef<'_>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Option<&'static str>> {
    fn collect(
        element: ElementRef<'_>,
        depth: usize,
        budget: &mut MathBudget,
        buf: &mut String,
    ) -> Result<bool> {
        let name = element.value().name();
        if inert_math_node(name) {
            return Ok(true);
        }
        if COMPLEX_MATHML_NODE_NAMES.contains(&name) {
            return Ok(false);
        }
        if depth > MAX_MATH_DEPTH {
            return Err(Error::Conversion(format!(
                "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
            )));
        }
        budget.visit_node()?;
        for child in element.children() {
            if let Some(child) = ElementRef::wrap(child) {
                if !collect(child, depth + 1, budget, buf)? {
                    return Ok(false);
                }
            } else if let Node::Text(text) = child.value() {
                for ch in text.chars() {
                    if !ch.is_whitespace() {
                        if buf.len() + ch.len_utf8() > 6 {
                            return Ok(false);
                        }
                        buf.push(ch);
                    }
                }
            }
        }
        Ok(true)
    }

    let mut raw = String::new();
    if !collect(element, depth, budget, &mut raw)? {
        return Ok(None);
    }
    Ok(accent_command(&raw))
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

fn has_unescaped_dollar(s: &str) -> bool {
    let mut escaped = false;
    for ch in s.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
        } else if ch == '$' {
            return true;
        }
    }
    false
}

/// KaTeX parses `\tag{...}` in text mode, rejecting math commands (`\star`),
/// subscripts (`_`), and superscripts (`^`) unless wrapped in `$...$`.
/// MathJax accepts `\tag{$...$}` identically, so wrap math-mode tag payloads
/// while keeping plain numeric/text tags (`1`, `A.2`) bare.
fn wrap_math_tag_payload(tag: &str) -> String {
    if !has_unescaped_dollar(tag) && (tag.contains('\\') || tag.contains('_') || tag.contains('^'))
    {
        format!("${tag}$")
    } else {
        tag.to_owned()
    }
}

fn format_labeled_row(
    label: &str,
    content_cells: &[String],
    wrap_multi_cell: bool,
    budget: &mut MathBudget,
) -> Result<String> {
    let non_empty: Vec<&str> = content_cells
        .iter()
        .map(String::as_str)
        .filter(|part| !part.is_empty())
        .collect();
    let content = if non_empty.is_empty() {
        String::new()
    } else if non_empty.len() == 1 {
        non_empty[0].to_owned()
    } else {
        let sep_bytes = " & ".len().saturating_mul(non_empty.len() - 1);
        let joined_len = non_empty
            .iter()
            .map(|s| s.len())
            .sum::<usize>()
            .saturating_add(sep_bytes);
        if wrap_multi_cell {
            let wrap_bytes = r"\begin{aligned}\end{aligned}".len();
            budget.reserve_bytes(sep_bytes.saturating_add(wrap_bytes))?;
            budget.check_len(joined_len.saturating_add(wrap_bytes))?;
            format!(r"\begin{{aligned}}{}\end{{aligned}}", non_empty.join(" & "))
        } else {
            budget.reserve_bytes(sep_bytes)?;
            budget.check_len(joined_len)?;
            non_empty.join(" & ")
        }
    };
    let raw_tag = strip_outer_tag_parens(label);
    if content.is_empty() {
        return Ok(raw_tag);
    }
    if raw_tag.is_empty() {
        return Ok(content);
    }
    let tag = wrap_math_tag_payload(&raw_tag);
    let tag_overhead = r" \tag{}"
        .len()
        .saturating_add(tag.len().saturating_sub(raw_tag.len()));
    budget.reserve_bytes(tag_overhead)?;
    budget.check_len(
        content
            .len()
            .saturating_add(tag.len())
            .saturating_add(r" \tag{}".len()),
    )?;
    Ok(format!(r"{content} \tag{{{tag}}}"))
}

pub(super) fn mathml(element: ElementRef<'_>, depth: usize, display: bool) -> Result<String> {
    let mut budget = MathBudget::new();
    mathml_with_budget(element, depth, display, &mut budget)
}

#[inline(never)]
fn mathml_single_row_labeled_table(
    element: ElementRef<'_>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Option<String>> {
    let rows: Vec<_> = element
        .child_elements()
        .filter(|child| matches!(child.value().name(), "mtr" | "mlabeledtr"))
        .collect();
    if rows.len() == 1 && rows[0].value().name() == "mlabeledtr" {
        let cells: Vec<_> = rows[0]
            .child_elements()
            .filter(|child| child.value().name() == "mtd")
            .collect();
        if cells.len() >= 2 {
            let label = mathml_with_budget(cells[0], depth + 2, false, budget)?;
            let mut content_cells = Vec::with_capacity(cells.len() - 1);
            for &cell in &cells[1..] {
                content_cells.push(mathml_with_budget(cell, depth + 2, false, budget)?);
            }
            budget.tag_emitted = true;
            return Ok(Some(format_labeled_row(
                &label,
                &content_cells,
                true,
                budget,
            )?));
        }
    }
    Ok(None)
}

#[inline(never)]
fn mathml_token(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<String> {
    let raw = math_text(element, depth, budget)?;
    let text = raw.trim();
    Ok(match name {
        "mi" if text.chars().count() > 1 && text.chars().all(char::is_alphabetic) => {
            let overhead = r"\mathrm{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(text.len().saturating_add(overhead))?;
            format!(r"\mathrm{{{text}}}")
        }
        "mi" | "mn" | "mo" => {
            let sym = math_symbol(text);
            budget.reserve_bytes(sym.len().saturating_sub(text.len()))?;
            budget.check_len(sym.len())?;
            sym
        }
        _ => {
            let escaped = escape_math_text(text);
            budget.reserve_bytes(escaped.len().saturating_sub(text.len()))?;
            budget.check_len(escaped.len())?;
            escaped
        }
    })
}

#[inline(never)]
fn mathml_format_compound(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    allow_tag: bool,
    parts: Vec<String>,
    budget: &mut MathBudget,
) -> Result<String> {
    let at = |index: usize| parts.get(index).map(String::as_str).unwrap_or("");
    let join_non_empty = |parts: &[String], budget: &mut MathBudget| -> Result<String> {
        let non_empty: Vec<&str> = parts
            .iter()
            .map(String::as_str)
            .filter(|part| !part.is_empty())
            .collect();
        let sep_bytes = non_empty.len().saturating_sub(1);
        let total_len = non_empty
            .iter()
            .map(|p| p.len())
            .sum::<usize>()
            .saturating_add(sep_bytes);
        budget.reserve_bytes(sep_bytes)?;
        budget.check_len(total_len)?;
        Ok(non_empty.join(" "))
    };

    Ok(match name {
        "semantics" => parts.into_iter().next().unwrap_or_default(),
        "msup" if parts.len() >= 2 => {
            let (a, b) = (at(0), at(1));
            budget.reserve_bytes(3)?;
            budget.check_len(a.len().saturating_add(b.len()).saturating_add(3))?;
            format!("{a}^{{{b}}}")
        }
        "msub" if parts.len() >= 2 => {
            let (a, b) = (at(0), at(1));
            budget.reserve_bytes(3)?;
            budget.check_len(a.len().saturating_add(b.len()).saturating_add(3))?;
            format!("{a}_{{{b}}}")
        }
        "msubsup" if parts.len() >= 3 => {
            let (a, b, c) = (at(0), at(1), at(2));
            budget.reserve_bytes(6)?;
            budget.check_len(
                a.len()
                    .saturating_add(b.len())
                    .saturating_add(c.len())
                    .saturating_add(6),
            )?;
            format!("{a}_{{{b}}}^{{{c}}}")
        }
        "mfrac" if parts.len() >= 2 => {
            let (a, b) = (at(0), at(1));
            let overhead = r"\frac{}{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(a.len().saturating_add(b.len()).saturating_add(overhead))?;
            format!(r"\frac{{{a}}}{{{b}}}")
        }
        "msqrt" => {
            let joined = join_non_empty(&parts, budget)?;
            let overhead = r"\sqrt{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(joined.len().saturating_add(overhead))?;
            format!(r"\sqrt{{{joined}}}")
        }
        "mroot" if parts.len() >= 2 => {
            let (a, b) = (at(0), at(1));
            let overhead = r"\sqrt[]{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(a.len().saturating_add(b.len()).saturating_add(overhead))?;
            format!(r"\sqrt[{b}]{{{a}}}")
        }
        "mover" if parts.len() >= 2 => {
            let accent = element
                .child_elements()
                .nth(1)
                .map(|child| math_accent_command(child, depth + 1, budget))
                .transpose()?
                .flatten();
            let (a, b) = (at(0), at(1));
            if let Some(accent) = accent {
                let overhead = accent.len() + 3;
                budget.reserve_bytes(overhead)?;
                budget.check_len(a.len().saturating_add(overhead))?;
                format!("\\{accent}{{{a}}}")
            } else {
                let overhead = r"\overset{}{}".len();
                budget.reserve_bytes(overhead)?;
                budget.check_len(a.len().saturating_add(b.len()).saturating_add(overhead))?;
                format!(r"\overset{{{b}}}{{{a}}}")
            }
        }
        "munder" if parts.len() >= 2 => {
            let (a, b) = (at(0), at(1));
            let overhead = r"\underset{}{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(a.len().saturating_add(b.len()).saturating_add(overhead))?;
            format!(r"\underset{{{b}}}{{{a}}}")
        }
        "munderover" if parts.len() >= 3 => {
            let (a, b, c) = (at(0), at(1), at(2));
            budget.reserve_bytes(6)?;
            budget.check_len(
                a.len()
                    .saturating_add(b.len())
                    .saturating_add(c.len())
                    .saturating_add(6),
            )?;
            format!("{a}_{{{b}}}^{{{c}}}")
        }
        "mtable" => {
            let sep_bytes = r" \\ ".len().saturating_mul(parts.len().saturating_sub(1));
            let wrap_bytes = r"\begin{aligned}\end{aligned}".len();
            let body_len = parts
                .iter()
                .map(String::len)
                .sum::<usize>()
                .saturating_add(sep_bytes);
            budget.reserve_bytes(sep_bytes.saturating_add(wrap_bytes))?;
            budget.check_len(body_len.saturating_add(wrap_bytes))?;
            format!(r"\begin{{aligned}}{}\end{{aligned}}", parts.join(r" \\ "))
        }
        "mtr" => {
            let sep_bytes = " & ".len().saturating_mul(parts.len().saturating_sub(1));
            let total_len = parts
                .iter()
                .map(String::len)
                .sum::<usize>()
                .saturating_add(sep_bytes);
            budget.reserve_bytes(sep_bytes)?;
            budget.check_len(total_len)?;
            parts.join(" & ")
        }
        "mlabeledtr" => {
            let in_table = element
                .parent()
                .and_then(ElementRef::wrap)
                .is_some_and(|parent| parent.value().name() == "mtable");
            if !in_table && allow_tag && !budget.tag_emitted && parts.len() >= 2 {
                budget.tag_emitted = true;
                format_labeled_row(at(0), &parts[1..], true, budget)?
            } else {
                let non_empty: Vec<&str> = parts
                    .iter()
                    .map(String::as_str)
                    .filter(|part| !part.is_empty())
                    .collect();
                let sep_bytes = " & "
                    .len()
                    .saturating_mul(non_empty.len().saturating_sub(1));
                let total_len = non_empty
                    .iter()
                    .map(|p| p.len())
                    .sum::<usize>()
                    .saturating_add(sep_bytes);
                if !in_table && non_empty.len() >= 2 {
                    let wrap_bytes = r"\begin{aligned}\end{aligned}".len();
                    budget.reserve_bytes(sep_bytes.saturating_add(wrap_bytes))?;
                    budget.check_len(total_len.saturating_add(wrap_bytes))?;
                    format!(r"\begin{{aligned}}{}\end{{aligned}}", non_empty.join(" & "))
                } else {
                    budget.reserve_bytes(sep_bytes)?;
                    budget.check_len(total_len)?;
                    non_empty.join(" & ")
                }
            }
        }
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
                    let sep = separators[(index - 1).min(separators.len() - 1)];
                    budget.reserve_bytes(sep.len_utf8() + 1)?;
                    content.push(sep);
                    content.push(' ');
                }
                budget.check_len(content.len().saturating_add(part.len()))?;
                content.push_str(part);
            }
            let delimiter = |value: &str| match value {
                "" => ".".into(),
                "{" => r"\{".into(),
                "}" => r"\}".into(),
                value => math_symbol(value),
            };
            let left_d = delimiter(open);
            let right_d = delimiter(close);
            let overhead = r"\left\right".len() + left_d.len() + right_d.len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(content.len().saturating_add(overhead))?;
            format!(r"\left{left_d}{content}\right{right_d}")
        }
        "menclose" if element.value().attribute("notation") == Some("top") => {
            let joined = join_non_empty(&parts, budget)?;
            let overhead = r"\overline{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(joined.len().saturating_add(overhead))?;
            format!(r"\overline{{{joined}}}")
        }
        "mphantom" => {
            let joined = join_non_empty(&parts, budget)?;
            let overhead = r"\phantom{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(joined.len().saturating_add(overhead))?;
            format!(r"\phantom{{{joined}}}")
        }
        _ => join_non_empty(&parts, budget)?,
    })
}

fn mathml_with_budget(
    element: ElementRef<'_>,
    depth: usize,
    allow_tag: bool,
    budget: &mut MathBudget,
) -> Result<String> {
    let name = element.value().name();
    if inert_math_node(name) {
        return Ok(String::new());
    }
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    budget.visit_node()?;

    // Leaf / constant / token elements do not need recursive `mathml` on children.
    match name {
        "annotation" | "annotation-xml" | "none" | "mprescripts" => return Ok(String::new()),
        "mspace" => {
            budget.reserve_bytes(2)?;
            return Ok(r"\;".into());
        }
        "mi" | "mn" | "mo" | "mtext" | "ms" => return mathml_token(element, name, depth, budget),
        "mtable" if allow_tag && !budget.tag_emitted => {
            if let Some(labeled) = mathml_single_row_labeled_table(element, depth, budget)? {
                return Ok(labeled);
            }
        }
        _ => {}
    }

    let child_allow_tag =
        allow_tag && matches!(name, "math" | "semantics" | "mrow" | "mstyle" | "mpadded");
    let mut parts = Vec::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            if !matches!(child.value().name(), "annotation" | "annotation-xml") {
                parts.push(mathml_with_budget(
                    child,
                    depth + 1,
                    child_allow_tag,
                    budget,
                )?);
            }
        } else if let Node::Text(text) = child.value() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                budget.reserve_bytes(trimmed.len())?;
                parts.push(trimmed.to_owned());
            }
        }
    }
    mathml_format_compound(element, name, depth, allow_tag, parts, budget)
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

fn mjx_token_text(
    element: ElementRef<'_>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<String> {
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let name = element.value().name();
    if inert_math_node(name) || MJX_DROP_TAGS.contains(&name) {
        return Ok(String::new());
    }
    budget.visit_node()?;
    if name == "mjx-c" {
        let glyph = mjx_char_text(element);
        budget.reserve_bytes(glyph.len())?;
        return Ok(glyph);
    }
    let mut out = String::new();
    for child in element.children() {
        if let Some(child) = ElementRef::wrap(child) {
            let piece = mjx_token_text(child, depth + 1, budget)?;
            budget.check_len(out.len().saturating_add(piece.len()))?;
            out.push_str(&piece);
        } else if let Node::Text(text) = child.value() {
            let piece = normalize_math_glyphs(text);
            budget.reserve_bytes(piece.len())?;
            budget.check_len(out.len().saturating_add(piece.len()))?;
            out.push_str(&piece);
        }
    }
    Ok(out)
}

/// Bounded check for a single-glyph accent inside a CHTML `<mjx-over>`,
/// stopping immediately if a nested structural/role container is encountered
/// or non-whitespace text exceeds 6 bytes.
fn mjx_accent_command(
    element: ElementRef<'_>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Option<&'static str>> {
    fn collect(
        element: ElementRef<'_>,
        depth: usize,
        budget: &mut MathBudget,
        buf: &mut String,
    ) -> Result<bool> {
        if depth > MAX_MATH_DEPTH {
            return Err(Error::Conversion(format!(
                "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
            )));
        }
        let name = element.value().name();
        if inert_math_node(name) || MJX_DROP_TAGS.contains(&name) {
            return Ok(true);
        }
        budget.visit_node()?;
        if name == "mjx-c" {
            for ch in mjx_char_text(element).chars() {
                if !ch.is_whitespace() {
                    if buf.len() + ch.len_utf8() > 6 {
                        return Ok(false);
                    }
                    buf.push(ch);
                }
            }
            return Ok(true);
        }
        for child in element.children() {
            if let Some(child) = ElementRef::wrap(child) {
                let child_tag = child.value().name();
                if !matches!(
                    child_tag,
                    "mjx-c"
                        | "mjx-mo"
                        | "mjx-mi"
                        | "mjx-mn"
                        | "mjx-mrow"
                        | "mjx-texatom"
                        | "mjx-mstyle"
                        | "mjx-box"
                ) {
                    return Ok(false);
                }
                if !collect(child, depth + 1, budget, buf)? {
                    return Ok(false);
                }
            } else if let Node::Text(text) = child.value() {
                for ch in normalize_math_glyphs(text).chars() {
                    if !ch.is_whitespace() {
                        if buf.len() + ch.len_utf8() > 6 {
                            return Ok(false);
                        }
                        buf.push(ch);
                    }
                }
            }
        }
        Ok(true)
    }

    let mut raw = String::new();
    if !collect(element, depth, budget, &mut raw)? {
        return Ok(None);
    }
    Ok(accent_command(&raw))
}

fn mjx_direct_child<'a>(element: ElementRef<'a>, tag: &str) -> Option<ElementRef<'a>> {
    element
        .child_elements()
        .find(|child| child.value().name() == tag)
}

/// Allowlist of MathJax v3 CHTML layout skeleton wrappers that `find_mjx_role`
/// may descend through when locating a construct's own roles. Restricting
/// lookup strictly to layout wrappers guarantees it can NEVER descend into
/// competing roles (`mjx-num`, `mjx-den`, `mjx-base`, `mjx-under`, `mjx-over`,
/// `mjx-root`, `mjx-script`) or nested math structures (`mjx-mfrac`,
/// `mjx-munderover`, `mjx-mroot`, `mjx-mtable`, `mjx-mrow`, etc.).
fn is_mjx_layout_skeleton(tag: &str) -> bool {
    matches!(
        tag,
        "mjx-frac" | "mjx-dbox" | "mjx-dtable" | "mjx-row" | "mjx-box" | "mjx-rbox"
    )
}

/// Find a CHTML structural role element (`mjx-num`, `mjx-den`, `mjx-base`,
/// `mjx-under`, `mjx-over`, `mjx-box`, `mjx-root`) belonging to `root` by
/// traversing only `root`'s own layout skeleton wrappers.
fn find_mjx_role<'a>(
    root: ElementRef<'a>,
    wanted: &str,
    stop_on_box: bool,
    budget: &mut MathBudget,
) -> Result<Option<ElementRef<'a>>> {
    let mut stack: Vec<ElementRef<'a>> = root.child_elements().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        budget.visit_node()?;
        let tag = node.value().name();
        if tag == wanted {
            return Ok(Some(node));
        }
        if !is_mjx_layout_skeleton(tag) || (stop_on_box && tag == "mjx-box") {
            continue;
        }
        let children: Vec<_> = node.child_elements().collect();
        for child in children.into_iter().rev() {
            stack.push(child);
        }
    }
    Ok(None)
}

/// Collect `<mjx-mtr>` and `<mjx-mlabeledtr>` rows belonging to an
/// `<mjx-mtable>` by descending strictly through MathJax v3 table layout
/// wrappers (`mjx-table`, `mjx-itable`, `mjx-tbody`, `mjx-thead`, `mjx-tfoot`,
/// `mjx-box`) without entering nested `<mjx-mtable>` or row/cell subtrees.
fn collect_mjx_table_rows<'a>(
    table: ElementRef<'a>,
    budget: &mut MathBudget,
) -> Result<Vec<ElementRef<'a>>> {
    let mut rows = Vec::new();
    let mut stack: Vec<ElementRef<'a>> = table.child_elements().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        budget.visit_node()?;
        let tag = node.value().name();
        if matches!(tag, "mjx-mtr" | "mjx-mlabeledtr") {
            budget.claim_role(node)?;
            rows.push(node);
            continue;
        }
        if matches!(
            tag,
            "mjx-table" | "mjx-itable" | "mjx-tbody" | "mjx-thead" | "mjx-tfoot" | "mjx-box"
        ) {
            let children: Vec<_> = node.child_elements().collect();
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
    }
    Ok(rows)
}

/// Collect `<mjx-mtd>` cells belonging to a table row without entering nested
/// tables or rows.
fn collect_mjx_row_cells<'a>(
    row: ElementRef<'a>,
    budget: &mut MathBudget,
) -> Result<Vec<ElementRef<'a>>> {
    let mut cells = Vec::new();
    let mut stack: Vec<ElementRef<'a>> = row.child_elements().collect();
    stack.reverse();
    while let Some(node) = stack.pop() {
        budget.visit_node()?;
        let tag = node.value().name();
        if tag == "mjx-mtd" {
            budget.claim_role(node)?;
            cells.push(node);
            continue;
        }
        if matches!(tag, "mjx-box" | "mjx-tcell") {
            let children: Vec<_> = node.child_elements().collect();
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
    }
    Ok(cells)
}

/// Whether `element` contains any visible non-whitespace text or `<mjx-c>`
/// glyph (ignoring dropped/inert/hidden nodes and `<mjx-lazy>` placeholders).
fn mjx_has_visible_glyphs(element: ElementRef<'_>, budget: &mut MathBudget) -> Result<bool> {
    let mut stack: Vec<_> = element
        .children()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    while let Some(node) = stack.pop() {
        budget.visit_node()?;
        match node.value() {
            Node::Text(text) => {
                if !normalize_math_glyphs(text).trim().is_empty() {
                    return Ok(true);
                }
            }
            Node::Element(_) => {
                let Some(el) = ElementRef::wrap(node) else {
                    continue;
                };
                let name = el.value().name();
                if inert_math_node(name)
                    || MJX_DROP_TAGS.contains(&name)
                    || name == "mjx-lazy"
                    || super::is_hidden(el)
                {
                    continue;
                }
                if name == "mjx-c" {
                    if !mjx_char_text(el).trim().is_empty() {
                        return Ok(true);
                    }
                    continue;
                }
                let children: Vec<_> = el.children().collect();
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

fn is_ancestor_or_same(
    ancestor: ElementRef<'_>,
    node: ElementRef<'_>,
    root: ElementRef<'_>,
) -> bool {
    if ancestor == node {
        return true;
    }
    node.ancestors()
        .filter_map(ElementRef::wrap)
        .take_while(|anc| *anc != root)
        .any(|anc| anc == ancestor)
}

fn roles_are_disjoint(root: ElementRef<'_>, roles: &[Option<ElementRef<'_>>]) -> bool {
    let present: Vec<ElementRef<'_>> = roles.iter().copied().flatten().collect();
    for (idx, &a) in present.iter().enumerate() {
        for &b in &present[idx + 1..] {
            if is_ancestor_or_same(a, b, root) || is_ancestor_or_same(b, a, root) {
                return false;
            }
        }
    }
    true
}

fn join_parts(parts: Vec<String>, budget: &mut MathBudget) -> Result<String> {
    let non_empty: Vec<String> = parts.into_iter().filter(|part| !part.is_empty()).collect();
    let sep_bytes = non_empty.len().saturating_sub(1);
    let total_len = non_empty
        .iter()
        .map(String::len)
        .sum::<usize>()
        .saturating_add(sep_bytes);
    budget.reserve_bytes(sep_bytes)?;
    budget.check_len(total_len)?;
    Ok(non_empty.join(" "))
}

fn mjx_children(
    element: ElementRef<'_>,
    depth: usize,
    skip: Option<ElementRef<'_>>,
    allow_tag: bool,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for child in element.child_elements() {
        if Some(child) == skip {
            continue;
        }
        out.extend(mjx_node(child, depth + 1, allow_tag, budget)?);
    }
    Ok(out)
}

fn mjx_script_sub_sup(
    script_el: Option<ElementRef<'_>>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<(String, String)> {
    let mut slots = Vec::new();
    if let Some(script) = script_el {
        for child in script.child_elements() {
            if MJX_DROP_TAGS.contains(&child.value().name()) {
                continue;
            }
            let rendered = join_parts(mjx_node(child, depth + 2, false, budget)?, budget)?;
            if !rendered.is_empty() {
                slots.push(rendered);
            }
        }
    }
    Ok(match slots.len() {
        0 => (String::new(), String::new()),
        1 => (slots[0].clone(), String::new()),
        _ => (slots[slots.len() - 1].clone(), slots[0].clone()),
    })
}

#[inline(never)]
fn mjx_token_node(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let text = mjx_token_text(element, depth, budget)?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    match name {
        "mi" if trimmed.chars().count() > 1 && trimmed.chars().all(char::is_alphabetic) => {
            let overhead = r"\mathrm{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(trimmed.len().saturating_add(overhead))?;
            Ok(vec![format!(r"\mathrm{{{trimmed}}}")])
        }
        "mi" | "mn" | "mo" => {
            let sym = math_symbol(trimmed);
            if sym.is_empty() {
                Ok(Vec::new())
            } else {
                budget.reserve_bytes(sym.len().saturating_sub(trimmed.len()))?;
                budget.check_len(sym.len())?;
                Ok(vec![sym])
            }
        }
        _ => {
            let escaped = escape_math_text(trimmed);
            budget.reserve_bytes(escaped.len().saturating_sub(trimmed.len()))?;
            budget.check_len(escaped.len())?;
            Ok(vec![escaped])
        }
    }
}

#[inline(never)]
fn mjx_mfrac_node(
    element: ElementRef<'_>,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let num_el = find_mjx_role(element, "mjx-num", false, budget)?;
    let den_el = find_mjx_role(element, "mjx-den", false, budget)?;
    if num_el.is_none() && den_el.is_none() {
        if mjx_has_visible_glyphs(element, budget)? {
            return Err(Error::Conversion(
                "MathJax CHTML fraction has glyphs without role wrappers".into(),
            ));
        }
        return Ok(Vec::new());
    }
    if num_el.is_none() || den_el.is_none() || !roles_are_disjoint(element, &[num_el, den_el]) {
        return Err(Error::Conversion(
            "Malformed MathJax CHTML fraction roles".into(),
        ));
    }
    let num_node = num_el.expect("checked Some");
    let den_node = den_el.expect("checked Some");
    budget.claim_role(num_node)?;
    budget.claim_role(den_node)?;
    let num = join_parts(
        mjx_children(num_node, depth + 1, None, false, budget)?,
        budget,
    )?;
    let den = join_parts(
        mjx_children(den_node, depth + 1, None, false, budget)?,
        budget,
    )?;
    if num.is_empty() && den.is_empty() {
        Ok(Vec::new())
    } else {
        let overhead = r"\frac{}{}".len();
        budget.reserve_bytes(overhead)?;
        budget.check_len(num.len().saturating_add(den.len()).saturating_add(overhead))?;
        Ok(vec![format!(r"\frac{{{num}}}{{{den}}}")])
    }
}

#[inline(never)]
fn mjx_root_node(
    element: ElementRef<'_>,
    indexed: bool,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let sqrt_root = mjx_direct_child(element, "mjx-sqrt").unwrap_or(element);
    if !indexed {
        let target = match find_mjx_role(sqrt_root, "mjx-box", false, budget)? {
            Some(box_el) => {
                budget.claim_role(box_el)?;
                box_el
            }
            None => sqrt_root,
        };
        let inner = join_parts(
            mjx_children(target, depth + 1, None, false, budget)?,
            budget,
        )?;
        return if inner.is_empty() {
            if mjx_has_visible_glyphs(element, budget)? {
                return Err(Error::Conversion(
                    "MathJax CHTML sqrt reconstruction dropped glyphs".into(),
                ));
            }
            Ok(Vec::new())
        } else {
            let overhead = r"\sqrt{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(inner.len().saturating_add(overhead))?;
            Ok(vec![format!(r"\sqrt{{{inner}}}")])
        };
    }

    let index_el = find_mjx_role(element, "mjx-root", true, budget)?;
    let radicand_el = find_mjx_role(sqrt_root, "mjx-box", false, budget)?;
    if index_el.is_none() && radicand_el.is_none() {
        if mjx_has_visible_glyphs(element, budget)? {
            return Err(Error::Conversion(
                "MathJax CHTML mroot has glyphs without role wrappers".into(),
            ));
        }
        return Ok(Vec::new());
    }
    if radicand_el.is_none() || !roles_are_disjoint(element, &[index_el, radicand_el]) {
        return Err(Error::Conversion(
            "Malformed MathJax CHTML indexed root roles".into(),
        ));
    }
    if let Some(idx_node) = index_el {
        budget.claim_role(idx_node)?;
    }
    let rad_node = radicand_el.expect("checked Some");
    budget.claim_role(rad_node)?;
    let index = match index_el {
        Some(n) => join_parts(mjx_children(n, depth + 1, None, false, budget)?, budget)?,
        None => String::new(),
    };
    let radicand = join_parts(
        mjx_children(rad_node, depth + 1, None, false, budget)?,
        budget,
    )?;
    if radicand.is_empty() {
        if mjx_has_visible_glyphs(element, budget)? {
            return Err(Error::Conversion(
                "MathJax CHTML mroot reconstruction dropped glyphs".into(),
            ));
        }
        Ok(Vec::new())
    } else if index.is_empty() {
        let overhead = r"\sqrt{}".len();
        budget.reserve_bytes(overhead)?;
        budget.check_len(radicand.len().saturating_add(overhead))?;
        Ok(vec![format!(r"\sqrt{{{radicand}}}")])
    } else {
        let overhead = r"\sqrt[]{}".len();
        budget.reserve_bytes(overhead)?;
        budget.check_len(
            index
                .len()
                .saturating_add(radicand.len())
                .saturating_add(overhead),
        )?;
        Ok(vec![format!(r"\sqrt[{index}]{{{radicand}}}")])
    }
}

#[inline(never)]
fn mjx_script_node(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let script_el = mjx_direct_child(element, "mjx-script");
    let base = join_parts(
        mjx_children(element, depth, script_el, false, budget)?,
        budget,
    )?;
    if name == "msubsup" {
        let (sub, sup) = mjx_script_sub_sup(script_el, depth, budget)?;
        return if base.is_empty() && sub.is_empty() && sup.is_empty() {
            Ok(Vec::new())
        } else {
            budget.reserve_bytes(6)?;
            budget.check_len(
                base.len()
                    .saturating_add(sub.len())
                    .saturating_add(sup.len())
                    .saturating_add(6),
            )?;
            Ok(vec![format!("{base}_{{{sub}}}^{{{sup}}}")])
        };
    }
    let script = match script_el {
        Some(s) => join_parts(mjx_children(s, depth + 1, None, false, budget)?, budget)?,
        None => String::new(),
    };
    if base.is_empty() && script.is_empty() {
        Ok(Vec::new())
    } else if name == "msub" {
        budget.reserve_bytes(3)?;
        budget.check_len(base.len().saturating_add(script.len()).saturating_add(3))?;
        Ok(vec![format!("{base}_{{{script}}}")])
    } else {
        budget.reserve_bytes(3)?;
        budget.check_len(base.len().saturating_add(script.len()).saturating_add(3))?;
        Ok(vec![format!("{base}^{{{script}}}")])
    }
}

#[inline(never)]
fn mjx_limits_node(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    // Inline sums/operators with `limits="false"` render in MathJax v3 CHTML
    // using `<mjx-script>` (identical to `msub`/`msup`/`msubsup`) rather than
    // stacked `<mjx-base>`/`<mjx-under>`/`<mjx-over>` rows.
    if let Some(script_el) = mjx_direct_child(element, "mjx-script") {
        budget.claim_role(script_el)?;
        let base = join_parts(
            mjx_children(element, depth, Some(script_el), false, budget)?,
            budget,
        )?;
        return match name {
            "munder" => {
                let script = join_parts(
                    mjx_children(script_el, depth + 1, None, false, budget)?,
                    budget,
                )?;
                if base.is_empty() && script.is_empty() {
                    Ok(Vec::new())
                } else {
                    budget.reserve_bytes(3)?;
                    budget.check_len(base.len().saturating_add(script.len()).saturating_add(3))?;
                    Ok(vec![format!("{base}_{{{script}}}")])
                }
            }
            "mover" => {
                let script = join_parts(
                    mjx_children(script_el, depth + 1, None, false, budget)?,
                    budget,
                )?;
                if base.is_empty() && script.is_empty() {
                    Ok(Vec::new())
                } else {
                    budget.reserve_bytes(3)?;
                    budget.check_len(base.len().saturating_add(script.len()).saturating_add(3))?;
                    Ok(vec![format!("{base}^{{{script}}}")])
                }
            }
            _ => {
                let (sub, sup) = mjx_script_sub_sup(Some(script_el), depth, budget)?;
                if base.is_empty() && sub.is_empty() && sup.is_empty() {
                    Ok(Vec::new())
                } else {
                    budget.reserve_bytes(6)?;
                    budget.check_len(
                        base.len()
                            .saturating_add(sub.len())
                            .saturating_add(sup.len())
                            .saturating_add(6),
                    )?;
                    Ok(vec![format!("{base}_{{{sub}}}^{{{sup}}}")])
                }
            }
        };
    }

    let mut base_el = find_mjx_role(element, "mjx-base", false, budget)?;
    let mut under_el = if matches!(name, "munder" | "munderover") {
        find_mjx_role(element, "mjx-under", false, budget)?
    } else {
        None
    };
    let mut over_el = if matches!(name, "mover" | "munderover") {
        find_mjx_role(element, "mjx-over", false, budget)?
    } else {
        None
    };
    // MathJax v3 CHTML wraps `<mjx-munder>` (or `<mjx-mover>`) inside a
    // sibling layout `<mjx-box>` of `<mjx-munderover>`. Because `find_mjx_role`
    // traverses only layout skeleton wrappers, searching at most one inner
    // sibling wrapper stays strictly disjoint.
    if name == "munderover" {
        if (base_el.is_none() || under_el.is_none())
            && let Some(inner_munder) = find_mjx_role(element, "mjx-munder", false, budget)?
        {
            if base_el.is_none() {
                base_el = find_mjx_role(inner_munder, "mjx-base", false, budget)?;
            }
            if under_el.is_none() {
                under_el = find_mjx_role(inner_munder, "mjx-under", false, budget)?;
            }
        }
        if (base_el.is_none() || over_el.is_none())
            && let Some(inner_mover) = find_mjx_role(element, "mjx-mover", false, budget)?
        {
            if base_el.is_none() {
                base_el = find_mjx_role(inner_mover, "mjx-base", false, budget)?;
            }
            if over_el.is_none() {
                over_el = find_mjx_role(inner_mover, "mjx-over", false, budget)?;
            }
        }
    }
    if !roles_are_disjoint(element, &[base_el, under_el, over_el]) {
        return Err(Error::Conversion(
            "Malformed MathJax CHTML limit roles".into(),
        ));
    }
    for role in [base_el, under_el, over_el].into_iter().flatten() {
        budget.claim_role(role)?;
    }
    let base = match base_el {
        Some(n) => join_parts(mjx_children(n, depth + 1, None, false, budget)?, budget)?,
        None => String::new(),
    };
    let under = match under_el {
        Some(n) => join_parts(mjx_children(n, depth + 1, None, false, budget)?, budget)?,
        None => String::new(),
    };
    match name {
        "munder" => {
            if base_el.is_none() && under_el.is_none() {
                if mjx_has_visible_glyphs(element, budget)? {
                    return Err(Error::Conversion(
                        "MathJax CHTML munder has glyphs without role wrappers".into(),
                    ));
                }
                return Ok(Vec::new());
            }
            if base_el.is_none() || under_el.is_none() {
                return Err(Error::Conversion(
                    "Malformed MathJax CHTML munder roles".into(),
                ));
            }
            if base.is_empty() && under.is_empty() {
                Ok(Vec::new())
            } else {
                let overhead = r"\underset{}{}".len();
                budget.reserve_bytes(overhead)?;
                budget.check_len(
                    under
                        .len()
                        .saturating_add(base.len())
                        .saturating_add(overhead),
                )?;
                Ok(vec![format!(r"\underset{{{under}}}{{{base}}}")])
            }
        }
        "mover" => {
            if base_el.is_none() && over_el.is_none() {
                if mjx_has_visible_glyphs(element, budget)? {
                    return Err(Error::Conversion(
                        "MathJax CHTML mover has glyphs without role wrappers".into(),
                    ));
                }
                return Ok(Vec::new());
            }
            if base_el.is_none() || over_el.is_none() {
                return Err(Error::Conversion(
                    "Malformed MathJax CHTML mover roles".into(),
                ));
            }
            if let Some(over_node) = over_el
                && let Some(accent) = mjx_accent_command(over_node, depth + 1, budget)?
            {
                let overhead = accent.len() + 3;
                budget.reserve_bytes(overhead)?;
                budget.check_len(base.len().saturating_add(overhead))?;
                return Ok(vec![format!("\\{accent}{{{base}}}")]);
            }
            let over = match over_el {
                Some(n) => join_parts(mjx_children(n, depth + 1, None, false, budget)?, budget)?,
                None => String::new(),
            };
            if base.is_empty() && over.is_empty() {
                Ok(Vec::new())
            } else {
                let overhead = r"\overset{}{}".len();
                budget.reserve_bytes(overhead)?;
                budget.check_len(
                    over.len()
                        .saturating_add(base.len())
                        .saturating_add(overhead),
                )?;
                Ok(vec![format!(r"\overset{{{over}}}{{{base}}}")])
            }
        }
        _ => {
            if base_el.is_none() && under_el.is_none() && over_el.is_none() {
                if mjx_has_visible_glyphs(element, budget)? {
                    return Err(Error::Conversion(
                        "MathJax CHTML munderover has glyphs without role wrappers".into(),
                    ));
                }
                return Ok(Vec::new());
            }
            if base_el.is_none() || (under_el.is_none() && over_el.is_none()) {
                return Err(Error::Conversion(
                    "Malformed MathJax CHTML munderover roles".into(),
                ));
            }
            let over = match over_el {
                Some(n) => join_parts(mjx_children(n, depth + 1, None, false, budget)?, budget)?,
                None => String::new(),
            };
            if base.is_empty() && under.is_empty() && over.is_empty() {
                Ok(Vec::new())
            } else {
                let overhead = r"_{}^{}".len();
                budget.reserve_bytes(overhead)?;
                budget.check_len(
                    base.len()
                        .saturating_add(under.len())
                        .saturating_add(over.len())
                        .saturating_add(overhead),
                )?;
                Ok(vec![format!("{base}_{{{under}}}^{{{over}}}")])
            }
        }
    }
}

#[inline(never)]
fn mjx_mtable_node(
    element: ElementRef<'_>,
    depth: usize,
    allow_tag: bool,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let rows = collect_mjx_table_rows(element, budget)?;
    if allow_tag
        && !budget.tag_emitted
        && rows.len() == 1
        && rows[0].value().name() == "mjx-mlabeledtr"
    {
        let cells = collect_mjx_row_cells(rows[0], budget)?;
        if cells.len() >= 2 {
            let label = join_parts(
                mjx_children(cells[0], depth + 2, None, false, budget)?,
                budget,
            )?;
            let mut content_cells = Vec::with_capacity(cells.len() - 1);
            for &cell in &cells[1..] {
                content_cells.push(join_parts(
                    mjx_children(cell, depth + 2, None, false, budget)?,
                    budget,
                )?);
            }
            budget.tag_emitted = true;
            return Ok(vec![format_labeled_row(
                &label,
                &content_cells,
                true,
                budget,
            )?]);
        }
    }
    let mut rendered_rows = Vec::new();
    for row in rows {
        let mut cells = Vec::new();
        for cell in collect_mjx_row_cells(row, budget)? {
            cells.push(join_parts(
                mjx_children(cell, depth + 2, None, false, budget)?,
                budget,
            )?);
        }
        let non_empty: Vec<&str> = cells
            .iter()
            .map(String::as_str)
            .filter(|cell| !cell.is_empty())
            .collect();
        if !non_empty.is_empty() {
            let sep_bytes = " & "
                .len()
                .saturating_mul(non_empty.len().saturating_sub(1));
            let row_len = non_empty
                .iter()
                .map(|c| c.len())
                .sum::<usize>()
                .saturating_add(sep_bytes);
            budget.reserve_bytes(sep_bytes)?;
            budget.check_len(row_len)?;
            rendered_rows.push(non_empty.join(" & "));
        }
    }
    if rendered_rows.is_empty() {
        if mjx_has_visible_glyphs(element, budget)? {
            return Err(Error::Conversion(
                "MathJax CHTML mtable reconstruction dropped glyphs".into(),
            ));
        }
        Ok(Vec::new())
    } else {
        let sep_bytes = r" \\ "
            .len()
            .saturating_mul(rendered_rows.len().saturating_sub(1));
        let wrap_bytes = r"\begin{aligned}\end{aligned}".len();
        let body_len = rendered_rows
            .iter()
            .map(String::len)
            .sum::<usize>()
            .saturating_add(sep_bytes);
        budget.reserve_bytes(sep_bytes.saturating_add(wrap_bytes))?;
        budget.check_len(body_len.saturating_add(wrap_bytes))?;
        Ok(vec![format!(
            r"\begin{{aligned}}{}\end{{aligned}}",
            rendered_rows.join(r" \\ ")
        )])
    }
}

#[inline(never)]
fn mjx_wrapper_node(
    element: ElementRef<'_>,
    name: &str,
    depth: usize,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    let inner = join_parts(mjx_children(element, depth, None, false, budget)?, budget)?;
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    match name {
        "menclose" if element.value().attribute("notation") == Some("top") => {
            let overhead = r"\overline{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(inner.len().saturating_add(overhead))?;
            Ok(vec![format!(r"\overline{{{inner}}}")])
        }
        "mphantom" => {
            let overhead = r"\phantom{}".len();
            budget.reserve_bytes(overhead)?;
            budget.check_len(inner.len().saturating_add(overhead))?;
            Ok(vec![format!(r"\phantom{{{inner}}}")])
        }
        _ => Ok(vec![inner]),
    }
}

fn mjx_node(
    element: ElementRef<'_>,
    depth: usize,
    allow_tag: bool,
    budget: &mut MathBudget,
) -> Result<Vec<String>> {
    if depth > MAX_MATH_DEPTH {
        return Err(Error::Conversion(format!(
            "MathML nesting exceeds {MAX_MATH_DEPTH} elements"
        )));
    }
    let tag = element.value().name();
    if inert_math_node(tag) || MJX_DROP_TAGS.contains(&tag) {
        return Ok(Vec::new());
    }
    budget.visit_node()?;
    if tag == "mjx-c" {
        let text = mjx_char_text(element);
        let sym = math_symbol(text.trim());
        if sym.is_empty() {
            return Ok(Vec::new());
        }
        budget.reserve_bytes(sym.len())?;
        return Ok(vec![sym]);
    }
    let Some(name) = tag.strip_prefix("mjx-") else {
        return Ok(Vec::new());
    };

    match name {
        "mi" | "mn" | "mo" | "mtext" | "ms" => mjx_token_node(element, name, depth, budget),
        "mspace" => {
            budget.reserve_bytes(2)?;
            Ok(vec![r"\;".into()])
        }
        "mfrac" => mjx_mfrac_node(element, depth, budget),
        "msqrt" => mjx_root_node(element, false, depth, budget),
        "mroot" => mjx_root_node(element, true, depth, budget),
        "msub" | "msup" | "msubsup" => mjx_script_node(element, name, depth, budget),
        "munder" | "mover" | "munderover" => mjx_limits_node(element, name, depth, budget),
        "mtable" => mjx_mtable_node(element, depth, allow_tag, budget),
        "menclose" | "mphantom" => mjx_wrapper_node(element, name, depth, budget),
        // Structural containers & transparent layout wrappers (`mjx-math`,
        // `mjx-mrow`, `mjx-texatom`, `mjx-box`, `mjx-mstyle`, etc.).
        _ => {
            let child_allow_tag =
                allow_tag && matches!(name, "math" | "mrow" | "texatom" | "mstyle" | "box");
            mjx_children(element, depth, None, child_allow_tag, budget)
        }
    }
}

pub(super) fn reconstruct_mjx_math(
    mjx_math: ElementRef<'_>,
    depth: usize,
    display: bool,
) -> Result<String> {
    let mut budget = MathBudget::new();
    let parts = mjx_children(mjx_math, depth, None, display, &mut budget)?;
    let joined = join_parts(parts, &mut budget)?;
    if joined.trim().is_empty() && mjx_has_visible_glyphs(mjx_math, &mut budget)? {
        return Err(Error::Conversion(
            "MathJax CHTML reconstruction yielded empty output for visible glyphs".into(),
        ));
    }
    Ok(joined)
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
    let mut budget = MathBudget::new();
    let text = math_text(node, 0, &mut budget)?;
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
        let converted = mathml(math, 0, block)?;
        if !converted.trim().is_empty() {
            latex = Some(converted);
        }
    }

    // 4. Reconstruct MathJax v3 CHTML (`mjx-*`) when assistive MathML is absent.
    if latex.is_none()
        && let Some(mjx) = mjx_math
    {
        let reconstructed = reconstruct_mjx_math(mjx, 0, block)?;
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

/// Whether `latex` contains an HTML-tag-like `<...` or Markdown link closer
/// `](` / `][` / `]:` INSIDE the argument of a literal-text TeX command
/// (`\texttt{<div>}`, `\text{click [a](url)}`, `\verb|<div>|`, `\href{...}{...}`),
/// where escaping `<` to `\lt ` or breaking `](` would alter literal text.
/// Ordinary math inequalities (`\operatorname{Var}(S)=\sum_{i<j}`, `\text{for } x<y`,
/// `\text{mean } E[X](t)`) keep their delimiters outside literal arguments and
/// stay math (safely escaped by `format_math_markdown`).
fn has_tag_or_link_inside_literal_command(latex: &str) -> bool {
    const SINGLE_ARG_COMMANDS: &[&str] = &[
        "text",
        "mbox",
        "hbox",
        "vbox",
        "url",
        "operatorname",
        "tag",
        "label",
        "ref",
        "eqref",
    ];
    let bytes = latex.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            i += 1;
            continue;
        }
        let start = i + 1;
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
        if end == start {
            i = after_escaped_char(latex, i);
            continue;
        }
        let cmd = &latex[start..end];
        if cmd.eq_ignore_ascii_case("verb") {
            let mut pos = end;
            if bytes.get(pos) == Some(&b'*') {
                pos += 1;
            }
            if let Some(delim) = latex.get(pos..).and_then(|rest| rest.chars().next()) {
                let body_start = pos + delim.len_utf8();
                let body_end = latex[body_start..]
                    .find(delim)
                    .map_or(latex.len(), |offset| body_start + offset);
                if has_tag_or_link_syntax(&latex[body_start..body_end]) {
                    return true;
                }
                i = if body_end < latex.len() {
                    body_end + delim.len_utf8()
                } else {
                    latex.len()
                };
                continue;
            }
            i = end;
            continue;
        }

        let arg_count = if cmd.eq_ignore_ascii_case("href") {
            2
        } else if SINGLE_ARG_COMMANDS.iter().any(|&prefix| {
            if prefix == "text" {
                cmd.len() >= 4 && cmd[..4].eq_ignore_ascii_case("text")
            } else {
                cmd.eq_ignore_ascii_case(prefix)
            }
        }) {
            1
        } else {
            0
        };

        let mut pos = end;
        if arg_count > 0 {
            if bytes.get(pos) == Some(&b'*') {
                pos += 1;
            }
            for _ in 0..arg_count {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if bytes.get(pos) != Some(&b'{') {
                    break;
                }
                let arg_start = pos + 1;
                let mut depth = 1usize;
                let mut scan = arg_start;
                while scan < bytes.len() && depth > 0 {
                    match bytes[scan] {
                        b'\\' => scan = after_escaped_char(latex, scan),
                        b'{' => {
                            depth += 1;
                            scan += 1;
                        }
                        b'}' => {
                            depth -= 1;
                            scan += 1;
                        }
                        _ => scan += 1,
                    }
                }
                let arg_end = if depth == 0 { scan - 1 } else { scan };
                if has_tag_or_link_syntax(&latex[arg_start..arg_end]) {
                    return true;
                }
                pos = scan;
            }
        }
        i = end;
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
/// would alter `<tag` or `](` inside a literal text command argument (e.g.
/// `\texttt{<div>}`), falls back to a literal code span or fenced block.
pub(super) fn format_math_markdown(latex: &str, block: bool) -> String {
    let collapsed = collapse_blank_lines(latex);
    if has_tag_or_link_inside_literal_command(&collapsed) {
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

fn is_escaped(bytes: &[u8], pos: usize) -> bool {
    let mut backslashes = 0usize;
    let mut i = pos;
    while i > 0 && bytes[i - 1] == b'\\' {
        backslashes += 1;
        i -= 1;
    }
    backslashes % 2 == 1
}

fn after_escaped_char(line: &str, backslash_pos: usize) -> usize {
    let next = backslash_pos + 1;
    match line.get(next..).and_then(|rest| rest.chars().next()) {
        Some(ch) => next + ch.len_utf8(),
        None => line.len(),
    }
}

/// Precompute matching closing `]` index for each unescaped `[` in one O(L) pass.
fn compute_matching_brackets(line: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let mut matched = vec![0usize; bytes.len()];
    let mut stack = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = after_escaped_char(line, i),
            b'[' => {
                stack.push(i);
                i += 1;
            }
            b']' => {
                if let Some(open) = stack.pop() {
                    matched[open] = i;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    matched
}

/// Precompute matching closing `)` index for each unescaped `(` within
/// whitespace-free spans in one O(L) pass so nested parentheses in URLs
/// (`!![a](b)`) and pathological unclosed `(` sequences both resolve in O(1).
fn compute_simple_parens(line: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let mut matched = vec![0usize; bytes.len()];
    let mut stack = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = after_escaped_char(line, i),
            b' ' | b'\t' | b'\n' | b'\r' => {
                stack.clear();
                i += 1;
            }
            b'(' => {
                stack.push(i);
                i += 1;
            }
            b')' => {
                if let Some(open) = stack.pop() {
                    matched[open] = i;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    matched
}

/// Scan a Markdown link/image destination + optional title starting at `(`
/// (`open_paren`) and return the byte offset immediately after the matching `)`.
fn skip_markdown_parens(line: &str, open_paren: usize, simple_parens: &[usize]) -> Option<usize> {
    let bytes = line.as_bytes();
    if bytes.get(open_paren) != Some(&b'(') {
        return None;
    }
    let mut i = open_paren + 1;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if bytes.get(i) == Some(&b')') {
        return Some(i + 1);
    }

    // Angle-bracketed destination: `(<dest with spaces> "title")`
    if bytes.get(i) == Some(&b'<') {
        i += 1;
        let mut closed = false;
        while i < bytes.len() {
            match bytes[i] {
                b'\\' => i = after_escaped_char(line, i),
                b'>' => {
                    i += 1;
                    closed = true;
                    break;
                }
                b'<' | b'\n' | b'\r' => return None,
                _ => i += 1,
            }
        }
        if !closed {
            return None;
        }
    } else {
        // Bare destination with balanced parentheses (`simple_parens` guarantees O(1)
        // matching for nested `(...)`).
        while i < bytes.len() {
            match bytes[i] {
                b'\\' => i = after_escaped_char(line, i),
                b'(' => {
                    let close = *simple_parens.get(i)?;
                    if close == 0 {
                        return None;
                    }
                    i = close + 1;
                }
                b')' => return Some(i + 1),
                b' ' | b'\t' => break,
                b'\n' | b'\r' => return None,
                _ => i += 1,
            }
        }
    }

    // Optional whitespace + optional title (`"..."`, `'...'`, `(...)`) + `)`.
    let ws_start = i;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if bytes.get(i) == Some(&b')') {
        return Some(i + 1);
    }
    if i == ws_start {
        return None;
    }
    let close_quote = match bytes.get(i)? {
        b'"' => b'"',
        b'\'' => b'\'',
        b'(' => b')',
        _ => return None,
    };
    i += 1;
    let mut closed_title = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = after_escaped_char(line, i),
            b'\n' | b'\r' => return None,
            b if b == close_quote => {
                i += 1;
                closed_title = true;
                break;
            }
            b'(' if close_quote == b')' => return None,
            _ => i += 1,
        }
    }
    if !closed_title {
        return None;
    }
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    (bytes.get(i) == Some(&b')')).then_some(i + 1)
}

/// If `line[pos..]` starts with an inline Markdown image `![alt](dest)`, return
/// the byte offset immediately after its closing `)`.
fn markdown_image_end(
    line: &str,
    pos: usize,
    brackets: &[usize],
    simple_parens: &[usize],
) -> Option<usize> {
    let bytes = line.as_bytes();
    if bytes.get(pos) != Some(&b'!') || bytes.get(pos + 1) != Some(&b'[') {
        return None;
    }
    let close_bracket = *brackets.get(pos + 1)?;
    if close_bracket == 0 {
        return None;
    }
    skip_markdown_parens(line, close_bracket + 1, simple_parens)
}

/// Whether `line[pos..]` starts with an inline Markdown image `![alt](dest)` or
/// a Markdown link whose label begins with an inline image `[![alt](dest)...](href)`.
fn starts_with_image_or_linked_image(
    line: &str,
    pos: usize,
    brackets: &[usize],
    simple_parens: &[usize],
) -> bool {
    if markdown_image_end(line, pos, brackets, simple_parens).is_some() {
        return true;
    }
    let bytes = line.as_bytes();
    if bytes.get(pos) == Some(&b'[')
        && let Some(img_end) = markdown_image_end(line, pos + 1, brackets, simple_parens)
        && let Some(&close_link_bracket) = brackets.get(pos)
        && close_link_bracket >= img_end
    {
        return skip_markdown_parens(line, close_link_bracket + 1, simple_parens).is_some();
    }
    false
}

/// If `line[pos..]` starts with an inline TeX math span `$...$` (excluding
/// currency like `$5 ... $10`), return the byte offset immediately after the
/// closing `$`.
fn inline_math_end(line: &str, pos: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    if bytes.get(pos) != Some(&b'$')
        || bytes
            .get(pos + 1)
            .is_none_or(|&b| b == b'$' || b.is_ascii_whitespace())
    {
        return None;
    }
    let mut i = pos + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = after_escaped_char(line, i),
            b'$' => {
                // Stop at the very first unescaped `$` on the line (guarantees O(N)).
                if bytes.get(i + 1) == Some(&b'$') {
                    return None;
                }
                let prev_is_ws = bytes[i - 1].is_ascii_whitespace();
                let next_is_digit = bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
                return (!prev_is_ws && !next_is_digit).then_some(i + 1);
            }
            b'\n' | b'\r' => return None,
            _ => i += 1,
        }
    }
    None
}

/// If `line[pos..]` starts with a CommonMark URI autolink `<scheme:...>`,
/// return the byte offset immediately after `>`.
fn autolink_end(line: &str, pos: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    if bytes.get(pos) != Some(&b'<') {
        return None;
    }
    let mut i = pos + 1;
    if !bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    i += 1;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'+' | b'.' | b'-'))
    {
        i += 1;
    }
    if i - (pos + 1) < 2 || i - (pos + 1) > 32 || bytes.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        match bytes[i] {
            b'>' => return Some(i + 1),
            b'<' | b' ' | b'\t' | b'\n' | b'\r' => return None,
            _ => i += 1,
        }
    }
    None
}

/// Whether `line` is a CommonMark link reference definition (`[label]: dest`).
fn is_link_reference_definition(line: &str, brackets: &[usize]) -> bool {
    let bytes = line.as_bytes();
    let indent = bytes.iter().take_while(|&&b| b == b' ').count();
    if indent > 3 || bytes.get(indent) != Some(&b'[') {
        return false;
    }
    let close = brackets.get(indent).copied().unwrap_or(0);
    close > indent + 1 && bytes.get(close + 1) == Some(&b':')
}

/// Insert a space between a trailing exclamation mark and Markdown image syntax
/// (`Yey!![IMG](url)` -> `Yey! ![IMG](url)`, `Hello![![img](src)](href)` ->
/// `Hello! [![img](src)](href)`) only in prose text, leaving fenced code blocks,
/// inline code spans, inline/display math (`$...$` / `$$...$$`), Markdown
/// link/image destinations and titles `(...)`, reference link definitions,
/// autolinks `<...>`, and non-image `!![...]` sequences intact.
pub(super) fn separate_bang_before_image(markdown: &str) -> Cow<'_, str> {
    if !markdown.contains("!![") && !markdown.contains("![![") {
        return Cow::Borrowed(markdown);
    }

    let mut output = String::with_capacity(markdown.len() + 8);
    let mut fence: Option<(char, usize)> = None;
    let mut in_display_math = false;
    let mut changed = false;
    let last_double_dollar = markdown.rfind("$$");
    let mut line_offset = 0usize;

    for line in markdown.split_inclusive('\n') {
        let current_line_offset = line_offset;
        line_offset += line.len();

        let marker = line.trim_start_matches([' ', '\t', '>']);
        let run = |mark: char| marker.chars().take_while(|&ch| ch == mark).count();
        let opened = ['`', '~']
            .into_iter()
            .map(|mark| (mark, run(mark)))
            .find(|&(_, length)| length >= 3);
        if !in_display_math {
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
        }

        if fence.is_some() {
            output.push_str(line);
            continue;
        }

        let has_candidate = line.contains("!![") || line.contains("![![");
        let has_display_delim = line.contains("$$");
        if !has_candidate && !has_display_delim && !in_display_math {
            output.push_str(line);
            continue;
        }

        let brackets = if has_candidate {
            compute_matching_brackets(line)
        } else {
            Vec::new()
        };
        if has_candidate && !in_display_math && is_link_reference_definition(line, &brackets) {
            output.push_str(line);
            continue;
        }
        let simple_parens = if has_candidate && line.contains('(') && line.contains(')') {
            compute_simple_parens(line)
        } else {
            Vec::new()
        };

        let bytes = line.as_bytes();
        let mut i = 0;
        let mut code_ticks: usize = 0;
        let mut unmatched_ticks_mask: u64 = 0;
        while i < bytes.len() {
            // Display math `$$...$$` (can span multiple lines).
            if code_ticks == 0
                && bytes[i] == b'$'
                && bytes.get(i + 1) == Some(&b'$')
                && !is_escaped(bytes, i)
            {
                if in_display_math {
                    in_display_math = false;
                    output.push_str("$$");
                    i += 2;
                    continue;
                } else if last_double_dollar.is_some_and(|last| last >= current_line_offset + i + 2)
                {
                    in_display_math = true;
                    output.push_str("$$");
                    i += 2;
                    continue;
                }
            }
            if in_display_math {
                let ch = line[i..].chars().next().expect("valid utf-8 boundary");
                output.push(ch);
                i += ch.len_utf8();
                continue;
            }

            // Inline code spans (backticks).
            if bytes[i] == b'`' && (code_ticks > 0 || !is_escaped(bytes, i)) {
                let start = i;
                while i < bytes.len() && bytes[i] == b'`' {
                    i += 1;
                }
                let tick_len = i - start;
                if code_ticks == 0 {
                    let bit = if tick_len < 64 { 1u64 << tick_len } else { 0 };
                    if (unmatched_ticks_mask & bit) == 0 {
                        if has_matching_ticks(&line[i..], tick_len) {
                            code_ticks = tick_len;
                        } else {
                            unmatched_ticks_mask |= bit;
                        }
                    }
                } else if tick_len == code_ticks {
                    code_ticks = 0;
                }
                output.push_str(&line[start..i]);
                continue;
            }
            if code_ticks > 0 {
                let ch = line[i..].chars().next().expect("valid utf-8 boundary");
                output.push(ch);
                i += ch.len_utf8();
                continue;
            }

            // Backslash-escaped character.
            if bytes[i] == b'\\' {
                let end = after_escaped_char(line, i);
                output.push_str(&line[i..end]);
                i = end;
                continue;
            }

            // Inline math `$...$` (currency-safe).
            if bytes[i] == b'$'
                && let Some(end) = inline_math_end(line, i)
            {
                output.push_str(&line[i..end]);
                i = end;
                continue;
            }

            // URI autolink `<https://...>`.
            if bytes[i] == b'<'
                && let Some(end) = autolink_end(line, i)
            {
                output.push_str(&line[i..end]);
                i = end;
                continue;
            }

            // Markdown link or image destination + title `](...)`.
            if bytes[i] == b']'
                && bytes.get(i + 1) == Some(&b'(')
                && !simple_parens.is_empty()
                && let Some(end) = skip_markdown_parens(line, i + 1, &simple_parens)
            {
                output.push_str(&line[i..end]);
                i = end;
                continue;
            }

            // Separate `!` immediately before an actual Markdown image or linked image.
            if bytes[i] == b'!'
                && !simple_parens.is_empty()
                && starts_with_image_or_linked_image(line, i + 1, &brackets, &simple_parens)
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
        assert!(md.contains(r"$$a = b + c \tag{$\star$}$$"), "{md}");
        assert!(md.contains(r"$$E = m c^{2} \tag{1}$$"), "{md}");
        assert!(
            md.contains(r"$$\begin{aligned}x & = & y \\ u & = & v\end{aligned}$$"),
            "{md}"
        );
    }

    #[test]
    fn equation_tag_wraps_math_mode_tokens_only() {
        use super::wrap_math_tag_payload;
        assert_eq!(wrap_math_tag_payload("1"), "1");
        assert_eq!(wrap_math_tag_payload("A.2"), "A.2");
        assert_eq!(wrap_math_tag_payload(r"\star"), r"$\star$");
        assert_eq!(wrap_math_tag_payload(r"A_{1}"), r"$A_{1}$");
        assert_eq!(wrap_math_tag_payload(r"x^{2}"), r"$x^{2}$");
        assert_eq!(wrap_math_tag_payload(r"$\star$"), r"$\star$");

        let html = r#"<main>
            <math display="block"><mtable><mlabeledtr><mtd><mtext>(A.2)</mtext></mtd><mtd><mi>f</mi><mo>=</mo><mn>1</mn></mtd></mlabeledtr></mtable></math>
            <math display="block"><mtable><mlabeledtr><mtd><mtext>(</mtext><msub><mi>A</mi><mn>1</mn></msub><mtext>)</mtext></mtd><mtd><mi>g</mi><mo>=</mo><mn>2</mn></mtd></mlabeledtr></mtable></math>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains(r"$$f = 1 \tag{A.2}$$"), "{md}");
        assert!(md.contains(r"$$g = 2 \tag{$A_{1}$}$$"), "{md}");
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

    #[test]
    fn malformed_nested_mjx_roles_stay_linear_and_never_duplicate_subtrees() {
        // Single-level malformed fraction: `<mjx-den>` nested inside `<mjx-num>`
        // must NOT render `x` twice (`\frac{x}{x}`).
        let single = "<main><mjx-math><mjx-mfrac><mjx-num><mjx-den><mjx-mi>x</mjx-mi></mjx-den></mjx-num></mjx-mfrac></mjx-math></main>";
        let single_doc = extract_html(single, None).unwrap();
        assert!(
            !single_doc.markdown.contains(r"\frac{x}{x}"),
            "{}",
            single_doc.markdown
        );
        assert_eq!(
            single_doc.markdown.matches('x').count(),
            1,
            "{}",
            single_doc.markdown
        );

        // 20-level deep `<mjx-mfrac><mjx-num><mjx-den>` nesting (would expand to
        // 2^20 = >1M copies if roles overlapped) executes fast in O(N) with bounded output.
        let nested_20 = format!(
            "<main><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></main>",
            "<mjx-mfrac><mjx-num><mjx-den>".repeat(20),
            "</mjx-den></mjx-num></mjx-mfrac>".repeat(20),
        );
        let doc_20 = super::super::assert_linear_budget(
            "nested 20 mjx-mfrac",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || extract_html(&nested_20, None).unwrap(),
        );
        assert!(
            doc_20.markdown.len() < 1024,
            "len={}",
            doc_20.markdown.len()
        );
        assert_eq!(
            doc_20.markdown.matches('x').count(),
            1,
            "{}",
            doc_20.markdown
        );

        // 20-level deep nesting where every level also carries a valid sibling `<mjx-den>y</mjx-den>`:
        // `find_mjx_role` stops at `<mjx-num>`, so each level recurses linearly once.
        let nested_20_with_sibling = format!(
            "<main><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></main>",
            "<mjx-mfrac><mjx-num><mjx-den>".repeat(20),
            "</mjx-den></mjx-num><mjx-den><mjx-mi>y</mjx-mi></mjx-den></mjx-mfrac>".repeat(20),
        );
        let doc_20_sib = super::super::assert_linear_budget(
            "nested 20 mjx-mfrac with sibling",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || extract_html(&nested_20_with_sibling, None).unwrap(),
        );
        assert!(
            doc_20_sib.markdown.len() < 1024,
            "len={}",
            doc_20_sib.markdown.len()
        );
        assert_eq!(
            doc_20_sib.markdown.matches('x').count(),
            1,
            "{}",
            doc_20_sib.markdown
        );

        // Adversarial nested `<mjx-mroot>` and `<mjx-munderover>` roles must not duplicate.
        let bad_root = format!(
            "<main><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></main>",
            "<mjx-mroot><mjx-root><mjx-box>".repeat(16),
            "</mjx-box></mjx-root></mjx-mroot>".repeat(16),
        );
        let root_doc = extract_html(&bad_root, None).unwrap();
        assert_eq!(
            root_doc.markdown.matches('x').count(),
            1,
            "{}",
            root_doc.markdown
        );

        let bad_limits = format!(
            "<main><mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math></main>",
            "<mjx-munderover><mjx-over><mjx-under><mjx-base>".repeat(16),
            "</mjx-base></mjx-under></mjx-over></mjx-munderover>".repeat(16),
        );
        let limits_doc = extract_html(&bad_limits, None).unwrap();
        assert_eq!(
            limits_doc.markdown.matches('x').count(),
            1,
            "{}",
            limits_doc.markdown
        );

        // Claude P0 reproducer: `<mjx-munderover><mjx-base><mjx-under><mjx-over>`
        // nested 12 deep (single equation and 8 equations in one document).
        let claude_eq = format!(
            "<mjx-math>{}<mjx-mi>x</mjx-mi>{}</mjx-math>",
            "<mjx-munderover><mjx-base><mjx-under><mjx-over>".repeat(12),
            "</mjx-over></mjx-under></mjx-base></mjx-munderover>".repeat(12),
        );
        let claude_single = super::super::assert_linear_budget(
            "nested 12 mjx-munderover single",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || extract_html(&format!("<main>{claude_eq}</main>"), None).unwrap(),
        );
        assert!(
            claude_single.markdown.len() < 512,
            "len={}",
            claude_single.markdown.len()
        );
        assert_eq!(
            claude_single.markdown.matches('x').count(),
            1,
            "{}",
            claude_single.markdown
        );

        let claude_eight = super::super::assert_linear_budget(
            "nested 12 mjx-munderover x8",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || extract_html(&format!("<main>{}</main>", claude_eq.repeat(8)), None).unwrap(),
        );
        assert!(
            claude_eight.markdown.len() < 1024,
            "len={}",
            claude_eight.markdown.len()
        );
        assert_eq!(
            claude_eight.markdown.matches('x').count(),
            8,
            "{}",
            claude_eight.markdown
        );

        // Node budget exhaustion falls back cleanly to bounded visible text.
        let huge_math = format!(
            "<main><mjx-math>{}</mjx-math></main>",
            "<mjx-mi><mjx-c>a</mjx-c></mjx-mi>".repeat(9_000),
        );
        let huge_doc = extract_html(&huge_math, None).unwrap();
        assert!(huge_doc.markdown.len() <= super::MAX_MATH_OUTPUT_BYTES + 64);
        assert_eq!(huge_doc.warnings.len(), 1);
    }

    #[test]
    fn mathjax_chtml_matrices_inline_sums_and_glyph_fallback_preserve_content() {
        // Real MathJax v3 CHTML 2x2 matrix wrapped in `mjx-mtable > mjx-table > mjx-itable > mjx-mtr`.
        let matrix = r#"<main>
            <mjx-container display="true"><mjx-math display="true"><mjx-mrow>
                <mjx-mi><mjx-c>M</mjx-c></mjx-mi>
                <mjx-mo><mjx-c>=</mjx-c></mjx-mo>
                <mjx-mtable><mjx-table><mjx-itable>
                    <mjx-mtr><mjx-mtd><mjx-mi><mjx-c>a</mjx-c></mjx-mi></mjx-mtd><mjx-mtd><mjx-mi><mjx-c>b</mjx-c></mjx-mi></mjx-mtd></mjx-mtr>
                    <mjx-mtr><mjx-mtd><mjx-mi><mjx-c>c</mjx-c></mjx-mi></mjx-mtd><mjx-mtd><mjx-mi><mjx-c>d</mjx-c></mjx-mi></mjx-mtd></mjx-mtr>
                </mjx-itable></mjx-table></mjx-mtable>
            </mjx-mrow></mjx-math></mjx-container>
        </main>"#;
        let matrix_doc = extract_html(matrix, None).unwrap();
        assert!(
            matrix_doc
                .markdown
                .contains(r"$$M = \begin{aligned}a & b \\ c & d\end{aligned}$$"),
            "{}",
            matrix_doc.markdown
        );

        // Inline sum with `limits="false"` using `<mjx-script>` instead of stacked `<mjx-base>`/`<mjx-under>`/`<mjx-over>`.
        let inline_sum = r#"<main><p>Inline:
            <mjx-container><mjx-math><mjx-mrow>
                <mjx-mi><mjx-c>s</mjx-c></mjx-mi>
                <mjx-mo><mjx-c>=</mjx-c></mjx-mo>
                <mjx-munderover limits="false">
                    <mjx-mo><mjx-c>∑</mjx-c></mjx-mo>
                    <mjx-script>
                        <mjx-mi><mjx-c>𝑛</mjx-c></mjx-mi>
                        <mjx-spacer></mjx-spacer>
                        <mjx-mrow><mjx-mi><mjx-c>𝑖</mjx-c></mjx-mi><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mn><mjx-c>1</mjx-c></mjx-mn></mjx-mrow>
                    </mjx-script>
                </mjx-munderover>
                <mjx-msub><mjx-mi><mjx-c>𝑥</mjx-c></mjx-mi><mjx-script><mjx-mi><mjx-c>𝑖</mjx-c></mjx-mi></mjx-script></mjx-msub>
            </mjx-mrow></mjx-math></mjx-container>
        </p></main>"#;
        let sum_doc = extract_html(inline_sum, None).unwrap();
        assert!(
            sum_doc.markdown.contains(r"$s = \sum_{i = 1}^{n} x_{i}$"),
            "{}",
            sum_doc.markdown
        );

        // Inline `<mjx-munder limits="false">` and `<mjx-mover limits="false">` with `<mjx-script>`.
        let inline_under = r#"<main><p><mjx-container><mjx-math>
            <mjx-munder limits="false"><mjx-mo><mjx-c>∑</mjx-c></mjx-mo><mjx-script><mjx-mi><mjx-c>i</mjx-c></mjx-mi></mjx-script></mjx-munder>
        </mjx-math></mjx-container></p></main>"#;
        let under_doc = extract_html(inline_under, None).unwrap();
        assert!(
            under_doc.markdown.contains(r"$\sum_{i}$"),
            "{}",
            under_doc.markdown
        );

        // Unknown/unstructured `<mjx-mtable>` carrying visible glyphs falls back to text instead of dropping glyphs.
        let exotic_table = r#"<main><mjx-container display="true"><mjx-math display="true"><mjx-mi><mjx-c>M</mjx-c></mjx-mi><mjx-mo><mjx-c>=</mjx-c></mjx-mo><mjx-mtable><mjx-custom><mjx-c class="mjx-c37"></mjx-c></mjx-custom></mjx-mtable></mjx-math></mjx-container></main>"#;
        let exotic_doc = extract_html(exotic_table, None).unwrap();
        assert!(exotic_doc.markdown.contains('7'), "{}", exotic_doc.markdown);
        assert!(exotic_doc.markdown.contains('M'), "{}", exotic_doc.markdown);
    }

    #[test]
    fn valid_math_with_literal_commands_and_external_inequalities_stays_math() {
        // Inequalities or brackets OUTSIDE literal command arguments must stay math!
        assert_eq!(
            format_math_markdown(r"\operatorname{Var}(S)=\sum_{i<j} a_{ij}", false),
            r"$\operatorname{Var}(S)=\sum_{i\lt j} a_{ij}$"
        );
        assert_eq!(
            format_math_markdown(r"\text{for } x<y", false),
            r"$\text{for } x\lt y$"
        );
        assert_eq!(
            format_math_markdown(r"\text{mean } E[X](t)", false),
            r"$\text{mean } E[X] (t)$"
        );
        // Tag or Markdown link syntax INSIDE literal command arguments still falls back to code spans.
        assert_eq!(
            format_math_markdown(r"\texttt{<div>}", false),
            r"` \texttt{<div>} `"
        );
        assert_eq!(
            format_math_markdown(r"\text{click [a](https://evil.test)}", false),
            r"` \text{click [a](https://evil.test)} `"
        );
        assert_eq!(
            format_math_markdown(r"\verb|<div>|", false),
            r"` \verb|<div>| `"
        );
        assert_eq!(
            format_math_markdown(r"\href{https://example.test}{<script>}", false),
            r"` \href{https://example.test}{<script>} `"
        );
    }

    #[test]
    fn separate_bang_preserves_urls_math_and_non_images_while_spacing_real_images() {
        // Direct unit checks on Markdown strings.
        assert_eq!(
            separate_bang_before_image("xx [test](https://example.test/q?expr=!![x])"),
            "xx [test](https://example.test/q?expr=!![x])"
        );
        assert_eq!(
            separate_bang_before_image("xx [test](https://example.test/q?expr=!![a](b))"),
            "xx [test](https://example.test/q?expr=!![a](b))"
        );
        assert_eq!(
            separate_bang_before_image("$n!![m]$ and $n!![m](k)$"),
            "$n!![m]$ and $n!![m](k)$"
        );
        assert_eq!(
            separate_bang_before_image("$$\nn!![m](k)\n$$"),
            "$$\nn!![m](k)\n$$"
        );
        assert_eq!(
            separate_bang_before_image("Wow!![not-an-image]"),
            "Wow!![not-an-image]"
        );
        assert_eq!(
            separate_bang_before_image("It costs $5 and Yey!![IMG](u) costs $10"),
            "It costs $5 and Yey! ![IMG](u) costs $10"
        );
        assert_eq!(
            separate_bang_before_image("It costs $5, Yey!![IMG](u), and $n!![m](k)$"),
            "It costs $5, Yey! ![IMG](u), and $n!![m](k)$"
        );

        // End-to-end HTML extraction with links, TeX math, currency, and real images on one page.
        let html = r#"<main>
            <p>xx <a href="/q?expr=!![x]">test</a></p>
            <p>yy <a href="/q?expr=!![a](b)">test2</a></p>
            <p>Inline <math><annotation encoding="text/tex">n!![m]</annotation></math></p>
            <p>Inline2 <math><annotation encoding="text/tex">n!![m](k)</annotation></math></p>
            <p><math display="block"><annotation encoding="text/tex">n!![m](k)</annotation></math></p>
            <p>Yey!<img src="https://example.test/img.png" alt="IMG"></p>
            <p>It costs $5 and Yey!<img src="https://example.test/img2.png" alt="IMG2"> costs $10</p>
        </main>"#;
        let doc = extract_html(html, Some("https://example.test/page")).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("https://example.test/q?expr=!![x]"), "{md}");
        assert!(
            md.contains(r"https://example.test/q?expr=!![a]\(b\)"),
            "{md}"
        );
        assert!(md.contains("$n!![m]$"), "{md}");
        assert!(md.contains("$n!![m] (k)$"), "{md}");
        assert!(md.contains("$$n!![m] (k)$$"), "{md}");
        assert!(!md.contains("! ![m]"), "{md}");
        assert!(!md.contains("! ![x]"), "{md}");
        assert!(!md.contains("! ![a]"), "{md}");
        assert!(
            md.contains("Yey! ![IMG](https://example.test/img.png)"),
            "{md}"
        );
        assert!(
            md.contains("It costs $5 and Yey! ![IMG2](https://example.test/img2.png) costs $10"),
            "{md}"
        );

        // Adversarial repeated `!![` without closing delimiters runs in linear time.
        let adversarial = format!("{}end", "!![(".repeat(5_000));
        let separated = super::super::assert_linear_budget(
            "adversarial repeated !!([",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || separate_bang_before_image(&adversarial),
        );
        assert_eq!(separated, adversarial);
    }

    #[test]
    fn multi_cell_single_row_mlabeledtr_wraps_cells_in_aligned_before_tag() {
        let html = r#"<main>
            <math display="block"><mtable><mlabeledtr>
                <mtd>(1)</mtd><mtd><mi>x</mi></mtd><mtd><mi>y</mi></mtd>
            </mlabeledtr></mtable></math>
            <math display="block"><mtable><mlabeledtr>
                <mtd>(2)</mtd><mtd><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></mtd>
            </mlabeledtr></mtable></math>
            <math display="block"><mtable>
                <mlabeledtr><mtd><mtext>(3)</mtext></mtd><mtd><mi>a</mi></mtd><mtd><mo>=</mo><mi>b</mi></mtd></mlabeledtr>
                <mlabeledtr><mtd><mtext>(4)</mtext></mtd><mtd><mi>c</mi></mtd><mtd><mo>=</mo><mi>d</mi></mtd></mlabeledtr>
            </mtable></math>
            <p>Inline labeled: <math><mtable><mlabeledtr><mtd><mtext>(6)</mtext></mtd><mtd><mi>p</mi><mo>=</mo><mi>q</mi></mtd></mlabeledtr></mtable></math></p>
            <mjx-container display="true"><mjx-math display="true"><mjx-mtable><mjx-table><mjx-itable><mjx-mlabeledtr>
                <mjx-mtd><mjx-mtext>(5)</mjx-mtext></mjx-mtd>
                <mjx-mtd><mjx-mi><mjx-c>u</mjx-c></mjx-mi></mjx-mtd>
                <mjx-mtd><mjx-mi><mjx-c>v</mjx-c></mjx-mi></mjx-mtd>
            </mjx-mlabeledtr></mjx-itable></mjx-table></mjx-mtable></mjx-math></mjx-container>
        </main>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        // Single-row display multi-cell wraps in `\begin{aligned}...\end{aligned}` before `\tag{...}`.
        assert!(
            md.contains(r"$$\begin{aligned}x & y\end{aligned} \tag{1}$$"),
            "{md}"
        );
        // Single-row display single-cell keeps direct `\tag{...}`.
        assert!(md.contains(r"$$E = m c^{2} \tag{2}$$"), "{md}");
        // Multi-row `<mlabeledtr>` inside `\begin{aligned}` keeps `\text{(3)} &` (no multiple `\tag` rejected by KaTeX).
        assert!(
            md.contains(
                r"$$\begin{aligned}\text{(3)} & a & = b \\ \text{(4)} & c & = d\end{aligned}$$"
            ),
            "{md}"
        );
        assert!(!md.contains(r"\tag{3}"), "{md}");
        assert!(!md.contains(r"\tag{4}"), "{md}");
        // Inline `$...$` never emits `\tag{...}` (rejected by KaTeX in inline mode).
        assert!(
            md.contains(r"$\begin{aligned}\text{(6)} & p = q\end{aligned}$"),
            "{md}"
        );
        assert!(!md.contains(r"\tag{6}"), "{md}");
        // CHTML single-row display multi-cell wrapped inside `mjx-table > mjx-itable`.
        assert!(
            md.contains(r"$$\begin{aligned}u & v\end{aligned} \tag{5}$$"),
            "{md}"
        );
    }

    #[test]
    fn link_and_image_titles_and_alt_preserve_commonmark_boundaries_without_raw_html() {
        let html = r#"<main>
            <p><a href="/x" title="&#92;&quot;) [extra](https://evil.example/link) rest">example</a></p>
            <p><img src="/p.png" alt="pic" title="&#92;&quot;) [extra](https://evil.example/img) rest"></p>
            <p><img src="/xss1.png" alt='<img src=x onerror=alert(1) a="'> quoted" > more</p>
            <p><img src="/xss2.png" alt="<img src=x onerror=alert(1) a='"> quoted' > more</p>
        </main>"#;
        let doc = extract_html(html, Some("https://example.test/")).unwrap();
        let mut links = Vec::new();
        let mut images = Vec::new();
        let mut raw_html = Vec::new();
        for event in pulldown_cmark::Parser::new(&doc.markdown) {
            match event {
                pulldown_cmark::Event::Start(pulldown_cmark::Tag::Link {
                    dest_url, title, ..
                }) => links.push((dest_url.into_string(), title.into_string())),
                pulldown_cmark::Event::Start(pulldown_cmark::Tag::Image {
                    dest_url,
                    title,
                    ..
                }) => images.push((dest_url.into_string(), title.into_string())),
                pulldown_cmark::Event::Html(h) | pulldown_cmark::Event::InlineHtml(h) => {
                    raw_html.push(h.into_string());
                }
                _ => {}
            }
        }
        assert!(
            raw_html.is_empty(),
            "unexpected raw HTML {raw_html:?} in:\n{}",
            doc.markdown
        );
        assert_eq!(
            links,
            vec![(
                "https://example.test/x".to_owned(),
                r#"\") [extra](https://evil.example/link) rest"#.to_owned(),
            )],
            "{}",
            doc.markdown
        );
        assert_eq!(
            images,
            vec![
                (
                    "https://example.test/p.png".to_owned(),
                    r#"\") [extra](https://evil.example/img) rest"#.to_owned(),
                ),
                ("https://example.test/xss1.png".to_owned(), String::new()),
                ("https://example.test/xss2.png".to_owned(), String::new()),
            ],
            "{}",
            doc.markdown
        );
    }
}
