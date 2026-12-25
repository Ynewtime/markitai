//! WordprocessingML numbering: `numId -> w:num` (with level overrides) `->
//! abstractNum` (with `numStyleLink` indirection) `-> level`, plus the
//! document-order counters that produce each paragraph's effective number.

use super::numerals::Numeral;
use crate::error::ConvertError;
use crate::package::limits;
use crate::package::xml::{Element, ns};
use crate::shared::list::MarkerKind;
use crate::shared::numbering::{NumberPattern, NumberText, composite_label, parse_percent_pattern};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub const LEVELS: usize = 9;

#[derive(Debug, Clone)]
pub struct LevelDef {
    /// `None` = suppressed numbering (`numFmt` of `none`).
    pub marker: Option<MarkerKind>,
    /// markitai: the CJK or enclosed-digit numeral system of the level, for
    /// formats the marker kind (decimal, letters, roman) cannot write.
    pub numeral: Option<Numeral>,
    pub start: u64,
    /// `w:lvlRestart`: `None` = restart when any shallower level appears,
    /// `Some(0)` = never restart, `Some(n)` = restart when a level with
    /// `ilvl < n` appears.
    pub restart: Option<u32>,
    /// `w:lvlText` (with `w:isLgl`) as the shared pattern IR.
    /// markitai: shared via `Rc` so `startOverride` clones stay O(1) without
    /// duplicating large `lvlText` patterns.
    pub pattern: Rc<NumberPattern>,
    /// markitai: the level's own indent (`w:pPr/w:ind`), which a paragraph
    /// numbered at it takes over its style's: where its lines start and
    /// the first line's offset from that, in twips.
    pub left: Option<i32>,
    pub first_line: Option<i32>,
    /// markitai: when a bullet level's `w:lvlText` is a ballot box (`☐`, `☑`,
    /// `☒`, including legacy Symbol/Wingdings glyphs), its task-list state.
    pub checkbox: Option<bool>,
}

impl Default for LevelDef {
    fn default() -> Self {
        LevelDef {
            marker: Some(MarkerKind::Bullet),
            numeral: None,
            start: 1,
            restart: None,
            pattern: Rc::new(NumberPattern::default()),
            left: None,
            first_line: None,
            checkbox: None,
        }
    }
}

#[derive(Debug, Clone)]
struct AbstractNum<'a> {
    levels: Rc<[Rc<LevelDef>; LEVELS]>,
    /// Paragraph style each level binds to via `w:lvl > w:pStyle`.
    pstyles: Rc<[Option<Rc<str>>; LEVELS]>,
    num_style_link: Option<&'a str>,
}

/// markitai: share immutable abstract definitions via `Rc` with copy-on-write
/// `lvlOverride` mutations so thousands of `w:num` instances referencing the
/// same `abstractNum` cost O(1) memory per instance instead of cloning style
/// strings and level arrays.
#[derive(Debug, Clone)]
pub struct Instance {
    pub levels: Rc<[Rc<LevelDef>; LEVELS]>,
    pstyles: Rc<[Option<Rc<str>>; LEVELS]>,
}

impl Instance {
    /// The level bound to a paragraph style through the abstract levels'
    /// `w:pStyle` references.
    pub fn style_level(&self, style_id: &str) -> Option<usize> {
        self.pstyles.iter().position(|p| p.as_deref() == Some(style_id))
    }
}

#[derive(Debug, Default)]
pub struct Numbering {
    instances: HashMap<u64, Instance>,
}

impl Numbering {
    pub fn instance(&self, num_id: u64) -> Option<&Instance> {
        self.instances.get(&num_id)
    }
}

/// `style_num_id` maps a numbering style id to the `numId` its own `numPr`
/// references (the `numStyleLink`/`styleLink` indirection contract).
pub fn parse(
    root: &Element,
    style_num_id: &impl Fn(&str) -> Option<u64>,
) -> Result<Numbering, ConvertError> {
    let default_level = Rc::new(LevelDef::default());
    let mut abstracts: HashMap<&str, AbstractNum<'_>> = HashMap::new();
    for abs in root.find_all(ns::W, "abstractNum") {
        let Some(id) = abs.attr(ns::W, "abstractNumId") else {
            continue;
        };
        let mut levels: [Rc<LevelDef>; LEVELS] = std::array::from_fn(|_| Rc::clone(&default_level));
        let mut pstyles: [Option<Rc<str>>; LEVELS] = Default::default();
        for lvl in abs.find_all(ns::W, "lvl") {
            let ilvl: usize = lvl.attr(ns::W, "ilvl").and_then(|v| v.parse().ok()).unwrap_or(0);
            if ilvl < LEVELS {
                levels[ilvl] = Rc::new(parse_level(lvl));
                pstyles[ilvl] = level_pstyle(lvl);
            }
        }
        let num_style_link = abs.find(ns::W, "numStyleLink").and_then(|e| e.attr(ns::W, "val"));
        abstracts.insert(
            id,
            AbstractNum { levels: Rc::new(levels), pstyles: Rc::new(pstyles), num_style_link },
        );
    }

    // First pass: direct abstract references per numId.
    let mut direct: HashMap<u64, (&str, &Element)> = HashMap::new();
    for num in root.find_all(ns::W, "num") {
        let (Some(num_id), Some(abs_id)) = (
            num.attr(ns::W, "numId").and_then(|v| v.parse::<u64>().ok()),
            num.find(ns::W, "abstractNumId").and_then(|e| e.attr(ns::W, "val")),
        ) else {
            continue;
        };
        direct.insert(num_id, (abs_id, num));
    }

    // markitai: memoize resolved `numStyleLink` chains across all instances so
    // an acyclic chain of N abstracts resolves in O(N) total work instead of O(N^3).
    let mut resolved_abstracts: HashMap<&str, Option<&str>> =
        HashMap::with_capacity(abstracts.len());
    let mut numbering = Numbering::default();
    let mut allocated_bytes: u64 = 0;
    for (&num_id, &(abs_id, num_elem)) in &direct {
        let Some(target_abs_id) =
            resolve_abstract(abs_id, &abstracts, &direct, style_num_id, &mut resolved_abstracts)?
        else {
            log::warn!("numbering instance {num_id} references unknown abstract {abs_id:?}");
            continue;
        };
        let Some(abs) = abstracts.get(target_abs_id) else {
            log::warn!("numbering instance {num_id} references unknown abstract {abs_id:?}");
            continue;
        };
        let mut levels = Rc::clone(&abs.levels);
        let mut pstyles = Rc::clone(&abs.pstyles);
        let mut cloned_levels = false;
        let mut cloned_pstyles = false;
        for over in num_elem.find_all(ns::W, "lvlOverride") {
            let ilvl: usize = over.attr(ns::W, "ilvl").and_then(|v| v.parse().ok()).unwrap_or(0);
            if ilvl >= LEVELS {
                continue;
            }
            // A nested w:lvl replaces the level wholesale; startOverride is
            // applied last so it survives the replacement.
            if let Some(lvl) = over.find(ns::W, "lvl") {
                if !cloned_levels {
                    charge_numbering_bytes(
                        &mut allocated_bytes,
                        std::mem::size_of::<[Rc<LevelDef>; LEVELS]>(),
                    )?;
                    cloned_levels = true;
                }
                if !cloned_pstyles {
                    charge_numbering_bytes(
                        &mut allocated_bytes,
                        std::mem::size_of::<[Option<Rc<str>>; LEVELS]>(),
                    )?;
                    cloned_pstyles = true;
                }
                let parsed = parse_level(lvl);
                let pstyle = level_pstyle(lvl);
                charge_numbering_bytes(
                    &mut allocated_bytes,
                    std::mem::size_of::<LevelDef>() + pstyle.as_deref().map_or(0, str::len),
                )?;
                Rc::make_mut(&mut levels)[ilvl] = Rc::new(parsed);
                Rc::make_mut(&mut pstyles)[ilvl] = pstyle;
            }
            if let Some(start) = over
                .find(ns::W, "startOverride")
                .and_then(|e| e.attr(ns::W, "val"))
                .and_then(parse_start)
            {
                if !cloned_levels {
                    charge_numbering_bytes(
                        &mut allocated_bytes,
                        std::mem::size_of::<[Rc<LevelDef>; LEVELS]>(),
                    )?;
                    cloned_levels = true;
                }
                charge_numbering_bytes(&mut allocated_bytes, std::mem::size_of::<LevelDef>())?;
                let mut overridden = levels[ilvl].as_ref().clone();
                overridden.start = start;
                Rc::make_mut(&mut levels)[ilvl] = Rc::new(overridden);
            }
        }
        numbering.instances.insert(num_id, Instance { levels, pstyles });
    }
    Ok(numbering)
}

fn charge_numbering_bytes(budget: &mut u64, bytes: usize) -> Result<(), ConvertError> {
    *budget = budget.saturating_add(bytes as u64);
    if *budget > limits::MAX_EXPANSION_TEXT_BYTES {
        return Err(ConvertError::ResourceLimit {
            limit: "max_expansion_text_bytes",
            detail: format!(
                "DOCX numbering overrides exceed {} bytes",
                limits::MAX_EXPANSION_TEXT_BYTES
            ),
        });
    }
    Ok(())
}

/// Resolve an abstract definition, following `numStyleLink` indirection:
/// abstract -> numbering style -> that style's `numId` -> its abstract.
/// markitai: memoizes every node visited along acyclic paths and uses a
/// hash-based visiting set for cycle breaking so resolution across all
/// instances runs in O(N) time with zero String allocations.
fn resolve_abstract<'a>(
    abs_id: &'a str,
    abstracts: &HashMap<&'a str, AbstractNum<'a>>,
    direct: &HashMap<u64, (&'a str, &'a Element)>,
    style_num_id: &impl Fn(&str) -> Option<u64>,
    resolved: &mut HashMap<&'a str, Option<&'a str>>,
) -> Result<Option<&'a str>, ConvertError> {
    if let Some(&cached) = resolved.get(abs_id) {
        return Ok(cached);
    }
    let mut visiting: HashSet<&'a str> = HashSet::new();
    let mut path: Vec<&'a str> = Vec::new();
    let mut current = abs_id;
    let outcome = loop {
        if let Some(&cached) = resolved.get(current) {
            break cached;
        }
        if !visiting.insert(current) {
            return Err(ConvertError::malformed(format!(
                "numbering indirection cycle at abstract {current:?}"
            )));
        }
        path.push(current);
        let Some(abs) = abstracts.get(current) else {
            break None;
        };
        let Some(style_id) = abs.num_style_link else {
            break Some(current);
        };
        let linked = style_num_id(style_id)
            .and_then(|num_id| direct.get(&num_id))
            .map(|&(next_abs, _)| next_abs);
        match linked {
            Some(next) => current = next,
            None => break Some(current),
        }
    };
    for node in path {
        resolved.insert(node, outcome);
    }
    Ok(outcome)
}

/// The paragraph style a `w:lvl` binds to (`w:pStyle`).
fn level_pstyle(lvl: &Element) -> Option<Rc<str>> {
    lvl.find(ns::W, "pStyle").and_then(|e| e.attr(ns::W, "val")).map(Rc::<str>::from)
}

/// `ST_DecimalNumber` is `xsd:int`; values are clamped to the non-negative
/// range so untrusted starting values can never overflow counters.
fn parse_start(v: &str) -> Option<u64> {
    v.parse::<i64>().ok().map(|n| n.clamp(0, i32::MAX as i64) as u64)
}

fn parse_level(lvl: &Element) -> LevelDef {
    let fmt = lvl.find(ns::W, "numFmt").and_then(|e| e.attr(ns::W, "val")).unwrap_or("bullet");
    // markitai: a bullet whose text is only spaces (and no picture) shows
    // nothing, as `none` does: pandoc numbers an item's later paragraphs
    // so, which upstream read as items of their own.
    let blank_bullet = fmt == "bullet"
        && lvl.find(ns::W, "lvlPicBulletId").is_none()
        && lvl
            .find(ns::W, "lvlText")
            .and_then(|e| e.attr(ns::W, "val"))
            .is_some_and(|text| text.trim().is_empty());
    let marker = match fmt {
        "none" => None,
        "bullet" if blank_bullet => None,
        "bullet" => Some(MarkerKind::Bullet),
        "lowerLetter" => Some(MarkerKind::LowerAlpha),
        "upperLetter" => Some(MarkerKind::UpperAlpha),
        "lowerRoman" => Some(MarkerKind::LowerRoman),
        "upperRoman" => Some(MarkerKind::UpperRoman),
        _ => Some(MarkerKind::Decimal),
    };
    let numeral = if marker.is_some() { Numeral::from_format(fmt) } else { None };
    let start = lvl
        .find(ns::W, "start")
        .and_then(|e| e.attr(ns::W, "val"))
        .and_then(parse_start)
        .unwrap_or(1);
    let restart = lvl
        .find(ns::W, "lvlRestart")
        .and_then(|e| e.attr(ns::W, "val"))
        .and_then(|v| v.parse().ok());
    // The number text pattern applies to ordered levels; bullet lvlText is
    // the glyph itself, not a pattern.
    let text = match marker {
        Some(m) if m.ordered() => lvl
            .find(ns::W, "lvlText")
            .and_then(|e| e.attr(ns::W, "val"))
            .map(parse_percent_pattern)
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let legal = crate::formats::docx::styles::on_off(lvl, "isLgl") == Some(true);
    let ind = lvl.find(ns::W, "pPr").and_then(|ppr| ppr.find(ns::W, "ind"));
    let (left, first_line) = match ind {
        Some(ind) => (super::content::ind_left(ind), super::content::ind_first_line(ind)),
        None => (None, None),
    };
    let checkbox = if marker == Some(MarkerKind::Bullet) {
        lvl.find(ns::W, "lvlText")
            .and_then(|e| e.attr(ns::W, "val"))
            .and_then(|text| bullet_checkbox(lvl, text))
    } else {
        None
    };
    LevelDef {
        marker,
        numeral,
        start,
        restart,
        pattern: Rc::new(NumberPattern { text, legal }),
        left,
        first_line,
        checkbox,
    }
}

/// markitai: a bullet `lvlText` whose glyph is a ballot box (`☐`, `☑`, `☒`,
/// including Wingdings/Symbol font glyphs) marks a task-list item.
fn bullet_checkbox(lvl: &Element, text: &str) -> Option<bool> {
    let decoded = lvl
        .find(ns::W, "rPr")
        .and_then(super::styles::run_font)
        .filter(|font| super::symbols::is_symbol_font(font))
        .map(|font| super::symbols::symbol_text(font, text));
    let shown = decoded.as_deref().unwrap_or(text).trim();
    let mut chars = shown.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    match ch {
        '☐' => Some(false),
        '☑' | '☒' => Some(true),
        _ => None,
    }
}

/// markitai: the number text of a level that counts in a CJK or enclosed-digit
/// numeral system, or that shows the number of a level which does. `None`
/// for every other level, whose text the shared pattern renders.
fn numeral_label(
    instance: &Instance,
    def: &LevelDef,
    ilvl: usize,
    value: u64,
    level_value: &impl Fn(usize) -> u64,
) -> Option<String> {
    let referenced = |l: usize| instance.levels[l.min(LEVELS - 1)].numeral;
    let uses_numeral = def.numeral.is_some()
        || (!def.pattern.legal
            && def.pattern.text.iter().any(
                |piece| matches!(piece, NumberText::Level(l) if referenced(usize::from(*l)).is_some()),
            ));
    if !uses_numeral {
        return None;
    }
    if def.pattern.text.is_empty() {
        return def.numeral.map(|numeral| format!("{}.", numeral.ordinal(value)));
    }
    let mut label = String::new();
    for piece in &def.pattern.text {
        match piece {
            NumberText::Literal(text) => label.push_str(text),
            NumberText::Level(l) => {
                let l = usize::from(*l);
                let number = if l == ilvl { value } else { level_value(l) };
                let level = &instance.levels[l.min(LEVELS - 1)];
                // Legal numbering writes every level in Arabic digits.
                match (def.pattern.legal, level.numeral, level.marker) {
                    (false, Some(numeral), _) => label.push_str(&numeral.ordinal(number)),
                    (false, None, Some(marker)) => label.push_str(&marker.ordinal(number)),
                    _ => label.push_str(&number.to_string()),
                }
            }
        }
    }
    Some(label)
}

/// Document-order numbering state: one counter array per instance, shared
/// across interruptions so continuation works, with `lvlRestart` semantics.
#[derive(Default)]
pub struct Counters {
    state: HashMap<u64, InstanceState>,
}

#[derive(Default)]
struct InstanceState {
    value: [u64; LEVELS],
    initialized: [bool; LEVELS],
    restart_pending: [bool; LEVELS],
}

impl Counters {
    /// Advance the counter for a paragraph at (`num_id`, `ilvl`) and return
    /// its effective number plus, when the level's number text is not
    /// reproducible from the marker kind alone, the composite label.
    pub fn next(&mut self, num_id: u64, ilvl: usize, instance: &Instance) -> (u64, Option<String>) {
        let ilvl = ilvl.min(LEVELS - 1);
        let state = self.state.entry(num_id).or_default();
        let def = &instance.levels[ilvl];
        if !state.initialized[ilvl] || state.restart_pending[ilvl] {
            state.value[ilvl] = def.start;
            state.initialized[ilvl] = true;
            state.restart_pending[ilvl] = false;
        } else {
            state.value[ilvl] = state.value[ilvl].saturating_add(1);
        }
        // Using level `ilvl` schedules restarts for deeper levels according
        // to their lvlRestart settings.
        for (deeper, level_def) in instance.levels.iter().enumerate().skip(ilvl + 1) {
            let triggered = match level_def.restart {
                None => true,
                Some(0) => false,
                Some(n) => (ilvl as u32) < n,
            };
            if triggered {
                state.restart_pending[deeper] = true;
            }
        }
        let value = state.value[ilvl];
        let level_value = |l: usize| {
            let l = l.min(LEVELS - 1);
            if state.initialized[l] && !state.restart_pending[l] {
                state.value[l]
            } else {
                instance.levels[l].start
            }
        };
        let label = def.marker.and_then(|marker| {
            numeral_label(instance, def, ilvl, value, &level_value).or_else(|| {
                composite_label(
                    &def.pattern,
                    marker,
                    value,
                    |l| instance.levels[l.min(LEVELS - 1)].marker.unwrap_or(MarkerKind::Decimal),
                    level_value,
                )
            })
        });
        (value, label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::xml::parse_xml;
    use std::rc::Rc;

    const W: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;

    #[test]
    fn thousands_of_num_instances_share_abstract_definitions_without_cloning_strings() {
        // P0-4 regression: 10,000 w:num instances referencing one abstractNum
        // with a 64 KiB w:pStyle and 64 KiB w:lvlText must share Rc storage in
        // O(1) per instance instead of cloning into >4 GiB.
        let huge_style = "S".repeat(65_536);
        let huge_text = format!("%1.{}", "x".repeat(65_500));
        let mut xml = format!(
            r#"<w:numbering {W}>
            <w:abstractNum w:abstractNumId="0">
              <w:lvl w:ilvl="0">
                <w:start w:val="1"/>
                <w:numFmt w:val="decimal"/>
                <w:pStyle w:val="{huge_style}"/>
                <w:lvlText w:val="{huge_text}"/>
              </w:lvl>
            </w:abstractNum>"#
        );
        const INSTANCES: u64 = 10_000;
        for id in 1..=INSTANCES {
            if id == INSTANCES {
                // One instance with a startOverride still shares the huge
                // NumberPattern and pstyles via Rc without duplicating strings.
                xml.push_str(&format!(
                    r#"<w:num w:numId="{id}"><w:abstractNumId w:val="0"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="7"/></w:lvlOverride></w:num>"#
                ));
            } else {
                xml.push_str(&format!(
                    r#"<w:num w:numId="{id}"><w:abstractNumId w:val="0"/></w:num>"#
                ));
            }
        }
        xml.push_str("</w:numbering>");

        let tree = parse_xml(xml.as_bytes()).unwrap();
        let root = tree.find(ns::W, "numbering").unwrap();
        let numbering = parse(root, &|_| None).unwrap();

        let first = numbering.instance(1).unwrap();
        let second = numbering.instance(2).unwrap();
        let last_plain = numbering.instance(INSTANCES - 1).unwrap();
        let overridden = numbering.instance(INSTANCES).unwrap();

        // Plain instances share exact Rc pointers for levels and pstyles.
        assert!(Rc::ptr_eq(&first.levels, &second.levels));
        assert!(Rc::ptr_eq(&first.levels, &last_plain.levels));
        assert!(Rc::ptr_eq(&first.pstyles, &last_plain.pstyles));
        assert_eq!(first.style_level(&huge_style), Some(0));

        // startOverride changes start to 7 while still sharing pstyles and
        // the huge NumberPattern Rc without cloning the 64 KiB strings.
        assert_eq!(overridden.levels[0].start, 7);
        assert_eq!(first.levels[0].start, 1);
        assert!(Rc::ptr_eq(&first.pstyles, &overridden.pstyles));
        assert!(Rc::ptr_eq(&first.levels[0].pattern, &overridden.levels[0].pattern));
    }

    #[test]
    fn long_num_style_link_chain_resolves_linearly_and_detects_cycles() {
        // P1-6 regression: an acyclic numStyleLink chain of 2,000 abstracts +
        // 2,000 w:num instances must resolve in O(N) via memoization (not O(N^3)).
        const CHAIN: usize = 2_000;
        let mut xml = format!(r#"<w:numbering {W}>"#);
        for i in 0..CHAIN {
            if i + 1 < CHAIN {
                xml.push_str(&format!(
                    r#"<w:abstractNum w:abstractNumId="{i}"><w:numStyleLink w:val="Style{next}"/></w:abstractNum>"#,
                    next = i + 1
                ));
            } else {
                xml.push_str(&format!(
                    r#"<w:abstractNum w:abstractNumId="{i}"><w:lvl w:ilvl="0"><w:numFmt w:val="upperRoman"/><w:start w:val="42"/><w:pStyle w:val="TerminalStyle"/></w:lvl></w:abstractNum>"#
                ));
            }
        }
        for i in 0..CHAIN {
            let num_id = (i + 1) as u64;
            xml.push_str(&format!(
                r#"<w:num w:numId="{num_id}"><w:abstractNumId w:val="{i}"/></w:num>"#
            ));
        }
        xml.push_str("</w:numbering>");

        let tree = parse_xml(xml.as_bytes()).unwrap();
        let root = tree.find(ns::W, "numbering").unwrap();
        let numbering = parse(root, &|style_id| {
            style_id.strip_prefix("Style").and_then(|s| s.parse::<u64>().ok()).map(|i| i + 1)
        })
        .unwrap();

        let head = numbering.instance(1).unwrap();
        let tail = numbering.instance(CHAIN as u64).unwrap();
        assert_eq!(head.levels[0].marker, Some(MarkerKind::UpperRoman));
        assert_eq!(head.levels[0].start, 42);
        assert_eq!(head.style_level("TerminalStyle"), Some(0));
        assert!(Rc::ptr_eq(&head.levels, &tail.levels));

        // Self-cycle and 2-node cycle still return malformed error cleanly.
        let cyclic_xml = format!(
            r#"<w:numbering {W}>
              <w:abstractNum w:abstractNumId="0"><w:numStyleLink w:val="S1"/></w:abstractNum>
              <w:abstractNum w:abstractNumId="1"><w:numStyleLink w:val="S0"/></w:abstractNum>
              <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
              <w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
            </w:numbering>"#
        );
        let cyclic_tree = parse_xml(cyclic_xml.as_bytes()).unwrap();
        let cyclic_root = cyclic_tree.find(ns::W, "numbering").unwrap();
        let err = parse(cyclic_root, &|style_id| match style_id {
            "S0" => Some(1),
            "S1" => Some(2),
            _ => None,
        })
        .unwrap_err();
        assert!(matches!(err, ConvertError::Malformed { .. }), "{err:?}");
    }
}
