//! WordprocessingML numbering: `numId -> w:num` (with level overrides) `->
//! abstractNum` (with `numStyleLink` indirection) `-> level`, plus the
//! document-order counters that produce each paragraph's effective number.

use super::numerals::Numeral;
use crate::error::ConvertError;
use crate::package::xml::{Element, ns};
use crate::shared::list::MarkerKind;
use crate::shared::numbering::{NumberPattern, NumberText, composite_label, parse_percent_pattern};
use std::collections::HashMap;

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
    pub pattern: NumberPattern,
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
            pattern: NumberPattern::default(),
            left: None,
            first_line: None,
            checkbox: None,
        }
    }
}

#[derive(Debug, Clone)]
struct AbstractNum {
    levels: [LevelDef; LEVELS],
    /// Paragraph style each level binds to via `w:lvl > w:pStyle`.
    pstyles: [Option<String>; LEVELS],
    num_style_link: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Instance {
    pub levels: [LevelDef; LEVELS],
    pstyles: [Option<String>; LEVELS],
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
    let mut abstracts: HashMap<&str, AbstractNum> = HashMap::new();
    for abs in root.find_all(ns::W, "abstractNum") {
        let Some(id) = abs.attr(ns::W, "abstractNumId") else {
            continue;
        };
        let mut levels: [LevelDef; LEVELS] = std::array::from_fn(|_| LevelDef::default());
        let mut pstyles: [Option<String>; LEVELS] = Default::default();
        for lvl in abs.find_all(ns::W, "lvl") {
            let ilvl: usize = lvl.attr(ns::W, "ilvl").and_then(|v| v.parse().ok()).unwrap_or(0);
            if ilvl < LEVELS {
                levels[ilvl] = parse_level(lvl);
                pstyles[ilvl] = level_pstyle(lvl);
            }
        }
        let num_style_link =
            abs.find(ns::W, "numStyleLink").and_then(|e| e.attr(ns::W, "val")).map(str::to_string);
        abstracts.insert(id, AbstractNum { levels, pstyles, num_style_link });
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

    let mut numbering = Numbering::default();
    for (&num_id, &(abs_id, num_elem)) in &direct {
        let Some(abs) = resolve_abstract(abs_id, &abstracts, &direct, style_num_id)? else {
            log::warn!("numbering instance {num_id} references unknown abstract {abs_id:?}");
            continue;
        };
        let mut levels = abs.levels.clone();
        let mut pstyles = abs.pstyles.clone();
        for over in num_elem.find_all(ns::W, "lvlOverride") {
            let ilvl: usize = over.attr(ns::W, "ilvl").and_then(|v| v.parse().ok()).unwrap_or(0);
            if ilvl >= LEVELS {
                continue;
            }
            // A nested w:lvl replaces the level wholesale; startOverride is
            // applied last so it survives the replacement.
            if let Some(lvl) = over.find(ns::W, "lvl") {
                levels[ilvl] = parse_level(lvl);
                pstyles[ilvl] = level_pstyle(lvl);
            }
            if let Some(start) = over
                .find(ns::W, "startOverride")
                .and_then(|e| e.attr(ns::W, "val"))
                .and_then(parse_start)
            {
                levels[ilvl].start = start;
            }
        }
        numbering.instances.insert(num_id, Instance { levels, pstyles });
    }
    Ok(numbering)
}

/// Resolve an abstract definition, following `numStyleLink` indirection:
/// abstract -> numbering style -> that style's `numId` -> its abstract.
fn resolve_abstract<'n>(
    abs_id: &str,
    abstracts: &'n HashMap<&str, AbstractNum>,
    direct: &HashMap<u64, (&str, &Element)>,
    style_num_id: &impl Fn(&str) -> Option<u64>,
) -> Result<Option<&'n AbstractNum>, ConvertError> {
    let mut seen: Vec<String> = Vec::new();
    let mut current = abs_id.to_string();
    loop {
        if seen.contains(&current) {
            return Err(ConvertError::malformed(format!(
                "numbering indirection cycle at abstract {current:?}"
            )));
        }
        seen.push(current.clone());
        let Some(abs) = abstracts.get(current.as_str()) else {
            return Ok(None);
        };
        let Some(style_id) = &abs.num_style_link else {
            return Ok(Some(abs));
        };
        let linked = style_num_id(style_id)
            .and_then(|num_id| direct.get(&num_id))
            .map(|(abs_id, _)| abs_id.to_string());
        match linked {
            Some(next) => current = next,
            None => return Ok(Some(abs)),
        }
    }
}

/// The paragraph style a `w:lvl` binds to (`w:pStyle`).
fn level_pstyle(lvl: &Element) -> Option<String> {
    lvl.find(ns::W, "pStyle").and_then(|e| e.attr(ns::W, "val")).map(str::to_string)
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
        pattern: NumberPattern { text, legal },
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
