//! markitai: Recover missing character maps by comparing actual glyphs.
//!
//! Subsets can keep CIDs but drop both Unicode maps and glyph names.
//! This is a last resort under Identity-H/V. The face name is only a
//! cheap filter. Require the expected slot and outline signature for each drawn
//! glyph, and enough distinct glyphs to recognize a subset. In a font
//! with its own mapping, only an otherwise unreadable ligature may be
//! recovered by outline alone. See legacy_pl for the separate check of
//! simple Polish fonts whose encoding and Unicode table share stale names.
pub(crate) mod legacy_pl;
mod shape;
use crate::tounicode::ToUnicodeCMap;
use shape::Shape;
use ttf_parser::{cff, Face, GlyphId};

// Sorted, little-endian signature/scalar pairs built by tools/glyph_index.rs.
const INDEX: &[u8] = include_bytes!("glyph_fallback/index.dat");
fn lookup(key: u64) -> Option<char> {
    let records = INDEX.as_chunks::<8>().0;
    let pos = records
        .binary_search_by_key(&key, |&entry| {
            u64::from_le_bytes(entry) & !shape::SCALAR_MASK
        })
        .ok()?;
    char::from_u32((u64::from_le_bytes(records[pos]) & shape::SCALAR_MASK) as u32)
}

// Slot zero is reserved for ligatures. A subset can assign them a new
// slot outside the character range of the original program.
fn ligature(glyph: impl FnOnce(&mut Shape) -> bool) -> Option<char> {
    let mut sign = Shape::new(0);
    if !glyph(&mut sign) {
        return None;
    }
    lookup(sign.finish()?).filter(|ch| matches!(ch, '\u{fb00}'..='\u{fb06}'))
}

/// Only called for control destinations the CMap and the font could
/// not recover. Subsetters frequently renumber these glyphs.
pub(crate) fn ligatures(data: &[u8], codes: &[u16]) -> Vec<(u16, String)> {
    if data.len() > 8 * 1024 * 1024 || codes.is_empty() || codes.len() > 64 {
        return Vec::new();
    }
    let Ok(face) = Face::parse(data, 0) else {
        return Vec::new();
    };
    if face.tables().glyf.is_none() {
        return Vec::new();
    }
    codes
        .iter()
        .copied()
        .filter_map(|code| {
            let ch = ligature(|pen| face.outline_glyph(GlyphId(code), pen).is_some())?;
            Some((code, crate::text_utils::expand_ligatures(&ch.to_string())))
        })
        .collect()
}

fn character(slot: u16, outline: impl Fn(&mut Shape) -> bool) -> Option<char> {
    let mut pen = Shape::new(slot);
    if slot == 0 || !outline(&mut pen) {
        return None;
    }
    lookup(pen.finish()?).or_else(|| ligature(outline))
}

pub(crate) fn from_program(font: &lopdf::Dictionary, data: &[u8]) -> Option<ToUnicodeCMap> {
    // Only attempt the bounded search on subsets in the index. Declining
    // here leaves the existing fallbacks available to the caller.
    if data.len() > 8 * 1024 * 1024 {
        return None;
    }
    let name = font.get(b"BaseFont").ok()?.as_name().ok()?;
    let name = name.rsplit(|&b| b == b'+').next()?;
    let mut map = ToUnicodeCMap::new();
    map.code_byte_length = 2;
    // Latin Modern: the embedded CID-keyed CFF gives the original slot
    // of each retained outline. Decline reordered and ambiguous subsets.
    if name.starts_with(b"LM") {
        let cff = cff::Table::parse(data)?;
        if cff.number_of_glyphs() > 1024 {
            return None;
        }
        for gid in 1..cff.number_of_glyphs() {
            let id = GlyphId(gid);
            let slot = cff.glyph_cid(id)?;
            if slot == 0 {
                return None;
            }
            // Skip blank retained glyphs (e.g. space / ZWSP with ZeroBBox),
            // matching the TrueType UKai branch's drawn-glyph contract.
            let mut pen = Shape::new(slot);
            match cff.outline(id, &mut pen) {
                Ok(_) => {}
                Err(ttf_parser::CFFError::ZeroBBox) => continue,
                Err(_) => return None,
            }
            let cp = lookup(pen.finish()?)
                .or_else(|| ligature(|p| cff.outline(id, p).is_ok()))?;
            if map.char_map.insert(slot, cp.to_string()).is_some() {
                return None;
            }
        }
    } else if name.starts_with(b"UKai") {
        // AR PL UKai: TrueType subsets can leave empty slots in the
        // original numbering, even for just a handful of drawn glyphs.
        let face = Face::parse(data, 0).ok()?;
        if face.units_per_em() != 1024
            || face.tables().glyf.is_none()
            || face.tables().cmap.is_some()
            || face.number_of_glyphs() > 32768
        {
            return None;
        }
        for gid in 1..face.number_of_glyphs() {
            let id = GlyphId(gid);
            if face.glyph_bounding_box(id).is_none() {
                continue;
            }
            if map.char_map.len() >= 4096 {
                return None;
            }
            let cp = character(gid, |pen| face.outline_glyph(id, pen).is_some())?;
            map.char_map.insert(gid, cp.to_string());
        }
    } else {
        return None;
    }
    if map.char_map.len() < 6 {
        return None;
    }
    // Leave any unmapped slots alone. Do not interpolate across gaps.
    Some(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::Object;
    use ttf_parser::OutlineBuilder;

    #[test]
    fn index_is_unambiguous_and_contains_only_unicode_text() {
        let (records, remainder) = INDEX.as_chunks::<8>();
        assert!(remainder.is_empty());
        let mut previous = None;
        let mut saw_ligature = false;
        for &record in records {
            let word = u64::from_le_bytes(record);
            let key = word & !shape::SCALAR_MASK;
            assert!(previous.is_none_or(|k| k < key));
            let ch = char::from_u32((word & shape::SCALAR_MASK) as u32).unwrap();
            assert!(!ch.is_control());
            assert_eq!(lookup(key), Some(ch));
            saw_ligature |= ch == '\u{fb01}';
            previous = Some(key);
        }
        assert!(saw_ligature);
    }

    #[test]
    fn a_name_or_a_slot_alone_is_not_a_mapping() {
        let mut font = lopdf::Dictionary::new();
        for name in [b"SUBSET+LMRoman".as_slice(), b"UKai", b"Example"] {
            font.set("BaseFont", Object::Name(name.into()));
            assert!(from_program(&font, b"invalid").is_none());
        }
        assert!(ligatures(b"invalid", &[33]).is_empty());
        let outline = |p: &mut Shape| {
            p.move_to(27.0, 11.0);
            p.line_to(7.0, 23.0);
            p.line_to(-8.0, 11.0);
            p.close();
            true
        };
        assert_eq!(character(33, outline), None);
        assert_eq!(ligature(outline), None);
        let mut one = Shape::new(33);
        let mut two = Shape::new(34);
        assert!(outline(&mut one) && outline(&mut two));
        assert_ne!(one.finish(), two.finish());
    }
}
