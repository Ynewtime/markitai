//! markitai: build the reverse lookup index from released fonts, never PDFs.
//! See MARKITAI-PATCH.md for input versions and the regeneration commands.
#[path = "../src/glyph_fallback/shape.rs"]
mod shape;
use std::collections::BTreeMap;
use std::io::{self, Write};
use ttf_parser::{Face, GlyphId};

fn main() {
    let mut unique = BTreeMap::<u64, Option<char>>::new();
    let mut faces = 0;
    for arg in std::env::args_os().skip(1) {
        let bytes = std::fs::read(arg).unwrap();
        for i in 0..ttf_parser::fonts_in_collection(&bytes).unwrap_or(1) {
            let face = Face::parse(&bytes, i).unwrap();
            faces += 1;
            let mut slots = BTreeMap::new();
            for table in face.tables().cmap.unwrap().subtables {
                if table.is_unicode() {
                    table.codepoints(|cp| {
                        if let Some(gid) = table.glyph_index(cp) {
                            slots.insert((gid.0, cp), ());
                        }
                    });
                }
            }
            for (gid, cp) in slots.into_keys() {
                let Some(ch) = char::from_u32(cp) else {
                    continue;
                };
                if ch.is_control() || matches!(cp,0xe000..=0xf8ff|0xf0000..=0x10ffff) {
                    continue;
                }
                let ligature = matches!(cp, 0xfb00..=0xfb06);
                // Roboto subsets may renumber glyphs. Only collect its
                // alphabetic presentation ligatures, independent of slot.
                if face.units_per_em() == 2048 && !ligature {
                    continue;
                }
                let mut pen = shape::Shape::new(if ligature { 0 } else { gid });
                if face.outline_glyph(GlyphId(gid), &mut pen).is_none() {
                    continue;
                }
                if let Some(key) = pen.finish() {
                    unique
                        .entry(key)
                        .and_modify(|v| {
                            if *v != Some(ch) {
                                *v = None
                            }
                        })
                        .or_insert(Some(ch));
                }
            }
        }
    }
    eprintln!(
        "{faces} faces / {} keys / {} ambiguous",
        unique.len(),
        unique.values().filter(|x| x.is_none()).count()
    );
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (key, value) in unique {
        if let Some(c) = value {
            out.write_all(&(key | u64::from(c)).to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
