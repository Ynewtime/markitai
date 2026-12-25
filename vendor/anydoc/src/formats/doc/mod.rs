//! Legacy Word 97-2003 binary (.doc), implementing the published resolution
//! algorithms: OLE2 container, FIB, piece table with `Prm`s, CHPX/PAPX runs
//! applied over the STSH style chains in specification order, and the
//! PlfLst/PlfLfo list tables. Character positions are counted in UTF-16
//! units, matching the CP-indexed PLC structures.

mod forms;
mod lists;
mod objects;
#[cfg(test)]
mod objects_tests;
mod pictures;
#[cfg(test)]
mod pictures_tests;
mod sprm;
mod stsh;

use crate::error::ConvertError;
use crate::formats::docx::scripts::Script;
use crate::model::{
    Block, Document, ImageSource, Inline, LinkTarget, Note, NoteKind, Style, inlines_are_empty,
};
use crate::package::limits;
use crate::shared::assets::AssetSink;
use crate::shared::binary::{get_u16, get_u32, read_ole_stream, utf16le_units};
use crate::shared::blockstyle::StyledRun;
use crate::shared::delta::rebase_emphasis;
use crate::shared::fields::{FieldFrame, form_field_result, hyperlink_target};
use crate::shared::grid::{CellProp, GridRow, build_edge_table};
use crate::shared::list::MarkerKind;
use crate::shared::list::{ListEntry, ListKey, continuation_level, flush_list, unmarked_level};
use crate::shared::tabs::{self, TabRows};
use crate::shared::typed_lists::{Indent, TypedLists};
use crate::shared::visual::{Looks, ParaSize, Size};
use lists::{LEVELS, ListDef, Lists};
use sprm::{PapDelta, Tap, apply_chpx, apply_pap_sprms, chpx_istd};
use std::collections::HashMap;
use std::io::Cursor;
use stsh::Stylesheet;

pub fn parse(bytes: &[u8]) -> Result<Document, ConvertError> {
    let cursor = Cursor::new(bytes);
    let mut ole = cfb::CompoundFile::open(cursor)
        .map_err(|e| ConvertError::malformed(format!("not an OLE2 compound file: {e}")))?;

    let word_doc = read_ole_stream(&mut ole, "WordDocument")?;
    let fib_magic = get_u16(&word_doc, 0);
    if fib_magic == Some(0xA5DC) {
        return Err(ConvertError::Unsupported(
            "Word 6.0/95 binary (.doc) is not supported; save as Word 97-2003 (.doc) or .docx"
                .to_string(),
        ));
    }
    if fib_magic != Some(0xA5EC) {
        return Err(ConvertError::malformed_part("WordDocument", "invalid FIB magic".to_string()));
    }
    let flags = get_u16(&word_doc, 0x0A).unwrap_or(0);
    if flags & 0x0100 != 0 {
        return Err(ConvertError::Encrypted);
    }
    let (table_name, other_table) =
        if flags & 0x0200 != 0 { ("1Table", "0Table") } else { ("0Table", "1Table") };
    let table = read_ole_stream(&mut ole, table_name)
        .or_else(|_| read_ole_stream(&mut ole, other_table))
        .unwrap_or_default();

    let ccp_text = get_u32(&word_doc, 0x4C).unwrap_or(0) as usize;
    let ccp_ftn = get_u32(&word_doc, 0x50).unwrap_or(0) as usize;
    let ccp_hdd = get_u32(&word_doc, 0x54).unwrap_or(0) as usize;
    // FibRgLw97.reserved3 at 0x58 is ignored, including a nonzero value.
    // It is not a story length and must not shift note or textbox positions.
    let ccp_atn = get_u32(&word_doc, 0x5C).unwrap_or(0) as usize;
    let ccp_edn = get_u32(&word_doc, 0x60).unwrap_or(0) as usize;
    let ccp_txbx = get_u32(&word_doc, 0x64).unwrap_or(0) as usize;
    let fc_clx = get_u32(&word_doc, 0x1A2).unwrap_or(0) as usize;
    let lcb_clx = get_u32(&word_doc, 0x1A6).unwrap_or(0) as usize;

    let (pieces, prcs) = if lcb_clx > 0 {
        parse_clx(&table, fc_clx, lcb_clx)?
    } else {
        (legacy_single_piece(&word_doc), Vec::new())
    };
    let textbox_base = [ccp_text, ccp_ftn, ccp_hdd, ccp_atn, ccp_edn]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or_else(|| ConvertError::malformed("Word story positions overflow"))?;
    let total_cp = textbox_base
        .checked_add(ccp_txbx)
        .ok_or_else(|| ConvertError::malformed("Word textbox positions overflow"))?;
    // An otherwise empty template may have all of its visible content
    // in page-anchored drawing text. Ordinary headers and footers are
    // still excluded. Do not extend nonempty documents into this story.
    let page = if ccp_text == 1
        && ccp_ftn == 0
        && ccp_edn == 0
        && ccp_atn == 0
        && ccp_txbx == 0
        && ccp_hdd > 0
    {
        objects::page_headers(&word_doc, &table, ccp_hdd)
    } else {
        None
    };
    let header_boxes =
        if page.is_some() { get_u32(&word_doc, 0x68).unwrap_or(0) as usize } else { 0 };
    let template_end = total_cp
        .checked_add(header_boxes)
        .ok_or_else(|| ConvertError::malformed("Word header textbox positions overflow"))?;
    // Compressed (8-bit) piece text decodes in the document's ANSI code
    // page: FibBase.lid, or FibRgW97.lidFE when fFarEast is set.
    let lid = if flags & 0x4000 != 0 {
        get_u16(&word_doc, 0x3C).filter(|&l| l != 0).or_else(|| get_u16(&word_doc, 0x06))
    } else {
        get_u16(&word_doc, 0x06)
    };
    let encoding = lid_encoding(lid.unwrap_or(0));
    let text = extract_text(&word_doc, &pieces, template_end, encoding);

    let data = read_ole_stream(&mut ole, "Data").unwrap_or_default();
    let chpx_runs = parse_fkps(&word_doc, &table, 0xFA, FkpKind::Chpx, &data);
    let papx_runs = parse_fkps(&word_doc, &table, 0x102, FkpKind::Papx, &data);
    let stylesheet = stsh::parse(&word_doc, &table);
    let list_tables = lists::parse(&word_doc, &table);

    // Note references (CP-indexed) and note body ranges.
    let mut note_refs: HashMap<usize, String> = HashMap::new();
    let mut note_ranges: Vec<(usize, usize, String, NoteKind)> = Vec::new();
    let ftn_base = ccp_text;
    let edn_base = ccp_text + ccp_ftn + ccp_hdd + ccp_atn;
    for (ref_off, txt_off, base, prefix, kind) in [
        (0xAA, 0xB2, ftn_base, "fn", NoteKind::Footnote),
        (0x20A, 0x212, edn_base, "en", NoteKind::Endnote),
    ] {
        let (ref_cps, n_refs) = parse_plc(&word_doc, &table, ref_off, 2);
        let (txt_cps, _) = parse_plc(&word_doc, &table, txt_off, 0);
        for i in 0..n_refs {
            note_refs.insert(text.index_of_cp(ref_cps[i] as usize), format!("{prefix}{i}"));
            if i + 1 < txt_cps.len() {
                let lo = text.index_of_cp(base + txt_cps[i] as usize);
                let hi = text.index_of_cp(base + txt_cps[i + 1] as usize);
                note_ranges.push((lo, hi, format!("{prefix}{i}"), kind));
            }
        }
    }
    let main_end = text.index_of_cp(ccp_text);

    let piece_prcs: Vec<Option<usize>> = pieces.iter().map(|p| p.prm_prc).collect();
    let fields = objects::fields(
        &word_doc,
        &table,
        &text,
        &[
            (0x11A, 0, ccp_text),
            (0x12A, ftn_base, ccp_ftn),
            (0x21A, edn_base, ccp_edn),
            (0x262, textbox_base, ccp_txbx),
        ],
    )?;
    let textboxes =
        objects::Textboxes::read(&word_doc, &table, &text, ccp_text, textbox_base, ccp_txbx)?;
    let pictures = pictures::Pictures::read(&word_doc, &table, &text, ccp_text)?;
    let assembler = Assembler {
        pictures,
        textboxes,
        fields,
        objects: std::cell::RefCell::new(Some(objects::Objects::new(ole))),
        text,
        chpx: Runs::new(chpx_runs),
        papx: Runs::new(papx_runs),
        stylesheet,
        lists: list_tables,
        prcs,
        piece_prcs,
        note_refs,
        counters: std::cell::RefCell::new(Counters::default()),
        data,
        assets: std::cell::RefCell::new(AssetSink::new()),
    };
    // markitai: the body's headings may be set by hand, and its lists typed
    // by hand (see `crate::shared::typed_lists`; the body keeps its tabs
    // until then); notes are not looked at.
    let mut looks = Looks::default();
    let mut lists = TypedLists::default();
    let mut blocks = assembler.build_blocks(0, main_end, Some(&mut looks), Some(&mut lists))?;
    tabs::finish(TabRows::default(), lists, Some(looks), &mut blocks, &mut []);
    let mut notes = Vec::new();
    for (lo, hi, id, kind) in note_ranges {
        let lo = lo.min(assembler.text.chars.len());
        let hi = hi.min(assembler.text.chars.len());
        if lo >= hi {
            continue;
        }
        notes.push(Note { id, kind, blocks: assembler.build_blocks(lo, hi, None, None)? });
    }
    let mut recovered_header = false;
    if blocks.is_empty()
        && header_boxes > 0
        && assembler.text.chars.first() == Some(&'\r')
        && let Some(page) = page
    {
        let boxes = objects::Textboxes::read_story(
            &word_doc,
            &table,
            &assembler.text,
            ccp_hdd,
            total_cp,
            header_boxes,
            Some(ccp_text),
        )?;
        let mut ranges: Vec<_> = boxes.ranges.into_iter().collect();
        ranges.sort_unstable_by_key(|r| r.0);
        let visible = objects::fields(
            &word_doc,
            &table,
            &assembler.text,
            &[(0x122, ccp_text, ccp_hdd), (0x272, total_cp, header_boxes)],
        )?;
        for (anchor, (lo, hi)) in ranges {
            let relative = (assembler.text.cps[anchor] as usize).saturating_sub(ccp_text);
            if !page.contains(&relative)
                || !visible.exposes(anchor)
                || !assembler.object_props(assembler.text.fcs[anchor], anchor).is_special()
                || !assembler.plain_template_box(lo, hi)
            {
                continue;
            }
            blocks.extend(assembler.build_blocks_impl(lo, hi, None, None, true)?);
        }
        recovered_header = !blocks.is_empty();
    }
    let assets = std::mem::take(&mut assembler.assets.borrow_mut().assets);
    let mut warnings = assembler
        .objects
        .borrow_mut()
        .as_mut()
        .map(|objects| std::mem::take(&mut objects.warnings))
        .unwrap_or_default();
    warnings.extend(assembler.textboxes.warnings.iter().cloned());
    warnings.extend(assembler.pictures.warnings.iter().cloned());
    if recovered_header {
        warnings.push(
            "Word body is empty. Text from anchored page header or footer boxes was recovered."
                .into(),
        );
    }
    Ok(Document { blocks, notes, assets, slide_starts: Vec::new(), warnings })
}

/// Read a PLC's CP array; n is the number of data elements.
fn parse_plc(word_doc: &[u8], table: &[u8], fib_off: usize, data_size: usize) -> (Vec<u32>, usize) {
    let fc = get_u32(word_doc, fib_off).unwrap_or(0) as usize;
    let lcb = get_u32(word_doc, fib_off + 4).unwrap_or(0) as usize;
    let Some(plc) = table.get(fc..fc.saturating_add(lcb)) else {
        return (Vec::new(), 0);
    };
    if lcb < 8 {
        return (Vec::new(), 0);
    }
    let n = if data_size == 0 { lcb / 4 - 1 } else { (lcb - 4) / (4 + data_size) };
    let mut cps = Vec::with_capacity(n + 1);
    for i in 0..=n {
        cps.push(get_u32(plc, i * 4).unwrap_or(0));
    }
    (cps, n)
}

// ---------------------------------------------------------------------------
// Piece table

struct Piece {
    cp_start: usize,
    cp_end: usize,
    fc: usize,
    compressed: bool,
    /// Property modifier: an index into the Clx `Prc` array, when complex.
    prm_prc: Option<usize>,
}

fn parse_clx(
    table: &[u8],
    fc: usize,
    lcb: usize,
) -> Result<(Vec<Piece>, Vec<Vec<u8>>), ConvertError> {
    let clx = table
        .get(fc..)
        .and_then(|rest| rest.get(..lcb))
        .ok_or_else(|| ConvertError::malformed("Clx out of bounds"))?;
    let mut prcs: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0;
    loop {
        let rest = clx.get(pos..).ok_or_else(|| ConvertError::malformed("malformed Clx"))?;
        match rest.first() {
            Some(1) => {
                let cb =
                    get_u16(rest, 1).ok_or_else(|| ConvertError::malformed("bad Prc"))? as usize;
                if let Some(grpprl) = rest.get(3..).and_then(|payload| payload.get(..cb)) {
                    prcs.push(grpprl.to_vec());
                }
                pos += 3 + cb;
            }
            Some(2) => {
                let lcb_plc =
                    get_u32(rest, 1).ok_or_else(|| ConvertError::malformed("bad Pcdt"))? as usize;
                let plc = rest
                    .get(5..)
                    .and_then(|payload| payload.get(..lcb_plc))
                    .ok_or_else(|| ConvertError::malformed("PlcPcd out of bounds"))?;
                let pieces = parse_plc_pcd(plc, &mut prcs)?;
                return Ok((pieces, prcs));
            }
            _ => return Err(ConvertError::malformed("malformed Clx")),
        }
    }
}

fn parse_plc_pcd(plc: &[u8], prcs: &mut Vec<Vec<u8>>) -> Result<Vec<Piece>, ConvertError> {
    if plc.len() < 4 + 12 {
        return Err(ConvertError::malformed("empty piece table"));
    }
    let n = (plc.len() - 4) / 12;
    let mut pieces = Vec::with_capacity(n);
    for i in 0..n {
        let cp_start =
            get_u32(plc, i * 4).ok_or_else(|| ConvertError::malformed("bad cp"))? as usize;
        let cp_end =
            get_u32(plc, (i + 1) * 4).ok_or_else(|| ConvertError::malformed("bad cp"))? as usize;
        let pcd_off = (n + 1) * 4 + i * 8;
        let fc_raw = get_u32(plc, pcd_off + 2).ok_or_else(|| ConvertError::malformed("bad pcd"))?;
        let prm = get_u16(plc, pcd_off + 6).unwrap_or(0);
        let compressed = fc_raw & 0x4000_0000 != 0;
        let fc = (fc_raw & 0x3FFF_FFFF) as usize;
        let fc = if compressed { fc / 2 } else { fc };
        // Prm: the complex form points into the Prc array; the compressed
        // form (Prm0) carries one (isprm, val) pair that decodes to a
        // one-sprm grpprl.
        let prm_prc = if prm & 1 != 0 {
            let idx = (prm >> 1) as usize;
            (idx < prcs.len()).then_some(idx)
        } else if prm != 0 {
            match prm0_grpprl(prm) {
                Some(grpprl) => {
                    prcs.push(grpprl);
                    Some(prcs.len() - 1)
                }
                None => {
                    log::debug!("Prm0 sprm outside the converted model: 0x{prm:04X}");
                    None
                }
            }
        } else {
            None
        };
        pieces.push(Piece { cp_start, cp_end, fc, compressed, prm_prc });
    }
    Ok(pieces)
}

/// Decode a `Prm0` (compressed piece Prm): the 7-bit `isprm` selects a Sprm
/// per the [MS-DOC] Prm0 table, `val` is its one-byte operand. Only sprms
/// whose properties the converter models materialize; the rest have no
/// representable effect.
fn prm0_grpprl(prm: u16) -> Option<Vec<u8>> {
    let isprm = (prm >> 1) & 0x7F;
    let val = (prm >> 8) as u8;
    let sprm: u16 = match isprm {
        0x0C => 0x260A, // sprmPIlvl
        0x18 => 0x2416, // sprmPFInTable
        0x19 => 0x2417, // sprmPFTtp
        0x4B => 0x080A, // sprmCFOle2
        0x55 => 0x0835, // sprmCFBold
        0x56 => 0x0836, // sprmCFItalic
        0x57 => 0x0837, // sprmCFStrike
        0x5E => 0x2A3E, // sprmCKul
        0x75 => 0x0855, // sprmCFSpec
        0x76 => 0x0856, // sprmCFObj
        0x78 => 0x2640, // sprmPOutLvl
        _ => return None,
    };
    Some(vec![(sprm & 0xFF) as u8, (sprm >> 8) as u8, val])
}

fn legacy_single_piece(word_doc: &[u8]) -> Vec<Piece> {
    let fc_min = get_u32(word_doc, 0x18).unwrap_or(0) as usize;
    let fc_mac = get_u32(word_doc, 0x1C).unwrap_or(0) as usize;
    if fc_mac <= fc_min {
        return Vec::new();
    }
    vec![Piece {
        cp_start: 0,
        cp_end: fc_mac - fc_min,
        fc: fc_min,
        compressed: true,
        prm_prc: None,
    }]
}

// ---------------------------------------------------------------------------
// Text extraction: CPs count UTF-16 units, chars are decoded scalars.

struct TextStream {
    chars: Vec<char>,
    fcs: Vec<u32>,
    /// CP of each char (running UTF-16 unit count).
    cps: Vec<u32>,
    /// Piece index of each char, for Prm application.
    piece_of: Vec<u32>,
}

impl TextStream {
    // markitai: keep the character's byte, CP and piece positions together.
    fn push(&mut self, c: char, fc: usize, cp: usize, piece: usize) {
        self.chars.push(c);
        self.fcs.push(fc as u32);
        self.cps.push(cp as u32);
        self.piece_of.push(piece as u32);
    }

    /// First char index at or after the given CP (`chars.len()` when the CP
    /// is past the end).
    fn index_of_cp(&self, cp: usize) -> usize {
        self.cps.partition_point(|&c| (c as usize) < cp)
    }
}

/// The ANSI code page for a Word language id (MS-LCID primary language;
/// Chinese needs the region to pick Simplified vs Traditional).
fn lid_encoding(lid: u16) -> &'static encoding_rs::Encoding {
    use encoding_rs::*;
    match lid & 0x03FF {
        0x11 => SHIFT_JIS, // 932
        0x12 => EUC_KR,    // 949
        0x04 => match lid {
            0x0404 | 0x0C04 | 0x1404 | 0x7C04 => BIG5, // 950
            _ => GBK,                                  // 936
        },
        0x01 | 0x20 | 0x29 => WINDOWS_1256, // Arabic script
        0x02 | 0x19 | 0x22 | 0x23 => WINDOWS_1251, // Cyrillic
        0x05 | 0x0E | 0x15 | 0x18 | 0x1A | 0x1B | 0x24 => WINDOWS_1250,
        0x08 => WINDOWS_1253,        // Greek
        0x0D => WINDOWS_1255,        // Hebrew
        0x1E => WINDOWS_874,         // Thai
        0x1F | 0x2C => WINDOWS_1254, // Turkic
        0x25..=0x27 => WINDOWS_1257, // Baltic
        0x2A => WINDOWS_1258,        // Vietnamese
        _ => WINDOWS_1252,
    }
}

/// Whether `b` starts a two-byte sequence in a double-byte code page.
fn is_lead_byte(enc: &'static encoding_rs::Encoding, b: u8) -> bool {
    use encoding_rs::*;
    if enc == SHIFT_JIS {
        matches!(b, 0x81..=0x9F | 0xE0..=0xFC)
    } else if enc == GBK || enc == BIG5 || enc == EUC_KR {
        (0x81..=0xFE).contains(&b)
    } else {
        false
    }
}

fn extract_text(
    word_doc: &[u8],
    pieces: &[Piece],
    total_cp: usize,
    encoding: &'static encoding_rs::Encoding,
) -> TextStream {
    // markitai: a small bounded hint. CP counts are supplied by the file.
    let capacity = total_cp.min(word_doc.len()).min(16_384);
    let mut text = TextStream {
        chars: Vec::with_capacity(capacity),
        fcs: Vec::with_capacity(capacity),
        cps: Vec::with_capacity(capacity),
        piece_of: Vec::with_capacity(capacity),
    };
    let mut cp = 0usize;
    for (piece_idx, piece) in pieces.iter().enumerate() {
        if cp >= total_cp {
            break;
        }
        let len = piece.cp_end.saturating_sub(piece.cp_start).min(total_cp - cp);
        if piece.compressed {
            let Some(bytes) = word_doc.get(piece.fc..).and_then(|rest| rest.get(..len)) else {
                continue;
            };
            // Byte-accurate accounting: in a compressed piece each CP is one
            // byte, so a double-byte character occupies two CPs and its FC is
            // the lead byte's.
            let mut i = 0usize;
            while i < bytes.len() {
                // markitai: all code pages from lid_encoding preserve ASCII.
                // A double-byte trail byte belongs to the preceding iteration,
                // even if the trail itself is in the ASCII range.
                if bytes[i].is_ascii() {
                    text.push(char::from(bytes[i]), piece.fc + i, cp, piece_idx);
                    i += 1;
                    cp += 1;
                    continue;
                }
                let seq =
                    if is_lead_byte(encoding, bytes[i]) && i + 1 < bytes.len() { 2 } else { 1 };
                let (s, _) = encoding.decode_without_bom_handling(&bytes[i..i + seq]);
                for c in s.chars() {
                    text.push(c, piece.fc + i, cp, piece_idx);
                }
                cp += seq;
                i += seq;
            }
        } else {
            let Some(byte_len) = len.checked_mul(2) else {
                continue;
            };
            let Some(bytes) = word_doc.get(piece.fc..).and_then(|rest| rest.get(..byte_len)) else {
                continue;
            };
            let units: Vec<u16> = utf16le_units(bytes).collect();
            let mut unit_idx = 0usize;
            for r in char::decode_utf16(units.iter().copied()) {
                let c = r.unwrap_or('\u{fffd}');
                text.push(c, piece.fc + unit_idx * 2, cp, piece_idx);
                unit_idx += c.len_utf16();
                cp += c.len_utf16();
            }
        }
    }
    text
}

// ---------------------------------------------------------------------------
// Formatting runs (CHPX / PAPX out of FKP pages)

#[derive(Clone, Copy, PartialEq)]
enum FkpKind {
    Chpx,
    Papx,
}

#[derive(Default)]
struct RunProps {
    /// Raw CHPX grpprl (application depends on the style base).
    chpx: Vec<u8>,
    istd: u16,
    pap: PapDelta,
}

/// markitai: the last size [`Assembler::char_size`] resolved, and what it
/// holds for: the extents of the CHPX and PAPX runs it came from, and the
/// piece.
#[derive(Clone, Copy)]
struct SizeCache {
    chpx: (u32, u32),
    papx: (u32, u32),
    piece: Option<u32>,
    size: Size,
}

struct Run {
    fc_start: u32,
    fc_end: u32,
    props: RunProps,
}

struct Runs {
    runs: Vec<Run>,
}

impl Runs {
    fn new(mut runs: Vec<Run>) -> Self {
        crate::sort::by_key(&mut runs, |r| r.fc_start); // markitai: shared sort
        Runs { runs }
    }

    fn lookup(&self, fc: u32) -> Option<&RunProps> {
        let idx = self.runs.partition_point(|r| r.fc_start <= fc);
        if idx == 0 {
            return None;
        }
        let run = &self.runs[idx - 1];
        (fc < run.fc_end).then_some(&run.props)
    }

    /// markitai: the run holding `fc`, with its extent.
    fn run_at(&self, fc: u32) -> Option<&Run> {
        let idx = self.runs.partition_point(|r| r.fc_start <= fc);
        self.runs.get(idx.checked_sub(1)?).filter(|run| fc < run.fc_end)
    }
}

fn parse_fkps(
    word_doc: &[u8],
    table: &[u8],
    fib_off: usize,
    kind: FkpKind,
    data: &[u8],
) -> Vec<Run> {
    let mut runs = Vec::new();
    let fc = get_u32(word_doc, fib_off).unwrap_or(0) as usize;
    let lcb = get_u32(word_doc, fib_off + 4).unwrap_or(0) as usize;
    let Some(plc) = table.get(fc..fc.saturating_add(lcb)) else {
        return runs;
    };
    if plc.len() < 8 {
        return runs;
    }
    let n = (plc.len() - 4) / 8;
    for i in 0..n {
        let Some(pn_raw) = get_u32(plc, (n + 1) * 4 + i * 4) else {
            continue;
        };
        let pn = (pn_raw & 0x3F_FFFF) as usize;
        let Some(page_off) = pn.checked_mul(512) else {
            continue;
        };
        let Some(page) = word_doc.get(page_off..).and_then(|rest| rest.get(..512)) else {
            continue;
        };
        parse_fkp_page(page, kind, data, &mut runs);
    }
    runs
}

fn parse_fkp_page(page: &[u8], kind: FkpKind, data: &[u8], runs: &mut Vec<Run>) {
    let count = page[511] as usize;
    if count == 0 {
        return;
    }
    let entry_size = if kind == FkpKind::Papx { 13 } else { 1 };
    for k in 0..count {
        let Some(fc_start) = get_u32(page, k * 4) else {
            continue;
        };
        let Some(fc_end) = get_u32(page, (k + 1) * 4) else {
            continue;
        };
        let b_offset_pos = (count + 1) * 4 + k * entry_size;
        let Some(&b_offset) = page.get(b_offset_pos) else {
            continue;
        };
        let mut props = RunProps::default();
        if b_offset != 0 {
            let off = b_offset as usize * 2;
            match kind {
                FkpKind::Chpx => {
                    if let Some(&cb) = page.get(off)
                        && let Some(grpprl) = page
                            .get(off..)
                            .and_then(|rest| rest.get(1..))
                            .and_then(|rest| rest.get(..cb as usize))
                    {
                        props.chpx = grpprl.to_vec();
                    }
                }
                FkpKind::Papx => {
                    if let Some(&cb) = page.get(off) {
                        let (start, len) = if cb == 0 {
                            let cb2 = page.get(off + 1).copied().unwrap_or(0) as usize;
                            (off + 2, cb2 * 2)
                        } else {
                            (off + 1, cb as usize * 2 - 1)
                        };
                        if let Some(grpprl) = page.get(start..).and_then(|rest| rest.get(..len))
                            && grpprl.len() >= 2
                        {
                            props.istd = u16::from_le_bytes([grpprl[0], grpprl[1]]);
                            apply_pap_sprms(&grpprl[2..], data, &mut props.pap);
                        }
                    }
                }
            }
        }
        runs.push(Run { fc_start, fc_end, props });
    }
}

// ---------------------------------------------------------------------------
// Numbering counters ([MS-DOC] number sequence semantics)

#[derive(Default)]
struct Counters {
    /// Numbering state keyed by list identity (`lsid`): every LFO
    /// referencing the same list continues its sequence.
    state: HashMap<u32, ([u64; LEVELS], [bool; LEVELS])>,
    /// (ilfo, level) pairs whose first-use start-at override has fired.
    overridden: std::collections::HashSet<(u16, usize)>,
}

impl Counters {
    /// Advance the sequence for a paragraph numbered by (`ilfo`, `level`)
    /// and return its effective number plus, when the level's number text is
    /// not reproducible from the marker kind alone, the composite label.
    fn next(&mut self, ilfo: u16, list: &ListDef, level: usize) -> (u64, Option<String>) {
        let level = level.min(LEVELS - 1);
        let def = &list.levels[level];
        let first_use = self.overridden.insert((ilfo, level));
        let (values, started) = self.state.entry(list.lsid).or_default();
        let value = match list.start_override[level] {
            // An LFO start-at override restarts the shared sequence at its
            // value the first time that LFO numbers this level.
            Some(s) if first_use => s,
            _ if started[level] => values[level].saturating_add(1),
            _ => def.start,
        };
        values[level] = value;
        started[level] = true;
        // Using this level restarts deeper levels according to their own
        // restart rules (fNoRestart/ilvlRestartLim).
        for (deeper, deeper_def) in list.levels.iter().enumerate().skip(level + 1) {
            let triggered = match deeper_def.restart {
                None => true,
                Some(lim) => (level as u32) < lim,
            };
            if triggered {
                started[deeper] = false;
            }
        }
        let label = composite_label(list, values, started, level);
        (value, label)
    }
}

/// Render a level's number text against the current sequence values;
/// `None` when it matches the default label the renderer produces anyway.
fn composite_label(
    list: &ListDef,
    values: &[u64; LEVELS],
    started: &[bool; LEVELS],
    level: usize,
) -> Option<String> {
    let def = &list.levels[level];
    let marker = def.marker?;
    crate::shared::numbering::composite_label(
        &def.pattern,
        marker,
        values[level],
        |l| list.levels[l.min(LEVELS - 1)].marker.unwrap_or(MarkerKind::Decimal),
        |l| {
            let l = l.min(LEVELS - 1);
            if started[l] { values[l] } else { list.levels[l].start }
        },
    )
}

// ---------------------------------------------------------------------------
// Assembly: text stream + formatting runs -> model

struct Assembler<'a> {
    text: TextStream,
    chpx: Runs,
    papx: Runs,
    stylesheet: Stylesheet,
    lists: Lists,
    prcs: Vec<Vec<u8>>,
    piece_prcs: Vec<Option<usize>>,
    note_refs: HashMap<usize, String>,
    counters: std::cell::RefCell<Counters>,
    /// The Data stream, for `sprmCPicLocation` picture payloads.
    data: Vec<u8>,
    assets: std::cell::RefCell<AssetSink>,
    fields: objects::Fields,
    textboxes: objects::Textboxes,
    pictures: pictures::Pictures<'a>,
    objects: std::cell::RefCell<Option<objects::Objects<'a>>>,
}

/// markitai: a run of list paragraphs being read, whether empty paragraphs
/// came after its last one (they close it unless an item's continuation
/// follows), and where the last paragraph of body text before it starts its
/// lines, in twips.
#[derive(Default)]
struct ListRun {
    entries: Vec<ListEntry>,
    gap: bool,
    body_left: i32,
}

impl ListRun {
    fn flush(&mut self, blocks: &mut Vec<Block>) {
        flush_list(blocks, &mut self.entries);
        self.gap = false;
    }
}

/// A paragraph's resolved properties: the style chain's contribution merged
/// with the PAPX and any piece `Prm`.
struct EffectivePap {
    istd: u16,
    effective: PapDelta,
}

struct DocField {
    frame: FieldFrame,
    objects: Vec<Block>,
    /// markitai: optional hyperlink target decoded from a `Data`-stream
    /// `[MS-OSHARED]` Hyperlink Object anchored at a `\u{1}` instruction char.
    data_link: Option<LinkTarget>,
    /// markitai: repeated `0x14` separator or field blocked by `PlcfFldMom`
    /// (`fPrivateResult`, `fZombieEmbed`, malformed PLC); degrades to plain
    /// result text without synthesizing a link or form control.
    malformed: bool,
}

struct ParaBuilder {
    inlines: Vec<Inline>,
    fields: Vec<DocField>,
    /// markitai: nesting depth past `limits::MAX_XML_DEPTH`, unwound on `\u{15}`.
    overflow_depth: usize,
    objects: Vec<Block>,
    text: String,
    style: Style,
    /// markitai: the run's superscript or subscript position.
    script: Option<Script>,
}

impl ParaBuilder {
    fn new() -> Self {
        ParaBuilder {
            inlines: Vec::new(),
            fields: Vec::new(),
            overflow_depth: 0,
            objects: Vec::new(),
            text: String::new(),
            style: Style::PLAIN,
            script: None,
        }
    }

    fn flush_text(&mut self) {
        if self.text.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.text);
        if self.overflow_depth > 0 {
            return;
        }
        // markitai: a raised or lowered run in its Unicode forms, as the Word
        // and RTF readers write one (`H₂O`, `10⁻³`), or at the baseline when
        // some character has none; a field's instructions stay as written.
        if let Some(f) = self.fields.last_mut()
            && !f.frame.in_result
        {
            f.frame.instr.push_str(&text);
            return;
        }
        let text = self.script.and_then(|script| script.convert(&text)).unwrap_or(text);
        let inline = Inline::Text { text, style: self.style };
        match self.fields.last_mut() {
            Some(f) => f.frame.inlines.push(inline),
            None => self.inlines.push(inline),
        }
    }

    fn push_char(&mut self, c: char, (style, script): (Style, Option<Script>)) {
        if style != self.style || script != self.script {
            self.flush_text();
            self.style = style;
            self.script = script;
        }
        self.text.push(c);
    }

    fn push_inline(&mut self, inline: Inline) {
        self.flush_text();
        if self.overflow_depth > 0 {
            return;
        }
        match self.fields.last_mut() {
            Some(f) if !f.frame.in_result => {}
            Some(f) => f.frame.inlines.push(inline),
            None => self.inlines.push(inline),
        }
    }

    fn field_begin(&mut self) {
        self.flush_text();
        if self.overflow_depth > 0 || self.fields.len() >= limits::MAX_XML_DEPTH {
            self.overflow_depth += 1;
            return;
        }
        self.fields.push(DocField {
            frame: FieldFrame::default(),
            objects: Vec::new(),
            data_link: None,
            malformed: false,
        });
    }

    fn field_separate(&mut self, exposed: bool) {
        self.flush_text();
        if self.overflow_depth > 0 {
            return;
        }
        if let Some(f) = self.fields.last_mut() {
            if f.frame.in_result || !exposed {
                f.malformed = true;
            }
            f.frame.in_result = true;
        }
    }

    fn field_end(&mut self) {
        self.flush_text();
        if self.overflow_depth > 0 {
            self.overflow_depth -= 1;
            return;
        }
        let Some(frame) = self.fields.pop() else {
            return;
        };
        let emitted = if frame.malformed {
            frame.frame.inlines
        } else if is_hyperlink_field(&frame.frame.instr) {
            doc_hyperlink_result(&frame.frame.instr, frame.data_link.as_ref(), frame.frame.inlines)
        } else {
            form_field_result(&frame.frame.instr, frame.frame.form.as_ref(), frame.frame.inlines)
        };
        for inline in emitted {
            match self.fields.last_mut() {
                Some(f) if !f.frame.in_result => {}
                Some(f) => f.frame.inlines.push(inline),
                None => self.inlines.push(inline),
            }
        }
        match self.fields.last_mut() {
            Some(parent) if parent.frame.in_result => parent.objects.extend(frame.objects),
            Some(_) => {}
            None => self.objects.extend(frame.objects),
        }
    }

    /// markitai: whether text read now shows (a field's instructions do
    /// not).
    fn shows_text(&self) -> bool {
        self.overflow_depth == 0 && self.fields.last().is_none_or(|field| field.frame.in_result)
    }

    fn finish(mut self) -> (Vec<Inline>, Vec<Block>) {
        self.flush_text();
        // markitai: unclosed fields reaching a paragraph boundary must never
        // synthesize links or leak raw instruction text; only visible result
        // content collected after `0x14` survives.
        while let Some(frame) = self.fields.pop() {
            if !frame.frame.in_result {
                continue;
            }
            match self.fields.last_mut() {
                Some(parent) if parent.frame.in_result => {
                    parent.frame.inlines.extend(frame.frame.inlines);
                    parent.objects.extend(frame.objects);
                }
                Some(_) => {}
                None => {
                    self.inlines.extend(frame.frame.inlines);
                    self.objects.extend(frame.objects);
                }
            }
        }
        (self.inlines, self.objects)
    }
}

/// markitai: true when a Word field instruction's leading keyword is
/// `HYPERLINK` (case-insensitive).
fn is_hyperlink_field(instr: &str) -> bool {
    instr.split_whitespace().next().is_some_and(|kw| kw.eq_ignore_ascii_case("HYPERLINK"))
}

/// markitai: wrap a legacy `.doc` `HYPERLINK` field result in `Inline::Link`
/// when its instruction or Data-stream `Hyperlink Object` yields a safe target,
/// guarding against nested links and unsafe/broken schemes.
fn doc_hyperlink_result(
    instr: &str,
    data_link: Option<&LinkTarget>,
    content: Vec<Inline>,
) -> Vec<Inline> {
    if inlines_are_empty(&content) || contains_link(&content) {
        return content;
    }
    let resolved = match (hyperlink_target(instr), data_link) {
        (Some(LinkTarget::Anchor(frag)), Some(LinkTarget::External(base))) => {
            let combined = if base.contains('#') { base.clone() } else { format!("{base}#{frag}") };
            Some(LinkTarget::External(combined))
        }
        (Some(target), _) => Some(target),
        (None, Some(target)) => Some(target.clone()),
        (None, None) => None,
    };
    match resolved.and_then(sanitize_doc_link_target) {
        Some(target) => vec![Inline::Link { content, target }],
        None => content,
    }
}

fn contains_link(inlines: &[Inline]) -> bool {
    inlines.iter().any(|inline| matches!(inline, Inline::Link { .. }))
}

/// markitai: validate a legacy `.doc` `HYPERLINK` target so broken or unsafe
/// URI schemes (`javascript:`, `vbscript:`, `data:`, `file:`, Windows drive
/// paths, UNC paths, parent traversal, control chars) never leak as links.
fn sanitize_doc_link_target(target: LinkTarget) -> Option<LinkTarget> {
    let has_ctrl = |s: &str| s.chars().any(char::is_control);
    match target {
        LinkTarget::External(url) => {
            let trimmed = url.trim();
            if trimmed.is_empty() || has_ctrl(trimmed) {
                return None;
            }
            let (scheme, rest) = trimmed.split_once(':')?;
            let allowed = scheme.eq_ignore_ascii_case("http")
                || scheme.eq_ignore_ascii_case("https")
                || scheme.eq_ignore_ascii_case("mailto")
                || scheme.eq_ignore_ascii_case("tel");
            if !allowed {
                return None;
            }
            let valid_body =
                if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                    rest.strip_prefix("//").is_some_and(|after| {
                        let host = after.split(['/', '?', '#']).next().unwrap_or("");
                        !host.is_empty() && !host.chars().any(char::is_whitespace)
                    })
                } else {
                    !rest.trim().is_empty()
                };
            valid_body.then(|| LinkTarget::External(trimmed.to_string()))
        }
        LinkTarget::Relative(path) => {
            let trimmed = path.trim();
            if trimmed.is_empty() || has_ctrl(trimmed) {
                return None;
            }
            let b = trimmed.as_bytes();
            let is_drive = b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':';
            let is_unc = trimmed.starts_with("\\\\") || trimmed.starts_with("//");
            let has_colon_in_first_seg =
                trimmed.split('/').next().is_some_and(|seg| seg.contains(':'));
            let traverses_up = trimmed.split(['/', '\\']).any(|seg| seg == "..");
            if is_drive
                || is_unc
                || trimmed.contains('\\')
                || has_colon_in_first_seg
                || traverses_up
            {
                return None;
            }
            Some(LinkTarget::Relative(trimmed.to_string()))
        }
        LinkTarget::Anchor(frag) => {
            let trimmed = frag.trim();
            (!trimmed.is_empty() && !has_ctrl(trimmed))
                .then(|| LinkTarget::Anchor(trimmed.to_string()))
        }
    }
}

/// markitai: decode a `[MS-OSHARED]` §2.3.7.1 `Hyperlink Object` stored in the
/// Word 97-2003 `Data` stream (`NilPICFAndBinData` + `Hyperlink`), accepting
/// only `URLMoniker` / `hlstmfMonikerSavedAsStr` URLs and location anchors.
fn decode_data_hyperlink(record: &[u8]) -> Option<LinkTarget> {
    const STDLINK_CLSID: [u8; 16] = [
        0xD0, 0xC9, 0xEA, 0x79, 0xF9, 0xBA, 0xCE, 0x11, 0x8C, 0x82, 0x00, 0xAA, 0x00, 0x4B, 0xA9,
        0x0B,
    ];
    const URL_MONIKER_CLSID: [u8; 16] = [
        0xE0, 0xC9, 0xEA, 0x79, 0xF9, 0xBA, 0xCE, 0x11, 0x8C, 0x82, 0x00, 0xAA, 0x00, 0x4B, 0xA9,
        0x0B,
    ];
    let lcb = get_u32(record, 0)? as usize;
    let cb_header = get_u16(record, 4)? as usize;
    if cb_header != 0x44 || lcb < cb_header || lcb > 65_536 {
        return None;
    }
    let mut cur = record.get(cb_header..lcb)?;
    if let Some(rest) = cur.strip_prefix(&STDLINK_CLSID) {
        cur = rest;
    }
    let version = take_u32(&mut cur)?;
    if version != 2 {
        return None;
    }
    let flags = take_u32(&mut cur)?;
    if flags & 0x10 != 0 {
        let _ = take_hl_string(&mut cur)?;
    }
    if flags & 0x80 != 0 {
        let _ = take_hl_string(&mut cur)?;
    }
    let mut url: Option<String> = None;
    if flags & 0x01 != 0 {
        if flags & 0x100 != 0 {
            url = Some(take_hl_string(&mut cur)?);
        } else {
            let (clsid, rest) = cur.split_at_checked(16)?;
            cur = rest;
            if clsid != URL_MONIKER_CLSID {
                return None;
            }
            let cb_uri = take_u32(&mut cur)? as usize;
            if cb_uri > 16_384 {
                return None;
            }
            let (uri_bytes, rest) = cur.split_at_checked(cb_uri)?;
            cur = rest;
            let units: Vec<u16> = utf16le_units(uri_bytes).take_while(|&u| u != 0).collect();
            let decoded = char::decode_utf16(units).collect::<Result<String, _>>().ok()?;
            url = Some(decoded);
        }
    }
    let mut location: Option<String> = None;
    if flags & 0x08 != 0 {
        location = Some(take_hl_string(&mut cur)?);
    }
    let url = url.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let location = location.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let target = match (url, location) {
        (Some(u), Some(frag)) => {
            let combined = if u.contains('#') { u } else { format!("{u}#{frag}") };
            classify_doc_link(combined)
        }
        (Some(u), None) => classify_doc_link(u),
        (None, Some(frag)) => LinkTarget::Anchor(frag),
        (None, None) => return None,
    };
    sanitize_doc_link_target(target)
}

fn classify_doc_link(url: String) -> LinkTarget {
    if let Some(anchor) = url.strip_prefix('#') {
        LinkTarget::Anchor(anchor.to_string())
    } else if crate::shared::uri::is_absolute_uri(&url) {
        LinkTarget::External(url)
    } else {
        LinkTarget::Relative(url)
    }
}

fn take_u32(cur: &mut &[u8]) -> Option<u32> {
    let (bytes, rest) = cur.split_first_chunk::<4>()?;
    *cur = rest;
    Some(u32::from_le_bytes(*bytes))
}

fn take_hl_string(cur: &mut &[u8]) -> Option<String> {
    let cch = take_u32(cur)? as usize;
    if cch > 4096 {
        return None;
    }
    let byte_len = cch.checked_mul(2)?;
    let (bytes, rest) = cur.split_at_checked(byte_len)?;
    *cur = rest;
    let decoded = char::decode_utf16(utf16le_units(bytes)).collect::<Result<String, _>>().ok()?;
    Some(decoded.trim_end_matches('\0').to_string())
}

impl Assembler<'_> {
    /// This fallback is for plain, visible text only. Never promote fields,
    /// hidden/deleted runs, objects or control data from a header.
    fn plain_template_box(&self, lo: usize, hi: usize) -> bool {
        let mut suppressed = false;
        let mut check = |data: &[u8]| {
            sprm::walk_sprms(data, |kind, op| {
                if matches!(kind, 0x0800 | 0x0802 | 0x0811 | 0x083C) && op.first() != Some(&0) {
                    suppressed = true;
                }
            });
        };
        for i in lo..hi {
            let c = self.text.chars[i];
            if c.is_control() && !matches!(c, '\t' | '\r' | '\u{b}') {
                return false;
            }
            if let Some(run) = self.chpx.lookup(self.text.fcs[i]) {
                check(&run.chpx);
            }
            if let Some(prm) = self.piece_prm(self.text.piece_of[i] as usize) {
                check(prm);
            }
        }
        !suppressed
    }

    fn build_blocks(
        &self,
        lo: usize,
        hi: usize,
        looks: Option<&mut Looks>,
        lists: Option<&mut TypedLists>,
    ) -> Result<Vec<Block>, ConvertError> {
        self.build_blocks_impl(lo, hi, looks, lists, false)
    }

    fn build_blocks_impl(
        &self,
        lo: usize,
        hi: usize,
        mut looks: Option<&mut Looks>,
        mut lists: Option<&mut TypedLists>,
        textbox: bool,
    ) -> Result<Vec<Block>, ConvertError> {
        let mut blocks: Vec<Block> = Vec::new();
        let mut list_run = ListRun::default();
        let mut styled = StyledRun::default();
        let mut cell_blocks: Vec<Block> = Vec::new();
        let mut cell_styled = StyledRun::default();
        let mut row: Vec<Vec<Block>> = Vec::new();
        let mut table_rows: Vec<DocRow> = Vec::new();
        let mut para = ParaBuilder::new();
        // markitai: the sizes of the paragraph's visible text.
        let mut para_size = ParaSize::default();
        let mut size_cache = None;

        let mut i = lo;
        while i < hi.min(self.text.chars.len()) {
            let c = self.text.chars[i];
            let fc = self.text.fcs[i];
            // New textbox output must not promote a known hidden result or
            // a cross-paragraph instruction into plain text/images. Local
            // instruction characters still populate their FieldFrame, while
            // controls retain pairing and paragraph state. Main-story text
            // keeps its preexisting renderer behavior.
            if textbox
                && !self.fields.exposes(i)
                && para.shows_text()
                && !matches!(c, '\u{13}' | '\u{14}' | '\u{15}' | '\r' | '\u{7}' | '\u{c}' | '\u{e}')
            {
                i += 1;
                continue;
            }
            if let Some(id) = self.note_refs.get(&i) {
                para.push_inline(Inline::NoteRef(id.clone()));
                i += 1;
                continue;
            }
            match c {
                '\r' | '\u{7}' | '\u{c}' | '\u{e}' => {
                    let pap = self.effective_pap(fc, i);
                    let (inlines, mut objects) =
                        std::mem::replace(&mut para, ParaBuilder::new()).finish();
                    let size = std::mem::take(&mut para_size);
                    let is_cell_mark = c == '\u{7}';
                    if pap.effective.in_table.unwrap_or(false) || is_cell_mark {
                        // A table is a hard boundary for top-level list and
                        // styled runs, even while its rows are accumulated.
                        styled.flush(&mut blocks);
                        list_run.flush(&mut blocks);
                        // Nested-table content (table depth > 1, inner
                        // cell/row terminators) flattens into the outer
                        // cell as paragraphs.
                        let inner = pap.effective.itap.unwrap_or(1) > 1
                            || pap.effective.inner_cell.unwrap_or(false)
                            || pap.effective.inner_ttp.unwrap_or(false);
                        if inner {
                            self.emit_cell_paragraph(
                                &pap,
                                inlines,
                                &mut cell_blocks,
                                &mut cell_styled,
                            );
                            if !objects.is_empty() {
                                cell_styled.flush(&mut cell_blocks);
                                cell_blocks.append(&mut objects);
                            }
                        } else if is_cell_mark && pap.effective.ttp.unwrap_or(false) {
                            cell_styled.flush(&mut cell_blocks);
                            cell_blocks.append(&mut objects);
                            // Row end: the TTP mark's PAPX carries the TAP
                            // (boundaries, merge flags, header row).
                            if !row.is_empty() {
                                table_rows.push(DocRow {
                                    cells: std::mem::take(&mut row),
                                    tap: pap.effective.tap.clone(),
                                });
                            }
                        } else if is_cell_mark {
                            self.emit_cell_paragraph(
                                &pap,
                                inlines,
                                &mut cell_blocks,
                                &mut cell_styled,
                            );
                            cell_styled.flush(&mut cell_blocks);
                            cell_blocks.append(&mut objects);
                            row.push(std::mem::take(&mut cell_blocks));
                        } else {
                            self.emit_cell_paragraph(
                                &pap,
                                inlines,
                                &mut cell_blocks,
                                &mut cell_styled,
                            );
                            if !objects.is_empty() {
                                cell_styled.flush(&mut cell_blocks);
                                cell_blocks.append(&mut objects);
                            }
                        }
                    } else {
                        Self::flush_table(
                            &mut blocks,
                            &mut table_rows,
                            &mut row,
                            &mut cell_blocks,
                        )?;
                        // markitai: a plain paragraph may turn out to be a
                        // heading set by hand.
                        let plain = self.emit_paragraph(
                            &pap,
                            inlines,
                            &mut blocks,
                            &mut list_run,
                            &mut styled,
                            !objects.is_empty(),
                        );
                        if plain && let Some(looks) = looks.as_deref_mut() {
                            looks.paragraph(blocks.len() - 1, size);
                        }
                        // markitai: or an item of a list typed by hand.
                        if plain && let Some(lists) = lists.as_deref_mut() {
                            let indent = Indent {
                                left: pap.effective.left.unwrap_or(0),
                                first_line: pap.effective.first_line.unwrap_or(0),
                            };
                            lists.paragraph(blocks.len() - 1, indent);
                        }
                        // An embedded table belongs to its source paragraph,
                        // including a paragraph inside a list item.
                        if !objects.is_empty() {
                            styled.flush(&mut blocks);
                            if let Some(entry) = list_run.entries.last_mut() {
                                entry.blocks.append(&mut objects);
                            } else {
                                blocks.append(&mut objects);
                            }
                        }
                    }
                }
                '\u{b}' => para.push_inline(Inline::LineBreak),
                '\u{8}' => {
                    if self.pictures.contains(i) {
                        if !self.fields.exposes(i) || !self.object_props(fc, i).is_special() {
                            self.object_warning(i, "picture anchor is hidden by its field or lacks CFSpec; data not read");
                        } else if let Some(image) = self.pictures.image_at(i, &self.assets)? {
                            // markitai: a floating picture's `\u{8}` anchor can sit mid-word
                            // or at a paragraph edge; emitting it as a trailing paragraph
                            // block (like floating textboxes) keeps prose intact unless it
                            // is inside an active field result (e.g. a hyperlinked picture).
                            if para.fields.is_empty() {
                                para.objects.push(Block::Paragraph(vec![image]));
                            } else {
                                para.push_inline(image);
                            }
                        } else {
                            self.object_warning(
                                i,
                                "anchored picture has no supported, consistent image payload",
                            );
                        }
                    }

                    if let Some(&(lo, hi)) = self.textboxes.ranges.get(&i) {
                        if !self.fields.exposes(i) {
                            self.object_warning(i, "textbox anchor is inside an instruction, private or inconsistent field; data not read");
                        } else if !self.object_props(fc, i).is_special() {
                            self.object_warning(i, "textbox anchor lacks CFSpec; data not read");
                        } else {
                            let blocks = self.build_blocks_impl(lo, hi, None, None, true)?;
                            match para.fields.last_mut() {
                                Some(field) if field.frame.in_result => {
                                    field.objects.extend(blocks)
                                }
                                Some(_) => {}
                                None => para.objects.extend(blocks),
                            }
                        }
                    }
                }
                '\u{13}' => para.field_begin(),
                '\u{14}' => {
                    para.field_separate(self.fields.exposes(i));
                    if para.overflow_depth == 0
                        && para.fields.iter().rev().skip(1).all(|field| field.frame.in_result)
                        && let Some(field) = para.fields.last_mut()
                    {
                        field.objects.extend(self.object_at(fc, i, &field.frame.instr)?);
                    }
                }
                '\u{15}' => para.field_end(),
                '\t' => {
                    let style = self.char_style(fc, i);
                    // markitai: the body's text keeps its tabs until the
                    // lists typed by hand are found (`tabs::finish` writes
                    // them back as spaces); elsewhere a tab is a space.
                    if lists.is_some() && para.shows_text() {
                        para.push_inline(tabs::tab(style.0));
                    } else {
                        para.push_char(' ', style);
                    }
                }
                '\u{1e}' => {
                    let style = self.char_style(fc, i);
                    // markitai: visible text and its size.
                    if para.shows_text()
                        && let Some(looks) = looks.as_deref_mut()
                    {
                        let size = self.char_size(fc, i, &mut size_cache);
                        looks.text(&mut para_size, size, "-");
                    }
                    para.push_char('-', style);
                }
                // Inline picture special character: extract the payload
                // pointed at by sprmCPicLocation.
                //
                // markitai: the object replacement character U+FFFC is the
                // same mark where macOS's exporter (TextEdit, `textutil`)
                // writes a picture; its file holds no picture data, so it
                // reads as nothing instead of a visible stray character, and
                // a file that does hold the data gives the picture.
                '\u{1}' if !para.shows_text() => {
                    if para.overflow_depth == 0
                        && let Some(field) = para.fields.last_mut()
                    {
                        field.frame.form = self.form_at(i);
                        if field.data_link.is_none() {
                            field.data_link = self.hyperlink_at(fc, i);
                        }
                    }
                }
                '\u{1}' | '\u{fffc}' => {
                    if let Some(image) = self.picture_at(fc)? {
                        para.push_inline(image);
                    }
                }
                '\u{2}' | '\u{5}' | '\u{1f}' => {}
                c if c.is_control() => {}
                c => {
                    let style = self.char_style(fc, i);
                    // markitai: visible text and its size.
                    if !c.is_whitespace()
                        && para.shows_text()
                        && let Some(looks) = looks.as_deref_mut()
                    {
                        let size = self.char_size(fc, i, &mut size_cache);
                        looks.text(&mut para_size, size, c.encode_utf8(&mut [0; 4]));
                    }
                    para.push_char(c, style);
                }
            }
            i += 1;
        }
        let (inlines, objects) = para.finish();
        cell_styled.flush(&mut cell_blocks);
        Self::flush_table(&mut blocks, &mut table_rows, &mut row, &mut cell_blocks)?;
        if !inlines_are_empty(&inlines) {
            styled.flush(&mut blocks);
            list_run.flush(&mut blocks);
            blocks.push(Block::Paragraph(inlines));
        }
        styled.flush(&mut blocks);
        list_run.flush(&mut blocks);
        blocks.extend(objects);
        Ok(blocks)
    }

    /// Data of the OLE object named by this field separator, never by
    /// ObjectPool enumeration. Piece properties override direct CHPX.
    fn object_at(
        &self,
        fc: u32,
        index: usize,
        instruction: &str,
    ) -> Result<Vec<Block>, ConvertError> {
        let Some(id) = self.object_props(fc, index).storage() else {
            return Ok(Vec::new());
        };
        if !self.fields.exposes(index) {
            self.object_warning(index, "field or ancestor result is private, an instruction or inconsistent; stored data not read");
            return Ok(Vec::new());
        }
        let Some(field) = self.fields.at_separator.get(&index) else {
            return Ok(Vec::new());
        };
        let mut reader = self.objects.borrow_mut();
        let Some(objects) = reader.as_mut() else {
            return Ok(Vec::new());
        };
        objects.blocks(id, instruction, *field, self.text.cps[index])
    }

    /// markitai: decode a `[MS-OSHARED]` `Hyperlink Object` anchored at a
    /// `\u{1}` field-instruction character pointing into the `Data` stream.
    fn hyperlink_at(&self, fc: u32, index: usize) -> Option<LinkTarget> {
        let offset = self.object_props(fc, index).form_offset()?;
        decode_data_hyperlink(self.data.get(offset..)?)
    }

    fn object_props(&self, fc: u32, index: usize) -> sprm::ObjectProps {
        let mut props = sprm::ObjectProps::default();
        if let Some(run) = self.chpx.lookup(fc) {
            props.apply(&run.chpx);
        }
        if let Some(&piece) = self.text.piece_of.get(index)
            && let Some(prm) = self.piece_prm(piece as usize)
        {
            props.apply(prm);
        }
        props
    }

    fn object_warning(&self, index: usize, message: &str) {
        if let Some(objects) = self.objects.borrow_mut().as_mut() {
            objects.warn(self.text.cps[index], message);
        }
    }

    /// Effective character style in specification order: paragraph/character
    /// style chain -> CHPX (toggles vs the style base) -> piece Prm.
    ///
    /// markitai: with the superscript or subscript position (`sprmCIss`) in
    /// the same order, the character style's chain before the paragraph
    /// style's, as for the text size.
    fn char_style(&self, fc: u32, char_index: usize) -> (Style, Option<Script>) {
        let para_istd = self.papx.lookup(fc).map(|p| p.istd).unwrap_or(0);
        let chpx = self.chpx.lookup(fc).map(|p| p.chpx.as_slice()).unwrap_or(&[]);
        let char_istd = chpx_istd(chpx);
        let istd = char_istd.unwrap_or(para_istd);
        let base = self.stylesheet.get(istd).chp;
        let mut style = apply_chpx(chpx, base, base);
        let mut iss = char_istd
            .and_then(|istd| self.stylesheet.get(istd).iss)
            .or(self.stylesheet.get(para_istd).iss);
        iss = sprm::chpx_iss(chpx).or(iss);
        if let Some(&piece_idx) = self.text.piece_of.get(char_index)
            && let Some(piece_prc) = self.piece_prm(piece_idx as usize)
        {
            style = apply_chpx(piece_prc, style, base);
            iss = sprm::chpx_iss(piece_prc).or(iss);
        }
        (style, iss.and_then(sprm::iss_script))
    }

    /// markitai: the effective text size, in the same order: the character
    /// style's, else the paragraph style's, then the CHPX's, then the piece
    /// Prm's; 10 points where nothing sets one. `cache` keeps the last
    /// answer, which holds while the character stays in the same CHPX and
    /// PAPX runs and piece.
    fn char_size(&self, fc: u32, char_index: usize, cache: &mut Option<SizeCache>) -> Size {
        let piece = self.text.piece_of.get(char_index).copied();
        if let Some(hit) = *cache
            && hit.piece == piece
            && (hit.chpx.0..hit.chpx.1).contains(&fc)
            && (hit.papx.0..hit.papx.1).contains(&fc)
        {
            return hit.size;
        }
        let chpx_run = self.chpx.run_at(fc);
        let papx_run = self.papx.run_at(fc);
        let para_istd = papx_run.map(|run| run.props.istd).unwrap_or(0);
        let chpx = chpx_run.map(|run| run.props.chpx.as_slice()).unwrap_or(&[]);
        let mut size = chpx_istd(chpx)
            .and_then(|istd| self.stylesheet.get(istd).size)
            .or(self.stylesheet.get(para_istd).size)
            .unwrap_or(20);
        if let Some(direct) = sprm::chpx_size(chpx) {
            size = direct;
        }
        if let Some(piece_idx) = piece
            && let Some(piece_prc) = self.piece_prm(piece_idx as usize)
            && let Some(direct) = sprm::chpx_size(piece_prc)
        {
            size = direct;
        }
        *cache = match (chpx_run, papx_run) {
            (Some(chpx), Some(papx)) => Some(SizeCache {
                chpx: (chpx.fc_start, chpx.fc_end),
                papx: (papx.fc_start, papx.fc_end),
                piece,
                size,
            }),
            _ => None,
        };
        size
    }

    fn piece_prm(&self, piece_idx: usize) -> Option<&[u8]> {
        let prc_idx = (*self.piece_prcs.get(piece_idx)?)?;
        self.prcs.get(prc_idx).map(Vec::as_slice)
    }

    /// Paragraph properties in specification order: style chain -> PAPX ->
    /// piece Prm.
    fn effective_pap(&self, fc: u32, char_index: usize) -> EffectivePap {
        let (istd, papx_delta) = match self.papx.lookup(fc) {
            Some(p) => (p.istd, p.pap.clone()),
            None => (0, PapDelta::default()),
        };
        let style = self.stylesheet.get(istd);
        let mut effective = style.pap.clone().merge(papx_delta);
        if let Some(&piece_idx) = self.text.piece_of.get(char_index)
            && let Some(prm) = self.piece_prm(piece_idx as usize)
        {
            let mut prm_delta = PapDelta::default();
            apply_pap_sprms(prm, &[], &mut prm_delta);
            effective = effective.merge(prm_delta);
        }
        EffectivePap { istd, effective }
    }

    /// markitai: true when the paragraph is a plain one, the last of `blocks`.
    fn emit_paragraph(
        &self,
        pap: &EffectivePap,
        inlines: Vec<Inline>,
        blocks: &mut Vec<Block>,
        list_run: &mut ListRun,
        styled: &mut StyledRun,
        has_objects: bool,
    ) -> bool {
        let style = self.stylesheet.get(pap.istd);
        // A styled container absorbs its blank paragraphs: they are the
        // blank lines of a code block.
        if let Some(block) = style.block {
            list_run.flush(blocks);
            styled.push(block, inlines, blocks);
            return false;
        }
        // markitai: an empty paragraph after a list closes it, as before,
        // unless an item's continuation follows.
        if inlines_are_empty(&inlines) && !has_objects {
            styled.flush(blocks);
            if list_run.entries.is_empty() {
                list_run.flush(blocks);
            } else {
                list_run.gap = true;
            }
            return false;
        }
        let heading = style.heading.or(pap.effective.outline.flatten());
        if let Some(level) = heading {
            styled.flush(blocks);
            list_run.flush(blocks);
            let mut content = inlines;
            rebase_emphasis(&mut content, style.chp);
            // A numbered heading advances its sequence and keeps its number
            // visible - headings have no native numbering in the output.
            if let Some(label) = self.heading_label(pap) {
                content.insert(0, Inline::Text { text: label, style: Style::PLAIN });
            }
            blocks.push(Block::Heading { level, anchor: None, content });
            return false;
        }
        // markitai: where its lines start, for the list before it.
        let left = pap.effective.left.unwrap_or(0);
        let mut unmarked = None;
        // ilfo 0xF801 marks a paragraph whose list numbering is suppressed.
        let ilfo = pap.effective.ilfo.unwrap_or(0);
        if ilfo != 0 && ilfo != 0xF801 {
            let ilvl = pap.effective.ilvl.unwrap_or(0) as usize;
            let fallback;
            let list = match self.lists.get(ilfo) {
                Some(list) => list,
                None => {
                    fallback = ListDef::unknown(ilfo);
                    &fallback
                }
            };
            let def = &list.levels[ilvl.min(LEVELS - 1)];
            if let Some(marker) = def.marker {
                let (number, label) = if marker.ordered() {
                    self.counters.borrow_mut().next(ilfo, list, ilvl)
                } else {
                    (0, None)
                };
                styled.flush(blocks);
                if list_run.gap {
                    list_run.flush(blocks);
                }
                list_run.entries.push(ListEntry {
                    level: ilvl,
                    key: ListKey { instance: list.lsid as u64, marker },
                    number,
                    label,
                    blocks: vec![Block::Paragraph(inlines)],
                    indent: Some(left),
                    continues: false,
                });
                return false;
            }
            // Marker "none": numbering suppressed, plain paragraph.
            // markitai: one after an item of the list continues it.
            unmarked = Some(ilvl);
        }
        // markitai: a paragraph set in as far as an item's text, or numbered
        // at a level that shows no marker, continues the item (see
        // `crate::shared::list`).
        let continues = match unmarked {
            Some(level) => unmarked_level(&list_run.entries, level),
            None => continuation_level(&list_run.entries, left, list_run.body_left),
        };
        if let Some(level) = continues {
            list_run.entries.push(ListEntry::continuation(level, vec![Block::Paragraph(inlines)]));
            list_run.gap = false;
            return false;
        }
        styled.flush(blocks);
        list_run.flush(blocks);
        list_run.body_left = left;
        blocks.push(Block::Paragraph(inlines));
        true
    }

    /// Emit one paragraph into the current table cell. Styled runs are
    /// scoped to the cell and are flushed before ordinary cell content.
    fn emit_cell_paragraph(
        &self,
        pap: &EffectivePap,
        inlines: Vec<Inline>,
        blocks: &mut Vec<Block>,
        styled: &mut StyledRun,
    ) {
        if let Some(block) = self.stylesheet.get(pap.istd).block {
            styled.push(block, inlines, blocks);
        } else {
            styled.flush(blocks);
            if !inlines_are_empty(&inlines) {
                blocks.push(Block::Paragraph(inlines));
            }
        }
    }

    /// Extract the inline picture whose PICF + OfficeArt data the character's
    /// CHPX points at (`sprmCPicLocation`), retaining it as an asset.
    /// Unsupported or unreachable payloads degrade with a log.
    fn picture_at(&self, fc: u32) -> Result<Option<Inline>, ConvertError> {
        let Some(offset) = self.chpx.lookup(fc).and_then(|p| sprm::chpx_pic_location(&p.chpx))
        else {
            return Ok(None);
        };
        let offset = offset as usize;
        let Some(lcb) = get_u32(&self.data, offset).map(|v| v as usize) else {
            return Ok(None);
        };
        let Some(cb_header) = get_u16(&self.data, offset + 4).map(|v| v as usize) else {
            return Ok(None);
        };
        let Some(picf) = self.data.get(offset..offset.saturating_add(lcb)) else {
            log::debug!("picture data out of bounds in the Data stream");
            return Ok(None);
        };
        let art = &picf[cb_header.min(picf.len())..];
        let Some(blip) =
            crate::shared::officeart::first_blip(art, limits::MAX_ENTRY_BYTES as usize)
        else {
            log::debug!("skipping picture with no supported blip payload");
            return Ok(None);
        };
        let part = format!("data/pic{offset}.{}", blip.extension);
        let id = self.assets.borrow_mut().add(blip.media_type.to_string(), part, &blip.bytes)?;
        Ok(Some(Inline::Image { alt: String::new(), source: ImageSource::Asset(id) }))
    }

    /// The visible number label of a numbered heading paragraph, with its
    /// trailing separator; advances the list sequence.
    fn heading_label(&self, pap: &EffectivePap) -> Option<String> {
        let ilfo = pap.effective.ilfo.unwrap_or(0);
        if ilfo == 0 || ilfo == 0xF801 {
            return None;
        }
        let ilvl = pap.effective.ilvl.unwrap_or(0) as usize;
        let list = self.lists.get(ilfo)?;
        let def = &list.levels[ilvl.min(LEVELS - 1)];
        let marker = def.marker?;
        if !marker.ordered() {
            return None;
        }
        let (number, label) = self.counters.borrow_mut().next(ilfo, list, ilvl);
        Some(format!("{} ", label.unwrap_or_else(|| marker.label(number))))
    }

    fn flush_table(
        blocks: &mut Vec<Block>,
        table_rows: &mut Vec<DocRow>,
        row: &mut Vec<Vec<Block>>,
        cell_blocks: &mut Vec<Block>,
    ) -> Result<(), ConvertError> {
        // (associated fn, no self)
        if !cell_blocks.is_empty() {
            row.push(std::mem::take(cell_blocks));
        }
        if !row.is_empty() {
            table_rows.push(DocRow { cells: std::mem::take(row), tap: None });
        }
        if table_rows.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(table_rows).into_iter().map(DocRow::into_grid_row).collect();
        if let Some(block) = build_edge_table(rows)? {
            blocks.push(block);
        }
        Ok(())
    }
}

/// One accumulated table row: cell contents plus the TAP from the row-end
/// mark (absent for rows without `sprmTDefTable`).
struct DocRow {
    cells: Vec<Vec<Block>>,
    tap: Option<Tap>,
}

impl DocRow {
    fn into_grid_row(self) -> GridRow {
        let header = self.tap.as_ref().is_some_and(|t| t.header);
        let tap = self.tap.unwrap_or_default();
        let cells = self
            .cells
            .into_iter()
            .enumerate()
            .map(|(k, blocks)| {
                let tc = tap.cells.get(k).copied().unwrap_or_default();
                // Without a TAP boundary, a synthetic index-based edge keeps
                // the flat column behavior.
                let right =
                    tap.boundaries.get(k + 1).map(|&b| b as i64).unwrap_or((k as i64 + 1) * 1000);
                let prop = CellProp {
                    merge_first: tc.horz_first,
                    merge_cont: tc.horz_cont,
                    vmerge_first: tc.vert_restart,
                    vmerge_cont: tc.vert_cont,
                    right,
                };
                (blocks, prop)
            })
            .collect();
        GridRow { cells, header }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::numbering::NumberText;
    use lists::LevelDef;

    #[test]
    fn compressed_ascii_preserves_every_code_page_and_position() {
        let bytes: Vec<_> = (0u8..=127).collect();
        for lid in (0..=0x3ff).chain([0x0404, 0x0c04, 0x1404, 0x7c04]) {
            let enc = lid_encoding(lid);
            let pieces = [Piece {
                cp_start: 0,
                cp_end: bytes.len(),
                fc: 0,
                compressed: true,
                prm_prc: None,
            }];
            let text = extract_text(&bytes, &pieces, bytes.len(), enc);
            let (expected, errors) = enc.decode_without_bom_handling(&bytes);
            assert!(!errors);
            assert!(text.chars.iter().copied().eq(expected.chars()));
            assert!(text.fcs.iter().copied().eq(0..128));
            assert!(text.cps.iter().copied().eq(0..128));
            assert_eq!(text.piece_of, [0; 128]);
        }
    }

    #[test]
    fn mixed_word_pieces_keep_lead_byte_and_surrogate_positions() {
        // A Shift-JIS trail byte can itself look like ASCII (0x40).
        let bytes = [
            0, b'X', 0x81, 0x40, b'Y', 0x81, // compressed, ends with a truncated lead
            0x3d, 0xd8, 0x00, 0xde, b'Z', 0, 0, 0xd8, // pair, BMP letter, lone surrogate
        ];
        let pieces = [
            Piece { cp_start: 0, cp_end: 5, fc: 1, compressed: true, prm_prc: None },
            Piece { cp_start: 5, cp_end: 9, fc: 6, compressed: false, prm_prc: None },
        ];
        let text = extract_text(&bytes, &pieces, 9, lid_encoding(0x11));
        assert_eq!(text.chars, ['X', '\u{3000}', 'Y', '\u{fffd}', '\u{1f600}', 'Z', '\u{fffd}']);
        assert_eq!(text.fcs, [1, 2, 4, 5, 6, 10, 12]);
        assert_eq!(text.cps, [0, 1, 3, 4, 5, 7, 8]);
        assert_eq!(text.piece_of, [0, 0, 0, 0, 1, 1, 1]);
    }

    fn list(lsid: u32) -> ListDef {
        let mut levels: [LevelDef; LEVELS] = std::array::from_fn(|_| LevelDef::default());
        levels[0].marker = Some(MarkerKind::Decimal);
        levels[1].marker = Some(MarkerKind::LowerAlpha);
        ListDef { lsid, levels, start_override: [None; LEVELS] }
    }

    #[test]
    fn shared_lsid_continues_across_ilfos() {
        let mut c = Counters::default();
        let l = list(7);
        assert_eq!(c.next(1, &l, 0).0, 1);
        assert_eq!(c.next(2, &l, 0).0, 2);
    }

    #[test]
    fn first_use_override_restarts_the_shared_sequence() {
        let mut c = Counters::default();
        let l = list(7);
        let mut over = list(7);
        over.start_override[0] = Some(10);
        assert_eq!(c.next(1, &l, 0).0, 1);
        assert_eq!(c.next(1, &l, 0).0, 2);
        assert_eq!(c.next(2, &over, 0).0, 10); // fires on first use only
        assert_eq!(c.next(2, &over, 0).0, 11);
        assert_eq!(c.next(1, &l, 0).0, 12); // same lsid: sequence is shared
    }

    #[test]
    fn no_restart_level_survives_shallower_items() {
        let mut c = Counters::default();
        let mut l = list(7);
        l.levels[1].restart = Some(0); // fNoRestart, never restart
        assert_eq!(c.next(1, &l, 0).0, 1);
        assert_eq!(c.next(1, &l, 1).0, 1);
        assert_eq!(c.next(1, &l, 0).0, 2);
        assert_eq!(c.next(1, &l, 1).0, 2); // continues past the level-0 item
        let restarting = list(8);
        assert_eq!(c.next(3, &restarting, 0).0, 1);
        assert_eq!(c.next(3, &restarting, 1).0, 1);
        assert_eq!(c.next(3, &restarting, 0).0, 2);
        assert_eq!(c.next(3, &restarting, 1).0, 1); // default rule restarts
    }

    #[test]
    fn restart_limit_distinguishes_trigger_levels() {
        let mut c = Counters::default();
        let mut l = list(7);
        l.levels[2].marker = Some(MarkerKind::Decimal);
        l.levels[2].restart = Some(2); // restart only after levels 0 or 1
        assert_eq!(c.next(1, &l, 2).0, 1);
        c.next(1, &l, 1); // level 1 < 2: triggers a restart
        assert_eq!(c.next(1, &l, 2).0, 1);
        assert_eq!(c.next(1, &l, 2).0, 2);
    }

    #[test]
    fn composite_label_renders_parent_numbers() {
        let mut c = Counters::default();
        let mut l = list(7);
        l.levels[1].pattern.text = vec![
            NumberText::Level(0),
            NumberText::Literal("-".into()),
            NumberText::Level(1),
            NumberText::Literal(")".into()),
        ];
        c.next(1, &l, 0);
        let (n, label) = c.next(1, &l, 1);
        assert_eq!(n, 1);
        assert_eq!(label.as_deref(), Some("1-a)"));
    }

    #[test]
    fn default_number_text_produces_no_label() {
        let mut c = Counters::default();
        let mut l = list(7);
        l.levels[0].pattern.text = vec![NumberText::Level(0), NumberText::Literal(".".into())];
        assert_eq!(c.next(1, &l, 0), (1, None));
    }

    #[test]
    fn prm0_decodes_modeled_sprms() {
        // isprm 0x55 = sprmCFBold (0x0835), val 0x01, fComplex clear.
        let prm = (0x55u16 << 1) | (0x01 << 8);
        assert_eq!(prm0_grpprl(prm), Some(vec![0x35, 0x08, 0x01]));
        // isprm 0x18 = sprmPFInTable (0x2416).
        let prm = (0x18u16 << 1) | (0x01 << 8);
        assert_eq!(prm0_grpprl(prm), Some(vec![0x16, 0x24, 0x01]));
        assert_eq!(prm0_grpprl((0x5E << 1) | (1 << 8)), Some(vec![0x3E, 0x2A, 1]));
        assert_eq!(prm0_grpprl(0x5E << 1), Some(vec![0x3E, 0x2A, 0]));
        // isprm 0x05 (sprmPJc) is outside the converted model.
        assert_eq!(prm0_grpprl(0x05 << 1), None);
    }

    #[test]
    fn indent_sprms_set_where_lines_start() {
        // markitai: sprmPDxaLeft (0x845E) and sprmPDxaLeft1 (0x8460) and
        // their Word 97 forms (0x840F, 0x8411), signed twips; a PAPX's
        // value overrides its style's.
        let sprm = |code: u16, twips: i16| {
            let mut grpprl = code.to_le_bytes().to_vec();
            grpprl.extend_from_slice(&twips.to_le_bytes());
            grpprl
        };
        let mut style = PapDelta::default();
        apply_pap_sprms(&[sprm(0x840F, 1440), sprm(0x8411, -360)].concat(), &[], &mut style);
        assert_eq!((style.left, style.first_line), (Some(1440), Some(-360)));
        let mut direct = PapDelta::default();
        apply_pap_sprms(&sprm(0x845E, 720), &[], &mut direct);
        let merged = style.merge(direct);
        assert_eq!((merged.left, merged.first_line), (Some(720), Some(-360)));
        let mut later = PapDelta::default();
        apply_pap_sprms(&sprm(0x8460, -720), &[], &mut later);
        assert_eq!(later.first_line, Some(-720));
    }

    #[test]
    fn tdef_table_parses_boundaries_and_merge_flags() {
        // sprmTDefTable operand: cb, 2 columns, 3 boundaries, 2 TC80s where
        // the second cell continues a vertical merge.
        let mut operand: Vec<u8> = Vec::new();
        operand.extend_from_slice(&0u16.to_le_bytes()); // cb (unused here)
        operand.push(2); // columns
        for b in [0i16, 4000, 8000] {
            operand.extend_from_slice(&b.to_le_bytes());
        }
        // TC80: tcgrf + wWidth + 4 borders.
        let tc80 = |tcgrf: u16| {
            let mut v = tcgrf.to_le_bytes().to_vec();
            v.extend_from_slice(&[0; 18]);
            v
        };
        operand.extend_from_slice(&tc80(0x3 << 5)); // vertMerge = fvmRestart
        operand.extend_from_slice(&tc80(0x1 << 5)); // vertMerge = fvmMerge
        let mut delta = PapDelta::default();
        let mut grpprl = vec![0x08, 0xD6]; // sprmTDefTable
        grpprl.extend_from_slice(&((operand.len() - 1) as u16).to_le_bytes());
        grpprl.extend_from_slice(&operand[2..]);
        apply_pap_sprms(&grpprl, &[], &mut delta);
        let tap = delta.tap.expect("TAP parsed");
        assert_eq!(tap.boundaries, vec![0, 4000, 8000]);
        assert!(tap.cells[0].vert_restart && !tap.cells[0].vert_cont);
        assert!(tap.cells[1].vert_cont && !tap.cells[1].vert_restart);
    }

    /// markitai: the body blocks of paragraphs with these properties and
    /// texts, one character position each, read from the main stream.
    fn assembled(paragraphs: &[(PapDelta, &str)]) -> Vec<Block> {
        let mut chars = Vec::new();
        let mut papx = Vec::new();
        for (pap, text) in paragraphs {
            let start = chars.len() as u32;
            chars.extend(text.chars());
            chars.push('\r');
            let props = RunProps { chpx: Vec::new(), istd: 0, pap: pap.clone() };
            papx.push(Run { fc_start: start, fc_end: chars.len() as u32, props });
        }
        let count = chars.len() as u32;
        let assembler = Assembler {
            text: TextStream {
                chars,
                fcs: (0..count).collect(),
                cps: (0..count).collect(),
                piece_of: vec![0; count as usize],
            },
            chpx: Runs::new(Vec::new()),
            papx: Runs::new(papx),
            stylesheet: Stylesheet::default(),
            lists: Lists::default(),
            prcs: Vec::new(),
            piece_prcs: vec![None],
            note_refs: HashMap::new(),
            counters: std::cell::RefCell::new(Counters::default()),
            data: Vec::new(),
            fields: objects::Fields::default(),
            textboxes: objects::Textboxes::default(),
            pictures: pictures::Pictures::default(),
            objects: std::cell::RefCell::new(None),
            assets: std::cell::RefCell::new(AssetSink::new()),
        };
        assembler.build_blocks(0, count as usize, None, None).unwrap()
    }

    #[test]
    fn a_paragraph_set_in_to_an_items_text_continues_the_item() {
        // markitai: an item's `sprmPDxaLeft` is where its text starts; a
        // paragraph after it set in as far continues it, an empty one in
        // between included, and body text at the margin does not.
        let item = |ilvl: u8, left: i32| PapDelta {
            ilfo: Some(1),
            ilvl: Some(ilvl),
            left: Some(left),
            first_line: Some(-360),
            ..PapDelta::default()
        };
        let at = |left: i32| PapDelta { left: Some(left), ..PapDelta::default() };
        let blocks = assembled(&[
            (at(0), "Before."),
            (item(0, 720), "One."),
            (at(720), "More of one."),
            (at(0), ""),
            (at(720), "After an empty paragraph."),
            (item(0, 720), "Two."),
            (item(1, 1440), "Two a."),
            (at(1440), "More of two a."),
            (at(720), "More of two."),
            (at(0), "After."),
            (at(720), "Indented after the body."),
        ]);
        assert_eq!(
            crate::shared::code::describe(&blocks),
            [
                "p:Before.",
                "list:p:One.;p:More of one.;p:After an empty paragraph.|p:Two.;list:p:Two a.;p:More of two a.;p:More of two.",
                "p:After.",
                "p:Indented after the body.",
            ]
        );
    }

    #[test]
    fn word_95_fib_reports_unsupported_instead_of_malformed() {
        use std::io::Write as _;
        let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        let mut wd = vec![0u8; 64];
        wd[0..2].copy_from_slice(&0xA5DCu16.to_le_bytes());
        wd[2..4].copy_from_slice(&0x0065u16.to_le_bytes());
        ole.create_stream("/WordDocument").unwrap().write_all(&wd).unwrap();
        let bytes = ole.into_inner().into_inner();
        let err = parse(&bytes).unwrap_err();
        assert!(matches!(err, ConvertError::Unsupported(_)), "{err:?}");
        assert!(err.to_string().contains("Word 6.0/95"), "{err}");
    }

    /// Build a `[MS-DOC]` `NilPICFAndBinData` + `[MS-OSHARED]` `Hyperlink`
    /// `URLMoniker` record for testing `Data`-stream hyperlink extraction.
    fn url_moniker_record(url: &str, location: Option<&str>, with_stdlink_clsid: bool) -> Vec<u8> {
        const STDLINK_CLSID: [u8; 16] = [
            0xD0, 0xC9, 0xEA, 0x79, 0xF9, 0xBA, 0xCE, 0x11, 0x8C, 0x82, 0x00, 0xAA, 0x00, 0x4B,
            0xA9, 0x0B,
        ];
        const URL_MONIKER_CLSID: [u8; 16] = [
            0xE0, 0xC9, 0xEA, 0x79, 0xF9, 0xBA, 0xCE, 0x11, 0x8C, 0x82, 0x00, 0xAA, 0x00, 0x4B,
            0xA9, 0x0B,
        ];
        let mut payload = Vec::new();
        if with_stdlink_clsid {
            payload.extend_from_slice(&STDLINK_CLSID);
        }
        payload.extend_from_slice(&2u32.to_le_bytes()); // streamVersion
        let flags: u32 = 0x03 | if location.is_some() { 0x08 } else { 0 };
        payload.extend_from_slice(&flags.to_le_bytes());
        payload.extend_from_slice(&URL_MONIKER_CLSID);
        let mut uri_bytes: Vec<u8> =
            url.encode_utf16().chain(std::iter::once(0)).flat_map(u16::to_le_bytes).collect();
        // Append the optional 24-byte trailing URLMoniker metadata to verify NUL termination.
        uri_bytes.extend_from_slice(&[0u8; 24]);
        payload.extend_from_slice(&(uri_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&uri_bytes);
        if let Some(loc) = location {
            let units: Vec<u16> = loc.encode_utf16().chain(std::iter::once(0)).collect();
            payload.extend_from_slice(&(units.len() as u32).to_le_bytes());
            payload.extend(units.into_iter().flat_map(u16::to_le_bytes));
        }
        let mut record = vec![0u8; 0x44];
        let lcb = (0x44 + payload.len()) as u32;
        record[0..4].copy_from_slice(&lcb.to_le_bytes());
        record[4..6].copy_from_slice(&0x44u16.to_le_bytes());
        record.extend_from_slice(&payload);
        record
    }

    #[test]
    fn legacy_doc_hyperlink_fields_parse_safely_with_guards() {
        // 1. Standard inline HYPERLINK field with switches and nested PAGE result.
        let blocks = assembled(&[
            (
                PapDelta::default(),
                "See \u{13} HYPERLINK \"https://example.org/legacy-archive\" \\o \"tip\" \u{14}Archive Guide\u{15} now.",
            ),
            (
                PapDelta::default(),
                "Mail \u{13} HYPERLINK \"mailto:ops@example.org\" \u{14}Ops\u{15} or \u{13} HYPERLINK \\l \"sec2\" \u{14}Section 2\u{15}.",
            ),
            // 2. Unsafe and broken schemes degrade to plain display text (no leakage).
            (
                PapDelta::default(),
                "\u{13} HYPERLINK \"javascript:alert(1)\" \u{14}BadJS\u{15} \
                 \u{13} HYPERLINK \"file:///etc/passwd\" \u{14}BadFile\u{15} \
                 \u{13} HYPERLINK \"C:\\\\Windows\\\\win.ini\" \u{14}BadDrive\u{15} \
                 \u{13} HYPERLINK \"https://\" \u{14}BadEmpty\u{15}",
            ),
            // 3. Repeated separator (0x14 twice) degrades to plain text.
            (
                PapDelta::default(),
                "\u{13} HYPERLINK \"https://example.org/dup\" \u{14}Dup\u{14}Sep\u{15}",
            ),
            // 4. Unclosed field never synthesizes a link or leaks instruction text.
            (
                PapDelta::default(),
                "Before \u{13} HYPERLINK \"https://example.org/unclosed\" \u{14}Unclosed",
            ),
            (PapDelta::default(), "Only \u{13} HYPERLINK \"https://example.org/no-sep\""),
            // 5. Nested HYPERLINK does not produce nested Inline::Link.
            (
                PapDelta::default(),
                "\u{13} HYPERLINK \"https://outer.example\" \u{14}\u{13} HYPERLINK \"https://inner.example\" \u{14}Inner\u{15}\u{15}",
            ),
        ]);
        let doc = Document { blocks, ..Document::default() };
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("[Archive Guide](https://example.org/legacy-archive)"), "{md}");
        assert!(md.contains("[Ops](mailto:ops@example.org)"), "{md}");
        assert!(md.contains("BadJS BadFile BadDrive BadEmpty"), "{md}");
        for forbidden in [
            "javascript:",
            "file://",
            "win.ini",
            "example.org/dup",
            "example.org/unclosed",
            "example.org/no-sep",
            "outer.example",
        ] {
            assert!(!md.contains(forbidden), "leaked {forbidden}: {md}");
        }
        assert!(md.contains("DupSep"), "{md}");
        assert!(md.contains("Before Unclosed"), "{md}");
        assert!(md.contains("[Inner](https://inner.example)"), "{md}");
    }

    #[test]
    fn legacy_doc_hyperlink_decodes_data_stream_url_moniker_and_rejects_unsafe() {
        // Data-stream Hyperlink Object fills in URL when instruction omits it.
        let mut data = url_moniker_record("https://example.org/from-data", Some("part1"), true);
        let unsafe_off = data.len() as u32;
        data.extend_from_slice(&url_moniker_record("javascript:evil()", None, false));

        let text_str = "Read \u{13} HYPERLINK \u{1}\u{14}Data Link\u{15} and \u{13} HYPERLINK \u{1}\u{14}Unsafe\u{15}.\r";
        let chars: Vec<char> = text_str.chars().collect();
        let anchors: Vec<usize> =
            chars.iter().enumerate().filter_map(|(i, &c)| (c == '\u{1}').then_some(i)).collect();
        let mk_chpx = |off: u32| {
            let mut g = vec![0x55, 0x08, 1, 0x06, 0x08, 1, 0x03, 0x6A];
            g.extend_from_slice(&off.to_le_bytes());
            g
        };
        let chpx = vec![
            Run {
                fc_start: anchors[0] as u32,
                fc_end: anchors[0] as u32 + 1,
                props: RunProps { chpx: mk_chpx(0), ..RunProps::default() },
            },
            Run {
                fc_start: anchors[1] as u32,
                fc_end: anchors[1] as u32 + 1,
                props: RunProps { chpx: mk_chpx(unsafe_off), ..RunProps::default() },
            },
        ];
        let count = chars.len() as u32;
        let assembler = Assembler {
            text: TextStream {
                chars,
                fcs: (0..count).collect(),
                cps: (0..count).collect(),
                piece_of: vec![0; count as usize],
            },
            chpx: Runs::new(chpx),
            papx: Runs::new(vec![Run { fc_start: 0, fc_end: count, props: RunProps::default() }]),
            stylesheet: Stylesheet::default(),
            lists: Lists::default(),
            prcs: Vec::new(),
            piece_prcs: vec![None],
            note_refs: HashMap::new(),
            counters: std::cell::RefCell::new(Counters::default()),
            data,
            fields: objects::Fields::default(),
            textboxes: objects::Textboxes::default(),
            pictures: pictures::Pictures::default(),
            objects: std::cell::RefCell::new(None),
            assets: std::cell::RefCell::new(AssetSink::new()),
        };
        let blocks = assembler.build_blocks(0, count as usize, None, None).unwrap();
        let doc = Document { blocks, ..Document::default() };
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("[Data Link](https://example.org/from-data#part1)"), "{md}");
        assert!(md.contains("and Unsafe."), "{md}");
        assert!(!md.contains("javascript:"), "{md}");
    }

    #[test]
    fn excessive_field_nesting_is_bounded_without_overflow_or_leak() {
        let mut s = String::new();
        for _ in 0..300 {
            s.push('\u{13}');
            s.push_str(" HYPERLINK \"https://deep.example\" ");
        }
        s.push('\u{14}');
        s.push_str("Deep");
        for _ in 0..300 {
            s.push('\u{15}');
        }
        s.push_str("After");
        let blocks = assembled(&[(PapDelta::default(), &s)]);
        let doc = Document { blocks, ..Document::default() };
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("After"), "{md}");
        assert!(!md.contains("deep.example"), "{md}");
    }
}
