//! markitai: glyph name lookup by block-front-coded binary search.
//!
//! `sorted_names.rs`, generated from the `glyphs!` list by
//! `scripts/sorted_glyph_names.py`, holds every name with its code in byte
//! order. At compile time the list is checked to be strictly ascending and
//! packed into 16-entry front-coded blocks with 16-bit block offsets and a
//! parallel code array, so the table holds no pointers to relocate at load and
//! shared prefixes are not repeated.

use core::cmp::Ordering;

use super::sorted_names::SORTED_GLYPH_NAMES as NAMES;

const COUNT: usize = NAMES.len();
const BLOCK: usize = 16;
const BLOCKS: usize = COUNT.div_ceil(BLOCK);
const ESCAPE: u8 = 0xFF;

const fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Whether `a` sorts strictly before `b`, comparing bytes.
const fn precedes(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
        i += 1;
    }
    a.len() < b.len()
}

// Binary search needs strictly ascending names, which also rules out a name
// listed twice.
const _: () = {
    let mut i = 1;
    while i < COUNT {
        assert!(
            precedes(NAMES[i - 1].0.as_bytes(), NAMES[i].0.as_bytes()),
            "glyph names out of order; run scripts/sorted_glyph_names.py"
        );
        i += 1;
    }
};

const MAX_NAME_LEN: usize = {
    let mut max = 0;
    let mut i = 0;
    while i < COUNT {
        let len = NAMES[i].0.len();
        assert!(len > 0 && len <= u8::MAX as usize, "invalid glyph name length");
        if len > max {
            max = len;
        }
        i += 1;
    }
    max
};

const fn entry_header_len(prefix: usize, suffix_len: usize) -> usize {
    if prefix < 15 && suffix_len < 15 { 1 } else { 3 }
}

const STREAM_LEN: usize = {
    let mut total = 0;
    let mut i = 0;
    while i < COUNT {
        let name = NAMES[i].0.as_bytes();
        let prefix = if i % BLOCK == 0 {
            0
        } else {
            common_prefix_len(NAMES[i - 1].0.as_bytes(), name)
        };
        let suffix_len = name.len() - prefix;
        total += entry_header_len(prefix, suffix_len) + suffix_len;
        i += 1;
    }
    total
};

// `BLOCK_OFFSETS` holds 16-bit offsets into `STREAM`.
const _: () = assert!(STREAM_LEN <= u16::MAX as usize);

const PACKED: ([u8; STREAM_LEN], [u16; BLOCKS]) = {
    let mut stream = [0u8; STREAM_LEN];
    let mut offsets = [0u16; BLOCKS];
    let mut at = 0;
    let mut i = 0;
    while i < COUNT {
        if i % BLOCK == 0 {
            offsets[i / BLOCK] = at as u16;
        }
        let name = NAMES[i].0.as_bytes();
        let prefix = if i % BLOCK == 0 {
            0
        } else {
            common_prefix_len(NAMES[i - 1].0.as_bytes(), name)
        };
        let suffix_len = name.len() - prefix;
        if prefix < 15 && suffix_len < 15 {
            stream[at] = ((prefix as u8) << 4) | (suffix_len as u8);
            at += 1;
        } else {
            stream[at] = ESCAPE;
            stream[at + 1] = prefix as u8;
            stream[at + 2] = suffix_len as u8;
            at += 3;
        }
        let mut j = prefix;
        while j < name.len() {
            stream[at] = name[j];
            at += 1;
            j += 1;
        }
        i += 1;
    }
    assert!(at == STREAM_LEN);
    (stream, offsets)
};

static STREAM: [u8; STREAM_LEN] = PACKED.0;
static BLOCK_OFFSETS: [u16; BLOCKS] = PACKED.1;

/// The code of name `i`.
static CODES: [u16; COUNT] = {
    let mut codes = [0; COUNT];
    let mut i = 0;
    while i < COUNT {
        codes[i] = NAMES[i].1;
        i += 1;
    }
    codes
};

#[inline]
fn decode_entry(pos: &mut usize) -> (usize, &'static [u8]) {
    let tag = STREAM[*pos];
    *pos += 1;
    let (prefix, suffix_len) = if tag == ESCAPE {
        let p = STREAM[*pos] as usize;
        let s = STREAM[*pos + 1] as usize;
        *pos += 2;
        (p, s)
    } else {
        ((tag >> 4) as usize, (tag & 0x0F) as usize)
    };
    let suffix = &STREAM[*pos..*pos + suffix_len];
    *pos += suffix_len;
    (prefix, suffix)
}

#[inline]
fn block_head(block: usize) -> &'static [u8] {
    let mut pos = BLOCK_OFFSETS[block] as usize;
    let (prefix, suffix) = decode_entry(&mut pos);
    debug_assert_eq!(prefix, 0);
    suffix
}

/// The code of the glyph named `name`, if the list has that name.
pub(super) fn code_of(name: &[u8]) -> Option<u16> {
    if name.is_empty() || name.len() > MAX_NAME_LEN {
        return None;
    }
    let mut low = 0;
    let mut high = BLOCKS;
    while low < high {
        let mid = low + (high - low) / 2;
        match block_head(mid).cmp(name) {
            Ordering::Equal => return Some(CODES[mid * BLOCK]),
            Ordering::Less => low = mid + 1,
            Ordering::Greater => high = mid,
        }
    }
    if low == 0 {
        return None;
    }
    let block = low - 1;
    let start = block * BLOCK;
    let end = (start + BLOCK).min(COUNT);
    let mut pos = BLOCK_OFFSETS[block] as usize;
    let mut buf = [0u8; MAX_NAME_LEN];
    for &code in &CODES[start..end] {
        let (prefix, suffix) = decode_entry(&mut pos);
        let len = prefix + suffix.len();
        buf[prefix..len].copy_from_slice(suffix);
        match buf[..len].cmp(name) {
            Ordering::Equal => return Some(code),
            Ordering::Greater => return None,
            Ordering::Less => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::super::{Glyph, LISTED_GLYPH_NAMES};
    use super::*;

    /// What the replaced `match` returned for each name: the code of the
    /// name's first listing.
    fn listed() -> HashMap<&'static [u8], u16> {
        let mut listed = HashMap::new();
        for &(name, code) in LISTED_GLYPH_NAMES {
            listed.entry(name).or_insert(code);
        }
        listed
    }

    #[test]
    fn every_listed_name_has_its_code() {
        assert_eq!(COUNT, LISTED_GLYPH_NAMES.len());
        assert_eq!(listed().len(), COUNT);
        for &(name, code) in LISTED_GLYPH_NAMES {
            assert_eq!(
                Glyph::from_name(name),
                Some(Glyph(code)),
                "{}",
                String::from_utf8_lossy(name)
            );
        }
    }

    /// Every prefix of each name, the name with a byte before or after it,
    /// with one byte changed by one, and with its letters' case flipped.
    #[test]
    fn changed_names_agree_with_the_listing() {
        let listed = listed();
        let mut probes: Vec<Vec<u8>> = vec![Vec::new(), b"\xff".to_vec(), b"\0".to_vec(), b"zzzzzzzz".to_vec()];
        for &(name, _) in LISTED_GLYPH_NAMES {
            for end in 0..name.len() {
                probes.push(name[..end].to_vec());
            }
            for byte in [0, b'.', b'0', b'A', b'Z', b'_', b'a', b'z', 0x7f, 0xff] {
                probes.push([name, &[byte]].concat());
                probes.push([&[byte], name].concat());
            }
            for i in 0..name.len() {
                for delta in [1, u8::MAX] {
                    let mut changed = name.to_vec();
                    changed[i] = changed[i].wrapping_add(delta);
                    probes.push(changed);
                }
            }
            probes.push(
                name.iter()
                    .map(|byte| if byte.is_ascii_alphabetic() { byte ^ 0x20 } else { *byte })
                    .collect(),
            );
        }
        let mut names = 0;
        for probe in &probes {
            let expected = listed.get(probe.as_slice()).copied();
            names += usize::from(expected.is_some());
            assert_eq!(
                Glyph::from_name(probe).map(|glyph| glyph.0),
                expected,
                "{}",
                String::from_utf8_lossy(probe)
            );
        }
        // Some changes give another name (`A` → `B`, `Acute` → `acute`); the
        // counts were also computed independently from the list.
        assert_eq!((probes.len(), names), (251_701, 8_207));
    }

    #[test]
    fn known_names() {
        assert_eq!(Glyph::from_name(b"space"), Some(Glyph::space));
        assert_eq!(Glyph::from_name(b"A"), Some(Glyph(0x0041)));
        assert_eq!(Glyph::from_name(b"AEacute"), Some(Glyph(0x01fc)));
        assert_eq!(Glyph::from_name(b"wonmonospace"), Some(Glyph(0xffe6)));
        assert_eq!(Glyph::from_name(b"Space"), None);
        assert_eq!(Glyph::from_name(b"uni0041"), None);
    }
}
