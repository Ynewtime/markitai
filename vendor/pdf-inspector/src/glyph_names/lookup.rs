//! markitai: glyph name lookup backed by `lopdf::glyph_code_from_name` plus a
//! compact 451-entry delta table (overrides, extra ZapfDingbats/PDF names, and
//! tombstones for lopdf-only names). Eliminates the second ~70 KiB Adobe Glyph
//! List from the binary while remaining 100% identical to `GLYPH_TO_UNICODE`
//! (verified by all 248,737 probes in `tests`).

use core::cmp::Ordering;

use super::delta_names::DELTA_GLYPH_NAMES as DELTA;

const DELTA_COUNT: usize = DELTA.len();
const TOMBSTONE: u16 = 0xFFFF;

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
    while i < DELTA_COUNT {
        assert!(
            precedes(DELTA[i - 1].0.as_bytes(), DELTA[i].0.as_bytes()),
            "delta glyph names out of order"
        );
        i += 1;
    }
};

const NAME_BYTES_LEN: usize = {
    let mut total = 0;
    let mut i = 0;
    while i < DELTA_COUNT {
        total += DELTA[i].0.len();
        i += 1;
    }
    total
};

const _: () = assert!(NAME_BYTES_LEN <= u16::MAX as usize);

static NAME_BYTES: [u8; NAME_BYTES_LEN] = {
    let mut bytes = [0; NAME_BYTES_LEN];
    let mut at = 0;
    let mut i = 0;
    while i < DELTA_COUNT {
        let name = DELTA[i].0.as_bytes();
        let mut j = 0;
        while j < name.len() {
            bytes[at] = name[j];
            at += 1;
            j += 1;
        }
        i += 1;
    }
    bytes
};

static NAME_BOUNDS: [u16; DELTA_COUNT + 1] = {
    let mut bounds = [0; DELTA_COUNT + 1];
    let mut i = 0;
    while i < DELTA_COUNT {
        bounds[i + 1] = bounds[i] + DELTA[i].0.len() as u16;
        i += 1;
    }
    bounds
};

static CODES: [u16; DELTA_COUNT] = {
    let mut codes = [0; DELTA_COUNT];
    let mut i = 0;
    while i < DELTA_COUNT {
        codes[i] = DELTA[i].1;
        i += 1;
    }
    codes
};

#[inline]
fn delta_code_of(name: &[u8]) -> Option<u16> {
    let mut low = 0;
    let mut high = DELTA_COUNT;
    while low < high {
        let mid = low + (high - low) / 2;
        let candidate = &NAME_BYTES[NAME_BOUNDS[mid] as usize..NAME_BOUNDS[mid + 1] as usize];
        match candidate.cmp(name) {
            Ordering::Less => low = mid + 1,
            Ordering::Greater => high = mid,
            Ordering::Equal => return Some(CODES[mid]),
        }
    }
    None
}

/// The character of the glyph named `name`, if the list has that name.
pub(super) fn char_of(name: &[u8]) -> Option<char> {
    if let Some(code) = delta_code_of(name) {
        return if code == TOMBSTONE {
            None
        } else {
            char::from_u32(u32::from(code))
        };
    }
    lopdf::glyph_code_from_name(name).and_then(|code| char::from_u32(u32::from(code)))
}

#[cfg(test)]
mod tests {
    use super::super::{glyph_name_to_string, glyph_to_char, glyph_to_unicode, GLYPH_TO_UNICODE};
    use super::*;

    /// What the replaced map lookup gave: the list's character for `name`,
    /// with the overrides applied.
    fn listed(name: &[u8]) -> Option<char> {
        let name = std::str::from_utf8(name).ok()?;
        GLYPH_TO_UNICODE.get(name).copied()
    }

    #[test]
    fn every_listed_name_has_its_character() {
        assert_eq!(super::super::sorted_names::SORTED_GLYPH_NAMES.len(), GLYPH_TO_UNICODE.len());
        for (&name, &ch) in GLYPH_TO_UNICODE.iter() {
            assert_eq!(glyph_to_unicode(name), Some(ch), "{name}");
        }
    }

    /// Every prefix of each name, the name with a byte before or after it,
    /// with one byte changed by one, and with its letters' case flipped.
    #[test]
    fn changed_names_agree_with_the_listing() {
        let mut names: Vec<&str> = GLYPH_TO_UNICODE.keys().copied().collect();
        names.sort_unstable();
        let mut probes: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"\xff".to_vec(),
            b"\0".to_vec(),
            b"zzzzzzzz".to_vec(),
        ];
        for name in names {
            let name = name.as_bytes();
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
                    .map(|byte| {
                        if byte.is_ascii_alphabetic() {
                            byte ^ 0x20
                        } else {
                            *byte
                        }
                    })
                    .collect(),
            );
        }
        let mut names = 0;
        for probe in &probes {
            let expected = listed(probe);
            names += usize::from(expected.is_some());
            assert_eq!(
                char_of(probe),
                expected,
                "{}",
                String::from_utf8_lossy(probe)
            );
            if let Ok(text) = std::str::from_utf8(probe) {
                assert_eq!(glyph_to_unicode(text), expected, "{text}");
            }
        }
        // Some changes give another name (`A` → `B`, `Acute` → `acute`); the
        // counts were also computed independently from the list.
        assert_eq!((probes.len(), names), (248_737, 9_055));
    }

    /// `glyph_to_char` reads every listed name, also with a suffix, and
    /// `glyph_name_to_string` every one but the five joined by underscores
    /// (`f_f_i`), which it reads by their components.
    #[test]
    fn the_name_readers_find_every_listed_name() {
        let mut joined = 0;
        for (&name, &ch) in GLYPH_TO_UNICODE.iter() {
            assert_eq!(glyph_to_char(name), Some(ch), "{name}");
            assert_eq!(glyph_to_char(&format!("{name}.alt")), Some(ch), "{name}");
            if name.contains('_') {
                joined += 1;
            } else {
                assert_eq!(glyph_name_to_string(name), Some(ch.to_string()), "{name}");
            }
        }
        assert_eq!(joined, 5);
    }

    #[test]
    fn known_names() {
        assert_eq!(glyph_to_unicode("A"), Some('A'));
        assert_eq!(glyph_to_unicode("AE"), Some('\u{00C6}'));
        assert_eq!(glyph_to_unicode("controlNULL"), Some('\0'));
        assert_eq!(glyph_to_unicode("zukatakana"), Some('\u{30BA}'));
        assert_eq!(glyph_to_unicode("a1"), Some('\u{2701}'));
        // The local overrides.
        assert_eq!(glyph_to_unicode("C21"), Some('\u{2265}'));
        assert_eq!(glyph_to_unicode("C24"), Some('~'));
        assert_eq!(glyph_to_unicode(""), None);
        assert_eq!(glyph_to_unicode("Space"), None);
        // Encoded names and suffixes are read by `glyph_to_char`, not here.
        assert_eq!(glyph_to_unicode("uni0041"), None);
        assert_eq!(glyph_to_unicode("a.sc"), None);
    }
}
