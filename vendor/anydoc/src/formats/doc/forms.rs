//! Word binary form controls. [MS-DOC] §2.9.158 NilPICFAndBinData,
//! §2.9.78 FFData and §2.9.79 FFDataBits.
use super::{Assembler, get_u16, get_u32, utf16le_units};
use crate::shared::fields::{FormField, FormKind};

impl Assembler<'_> {
    pub(super) fn form_at(&self, anchor: usize) -> Option<FormField> {
        let &(begin, kind) = self.fields.forms.get(&anchor)?;
        let props = |i: usize| self.object_props(self.text.fcs[i], i);
        let offset = props(anchor).form_offset()?;
        if (begin..=anchor + 1).any(|i| props(i).is_hidden()) {
            return None;
        }
        let record = self.data.get(offset..)?;
        let length = get_u32(record, 0)? as usize;
        if get_u16(record, 4)? != 0x44 {
            return None;
        }
        decode(record.get(0x44..length)?, kind)
    }
}

fn word(data: &mut &[u8]) -> Option<u16> {
    let (bytes, rest) = data.split_first_chunk()?;
    *data = rest;
    Some(u16::from_le_bytes(*bytes))
}

/// Skip metadata, including help text and macro names, without decoding it.
fn skip_xstz(data: &mut &[u8], limit: usize) -> Option<()> {
    let count = usize::from(word(data)?);
    if count > limit {
        return None;
    }
    *data = data.get(count * 2..)?;
    (word(data)? == 0).then_some(())
}

fn decode(mut data: &[u8], kind: u8) -> Option<FormField> {
    if get_u32(data, 0)? != u32::MAX || get_u16(data, 6)? != 0 {
        return None;
    }
    let bits = get_u16(data, 4)?;
    let state = (bits >> 2) & 31;
    data = data.get(10..)?;
    skip_xstz(&mut data, 20)?;
    let default = word(&mut data)?;
    for limit in [0, 255, 138, 32, 32] {
        skip_xstz(&mut data, limit)?;
    }
    let mut entries = Vec::new();
    let kind = match (kind, bits & 0x8003) {
        (0x47, 1) if matches!(state, 0 | 1 | 25) && default <= 1 => FormKind::CheckBox,
        (0x53, 0x8002) if word(&mut data)? == 0xffff => {
            let count = word(&mut data)?;
            if count > 25
                || default >= count
                || (state != 25 && state >= count)
                || word(&mut data)? != 0
            {
                return None;
            }
            for _ in 0..count {
                let n = usize::from(word(&mut data)?);
                if n > 255 {
                    return None;
                }
                let (bytes, rest) = data.split_at_checked(2 * n)?;
                let text =
                    char::decode_utf16(utf16le_units(bytes)).collect::<Result<String, _>>().ok()?;
                if text.chars().any(char::is_control) {
                    return None;
                }
                entries.push(text);
                data = rest;
            }
            FormKind::DropDown
        }
        _ => return None,
    };
    Some(FormField {
        kind: Some(kind),
        result: (state != 25).then_some(i32::from(state)),
        default: Some(i32::from(default)),
        entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropdown_shows_only_the_selected_entry_and_rejects_a_broken_list() {
        let mut data = vec![0; 36];
        data[..6].copy_from_slice(&[255, 255, 255, 255, 6, 128]);
        data.extend([255, 255, 2, 0, 0, 0]);
        for item in ["First", "第二项"] {
            data.extend((item.encode_utf16().count() as u16).to_le_bytes());
            data.extend(item.encode_utf16().flat_map(u16::to_le_bytes));
        }
        let selected = |d: &[u8]| decode(d, 0x53).and_then(|f| f.shown(" FORMDROPDOWN "));
        assert_eq!(selected(&data).as_deref(), Some("第二项"));
        assert_eq!(decode(&data, 0x53).unwrap().shown("FORMCHECKBOX"), None);
        assert!((0..data.len()).all(|end| selected(&data[..end]).is_none()));
        data[4] = 2 | (25 << 2);
        assert_eq!(selected(&data).as_deref(), Some("First"));
        data[38] = 26;
        assert_eq!(selected(&data), None);
    }
}
