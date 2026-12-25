//! Local Outlook compound-message reader. Attachment paths are data, never files to open.

use super::mail;
use crate::{Asset, Document, Error, Result};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf, is_separator};

const PROPERTIES: &str = "__properties_version1.0";
const MAX_INPUT: usize = 256 * 1024 * 1024;
const MAX_TOTAL_READ: u64 = 128 * 1024 * 1024;
const MAX_TEXT: u64 = 16 * 1024 * 1024;
const MAX_ATTACHMENT: u64 = 64 * 1024 * 1024;
const MAX_PROPERTIES: u64 = 1024 * 1024;
const MAX_SUBOBJECTS: usize = 1024;
const MAX_EMBEDDED_DEPTH: usize = 4;
const MAX_EMBEDDED_MESSAGES: usize = 64;
const MAX_MARKDOWN: usize = 32 * 1024 * 1024;
const RECIPIENT: &str = "__recip_version1.0_#";
const DISPLAY: [(u16, u32, &str); 3] = [(0x0e04, 1, "to"), (0x0e03, 2, "cc"), (0x0e02, 3, "bcc")];

fn error(message: impl std::fmt::Display) -> Error {
    Error::Conversion(format!("MSG conversion failed: {message}"))
}

#[derive(Default)]
struct Properties {
    recipient_count: Option<u32>,
    values: Vec<(u32, [u8; 8])>,
    ambiguous: HashSet<u16>,
}

impl Properties {
    fn parse(bytes: &[u8], header: usize) -> Result<Self> {
        Self::parse_inner(bytes, header, false)
    }

    fn parse_attachment(bytes: &[u8], header: usize) -> Result<Self> {
        Self::parse_inner(bytes, header, true)
    }

    fn parse_inner(bytes: &[u8], header: usize, attachment: bool) -> Result<Self> {
        if bytes.len() < header {
            return Err(error("property stream is shorter than its header"));
        }
        let (entries, remainder) = bytes[header..].as_chunks::<16>();
        let mut values: Vec<(u32, [u8; 8])> = Vec::with_capacity(entries.len());
        for entry in entries {
            let tag = u32::from_le_bytes(entry[..4].try_into().unwrap());
            let value: [u8; 8] = entry[8..16].try_into().unwrap();
            values.push((tag, value));
        }
        values.sort_unstable_by_key(|&(tag, _)| tag);
        let mut ambiguous: HashSet<u16> = HashSet::new();
        let mut write = 0usize;
        for i in 0..values.len() {
            let (tag, value) = values[i];
            if write > 0 && values[write - 1].0 == tag {
                if values[write - 1].1 != value {
                    let id = (tag >> 16) as u16;
                    if attachment && matches!(id, 0x7ffe | 0x3714) {
                        // A damaged classification cannot authorize dropping an
                        // original, but must not discard readable by-value data.
                        ambiguous.insert(id);
                    } else {
                        return Err(error(format!("conflicting property {tag:08X}")));
                    }
                }
            } else {
                values[write] = (tag, value);
                write += 1;
            }
        }
        values.truncate(write);
        // Some producers pad the stream past its final complete entry.
        if remainder.iter().any(|byte| *byte != 0) {
            return Err(error("truncated property entry"));
        }
        let recipient_count =
            (header == 32).then(|| u32::from_le_bytes(bytes[16..20].try_into().unwrap()));
        Ok(Self {
            values,
            ambiguous,
            recipient_count,
        })
    }

    fn get(&self, tag: u32) -> Option<&[u8; 8]> {
        self.values
            .binary_search_by_key(&tag, |&(t, _)| t)
            .ok()
            .map(|i| &self.values[i].1)
    }

    fn integer(&self, id: u16) -> Option<u32> {
        let value = self.get((u32::from(id) << 16) | 0x0003)?;
        Some(u32::from_le_bytes(value[..4].try_into().unwrap()))
    }

    fn time(&self, id: u16) -> Option<u64> {
        self.get((u32::from(id) << 16) | 0x0040)
            .map(|bytes| u64::from_le_bytes(*bytes))
    }

    fn typed(&self, id: u16, kind: u16) -> Option<&[u8; 8]> {
        if self.ambiguous.contains(&id) {
            return None;
        }
        let first = u32::from(id) << 16;
        let i = self.values.partition_point(|&(t, _)| t < first);
        let (tag, value) = self.values.get(i)?;
        if (*tag >> 16) as u16 != id {
            return None;
        }
        if self
            .values
            .get(i + 1)
            .is_some_and(|&(t, _)| (t >> 16) as u16 == id)
        {
            return None;
        }
        (*tag == (first | u32::from(kind))).then_some(value)
    }

    fn boolean(&self, id: u16) -> Option<bool> {
        let value = self.typed(id, 0x000b)?;
        match u16::from_le_bytes(value[..2].try_into().unwrap()) {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn has_id(&self, id: u16) -> bool {
        let first = u32::from(id) << 16;
        let i = self.values.partition_point(|&(t, _)| t < first);
        self.values
            .get(i)
            .is_some_and(|&(t, _)| (t >> 16) as u16 == id)
    }

    fn inline_candidate(&self) -> (bool, bool) {
        let hidden = self.boolean(0x7ffe);
        let flags = self
            .typed(0x3714, 0x0003)
            .map(|value| u32::from_le_bytes(value[..4].try_into().unwrap()));
        let invalid = (self.has_id(0x7ffe) && hidden.is_none())
            || (self.has_id(0x3714) && flags.is_none())
            || flags.is_some_and(|flags| flags & 0x5 == 0x5);
        // Hidden and rendered-in-HTML are independent properties. Neither a
        // missing property nor HTML-invisible data can imply a body-only image.
        let inline =
            hidden == Some(true) && flags.is_some_and(|flags| flags & 0x4 != 0 && flags & 0x1 == 0);
        (inline, invalid)
    }
}

const PROP_STREAM_KEY: u32 = u32::MAX;

fn parse_hex_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.len() != 8 {
        return None;
    }
    let mut val = 0u32;
    for &b in bytes {
        let d = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'f' => u32::from(b - b'a' + 10),
            b'A'..=b'F' => u32::from(b - b'A' + 10),
            _ => return None,
        };
        val = (val << 4) | d;
    }
    Some(val)
}

fn storage_key(dir: &str) -> Option<u32> {
    let s = dir.trim_matches(is_separator);
    if s.is_empty() {
        return Some(0);
    }
    if s.len() == 28 && s.as_bytes()[..20].eq_ignore_ascii_case(b"__recip_version1.0_#") {
        let n = parse_hex_u32(&s.as_bytes()[20..28])?;
        return (n < 0x4000_0000).then_some(0x4000_0000 | n);
    }
    if s.len() == 29 && s.as_bytes()[..21].eq_ignore_ascii_case(b"__attach_version1.0_#") {
        let n = parse_hex_u32(&s.as_bytes()[21..29])?;
        return (n < 0x4000_0000).then_some(0x8000_0000 | n);
    }
    None
}

/// CFB returns native paths. On Windows the root can be `/` while
/// the separator between a recipient or attachment and its stream is `\`.
fn split_entry(path: &str) -> Option<(u32, &str)> {
    let (dir, name) = path.rsplit_once(is_separator).unwrap_or(("", path));
    Some((storage_key(dir)?, name))
}

fn entry_name_key(name: &str) -> Option<u32> {
    let b = name.as_bytes();
    if b.len() == 20 && b[..12].eq_ignore_ascii_case(b"__substg1.0_") {
        let tag = parse_hex_u32(&b[12..20])?;
        return (tag != PROP_STREAM_KEY).then_some(tag);
    }
    if b.eq_ignore_ascii_case(PROPERTIES.as_bytes()) {
        return Some(PROP_STREAM_KEY);
    }
    None
}

fn pack_entry_key(storage: u32, prop: u32) -> u64 {
    (u64::from(storage) << 32) | u64::from(prop)
}

struct Reader<'a> {
    compound: cfb::CompoundFile<Cursor<&'a [u8]>>,
    total_read: u64,
    /// Sorted compact `(storage_key << 32 | prop_key, is_stream)` index collected
    /// during the entry-cap walk with zero per-entry String allocations.
    entries: Vec<(u64, bool)>,
    has_unindexed: bool,
    path_buf: String,
}

enum PropRead<T> {
    Present(T),
    Absent,
    ExceedsLimit,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() > MAX_INPUT {
            return Err(error("input exceeds the 256 MiB limit"));
        }
        let compound = cfb::CompoundFile::open(Cursor::new(bytes)).map_err(error)?;
        let mut count = 0usize;
        let mut entries = Vec::with_capacity(64);
        let mut has_unindexed = false;
        let mut has_top_properties = false;
        for entry in compound.walk() {
            count += 1;
            if count > 16384 {
                return Err(error("compound message exceeds the entry limit"));
            }
            let Some(path) = entry.path().to_str() else {
                has_unindexed = true;
                continue;
            };
            if let Some((sk, name)) = split_entry(path) {
                if let Some(pk) = entry_name_key(name) {
                    if sk == 0 && pk == PROP_STREAM_KEY && entry.is_stream() {
                        has_top_properties = true;
                    }
                    entries.push((pack_entry_key(sk, pk), entry.is_stream()));
                } else if !name.is_ascii() {
                    has_unindexed = true;
                }
            }
        }
        entries.sort_unstable_by_key(|&(k, _)| k);
        if !has_top_properties && !compound.is_stream(format!("/{PROPERTIES}")) {
            return Err(error("compound file has no top-level message properties"));
        }
        Ok(Self {
            compound,
            total_read: 0,
            entries,
            has_unindexed,
            path_buf: String::with_capacity(64),
        })
    }

    fn lookup_entry(&self, key: u64) -> Option<bool> {
        self.entries
            .binary_search_by_key(&key, |&(k, _)| k)
            .ok()
            .map(|i| self.entries[i].1)
    }

    fn read_prop_capped(
        &mut self,
        storage: &Path,
        id: u16,
        kind: u16,
        limit: u64,
    ) -> Result<PropRead<Vec<u8>>> {
        if !self.has_unindexed
            && let Some(dir) = storage.to_str()
            && let Some(sk) = storage_key(dir)
        {
            let tag = (u32::from(id) << 16) | u32::from(kind);
            match self.lookup_entry(pack_entry_key(sk, tag)) {
                None => return Ok(PropRead::Absent),
                Some(false) => {
                    return Err(error(format!(
                        "{} is not a stream",
                        storage
                            .join(format!("__substg1.0_{id:04X}{kind:04X}"))
                            .display()
                    )));
                }
                Some(true) => {
                    self.path_buf.clear();
                    self.path_buf.push_str(dir);
                    if !self.path_buf.ends_with(is_separator) {
                        self.path_buf.push('/');
                    }
                    let _ = write!(&mut self.path_buf, "__substg1.0_{id:04X}{kind:04X}");
                    let path = std::mem::take(&mut self.path_buf);
                    let res = self.read_unchecked_capped(Path::new(&path), limit);
                    self.path_buf = path;
                    return res;
                }
            }
        }
        let path = storage.join(format!("__substg1.0_{id:04X}{kind:04X}"));
        self.read_unchecked_capped(&path, limit)
    }

    fn read_prop(
        &mut self,
        storage: &Path,
        id: u16,
        kind: u16,
        limit: u64,
    ) -> Result<Option<Vec<u8>>> {
        match self.read_prop_capped(storage, id, kind, limit)? {
            PropRead::Present(bytes) => Ok(Some(bytes)),
            PropRead::Absent => Ok(None),
            PropRead::ExceedsLimit => Err(error(format!(
                "{} exceeds its {limit}-byte limit",
                storage
                    .join(format!("__substg1.0_{id:04X}{kind:04X}"))
                    .display()
            ))),
        }
    }

    fn read(&mut self, path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
        if !self.has_unindexed
            && let Some((sk, name)) = path.to_str().and_then(split_entry)
            && let Some(pk) = entry_name_key(name)
        {
            match self.lookup_entry(pack_entry_key(sk, pk)) {
                None => return Ok(None),
                Some(false) => return Err(error(format!("{} is not a stream", path.display()))),
                Some(true) => {}
            }
        }
        self.read_unchecked(path, limit)
    }

    fn read_unchecked(&mut self, path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
        match self.read_unchecked_capped(path, limit)? {
            PropRead::Present(bytes) => Ok(Some(bytes)),
            PropRead::Absent => Ok(None),
            PropRead::ExceedsLimit => Err(error(format!(
                "{} exceeds its {limit}-byte limit",
                path.display()
            ))),
        }
    }

    fn read_unchecked_capped(&mut self, path: &Path, limit: u64) -> Result<PropRead<Vec<u8>>> {
        let mut stream = match self.compound.open_stream(path) {
            Ok(stream) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(PropRead::Absent),
            Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => {
                return Err(error(format!("{} is not a stream", path.display())));
            }
            Err(e) => return Err(error(e)),
        };
        if stream.len() > limit {
            return Ok(PropRead::ExceedsLimit);
        }
        let remaining = MAX_TOTAL_READ.saturating_sub(self.total_read);
        if stream.len() > remaining {
            return Err(error("message exceeds the total decoded-stream budget"));
        }
        // Let CFB's direct read_to_end reserve only what the physical FAT/miniFAT
        // chain actually backs, never an unchecked directory-entry length.
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).map_err(error)?;
        self.total_read += bytes.len() as u64;
        Ok(PropRead::Present(bytes))
    }

    fn properties(&mut self, storage: &Path, header: usize) -> Result<Properties> {
        let bytes = self
            .read(&storage.join(PROPERTIES), MAX_PROPERTIES)?
            .ok_or_else(|| error(format!("{} has no properties stream", storage.display())))?;
        Properties::parse(&bytes, header)
    }

    fn attachment_properties(&mut self, storage: &Path) -> Result<Properties> {
        let bytes = self
            .read(&storage.join(PROPERTIES), MAX_PROPERTIES)?
            .ok_or_else(|| error(format!("{} has no properties stream", storage.display())))?;
        Properties::parse_attachment(&bytes, 8)
    }

    fn binary(&mut self, storage: &Path, id: u16, limit: u64) -> Result<Option<Vec<u8>>> {
        self.read_prop(storage, id, 0x0102, limit)
    }

    fn binary_capped(&mut self, storage: &Path, id: u16, limit: u64) -> Result<PropRead<Vec<u8>>> {
        self.read_prop_capped(storage, id, 0x0102, limit)
    }

    fn string_capped(
        &mut self,
        storage: &Path,
        id: u16,
        codepage: Option<u32>,
        warnings: &mut Vec<String>,
    ) -> Result<PropRead<String>> {
        match self.read_prop_capped(storage, id, 0x001F, MAX_TEXT)? {
            PropRead::Present(bytes) => {
                let text = unicode(&bytes)?;
                if !text.is_empty() {
                    return Ok(PropRead::Present(text));
                }
            }
            PropRead::ExceedsLimit => return Ok(PropRead::ExceedsLimit),
            PropRead::Absent => {}
        }
        match self.read_prop_capped(storage, id, 0x001E, MAX_TEXT)? {
            PropRead::Present(bytes) => {
                Ok(PropRead::Present(decode_ansi(&bytes, codepage, warnings)?))
            }
            PropRead::ExceedsLimit => Ok(PropRead::ExceedsLimit),
            PropRead::Absent => Ok(PropRead::Absent),
        }
    }

    fn string(
        &mut self,
        storage: &Path,
        id: u16,
        codepage: Option<u32>,
        warnings: &mut Vec<String>,
    ) -> Result<String> {
        if let Some(bytes) = self.read_prop(storage, id, 0x001F, MAX_TEXT)? {
            let text = unicode(&bytes)?;
            if !text.is_empty() {
                return Ok(text);
            }
        }
        let Some(bytes) = self.read_prop(storage, id, 0x001E, MAX_TEXT)? else {
            return Ok(String::new());
        };
        decode_ansi(&bytes, codepage, warnings)
    }

    fn objects_in(&self, parent: &Path, prefix: &str) -> Result<Vec<PathBuf>> {
        let mut objects = self
            .compound
            .read_storage(parent)
            .map_err(error)?
            .filter(|entry| entry.is_storage() && entry.name().starts_with(prefix))
            .map(|entry| entry.path().to_owned())
            .take(MAX_SUBOBJECTS + 1)
            .collect::<Vec<_>>();
        if objects.len() > MAX_SUBOBJECTS {
            return Err(error(format!(
                "more than {MAX_SUBOBJECTS} message subobjects"
            )));
        }
        objects.sort();
        Ok(objects)
    }
}

fn unicode(bytes: &[u8]) -> Result<String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(error("UTF-16 property has an odd byte length"));
    }
    let text = encoding_rs::UTF_16LE
        .decode_without_bom_handling_and_without_replacement(bytes)
        .ok_or_else(|| error("invalid UTF-16 property"))?;
    let trimmed = text
        .trim_start_matches('\u{feff}')
        .trim_end_matches('\0')
        .trim();
    if trimmed.len() == text.len() {
        Ok(text.into_owned())
    } else {
        Ok(trimmed.to_owned())
    }
}

fn codepage_encoding(codepage: u32) -> Option<&'static encoding_rs::Encoding> {
    let label = match codepage {
        65001 => "utf-8",
        932 => "shift_jis",
        936 => "gbk",
        949 => "euc-kr",
        950 => "big5",
        50220..=50222 => "iso-2022-jp",
        51932 => "euc-jp",
        51949 => "euc-kr",
        54936 => "gb18030",
        874 => "windows-874",
        1250 => "windows-1250",
        1251 => "windows-1251",
        1252 => "windows-1252",
        1253 => "windows-1253",
        1254 => "windows-1254",
        1255 => "windows-1255",
        1256 => "windows-1256",
        1257 => "windows-1257",
        1258 => "windows-1258",
        20866 => "koi8-r",
        21866 => "koi8-u",
        28592 => "iso-8859-2",
        28595 => "iso-8859-5",
        28597 => "iso-8859-7",
        28599 => "iso-8859-9",
        28605 => "iso-8859-15",
        _ => return None,
    };
    encoding_rs::Encoding::for_label(label.as_bytes())
}

fn decode_ansi(bytes: &[u8], codepage: Option<u32>, warnings: &mut Vec<String>) -> Result<String> {
    let end = bytes
        .iter()
        .rposition(|byte| *byte != 0)
        .map_or(0, |last| last + 1);
    let bytes = &bytes[..end];
    if let Some(codepage) = codepage {
        if codepage == 28591 {
            return Ok(bytes
                .iter()
                .map(|&byte| char::from(byte))
                .collect::<String>()
                .trim()
                .to_owned());
        }
        if codepage == 20127 && bytes.is_ascii() {
            return Ok(String::from_utf8_lossy(bytes).trim().to_owned());
        }
        if let Some(encoding) = codepage_encoding(codepage) {
            let (text, malformed) = encoding.decode_without_bom_handling(bytes);
            if !malformed {
                return Ok(text.trim().to_owned());
            }
            warnings.push(format!("MSG code page {codepage} could not decode a text property; UTF-8/Windows-1252 fallback was used."));
        } else {
            warnings.push(format!(
                "MSG code page {codepage} is unsupported; UTF-8/Windows-1252 fallback was used."
            ));
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return Ok(text.trim().to_owned());
    }
    // Windows-1252 maps every byte, so this fallback cannot fail.
    let (text, _) = encoding_rs::WINDOWS_1252.decode_without_bom_handling(bytes);
    Ok(text.trim().to_owned())
}

/// Exchange internal X.500 Distinguished Names stored in `PR_SENDER_EMAIL_ADDRESS`
/// (`0x0C1F`) or `PR_EMAIL_ADDRESS` (`0x3003`) when `ADDRTYPE` is `EX`.
fn is_x500_dn(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower.starts_with("/o=") || lower.starts_with("/ou=") || lower.contains("/cn=recipients/")
}

/// Extract an SMTP address from the `From:` line of `PR_TRANSPORT_MESSAGE_HEADERS`
/// (`0x007D`), when present.
fn transport_from_address(headers: &str) -> Option<String> {
    let mut from_line = String::new();
    let mut collecting = false;
    for raw in headers.lines() {
        let line = raw.trim_end_matches('\r');
        if collecting {
            if line.starts_with(' ') || line.starts_with('\t') {
                from_line.push(' ');
                from_line.push_str(line.trim());
                continue;
            }
            break;
        }
        if let Some((name, rest)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("from")
        {
            from_line.push_str(rest.trim());
            collecting = true;
        }
    }
    if from_line.is_empty() {
        return None;
    }
    if let Some((_, after)) = from_line.split_once('<')
        && let Some((addr, _)) = after.split_once('>')
    {
        let addr = addr.trim();
        if addr.contains('@') && !is_x500_dn(addr) {
            return Some(addr.to_owned());
        }
    }
    from_line
        .split_whitespace()
        .map(|tok| tok.trim_matches(|c: char| matches!(c, '<' | '>' | ',' | ';' | '"' | '\'')))
        .find(|tok| tok.contains('@') && !is_x500_dn(tok))
        .map(str::to_owned)
}

fn sender_header(
    reader: &mut Reader<'_>,
    root: &Path,
    codepage: Option<u32>,
    warnings: &mut Vec<String>,
) -> Result<String> {
    let raw_addr = reader.string(root, 0x0c1f, codepage, warnings)?;
    let mut smtp = String::new();
    for id in [0x5d01, 0x5d02] {
        if smtp.is_empty() {
            let candidate = reader.string(root, id, codepage, warnings)?;
            if !candidate.is_empty() && !is_x500_dn(&candidate) {
                smtp = candidate;
            }
        }
    }
    if smtp.is_empty() && !raw_addr.is_empty() && !is_x500_dn(&raw_addr) {
        smtp = raw_addr.clone();
    }
    if smtp.is_empty() {
        let representing = reader.string(root, 0x0065, codepage, warnings)?;
        if !representing.is_empty() && !is_x500_dn(&representing) {
            smtp = representing;
        }
    }
    if smtp.is_empty() {
        let transport = reader.string(root, 0x007d, codepage, warnings)?;
        if let Some(addr) = transport_from_address(&transport) {
            smtp = addr;
        }
    }
    let mut name = String::new();
    for id in [0x0c1a, 0x0042] {
        if name.is_empty() {
            let candidate = reader.string(root, id, codepage, warnings)?;
            if !candidate.is_empty() && !is_x500_dn(&candidate) {
                name = candidate;
            }
        }
    }
    Ok(if !smtp.is_empty() && !name.is_empty() {
        if name.eq_ignore_ascii_case(&smtp)
            || name
                .to_ascii_lowercase()
                .contains(&smtp.to_ascii_lowercase())
        {
            name
        } else {
            format!("{name} <{smtp}>")
        }
    } else if !smtp.is_empty() {
        smtp
    } else if !name.is_empty() {
        name
    } else {
        raw_addr
    })
}

// Large distribution lists sometimes already have every display name in
// the message. Use those same three headers only when their Unicode fields
// are present (including empty Cc/Bcc), their lengths agree and they account
// for every recipient storage. Never open a partial list of subobjects.
fn complete_distribution_list(
    reader: &Reader<'_>,
    properties: &Properties,
    display: &[String],
) -> Result<bool> {
    let Some(expected) = properties
        .recipient_count
        .filter(|&n| n as usize > MAX_SUBOBJECTS)
    else {
        return Ok(false);
    };
    let mut labels = 0;
    for ((id, _, _), value) in DISPLAY.into_iter().zip(display) {
        let Some(length) = properties.typed(id, 0x001f) else {
            return Ok(false);
        };
        let Ok(entry) = reader.compound.entry(format!("/__substg1.0_{id:04X}001F")) else {
            return Ok(false);
        };
        // The stream may itself include a trailing NUL. The variable
        // property size includes two additional bytes for Unicode.
        if !entry.is_stream()
            || u64::from(u32::from_le_bytes(length[..4].try_into().unwrap())) != entry.len() + 2
            || entry
                .len()
                .abs_diff(value.encode_utf16().count() as u64 * 2)
                > 2
        {
            return Ok(false);
        }
        if !value.is_empty() {
            for label in value.split(';') {
                if label.trim().is_empty() {
                    return Ok(false);
                }
                labels += 1;
            }
        }
    }
    Ok(labels == expected as usize
        && labels
            == reader
                .compound
                .read_storage("/")
                .map_err(error)?
                .filter(|entry| entry.is_storage() && entry.name().starts_with(RECIPIENT))
                .count())
}

fn recipient_headers(
    reader: &mut Reader<'_>,
    root: &Path,
    codepage: Option<u32>,
    warnings: &mut Vec<String>,
) -> Result<BTreeMap<u32, Vec<String>>> {
    let mut groups = BTreeMap::<u32, Vec<String>>::new();
    for path in reader.objects_in(root, RECIPIENT)? {
        let recipient = (|| {
            let properties = reader.properties(&path, 8)?;
            let kind = properties.integer(0x0c15).unwrap_or(1);
            let mut address = reader.string(&path, 0x39fe, codepage, warnings)?;
            if address.is_empty() {
                address = reader.string(&path, 0x3003, codepage, warnings)?;
            }
            let name = reader.string(&path, 0x3001, codepage, warnings)?;
            if is_x500_dn(&address) && !name.is_empty() {
                address.clear();
            }
            let display = if address.is_empty() || name.eq_ignore_ascii_case(&address) {
                name
            } else if name.is_empty() {
                address
            } else {
                format!("{name} <{address}>")
            };
            Ok::<_, Error>((kind, display))
        })();
        match recipient {
            Ok((kind, display)) if !display.is_empty() => {
                groups.entry(kind).or_default().push(display)
            }
            Ok(_) => {}
            Err(e) => warnings.push(format!(
                "MSG recipient {} could not be read: {e}",
                path.display()
            )),
        }
    }
    Ok(groups)
}

struct Attachment {
    asset: Asset,
    label: String,
    cid: String,
    inline_candidate: bool,
}

struct EmbeddedMessage {
    heading: String,
    markdown: String,
}

struct MessageAttachments {
    files: Vec<Attachment>,
    embedded: Vec<EmbeddedMessage>,
}

struct ExtractState {
    next_asset_index: usize,
    embedded_count: usize,
    remaining_markdown: usize,
    remaining_expanded_rtf: usize,
    budget_exceeded: bool,
    assets: Vec<Asset>,
    originals: HashSet<String>,
    warnings: Vec<String>,
}

impl Default for ExtractState {
    fn default() -> Self {
        Self {
            next_asset_index: 0,
            embedded_count: 0,
            remaining_markdown: MAX_MARKDOWN,
            remaining_expanded_rtf: MAX_MARKDOWN,
            budget_exceeded: false,
            assets: Vec::new(),
            originals: HashSet::new(),
            warnings: Vec::new(),
        }
    }
}

impl ExtractState {
    fn charge_markdown(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.remaining_markdown {
            self.budget_exceeded = true;
            return Err(error("rendered message exceeds the 32 MiB limit"));
        }
        self.remaining_markdown -= bytes;
        Ok(())
    }

    fn charge_expanded_rtf(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.remaining_expanded_rtf {
            self.budget_exceeded = true;
            return Err(error("expanded RTF body exceeds the 32 MiB limit"));
        }
        self.remaining_expanded_rtf -= bytes;
        Ok(())
    }
}

fn safe_name(name: &str, index: usize) -> String {
    format!("msg-{}-{}", index + 1, crate::output_name::attachment(name))
}

/// Strip directory prefixes and path-traversal segments (`../`, `..\`, leading
/// `/` or `\`, or multi-segment paths) from an attachment display label while
/// preserving single-component filenames (including a trailing `\` for
/// Markdown bracket escaping).
fn sanitize_display_name(raw: &str) -> String {
    let cleaned = raw
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        return String::new();
    }
    let has_traversal_or_dir = cleaned.contains('/')
        || cleaned.starts_with('\\')
        || cleaned
            .split(['/', '\\'])
            .any(|seg| matches!(seg.trim(), ".." | "."))
        || cleaned
            .split('\\')
            .filter(|seg| !seg.trim().is_empty())
            .count()
            > 1;
    if has_traversal_or_dir {
        cleaned
            .rsplit(['/', '\\'])
            .next()
            .map(str::trim)
            .filter(|seg| !seg.is_empty() && !matches!(*seg, "." | ".."))
            .unwrap_or("")
            .to_owned()
    } else {
        cleaned
    }
}

fn read_attachments(
    reader: &mut Reader<'_>,
    root: &Path,
    codepage: Option<u32>,
    depth: usize,
    state: &mut ExtractState,
) -> Result<MessageAttachments> {
    let mut files = Vec::new();
    let mut embedded = Vec::new();
    for (index, path) in reader
        .objects_in(root, "__attach_version1.0_#")?
        .into_iter()
        .enumerate()
    {
        enum Extracted {
            File(Attachment),
            Embedded(EmbeddedMessage),
        }
        let result = (|| {
            let properties = reader.attachment_properties(&path)?;
            let method = properties.integer(0x3705).unwrap_or(1);
            match method {
                1 => {
                    let mut raw_label =
                        reader.string(&path, 0x3707, codepage, &mut state.warnings)?;
                    if raw_label.is_empty() {
                        raw_label = reader.string(&path, 0x3704, codepage, &mut state.warnings)?;
                    }
                    let sanitized = sanitize_display_name(&raw_label);
                    let label = if sanitized.is_empty() {
                        format!("Attachment {}", index + 1)
                    } else {
                        sanitized
                    };
                    let cid = reader.string(&path, 0x3712, codepage, &mut state.warnings)?;
                    let bytes = reader
                        .binary(&path, 0x3701, MAX_ATTACHMENT)?
                        .ok_or_else(|| error("attachment has no by-value data stream"))?;
                    let asset_index = state.next_asset_index;
                    state.next_asset_index += 1;
                    let asset_source = if raw_label.is_empty() {
                        label.as_str()
                    } else {
                        raw_label.as_str()
                    };
                    let name = safe_name(asset_source, asset_index);
                    let (inline_candidate, invalid) = properties.inline_candidate();
                    if invalid {
                        state.warnings.push(format!(
                            "MSG attachment {} has invalid or conflicting inline classification; its original data was retained as a download.",
                            index + 1
                        ));
                    }
                    Ok::<_, Error>(Extracted::File(Attachment {
                        asset: Asset { name, bytes },
                        label,
                        cid,
                        inline_candidate,
                    }))
                }
                5 => {
                    if depth >= MAX_EMBEDDED_DEPTH {
                        return Err(error(format!(
                            "embedded message nesting exceeds maximum depth ({MAX_EMBEDDED_DEPTH})"
                        )));
                    }
                    if state.embedded_count >= MAX_EMBEDDED_MESSAGES {
                        return Err(error(format!(
                            "more than {MAX_EMBEDDED_MESSAGES} embedded messages"
                        )));
                    }
                    let embedded_root = path.join("__substg1.0_3701000D");
                    if !reader.compound.is_storage(&embedded_root) {
                        return Err(error(
                            "embedded message attachment has no PidTagAttachDataObject storage",
                        ));
                    }
                    state.embedded_count += 1;
                    let mut raw_label =
                        reader.string(&path, 0x3707, codepage, &mut state.warnings)?;
                    if raw_label.is_empty() {
                        raw_label = reader.string(&path, 0x3704, codepage, &mut state.warnings)?;
                    }
                    if raw_label.is_empty() {
                        raw_label = reader.string(&path, 0x3001, codepage, &mut state.warnings)?;
                    }
                    let (markdown, embedded_subject) =
                        render_message(reader, &embedded_root, codepage, depth + 1, None, state)?;
                    let mut label = sanitize_display_name(&raw_label);
                    if label.is_empty() {
                        label = sanitize_display_name(&embedded_subject);
                    }
                    let heading = if label.is_empty() {
                        "### Forwarded Message".to_owned()
                    } else {
                        format!("### Forwarded Message: {}", mail::safe_header(&label))
                    };
                    let wrap_overhead = embedded_wrap_overhead(&heading, &markdown);
                    state.charge_markdown(wrap_overhead)?;
                    Ok::<_, Error>(Extracted::Embedded(EmbeddedMessage { heading, markdown }))
                }
                _ => Err(error(format!(
                    "attachment method {method} is not supported (only by-value binary and embedded message attachments are extracted)"
                ))),
            }
        })();
        match result {
            Ok(Extracted::File(attachment)) => files.push(attachment),
            Ok(Extracted::Embedded(msg)) => embedded.push(msg),
            Err(e) if state.budget_exceeded => return Err(e),
            Err(e) => state.warnings.push(format!(
                "MSG attachment {} was not extracted: {e}",
                index + 1
            )),
        }
    }
    Ok(MessageAttachments { files, embedded })
}

/// An attachment name as a link label. Path traversal and directory prefixes
/// are stripped, controls and angle brackets are handled as in a header, and
/// brackets and backslashes are escaped so the Markdown link cannot break.
fn attachment_label(value: &str) -> String {
    mail::safe_header(&sanitize_display_name(value))
}

fn embedded_wrap_overhead(heading: &str, markdown: &str) -> usize {
    // `\n\n` + heading, plus `\n\n` and `> ` / `>` quoting per line when non-empty.
    let mut extra = heading.len().saturating_add(2);
    if !markdown.trim().is_empty() {
        extra = extra.saturating_add(2);
        for line in markdown.lines() {
            extra = extra.saturating_add(if line.trim().is_empty() { 1 } else { 2 });
        }
    }
    extra
}

fn push_quoted(out: &mut String, markdown: &str) {
    for (idx, line) in markdown.lines().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if line.trim().is_empty() {
            out.push('>');
        } else {
            out.push_str("> ");
            out.push_str(line);
        }
    }
}

fn filetime(value: u64) -> Option<String> {
    if value == 0 {
        return None;
    }
    let seconds = i64::try_from(value / 10_000_000)
        .ok()?
        .checked_sub(11_644_473_600)?;
    chrono::DateTime::from_timestamp(seconds, ((value % 10_000_000) * 100) as u32)
        .map(|date| date.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true))
}

/// Extract a compound Outlook message without Outlook, Python or external files.
#[cfg(test)]
pub(super) fn extract(bytes: &[u8]) -> Result<Document> {
    extract_with_attachments(bytes).map(|(document, _)| document)
}

pub(super) fn extract_with_attachments(bytes: &[u8]) -> Result<(Document, HashSet<String>)> {
    let mut reader = Reader::new(bytes)?;
    let mut metadata = serde_json::Map::new();
    let mut state = ExtractState::default();
    let (markdown, _) = render_message(
        &mut reader,
        Path::new("/"),
        None,
        0,
        Some(&mut metadata),
        &mut state,
    )?;
    metadata.insert("converter".into(), "native-msg".into());
    let document = Document {
        markdown,
        metadata,
        assets: state.assets,
        warnings: state.warnings,
    };
    Ok((document, state.originals))
}

fn render_message(
    reader: &mut Reader<'_>,
    root: &Path,
    parent_codepage: Option<u32>,
    depth: usize,
    mut metadata: Option<&mut serde_json::Map<String, serde_json::Value>>,
    state: &mut ExtractState,
) -> Result<(String, String)> {
    // MS-OXMSG §2.4.1: top-level message properties have a 32-byte header;
    // embedded message objects inside PidTagAttachDataObject have a 24-byte header.
    let header_len = if depth == 0 { 32 } else { 24 };
    let properties = reader.properties(root, header_len)?;
    let codepage = properties
        .integer(0x3ffd)
        .or_else(|| properties.integer(0x3fde))
        .or(parent_codepage);
    let html_codepage = properties.integer(0x3fde).or(codepage);

    let subject = reader.string(root, 0x0037, codepage, &mut state.warnings)?;
    let from = sender_header(reader, root, codepage, &mut state.warnings)?;
    let mut display = DISPLAY
        .into_iter()
        .map(|(id, _, _)| reader.string(root, id, codepage, &mut state.warnings))
        .collect::<Result<Vec<_>>>()?;
    let recipients = if depth == 0 && complete_distribution_list(reader, &properties, &display)? {
        state.warnings.push("MSG used the complete To/Cc/Bcc display fields without opening more than 1024 individual recipient objects.".into());
        BTreeMap::new()
    } else {
        recipient_headers(reader, root, codepage, &mut state.warnings)?
    };
    let date = properties
        .time(0x0039)
        .or_else(|| properties.time(0x0e06))
        .and_then(filetime);
    for ((_, kind, key), value) in DISPLAY.into_iter().zip(&mut display) {
        if value.is_empty() {
            *value = recipients
                .get(&kind)
                .map(|items| items.join("; "))
                .unwrap_or_default();
        }
        if !value.is_empty()
            && let Some(meta) = metadata.as_deref_mut()
        {
            meta.insert(key.into(), value.clone().into());
        }
    }
    if let Some(meta) = metadata {
        if !subject.is_empty() {
            meta.insert("title".into(), subject.clone().into());
        }
        if !from.is_empty() {
            meta.insert("from".into(), from.clone().into());
        }
        if let Some(date) = &date {
            meta.insert("date".into(), date.clone().into());
        }
    }

    let plain = reader.string(root, 0x1000, codepage, &mut state.warnings)?;
    let mut html_oversized = false;
    let html_raw = match reader.binary_capped(root, 0x1013, MAX_TEXT)? {
        PropRead::Present(bytes) => decode_ansi(&bytes, html_codepage, &mut state.warnings)?,
        PropRead::ExceedsLimit => {
            if !plain.is_empty() {
                html_oversized = true;
                state.warnings.push(
                    "MSG HTML body exceeds the 16 MiB property limit; fell back to plain-text body."
                        .into(),
                );
                String::new()
            } else {
                return Err(error(format!(
                    "{} exceeds its {MAX_TEXT}-byte limit",
                    root.join("__substg1.0_10130102").display()
                )));
            }
        }
        PropRead::Absent => {
            match reader.string_capped(root, 0x1013, html_codepage, &mut state.warnings)? {
                PropRead::Present(text) => text,
                PropRead::Absent => String::new(),
                PropRead::ExceedsLimit => {
                    if !plain.is_empty() {
                        html_oversized = true;
                        state.warnings.push(
                            "MSG HTML body exceeds the 16 MiB property limit; fell back to plain-text body."
                                .into(),
                        );
                        String::new()
                    } else {
                        return Err(error(format!(
                            "{} exceeds its {MAX_TEXT}-byte limit",
                            root.join("__substg1.0_1013").display()
                        )));
                    }
                }
            }
        }
    };
    let html = html_raw.trim_start_matches('\u{feff}');

    let msg_attachments = read_attachments(reader, root, codepage, depth, state)?;
    let render_html = |html_source: &str| -> Result<(String, HashSet<String>, Vec<String>)> {
        let mut ids = mail::ContentIds::default();
        for (index, attachment) in msg_attachments.files.iter().enumerate() {
            ids.insert(&attachment.cid, index);
        }
        let mut bound = HashSet::new();
        let mut candidate_warnings = Vec::new();
        let body = mail::html_with_content_ids(
            html_source,
            |target| {
                let index = ids.lookup(target)?;
                bound.insert(index);
                Some(msg_attachments.files[index].asset.name.clone())
            },
            |target| {
                format!(
                    "MSG HTML image reference {target:?} has no unambiguous attachment Content-ID; the reference was retained."
                )
            },
            &mut candidate_warnings,
        )?;
        let mut candidate_shown = HashSet::new();
        let images: HashSet<_> = crate::output_profiles::image_references(&body)
            .iter()
            .filter_map(|target| crate::image_enrichment::asset_name(target))
            .collect();
        for index in bound {
            let name = &msg_attachments.files[index].asset.name;
            if images.contains(name) {
                candidate_shown.insert(name.clone());
            }
        }
        Ok((body, candidate_shown, candidate_warnings))
    };

    let mut shown = HashSet::new();
    let mut body = String::new();
    // Prefer rich PidTagHtml (0x1013) over plain PidTagBody (0x1000) when HTML
    // converts to non-empty Markdown, preserving CID image binding.
    if !html.is_empty()
        && let Ok((rendered, candidate_shown, candidate_warnings)) = render_html(html)
        && !rendered.trim().is_empty()
    {
        shown = candidate_shown;
        state.warnings.extend(candidate_warnings);
        body = rendered;
    }

    // If 0x1013 is absent or produced empty output, check compressed RTF (0x1009):
    // encapsulated HTML (\fromhtml1) also takes precedence over plain stub text.
    let mut native_rtf_bytes: Option<Vec<u8>> = None;
    let mut rtf_decode_failed = false;
    if body.is_empty() && !html_oversized {
        match reader.binary_capped(root, 0x1009, MAX_TEXT)? {
            PropRead::Present(rtf_compressed) => {
                match decompress_rtf(&rtf_compressed, state.remaining_expanded_rtf) {
                    RtfDecompress::Ok(rtf_bytes) => {
                        state.charge_expanded_rtf(rtf_bytes.len())?;
                        if let Some(encapsulated_html) =
                            extract_encapsulated_html(&rtf_bytes, html_codepage)
                        {
                            if let Ok((rendered, candidate_shown, candidate_warnings)) =
                                render_html(&encapsulated_html)
                                && !rendered.trim().is_empty()
                            {
                                shown = candidate_shown;
                                state.warnings.extend(candidate_warnings);
                                body = rendered;
                            }
                        } else {
                            native_rtf_bytes = Some(rtf_bytes);
                        }
                    }
                    RtfDecompress::ExceedsPropertyLimit => {
                        if !plain.is_empty() {
                            state.warnings.push(
                                "MSG compressed RTF body exceeds the 16 MiB property limit; fell back to plain-text body."
                                    .into(),
                            );
                        } else {
                            rtf_decode_failed = true;
                        }
                    }
                    RtfDecompress::ExceedsTreeBudget => {
                        state.budget_exceeded = true;
                        return Err(error("expanded RTF body exceeds the 32 MiB limit"));
                    }
                    RtfDecompress::Invalid => {
                        rtf_decode_failed = true;
                    }
                }
            }
            PropRead::ExceedsLimit => {
                if !plain.is_empty() {
                    state.warnings.push(
                        "MSG compressed RTF body exceeds the 16 MiB property limit; fell back to plain-text body."
                            .into(),
                    );
                } else {
                    return Err(error(format!(
                        "{} exceeds its {MAX_TEXT}-byte limit",
                        root.join("__substg1.0_10090102").display()
                    )));
                }
            }
            PropRead::Absent => {}
        }
    }

    // Fall back to plain PidTagBody (0x1000) when rich HTML is absent or empty.
    if body.is_empty() && !plain.is_empty() {
        body = plain;
    }

    // Finally fall back to native (non-\fromhtml1) RTF when neither HTML nor plain exists.
    if body.is_empty() {
        if let Some(rtf_bytes) = native_rtf_bytes {
            match super::native::extract(&rtf_bytes, "rtf") {
                Ok(rtf_doc) => {
                    state.warnings.extend(rtf_doc.warnings);
                    state.assets.extend(rtf_doc.assets);
                    body = rtf_doc.markdown;
                }
                Err(err) => {
                    state.warnings.push(format!(
                        "MSG has no readable body: its RTF body could not be converted ({err}); only headers and supported attachments were converted."
                    ));
                }
            }
        } else if rtf_decode_failed {
            state.warnings.push(
                "MSG has no readable body: its compressed RTF body could not be decoded; only headers and supported attachments were converted."
                    .into(),
            );
        } else if html.is_empty() && msg_attachments.embedded.is_empty() {
            state.warnings.push(
                "MSG has no readable body: it has no plain-text, HTML, or RTF body; only headers and supported attachments were converted."
                    .into(),
            );
        }
    }

    let mut markdown = if depth == 0 {
        let headers = [
            ("From", &from),
            ("To", &display[0]),
            ("Cc", &display[1]),
            ("Subject", &subject),
        ]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(name, value)| format!("**{name}:** {}", mail::safe_header(value)))
        .collect::<Vec<_>>();
        let mut md = String::from("# Email Message");
        if !headers.is_empty() {
            md.push_str(&format!("\n\n{}", headers.join("\n")));
        }
        md.push_str(&format!("\n\n## Content\n\n{}", body.trim()));
        md
    } else {
        let date_str = date.unwrap_or_default();
        let headers = [
            ("From", &from),
            ("To", &display[0]),
            ("Cc", &display[1]),
            ("Date", &date_str),
            ("Subject", &subject),
        ]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(name, value)| format!("**{name}:** {}", mail::safe_header(value)))
        .collect::<Vec<_>>();
        let mut md = String::new();
        if !headers.is_empty() {
            md.push_str(&headers.join("\n"));
        }
        let trimmed = body.trim();
        if !trimmed.is_empty() {
            if !md.is_empty() {
                md.push_str("\n\n");
            }
            md.push_str(trimmed);
        }
        md
    };

    for attachment in msg_attachments.files {
        let destination = format!(".markitai/assets/{}", attachment.asset.name);
        if !attachment.inline_candidate || !shown.contains(&attachment.asset.name) {
            state.originals.insert(attachment.asset.name.clone());
            if !markdown.is_empty() {
                markdown.push_str("\n\n");
            }
            markdown.push_str(&format!(
                "[{}]({destination})",
                attachment_label(&attachment.label)
            ));
        }
        state.assets.push(attachment.asset);
    }

    // Charge this message's own headers, body and file links against the shared
    // 32 MiB tree budget before assembling already-budgeted embedded children.
    state.charge_markdown(markdown.len())?;

    for embedded in msg_attachments.embedded {
        if !markdown.is_empty() {
            markdown.push_str("\n\n");
        }
        markdown.push_str(&embedded.heading);
        if !embedded.markdown.trim().is_empty() {
            markdown.push_str("\n\n");
            push_quoted(&mut markdown, &embedded.markdown);
        }
    }

    if markdown.len() > MAX_MARKDOWN {
        state.budget_exceeded = true;
        return Err(error("rendered message exceeds the 32 MiB limit"));
    }

    Ok((markdown, subject))
}

enum RtfDecompress {
    Ok(Vec<u8>),
    ExceedsPropertyLimit,
    ExceedsTreeBudget,
    Invalid,
}

/// Decompress an MS-OXRTFCP `PidTagRtfCompressed` (`0x10090102`) payload.
///
/// Supports both `MELA` (uncompressed) and `LZFu` (LZ77 with the standard
/// 207-byte preloaded RTF dictionary in a 4096-byte ring buffer), capping the
/// expanded output at [`MAX_TEXT`] per property and `remaining_budget` across
/// the message tree.
fn decompress_rtf(data: &[u8], remaining_budget: usize) -> RtfDecompress {
    if data.len() < 16 {
        return RtfDecompress::Invalid;
    }
    let Some(comp_size) = data[0..4].try_into().ok().map(u32::from_le_bytes) else {
        return RtfDecompress::Invalid;
    };
    let Some(raw_size) = data[4..8].try_into().ok().map(u32::from_le_bytes) else {
        return RtfDecompress::Invalid;
    };
    let comp_size = comp_size as usize;
    let raw_size = raw_size as usize;
    let magic = &data[8..12];
    let max_out = MAX_TEXT as usize;
    if raw_size == 0 || comp_size < 12 {
        return RtfDecompress::Invalid;
    }
    if raw_size > max_out {
        return RtfDecompress::ExceedsPropertyLimit;
    }
    if raw_size > remaining_budget {
        return RtfDecompress::ExceedsTreeBudget;
    }
    let Some(declared_end) = comp_size.checked_add(4) else {
        return RtfDecompress::Invalid;
    };
    if declared_end > data.len() {
        return RtfDecompress::Invalid;
    }
    match magic {
        b"MELA" => {
            let Some(need) = 16usize.checked_add(raw_size) else {
                return RtfDecompress::Invalid;
            };
            if declared_end < need {
                return RtfDecompress::Invalid;
            }
            RtfDecompress::Ok(data[16..16 + raw_size].to_vec())
        }
        b"LZFu" => {
            const INIT_DICT: &[u8] = b"{\\rtf1\\ansi\\mac\\deff0\\deftab720{\\fonttbl;}\
{\\f0\\fnil \\froman \\fswiss \\fmodern \\fscript \
\\fdecor MS Sans SerifSymbolArialTimes New RomanCourier\
{\\colortbl\\red0\\green0\\blue0\r\n\\par \\pard\\plain\\f0\\fs20\\b\\i\\u\\tab\\tx";
            let mut ring = [0u8; 4096];
            ring[..INIT_DICT.len()].copy_from_slice(INIT_DICT);
            let mut write_pos = INIT_DICT.len();
            let mut out = Vec::with_capacity(raw_size.min(65536));
            let end = declared_end;
            let mut pos = 16usize;
            while pos < end && out.len() < raw_size {
                let flags = data[pos];
                pos += 1;
                for bit in 0..8 {
                    if pos >= end || out.len() >= raw_size {
                        break;
                    }
                    if (flags >> bit) & 1 != 0 {
                        if pos + 2 > end {
                            return RtfDecompress::Invalid;
                        }
                        let reference = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                        pos += 2;
                        let mut offset = (reference >> 4) & 0x0FFF;
                        let length = (reference & 0x0F) + 2;
                        if offset == write_pos {
                            return if out.len() == raw_size {
                                RtfDecompress::Ok(out)
                            } else {
                                RtfDecompress::Invalid
                            };
                        }
                        if out.len().saturating_add(length) > raw_size {
                            return RtfDecompress::Invalid;
                        }
                        for _ in 0..length {
                            let byte = ring[offset];
                            out.push(byte);
                            ring[write_pos] = byte;
                            write_pos = (write_pos + 1) & 0x0FFF;
                            offset = (offset + 1) & 0x0FFF;
                        }
                    } else {
                        let byte = data[pos];
                        pos += 1;
                        out.push(byte);
                        ring[write_pos] = byte;
                        write_pos = (write_pos + 1) & 0x0FFF;
                    }
                }
            }
            if out.len() == raw_size {
                RtfDecompress::Ok(out)
            } else {
                RtfDecompress::Invalid
            }
        }
        _ => RtfDecompress::Invalid,
    }
}

/// Extract encapsulated HTML from an MS-OXRTFEX `\fromhtml1` RTF body.
///
/// Returns `None` when the RTF stream is native RTF rather than HTML
/// encapsulated in RTF. Preserves `{\*\htmltag... <markup>}` payloads,
/// ignores `\htmlrtf ... \htmlrtf0` shadow formatting spans and non-HTML
/// destination groups (`\fonttbl`, `\colortbl`, etc.), and decodes `\'XX`
/// codepage bytes and `\uN` Unicode escapes into UTF-8.
fn extract_encapsulated_html(rtf: &[u8], fallback_cp: Option<u32>) -> Option<String> {
    let header_len = rtf.len().min(2048);
    let header = String::from_utf8_lossy(&rtf[..header_len]);
    if !header.contains("\\fromhtml") {
        return None;
    }
    let cp = parse_rtf_ansicpg(&header).or(fallback_cp);
    let encoding = cp
        .and_then(codepage_encoding)
        .unwrap_or(encoding_rs::WINDOWS_1252);

    #[derive(Clone, Copy)]
    struct GroupState {
        uc: usize,
        in_htmltag: bool,
        ignored: bool,
    }

    let mut stack = vec![GroupState {
        uc: 1,
        in_htmltag: false,
        ignored: false,
    }];
    let mut html_rtf_suppress = false;
    let mut out = String::new();
    let mut ansi_buf: Vec<u8> = Vec::new();
    let mut pending_high_surrogate: Option<u16> = None;
    let flush_surrogate = |pending: &mut Option<u16>, out: &mut String| {
        if pending.take().is_some() {
            out.push('\u{FFFD}');
        }
    };
    let flush_ansi = |ansi_buf: &mut Vec<u8>, out: &mut String| {
        if !ansi_buf.is_empty() {
            let (decoded, _, _) = encoding.decode(ansi_buf);
            out.push_str(&decoded);
            ansi_buf.clear();
        }
    };

    let mut i = 0usize;
    let mut skip_chars = 0usize;
    while i < rtf.len() {
        let state = *stack.last().unwrap();
        let b = rtf[i];
        match b {
            b'{' => {
                flush_surrogate(&mut pending_high_surrogate, &mut out);
                flush_ansi(&mut ansi_buf, &mut out);
                let mut child = state;
                child.in_htmltag = false;
                i += 1;
                // Peek for `\*` ignorable destination or known non-body groups.
                if rtf.get(i..i + 2) == Some(b"\\*") {
                    let after_star = i + 2;
                    let mut j = after_star;
                    while j < rtf.len() && rtf[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if rtf.get(j..j + 8) == Some(b"\\htmltag") {
                        // `{\*\htmltag<digits>[ ]<raw html>}`: advance past tag word + optional single space.
                        j += 8;
                        while j < rtf.len() && (rtf[j].is_ascii_digit() || rtf[j] == b'-') {
                            j += 1;
                        }
                        if j < rtf.len() && rtf[j] == b' ' {
                            j += 1;
                        }
                        child.in_htmltag = true;
                        child.ignored = false;
                        i = j;
                    } else {
                        child.ignored = true;
                        i = after_star;
                    }
                } else if rtf.get(i) == Some(&b'\\') {
                    let mut j = i + 1;
                    while j < rtf.len() && rtf[j].is_ascii_alphabetic() {
                        j += 1;
                    }
                    let word = &rtf[i + 1..j];
                    if matches!(
                        word,
                        b"fonttbl"
                            | b"colortbl"
                            | b"stylesheet"
                            | b"info"
                            | b"listtable"
                            | b"listoverridetable"
                            | b"pict"
                            | b"object"
                            | b"header"
                            | b"footer"
                    ) {
                        child.ignored = true;
                    }
                }
                stack.push(child);
            }
            b'}' => {
                flush_surrogate(&mut pending_high_surrogate, &mut out);
                flush_ansi(&mut ansi_buf, &mut out);
                if stack.len() > 1 {
                    stack.pop();
                }
                i += 1;
            }
            b'\r' | b'\n' => {
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= rtf.len() {
                    break;
                }
                let next = rtf[i];
                if next == b'\'' {
                    // Hex escape `\'XX`.
                    if i + 2 < rtf.len()
                        && let Ok(hex) = std::str::from_utf8(&rtf[i + 1..i + 3])
                        && let Ok(byte) = u8::from_str_radix(hex, 16)
                    {
                        i += 3;
                        if skip_chars > 0 {
                            skip_chars -= 1;
                        } else if !state.ignored && (!html_rtf_suppress || state.in_htmltag) {
                            flush_surrogate(&mut pending_high_surrogate, &mut out);
                            ansi_buf.push(byte);
                        }
                        continue;
                    }
                    i += 1;
                    continue;
                }
                if !next.is_ascii_alphabetic() {
                    i += 1;
                    if skip_chars > 0 {
                        skip_chars -= 1;
                        continue;
                    }
                    if !state.ignored && (!html_rtf_suppress || state.in_htmltag) {
                        match next {
                            b'\\' | b'{' | b'}' => {
                                flush_surrogate(&mut pending_high_surrogate, &mut out);
                                flush_ansi(&mut ansi_buf, &mut out);
                                out.push(next as char);
                            }
                            b'~' => {
                                flush_surrogate(&mut pending_high_surrogate, &mut out);
                                flush_ansi(&mut ansi_buf, &mut out);
                                out.push('\u{00A0}');
                            }
                            b'_' => {
                                flush_surrogate(&mut pending_high_surrogate, &mut out);
                                flush_ansi(&mut ansi_buf, &mut out);
                                out.push('-');
                            }
                            b'\r' | b'\n' => {
                                flush_surrogate(&mut pending_high_surrogate, &mut out);
                                flush_ansi(&mut ansi_buf, &mut out);
                                out.push('\n');
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                // Control word: ASCII letters + optional signed decimal param + optional delimiting space.
                let wstart = i;
                while i < rtf.len() && rtf[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = &rtf[wstart..i];
                let pstart = i;
                if i < rtf.len() && (rtf[i] == b'-' || rtf[i].is_ascii_digit()) {
                    i += 1;
                    while i < rtf.len() && rtf[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let param: Option<i32> = std::str::from_utf8(&rtf[pstart..i])
                    .ok()
                    .and_then(|s| s.parse().ok());
                if i < rtf.len() && rtf[i] == b' ' {
                    i += 1;
                }
                match word {
                    b"htmlrtf" => {
                        html_rtf_suppress = param != Some(0);
                    }
                    b"uc" => {
                        if let Some(n) = param
                            && n >= 0
                            && let Some(top) = stack.last_mut()
                        {
                            top.uc = n as usize;
                        }
                    }
                    b"u" => {
                        if let Some(n) = param {
                            let code = if n < 0 { (n + 65536) as u32 } else { n as u32 };
                            if !state.ignored && (!html_rtf_suppress || state.in_htmltag) {
                                flush_ansi(&mut ansi_buf, &mut out);
                                if (0xD800..=0xDBFF).contains(&code) {
                                    flush_surrogate(&mut pending_high_surrogate, &mut out);
                                    pending_high_surrogate = Some(code as u16);
                                } else if (0xDC00..=0xDFFF).contains(&code) {
                                    if let Some(hi) = pending_high_surrogate.take() {
                                        let scalar = 0x10000
                                            + ((u32::from(hi - 0xD800) << 10) | (code - 0xDC00));
                                        out.push(char::from_u32(scalar).unwrap_or('\u{FFFD}'));
                                    } else {
                                        out.push('\u{FFFD}');
                                    }
                                } else {
                                    flush_surrogate(&mut pending_high_surrogate, &mut out);
                                    if let Some(ch) = char::from_u32(code) {
                                        out.push(ch);
                                    }
                                }
                            }
                            skip_chars = state.uc;
                        }
                    }
                    b"par" | b"line"
                        if !state.ignored && (!html_rtf_suppress || state.in_htmltag) =>
                    {
                        flush_surrogate(&mut pending_high_surrogate, &mut out);
                        flush_ansi(&mut ansi_buf, &mut out);
                        out.push('\n');
                    }
                    b"tab" if !state.ignored && (!html_rtf_suppress || state.in_htmltag) => {
                        flush_surrogate(&mut pending_high_surrogate, &mut out);
                        flush_ansi(&mut ansi_buf, &mut out);
                        out.push('\t');
                    }
                    b"lquote" | b"rquote" | b"ldblquote" | b"rdblquote" | b"endash" | b"emdash"
                    | b"bullet"
                        if !state.ignored && (!html_rtf_suppress || state.in_htmltag) =>
                    {
                        flush_surrogate(&mut pending_high_surrogate, &mut out);
                        flush_ansi(&mut ansi_buf, &mut out);
                        let ch = match word {
                            b"lquote" => '\u{2018}',
                            b"rquote" => '\u{2019}',
                            b"ldblquote" => '\u{201C}',
                            b"rdblquote" => '\u{201D}',
                            b"endash" => '\u{2013}',
                            b"emdash" => '\u{2014}',
                            _ => '\u{2022}',
                        };
                        out.push(ch);
                    }
                    _ => {}
                }
            }
            _ => {
                i += 1;
                if skip_chars > 0 {
                    skip_chars -= 1;
                } else if !state.ignored && (!html_rtf_suppress || state.in_htmltag) {
                    flush_surrogate(&mut pending_high_surrogate, &mut out);
                    ansi_buf.push(b);
                }
            }
        }
    }
    flush_surrogate(&mut pending_high_surrogate, &mut out);
    flush_ansi(&mut ansi_buf, &mut out);
    Some(out)
}

fn parse_rtf_ansicpg(header: &str) -> Option<u32> {
    let idx = header.find("\\ansicpg")?;
    let digits: String = header[idx + 8..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn compound_streams_use_the_same_keys_after_native_joins() {
        let entry = "__substg1.0_37010102";
        for (dir, key) in [
            ("", 0),
            ("__attach_version1.0_#0000001C", 0x8000_001c),
            ("__recip_version1.0_#00000001", 0x4000_0001),
        ] {
            let native = Path::new("/").join(dir).join(entry);
            assert_eq!(native.to_str().and_then(split_entry), Some((key, entry)));
            assert_eq!(split_entry(&format!("{dir}/{entry}")), Some((key, entry)));
            let nested = Path::new("/nested").join(dir).join(entry);
            assert_eq!(nested.to_str().and_then(split_entry), None);
        }
    }

    fn property_stream(header: usize, properties: &[(u32, u64)]) -> Vec<u8> {
        let mut bytes = vec![0; header];
        for &(tag, value) in properties {
            bytes.extend(tag.to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }

    fn utf16(value: &str) -> Vec<u8> {
        value.encode_utf16().flat_map(u16::to_le_bytes).collect()
    }

    fn message(streams: Vec<(&str, Vec<u8>)>) -> Vec<u8> {
        let mut compound = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        for (path, bytes) in streams {
            compound
                .create_storage_all(Path::new(path).parent().unwrap())
                .unwrap();
            compound
                .create_stream(path)
                .unwrap()
                .write_all(&bytes)
                .unwrap();
        }
        compound.into_inner().into_inner()
    }

    #[test]
    fn only_a_complete_display_list_avoids_the_recipient_object_limit() {
        let to = (0..=MAX_SUBOBJECTS)
            .map(|i| format!("Group member {i}"))
            .collect::<Vec<_>>()
            .join("; ");
        let file = |names: &str| {
            let display = utf16(names);
            let mut properties = property_stream(
                32,
                &[
                    (0x0e04001f, display.len() as u64 + 2),
                    (0x0e03001f, 2),
                    (0x0e02001f, 2),
                ],
            );
            properties[16..20].copy_from_slice(&(MAX_SUBOBJECTS as u32 + 1).to_le_bytes());
            let bytes = message(vec![
                ("/__properties_version1.0", properties),
                ("/__substg1.0_0E04001F", display),
                ("/__substg1.0_0E03001F", Vec::new()),
                ("/__substg1.0_0E02001F", Vec::new()),
                ("/__substg1.0_1000001F", utf16("Annual report")),
            ]);
            let mut compound = cfb::CompoundFile::open(Cursor::new(bytes)).unwrap();
            for i in 0..=MAX_SUBOBJECTS {
                compound
                    .create_storage(format!("/{RECIPIENT}{i:08X}"))
                    .unwrap();
            }
            compound.into_inner().into_inner()
        };
        let document = extract(&file(&to)).unwrap();
        assert_eq!(document.metadata["to"], to);
        assert!(document.markdown.contains("Annual report"));
        assert!(
            document
                .warnings
                .iter()
                .any(|w| w.contains("display fields"))
        );
        assert!(
            extract(&file(to.split_once("; ").unwrap().1))
                .unwrap_err()
                .to_string()
                .contains("subobjects")
        );
    }

    #[test]
    fn html_only_message_keeps_legacy_layout_and_stores_date_separately() {
        let bytes = message(vec![
            (
                "/__properties_version1.0",
                property_stream(
                    32,
                    &[(0x00390040, 133_485_408_000_000_000), (0x3fde0003, 65001)],
                ),
            ),
            ("/__substg1.0_0037001F", utf16("Subject")),
            ("/__substg1.0_0C1F001F", utf16("sender@example.test")),
            ("/__substg1.0_0E04001F", utf16("recipient@example.test")),
            (
                "/__substg1.0_10130102",
                b"<p>Hello <b>world</b></p>".to_vec(),
            ),
        ]);
        let document = extract(&bytes).unwrap();
        assert_eq!(
            document.markdown,
            "# Email Message\n\n**From:** sender@example.test\n**To:** recipient@example.test\n**Subject:** Subject\n\n## Content\n\nHello **world**"
        );
        assert_eq!(document.metadata["title"], "Subject");
        assert_eq!(document.metadata["date"], "2024-01-01T00:00:00Z");
        assert!(document.warnings.is_empty());
    }

    #[test]
    fn declared_ansi_codepage_and_unicode_body_precedence() {
        let mut streams = vec![
            (
                "/__properties_version1.0",
                property_stream(32, &[(0x3ffd0003, 1251)]),
            ),
            (
                "/__substg1.0_1000001E",
                vec![0xcf, 0xf0, 0xe8, 0xe2, 0xe5, 0xf2, 0],
            ),
        ];
        assert!(
            extract(&message(streams.clone()))
                .unwrap()
                .markdown
                .ends_with("Привет")
        );
        streams.push(("/__substg1.0_1000001F", utf16("正文\0")));
        assert!(
            extract(&message(streams))
                .unwrap()
                .markdown
                .ends_with("正文")
        );
    }

    #[test]
    fn recipient_fallback_and_attachment_bytes_are_preserved() {
        let bytes = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/__substg1.0_1000001F", utf16("Body")),
            (
                "/__recip_version1.0_#00000000/__properties_version1.0",
                property_stream(8, &[(0x0c150003, 1)]),
            ),
            (
                "/__recip_version1.0_#00000000/__substg1.0_3001001F",
                utf16("Reader"),
            ),
            (
                "/__recip_version1.0_#00000000/__substg1.0_39FE001F",
                utf16("reader@example.test"),
            ),
            (
                "/__attach_version1.0_#00000000/__properties_version1.0",
                property_stream(8, &[(0x37050003, 1)]),
            ),
            (
                "/__attach_version1.0_#00000000/__substg1.0_3707001F",
                utf16("../report.txt"),
            ),
            (
                "/__attach_version1.0_#00000000/__substg1.0_37010102",
                vec![0, 1, 255],
            ),
        ]);
        let document = extract(&bytes).unwrap();
        assert!(
            document
                .markdown
                .contains("**To:** Reader \\<reader@example.test\\>")
        );
        assert_eq!(document.assets[0].name, "msg-1-report.txt");
        assert_eq!(document.assets[0].bytes, [0, 1, 255]);
        assert!(
            document
                .markdown
                .contains("(.markitai/assets/msg-1-report.txt)")
        );
    }

    #[test]
    fn malformed_properties_unicode_and_foreign_compounds_fail() {
        assert!(extract(b"not an OLE file").is_err());
        assert!(extract(&message(vec![("/other", vec![1])])).is_err());
        assert!(Properties::parse(&[1; 31], 32).is_err());
        assert!(Properties::parse(&[vec![0; 32], vec![1]].concat(), 32).is_err());
        assert!(unicode(&[1]).is_err());
        assert!(unicode(&[0, 0xd8]).is_err());
        assert!(Properties::parse(&[vec![0; 32], vec![0; 4]].concat(), 32).is_ok());
    }

    #[test]
    fn only_attachment_classification_conflicts_can_retain_readable_payloads() {
        let hidden = property_stream(8, &[(0x7ffe000b, 0), (0x7ffe000b, 1)]);
        assert!(Properties::parse(&hidden, 8).is_err());
        let properties = Properties::parse_attachment(&hidden, 8).unwrap();
        assert_eq!(properties.ambiguous, HashSet::from([0x7ffe]));
        assert_eq!(properties.inline_candidate(), (false, true));
        let flags = property_stream(8, &[(0x7ffe000b, 1), (0x37140003, 0), (0x37140003, 4)]);
        assert!(Properties::parse(&flags, 8).is_err());
        let properties = Properties::parse_attachment(&flags, 8).unwrap();
        assert_eq!(properties.ambiguous, HashSet::from([0x3714]));
        assert_eq!(properties.inline_candidate(), (false, true));
        // Method, other fixed properties and truncated records stay strict.
        assert!(
            Properties::parse_attachment(
                &property_stream(8, &[(0x37050003, 1), (0x37050003, 2)]),
                8,
            )
            .is_err()
        );
        assert!(Properties::parse_attachment(&[vec![0; 8], vec![1]].concat(), 8).is_err());
    }

    #[test]
    fn inline_classification_requires_unambiguous_typed_hidden_and_html_flags() {
        for (values, expected) in [
            (vec![(0x7ffe000b, 1), (0x37140003, 4)], (true, false)),
            (vec![(0x7ffe000b, 1), (0x37140003, 6)], (true, false)),
            (vec![(0x7ffe000b, 0), (0x37140003, 4)], (false, false)),
            (vec![(0x7ffe000b, 1)], (false, false)),
            (vec![(0x37140003, 4)], (false, false)),
            (vec![(0x7ffe000b, 2), (0x37140003, 4)], (false, true)),
            (vec![(0x7ffe0003, 1), (0x37140003, 4)], (false, true)),
            (
                vec![(0x7ffe000b, 1), (0x7ffe0003, 1), (0x37140003, 4)],
                (false, true),
            ),
            (vec![(0x7ffe000b, 1), (0x3714000b, 4)], (false, true)),
            (vec![(0x7ffe000b, 1), (0x37140003, 5)], (false, true)),
        ] {
            let properties = Properties::parse_attachment(&property_stream(8, &values), 8).unwrap();
            assert_eq!(properties.inline_candidate(), expected, "{values:x?}");
        }
    }

    #[test]
    fn rtf_only_and_external_attachments_are_explicit() {
        let bytes = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/__substg1.0_0037001F", utf16("Headers survive")),
            ("/__substg1.0_10090102", b"LZFu".to_vec()),
            (
                "/__attach_version1.0_#00000000/__properties_version1.0",
                property_stream(8, &[(0x37050003, 2)]),
            ),
        ]);
        let document = extract(&bytes).unwrap();
        assert_eq!(document.warnings.len(), 2);
        assert!(
            document
                .warnings
                .iter()
                .any(|warning| warning.contains("RTF"))
        );
        assert!(
            document
                .warnings
                .iter()
                .any(|warning| warning.contains("attachment method 2"))
        );
        assert!(document.assets.is_empty());
        assert!(document.markdown.contains("Headers survive"));
    }

    #[test]
    fn utf16_properties_keep_valid_surrogate_pairs_and_interior_nuls() {
        let bytes = utf16("\u{feff}\u{feff}  a\0😀文  \0");
        assert_eq!(unicode(&bytes).unwrap(), "a\0😀文");
        assert_eq!(unicode(&[]).unwrap(), "");
        assert!(unicode(&[0x00, 0xdc]).is_err());
    }

    #[test]
    fn direct_reads_preserve_per_stream_and_total_limits() {
        let bytes = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/large", vec![0x73; 70_000]),
            ("/small", vec![1; 4]),
        ]);
        let mut reader = Reader::new(&bytes).unwrap();
        reader.total_read = MAX_TOTAL_READ - 70_000;
        assert!(reader.read(Path::new("/absent"), 1).unwrap().is_none());
        assert!(reader.read(Path::new("/"), MAX_TOTAL_READ).is_err());
        assert_eq!(
            reader.read(Path::new("/large"), 70_000).unwrap().unwrap(),
            vec![0x73; 70_000]
        );
        assert!(reader.read(Path::new("/small"), 4).is_err());
        assert_eq!(reader.total_read, MAX_TOTAL_READ);
    }

    #[test]
    fn stream_limits_are_checked_before_copying_payloads() {
        let bytes = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/payload", vec![1; 12]),
        ]);
        let mut reader = Reader::new(&bytes).unwrap();
        assert!(reader.read(Path::new("/payload"), 8).is_err());
        assert_eq!(reader.total_read, 0);
    }

    fn attachment(
        index: usize,
        label: &str,
        cid: &str,
        inline: bool,
        bytes: &[u8],
    ) -> Vec<(String, Vec<u8>)> {
        let storage = format!("/__attach_version1.0_#{index:08X}");
        let mut properties = vec![(0x37050003, 1)];
        if inline {
            properties.extend([(0x7ffe000b, 1), (0x37140003, 4)]);
        }
        let mut streams = vec![
            (
                format!("{storage}/__properties_version1.0"),
                property_stream(8, &properties),
            ),
            (format!("{storage}/__substg1.0_3707001F"), utf16(label)),
            (format!("{storage}/__substg1.0_37010102"), bytes.to_vec()),
        ];
        if !cid.is_empty() {
            streams.push((format!("{storage}/__substg1.0_3712001F"), utf16(cid)));
        }
        streams
    }

    fn html_message(html: &str, attachments: Vec<Vec<(String, Vec<u8>)>>) -> Vec<u8> {
        let mut streams = vec![
            (
                "/__properties_version1.0".to_owned(),
                property_stream(32, &[(0x3fde0003, 65001)]),
            ),
            ("/__substg1.0_10130102".to_owned(), html.as_bytes().to_vec()),
        ];
        streams.extend(attachments.into_iter().flatten());
        owned_message(streams)
    }

    fn owned_message(streams: Vec<(String, Vec<u8>)>) -> Vec<u8> {
        message(
            streams
                .iter()
                .map(|(path, bytes)| (path.as_str(), bytes.clone()))
                .collect(),
        )
    }

    #[test]
    fn content_ids_use_the_shared_image_reference_and_case_folding_rules() {
        let bytes = html_message(
            "<p>cid:logo stays text</p><img alt='Folded' src='CID:%3Clogo%40Example%3E'><img alt='Lazy' data-src='cid:lazy@example'><a href='cid:lazy@example'>link</a><img alt='Missing' src='cid:missing'><img alt='Ambiguous' src='cid:DUP'>",
            vec![
                attachment(0, "logo.png", "<Logo@example>", true, b"logo"),
                attachment(1, "lazy.png", "<lazy@example>", true, b"lazy"),
                attachment(2, "one.png", "<dup>", false, b"one"),
                attachment(3, "two.png", "<Dup>", false, b"two"),
            ],
        );
        let (document, originals) = extract_with_attachments(&bytes).unwrap();
        let markdown = &document.markdown;
        assert!(markdown.contains("cid:logo stays text"), "{markdown}");
        // The percent-encoded, differently cased reference binds the inline
        // image, which then needs no separate download.
        assert!(markdown.contains("![Folded](.markitai/assets/msg-1-logo.png)"));
        assert!(!originals.contains("msg-1-logo.png"));
        // `data-src` and link `href` are not image sources: nothing binds and
        // the hidden attachment keeps its download.
        assert_eq!(markdown.matches("msg-2-lazy.png").count(), 1, "{markdown}");
        assert!(!markdown.contains("cid:lazy"), "{markdown}");
        assert!(markdown.ends_with("[lazy.png](.markitai/assets/msg-2-lazy.png)\n\n[one.png](.markitai/assets/msg-3-one.png)\n\n[two.png](.markitai/assets/msg-4-two.png)"), "{markdown}");
        assert!(originals.contains("msg-2-lazy.png"));
        // Missing and case-folded ambiguous IDs stay CID references.
        assert!(markdown.contains("![Missing](cid:missing)"), "{markdown}");
        assert!(markdown.contains("![Ambiguous](cid:DUP)"), "{markdown}");
        assert_eq!(document.warnings.len(), 2, "{:?}", document.warnings);
        assert!(document.warnings[0].contains("\"cid:missing\""));
        assert!(document.warnings[1].contains("\"cid:DUP\""));
    }

    #[test]
    fn headers_and_attachment_labels_are_escaped_without_losing_characters() {
        let mut streams = vec![
            (
                "/__properties_version1.0".to_owned(),
                property_stream(32, &[]),
            ),
            ("/__substg1.0_1000001F".to_owned(), utf16("Body")),
            (
                "/__substg1.0_0037001F".to_owned(),
                utf16("Hi\u{0}\u{1b}there <b>"),
            ),
        ];
        streams.extend(attachment(0, "a\\", "", false, b"a"));
        streams.extend(attachment(1, "[x] <y>\u{7}\r\nz (1)", "", false, b"b"));
        let document = extract(&owned_message(streams)).unwrap();
        assert!(
            document.markdown.contains("**Subject:** Hi there \\<b\\>"),
            "{}",
            document.markdown
        );
        // A trailing backslash cannot escape the closing bracket.
        assert!(
            document
                .markdown
                .contains("\n\n[a\\\\](.markitai/assets/msg-1-a")
        );
        assert!(
            document
                .markdown
                .contains("\n\n[\\[x\\] \\<y\\> z (1)](.markitai/assets/msg-2-"),
            "{}",
            document.markdown
        );
    }

    #[test]
    fn exchange_x500_dn_prefers_smtp_or_display_name_and_falls_back_to_internet_codepage() {
        // 1. Exchange X.500 DN in 0x0C1F yields to 0x5D01 SMTP + 0x0C1A display name.
        let bytes = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            (
                "/__substg1.0_0C1F001F",
                utf16("/O=EXCHANGELABS/OU=ADMIN/CN=RECIPIENTS/CN=ALICE"),
            ),
            ("/__substg1.0_5D01001F", utf16("alice@example.org")),
            ("/__substg1.0_0C1A001F", utf16("Alice Smith")),
            ("/__substg1.0_1000001F", utf16("Hello")),
            (
                "/__recip_version1.0_#00000000/__properties_version1.0",
                property_stream(8, &[(0x0c150003, 1)]),
            ),
            (
                "/__recip_version1.0_#00000000/__substg1.0_3001001F",
                utf16("Bob Jones"),
            ),
            (
                "/__recip_version1.0_#00000000/__substg1.0_3003001F",
                utf16("/O=EXCHANGELABS/OU=ADMIN/CN=RECIPIENTS/CN=BOB"),
            ),
        ]);
        let doc = extract(&bytes).unwrap();
        assert!(
            doc.markdown
                .contains("**From:** Alice Smith \\<alice@example.org\\>"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**To:** Bob Jones\n")
                || doc.markdown.contains("**To:** Bob Jones"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("/O=EXCHANGELABS"),
            "{}",
            doc.markdown
        );

        // 2. When 0x3FFD is absent, 0x3FDE (PR_INTERNET_CPID, Big5 = 950) decodes ANSI properties.
        let (big5_name, _, _) = encoding_rs::BIG5.encode("張範彥");
        let mut big5_bytes = big5_name.into_owned();
        big5_bytes.push(0);
        let cjk = message(vec![
            (
                "/__properties_version1.0",
                property_stream(32, &[(0x3fde0003, 950)]),
            ),
            (
                "/__substg1.0_0C1F001E",
                b"/O=CORP/OU=ORG/CN=RECIPIENTS/CN=TEST\0".to_vec(),
            ),
            ("/__substg1.0_0C1A001E", big5_bytes),
            ("/__substg1.0_1000001F", utf16("Body")),
        ]);
        let cjk_doc = extract(&cjk).unwrap();
        assert!(
            cjk_doc.markdown.contains("**From:** 張範彥"),
            "{}",
            cjk_doc.markdown
        );
    }

    #[test]
    fn compressed_rtf_only_msg_decodes_mela_and_lzfu_html_and_native_rtf() {
        let pack_mela = |raw: &[u8]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&((raw.len() + 12) as u32).to_le_bytes());
            buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            buf.extend_from_slice(b"MELA");
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(raw);
            buf
        };
        let pack_lzfu_literals = |raw: &[u8]| -> Vec<u8> {
            let mut payload = Vec::new();
            for chunk in raw.chunks(8) {
                payload.push(0u8); // all 8 tokens are literal bytes
                payload.extend_from_slice(chunk);
            }
            let mut buf = Vec::new();
            buf.extend_from_slice(&((payload.len() + 12) as u32).to_le_bytes());
            buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            buf.extend_from_slice(b"LZFu");
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&payload);
            buf
        };

        // 1. Native RTF stored uncompressed (MELA) when plain & HTML are absent.
        let native_rtf =
            br"{\rtf1\ansi\deff0{\fonttbl{\f0 Arial;}}\pard Hello from {\b compressed RTF}!\par}";
        let mela_msg = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/__substg1.0_0037001F", utf16("RTF MELA Test")),
            ("/__substg1.0_10090102", pack_mela(native_rtf)),
        ]);
        let doc1 = extract(&mela_msg).unwrap();
        assert!(doc1.warnings.is_empty(), "warnings: {:?}", doc1.warnings);
        assert!(
            doc1.markdown.contains("Hello from **compressed RTF**!"),
            "{}",
            doc1.markdown
        );

        // 2. Encapsulated HTML (\fromhtml1) stored in LZFu compressed RTF,
        // including UTF-16 surrogate pair (`\u-10179?\u-8704?` -> 😀).
        let encap_rtf = br"{\rtf1\ansi\ansicpg1252\fromhtml1{\fonttbl{\f0 Arial;}}{\*\htmltag19 <html><body>}{\*\htmltag64 <p>}Quarterly {\*\htmltag148 <b>}Summary{\*\htmltag156 </b>} \u-10179?\u-8704?\htmlrtf shadow\htmlrtf0 {\*\htmltag72 </p>}{\*\htmltag27 </body></html>}}";
        let lzfu_msg = message(vec![
            ("/__properties_version1.0", property_stream(32, &[])),
            ("/__substg1.0_0037001F", utf16("RTF HTML Test")),
            ("/__substg1.0_10090102", pack_lzfu_literals(encap_rtf)),
        ]);
        let doc2 = extract(&lzfu_msg).unwrap();
        assert!(doc2.warnings.is_empty(), "warnings: {:?}", doc2.warnings);
        assert!(
            doc2.markdown.contains("Quarterly **Summary** 😀"),
            "{}",
            doc2.markdown
        );
        assert!(!doc2.markdown.contains("shadow"), "{}", doc2.markdown);

        // 3. Truncated LZFu payload whose output stops short of raw_size is rejected.
        let mut truncated = pack_lzfu_literals(encap_rtf);
        truncated.truncate(truncated.len() - 10);
        assert!(matches!(
            decompress_rtf(&truncated, MAX_MARKDOWN),
            RtfDecompress::Invalid
        ));
    }

    #[test]
    fn rich_html_and_fromhtml1_outrank_plain_stub_and_render_cc_header() {
        let html_wins = message(vec![
            (
                "/__properties_version1.0",
                property_stream(32, &[(0x3fde0003, 65001)]),
            ),
            ("/__substg1.0_0037001F", utf16("Quarterly Plan")),
            ("/__substg1.0_0C1F001F", utf16("alice@example.test")),
            ("/__substg1.0_0E04001F", utf16("bob@example.test")),
            ("/__substg1.0_0E03001F", utf16("carol@example.test")),
            ("/__substg1.0_1000001F", utf16("Plain stub only.")),
            (
                "/__substg1.0_10130102",
                b"<h2>Agenda</h2><p>Review <strong>latency</strong>.</p>".to_vec(),
            ),
        ]);
        let doc = extract(&html_wins).unwrap();
        assert!(
            doc.markdown.contains("**Cc:** carol@example.test"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Agenda"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**latency**"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("Plain stub only."),
            "{}",
            doc.markdown
        );

        // Empty / script-only HTML falls back cleanly to plain PidTagBody.
        let fallback = message(vec![
            (
                "/__properties_version1.0",
                property_stream(32, &[(0x3fde0003, 65001)]),
            ),
            ("/__substg1.0_1000001F", utf16("Readable plain body.")),
            (
                "/__substg1.0_10130102",
                b"<script>alert(1)</script><style>p{}</style>".to_vec(),
            ),
        ]);
        let doc = extract(&fallback).unwrap();
        assert!(
            doc.markdown.contains("Readable plain body."),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn embedded_forwarded_msg_recurses_within_depth_cap_and_sanitizes_traversal_labels() {
        let mut streams: Vec<(String, Vec<u8>)> = vec![
            (
                "/__properties_version1.0".into(),
                property_stream(32, &[(0x3fde0003, 65001)]),
            ),
            ("/__substg1.0_0037001F".into(), utf16("Fwd: Alert")),
            ("/__substg1.0_0C1F001F".into(), utf16("oncall@example.test")),
            ("/__substg1.0_1000001F".into(), utf16("Outer summary.")),
            // Attachment 0: path-traversal filename
            (
                "/__attach_version1.0_#00000000/__properties_version1.0".into(),
                property_stream(8, &[(0x37050003, 1)]),
            ),
            (
                "/__attach_version1.0_#00000000/__substg1.0_3707001F".into(),
                utf16("../../etc/passwd-report.txt"),
            ),
            (
                "/__attach_version1.0_#00000000/__substg1.0_37010102".into(),
                b"safe data".to_vec(),
            ),
        ];

        // Chain MAX_EMBEDDED_DEPTH + 1 nested method-5 messages to test both
        // clean recursion up to MAX_EMBEDDED_DEPTH and graceful cap refusal beyond it.
        let mut prefix = String::new();
        for level in 1..=(MAX_EMBEDDED_DEPTH + 1) {
            let attach_idx = if level == 1 { 1 } else { 0 };
            let attach_dir = format!("{prefix}/__attach_version1.0_#{attach_idx:08X}");
            let emb_dir = format!("{attach_dir}/__substg1.0_3701000D");
            streams.push((
                format!("{attach_dir}/__properties_version1.0"),
                property_stream(8, &[(0x37050003, 5)]),
            ));
            streams.push((
                format!("{attach_dir}/__substg1.0_3001001F"),
                utf16(&format!("Forwarded Level {level}")),
            ));
            streams.push((
                format!("{emb_dir}/__properties_version1.0"),
                property_stream(24, &[]),
            ));
            streams.push((
                format!("{emb_dir}/__substg1.0_0037001F"),
                utf16(&format!("Nested Subject {level}")),
            ));
            streams.push((
                format!("{emb_dir}/__substg1.0_1000001F"),
                utf16(&format!("Nested Body {level}")),
            ));
            prefix = emb_dir;
        }

        let doc = extract(&owned_message(streams)).unwrap();
        assert!(!doc.markdown.contains("../../etc"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("[passwd-report.txt](.markitai/assets/msg-1-passwd-report.txt)"),
            "{}",
            doc.markdown
        );
        for level in 1..=MAX_EMBEDDED_DEPTH {
            assert!(
                doc.markdown.contains(&format!("Nested Subject {level}")),
                "missing depth {level}: {}",
                doc.markdown
            );
            assert!(
                doc.markdown.contains(&format!("Nested Body {level}")),
                "missing depth {level}: {}",
                doc.markdown
            );
        }
        assert!(
            !doc.markdown
                .contains(&format!("Nested Body {}", MAX_EMBEDDED_DEPTH + 1)),
            "{}",
            doc.markdown
        );
        assert!(
            doc.warnings
                .iter()
                .any(|w| w.contains("exceeds maximum depth")),
            "{:?}",
            doc.warnings
        );
    }
}
