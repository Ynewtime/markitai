use crate::opc;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;
const MAX_METADATA_ELEMENTS: usize = 100_000;
// Descendant text is retained by its ancestors for EPUB mixed-content fields.
// Bound the total copies, including completed elements, rather than each field.
const MAX_METADATA_TEXT_BYTES: usize = MAX_METADATA_BYTES as usize;

#[derive(Default)]
pub(super) struct Metadata {
    pub sheets: Vec<String>,
    pub book: BTreeMap<String, Vec<String>>,
    pub warnings: Vec<String>,
}

/// OPF text as one plain line: a description may carry escaped HTML
/// (Calibre writes `&lt;p&gt;…`), which is read as text, and an ideographic
/// indent is whitespace like any other.
fn plain(text: &str) -> String {
    use std::sync::LazyLock;
    static TAG: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"<[^<>]+>").expect("static tag pattern"));
    let text = TAG.replace_all(text, " ");
    crate::titles::unescape_html(&text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

impl Metadata {
    pub fn title(&self) -> Option<String> {
        self.book
            .get("title")?
            .iter()
            .map(|title| plain(title))
            .find(|title| !title.is_empty())
    }

    /// The book's own facts for the front matter (`document_meta`, see
    /// `output::DOCUMENT_FIELDS`), each only when the book names it:
    /// `authors` (every `dc:creator`, a list), `language`, `publisher`,
    /// `date` and `description` as plain text. Calibre's `0101-01-01` ("no
    /// date") is left out and a timestamp at midnight is a date. The same
    /// keys and values as Python markitai 1.3.0; the identifier (usually a
    /// UUID) is not written.
    pub fn document_meta(&self) -> serde_json::Map<String, serde_json::Value> {
        use std::sync::LazyLock;
        static UNDEFINED_DATE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"^0\d{3}-").expect("static date pattern"));
        static MIDNIGHT: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"^(\d{4}-\d{2}-\d{2})T00:00(?::00(?:\.0+)?)?(?:Z|[+-]00:?00)?$")
                .expect("static date pattern")
        });
        let mut meta = serde_json::Map::new();
        let values = |key: &str| {
            self.book
                .get(key)
                .into_iter()
                .flatten()
                .map(|value| plain(value))
                .filter(|value| !value.is_empty())
        };
        let authors: Vec<String> = values("authors").collect();
        if !authors.is_empty() {
            meta.insert("authors".into(), authors.into());
        }
        for key in ["language", "publisher", "date", "description"] {
            let Some(mut value) = values(key).next() else {
                continue;
            };
            if key == "date" {
                if UNDEFINED_DATE.is_match(&value) {
                    continue;
                }
                value = MIDNIGHT.replace(&value, "$1").into_owned();
            }
            meta.insert(key.into(), value.into());
        }
        meta
    }
}

fn zip_text(zip: &mut opc::Zip, name: &str) -> Result<String, String> {
    String::from_utf8(zip_bytes(zip, name)?).map_err(|e| e.to_string())
}

fn zip_bytes(zip: &mut opc::Zip, name: &str) -> Result<Vec<u8>, String> {
    zip.read(name, MAX_METADATA_BYTES)?
        .ok_or_else(|| format!("metadata part {name} is missing"))
}

#[derive(Default)]
struct Element {
    name: String,
    attributes: BTreeMap<String, String>,
    text: String,
}

fn append_text(stack: &mut [Element], text: &str, remaining: &mut usize) -> Result<(), String> {
    let bytes = text
        .len()
        .checked_mul(stack.len())
        .filter(|bytes| *bytes <= *remaining)
        .ok_or("metadata text exceeds the aggregate size limit")?;
    *remaining -= bytes;
    for item in stack {
        item.text.push_str(text);
    }
    Ok(())
}

fn elements(xml: &str) -> Result<Vec<Element>, String> {
    elements_with_limits(xml, MAX_METADATA_TEXT_BYTES, MAX_METADATA_ELEMENTS)
}

fn elements_with_limits(
    xml: &str,
    mut remaining_text: usize,
    max_elements: usize,
) -> Result<Vec<Element>, String> {
    use quick_xml::events::Event;
    let mut reader = quick_xml::Reader::from_str(xml);
    let mut stack: Vec<Element> = Vec::new();
    let mut output = Vec::new();
    let mut element_count = 0usize;
    loop {
        let event = reader.read_event().map_err(|e| e.to_string())?;
        let empty = matches!(event, Event::Empty(_));
        match event {
            Event::Start(event) | Event::Empty(event) => {
                if element_count >= max_elements {
                    return Err("metadata element count exceeds the limit".into());
                }
                element_count += 1;
                let mut element = Element {
                    name: event.local_name().into_inner().to_owned(),
                    ..Element::default()
                };
                for attr in event.attributes() {
                    let attr = attr.map_err(|e| e.to_string())?;
                    element.attributes.insert(
                        attr.key.local_name().into_inner().to_owned(),
                        attr.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                            .map_err(|e| e.to_string())?
                            .into_owned(),
                    );
                }
                if empty {
                    output.push(element);
                } else {
                    if stack.len() >= 256 {
                        return Err("metadata nesting exceeds the limit".into());
                    }
                    stack.push(element);
                }
            }
            Event::Text(text) => {
                let decoded = quick_xml::escape::unescape(&text).map_err(|e| e.to_string())?;
                append_text(&mut stack, &decoded, &mut remaining_text)?;
            }
            Event::CData(text) => {
                append_text(&mut stack, &text, &mut remaining_text)?;
            }
            Event::GeneralRef(reference) => {
                let entity = format!("&{};", &*reference);
                let decoded = quick_xml::escape::unescape(&entity).map_err(|e| e.to_string())?;
                append_text(&mut stack, &decoded, &mut remaining_text)?;
            }
            Event::End(_) => {
                if let Some(mut item) = stack.pop() {
                    // Trim without allocating another copy of a large field.
                    item.text.truncate(item.text.trim_end().len());
                    let leading = item.text.len() - item.text.trim_start().len();
                    item.text.drain(..leading);
                    output.push(item);
                }
            }
            Event::DocType(_) => {
                return Err("document types are not accepted in package metadata".into());
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err("incomplete package metadata".into());
    }
    Ok(output)
}

fn read_zip(bytes: &[u8], extension: &str) -> Result<Metadata, String> {
    let mut archive = opc::Zip::open(bytes, opc::MAX_ENTRIES)?;
    let mut result = Metadata::default();
    if extension == "epub" {
        let container = elements(&zip_text(&mut archive, "META-INF/container.xml")?)?;
        let path = container
            .iter()
            .find(|el| {
                el.name == "rootfile"
                    && el
                        .attributes
                        .get("media-type")
                        .is_some_and(|mt| mt.eq_ignore_ascii_case("application/oebps-package+xml"))
                    && el.attributes.contains_key("full-path")
            })
            .or_else(|| {
                container
                    .iter()
                    .find(|el| el.name == "rootfile" && el.attributes.contains_key("full-path"))
            })
            .and_then(|el| el.attributes.get("full-path"))
            .ok_or("EPUB package path missing")?;
        let package = elements(&zip_text(&mut archive, path)?)?;
        for element in package {
            let key = match element.name.as_str() {
                "creator" => "authors",
                "title" | "language" | "publisher" | "date" | "description" | "identifier" => {
                    &element.name
                }
                _ => continue,
            };
            if !element.text.is_empty() {
                result
                    .book
                    .entry(key.into())
                    .or_default()
                    .push(element.text);
            }
        }
    } else {
        let path = zip_text(&mut archive, "_rels/.rels")
            .ok()
            .and_then(|xml| elements(&xml).ok())
            .and_then(|parts| {
                parts
                    .into_iter()
                    .find(|el| {
                        el.name == "Relationship"
                            && el
                                .attributes
                                .get("Type")
                                .is_some_and(|t| t.ends_with("/officeDocument"))
                    })
                    .and_then(|el| el.attributes.get("Target").cloned())
            })
            .map(|target| opc::resolve("", &target))
            .transpose()?
            .unwrap_or_else(|| {
                if extension == "xlsb" {
                    "xl/workbook.bin".into()
                } else {
                    "xl/workbook.xml".into()
                }
            });
        if extension == "xlsb" {
            result = xlsb_sheet_names(&zip_bytes(&mut archive, &path)?)?;
        } else {
            for sheet in elements(&zip_text(&mut archive, &path)?)?
                .into_iter()
                .filter(|el| el.name == "sheet")
            {
                // Hidden sheets are converted too, under a marked heading.
                if let Some(name) = sheet.attributes.get("name") {
                    result.sheets.push(name.clone());
                }
            }
        }
        read_ooxml_core_props(&mut archive, &mut result);
    }
    Ok(result)
}

/// Bounded reader for OOXML `docProps/core.xml` (resolved via `_rels/.rels`
/// `core-properties` relationship when declared, defaulting to `docProps/core.xml`).
/// Missing, escaping, or unreadable optional core properties never emit warnings
/// or fail document conversion.
fn read_ooxml_core_props(archive: &mut opc::Zip, result: &mut Metadata) {
    let path = match zip_text(archive, "_rels/.rels")
        .ok()
        .and_then(|xml| elements(&xml).ok())
        .and_then(|parts| {
            parts
                .into_iter()
                .find(|el| {
                    el.name == "Relationship"
                        && el
                            .attributes
                            .get("TargetMode")
                            .is_none_or(|mode| mode == "Internal")
                        && el
                            .attributes
                            .get("Type")
                            .is_some_and(|t| t.ends_with("/core-properties"))
                })
                .and_then(|el| el.attributes.get("Target").cloned())
        }) {
        Some(target) => match opc::resolve("", &target) {
            Ok(resolved) => resolved,
            Err(_) => return,
        },
        None => "docProps/core.xml".into(),
    };
    let Ok(Some(raw)) = archive.read(&path, MAX_METADATA_BYTES) else {
        return;
    };
    let Ok(xml) = String::from_utf8(raw) else {
        return;
    };
    let Ok(parsed) = elements(&xml) else {
        return;
    };
    let mut created = Vec::new();
    let mut modified = Vec::new();
    for element in parsed {
        if element.text.is_empty() {
            continue;
        }
        match element.name.as_str() {
            "title" => result
                .book
                .entry("title".into())
                .or_default()
                .push(element.text),
            "creator" => result
                .book
                .entry("authors".into())
                .or_default()
                .push(element.text),
            "language" => result
                .book
                .entry("language".into())
                .or_default()
                .push(element.text),
            "description" => result
                .book
                .entry("description".into())
                .or_default()
                .push(element.text),
            "created" => created.push(element.text),
            "modified" => modified.push(element.text),
            _ => {}
        }
    }
    let dates = if !created.is_empty() {
        created
    } else {
        modified
    };
    if !dates.is_empty() {
        result.book.entry("date".into()).or_default().extend(dates);
    }
}

/// Bounded reader for OpenDocument `meta.xml` (`dc:title`, `dc:creator` /
/// `meta:initial-creator`, `dc:language`, `dc:description`, `dc:date` /
/// `meta:creation-date`). Missing or unreadable `meta.xml` is skipped silently.
fn read_odf_meta(archive: &mut opc::Zip, result: &mut Metadata) {
    let Ok(Some(raw)) = archive.read("meta.xml", MAX_METADATA_BYTES) else {
        return;
    };
    let Ok(xml) = String::from_utf8(raw) else {
        return;
    };
    let Ok(parsed) = elements(&xml) else {
        return;
    };
    let mut creators = Vec::new();
    let mut initial_creators = Vec::new();
    let mut dates = Vec::new();
    let mut creation_dates = Vec::new();
    for element in parsed {
        if element.text.is_empty() {
            continue;
        }
        match element.name.as_str() {
            "title" => result
                .book
                .entry("title".into())
                .or_default()
                .push(element.text),
            "creator" => creators.push(element.text),
            "initial-creator" => initial_creators.push(element.text),
            "language" => result
                .book
                .entry("language".into())
                .or_default()
                .push(element.text),
            "description" => result
                .book
                .entry("description".into())
                .or_default()
                .push(element.text),
            "date" => dates.push(element.text),
            "creation-date" => creation_dates.push(element.text),
            _ => {}
        }
    }
    let authors = if !creators.is_empty() {
        creators
    } else {
        initial_creators
    };
    if !authors.is_empty() {
        result
            .book
            .entry("authors".into())
            .or_default()
            .extend(authors);
    }
    let picked_dates = if !dates.is_empty() {
        dates
    } else {
        creation_dates
    };
    if !picked_dates.is_empty() {
        result
            .book
            .entry("date".into())
            .or_default()
            .extend(picked_dates);
    }
}

fn read_ooxml_meta_only(bytes: &[u8]) -> Metadata {
    let mut result = Metadata::default();
    if let Ok(mut archive) = opc::Zip::open(bytes, opc::MAX_ENTRIES) {
        read_ooxml_core_props(&mut archive, &mut result);
    }
    result
}

fn read_odf_meta_only(bytes: &[u8]) -> Metadata {
    let mut result = Metadata::default();
    if let Ok(mut archive) = opc::Zip::open(bytes, opc::MAX_ENTRIES) {
        read_odf_meta(&mut archive, &mut result);
    }
    result
}

fn rtf_codepage(cpg: i32) -> &'static encoding_rs::Encoding {
    match cpg {
        932 => encoding_rs::SHIFT_JIS,
        936 | 54936 => encoding_rs::GB18030,
        949 => encoding_rs::EUC_KR,
        950 => encoding_rs::BIG5,
        1250 => encoding_rs::WINDOWS_1250,
        1251 => encoding_rs::WINDOWS_1251,
        1253 => encoding_rs::WINDOWS_1253,
        1254 => encoding_rs::WINDOWS_1254,
        1255 => encoding_rs::WINDOWS_1255,
        1256 => encoding_rs::WINDOWS_1256,
        1257 => encoding_rs::WINDOWS_1257,
        1258 => encoding_rs::WINDOWS_1258,
        65001 => encoding_rs::UTF_8,
        _ => encoding_rs::WINDOWS_1252,
    }
}

/// Bounded linear-time reader for RTF `{\info {\title ...} {\author ...} ...}`
/// header metadata. Decodes `\ansicpgN` hex escapes (`\'hh`) and signed 16-bit
/// `\uN` Unicode escapes (including UTF-16 surrogate pairs and `\ucN` fallback
/// skipping). Stops as soon as `\info` closes and never warns or errors.
fn read_rtf(bytes: &[u8]) -> Metadata {
    const MAX_FIELD_BYTES: usize = 64 * 1024;
    const MAX_DEPTH: usize = 256;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Field {
        Title,
        Author,
        Description,
        Creatim,
    }

    let mut result = Metadata::default();
    let limit = bytes.len().min(MAX_METADATA_BYTES as usize);
    let data = &bytes[..limit];
    let mut pos = 0;
    while pos < data.len() && data[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if !data[pos..].starts_with(b"{\\rtf") {
        return result;
    }

    let mut encoding = encoding_rs::WINDOWS_1252;
    let mut depth = 0usize;
    let mut uc_stack: Vec<usize> = Vec::with_capacity(16);
    let mut group_start = false;
    let mut ignorable_depth: Option<usize> = None;
    let mut info_depth: Option<usize> = None;
    let mut field: Option<(Field, usize)> = None;
    let mut text_buf = String::new();
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut utf16_buf: Vec<u16> = Vec::new();
    let mut year: Option<i32> = None;
    let mut month: Option<i32> = None;
    let mut day: Option<i32> = None;

    let flush_raw = |raw: &mut Vec<u8>, out: &mut String, enc: &'static encoding_rs::Encoding| {
        if !raw.is_empty() {
            let (decoded, _) = enc.decode_without_bom_handling(raw);
            if out.len() + decoded.len() <= MAX_FIELD_BYTES {
                out.push_str(&decoded);
            } else {
                let remaining = MAX_FIELD_BYTES.saturating_sub(out.len());
                let mut end = remaining.min(decoded.len());
                while end > 0 && !decoded.is_char_boundary(end) {
                    end -= 1;
                }
                out.push_str(&decoded[..end]);
            }
            raw.clear();
        }
    };
    let flush_utf16 = |units: &mut Vec<u16>, out: &mut String| {
        if !units.is_empty() {
            for decoded in char::decode_utf16(units.drain(..)) {
                let ch = decoded.unwrap_or(char::REPLACEMENT_CHARACTER);
                if out.len() + ch.len_utf8() <= MAX_FIELD_BYTES {
                    out.push(ch);
                }
            }
        }
    };

    while pos < data.len() {
        let byte = data[pos];
        match byte {
            b'{' => {
                if depth >= MAX_DEPTH {
                    break;
                }
                if ignorable_depth.is_none()
                    && matches!(
                        field,
                        Some((Field::Title | Field::Author | Field::Description, _))
                    )
                {
                    flush_raw(&mut raw_buf, &mut text_buf, encoding);
                    flush_utf16(&mut utf16_buf, &mut text_buf);
                }
                depth += 1;
                let uc = uc_stack.last().copied().unwrap_or(1);
                uc_stack.push(uc);
                group_start = true;
                pos += 1;
            }
            b'}' => {
                if ignorable_depth.is_none()
                    && matches!(
                        field,
                        Some((Field::Title | Field::Author | Field::Description, _))
                    )
                {
                    flush_raw(&mut raw_buf, &mut text_buf, encoding);
                    flush_utf16(&mut utf16_buf, &mut text_buf);
                }
                if let Some((active, fdepth)) = field
                    && depth == fdepth
                {
                    flush_raw(&mut raw_buf, &mut text_buf, encoding);
                    flush_utf16(&mut utf16_buf, &mut text_buf);
                    match active {
                        Field::Title => {
                            let val = text_buf.trim().to_owned();
                            if !val.is_empty() {
                                result.book.entry("title".into()).or_default().push(val);
                            }
                        }
                        Field::Author => {
                            let val = text_buf.trim().to_owned();
                            if !val.is_empty() {
                                result.book.entry("authors".into()).or_default().push(val);
                            }
                        }
                        Field::Description => {
                            let val = text_buf.trim().to_owned();
                            if !val.is_empty() {
                                result
                                    .book
                                    .entry("description".into())
                                    .or_default()
                                    .push(val);
                            }
                        }
                        Field::Creatim => {
                            if let (Some(y), Some(m), Some(d)) = (year, month, day)
                                && (1000..=9999).contains(&y)
                                && (1..=12).contains(&m)
                                && (1..=31).contains(&d)
                            {
                                result
                                    .book
                                    .entry("date".into())
                                    .or_default()
                                    .push(format!("{y:04}-{m:02}-{d:02}"));
                            }
                        }
                    }
                    text_buf.clear();
                    year = None;
                    month = None;
                    day = None;
                    field = None;
                }
                if ignorable_depth == Some(depth) {
                    ignorable_depth = None;
                }
                if info_depth == Some(depth) {
                    break;
                }
                depth = depth.saturating_sub(1);
                uc_stack.pop();
                group_start = false;
                pos += 1;
                if depth == 0 {
                    break;
                }
            }
            b'\\' => {
                pos += 1;
                let Some(&next) = data.get(pos) else {
                    break;
                };
                if next == b'*' && group_start {
                    if ignorable_depth.is_none() {
                        ignorable_depth = Some(depth);
                    }
                    pos += 1;
                    group_start = false;
                    continue;
                }
                group_start = false;
                let capturing_text = ignorable_depth.is_none()
                    && matches!(
                        field,
                        Some((Field::Title | Field::Author | Field::Description, _))
                    );
                if next == b'\'' {
                    if let (Some(&h1), Some(&h2)) = (data.get(pos + 1), data.get(pos + 2))
                        && let (Some(d1), Some(d2)) =
                            ((h1 as char).to_digit(16), (h2 as char).to_digit(16))
                    {
                        if capturing_text {
                            flush_utf16(&mut utf16_buf, &mut text_buf);
                            if text_buf.len() + raw_buf.len() < MAX_FIELD_BYTES {
                                raw_buf.push(((d1 << 4) | d2) as u8);
                            }
                        }
                        pos += 3;
                    } else {
                        pos += 1;
                    }
                    continue;
                }
                if !next.is_ascii_alphabetic() {
                    if capturing_text {
                        match next {
                            // Keep escaped literal ASCII (`\\`, `\{`, `\}`) in
                            // `raw_buf` so DBCS characters whose trail byte is
                            // 0x5C/0x7B/0x7D (e.g. CP932 `\'96\{` = 本, `\'83\\` = ソ,
                            // Big5 `\'b3\\` = 許) decode without splitting.
                            b'\\' | b'{' | b'}' => {
                                flush_utf16(&mut utf16_buf, &mut text_buf);
                                if text_buf.len() + raw_buf.len() < MAX_FIELD_BYTES {
                                    raw_buf.push(next);
                                }
                            }
                            b'~' | b'_' => {
                                flush_raw(&mut raw_buf, &mut text_buf, encoding);
                                flush_utf16(&mut utf16_buf, &mut text_buf);
                                let ch = if next == b'~' { '\u{00A0}' } else { '-' };
                                if text_buf.len() + ch.len_utf8() <= MAX_FIELD_BYTES {
                                    text_buf.push(ch);
                                }
                            }
                            _ => {
                                flush_raw(&mut raw_buf, &mut text_buf, encoding);
                                flush_utf16(&mut utf16_buf, &mut text_buf);
                            }
                        }
                    }
                    pos += 1;
                    continue;
                }
                let word_start = pos;
                while pos < data.len() && data[pos].is_ascii_alphabetic() {
                    pos += 1;
                }
                let word = &data[word_start..pos];
                let param_start = pos;
                if pos < data.len() && data[pos] == b'-' {
                    pos += 1;
                }
                let digits_start = pos;
                while pos < data.len() && data[pos].is_ascii_digit() {
                    pos += 1;
                }
                let param: Option<i32> = if pos > digits_start {
                    std::str::from_utf8(&data[param_start..pos])
                        .ok()
                        .and_then(|s| s.parse().ok())
                } else {
                    pos = param_start;
                    None
                };
                // A single space immediately terminates an RTF control word.
                if pos < data.len() && data[pos] == b' ' {
                    pos += 1;
                }
                if word == b"bin"
                    && let Some(skip) = param
                    && skip > 0
                {
                    pos = pos.saturating_add(skip as usize).min(data.len());
                    continue;
                }
                if word == b"ansicpg"
                    && depth == 1
                    && let Some(cpg) = param
                {
                    encoding = rtf_codepage(cpg);
                    continue;
                }
                if word == b"uc"
                    && let Some(uc) = param
                    && uc >= 0
                    && let Some(top) = uc_stack.last_mut()
                {
                    *top = (uc as usize).min(16);
                    continue;
                }
                if ignorable_depth.is_some() {
                    continue;
                }
                if info_depth.is_none() {
                    if depth == 2 && word == b"info" {
                        info_depth = Some(depth);
                    }
                    continue;
                }
                if let Some(info_d) = info_depth {
                    if field.is_none() && depth == info_d + 1 {
                        field = match word {
                            b"title" => Some((Field::Title, depth)),
                            b"author" => Some((Field::Author, depth)),
                            b"doccomm" => Some((Field::Description, depth)),
                            b"creatim" => Some((Field::Creatim, depth)),
                            _ => None,
                        };
                        if field.is_some() {
                            text_buf.clear();
                            raw_buf.clear();
                            utf16_buf.clear();
                            year = None;
                            month = None;
                            day = None;
                        }
                        continue;
                    }
                    if let Some((Field::Creatim, _)) = field {
                        match word {
                            b"yr" => year = param,
                            b"mo" => month = param,
                            b"dy" => day = param,
                            _ => {}
                        }
                        continue;
                    }
                    if capturing_text {
                        if word == b"u"
                            && let Some(code) = param
                        {
                            flush_raw(&mut raw_buf, &mut text_buf, encoding);
                            let unit = if code < 0 {
                                (code + 65536) as u16
                            } else {
                                code as u16
                            };
                            if text_buf.len() + utf16_buf.len() * 3 < MAX_FIELD_BYTES {
                                utf16_buf.push(unit);
                            }
                            let skip_count = uc_stack.last().copied().unwrap_or(1);
                            let mut skipped = 0;
                            while skipped < skip_count && pos < data.len() {
                                match data[pos] {
                                    b'\r' | b'\n' => pos += 1,
                                    b'{' | b'}' => break,
                                    b'\\' => {
                                        if data.get(pos + 1) == Some(&b'\'')
                                            && pos + 3 < data.len()
                                            && data[pos + 2].is_ascii_hexdigit()
                                            && data[pos + 3].is_ascii_hexdigit()
                                        {
                                            pos += 4;
                                            skipped += 1;
                                        } else if matches!(
                                            data.get(pos + 1),
                                            Some(b'\\' | b'{' | b'}')
                                        ) {
                                            pos += 2;
                                            skipped += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                    _ => {
                                        pos += 1;
                                        skipped += 1;
                                    }
                                }
                            }
                            continue;
                        }
                        let special = match word {
                            b"tab" => Some(" "),
                            b"endash" => Some("–"),
                            b"emdash" => Some("—"),
                            b"lquote" => Some("‘"),
                            b"rquote" => Some("’"),
                            b"ldblquote" => Some("“"),
                            b"rdblquote" => Some("”"),
                            b"bullet" => Some("•"),
                            _ => None,
                        };
                        if let Some(s) = special {
                            flush_raw(&mut raw_buf, &mut text_buf, encoding);
                            flush_utf16(&mut utf16_buf, &mut text_buf);
                            if text_buf.len() + s.len() <= MAX_FIELD_BYTES {
                                text_buf.push_str(s);
                            }
                        } else {
                            flush_raw(&mut raw_buf, &mut text_buf, encoding);
                            flush_utf16(&mut utf16_buf, &mut text_buf);
                        }
                    }
                }
            }
            b'\r' | b'\n' => {
                pos += 1;
            }
            _ => {
                group_start = false;
                if ignorable_depth.is_none()
                    && matches!(
                        field,
                        Some((Field::Title | Field::Author | Field::Description, _))
                    )
                {
                    // Buffer both literal ASCII (< 0x80) and high bytes
                    // continuously alongside `\'hh` escapes so DBCS trail bytes
                    // in ASCII range (e.g. CP932 `\'82l` = Ｍ, CP936/CP949/CP950)
                    // decode without splitting.
                    flush_utf16(&mut utf16_buf, &mut text_buf);
                    if text_buf.len() + raw_buf.len() < MAX_FIELD_BYTES {
                        raw_buf.push(byte);
                    }
                }
                pos += 1;
            }
        }
    }

    result
}

/// What a Word package holds that the Markdown leaves out and a reader would
/// want to know about: its review comments, which carry text of their own.
/// Missing optional comments are normal. A present but unreadable comments
/// part must not silently look like a document with no review comments.
fn read_docx(bytes: &[u8]) -> Metadata {
    let mut archive = match opc::Zip::open(bytes, opc::MAX_ENTRIES) {
        Ok(archive) => archive,
        // The document reader reports a package that is not a ZIP itself, but
        // it converts some that `opc::Zip` refuses (a repeated name, more
        // entries): their comments are present but unread, not absent.
        Err(message) => {
            return match zip::ZipArchive::new(Cursor::new(bytes)) {
                Ok(raw) if raw.index_for_name("word/comments.xml").is_some() => Metadata {
                    warnings: vec![format!(
                        "Word review comments could not be recovered: {message}"
                    )],
                    ..Metadata::default()
                },
                _ => Metadata::default(),
            };
        }
    };
    let mut result = Metadata::default();
    read_ooxml_core_props(&mut archive, &mut result);
    if archive
        .archive
        .index_for_name("word/comments.xml")
        .is_none()
    {
        return result;
    }
    match zip_text(&mut archive, "word/comments.xml").and_then(|xml| elements(&xml)) {
        Ok(elements) => {
            result.warnings.extend(
                comment_warning(
                    elements
                        .iter()
                        .filter(|element| element.name == "comment")
                        .count(),
                )
                .warnings,
            );
            result
        }
        Err(message) => {
            result.warnings.push(format!(
                "Word review comments could not be recovered: {message}"
            ));
            result
        }
    }
}

/// An OpenDocument text's comments (`office:annotation`), which the
/// Markdown leaves out as it does Word's. Counted while streaming
/// `content.xml`, without building it, since the document reader builds it
/// anyway. As for Word, comments that cannot be counted are reported rather
/// than taken for none.
fn read_odt(bytes: &[u8]) -> Metadata {
    let mut archive = match opc::Zip::open(bytes, opc::MAX_ENTRIES) {
        Ok(archive) => archive,
        // The document reader reports an invalid package itself.
        Err(_) if zip::ZipArchive::new(Cursor::new(bytes)).is_err() => {
            return Metadata::default();
        }
        // It converts some packages that `opc::Zip` refuses, as for Word.
        Err(message) => {
            return Metadata {
                warnings: vec![format!(
                    "OpenDocument comments could not be recovered: {message}"
                )],
                ..Metadata::default()
            };
        }
    };
    let mut result = Metadata::default();
    read_odf_meta(&mut archive, &mut result);
    let count = zip_text(&mut archive, "content.xml").and_then(|xml| {
        let mut reader = quick_xml::Reader::from_str(&xml);
        let mut count = 0usize;
        loop {
            match reader.read_event().map_err(|e| e.to_string())? {
                quick_xml::events::Event::Start(event) | quick_xml::events::Event::Empty(event)
                    if event.local_name().into_inner() == "annotation" =>
                {
                    count += 1;
                }
                quick_xml::events::Event::Eof => break,
                _ => {}
            }
        }
        Ok(count)
    });
    match count {
        Ok(count) => {
            result.warnings.extend(comment_warning(count).warnings);
            result
        }
        Err(message) => {
            result.warnings.push(format!(
                "OpenDocument comments could not be recovered: {message}"
            ));
            result
        }
    }
}

/// An OpenDocument spreadsheet's sheet names (the `table:table` elements of
/// `office:spreadsheet`, not tables nested in a cell), read while streaming
/// `content.xml`. The document reader reports a package it cannot read.
fn read_ods(bytes: &[u8]) -> Metadata {
    let mut result = Metadata::default();
    let Ok(mut archive) = opc::Zip::open(bytes, opc::MAX_ENTRIES) else {
        return result;
    };
    read_odf_meta(&mut archive, &mut result);
    let names =
        (|| {
            let xml = zip_text(&mut archive, "content.xml")?;
            let mut reader = quick_xml::Reader::from_str(&xml);
            let mut names = Vec::new();
            // The depth of the open element, and that of `office:spreadsheet`.
            let mut depth = 0usize;
            let mut spreadsheet = None;
            loop {
                match reader.read_event().map_err(|e| e.to_string())? {
                    quick_xml::events::Event::Start(event) => {
                        depth += 1;
                        match event.local_name().into_inner() {
                            "spreadsheet" if spreadsheet.is_none() => spreadsheet = Some(depth),
                            "table" if spreadsheet.is_some_and(|at| depth == at + 1) => {
                                if let Some(name) = event.attributes().flatten().find(|attribute| {
                                    attribute.key.local_name().into_inner() == "name"
                                }) {
                                    names.push(
                                        name.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                            .map_err(|e| e.to_string())?
                                            .into_owned(),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                    quick_xml::events::Event::Empty(event)
                        if event.local_name().into_inner() == "table"
                            && spreadsheet.is_some_and(|at| depth == at) =>
                    {
                        if let Some(name) = event
                            .attributes()
                            .flatten()
                            .find(|attribute| attribute.key.local_name().into_inner() == "name")
                        {
                            names.push(
                                name.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                    .map_err(|e| e.to_string())?
                                    .into_owned(),
                            );
                        }
                    }
                    quick_xml::events::Event::End(_) => {
                        if spreadsheet == Some(depth) {
                            break;
                        }
                        depth = depth.saturating_sub(1);
                    }
                    quick_xml::events::Event::Eof => break,
                    _ => {}
                }
            }
            Ok::<_, String>(names)
        })();
    result.sheets = names.unwrap_or_default();
    result
}

fn comment_warning(count: usize) -> Metadata {
    let mut result = Metadata::default();
    if count > 0 {
        result.warnings.push(format!(
            "The document has {count} review comment{}; comments are not included in the Markdown.",
            if count == 1 { "" } else { "s" }
        ));
    }
    result
}

fn biff_sheet_names(bytes: &[u8]) -> Result<Metadata, String> {
    let mut result = Metadata::default();
    let mut position = 0;
    let mut unicode = true;
    while position + 4 <= bytes.len() {
        let id = u16::from_le_bytes([bytes[position], bytes[position + 1]]);
        let len = usize::from(u16::from_le_bytes([
            bytes[position + 2],
            bytes[position + 3],
        ]));
        position += 4;
        let data = bytes
            .get(position..position + len)
            .ok_or("truncated workbook metadata")?;
        position += len;
        if id == 0x0809 && data.len() >= 2 {
            unicode = u16::from_le_bytes([data[0], data[1]]) >= 0x0600;
        }
        if id == 0x000a {
            break;
        }
        if id != 0x0085 || data.len() < 7 {
            continue;
        }
        if data[5] != 0 {
            continue;
        }
        let len = usize::from(data[6]);
        let name = if unicode {
            let flag = *data.get(7).ok_or("truncated worksheet name")?;
            if flag & 1 != 0 {
                let encoded = data
                    .get(8..8 + len * 2)
                    .ok_or("truncated UTF-16 worksheet name")?;
                String::from_utf16(
                    &encoded
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| u16::from_le_bytes([v[0], v[1]]))
                        .collect::<Vec<_>>(),
                )
                .map_err(|e| e.to_string())?
            } else {
                data.get(8..8 + len)
                    .ok_or("truncated worksheet name")?
                    .iter()
                    .map(|&byte| char::from(byte))
                    .collect()
            }
        } else {
            encoding_rs::WINDOWS_1252
                .decode(data.get(7..7 + len).ok_or("truncated worksheet name")?)
                .0
                .into_owned()
        };
        result.sheets.push(name);
    }
    Ok(result)
}

/// Sheet names from an XLSB `workbook.bin`, a stream of records (MS-XLSB
/// 2.1.4) whose type and size are little-endian groups of seven bits. Each
/// BrtBundleSh names a sheet: its state (1 hidden, 2 very hidden; the
/// spreadsheet reader converts those too, under a marked heading), tab id,
/// relationship id and name.
fn xlsb_sheet_names(bytes: &[u8]) -> Result<Metadata, String> {
    const BRT_BUNDLE_SH: usize = 156;
    fn number(bytes: &[u8], position: &mut usize, groups: usize) -> Result<usize, String> {
        let mut value = 0;
        for group in 0..groups {
            let byte = *bytes.get(*position).ok_or("truncated workbook record")?;
            *position += 1;
            value |= usize::from(byte & 0x7f) << (7 * group);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err("invalid workbook record header".into())
    }
    fn u32_at(data: &[u8], position: &mut usize) -> Result<u32, String> {
        let value = data
            .get(*position..*position + 4)
            .ok_or("truncated worksheet record")?;
        *position += 4;
        Ok(u32::from_le_bytes([value[0], value[1], value[2], value[3]]))
    }
    /// An XLWideString, or none for the null XLNullableWideString.
    fn wide(data: &[u8], position: &mut usize) -> Result<Option<String>, String> {
        let units = u32_at(data, position)?;
        if units == u32::MAX {
            return Ok(None);
        }
        let end = usize::try_from(units)
            .ok()
            .and_then(|units| units.checked_mul(2))
            .and_then(|length| position.checked_add(length))
            .ok_or("truncated worksheet name")?;
        let encoded = data.get(*position..end).ok_or("truncated worksheet name")?;
        *position = end;
        let units: Vec<u16> = encoded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|unit| u16::from_le_bytes(*unit))
            .collect();
        String::from_utf16(&units)
            .map(Some)
            .map_err(|e| e.to_string())
    }
    let mut result = Metadata::default();
    let mut position = 0;
    while position < bytes.len() {
        let id = number(bytes, &mut position, 2)?;
        let size = number(bytes, &mut position, 4)?;
        let data = position
            .checked_add(size)
            .and_then(|end| bytes.get(position..end))
            .ok_or("truncated workbook record")?;
        position += size;
        if id != BRT_BUNDLE_SH {
            continue;
        }
        let mut field = 0;
        // hsState: hidden sheets are listed too.
        u32_at(data, &mut field)?;
        u32_at(data, &mut field)?;
        wide(data, &mut field)?;
        let name = wide(data, &mut field)?.ok_or("worksheet has no name")?;
        result.sheets.push(name);
    }
    Ok(result)
}

pub(super) fn read(bytes: &[u8], extension: &str) -> Metadata {
    let parsed = match extension {
        "docx" | "docm" => return read_docx(bytes),
        "pptx" | "pptm" | "ppsx" | "ppsm" => return read_ooxml_meta_only(bytes),
        "odt" => return read_odt(bytes),
        "ods" => return read_ods(bytes),
        "odp" => return read_odf_meta_only(bytes),
        "rtf" => return read_rtf(bytes),
        "xlsx" | "xlsm" | "xlsb" | "epub" => read_zip(bytes, extension),
        "xls" => (|| {
            let mut compound =
                cfb::CompoundFile::open(Cursor::new(bytes)).map_err(|e| e.to_string())?;
            let name = if compound.is_stream("/Workbook") {
                "/Workbook"
            } else {
                "/Book"
            };
            let stream = compound.open_stream(name).map_err(|e| e.to_string())?;
            let mut workbook = Vec::new();
            stream
                .take(MAX_METADATA_BYTES + 1)
                .read_to_end(&mut workbook)
                .map_err(|e| e.to_string())?;
            if workbook.len() as u64 > MAX_METADATA_BYTES {
                return Err("workbook metadata exceeds the size limit".into());
            }
            biff_sheet_names(&workbook)
        })(),
        _ => return Metadata::default(),
    };
    parsed.unwrap_or_else(|message| Metadata {
        warnings: vec![format!(
            "Package metadata could not be recovered: {message}"
        )],
        ..Metadata::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn archive(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, content) in parts {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(content.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    #[test]
    fn xlsx_names_follow_package_relationships_and_list_hidden_sheets() {
        let bytes = archive(&[
            (
                "_rels/.rels",
                "<Relationships><Relationship Type='urn:test/officeDocument' Target='/custom/book.xml'/></Relationships>",
            ),
            (
                "custom/book.xml",
                "<workbook><sheets><sheet name='A &amp; B'/><sheet name='Hidden' state='veryHidden'/></sheets></workbook>",
            ),
        ]);
        let metadata = read(&bytes, "xlsx");
        // A hidden sheet is converted (marked in its heading), not warned about.
        assert_eq!(metadata.sheets, ["A & B", "Hidden"]);
        assert!(metadata.warnings.is_empty());
    }

    #[test]
    fn the_workbook_target_is_resolved_as_a_relationship_reference() {
        let rels = |target: &str| {
            format!(
                "<Relationships><Relationship Type='urn:test/officeDocument' Target='{target}'/></Relationships>"
            )
        };
        let book = "<workbook><sheets><sheet name='One'/></sheets></workbook>";
        let escaped = rels("./custom/my%20book.xml");
        let bytes = archive(&[("_rels/.rels", &escaped), ("custom/my book.xml", book)]);
        assert_eq!(read(&bytes, "xlsx").sheets, ["One"]);
        let outside = rels("../custom/book.xml");
        let bytes = archive(&[("_rels/.rels", &outside), ("custom/book.xml", book)]);
        let metadata = read(&bytes, "xlsx");
        assert!(metadata.sheets.is_empty());
        assert!(metadata.warnings[0].contains("escapes package root"));
    }

    fn epub(opf: &str) -> Metadata {
        let bytes = archive(&[
            (
                "META-INF/container.xml",
                "<container><rootfiles><rootfile full-path='book/package.opf'/></rootfiles></container>",
            ),
            ("book/package.opf", opf),
        ]);
        read(&bytes, "epub")
    }

    #[test]
    fn epub_facts_keep_every_author_and_leave_out_the_identifier() {
        let metadata = epub(
            "<package><metadata xmlns:dc='urn:dc'><dc:creator>A</dc:creator><dc:title>Book</dc:title><dc:creator>B</dc:creator><dc:language>zh</dc:language><dc:identifier>ID</dc:identifier></metadata></package>",
        );
        assert_eq!(metadata.title().as_deref(), Some("Book"));
        assert_eq!(
            serde_json::Value::Object(metadata.document_meta()),
            serde_json::json!({"authors":["A","B"],"language":"zh"})
        );
    }

    #[test]
    fn epub_facts_are_plain_text_and_dates_are_dates() {
        // The owner's epubBuilder shape: EPUB 2, an empty ISBN, an
        // ideographic indent in the description.
        let metadata = epub(concat!(
            "<package version='2.0'><metadata xmlns:dc='urn:dc' xmlns:opf='urn:opf'>",
            "<dc:title>人月神话(二十周年纪念版)</dc:title>",
            "<dc:creator opf:role='aut'>[美] 弗雷德里克·布鲁克斯</dc:creator>",
            "<dc:publisher>epub掌上书苑</dc:publisher><dc:date>2011-03-03</dc:date>",
            "<dc:language>zh_CN</dc:language><dc:identifier opf:scheme='ISBN'></dc:identifier>",
            "<dc:description>\u{3000}\u{3000}本书的最大特点——紧跟时代。\n\u{3000}\u{3000}在写作风格上</dc:description>",
            "</metadata></package>",
        ));
        assert_eq!(
            serde_json::Value::Object(metadata.document_meta()),
            serde_json::json!({
                "authors": ["[美] 弗雷德里克·布鲁克斯"],
                "language": "zh_CN",
                "publisher": "epub掌上书苑",
                "date": "2011-03-03",
                "description": "本书的最大特点——紧跟时代。 在写作风格上",
            })
        );
        // Calibre: escaped HTML in the description, a midnight timestamp.
        let calibre = epub(concat!(
            "<package><metadata xmlns:dc='urn:dc'><dc:title>T</dc:title>",
            "<dc:date>2019-05-01T00:00:00+00:00</dc:date>",
            "<dc:description>&lt;p&gt;A &amp;amp; B&lt;/p&gt;&lt;p&gt;Next&lt;/p&gt;</dc:description>",
            "</metadata></package>",
        ));
        let facts = calibre.document_meta();
        assert_eq!(facts["date"], "2019-05-01");
        assert_eq!(facts["description"], "A & B Next");
        // Calibre's "no date", and a book with no metadata at all.
        let undated = epub(
            "<package><metadata xmlns:dc='urn:dc'><dc:date>0101-01-01T00:00:00+00:00</dc:date><dc:date>2001-02-03T10:00:00Z</dc:date></metadata></package>",
        );
        assert!(undated.document_meta().is_empty());
        let bare = epub("<package><metadata/></package>");
        assert!(bare.document_meta().is_empty());
        assert_eq!(bare.title(), None);
    }

    #[test]
    fn package_entities_and_book_fields_are_preserved() {
        let values = elements("<metadata xmlns:dc='urn:dc'><dc:title>A &amp; B</dc:title><dc:creator>作者</dc:creator><dc:identifier id='a'>urn:one</dc:identifier></metadata>").unwrap();
        assert_eq!(values[0].text, "A & B");
        assert_eq!(values[1].text, "作者");
        assert_eq!(values[2].attributes["id"], "a");
        assert!(elements("<!DOCTYPE x><x/>").is_err());
    }

    #[test]
    fn mixed_content_preserves_ancestor_text_without_truncation() {
        let values = elements("<metadata><description> 前 <b>bold &amp; &#x4E2D;</b><![CDATA[<tail>]]> 后 </description></metadata>").unwrap();
        let description = values
            .iter()
            .find(|item| item.name == "description")
            .unwrap();
        assert_eq!(description.text, "前 bold & 中<tail> 后");
        assert_eq!(values.last().unwrap().text, description.text);
    }

    #[test]
    fn aggregate_text_budget_counts_ancestors_and_completed_siblings() {
        // Four copies of "abc" across two siblings and their parent: 12 bytes.
        let xml = "<a><b>abc</b><c>abc</c></a>";
        assert!(elements_with_limits(xml, 12, 3).is_ok());
        let error = elements_with_limits(xml, 11, 3).err().unwrap();
        assert!(error.contains("aggregate size limit"));
        // Three event kinds must consume the same shared byte budget.
        for xml in [
            "<a><b>abc</b></a>",
            "<a><b><![CDATA[abc]]></b></a>",
            "<a><b>&#x4E2D;</b></a>",
        ] {
            assert!(elements_with_limits(xml, 6, 2).is_ok());
            assert!(elements_with_limits(xml, 5, 2).is_err());
        }
    }

    #[test]
    fn metadata_limits_reject_amplification_before_large_allocations() {
        let xml = format!(
            "{}{}{}",
            "<a>".repeat(255),
            "x".repeat(1024),
            "</a>".repeat(255)
        );
        assert!(
            elements_with_limits(&xml, 4096, 256)
                .err()
                .unwrap()
                .contains("aggregate size limit")
        );
        assert!(elements_with_limits("<a><b/><c/></a>", 0, 3).is_ok());
        assert!(
            elements_with_limits("<a><b/><c/></a>", 0, 2)
                .err()
                .unwrap()
                .contains("element count")
        );
        assert!(elements_with_limits("<a><b></b><c/></a>", 0, 2).is_err());
    }

    #[test]
    fn docx_comment_parts_warn_on_limits_or_invalid_xml_but_not_when_absent() {
        let missing = archive(&[("word/document.xml", "<document/>")]);
        assert!(read(&missing, "docx").warnings.is_empty());
        let valid = archive(&[(
            "word/comments.xml",
            "<comments><comment><text>review</text></comment></comments>",
        )]);
        assert_eq!(read(&valid, "docx").warnings.len(), 1);
        assert!(read(&valid, "docx").warnings[0].contains("1 review comment"));
        let expanded = format!(
            "<comments><comment>{}{}{}</comment></comments>",
            "<a>".repeat(250),
            "x".repeat(70_000),
            "</a>".repeat(250)
        );
        for (xml, reason) in [
            ("<comments><comment>", "incomplete package metadata"),
            (expanded.as_str(), "aggregate size limit"),
        ] {
            let bytes = archive(&[("word/comments.xml", xml)]);
            let metadata = read(&bytes, "docx");
            assert_eq!(metadata.warnings.len(), 1);
            assert!(metadata.warnings[0].contains("Word review comments could not be recovered"));
            assert!(metadata.warnings[0].contains(reason));
        }
    }

    #[test]
    fn comments_in_a_package_only_the_document_reader_accepts_are_reported() {
        let repeat = |bytes: Vec<u8>, from: &[u8], to: &[u8]| {
            let mut bytes = bytes;
            for at in 0..=bytes.len() - from.len() {
                if bytes[at..].starts_with(from) {
                    bytes[at..at + to.len()].copy_from_slice(to);
                }
            }
            bytes
        };
        let docx = repeat(
            archive(&[
                ("word/comments.xml", "<comments><comment/></comments>"),
                ("word/document.xml", "<document/>"),
                ("word/commentz.xml", "<comments/>"),
            ]),
            b"word/commentz.xml",
            b"word/comments.xml",
        );
        let metadata = read(&docx, "docx");
        assert_eq!(metadata.warnings.len(), 1, "{:?}", metadata.warnings);
        assert!(metadata.warnings[0].contains("Word review comments could not be recovered"));
        assert!(metadata.warnings[0].contains("repeats an entry name"));
        let plain = repeat(
            archive(&[
                ("word/document.xml", "<document/>"),
                ("word/documenz.xml", ""),
            ]),
            b"word/documenz.xml",
            b"word/document.xml",
        );
        assert!(read(&plain, "docx").warnings.is_empty());
        let odt = repeat(
            archive(&[("content.xml", "<x/>"), ("contenz.xml", "<x/>")]),
            b"contenz.xml",
            b"content.xml",
        );
        let metadata = read(&odt, "odt");
        assert_eq!(metadata.warnings.len(), 1, "{:?}", metadata.warnings);
        assert!(metadata.warnings[0].contains("OpenDocument comments could not be recovered"));
        assert!(read(b"not a zip", "docx").warnings.is_empty());
        assert!(read(b"not a zip", "odt").warnings.is_empty());
    }

    #[test]
    fn odt_comments_warn_when_counted_or_unreadable() {
        let content = |body: &str| {
            format!(
                "<office:document-content xmlns:office=\"urn:oasis:names:tc:opendocument:xmlns:office:1.0\"><office:body>{body}</office:body></office:document-content>"
            )
        };
        let none = archive(&[("content.xml", &content("<p/>"))]);
        assert!(read(&none, "odt").warnings.is_empty());
        let two = archive(&[(
            "content.xml",
            &content("<office:annotation/><office:annotation><p/></office:annotation>"),
        )]);
        assert_eq!(read(&two, "odt").warnings.len(), 1);
        assert!(read(&two, "odt").warnings[0].contains("2 review comments"));
        let malformed = archive(&[(
            "content.xml",
            "<office:document-content><office:annotation/></office:body>",
        )]);
        let metadata = read(&malformed, "odt");
        assert_eq!(metadata.warnings.len(), 1, "{:?}", metadata.warnings);
        assert!(metadata.warnings[0].contains("OpenDocument comments could not be recovered"));
    }

    #[test]
    fn a_truncated_xlsb_workbook_record_is_reported() {
        // Record type 0 declares five bytes and holds two.
        let bytes = archive(&[("xl/workbook.bin", "\u{0}\u{5}ab")]);
        let metadata = read(&bytes, "xlsb");
        assert!(metadata.sheets.is_empty());
        assert_eq!(metadata.warnings.len(), 1);
        assert!(metadata.warnings[0].contains("truncated workbook record"));
    }

    #[test]
    fn biff_unicode_sheet_name_and_hidden_status() {
        let mut bytes = vec![0x09, 0x08, 2, 0, 0, 6];
        let mut record = vec![0, 0, 0, 0, 0, 0, 2, 1];
        for ch in "数据".encode_utf16() {
            record.extend(ch.to_le_bytes());
        }
        bytes.extend([0x85, 0, record.len() as u8, 0]);
        bytes.extend(&record);
        assert_eq!(biff_sheet_names(&bytes).unwrap().sheets, ["数据"]);
        bytes[14] = 1;
        assert_eq!(biff_sheet_names(&bytes).unwrap().sheets, ["数据"]);
        assert!(biff_sheet_names(&bytes).unwrap().warnings.is_empty());
    }

    #[test]
    fn epub_rootfile_selects_oebps_package_over_alternate_pdf_rendition() {
        let bytes = archive(&[
            (
                "META-INF/container.xml",
                concat!(
                    r#"<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">"#,
                    r#"<rootfiles>"#,
                    r#"<rootfile full-path="PDF/book.pdf" media-type="application/pdf"/>"#,
                    r#"<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>"#,
                    r#"</rootfiles></container>"#,
                ),
            ),
            ("PDF/book.pdf", "%PDF-1.4\nnot utf8 xml"),
            (
                "OEBPS/content.opf",
                "<package><metadata xmlns:dc='urn:dc'><dc:title>PDF First Book</dc:title><dc:creator>Ada</dc:creator></metadata></package>",
            ),
        ]);
        let metadata = read(&bytes, "epub");
        assert!(metadata.warnings.is_empty(), "{:?}", metadata.warnings);
        assert_eq!(metadata.title().as_deref(), Some("PDF First Book"));
        assert_eq!(
            metadata.document_meta()["authors"],
            serde_json::json!(["Ada"])
        );
    }

    #[test]
    fn ooxml_core_properties_cover_docx_pptx_xlsx_and_reject_unsafe_targets() {
        let core = concat!(
            r#"<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" "#,
            r#"xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">"#,
            r#"<dc:title>Spec Guide</dc:title><dc:creator>Elena Vance</dc:creator>"#,
            r#"<dcterms:created>2026-01-15T00:00:00Z</dcterms:created></cp:coreProperties>"#,
        );
        for ext in ["docx", "pptx"] {
            let bytes = archive(&[("docProps/core.xml", core)]);
            let meta = read(&bytes, ext);
            assert_eq!(meta.title().as_deref(), Some("Spec Guide"), "{ext}");
            assert_eq!(
                meta.document_meta()["authors"],
                serde_json::json!(["Elena Vance"]),
                "{ext}"
            );
            assert_eq!(meta.document_meta()["date"], "2026-01-15", "{ext}");
            assert!(meta.warnings.is_empty(), "{ext}: {:?}", meta.warnings);
        }
        // Custom relationship target for XLSX core properties alongside workbook sheets.
        let xlsx = archive(&[
            (
                "_rels/.rels",
                concat!(
                    r#"<Relationships>"#,
                    r#"<Relationship Type="urn:t/officeDocument" Target="xl/workbook.xml"/>"#,
                    r#"<Relationship Type="urn:t/metadata/core-properties" Target="custom/props.xml"/>"#,
                    r#"</Relationships>"#,
                ),
            ),
            (
                "xl/workbook.xml",
                "<workbook><sheets><sheet name='Main'/></sheets></workbook>",
            ),
            ("custom/props.xml", core),
        ]);
        let meta = read(&xlsx, "xlsx");
        assert_eq!(meta.sheets, ["Main"]);
        assert_eq!(meta.title().as_deref(), Some("Spec Guide"));
        assert_eq!(
            meta.document_meta()["authors"],
            serde_json::json!(["Elena Vance"])
        );

        // Path-traversal core-properties target is ignored without falling back.
        let traversal = archive(&[
            (
                "_rels/.rels",
                r#"<Relationships><Relationship Type="urn:t/metadata/core-properties" Target="../../etc/passwd"/></Relationships>"#,
            ),
            ("docProps/core.xml", core),
        ]);
        let meta = read(&traversal, "docx");
        assert_eq!(meta.title(), None);
        assert!(meta.document_meta().is_empty());

        // XML DOCTYPE in core.xml is rejected safely.
        let doctype = archive(&[(
            "docProps/core.xml",
            "<!DOCTYPE x><cp:coreProperties><dc:title>Blocked</dc:title></cp:coreProperties>",
        )]);
        let meta = read(&doctype, "pptx");
        assert_eq!(meta.title(), None);
    }

    #[test]
    fn odf_meta_xml_reads_title_dedups_author_and_falls_back_to_initial_creator() {
        let meta_both = concat!(
            r#"<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" "#,
            r#"xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0">"#,
            r#"<office:meta><dc:title>ODF Report</dc:title>"#,
            r#"<meta:initial-creator>张伟</meta:initial-creator><dc:creator>张伟</dc:creator>"#,
            r#"<dc:date>2026-01-15T00:00:00Z</dc:date></office:meta></office:document-meta>"#,
        );
        let odt_bytes = archive(&[
            ("meta.xml", meta_both),
            ("content.xml", "<office:document-content/>"),
        ]);
        let odt_meta = read(&odt_bytes, "odt");
        assert_eq!(odt_meta.title().as_deref(), Some("ODF Report"));
        assert_eq!(
            odt_meta.document_meta()["authors"],
            serde_json::json!(["张伟"])
        );
        assert_eq!(odt_meta.document_meta()["date"], "2026-01-15");

        let ods_bytes = archive(&[
            ("meta.xml", meta_both),
            (
                "content.xml",
                r#"<office:document-content><office:body><office:spreadsheet><table:table table:name="Sales"/></office:spreadsheet></office:body></office:document-content>"#,
            ),
        ]);
        let ods_meta = read(&ods_bytes, "ods");
        assert_eq!(ods_meta.sheets, ["Sales"]);
        assert_eq!(ods_meta.title().as_deref(), Some("ODF Report"));

        let initial_only = concat!(
            r#"<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" "#,
            r#"xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0">"#,
            r#"<office:meta><dc:title>Deck</dc:title><meta:initial-creator>Initial Author</meta:initial-creator></office:meta></office:document-meta>"#,
        );
        let odp_meta = read(&archive(&[("meta.xml", initial_only)]), "odp");
        assert_eq!(odp_meta.title().as_deref(), Some("Deck"));
        assert_eq!(
            odp_meta.document_meta()["authors"],
            serde_json::json!(["Initial Author"])
        );
    }

    #[test]
    fn rtf_info_extracts_ascii_unicode_codepage_and_respects_bounds() {
        let ascii = br"{\rtf1\ansi\ansicpg1252{\info{\title RTF \{Spec\} \\ Guide}{\author Elena Vance}{\doccomm Summary note}{\creatim\yr2026\mo3\dy9}}{\pard Body}}";
        let meta = read(ascii, "rtf");
        assert_eq!(meta.title().as_deref(), Some(r"RTF {Spec} \ Guide"));
        assert_eq!(
            meta.document_meta(),
            serde_json::json!({
                "authors": ["Elena Vance"],
                "date": "2026-03-09",
                "description": "Summary note",
            })
            .as_object()
            .unwrap()
            .clone()
        );

        // CJK via signed \uN escapes (positive + negative) and GBK \'hh bytes.
        let unicode = br"{\rtf1\ansi\ansicpg936\uc1{\info{\title \'d6\'d0\'ce\'c4\u-29715?}{\author \u24352?\u20255?}{\*\author Ignored}}{\pard Body}}";
        let meta = read(unicode, "rtf");
        assert_eq!(meta.title().as_deref(), Some("中文语"));
        assert_eq!(meta.document_meta()["authors"], serde_json::json!(["张伟"]));

        // Surrogate pair (\u-10179?\u-8576? = U+1F680 🚀) and \uc2 fallback skip.
        let emoji = br"{\rtf1\ansi\uc2{\info{\title Launch \u-10179??\u-8576??}{\author Team}}}";
        let meta = read(emoji, "rtf");
        assert_eq!(meta.title().as_deref(), Some("Launch 🚀"));

        // Deeply nested malformed RTF exits cleanly within depth bounds.
        let deep = format!("{{\\rtf1{}{}}}", "{".repeat(400), "}".repeat(400));
        let meta = read(deep.as_bytes(), "rtf");
        assert_eq!(meta.title(), None);
    }

    #[test]
    fn rtf_info_decodes_dbcs_characters_with_ascii_trail_bytes_losslessly() {
        // F14 regression: DBCS characters whose trail byte falls in ASCII
        // (< 0x80), including literal letters and escaped `\\`/`\{`/`\}`,
        // must not split when buffering raw bytes.
        // CP932 (Shift_JIS):
        // - `\'82l` = 0x82 0x6C = `Ｍ` (U+FF2D)
        // - `\'83\\` = 0x83 0x5C = `ソ` (U+30BD)
        // - `\'93\'fa\'96\{` = 0x93 0xFA 0x96 0x7B = `日本`
        let cp932 =
            br"{\rtf1\ansi\ansicpg932{\info{\title \'82l \'83\\ \'93\'fa\'96\{}{\author \'82lTest}}{\pard Body}}";
        let meta = read(cp932, "rtf");
        assert_eq!(meta.title().as_deref(), Some("Ｍ ソ 日本"));
        assert_eq!(
            meta.document_meta()["authors"],
            serde_json::json!(["ＭTest"])
        );

        // CP936 (GBK/GB18030): `\'81@` = 0x81 0x40 = `丂` (U+4E02)
        let cp936 =
            br"{\rtf1\ansi\ansicpg936{\info{\title \'81@Report}{\author \'81@}}{\pard Body}}";
        let meta = read(cp936, "rtf");
        assert_eq!(meta.title().as_deref(), Some("丂Report"));
        assert_eq!(meta.document_meta()["authors"], serde_json::json!(["丂"]));

        // CP949 (EUC-KR/UHC): `\'81A` = 0x81 0x41 = `갂` (U+AC02)
        let cp949 = br"{\rtf1\ansi\ansicpg949{\info{\title \'81ADoc}}{\pard Body}}";
        let meta = read(cp949, "rtf");
        assert_eq!(meta.title().as_deref(), Some("갂Doc"));

        // CP950 (Big5): `\'b3\\` = 0xB3 0x5C = `許`, `\'a5\\` = 0xA5 0x5C = `功`, `\'bb\\` = 0xBB 0x5C = `蓋`
        let cp950 = br"{\rtf1\ansi\ansicpg950{\info{\title \'b3\\\'a5\\\'bb\\}}{\pard Body}}";
        let meta = read(cp950, "rtf");
        assert_eq!(meta.title().as_deref(), Some("許功蓋"));
    }
}
