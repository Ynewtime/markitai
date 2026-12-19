use crate::{Document, Error, Result};
use encoding_rs::{BIG5, EUC_JP, EUC_KR, Encoding, GB18030, SHIFT_JIS};
use serde_json::Value;
use std::borrow::Cow;

pub(super) fn decode(bytes: &[u8]) -> Result<Cow<'_, str>> {
    decode_source(bytes, false).map(|(text, _)| text)
}

// Structured readers consume the source by reference. Keep valid
// UTF-8 in the input buffer and let the original decoder handle all
// other encodings and incomplete BOM-marked tails.
fn decode_source(bytes: &[u8], recover_tail: bool) -> Result<(Cow<'_, str>, Option<String>)> {
    if let Ok(text) = simdutf8::basic::from_utf8(bytes) {
        return Ok((
            Cow::Borrowed(text.strip_prefix('\u{feff}').unwrap_or(text)),
            None,
        ));
    }
    let (text, warning) = decode_with(bytes, |_| None, recover_tail)?;
    Ok((Cow::Owned(text), warning))
}

/// Decode plain text or a delimited table, which carry no encoding label.
///
/// BOM-marked and valid UTF-8 input keeps the single validation pass of
/// [`decode`]. Other bytes are offered to the East Asian legacy encodings that
/// local tools still write (Chinese and Japanese Excel and Notepad exports);
/// see [`guess_legacy`]. The second value is a warning when the encoding
/// could not be told apart or a BOM-marked final character was incomplete.
pub(super) fn decode_legacy(bytes: &[u8]) -> Result<(String, Option<String>)> {
    decode_with(bytes, guess_legacy, true)
}

/// Plain text or Markdown bytes as a document.
pub(super) fn plain(bytes: Vec<u8>) -> Result<Document> {
    // The SIMD validator also handles mixed ASCII and multibyte prose
    // without decoding the whole buffer into a second allocation.
    let (markdown, warning) =
        if Encoding::for_bom(&bytes).is_none() && simdutf8::basic::from_utf8(&bytes).is_ok() {
            // SAFETY: the entire, unchanged buffer passed UTF-8 validation above.
            (unsafe { String::from_utf8_unchecked(bytes) }, None)
        } else {
            decode_legacy(&bytes)?
        };
    Ok(Document {
        markdown,
        warnings: warning.into_iter().collect(),
        ..Document::default()
    })
}

/// CSV or TSV bytes as a table document. `default` is the delimiter the
/// extension names; the decoded text may show another (see [`sniff_delimiter`]).
pub(super) fn delimited_bytes(bytes: &[u8], default: u8) -> Result<Document> {
    if let Ok(valid) = simdutf8::basic::from_utf8(bytes) {
        let text = valid.strip_prefix('\u{feff}').unwrap_or(valid);
        return delimited(text, sniff_delimiter(text, default));
    }
    let (source, warning) = decode_legacy(bytes)?;
    let mut document = delimited(&source, sniff_delimiter(&source, default))?;
    document.warnings.extend(warning);
    Ok(document)
}

/// Delimiters a delimited text file is read with, in the order that breaks a
/// tie after the extension's own.
const DELIMITERS: [u8; 4] = *b",\t;|";
/// Records the delimiter is judged on.
const SNIFF_RECORDS: usize = 50;
/// Bytes the judged records are cut from, so one long line costs little.
const SNIFF_BYTES: usize = 64 * 1024;
/// Share of the judged records that must have the most common field count, as
/// a numerator over [`SHARE_DEN`]: a title line or a total row may differ.
const SHARE_NUM: usize = 4;
const SHARE_DEN: usize = 5;

/// What one delimiter makes of the first records.
struct Reading {
    delimiter: u8,
    /// The most common field count (the larger one on a tie).
    width: usize,
    /// Records with that count, and records judged.
    agree: usize,
    records: usize,
    /// Whether every field holding a comma reads as a number written with a
    /// decimal comma (`1.234,50`, `99,00`), and at least one does.
    decimal_commas: bool,
}

/// The delimiter of delimited text, which carries none of its own: a
/// semicolon-separated export from a European Excel, a tab-separated
/// "Unicode Text" file named `.csv`, a pipe-separated dump.
///
/// Each of `,` `\t` `;` `|` splits the first [`SNIFF_RECORDS`] records,
/// quote-aware (a delimiter inside a quoted field does not split it). A
/// delimiter qualifies when it splits records into more than one field and
/// at least four in five records have its most common field count. The
/// qualifying delimiter whose count the most records share wins, then the
/// one that splits into more fields, then `default` (the extension's: `,` for
/// `.csv`, a tab for `.tsv`). When none qualifies `default` stays.
///
/// Commas inside a semicolon or tab file are decimal separators when every
/// field holding one reads as such a number; the comma then never competes,
/// so `José;Zürich;1.234,50` keeps `1.234,50` whole even in a file whose
/// every row has one amount.
pub(super) fn sniff_delimiter(source: &str, default: u8) -> u8 {
    let sample = sniff_sample(source);
    let truncated = sample.len() < source.len();
    // A delimiter absent from the sample cannot split a field. With
    // no competitor, even a non-qualifying default wins by fallback.
    let possible = |d: u8| sample.as_bytes().contains(&d);
    if !DELIMITERS.iter().any(|&d| d != default && possible(d)) {
        return default;
    }
    let readings: Vec<Reading> = DELIMITERS
        .iter()
        .filter(|&&d| possible(d))
        .filter_map(|&delimiter| reading(sample, delimiter, truncated))
        .collect();
    let decimal_commas = readings
        .iter()
        .any(|r| r.delimiter != b',' && qualifies(r) && r.decimal_commas);
    let mut best: Option<&Reading> = None;
    for candidate in readings.iter().filter(|r| qualifies(r)) {
        if candidate.delimiter == b',' && decimal_commas {
            continue;
        }
        let better = match best {
            None => true,
            Some(current) => {
                // Shares compared exactly, as cross products.
                let (a, b) = (
                    candidate.agree * current.records,
                    current.agree * candidate.records,
                );
                a > b
                    || (a == b && candidate.width > current.width)
                    || (a == b
                        && candidate.width == current.width
                        && candidate.delimiter == default)
            }
        };
        if better {
            best = Some(candidate);
        }
    }
    best.map_or(default, |reading| reading.delimiter)
}

fn qualifies(reading: &Reading) -> bool {
    reading.width > 1 && reading.agree * SHARE_DEN >= reading.records * SHARE_NUM
}

/// The first [`SNIFF_RECORDS`] lines of `source`, at most [`SNIFF_BYTES`]
/// and cut at a line end where there is one; a quoted field may still run
/// past the cut, which the caller then leaves out of the judgement.
fn sniff_sample(source: &str) -> &str {
    let mut end = source.len().min(SNIFF_BYTES);
    while !source.is_char_boundary(end) {
        end -= 1;
    }
    let head = &source[..end];
    let mut lines = 0;
    for (at, byte) in head.bytes().enumerate() {
        if byte == b'\n' {
            lines += 1;
            if lines == SNIFF_RECORDS {
                return &head[..=at];
            }
        }
    }
    if end < source.len()
        && let Some(at) = head.rfind('\n')
    {
        return &head[..=at];
    }
    head
}

fn reading(sample: &str, delimiter: u8, truncated: bool) -> Option<Reading> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(sample.as_bytes());
    let mut widths = Vec::with_capacity(SNIFF_RECORDS);
    let mut commas = 0usize;
    let mut decimal = true;
    let mut record = csv::StringRecord::new();
    for _ in 0..SNIFF_RECORDS {
        if !matches!(reader.read_record(&mut record), Ok(true)) {
            break;
        }
        // A blank line is no record of the table.
        if record.len() == 1 && record[0].trim().is_empty() {
            continue;
        }
        widths.push(record.len());
        for field in record.iter().filter(|field| field.contains(',')) {
            commas += 1;
            decimal &= is_decimal_comma_number(field);
        }
    }
    // The last record of a cut sample may be a quoted field cut short.
    if truncated {
        widths.pop();
    }
    if widths.is_empty() {
        return None;
    }
    let mut counts: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for &width in &widths {
        *counts.entry(width).or_default() += 1;
    }
    let (width, agree) = counts
        .iter()
        .max_by_key(|&(&width, &count)| (count, width))
        .map(|(&width, &count)| (width, count))?;
    Some(Reading {
        delimiter,
        width,
        agree,
        records: widths.len(),
        decimal_commas: decimal && commas > 0,
    })
}

/// A number written with a decimal comma: an optional sign or currency
/// symbol, digits optionally grouped by `.`, spaces or apostrophes, one
/// comma, then digits (`-1.234,50`, `99,00`, `€ 12,5`, `12,5 %`).
fn is_decimal_comma_number(field: &str) -> bool {
    let field = field.trim().trim_start_matches(['-', '+', '(']);
    let field = field.trim_end_matches([')', '%', ' ', '€', '$', '£']);
    let field = field.trim_start_matches(['€', '$', '£', ' ']);
    let Some((whole, fraction)) = field.split_once(',') else {
        return false;
    };
    !whole.is_empty()
        && !fraction.is_empty()
        && whole.starts_with(|c: char| c.is_ascii_digit())
        && whole
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | ' ' | '\'' | '\u{a0}'))
        && fraction.chars().all(|c| c.is_ascii_digit())
}

/// Prose markup follows the plain Unicode policy but keeps its original
/// Western fallback for unlabeled input.
pub(super) fn decode_markup(bytes: &[u8]) -> Result<(Cow<'_, str>, Option<String>)> {
    decode_source(bytes, true)
}

/// A BOM establishes the encoding. Retain only a complete, clean prefix
/// followed by one unfinished character. An invalid middle, a stray low
/// surrogate or an illegal lead byte is not an incomplete character.
fn incomplete_tail(bytes: &[u8], encoding: &'static Encoding) -> Option<(String, Option<String>)> {
    let end = if encoding == encoding_rs::UTF_8 {
        let error = std::str::from_utf8(bytes).err()?;
        if error.error_len().is_some() {
            return None;
        }
        error.valid_up_to()
    } else if encoding == encoding_rs::UTF_16LE || encoding == encoding_rs::UTF_16BE {
        let mut end = bytes.len() / 2 * 2;
        if end >= 2 {
            let pair = [bytes[end - 2], bytes[end - 1]];
            let unit = if encoding == encoding_rs::UTF_16LE {
                u16::from_le_bytes(pair)
            } else {
                u16::from_be_bytes(pair)
            };
            if (0xd800..=0xdbff).contains(&unit) {
                // A surviving high byte in big-endian input must still
                // be a possible low surrogate. Otherwise this is corruption.
                if encoding == encoding_rs::UTF_16BE
                    && bytes.get(end).is_some_and(|b| !(0xdc..=0xdf).contains(b))
                {
                    return None;
                }
                end -= 2;
            } else if encoding == encoding_rs::UTF_16BE
                && bytes.get(end).is_some_and(|b| (0xdc..=0xdf).contains(b))
            {
                return None;
            }
        }
        end
    } else {
        return None;
    };
    if end == 0 || end >= bytes.len() {
        return None;
    }
    let prefix = encoding.decode_without_bom_handling_and_without_replacement(&bytes[..end])?;
    if prefix.trim().is_empty() {
        return None;
    }
    let warning = format!(
        "Incomplete {} character at end of input. Kept the readable prefix and omitted {} trailing byte(s).",
        encoding.name(),
        bytes.len() - end
    );
    Some((prefix.into_owned(), Some(warning)))
}

fn decode_with(
    bytes: &[u8],
    legacy: impl FnOnce(&[u8]) -> Option<(String, Option<String>)>,
    recover_tail: bool,
) -> Result<(String, Option<String>)> {
    let (encoding, offset) = Encoding::for_bom(bytes).unwrap_or((encoding_rs::UTF_8, 0));
    let bytes = &bytes[offset..];
    let (decoded, malformed) = encoding.decode_without_bom_handling(bytes);
    if !malformed {
        return Ok((decoded.into_owned(), None));
    }
    if offset != 0 {
        if recover_tail && let Some(prefix) = incomplete_tail(bytes, encoding) {
            return Ok(prefix);
        }
        return Err(Error::Conversion(
            "Invalid Unicode text after byte-order mark".into(),
        ));
    }
    if let Some(guessed) = legacy(bytes) {
        return Ok(guessed);
    }
    // Legacy Western text is a supported input. Windows-1252 maps every byte,
    // so this decode never substitutes a replacement character.
    let (decoded, _) = encoding_rs::WINDOWS_1252.decode_without_bom_handling(bytes);
    Ok((decoded.into_owned(), None))
}

/// Multibyte encodings tried for unlabeled non-UTF-8 text, in the order that
/// breaks an exact score tie.
const LEGACY: [&Encoding; 5] = [GB18030, BIG5, SHIFT_JIS, EUC_JP, EUC_KR];
/// Minimum share of a reading's non-ASCII characters in its frequent repertoire.
const LEGACY_SCORE: f64 = 0.7;
/// Minimum lead of the best reading over every other one.
const LEGACY_MARGIN: f64 = 0.2;
/// Hangul syllables that make a reading confined to the Hangul rows Korean.
const HANGUL_MIN: usize = 12;
/// Big5 characters after which a reading without a low trail byte is not Big5.
const BIG5_MIN: usize = 8;

/// Choose a multibyte reading of non-UTF-8 text, or `None` for Windows-1252.
///
/// Readings with any invalid or unmapped sequence are rejected; Western text
/// rarely survives, because an accented letter followed by a space, digit or
/// punctuation is invalid in all five encodings. Each survivor is scored by
/// the share of its non-ASCII characters in the frequent repertoire of its
/// script (see [`Profile`]), and wins only with [`LEGACY_SCORE`] and a
/// [`LEGACY_MARGIN`] over the other readings, Windows-1252 included (see
/// [`western`]). A plausible reading without that margin keeps Windows-1252
/// with a warning, unless the Western reading is at least as plausible.
fn guess_legacy(bytes: &[u8]) -> Option<(String, Option<String>)> {
    let mut best: Option<(f64, &'static Encoding, std::borrow::Cow<'_, str>)> = None;
    let mut runner_up = 0.0_f64;
    for encoding in LEGACY {
        let Some(text) = encoding.decode_without_bom_handling_and_without_replacement(bytes) else {
            continue;
        };
        let profile = Profile::read(encoding, bytes);
        if encoding == EUC_KR && profile.hangul_only() {
            return Some((text.into_owned(), None));
        }
        let score = profile.score();
        match &best {
            Some((top, ..)) if score <= *top => runner_up = runner_up.max(score),
            _ => {
                if let Some((top, ..)) = best.replace((score, encoding, text)) {
                    runner_up = runner_up.max(top);
                }
            }
        }
    }
    let (score, encoding, text) = best?;
    if score < LEGACY_SCORE {
        return None;
    }
    let western = western(bytes);
    if score - runner_up.max(western) >= LEGACY_MARGIN {
        return Some((text.into_owned(), None));
    }
    if western >= score {
        return None;
    }
    let (text, _) = encoding_rs::WINDOWS_1252.decode_without_bom_handling(bytes);
    Some((
        text.into_owned(),
        Some(format!(
            "Text is not UTF-8 and its encoding could not be determined; it was read as Windows-1252, but it may be {}.",
            encoding.name()
        )),
    ))
}

/// Character classes of one multibyte reading, from its byte structure.
#[derive(Default)]
struct Profile {
    /// Non-ASCII characters.
    total: usize,
    /// Punctuation and, except in EUC-JP, the first-level ideographs.
    frequent: usize,
    /// Kana in EUC-JP, KS X 1001 Hangul in EUC-KR.
    script: usize,
    /// EUC-JP first-level kanji, which count only beside kana: Chinese reads
    /// as kana-free EUC-JP, and Japanese text without kana is rare.
    kanji: usize,
    /// Big5 characters with a trail byte below 0x7F. About two in five Big5
    /// characters have one; GB2312, JIS X 0208 and KS X 1001 text, which also
    /// reads as Big5, never does.
    low_trail: usize,
}

#[derive(PartialEq)]
enum Class {
    Other,
    Frequent,
    Script,
    Kanji,
}

impl Profile {
    fn read(encoding: &'static Encoding, bytes: &[u8]) -> Self {
        let mut profile = Self::default();
        let mut i = 0;
        while let Some(&lead) = bytes.get(i) {
            if lead < 0x80 {
                i += 1;
                continue;
            }
            let trail = bytes.get(i + 1).copied().unwrap_or(0);
            let width = if encoding == GB18030 {
                match (lead, trail) {
                    (0x80 | 0xFF, _) => 1,
                    (_, 0x30..=0x39) => 4,
                    _ => 2,
                }
            } else if encoding == SHIFT_JIS {
                if matches!(lead, 0x80 | 0xA1..=0xDF) {
                    1
                } else {
                    2
                }
            } else if encoding == EUC_JP && lead == 0x8F {
                3
            } else {
                2
            };
            let class = if width == 2 {
                class(encoding, lead, trail)
            } else {
                Class::Other
            };
            profile.total += 1;
            profile.frequent += usize::from(class == Class::Frequent);
            profile.script += usize::from(class == Class::Script);
            profile.kanji += usize::from(class == Class::Kanji);
            profile.low_trail += usize::from(encoding == BIG5 && trail < 0x7F);
            i += width;
        }
        if encoding == BIG5 && profile.total >= BIG5_MIN && profile.low_trail == 0 {
            profile.frequent = 0;
        }
        profile
    }

    fn score(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let kanji = if self.script > 0 { self.kanji } else { 0 };
        (self.frequent + self.script + kanji) as f64 / self.total as f64
    }

    /// KS X 1001 puts its 2,350 Hangul syllables in rows B0-C8, which GB2312
    /// and JIS X 0208 fill with their first ideographs, so Korean also reads
    /// as plausible Chinese or Japanese. Chinese and Japanese text of any
    /// length uses later ideograph rows or kana too, so a reading made only of
    /// these syllables and punctuation is Korean.
    fn hangul_only(&self) -> bool {
        self.script >= HANGUL_MIN && self.frequent + self.script == self.total
    }
}

/// The plausibility of the Windows-1252 reading: the share of non-ASCII bytes
/// that stand alone between ASCII bytes and read as a letter or common
/// punctuation, as accented letters, curly quotes and dashes do. Multibyte
/// text puts its non-ASCII bytes in runs or in rarely used symbols.
fn western(bytes: &[u8]) -> f64 {
    let mut total = 0_usize;
    let mut alone = 0_usize;
    for (i, &byte) in bytes.iter().enumerate() {
        if byte < 0x80 {
            continue;
        }
        total += 1;
        alone += usize::from(
            (i == 0 || bytes[i - 1] < 0x80)
                && bytes.get(i + 1).is_none_or(|&next| next < 0x80)
                // Unassigned, modifier and rarely written symbol bytes.
                && !matches!(
                    byte,
                    0x81 | 0x83 | 0x86..=0x89 | 0x8B | 0x8D | 0x8F | 0x90 | 0x98 | 0x9B | 0x9D
                        | 0xA4 | 0xA6 | 0xA8 | 0xAC | 0xAD | 0xAF | 0xB8
                ),
        );
    }
    alone as f64 / total.max(1) as f64
}

/// The part of a two-byte character's set that ordinary text in its script
/// mostly uses: punctuation, kana, Hangul and first-level (most frequent)
/// ideographs.
fn class(encoding: &'static Encoding, lead: u8, trail: u8) -> Class {
    let high_trail = (0xA1..=0xFE).contains(&trail);
    let frequent = if encoding == GB18030 {
        // GB2312 punctuation and full-width forms, level-1 hanzi.
        high_trail && matches!(lead, 0xA1 | 0xA3 | 0xB0..=0xD7)
    } else if encoding == BIG5 {
        // Punctuation and level-1 hanzi.
        matches!(lead, 0xA1 | 0xA4..=0xC6)
    } else if encoding == SHIFT_JIS {
        // Punctuation, hiragana, katakana and level-1 kanji.
        matches!(lead, 0x81..=0x83 | 0x88..=0x98)
    } else if !high_trail {
        false
    } else if encoding == EUC_JP {
        match lead {
            0xA4 | 0xA5 => return Class::Script,
            0xB0..=0xCF => return Class::Kanji,
            lead => lead == 0xA1,
        }
    } else {
        // EUC-KR.
        match lead {
            0xB0..=0xC8 => return Class::Script,
            lead => lead == 0xA1,
        }
    };
    if frequent {
        Class::Frequent
    } else {
        Class::Other
    }
}

/// What ends a line of a table cell's text: a line feed, a carriage return
/// (a pair of them is one break), a vertical tab (Word's and Excel's manual
/// line break), a next-line character and the Unicode line and paragraph
/// separators. Written raw in a pipe table's row, any of them ends the row,
/// or the table (a renderer such as marked ends a table at U+2028 and runs
/// the rows after it together as one paragraph).
pub(super) const LINE_BREAKS: [char; 6] = ['\n', '\r', '\u{0b}', '\u{85}', '\u{2028}', '\u{2029}'];

/// Whether `value` has no characters that require escaping or line-splitting
/// in a Markdown table cell (`\`, `|`, `<`, CR, LF, VT, or UTF-8 lead bytes
/// `0xC2`/`0xE2` that could start U+0085, U+2028, or U+2029).
#[inline]
fn is_plain_cell(value: &str) -> bool {
    !value
        .as_bytes()
        .iter()
        .any(|&b| matches!(b, b'\\' | b'|' | b'<' | b'\n' | b'\r' | 0x0b | 0xc2 | 0xe2))
}

/// CSV and TSV contain literal fields. Markdown links in other table sources
/// may be intentional, but here e.g. `[C@H](N)` is a molecular structure.
fn write_cell(out: &mut String, value: &str) {
    write_scanned_cell(out, value, value.bytes().any(needs_escape))
}

#[inline]
const fn needs_escape(byte: u8) -> bool {
    matches!(
        byte,
        b'\\'
            | b'|'
            | b'<'
            | b'&'
            | b'['
            | b'`'
            | b'*'
            | b'_'
            | b'~'
            | b'\n'
            | b'\r'
            | 0x0b
            | 0xc2
            | 0xe2
    )
}

#[inline]
fn write_scanned_cell(out: &mut String, value: &str, escape: bool) {
    let edge = |b: &u8| !b.is_ascii() || *b <= b' ';
    let bytes = value.as_bytes();
    let value = if bytes.first().is_some_and(edge) || bytes.last().is_some_and(edge) {
        value.trim()
    } else {
        value
    };
    if !escape {
        out.push_str(value);
        return;
    }
    write_escaped_cell(out, value)
}

fn write_escaped_cell(out: &mut String, value: &str) {
    let mut first = true;
    for line in value
        .split(LINE_BREAKS)
        .map(str::trim_end)
        .filter(|v| !v.is_empty())
    {
        if !first {
            out.push_str("<br>");
        }
        first = false;
        for token in line.split_inclusive(char::is_whitespace) {
            // GFM autolinks include backslashes literally inside URLs.
            let url = token.starts_with("https://") || token.starts_with("http://");
            for (i, ch) in token.char_indices() {
                let rest = &token[i + ch.len_utf8()..];
                let escape = match ch {
                    '_' | '~' | '*' if url => false,
                    // Keep ordinary field_names readable. Within a word an
                    // underscore cannot open or close emphasis.
                    '_' => {
                        !(i > 0
                            && token.as_bytes()[i - 1].is_ascii_alphanumeric()
                            && rest
                                .as_bytes()
                                .first()
                                .is_some_and(u8::is_ascii_alphanumeric))
                    }
                    '\\' | '|' | '[' | '`' | '*' | '~' => true,
                    _ => super::native::opens_html(ch, rest),
                };
                if escape {
                    out.push('\\');
                }
                out.push(ch);
            }
        }
    }
}

/// A slide's table cell, including generated links, as one Markdown table
/// cell: `\` and `|` are escaped, a `<br>` written in the value stays text,
/// and its lines (see [`LINE_BREAKS`]; an Alt+Enter in a sheet) are joined
/// with `<br>` (see [`cell_lines`]).
pub(super) fn cell(value: &str) -> String {
    if is_plain_cell(value) {
        return value.trim().to_owned();
    }
    let escaped = literal_breaks(&value.replace('\\', "\\\\").replace('|', "\\|"));
    joined_lines(&escaped, false)
}

/// Text that reads as a `<br>` tag (`<br>`, `<BR/>`, `<br class=x>`) written
/// as text, so that only a real line break becomes one in a table cell.
pub(super) fn literal_breaks(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        output.push_str(&rest[..at]);
        let tail = &rest[at + 1..];
        let tag = tail
            .get(..2)
            .is_some_and(|name| name.eq_ignore_ascii_case("br"))
            && tail[2..]
                .chars()
                .next()
                .is_none_or(|next| next == '>' || next == '/' || next.is_whitespace());
        if tag {
            output.push('\\');
        }
        output.push('<');
        rest = tail;
    }
    output.push_str(rest);
    output
}

/// A table cell's Markdown as one cell of a pipe table, whose row is a single
/// line: each line of the cell (a line break, a paragraph, a list item) is
/// joined to the next with one `<br>`. Empty lines, such as the spacing
/// between paragraphs, several breaks in a row or a `\r\n` pair, add none,
/// and none stands at the cell's edges. A fenced code block in the cell
/// becomes one code span per line of its code. Pipes are the caller's to
/// escape.
pub(super) fn cell_lines(text: &str) -> String {
    joined_lines(text, true)
}

fn joined_lines(text: &str, markdown: bool) -> String {
    let mut cell = String::with_capacity(text.len() + 8);
    // An open fence's character and width.
    let mut fence: Option<(char, usize)> = None;
    for line in text.split(LINE_BREAKS) {
        let line = line.trim_end();
        let written = if markdown {
            let start = line.trim_start();
            let marker = start.chars().next().filter(|ch| matches!(ch, '`' | '~'));
            let width = marker.map_or(0, |ch| start.chars().take_while(|c| *c == ch).count());
            match (fence, marker) {
                (Some((ch, open)), Some(found))
                    if found == ch && width >= open && start[width..].trim().is_empty() =>
                {
                    fence = None;
                    continue;
                }
                (None, Some(ch)) if width >= 3 && (ch == '~' || !start[width..].contains('`')) => {
                    fence = Some((ch, width));
                    continue;
                }
                _ => {}
            }
            if fence.is_some() {
                code_span(line.trim())
            } else {
                line.to_owned()
            }
        } else {
            line.to_owned()
        };
        if written.trim().is_empty() {
            continue;
        }
        if !cell.is_empty() {
            cell.push_str("<br>");
        }
        cell.push_str(if cell.is_empty() {
            written.trim_start()
        } else {
            &written
        });
    }
    cell
}

/// A line of code as a code span: its delimiter is longer than any run of
/// backticks in it, and a backtick at an edge is set off by a space.
fn code_span(code: &str) -> String {
    if code.is_empty() {
        return String::new();
    }
    let longest = code.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let ticks = "`".repeat(longest + 1);
    let pad = if code.starts_with('`') || code.ends_with('`') {
        " "
    } else {
        ""
    };
    format!("{ticks}{pad}{code}{pad}{ticks}")
}

/// Empty cells a table adds to rows shorter than its widest, at least: past
/// this and four per cell the table holds, short rows are left short.
const PADDING_FLOOR: usize = 1 << 20;

/// Output, at least, a document re-indented as its outline may take: past
/// this and eight times the input, it nests too deeply for its size.
const OUTPUT_FLOOR: usize = 64 << 20;

fn output_limit(input: usize) -> usize {
    input.saturating_mul(8).max(OUTPUT_FLOOR)
}

pub(super) fn table(rows: &[Vec<String>], header: bool) -> String {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    if width == 0 {
        return String::new();
    }
    // Short rows are padded to the widest unless one wide row over many short
    // ones would multiply the table; Markdown fills a short row itself.
    let cells: usize = rows.iter().map(Vec::len).sum();
    let padding = rows.len().saturating_mul(width) - cells;
    let pad = padding <= cells.saturating_mul(4).max(PADDING_FLOOR);
    let cell_bytes: usize = rows
        .iter()
        .flat_map(|row| row.iter())
        .map(String::len)
        .sum();
    let total_rows = rows.len() + if header { 1 } else { 2 };
    let mut output = String::with_capacity(
        cell_bytes
            .saturating_add(cells.saturating_mul(3))
            .saturating_add(total_rows.saturating_mul(5))
            .saturating_add(width.saturating_mul(6)),
    );
    let write_row = |out: &mut String, row: &[String], row_width: usize| {
        out.push_str("| ");
        for i in 0..row_width {
            if i > 0 {
                out.push_str(" | ");
            }
            if let Some(cell) = row.get(i) {
                out.push_str(cell);
            }
        }
        out.push_str(" |\n");
    };
    let rest = if header {
        write_row(&mut output, &rows[0], width);
        &rows[1..]
    } else {
        write_row(&mut output, &[], width);
        rows
    };
    output.push_str("| ");
    for i in 0..width {
        if i > 0 {
            output.push_str(" | ");
        }
        output.push_str("---");
    }
    output.push_str(" |\n");
    for row in rest {
        write_row(&mut output, row, if pad { width } else { row.len().max(1) });
    }
    output
}

fn separator(out: &mut String, width: usize) {
    out.push_str("\n| ");
    for i in 0..width {
        if i > 0 {
            out.push_str(" | ");
        }
        out.push_str("---");
    }
    out.push_str(" |");
}

/// Unquoted rectangular tables can be rendered from borrowed UTF-8
/// slices in a single pass. The general reader handles escaped quotes,
/// CR separators, a second BOM and the padding policy for uneven rows.
fn rectangular(source: &str, delimiter: u8) -> Option<String> {
    if !DELIMITERS.contains(&delimiter) || source.starts_with('\u{feff}') {
        return None;
    }
    let mut out = String::with_capacity(source.len().saturating_add(source.len() / 2));
    let bytes = source.as_bytes();
    let mut width = 0;
    let mut count = 1;
    let mut start = 0;
    // Classify ordinary bytes once. Keep delimiters distinct from
    // escaping: a literal pipe is special except as the active delimiter.
    const PLAIN: u8 = 0;
    const ESCAPE: u8 = 1;
    const CHECK: u8 = 2;
    const END: u8 = 3;
    const CLASSES: [u8; 256] = {
        let mut classes = [PLAIN; 256];
        let mut i = 0;
        while i < 256 {
            classes[i] = match i as u8 {
                b'\n' => END,
                b'\r' | b'"' => CHECK,
                c if needs_escape(c) => ESCAPE,
                _ => PLAIN,
            };
            i += 1;
        }
        classes
    };
    let mut classes = CLASSES;
    classes[usize::from(delimiter)] = END;
    // Terminate the last row in the scanner, without copying it. The
    // delimiter is ASCII and cannot cut through a UTF-8 character.
    loop {
        let mut i = start;
        let mut escape = false;
        while i < bytes.len() {
            let byte = bytes[i];
            let class = classes[usize::from(byte)];
            if class >= CHECK {
                if class == END {
                    break;
                }
                if (byte == b'\r' && bytes.get(i + 1) != Some(&b'\n'))
                    || (byte == b'"' && i == start)
                {
                    return None;
                }
            }
            escape |= class == ESCAPE;
            i += 1;
        }
        let byte = bytes.get(i).copied().unwrap_or(b'\n');
        let end = if byte == b'\n' && i > start && bytes[i - 1] == b'\r' {
            i - 1
        } else {
            i
        };
        if start != end || byte == delimiter || count != 1 {
            if count == 1 {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("| ");
            } else {
                out.push_str(" | ");
            }
            write_scanned_cell(&mut out, &source[start..end], escape);
            if byte == delimiter {
                count += 1;
            } else {
                out.push_str(" |");
                if width == 0 {
                    width = count;
                    separator(&mut out, width);
                } else if count != width {
                    return None;
                }
                count = 1;
            }
        }
        if i == bytes.len() {
            break;
        }
        start = i + 1;
    }
    Some(out)
}

pub(super) fn delimited(source: &str, delimiter: u8) -> Result<Document> {
    if let Some(markdown) = rectangular(source, delimiter) {
        return Ok(Document {
            markdown,
            ..Document::default()
        });
    }
    general_table(source, delimiter)
}

fn write_record(out: &mut String, record: &csv::StringRecord, width: usize) {
    let header = out.is_empty();
    if !header {
        out.push('\n');
    }
    out.push_str("| ");
    for col in 0..width {
        if col > 0 {
            out.push_str(" | ");
        }
        if let Some(value) = record.get(col) {
            write_cell(out, value);
        }
    }
    out.push_str(" |");
    if header {
        separator(out, width);
    }
}

/// The CSV reader accepts EOF as the end of a quoted field. Only the
/// last logical record can end that way. Rescan just that slice to detect
/// the unmatched opener, keeping escaped quotes, newlines and literal
/// inch marks in bare fields distinct.
fn unfinished_field(record: &str, delimiter: u8) -> bool {
    let bytes = record.as_bytes();
    let mut at = 0;
    let mut start = true;
    let mut quoted = false;
    while let Some(&b) = bytes.get(at) {
        at += 1;
        if quoted {
            if b == b'"' {
                if bytes.get(at) == Some(&b'"') {
                    at += 1;
                } else {
                    quoted = false;
                }
            }
        } else if start && b == b'"' {
            quoted = true;
            start = false;
        } else {
            start = b == delimiter || b == b'\r' || b == b'\n';
        }
    }
    quoted
}

fn general_table(source: &str, delimiter: u8) -> Result<Document> {
    // Quoted tables are often rectangular too. Render as we go, and
    // replay only if a ragged row requires the final padding policy.
    let open = || {
        csv::ReaderBuilder::new()
            .delimiter(delimiter)
            .has_headers(false)
            .flexible(true)
            .from_reader(source.as_bytes())
    };
    let invalid = |e| Error::Conversion(format!("Invalid delimited text: {e}"));
    let mut markdown = String::with_capacity(source.len().saturating_add(source.len() / 2));
    let mut reader = open();
    let mut record = csv::StringRecord::new();
    let mut width = 0;
    let mut row_count = 0usize;
    let mut total_cells = 0usize;
    let mut ragged = false;
    let mut last = None;
    while reader.read_record(&mut record).map_err(invalid)? {
        last = record.position().map(|p| p.byte() as usize);
        let len = record.len();
        ragged |= row_count != 0 && len != width;
        width = width.max(len);
        row_count += 1;
        total_cells = total_cells.saturating_add(len);
        if !ragged {
            write_record(&mut markdown, &record, width);
        }
    }
    if width == 0 {
        return Ok(Document::default());
    }
    if ragged {
        let padding = row_count.saturating_mul(width).saturating_sub(total_cells);
        let pad = padding <= total_cells.saturating_mul(4).max(PADDING_FLOOR);
        markdown.clear();
        let mut reader = open();
        while reader.read_record(&mut record).map_err(invalid)? {
            let target_width = if markdown.is_empty() || pad {
                width
            } else {
                record.len().max(1)
            };
            write_record(&mut markdown, &record, target_width);
        }
    }
    let mut warnings = Vec::new();
    if let Some(start) = last
        && let Some(tail) = source.get(start..)
        && unfinished_field(tail, delimiter)
    {
        // The parser can position us on the LF half of CRLF or on
        // skipped blank lines. Count only when reporting a malformed row.
        let offset = source.len() - tail.trim_start_matches(['\r', '\n']).len();
        let line = line_number(&source.as_bytes()[..offset]);
        warnings.push(format!("Unclosed quoted field in the final record starting near line {line}. Text through end of input was kept in one field. Check the closing quote and row breaks."));
    }
    Ok(Document {
        markdown,
        warnings,
        ..Document::default()
    })
}

fn source_text(value: &Value) -> Result<String> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                part.as_str()
                    .ok_or_else(|| Error::Conversion("Notebook source must contain strings".into()))
            })
            .collect::<Result<Vec<_>>>()
            .map(|parts| parts.concat()),
        _ => Err(Error::Conversion(
            "Notebook cell source must be a string or an array of strings".into(),
        )),
    }
}

pub(super) fn fence(source: &str, language: &str) -> String {
    let longest = if source.contains('`') {
        source.split(|c| c != '`').map(str::len).max().unwrap_or(0)
    } else {
        0
    };
    let marker = "`".repeat(longest.saturating_add(1).max(3));
    format!(
        "{marker}{language}\n{}\n{marker}",
        source.trim_end_matches('\n')
    )
}

#[path = "native/notebook.rs"]
mod notebook_reader;

/// A notebook's cells, with what the code cells printed and drew (see
/// `native/notebook.rs`).
pub(super) fn notebook(source: &str) -> Result<Document> {
    notebook_reader::read(source)
}

pub(super) fn json(source: &str) -> Result<Document> {
    json_within(source, output_limit(source.len()))
}

/// JSON re-indented, unless indenting it would pass `limit` bytes: deep
/// nesting indents every line by its depth.
fn json_within(source: &str, limit: usize) -> Result<Document> {
    // Validate without building a map or rounding numbers through f64. Retain
    // duplicate members, member order and the exact spelling of every number.
    serde_json::from_str::<serde::de::IgnoredAny>(source)?;
    let mut warnings = Vec::new();
    let text = if let Some(pretty) = layout_json(source, Some(limit))? {
        pretty
    } else {
        warnings.push(format!(
            "JSON nested this deeply would pass {} MiB when indented; it is shown without indentation.",
            limit >> 20
        ));
        layout_json(source, None)?.expect("compact layout has no indentation limit")
    };
    Ok(Document {
        markdown: fence(&text, "json"),
        warnings,
        ..Document::default()
    })
}

/// Whitespace-only layout of validated JSON. Decode escaped Unicode for
/// readability as before. A compact retry still checks nesting and strings.
fn layout_json(source: &str, limit: Option<usize>) -> Result<Option<String>> {
    let pretty = limit.is_some();
    let limit = limit.unwrap_or(usize::MAX);
    let mut out = String::with_capacity(source.len().min(limit));
    let bytes = source.as_bytes();
    let mut depth = 0usize;
    let mut previous = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let close = matches!(b, b']' | b'}');
        let after_open = matches!(previous, b'[' | b'{');
        if close {
            depth -= 1;
        }
        if pretty && ((close != after_open) || previous == b',') {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', depth * 2));
        }
        if b == b'"' {
            let start = i;
            i += 1;
            let mut unicode = false;
            while bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 1;
                    unicode |= bytes[i] == b'u';
                }
                i += 1;
            }
            let token = &source[start..=i];
            if unicode {
                let decoded = serde_json::from_str::<String>(token)?;
                out.push_str(&serde_json::to_string(&decoded)?);
            } else {
                out.push_str(token);
            }
        } else {
            out.push(char::from(b));
            if b == b':' && pretty {
                out.push(' ');
            } else if matches!(b, b'[' | b'{') {
                depth += 1;
                // IgnoredAny skips containers iteratively. Retain serde_json's
                // original recursion limit for document inputs.
                if depth >= 128 {
                    return Err(Error::Conversion("JSON recursion limit exceeded".into()));
                }
            }
        }
        if out.len() > limit {
            return Ok(None);
        }
        previous = b;
        i += 1;
    }
    Ok(Some(out))
}

/// Physical line at the end of a byte prefix, with LF, CRLF or CR.
/// Called only on a damaged record or a parse error.
fn line_number(prefix: &[u8]) -> usize {
    1 + prefix
        .iter()
        .enumerate()
        .filter(|&(i, &c)| c == b'\n' || (c == b'\r' && prefix.get(i + 1) != Some(&b'\n')))
        .count()
}

pub(super) fn xml(source: &str) -> Result<Document> {
    xml_within(source, output_limit(source.len()))
}

/// The outline of an XML document, unless its indentation would pass
/// `limit` bytes: each element below the sixth level is indented by its depth.
fn xml_within(source: &str, limit: usize) -> Result<Document> {
    use quick_xml::events::Event;
    let mut reader = quick_xml::Reader::from_str(source);
    let mut depth = 0usize;
    let mut roots = 0usize;
    let mut indentation = 0usize;
    // Stream directly into the final outline. Reuse the text buffer for
    // attributes between runs of mixed character data and references.
    let mut markdown = String::with_capacity(source.len().min(1 << 20));
    let mut pending = String::new();
    // Avoid echoing unbounded (or sensitive) names and values from
    // parser diagnostics. Positions are relative to the decoded source.
    let malformed = |offset: usize, reason: &str| {
        let line = line_number(&source.as_bytes()[..offset.min(source.len())]);
        Error::Conversion(format!("Malformed XML near line {line}. {reason}"))
    };
    loop {
        let at = reader.buffer_position() as usize;
        let event = reader
            .read_event()
            .map_err(|_| malformed(at, "Check tag names, closing tags and escaping."))?;
        match &event {
            Event::Start(_) | Event::Empty(_) | Event::End(_) | Event::Eof => {
                let text = pending.trim();
                if !text.is_empty() {
                    markdown.push_str("\n\n");
                    super::native::push_literal_paragraph(&mut markdown, text);
                }
                pending.clear();
            }
            _ => (),
        }
        let empty = matches!(&event, Event::Empty(_));
        match event {
            Event::Start(element) | Event::Empty(element) => {
                if depth == 0 {
                    roots += 1;
                    if roots > 1 {
                        return Err(malformed(
                            at,
                            "Expected a single root element. Check for concatenated documents.",
                        ));
                    }
                }
                let level = depth + 1;
                if level > 256 {
                    return Err(Error::Conversion("XML nesting exceeds 256 elements".into()));
                }
                let local_name = element.local_name();
                let name = local_name.into_inner();
                if !markdown.is_empty() {
                    markdown.push_str("\n\n");
                }
                if level <= 6 {
                    markdown.push_str(&"######"[..level]);
                    markdown.push(' ');
                    markdown.push_str(name);
                } else {
                    indentation += 2 * (level - 7);
                    if indentation > limit {
                        return Err(Error::Conversion(format!(
                            "XML nests too deeply for its size: its outline would pass {} MiB of indentation",
                            limit >> 20
                        )));
                    }
                    markdown.extend(std::iter::repeat_n(' ', 2 * (level - 7)));
                    markdown.push_str("- **");
                    markdown.push_str(name);
                    markdown.push_str("**");
                }
                for attr in element.attributes() {
                    let attr = attr.map_err(|_| {
                        malformed(at, "Check for duplicate attributes or missing quotes.")
                    })?;
                    if attr.key.into_inner() == "xmlns"
                        || attr.key.into_inner().starts_with("xmlns:")
                    {
                        continue;
                    }
                    let key = attr.key.local_name();
                    let key = key.into_inner();
                    let value = attr
                        .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                        .map_err(|_| malformed(at, "Invalid attribute value. Check escaping."))?;
                    pending.push_str(key);
                    pending.push_str(": ");
                    pending.push_str(&value);
                    markdown.push_str("\n\n");
                    super::native::push_literal_paragraph(&mut markdown, &pending);
                    pending.clear();
                }
                if !empty {
                    depth += 1;
                }
            }
            Event::End(_) => {
                depth = depth.saturating_sub(1);
            }
            Event::Text(text) => {
                // The outline trims only the edges of a text run. Once
                // the first non-blank segment has been seen, retain even
                // whitespace-only pieces between entities and CDATA.
                if !pending.is_empty() || !text.as_bytes().iter().all(u8::is_ascii_whitespace) {
                    pending.push_str(&text.xml_content(quick_xml::XmlVersion::Implicit1_0));
                }
            }
            Event::CData(text) => {
                pending.push_str(&text.xml_content(quick_xml::XmlVersion::Implicit1_0))
            }
            Event::GeneralRef(reference) => {
                if let Some(value) = quick_xml::escape::resolve_xml_entity(&reference) {
                    pending.push_str(value);
                } else {
                    let encoded = format!("&{};", &*reference);
                    pending
                        .push_str(&quick_xml::escape::unescape(&encoded).map_err(|_| {
                            malformed(at, "Invalid character or entity reference.")
                        })?);
                }
            }
            Event::Eof => break,
            Event::DocType(_) => {
                return Err(Error::Conversion(
                    "XML document types and external entities are not supported".into(),
                ));
            }
            _ => (),
        }
        if depth == 0 && !pending.is_empty() {
            if !pending.trim().is_empty() {
                return Err(malformed(at, "Move text inside the document element."));
            }
            pending.clear();
        }
    }
    if depth != 0 || roots != 1 {
        return Err(malformed(
            source.len(),
            "Expected one complete document element. Check for missing closing tags.",
        ));
    }
    let source = source.trim();
    if source.len() < 20 * 1024 {
        markdown.push_str("\n\n");
        markdown.push_str(&fence(source, "xml"));
    }
    Ok(Document {
        markdown,
        ..Document::default()
    })
}

#[path = "native/eml.rs"]
mod eml;

#[cfg(test)]
pub(super) fn email(bytes: &[u8]) -> Result<Document> {
    eml::extract(bytes)
}

pub(super) fn email_with_attachments(
    bytes: &[u8],
) -> Result<(Document, std::collections::HashSet<String>)> {
    eml::extract_with_attachments(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encodings_keep_non_ascii_text() {
        assert_eq!(decode(b"caf\xe9").unwrap(), "café");
        assert_eq!(decode(&[0xff, 0xfe, 0x2d, 0x4e]).unwrap(), "中");
        assert_eq!(decode(b"\xef\xbb\xbfhello").unwrap(), "hello");
        assert!(decode(&[0xff, 0xfe, 0x00]).is_err());
    }
    #[test]
    fn owned_multilingual_text_and_invalid_utf8_keep_the_decoder_contract() {
        let text = "序文 café שלום Ελληνικά 👩‍🏭".repeat(1024);
        for suffix in ["", "文", "\u{feff}", "\u{fffd}"] {
            let input = format!("{text}{suffix}");
            assert_eq!(plain(input.clone().into_bytes()).unwrap().markdown, input);
        }
        for bad in [
            b"\xf0\x9f".as_slice(),
            b"\xc0\x80",
            b"\xed\xa0\x80",
            b"\xff",
        ] {
            let mut data = text.as_bytes().to_vec();
            data.extend_from_slice(bad);
            let expected = decode_legacy(&data).unwrap();
            let got = plain(data).unwrap();
            assert_eq!(got.markdown, expected.0);
            assert_eq!(got.warnings, expected.1.into_iter().collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_bom_allows_only_an_unfinished_last_character_to_be_omitted() {
        for input in [
            b"\xef\xbb\xbfok\xe6\xb5".as_slice(),
            b"\xff\xfeo\0k\0\xab",
            b"\xfe\xff\0o\0k\xd8\x01",
            b"\xff\xfeo\0k\0\x3d\xd8\x80",
        ] {
            let doc = plain(input.to_vec()).unwrap();
            assert_eq!(doc.markdown, "ok");
            assert!(doc.warnings.iter().any(|w| w.contains("Incomplete")));
            assert!(
                decode(input).is_err(),
                "structured input must remain strict"
            );
        }
        for invalid in [
            b"\xef\xbb\xbfx\xe6x".as_slice(),
            b"\xfe\xff\0a\xdc\0",
            b"\xff\xfe\0\xd8a\0\xab",
            b"\xef\xbb\xbfx\xff",
            b"\xef\xbb\xbf\xe6",
            b"\xfe\xff\0a\xd8\x00\x41",
            b"\xfe\xff\0a\xdc",
        ] {
            assert!(decode_legacy(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn owned_text_keeps_encoding_fallback_and_bom_checks() {
        let mut western = vec![b'x'; 2048];
        western.extend_from_slice(b"caf\xe9");
        for bytes in [
            western,
            b"\xef\xbb\xbfhi".to_vec(),
            b"\xff\xfea\x00".to_vec(),
            "abc文字".as_bytes().to_vec(),
            b"plain".to_vec(),
        ] {
            let expected = decode_legacy(&bytes).unwrap();
            let got = plain(bytes).unwrap();
            assert_eq!(got.markdown, expected.0);
            assert_eq!(got.warnings, expected.1.into_iter().collect::<Vec<_>>());
        }
        assert!(plain(b"\xef\xbb\xbf\xff".to_vec()).is_err());
        assert!(delimited_bytes(b"\xef\xbb\xbf\xff", b',').is_err());
    }

    #[test]
    fn only_unclosed_csv_fields_warn_and_the_recovered_text_stays_in_the_table() {
        for text in [
            "a,b\n1,5\"",
            "a,b\r\n1,\"a\r\nb\"",
            "a,b\n2,\"he said \"\"yes\"\"\"",
            "a,b\n1,\"\"",
            "a,b\n1, \"literal",
        ] {
            assert!(delimited(text, b',').unwrap().warnings.is_empty(), "{text}");
        }
        for text in [
            "a,b\n1,\"more",
            "a,b\r1,\"more",
            "a,b\r\n1,\"more\nnext,2",
            "a,b\n1,\"more\"\"",
        ] {
            let doc = delimited(text, b',').unwrap();
            assert!(doc.markdown.contains("more") && doc.markdown.contains("| a | b |"));
            assert_eq!(doc.warnings.len(), 1, "{text}");
            assert!(doc.warnings[0].contains("line 2"), "{:?}", doc.warnings);
        }
    }

    #[test]
    fn stream_handles_empty_rows_final_empty_fields_and_ragged_quoted_rows() {
        for end in ["\n", "\r\n"] {
            for row in ["a,b,", ",,", ",x,", "é,文,💬", "one,two,three"] {
                for tail in ["", end] {
                    let input = format!("{end}{row}{end}{end}{row}{tail}");
                    assert_eq!(
                        rectangular(&input, b',').unwrap(),
                        general_table(&input, b',').unwrap().markdown,
                        "{input:?}"
                    );
                }
            }
        }
        let input = "a,b\n1,\"a,b\"\n2,\"quote \"\"it\"\"\",3\n4\n";
        let expected = "| a | b |  |\n| --- | --- | --- |\n| 1 | a,b |  |\n| 2 | quote \"it\" | 3 |\n| 4 |  |  |";
        assert_eq!(delimited(input, b',').unwrap().markdown, expected);
    }

    #[test]
    fn unquoted_tables_match_the_csv_reader_including_cell_escapes() {
        for delimiter in DELIMITERS {
            let d = delimiter as char;
            for end in ["\n", "\r\n"] {
                let entity = if delimiter == b';' { "<i>" } else { "&copy;" };
                let src = format!(
                    "{end}h{d}{d}k{end}{end}\u{a0}甲{d}a\"b{d} {entity}\u{3000}{end}{d}a_b{d}x\u{2028}y{end}*v*{d}\\[link](#){d}a|b{end}"
                );
                let src = if delimiter == b'|' {
                    src.replace("a|b", "<b>")
                } else {
                    src
                };
                assert_eq!(
                    rectangular(&src, delimiter).unwrap(),
                    general_table(&src, delimiter).unwrap().markdown
                );
            }
        }
        for input in ["a,b\nx", "a,b\n\"x,\ny\",z", "a,b\rc,d", "\u{feff}x,y"] {
            assert!(rectangular(input, b',').is_none());
            assert_eq!(
                delimited(input, b',').unwrap().markdown,
                general_table(input, b',').unwrap().markdown
            );
        }
    }

    fn legacy(text: &str, encoding: &'static Encoding) -> (String, Option<String>) {
        let (bytes, _, unmappable) = encoding.encode(text);
        assert!(!unmappable, "{text}");
        decode_legacy(&bytes).unwrap()
    }

    #[test]
    fn legacy_text_detects_east_asian_encodings() {
        let cases: [(&str, &'static Encoding); 6] = [
            ("姓名,城市\n张三,北京\n李四,上海\n", encoding_rs::GBK),
            ("你好，世界！这是一个测试文件。\n", GB18030),
            ("繁體中文內容測試編碼偵測。\n", BIG5),
            ("こんにちは世界。これはテストです。\n", SHIFT_JIS),
            ("日本語のテキストです。漢字とかなを含みます。\n", EUC_JP),
            ("안녕하세요, 세계! 이것은 인코딩 테스트입니다.\n", EUC_KR),
        ];
        for (text, encoding) in cases {
            assert_eq!(
                legacy(text, encoding),
                (text.to_owned(), None),
                "{}",
                encoding.name()
            );
        }
        // Mostly ASCII with a few Han characters, and a single one.
        let mixed = "id,name,city,note\n1,Alice,Paris,ok\n2,Bob,London,ok\n3,王伟,Beijing,ok\n";
        assert_eq!(legacy(mixed, encoding_rs::GBK).0, mixed);
        assert_eq!(legacy("中\n", encoding_rs::GBK).0, "中\n");
        // Katakana-only Shift_JIS and a short Korean line with Hangul only.
        assert_eq!(legacy("カタカナ\n", SHIFT_JIS).0, "カタカナ\n");
        let korean = "대한민국 서울특별시 종로구\n";
        assert_eq!(legacy(korean, EUC_KR).0, korean);
    }

    #[test]
    fn legacy_text_keeps_western_text_as_windows_1252() {
        for text in [
            "café naïve résumé\n",
            "Müller wohnt in Zürich und fährt mit dem Fahrrad zur Arbeit.\n",
            "A informação é essencial para a comunicação.\n",
            "Let’s say “hello” — it won’t hurt…\n",
            "Temperature: 21 °C\n",
            "¡Comencemos!\n",
            "Æsir og Ásynjur\n",
            "Nom;Prénom\nDupont;Hélène\nMüller;Jürgen\n",
            "ação\n",
            "Zürich",
        ] {
            assert_eq!(
                legacy(text, encoding_rs::WINDOWS_1252),
                (text.to_owned(), None),
                "{text}"
            );
        }
    }

    #[test]
    fn legacy_text_warns_when_readings_tie() {
        // Two Hangul syllables are also two frequent GB2312 hanzi.
        let (text, warning) = legacy("한국\n", EUC_KR);
        assert_eq!(
            text,
            encoding_rs::WINDOWS_1252
                .decode_without_bom_handling(&EUC_KR.encode("한국\n").0)
                .0
        );
        assert!(warning.unwrap().contains("could not be determined"));
        // Undecodable in every multibyte encoding: Windows-1252 without a warning.
        assert_eq!(
            decode_legacy(b"caf\xe9 \x81").unwrap(),
            ("caf\u{e9} \u{81}".into(), None)
        );
        let windows_1252 =
            |bytes: &[u8]| (encoding_rs::WINDOWS_1252.decode(bytes).0.into_owned(), None);
        // A reading with one frequent hanzi in two is too weak, even unopposed.
        let weak = b"x \xd6\xd0\xe7\xe3 y";
        assert_eq!(decode_legacy(weak).unwrap(), windows_1252(weak));
        // A truncated last character rejects the GBK reading entirely.
        let (gbk, ..) = encoding_rs::GBK.encode("中文内容在这里");
        let truncated = [&gbk[..], b"\xd6"].concat();
        assert_eq!(decode_legacy(&truncated).unwrap(), windows_1252(&truncated));
    }

    #[test]
    fn western_reading_counts_lone_letters_and_punctuation() {
        assert_eq!(western(b"caf\xe9 na\xefve \x93q\x94"), 1.0);
        assert_eq!(western(b"a\xd6\xd0b"), 0.0);
        assert_eq!(western(b"\xd6\xd0"), 0.0);
        // The florin and unassigned bytes are not Western prose.
        assert_eq!(western(b"\x83J \x81"), 0.0);
        assert_eq!(western(b"plain"), 0.0);
    }

    #[test]
    fn legacy_documents_carry_the_warning() {
        let (bytes, ..) = EUC_KR.encode("한국");
        let csv = delimited_bytes(&[b"a,b\n", &bytes[..], b",x\n"].concat(), b',').unwrap();
        assert_eq!(csv.warnings.len(), 1);
        let txt = plain(bytes.into_owned()).unwrap();
        assert_eq!(txt.warnings.len(), 1);
        assert!(
            plain("中文".as_bytes().to_vec())
                .unwrap()
                .warnings
                .is_empty()
        );
    }

    #[test]
    fn csv_keeps_every_field_and_escapes_table_delimiters() {
        let doc = delimited("name,body\n\"a,b\",\"line\nbreak | text\"\nlast\n", b',').unwrap();
        assert_eq!(
            doc.markdown,
            "| name | body |\n| --- | --- |\n| a,b | line<br>break \\| text |\n| last |  |"
        );
        assert_eq!(
            delimited("a,b\n1\n2,3,4\n", b',').unwrap().markdown,
            "| a | b |  |\n| --- | --- | --- |\n| 1 |  |  |\n| 2 | 3 | 4 |"
        );
        assert!(delimited("", b',').unwrap().markdown.is_empty());
    }
    #[test]
    fn delimited_values_stay_literal_when_rendered_as_markdown() {
        let field = r"C[C@H](N)C(=O)O _ala_ **q** ~~z~~ `n` <i> &copy; C:\tmp";
        let source = format!("sample_name,smiles\nx,{field}");
        let doc = delimited(&source, b',').unwrap();
        assert!(doc.markdown.starts_with("| sample_name |"));
        let visible: String = pulldown_cmark::Parser::new_ext(
            &doc.markdown,
            pulldown_cmark::Options::ENABLE_TABLES | pulldown_cmark::Options::ENABLE_STRIKETHROUGH,
        )
        .filter_map(|e| match e {
            pulldown_cmark::Event::Text(t) => Some(t.into_string()),
            _ => None,
        })
        .collect();
        assert_eq!(visible, format!("sample_namesmilesx{field}"));
        let urls = "https://example.org/~lib/a http://example.net/a___b";
        assert!(
            delimited(&format!("address\n{urls}"), b',')
                .unwrap()
                .markdown
                .contains(urls)
        );
    }

    #[test]
    fn one_wide_row_over_many_short_ones_does_not_multiply_the_table() {
        let source = format!("{}\n{}", "h,".repeat(2_000), "x\n".repeat(2_000));
        let doc = delimited(&source, b',').unwrap();
        let mut lines = doc.markdown.lines();
        assert_eq!(lines.next().unwrap().matches(" | ").count(), 2_000);
        assert_eq!(lines.next().unwrap().matches("---").count(), 2_001);
        assert!(lines.all(|line| line == "| x |"));
        // Without the bound the rows were padded to 2,001 cells each, about
        // 12 MB; now the table stays the size of its input.
        assert!(doc.markdown.len() < 64 * 1024, "{}", doc.markdown.len());
        // A ragged table of ordinary size is still padded.
        assert_eq!(
            delimited("a,b,c\n1\n", b',').unwrap().markdown,
            "| a | b | c |\n| --- | --- | --- |\n| 1 |  |  |"
        );
    }

    #[test]
    fn json_keeps_order_duplicate_keys_and_exact_number_tokens() {
        let input = r#" { "z": [ -0, 1.2300E+012, 18446744073709551616123 ], "a": { }, "z":"\u4e2d\"\\:,{}" } "#;
        let doc = json(input).unwrap();
        assert_eq!(
            doc.markdown,
            r#"```json
{
  "z": [
    -0,
    1.2300E+012,
    18446744073709551616123
  ],
  "a": {},
  "z": "中\"\\:,{}"
}
```"#
        );
        let flat = json_within(input, 10).unwrap();
        assert!(
            flat.markdown.contains(
                r#"{"z":[-0,1.2300E+012,18446744073709551616123],"a":{},"z":"中\"\\:,{}"}"#
            )
        );
        assert_eq!(json("1e500").unwrap().markdown, "```json\n1e500\n```");
        for malformed in ["[1,]", "true false", r#""\ud800""#, "01", "1.", "{null}"] {
            assert!(json(malformed).is_err(), "{malformed}");
        }
        assert!(json(&format!("{}{}", "[".repeat(128), "]".repeat(128))).is_err());
    }

    #[test]
    fn xml_outline_keeps_literal_html_and_fences_visible() {
        let src = "<root attr=\"&lt;span&gt;\"><![CDATA[~~~\n# literal\n<type>]]></root>";
        let md = xml(src).unwrap().markdown;
        assert!(
            md.starts_with("# root\n\nattr: \\<span>\n\n\\~\\~\\~\n\\# literal\n\\<type>"),
            "{md}"
        );
        assert!(md.ends_with(&format!("```xml\n{src}\n```")));
    }

    #[test]
    fn xml_outline_separates_attributes_mixed_text_and_adjacent_elements() {
        let src = r#"<doc key_id="é *中*" flag="2">A &amp; B<![CDATA[&copy;]]><a/>1. text<b n="5"/>2026-01</doc>"#;
        let md = xml(src).unwrap().markdown;
        assert_eq!(
            md.split_once("\n\n```xml").unwrap().0,
            "# doc\n\nkey\\_id: é \\*中\\*\n\nflag: 2\n\nA & B\\&copy;\n\n## a\n\n1\\. text\n\n## b\n\nn: 5\n\n2026-01"
        );
    }

    #[test]
    fn deep_json_and_xml_are_not_indented_past_their_output_limit() {
        let deep = format!("{}1{}", "[1,".repeat(100), "]".repeat(100));
        let shallow = json_within(&deep, 1 << 20).unwrap();
        assert!(shallow.warnings.is_empty());
        assert!(shallow.markdown.contains("\n        1,"));
        let flat = json_within(&deep, 4 * 1024).unwrap();
        assert_eq!(flat.warnings.len(), 1, "{:?}", flat.warnings);
        assert!(flat.markdown.contains("[1,[1,[1,"), "{}", flat.markdown);
        let nested = format!("{}{}", "<a><b/>".repeat(100), "</a>".repeat(100));
        assert!(xml_within(&nested, 1 << 20).is_ok());
        let error = xml_within(&nested, 4 * 1024).unwrap_err().to_string();
        assert!(error.contains("nests too deeply for its size"), "{error}");
    }

    #[test]
    fn a_field_over_several_lines_is_one_row_with_one_br_per_break() {
        let doc = delimited(
            "Task,Notes\nPlant bulbs,\"\r\nBring gloves\r\n\r\nand a trowel\n\"\nRake,\"Into bags\u{2028}by the shed\u{0b}today\"\nLiteral,\"type <br> or <BR/>, not <bring>\"\nSweep,last\n",
            b',',
        )
        .unwrap();
        assert_eq!(
            doc.markdown,
            "| Task | Notes |\n| --- | --- |\n\
             | Plant bulbs | Bring gloves<br>and a trowel |\n\
             | Rake | Into bags<br>by the shed<br>today |\n\
             | Literal | type \\<br> or \\<BR/>, not \\<bring> |\n\
             | Sweep | last |"
        );
    }
    #[test]
    fn a_code_block_in_a_cell_is_one_code_span_per_line() {
        assert_eq!(
            cell_lines("Run:\n\n```sh\nmake  \n\n``x``\n```\n\nthen ~~~\n~~~~\n`a`\n~~~~"),
            "Run:<br>`make`<br>``` ``x`` ```<br>then ~~~<br>`` `a` ``"
        );
        assert_eq!(cell_lines("  \n\n  a  \n  * b\n\n"), "a<br>  * b");
        assert_eq!(cell_lines(""), "");
    }
    #[test]
    fn tsv_escapes_cells_and_retains_surplus_columns() {
        let doc = delimited("a\tb\nx|y\t\"line\nbreak\"\textra\n", b'\t').unwrap();
        assert!(doc.markdown.contains("| a | b |  |"));
        assert!(doc.markdown.contains("x\\|y | line<br>break | extra"));
    }
    #[test]
    fn the_delimiter_is_sniffed_from_the_first_records() {
        let sniff = |text: &str, default: u8| sniff_delimiter(text, default) as char;
        // A European Excel export, decimal commas kept whole.
        let euro = "Name;Ville;Montant\nJosé;Zürich;1.234,50\nÉlodie;São Paulo;99,00\n";
        assert_eq!(sniff(euro, b','), ';');
        assert_eq!(
            delimited_bytes(euro.as_bytes(), b',').unwrap().markdown,
            "| Name | Ville | Montant |\n| --- | --- | --- |\n| José | Zürich | 1.234,50 |\n| Élodie | São Paulo | 99,00 |"
        );
        // Without a header every row splits the same on its decimal comma
        // too; decimal commas never compete with the semicolon.
        assert_eq!(sniff("A;B;1,5\nC;D;2,5\n", b','), ';');
        assert_eq!(sniff("A;1,5;2,5\nB;3,5;4,5\n", b','), ';');
        assert_eq!(sniff("a\t1,5\nb\t2,25\n", b','), '\t');
        // Tabs in a `.csv`, commas in a `.tsv`, semicolons in a `.tsv`, pipes.
        assert_eq!(sniff("Name\tCity\nJosé\tZürich\n", b','), '\t');
        assert_eq!(sniff("a,b,c\n1,2,3\n", b'\t'), ',');
        assert_eq!(sniff("Name;Ville;Montant\nJosé;Zürich;1,234\n", b'\t'), ';');
        assert_eq!(sniff("a|b|c\n1|2|3\n4|5|6\n", b','), '|');
        // Quoted delimiters do not split, and ragged comma rows stay commas.
        assert_eq!(sniff("id,text\n1,\"a;b;c\"\n2,\"d;e\"\n", b','), ',');
        assert_eq!(sniff("a,b,c\n1,2\n3,4,5,6\n\n7,8,9\n", b','), ',');
        // Ambiguous or single-column text keeps the extension's delimiter.
        assert_eq!(sniff("a,b;c\n1,2;3\n", b','), ',');
        assert_eq!(sniff("a,b;c\n1,2;3\n", b';'), ';');
        assert_eq!(sniff("name\nAlice\nBob\n", b'\t'), '\t');
        assert_eq!(sniff("", b','), ',');
        // A title line before the records does not outvote them.
        let titled = "Report 2026\nx;y;z\n1;2;3\n4;5;6\n7;8;9\n10;11;12\n";
        assert_eq!(sniff(titled, b','), ';');
        // A quoted field the sample cuts short is left out of the count.
        let mut long = "a;b\n".repeat(60);
        long.push_str(&format!("\"{}", "x\n".repeat(100)));
        assert_eq!(sniff(&long, b','), ';');
    }

    #[test]
    fn a_utf16_unicode_text_export_named_csv_splits_on_tabs() {
        let mut bytes = vec![0xff, 0xfe];
        for unit in "Name\tCity\nJosé\tZürich\nLi\t北京\n".encode_utf16() {
            bytes.extend(unit.to_le_bytes());
        }
        assert_eq!(
            delimited_bytes(&bytes, b',').unwrap().markdown,
            "| Name | City |\n| --- | --- |\n| José | Zürich |\n| Li | 北京 |"
        );
        assert!(is_decimal_comma_number("-1.234,50") && is_decimal_comma_number("€ 12,5"));
        assert!(!is_decimal_comma_number("Paris, France") && !is_decimal_comma_number("1,"));
    }

    #[test]
    fn notebook_preserves_all_cell_types_and_long_fences() {
        let doc = notebook(r##"{"metadata":{"title":"Notebook","language_info":{"name":"python"}},"cells":[{"cell_type":"markdown","source":["# Title\n","text"]},{"cell_type":"code","source":"print('```')\n"},{"cell_type":"raw","source":"raw"}]}"##).unwrap();
        assert!(doc.markdown.contains("````python\nprint('```')\n````"));
        assert!(doc.markdown.ends_with("```\nraw\n```"));
        assert_eq!(doc.metadata["title"], "Notebook");
        assert!(notebook(r#"{"cells":null}"#).is_err());
    }
    #[test]
    fn xml_diagnostics_identify_the_line_without_echoing_unbounded_input() {
        for (text, number) in [
            ("<root>\r\n<unit a=>\r\n</root>", 2),
            ("<x/>\r<y/>", 2),
            ("<x>\n漢字\n&unknown;</x>", 3),
            ("<a>\n<b>\n</a>", 3),
            ("<a>\n<b/>\n", 3),
        ] {
            let msg = xml(text).unwrap_err().to_string();
            assert!(msg.contains(&format!("line {number}.")), "{msg}");
        }
        let s = format!("<x></{}>", "private".repeat(10000));
        let msg = xml(&s).unwrap_err().to_string();
        assert!(msg.len() < 256 && !msg.contains("private"), "{}", msg.len());
    }

    #[test]
    fn xml_rejects_broken_or_external_entity_input() {
        assert!(
            xml("<root><child>text</child></root>")
                .unwrap()
                .markdown
                .starts_with("# root\n\n## child\n\ntext")
        );
        assert!(xml("<root>").is_err());
        assert!(xml("<a/><b/>").is_err());
        assert!(xml("<!DOCTYPE a SYSTEM 'https://example.test/x'><a/>").is_err());
        assert!(xml("outside<a/>").is_err());
        assert!(xml("<a>&unknown;</a>").is_err());
        let mixed =
            xml("<x:root xmlns:x=\"urn:test\" a=\"1&amp;2\">left &lt;<x:child/>right</x:root>")
                .unwrap();
        assert!(
            mixed
                .markdown
                .starts_with("# root\n\na: 1&2\n\nleft <\n\n## child\n\nright\n\n```xml")
        );
    }
    #[test]
    fn email_decodes_mime_and_subject() {
        let doc = email(b"Subject: =?UTF-8?B?5Lit5paH?=\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nHello body").unwrap();
        assert_eq!(doc.metadata["title"], "中文");
        assert!(doc.markdown.contains("Hello body"));
        let doc = email(b"From: from@example.test\nSubject: Example\nContent-Type: text/plain\n\nFirst line\nSecond line").unwrap();
        assert_eq!(
            doc.markdown,
            "# Email Message\n\n**From:** from@example.test\n**Subject:** Example\n\n## Content\n\nFirst line\nSecond line"
        );
    }

    #[test]
    fn structured_utf8_borrows_input_and_preserves_legacy_tail_policy() {
        for bytes in ["plain", "语言", "\u{feff}ok", "\u{feff}\u{feff}twice"] {
            let (plain, warning) = decode_markup(bytes.as_bytes()).unwrap();
            assert!(matches!(plain, Cow::Borrowed(_)));
            assert!(warning.is_none());
            assert_eq!(plain, bytes.strip_prefix('\u{feff}').unwrap_or(bytes));
        }
        for b in [
            b"caf\xe9".as_slice(),
            b"\xff\xfeh\0i\0",
            b"\xef\xbb\xbfExample\xe4",
        ] {
            let (v, w) = decode_markup(b).unwrap();
            assert_eq!((v.into_owned(), w), decode_with(b, |_| None, true).unwrap());
        }
        assert!(decode(b"\xef\xbb\xbfExample\xe4").is_err());
    }

    #[test]
    fn xml_preserves_spaces_between_entities_and_cdata() {
        let got = xml("<e>   &#65;  &amp;   <![CDATA[B]]>  &lt;  </e>")
            .unwrap()
            .markdown;
        assert!(got.contains("A  &   B  <"), "{got}");
        assert!(xml("<e>&unknown;</e>").is_err());
    }

    #[test]
    fn literal_quotes_and_crlf_do_not_hide_field_boundaries() {
        for delimiter in DELIMITERS {
            let d = char::from(delimiter);
            for middle in ["a\"b", "c\\d", "_e_", "ü⚡", "a\r", "<tag>"] {
                let input = format!("head{d}value\r\n1{d}{middle}\r\n2{d}last");
                assert_eq!(
                    delimited(&input, delimiter).unwrap().markdown,
                    general_table(&input, delimiter).unwrap().markdown
                );
            }
            assert!(rectangular(&format!("left{d}\"right\""), delimiter).is_none());
        }
    }
}
