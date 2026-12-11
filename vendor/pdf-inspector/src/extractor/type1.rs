//! The built-in encoding of an embedded Type 1 font program (`/FontFile` or
//! CFF `/FontFile3` Type1C).

/// The encoding a Type 1 font program declares in the font dictionary of
/// its cleartext part: `StandardEncoding`, or an array naming the glyph of
/// each code it assigns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BuiltinEncoding {
    Standard,
    /// The glyph name of each code the array assigns, by code; codes left
    /// at `.notdef` are not listed.
    Custom(Vec<(u8, String)>),
}

/// The built-in encoding of the Type 1 program `program` (the decompressed
/// bytes of a `/FontFile` stream): the `/Encoding` entry of the font
/// dictionary in its cleartext part, the text before `eexec`, at the level
/// of that dictionary rather than in one nested in it. The entry is
/// read in the two forms programs write it: `/Encoding StandardEncoding
/// def`, and `/Encoding 256 array` followed by an optional loop filling
/// every code with `.notdef` and by `dup <code> /<name> put` statements, up
/// to `readonly def`. `None` for anything else — no cleartext part, no
/// `/Encoding`, an entry in another form, a code outside a byte — so the
/// font reads as it would without one.
pub(crate) fn builtin_encoding(program: &[u8]) -> Option<BuiltinEncoding> {
    let mut tokens = Tokens {
        rest: cleartext(program)?,
    };
    // The font dictionary's own entry: at the level of the dictionary the
    // program begins, not in one nested in it (`/FontInfo … begin … end`).
    let mut depth = 0i32;
    loop {
        match tokens.next()? {
            Token::Word(b"begin") | Token::Open(b'<') => depth += 1,
            Token::Word(b"end") | Token::Close(b'>') => depth -= 1,
            Token::Name(b"Encoding") if depth == 1 => break,
            _ => {}
        }
    }
    match tokens.next()? {
        Token::Word(b"StandardEncoding") => {
            return ends_definition(&mut tokens).then_some(BuiltinEncoding::Standard);
        }
        Token::Word(size) if integer(size).is_some_and(|n| (1..=256).contains(&n)) => {}
        _ => return None,
    }
    if tokens.next()? != Token::Word(b"array") {
        return None;
    }
    let mut names: Vec<Option<String>> = vec![None; 256];
    loop {
        match tokens.next()? {
            Token::Word(b"dup") => {
                let Token::Word(code) = tokens.next()? else {
                    return None;
                };
                let code = u8::try_from(integer(code)?).ok()?;
                let Token::Name(name) = tokens.next()? else {
                    return None;
                };
                if tokens.next()? != Token::Word(b"put") {
                    return None;
                }
                names[usize::from(code)] =
                    (name != b".notdef").then(|| String::from_utf8_lossy(name).into_owned());
            }
            // `0 1 255 {1 index exch /.notdef put} for`: every code starts
            // as `.notdef`. A loop whose body puts anything else is not
            // read.
            Token::Word(first) if integer(first).is_some() => {
                for _ in 0..2 {
                    match tokens.next()? {
                        Token::Word(word) if integer(word).is_some() => {}
                        _ => return None,
                    }
                }
                if tokens.next()? != Token::Open(b'{') {
                    return None;
                }
                let (mut depth, mut notdef, mut put) = (1, false, false);
                while depth > 0 {
                    match tokens.next()? {
                        Token::Open(b'{') => depth += 1,
                        Token::Close(b'}') => depth -= 1,
                        Token::Name(b".notdef") => notdef = true,
                        Token::Name(_) => return None,
                        Token::Word(b"put") => put = true,
                        _ => {}
                    }
                }
                if !(notdef && put) || tokens.next()? != Token::Word(b"for") {
                    return None;
                }
            }
            Token::Word(b"readonly") => {}
            Token::Word(b"def") => break,
            _ => return None,
        }
    }
    Some(BuiltinEncoding::Custom(
        names
            .into_iter()
            .enumerate()
            .filter_map(|(code, name)| Some((code as u8, name?)))
            .collect(),
    ))
}

/// The built-in encoding of a bare CFF / Type1C font program (the decompressed
/// bytes of a `/FontFile3` stream with `/Subtype /Type1C`), per Adobe Technical
/// Note #5176 (CFF §12). Returns `None` for non-CFF data, CID-keyed CFF fonts
/// (those carrying a `ROS` operator), ExpertEncoding, or malformed tables.
pub(crate) fn cff_builtin_encoding(program: &[u8]) -> Option<BuiltinEncoding> {
    if program.len() < 4 || program[0] != 1 {
        return None;
    }
    let hdr_size = usize::from(program[2]);
    if hdr_size < 4 || hdr_size > program.len() {
        return None;
    }
    let cff = ttf_parser::cff::Table::parse(program)?;
    let after_name = cff_index_skip(program, hdr_size)?;
    let top_dict = cff_index_single_entry(program, after_name)?;
    let encoding_offset = parse_cff_top_dict_encoding(top_dict)?;
    match encoding_offset {
        0 => Some(BuiltinEncoding::Standard),
        1 => None, // ExpertEncoding
        off if off >= 2 => {
            let mut pos = usize::try_from(off).ok()?;
            let format_byte = *program.get(pos)?;
            let format = format_byte & 0x7f;
            let has_supp = (format_byte & 0x80) != 0;
            pos += 1;

            let mut names: Vec<Option<String>> = vec![None; 256];
            match format {
                0 => {
                    let n_codes = usize::from(*program.get(pos)?);
                    pos += 1;
                    let codes = program.get(pos..pos.checked_add(n_codes)?)?;
                    pos += n_codes;
                    for (idx, &code) in codes.iter().enumerate() {
                        let gid = ttf_parser::GlyphId(u16::try_from(idx + 1).ok()?);
                        if let Some(name) = cff.glyph_name(gid) {
                            names[usize::from(code)] =
                                (name != ".notdef").then(|| name.to_owned());
                        }
                    }
                }
                1 => {
                    let n_ranges = usize::from(*program.get(pos)?);
                    pos += 1;
                    let ranges_len = n_ranges.checked_mul(2)?;
                    let ranges = program.get(pos..pos.checked_add(ranges_len)?)?;
                    pos += ranges_len;
                    let mut gid: u16 = 1;
                    for chunk in ranges.chunks_exact(2) {
                        let first = chunk[0];
                        let n_left = chunk[1];
                        for offset in 0..=n_left {
                            let code = first.checked_add(offset)?;
                            if let Some(name) = cff.glyph_name(ttf_parser::GlyphId(gid)) {
                                names[usize::from(code)] =
                                    (name != ".notdef").then(|| name.to_owned());
                            }
                            gid = gid.checked_add(1)?;
                        }
                    }
                }
                _ => return None,
            }

            if has_supp {
                let n_sups = usize::from(*program.get(pos)?);
                pos += 1;
                let sups_len = n_sups.checked_mul(3)?;
                let sups = program.get(pos..pos.checked_add(sups_len)?)?;
                for chunk in sups.chunks_exact(3) {
                    let code = chunk[0];
                    // Supplemental entries explicitly assign `code` in CFF's
                    // encoding table, so `cff.glyph_index(code)` resolves the
                    // supplemental glyph directly via the CFF charset.
                    if let Some(gid) = cff.glyph_index(code) {
                        if let Some(name) = cff.glyph_name(gid) {
                            names[usize::from(code)] =
                                (name != ".notdef").then(|| name.to_owned());
                        }
                    }
                }
            }

            Some(BuiltinEncoding::Custom(
                names
                    .into_iter()
                    .enumerate()
                    .filter_map(|(code, name)| Some((code as u8, name?)))
                    .collect(),
            ))
        }
        _ => None,
    }
}

fn cff_read_offset(data: &[u8], pos: usize, off_size: usize) -> Option<usize> {
    let slice = data.get(pos..pos.checked_add(off_size)?)?;
    let mut val = 0usize;
    for &b in slice {
        val = (val << 8) | usize::from(b);
    }
    Some(val)
}

fn cff_index_skip(data: &[u8], pos: usize) -> Option<usize> {
    let count = usize::from(u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]));
    if count == 0 {
        return pos.checked_add(2);
    }
    let off_size = usize::from(*data.get(pos + 2)?);
    if !(1..=4).contains(&off_size) {
        return None;
    }
    let offsets_start = pos.checked_add(3)?;
    let offsets_len = count.checked_add(1)?.checked_mul(off_size)?;
    let data_base = offsets_start.checked_add(offsets_len)?.checked_sub(1)?;
    let last_off = cff_read_offset(data, offsets_start + count * off_size, off_size)?;
    if last_off < 1 {
        return None;
    }
    let end = data_base.checked_add(last_off)?;
    (end <= data.len()).then_some(end)
}

fn cff_index_single_entry(data: &[u8], pos: usize) -> Option<&[u8]> {
    let count = usize::from(u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]));
    if count != 1 {
        return None;
    }
    let off_size = usize::from(*data.get(pos + 2)?);
    if !(1..=4).contains(&off_size) {
        return None;
    }
    let offsets_start = pos.checked_add(3)?;
    let offsets_len = 2usize.checked_mul(off_size)?;
    let data_base = offsets_start.checked_add(offsets_len)?.checked_sub(1)?;
    let start_off = cff_read_offset(data, offsets_start, off_size)?;
    let end_off = cff_read_offset(data, offsets_start + off_size, off_size)?;
    if start_off < 1 || end_off < start_off {
        return None;
    }
    data.get(data_base.checked_add(start_off)?..data_base.checked_add(end_off)?)
}

/// Reads the `Encoding` (operator 16) integer from a CFF Top DICT.
/// Per CFF Table 9, the default when operator 16 is omitted is `0` (StandardEncoding).
/// Returns `None` for CID-keyed CFF fonts (which contain `ROS`, operator `12 30`).
fn parse_cff_top_dict_encoding(dict: &[u8]) -> Option<i32> {
    let mut encoding_offset = 0i32;
    let mut last_int: Option<i32> = None;
    let mut i = 0usize;
    while i < dict.len() {
        match dict[i] {
            28 => {
                let v = i16::from_be_bytes([*dict.get(i + 1)?, *dict.get(i + 2)?]);
                last_int = Some(i32::from(v));
                i += 3;
            }
            29 => {
                let v = i32::from_be_bytes([
                    *dict.get(i + 1)?,
                    *dict.get(i + 2)?,
                    *dict.get(i + 3)?,
                    *dict.get(i + 4)?,
                ]);
                last_int = Some(v);
                i += 5;
            }
            30 => {
                i += 1;
                loop {
                    let b = *dict.get(i)?;
                    i += 1;
                    if (b >> 4) == 0x0f || (b & 0x0f) == 0x0f {
                        break;
                    }
                }
                last_int = None;
            }
            b @ 32..=246 => {
                last_int = Some(i32::from(b) - 139);
                i += 1;
            }
            b @ 247..=250 => {
                let b1 = *dict.get(i + 1)?;
                last_int = Some((i32::from(b) - 247) * 256 + i32::from(b1) + 108);
                i += 2;
            }
            b @ 251..=254 => {
                let b1 = *dict.get(i + 1)?;
                last_int = Some(-(i32::from(b) - 251) * 256 - i32::from(b1) - 108);
                i += 2;
            }
            12 => {
                let op2 = *dict.get(i + 1)?;
                i += 2;
                if op2 == 30 {
                    // ROS: CID-keyed CFF font has no built-in single-byte encoding.
                    return None;
                }
                last_int = None;
            }
            op @ 0..=21 => {
                if op == 16 {
                    encoding_offset = last_int?;
                }
                last_int = None;
                i += 1;
            }
            _ => return None,
        }
    }
    Some(encoding_offset)
}

/// The cleartext part of a Type 1 program: the text before the `eexec`
/// operator, which starts the encrypted part. The operator is found as a
/// token, so a comment, a string or a name that spells it does not end the
/// part early. A PFB segment header some producers leave in front of it is
/// skipped.
fn cleartext(program: &[u8]) -> Option<&[u8]> {
    let program = match program {
        [0x80, 0x01, _, _, _, _, rest @ ..] => rest,
        _ => program,
    };
    let mut tokens = Tokens { rest: program };
    while let Some(token) = tokens.next() {
        if let Token::Word(word) = token {
            if word == b"eexec" {
                let end = program.len() - tokens.rest.len() - word.len();
                return Some(&program[..end]);
            }
        }
    }
    None
}

/// Whether the definition an entry's value opens ends where it should:
/// `def`, or `readonly def`.
fn ends_definition(tokens: &mut Tokens<'_>) -> bool {
    match tokens.next() {
        Some(Token::Word(b"def")) => true,
        Some(Token::Word(b"readonly")) => tokens.next() == Some(Token::Word(b"def")),
        _ => false,
    }
}

fn integer(word: &[u8]) -> Option<i64> {
    std::str::from_utf8(word).ok()?.parse().ok()
}

/// A PostScript token of a program's cleartext part.
#[derive(Debug, PartialEq, Eq)]
enum Token<'a> {
    /// A literal name, `/Encoding`, without its slash.
    Name(&'a [u8]),
    /// A number or an executable name: `256`, `dup`, `def`.
    Word(&'a [u8]),
    /// `{`, `[` or `<` (for `<<`).
    Open(u8),
    /// `}`, `]` or `>` (for `>>`).
    Close(u8),
    /// A string, literal or hexadecimal.
    Str,
}

struct Tokens<'a> {
    rest: &'a [u8],
}

impl<'a> Iterator for Tokens<'a> {
    type Item = Token<'a>;

    fn next(&mut self) -> Option<Token<'a>> {
        loop {
            let (&first, tail) = self.rest.split_first()?;
            match first {
                b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\0' => self.rest = tail,
                b'%' => {
                    let end = tail
                        .iter()
                        .position(|&b| b == b'\n' || b == b'\r')
                        .unwrap_or(tail.len());
                    self.rest = &tail[end..];
                }
                _ => break,
            }
        }
        let (&first, tail) = self.rest.split_first()?;
        let token = match first {
            b'(' => {
                // A literal string: balanced parentheses, backslash escapes.
                let mut depth = 1;
                let mut i = 0;
                while depth > 0 {
                    match tail.get(i)? {
                        b'\\' => i += 1,
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                self.rest = &tail[i..];
                Token::Str
            }
            b'<' if tail.first() == Some(&b'<') => {
                self.rest = &tail[1..];
                Token::Open(b'<')
            }
            b'>' if tail.first() == Some(&b'>') => {
                self.rest = &tail[1..];
                Token::Close(b'>')
            }
            b'<' => {
                let end = tail.iter().position(|&b| b == b'>')?;
                self.rest = &tail[end + 1..];
                Token::Str
            }
            b'{' | b'[' => {
                self.rest = tail;
                Token::Open(first)
            }
            b'}' | b']' => {
                self.rest = tail;
                Token::Close(first)
            }
            b'/' => {
                let end = word_end(tail);
                self.rest = &tail[end..];
                Token::Name(&tail[..end])
            }
            _ => {
                let end = word_end(self.rest).max(1);
                let word = &self.rest[..end];
                self.rest = &self.rest[end..];
                Token::Word(word)
            }
        };
        Some(token)
    }
}

/// The length of the regular characters at the start of `bytes`: up to
/// white space or a delimiter.
fn word_end(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|&b| {
            matches!(
                b,
                b' ' | b'\t'
                    | b'\r'
                    | b'\n'
                    | b'\x0c'
                    | b'\0'
                    | b'('
                    | b')'
                    | b'<'
                    | b'>'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'/'
                    | b'%'
            )
        })
        .unwrap_or(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Type 1 program whose cleartext part declares `encoding`, followed
    /// by `eexec` and bytes standing in for the encrypted part.
    fn program(encoding: &str) -> Vec<u8> {
        let mut program = format!(
            "%!PS-AdobeFont-1.0: TestFace 001.000\n\
             %%Notice: (a comment naming /Encoding StandardEncoding def)\n\
             11 dict begin\n\
             /FontInfo 7 dict dup begin\n\
             /Notice (A notice (with parentheses) and a % sign) readonly def\n\
             end readonly def\n\
             /FontName /TestFace def\n\
             /PaintType 0 def\n\
             /FontMatrix [0.001 0 0 0.001 0 0] readonly def\n\
             {encoding}\n\
             /FontBBox {{0 -250 1000 750}} readonly def\n\
             currentdict end\n\
             currentfile eexec\n"
        )
        .into_bytes();
        program.extend_from_slice(&[0xd9, 0xd6, 0x6f, 0x63, 0x3b, 0x84, 0x6a, 0x98]);
        program
    }

    fn custom(entries: &[(u8, &str)]) -> Option<BuiltinEncoding> {
        Some(BuiltinEncoding::Custom(
            entries
                .iter()
                .map(|&(code, name)| (code, name.to_string()))
                .collect(),
        ))
    }

    #[test]
    fn the_standard_encoding_token_is_read() {
        for entry in [
            "/Encoding StandardEncoding def",
            "/Encoding StandardEncoding readonly def",
        ] {
            assert_eq!(
                builtin_encoding(&program(entry)),
                Some(BuiltinEncoding::Standard),
                "{entry}"
            );
        }
    }

    #[test]
    fn an_encoding_array_names_the_glyph_of_each_code_it_assigns() {
        let entry = "/Encoding 256 array\n\
                     0 1 255 {1 index exch /.notdef put} for\n\
                     dup 11 /ff put\n\
                     dup 12 /fi put\n\
                     dup 34/quotedblright put\n\
                     dup 65 /A put\n\
                     dup 66 /.notdef put\n\
                     dup 123 /endash put\n\
                     dup 65 /Alpha put\n\
                     readonly def";
        // Codes in order, the last name put at a code standing, and a code
        // put back to `.notdef` left out.
        assert_eq!(
            builtin_encoding(&program(entry)),
            custom(&[
                (11, "ff"),
                (12, "fi"),
                (34, "quotedblright"),
                (65, "Alpha"),
                (123, "endash")
            ])
        );
        // Without the fill loop, and ended by a bare `def`.
        assert_eq!(
            builtin_encoding(&program("/Encoding 256 array dup 32 /space put def")),
            custom(&[(32, "space")])
        );
    }

    #[test]
    fn eexec_spelled_in_a_comment_a_string_or_a_name_does_not_end_the_cleartext() {
        let mut body = b"%!PS-AdobeFont-1.0: TestFace\n% the eexec part follows\n\
            /Notice (encrypted after eexec) readonly def\n/Marker /eexec def\n"
            .to_vec();
        body.extend_from_slice(&program("/Encoding 256 array dup 12 /fi put readonly def"));
        assert_eq!(builtin_encoding(&body), custom(&[(12, "fi")]));
    }

    #[test]
    fn an_encoding_key_in_a_nested_dictionary_is_not_the_fonts() {
        let body = b"%!PS-AdobeFont-1.0: TestFace\n11 dict begin\n\
            /FontInfo 7 dict dup begin\n/Encoding (a note, not the font's) readonly def\n\
            end readonly def\n/Encoding 256 array dup 12 /fi put readonly def\n\
            currentdict end\ncurrentfile eexec\n";
        assert_eq!(builtin_encoding(body), custom(&[(12, "fi")]));
    }

    #[test]
    fn a_fill_loop_that_puts_anything_but_notdef_reads_as_none() {
        for fill in [
            "0 1 255 {1 index exch /space put} for",
            "0 1 255 {pop} for",
            "0 1 255 {1 index exch /.notdef} for",
        ] {
            let entry = format!("/Encoding 256 array {fill} dup 12 /fi put readonly def");
            assert_eq!(builtin_encoding(&program(&entry)), None, "{fill}");
        }
    }

    #[test]
    fn a_pfb_segment_header_is_skipped() {
        let body = program("/Encoding 256 array dup 12 /fi put readonly def");
        let length = u32::try_from(body.len()).unwrap().to_le_bytes();
        let mut pfb = vec![0x80, 0x01];
        pfb.extend_from_slice(&length);
        pfb.extend_from_slice(&body);
        assert_eq!(builtin_encoding(&pfb), custom(&[(12, "fi")]));
    }

    #[test]
    fn an_entry_in_any_other_form_reads_as_none() {
        for entry in [
            // An encoding the program names that is not StandardEncoding.
            "/Encoding ISOLatin1Encoding def",
            // A literal array.
            "/Encoding [/.notdef /A /B] def",
            // A code outside a byte, a statement cut short, a stray token.
            "/Encoding 256 array dup 256 /A put readonly def",
            "/Encoding 256 array dup 65 /A readonly def",
            "/Encoding 256 array dup 65 /A put exch readonly def",
            // An array of an impossible size, or without its `array`.
            "/Encoding 0 array dup 65 /A put readonly def",
            "/Encoding 256 dup 65 /A put readonly def",
            // StandardEncoding not closed by `def`.
            "/Encoding StandardEncoding put",
            // No encoding entry at all.
            "",
        ] {
            assert_eq!(builtin_encoding(&program(entry)), None, "{entry}");
        }
        // No encoding entry ends before `eexec`, and no `eexec` at all.
        let mut unterminated = program("").to_vec();
        unterminated.extend_from_slice(b"/Encoding StandardEncoding def");
        assert_eq!(builtin_encoding(&unterminated), None);
        assert_eq!(
            builtin_encoding(b"/Encoding StandardEncoding def currentfile"),
            None
        );
        assert_eq!(builtin_encoding(b"/Encoding 256 array dup 65 /A put"), None);
    }

    fn cff_index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(items.len() as u16).to_be_bytes());
        if items.is_empty() {
            return out;
        }
        out.push(2); // 2-byte offsets
        let mut off: u16 = 1;
        out.extend_from_slice(&off.to_be_bytes());
        for item in items {
            off += item.len() as u16;
            out.extend_from_slice(&off.to_be_bytes());
        }
        for item in items {
            out.extend_from_slice(item);
        }
        out
    }

    fn cff_i16_operand(v: i16) -> [u8; 3] {
        let [hi, lo] = v.to_be_bytes();
        [28, hi, lo]
    }

    /// Builds a minimal valid CFF 1.0 program with custom glyph names and an
    /// explicit Encoding table (or predefined encoding value 0/1).
    fn minimal_cff(glyph_names: &[&str], encoding_bytes: Option<&[u8]>, predefined_enc: i16) -> Vec<u8> {
        let header = [1u8, 0, 4, 1];
        let name_idx = cff_index(&[b"TestCFF"]);
        let str_items: Vec<&[u8]> = glyph_names.iter().map(|s| s.as_bytes()).collect();
        let str_idx = cff_index(&str_items);
        let gsubr_idx = cff_index(&[]);

        // Charset Format 0: GID 1..=N mapped to custom SIDs 391..
        let mut charset = vec![0u8];
        for idx in 0..glyph_names.len() {
            charset.extend_from_slice(&((391 + idx) as u16).to_be_bytes());
        }
        // CharStrings: GID 0 (.notdef) + each glyph, each `endchar` (0x0e)
        let cs_items: Vec<&[u8]> = vec![&[14u8]; glyph_names.len() + 1];
        let cs_idx = cff_index(&cs_items);

        // Top DICT fixed layout: charset (4B) + encoding (4B) + charstrings (4B) + private (3B) = 15 bytes.
        let top_dict_placeholder = vec![0u8; 15];
        let top_dict_idx_len = cff_index(&[&top_dict_placeholder]).len();

        let base = header.len() + name_idx.len() + top_dict_idx_len + str_idx.len() + gsubr_idx.len();
        let charset_off = base as i16;
        let enc_off = match encoding_bytes {
            Some(_) => (base + charset.len()) as i16,
            None => predefined_enc,
        };
        let enc_len = encoding_bytes.map_or(0, |b| b.len());
        let cs_off = (base + charset.len() + enc_len) as i16;

        let mut top_dict = Vec::with_capacity(15);
        top_dict.extend_from_slice(&cff_i16_operand(charset_off));
        top_dict.push(15); // charset
        top_dict.extend_from_slice(&cff_i16_operand(enc_off));
        top_dict.push(16); // Encoding
        top_dict.extend_from_slice(&cff_i16_operand(cs_off));
        top_dict.push(17); // CharStrings
        top_dict.extend_from_slice(&[139, 139, 18]); // Private: size=0, offset=0

        let top_dict_idx = cff_index(&[&top_dict]);
        assert_eq!(top_dict_idx.len(), top_dict_idx_len);

        let mut out = Vec::new();
        out.extend_from_slice(&header);
        out.extend_from_slice(&name_idx);
        out.extend_from_slice(&top_dict_idx);
        out.extend_from_slice(&str_idx);
        out.extend_from_slice(&gsubr_idx);
        out.extend_from_slice(&charset);
        if let Some(enc) = encoding_bytes {
            out.extend_from_slice(enc);
        }
        out.extend_from_slice(&cs_idx);
        out
    }

    #[test]
    fn cff_format1_builtin_encoding_recovers_ligatures() {
        // Format 1: 1 range starting at code 11 with nLeft=4 -> codes 11..=15 -> GIDs 1..=5
        let enc = [1u8, 1, 11, 4];
        let cff = minimal_cff(&["ff", "fi", "fl", "ffi", "ffl"], Some(&enc), 0);
        assert_eq!(
            cff_builtin_encoding(&cff),
            custom(&[(11, "ff"), (12, "fi"), (13, "fl"), (14, "ffi"), (15, "ffl")])
        );
    }

    #[test]
    fn cff_format0_and_standard_encoding_are_read() {
        // Format 0: 2 codes -> code 14 = GID 1 (ffi), code 65 = GID 2 (A)
        let enc = [0u8, 2, 14, 65];
        let cff_fmt0 = minimal_cff(&["ffi", "A"], Some(&enc), 0);
        assert_eq!(
            cff_builtin_encoding(&cff_fmt0),
            custom(&[(14, "ffi"), (65, "A")])
        );

        let cff_std = minimal_cff(&["A"], None, 0);
        assert_eq!(cff_builtin_encoding(&cff_std), Some(BuiltinEncoding::Standard));

        // ExpertEncoding (1) returns None so existing decoding is preserved.
        let cff_expert = minimal_cff(&["A"], None, 1);
        assert_eq!(cff_builtin_encoding(&cff_expert), None);
    }
}
