//! What a local file is, checked before any format parser reads it.
//!
//! Parsers report what they could not parse, in their own terms (an EOCD
//! record, a cross reference table). This module answers the questions a user
//! has first: is the file empty, is it really the type its name says, and is it
//! damaged. It checks a small prefix and, when needed, ZIP part names or a
//! bounded decode of an image that would otherwise be skipped.

use crate::{Error, Result};
use std::io::Read;
use std::path::Path;

/// Extensions whose empty file stays an (empty) document, as it always was.
const EMPTY_IS_A_DOCUMENT: &[&str] = &[
    "txt", "md", "markdown", "csv", "tsv", "json", "ipynb", "xml", "eml", "rst", "org", "tex",
    "latex",
];

/// Office, OpenDocument and e-book extensions that a PDF is often saved under.
const PACKAGED_DOCUMENTS: &[&str] = &[
    "doc", "dot", "docx", "docm", "dotx", "dotm", "xls", "xlt", "xlsx", "xlsm", "xltx", "xltm",
    "xlsb", "ppt", "pps", "pot", "pptx", "pptm", "ppsx", "ppsm", "potx", "potm", "odt", "ott",
    "ods", "ots", "odp", "otp", "epub",
];

const PDF: &[u8] = b"%PDF-";
const ZIP: &[u8] = b"PK\x03\x04";
const OLE: &[u8] = &[0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1];

/// A literal signature in a text file, manual or code block is not
/// evidence of a PDF. Look for a complete header line, an object and
/// the cross-reference trailer. The PDF reader still validates the file.
pub(crate) fn pdf_envelope(bytes: &[u8]) -> bool {
    if !bytes.starts_with(PDF)
        || !matches!(
            bytes.get(5..9),
            Some([b'1' | b'2', b'.', b'0'..=b'9', b'\r' | b'\n'])
        )
    {
        return false;
    }
    let end = &bytes[bytes.len().saturating_sub(4096)..];
    let Some(at) = memchr::memmem::rfind(end, b"%%EOF") else {
        return false;
    };
    end[at + 5..].iter().all(u8::is_ascii_whitespace)
        && memchr::memmem::find(&end[..at], b"startxref").is_some()
        && memchr::memmem::find(&bytes[..bytes.len().min(8192)], b" obj").is_some()
}

/// Magic with independent evidence of a binary file. Unlike control
/// density, these signatures still matter when a server declares UTF-16.
pub(crate) fn binary_signature(input: &[u8]) -> Option<&'static str> {
    Some(
        if input.starts_with(ZIP) || input.starts_with(b"PK\x05\x06") {
            "ZIP archive"
        } else if input.starts_with(OLE) {
            "OLE document"
        } else if input.starts_with(b"\x89PNG\r\n\x1a\n") {
            "PNG image"
        } else if input.starts_with(b"\xff\xd8\xff") {
            "JPEG image"
        } else if crate::images::tiff_signature(input) {
            "TIFF image"
        } else if input.starts_with(b"BM")
            && input.len() >= 18
            && matches!(
                &input[14..18],
                [12 | 16 | 40 | 52 | 56 | 64 | 108 | 124, 0, 0, 0]
            )
        {
            // "BM" alone commonly starts ordinary text. Require a DIB header.
            "BMP image"
        } else if input.starts_with(b"RIFF") && input.get(8..12) == Some(b"WEBP") {
            "WebP image"
        } else if (input.starts_with(b"GIF87a") || input.starts_with(b"GIF89a"))
            && input.get(6..13).is_some_and(|b| b.contains(&0))
        {
            "GIF image"
        } else if crate::images::heif_signature(input) {
            "HEIF/AVIF image"
        } else if input.starts_with(b"\x1f\x8b\x08") {
            "gzip stream"
        } else {
            return None;
        },
    )
}

/// Keep extraction and captured previews on the same diagnostic path.
/// A PDF parser error alone cannot distinguish damage from a response
/// whose declared type did not match its payload.
pub(crate) fn pdf_response_error(bytes: &[u8], error: Error) -> Error {
    if matches!(&error,Error::Conversion(s) if s.contains("couldn't parse input") || s.contains("cross reference"))
    {
        if bytes.trim_ascii().is_empty() {
            return Error::Conversion(
                "The server returned an empty PDF. Check the download link and try again.".into(),
            );
        }
        if let Some(kind) = binary_signature(bytes) {
            return Error::Conversion(format!(
                "Expected PDF data but received {kind} data. Check the link and the server response type."
            ));
        }
    }
    explain_damage(error)
}

// Count a superset of the rejected characters eight bytes at a time.
// C0 (including legal whitespace) and DEL each set the high bit of
// their own byte. Clearing the original high bits before adding means
// the sums cannot carry between bytes, on either endian architecture.
fn sparse_controls(bytes: &[u8]) -> bool {
    if bytes.len() < 64 {
        return false;
    }
    let (words, tail) = bytes.as_chunks::<8>();
    let possible = words
        .iter()
        .map(|chunk| {
            let raw = u64::from_ne_bytes(*chunk);
            let lo = raw & 0x7f7f_7f7f_7f7f_7f7f;
            let c0 = !(lo + 0x6060_6060_6060_6060);
            let del = lo + 0x0101_0101_0101_0101;
            ((c0 | del) & !raw & 0x8080_8080_8080_8080).count_ones()
        })
        .sum::<u32>() as usize;
    (possible + tail.len()) * 8 < bytes.len()
}

/// Check raw input before a single-byte fallback can turn binary data
/// into plausible-looking Markdown. A little control noise, ordinary
/// whitespace, and escapes in a terminal transcript are not a file type.
pub(crate) fn check_text(bytes: &[u8], extension: &str) -> Result<()> {
    if !EMPTY_IS_A_DOCUMENT.contains(&extension) && !matches!(extension, "html" | "htm" | "xhtml") {
        return Ok(());
    }
    if bytes.starts_with(&[0xfe, 0xff]) || bytes.starts_with(&[0xff, 0xfe]) {
        // UTF-16 may contain many zero bytes even in valid prose.
        return Ok(());
    }
    let input = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let kind = if let Some(kind) = binary_signature(input) {
        kind
    } else if pdf_envelope(input) {
        "PDF document"
    } else {
        let mut sample = &input[..input.len().min(4096)];
        if extension == "eml" {
            // A MIME part can hold a binary attachment. Only test the
            // header block for control density.
            for sep in [b"\r\n\r\n".as_slice(), b"\n\n"] {
                if let Some(end) = memchr::memmem::find(sample, sep) {
                    sample = &sample[..end];
                }
            }
        }
        if sparse_controls(sample) {
            return Ok(());
        }
        let controls = sample
            .iter()
            .filter(|&&b| matches!(b,0..=8|14..=26|28..=31|127))
            .count();
        if controls == 0 || controls * 8 < sample.len() || (controls < 4 && controls < sample.len())
        {
            return Ok(());
        }
        "binary data"
    };
    Err(Error::InvalidInput(format!(
        "Expected text but found {kind}. Check the file type or export the original as UTF-8 text."
    )))
}

/// A file with no content at all cannot be a document of a binary format.
pub(crate) fn check_not_empty(path: &Path, extension: &str) -> Result<()> {
    if EMPTY_IS_A_DOCUMENT.contains(&extension) {
        return Ok(());
    }
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() == 0 => {
            Err(Error::InvalidInput("File is empty (0 bytes)".into()))
        }
        _ => Ok(()),
    }
}

fn head(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(limit.min(8192) as usize);
    std::fs::File::open(path)
        .ok()?
        .take(limit)
        .read_to_end(&mut bytes)
        .ok()?;
    Some(bytes)
}

/// The extension the content says the file has, when that is another document
/// type than its name claims. `None` means the name can be believed, or the
/// content is not recognized well enough to overrule it.
pub(crate) fn real_extension(path: &Path, extension: &str) -> Option<&'static str> {
    let packaged = PACKAGED_DOCUMENTS.contains(&extension);
    if !packaged && extension != "pdf" {
        return None;
    }
    let expected = package_family(extension);
    let limit = match expected {
        Some("docx" | "xlsx" | "xlsb" | "pptx") => 8192,
        _ => 1024,
    };
    let head = head(path, limit)?;
    // A PDF may be preceded by a little junk, but never by another container.
    if extension != "pdf"
        && !head.starts_with(ZIP)
        && !head.starts_with(OLE)
        && memchr::memmem::find(&head[..head.len().min(1024)], PDF).is_some()
    {
        return Some("pdf");
    }
    if head.starts_with(ZIP) {
        // A correctly named package remains in its original reader,
        // including its template/macro variant. A signature in the prefix
        // can only save work here, never select another format.
        if let Some(family) = expected
            && expected_marker(&head, family)
        {
            return None;
        }
        return zip_kind(path).filter(|kind| Some(*kind) != expected);
    }
    if head.starts_with(OLE) {
        // An old binary document saved under the name of its modern successor.
        return match extension {
            "docx" | "docm" | "dotx" | "dotm" => Some("doc"),
            "xlsx" | "xlsm" | "xlsb" | "xltx" | "xltm" => Some("xls"),
            "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" | "potm" => Some("ppt"),
            _ => None,
        };
    }
    None
}

fn package_family(extension: &str) -> Option<&'static str> {
    Some(match extension {
        "docx" | "docm" | "dotx" | "dotm" => "docx",
        "xlsx" | "xlsm" | "xltx" | "xltm" => "xlsx",
        "xlsb" => "xlsb",
        "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" | "potm" => "pptx",
        "odt" | "ott" => "odt",
        "ods" | "ots" => "ods",
        "odp" | "otp" => "odp",
        "epub" => "epub",
        _ => return None,
    })
}

fn expected_marker(prefix: &[u8], expected: &str) -> bool {
    let marker = match expected {
        "odt" => "application/vnd.oasis.opendocument.text",
        "ods" => "application/vnd.oasis.opendocument.spreadsheet",
        "odp" => "application/vnd.oasis.opendocument.presentation",
        "epub" => "application/epub+zip",
        "docx" => "word/document.xml",
        "xlsx" => "xl/workbook.xml",
        "xlsb" => "xl/workbook.bin",
        "pptx" => "ppt/presentation.xml",
        _ => return false,
    };
    let Some(start) = memchr::memmem::find(prefix, marker.as_bytes()) else {
        return false;
    };
    if marker.starts_with("application/") {
        return true;
    }
    // Match a root part name, not a reference from another file, an
    // embedded package or a prefix of a longer name.
    start >= 30
        && &prefix[start - 30..start - 26] == ZIP
        && u16::from_le_bytes([prefix[start - 4], prefix[start - 3]]) as usize == marker.len()
}

/// Require one unambiguous root part, not a filename substring in a
/// compressed stream or an unrelated part embedded under another directory.
fn zip_kind(path: &Path) -> Option<&'static str> {
    let reader = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let mut archive = zip::ZipArchive::new(reader).ok()?;
    let mut candidates = [
        ("word/document.xml", "docx"),
        ("xl/workbook.xml", "xlsx"),
        ("xl/workbook.bin", "xlsb"),
        ("ppt/presentation.xml", "pptx"),
        ("mimetype", "mimetype"),
    ]
    .into_iter()
    .filter(|(part, _)| archive.index_for_name(part).is_some());
    let (part, kind) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    if kind != "mimetype" {
        return archive.by_name(part).ok().map(|_| kind);
    }
    let mut mimetype = String::new();
    archive
        .by_name("mimetype")
        .ok()?
        .take(128)
        .read_to_string(&mut mimetype)
        .ok()?;
    match mimetype.trim() {
        "application/vnd.oasis.opendocument.text" => Some("odt"),
        "application/vnd.oasis.opendocument.spreadsheet" => Some("ods"),
        "application/vnd.oasis.opendocument.presentation" => Some("odp"),
        "application/epub+zip" => Some("epub"),
        _ => None,
    }
}

/// A one-line name for what a recognized extension holds.
pub(crate) fn kind_name(extension: &str) -> &'static str {
    match extension {
        "pdf" => "PDF document",
        "docx" | "docm" | "doc" => "Word document",
        "xlsx" | "xlsm" | "xlsb" | "xls" => "Excel workbook",
        "pptx" | "pptm" | "ppsx" | "ppsm" | "ppt" => "PowerPoint presentation",
        "odt" => "OpenDocument text",
        "ods" => "OpenDocument spreadsheet",
        "odp" => "OpenDocument presentation",
        "epub" => "EPUB e-book",
        _ => "document",
    }
}

/// The warning for a file converted by what it is rather than what it is called.
pub(crate) fn retyped_warning(extension: &str, real: &str) -> String {
    format!(
        "The content is a {} although the file name ends in .{extension}; it was converted as .{real}. Rename the file to say so.",
        kind_name(real)
    )
}

/// A parse failure that points at the file rather than at the program, with
/// the parser's own wording kept after it.
pub(crate) fn explain_damage(error: Error) -> Error {
    let Error::Conversion(message) = &error else {
        return error;
    };
    const SIGNS: &[&str] = &[
        "malformed document",
        "zip archive",
        "Zip archive",
        "cross reference",
        "couldn't parse input",
        "not a readable",
    ];
    if SIGNS.iter().any(|sign| message.contains(sign)) {
        Error::Conversion(format!(
            "The file appears to be damaged or truncated ({message})"
        ))
    } else {
        error
    }
}

/// Extensions of documents that are ZIP packages.
const ZIP_PACKAGES: &[&str] = &[
    "docx", "docm", "dotx", "dotm", "xlsx", "xlsm", "xltx", "xltm", "xlsb", "pptx", "pptm", "ppsx",
    "ppsm", "potx", "potm", "odt", "ott", "ods", "ots", "odp", "otp", "epub",
];

/// Leading bytes of what a misnamed package most often turns out to be.
const SIGNATURES: &[(&[u8], &str)] = &[
    (PDF, "a PDF document"),
    (b"%!PS", "a PostScript document"),
    (b"Rar!\x1a\x07", "a RAR archive"),
    (b"7z\xbc\xaf\x27\x1c", "a 7-Zip archive"),
    (b"BZh", "bzip2-compressed data"),
    (b"\xfd7zXZ\x00", "xz-compressed data"),
    (b"\x28\xb5\x2f\xfd", "Zstandard-compressed data"),
    (OLE, "an OLE compound file (a legacy Office document)"),
    (b"\x89PNG", "a PNG image"),
    (b"\xff\xd8\xff", "a JPEG image"),
    (b"{\\rtf", "an RTF document"),
];

/// What gzip-compressed bytes hold, from the original file name its header
/// carries when `gzip` wrote it (`lamp-manual.ps`).
fn gzip_content(head: &[u8]) -> String {
    // ID1 ID2 CM FLG MTIME(4) XFL OS, then FEXTRA when FLG has it, then FNAME.
    let flags = head.get(3).copied().unwrap_or(0);
    let mut at = 10usize;
    if flags & 0x04 != 0 {
        let extra = head.get(10..12).map_or(usize::MAX, |n| {
            usize::from(u16::from_le_bytes([n[0], n[1]]))
        });
        at = at.saturating_add(2).saturating_add(extra);
    }
    let name = (flags & 0x08 != 0)
        .then(|| head.get(at..))
        .flatten()
        .and_then(|rest| rest.split(|&b| b == 0).next().filter(|_| rest.contains(&0)))
        .map(|name| String::from_utf8_lossy(name).trim().to_owned())
        .filter(|name| !name.is_empty() && name.len() <= 200 && !name.contains(char::is_control));
    let Some(name) = name else {
        return "gzip-compressed data".into();
    };
    let inner = Path::new(&name)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let kind = match inner.as_deref() {
        Some("ps" | "eps") => " (a PostScript document)",
        Some("pdf") => " (a PDF document)",
        Some("tar") => " (a tar archive)",
        Some(extension) if ZIP_PACKAGES.contains(&extension) => " (the document, compressed)",
        _ => "",
    };
    format!("a gzip-compressed copy of `{name}`{kind}")
}

/// A document of a ZIP package type whose bytes are something else (a
/// gzip-compressed PostScript file named `.epub`), said in those terms
/// rather than as a damaged file. `None` when the file starts like a ZIP
/// archive, or its content is not recognized.
pub(crate) fn not_a_package(path: &Path, extension: &str) -> Option<Error> {
    if !ZIP_PACKAGES.contains(&extension) {
        return None;
    }
    let head = head(path, 4096)?;
    if head.starts_with(b"PK") || head.is_empty() {
        return None;
    }
    let text = || {
        if head.contains(&0) {
            return None;
        }
        let start = head.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&head);
        match start.trim_ascii_start().first() {
            Some(b'<') => Some("HTML or XML text"),
            Some(b'{' | b'[') => Some("JSON text"),
            _ => None,
        }
    };
    let content = if head.starts_with(b"\x1f\x8b") {
        gzip_content(&head)
    } else {
        SIGNATURES
            .iter()
            .find(|(signature, _)| head.starts_with(signature))
            .map(|(_, name)| (*name).to_owned())
            .or_else(|| text().map(str::to_owned))?
    };
    let kind = kind_name(super::document_extension(extension));
    let article = if kind.starts_with(['A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    };
    let hint = if content.contains("compressed") {
        "it may be misnamed or still compressed"
    } else {
        "it may be misnamed"
    };
    Some(Error::Conversion(format!(
        "This is not {article} {kind}: the file holds {content}, while a .{extension} file is a ZIP package. Check the file ({hint})."
    )))
}

/// The prefix read to learn an image's format and size. A JPEG's frame header
/// can follow long metadata; a prefix that ends first is trusted.
const HEADER_LIMIT: u64 = 1024 * 1024;

/// An image that would be skipped for want of OCR or a model is still checked
/// for being an image at all, so a damaged one is an error and not a "skip".
/// The check reads the header and, where the format has one, its declared
/// length or trailer; it never decodes pixels, so skipping a folder of photos
/// stays instant.
pub(crate) fn check_image(path: &Path, extension: &str) -> Result<()> {
    let invalid =
        |reason: String| Error::InvalidInput(format!("File is not a valid image: {reason}"));
    let damaged = |reason: &str| {
        invalid(format!(
            "the file appears to be damaged or truncated ({reason})"
        ))
    };
    let meta = std::fs::metadata(path)?;
    if meta.len() == 0 {
        return Err(Error::InvalidInput("File is empty (0 bytes)".into()));
    }
    let start = head(path, 1024).unwrap_or_default();
    match extension {
        "svg" => {
            // A long prolog or DOCTYPE may come before the root element.
            let source = head(path, 64 * 1024).unwrap_or_default();
            if source.len() as u64 == meta.len() {
                return crate::images::check_svg_extent(&source)
                    .map_err(|e| invalid(e.to_string()));
            }
            if memchr::memmem::find(&source, b"<svg").is_none() {
                return Err(invalid("it does not look like SVG markup".into()));
            }
            return Ok(());
        }
        "heic" | "heif" | "avif" => {
            if start.get(4..8) != Some(b"ftyp") {
                return Err(invalid("it is not a HEIF or AVIF container".into()));
            }
            if !crate::images::heif_signature(&head(path, 4096).unwrap_or_default()) {
                return Err(invalid(
                    "missing or incomplete HEIF/AVIF file type box. Check the original download."
                        .into(),
                ));
            }
            return Ok(());
        }
        "tif" | "tiff" => {
            if !crate::images::tiff_signature(&start) {
                return Err(invalid("it is not a TIFF file".into()));
            }
            if meta.len() <= HEADER_LIMIT
                && !crate::images::check_tiff_extent(
                    &head(path, HEADER_LIMIT).ok_or_else(|| invalid("it cannot be read".into()))?,
                )
            {
                return Err(damaged("incomplete TIFF directory, strip or tile"));
            }
            return Ok(());
        }
        _ => {}
    }
    let bytes = head(path, HEADER_LIMIT).ok_or_else(|| invalid("it cannot be read".into()))?;
    let reader = image::ImageReader::new(crate::images::ImageBytes::new(&bytes))
        .with_guessed_format()
        .map_err(|error| invalid(error.to_string()))?;
    let Some(format) = reader.format() else {
        return Err(invalid(
            "its content is not a recognized image format".into(),
        ));
    };
    let whole = bytes.len() as u64 == meta.len();
    if let Err(error) = reader.into_dimensions()
        && whole
    {
        return Err(damaged(error.to_string().trim()));
    }
    let tail = tail(path, 16).unwrap_or_default();
    let declared = |offset: usize| {
        start
            .get(offset..offset + 4)
            .map(|field| u64::from(u32::from_le_bytes(field.try_into().unwrap())))
    };
    let intact = match format {
        image::ImageFormat::Png => {
            tail.len() >= 8 && &tail[tail.len() - 8..tail.len() - 4] == b"IEND"
        }
        image::ImageFormat::Gif => tail.last() == Some(&0x3B),
        image::ImageFormat::WebP => declared(4).is_none_or(|size| size + 8 <= meta.len()),
        image::ImageFormat::Bmp => declared(2).is_none_or(|size| size <= meta.len()),
        // A JPEG may carry data after its end marker (motion photos), so only
        // its header is read.
        _ => true,
    };
    if intact {
        Ok(())
    } else {
        Err(damaged("its end is missing"))
    }
}

/// The last `count` bytes of a file.
fn tail(path: &Path, count: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    file.seek(SeekFrom::Start(length.saturating_sub(count)))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn file(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn zip_with(entries: &[(&str, &str)]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, body) in entries {
            writer
                .start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(body.as_bytes()).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn binary_text_checks_require_evidence_and_respect_encoding_and_mail() {
        for input in [
            b"\x89PNG\r\n\x1a\n".as_slice(),
            b"\x1f\x8b\x08",
            b"PK\x03\x04",
            &[0u8; 32],
            b"%PDF-2.0\n1 0 obj\nendobj\nstartxref\n10\n%%EOF\n",
        ] {
            assert!(check_text(input, "md").is_err());
            assert!(check_text(input, "docx").is_ok());
        }
        for input in [
            b"".as_slice(),
            b"PK file notes",
            b"%PDF-1.7\nused in the example",
            b"\xff\xfeA\0B\0C\0D\0",
            b"\x1b[1mHeader\x1b[0m\nA\tB\x0c",
            b"a single \0 in a log",
        ] {
            check_text(input, "txt").unwrap();
        }
        check_text(b"Subject: log\r\n\r\n\0\0\0\0\0\0\0", "eml").unwrap();
    }

    #[test]
    fn an_empty_file_is_named_empty_unless_empty_text_is_a_document() {
        let dir = tempfile::tempdir().unwrap();
        for extension in ["docx", "pdf", "xlsx", "html", "png"] {
            let path = file(&dir, &format!("empty.{extension}"), b"");
            let error = check_not_empty(&path, extension).unwrap_err();
            assert_eq!(error.to_string(), "File is empty (0 bytes)", "{extension}");
        }
        for extension in ["txt", "md", "csv", "tsv"] {
            let path = file(&dir, &format!("empty.{extension}"), b"");
            assert!(check_not_empty(&path, extension).is_ok(), "{extension}");
        }
        let path = file(&dir, "one.docx", b"x");
        assert!(check_not_empty(&path, "docx").is_ok());
    }

    #[test]
    fn content_overrules_a_wrong_extension_only_between_document_types() {
        let dir = tempfile::tempdir().unwrap();
        let pdf = file(&dir, "a.docx", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj");
        assert_eq!(real_extension(&pdf, "docx"), Some("pdf"));
        let genuine = file(&dir, "a.pdf", b"%PDF-1.7\n");
        assert_eq!(real_extension(&genuine, "pdf"), None);
        let word = file(
            &dir,
            "b.pdf",
            &zip_with(&[("word/document.xml", "<w:document/>")]),
        );
        assert_eq!(real_extension(&word, "pdf"), Some("docx"));
        let sheet = file(
            &dir,
            "c.pdf",
            &zip_with(&[("xl/workbook.xml", "<workbook/>")]),
        );
        assert_eq!(real_extension(&sheet, "pdf"), Some("xlsx"));
        let odt = file(
            &dir,
            "d.pdf",
            &zip_with(&[("mimetype", "application/vnd.oasis.opendocument.text")]),
        );
        assert_eq!(real_extension(&odt, "pdf"), Some("odt"));
        // A modern Word file named .doc is read as the format it is.
        let modern = file(
            &dir,
            "e.doc",
            &zip_with(&[("word/document.xml", "<w:document/>")]),
        );
        assert_eq!(real_extension(&modern, "doc"), Some("docx"));
        // An old binary document named .docx is read as .doc.
        let mut ole = OLE.to_vec();
        ole.extend([0; 64]);
        let old = file(&dir, "f.docx", &ole);
        assert_eq!(real_extension(&old, "docx"), Some("doc"));
        // An unrecognized archive under .pdf leaves the name in charge.
        let other = file(&dir, "g.pdf", &zip_with(&[("data.bin", "x")]));
        assert_eq!(real_extension(&other, "pdf"), None);
        // Text formats are never second-guessed, nor a genuine package.
        let text = file(&dir, "h.txt", b"%PDF-1.7 is the header of a PDF");
        assert_eq!(real_extension(&text, "txt"), None);
        let genuine_docx = file(
            &dir,
            "i.docx",
            &zip_with(&[("word/document.xml", "<w:document/>")]),
        );
        assert_eq!(real_extension(&genuine_docx, "docx"), None);
        assert!(retyped_warning("docx", "pdf").contains("content is a PDF document"));
    }

    #[test]
    fn packaged_files_are_distinguished_without_retyping_templates_or_ambiguous_archives() {
        let dir = tempfile::tempdir().unwrap();
        let slides = file(
            &dir,
            "deck.docx",
            &zip_with(&[("ppt/presentation.xml", "<slides/>")]),
        );
        for ext in ["pptx", "pptm", "ppsx", "potm"] {
            assert_eq!(real_extension(&slides, ext), None);
        }
        for ext in ["docx", "xlsx", "odt", "odp", "epub"] {
            assert_eq!(real_extension(&slides, ext), Some("pptx"));
        }
        let wrong = file(
            &dir,
            "file.odt",
            &zip_with(&[("mimetype", "application/epub+zip")]),
        );
        assert_eq!(real_extension(&wrong, "odt"), Some("epub"));
        let mixed = file(
            &dir,
            "mixed.ods",
            &zip_with(&[("xl/workbook.xml", ""), ("word/document.xml", "")]),
        );
        assert_eq!(real_extension(&mixed, "ods"), None);
        let nested = file(
            &dir,
            "data.docx",
            &zip_with(&[("embedded/xl/workbook.xml", "")]),
        );
        assert_eq!(real_extension(&nested, "docx"), None);
    }

    #[test]
    fn a_parser_failure_about_the_container_reads_as_a_damaged_file() {
        for message in [
            "Native PDF conversion failed: couldn't parse input",
            "Native PDF conversion failed: failed parsing cross reference table",
            "Native document conversion failed: malformed document: not a readable zip archive: invalid Zip archive: Could not find EOCD",
            "Presentation conversion failed: invalid Zip archive: Could not find EOCD",
            "Native document conversion failed: malformed document: not a readable workbook container",
        ] {
            let explained = explain_damage(Error::Conversion(message.into())).to_string();
            assert_eq!(
                explained,
                format!("The file appears to be damaged or truncated ({message})")
            );
        }
        // Everything else keeps its own words.
        let other = Error::Conversion("Native PDF conversion failed: password required".into());
        assert_eq!(
            explain_damage(other).to_string(),
            "Native PDF conversion failed: password required"
        );
        let kept = Error::InvalidInput("malformed document".into());
        assert_eq!(explain_damage(kept).to_string(), "malformed document");
    }

    #[test]
    fn a_package_name_on_other_content_says_what_the_file_holds() {
        let dir = tempfile::tempdir().unwrap();
        // gzip of an invented PostScript page, without and with the file
        // name `gzip` records.
        let postscript = b"%!PS-Adobe-3.0\n72 720 moveto (Desk lamp manual) show\nshowpage\n";
        let gzip = |name: Option<&str>| {
            let mut bytes = vec![0x1f, 0x8b, 8, if name.is_some() { 8 } else { 0 }];
            bytes.extend([0, 0, 0, 0, 0, 3]);
            if let Some(name) = name {
                bytes.extend(name.as_bytes());
                bytes.push(0);
            }
            bytes.extend(&postscript[..]);
            bytes
        };
        let message = |name: &str, bytes: &[u8]| {
            not_a_package(&file(&dir, name, bytes), name.rsplit('.').next().unwrap())
                .map(|error| error.to_string())
        };
        assert_eq!(
            message("lamp-manual.epub", &gzip(None)).unwrap(),
            "This is not an EPUB e-book: the file holds gzip-compressed data, while a .epub file \
             is a ZIP package. Check the file (it may be misnamed or still compressed)."
        );
        let named = message("manual.epub", &gzip(Some("lamp-manual.ps"))).unwrap();
        assert!(
            named.contains(
                "holds a gzip-compressed copy of `lamp-manual.ps` (a PostScript document)"
            ),
            "{named}"
        );
        for (name, bytes, holds) in [
            ("a.epub", &postscript[..], "a PostScript document"),
            ("b.odt", b"<!DOCTYPE html><p>notes", "HTML or XML text"),
            ("c.dotx", b"{\"notes\": 1}", "JSON text"),
            ("d.xlsx", b"Rar!\x1a\x07\x01\x00", "a RAR archive"),
            ("e.epub", OLE, "an OLE compound file"),
        ] {
            let text = message(name, bytes).unwrap();
            assert!(text.contains(&format!("the file holds {holds}")), "{text}");
        }
        assert!(
            message("c.dotx", b"{}")
                .unwrap()
                .starts_with("This is not a Word document")
        );
        // A damaged ZIP package, unknown content and other formats are left
        // to the parser's own error.
        assert_eq!(message("f.epub", b"PK\x03\x04truncated"), None);
        assert_eq!(message("g.epub", b"plain words"), None);
        assert_eq!(message("h.doc", &gzip(None)), None);
    }

    #[test]
    fn downloaded_pdfs_report_the_condition_and_keep_unrelated_errors() {
        for (bytes, expected) in [
            (b"\r\n ".as_slice(), "empty PDF"),
            (b"\x89PNG\r\n\x1a\n", "PNG image"),
            (b"%PDF-1.7\n", "truncated"),
        ] {
            let err =
                Error::Conversion("Native PDF conversion failed: couldn't parse input".into());
            let out = pdf_response_error(bytes, err).to_string();
            assert!(out.contains(expected), "{out}");
        }
        let err = Error::Conversion("password required".into());
        assert_eq!(
            pdf_response_error(b"", err).to_string(),
            "password required"
        );
    }

    #[test]
    fn incomplete_image_headers_or_declared_extents_are_not_an_ocr_skip() {
        use std::io::Cursor;
        let dir = tempfile::tempdir().unwrap();
        for (extension, bytes) in [
            ("avif", b"\0\0\0\x20ftypavif".as_slice()),
            ("heif", b"\0\0\0\x1cftypheic"),
            ("tiff", b"II*\0\x08\0\0\0\x01\0"),
            ("svg", b"<svg><path>"),
            ("svg", b"<svg width='0px' height='20'/>"),
            ("svg", b"<p><!-- <svg/> --></p>"),
        ] {
            let err = check_image(&file(&dir, &format!("test.{extension}"), bytes), extension)
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        }
        for fmt in [
            image::ImageFormat::Tiff,
            image::ImageFormat::Bmp,
            image::ImageFormat::Gif,
            image::ImageFormat::WebP,
        ] {
            let mut encoded = Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(64, 32)
                .write_to(&mut encoded, fmt)
                .unwrap();
            let bytes = encoded.into_inner();
            assert!(check_text(&bytes, "txt").is_err(), "{fmt:?}");
            if fmt == image::ImageFormat::Tiff {
                check_image(&file(&dir, "ok.tif", &bytes), "tif").unwrap();
                assert!(
                    check_image(&file(&dir, "cut.tif", &bytes[..bytes.len() / 2]), "tif").is_err()
                );
            }
        }
        for line in [
            b"BMP image".as_slice(),
            b"BM in prose is not an image",
            b"GIF89a: an explanation",
            b"RIFF: reference",
            b"II* - example",
        ] {
            check_text(line, "txt").unwrap();
        }
    }

    #[test]
    fn an_image_that_cannot_be_decoded_is_not_a_valid_image() {
        let dir = tempfile::tempdir().unwrap();
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(40, 40)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(check_image(&file(&dir, "ok.png", &png), "png").is_ok());
        let empty = check_image(&file(&dir, "empty.png", b""), "png").unwrap_err();
        assert_eq!(empty.to_string(), "File is empty (0 bytes)");
        let junk = check_image(&file(&dir, "junk.png", b"not an image at all"), "png")
            .unwrap_err()
            .to_string();
        assert!(junk.starts_with("File is not a valid image: "), "{junk}");
        let cut = check_image(&file(&dir, "cut.png", &png[..png.len() - 30]), "png")
            .unwrap_err()
            .to_string();
        assert!(
            cut.starts_with(
                "File is not a valid image: the file appears to be damaged or truncated"
            ),
            "{cut}"
        );
        assert!(check_image(&file(&dir, "x.svg", b"hello"), "svg").is_err());
        assert!(check_image(&file(&dir, "y.svg", b"<svg xmlns=\"\"/>"), "svg").is_ok());
        // A long prolog before the root element is still SVG.
        let prolog = format!("<?xml version=\"1.0\"?><!-- {} --><svg/>", "x".repeat(3000));
        assert!(check_image(&file(&dir, "z.svg", prolog.as_bytes()), "svg").is_ok());
    }

    #[test]
    fn coarse_control_count_never_waives_a_binary_sample() {
        for len in [1usize, 3, 12, 63, 64, 65, 71, 72, 127, 128, 255, 4096] {
            for c in 0..=255u8 {
                // Every bit pattern adjacent to the threshold, at all byte positions.
                for count in [len.div_ceil(8), len.div_ceil(8) - 1, len] {
                    let mut bytes = vec![b'Q'; len];
                    bytes[..count].fill(c);
                    bytes.rotate_left(usize::from(c) % len);
                    let controls = bytes
                        .iter()
                        .filter(|&&b| matches!(b,0..=8|14..=26|28..=31|127))
                        .count();
                    let reject =
                        controls > 0 && controls * 8 >= len && (controls >= 4 || controls == len);
                    assert_eq!(
                        check_text(&bytes, "md").is_err(),
                        reject,
                        "{c} {count} of {len}"
                    );
                }
            }
        }
        let mut block = vec![b'\n'; 4096];
        block[..511].fill(0);
        assert!(check_text(&block, "txt").is_ok());
        block[511] = 0x7f;
        assert!(check_text(&block, "txt").is_err());
        assert!(check_text(b"Subject: Test\r\n\r\n\0\0\0\0", "eml").is_ok());
    }
}
