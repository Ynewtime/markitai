//! Allocation checks that run before the third-party table decoder.

#[path = "directory.rs"]
mod directory;

use super::{Result, error};
use iwork::iwa::ArchiveObject;
use iwork::pb::{Message, Reader, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

const MAX_ENTRIES: usize = 4096;
const MAX_PART: usize = 32 * 1024 * 1024;
const MAX_PACKAGE: usize = 128 * 1024 * 1024;
const MAX_IWA: usize = 64 * 1024 * 1024;
const MAX_OBJECTS: usize = 100_000;
pub(super) const MAX_CELLS: usize = 2_000_000;
const MAX_TABLES: usize = 1024;

#[derive(Default)]
struct Budget {
    streams: BTreeMap<String, Vec<ArchiveObject>>,
    retained: usize,
    expanded: usize,
    objects: HashSet<u64>,
    cells: usize,
    tables: usize,
    infos: usize,
    model_refs: HashSet<u64>,
    model_ids: HashSet<u64>,
    max_text: usize,
    payload_sizes: HashMap<u64, usize>,
    side_refs: Vec<u64>,
}

pub(super) fn open(bytes: &[u8]) -> Result<(iwork::Document, usize)> {
    if bytes.len() > MAX_PACKAGE {
        return Err(error("package exceeds the 128 MiB limit"));
    }
    let mut zip = crate::opc::Zip::open(bytes, MAX_ENTRIES).map_err(error)?;
    let names = zip.names(MAX_PACKAGE as u64).map_err(error)?;
    let outer_entries = names.len();
    let wrapper = strip_wrapper_prefix(&names).map(str::to_owned);
    let logical_name = |raw: &str| {
        wrapper
            .as_deref()
            .and_then(|prefix| raw.strip_prefix(prefix))
            .unwrap_or(raw)
            .to_owned()
    };
    if names.iter().any(|name| logical_name(name) == ".iwpv2") {
        return Err(crate::Error::Unsupported(
            "Encrypted Numbers documents are not supported".into(),
        ));
    }
    let mut entries = Vec::new();
    let mut seen_names = HashSet::new();
    let mut budget = Budget::default();
    for raw_name in names.into_iter().filter(|name| !name.ends_with('/')) {
        let name = logical_name(&raw_name);
        if name.is_empty() {
            continue;
        }
        let data = zip
            .read(&raw_name, MAX_PART as u64)
            .map_err(error)?
            .ok_or_else(|| error("unreadable ZIP entry"))?;
        if name == "Index.zip" {
            unpack_index_zip(
                &data,
                outer_entries,
                &mut seen_names,
                &mut entries,
                &mut budget,
            )?;
        } else {
            if !seen_names.insert(name.clone()) {
                return Err(error("duplicate package entry name"));
            }
            let data = checked_entry(&name, data, &mut budget)?;
            entries.push((name, data));
        }
    }
    finish(entries, iwork::package::Form::SingleFile, budget)
}

pub(super) fn open_directory(path: &std::path::Path) -> Result<(iwork::Document, usize)> {
    directory::open(path)
}

/// Unwrap a single `<bundle>.numbers/` root folder when a macOS `.numbers`
/// directory package was zipped directly instead of its contents.
fn strip_wrapper_prefix(names: &[String]) -> Option<&str> {
    let first = names.first()?;
    let prefix = first.split('/').next()?;
    if prefix.is_empty() || !prefix.to_ascii_lowercase().ends_with(".numbers") {
        return None;
    }
    let with_slash = first.get(..prefix.len() + 1)?;
    if !with_slash.ends_with('/') {
        return None;
    }
    if names.iter().all(|name| {
        name == with_slash || (name.starts_with(with_slash) && name.len() > with_slash.len())
    }) {
        Some(with_slash)
    } else {
        None
    }
}

/// Unpack a single-level `Index.zip` containing `.iwa` streams under the same
/// entry-count, decompressed-size, traversal, symlink, and IWA caps as the
/// outer container. Nested `Index.zip` entries inside `Index.zip` are never
/// unpacked recursively.
fn unpack_index_zip(
    data: &[u8],
    outer_entries: usize,
    seen_names: &mut HashSet<String>,
    entries: &mut Vec<(String, Vec<u8>)>,
    budget: &mut Budget,
) -> Result<()> {
    let remaining_entries = MAX_ENTRIES.saturating_sub(outer_entries);
    let mut inner = crate::opc::Zip::open(data, remaining_entries).map_err(error)?;
    let remaining_bytes = MAX_PACKAGE.saturating_sub(budget.retained) as u64;
    let inner_names = inner.names(remaining_bytes).map_err(error)?;
    if inner_names
        .iter()
        .any(|name| name == ".iwpv2" || name.ends_with("/.iwpv2"))
    {
        return Err(crate::Error::Unsupported(
            "Encrypted Numbers documents are not supported".into(),
        ));
    }
    for inner_name in inner_names.into_iter().filter(|name| !name.ends_with('/')) {
        let raw = inner
            .read(&inner_name, MAX_PART as u64)
            .map_err(error)?
            .ok_or_else(|| error("unreadable Index.zip entry"))?;
        let normalized = if inner_name.ends_with(".iwa") && !inner_name.starts_with("Index/") {
            format!("Index/{inner_name}")
        } else {
            inner_name
        };
        if !seen_names.insert(normalized.clone()) {
            return Err(error("duplicate package entry name"));
        }
        let checked = checked_entry(&normalized, raw, budget)?;
        entries.push((normalized, checked));
    }
    Ok(())
}

fn finish(
    entries: Vec<(String, Vec<u8>)>,
    form: iwork::package::Form,
    budget: Budget,
) -> Result<(iwork::Document, usize)> {
    if !entries.iter().any(|(name, _)| name.ends_with(".iwa"))
        && entries
            .iter()
            .any(|(name, _)| matches!(name.as_str(), "index.xml" | "index.xml.gz"))
    {
        return Err(crate::Error::Unsupported(
            "Legacy XML Numbers packages are not supported".into(),
        ));
    }
    if !entries
        .iter()
        .any(|(name, _)| name == "Metadata/Properties.plist")
    {
        return Err(error("package is missing Metadata/Properties.plist"));
    }
    if !budget.model_refs.is_subset(&budget.model_ids) {
        return Err(error("table references a missing model"));
    }
    validate_decoded_budget(&budget)?;
    let mut streams = budget.streams;
    let doc =
        iwork::Document::from_package_with_loader(iwork::Package { entries, form }, |name, _| {
            streams
                .remove(name)
                .ok_or_else(|| "missing validated stream".into())
        })
        .map_err(|_| error("invalid or unsupported IWA document"))?;
    if doc.kind() != iwork::Kind::Numbers {
        return Err(error("package is not a modern Numbers document"));
    }
    Ok((doc, budget.infos))
}

fn checked_entry(name: &str, data: Vec<u8>, budget: &mut Budget) -> Result<Vec<u8>> {
    let data = if name.ends_with(".iwa") {
        let CheckedStream {
            normalized,
            objects,
        } = decode_iwa(&data, budget)?;
        if budget.streams.insert(name.to_owned(), objects).is_some() {
            return Err(error("duplicate IWA stream name"));
        }
        normalized.unwrap_or(data)
    } else {
        data
    };
    // Reframing can change the compressed size. Bound the retained package
    // independently of the original ZIP/directory inventory.
    if data.len() > MAX_PART || data.len() > MAX_PACKAGE.saturating_sub(budget.retained) {
        return Err(error("normalized package exceeds the size limit"));
    }
    budget.retained += data.len();
    Ok(data)
}

fn next_block<'a>(input: &mut &'a [u8]) -> Result<(&'a [u8], usize)> {
    let (header, rest) = input
        .split_first_chunk::<4>()
        .ok_or_else(|| error("truncated IWA block header"))?;
    if header[0] != 0 {
        return Err(error("unsupported IWA block type"));
    }
    let length = u32::from_le_bytes([header[1], header[2], header[3], 0]) as usize;
    let (block, tail) = rest
        .split_at_checked(length)
        .ok_or_else(|| error("truncated IWA block"))?;
    let mut reader = Reader::new(block);
    let size = reader
        .varint()
        .map_err(|_| error("invalid Snappy length"))?;
    // A raw length takes at most five bytes. Even a copy tag can emit
    // only 64 bytes, so an impossible claim need never reach allocation.
    if reader.pos > 5 || size > MAX_PART as u64 || size > 64 * block.len() as u64 {
        return Err(error("invalid Snappy block length or size limit exceeded"));
    }
    *input = tail;
    Ok((block, size as usize))
}

#[cfg(test)]
fn validate_iwa(data: &[u8], budget: &mut Budget) -> Result<Option<Vec<u8>>> {
    decode_iwa(data, budget).map(|stream| stream.normalized)
}

struct CheckedStream {
    normalized: Option<Vec<u8>>,
    objects: Vec<ArchiveObject>,
}

fn decode_iwa(data: &[u8], budget: &mut Budget) -> Result<CheckedStream> {
    let mut input = data;
    let mut expanded = 0usize;
    let mut reframe = false;
    while !input.is_empty() {
        let (_, size) = next_block(&mut input)?;
        reframe |= size > iwork::iwa::BLOCK_SIZE;
        expanded = expanded
            .checked_add(size)
            .ok_or_else(|| error("IWA size overflow"))?;
        if expanded > MAX_PART || expanded > MAX_IWA.saturating_sub(budget.expanded) {
            return Err(error("expanded IWA data exceeds the size limit"));
        }
    }
    budget.expanded += expanded;
    // Decode directly into slices of one preflighted stream. A large
    // block never causes a separate allocation based on its own header.
    let mut stream = vec![0; expanded];
    let mut input = data;
    let mut output = stream.as_mut_slice();
    let mut decoder = snap::raw::Decoder::new();
    while !input.is_empty() {
        let (block, size) = next_block(&mut input)?;
        let (dest, rest) = output.split_at_mut(size);
        let written = decoder
            .decompress(block, dest)
            .map_err(|_| error("invalid Snappy data"))?;
        if written != size {
            return Err(error("inconsistent Snappy length"));
        }
        output = rest;
    }
    let mut objects = Vec::new();
    let mut reader = Reader::new(&stream);
    while !reader.done() {
        let length = reader
            .varint()
            .map_err(|_| error("invalid IWA object header"))?;
        if length > 65_536 || budget.objects.len() >= MAX_OBJECTS {
            return Err(error("IWA object limit exceeded"));
        }
        let info = Message::decode(
            reader
                .take(length as usize)
                .map_err(|_| error("truncated IWA object"))?,
        )
        .map_err(|_| error("invalid IWA object header"))?;
        let id = info
            .varint(1)
            .ok_or_else(|| error("IWA object has no identity"))?;
        if !budget.objects.insert(id) {
            return Err(error("duplicate IWA object identity"));
        }
        for (index, value) in info.all(2).enumerate() {
            if !matches!(value, Value::Bytes(_)) {
                return Err(error("invalid IWA message header"));
            }
            if index >= 64 {
                return Err(error("too many messages in one IWA object"));
            }
        }
        // The decoder checks cumulative lengths against the remaining
        // bytes (bounded by MAX_PART) before allocating each payload.
        // Check exactly the messages the document will use, including
        // protobuf's last-value semantics for repeated scalar fields.
        let object = iwork::iwa::read_object(&mut reader, &info)
            .map_err(|_| error("invalid or truncated IWA message"))?;
        if object.identifier != id {
            return Err(error("inconsistent IWA object identity"));
        }
        if !object.messages.is_empty() {
            let total_payload = object
                .messages
                .iter()
                .fold(0usize, |acc, m| acc.saturating_add(m.payload.len()));
            budget.payload_sizes.insert(id, total_payload);
        }
        for message in &object.messages {
            let kind = message.message_type;
            let payload = &message.payload;
            if kind == 6000 {
                let info =
                    Message::decode(payload).map_err(|_| error("invalid table reference"))?;
                let model = info
                    .bytes(2)
                    .and_then(iwork::table::reference)
                    .ok_or_else(|| error("table has no model reference"))?;
                // iwork decodes each TableInfo separately. A shared model
                // would multiply its allocation without charging dimensions.
                if !budget.model_refs.insert(model) {
                    return Err(error("multiple tables reference the same model"));
                }
                budget.infos += 1;
                if budget.infos > MAX_TABLES {
                    return Err(error("table count limit exceeded"));
                }
            } else if kind == 6001 {
                budget.model_ids.insert(id);
                let model = Message::decode(payload).map_err(|_| error("invalid table model"))?;
                validate_dimensions(
                    model.varint(6).unwrap_or(0),
                    model.varint(7).unwrap_or(0),
                    budget,
                )?;
                if let Some(store) = model.bytes(4).and_then(iwork::pb::decode_nested) {
                    for field in [4, 6, 17, 21, 22] {
                        if let Some(id) = store.bytes(field).and_then(iwork::table::reference) {
                            budget.side_refs.push(id);
                        }
                    }
                }
            } else if matches!(kind, 6005 | 6201) {
                let list =
                    Message::decode(payload).map_err(|_| error("invalid table data list"))?;
                for value in list.all(3) {
                    let Value::Bytes(raw) = value else { continue };
                    let entry =
                        Message::decode(raw).map_err(|_| error("invalid table data entry"))?;
                    if let Some(text) = entry.bytes(3) {
                        text_budget(text, budget)?;
                    }
                }
            } else if kind == 2001 {
                let storage =
                    Message::decode(payload).map_err(|_| error("invalid rich text storage"))?;
                let mut total = 0usize;
                for value in storage.all(3) {
                    if let Value::Bytes(text) = value {
                        text_budget(text, budget)?;
                        total += text.len();
                    }
                }
                budget.max_text = budget.max_text.max(total);
            }
        }
        objects.push(object);
    }
    // Some writers emit larger raw blocks than the downstream iWork
    // reader accepts. Reframe only after validating every object. Ordinary
    // streams keep their original bytes, including the block boundaries.
    Ok(CheckedStream {
        normalized: reframe.then(|| iwork::iwa::compress(&stream)),
        objects,
    })
}

fn text_budget(text: &[u8], budget: &mut Budget) -> Result<()> {
    if text.len() > super::MAX_TEXT || std::str::from_utf8(text).is_err() {
        return Err(error("invalid or oversized table text"));
    }
    budget.max_text = budget.max_text.max(text.len());
    Ok(())
}

fn validate_decoded_budget(budget: &Budget) -> Result<()> {
    // The reader materializes interned text separately in every cell. Charge
    // a conservative upper bound before calling tables(), including blanks.
    let per_cell = budget
        .max_text
        .checked_add(std::mem::size_of::<iwork::table::Cell>())
        .ok_or_else(|| error("decoded table size overflow"))?;
    if budget.max_text > super::MAX_TEXT
        || budget
            .cells
            .checked_mul(per_cell)
            .is_none_or(|n| n > 256 * 1024 * 1024)
    {
        return Err(error("decoded table text exceeds the 256 MiB budget"));
    }
    let side_bytes = budget.side_refs.iter().try_fold(0usize, |total, id| {
        total.checked_add(*budget.payload_sizes.get(id)?)
    });
    if side_bytes.is_none_or(|n| n > MAX_IWA) {
        return Err(error("missing or excessive referenced table data"));
    }
    Ok(())
}

fn validate_dimensions(rows: u64, columns: u64, budget: &mut Budget) -> Result<()> {
    if rows == 0 || columns == 0 || rows > 100_000 || columns > 1024 {
        return Err(error("table dimensions exceed the supported limit"));
    }
    let cells = rows
        .checked_mul(columns)
        .ok_or_else(|| error("table size overflow"))?;
    if cells > MAX_CELLS as u64 || cells as usize > MAX_CELLS.saturating_sub(budget.cells) {
        return Err(error("document exceeds the two-million-cell limit"));
    }
    budget.cells += cells as usize;
    budget.tables += 1;
    if budget.tables > MAX_TABLES {
        return Err(error("table count limit exceeded"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};

    fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, bytes) in entries {
            writer
                .start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn rejects_traversal_encryption_and_truncated_containers() {
        assert!(open(&zip(&[("../Index/Document.iwa", b"")])).is_err());
        assert!(matches!(
            open(&zip(&[(".iwpv2", b"private hint")])),
            Err(crate::Error::Unsupported(_))
        ));
        assert!(open(b"PK\x03\x04").is_err());
        assert!(validate_iwa(&[0, 10, 0, 0, 1], &mut Budget::default()).is_err());
    }

    #[test]
    fn snappy_claim_and_aggregate_are_checked_before_decompression() {
        // A tiny invalid block claims 2^32-1 expanded bytes.
        assert!(
            validate_iwa(
                &[0, 5, 0, 0, 255, 255, 255, 255, 15],
                &mut Budget::default()
            )
            .unwrap_err()
            .to_string()
            .contains("Snappy block")
        );
        let mut budget = Budget {
            expanded: MAX_IWA,
            ..Budget::default()
        };
        assert!(
            validate_iwa(&[0, 1, 0, 0, 1], &mut budget)
                .unwrap_err()
                .to_string()
                .contains("size limit")
        );
    }

    fn frame(stream: &[u8]) -> Vec<u8> {
        let packed = snap::raw::Encoder::new().compress_vec(stream).unwrap();
        let mut out = vec![0];
        out.extend_from_slice(&(packed.len() as u32).to_le_bytes()[..3]);
        out.extend(packed);
        out
    }

    #[test]
    fn large_blocks_are_reframed_without_changing_the_object_stream() {
        let stream = iwork::iwa::serialize_stream(&[iwork::iwa::ArchiveObject {
            identifier: 17,
            messages: vec![iwork::iwa::ArchiveMessage {
                message_type: 2002,
                version: vec![],
                extra: vec![],
                payload: vec![0x37; 90_000],
            }],
            extra: vec![],
        }]);
        // Object headers and payloads can both cross block boundaries.
        let mut source = frame(&stream[..3]);
        source.extend(frame(&stream[3..80_000]));
        source.extend(frame(&stream[80_000..]));
        let mut budget = Budget::default();
        let normalized = checked_entry("Index/Data.iwa", source.clone(), &mut budget).unwrap();
        assert_eq!(budget.expanded, stream.len());
        assert_eq!(budget.retained, normalized.len());
        assert_eq!(iwork::iwa::decompress(&normalized).unwrap(), stream);
        assert!(
            validate_iwa(&normalized, &mut Budget::default())
                .unwrap()
                .is_none()
        );

        let mut full = Budget {
            expanded: MAX_IWA - stream.len() + 1,
            ..Budget::default()
        };
        assert!(validate_iwa(&source, &mut full).is_err());
        let mut full = Budget {
            retained: MAX_PACKAGE - normalized.len() + 1,
            ..Budget::default()
        };
        assert!(checked_entry("Index/Data.iwa", source, &mut full).is_err());
        let mut truncated = frame(&stream);
        truncated.pop();
        let len = (truncated.len() - 4) as u32;
        truncated[1..4].copy_from_slice(&len.to_le_bytes()[..3]);
        assert!(validate_iwa(&truncated, &mut Budget::default()).is_err());
    }

    #[test]
    fn large_frames_still_require_bounded_headers_and_complete_objects() {
        let mut raw = vec![];
        iwork::pb::write_varint(&mut raw, 65_537);
        raw.resize(70_000, 0);
        assert!(
            validate_iwa(&frame(&raw), &mut Budget::default())
                .unwrap_err()
                .to_string()
                .contains("object limit")
        );
        // Noncanonical six-byte length, even though its numerical value is small.
        assert!(
            validate_iwa(
                &[0, 6, 0, 0, 128, 128, 128, 128, 128, 0],
                &mut Budget::default()
            )
            .is_err()
        );
        assert!(validate_iwa(&[0, 3, 0, 0, 129, 128, 4], &mut Budget::default()).is_err());
    }

    #[test]
    fn hostile_dimensions_are_rejected_before_table_allocation() {
        assert!(validate_dimensions(u64::MAX, 1, &mut Budget::default()).is_err());
        assert!(validate_dimensions(100_000, 1024, &mut Budget::default()).is_err());
        let mut budget = Budget::default();
        validate_dimensions(1000, 1000, &mut budget).unwrap();
        assert!(validate_dimensions(1001, 1000, &mut budget).is_err());
    }

    #[test]
    fn repeated_interned_text_is_bounded_before_cells_are_materialized() {
        let budget = Budget {
            cells: 100_000,
            max_text: super::super::MAX_TEXT,
            ..Budget::default()
        };
        assert!(
            validate_decoded_budget(&budget)
                .unwrap_err()
                .to_string()
                .contains("256 MiB")
        );
    }

    #[test]
    fn zip_expansion_limit_is_enforced() {
        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        writer
            .start_file(
                "preview.bin",
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Deflated),
            )
            .unwrap();
        let block = [0u8; 65536];
        for _ in 0..=MAX_PART / block.len() {
            writer.write_all(&block).unwrap();
        }
        let bytes = writer.finish().unwrap().into_inner();
        assert!(
            open(&bytes)
                .err()
                .unwrap()
                .to_string()
                .contains("exceeds its size limit")
        );
    }

    #[test]
    fn checked_messages_match_package_reader_including_unknown_fields() {
        let raw = [13, 8, 9, 18, 9, 8, 42, 18, 1, 3, 24, 2, 40, 7, 26, 4];
        let packed = frame(&raw);
        let mut budget = Budget::default();
        let unchanged = checked_entry("Index/A.iwa", packed.clone(), &mut budget).unwrap();
        assert_eq!(unchanged, packed);
        assert_eq!(budget.payload_sizes[&9], 2);
        let original = iwork::iwa::parse(&packed).unwrap();
        let objects = &budget.streams["Index/A.iwa"];
        assert_eq!(objects[0].messages[0].payload, [26, 4]);
        assert_eq!(
            iwork::iwa::serialize_stream(objects),
            iwork::iwa::serialize_stream(&original)
        );
    }

    #[test]
    fn disagreeing_identities_and_invalid_object_frames_are_rejected() {
        for bad in [
            &[4, 8, 12, 8, 9][..],
            &[8, 8, 12, 18, 4, 8, 42, 24, 3, 0],
            &[4, 8, 1, 16, 1],
        ] {
            assert!(decode_iwa(&frame(bad), &mut Budget::default()).is_err());
        }
        let mut raw = vec![];
        iwork::pb::write_varint(&mut raw, 132);
        raw.extend([8, 9]);
        raw.extend([18, 0].repeat(65));
        assert!(
            validate_iwa(&frame(&raw), &mut Budget::default())
                .unwrap_err()
                .to_string()
                .contains("too many messages")
        );
    }

    #[test]
    fn trailing_empty_message_cannot_zero_out_object_payload_budget() {
        // Object id=9 with two messages: first has 10-byte payload, second has 0-byte payload.
        // `budget.payload_sizes[&9]` must accumulate all messages (>= 10), not be overwritten by 0.
        let mut info = Vec::new();
        // field 1 (identifier) = 9
        info.extend([8, 9]);
        // field 2 (message_info 0): type=6005 (varint 0xf5 0x2e), length=10
        let mi0 = [8, 0xf5, 0x2e, 24, 10];
        info.push(18);
        info.push(mi0.len() as u8);
        info.extend(mi0);
        // field 2 (message_info 1): type=9999 (varint 0x8f 0x4e), length=0
        let mi1 = [8, 0x8f, 0x4e, 24, 0];
        info.push(18);
        info.push(mi1.len() as u8);
        info.extend(mi1);

        let mut raw = Vec::new();
        iwork::pb::write_varint(&mut raw, info.len() as u64);
        raw.extend(info);
        raw.extend([0x55; 10]);

        let mut budget = Budget::default();
        checked_entry("Index/Multi.iwa", frame(&raw), &mut budget).unwrap();
        assert_eq!(budget.payload_sizes[&9], 10);
    }
}
