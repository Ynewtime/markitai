//! Shared primitives for the legacy OLE2 binary formats (DOC, PPT):
//! checked little-endian integer readers and bounded compound-file stream
//! reading.

use crate::error::ConvertError;
use crate::package::limits;
use std::io::Read;

/// Little-endian `u16` at `off`; `None` when out of bounds.
pub(crate) fn get_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..)?.get(..2)?.try_into().ok()?))
}

/// Little-endian `u32` at `off`; `None` when out of bounds.
pub(crate) fn get_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..)?.get(..4)?.try_into().ok()?))
}

/// The UTF-16LE code units of `bytes`; a trailing odd byte is dropped.
pub(crate) fn utf16le_units(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|pair| u16::from_le_bytes(*pair))
}

/// Read a named stream from an OLE2 compound file. A missing stream is
/// `MissingPart`; the read is hard-capped at `MAX_ENTRY_BYTES` so a corrupt
/// sector chain cannot expand without bound.
pub(crate) fn read_ole_stream<R: Read + std::io::Seek>(
    ole: &mut cfb::CompoundFile<R>,
    name: &str,
) -> Result<Vec<u8>, ConvertError> {
    let mut stream =
        ole.open_stream(name).map_err(|_| ConvertError::MissingPart { part: name.to_string() })?;
    // markitai: a CFB stream bounds reads by its directory length. Check
    // that length before reading. CFB's direct read_to_end also bounds
    // its reservation by the physical capacity of the sector chain.
    if stream.len() > limits::MAX_ENTRY_BYTES {
        return Err(ConvertError::ResourceLimit {
            limit: "max_entry_bytes",
            detail: format!("{name} stream exceeds the read cap"),
        });
    }
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).map_err(|e| ConvertError::Malformed {
        part: Some(name.to_string()),
        detail: format!("unreadable stream: {e}"),
    })?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    // markitai: exercise mini streams, direct I/O, bad sizes and the read cap.
    #[test]
    fn bounded_streams_preserve_bytes_and_reject_false_lengths() {
        use std::io::{Cursor, Write};

        let mut file = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        let bytes: Vec<u8> = (0..70001).map(|i| (i % 251) as u8).collect();
        file.create_stream("Data").unwrap().write_all(&bytes).unwrap();
        file.create_stream("Small").unwrap().write_all(b"xyz").unwrap();
        let mut ole = file.into_inner().into_inner();
        let mut file = cfb::CompoundFile::open(Cursor::new(&ole)).unwrap();
        assert_eq!(read_ole_stream(&mut file, "Data").unwrap(), bytes);
        assert_eq!(read_ole_stream(&mut file, "Small").unwrap(), b"xyz");
        assert!(matches!(
            read_ole_stream(&mut file, "Absent"),
            Err(ConvertError::MissingPart { .. })
        ));

        // The first directory sector holds the root followed by "Data".
        let sector_size = 1usize << get_u16(&ole, 30).unwrap();
        let entry = (get_u32(&ole, 48).unwrap() as usize + 1) * sector_size + 128;
        assert_eq!(get_u32(&ole, entry + 120).unwrap(), bytes.len() as u32);
        let mut read_with_length = |len: u64| {
            ole[entry + 120..entry + 128].copy_from_slice(&len.to_le_bytes());
            let mut file = cfb::CompoundFile::open(Cursor::new(&ole)).unwrap();
            read_ole_stream(&mut file, "Data")
        };
        assert!(matches!(read_with_length(100_000), Err(ConvertError::Malformed { .. })));
        assert!(matches!(
            read_with_length(limits::MAX_ENTRY_BYTES + 1),
            Err(ConvertError::ResourceLimit { limit: "max_entry_bytes", .. })
        ));
    }

    #[test]
    fn integer_reads_reject_overflowing_offsets() {
        assert_eq!(get_u16(&[1, 2, 3, 4], usize::MAX), None);
        assert_eq!(get_u32(&[1, 2, 3, 4], usize::MAX), None);
    }
}
