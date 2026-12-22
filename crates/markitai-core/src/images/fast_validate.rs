//! Fast streaming validators for non-interlaced PNG and baseline JPEG when
//! decoded pixels will not be retained (`!retain_bytes`).
//!
//! Both validators verify complete framing and compressed/entropy bitstreams
//! (CRC32 + `zlib-rs` inflate + scanline filter bytes for PNG; full Huffman MCU
//! entropy scan + EXIF orientation for baseline JPEG) while avoiding full-frame
//! pixel allocation, row unfiltering, IDCT, upsampling, and YCbCr->RGB.
//!
//! Any unsupported feature (Adam7 interlace, APNG chunks, progressive JPEG,
//! unsupported sampling, CMYK, post-IDAT PNG eXIf) or anomaly returns `None` so
//! the caller falls back to `decode_pixels`, guaranteeing identical
//! accept/reject verdicts for every input.

use super::{MAX_DECODED, MAX_PIXELS};
use flate2::write::ZlibDecoder;
use image::metadata::Orientation;
use image::{ColorType, ImageFormat};
use std::io::Write;

pub(super) struct ValidatedRaster {
    pub width: u32,
    pub height: u32,
    pub color: ColorType,
    pub format: ImageFormat,
    pub orientation: Orientation,
}

/// Fast-validate a raster image without allocating a full decoded pixel buffer.
/// Returns `Some` only when the full compressed/entropy stream has been verified.
pub(super) fn validate_raster_fast(bytes: &[u8]) -> Option<ValidatedRaster> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        validate_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        validate_baseline_jpeg(bytes)
    } else {
        None
    }
}

struct PngScanlineSink {
    stride: u64,
    expected: u64,
    pos: u64,
}

impl Write for PngScanlineSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let len = buf.len() as u64;
        if self
            .pos
            .checked_add(len)
            .is_none_or(|end| end > self.expected)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PNG IDAT exceeds expected scanline size",
            ));
        }
        // Check only the filter byte at the start of every scanline (`pos % stride == 0`).
        let rem = self.pos % self.stride;
        let mut offset = if rem == 0 { 0 } else { self.stride - rem };
        while offset < len {
            if buf[offset as usize] > 4 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid PNG filter byte",
                ));
            }
            offset += self.stride;
        }
        self.pos += len;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn png_crc_ok(chunk_type_and_data: &[u8], expected_crc: u32) -> bool {
    crc32fast::hash(chunk_type_and_data) == expected_crc
}

fn validate_png(bytes: &[u8]) -> Option<ValidatedRaster> {
    if bytes.len() < 8 + 25 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut base_color = ColorType::Rgb8;
    let mut has_trns = false;
    let mut has_plte = false;
    let mut plte_entries = 0usize;
    let mut orientation = Orientation::NoTransforms;
    let mut saw_exif = false;
    let mut saw_ihdr = false;
    let mut saw_idat = false;
    let mut idat_closed = false;
    let mut saw_iend = false;
    let mut decoder: Option<ZlibDecoder<PngScanlineSink>> = None;
    let mut expected_raw = 0u64;

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos.checked_add(8)?;
        let data_end = data_start.checked_add(len)?;
        let crc_end = data_end.checked_add(4)?;
        if crc_end > bytes.len() {
            return None;
        }
        let data = &bytes[data_start..data_end];
        let crc = u32::from_be_bytes(bytes[data_end..crc_end].try_into().ok()?);

        if !saw_ihdr {
            if ctype != b"IHDR" || len != 13 || !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                return None;
            }
            width = u32::from_be_bytes(data[0..4].try_into().ok()?);
            height = u32::from_be_bytes(data[4..8].try_into().ok()?);
            bit_depth = data[8];
            color_type = data[9];
            let compression = data[10];
            let filter = data[11];
            let interlace = data[12];
            if width == 0
                || height == 0
                || compression != 0
                || filter != 0
                || interlace != 0
                || u64::from(width) * u64::from(height) > MAX_PIXELS
            {
                return None;
            }
            let (samples, color): (u64, ColorType) = match (color_type, bit_depth) {
                (0, 1 | 2 | 4 | 8) => (1, ColorType::L8),
                (0, 16) => (1, ColorType::L16),
                (2, 8) => (3, ColorType::Rgb8),
                (2, 16) => (3, ColorType::Rgb16),
                (3, 1 | 2 | 4 | 8) => (1, ColorType::Rgb8),
                (4, 8) => (2, ColorType::La8),
                (4, 16) => (2, ColorType::La16),
                (6, 8) => (4, ColorType::Rgba8),
                (6, 16) => (4, ColorType::Rgba16),
                _ => return None,
            };
            let decoded_bytes = u64::from(width)
                .checked_mul(u64::from(height))?
                .checked_mul(u64::from(color.bytes_per_pixel()))?;
            if decoded_bytes > MAX_DECODED {
                return None;
            }
            let row_bits = u64::from(width)
                .checked_mul(samples)?
                .checked_mul(u64::from(bit_depth))?;
            let row_bytes = row_bits.div_ceil(8);
            let stride = row_bytes.checked_add(1)?;
            expected_raw = u64::from(height).checked_mul(stride)?;
            base_color = color;
            decoder = Some(ZlibDecoder::new(PngScanlineSink {
                stride,
                expected: expected_raw,
                pos: 0,
            }));
            saw_ihdr = true;
        } else {
            match ctype {
                b"IHDR" => return None,
                b"PLTE" => {
                    if saw_idat || has_plte || len == 0 || len > 768 || !len.is_multiple_of(3) {
                        return None;
                    }
                    if !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                        return None;
                    }
                    has_plte = true;
                    plte_entries = len / 3;
                }
                b"tRNS" => {
                    // Validate tRNS ordering, CRC, and length per PNG spec so the
                    // derived color type and acceptance match the `png` crate.
                    if saw_idat || has_trns || !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                        return None;
                    }
                    let valid_len = match color_type {
                        0 => len == 2,
                        2 => len == 6,
                        3 => has_plte && len > 0 && len <= plte_entries,
                        _ => false,
                    };
                    if !valid_len {
                        return None;
                    }
                    has_trns = true;
                }
                b"eXIf" => {
                    // `image`'s PNG decoder reads `orientation()` before decoding
                    // frame 0, so only pre-IDAT `eXIf` with valid CRC can match
                    // without delegating to the full decoder.
                    if saw_idat || saw_exif || !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                        return None;
                    }
                    saw_exif = true;
                    if let Some(o) = parse_tiff_orientation(data) {
                        orientation = o;
                    }
                }
                // APNG chunks have strict framing rules in `png` (e.g. fcTL must
                // be 26 bytes, unexpected fdAT is fatal): delegate to full decoder.
                b"acTL" | b"fcTL" | b"fdAT" => return None,
                b"IDAT" => {
                    if idat_closed || !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                        return None;
                    }
                    if color_type == 3 && (!has_plte || plte_entries < (1usize << bit_depth)) {
                        // Conservative fallback for short palettes on indexed PNGs.
                        return None;
                    }
                    saw_idat = true;
                    let dec = decoder.as_mut()?;
                    if dec.write_all(data).is_err() {
                        return None;
                    }
                }
                b"IEND" => {
                    if len != 0 || !saw_idat || !png_crc_ok(&bytes[pos + 4..data_end], crc) {
                        return None;
                    }
                    saw_iend = true;
                    break;
                }
                other => {
                    if saw_idat {
                        idat_closed = true;
                    }
                    // Unknown critical chunk -> let the full decoder decide.
                    if other[0] & 0x20 == 0 {
                        return None;
                    }
                }
            }
        }
        pos = crc_end;
    }

    if !saw_iend {
        return None;
    }
    let sink = decoder?.finish().ok()?;
    if sink.pos != expected_raw {
        return None;
    }
    let final_color = match (color_type, has_trns) {
        (3, true) => ColorType::Rgba8,
        (0, true) if bit_depth <= 8 => ColorType::La8,
        (0, true) => ColorType::La16,
        (2, true) if bit_depth == 8 => ColorType::Rgba8,
        (2, true) => ColorType::Rgba16,
        _ => base_color,
    };
    let final_decoded = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(u64::from(final_color.bytes_per_pixel()))?;
    if final_decoded > MAX_DECODED {
        return None;
    }
    Some(ValidatedRaster {
        width,
        height,
        color: final_color,
        format: ImageFormat::Png,
        orientation,
    })
}

// ---------------------------------------------------------------------------
// Baseline JPEG (SOF0) streaming Huffman entropy validator
// ---------------------------------------------------------------------------

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;

struct HuffTable {
    /// Entry format: `(len << 8) | sym` when `len > 0 && len <= FAST_BITS`, else `0`.
    fast: [u16; FAST_SIZE],
    /// For codes longer than `FAST_BITS`: `(max_code_exclusive, val_offset)` per bit length 1..=16.
    max_code: [i32; 17],
    val_offset: [i32; 17],
    symbols: [u8; 256],
}

impl HuffTable {
    fn parse(counts: &[u8; 16], symbols: &[u8]) -> Option<Self> {
        let mut table = Self {
            fast: [0; FAST_SIZE],
            max_code: [-1; 17],
            val_offset: [0; 17],
            symbols: [0; 256],
        };
        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if total > 256 || symbols.len() < total {
            return None;
        }
        table.symbols[..total].copy_from_slice(&symbols[..total]);

        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for bits in 1..=16usize {
            let count = usize::from(counts[bits - 1]);
            if count > 0 {
                table.val_offset[bits] = (idx as i32) - (code as i32);
                for _ in 0..count {
                    // Reject oversubscribed tables including the forbidden all-ones
                    // prefix (`code >= 1 << bits`), matching `zune-jpeg`.
                    if code >= (1u32 << bits) {
                        return None;
                    }
                    let sym = table.symbols[idx];
                    if bits <= FAST_BITS as usize {
                        let shift = FAST_BITS as usize - bits;
                        let base = (code as usize) << shift;
                        let fill = 1usize << shift;
                        let entry = ((bits as u16) << 8) | u16::from(sym);
                        if base + fill > FAST_SIZE {
                            return None;
                        }
                        table.fast[base..base + fill].fill(entry);
                    }
                    code += 1;
                    idx += 1;
                }
                table.max_code[bits] = code as i32;
                // JPEG forbids using the all-ones code at any length; reject if
                // `code` reached `1 << bits` (matching `zune-jpeg`).
                if code >= (1u32 << bits) {
                    return None;
                }
            } else {
                table.max_code[bits] = -1;
            }
            code <<= 1;
        }
        Some(table)
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    /// Total bits currently shifted into `buf` (including zero-padding past
    /// marker/EOF so table peeks stay branch-free).
    bits: u32,
    /// Genuine entropy bits available in `buf`. Any symbol or coefficient that
    /// would consume past `real_bits` is rejected rather than inventing zeros.
    real_bits: u32,
    marker: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            real_bits: 0,
            marker: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        // Fast SWAR path: load up to 7 bytes at once whenever the next 8 bytes
        // contain no `0xFF` marker/stuffing byte (~97% of refills).
        if self.marker == 0 && self.bits <= 56 && self.pos + 8 <= self.data.len() {
            let word = u64::from_be_bytes(
                self.data[self.pos..self.pos + 8]
                    .try_into()
                    .expect("8 bytes"),
            );
            let inv = !word;
            let has_ff = inv.wrapping_sub(0x0101_0101_0101_0101) & !inv & 0x8080_8080_8080_8080;
            if has_ff == 0 {
                let bytes_needed = ((64 - self.bits) >> 3) as usize;
                let shift = (bytes_needed as u32) << 3;
                let mask = if shift == 64 {
                    !0u64
                } else {
                    !0u64 << (64 - shift)
                };
                self.buf |= (word & mask) >> self.bits;
                self.pos += bytes_needed;
                self.bits += shift;
                self.real_bits += shift;
                return;
            }
        }
        self.refill_slow();
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.bits <= 56 {
            if self.marker != 0 || self.pos >= self.data.len() {
                // Zero-extend lookup window only; never increase `real_bits`.
                self.bits += 8;
                continue;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b != 0xFF {
                self.buf |= u64::from(b) << (56 - self.bits);
                self.bits += 8;
                self.real_bits += 8;
            } else {
                // Skip fill 0xFF bytes.
                let mut m = 0xFFu8;
                while self.pos < self.data.len() {
                    let next = self.data[self.pos];
                    self.pos += 1;
                    if next != 0xFF {
                        m = next;
                        break;
                    }
                }
                if m == 0x00 {
                    self.buf |= 0xFFu64 << (56 - self.bits);
                    self.bits += 8;
                    self.real_bits += 8;
                } else {
                    self.marker = m;
                    self.bits += 8;
                }
            }
        }
    }

    /// Decode a Huffman symbol with at most one refill check, rejecting any
    /// symbol whose bit length exceeds genuine available entropy (`real_bits`).
    #[inline(always)]
    fn decode_huff_with_refill(&mut self, table: &HuffTable) -> Option<u8> {
        // Ensuring >= 27 bits guarantees both a <=16-bit code and up to 11 extra
        // value bits are already present when real entropy remains.
        if self.bits < 27 {
            self.refill();
        }
        let peek = (self.buf >> (64 - FAST_BITS)) as usize;
        let entry = table.fast[peek];
        if entry != 0 {
            let len = u32::from(entry >> 8);
            if len > self.real_bits {
                return None;
            }
            self.buf <<= len;
            self.bits -= len;
            self.real_bits -= len;
            return Some((entry & 0xFF) as u8);
        }
        self.decode_huff_slow(table)
    }

    #[cold]
    fn decode_huff_slow(&mut self, table: &HuffTable) -> Option<u8> {
        let top16 = (self.buf >> 48) as u32;
        for bits in (FAST_BITS as usize + 1)..=16 {
            let code = (top16 >> (16 - bits)) as i32;
            if code < table.max_code[bits] {
                let len = bits as u32;
                if len > self.real_bits {
                    return None;
                }
                let idx = (code + table.val_offset[bits]) as usize;
                let sym = *table.symbols.get(idx)?;
                self.buf <<= len;
                self.bits -= len;
                self.real_bits -= len;
                return Some(sym);
            }
        }
        None
    }

    #[inline(always)]
    fn skip_bits_fast(&mut self, n: u32) -> bool {
        if n > self.real_bits {
            return false;
        }
        self.buf <<= n;
        self.bits -= n;
        self.real_bits -= n;
        true
    }

    fn consume_restart(&mut self, expected_rst: u8) -> bool {
        // Only partial-byte pad bits (< 8) may remain before a restart marker.
        if self.real_bits >= 8 {
            return false;
        }
        if self.marker == 0 {
            if self.pos >= self.data.len() || self.data[self.pos] != 0xFF {
                return false;
            }
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                return false;
            }
            let m = self.data[self.pos];
            self.pos += 1;
            if m == 0x00 {
                return false;
            }
            self.marker = m;
        }
        if self.marker != expected_rst {
            return false;
        }
        self.marker = 0;
        self.buf = 0;
        self.bits = 0;
        self.real_bits = 0;
        true
    }
}

fn parse_exif_orientation(payload: &[u8]) -> Option<Orientation> {
    if !payload.starts_with(b"Exif\0\0") {
        return None;
    }
    parse_tiff_orientation(&payload[6..])
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<Orientation> {
    // Delegate directly to `image`'s own EXIF chunk parser when available,
    // matching its bounds checks and invalid-tag rejection identically.
    if let Some(orientation) = Orientation::from_exif_chunk(tiff) {
        return Some(orientation);
    }
    // `from_exif_chunk` returns `None` when tag 0x0112 is absent or invalid.
    None
}

#[derive(Clone, Copy)]
struct SofComponent {
    id: u8,
    h: u8,
    v: u8,
    qt: u8,
}

fn validate_baseline_jpeg(bytes: &[u8]) -> Option<ValidatedRaster> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut num_comp = 0usize;
    let mut comps = [SofComponent {
        id: 0,
        h: 0,
        v: 0,
        qt: 0,
    }; 4];
    let mut saw_sof0 = false;
    let mut has_dqt = [false; 4];
    let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut restart_interval: u16 = 0;
    let mut orientation = Orientation::NoTransforms;
    let mut saw_exif = false;

    loop {
        if pos >= bytes.len() || bytes[pos] != 0xFF {
            return None;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xD9 {
            // EOI before SOS -> invalid/empty.
            return None;
        }
        if pos + 2 > bytes.len() {
            return None;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        if seg_len < 2 || pos.checked_add(seg_len).is_none_or(|end| end > bytes.len()) {
            return None;
        }
        let payload = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            // SOF0: Baseline DCT (8-bit Huffman)
            0xC0 => {
                if saw_sof0 || payload.len() < 6 {
                    return None;
                }
                let precision = payload[0];
                if precision != 8 {
                    return None;
                }
                height = u32::from(u16::from_be_bytes([payload[1], payload[2]]));
                width = u32::from(u16::from_be_bytes([payload[3], payload[4]]));
                num_comp = usize::from(payload[5]);
                if width == 0
                    || height == 0
                    || !matches!(num_comp, 1 | 3)
                    || payload.len() != 6 + num_comp * 3
                    || u64::from(width) * u64::from(height) > MAX_PIXELS
                {
                    return None;
                }
                let color_bpp = if num_comp == 1 { 1u64 } else { 3u64 };
                if u64::from(width) * u64::from(height) * color_bpp > MAX_DECODED {
                    return None;
                }
                for i in 0..num_comp {
                    let id = payload[6 + i * 3];
                    let hv = payload[7 + i * 3];
                    let qt = payload[8 + i * 3];
                    let h = hv >> 4;
                    let v = hv & 0x0F;
                    // Reject duplicate component IDs and sampling factors not
                    // supported by `zune-jpeg` (which rejects e.g. h=3/v=3).
                    if comps[..i].iter().any(|c| c.id == id)
                        || !matches!(h, 1 | 2 | 4)
                        || !matches!(v, 1 | 2 | 4)
                        || qt >= 4
                    {
                        return None;
                    }
                    comps[i] = SofComponent { id, h, v, qt };
                }
                // For 3-component images, fast-path only standard chroma
                // subsampling (chroma 1x1, luma 1x1/2x1/1x2/2x2/4x1/4x2) that
                // `zune-jpeg` unconditionally supports; delegate unusual ratios.
                if num_comp == 3
                    && (comps[1].h != 1
                        || comps[1].v != 1
                        || comps[2].h != 1
                        || comps[2].v != 1
                        || usize::from(comps[0].h) * usize::from(comps[0].v) > 8)
                {
                    return None;
                }
                saw_sof0 = true;
            }
            // Any other SOF (progressive SOF2, extended, lossless, arithmetic) -> fallback.
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return None,
            // DHT: Define Huffman Table(s)
            0xC4 => {
                let mut off = 0usize;
                while off < payload.len() {
                    if off + 17 > payload.len() {
                        return None;
                    }
                    let tc_th = payload[off];
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if tc > 1 || th >= 4 {
                        return None;
                    }
                    let counts: [u8; 16] = payload[off + 1..off + 17].try_into().ok()?;
                    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    off += 17;
                    if off + total > payload.len() {
                        return None;
                    }
                    let table = HuffTable::parse(&counts, &payload[off..off + total])?;
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                    off += total;
                }
            }
            // DQT: Define Quantization Table(s)
            0xDB => {
                let mut off = 0usize;
                while off < payload.len() {
                    let pq_tq = payload[off];
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F);
                    if pq > 1 || tq >= 4 {
                        return None;
                    }
                    let table_bytes = if pq == 0 { 64 } else { 128 };
                    off += 1 + table_bytes;
                    if off > payload.len() {
                        return None;
                    }
                    has_dqt[tq] = true;
                }
            }
            // DRI: Define Restart Interval
            0xDD => {
                if payload.len() != 2 {
                    return None;
                }
                restart_interval = u16::from_be_bytes([payload[0], payload[1]]);
            }
            // APP1: EXIF orientation
            0xE1 => {
                if !saw_exif && payload.starts_with(b"Exif\0\0") {
                    saw_exif = true;
                    if let Some(o) = parse_exif_orientation(payload) {
                        orientation = o;
                    }
                }
            }
            // SOS: Start of Scan -> validate the full Huffman MCU bitstream
            0xDA => {
                if !saw_sof0 || payload.is_empty() {
                    return None;
                }
                let ns = usize::from(payload[0]);
                // Require single full scan covering every frame component once.
                if ns != num_comp || payload.len() != 1 + ns * 2 + 3 {
                    return None;
                }
                let ss = payload[1 + ns * 2];
                let se = payload[2 + ns * 2];
                let ah_al = payload[3 + ns * 2];
                if ss != 0 || se != 63 || ah_al != 0 {
                    return None;
                }
                let mut max_h = 1u32;
                let mut max_v = 1u32;
                for c in comps.iter().take(num_comp) {
                    if !has_dqt[usize::from(c.qt)] {
                        return None;
                    }
                    max_h = max_h.max(u32::from(c.h));
                    max_v = max_v.max(u32::from(c.v));
                }

                // Map each scan component uniquely to its SOF component.
                let mut seen_sof = [false; 4];
                let mut scan_blocks: [(usize, usize, usize); 4] = [(0, 0, 0); 4];
                let mut total_blocks_per_mcu = 0usize;
                for i in 0..ns {
                    let cid = payload[1 + i * 2];
                    let td_ta = payload[2 + i * 2];
                    let td = usize::from(td_ta >> 4);
                    let ta = usize::from(td_ta & 0x0F);
                    if td >= 4 || ta >= 4 || dc_tables[td].is_none() || ac_tables[ta].is_none() {
                        return None;
                    }
                    let sof_idx = comps.iter().take(num_comp).position(|c| c.id == cid)?;
                    if seen_sof[sof_idx] {
                        return None;
                    }
                    seen_sof[sof_idx] = true;
                    let comp = comps[sof_idx];
                    let blocks = if ns == 1 {
                        1usize
                    } else {
                        usize::from(comp.h) * usize::from(comp.v)
                    };
                    total_blocks_per_mcu += blocks;
                    scan_blocks[i] = (blocks, td, ta);
                }
                if total_blocks_per_mcu == 0 || total_blocks_per_mcu > 10 {
                    return None;
                }

                // Non-interleaved (1-component) scan always uses 8x8 MCUs
                // regardless of the component's SOF sampling factors.
                let (mcu_w, mcu_h) = if ns == 1 {
                    (8u32, 8u32)
                } else {
                    (8 * max_h, 8 * max_v)
                };
                let mcu_cols = width.div_ceil(mcu_w) as usize;
                let mcu_rows = height.div_ceil(mcu_h) as usize;
                let total_mcus = mcu_cols.checked_mul(mcu_rows)?;

                let mut reader = BitReader::new(bytes, pos);
                let ri = usize::from(restart_interval);
                let mut mcu_until_rst = ri;
                let mut rst_num = 0u8;

                for mcu in 0..total_mcus {
                    for &(blocks, td, ta) in scan_blocks.iter().take(ns) {
                        let dc = dc_tables[td].as_ref()?;
                        let ac = ac_tables[ta].as_ref()?;
                        for _ in 0..blocks {
                            let dc_cat = reader.decode_huff_with_refill(dc)?;
                            if dc_cat > 11 || !reader.skip_bits_fast(u32::from(dc_cat)) {
                                return None;
                            }

                            let mut k = 1u32;
                            while k < 64 {
                                let rs = reader.decode_huff_with_refill(ac)?;
                                if rs == 0 {
                                    break;
                                }
                                let run = u32::from(rs >> 4);
                                let size = u32::from(rs & 0x0F);
                                if size > 10 || (size == 0 && rs != 0xF0) {
                                    return None;
                                }
                                k += run + 1;
                                if k > 64 || !reader.skip_bits_fast(size) {
                                    return None;
                                }
                            }
                        }
                    }
                    if ri > 0 {
                        mcu_until_rst -= 1;
                        if mcu_until_rst == 0 && mcu + 1 < total_mcus {
                            if !reader.consume_restart(0xD0 + (rst_num & 7)) {
                                return None;
                            }
                            rst_num = rst_num.wrapping_add(1);
                            mcu_until_rst = ri;
                        }
                    }
                }
                // After all MCUs finish, at most 7 pad bits may remain in the
                // final entropy byte, and the immediately following marker must
                // be EOI (`FF D9`) — linear O(n) scan with no quadratic fallback.
                if reader.real_bits >= 8 {
                    return None;
                }
                if reader.marker == 0xD9 {
                    // EOI was already consumed by refill while reading final byte.
                } else if reader.marker != 0 {
                    return None;
                } else {
                    let mut p = reader.pos;
                    if p >= bytes.len() || bytes[p] != 0xFF {
                        return None;
                    }
                    while p < bytes.len() && bytes[p] == 0xFF {
                        p += 1;
                    }
                    if p >= bytes.len() || bytes[p] != 0xD9 {
                        return None;
                    }
                }
                return Some(ValidatedRaster {
                    width,
                    height,
                    color: if num_comp == 1 {
                        ColorType::L8
                    } else {
                        ColorType::Rgb8
                    },
                    format: ImageFormat::Jpeg,
                    orientation,
                });
            }
            // APPn / COM / DAC / DNL / etc.
            0xE0 | 0xE2..=0xEF | 0xFE => {}
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgb, RgbImage};
    use std::io::Cursor;

    #[test]
    fn fast_png_validator_accepts_valid_and_rejects_corrupt_idat() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(120, 80, |x, y| {
            Rgb([
                (x * 3 % 255) as u8,
                (y * 5 % 255) as u8,
                ((x + y) % 255) as u8,
            ])
        }));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let valid = validate_raster_fast(&png).expect("valid PNG");
        assert_eq!((valid.width, valid.height), (120, 80));
        assert_eq!(valid.color, ColorType::Rgb8);
        assert_eq!(valid.format, ImageFormat::Png);

        // Truncated PNG must not fast-accept.
        assert!(validate_raster_fast(&png[..png.len() / 2]).is_none());

        // Corrupt IDAT with valid chunk CRCs must not fast-accept.
        use base64::Engine;
        let corrupt = base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAGQAAABkCAIAAAD/gAIDAAAAGElEQVRpbnZhbGlkIGNvbXByZXNzZWQgYnl0ZXO7e6kUAAAAAElFTkSuQmCC")
            .unwrap();
        assert!(validate_raster_fast(&corrupt).is_none());
    }

    #[test]
    fn fast_png_validator_delegates_apng_fctl_and_bad_trns() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(8, 8, |_, _| Rgb([1, 2, 3])));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        // Inject a malformed 1-byte fcTL chunk before IDAT (chunk starts at offset 33).
        let mut bad_fctl = Vec::new();
        bad_fctl.extend_from_slice(&png[..33]);
        bad_fctl.extend_from_slice(&1u32.to_be_bytes());
        let chunk = b"fcTL\x00";
        bad_fctl.extend_from_slice(chunk);
        bad_fctl.extend_from_slice(&crc32fast::hash(chunk).to_be_bytes());
        bad_fctl.extend_from_slice(&png[33..]);
        assert!(validate_raster_fast(&bad_fctl).is_none());
    }

    #[test]
    fn fast_jpeg_validator_accepts_baseline_and_rejects_malformed() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(160, 100, |x, y| {
            Rgb([(x % 255) as u8, (y % 255) as u8, ((x ^ y) % 255) as u8])
        }));
        let mut jpg = Vec::new();
        img.write_to(&mut Cursor::new(&mut jpg), ImageFormat::Jpeg)
            .unwrap();
        let valid = validate_raster_fast(&jpg).expect("valid baseline JPEG");
        assert_eq!((valid.width, valid.height), (160, 100));
        assert_eq!(valid.color, ColorType::Rgb8);
        assert_eq!(valid.format, ImageFormat::Jpeg);
        assert_eq!(valid.orientation, Orientation::NoTransforms);

        // Truncated JPEG must not fast-accept.
        assert!(validate_raster_fast(&jpg[..jpg.len() / 2]).is_none());

        // Oversubscribed Huffman table (two 1-bit codes -> all-ones used) must be rejected.
        let mut counts = [0u8; 16];
        counts[0] = 2;
        assert!(HuffTable::parse(&counts, &[0, 1]).is_none());

        // Immediate EOI right after SOS with 0 entropy bytes must never invent zero bits.
        let mut empty_scan = vec![0xFF, 0xD8];
        // DQT table 0 (64 bytes)
        empty_scan.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        empty_scan.extend_from_slice(&[1u8; 64]);
        // SOF0 8x8 1-component
        empty_scan.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // DHT DC 0: 1-bit code 0 -> sym 0
        empty_scan.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        // DHT AC 0: 1-bit code 0 -> sym 0 (EOB)
        empty_scan.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        // SOS followed immediately by EOI (0 entropy bytes)
        empty_scan.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0, 0xFF, 0xD9]);
        assert!(validate_raster_fast(&empty_scan).is_none());
    }
}
