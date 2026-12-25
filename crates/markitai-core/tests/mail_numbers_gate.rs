//! Tier 1 In-Repo Synthetic CI Gate for Email (`.eml` / `.msg`) and Apple
//! `.numbers` conversion quality, security boundaries, and linear scaling.
//!
//! All fixtures are generated 100% programmatically in Rust (zero third-party
//! copyrighted payloads, zero personal paths/emails — `*.example` only).
//! Deterministic fixture payloads are locked by SHA-256 digests so silent test
//! generator drift is caught immediately.

use crate::fixture_io::{
    SCALING_ABBA_PAIRS, assert_linear_cpu_ratios, calibrate_scaling_batch_iters, measure_thread_cpu,
};
use base64::Engine as _;
use iwork::pb::{Field, Message, Value};
use iwork::table::CellValue;
use markitai_core::formats;
use markitai_core::{Document, Error};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

// Minimal valid 1x1 PNG (67 bytes, synthetic).
const TINY_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0,
    0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99, 0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
];

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn utf16(value: &str) -> Vec<u8> {
    value.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

fn property_stream(header: usize, entries: &[(u32, u64)]) -> Vec<u8> {
    let mut bytes = vec![0u8; header];
    for &(tag, value) in entries {
        bytes.extend_from_slice(&tag.to_le_bytes());
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn build_cfb(streams: Vec<(String, Vec<u8>)>) -> Vec<u8> {
    let mut compound = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    let mut storages = BTreeSet::new();
    for (path, _) in &streams {
        let mut cur = String::new();
        let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        for dir in &parts[..parts.len().saturating_sub(1)] {
            cur.push('/');
            cur.push_str(dir);
            if storages.insert(cur.clone()) {
                compound.create_storage(&cur).unwrap();
            }
        }
    }
    for (path, data) in streams {
        compound
            .create_stream(&path)
            .unwrap()
            .write_all(&data)
            .unwrap();
    }
    // Pin all storage timestamps to UNIX_EPOCH so generated CFB payloads are
    // 100% bit-for-bit deterministic for SHA-256 fixture hash locks.
    let epoch = std::time::SystemTime::UNIX_EPOCH;
    let _ = compound.set_created_time("/", epoch);
    let _ = compound.set_modified_time("/", epoch);
    for dir in &storages {
        let _ = compound.set_created_time(dir, epoch);
        let _ = compound.set_modified_time(dir, epoch);
    }
    compound.into_inner().into_inner()
}

fn attach_by_value(
    prefix: &str,
    index: usize,
    filename: &str,
    cid: Option<&str>,
    inline: bool,
    bytes: &[u8],
) -> Vec<(String, Vec<u8>)> {
    let storage = format!("{prefix}/__attach_version1.0_#{index:08X}");
    let mut props = vec![(0x37050003, 1u64)];
    if inline {
        props.push((0x7ffe000b, 1));
        props.push((0x37140003, 4));
    }
    let mut out = vec![
        (
            format!("{storage}/__properties_version1.0"),
            property_stream(8, &props),
        ),
        (format!("{storage}/__substg1.0_3707001F"), utf16(filename)),
        (format!("{storage}/__substg1.0_37010102"), bytes.to_vec()),
    ];
    if let Some(cid) = cid {
        out.push((format!("{storage}/__substg1.0_3712001F"), utf16(cid)));
    }
    out
}

fn pack_mela(raw: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&((raw.len() + 12) as u32).to_le_bytes());
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    buf.extend_from_slice(b"MELA");
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(raw);
    buf
}

fn oxrtfcp_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

fn pack_lzfu_literals(raw: &[u8]) -> Vec<u8> {
    let mut payload = Vec::new();
    for chunk in raw.chunks(8) {
        payload.push(0u8);
        payload.extend_from_slice(chunk);
    }
    let crc = oxrtfcp_crc32(&payload);
    let mut buf = Vec::new();
    buf.extend_from_slice(&((payload.len() + 12) as u32).to_le_bytes());
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    buf.extend_from_slice(b"LZFu");
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&payload);
    buf
}

fn extract_temp_file(ext: &str, bytes: &[u8]) -> markitai_core::Result<Document> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("fixture.{ext}"));
    std::fs::write(&path, bytes).unwrap();
    formats::extract(&path)
}

fn deterministic_zip_options() -> zip::write::SimpleFileOptions {
    zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .last_modified_time(zip::DateTime::default_for_write())
        .system(zip::System::Unix)
}

fn deterministic_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let opts = deterministic_zip_options();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for &(name, data) in entries {
        writer.start_file(name, opts).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

// ============================================================================
// 1. EML Synthetic Gate
// ============================================================================

fn fixture_eml_comprehensive() -> Vec<u8> {
    let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let subject_b64 = b64("季度发布清单 🚀".as_bytes());
    let from_b64 = b64("林知夏".as_bytes());
    let html_body = concat!(
        "<html><body>",
        "<h2>Release Readiness</h2>",
        "<p>Verify <strong>zero regressions</strong> and ",
        "<a href=\"https://status.example/release\">release dashboard</a>.</p>",
        "<p>Inline logo: <img alt=\"BrandLogo\" src=\"CID:%3Clogo%40brand.example%3E\"></p>",
        "<p>Missing ref: <img alt=\"MissingPic\" src=\"cid:absent@brand.example\"></p>",
        "</body></html>"
    );

    format!(
        "MIME-Version: 1.0\r\n\
From: =?UTF-8?B?{from_b64}?= <lin@team.example>\r\n\
To: Engineering <eng@team.example>\r\n\
Cc: Security <sec@team.example>\r\n\
Date: Mon, 06 Jan 2025 09:30:00 +0000\r\n\
Subject: =?UTF-8?B?{subject_b64}?=\r\n\
Content-Type: multipart/mixed; boundary=\"mix-outer\"\r\n\
\r\n\
--mix-outer\r\n\
Content-Type: multipart/alternative; boundary=\"alt-body\"\r\n\
\r\n\
--alt-body\r\n\
Content-Type: text/plain; charset=utf-8\r\n\
\r\n\
Plain text fallback stub.\r\n\
--alt-body\r\n\
Content-Type: multipart/related; boundary=\"rel-html\"\r\n\
\r\n\
--rel-html\r\n\
Content-Type: text/html; charset=utf-8\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--rel-html\r\n\
Content-Type: image/png\r\n\
Content-ID: <Logo@brand.example>\r\n\
Content-Disposition: inline; filename=\"brand-logo.png\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--rel-html--\r\n\
--alt-body--\r\n\
--mix-outer\r\n\
Content-Type: text/csv; charset=utf-8\r\n\
Content-Disposition: attachment; filename*=utf-8''%E6%8A%A5%E5%91%8A_2025.csv\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--mix-outer\r\n\
Content-Type: text/plain\r\n\
Content-Disposition: attachment; filename=\"../../../etc/shadow-demo.txt\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--mix-outer\r\n\
Content-Type: text/plain\r\n\
Content-Disposition: attachment; filename*=utf-8''..%5C..%5CWindows%5Cwin-note.txt\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--mix-outer\r\n\
Content-Type: text/plain\r\n\
Content-Disposition: attachment; filename=\"../../../\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--mix-outer\r\n\
Content-Type: text/plain\r\n\
Content-Disposition: attachment; filename=\"report [v1](evil)\x07.txt\"\r\n\
Content-Transfer-Encoding: base64\r\n\
\r\n\
{}\r\n\
--mix-outer--\r\n",
        b64(html_body.as_bytes()),
        b64(TINY_PNG),
        b64(b"metric,value\np50,1.2\n"),
        b64(b"posix-traversal-payload"),
        b64(b"win-traversal-payload"),
        b64(b"dotdot-only-payload"),
        b64(b"link-break-payload"),
    )
    .into_bytes()
}

const EML_COMPREHENSIVE_SHA256: &str =
    "4c0565b8dece69c340af00c99b734af4d586541e3fcb2fdfe03dda8612b834cd";

#[test]
fn gate_eml_multipart_html_cid_rfc2047_rfc2231_and_label_sanitization() {
    let bytes = fixture_eml_comprehensive();
    assert_eq!(sha256_hex(&bytes), EML_COMPREHENSIVE_SHA256);

    let doc = extract_temp_file("eml", &bytes).unwrap();
    let md = &doc.markdown;

    // Headers & RFC 2047 UTF-8 decoding
    assert!(
        md.contains("**From:** 林知夏 \\<lin@team.example\\>"),
        "{md}"
    );
    assert!(
        md.contains("**To:** Engineering \\<eng@team.example\\>"),
        "{md}"
    );
    assert!(
        md.contains("**Cc:** Security \\<sec@team.example\\>"),
        "{md}"
    );
    assert!(md.contains("**Subject:** 季度发布清单 🚀"), "{md}");

    // HTML wins over plain stub in multipart/alternative
    assert!(md.contains("## Release Readiness"), "{md}");
    assert!(md.contains("**zero regressions**"), "{md}");
    assert!(
        md.contains("[release dashboard](https://status.example/release)"),
        "{md}"
    );
    assert!(!md.contains("Plain text fallback stub."), "{md}");

    // CID binding + unresolved CID warning
    assert!(md.contains("![BrandLogo](.markitai/assets/email-"), "{md}");
    assert!(
        md.contains("![MissingPic](cid:absent@brand.example)"),
        "{md}"
    );
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("absent@brand.example")),
        "{:?}",
        doc.warnings
    );

    // RFC 2231 Unicode filename + strict path-traversal & link-breaking label sanitization
    assert!(
        md.contains("[报告_2025.csv](.markitai/assets/email-"),
        "{md}"
    );
    assert!(
        md.contains("[shadow-demo.txt](.markitai/assets/email-"),
        "{md}"
    );
    assert!(
        md.contains("[win-note.txt](.markitai/assets/email-"),
        "{md}"
    );
    assert!(
        md.contains("[attachment_4](.markitai/assets/email-"),
        "{md}"
    );
    assert!(md.contains("[report _v1__evil_ .txt]("), "{md}");
    assert!(!md.contains("../"), "{md}");
    assert!(!md.contains("..\\"), "{md}");
    assert!(!md.contains('\x07'), "{md}");
    assert!(
        doc.assets
            .iter()
            .all(|a| !a.name.contains(['/', '\\']) && !a.name.contains("..")),
        "{:?}",
        doc.assets.iter().map(|a| &a.name).collect::<Vec<_>>()
    );
}

// ============================================================================
// 2. MSG Synthetic CFB Gate
// ============================================================================

fn fixture_msg_html_over_plain_cc_cid() -> Vec<u8> {
    let html = concat!(
        "<html><body>",
        "<h2>Architecture Sync</h2>",
        "<p>Please review the <strong>latency budget</strong> and ",
        "<a href=\"https://docs.example/spec\">RFC-42</a>.</p>",
        "<p>Inline: <img alt=\"BrandLogo\" src=\"cid:logo@corp.example\"></p>",
        "<p>Missing: <img alt=\"Unbound\" src=\"cid:missing@corp.example\"></p>",
        "</body></html>"
    );
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(
                32,
                &[(0x00390040, 133_485_408_000_000_000), (0x3fde0003, 65001)],
            ),
        ),
        (
            "/__substg1.0_0037001F".into(),
            utf16("Q1 Architecture Review"),
        ),
        ("/__substg1.0_0C1A001F".into(), utf16("Alice Chen")),
        ("/__substg1.0_0C1F001F".into(), utf16("alice@corp.example")),
        (
            "/__substg1.0_0E04001F".into(),
            utf16("Bob Diaz <bob@corp.example>"),
        ),
        (
            "/__substg1.0_0E03001F".into(),
            utf16("Carol Park <carol@corp.example>"),
        ),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Plain fallback stub only."),
        ),
        ("/__substg1.0_10130102".into(), html.as_bytes().to_vec()),
    ];
    streams.extend(attach_by_value(
        "",
        0,
        "brand-logo.png",
        Some("<logo@corp.example>"),
        true,
        TINY_PNG,
    ));
    streams.extend(attach_by_value(
        "",
        1,
        "../../etc/passwd-report.txt",
        None,
        false,
        b"safe-posix",
    ));
    streams.extend(attach_by_value(
        "",
        2,
        "..\\..\\Windows\\win-report.txt",
        None,
        false,
        b"safe-win",
    ));
    streams.extend(attach_by_value(
        "",
        3,
        "../../../",
        None,
        false,
        b"safe-empty-leaf",
    ));
    streams.extend(attach_by_value(
        "",
        4,
        "notes [draft]\r\n\x07.txt",
        None,
        false,
        b"safe-brackets",
    ));
    build_cfb(streams)
}

fn fixture_msg_lzfu_fromhtml1_over_plain_cid() -> Vec<u8> {
    let encap_rtf = br"{\rtf1\ansi\ansicpg1252\fromhtml1{\fonttbl{\f0 Arial;}}{\*\htmltag19 <html><body>}{\*\htmltag64 <p>}Revenue {\*\htmltag148 <b>}Forecast{\*\htmltag156 </b>} \u-10179?\u-8704?\htmlrtf HIDDEN_SHADOW_NOISE\htmlrtf0 {\*\htmltag84 <img alt='SalesChart' src='cid:chart@corp.example'>}{\*\htmltag72 </p>}{\*\htmltag27 </body></html>}}";
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 1252)]),
        ),
        ("/__substg1.0_0037001F".into(), utf16("RTF FromHTML1 CID")),
        ("/__substg1.0_0C1F001F".into(), utf16("bi@corp.example")),
        ("/__substg1.0_0E04001F".into(), utf16("exec@corp.example")),
        ("/__substg1.0_1000001F".into(), utf16("Plain stub ignored.")),
        (
            "/__substg1.0_10090102".into(),
            pack_lzfu_literals(encap_rtf),
        ),
    ];
    streams.extend(attach_by_value(
        "",
        0,
        "sales-chart.png",
        Some("<chart@corp.example>"),
        true,
        TINY_PNG,
    ));
    build_cfb(streams)
}

fn fixture_msg_embedded_forwarded_chain(levels: usize) -> Vec<u8> {
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_0037001F".into(),
            utf16("Fwd: Incident Thread"),
        ),
        ("/__substg1.0_0C1F001F".into(), utf16("oncall@ops.example")),
        ("/__substg1.0_0E04001F".into(), utf16("sre@ops.example")),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Escalating original alert chain."),
        ),
    ];

    let mut prefix = String::new();
    for level in 1..=levels {
        let attach_dir = format!("{prefix}/__attach_version1.0_#00000000");
        let emb_dir = format!("{attach_dir}/__substg1.0_3701000D");
        streams.push((
            format!("{attach_dir}/__properties_version1.0"),
            property_stream(8, &[(0x37050003, 5)]),
        ));
        let label = if level == 1 {
            "../../etc/Alert Level 1".to_owned()
        } else {
            format!("Alert Level {level}")
        };
        streams.push((format!("{attach_dir}/__substg1.0_3001001F"), utf16(&label)));
        streams.push((
            format!("{emb_dir}/__properties_version1.0"),
            property_stream(24, &[(0x3fde0003, 65001)]),
        ));
        streams.push((
            format!("{emb_dir}/__substg1.0_0037001F"),
            utf16(&format!("Alert Subject {level}")),
        ));
        streams.push((
            format!("{emb_dir}/__substg1.0_0C1F001F"),
            utf16(&format!("monitor-{level}@ops.example")),
        ));
        if level == 1 {
            streams.push((
                format!("{emb_dir}/__substg1.0_10130102"),
                b"<p>Nested HTML with <img alt=\"InnerGraph\" src=\"cid:inner@ops.example\"></p>"
                    .to_vec(),
            ));
            streams.extend(attach_by_value(
                &emb_dir,
                1,
                "inner-graph.png",
                Some("<inner@ops.example>"),
                true,
                TINY_PNG,
            ));
        } else {
            streams.push((
                format!("{emb_dir}/__substg1.0_1000001F"),
                utf16(&format!("Nested Body Depth {level}")),
            ));
        }
        prefix = emb_dir;
    }

    build_cfb(streams)
}

const MSG_HTML_CC_CID_SHA256: &str =
    "7aede098e05d8b1fe7eae27c11bdac4c61f53916662fa2c2d3015676a10449f0";
const MSG_LZFU_FROMHTML1_SHA256: &str =
    "4bf8cdf7e784751538689cd6d6f684dbbc3379874b27f819bf0d4ab67e862b0e";
const MSG_EMBEDDED_CHAIN_SHA256: &str =
    "3ea5746d86dfe113785a87c145feb47054d3f1a2e5d035a23d17df479286e678";

#[test]
fn gate_msg_html_precedence_cc_lzfu_cid_embedded_and_corrupt_rejection() {
    // 1. HTML-over-plain precedence + Cc header + CID binding + traversal sanitization
    let bytes = fixture_msg_html_over_plain_cc_cid();
    assert_eq!(sha256_hex(&bytes), MSG_HTML_CC_CID_SHA256);
    let doc = extract_temp_file("msg", &bytes).unwrap();
    let md = &doc.markdown;
    assert!(
        md.contains("**From:** Alice Chen \\<alice@corp.example\\>"),
        "{md}"
    );
    assert!(
        md.contains("**To:** Bob Diaz \\<bob@corp.example\\>"),
        "{md}"
    );
    assert!(
        md.contains("**Cc:** Carol Park \\<carol@corp.example\\>"),
        "{md}"
    );
    assert!(md.contains("## Architecture Sync"), "{md}");
    assert!(md.contains("**latency budget**"), "{md}");
    assert!(md.contains("[RFC-42](https://docs.example/spec)"), "{md}");
    assert!(!md.contains("Plain fallback stub only."), "{md}");
    assert!(
        md.contains("![BrandLogo](.markitai/assets/msg-1-brand-logo.png)"),
        "{md}"
    );
    assert!(!md.contains("[brand-logo.png]("), "{md}");
    assert!(md.contains("![Unbound](cid:missing@corp.example)"), "{md}");
    assert!(
        md.contains("[passwd-report.txt](.markitai/assets/msg-2-passwd-report.txt)"),
        "{md}"
    );
    assert!(
        md.contains("[win-report.txt](.markitai/assets/msg-3-win-report.txt)"),
        "{md}"
    );
    assert!(
        md.contains("[Attachment 4](.markitai/assets/msg-4-"),
        "{md}"
    );
    assert!(
        md.contains("[notes \\[draft\\] .txt](") || md.contains("[notes \\[draft\\].txt]("),
        "{md}"
    );
    assert!(!md.contains("../"), "{md}");
    assert!(!md.contains("..\\"), "{md}");
    assert!(!md.contains('\x07'), "{md}");

    // 2. Empty/script-only HTML falls back cleanly to plain PidTagBody
    let fallback_msg = build_cfb(vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Fallback plain body."),
        ),
        (
            "/__substg1.0_10130102".into(),
            b"<script>noop()</script><style>div{}</style>".to_vec(),
        ),
    ]);
    let fallback_doc = extract_temp_file("msg", &fallback_msg).unwrap();
    assert!(fallback_doc.markdown.contains("Fallback plain body."));

    // 3. LZFu \fromhtml1 outranks plain stub and binds CID, suppressing \htmlrtf noise
    let lzfu_bytes = fixture_msg_lzfu_fromhtml1_over_plain_cid();
    assert_eq!(sha256_hex(&lzfu_bytes), MSG_LZFU_FROMHTML1_SHA256);
    let lzfu_doc = extract_temp_file("msg", &lzfu_bytes).unwrap();
    assert!(
        lzfu_doc.markdown.contains("Revenue **Forecast** 😀"),
        "{}",
        lzfu_doc.markdown
    );
    assert!(
        lzfu_doc
            .markdown
            .contains("![SalesChart](.markitai/assets/msg-1-sales-chart.png)"),
        "{}",
        lzfu_doc.markdown
    );
    assert!(!lzfu_doc.markdown.contains("HIDDEN_SHADOW_NOISE"));
    assert!(!lzfu_doc.markdown.contains("Plain stub ignored."));

    // 4. MELA uncompressed native RTF fallback when plain & HTML are absent
    let native_rtf = br"{\rtf1\ansi\deff0{\fonttbl{\f0 Arial;}}\pard Native {\b MELA} notes.\par}";
    let mela_msg = build_cfb(vec![
        ("/__properties_version1.0".into(), property_stream(32, &[])),
        ("/__substg1.0_10090102".into(), pack_mela(native_rtf)),
    ]);
    let mela_doc = extract_temp_file("msg", &mela_msg).unwrap();
    assert!(mela_doc.markdown.contains("Native **MELA** notes."));

    // 5. Embedded forwarded MSG recursion up to depth 4 + depth-5 guard + inner CID binding
    let chain_bytes = fixture_msg_embedded_forwarded_chain(5);
    assert_eq!(sha256_hex(&chain_bytes), MSG_EMBEDDED_CHAIN_SHA256);
    let chain_doc = extract_temp_file("msg", &chain_bytes).unwrap();
    assert!(
        chain_doc
            .markdown
            .contains("Escalating original alert chain.")
    );
    assert!(
        chain_doc
            .markdown
            .contains("### Forwarded Message: Alert Level 1")
    );
    assert!(!chain_doc.markdown.contains("../../etc"));
    assert!(
        chain_doc
            .markdown
            .contains("![InnerGraph](.markitai/assets/msg-1-inner-graph.png)"),
        "{}",
        chain_doc.markdown
    );
    for depth in 1..=4 {
        assert!(
            chain_doc
                .markdown
                .contains(&format!("Alert Subject {depth}")),
            "missing depth {depth}"
        );
    }
    assert!(!chain_doc.markdown.contains("Nested Body Depth 5"));
    assert!(
        chain_doc
            .warnings
            .iter()
            .any(|w| w.contains("exceeds maximum depth")),
        "{:?}",
        chain_doc.warnings
    );

    // 6. Corrupt / non-OLE .msg is rejected
    assert!(extract_temp_file("msg", b"not a valid OLE2 compound document").is_err());
}

// ============================================================================
// 3. Apple .numbers Synthetic Gate (Two-Corner Merges + Index.zip + Negatives)
// ============================================================================

fn zigzag_encode(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn cell_ref_node(row: i64, column: i64) -> Message {
    let mut col_msg = Message::default();
    col_msg.set_in_order(1, Value::Varint(zigzag_encode(column)));
    col_msg.set_in_order(2, Value::Varint(1));
    let mut row_msg = Message::default();
    row_msg.set_in_order(1, Value::Varint(zigzag_encode(row)));
    row_msg.set_in_order(2, Value::Varint(1));
    let mut node = Message::default();
    node.set_in_order(1, Value::Varint(36));
    node.set_in_order(26, Value::Bytes(col_msg.encode()));
    node.set_in_order(27, Value::Bytes(row_msg.encode()));
    node
}

type CellCoord = (i64, i64);
type MergeRangeSpec = (CellCoord, Option<CellCoord>);

fn build_two_corner_merge_owner(ranges: &[MergeRangeSpec]) -> Vec<u8> {
    let mut colon = Message::default();
    colon.set_in_order(1, Value::Varint(29));
    let mut func = Message::default();
    func.set_in_order(1, Value::Varint(16));
    func.set_in_order(2, Value::Varint(168));
    func.set_in_order(3, Value::Varint(1));

    let mut store = Message::default();
    for &(start, end) in ranges {
        let mut node_array = Message::default();
        node_array.fields.push(Field {
            number: 1,
            value: Value::Bytes(cell_ref_node(start.0, start.1).encode()),
        });
        if let Some(end) = end {
            node_array.fields.push(Field {
                number: 1,
                value: Value::Bytes(cell_ref_node(end.0, end.1).encode()),
            });
            node_array.fields.push(Field {
                number: 1,
                value: Value::Bytes(colon.encode()),
            });
        }
        node_array.fields.push(Field {
            number: 1,
            value: Value::Bytes(func.encode()),
        });
        let mut formula = Message::default();
        formula.set_in_order(1, Value::Bytes(node_array.encode()));
        let mut pair = Message::default();
        pair.set_in_order(2, Value::Bytes(formula.encode()));
        store.fields.push(Field {
            number: 3,
            value: Value::Bytes(pair.encode()),
        });
    }
    let mut owner = Message::default();
    owner.set_in_order(2, Value::Bytes(store.encode()));
    owner.encode()
}

fn build_synthetic_numbers_bytes(
    rows: usize,
    cols: usize,
    merge_owner_bytes: Option<&[u8]>,
) -> Vec<u8> {
    let mut doc =
        iwork::Document::new_spreadsheet("SheetAlpha", "MetricsTable", rows, cols).unwrap();
    for c in 0..cols {
        doc.set_cell("MetricsTable", 0, c, CellValue::Text(format!("Col{c}")))
            .unwrap();
    }
    for r in 1..rows {
        doc.set_cell("MetricsTable", r, 0, CellValue::Text(format!("Row{r}")))
            .unwrap();
        if cols > 1 {
            doc.set_cell("MetricsTable", r, 1, CellValue::Text(format!("Val{r}")))
                .unwrap();
        }
    }
    if let Some(owner_bytes) = merge_owner_bytes {
        let table = doc.tables().remove(0);
        let mut model = doc.archive(table.model).unwrap();
        model.set_in_order(47, Value::Bytes(owner_bytes.to_vec()));
        doc.set_archive_for(table.model, &model).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.numbers");
    doc.save(&path).unwrap();
    std::fs::read(&path).unwrap()
}

/// Repack `Index/*.iwa` entries from a `.numbers` ZIP into a nested `Index.zip`
/// returning `(index_zip_bytes, outer_non_index_entries)`.
fn split_into_index_zip(raw_zip: &[u8]) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
    let mut archive = zip::ZipArchive::new(Cursor::new(raw_zip)).unwrap();
    let opts = deterministic_zip_options();
    let mut index_zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut outer = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        if entry.is_dir() {
            continue;
        }
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        if name.starts_with("Index/") {
            index_zip.start_file(&name, opts).unwrap();
            index_zip.write_all(&bytes).unwrap();
        } else {
            outer.push((name, bytes));
        }
    }
    (index_zip.finish().unwrap().into_inner(), outer)
}

fn pack_index_zip_single_file(
    index_zip: &[u8],
    outer: &[(String, Vec<u8>)],
    wrapper_dir: Option<&str>,
) -> Vec<u8> {
    let opts = deterministic_zip_options();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let prefix = wrapper_dir.map(|d| format!("{d}/")).unwrap_or_default();
    if let Some(dir) = wrapper_dir {
        writer.add_directory(format!("{dir}/"), opts).unwrap();
    }
    writer
        .start_file(format!("{prefix}Index.zip"), opts)
        .unwrap();
    writer.write_all(index_zip).unwrap();
    for (name, bytes) in outer {
        writer.start_file(format!("{prefix}{name}"), opts).unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn write_index_zip_directory(root: &Path, index_zip: &[u8], outer: &[(String, Vec<u8>)]) {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("Index.zip"), index_zip).unwrap();
    for (name, bytes) in outer {
        let dst = root.join(name);
        std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
        std::fs::write(dst, bytes).unwrap();
    }
}

const NUMBERS_TWO_CORNER_AST_SHA256: &str =
    "ad50e6bb820058ec4960f1594b746d1539c33a9cb88171cf4b4e1f133a15e5a9";
const NUMBERS_TRAVERSAL_INDEX_ZIP_SHA256: &str =
    "34e9285962576e94f160050a19ec37e97c12a51508e972a21a88e78136ef9d06";

#[test]
fn gate_numbers_two_corner_merges_and_bounded_index_zip_packages() {
    // Horizontal A2:B2, vertical C3:C5, 2D reversed B6:A5 -> A5:B6, single-cell D1
    let merge_owner = build_two_corner_merge_owner(&[
        ((1, 0), Some((1, 1))),
        ((2, 2), Some((4, 2))),
        ((5, 1), Some((4, 0))),
        ((0, 3), None),
    ]);
    assert_eq!(sha256_hex(&merge_owner), NUMBERS_TWO_CORNER_AST_SHA256);

    let direct_bytes = build_synthetic_numbers_bytes(6, 4, Some(&merge_owner));
    let direct_doc = extract_temp_file("numbers", &direct_bytes).unwrap();

    // Verify all four merge spans survived in both HTML table and structured metadata
    assert!(
        direct_doc.markdown.contains("colspan=\"2\""),
        "{}",
        direct_doc.markdown
    );
    assert!(
        direct_doc.markdown.contains("rowspan=\"3\""),
        "{}",
        direct_doc.markdown
    );
    assert!(
        direct_doc.markdown.contains("rowspan=\"2\" colspan=\"2\""),
        "{}",
        direct_doc.markdown
    );
    let merges = direct_doc.metadata["numbers_tables"][0]["merges"]
        .as_array()
        .unwrap();
    assert_eq!(
        merges,
        &vec![
            serde_json::json!({"row": 1, "column": 4, "rows": 1, "columns": 1}),
            serde_json::json!({"row": 2, "column": 1, "rows": 1, "columns": 2}),
            serde_json::json!({"row": 3, "column": 3, "rows": 3, "columns": 1}),
            serde_json::json!({"row": 5, "column": 1, "rows": 2, "columns": 2}),
        ]
    );

    // Repack Index/*.iwa into Index.zip and verify identical results across:
    // (a) single-file ZIP with Index.zip
    // (b) directory package with Index.zip
    // (c) zipped macOS bundle wrapper `bundle.numbers/Index.zip`
    let (index_zip, outer) = split_into_index_zip(&direct_bytes);
    let single_index_zip = pack_index_zip_single_file(&index_zip, &outer, None);
    let single_doc = extract_temp_file("numbers", &single_index_zip).unwrap();
    assert_eq!(single_doc.markdown, direct_doc.markdown);
    assert_eq!(
        single_doc.metadata["numbers_tables"],
        direct_doc.metadata["numbers_tables"]
    );

    let wrapped_index_zip = pack_index_zip_single_file(&index_zip, &outer, Some("bundle.numbers"));
    let wrapped_doc = extract_temp_file("numbers", &wrapped_index_zip).unwrap();
    assert_eq!(wrapped_doc.markdown, direct_doc.markdown);

    let tmp = tempfile::tempdir().unwrap();
    let dir_pkg = tmp.path().join("packed.numbers");
    write_index_zip_directory(&dir_pkg, &index_zip, &outer);
    assert!(formats::is_numbers_package_path(&dir_pkg));
    let dir_doc = formats::extract(&dir_pkg).unwrap();
    assert_eq!(dir_doc.markdown, direct_doc.markdown);
    assert_eq!(
        dir_doc.metadata["numbers_tables"],
        direct_doc.metadata["numbers_tables"]
    );
}

#[test]
fn gate_numbers_negative_encrypted_zip_bomb_traversal_and_huge_merge_rejections() {
    // 1. Corrupt non-ZIP .numbers
    assert!(extract_temp_file("numbers", b"not a zip archive").is_err());

    // 2. Corrupt Index.zip inside single-file ZIP and directory package
    let bad_index_zip_pkg = deterministic_zip(&[
        ("Index.zip", b"corrupt inner zip"),
        ("Metadata/Properties.plist", b"bplist00"),
    ]);
    assert!(
        extract_temp_file("numbers", &bad_index_zip_pkg)
            .unwrap_err()
            .to_string()
            .contains("invalid ZIP")
    );

    // 3. Missing Metadata/Properties.plist (Index.zip only)
    let valid_base = build_synthetic_numbers_bytes(2, 2, None);
    let (valid_index_zip, _) = split_into_index_zip(&valid_base);
    let missing_props_pkg = deterministic_zip(&[("Index.zip", &valid_index_zip)]);
    assert!(
        extract_temp_file("numbers", &missing_props_pkg)
            .unwrap_err()
            .to_string()
            .contains("Metadata/Properties.plist")
    );

    // 4. Encrypted .iwpv2 (both top-level and inside Index.zip)
    let enc_outer = deterministic_zip(&[(".iwpv2", b"encrypted")]);
    assert!(matches!(
        extract_temp_file("numbers", &enc_outer),
        Err(Error::Unsupported(_))
    ));
    let enc_inner_zip = deterministic_zip(&[(".iwpv2", b"encrypted")]);
    let enc_nested = deterministic_zip(&[
        ("Index.zip", &enc_inner_zip),
        ("Metadata/Properties.plist", b"bplist00"),
    ]);
    assert!(matches!(
        extract_temp_file("numbers", &enc_nested),
        Err(Error::Unsupported(_))
    ));

    // 5. Legacy index.xml stays Error::Unsupported
    let legacy = deterministic_zip(&[("index.xml", b"<document/>")]);
    assert!(matches!(
        extract_temp_file("numbers", &legacy),
        Err(Error::Unsupported(_))
    ));

    // 6. Path traversal inside Index.zip (SHA-256 locked)
    let traversal_inner = deterministic_zip(&[("../Index/Document.iwa", b"evil")]);
    let traversal_pkg = deterministic_zip(&[
        ("Index.zip", &traversal_inner),
        ("Metadata/Properties.plist", b"bplist00"),
    ]);
    assert_eq!(
        sha256_hex(&traversal_pkg),
        NUMBERS_TRAVERSAL_INDEX_ZIP_SHA256
    );
    assert!(
        extract_temp_file("numbers", &traversal_pkg)
            .unwrap_err()
            .to_string()
            .contains("unsafe ZIP entry name")
    );

    // 7. Zip-bomb inside Index.zip (>32 MiB single entry)
    let opts = deterministic_zip_options();
    let mut bomb_writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    bomb_writer.start_file("Index/bomb.bin", opts).unwrap();
    let chunk = [0u8; 65536];
    for _ in 0..513 {
        bomb_writer.write_all(&chunk).unwrap();
    }
    let bomb_inner = bomb_writer.finish().unwrap().into_inner();
    let bomb_pkg = deterministic_zip(&[
        ("Index.zip", &bomb_inner),
        ("Metadata/Properties.plist", b"bplist00"),
    ]);
    assert!(
        extract_temp_file("numbers", &bomb_pkg)
            .unwrap_err()
            .to_string()
            .contains("exceeds its size limit")
    );

    // 8. Entry-count bomb across outer + Index.zip (>4096 combined entries)
    let mut many_writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for i in 0..4097 {
        many_writer
            .start_file(format!("Index/e{i}.txt"), opts)
            .unwrap();
    }
    let many_inner = many_writer.finish().unwrap().into_inner();
    let many_pkg = deterministic_zip(&[
        ("Index.zip", &many_inner),
        ("Metadata/Properties.plist", b"bplist00"),
    ]);
    assert!(
        extract_temp_file("numbers", &many_pkg)
            .unwrap_err()
            .to_string()
            .contains("entries")
    );

    // 9. Maliciously huge out-of-bounds two-corner merge span rejected safely
    let huge_merge = build_two_corner_merge_owner(&[((0, 0), Some((1_000_000, 0)))]);
    let huge_pkg = build_synthetic_numbers_bytes(4, 3, Some(&huge_merge));
    assert!(
        extract_temp_file("numbers", &huge_pkg)
            .unwrap_err()
            .to_string()
            .contains("merged range falls outside the table")
    );
}

// ============================================================================
// 4. Interleaved ABBA N-vs-2N Linear Scaling Gate (zero-flake pattern)
// ============================================================================

fn extract_batch_with_deadline(
    label: &str,
    path: std::path::PathBuf,
    iters: usize,
    max_output_bytes: usize,
    deadline: Duration,
) -> Duration {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("scale-{label}"))
        .spawn(move || {
            let (result, elapsed) = measure_thread_cpu(|| {
                let mut last_len = 0usize;
                for _ in 0..iters {
                    match formats::extract(&path) {
                        Ok(doc) => last_len = doc.markdown.len(),
                        Err(err) => return Err(err),
                    }
                }
                Ok(last_len)
            });
            let _ = tx.send((result, elapsed));
        })
        .expect("spawn scaling worker thread");

    match rx.recv_timeout(deadline) {
        Ok((Ok(out_len), elapsed)) => {
            assert!(
                out_len <= max_output_bytes,
                "output cap exceeded on {label}: {out_len} > {max_output_bytes}"
            );
            elapsed
        }
        Ok((Err(err), elapsed)) => {
            panic!("extract errored on {label} after {elapsed:?}: {err}");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("extract exceeded worker deadline {deadline:?} on {label}");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("scaling worker thread panicked on {label}");
        }
    }
}

/// Mirror `html_perf_stress.rs`'s zero-flake ABBA protocol:
/// warmup `(N, 2N)`, batch calibration via [`calibrate_scaling_batch_iters`],
/// and `SCALING_ABBA_PAIRS` (7) interleaved ABBA pairs measured with per-thread
/// CPU time and validated via [`assert_linear_cpu_ratios`].
fn assert_linear_scaling_abba(
    label: &str,
    ext: &str,
    bytes_n: &[u8],
    bytes_2n: &[u8],
    max_output_bytes: usize,
    deadline: Duration,
) {
    let dir = tempfile::tempdir().unwrap();
    let path_n = dir.path().join(format!("{label}_n.{ext}"));
    let path_2n = dir.path().join(format!("{label}_2n.{ext}"));
    std::fs::write(&path_n, bytes_n).unwrap();
    std::fs::write(&path_2n, bytes_2n).unwrap();

    let label_n = format!("{label}-N");
    let label_2n = format!("{label}-2N");

    // Warm up caches/allocators and verify correctness + output caps.
    let _ = extract_batch_with_deadline(&label_n, path_n.clone(), 1, max_output_bytes, deadline);
    let _ = extract_batch_with_deadline(&label_2n, path_2n.clone(), 1, max_output_bytes, deadline);

    let batch_iters = calibrate_scaling_batch_iters(|iters| {
        extract_batch_with_deadline(&label_n, path_n.clone(), iters, max_output_bytes, deadline)
    });

    let mut samples = Vec::with_capacity(SCALING_ABBA_PAIRS);
    for pair_idx in 0..SCALING_ABBA_PAIRS {
        let pair = if pair_idx % 2 == 0 {
            let t_n = extract_batch_with_deadline(
                &label_n,
                path_n.clone(),
                batch_iters,
                max_output_bytes,
                deadline,
            );
            let t_2n = extract_batch_with_deadline(
                &label_2n,
                path_2n.clone(),
                batch_iters,
                max_output_bytes,
                deadline,
            );
            (t_n, t_2n)
        } else {
            let t_2n = extract_batch_with_deadline(
                &label_2n,
                path_2n.clone(),
                batch_iters,
                max_output_bytes,
                deadline,
            );
            let t_n = extract_batch_with_deadline(
                &label_n,
                path_n.clone(),
                batch_iters,
                max_output_bytes,
                deadline,
            );
            (t_n, t_2n)
        };
        samples.push(pair);
    }

    assert_linear_cpu_ratios(label, bytes_n.len(), bytes_2n.len(), &samples);
}

fn build_scaling_eml(rows: usize) -> Vec<u8> {
    let mut html =
        String::from("<html><body><table><tr><th>ID</th><th>Metric</th><th>Notes</th></tr>");
    for i in 0..rows {
        use std::fmt::Write as _;
        let _ = write!(
            &mut html,
            "<tr><td>{i}</td><td><strong>item-{i}</strong></td><td>Benchmark payload row {i}</td></tr>"
        );
    }
    html.push_str("</table></body></html>");
    let b64 = base64::engine::general_purpose::STANDARD.encode(html.as_bytes());
    format!(
        "MIME-Version: 1.0\r\nFrom: bench@scale.example\r\nTo: team@scale.example\r\nSubject: Scale {rows}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Transfer-Encoding: base64\r\n\r\n{b64}\r\n"
    )
    .into_bytes()
}

fn build_scaling_msg(rows: usize) -> Vec<u8> {
    let mut html =
        String::from("<html><body><h2>Report</h2><table><tr><th>Key</th><th>Val</th></tr>");
    for i in 0..rows {
        use std::fmt::Write as _;
        let _ = write!(
            &mut html,
            "<tr><td>row-{i}</td><td>metric-{i} with <em>emphasis</em></td></tr>"
        );
    }
    html.push_str("</table></body></html>");
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        ("/__substg1.0_0037001F".into(), utf16("Scale Report")),
        ("/__substg1.0_0C1F001F".into(), utf16("bench@scale.example")),
        ("/__substg1.0_0E04001F".into(), utf16("team@scale.example")),
        ("/__substg1.0_0E03001F".into(), utf16("cc@scale.example")),
        ("/__substg1.0_1000001F".into(), utf16("Plain stub")),
        ("/__substg1.0_10130102".into(), html.into_bytes()),
    ];
    let att_count = (rows / 10).max(2);
    for i in 0..att_count {
        streams.extend(attach_by_value(
            "",
            i,
            &format!("../../dir/item-{i}.txt"),
            None,
            false,
            b"payload",
        ));
    }
    build_cfb(streams)
}

fn build_scaling_numbers(rows: usize) -> Vec<u8> {
    let merges: Vec<_> = (1..rows)
        .step_by(4)
        .map(|r| ((r as i64, 0), Some((r as i64, 1))))
        .collect();
    let merge_owner = build_two_corner_merge_owner(&merges);
    let direct = build_synthetic_numbers_bytes(rows, 4, Some(&merge_owner));
    let (index_zip, outer) = split_into_index_zip(&direct);
    pack_index_zip_single_file(&index_zip, &outer, None)
}

#[test]
fn gate_linear_scaling_abba_eml_msg_and_numbers() {
    let deadline = Duration::from_secs(10);

    let eml_n = build_scaling_eml(200);
    let eml_2n = build_scaling_eml(400);
    assert_linear_scaling_abba("eml", "eml", &eml_n, &eml_2n, 2 * 1024 * 1024, deadline);

    let msg_n = build_scaling_msg(200);
    let msg_2n = build_scaling_msg(400);
    assert_linear_scaling_abba("msg", "msg", &msg_n, &msg_2n, 2 * 1024 * 1024, deadline);

    let num_n = build_scaling_numbers(120);
    let num_2n = build_scaling_numbers(240);
    assert_linear_scaling_abba(
        "numbers",
        "numbers",
        &num_n,
        &num_2n,
        4 * 1024 * 1024,
        deadline,
    );
}

// ============================================================================
// 5. Wave 4 Joint Review Regression Gates (P1-9, F13, P1-10, P1-11)
// ============================================================================

/// Encode a compressible native RTF body of `repeat_a` `'A'` characters using
/// MS-OXRTFCP LZFu back-references (~8x compression ratio).
fn pack_lzfu_repeated_rtf(repeat_a: usize) -> Vec<u8> {
    assert!(repeat_a >= 17);
    let prefix = b"{\\rtf1\\ansi\\deff0\\pard ";
    let raw_size = prefix.len() + repeat_a + 1;

    // 207-byte MS-OXRTFCP preloaded dictionary length.
    let mut write_pos = 207usize;
    let mut payload = Vec::new();
    let mut group_flags = 0u8;
    let mut group_bit = 0u8;
    let mut group_buf = Vec::with_capacity(16);

    let flush_group = |payload: &mut Vec<u8>, flags: &mut u8, bit: &mut u8, buf: &mut Vec<u8>| {
        if *bit > 0 {
            payload.push(*flags);
            payload.extend_from_slice(buf);
            *flags = 0;
            *bit = 0;
            buf.clear();
        }
    };
    let push_lit = |b: u8,
                    write_pos: &mut usize,
                    payload: &mut Vec<u8>,
                    flags: &mut u8,
                    bit: &mut u8,
                    buf: &mut Vec<u8>| {
        buf.push(b);
        *write_pos = (*write_pos + 1) & 0x0FFF;
        *bit += 1;
        if *bit == 8 {
            flush_group(payload, flags, bit, buf);
        }
    };
    let push_ref = |len: usize,
                    write_pos: &mut usize,
                    payload: &mut Vec<u8>,
                    flags: &mut u8,
                    bit: &mut u8,
                    buf: &mut Vec<u8>| {
        let offset = (*write_pos + 4096 - 17) & 0x0FFF;
        let encoded = (((offset & 0x0FFF) << 4) | ((len - 2) & 0x0F)) as u16;
        *flags |= 1 << *bit;
        buf.extend_from_slice(&encoded.to_be_bytes());
        *write_pos = (*write_pos + len) & 0x0FFF;
        *bit += 1;
        if *bit == 8 {
            flush_group(payload, flags, bit, buf);
        }
    };

    for &b in prefix {
        push_lit(
            b,
            &mut write_pos,
            &mut payload,
            &mut group_flags,
            &mut group_bit,
            &mut group_buf,
        );
    }
    for _ in 0..17 {
        push_lit(
            b'A',
            &mut write_pos,
            &mut payload,
            &mut group_flags,
            &mut group_bit,
            &mut group_buf,
        );
    }
    let mut remaining = repeat_a - 17;
    while remaining >= 17 {
        push_ref(
            17,
            &mut write_pos,
            &mut payload,
            &mut group_flags,
            &mut group_bit,
            &mut group_buf,
        );
        remaining -= 17;
    }
    for _ in 0..remaining {
        push_lit(
            b'A',
            &mut write_pos,
            &mut payload,
            &mut group_flags,
            &mut group_bit,
            &mut group_buf,
        );
    }
    push_lit(
        b'}',
        &mut write_pos,
        &mut payload,
        &mut group_flags,
        &mut group_bit,
        &mut group_buf,
    );
    flush_group(
        &mut payload,
        &mut group_flags,
        &mut group_bit,
        &mut group_buf,
    );

    let crc = oxrtfcp_crc32(&payload);
    let mut buf = Vec::with_capacity(16 + payload.len());
    buf.extend_from_slice(&((payload.len() + 12) as u32).to_le_bytes());
    buf.extend_from_slice(&(raw_size as u32).to_le_bytes());
    buf.extend_from_slice(b"LZFu");
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&payload);
    buf
}

#[test]
fn gate_p1_9_msg_sibling_breadth_amplification_enforces_shared_32mib_budget() {
    // 1. 20 sibling embedded messages each carrying a 2 MiB LZFu-compressed RTF
    //    body (~256 KB compressed each, ~5 MB total on disk, well below the
    //    128 MiB stream cap and 16 MiB per-property cap) would expand to 40 MiB
    //    collectively; the shared 32 MiB tree budget MUST reject cleanly.
    let compressed_2m = pack_lzfu_repeated_rtf(2 * 1024 * 1024);
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        ("/__substg1.0_0037001F".into(), utf16("Breadth RTF Test")),
        ("/__substg1.0_1000001F".into(), utf16("Parent body.")),
    ];
    for idx in 0..20usize {
        let attach_dir = format!("/__attach_version1.0_#{idx:08X}");
        let emb_dir = format!("{attach_dir}/__substg1.0_3701000D");
        streams.push((
            format!("{attach_dir}/__properties_version1.0"),
            property_stream(8, &[(0x37050003, 5)]),
        ));
        streams.push((
            format!("{attach_dir}/__substg1.0_3001001F"),
            utf16(&format!("Sibling {idx}")),
        ));
        streams.push((
            format!("{emb_dir}/__properties_version1.0"),
            property_stream(24, &[]),
        ));
        streams.push((
            format!("{emb_dir}/__substg1.0_10090102"),
            compressed_2m.clone(),
        ));
    }
    let msg_rtf_breadth = build_cfb(streams);
    let err = extract_temp_file("msg", &msg_rtf_breadth).unwrap_err();
    assert!(
        err.to_string().contains("32 MiB"),
        "expected shared 32 MiB budget error on LZFu sibling breadth, got: {err}"
    );

    // 2. 18 sibling embedded messages each carrying a 2 MiB ANSI plain body
    //    (36 MiB total on disk < 128 MiB stream cap, each <= 16 MiB) MUST hit
    //    the shared 32 MiB Markdown budget before assembling all siblings.
    let plain_2m = vec![b'B'; 2 * 1024 * 1024];
    let mut plain_streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        ("/__substg1.0_0037001F".into(), utf16("Breadth Plain Test")),
        ("/__substg1.0_1000001F".into(), utf16("Parent body.")),
    ];
    for idx in 0..18usize {
        let attach_dir = format!("/__attach_version1.0_#{idx:08X}");
        let emb_dir = format!("{attach_dir}/__substg1.0_3701000D");
        plain_streams.push((
            format!("{attach_dir}/__properties_version1.0"),
            property_stream(8, &[(0x37050003, 5)]),
        ));
        plain_streams.push((
            format!("{emb_dir}/__properties_version1.0"),
            property_stream(24, &[(0x3fde0003, 65001)]),
        ));
        plain_streams.push((format!("{emb_dir}/__substg1.0_1000001E"), plain_2m.clone()));
    }
    let msg_plain_breadth = build_cfb(plain_streams);
    let err = extract_temp_file("msg", &msg_plain_breadth).unwrap_err();
    assert!(
        err.to_string().contains("32 MiB"),
        "expected shared 32 MiB Markdown budget error on plain sibling breadth, got: {err}"
    );
}

#[test]
fn gate_f13_msg_oversized_html_or_rtf_falls_back_to_valid_plain_body_with_warning() {
    let oversized_len = 16 * 1024 * 1024 + 16;

    // 1. Oversized PidTagHtml (0x10130102 > 16 MiB) + valid PidTagBody -> warn & fallback.
    let msg_big_html = build_cfb(vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_0037001F".into(),
            utf16("Oversized HTML Fallback"),
        ),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Preserved plain-text body after oversized HTML."),
        ),
        ("/__substg1.0_10130102".into(), vec![b'x'; oversized_len]),
    ]);
    let doc = extract_temp_file("msg", &msg_big_html).expect("oversized HTML falls back to plain");
    assert!(
        doc.markdown
            .contains("Preserved plain-text body after oversized HTML."),
        "{}",
        doc.markdown
    );
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("16 MiB") && w.contains("HTML")),
        "{:?}",
        doc.warnings
    );

    // 2. Oversized PidTagRtfCompressed stream (0x10090102 > 16 MiB) + valid PidTagBody -> warn & fallback.
    let msg_big_rtf_stream = build_cfb(vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Preserved plain-text body after oversized RTF stream."),
        ),
        ("/__substg1.0_10090102".into(), vec![b'r'; oversized_len]),
    ]);
    let doc =
        extract_temp_file("msg", &msg_big_rtf_stream).expect("oversized RTF stream falls back");
    assert!(
        doc.markdown
            .contains("Preserved plain-text body after oversized RTF stream."),
        "{}",
        doc.markdown
    );
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("16 MiB") && w.contains("RTF")),
        "{:?}",
        doc.warnings
    );

    // 3. Small compressed RTF header declaring raw_size > 16 MiB + valid PidTagBody -> warn & fallback.
    let mut big_raw_rtf = Vec::new();
    big_raw_rtf.extend_from_slice(&16u32.to_le_bytes()); // comp_size
    big_raw_rtf.extend_from_slice(&((16 * 1024 * 1024 + 1024) as u32).to_le_bytes()); // raw_size > 16 MiB
    big_raw_rtf.extend_from_slice(b"LZFu");
    big_raw_rtf.extend_from_slice(&0u32.to_le_bytes());
    big_raw_rtf.extend_from_slice(&[0u8; 4]);
    let msg_big_rtf_raw = build_cfb(vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_1000001F".into(),
            utf16("Preserved plain-text body after oversized RTF raw_size."),
        ),
        ("/__substg1.0_10090102".into(), big_raw_rtf),
    ]);
    let doc =
        extract_temp_file("msg", &msg_big_rtf_raw).expect("oversized RTF raw_size falls back");
    assert!(
        doc.markdown
            .contains("Preserved plain-text body after oversized RTF raw_size."),
        "{}",
        doc.markdown
    );
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("16 MiB") && w.contains("RTF")),
        "{:?}",
        doc.warnings
    );

    // 4. Oversized PidTagHtml with NO PidTagBody still returns an explicit error.
    let msg_html_only_big = build_cfb(vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        ("/__substg1.0_10130102".into(), vec![b'x'; oversized_len]),
    ]);
    assert!(extract_temp_file("msg", &msg_html_only_big).is_err());
}

#[test]
fn gate_p1_10_eml_multipart_alternative_empty_html_falls_back_to_plain() {
    // 1. Standard order: valid text/plain followed by empty text/html.
    let empty_html = concat!(
        "MIME-Version: 1.0\r\n",
        "Subject: Payment Notice\r\n",
        "Content-Type: multipart/alternative; boundary=\"alt-1\"\r\n\r\n",
        "--alt-1\r\n",
        "Content-Type: text/plain; charset=utf-8\r\n\r\n",
        "The payment was cancelled.\r\n",
        "--alt-1\r\n",
        "Content-Type: text/html; charset=utf-8\r\n\r\n",
        "<html><body>   </body></html>\r\n",
        "--alt-1--\r\n"
    );
    let doc = extract_temp_file("eml", empty_html.as_bytes()).unwrap();
    assert!(
        doc.markdown.contains("The payment was cancelled."),
        "{}",
        doc.markdown
    );

    // 2. Reversed order with script/style-only HTML first, plain second.
    let reversed_script_html = concat!(
        "MIME-Version: 1.0\r\n",
        "Subject: Reversed Alternative\r\n",
        "Content-Type: multipart/alternative; boundary=\"alt-2\"\r\n\r\n",
        "--alt-2\r\n",
        "Content-Type: text/html; charset=utf-8\r\n\r\n",
        "<html><head><style>p{color:red}</style></head><body><script>noop()</script></body></html>\r\n",
        "--alt-2\r\n",
        "Content-Type: text/plain; charset=utf-8\r\n\r\n",
        "Plain body recovered after empty HTML.\r\n",
        "--alt-2--\r\n"
    );
    let doc = extract_temp_file("eml", reversed_script_html.as_bytes()).unwrap();
    assert!(
        doc.markdown
            .contains("Plain body recovered after empty HTML."),
        "{}",
        doc.markdown
    );

    // 3. Image-only HTML with bound CID still beats plain fallback.
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(TINY_PNG);
    let image_only_html = format!(
        "MIME-Version: 1.0\r\n\
Subject: Image Only HTML\r\n\
Content-Type: multipart/alternative; boundary=\"alt-3\"\r\n\r\n\
--alt-3\r\n\
Content-Type: text/plain; charset=utf-8\r\n\r\n\
Plain stub should yield to image HTML.\r\n\
--alt-3\r\n\
Content-Type: multipart/related; boundary=\"rel-3\"\r\n\r\n\
--rel-3\r\n\
Content-Type: text/html; charset=utf-8\r\n\r\n\
<html><body><img alt=\"Banner\" src=\"cid:banner@img.example\"></body></html>\r\n\
--rel-3\r\n\
Content-Type: image/png\r\n\
Content-ID: <banner@img.example>\r\n\
Content-Disposition: inline; filename=\"banner.png\"\r\n\
Content-Transfer-Encoding: base64\r\n\r\n\
{png_b64}\r\n\
--rel-3--\r\n\
--alt-3--\r\n"
    );
    let doc = extract_temp_file("eml", image_only_html.as_bytes()).unwrap();
    assert!(
        doc.markdown.contains("![Banner](.markitai/assets/email-"),
        "{}",
        doc.markdown
    );
    assert!(!doc.markdown.contains("Plain stub should yield"));

    // 4. Nested attached message/rfc822 with empty HTML also falls back to plain.
    let nested_eml = concat!(
        "MIME-Version: 1.0\r\n",
        "Subject: Outer\r\n",
        "Content-Type: multipart/mixed; boundary=\"mix-nested\"\r\n\r\n",
        "--mix-nested\r\n",
        "Content-Type: text/plain\r\n\r\n",
        "Outer body.\r\n",
        "--mix-nested\r\n",
        "Content-Type: message/rfc822\r\n",
        "Content-Disposition: attachment; filename=\"inner.eml\"\r\n\r\n",
        "Subject: Inner\r\n",
        "Content-Type: multipart/alternative; boundary=\"inner-alt\"\r\n\r\n",
        "--inner-alt\r\n",
        "Content-Type: text/html\r\n\r\n",
        "<div></div>\r\n",
        "--inner-alt\r\n",
        "Content-Type: text/plain\r\n\r\n",
        "Nested plain survives.\r\n",
        "--inner-alt--\r\n",
        "--mix-nested--\r\n"
    );
    let doc = extract_temp_file("eml", nested_eml.as_bytes()).unwrap();
    assert!(
        doc.markdown.contains("Nested plain survives."),
        "{}",
        doc.markdown
    );
}

#[test]
fn gate_p1_11_email_headers_neutralize_markdown_image_link_and_html_injection() {
    use pulldown_cmark::{Event, Parser, Tag};

    let assert_header_block_inert = |markdown: &str, context: &str| {
        let header_section = markdown
            .split_once("\n\n## Content")
            .map_or(markdown, |(head, _)| head);
        for event in Parser::new(header_section) {
            match event {
                Event::Start(Tag::Image { dest_url, .. }) => {
                    panic!(
                        "{context}: header injected Markdown image {dest_url:?}:\n{header_section}"
                    )
                }
                Event::Start(Tag::Link { dest_url, .. }) => {
                    panic!(
                        "{context}: header injected Markdown link {dest_url:?}:\n{header_section}"
                    )
                }
                Event::Html(raw) | Event::InlineHtml(raw) => {
                    panic!("{context}: header injected raw HTML {raw:?}:\n{header_section}")
                }
                _ => {}
            }
        }
    };

    // 1. EML headers containing Markdown image, link, and backslash-escaped HTML payloads.
    let evil_eml = concat!(
        "MIME-Version: 1.0\r\n",
        "From: \"![tracker](https://evil.example/from.png)\" <sender@team.example>\r\n",
        "To: \"[phish](https://evil.example/to)\" <to@team.example>\r\n",
        "Cc: \"\\<img src=https://evil.example/cc.png>\" <cc@team.example>\r\n",
        "Subject: ![receipt](https://evil.example/pixel.png) [verify](https://evil.example) \\\\![alt](https://evil.example/x)\r\n",
        "Content-Type: text/plain; charset=utf-8\r\n\r\n",
        "Normal body text.\r\n"
    );
    let eml_doc = extract_temp_file("eml", evil_eml.as_bytes()).unwrap();
    assert_header_block_inert(&eml_doc.markdown, "EML");
    assert!(eml_doc.markdown.contains("receipt"), "{}", eml_doc.markdown);
    assert!(
        eml_doc.markdown.contains("Normal body text."),
        "{}",
        eml_doc.markdown
    );

    // 2. MSG headers & embedded forwarded label containing Markdown image/link/HTML payloads.
    let mut streams = vec![
        (
            "/__properties_version1.0".into(),
            property_stream(32, &[(0x3fde0003, 65001)]),
        ),
        (
            "/__substg1.0_0037001F".into(),
            utf16("![receipt](https://evil.example/pixel.png) [click](https://evil.example)"),
        ),
        (
            "/__substg1.0_0C1A001F".into(),
            utf16("![avatar](https://evil.example/a.png)"),
        ),
        ("/__substg1.0_0C1F001F".into(), utf16("a@team.example")),
        (
            "/__substg1.0_0E04001F".into(),
            utf16("[target](https://evil.example/to) <b@team.example>"),
        ),
        (
            "/__substg1.0_0E03001F".into(),
            utf16("\\<img src=https://evil.example/cc> <c@team.example>"),
        ),
        ("/__substg1.0_1000001F".into(), utf16("Safe MSG body.")),
    ];
    let attach_dir = "/__attach_version1.0_#00000000";
    let emb_dir = format!("{attach_dir}/__substg1.0_3701000D");
    streams.push((
        format!("{attach_dir}/__properties_version1.0"),
        property_stream(8, &[(0x37050003, 5)]),
    ));
    streams.push((
        format!("{attach_dir}/__substg1.0_3001001F"),
        utf16("![fwd](https://evil.example/fwd.png)"),
    ));
    streams.push((
        format!("{emb_dir}/__properties_version1.0"),
        property_stream(24, &[(0x3fde0003, 65001)]),
    ));
    streams.push((
        format!("{emb_dir}/__substg1.0_0037001F"),
        utf16("![inner](https://evil.example/inner.png)"),
    ));
    streams.push((
        format!("{emb_dir}/__substg1.0_1000001F"),
        utf16("Inner body."),
    ));
    let msg_doc = extract_temp_file("msg", &build_cfb(streams)).unwrap();
    assert_header_block_inert(&msg_doc.markdown, "MSG");
    // Also verify the whole MSG document (including forwarded heading and nested headers)
    // produces zero Markdown images, links, or raw HTML.
    assert_header_block_inert(&msg_doc.markdown, "MSG-full");
    for event in Parser::new(&msg_doc.markdown) {
        assert!(
            !matches!(
                event,
                Event::Start(Tag::Image { .. } | Tag::Link { .. })
                    | Event::Html(_)
                    | Event::InlineHtml(_)
            ),
            "unexpected active Markdown/HTML in MSG output:\n{}",
            msg_doc.markdown
        );
    }
}
