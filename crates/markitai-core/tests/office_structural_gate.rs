//! Tier 1 synthetic Office / ODF / RTF / XML structural & linear-scaling CI gate.
//!
//! All fixtures are generated programmatically in Rust with zero third-party
//! copyrighted assets and zero personal data. Covers:
//! - Native PPTX `<a:rPr>` bold/italic/strike/monospace styles, `#` block and
//!   `<T>` generic escaping, slide notes, tables, safe hyperlinks, and
//!   `docProps/core.xml` metadata.
//! - Bounded Office / ODF / RTF Title & Author metadata extraction (DOCX, PPTX,
//!   XLSX, ODT, ODS, ODP, RTF), including CJK escapes, `meta:initial-creator`
//!   deduplication/fallback, frontmatter handoff, and XML-bomb/traversal guards.
//! - Adjacent bold + code + italic + strike emphasis coalescing (`pandoc_docx_normalize`
//!   pattern) verified against `pulldown_cmark` AST events.
//! - Symmetric table cell backtick escaping (`canon_xlsx_08` pattern) in XLSX and PPTX.
//! - ODT `../../` relative image path-traversal stripping and hidden-content /
//!   review-comment exclusion policy across ODT and DOCX.
//! - XML intraword underscore preservation (`Product_0`) with edge escaping and XXE rejection.
//! - Interleaved ABBA `N`-vs-`2N` linear scaling gate across synthetic Office/RTF inputs.

use markitai_core::formats::extract;
use markitai_core::{Document, output};
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use serde_json::{Value, json};
use std::io::{Cursor, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const W_NS: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const P_NS: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
const A_NS: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const R_NS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const S_NS: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const PKG_RELS_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const ODF_NS: &str = concat!(
    r#"xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" "#,
    r#"xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" "#,
    r#"xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" "#,
    r#"xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" "#,
    r#"xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" "#,
    r#"xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" "#,
    r#"xmlns:xlink="http://www.w3.org/1999/xlink" "#,
    r#"xmlns:dc="http://purl.org/dc/elements/1.1/" "#,
    r#"xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0""#,
);

fn zip_archive(parts: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default();
    for (name, bytes) in parts {
        writer.start_file(*name, options).unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn extract_synthetic(name: &str, bytes: &[u8]) -> Document {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    extract(&path).unwrap_or_else(|err| panic!("extract({name}) failed: {err}"))
}

fn ooxml_core_xml(title: &str, author: &str, created: &str) -> String {
    format!(
        concat!(
            r#"<?xml version="1.0" encoding="UTF-8"?>"#,
            r#"<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" "#,
            r#"xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">"#,
            r#"<dc:title>{title}</dc:title>"#,
            r#"<dc:creator>{author}</dc:creator>"#,
            r#"<dcterms:created>{created}</dcterms:created>"#,
            r#"</cp:coreProperties>"#,
        ),
        title = title,
        author = author,
        created = created,
    )
}

fn odf_meta_xml(title: &str, initial_creator: &str, creator: Option<&str>, date: &str) -> String {
    let dc_creator = creator
        .map(|c| format!("<dc:creator>{c}</dc:creator>"))
        .unwrap_or_default();
    format!(
        concat!(
            r#"<?xml version="1.0" encoding="UTF-8"?>"#,
            r#"<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" "#,
            r#"xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0">"#,
            r#"<office:meta><dc:title>{title}</dc:title>"#,
            r#"<meta:initial-creator>{initial_creator}</meta:initial-creator>{dc_creator}"#,
            r#"<dc:date>{date}</dc:date></office:meta></office:document-meta>"#,
        ),
        title = title,
        initial_creator = initial_creator,
        dc_creator = dc_creator,
        date = date,
    )
}

fn build_pptx(
    slides: &[(&str, Option<&str>, Option<&str>)],
    core_xml: Option<&str>,
    extra_rels: Option<&str>,
) -> Vec<u8> {
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
    let mut sld_ids = String::new();
    let mut pres_rels = String::new();
    for (idx, (slide_xml, slide_rels, notes_xml)) in slides.iter().enumerate() {
        let num = idx + 1;
        sld_ids.push_str(&format!(r#"<p:sldId id="{}" r:id="rS{num}"/>"#, 255 + num));
        pres_rels.push_str(&format!(
            r#"<Relationship Id="rS{num}" Type="{R_NS}/slide" Target="slides/slide{num}.xml"/>"#
        ));
        parts.push((
            format!("ppt/slides/slide{num}.xml"),
            slide_xml.as_bytes().to_vec(),
        ));
        if let Some(rels) = slide_rels {
            parts.push((
                format!("ppt/slides/_rels/slide{num}.xml.rels"),
                rels.as_bytes().to_vec(),
            ));
        }
        if let Some(notes) = notes_xml {
            parts.push((
                format!("ppt/notesSlides/notesSlide{num}.xml"),
                notes.as_bytes().to_vec(),
            ));
        }
    }
    let presentation = format!(
        r#"<p:presentation xmlns:p="{P_NS}" xmlns:r="{R_NS}"><p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>"#
    );
    let pres_rels_xml =
        format!(r#"<Relationships xmlns="{PKG_RELS_NS}">{pres_rels}</Relationships>"#);
    let root_rels = format!(
        r#"<Relationships xmlns="{PKG_RELS_NS}"><Relationship Id="rId1" Type="{R_NS}/officeDocument" Target="ppt/presentation.xml"/>{}</Relationships>"#,
        extra_rels.unwrap_or("")
    );
    parts.push(("_rels/.rels".into(), root_rels.into_bytes()));
    parts.push(("ppt/presentation.xml".into(), presentation.into_bytes()));
    parts.push((
        "ppt/_rels/presentation.xml.rels".into(),
        pres_rels_xml.into_bytes(),
    ));
    if let Some(core) = core_xml {
        parts.push(("docProps/core.xml".into(), core.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    zip_archive(&refs)
}

fn build_docx(body: &str, core_xml: Option<&str>, comments_xml: Option<&str>) -> Vec<u8> {
    let document = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>"#
    );
    let mut parts: Vec<(&str, Vec<u8>)> = vec![("word/document.xml", document.into_bytes())];
    if let Some(core) = core_xml {
        parts.push(("docProps/core.xml", core.as_bytes().to_vec()));
    }
    if let Some(comments) = comments_xml {
        parts.push(("word/comments.xml", comments.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    zip_archive(&refs)
}

fn build_xlsx(sheet_name: &str, rows: &[Vec<&str>], core_xml: Option<&str>) -> Vec<u8> {
    let mut sheet_data = String::new();
    for (r_idx, row) in rows.iter().enumerate() {
        sheet_data.push_str(&format!(r#"<row r="{}">"#, r_idx + 1));
        for (c_idx, value) in row.iter().enumerate() {
            let col = char::from(b'A' + (c_idx as u8));
            let escaped = value
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            sheet_data.push_str(&format!(
                r#"<c r="{col}{}" t="inlineStr"><is><t xml:space="preserve">{escaped}</t></is></c>"#,
                r_idx + 1
            ));
        }
        sheet_data.push_str("</row>");
    }
    let workbook = format!(
        r#"<workbook xmlns="{S_NS}" xmlns:r="{R_NS}"><sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets></workbook>"#
    );
    let wb_rels = format!(
        r#"<Relationships xmlns="{PKG_RELS_NS}"><Relationship Id="rId1" Type="{R_NS}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#
    );
    let sheet =
        format!(r#"<worksheet xmlns="{S_NS}"><sheetData>{sheet_data}</sheetData></worksheet>"#);
    let mut parts: Vec<(&str, Vec<u8>)> = vec![
        ("xl/workbook.xml", workbook.into_bytes()),
        ("xl/_rels/workbook.xml.rels", wb_rels.into_bytes()),
        ("xl/worksheets/sheet1.xml", sheet.into_bytes()),
    ];
    if let Some(core) = core_xml {
        parts.push(("docProps/core.xml", core.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    zip_archive(&refs)
}

fn build_odt(auto_styles: &str, body: &str, meta_xml: Option<&str>) -> Vec<u8> {
    let content = format!(
        r#"<office:document-content {ODF_NS}><office:automatic-styles>{auto_styles}</office:automatic-styles><office:body><office:text>{body}</office:text></office:body></office:document-content>"#
    );
    let mut parts: Vec<(&str, Vec<u8>)> = vec![
        (
            "mimetype",
            b"application/vnd.oasis.opendocument.text".to_vec(),
        ),
        ("content.xml", content.into_bytes()),
    ];
    if let Some(meta) = meta_xml {
        parts.push(("meta.xml", meta.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    zip_archive(&refs)
}

fn build_ods(sheet_name: &str, rows: &[&[&str]], meta_xml: Option<&str>) -> Vec<u8> {
    let mut rows_xml = String::new();
    for row in rows {
        rows_xml.push_str("<table:table-row>");
        for cell in *row {
            rows_xml.push_str(&format!(
                "<table:table-cell><text:p>{cell}</text:p></table:table-cell>"
            ));
        }
        rows_xml.push_str("</table:table-row>");
    }
    let content = format!(
        r#"<office:document-content {ODF_NS}><office:body><office:spreadsheet><table:table table:name="{sheet_name}">{rows_xml}</table:table></office:spreadsheet></office:body></office:document-content>"#
    );
    let mut parts: Vec<(&str, Vec<u8>)> = vec![
        (
            "mimetype",
            b"application/vnd.oasis.opendocument.spreadsheet".to_vec(),
        ),
        ("content.xml", content.into_bytes()),
    ];
    if let Some(meta) = meta_xml {
        parts.push(("meta.xml", meta.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    zip_archive(&refs)
}

fn build_odp(pages_xml: &str, meta_xml: Option<&str>) -> Vec<u8> {
    let content = format!(
        r#"<office:document-content {ODF_NS}><office:body><office:presentation>{pages_xml}</office:presentation></office:body></office:document-content>"#
    );
    let mut parts: Vec<(&str, Vec<u8>)> = vec![
        (
            "mimetype",
            b"application/vnd.oasis.opendocument.presentation".to_vec(),
        ),
        ("content.xml", content.into_bytes()),
    ];
    if let Some(meta) = meta_xml {
        parts.push(("meta.xml", meta.as_bytes().to_vec()));
    }
    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    zip_archive(&refs)
}

#[test]
fn gate_pptx_styles_escapes_notes_tables_links_and_metadata() {
    let slide1 = format!(
        concat!(
            r#"<p:sld xmlns:p="{P_NS}" xmlns:a="{A_NS}" xmlns:r="{R_NS}"><p:cSld><p:spTree>"#,
            r#"<p:sp><p:nvSpPr><p:cNvPr id="1" name="Title"/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>"#,
            r#"<p:spPr><a:xfrm><a:off x="0" y="10"/></a:xfrm></p:spPr>"#,
            r#"<p:txBody><a:p><a:r><a:t>Inline Formatting &amp; Special Symbols</a:t></a:r></a:p></p:txBody></p:sp>"#,
            r#"<p:sp><p:nvSpPr><p:cNvPr id="2" name="Body"/><p:nvPr/></p:nvSpPr>"#,
            r#"<p:spPr><a:xfrm><a:off x="0" y="20"/></a:xfrm></p:spPr>"#,
            r#"<p:txBody>"#,
            r#"<a:p>"#,
            r#"<a:r><a:rPr b="1"/><a:t>Important: </a:t></a:r>"#,
            r#"<a:r><a:rPr i="1"/><a:t>highlighted metric</a:t></a:r>"#,
            r#"<a:r><a:t> uses Option&lt;Vec&lt;String&gt;&gt; with *wildcards*, </a:t></a:r>"#,
            r#"<a:r><a:rPr strike="sngStrike"/><a:t>legacy</a:t></a:r>"#,
            r#"<a:r><a:t> and </a:t></a:r>"#,
            r#"<a:r><a:rPr><a:latin typeface="Fira Code"/></a:rPr><a:t>parse_deck()</a:t></a:r>"#,
            r#"<a:r><a:t> | </a:t></a:r>"#,
            r#"<a:r><a:rPr><a:hlinkClick r:id="rWeb"/></a:rPr><a:t>Spec Docs</a:t></a:r>"#,
            r#"<a:r><a:t> and </a:t></a:r>"#,
            r#"<a:r><a:rPr><a:hlinkClick r:id="rJs"/></a:rPr><a:t>unsafe action</a:t></a:r>"#,
            r#"</a:p>"#,
            r#"<a:p><a:r><a:t># Hash prefix line and 1. literal numbering.</a:t></a:r></a:p>"#,
            r#"</p:txBody></p:sp>"#,
            r#"<p:graphicFrame><p:xfrm><a:off x="0" y="40"/></p:xfrm><a:graphic><a:graphicData><a:tbl>"#,
            r#"<a:tr><a:tc><a:txBody><a:p><a:r><a:rPr b="1"/><a:t>Field</a:t></a:r></a:p></a:txBody></a:tc>"#,
            r#"<a:tc><a:txBody><a:p><a:r><a:rPr b="1"/><a:t>Payload</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"#,
            r#"<a:tr><a:tc><a:txBody><a:p><a:r><a:t>Markup</a:t></a:r></a:p></a:txBody></a:tc>"#,
            r#"<a:tc><a:txBody><a:p><a:r><a:t>&lt;script&gt; &amp; `code` *star* | pipe</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"#,
            r#"</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"#,
            r#"</p:spTree></p:cSld></p:sld>"#,
        ),
        P_NS = P_NS,
        A_NS = A_NS,
        R_NS = R_NS,
    );
    let slide1_rels = format!(
        concat!(
            r#"<Relationships xmlns="{PKG_RELS_NS}">"#,
            r#"<Relationship Id="rWeb" Type="{R_NS}/hyperlink" Target="https://example.test/spec" TargetMode="External"/>"#,
            r#"<Relationship Id="rJs" Type="{R_NS}/hyperlink" Target="javascript:alert(1)" TargetMode="External"/>"#,
            r#"<Relationship Id="rNotes" Type="{R_NS}/notesSlide" Target="../notesSlides/notesSlide1.xml"/>"#,
            r#"</Relationships>"#,
        ),
        PKG_RELS_NS = PKG_RELS_NS,
        R_NS = R_NS,
    );
    let notes1 = format!(
        concat!(
            r#"<p:notes xmlns:p="{P_NS}" xmlns:a="{A_NS}"><p:cSld><p:spTree>"#,
            r#"<p:sp><p:nvSpPr><p:cNvPr id="1" name="Notes"/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>"#,
            r#"<p:txBody><a:p><a:r><a:rPr i="1"/><a:t>Speaker</a:t></a:r><a:r><a:t> note with Result&lt;T&gt;.</a:t></a:r></a:p>"#,
            r#"<a:p><a:r><a:t># literal note prefix</a:t></a:r></a:p></p:txBody></p:sp>"#,
            r#"</p:spTree></p:cSld></p:notes>"#,
        ),
        P_NS = P_NS,
        A_NS = A_NS,
    );
    let core = ooxml_core_xml(
        "Formatting Edge Cases",
        "Ada Lovelace",
        "2026-01-15T00:00:00Z",
    );
    let bytes = build_pptx(
        &[(&slide1, Some(&slide1_rels), Some(&notes1))],
        Some(&core),
        None,
    );
    let doc = extract_synthetic("styles_gate.pptx", &bytes);

    assert_eq!(doc.metadata["title"], "Formatting Edge Cases");
    assert_eq!(
        doc.metadata["document_meta"]["authors"],
        json!(["Ada Lovelace"])
    );
    assert_eq!(doc.metadata["document_meta"]["date"], "2026-01-15");

    assert!(doc.markdown.contains("**Important:** *highlighted metric*"));
    assert!(doc.markdown.contains(r"Option\<Vec\<String>>"));
    assert!(doc.markdown.contains(r"\*wildcards\*"));
    assert!(doc.markdown.contains("~~legacy~~"));
    assert!(doc.markdown.contains("`parse_deck()`"));
    assert!(
        doc.markdown
            .contains("[Spec Docs](https://example.test/spec)")
    );
    assert!(!doc.markdown.contains("javascript:"));
    assert!(
        doc.markdown
            .contains(r"\# Hash prefix line and 1. literal numbering.")
    );
    assert!(
        doc.markdown
            .contains(r"| Markup | \<script> & \`code\` \*star\* \| pipe |")
    );
    assert!(
        doc.markdown
            .contains("### Notes:\n*Speaker* note with Result\\<T>.\n\\# literal note prefix")
    );

    // Parse with CommonMark + GFM tables/strikethrough to verify exact AST semantics:
    // only 2 headings (# slide title and ### Notes:), zero raw HTML tags swallowing `<Vec<String>>` or `<script>`.
    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH;
    let mut headings = Vec::new();
    let mut in_heading = None;
    let mut heading_buf = String::new();
    let mut plain = String::new();
    for event in Parser::new_ext(&doc.markdown, opts) {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                in_heading = Some(level);
                heading_buf.clear();
            }
            Event::End(TagEnd::Heading(_)) => {
                headings.push((in_heading.take().unwrap(), heading_buf.clone()));
            }
            Event::Text(t) | Event::Code(t) => {
                if in_heading.is_some() {
                    heading_buf.push_str(&t);
                }
                plain.push_str(&t);
            }
            Event::InlineHtml(h) | Event::Html(h) => {
                assert!(
                    h.trim().starts_with("<!--"),
                    "unexpected raw HTML in PPTX output: {h:?}"
                );
            }
            _ => {}
        }
    }
    assert_eq!(
        headings,
        vec![
            (
                HeadingLevel::H1,
                "Inline Formatting & Special Symbols".into()
            ),
            (HeadingLevel::H3, "Notes:".into()),
        ],
        "literal `# Hash prefix` must never become a Markdown heading"
    );
    assert!(plain.contains("Option<Vec<String>>"), "{plain}");
    assert!(plain.contains("<script> & `code` *star* | pipe"), "{plain}");
}

#[test]
fn gate_office_odf_rtf_title_and_author_metadata_and_frontmatter() {
    let docx_bytes = build_docx(
        r#"<w:p><w:r><w:t>DOCX body.</w:t></w:r></w:p>"#,
        Some(&ooxml_core_xml(
            "Architecture Spec",
            "Grace Hopper",
            "2026-02-01T00:00:00Z",
        )),
        None,
    );
    let pptx_bytes = build_pptx(
        &[(
            &format!(
                r#"<p:sld xmlns:p="{P_NS}" xmlns:a="{A_NS}"><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="1" name="T"/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody><a:p><a:r><a:t>Deck</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#
            ),
            None,
            None,
        )],
        Some(&ooxml_core_xml(
            "Roadmap Deck",
            "Katherine Johnson",
            "2026-02-02T00:00:00Z",
        )),
        None,
    );
    let xlsx_bytes = build_xlsx(
        "Summary",
        &[vec!["Metric", "Value"], vec!["Latency", "12"]],
        Some(&ooxml_core_xml(
            "Operations Workbook",
            "Ops Team",
            "2026-02-03T00:00:00Z",
        )),
    );
    let odt_bytes = build_odt(
        "",
        "<text:p>ODT body.</text:p>",
        Some(&odf_meta_xml(
            "开放文档指南",
            "张伟",
            Some("张伟"),
            "2026-02-04T00:00:00Z",
        )),
    );
    let ods_bytes = build_ods(
        "Sales",
        &[&["Region", "Total"], &["North", "100"]],
        Some(&odf_meta_xml(
            "ODS Sales",
            "Finance Team",
            Some("Finance Team"),
            "2026-02-05T00:00:00Z",
        )),
    );
    let odp_bytes = build_odp(
        r#"<draw:page><draw:frame><draw:text-box><text:p>Slide text</text:p></draw:text-box></draw:frame></draw:page>"#,
        Some(&odf_meta_xml(
            "ODP Deck",
            "Initial Creator Only",
            None,
            "2026-02-06T00:00:00Z",
        )),
    );
    let rtf_bytes = br"{\rtf1\ansi\ansicpg1252\uc1{\info{\title RTF Overview}{\author \u24352?\u20255?}{\creatim\yr2026\mo2\dy7}}{\pard Body paragraph.\par}}".to_vec();

    let cases: Vec<(&str, Vec<u8>, &str, &str, &str)> = vec![
        (
            "spec.docx",
            docx_bytes,
            "Architecture Spec",
            "Grace Hopper",
            "2026-02-01",
        ),
        (
            "deck.pptx",
            pptx_bytes,
            "Roadmap Deck",
            "Katherine Johnson",
            "2026-02-02",
        ),
        (
            "ops.xlsx",
            xlsx_bytes,
            "Operations Workbook",
            "Ops Team",
            "2026-02-03",
        ),
        ("guide.odt", odt_bytes, "开放文档指南", "张伟", "2026-02-04"),
        (
            "sales.ods",
            ods_bytes,
            "ODS Sales",
            "Finance Team",
            "2026-02-05",
        ),
        (
            "brief.odp",
            odp_bytes,
            "ODP Deck",
            "Initial Creator Only",
            "2026-02-06",
        ),
        ("notes.rtf", rtf_bytes, "RTF Overview", "张伟", "2026-02-07"),
    ];

    let cfg = Value::Object(Default::default());
    for (filename, bytes, expected_title, expected_author, expected_date) in cases {
        let mut doc = extract_synthetic(filename, &bytes);
        assert_eq!(doc.metadata["title"], expected_title, "{filename}");
        assert_eq!(
            doc.metadata["document_meta"]["authors"],
            json!([expected_author]),
            "{filename}"
        );
        assert_eq!(
            doc.metadata["document_meta"]["date"], expected_date,
            "{filename}"
        );
        let prepared = output::prepare(filename, filename, &mut doc, &cfg);
        assert_eq!(prepared.frontmatter["title"], expected_title, "{filename}");
        assert_eq!(
            prepared.frontmatter["authors"],
            json!([expected_author]),
            "{filename}"
        );
        assert_eq!(prepared.frontmatter["date"], expected_date, "{filename}");
    }
}

#[test]
fn gate_docx_adjacent_bold_code_coalescing_reconstructs_words_intact() {
    // Reproduces the `pandoc_docx_normalize` font-switch + `_GoBack` bookmark structure.
    let body = concat!(
        r#"<w:p>"#,
        r#"<w:r><w:rPr><w:b/></w:rPr><w:t>Thes</w:t></w:r>"#,
        r#"<w:r><w:rPr><w:rFonts w:ascii="Andale Mono" w:hAnsi="Andale Mono"/><w:b/></w:rPr><w:t xml:space="preserve">e </w:t></w:r>"#,
        r#"<w:r><w:rPr><w:b/><w:i/></w:rPr><w:t xml:space="preserve">are </w:t></w:r>"#,
        r#"<w:bookmarkStart w:id="0" w:name="_GoBack"/>"#,
        r#"<w:r><w:rPr><w:b/><w:i/><w:strike/></w:rPr><w:t>different</w:t></w:r>"#,
        r#"<w:bookmarkEnd w:id="0"/>"#,
        r#"<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve"> fonts.</w:t></w:r>"#,
        r#"</w:p>"#,
    );
    let doc = extract_synthetic("normalize.docx", &build_docx(body, None, None));
    assert_eq!(doc.markdown, "**Thes`e` *are ~~different~~* fonts.**");
    assert!(!doc.markdown.contains("****"), "{}", doc.markdown);

    let mut plain = String::new();
    for event in Parser::new_ext(&doc.markdown, Options::ENABLE_STRIKETHROUGH) {
        if let Event::Text(t) | Event::Code(t) = event {
            assert!(!t.contains("**"), "stray emphasis marker in {t:?}");
            plain.push_str(&t);
        }
    }
    assert_eq!(plain, "These are different fonts.");
}

#[test]
fn gate_xlsx_table_symmetric_backticks_and_pipes() {
    let bytes = build_xlsx(
        "Escapes",
        &[
            vec!["Field", "Payload", "Expected"],
            vec!["Pipe", "alpha | beta | gamma", "escaped pipe"],
            vec!["Multiline", "Line one\nLine two", "single row"],
            vec!["Markup", "<script> & `code` *star*", "literal text"],
        ],
        None,
    );
    let doc = extract_synthetic("escapes.xlsx", &bytes);
    assert!(
        doc.markdown
            .contains(r"| Markup | \<script> & \`code\` \*star\* | literal text |"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown
            .contains(r"| Pipe | alpha \| beta \| gamma | escaped pipe |"),
        "{}",
        doc.markdown
    );
    assert!(
        doc.markdown
            .contains("| Multiline | Line one<br>Line two | single row |"),
        "{}",
        doc.markdown
    );
    for event in Parser::new_ext(&doc.markdown, Options::ENABLE_TABLES) {
        if let Event::InlineHtml(h) | Event::Html(h) = event {
            assert!(
                !h.to_ascii_lowercase().contains("<script"),
                "unescaped <script> raw HTML in table cell: {h:?}"
            );
        }
    }
}

#[test]
fn gate_odt_and_docx_security_traversal_and_hidden_content_policy() {
    // ODT: relative image traversal `../../secret.jpg` stripped, `text:display="none"`
    // hidden span omitted, `office:annotation` review comment excluded with warning,
    // and DOCTYPE in `meta.xml` safely rejected.
    let odt_styles = r#"<style:style style:name="HiddenText" style:family="text"><style:text-properties text:display="none"/></style:style>"#;
    let odt_body = concat!(
        r#"<text:p>Visible paragraph.<text:span text:style-name="HiddenText">SECRET_HIDDEN_ODT</text:span>"#,
        r#"<office:annotation><dc:creator>Reviewer</dc:creator><text:p>PRIVATE_REVIEW_COMMENT</text:p></office:annotation></text:p>"#,
        r#"<text:p><draw:frame><draw:image xlink:href="../../secret.jpg"/></draw:frame></text:p>"#,
    );
    let odt_doctype_meta = "<!DOCTYPE x [<!ENTITY leak 'LEAKED'>]><office:document-meta><office:meta><dc:title>&leak;</dc:title></office:meta></office:document-meta>";
    let odt_doc = extract_synthetic(
        "security.odt",
        &build_odt(odt_styles, odt_body, Some(odt_doctype_meta)),
    );
    assert!(odt_doc.markdown.contains("Visible paragraph."));
    assert!(!odt_doc.markdown.contains("SECRET_HIDDEN_ODT"));
    assert!(!odt_doc.markdown.contains("PRIVATE_REVIEW_COMMENT"));
    assert!(!odt_doc.markdown.contains("../../secret.jpg"));
    assert!(!odt_doc.metadata.contains_key("title"));
    assert!(
        odt_doc
            .warnings
            .iter()
            .any(|w| w.contains("1 review comment")),
        "{:?}",
        odt_doc.warnings
    );

    // DOCX: `<w:vanish/>` hidden run omitted and `word/comments.xml` excluded with warning.
    let docx_body = concat!(
        r#"<w:p><w:r><w:t xml:space="preserve">Public </w:t></w:r>"#,
        r#"<w:r><w:rPr><w:vanish/></w:rPr><w:t>SECRET_VANISH_DOCX</w:t></w:r>"#,
        r#"<w:r><w:t>summary.</w:t></w:r></w:p>"#,
    );
    let docx_comments = format!(
        r#"<w:comments xmlns:w="{W_NS}"><w:comment w:id="0" w:author="Auditor"><w:p><w:r><w:t>CONFIDENTIAL_DOCX_COMMENT</w:t></w:r></w:p></w:comment></w:comments>"#
    );
    let docx_doc = extract_synthetic(
        "security.docx",
        &build_docx(docx_body, None, Some(&docx_comments)),
    );
    assert_eq!(docx_doc.markdown, "Public summary.");
    assert!(!docx_doc.markdown.contains("SECRET_VANISH_DOCX"));
    assert!(!docx_doc.markdown.contains("CONFIDENTIAL_DOCX_COMMENT"));
    assert!(
        docx_doc
            .warnings
            .iter()
            .any(|w| w.contains("1 review comment")),
        "{:?}",
        docx_doc.warnings
    );
}

#[test]
fn gate_xml_intraword_underscores_preserved_and_xxe_rejected() {
    let xml = concat!(
        r#"<catalog><item item_id="sku_01"><name>Product_0</name>"#,
        r#"<note>Keep order_item_42 and escape _emphasized_ tokens.</note></item></catalog>"#,
    );
    let doc = extract_synthetic("catalog.xml", xml.as_bytes());
    let outline = doc.markdown.split_once("\n\n```xml").unwrap().0;
    assert!(outline.contains("item_id: sku_01"), "{outline}");
    assert!(outline.contains("Product_0"), "{outline}");
    assert!(outline.contains("order_item_42"), "{outline}");
    assert!(outline.contains(r"\_emphasized\_"), "{outline}");

    let dir = tempfile::tempdir().unwrap();
    let xxe_path = dir.path().join("xxe.xml");
    std::fs::write(
        &xxe_path,
        b"<!DOCTYPE a [<!ENTITY x SYSTEM 'file:///etc/passwd'>]><a>&x;</a>",
    )
    .unwrap();
    assert!(extract(&xxe_path).is_err());
}

fn gen_pptx_scaled(slide_count: usize) -> Vec<u8> {
    let slide_xmls: Vec<String> = (0..slide_count)
        .map(|i| {
            format!(
                concat!(
                    r#"<p:sld xmlns:p="{P_NS}" xmlns:a="{A_NS}" xmlns:r="{R_NS}"><p:cSld><p:spTree>"#,
                    r#"<p:sp><p:nvSpPr><p:cNvPr id="1" name="T"/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>"#,
                    r#"<p:txBody><a:p><a:r><a:t>Slide {i} Overview</a:t></a:r></a:p></p:txBody></p:sp>"#,
                    r#"<p:sp><p:nvSpPr><p:cNvPr id="2" name="B"/><p:nvPr/></p:nvSpPr>"#,
                    r#"<p:spPr><a:xfrm><a:off x="0" y="20"/></a:xfrm></p:spPr>"#,
                    r#"<p:txBody>"#,
                    r#"<a:p><a:r><a:rPr b="1"/><a:t>Item {i}: </a:t></a:r>"#,
                    r#"<a:r><a:rPr i="1"/><a:t>metric</a:t></a:r>"#,
                    r#"<a:r><a:t> Option&lt;Vec&lt;T&gt;&gt; *wild* `code`</a:t></a:r></a:p>"#,
                    r#"<a:p><a:r><a:t># literal hash {i}</a:t></a:r></a:p>"#,
                    r#"</p:txBody></p:sp>"#,
                    r#"</p:spTree></p:cSld></p:sld>"#,
                ),
                P_NS = P_NS,
                A_NS = A_NS,
                R_NS = R_NS,
                i = i,
            )
        })
        .collect();
    let specs: Vec<(&str, Option<&str>, Option<&str>)> = slide_xmls
        .iter()
        .map(|s| (s.as_str(), None, None))
        .collect();
    let core = ooxml_core_xml("Scaled Deck", "Bench Author", "2026-01-15T00:00:00Z");
    build_pptx(&specs, Some(&core), None)
}

fn gen_docx_scaled(para_count: usize) -> Vec<u8> {
    let mut body = String::with_capacity(para_count * 240);
    for i in 0..para_count {
        body.push_str(&format!(
            concat!(
                r#"<w:p>"#,
                r#"<w:r><w:rPr><w:b/></w:rPr><w:t>Unit{i}</w:t></w:r>"#,
                r#"<w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:b/></w:rPr><w:t xml:space="preserve">_id </w:t></w:r>"#,
                r#"<w:r><w:rPr><w:b/><w:i/></w:rPr><w:t xml:space="preserve">active </w:t></w:r>"#,
                r#"<w:r><w:rPr><w:b/><w:i/><w:strike/></w:rPr><w:t>old</w:t></w:r>"#,
                r#"<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve"> value.</w:t></w:r>"#,
                r#"</w:p>"#,
            ),
            i = i,
        ));
    }
    let core = ooxml_core_xml("Scaled Docx", "Bench Author", "2026-01-15T00:00:00Z");
    build_docx(&body, Some(&core), None)
}

fn gen_xlsx_scaled(row_count: usize) -> Vec<u8> {
    let mut rows: Vec<Vec<String>> = Vec::with_capacity(row_count + 1);
    rows.push(vec!["Key".into(), "Payload".into(), "Note".into()]);
    for i in 0..row_count {
        rows.push(vec![
            format!("Row_{i}"),
            format!("<tag> & `val_{i}` *star* | {i}"),
            format!("Line A\nLine B {i}"),
        ]);
    }
    let borrowed: Vec<Vec<&str>> = rows
        .iter()
        .map(|r| r.iter().map(String::as_str).collect())
        .collect();
    let core = ooxml_core_xml("Scaled Sheet", "Bench Author", "2026-01-15T00:00:00Z");
    build_xlsx("Data", &borrowed, Some(&core))
}

fn gen_rtf_scaled(para_count: usize) -> Vec<u8> {
    let mut out = String::with_capacity(para_count * 96 + 128);
    out.push_str(
        r"{\rtf1\ansi\ansicpg1252\uc1{\info{\title Scaled RTF}{\author \u24352?\u20255?}}",
    );
    for i in 0..para_count {
        out.push_str(&format!(
            r"{{\pard Item {i} with {{\b bold}} and {{\i italic}} content.\par}}"
        ));
    }
    out.push('}');
    out.into_bytes()
}

fn extract_with_deadline(
    label: &str,
    path: std::path::PathBuf,
    max_output_bytes: usize,
    deadline: Duration,
) -> Duration {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("office-perf-{label}"))
        .spawn(move || {
            let started = Instant::now();
            let result = extract(&path);
            let elapsed = started.elapsed();
            let _ = tx.send((result, elapsed));
        })
        .expect("spawn office perf worker thread");

    match rx.recv_timeout(deadline) {
        Ok((Ok(doc), elapsed)) => {
            assert!(
                doc.markdown.len() <= max_output_bytes,
                "output cap exceeded on {label}: {} > {max_output_bytes}",
                doc.markdown.len()
            );
            assert!(!doc.markdown.trim().is_empty(), "empty output on {label}");
            elapsed
        }
        Ok((Err(err), elapsed)) => {
            panic!("extract errored on {label} after {elapsed:?}: {err}");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("extract exceeded deadline {deadline:?} on {label}");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("office perf worker thread panicked on {label}");
        }
    }
}

/// Interleaved ABBA `N`-vs-`2N` linear scaling gate (matching `html_perf_stress.rs`).
/// Warmup `(N, 2N)` followed by 5 alternating pairs `(N, 2N), (2N, N), ...`,
/// checking median `t_2n / max(t_n, 8ms) <= 3.30`.
fn assert_office_linear_scaling(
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
    let _ = extract_with_deadline(&label_n, path_n.clone(), max_output_bytes, deadline);
    let _ = extract_with_deadline(&label_2n, path_2n.clone(), max_output_bytes, deadline);

    let floor = Duration::from_millis(8);
    let mut pairs = Vec::with_capacity(5);
    let mut ratios = Vec::with_capacity(5);
    for pair_idx in 0..5 {
        let (t_n, t_2n) = if pair_idx % 2 == 0 {
            let t_n = extract_with_deadline(&label_n, path_n.clone(), max_output_bytes, deadline);
            let t_2n =
                extract_with_deadline(&label_2n, path_2n.clone(), max_output_bytes, deadline);
            (t_n, t_2n)
        } else {
            let t_2n =
                extract_with_deadline(&label_2n, path_2n.clone(), max_output_bytes, deadline);
            let t_n = extract_with_deadline(&label_n, path_n.clone(), max_output_bytes, deadline);
            (t_n, t_2n)
        };
        let ratio = t_2n.as_secs_f64() / t_n.max(floor).as_secs_f64();
        pairs.push((t_n, t_2n, ratio));
        ratios.push(ratio);
    }
    ratios.sort_by(f64::total_cmp);
    let median_ratio = ratios[ratios.len() / 2];
    assert!(
        median_ratio <= 3.3,
        "super-linear growth on {label}: N ({} B), 2N ({} B), median paired ratio {median_ratio:.2}x > 3.30x (pairs: {pairs:?})",
        bytes_n.len(),
        bytes_2n.len()
    );
}

#[test]
fn gate_office_interleaved_abba_linear_scaling() {
    let deadline = Duration::from_secs(10);
    assert_office_linear_scaling(
        "pptx-styled",
        "pptx",
        &gen_pptx_scaled(40),
        &gen_pptx_scaled(80),
        512 * 1024,
        deadline,
    );
    assert_office_linear_scaling(
        "docx-coalesced",
        "docx",
        &gen_docx_scaled(200),
        &gen_docx_scaled(400),
        512 * 1024,
        deadline,
    );
    assert_office_linear_scaling(
        "xlsx-escaped",
        "xlsx",
        &gen_xlsx_scaled(250),
        &gen_xlsx_scaled(500),
        512 * 1024,
        deadline,
    );
    assert_office_linear_scaling(
        "rtf-info-styled",
        "rtf",
        &gen_rtf_scaled(300),
        &gen_rtf_scaled(600),
        512 * 1024,
        deadline,
    );
}
