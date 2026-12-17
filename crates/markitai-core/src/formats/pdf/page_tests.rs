//! Authored page streams exercise the extraction/assembly boundary without OCR.
use super::*;
use lopdf::dictionary;

const NATIVE: &str = "Visible native paragraph retained exactly while other pages require OCR.";
const LIMITATION: &str = crate::pdf_media::IMAGE_PLACEMENT;

fn fixture(streams: &[String], masked_image: bool) -> (Vec<u8>, String) {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let mut image = Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 1,
            "Height" => 1, "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8
        },
        vec![255, 0, 0],
    );
    if masked_image {
        image
            .dict
            .set("Mask", vec![Object::Integer(0), Object::Integer(0)]);
    }
    let image_id = pdf.add_object(image);
    let mut kids = Vec::new();
    for stream in streams {
        let mut resources = dictionary! { "Font" => dictionary! { "F1" => font } };
        if stream.contains("/Im Do") {
            resources.set("XObject", dictionary! { "Im" => image_id });
        }
        let content = pdf.add_object(Stream::new(Dictionary::new(), stream.as_bytes().to_vec()));
        kids.push(Object::Reference(pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Resources" => resources,
            "Contents" => content
        })));
    }
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    let info = pdf.add_object(dictionary! { "Title" => Object::string_literal("  Typed pages  ") });
    pdf.trailer.set("Root", catalog);
    pdf.trailer.set("Info", info);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();
    (
        bytes,
        format!("pdf-image-{}-{}.png", image_id.0, image_id.1),
    )
}

fn text(value: &str) -> String {
    format!("BT /F1 12 Tf 1 0 0 1 40 700 Tm ({value}) Tj ET")
}

#[test]
fn typed_pages_keep_body_metadata_asset_deduplication_and_default_markers() {
    let (bytes, name) = fixture(
        &[
            text(NATIVE),
            String::new(),
            "/Im Do".into(),
            "/Im Do".into(),
        ],
        false,
    );
    let pages = extract_pages(&bytes).unwrap();
    assert_eq!(pages.pages.len(), 4);
    assert!(pages.document.markdown.is_empty());
    assert_eq!(pages.document.metadata["title"], "Typed pages");
    assert_eq!(pages.document.metadata["converter"], "pdf-inspector");
    assert_eq!(pages.document.assets.len(), 1);
    assert_eq!(pages.document.assets[0].name, name);
    let image = image::load_from_memory(&pages.document.assets[0].bytes)
        .unwrap()
        .to_rgb8();
    assert_eq!(image.dimensions(), (1, 1));
    assert_eq!(image.as_raw(), &[255, 0, 0]);
    assert!(pages.pages[0].markdown.contains(NATIVE));
    assert!(!pages.pages[0].needs_ocr);
    assert!(pages.pages[0].asset_names.is_empty());
    assert!(pages.pages[1].needs_ocr || pages.pages[1].markdown.trim().is_empty());
    for (index, page) in pages.pages.iter().enumerate() {
        assert_eq!(page.number, index + 1);
        assert!(!page.markdown.contains("<!-- Page number:"));
        assert!(!page.markdown.contains(".markitai/assets/"));
        assert!(!page.ocr_completed);
        assert!(page.asset_ocr.is_empty());
        assert!(page.screenshot_name.is_none());
    }
    assert_eq!(
        pages.pages[2].asset_names.as_slice(),
        std::slice::from_ref(&name)
    );
    assert_eq!(
        pages.pages[3].asset_names.as_slice(),
        std::slice::from_ref(&name)
    );
    let native_body = pages.pages[0].markdown.trim().to_owned();
    let document = pages.finish().unwrap();
    assert!(document.markdown.starts_with(&format!(
        "<!-- Page number: 1 -->\n\n{native_body}\n\n<!-- Page number: 2 -->"
    )));
    assert_eq!(document.markdown.matches("<!-- Page number:").count(), 4);
    assert_eq!(
        document
            .markdown
            .matches(&format!(".markitai/assets/{name}"))
            .count(),
        2
    );
    assert_eq!(document.assets.len(), 1);
    // The pictures of pages without text are their scans: nothing is placed
    // after a text of theirs, so the placement notice is not given.
    assert!(
        !document
            .warnings
            .iter()
            .any(|warning| warning == LIMITATION)
    );
    // One warning for the pages of one reason, as ranges, out of the
    // document's pages.
    assert_eq!(
        document
            .warnings
            .iter()
            .filter(|warning| warning.contains("native text was not recovered"))
            .collect::<Vec<_>>(),
        [
            "PDF pages 2–4 (3 of 4): native text was not recovered (empty native text extraction); OCR is required to read them. Run again with --ocr."
        ],
        "{:?}",
        document.warnings
    );
}

#[test]
fn blank_and_unextractable_image_pages_are_available_before_default_finish_fails() {
    for stream in [String::new(), "/Im Do".into()] {
        let (bytes, _) = fixture(&[stream], true);
        let pages = extract_pages(&bytes).unwrap();
        assert_eq!(pages.pages.len(), 1);
        assert!(pages.pages[0].needs_ocr || pages.pages[0].markdown.trim().is_empty());
        assert!(pages.document.assets.is_empty());
        assert!(
            !pages
                .document
                .warnings
                .iter()
                .any(|warning| warning.contains("OCR is required"))
        );
        let message = pages.finish().unwrap_err().to_string();
        assert!(message.contains("no reliable native text or extractable images"));
        // A document whose every page needs OCR is said to be scanned.
        assert!(
            message.contains("PDF is scanned: 1 of 1 page has no readable text (page 1); run again with --ocr to read it."),
            "{message}"
        );
        assert!(!message.contains("native text was not recovered"));
        assert!(!message.contains(LIMITATION));
        assert_eq!(extract(&bytes).unwrap_err().to_string(), message);
    }
    let (bytes, _) = fixture(&["/Im Do".into()], false);
    let pages = extract_pages(&bytes).unwrap();
    assert_eq!(pages.document.assets.len(), 1);
    assert!(
        pages.finish().is_ok(),
        "an extractable image preserves default success"
    );
}

#[test]
fn recovering_one_page_retains_native_body_and_inspection_warning_order() {
    let (bytes, _) = fixture(&[text(NATIVE), "/Im Do".into(), "/Im Do".into()], true);
    let mut pages = extract_pages(&bytes).unwrap();
    let native = pages.pages[0].markdown.clone();
    assert_eq!(
        pages
            .document
            .warnings
            .iter()
            .filter(|warning| warning.contains("was not extracted"))
            .count(),
        1
    );
    pages.pages[1].markdown = "Recovered raster text.".into();
    pages.pages[1].needs_ocr = false;
    pages.pages[1].ocr_completed = true;
    pages
        .document
        .metadata
        .insert("ocr_used".into(), true.into());
    pages
        .document
        .warnings
        .push("Explicit caller diagnostic.".into());
    let document = pages.finish().unwrap();
    assert!(document.markdown.contains(native.trim()));
    assert!(
        document
            .markdown
            .contains("<!-- Page number: 2 -->\n\nRecovered raster text.")
    );
    assert_eq!(document.metadata["ocr_used"], true);
    assert!(
        !document
            .warnings
            .iter()
            .any(|warning| warning.starts_with("PDF page 2: native text was not recovered"))
    );
    let image_warning = document
        .warnings
        .iter()
        .position(|warning| warning.contains("was not extracted"))
        .unwrap();
    let missing_warning = document
        .warnings
        .iter()
        .position(|warning| {
            warning == "PDF page 3 (1 of 3): native text was not recovered (empty native text extraction); OCR is required to read it. Run again with --ocr."
        })
        .unwrap();
    let caller_warning = document
        .warnings
        .iter()
        .position(|warning| warning == "Explicit caller diagnostic.")
        .unwrap();
    assert!(image_warning < missing_warning && missing_warning < caller_warning);
    // The image was not extracted, so none is out of place.
    assert!(document.assets.is_empty());
    assert_eq!(
        document.warnings.last().unwrap(),
        "Explicit caller diagnostic."
    );
}

#[test]
fn only_a_pdf_with_extracted_images_warns_about_their_placement() {
    let (bytes, _) = fixture(&[text(NATIVE)], false);
    let document = extract(&bytes).unwrap();
    assert!(document.assets.is_empty());
    assert!(
        !document
            .warnings
            .iter()
            .any(|warning| warning == LIMITATION),
        "{:?}",
        document.warnings
    );
    // A scanned page's picture is the page, not a picture after its text.
    let (bytes, _) = fixture(&[text(NATIVE), "/Im Do".into()], false);
    let document = extract(&bytes).unwrap();
    assert!(!document.assets.is_empty());
    assert!(
        !document
            .warnings
            .iter()
            .any(|warning| warning == LIMITATION),
        "{:?}",
        document.warnings
    );
    // A picture of a page of text that no position places follows the text.
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[0].asset_names = std::mem::take(&mut pages.pages[1].asset_names);
    let document = pages.finish().unwrap();
    assert!(
        document
            .warnings
            .iter()
            .any(|warning| warning == LIMITATION),
        "{:?}",
        document.warnings
    );
}

#[test]
fn default_missing_warning_precedes_inspection_failure_and_shared_image_is_not_retried() {
    let (bytes, _) = fixture(&[text(NATIVE), "/Im Do".into(), "/Im Do".into()], true);
    let document = extract(&bytes).unwrap();
    // The pages of one reason share one warning, where the first of them
    // stands: before the inspection warning of page 2's image.
    let missing = document
        .warnings
        .iter()
        .position(|warning| {
            warning == "PDF pages 2–3 (2 of 3): native text was not recovered (empty native text extraction); OCR is required to read them. Run again with --ocr."
        })
        .unwrap();
    let image = document
        .warnings
        .iter()
        .position(|warning| warning.contains("was not extracted"))
        .unwrap();
    assert!(missing < image, "{:?}", document.warnings);
    assert_eq!(
        document
            .warnings
            .iter()
            .filter(|warning| warning.contains("native text was not recovered"))
            .count(),
        1
    );
    assert_eq!(
        document
            .warnings
            .iter()
            .filter(|warning| warning.contains("was not extracted"))
            .count(),
        1
    );
}

#[test]
fn completed_blank_ocr_does_not_claim_another_ocr_attempt_is_required() {
    let (bytes, _) = fixture(&[String::new()], false);
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[0].needs_ocr = false;
    pages.pages[0].ocr_completed = true;
    pages
        .document
        .warnings
        .push("PDF page 1 (1 of 1): OCR found no text; it is blank in the output.".into());
    let document = pages.finish_with_media().unwrap();
    assert_eq!(document.markdown, "<!-- Page number: 1 -->");
    assert!(
        document
            .warnings
            .iter()
            .any(|warning| warning.contains("OCR found no text"))
    );
    assert!(
        !document
            .warnings
            .iter()
            .any(|warning| warning.contains("OCR is required"))
    );
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[0].needs_ocr = false;
    pages.pages[0].ocr_completed = true;
    assert!(
        pages.finish().is_err(),
        "the default empty-content guard is unchanged"
    );
}

#[test]
fn asset_ocr_is_appended_only_to_its_page_reference_without_changing_native_body() {
    let (bytes, name) = fixture(&[text(NATIVE), "/Im Do".into(), "/Im Do".into()], false);
    let mut pages = extract_pages(&bytes).unwrap();
    let native = pages.pages[0].markdown.clone();
    pages.pages[1]
        .asset_ocr
        .insert(name.clone(), " Recognized image words.\n".into());
    pages.pages[1]
        .asset_ocr
        .insert("not-a-page-asset.png".into(), "MUST NOT APPEAR".into());
    let document = pages.finish().unwrap();
    assert!(document.markdown.contains(native.trim()));
    assert!(document.markdown.contains(&format!("![Image on page 2](.markitai/assets/{name})\n\nRecognized image words.\n\n<!-- Page number: 3 -->")));
    assert_eq!(
        document.markdown.matches("Recognized image words.").count(),
        1
    );
    assert!(!document.markdown.contains("MUST NOT APPEAR"));
    assert_eq!(document.assets.len(), 1);
}

#[test]
fn visibility_routing_uses_inspected_graphics_state_even_when_native_text_survives() {
    let stream = format!("{} q 3 Tr {} Q", text(NATIVE), text("INVISIBLE TEXT"));
    let (bytes, _) = fixture(&[stream, text(NATIVE)], false);
    let pages = extract_pages(&bytes).unwrap();
    assert!(pages.pages[0].visibility_suspect);
    assert!(!pages.pages[1].visibility_suspect);
    assert!(pages.pages[0].markdown.contains(NATIVE));
    assert!(!pages.pages[0].markdown.contains("INVISIBLE TEXT"));
    let document = pages.finish().unwrap();
    assert!(
        document
            .warnings
            .iter()
            .any(|warning| warning.contains("invisible text rendering mode"))
    );
    assert!(document.markdown.contains(NATIVE));
}

/// A page's screenshot opens the page, right after its marker, for a page of
/// text and a scanned page alike, under its final published name; a scanned
/// page's picture, which the screenshot shows again, is left out.
#[test]
fn screenshot_comments_open_their_page_and_replace_a_scans_picture() {
    let pictured = format!("{}\n/Im Do", text(NATIVE));
    let (bytes, name) = fixture(&[pictured.clone(), "/Im Do".into()], false);
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[0].screenshot_name = Some("page-1.v2.jpg".into());
    pages.pages[1].screenshot_name = Some("page-2.jpg".into());
    pages.pages[0]
        .asset_ocr
        .insert(name.clone(), "Embedded image text.".into());
    let document = pages.finish_with_media().unwrap();
    let native = document.markdown.find(NATIVE).unwrap();
    assert!(document.markdown.starts_with(
        "<!-- Page number: 1 -->\n\n<!-- ![Page 1](.markitai/screenshots/page-1.v2.jpg) -->\n\n"
    ));
    let picture = document
        .markdown
        .find(&format!(
            "![Image on page 1](.markitai/assets/{name})\n\nEmbedded image text."
        ))
        .unwrap();
    assert!(native < picture, "{}", document.markdown);
    assert!(document.markdown.ends_with(
        "<!-- Page number: 2 -->\n\n<!-- ![Page 2](.markitai/screenshots/page-2.jpg) -->"
    ));
    assert_eq!(document.markdown.matches("<!-- ![Page ").count(), 2);
    assert!(!document.markdown.contains("Image on page 2"));
    // The picture page 1 still shows is kept; one only a scan showed goes.
    assert_eq!(document.assets.len(), 1);
    let (bytes, _) = fixture(&[text(NATIVE), "/Im Do".into()], false);
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[1].screenshot_name = Some("page-2.jpg".into());
    let document = pages.finish_with_media().unwrap();
    assert!(document.assets.is_empty());
    assert!(!document.markdown.contains(".markitai/assets/"));
    // Without its screenshot the scan is the page's only picture, and stays.
    let (bytes, name) = fixture(&[text(NATIVE), "/Im Do".into()], false);
    let document = extract_pages(&bytes).unwrap().finish_with_media().unwrap();
    assert!(document.markdown.ends_with(&format!(
        "<!-- Page number: 2 -->\n\n![Image on page 2](.markitai/assets/{name})"
    )));
}

#[test]
fn screenshot_basename_is_encoded_once_without_comment_or_uri_injection() {
    let (bytes, _) = fixture(&[String::new()], false);
    let mut pages = extract_pages(&bytes).unwrap();
    pages.pages[0].screenshot_name = Some("页 1(50%)-->?#\n.jpg".into());
    let document = pages.finish_with_media().unwrap();
    assert!(document.markdown.ends_with(
        "<!-- ![Page 1](.markitai/screenshots/%E9%A1%B5%201%2850%25%29--%3E%3F%23%0A.jpg) -->"
    ));
    assert_eq!(document.markdown.matches(" -->").count(), 2);
    assert!(!document.markdown.contains("?#"));
}

#[test]
fn bounded_page_extraction_rejects_before_processing_and_accepts_the_exact_limit() {
    let (bytes, _) = fixture(&[text(NATIVE), String::new()], false);
    for limit in [0, 1] {
        assert!(
            matches!(extract_pages_bounded(&bytes, limit), Err(Error::InvalidInput(message)) if message == format!("PDF page count exceeds the {limit}-page limit"))
        );
    }
    let bounded = extract_pages_bounded(&bytes, 2).unwrap().finish().unwrap();
    let default = extract_pages(&bytes).unwrap().finish().unwrap();
    assert_eq!(bounded.markdown, default.markdown);
    assert_eq!(bounded.metadata, default.metadata);
    assert_eq!(bounded.warnings, default.warnings);
    assert_eq!(bounded.assets.len(), default.assets.len());
    assert!(bounded.markdown.contains(NATIVE));
    assert!(bounded.markdown.contains("<!-- Page number: 2 -->"));
    // Empty/unreadable bodies remain reachable at the exact limit, rather than
    // being mistaken for an extraction failure before the media caller runs.
    let (blank, _) = fixture(&[String::new()], false);
    assert_eq!(extract_pages_bounded(&blank, 1).unwrap().pages.len(), 1);
}

#[test]
fn shared_screenshot_reference_uses_the_same_encoded_filename_as_page_assembly() {
    assert_eq!(
        screenshot_reference(12, "图 1(50%)-->?.jpg"),
        "<!-- ![Page 12](.markitai/screenshots/%E5%9B%BE%201%2850%25%29--%3E%3F.jpg) -->"
    );
}

#[test]
fn a_tagged_borderless_table_is_read_from_the_structure_tree() {
    // Wrapped, vertically centred cells drawn without rules: the text's
    // alignment alone splits them into many broken rows.
    let document = extract(include_bytes!("fixtures/borderless-table.pdf")).unwrap();
    assert!(
        document.markdown.contains(
            "|Attribute|Northwind Cold Archive tier €4.00 per terabyte|Contoso Warm Object tier €19.00 per terabyte|Fabrikam Hot Block tier €41.00 per terabyte|\n\
             |---|---|---|---|\n\
             |Retrieval latency in practice|Hours|Minutes|Instant|\n\
             |Durability guarantee|High|Higher|Available on some plans|\n\
             |Minimum storage duration|Ninety days|Thirty days|None|"
        ),
        "{}",
        document.markdown
    );
    assert!(
        document
            .markdown
            .contains("Cold storage was chosen for records older than a year.")
    );
}

#[test]
fn a_tagged_default_style_table_keeps_each_cell_apart() {
    // Cells a few pixels apart: their runs would merge into one text item
    // that keeps only the first cell's marked content.
    let document = extract(include_bytes!("fixtures/default-table.pdf")).unwrap();
    assert!(
        document.markdown.contains(
            "|Language|Year|Typing|Primary Use|\n|---|---|---|---|\n|Python|1991|Dynamic|General purpose|\n|Rust|2015|Static|Systems programming|\n|TypeScript|2012|Static|Web development|"
        ),
        "{}",
        document.markdown
    );
}

#[test]
fn a_tagged_table_among_long_paragraphs_keeps_its_header() {
    // The table holds far less than half of its band's text, and the rest of
    // its own region is its cells: it is fully tagged.
    let document = extract(include_bytes!("fixtures/table-beside-prose.pdf")).unwrap();
    assert!(
        document.markdown.contains(
            "|Service|Peak (MB)|Idle (MB)|\n|---|---|---|\n|Alpha|45|12|\n|Bravo|120|38|\n|Charlie|200|95|"
        ),
        "{}",
        document.markdown
    );
}

#[test]
fn a_wrapped_table_without_tagged_cells_continues_on_the_next_page() {
    // No header cells and no rules: Chrome tags the table as layout, so only
    // its geometry gives the rows. Labels and header cells wrap, values are
    // centred between their lines, two header words share one text run,
    // and the last four rows are printed on the next page without a header.
    let pages = extract_pages(include_bytes!("fixtures/wrapped-table.pdf")).unwrap();
    // On its own, the next page's part is headed by its first row.
    assert!(pages.pages[1].continues_table);
    assert!(
        pages.pages[1].markdown.starts_with(
            "|Fibre cement board|X|X||X|X|\n|---|---|---|---|---|---|\n|Zinc||X|X|X|X|\n"
        ),
        "{}",
        pages.pages[1].markdown
    );
    // Assembled, its rows join the table.
    let document = pages.finish().unwrap();
    assert!(
        document.markdown.contains(
            "Blank cells mean the property was not tested.\n\n\
             ||Low thermal conductivity|Corrosion resistant|Recyclable at end of life|Fire rated|Weight class|\n\
             |---|---|---|---|---|---|\n\
             |Brick|X|X|X|X||\n\
             |Stainless steel sheet||X|X|X|X|\n\
             |Cross-laminated timber panel|X||X||X|\n\
             |Glass||X|X|X||\n\
             |Fibre cement board|X|X||X|X|\n\
             |Zinc||X|X|X|X|\n\
             |Recycled plastic composite|X|X|||X|\n\
             |Copper||X|X|X||\n\n\
             <!-- Page number: 2 -->\n\n\
             Brick and zinc were shortlisted for the street facade."
        ),
        "{}",
        document.markdown
    );
}

#[test]
fn a_one_line_paragraph_after_a_table_is_not_a_heading() {
    // Set off by paragraph spacing only, in the body's size and weight and
    // closing a sentence: the page reader took it for a title.
    let document = extract(include_bytes!("fixtures/table-beside-prose.pdf")).unwrap();
    let sentence = "Memory use varies widely between services.";
    let carrying: Vec<&str> = document
        .markdown
        .lines()
        .filter(|line| line.contains(sentence))
        .collect();
    assert_eq!(carrying, [sentence], "{}", document.markdown);
    // The page's real headings keep their sizes' levels.
    for heading in ["# Quarterly storage review", "## Memory usage"] {
        assert!(
            document.markdown.lines().any(|line| line == heading),
            "{heading}\n{}",
            document.markdown
        );
    }
}

#[test]
fn right_to_left_text_reads_in_the_direction_its_lines_are_set() {
    // Arabic in the browser's default direction, flush left: the heading
    // and the paragraph read left to right, the Latin words at their ends
    // where they stand and the full stop last. Then a right-to-left
    // section: its brackets and quotation marks as written, and the cells
    // of its table with their word spaces.
    let document = extract(include_bytes!("fixtures/rtl-text.pdf")).unwrap();
    let markdown = &document.markdown;
    for line in [
        "# مقدمة عن Markitai في Linux",
        "Markitai أداة لتحويل المستندات إلى نص. تدعم ملفات PDF و DOCX وتعمل بسرعة كبيرة على \
         كل الأنظمة، وتكتب النتيجة بصيغة Markdown بشكل منظم.",
        "قال المطور: «النص العربي يقرأ بالترتيب الصحيح» ثم أضاف أن الاختبارات (وعددها 120) \
         نجحت كلها، فابدأ اليوم (الأمر سهل جداً).",
        "|1.3.0|إعادة كتابة بلغة Rust|",
    ] {
        assert!(
            markdown.lines().any(|candidate| candidate == line),
            "{line}\n{markdown}"
        );
    }
}

fn text_at(y: i32, value: &str) -> String {
    format!("BT /F1 12 Tf 1 0 0 1 40 {y} Tm ({value}) Tj ET")
}

#[test]
fn isolated_body_size_lines_are_headings_only_when_they_do_not_read_as_text() {
    // One-line paragraphs of the body's size and weight, apart from the
    // paragraphs around them. A bare title stays a heading; a sentence, the
    // lead-in of a block and the tail of a sentence do not.
    let paragraph = |top: i32| {
        (0..3)
            .map(|line| {
                text_at(
                    top - 14 * line,
                    "The measurements were repeated on every node and each run was recorded twice.",
                )
            })
            .collect::<Vec<_>>()
    };
    let alone = [
        "Experimental Setup",
        "Memory use varies widely between services.",
        "Here is the generated assembly:",
        "with the product",
    ];
    let mut rows = Vec::new();
    for (index, line) in alone.into_iter().enumerate() {
        let top = 720 - index as i32 * 148;
        rows.extend(paragraph(top));
        rows.push(text_at(top - 14 * 3 - 34, line));
    }
    rows.extend(paragraph(720 - alone.len() as i32 * 148));
    let (bytes, _) = fixture(&[rows.join("\n")], false);
    let page = pdf_inspector::extract_pages_markdown_mem(&bytes, None)
        .unwrap()
        .pages
        .remove(0);
    let markdown = &page.markdown;
    let heading = |line: &str| {
        markdown
            .lines()
            .any(|candidate| candidate.starts_with('#') && candidate.ends_with(line))
    };
    assert!(heading(alone[0]), "{markdown}");
    for line in &alone[1..] {
        assert!(markdown.contains(line), "{line}\n{markdown}");
        assert!(!heading(line), "{line}\n{markdown}");
    }
}

#[test]
fn clipped_vector_chart_becomes_an_asset_without_the_screenshot_option() {
    let mut stream = text("An ordinary opening paragraph before the chart.");
    stream.push_str("\nq 70 300 340 200 re W n\n0 G 0.5 w\n");
    for y in [330, 380, 430, 480] {
        stream.push_str(&format!("100 {y} m 320 {y} l S\n"));
    }
    stream.push_str("100 330 m 100 480 l S\n");
    for (x, height) in [(115, 50), (160, 100), (205, 70), (250, 130)] {
        stream.push_str(&format!("0.1 0.3 0.7 rg {x} 330 15 {height} re f\n"));
    }
    for (x, y, label) in [
        (80, 474, "15"),
        (80, 424, "10"),
        (80, 374, "5"),
        (80, 324, "0"),
        (120, 310, "Category"),
        (335, 400, "Series"),
    ] {
        stream.push_str(&format!(
            "0 g BT /F1 9 Tf 1 0 0 1 {x} {y} Tm ({label}) Tj ET\n"
        ));
    }
    stream.push_str(
        "Q\nBT /F1 12 Tf 1 0 0 1 40 250 Tm (The paragraph after the chart stays text.) Tj ET",
    );
    let (bytes, _) = fixture(&[stream], false);
    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let asset = document
        .assets
        .iter()
        .find(|a| a.name.starts_with("pdf-chart-1-"))
        .unwrap();
    let image = image::load_from_memory(&asset.bytes).unwrap().to_rgb8();
    assert_eq!(image.dimensions(), (680, 400));
    assert!(!document.warnings.iter().any(|w| w == LIMITATION));
    // Nothing is hidden on the page, so `remove` has nothing to leave out:
    // it reads exactly as the default, chart included.
    let filtered = extract_pages_policy(&bytes, None, sanitize::Mode::Remove, &Trust::default())
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(filtered.markdown, document.markdown);
    assert_eq!(filtered.warnings, document.warnings);
    let names = |document: &Document| -> Vec<String> {
        document.assets.iter().map(|a| a.name.clone()).collect()
    };
    assert_eq!(names(&filtered), names(&document));
    assert!(
        image
            .pixels()
            .any(|p| i16::from(p[2]) > i16::from(p[0]) + 50)
    );
    let reference = format!("![Chart on page 1](.markitai/assets/{})", asset.name);
    assert!(
        document.markdown.contains(&reference),
        "{}",
        document.markdown
    );
    assert!(!document.markdown.contains("Category"));
    assert!(
        document.markdown.find("opening paragraph").unwrap()
            < document.markdown.find(&reference).unwrap()
    );
    assert!(
        document.markdown.find(&reference).unwrap()
            < document.markdown.find("paragraph after").unwrap()
    );
}

#[test]
fn unclipped_bar_and_line_charts_become_assets_under_their_headings() {
    // A heading over an axes-only bar chart with no clip of its own, then a
    // framed line chart with gridlines, its title inside the frame, under a
    // page-wide clip (a LibreOffice export).
    let label = |x: i32, y: i32, size: i32, text: &str| {
        format!("0 g BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut stream = label(
        40,
        760,
        12,
        "An ordinary opening paragraph before the charts.",
    );
    stream.push_str(&label(40, 725, 18, "Water used"));
    stream.push_str("q 0 G 1 w 100 700 m 100 560 l S 100 560 m 400 560 l S Q\n");
    for (x, height) in [(120, 40), (185, 80), (250, 130), (315, 60)] {
        stream.push_str(&format!("q 0.2 0.4 0.8 rg {x} 560 40 {height} re h f Q\n"));
    }
    for (y, tick) in [(556, "0"), (606, "50"), (656, "100")] {
        stream.push_str(&label(80, y, 9, tick));
    }
    for (x, month) in [(130, "Apr"), (195, "May"), (260, "Jun"), (325, "Jul")] {
        stream.push_str(&label(x, 546, 9, month));
    }
    stream.push_str(&label(300, 690, 9, "Litres per plot"));
    stream.push_str(&label(
        40,
        520,
        12,
        "The paragraph between the charts stays text.",
    ));
    stream.push_str("q 0 0 612 792 re W* n\n");
    let frame = "250 300 m 40 300 l 40 490 l 460 490 l 460 300 l 250 300 l h";
    stream.push_str(&format!("1 1 1 rg {frame} f* 0.85 G {frame} S 0.53 G\n"));
    for y in [330, 370, 410, 450] {
        stream.push_str(&format!("400 {y} m 90 {y} l S\n"));
    }
    stream.push_str("0.29 0.49 0.73 RG 100 440 m 180 420 230 360 300 350 c 340 360 l S\n");
    for (y, tick) in [(326, "0"), (366, "4"), (406, "8"), (446, "12")] {
        stream.push_str(&label(70, y, 9, tick));
    }
    for (x, month) in [(100, "Apr"), (200, "May"), (300, "Jun")] {
        stream.push_str(&label(x, 314, 9, month));
    }
    stream.push_str(&label(190, 466, 14, "Rain days"));
    stream.push_str(&label(410, 400, 9, "Rain"));
    stream.push_str("Q\n");
    stream.push_str(&label(
        40,
        260,
        12,
        "The paragraph after the charts stays text.",
    ));
    let (bytes, _) = fixture(&[stream], false);
    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let charts: Vec<&str> = document
        .assets
        .iter()
        .filter(|a| a.name.starts_with("pdf-chart-1-"))
        .map(|a| a.name.as_str())
        .collect();
    assert_eq!(charts.len(), 2, "{}", document.markdown);
    let markdown = &document.markdown;
    for label in ["Litres per plot", "Apr", "Rain days", "100"] {
        assert!(!markdown.contains(label), "{label}: {markdown}");
    }
    let at = |text: &str| {
        markdown
            .find(text)
            .unwrap_or_else(|| panic!("{text}: {markdown}"))
    };
    assert!(at("opening paragraph") < at("Water used"));
    assert!(
        at("Water used")
            < at(&format!(
                "![Chart on page 1](.markitai/assets/{})",
                charts[0]
            ))
    );
    assert!(at(charts[0]) < at("between the charts"));
    assert!(at("between the charts") < at(charts[1]));
    assert!(at(charts[1]) < at("after the charts"));
    // Where they are, from the page's top-left corner, for Compare.
    let figures = &document.metadata[FIGURES];
    assert_eq!(figures["pages"][0]["page"], 1, "{figures}");
    let boxes: Vec<Vec<f64>> = figures["pages"][0]["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|image| serde_json::from_value(image["bbox"].clone()).unwrap())
        .collect();
    assert_eq!(boxes.len(), 2, "{figures}");
    // The bar chart under the heading, the framed line chart below it.
    assert!(
        boxes[0][1] > 792. - 700. - 10. && boxes[0][3] < 792. - 520.,
        "{boxes:?}"
    );
    assert_eq!(boxes[1], [40., 302., 460., 492.]);
}

#[test]
fn text_drawn_outside_the_crop_box_is_left_out_with_a_warning() {
    // One line inside the CropBox, one sentinel below and left of it: a
    // viewer shows only the first, upright or turned.
    let stream = [
        text_at(500, "Visible line inside the crop box."),
        "BT /F1 8 Tf 1 0 0 1 5 10 Tm (OUTSIDE CROP MUST NOT APPEAR) Tj ET".into(),
    ]
    .join("\n");
    let (bytes, _) = fixture(&[stream], false);
    for rotate in [0, 90] {
        let mut pdf = lopdf::Document::load_mem(&bytes).unwrap();
        let id = pdf.get_pages()[&1];
        let page = pdf.get_dictionary_mut(id).unwrap();
        page.set(
            "CropBox",
            vec![30.into(), 60.into(), 580.into(), 760.into()],
        );
        page.set("Rotate", rotate);
        let mut cropped = Vec::new();
        pdf.save_to(&mut cropped).unwrap();
        let pages = extract_pages(&cropped).unwrap();
        let markdown = &pages.pages[0].markdown;
        assert!(
            markdown.contains("Visible line inside the crop box."),
            "{markdown}"
        );
        assert!(!markdown.contains("OUTSIDE CROP"), "{rotate}: {markdown}");
        assert!(
            pages
                .document
                .warnings
                .iter()
                .any(|w| w
                    .starts_with("PDF page 1: 1 text item(s) drawn outside the visible page area")),
            "{:?}",
            pages.document.warnings
        );
    }
}

#[test]
fn images_are_placed_where_they_are_drawn_among_the_lines() {
    // A banner above the text, a figure between two paragraphs and a
    // footer image below the text, drawn in the reverse order.
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let mut xobjects = Dictionary::new();
    for (index, rgb) in [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
        .into_iter()
        .enumerate()
    {
        let image = pdf.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "Width" => 1,
                "Height" => 1, "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8
            },
            rgb.to_vec(),
        ));
        xobjects.set(format!("Im{index}"), image);
    }
    let stream = [
        "q 300 0 0 40 40 100 cm /Im2 Do Q".to_owned(),
        "q 300 0 0 60 40 520 cm /Im1 Do Q".to_owned(),
        "q 300 0 0 50 40 730 cm /Im0 Do Q".to_owned(),
        text_at(
            700,
            "The opening paragraph starts right below the banner image.",
        ),
        text_at(
            686,
            "It continues on a second line before the figure is drawn.",
        ),
        text_at(
            480,
            "The closing paragraph follows the figure in the reading order.",
        ),
    ]
    .join("\n");
    let content = pdf.add_object(Stream::new(Dictionary::new(), stream.into_bytes()));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => content,
        "Resources" => dictionary! { "Font" => dictionary! { "F1" => font }, "XObject" => xobjects }
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()],
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();
    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let markdown = &document.markdown;
    let at = |needle: &str| {
        markdown
            .find(needle)
            .unwrap_or_else(|| panic!("{needle}\n{markdown}"))
    };
    let image = |index: u8| {
        let names: Vec<_> = document
            .assets
            .iter()
            .map(|asset| asset.name.as_str())
            .collect();
        at(&format!(".markitai/assets/{}", names[index as usize]))
    };
    // Assets are named in drawing order: footer, figure, banner.
    assert!(image(2) < at("The opening paragraph"), "{markdown}");
    assert!(at("before the figure is drawn.") < image(1), "{markdown}");
    assert!(image(1) < at("The closing paragraph"), "{markdown}");
    assert!(at("in the reading order.") < image(0), "{markdown}");
    assert!(
        !document.warnings.iter().any(|w| w == LIMITATION),
        "{:?}",
        document.warnings
    );
}

#[test]
fn a_justified_word_break_is_one_space() {
    // Justified text widens each break with an offset before its space
    // glyph; a double space between words is two glyphs and stays.
    let stream = [
        "BT /F1 12 Tf 1 0 0 1 40 700 Tm [(Vivamus) -400 ( dapibus) -400 ( sodales) -400 ( ex,)] TJ ET",
        "BT /F1 12 Tf 1 0 0 1 40 680 Tm [(Two  spaces) ( stay  apart.)] TJ ET",
    ]
    .join("\n");
    let (bytes, _) = fixture(&[stream], false);
    let pages = extract_pages(&bytes).unwrap();
    let markdown = &pages.pages[0].markdown;
    assert!(
        markdown.contains("Vivamus dapibus sodales ex,"),
        "{markdown:?}"
    );
    assert!(
        markdown.contains("Two  spaces stay  apart."),
        "{markdown:?}"
    );
}

#[test]
fn a_photo_the_page_binds_but_never_draws_does_not_make_it_a_scan() {
    // Every page of a document binds the same large photo; this one shows
    // only a few lines of text and never draws it.
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let photo = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 1000,
            "Height" => 1000, "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8
        },
        vec![128; 1000 * 1000],
    ));
    let stream = [
        text_at(700, "A page of ordinary text that happens to bind a photo."),
        text_at(686, "Its content never draws that photo anywhere at all."),
    ]
    .join("\n");
    let content = pdf.add_object(Stream::new(Dictionary::new(), stream.into_bytes()));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => content,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "Photo" => photo }
        }
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()],
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();
    let pages = extract_pages(&bytes).unwrap();
    assert!(!pages.pages[0].needs_ocr);
    assert!(pages.pages[0].markdown.contains("happens to bind a photo"));
    assert!(
        !pages
            .document
            .warnings
            .iter()
            .any(|w| w.contains("looked like a scan")),
        "{:?}",
        pages.document.warnings
    );
}

#[test]
fn vertical_margin_stamps_are_excluded_from_headings_and_body() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let bold = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold"
    });
    let page1 = [
        "BT /F2 17 Tf 1 0 0 1 120 720 Tm (Measuring Machine Intelligence Progress) Tj ET",
        "BT /F2 12 Tf 1 0 0 1 85 650 Tm (Introduction) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 85 630 Tm (Advances in artificial intelligence will transform modern science and industry across the globe.) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 85 616 Tm (We conducted a comprehensive empirical survey of researchers working across major laboratories.) Tj ET",
        "BT /F2 12 Tf 1 0 0 1 85 570 Tm (Survey Method) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 85 550 Tm (Our sample includes authors who published peer reviewed papers at leading conferences.) Tj ET",
        // 90-degree vertical stamp in left margin (x=12..32, upright body starts at 85)
        "q 0.5 g BT /F1 20 Tf 0 1 -1 0 32 240 Tm (Preprint:2026.00001v1  [cs.AI]  10 Dec 2026) Tj ET Q",
        // 270-degree vertical stamp in right margin
        "q 0.5 g BT /F1 16 Tf 0 -1 1 0 568 520 Tm (CONFIDENTIAL REVIEW COPY) Tj ET Q",
        // Bottom folio stripped by the page reader
        "BT /F1 10 Tf 1 0 0 1 295 28 Tm (1) Tj ET",
    ]
    .join("\n");
    let page_body = |num: u32, heading: &str, body_line: &str| {
        [
            format!("BT /F2 12 Tf 1 0 0 1 85 700 Tm ({heading}) Tj ET"),
            format!("BT /F1 10 Tf 1 0 0 1 85 680 Tm ({body_line}) Tj ET"),
            format!("BT /F1 10 Tf 1 0 0 1 295 28 Tm ({num}) Tj ET"),
        ]
        .join("\n")
    };
    let streams = [
        page1,
        page_body(
            2,
            "Results",
            "Researchers reported wide disagreement on timelines across geographic regions and fields.",
        ),
        page_body(
            3,
            "Discussion",
            "Careful methodology helps separate calibration artifacts from genuine expert disagreement.",
        ),
    ];
    let mut kids = Vec::new();
    for s in streams {
        let content = pdf.add_object(Stream::new(Dictionary::new(), s.into_bytes()));
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Contents" => content,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font, "F2" => bold } }
        });
        kids.push(page.into());
    }
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let md = &document.markdown;
    assert!(!md.contains("Preprint:2026.00001v1"), "{md}");
    assert!(!md.contains("CONFIDENTIAL REVIEW COPY"), "{md}");
    assert!(
        md.lines()
            .any(|l| l.starts_with("# ") && l.contains("Measuring Machine Intelligence Progress")),
        "{md}"
    );
    assert!(md.contains("Survey Method"), "{md}");
    assert!(md.contains("Our sample includes authors"), "{md}");
    assert!(
        !md.lines().any(|l| matches!(l.trim(), "1" | "2" | "3")),
        "{md}"
    );
}

fn synthetic_vector_chart_form(
    pdf: &mut lopdf::Document,
    font: ObjectId,
    bold: ObjectId,
    include_clipped_title: bool,
) -> ObjectId {
    let icc_profile = pdf.add_object(Stream::new(
        dictionary! { "N" => 3, "Alternate" => "DeviceRGB" },
        vec![0u8; 16],
    ));
    let gs_alpha = pdf.add_object(dictionary! { "Type" => "ExtGState", "ca" => 0.4, "CA" => 0.5 });
    let mut s = String::new();
    s.push_str("q /sRGB cs 1 1 1 scn 0 0 400 280 re f Q\n");
    s.push_str("q 60 60 320 200 re W n\n");
    s.push_str("/sRGB CS 0.85 0.85 0.85 SCN 1 w\n");
    for y in [60, 110, 160, 210, 260] {
        s.push_str(&format!("60 {y} m 380 {y} l S\n"));
    }
    s.push_str("60 60 m 60 260 l S\n");
    // Translucent confidence band polygon + stroked curve across full plot width.
    s.push_str("q /GS1 gs /sRGB cs 1 0.4 0.4 scn 60 65 m 140 120 l 260 190 l 380 230 l 380 200 l 260 160 l 140 95 l 60 60 l h f Q\n");
    s.push_str("/sRGB CS 0.9 0.1 0.1 SCN 2 w 60 62 m 140 108 l 220 155 l 300 195 l 380 218 l S\n");
    s.push_str("Q\n");
    s.push_str("/sRGB cs 0 0 0 scn\n");
    for (y, tick) in [
        (58, "0.00"),
        (108, "0.25"),
        (158, "0.50"),
        (208, "0.75"),
        (258, "1.00"),
    ] {
        s.push_str(&format!("BT /F1 9 Tf 1 0 0 1 32 {y} Tm ({tick}) Tj ET\n"));
    }
    for (x, tick) in [
        (58, "0"),
        (135, "25"),
        (215, "50"),
        (295, "75"),
        (370, "100"),
    ] {
        s.push_str(&format!("BT /F1 9 Tf 1 0 0 1 {x} 44 Tm ({tick}) Tj ET\n"));
    }
    // Rotated Y-axis label inside the chart Form.
    s.push_str("BT /F2 11 Tf 0 1 -1 0 18 110 Tm (Probability of Event) Tj ET\n");
    s.push_str("BT /F2 11 Tf 1 0 0 1 175 24 Tm (Years from Baseline) Tj ET\n");
    s.push_str("BT /F1 9 Tf 1 0 0 1 140 8 Tm (Aggregate Forecast Curve) Tj ET\n");
    if include_clipped_title {
        // Painted above BBox y1=280 so PDF viewers clip it away.
        s.push_str("BT /F2 12 Tf 1 0 0 1 120 295 Tm (Clipped Unwanted Plot Title) Tj ET\n");
    }
    pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "FormType" => 1,
            "BBox" => vec![0.into(), 0.into(), 400.into(), 280.into()],
            "Resources" => dictionary! {
                "ColorSpace" => dictionary! {
                    "sRGB" => vec!["ICCBased".into(), icc_profile.into()]
                },
                "ExtGState" => dictionary! { "GS1" => gs_alpha },
                "Font" => dictionary! { "F1" => font, "F2" => bold }
            }
        },
        s.into_bytes(),
    ))
}

#[test]
fn form_xobject_vector_chart_with_icc_colors_and_clipped_title_becomes_asset() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let bold = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold"
    });
    let form = synthetic_vector_chart_form(&mut pdf, font, bold, true);
    let page1 = [
        "BT /F1 10 Tf 1 0 0 1 85 730 Tm (Each respondent estimated the probability of the milestone arriving in future years.) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 85 716 Tm (Figure 1 below displays the aggregate forecast together with its confidence interval.) Tj ET",
        "q 1 0 0 1 95 390 cm /Fm1 Do Q",
        "BT /F2 9 Tf 1 0 0 1 85 360 Tm (Figure 1: Aggregate subjective probability curve across future years.) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 85 320 Tm (Subsequent analysis compares these predictions across demographic groups.) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 295 28 Tm (1) Tj ET",
    ]
    .join("\n");
    let filler = |n: u32| {
        [
            format!("BT /F1 10 Tf 1 0 0 1 85 720 Tm (Additional appendix notes for section {n} remain ordinary body paragraphs.) Tj ET"),
            format!("BT /F1 10 Tf 1 0 0 1 295 28 Tm ({n}) Tj ET"),
        ]
        .join("\n")
    };
    let mut kids = Vec::new();
    for (idx, s) in [page1, filler(2), filler(3)].into_iter().enumerate() {
        let content = pdf.add_object(Stream::new(Dictionary::new(), s.into_bytes()));
        let mut res = dictionary! { "Font" => dictionary! { "F1" => font, "F2" => bold } };
        if idx == 0 {
            res.set("XObject", dictionary! { "Fm1" => form });
        }
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Contents" => content, "Resources" => res
        });
        kids.push(page.into());
    }
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => kids,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    assert!(
        !document
            .warnings
            .iter()
            .any(|w| w.contains("unsupported color space")),
        "{:?}",
        document.warnings
    );
    let chart = document
        .assets
        .iter()
        .find(|a| a.name.starts_with("pdf-chart-1-"))
        .expect("Form XObject vector chart should be rendered as an asset");
    let reference = format!("![Chart on page 1](.markitai/assets/{})", chart.name);
    let md = &document.markdown;
    assert!(md.contains(&reference), "{md}");
    assert!(
        md.find("displays the aggregate forecast").unwrap() < md.find(&reference).unwrap()
            && md.find(&reference).unwrap() < md.find("Figure 1: Aggregate").unwrap(),
        "{md}"
    );
    for forbidden in [
        "Probability of Event",
        "Years from Baseline",
        "Aggregate Forecast Curve",
        "Clipped Unwanted Plot Title",
        "0.75",
        "\n1\n",
    ] {
        assert!(!md.contains(forbidden), "{forbidden} leaked:\n{md}");
    }
}

#[test]
fn form_xobject_with_smask_image_composites_cleanly_while_text_form_stays_text() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let smask = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 2, "Height" => 2,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8
        },
        vec![255, 255, 128, 255],
    ));
    let masked_img = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 2, "Height" => 2,
            "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "SMask" => smask
        },
        vec![200, 40, 40, 40, 200, 40, 40, 40, 200, 120, 120, 40],
    ));
    let masked_form = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form", "FormType" => 1,
            "BBox" => vec![0.into(), 0.into(), 320.into(), 200.into()],
            "Resources" => dictionary! { "XObject" => dictionary! { "Img1" => masked_img } }
        },
        b"q 300 0 0 180 10 10 cm /Img1 Do Q\n".to_vec(),
    ));
    let text_form = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form", "FormType" => 1,
            "BBox" => vec![0.into(), 0.into(), 400.into(), 200.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } }
        },
        b"BT /F1 10 Tf 1 0 0 1 10 150 Tm (Embedded text form content must remain searchable text.) Tj ET\n".to_vec(),
    ));

    let p1 = [
        "BT /F1 10 Tf 1 0 0 1 85 730 Tm (The timeline figure below summarizes median milestone estimates.) Tj ET",
        "q 1 0 0 1 100 480 cm /FmMask Do Q",
        "BT /F1 9 Tf 1 0 0 1 85 450 Tm (Figure 2: Timeline of median estimates for selected milestones.) Tj ET",
    ]
    .join("\n");
    let p2 = [
        "BT /F1 10 Tf 1 0 0 1 85 730 Tm (Appendix survey questions are embedded below.) Tj ET",
        "q 1 0 0 1 85 450 cm /FmText Do Q",
    ]
    .join("\n");
    let c1 = pdf.add_object(Stream::new(Dictionary::new(), p1.into_bytes()));
    let c2 = pdf.add_object(Stream::new(Dictionary::new(), p2.into_bytes()));
    let page1 = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => c1,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "FmMask" => masked_form }
        }
    });
    let page2 = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => c2,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "FmText" => text_form }
        }
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => 2, "Kids" => vec![page1.into(), page2.into()],
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    assert!(
        !document
            .warnings
            .iter()
            .any(|w| w.contains("was not extracted")),
        "masked image covered by composited figure should not warn: {:?}",
        document.warnings
    );
    assert!(
        document
            .assets
            .iter()
            .any(|a| a.name.starts_with("pdf-chart-1-")),
        "page 1 SMask Form should become a composited figure asset"
    );
    assert!(
        !document
            .assets
            .iter()
            .any(|a| a.name.starts_with("pdf-chart-2-")),
        "page 2 text-only Form must not be rasterized"
    );
    assert!(
        document
            .markdown
            .contains("Embedded text form content must remain searchable text."),
        "{}",
        document.markdown
    );
    let img_pos = document.markdown.find("![Chart on page 1](").unwrap();
    assert!(
        document.markdown.find("timeline figure below").unwrap() < img_pos
            && img_pos < document.markdown.find("Figure 2: Timeline").unwrap(),
        "{}",
        document.markdown
    );
}

#[test]
fn side_by_side_form_charts_split_when_each_panel_has_its_own_caption() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let bold = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold"
    });
    let left_form = synthetic_vector_chart_form(&mut pdf, font, bold, false);
    let right_form = synthetic_vector_chart_form(&mut pdf, font, bold, false);
    let stream = [
        "BT /F2 12 Tf 1 0 0 1 85 730 Tm (Supplementary Figures) Tj ET",
        "BT /F1 9 Tf 1 0 0 1 85 695 Tm ((a) First Subgroup) Tj ET",
        "BT /F1 9 Tf 1 0 0 1 310 695 Tm ((b) Second Subgroup) Tj ET",
        "q 0.5 0 0 0.5 85 520 cm /FmL Do Q",
        "q 0.5 0 0 0.5 305 520 cm /FmR Do Q",
        "BT /F1 9 Tf 1 0 0 1 85 490 Tm (Figure S1: Side by side comparison across subgroups.) Tj ET",
    ]
    .join("\n");
    let content = pdf.add_object(Stream::new(Dictionary::new(), stream.into_bytes()));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => content,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font, "F2" => bold },
            "XObject" => dictionary! { "FmL" => left_form, "FmR" => right_form }
        }
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()],
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let charts: Vec<_> = document
        .assets
        .iter()
        .filter(|a| a.name.starts_with("pdf-chart-1-"))
        .collect();
    assert_eq!(charts.len(), 2, "{}", document.markdown);
    let md = &document.markdown;
    assert!(!md.contains("Probability of Event"), "{md}");
    assert!(!md.contains("Aggregate Forecast Curve"), "{md}");
    let cap_a = md.find("(a) First Subgroup").expect(md);
    let img_a = md
        .find(&format!(".markitai/assets/{}", charts[0].name))
        .expect(md);
    let cap_b = md.find("(b) Second Subgroup").expect(md);
    let img_b = md
        .find(&format!(".markitai/assets/{}", charts[1].name))
        .expect(md);
    let fig_s1 = md.find("Figure S1: Side by side comparison").expect(md);
    assert!(
        cap_a < img_a && img_a < cap_b && cap_b < img_b && img_b < fig_s1,
        "expected caption a -> image a -> caption b -> image b -> Figure S1:\n{md}"
    );
}

#[test]
fn side_by_side_form_charts_without_panel_captions_still_merge() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let bold = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold"
    });
    let left_form = synthetic_vector_chart_form(&mut pdf, font, bold, false);
    let right_form = synthetic_vector_chart_form(&mut pdf, font, bold, false);
    let stream = [
        "BT /F2 12 Tf 1 0 0 1 85 730 Tm (Supplementary Figures) Tj ET",
        "q 0.5 0 0 0.5 85 520 cm /FmL Do Q",
        "q 0.5 0 0 0.5 305 520 cm /FmR Do Q",
        "BT /F1 9 Tf 1 0 0 1 85 490 Tm (Figure S1: Side by side comparison across subgroups.) Tj ET",
    ]
    .join("\n");
    let content = pdf.add_object(Stream::new(Dictionary::new(), stream.into_bytes()));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page", "Parent" => tree, "Contents" => content,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font, "F2" => bold },
            "XObject" => dictionary! { "FmL" => left_form, "FmR" => right_form }
        }
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()],
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()]
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let document = extract_pages(&bytes).unwrap().finish().unwrap();
    let charts: Vec<_> = document
        .assets
        .iter()
        .filter(|a| a.name.starts_with("pdf-chart-1-"))
        .collect();
    assert_eq!(charts.len(), 1, "{}", document.markdown);
    assert!(
        document
            .markdown
            .contains("Figure S1: Side by side comparison")
    );
}

#[test]
fn form_xobject_horizontal_ruled_survey_table_reconstructs_cleanly_under_heading() {
    let mut pdf = lopdf::Document::with_version("1.7");
    let tree = pdf.new_object_id();
    let regular = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
    });
    let bold = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold"
    });
    // Form XObject holding a survey table with 4 horizontal rules (3 rows)
    // and 1 internal vertical divider between Question and 3 response columns.
    let form_ops = [
        "0 0 0 RG 1 w",
        "10 10 m 400 10 l 10 70 m 400 70 l 10 130 m 400 130 l 10 190 m 400 190 l",
        "160 10 m 160 190 l S",
        "0 0 0 rg",
        // Row 1 (y in 130..190)
        "BT /F2 8 Tf 1 0 0 1 16 155 Tm (Long run impact on humanity) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 175 168 Tm (Positive) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 180 144 Tm (20%) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 255 168 Tm (Neutral) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 260 144 Tm (50%) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 335 168 Tm (Negative) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 340 144 Tm (30%) Tj ET",
        // Row 2 (y in 70..130)
        "BT /F2 8 Tf 1 0 0 1 16 95 Tm (Full automation timeline) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 175 108 Tm (10% chance) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 180 84 Tm (50 years) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 255 108 Tm (50% chance) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 260 84 Tm (100 years) Tj ET",
        // Row 3 (y in 10..70)
        "BT /F2 8 Tf 1 0 0 1 16 35 Tm (Priority of safety research) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 175 48 Tm (Less) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 180 24 Tm (10%) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 255 48 Tm (Same) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 260 24 Tm (40%) Tj ET",
        "BT /F2 7 Tf 1 0 0 1 335 48 Tm (More) Tj ET",
        "BT /F1 7 Tf 1 0 0 1 340 24 Tm (50%) Tj ET",
    ]
    .join("\n");
    let form_id = pdf.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "FormType" => 1,
            "BBox" => vec![0.into(), 0.into(), 410.into(), 200.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => regular, "F2" => bold } }
        },
        form_ops.into_bytes(),
    ));
    let page_ops = [
        "BT /F2 14 Tf 1 0 0 1 72 740 Tm (S4: Survey responses on AI progress and AI Safety) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 72 710 Tm (The table below summarizes median survey responses across respondents.) Tj ET",
        "q 1 0 0 1 72 460 cm /Tbl Do Q",
        "BT /F1 10 Tf 1 0 0 1 72 420 Tm (Table S4: Median survey responses.) Tj ET",
    ]
    .join("\n");
    let contents = pdf.add_object(Stream::new(dictionary! {}, page_ops.into_bytes()));
    let page = pdf.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => tree,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => regular, "F2" => bold },
            "XObject" => dictionary! { "Tbl" => form_id },
        },
        "Contents" => contents,
    });
    pdf.objects.insert(
        tree,
        dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![page.into()],
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        }
        .into(),
    );
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();

    let md = extract(&bytes).unwrap().markdown;
    assert!(
        md.contains("# **S4: Survey responses on AI progress and AI Safety**")
            || md.contains("S4: Survey responses on AI progress and AI Safety"),
        "{md}"
    );
    assert!(md.contains("|---|---|---|---|"), "{md}");
    assert!(
        md.contains("|**Long run impact on humanity**|**Positive**<br>20%|**Neutral**<br>50%|**Negative**<br>30%|"),
        "{md}"
    );
    assert!(
        md.contains(
            "|**Full automation timeline**|**10% chance**<br>50 years|**50% chance**<br>100 years||"
        ),
        "{md}"
    );
    assert!(md.contains("Table S4: Median survey responses."), "{md}");
}
