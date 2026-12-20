//! Block structure, escaping and links of the layout pass.
use super::*;
use lopdf::{
    Dictionary, Object, Stream,
    content::{Content, Operation},
    dictionary,
};

/// A positioned run as the extractor reports one: `width` in points from
/// `x`, the baseline at `y`.
pub(super) fn run(text: &str, x: f32, y: f32, width: f32, size: f32, font: &str) -> TextItem {
    TextItem {
        text: text.into(),
        x,
        y,
        width,
        height: size,
        font: font.into(),
        font_tag: String::new(),
        legacy_symbol_rewrite: false,
        font_size: size,
        page: 1,
        is_bold: font.ends_with("Bold"),
        is_italic: false,
        font_weight: None,
        bold_source: None,
        fixed_pitch: Some(false),
        fill_color: None,
        stroke_color: None,
        render_mode: None,
        is_underline: false,
        is_strikeout: false,
        rotation: 0.,
        advance_known: true,
        item_type: ItemType::Text,
        mcid: None,
        baseline_shift: 0.,
    }
}

/// A 12pt run in the body face, its width estimated from its characters.
fn body(text: &str, x: f32, y: f32) -> TextItem {
    run(text, x, y, text.chars().count() as f32 * 6., 12., "Body")
}

fn faces() -> Faces {
    Faces {
        outline: Outline::default(),
        side_folios: HashSet::new(),
        split_margins: HashSet::new(),
        headings: vec![18.],
        body: 12.,
        body_font: Some("Body".into()),
        heading_fonts: HashSet::from(["Head-Bold".to_owned()]),
    }
}

/// The flow of `items` laid out in lines, with 18pt headings known.
fn flowed(items: Vec<TextItem>) -> String {
    flow(
        &lines(items),
        &[18.],
        &faces(),
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap()
}

#[test]
fn a_bold_line_at_the_body_size_set_apart_is_a_heading_below_the_sizes() {
    // The title links to the site's home page: a heading keeps the text.
    let mut title = run("Section title", 40., 760., 120., 18., "Head-Bold");
    title.item_type = ItemType::Link("https://example.com/".into());
    let markdown = flowed(vec![
        title,
        body(
            "Opening paragraph of the section, set in the body face.",
            40.,
            730.,
        ),
        run("Installation steps", 40., 700., 110., 12., "Head-Bold"),
        body(
            "Run the installer and follow the prompts it shows.",
            40.,
            676.,
        ),
        // A bold sentence, a long lead-in and a bold run inside a body line
        // stay text.
        run(
            "This whole sentence is bold for emphasis.",
            40.,
            646.,
            240.,
            12.,
            "Head-Bold",
        ),
        body("Then more body text follows here as usual.", 40., 622.),
        run(
            "Before you start, check the following items:",
            40.,
            592.,
            260.,
            12.,
            "Head-Bold",
        ),
        body("A list or paragraph follows the lead-in.", 40., 568.),
    ]);
    assert!(markdown.starts_with("# **Section title**"), "{markdown}");
    assert!(
        markdown.contains("\n\n## **Installation steps**\n\n"),
        "{markdown}"
    );
    for text in ["This whole sentence", "Before you start"] {
        let line = markdown.lines().find(|l| l.contains(text)).unwrap();
        assert!(!line.starts_with('#'), "{markdown}");
    }
}

#[test]
fn a_line_ending_short_of_its_column_ends_its_paragraph() {
    let markdown = flowed(vec![
        body(
            "This paragraph wraps across the full measure of the column",
            40.,
            700.,
        ),
        body("and ends here.", 40., 686.),
        // No extra spacing before the next paragraph, or between rows of a
        // byline block.
        body(
            "Another paragraph begins on the very next line of the page",
            40.,
            672.,
        ),
        body("without any spacing at all.", 40., 658.),
        body("Written by", 40., 644.),
        body("Jane Smith", 40., 630.),
        // A lower-case line goes on with the sentence, and a footnote's
        // number heads the line after it.
        body("Short line", 40., 600.),
        body("continues the sentence.", 40., 586.),
        body("1", 40., 556.),
        body("The footnote text.", 40., 542.),
    ]);
    assert!(
        markdown.contains("and ends here.\n\nAnother paragraph"),
        "{markdown}"
    );
    assert!(
        markdown.contains("at all.\n\nWritten by\n\nJane Smith"),
        "{markdown}"
    );
    assert!(
        markdown.contains("Short line continues the sentence."),
        "{markdown}"
    );
    assert!(markdown.contains("1 The footnote text."), "{markdown}");
}

#[test]
fn text_beside_a_floated_figure_keeps_its_paragraph() {
    // Lines of running text wrapped at a narrower measure than the page's.
    let mut items = vec![body(
        "A full width line of running text sets the right edge of the column",
        40.,
        720.,
    )];
    for (row, text) in [
        "Beside the figure each line of text",
        "Wraps at the figure's edge instead",
        "Of the column, which is not a break",
    ]
    .iter()
    .enumerate()
    {
        items.push(body(text, 40., 690. - row as f32 * 14.));
    }
    let markdown = flowed(items);
    assert!(
        markdown.contains("text Wraps at the figure's edge instead Of the column"),
        "{markdown}"
    );
}

#[test]
fn one_line_paragraphs_set_a_little_apart_stay_apart() {
    // A paragraph wrapped at a 15.75pt pitch, then one-line paragraphs of
    // similar length 18.75pt apart (3pt of paragraph spacing): they end
    // within an em of each other but are no measure of their own.
    let markdown = flowed(vec![
        body(
            "The harbour office converts tide tables, berth logs and",
            40.,
            700.,
        ),
        body(
            "supplier invoices every week, and the clerks check each",
            40.,
            684.25,
        ),
        body("one against the ledger before filing it.", 40., 668.5),
        body("The first paragraph covers the morning shift.", 40., 649.75),
        body("The second paragraph covers the evening shift.", 40., 631.),
        body(
            "Forty fixed cases were checked with three runs each.",
            40.,
            612.25,
        ),
    ]);
    assert!(
        markdown.contains(
            "filing it.\n\nThe first paragraph covers the morning shift.\n\n\
             The second paragraph covers the evening shift.\n\nForty fixed cases"
        ),
        "{markdown}"
    );
}

#[test]
fn lines_starting_with_the_same_symbol_are_list_items_keeping_it() {
    let markdown = flowed(vec![
        body("A good purifier should ideally have:", 40., 700.),
        body("\u{2705} True HEPA filter", 40., 676.),
        body("\u{2705} Quiet sleep mode", 40., 656.),
        body("\u{2192} a single arrow line stays text", 40., 620.),
    ]);
    assert!(
        markdown.contains("- \u{2705} True HEPA filter\n- \u{2705} Quiet sleep mode"),
        "{markdown}"
    );
    assert!(!markdown.contains("- \u{2192}"), "{markdown}");
}

#[test]
fn a_raised_back_reference_joins_the_line_it_is_raised_from() {
    let markdown = flowed(vec![
        body(
            "3. ^ Author, C. (2015). Signal processing applications. Applied",
            49.,
            270.,
        ),
        body("50-65.", 64., 254.),
        body("4. ^", 49., 235.5),
        run("a b", 74.5, 240.25, 16.4, 10.3, "Small"),
        body("Smith, D.; Jones, E. (2020). Frameworks.", 95., 235.25),
    ]);
    assert!(markdown.contains("4. ^ <sup>a b</sup> Smith"), "{markdown}");
    assert!(!markdown.contains("50-65. a b"), "{markdown}");
}

#[test]
fn angle_brackets_and_leading_quote_marks_read_as_written() {
    let markdown = flowed(vec![
        body(
            "Compare a < b and c > d, x -> y and Vec<String> or <div> tags.",
            40.,
            700.,
        ),
        body("> not a quotation", 40., 660.),
    ]);
    assert!(
        markdown.contains("Compare a < b and c > d, x -> y and Vec\\<String> or \\<div> tags."),
        "{markdown}"
    );
    assert!(markdown.contains("\n\n\\> not a quotation"), "{markdown}");
    assert!(
        !markdown.contains("&lt;") && !markdown.contains("&gt;"),
        "{markdown}"
    );
}

/// A one-page PDF of Helvetica runs (`x`, `y`, text) with link annotations
/// (`[x0, y0, x1, y1]`, URI).
fn linked_pdf(runs: &[(i64, i64, &str)], links: &[([i64; 4], &str)]) -> Vec<u8> {
    let mut pdf = lopdf::Document::with_version("1.7");
    let pages_id = pdf.new_object_id();
    let font =
        pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
    let resources = pdf.add_object(dictionary! {"Font"=>dictionary!{"F1"=>font}});
    let mut operations = Vec::new();
    for &(x, y, text) in runs {
        operations.extend([
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![x.into(), y.into()]),
            Operation::new("Tj", vec![Object::string_literal(text)]),
            Operation::new("ET", vec![]),
        ]);
    }
    let content = Content { operations }.encode().unwrap();
    let stream = pdf.add_object(Stream::new(Dictionary::new(), content));
    let annots: Vec<Object> = links
        .iter()
        .map(|(rect, uri)| {
            // Quartz writes the action and its URI as indirect objects.
            let uri = pdf.add_object(Object::string_literal(*uri));
            let action = pdf.add_object(dictionary! {"S"=>"URI","URI"=>uri});
            pdf.add_object(dictionary! {
                "Type"=>"Annot",
                "Subtype"=>"Link",
                "Rect"=>rect.iter().map(|&n| Object::from(n)).collect::<Vec<_>>(),
                "A"=>action,
            })
            .into()
        })
        .collect();
    let page = pdf.add_object(dictionary! {"Type"=>"Page","Parent"=>pages_id,"Contents"=>stream,"Resources"=>resources,"Annots"=>annots});
    pdf.objects.insert(
        pages_id,
        dictionary! {"Type"=>"Pages","Count"=>1,"Kids"=>vec![page.into()],"MediaBox"=>vec![0.into(),0.into(),600.into(),800.into()]}.into(),
    );
    let catalog = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages_id});
    pdf.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    pdf.save_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn link_annotations_over_runs_become_markdown_links() {
    // "manual" is a run of its own (Helvetica 12pt: 39.3pt wide); "this
    // report" sits inside a run of a sentence; the script link carries no
    // target into Markdown.
    let bytes = linked_pdf(
        &[
            (40, 700, "Read the"),
            (100, 700, "manual"),
            (145, 700, "for details."),
            (40, 660, "See this report for supporting analysis."),
            (40, 620, "Do not"),
            (85, 620, "click"),
            (120, 620, "this, or write to us."),
        ],
        &[
            ([99, 697, 140, 711], "https://example.com/manual"),
            // "See " is 24.7pt and "this report" 53.4pt wide.
            ([64, 657, 119, 671], "https://example.com/report"),
            ([84, 617, 112, 631], "javascript:alert(1)"),
        ],
    );
    let markdown = super::super::extract(&bytes).unwrap().markdown;
    assert!(
        markdown.contains("Read the [manual](https://example.com/manual) for details."),
        "{markdown}"
    );
    assert!(
        markdown.contains("See [this report](https://example.com/report) for supporting analysis."),
        "{markdown}"
    );
    assert!(
        markdown.contains("Do not click this, or write to us."),
        "{markdown}"
    );
    assert!(!markdown.contains("javascript"), "{markdown}");
}

#[test]
fn chart_pixels_replace_only_the_validated_band_and_preserve_repeated_prose() {
    let chart = super::super::geometry::Chart {
        x0: 80.,
        y0: 220.,
        x1: 360.,
        y1: 400.,
        labels: false,
        raster_only: false,
    };
    let items = vec![
        body(
            "Before the chart Row One remains ordinary prose.",
            40.,
            600.,
        ),
        run("10", 85., 370., 14., 9., "Body"),
        run("5", 85., 310., 7., 9., "Body"),
        run("0", 85., 250., 7., 9., "Body"),
        run("Row One", 110., 230., 40., 9., "Body"),
        run("Series A", 280., 320., 45., 9., "Body"),
        body(
            "After the chart the paragraph remains searchable.",
            40.,
            180.,
        ),
    ];
    let original = items.iter().map(|i| i.text.as_str()).collect::<String>();
    let figure = super::super::figures::Figure {
        bounds: chart,
        name: "chart.png".into(),
        page: 1,
        clipped_text: Vec::new(),
    };
    let figures = [figure];
    let vocab = Vocab::default();
    let mut pitch = None;
    let mut context = Tables {
        continued: None,
        pitch: &mut pitch,
        tagged: &|| false,
        figures: &figures,
        vocab: &vocab,
    };
    let frame = Frame {
        x: 0.,
        y: 0.,
        width: 612.,
        height: 792.,
    };
    let result = render(
        items.clone(),
        &faces(),
        frame,
        Vec::new(),
        Vec::new(),
        &[],
        &original,
        &mut context,
    )
    .unwrap();
    let image = result
        .markdown
        .find("![Chart on page 1](.markitai/assets/chart.png)")
        .unwrap();
    assert!(result.markdown.find("Before the chart Row One").unwrap() < image);
    assert!(result.markdown.find("After the chart").unwrap() > image);
    assert!(!result.markdown.contains("Series A"));
    assert_eq!(result.markdown.matches("Row One").count(), 1);
    assert!(result.ending.is_none());

    let mut beside = items.clone();
    beside.push(body("Side paragraph", 380., 300.));
    assert!(super::super::figures::regions(&beside, &[chart]).is_empty());
    let mut crossing = items;
    crossing.push(body("Crossing caption", 50., 401.));
    assert!(super::super::figures::regions(&crossing, &[chart]).is_empty());
    assert!(
        render(
            crossing,
            &faces(),
            frame,
            Vec::new(),
            Vec::new(),
            &[],
            "Unrelated page",
            &mut context
        )
        .is_none()
    );
}

#[test]
fn a_single_space_at_a_font_change_does_not_open_a_table_column() {
    let band = HorizontalBand {
        left: 10.,
        right: 250.,
        ys: vec![55., 100., 125.],
        verticals: vec![],
    };
    let mut items = vec![
        run("ID", 16., 107., 15., 10., "Normal"),
        run("Status", 90., 107., 36., 10., "Normal"),
        run("A", 16., 80., 9., 10., "Normal"),
        run("In stock ", 90., 80., 54., 10., "Normal"),
        run("0", 144., 80., 6., 10., "Courier"),
        run(" remaining", 150., 80., 51., 10., "Normal"),
        run("units", 90., 66., 24., 10., "Normal"),
    ];
    let grid = resolve_horizontal_band(&band, &items).unwrap();
    assert_eq!(grid.xs.len(), 3);
    let rendered = table(&grid, &mut items.clone(), &Vocab::default(), true)
        .unwrap()
        .markdown;
    let positions = ["In stock", "0", "remaining", "units"].map(|s| rendered.find(s).unwrap());
    assert!(positions.is_sorted(), "{rendered}");
    for item in &mut items[4..=5] {
        item.x += 15.;
    }
    assert_eq!(resolve_horizontal_band(&band, &items).unwrap().xs.len(), 4);
}

#[test]
fn horizontally_ruled_tables_group_wrapped_lines_and_use_equal_column_widths() {
    let band = HorizontalBand {
        left: 10.,
        right: 310.,
        ys: vec![40., 160., 180.],
        verticals: vec![],
    };
    let mut items = Vec::new();
    for y in [165., 145., 117., 89., 61.] {
        for x in [13., 113., 213.] {
            items.push(run("value", x, y, 44., 10., "Normal"));
        }
    }
    items.push(run("wrapped", 13., 133., 54., 10., "Normal"));
    let grid = resolve_horizontal_band(&band, &items).unwrap();
    assert_eq!(grid.xs, [10., 110., 210., 310.]);
    assert_eq!(grid.ys.len(), 6);
    assert_eq!(grid.ys[4], 160.);
    // A single-column paragraph starting after a large gap is ambiguous.
    items.retain(|i| i.y != 117. || i.x < 50.);
    assert_eq!(resolve_horizontal_band(&band, &items).unwrap().ys, band.ys);
}

#[test]
fn only_an_exact_overprinted_folio_at_the_edge_can_be_omitted() {
    let frame = Frame {
        x: 0.,
        y: 0.,
        width: 500.,
        height: 700.,
    };
    let mut items = vec![
        run("First paragraph", 40., 600., 100., 12., "Normal"),
        run("Page ", 420., 24., 25., 10., "Normal"),
        run("Page 12", 420., 24., 35., 10., "Normal"),
        run("12", 445., 24., 10., 10., "Normal"),
    ];
    assert!(overprinted_folio(&items, frame, &[], &[]).is_some());
    items[3].x += 4.;
    assert!(overprinted_folio(&items, frame, &[], &[]).is_none());
    items[3].x -= 4.;
    for i in &mut items[1..] {
        i.y = 200.;
    }
    assert!(overprinted_folio(&items, frame, &[], &[]).is_none());
}

#[test]
fn layout_counts_ascii_and_unicode_text_but_not_inserted_markup() {
    assert_eq!(
        character_counts("Öa2<sup>自</sup><u>ö</u>a3<br>日"),
        character_counts("日自Ööaa32")
    );
    assert_ne!(character_counts("a2"), character_counts("a3"));
}

#[test]
fn two_similar_tables_need_independent_rows_and_a_real_gutter() {
    let mut items = Vec::new();
    for (offset, count) in [(0., 4), (280., 5)] {
        for row in 0..count {
            let columns = if row == 0 {
                ["Group", "Min", "Max"]
            } else {
                ["East", "17", "30"]
            };
            for (x, label) in [70., 150., 220.].into_iter().zip(columns) {
                items.push(run(
                    label,
                    offset + x - 18.,
                    700. - row as f32 * 16.,
                    36.,
                    12.,
                    "Body",
                ));
            }
        }
    }
    let grids = paired_tables::grids(&items).unwrap();
    assert_eq!((grids[0].ys.len(), grids[1].ys.len()), (5, 6));
    let mut pitch = None;
    let mut context = Tables {
        continued: None,
        pitch: &mut pitch,
        tagged: &|| false,
        figures: &[],
        vocab: &Vocab::default(),
    };
    let before = items.iter().map(|i| i.text.as_str()).collect::<String>();
    let page = render(
        items.clone(),
        &faces(),
        Frame {
            x: 0.,
            y: 0.,
            width: 612.,
            height: 792.,
        },
        vec![],
        vec![],
        &[],
        &format!("|{before}||"),
        &mut context,
    )
    .unwrap();
    assert_eq!(page.markdown.matches("|Group|Min|Max|").count(), 2);
    assert_eq!(page.markdown.matches("|East|17|30|").count(), 7);
    items[1].text = "Median".into();
    assert!(paired_tables::grids(&items).is_none());
    items[1].text = "Min".into();
    items[5].text = "Missing".into();
    assert!(paired_tables::grids(&items).is_none());
}

#[test]
fn a_tight_cell_wrap_allows_for_the_estimated_advance_but_a_short_line_keeps_its_break() {
    let cell = lines(vec![
        run("Check the", 40., 740., 52., 12., "Body"),
        run("local edition", 40., 724., 78., 12., "Body"),
    ]);
    let word = ruled_cell(&cell, 86., &Vocab::default()).0;
    assert_eq!(word, "Check the local edition");
    assert_eq!(
        ruled_cell(&cell, 110., &Vocab::default()).0,
        "Check the<br>local edition"
    );
    assert!(!wraps_in_cell(&cell[0], &cell[1], 86., false));
}

#[test]
fn only_bookmarks_matching_visible_lines_on_the_target_page_are_headings() {
    let mut f = faces();
    f.outline.add(3, "摘 要\r", 1);
    f.outline.add(3, "方法", 2);
    f.outline.add(3, "結語", 1);
    f.outline.add(4, "後記", 1);
    f.outline.cover = Some("研究報告".into());
    let texts = ["摘要", "方法", "結語中的一段", "後記"];
    let items = texts
        .iter()
        .enumerate()
        .map(|(n, text)| {
            let mut i = body(text, 65., 400. - n as f32 * 24.);
            i.page = 3;
            i.fixed_pitch = Some(n == 0);
            i
        })
        .collect();
    let md = flow(
        &lines(items),
        &[],
        &f,
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap();
    assert!(md.starts_with("## 摘要\n\n### 方法\n\n"), "{md}");
    assert_eq!(md.lines().filter(|l| l.starts_with('#')).count(), 2);
    assert!(!md.contains("研究報告"));
}

#[test]
fn repeated_title_opens_the_first_bookmarked_section_only() {
    let mut f = faces();
    f.outline.cover = Some("學習與教學".into());
    f.outline.add(5, "摘要", 1);
    f.outline.add(5, "研究背景", 2);
    f.outline.add(6, "方法", 1);
    let read = |page, rows: &[(&str, f32)]| {
        let items = rows
            .iter()
            .enumerate()
            .map(|(n, (text, size))| {
                let mut item = run(text, 60., 500. - n as f32 * 24., 90., *size, "Book");
                item.page = page;
                item
            })
            .collect();
        flow(
            &lines(items),
            &[18.],
            &f,
            &Bullets(Vec::new()),
            &Vocab::default(),
        )
        .unwrap()
    };
    let title = ("學習與教學", 18.);
    let section = ("摘 要", 12.);
    assert_eq!(read(1, &[title]), "# 學習與教學");
    assert_eq!(
        read(5, &[title, section, ("研究背景", 12.)]),
        "# 學習與教學\n\n## 摘要\n\n### 研究背景"
    );
    assert_eq!(
        read(5, &[("學習與", 18.), ("教學", 18.), section]),
        "# 學習與教學\n\n## 摘要"
    );
    // A running title, a reference in the text or a coincidental match
    // without a visible top-level section must not start another article.
    for md in [
        read(6, &[title, ("方法", 12.)]),
        read(5, &[("前文", 12.), title, section]),
        read(5, &[("學習與教學", 12.), section]),
        read(5, &[title, ("摘要", 18.)]),
        read(5, &[("學習與教學研究", 18.), section]),
        read(5, &[title, ("摘要中的一段", 12.)]),
        read(5, &[title, ("研究背景", 12.)]),
    ] {
        assert!(!md.lines().any(|l| l.starts_with("# ")), "{md}");
    }
}

#[test]
fn typographic_spacing_is_removed_only_within_short_han_headings() {
    let mut f = faces();
    f.outline.cover = Some("研究報告".into());
    for section in ["引言", "摘要", "資料 分析", "Part A"] {
        f.outline.add(4, section, 1);
    }
    let mut items = vec![
        body("引", 50., 400.),
        body("言", 65., 400.),
        body("摘　要", 50., 370.),
        body("資料 分析", 50., 340.),
        body("Part A", 50., 310.),
        body("甲 乙", 50., 280.),
    ];
    for item in &mut items {
        item.page = 4;
    }
    let md = flow(
        &lines(items),
        &[],
        &f,
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap();
    assert_eq!(
        md,
        "## 引言\n\n## 摘要\n\n## 資料 分析\n\n## Part A\n\n甲 乙"
    );
}

#[test]
fn repeated_margin_fields_do_not_force_a_table_back_into_prose() {
    let frame = Frame {
        x: 0.,
        y: 0.,
        width: 600.,
        height: 800.,
    };
    let mut geometry = BTreeMap::new();
    let mut items = Vec::new();
    for page in 1..=3 {
        geometry.insert(page, (frame, vec![], vec![], Default::default()));
        let mut runs = vec![
            body("Journal", 40., 762.),
            body(if page == 3 { "Sidebar" } else { "Notes" }, 240., 762.),
            body("July", 480., 762.),
            body("Heading A", 60., 500.),
            body("Heading B", 300., 500.),
            body("Reading", 60., 460.),
            body("Example", 300., 460.),
            body("Team", 40., 50.),
            body("Series", 240., 50.),
            body(&format!("Page {page}"), 480., 50.),
        ];
        for i in &mut runs {
            i.page = page;
        }
        items.extend(runs);
    }
    let mut layout = Layout::from_items(items, &Default::default(), &geometry).unwrap();
    let read = |layout: &mut Layout, page, name| {
        let grid = Grid {
            group_xs: Vec::new(),
            xs: vec![40., 240., 490.],
            ys: vec![440., 485., 525.],
        };
        let source = format!(
            "Journal {name} July\n\nHeading A Heading B\n\nReading Example\n\nTeam Series Page {page}"
        );
        layout.page(
            page,
            frame,
            vec![grid],
            vec![],
            &Default::default(),
            &source,
            &|| false,
        )
    };
    let (md, _) = read(&mut layout, 1, "Notes").unwrap();
    assert!(
        md.contains("|Heading A|Heading B|\n|---|---|\n|Reading|Example|"),
        "{md}"
    );
    assert!(
        md.contains("Journal Notes July") && md.contains("Team Series Page 1"),
        "{md}"
    );
    assert!(read(&mut layout, 3, "Sidebar").is_none());
}

#[test]
fn side_folios_need_a_sequence_and_clear_margin() {
    let mut pages = BTreeMap::new();
    let mut geometry = BTreeMap::new();
    for page in 1..=5 {
        let mut n = body(
            &page.to_string(),
            if page % 2 == 0 { 20. } else { 374. },
            510.,
        );
        n.page = page;
        let mut article = body(
            "A paragraph of text drawn well inside both exterior margins.",
            65.,
            510.,
        );
        article.width = if page == 5 { 300. } else { 270. };
        article.page = page;
        pages.insert(page, vec![n, article]);
        geometry.insert(
            page,
            (
                Frame {
                    x: 0.,
                    y: 0.,
                    width: 400.,
                    height: 600.,
                },
                vec![],
                vec![],
                Default::default(),
            ),
        );
    }
    let found = side_folios(&pages, &geometry);
    assert_eq!(found.len(), 4);
    assert!(!found.iter().any(|id| id.0 == 5));
    pages.get_mut(&2).unwrap()[0].text = "240".into();
    pages.get_mut(&3).unwrap()[0].text = "198".into();
    assert!(side_folios(&pages, &geometry).is_empty());
}
#[test]
fn cjk_print_width_does_not_define_code() {
    let mut han = body("學習的歷程", 70., 430.);
    han.font = "ABC+Face-ETen-B5-H".into();
    assert!(cjk_print_run(&han));
    han.font = "Code Mono".into();
    assert!(!cjk_print_run(&han));
    han.font = "MingLiU".into();
    han.text = "if (x==1) { // 測試".into();
    assert!(!cjk_print_run(&han));
}

#[test]
fn copyright_lines_and_an_abstract_byline_are_not_chapters() {
    let mut f = faces();
    f.outline.add(4, "Contents", 1);
    f.outline.cover = Some("Research".into());
    let page = |number, data: &[(&str, f32, &str)]| {
        lines(
            data.iter()
                .enumerate()
                .map(|(j, (text, size, font))| {
                    let mut item = run(text, 40., 400. - j as f32 * 26., 100., *size, font);
                    item.page = number;
                    item
                })
                .collect(),
        )
    };
    let imprint = page(
        2,
        &[
            ("About the authors", 14., "Book"),
            ("Jo", 18., "Bold"),
            ("© 2007", 18., "Book"),
            ("ISBN 000", 18., "Book"),
        ],
    );
    let read = |l: &[Line]| flow(l, &[], &f, &Bullets(Vec::new()), &Vocab::default()).unwrap();
    let md = read(&imprint);
    assert_eq!(
        md.lines()
            .filter(|l| l.starts_with('#'))
            .collect::<Vec<_>>(),
        ["## About the authors"]
    );
    assert!(md.contains("© 2007\n\nISBN 000"));
    let translated = page(
        12,
        &[
            ("Research", 20., "Bold"),
            ("Jo", 18., "Book"),
            ("Abstract", 14., "Bold"),
            ("Results.", 12., "Book"),
        ],
    );
    let md = read(&translated);
    assert!(
        md.starts_with("## **Research**\n\nJo\n\n### **Abstract**"),
        "{md}"
    );
    assert!(f.outline.matter(&imprint[0..3]).is_none());
    assert!(f.outline.matter(&translated[1..]).is_none());
}

#[test]
fn split_paths_only_join_complete_fixed_pitch_selectors() {
    let column = |parts: &[&str], fixed| {
        lines(
            parts
                .iter()
                .enumerate()
                .map(|(i, text)| {
                    let mut item = body(text, 120., 500. - 14. * i as f32);
                    item.fixed_pitch = Some(fixed);
                    item
                })
                .collect(),
        )
    };
    let rows = ["$['abc']", "[4]", "$['xyz']", "['e']"];
    assert_eq!(
        path_cell(&column(&rows, true)).as_deref(),
        Some("\x60$['abc'][4]\x60<br>\x60$['xyz']['e']\x60")
    );
    assert!(path_cell(&column(&rows, false)).is_none());
    for bad in [
        "[a]",
        "[4,5]",
        "[3] or [4]",
        "['broken]",
        "['a|b']",
        "[",
        "]",
    ] {
        assert!(path_cell(&column(&["$['abc']", bad], true)).is_none());
    }
}

#[test]
fn only_an_intact_rtl_literal_in_a_latin_example_allows_flow() {
    let sample =
        "The assignment below demonstrates a short title in a different script.\nNAME=שלום";
    let mut example = vec![body("NAME=", 42., 620.), body("שלום", 72., 620.)];
    assert!(inline_examples(&example, sample));
    assert!(!inline_examples(&example, "NAME=שלום"));
    assert!(!inline_examples(&example, &sample.replace("שלום", "םולש")));
    example[1].x = 104.;
    assert!(!inline_examples(&example, sample));
    example[1].x = 72.;
    example.push(body("שלום", 96., 620.));
    assert!(!inline_examples(&example, sample));
}

#[test]
fn only_a_large_inter_table_gap_with_outside_content_splits_aligned_rules() {
    let group = || HorizontalBand {
        left: 110.,
        right: 395.,
        ys: vec![150., 173., 196., 340., 363., 386.],
        verticals: Vec::new(),
    };
    assert_eq!(
        split_bands(group(), &[body("Tall row", 127., 255.)]).len(),
        1
    );
    assert_eq!(
        split_bands(group(), &[body("Outside but not between", 52., 170.)]).len(),
        1
    );
    let bands = split_bands(group(), &[body("Appendix B", 45., 260.)]);
    assert_eq!(bands.len(), 2);
    assert_eq!(bands[0].ys, [150., 173., 196.]);
    assert_eq!(bands[1].ys, [340., 363., 386.]);
}
#[test]
fn alternating_folios_need_both_sides_and_recurring_interior_text() {
    let f = Frame {
        x: 0.,
        y: 0.,
        width: 600.,
        height: 800.,
    };
    let geometry = (1..=5)
        .map(|p| (p, (f, vec![], vec![], Default::default())))
        .collect();
    let pages = |both: bool| {
        (1..=5)
            .map(|p| {
                let page = p.to_string();
                let label = "Training manual";
                let (left, right) = if both && p % 2 == 0 {
                    (page.as_str(), label)
                } else {
                    (label, page.as_str())
                };
                let middle = if p == 4 { "Unique warning" } else { "Overview" };
                (
                    p,
                    vec![
                        body("Normal text.", 60., 500.),
                        body(left, 30., 25.),
                        body(middle, 252., 25.),
                        body(right, 560. - right.len() as f32 * 6., 25.),
                    ],
                )
            })
            .collect::<BTreeMap<u32, _>>()
    };
    use super::super::running::facing_feet;
    assert!(facing_feet(&pages(false), &geometry).is_empty());
    let sheet = pages(true);
    let feet = facing_feet(&sheet, &geometry);
    assert_eq!(feet.len(), 12);
    assert!(!feet.iter().any(|i| i.text.contains("Unique")));
}

#[test]
fn fraction_bar_orders_aligned_scripts_and_needs_physical_evidence() {
    let mut low = run("5", 24., 294., 5., 8., "F");
    low.baseline_shift = -6.;
    let mut high = run("3", 24., 303., 5., 8., "F");
    high.baseline_shift = 3.;
    let mut items = vec![low.clone(), high.clone()];
    for bars in [&[][..], &[[24., 29., 325.]], &[[27., 32., 302.]]] {
        stacked_fractions(&mut items, bars);
        assert_eq!(items.len(), 2);
    }
    let rule = [[24., 29., 301.]];
    stacked_fractions(&mut items, &rule);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].text, "3/5");
    assert_eq!(items[0].baseline_shift, 0.);
    low.text = "0".into();
    let mut zero = vec![high, low];
    stacked_fractions(&mut zero, &rule);
    assert_eq!(zero.len(), 2);
}

#[test]
fn count_headings_require_multiple_aligned_rows() {
    let band = HorizontalBand {
        left: 15.,
        right: 170.,
        ys: vec![200., 229., 244.],
        verticals: vec![],
    };
    let mut data = vec![run("#Logs #Queries", 20., 232., 54., 9., "F")];
    let row = |y| {
        [
            run("28", 22., y, 10., 9., "F"),
            run("100", 58., y, 15., 9., "F"),
            run("3.5", 99., y, 12., 9., "F"),
        ]
    };
    data.extend(row(215.));
    separate_count_headings(&band, &mut data);
    assert_eq!(data[0].text, "#Logs #Queries");
    data.extend(row(204.));
    separate_count_headings(&band, &mut data);
    assert_eq!(data[0].text, "#Logs");
    assert_eq!(data[1].text, "#Queries");
    let grid = resolve_horizontal_band(&band, &data).unwrap();
    assert_eq!(grid.xs.len(), 4);
    assert_eq!(grid.ys.len(), 4);
    data.pop();
    assert!(aligned_data_rows(&band, &grid.xs, &data.iter().collect::<Vec<_>>(), 9.).is_none());
}

#[test]
fn neighboring_rules_need_a_distinct_caption() {
    let section = || HorizontalBand {
        left: 26.,
        right: 194.,
        ys: vec![80., 94., 115., 137., 152., 177., 196.],
        verticals: vec![],
    };
    let line = |s| run(s, 36., 122., 128., 9., "F");
    assert_eq!(
        split_bands(section(), &[line("Table changes: totals")]).len(),
        1
    );
    let parts = split_bands(section(), &[line("Table 11: Added records")]);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].ys, [80., 94., 115.]);
    assert_eq!(parts[1].ys, [137., 152., 177., 196.]);
}

#[test]
fn repeated_reader_table_cell_must_explain_the_surplus_letters() {
    let md = "Some duplicate words\n\n|Some duplicate words|Bench|\n|---|---|";
    let exact = character_counts("Some duplicate words Bench");
    let mut read = character_counts(md);
    overlapping_rows(md, &exact, &mut read);
    assert_eq!(read, exact);
    let mut extra = character_counts(&format!("{md} Extra"));
    let before = extra.clone();
    overlapping_rows(md, &exact, &mut extra);
    assert_eq!(before, extra);
}

#[test]
fn recover_only_the_missing_copy_of_a_confirmed_repeated_exponent() {
    let mut terms = vec![
        run("-(3", 10., 20., 12., 10., "Body"),
        run("42", 22., 24., 9., 9., "Body"),
        run(")+1, (3", 31., 20., 28., 10., "Body"),
        run("42", 59., 24., 9., 9., "Body"),
        run(")-1", 68., 20., 10., 10., "Body"),
    ];
    let baseline = "-(3 )+1, (3 42)-1";
    let all = character_counts("-(342)+1, (342)-1");
    let check = |items: &[TextItem], raw: &str| {
        let mut read = character_counts(raw);
        repeated_power(items, raw, &all, &mut read);
        read == all
    };
    assert!(check(&terms, baseline));
    let rendered = lines(terms.clone());
    assert_eq!(rendered.len(), 1);
    assert_eq!(markdown(&runs(&rendered[0])), "-(3⁴²)+1, (3⁴²)-1");
    assert!(!check(&terms, "-(3 )+1, (3 42)-"));
    assert!(!check(&terms, "-(3 )+1, (3 )-1"));
    terms[3].render_mode = Some(3);
    assert!(!check(&terms, baseline));
    terms[3].render_mode = None;
    terms[3].x += 1.5;
    assert!(!check(&terms, baseline));
    terms[3].x -= 1.5;
    terms[3].y = 20.;
    assert!(!check(&terms, baseline));
}

#[test]
fn parenthesized_superscripts_fill_a_tight_gap_but_ordinary_labels_do_not() {
    let mut text = vec![
        run("Divide by 3", 10., 20., 50., 10., "Body"),
        run("(fitted value)", 60., 24., 55., 9., "Body"),
        run(", then round", 115., 20., 50., 10., "Body"),
    ];
    let result = lines(text.clone());
    assert_eq!(result.len(), 1);
    assert_eq!(
        markdown(&runs(&result[0])),
        "Divide by 3<sup>(fitted value)</sup>, then round"
    );
    text[0].text = "Above text".into();
    assert_eq!(lines(text).len(), 2);
}

#[test]
fn grouped_numeric_subcolumns_require_complete_matching_rows() {
    let band = HorizontalBand {
        left: 10.,
        right: 190.,
        ys: vec![10., 60., 100.],
        verticals: Vec::new(),
    };
    let mut items = vec![
        run("Low", 80., 90., 10., 10., "Body"),
        run("High", 140., 90., 10., 10., "Body"),
        run("Type", 12., 80., 35., 10., "Body"),
    ];
    for x in [65., 125.] {
        items.push(run("Min", x, 70., 10., 10., "Body"));
        items.push(run("Max", x + 30., 70., 10., 10., "Body"));
    }
    for (label, y) in [("A", 50.), ("B", 35.), ("C", 20.)] {
        items.push(run(label, 12., y, 10., 10., "Body"));
        for (x, value) in [(65., "10"), (95., "12"), (125., "20"), (155., "32")] {
            items.push(run(value, x, y, 10., 10., "Body"));
        }
    }
    let mut invalid = items.clone();
    invalid[3].text = "No match".into();
    assert!(paired_tables::grouped(&band, &mut invalid).is_none());
    assert_eq!(invalid.len(), items.len());
    invalid = items[..items.len() - 1].to_vec();
    assert!(paired_tables::grouped(&band, &mut invalid).is_none());
    let table = paired_tables::grouped(&band, &mut items).unwrap();
    assert_eq!(
        table.header,
        ["Type", "Low · Min", "Low · Max", "High · Min", "High · Max"]
    );
    assert!(table.markdown.contains("| B | 10 | 12 | 20 | 32 |"));
    assert!(items.is_empty());
}

#[test]
fn decimal_table_requires_intact_visible_digits_agreeing_with_the_surviving_suffixes() {
    let mut items = vec![
        run("Label", 5., 80., 30., 10., "Body"),
        run("Min", 40., 80., 20., 10., "Body"),
        run("Max", 70., 80., 20., 10., "Body"),
    ];
    for (label, y) in [("A", 60.), ("B", 40.)] {
        items.push(run(label, 15., y, 10., 10., "Body"));
        for (x, decimals) in [(42., "25"), (72., "45")] {
            items.push(run("0", x, y, 5., 10., "Body"));
            items.push(run(".", x + 5., y, 2., 10., "Body"));
            items.push(run(decimals, x + 7., y, 9., 10., "Body"));
        }
    }
    let source = "Intro\n\nLabel Min Max\n\nA*..*45\n\nB*.*25*.*45\n\nNote";
    let mut md = source.to_owned();
    paired_tables::decimal_rows(&mut md, &items);
    assert_eq!(
        md,
        "Intro\n\n| Label | Min | Max |\n| --- | --- | --- |\n| A | 0.25 | 0.45 |\n| B | 0.25 | 0.45 |\n\nNote"
    );
    for original in [
        source.replace("25", "99"),
        source.replace("Label", "Other"),
        source.replace("A*..*45", "Literal"),
    ] {
        let mut md = original.clone();
        paired_tables::decimal_rows(&mut md, &items);
        assert_eq!(md, original);
    }
    let mut md = source.to_owned();
    items[6].render_mode = Some(3);
    paired_tables::decimal_rows(&mut md, &items);
    assert_eq!(md, source);
    items[6].render_mode = None;
    items[6].x += 7.;
    paired_tables::decimal_rows(&mut md, &items);
    assert_eq!(md, source);
}

#[test]
fn ordered_list_after_colon_and_tall_dash_opens_without_escaping() {
    let f = faces();
    let page_lines = lines(vec![
        run(
            "Intro text leading into two items：",
            76.5,
            500.0,
            220.0,
            10.0,
            "Body",
        ),
        run("1. ", 76.5, 479.0, 10.0, 10.0, "Body"),
        run("建構了甚麼", 96.4, 479.0, 55.5, 11.0, "DFKai"),
        run("─", 153.2, 479.0, 20.0, 14.1, "Body"),
        run(
            "建構主義要探討的最根本問題。",
            175.4,
            479.0,
            160.0,
            10.0,
            "Body",
        ),
    ]);
    let md = flow(
        &page_lines,
        &[],
        &f,
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap();
    assert!(
        md.contains("1. 建構了甚麼 ─ 建構主義要探討的最根本問題。"),
        "expected unescaped ordered item with symmetric dash: {md}"
    );
}

#[test]
fn hanging_indent_outdent_separates_adjacent_references() {
    let f = faces();
    let page_lines = lines(vec![
        run(
            "Collins, A. (1983). A cognitive theory of inquiry",
            76.5,
            500.0,
            263.0,
            10.0,
            "Body",
        ),
        run(
            "(pp. 247–278). Hillsdale, NJ: Lawrence Erlbaum Associates.",
            96.4,
            485.0,
            241.0,
            10.0,
            "Body",
        ),
        run(
            "Derry, S. J. (2007). Using contrasting case activities",
            76.5,
            470.0,
            263.0,
            10.0,
            "Body",
        ),
        run(
            "of algebraic thinking. Journal, 9(3), 301–329.",
            96.4,
            455.0,
            180.0,
            10.0,
            "Body",
        ),
    ]);
    let md = flow(
        &page_lines,
        &[],
        &f,
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap();
    assert!(
        md.contains("Lawrence Erlbaum Associates.\n\nDerry, S. J."),
        "expected separate reference blocks: {md}"
    );
}

#[test]
fn centered_bold_diagram_label_separates_from_explanation() {
    let f = faces();
    let mut label = run("有關理解的表現", 110.8, 420.0, 63.0, 9.0, "Display");
    label.is_bold = true;
    let body_line = run(
        "要求學生以新方式運用已有知識",
        100.6,
        408.0,
        83.4,
        9.0,
        "Body",
    );
    let page_lines = lines(vec![label, body_line]);
    let md = flow(
        &page_lines,
        &[],
        &f,
        &Bullets(Vec::new()),
        &Vocab::default(),
    )
    .unwrap();
    assert_eq!(md, "**有關理解的表現**\n\n要求學生以新方式運用已有知識");
}

#[test]
fn dfyuan_and_cjk_punctuation_are_print_runs_not_code() {
    let mut han = body("圖一：學習元素關係圖", 70., 430.);
    han.font = "DFYuan-Md-HK-BF".into();
    assert!(cjk_print_run(&han));
    let mut punct = body("）。", 70., 430.);
    punct.font = "ABC+Face-ETen-B5-H".into();
    assert!(cjk_print_run(&punct));
    let mut comment = body("// 測試註解", 70., 430.);
    comment.font = "ABCDEF+TT1".into();
    assert!(!cjk_print_run(&comment));
}

#[test]
fn outline_matches_heading_with_parenthetical_duration_suffix() {
    let mut f = faces();
    f.outline.cover = Some("Teaching".into());
    f.outline.add(14, "Matrix Game on World Knowledge", 2);
    f.outline.add(18, "Process-Writing", 2);
    let p14 = lines(vec![
        {
            let mut item = run(
                "Matrix Game on World Knowledge",
                60.,
                500.,
                180.,
                10.5,
                "Bold",
            );
            item.page = 14;
            item
        },
        {
            let mut item = run(" (about 50 minutes)", 240., 500., 90., 10.5, "Italic");
            item.page = 14;
            item
        },
    ]);
    assert_eq!(f.outline.section(&p14, false), Some((3, 0)));
    let p18 = lines(vec![
        {
            let mut item = run("Process-Writing", 60., 500., 80., 10.5, "Bold");
            item.page = 18;
            item
        },
        {
            let mut item = run(" (4 × 50 minutes)", 142., 500., 80., 10.5, "Italic");
            item.page = 18;
            item
        },
    ]);
    assert_eq!(f.outline.section(&p18, false), Some((3, 0)));
}

#[test]
fn reconcile_fallback_page_skips_code_fences_and_caps_folio_removal() {
    let mut folio = run("13", 540., 400., 12., 10., "Bold");
    folio.page = 13;
    folio.is_bold = true;
    let mut body_item = run("Overview", 60., 700., 50., 12., "Body");
    body_item.page = 13;
    let mut layout = Layout::from_items(
        vec![folio.clone(), body_item],
        &std::collections::HashMap::new(),
        &BTreeMap::new(),
    )
    .unwrap();
    layout.faces.outline.add(13, "Summary", 2);
    layout.faces.side_folios.insert(folio_id(&folio));

    let mut md = concat!(
        "# Summary\n\n",
        "```python\n",
        "# Summary\n",
        "13\n",
        "```\n\n",
        "Table 1 caption **13**\n\n",
        "Total errors: **13**\n"
    )
    .to_owned();
    layout.reconcile_fallback_page(13, &mut md);
    assert!(md.starts_with("## Summary\n\n"), "{md}");
    assert!(md.contains("```python\n# Summary\n13\n```"), "{md}");
    assert!(
        md.contains("Table 1 caption\n\nTotal errors: **13**"),
        "{md}"
    );
}

#[test]
fn imprint_page_keeps_wrapped_author_biography_as_one_paragraph() {
    let mut f = faces();
    f.outline.cover = Some("Manual".into());
    f.outline.add(4, "Chapter 1", 1);
    let mut h = run("About the authors", 50., 740., 140., 14., "Book");
    h.page = 2;
    let mut l1 = run(
        "Alice writes systems software and has contributed to compilers",
        50.,
        710.,
        360.,
        10.5,
        "Book",
    );
    l1.page = 2;
    let mut l2 = run(
        "and document parsers across several open-source projects.",
        50.,
        696.,
        340.,
        10.5,
        "Book",
    );
    l2.page = 2;
    let mut c = run("© 2026 Press", 50., 660., 80., 10.5, "Book");
    c.page = 2;
    let mut i = run("ISBN 000", 50., 640., 60., 10.5, "Book");
    i.page = 2;
    let imprint = lines(vec![h, l1, l2, c, i]);
    let md = flow(&imprint, &[], &f, &Bullets(Vec::new()), &Vocab::default()).unwrap();
    assert!(
        md.contains(
            "Alice writes systems software and has contributed to compilers and document parsers across several open-source projects."
        ),
        "{md}"
    );
}

#[test]
fn grouped_header_cell_padding_uses_merged_group_width() {
    let xs = vec![40., 200., 350., 500.];
    let group_xs = vec![40., 200., 500.];
    // Row 0 has a centered group header crossing x=350 inside [200, 500];
    // Row 1 has padded data cells with 12pt padding on all sides.
    let mut cells: Vec<Vec<TextItem>> = vec![Vec::new(); 6];
    cells[1].push(run("Readings", 325., 700., 50., 10., "Bold"));
    cells[3].push(run("Sample", 52., 680., 40., 10., "Book"));
    cells[4].push(run("12.3", 212., 680., 24., 10., "Book"));
    cells[5].push(run("45.6", 362., 680., 24., 10., "Book"));
    let pad = cell_padding(&xs, &group_xs, &cells);
    assert!((pad - 12.0).abs() < 0.1, "expected 12pt padding, got {pad}");
}
