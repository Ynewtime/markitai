//! Block structure, escaping and links of the layout pass.
use super::*;
use lopdf::{
    Dictionary, Object, Stream,
    content::{Content, Operation},
    dictionary,
};

/// A positioned run as the extractor reports one: `width` in points from
/// `x`, the baseline at `y`.
fn run(text: &str, x: f32, y: f32, width: f32, size: f32, font: &str) -> TextItem {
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
        geometry.insert(page, (frame, vec![], vec![], vec![]));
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
            xs: vec![40., 240., 490.],
            ys: vec![440., 485., 525.],
        };
        let source = format!(
            "Journal {name} July\n\nHeading A Heading B\n\nReading Example\n\nTeam Series Page {page}"
        );
        layout.page(page, frame, vec![grid], vec![], &[], &source, &|| false)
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
                vec![],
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
