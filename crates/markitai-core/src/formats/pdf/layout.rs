//! Layout improvements only for pages with a reliable, upright text layer.
use super::geometry::{Frame, Grid, HorizontalBand, Mark, PageGeometry};
use pdf_inspector::{TextItem, types::ItemType};
use std::collections::{BTreeMap, HashSet};

#[path = "book.rs"]
pub(super) mod book;
#[path = "book_flow.rs"]
mod book_flow;
#[path = "contents.rs"]
mod contents;
#[path = "fields.rs"]
pub(super) mod fields;
#[path = "links.rs"]
pub(super) mod links;
#[path = "paired_tables.rs"]
pub(super) mod paired_tables;
#[cfg(test)]
#[path = "structure_tests.rs"]
mod structure_tests;
#[path = "unruled.rs"]
mod unruled;

const MAX_ITEMS: usize = 250_000;
const MAX_TEXT: usize = 16 * 1024 * 1024;
const MAX_PAGE_ITEMS: usize = 20_000;

pub(super) struct Layout {
    pages: BTreeMap<u32, Vec<TextItem>>,
    faces: Faces,
    vocab: Vocab,
    carry: Carry,
    figures: Vec<super::figures::Figure>,
}

/// Document-wide vocabulary collected across all non-code text items so
/// line-wrap hyphenation (`transla-` `tion`, `us-` `ing`, `docu-` `ment`)
/// rejoins cleanly when backed by whole-word evidence in the same document,
/// while genuine compounds (`high-` `level`, `extra-` `ordinary`) stay
/// hyphenated without stray spaces.
#[derive(Default)]
pub(super) struct Vocab {
    words: HashSet<String>,
    stems: HashSet<String>,
    hyphenated: HashSet<String>,
    capitals: HashSet<String>,
}

impl Vocab {
    fn finalize_stems(&mut self) {
        self.stems = super::collect_doc_stems(&self.words);
    }
    fn observe(&mut self, text: &str) {
        super::observe_words(
            text,
            false,
            &mut self.words,
            &mut self.hyphenated,
            Some(&mut self.capitals),
        );
    }
}

/// The document's type: its heading sizes, and the faces of its text, the
/// body's and those its headings are set in. A browser sets `<h4>`–`<h6>` at
/// or below the body size in a bold face, so size alone does not find them;
/// the face does, when the same face sets a heading by size elsewhere or is
/// bold.
#[derive(Default)]
struct Faces {
    side_folios: HashSet<(u32, u32, u32)>,
    split_margins: HashSet<(u32, u32, u32)>,
    outline: Outline,
    /// Heading sizes, largest first.
    headings: Vec<f32>,
    /// The body text's size.
    body: f32,
    /// The face with most characters at the body size.
    body_font: Option<String>,
    /// Faces other than the body's that set text at a heading size, and bold
    /// faces.
    heading_fonts: HashSet<String>,
}

/// What a page passes to the next one it renders.
#[derive(Clone, Default)]
pub(super) struct Carry {
    /// The prose line pitch, in em, of the last page that showed one.
    pitch: Option<f32>,
    /// The page whose last block was a table that may continue, with what
    /// its continuation keeps to.
    table: Option<(u32, Ending)>,
}

impl Carry {
    pub(super) fn has_table(&self) -> bool {
        self.table.is_some()
    }
}

/// A table that ends a page, low enough on it to continue on the next.
#[derive(Clone)]
enum Ending {
    /// A ruled table's column borders, header cells, bottom Y and page height.
    Ruled {
        xs: Vec<f32>,
        header: Vec<String>,
        bottom: f32,
        frame_height: f32,
    },
    /// A borderless table's columns and line pitch.
    Unruled(unruled::Shape),
}

/// A table continues on the next page only when it ends in the lowest
/// fifth of its page: a table the page break did not cut ends higher, and a
/// table at the top of the next page is then a new one.
const CONTINUED_BAND: f32 = 0.2;
/// Column borders of a table and of its continuation agree within this many
/// points.
const SAME_BORDER: f32 = 1.5;

/// What borderless-table detection on a page needs beyond the page's text.
struct Tables<'a> {
    /// The table that ended the previous page.
    continued: Option<&'a Ending>,
    /// The running text's line pitch on the last page that showed one;
    /// this page's own replaces it.
    pitch: &'a mut Option<f32>,
    /// Whether the page's structure tree holds table cells: the page reader
    /// reads those tables from the tags, and geometry defers to them.
    tagged: &'a dyn Fn() -> bool,
    figures: &'a [super::figures::Figure],
    vocab: &'a Vocab,
}

impl Layout {
    /// The selected pages' positioned text from the document the page
    /// reader loaded; `None` when it could not load the file.
    #[cfg(test)]
    pub(super) fn read(
        pdf: Option<&pdf_inspector::LoadedPdf>,
        selected: &HashSet<u32>,
        geometry: &BTreeMap<u32, PageGeometry>,
    ) -> std::result::Result<Self, &'static str> {
        let Some(Ok((items, rotations))) = pdf.map(|pdf| {
            pdf.text_with_positions_and_rotations(
                Some(selected),
                pdf_inspector::PositionOptions::new().bold_from_weight(true),
            )
        }) else {
            return Err("positioned text could not be decoded");
        };
        Self::from_items(items, &rotations, geometry)
    }

    /// Build layout state from already-extracted positioned items so the PDF
    /// reader shares one positioned-text pass across layout, image placement,
    /// title selection, running headers/footers and annotations.
    pub(super) fn from_items(
        items: Vec<TextItem>,
        rotations: &std::collections::HashMap<u32, pdf_inspector::PageRotation>,
        geometry: &BTreeMap<u32, PageGeometry>,
    ) -> std::result::Result<Self, &'static str> {
        if items.len() > MAX_ITEMS || items.iter().map(|i| i.text.len()).sum::<usize>() > MAX_TEXT {
            return Err("positioned text exceeds the layout budget");
        }
        let mut pages: BTreeMap<u32, Vec<TextItem>> = BTreeMap::new();
        let mut sizes = BTreeMap::<i32, usize>::new();
        // Track character counts excluding tiny (<= 8.5pt) text confined to
        // the bottom 16% margin band so a long legal/copyright footer never
        // hijacks `body` away from genuine 10-12pt body prose on short pages.
        let mut body_region_sizes = BTreeMap::<i32, usize>::new();
        // Characters per size and face, and the bold faces.
        let mut fonts = BTreeMap::<(i32, String), usize>::new();
        let mut bold_fonts = HashSet::new();
        let mut vocab = Vocab::default();
        // Only a wrapped run ending in a hyphen can consult this dictionary.
        let may_wrap = items
            .iter()
            .any(|i| i.text.trim_end().ends_with(['-', '\u{2010}']));
        for mut item in items {
            if rotations.contains_key(&item.page) {
                continue;
            }
            // Table cells often use a smaller size than prose; counting them
            // would make ordinary paragraphs look like headings.
            let in_table = geometry
                .get(&item.page)
                .is_some_and(|(_, grids, bands, _)| {
                    let (x, y) = (item.x + item.width / 2., item.y + item.height / 2.);
                    grids.iter().any(|grid| {
                        x >= grid.xs[0]
                            && x <= grid.xs[grid.xs.len() - 1]
                            && y >= grid.ys[0]
                            && y <= grid.ys[grid.ys.len() - 1]
                    }) || bands.iter().any(|band| {
                        x >= band.left
                            && x <= band.right
                            && y >= band.ys[0]
                            && y <= band.ys[band.ys.len() - 1]
                    })
                });
            let in_tiny_footer = item.font_size <= 8.5
                && geometry
                    .get(&item.page)
                    .is_some_and(|(frame, ..)| item.y <= frame.height * 0.16);
            // CJK publishing faces often mark every ideograph as one em
            // wide. This is ordinary prose, not evidence of source code.
            if item.fixed_pitch == Some(true) && cjk_print_run(&item) {
                item.fixed_pitch = Some(false);
            }
            // Fixed-pitch code blocks do not define the body size either.
            let code = item.fixed_pitch == Some(true);
            let prose = !code && matches!(item.item_type, ItemType::Text) && valid(&item);
            if may_wrap && prose {
                vocab.observe(&item.text);
            }
            if prose && !in_table {
                let key = (item.font_size * 10.).round() as i32;
                // Letters and digits: a large icon (a dingbat before a
                // section's title) sets no heading size.
                let count = item.text.chars().filter(|c| c.is_alphanumeric()).count();
                if count > 0 {
                    *sizes.entry(key).or_default() += count;
                    if !in_tiny_footer {
                        *body_region_sizes.entry(key).or_default() += count;
                    }
                    *fonts.entry((key, item.font.clone())).or_default() += count;
                }
                if item.is_bold && !item.is_italic {
                    bold_fonts.insert(item.font.clone());
                }
            }
            pages.entry(item.page).or_default().push(item);
        }
        vocab.finalize_stems();
        let total_size_chars: usize = sizes.values().sum();
        let raw_body = sizes
            .iter()
            .max_by_key(|(_, count)| **count)
            .map_or(12., |(size, _)| *size as f32 / 10.);
        let body = if raw_body <= 8.5 {
            let body_candidate = body_region_sizes
                .iter()
                .filter(|&(&k, &c)| (90..=130).contains(&k) && c >= 60)
                .max_by_key(|(_, count)| **count)
                .map(|(&k, _)| k as f32 / 10.);
            let raw_key = (raw_body * 10.).round() as i32;
            let raw_total = sizes.get(&raw_key).copied().unwrap_or(0);
            let raw_outside_footer = body_region_sizes.get(&raw_key).copied().unwrap_or(0);
            if raw_total > 0 && raw_outside_footer * 5 <= raw_total {
                body_candidate.unwrap_or(raw_body)
            } else {
                raw_body
            }
        } else {
            raw_body
        };
        let mut headings = Vec::<f32>::new();
        let mut secondary_body_keys = HashSet::<i32>::new();
        for (&size_key, &count) in sizes.iter().rev() {
            let size = size_key as f32 / 10.;
            // A larger size carrying >= 38% of a multi-paragraph document's
            // non-table text (e.g. 12pt body prose on a 1-page paper whose 9pt
            // abstract slightly outnumbers it) is secondary prose, not a heading tier.
            if size > body * 1.15 && count >= 500 && count * 100 >= total_size_chars * 38 {
                secondary_body_keys.insert(size_key);
                continue;
            }
            if size > body * 1.15
                && headings
                    .last()
                    .is_none_or(|previous| (*previous - size).abs() > size * 0.05)
            {
                headings.push(size);
            }
        }
        let body_key = (body * 10.).round() as i32;
        let body_font = fonts
            .iter()
            .filter(|((key, _), _)| *key == body_key)
            .max_by_key(|(_, count)| **count)
            .map(|((_, font), _)| font.clone());
        let mut heading_fonts: HashSet<String> = fonts
            .keys()
            .filter(|(key, _)| {
                *key as f32 / 10. > body * 1.15 && !secondary_body_keys.contains(key)
            })
            .map(|(_, font)| font.clone())
            .collect();
        heading_fonts.extend(bold_fonts);
        if let Some(body_font) = &body_font {
            heading_fonts.remove(body_font);
        }
        let mut side_folios = side_folios(&pages, geometry);
        side_folios.extend(
            super::running::facing_feet(&pages, geometry)
                .into_iter()
                .map(folio_id),
        );
        let split_margins = super::running::split_margins(&pages, geometry)
            .into_iter()
            .map(folio_id)
            .collect();
        Ok(Self {
            pages,
            faces: Faces {
                side_folios,
                split_margins,
                outline: Outline::default(),
                headings,
                body,
                body_font,
                heading_fonts,
            },
            vocab,
            carry: Carry::default(),
            figures: Vec::new(),
        })
    }

    pub(super) fn set_outline(
        &mut self,
        mut outline: Outline,
        title: Option<&str>,
        frame: Option<Frame>,
    ) {
        // Some publications start the outline in the second column of
        // the very first page. A distinct display title at its left is
        // still the root of the document.
        if outline
            .pages
            .first_key_value()
            .is_some_and(|(&n, _)| n == 1)
            && let Some(items) = self.pages.get(&1)
            && let Some(frame) = frame
            && items.len() <= 10_000
            && cover_regions(
                &lines(
                    items
                        .iter()
                        .filter(|i| {
                            matches!(i.item_type, ItemType::Text)
                                && !i.text.trim().is_empty()
                                && !icon(i, self.faces.body)
                        })
                        .cloned()
                        .collect(),
                ),
                frame,
                self.faces.body,
            )
            .is_some()
        {
            outline.sidebar = true;
            outline.imprints = book::repeated_imprints(&self.pages, &self.faces, frame);
            for page in outline.pages.values_mut() {
                // A printed chapter starts with "3." on one line and
                // the name below. Compare a combined key without adding
                // text from the bookmark to the document.
                let fragments: Vec<_> = page
                    .iter()
                    .filter_map(|(k, &level)| {
                        let rest = k.strip_prefix("Chapter")?;
                        let n = rest.find(|c: char| !c.is_ascii_digit())?;
                        (n > 0 && n <= 3).then(|| (format!("{}.{}", &rest[..n], &rest[n..]), level))
                    })
                    .collect();
                for (k, v) in fragments {
                    page.entry(k).or_insert(v);
                }
            }
        }

        // A separate cover precedes the first bookmarked chapter. A bookmark
        // for the first page may itself name the document, so keep its level.
        if let Some((&first, _)) = outline.pages.first_key_value()
            && first > 1
            && let Some(title) = title
        {
            outline.cover = Some(heading_key(title.chars()));
        }
        self.faces.outline = outline;
    }

    pub(super) fn chart_regions(
        &self,
        number: u32,
        candidates: &[super::figures::Candidate],
    ) -> Vec<super::figures::Candidate> {
        self.pages.get(&number).map_or_else(Vec::new, |items| {
            super::figures::resolve_regions(items, candidates)
        })
    }

    pub(super) fn set_figures(&mut self, figures: Vec<super::figures::Figure>) {
        self.figures = figures;
    }

    pub(super) fn carry(&self) -> Carry {
        self.carry.clone()
    }

    pub(super) fn set_carry(&mut self, carry: Carry) {
        self.carry = carry;
    }

    /// Reconcile a page rendered by the fallback reader against document-wide
    /// PDF outline bookmarks and running side-margin folios already proven by
    /// the layout pass.
    pub(super) fn reconcile_fallback_page(&self, page: u32, markdown: &mut String) {
        let step_fence = |line: &str, fence: &mut Option<(u8, usize)>| -> bool {
            let trimmed = line.trim_start();
            if let Some((fc, flen)) = *fence {
                let run = trimmed.bytes().take_while(|&b| b == fc).count();
                if run >= flen && trimmed[run..].trim().is_empty() {
                    *fence = None;
                }
                return true;
            }
            if let Some(&fc) = trimmed.as_bytes().first()
                && (fc == b'`' || fc == b'~')
            {
                let run = trimmed.bytes().take_while(|&b| b == fc).count();
                if run >= 3 {
                    *fence = Some((fc, run));
                    return true;
                }
            }
            false
        };
        if let Some(titles) = self.faces.outline.pages.get(&page) {
            let offset =
                usize::from(self.faces.outline.cover.is_some() || self.faces.outline.sidebar);
            let mut changed = false;
            let mut out = String::with_capacity(markdown.len() + 16);
            let mut fence = None;
            for (idx, line) in markdown.split('\n').enumerate() {
                if idx > 0 {
                    out.push('\n');
                }
                if step_fence(line, &mut fence) {
                    out.push_str(line);
                    continue;
                }
                let trimmed = line.trim_start();
                let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
                if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
                    let rest = trimmed[hashes + 1..].trim();
                    let plain = rest.replace("**", "").replace('*', "");
                    let key = heading_key(plain.chars());
                    let matched = titles.get(&key).or_else(|| {
                        strip_parenthetical_suffix(&plain)
                            .and_then(|base| titles.get(&heading_key(base.chars())))
                    });
                    if let Some(&level) = matched {
                        let target = (level + offset).min(6);
                        if target != hashes {
                            for _ in 0..target {
                                out.push('#');
                            }
                            out.push(' ');
                            out.push_str(rest);
                            changed = true;
                            continue;
                        }
                    }
                }
                out.push_str(line);
            }
            if changed {
                *markdown = out;
            }
        }
        // Strip running side-margin folios already proven by document-wide
        // geometry on this page (e.g., `**13**` appended to a table caption
        // when a table page fell back to the primary reader), at most once per
        // proven physical folio item and never inside fenced code blocks.
        if !self.faces.side_folios.is_empty()
            && let Some(items) = self.pages.get(&page)
        {
            let mut remaining: Vec<(String, bool)> = items
                .iter()
                .filter(|i| self.faces.side_folios.contains(&folio_id(i)))
                .filter_map(|i| {
                    let text = i.text.trim();
                    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| (text.to_owned(), i.is_bold))
                })
                .collect();
            if !remaining.is_empty() {
                let mut lines_out: Vec<String> = Vec::new();
                let mut changed = false;
                let mut fence = None;
                let mut skip_blank = false;
                for line in markdown.lines() {
                    if skip_blank && line.trim().is_empty() {
                        skip_blank = false;
                        continue;
                    }
                    skip_blank = false;
                    if step_fence(line, &mut fence) || remaining.is_empty() {
                        lines_out.push(line.to_owned());
                        continue;
                    }
                    let trimmed = line.trim();
                    let plain = trimmed.trim_matches('*').trim();
                    if let Some(pos) = remaining.iter().position(|(f, _)| f == plain) {
                        remaining.remove(pos);
                        changed = true;
                        if lines_out.last().is_some_and(|l| l.trim().is_empty()) {
                            skip_blank = true;
                        }
                        continue;
                    }
                    let mut updated = line.to_owned();
                    let mut idx = 0;
                    while idx < remaining.len() {
                        let (ref f, is_bold) = remaining[idx];
                        if !is_bold {
                            idx += 1;
                            continue;
                        }
                        let bold_suffix = format!(" **{f}**");
                        if let Some(stripped) = updated.strip_suffix(&bold_suffix) {
                            updated = stripped.trim_end().to_owned();
                            remaining.remove(idx);
                            changed = true;
                            continue;
                        }
                        let bold_prefix = format!("**{f}** ");
                        if let Some(stripped) = updated.strip_prefix(&bold_prefix) {
                            updated = stripped.trim_start().to_owned();
                            remaining.remove(idx);
                            changed = true;
                            continue;
                        }
                        idx += 1;
                    }
                    lines_out.push(updated);
                }
                if changed {
                    *markdown = lines_out.join("\n").trim_matches('\n').to_owned();
                }
            }
        }
    }

    /// Borrow a non-rotated page's positioned text items retained after layout.
    pub(super) fn page_items(&self, number: u32) -> Option<&[TextItem]> {
        self.pages.get(&number).map(Vec::as_slice)
    }

    /// Pages are rendered in ascending order: a table ending one page may
    /// continue at the top of the next. `tagged` tells whether the page's
    /// structure tree holds table cells; it is asked only when a borderless
    /// table is found. Also whether the page's Markdown starts with a table
    /// that continues the table ending the previous page's Markdown.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn page(
        &mut self,
        number: u32,
        frame: Frame,
        grids: Vec<Grid>,
        bands: Vec<HorizontalBand>,
        marks: &super::geometry::PageMarks,
        baseline: &str,
        tagged: &dyn Fn() -> bool,
    ) -> Option<(String, bool)> {
        let figures = std::mem::take(&mut self.figures);
        let mut items = self.pages.get(&number)?.clone();
        if figures.is_empty() {
            stacked_fractions(&mut items, &marks.short_rules);
        }
        let continued = self
            .carry
            .table
            .take()
            .filter(|(page, _)| page + 1 == number)
            .map(|(_, shape)| shape);
        let mut tables = Tables {
            continued: continued.as_ref(),
            pitch: &mut self.carry.pitch,
            tagged,
            figures: &figures,
            vocab: &self.vocab,
        };
        let page = render(
            items,
            &self.faces,
            frame,
            grids,
            bands,
            &marks.bullets,
            baseline,
            &mut tables,
        )?;
        self.carry.table = page.ending.and_then(|(bottom, ending)| match ending {
            Ending::Ruled {
                xs,
                header,
                bottom: b,
                ..
            } => Some((
                number,
                Ending::Ruled {
                    xs,
                    header,
                    bottom: b,
                    frame_height: frame.height,
                },
            )),
            Ending::Unruled(shape) if bottom <= frame.height * CONTINUED_BAND => {
                Some((number, Ending::Unruled(shape)))
            }
            Ending::Unruled(_) => None,
        });
        Some((page.markdown, page.continues))
    }
}

/// Pages read for a document's most prominent text ([`title`]).
pub(super) const TITLE_PAGES: usize = 3;
/// How much larger than the body text a title is, at least.
const TITLE_RATIO: f32 = 1.2;
/// A title's lines at most, and its characters: more is a paragraph.
const TITLE_LINES: usize = 4;
const TITLE_CHARS: usize = 200;

/// A superscript digit or sign, as the extractor fuses a footnote mark
/// into its word (`Outlook¹`).
fn superscript(c: char) -> bool {
    matches!(
        c,
        '\u{b9}' | '\u{b2}' | '\u{b3}' | '\u{2070}' | '\u{2074}'..='\u{207f}'
    )
}

/// The lines of one title, with a space unless both sides are CJK.
fn join_title(parts: &[&str]) -> String {
    let wide = |c: Option<char>| c.is_some_and(|c| c as u32 >= 0x2E80);
    let mut text = String::new();
    for part in parts.iter().map(|part| part.trim()) {
        if !text.is_empty() && !(wide(text.chars().last()) && wide(part.chars().next())) {
            text.push(' ');
        }
        text.push_str(part);
    }
    text
}

/// The most prominent visible text of `items`, a document's first
/// [`TITLE_PAGES`] pages, that names the document (`titles::usable_title`), the title a reader
/// sees: the largest text at least [`TITLE_RATIO`] times the body size
/// (the size most of those pages' characters have), on the earliest page
/// that has such text, including up to [`TITLE_LINES`] consecutive lines
/// at that size. Raised footnote marks, text `visible`
/// rejects (white on white, outside the page) and a candidate that is
/// no name (`2025`, a page number, an id) are passed over for the next
/// one. Text repeated atop every page is not: a policy prints its title
/// atop each page. Python markitai 1.3.0 reads the same title
/// (`converter/pdf_title.py`).
pub(super) fn title(
    items: Vec<TextItem>,
    visible: &mut dyn FnMut(&TextItem) -> bool,
) -> Option<String> {
    let mut by_page = BTreeMap::<u32, Vec<TextItem>>::new();
    for item in items {
        if matches!(item.item_type, ItemType::Text) && valid(&item) {
            by_page.entry(item.page).or_default().push(item);
        }
    }
    // (size key in tenths of a point, size, baseline, text) of each line.
    let mut pages = Vec::new();
    for items in by_page.into_values() {
        let mut found = Vec::new();
        for line in lines(items) {
            let kept: Vec<&TextItem> = line
                .items
                .iter()
                .filter(|item| {
                    !item.text.trim().is_empty() && item.baseline_shift <= 0. && visible(item)
                })
                .collect();
            let Some(size) = kept.iter().map(|item| item.font_size).reduce(f32::max) else {
                continue;
            };
            let mut text = String::new();
            let mut previous: Option<&TextItem> = None;
            for item in kept.into_iter().filter(|item| item.font_size >= size * 0.7) {
                if previous.is_some_and(|p| {
                    p.text.ends_with(char::is_whitespace)
                        || item.text.starts_with(char::is_whitespace)
                        || item.x - (p.x + p.width) > item.font_size.min(p.font_size) * 0.12
                }) {
                    text.push(' ');
                }
                // A footnote mark the extractor fused into its word.
                text.extend(item.text.trim().chars().filter(|c| !superscript(*c)));
                previous = Some(item);
            }
            found.push(((size * 10.).round() as i32, size, line.y, text));
        }
        pages.push(found);
    }
    let mut weight = BTreeMap::<i32, usize>::new();
    for (key, _, _, text) in pages.iter().flatten() {
        *weight.entry(*key).or_default() += text.chars().count();
    }
    // The smaller size of two that set as many characters.
    let body = weight
        .iter()
        .rev()
        .max_by_key(|(_, count)| **count)
        .map(|(key, _)| *key as f32 / 10.)?;
    for lines in &pages {
        let mut keys: Vec<i32> = lines.iter().map(|line| line.0).collect();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        keys.dedup();
        for key in keys {
            if (key as f32 / 10.) < body * TITLE_RATIO {
                break;
            }
            for (index, (_, size, y, text)) in lines.iter().enumerate() {
                if lines[index].0 != key {
                    continue;
                }
                let (mut parts, mut last) = (vec![text.as_str()], *y);
                for (next_key, next_size, next_y, next_text) in &lines[index + 1..] {
                    if parts.len() == TITLE_LINES {
                        break;
                    }
                    if *next_key != key {
                        // Beside it, on the same band of the page.
                        if next_y + next_size * 0.8 > last - size * 0.2 {
                            continue;
                        }
                        break;
                    }
                    if last - next_y > size * NEW_BLOCK {
                        break;
                    }
                    parts.push(next_text);
                    last = *next_y;
                }
                let joined = join_title(&parts);
                if joined.chars().count() > TITLE_CHARS {
                    continue;
                }
                if let Some(title) = crate::titles::usable_title(&joined, false) {
                    return Some(title);
                }
            }
        }
    }
    None
}

fn valid(item: &TextItem) -> bool {
    [
        item.x,
        item.y,
        item.width,
        item.height,
        item.font_size,
        item.rotation,
        item.baseline_shift,
    ]
    .iter()
    .all(|n| n.is_finite())
        && item.width >= 0.
        && item.height > 0.
        && item.font_size > 1.
        && item.font_size < 1000.
        && item.rotation.abs() < 0.1
        // A super/subscript run is measured from its anchor's baseline.
        && item.baseline_shift.abs() < item.font_size * 1.5
        && !matches!(item.render_mode, Some(3 | 7))
        && !item.text.chars().any(|c| {
            c == '\u{fffd}'
                || (c.is_control() && !c.is_whitespace())
                || matches!(c as u32, 0xe000..=0xf8ff | 0xf0000..=0xffffd | 0x100000..=0x10fffd)
        })
}

/// `text` without the destinations of links the page reader made from bare
/// URLs (`[https://a.b](https://a.b)`): the URL is page text once.
fn without_url_destinations(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("](") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("](") {
        let label = rest[..at].rfind('[').map(|open| &rest[open + 1..at]);
        let tail = &rest[at + 2..];
        match (label, tail.find(')')) {
            (Some(label), Some(close)) if tail[..close] == *label => {
                output.push_str(&rest[..at + 1]);
                rest = &tail[close + 1..];
            }
            _ => {
                output.push_str(&rest[..at + 2]);
                rest = tail;
            }
        }
    }
    output.push_str(rest);
    std::borrow::Cow::Owned(output)
}

/// A letter of a right-to-left script: Hebrew, Arabic, Syriac, Thaana, N'Ko,
/// Samaritan, Mandaic and their presentation forms.
fn is_right_to_left(c: char) -> bool {
    matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF | 0x10800..=0x10FFF | 0x1E800..=0x1EFFF)
}

/// One short, intact RTL literal in a left-to-right example does not
/// require reordering columns. The positioned text must already agree
/// with the bidirectional reader. Never put split runs back in X order.
fn inline_examples(items: &[TextItem], baseline: &str) -> bool {
    let mut rows = Vec::new();
    let mut total = 0;
    for item in items {
        let mut count = 0;
        for word in item
            .text
            .split(|c| !is_right_to_left(c))
            .filter(|s| !s.is_empty())
        {
            count += word.chars().count();
            if count > 16 || !baseline.contains(word) {
                return false;
            }
        }
        if count == 0 {
            continue;
        }
        total += count;
        if total > 32 || rows.iter().any(|y: &f32| (*y - item.y).abs() < 2.) {
            return false;
        }
        rows.push(item.y);
        if !item
            .text
            .chars()
            .take_while(|c| !is_right_to_left(*c))
            .any(|c| c.is_ascii_alphabetic())
            && !items.iter().any(|left| {
                (left.y - item.y).abs() < 1.
                    && left.x < item.x
                    && (left.x + left.width - item.x).abs() < 1.5
                    && left.text.ends_with('=')
                    && left.text.chars().any(|c| c.is_ascii_alphabetic())
            })
        {
            return false;
        }
    }
    total > 0
        && baseline
            .chars()
            .filter(char::is_ascii_alphabetic)
            .take(total * 8)
            .count()
            == total * 8
}

fn character_counts(text: &str) -> BTreeMap<char, usize> {
    let mut counts = BTreeMap::new();
    // These are generated decorations in the original native Markdown, not
    // arbitrary source HTML to interpret. Unknown constructs fail agreement.
    let text = without_url_destinations(text);
    let stripped;
    let visible = if text.contains('<') {
        stripped = text
            .replace("<u>", "")
            .replace("</u>", "")
            .replace("<s>", "")
            .replace("</s>", "")
            .replace("<sup>", "")
            .replace("</sup>", "")
            .replace("<sub>", "")
            .replace("</sub>", "")
            .replace("<br>", "");
        stripped.as_str()
    } else {
        &text
    };
    // Many pages contain thousands of ASCII letters. Accumulate them
    // directly and visit the tree only once per distinct character.
    let mut ascii = [0usize; 128];
    for c in visible.chars() {
        if c.is_ascii_alphanumeric() {
            ascii[c as usize] += 1;
        } else if !c.is_ascii() && c.is_alphanumeric() {
            *counts.entry(c).or_default() += 1;
        }
    }
    for (n, count) in ascii.into_iter().enumerate() {
        if count != 0 {
            counts.insert(n as u8 as char, count);
        }
    }
    counts
}

/// A reader may collapse a repeated exponent on the same line. Require
/// two distinct, tight runs in the visible text, both raised after a
/// number and before a closing delimiter. Reconcile only one missing
/// copy, and only when that accounts for the entire difference.
fn repeated_power(
    items: &[TextItem],
    baseline: &str,
    all: &BTreeMap<char, usize>,
    read: &mut BTreeMap<char, usize>,
) {
    let mut prev: Option<(&TextItem, char)> = None;
    for triple in items.windows(3) {
        let [left, power, right] = triple else {
            continue;
        };
        if !(1..=5).contains(&power.text.len()) || !power.text.bytes().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Some(base) = left.text.chars().next_back().filter(char::is_ascii_digit) else {
            continue;
        };
        if !right.text.starts_with([')', ']', '}'])
            || (left.x + left.width - power.x).abs() > 0.5
            || (power.x + power.width - right.x).abs() > 0.5
            || (left.y - right.y).abs() > 0.3
            || (left.font_size - right.font_size).abs() > 0.2
            || !(0.55..=0.91).contains(&(power.font_size / left.font_size))
            || !(0.2..=0.6).contains(&((power.y - left.y) / left.font_size))
            || triple
                .iter()
                .any(|item| item.baseline_shift != 0. || matches!(item.render_mode, Some(3 | 7)))
        {
            continue;
        }
        if let Some((last, digit)) = prev
            && digit == base
            && power.text == last.text
            && (power.y - last.y).abs() < 0.3
            && power.x >= last.x + last.width
            && (power.font_size - last.font_size).abs() < 0.2
            && (baseline.contains(&format!("{base} {}", power.text))
                || baseline.contains(&format!("{base}{}", power.text)))
        {
            let mut candidate = read.clone();
            for c in power.text.chars() {
                *candidate.entry(c).or_default() += 1;
            }
            if &candidate == all {
                *read = candidate;
            }
            return;
        }
        prev = Some((power, base));
    }
}

/// The baseline table detector can repeat the adjacent prose in a
/// synthetic row, including two footnotes side by side. Only discount
/// duplicates when every surplus letter is accounted for by a line also
/// in that row or a shared prefix at the table boundary. The usual exact
/// comparison (including separate proofs for page numbers) still applies.
fn overlapping_rows(baseline: &str, all: &BTreeMap<char, usize>, read: &mut BTreeMap<char, usize>) {
    if baseline.len() > 64 * 1024
        || !baseline.contains("|---")
        || !read
            .iter()
            .any(|(c, &n)| c.is_alphabetic() && n > all.get(c).copied().unwrap_or(0))
    {
        return;
    }
    let plain = without_url_destinations(baseline);
    let key = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
    };
    let mut rows = Vec::new();
    let mut prose = Vec::new();
    let mut pairs = Vec::new();
    let mut prev = String::new();
    for line in plain.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let text = key(line);
        if line.starts_with('|') && line.ends_with('|') {
            if !prev.is_empty() {
                for (i, _) in prev.char_indices().rev().take(160) {
                    let shared = &prev[i..];
                    if text.starts_with(shared)
                        && shared.chars().filter(|c| c.is_alphabetic()).count() >= 6
                    {
                        pairs.push(shared.to_owned());
                    }
                }
                prev.clear();
            }
            if !text.is_empty() {
                rows.push(text);
            }
        } else {
            prev = text.clone();
            prose.push(text);
        }
    }
    if rows.len().saturating_mul(prose.len()) > 32768 {
        return;
    }
    for text in prose {
        if text.chars().filter(|c| c.is_alphabetic()).take(6).count() >= 6
            && rows.iter().any(|row| row.contains(&text))
        {
            pairs.push(text);
        }
    }
    pairs.sort_unstable_by_key(|p| std::cmp::Reverse(p.len()));
    let mut revised = read.clone();
    for repeated in pairs {
        let counts = character_counts(&repeated);
        if counts.iter().all(|(c, &n)| {
            revised.get(c).copied().unwrap_or(0)
                >= n + if c.is_ascii_digit() {
                    0
                } else {
                    all.get(c).copied().unwrap_or(0)
                }
        }) {
            for (c, n) in counts {
                *revised.entry(c).or_default() -= n;
            }
        }
    }
    revised.retain(|_, v| *v > 0);
    if revised
        .iter()
        .all(|(c, &n)| n <= all.get(c).copied().unwrap_or(0))
    {
        *read = revised;
    }
}

/// Indices of 90°/270° rotated vertical margin stamps (for example arXiv or
/// journal preprint identifiers printed in the outer left/right page margin
/// outside the upright body text column).
pub(super) fn vertical_margin_stamp_indices(
    items: &[TextItem],
    frame: Frame,
    figures: &[super::figures::Figure],
) -> HashSet<usize> {
    if frame.width <= 0. || frame.height <= 0. {
        return HashSet::new();
    }
    let mut upright_count = 0usize;
    let mut upright_chars = 0usize;
    let mut upright_left = f32::INFINITY;
    let mut upright_right = f32::NEG_INFINITY;
    for item in items {
        if matches!(item.item_type, ItemType::Text)
            && !item.text.trim().is_empty()
            && valid(item)
            && item.x >= -1.
            && item.x <= frame.width + 2.
        {
            upright_count += 1;
            upright_chars += item.text.chars().filter(|c| c.is_alphanumeric()).count();
            upright_left = upright_left.min(item.x);
            upright_right = upright_right.max(item.x + item.width);
        }
    }
    if (upright_count < 4 && upright_chars < 80)
        || !upright_left.is_finite()
        || !upright_right.is_finite()
        || upright_right - upright_left < frame.width * 0.25
    {
        return HashSet::new();
    }
    let left_edge = (frame.width * 0.14).min(upright_left - 8.0);
    let right_edge = (frame.width * 0.86).max(upright_right + 8.0);
    let mut stamps = HashSet::new();
    for (idx, item) in items.iter().enumerate() {
        if !matches!(item.item_type, ItemType::Text) || item.text.trim().is_empty() {
            continue;
        }
        if ![
            item.x,
            item.y,
            item.width,
            item.height,
            item.font_size,
            item.rotation,
        ]
        .iter()
        .all(|v| v.is_finite())
            || item.font_size <= 1.
            || item.font_size >= 1000.
            || matches!(item.render_mode, Some(3 | 7))
        {
            continue;
        }
        let angle = item.rotation.rem_euclid(180.0);
        if (angle - 90.0).abs() > 5.0 {
            continue;
        }
        if item.width > (item.font_size * 2.5).max(36.0) {
            continue;
        }
        let in_left_margin = item.x >= -2.0 && item.x + item.width <= left_edge;
        let in_right_margin = item.x <= frame.width + 2.0 && item.x >= right_edge;
        if !in_left_margin && !in_right_margin {
            continue;
        }
        let cx = item.x + item.width / 2.0;
        let cy = item.y + item.height / 2.0;
        if figures.iter().any(|f| {
            cx >= f.bounds.x0 - 2.0
                && cx <= f.bounds.x1 + 2.0
                && cy >= f.bounds.y0 - 2.0
                && cy <= f.bounds.y1 + 2.0
        }) {
            continue;
        }
        stamps.insert(idx);
    }
    stamps
}

/// Remove standalone lines or headings matching geometrically confirmed
/// vertical margin stamps when `layout::page` declined a page and fell back
/// to the raw page reader output.
pub(super) fn strip_vertical_margin_stamps_from_markdown(
    markdown: &str,
    items: &[TextItem],
    frame: Frame,
) -> String {
    let indices = vertical_margin_stamp_indices(items, frame, &[]);
    if indices.is_empty() {
        return markdown.to_owned();
    }
    let normalize = |s: &str| {
        s.trim()
            .trim_start_matches('#')
            .trim()
            .replace("**", "")
            .replace('*', "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut stamp_texts: HashSet<String> = indices
        .iter()
        .map(|&i| normalize(&items[i].text))
        .filter(|s| !s.is_empty())
        .collect();
    if indices.len() > 1 {
        let mut runs: Vec<&TextItem> = indices.iter().map(|&i| &items[i]).collect();
        runs.sort_by(|a, b| a.y.total_cmp(&b.y));
        let asc = normalize(
            &runs
                .iter()
                .map(|i| i.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        );
        if !asc.is_empty() {
            stamp_texts.insert(asc);
        }
        runs.reverse();
        let desc = normalize(
            &runs
                .iter()
                .map(|i| i.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        );
        if !desc.is_empty() {
            stamp_texts.insert(desc);
        }
    }
    let mut out = Vec::new();
    for block in markdown.split("\n\n") {
        let kept_lines: Vec<&str> = block
            .lines()
            .filter(|line| !stamp_texts.contains(&normalize(line)))
            .collect();
        let joined = kept_lines.join("\n");
        if !joined.trim().is_empty() {
            out.push(joined);
        }
    }
    out.join("\n\n")
}

/// Identify top/bottom isolated edge-margin furniture lines (folios, running
/// headers/footers) that the page reader already stripped from `baseline`.
/// Only returns indices when dropping those exact edge items reconciles the
/// character count agreement with `baseline`.
#[allow(clippy::too_many_arguments)]
fn stripped_edge_furniture_indices(
    items: &[TextItem],
    frame: Frame,
    grids: &[Grid],
    in_figure: &dyn Fn(&TextItem) -> bool,
    margin_stamps: &HashSet<usize>,
    all: &BTreeMap<char, usize>,
    read: &BTreeMap<char, usize>,
    outside: Option<&BTreeMap<char, usize>>,
) -> Option<HashSet<usize>> {
    let count = |counts: &BTreeMap<char, usize>, c: &char| counts.get(c).copied().unwrap_or(0);
    // `read` must never contain characters absent from `all`.
    if read.iter().any(|(c, &n)| n > count(all, c)) {
        return None;
    }
    let in_grid = |item: &TextItem| {
        let (x, y) = (item.x + item.width / 2., item.y + item.height / 2.);
        grids.iter().any(|g| {
            x >= g.xs[0] && x <= g.xs[g.xs.len() - 1] && y >= g.ys[0] && y <= g.ys[g.ys.len() - 1]
        })
    };
    let mut grouped: Vec<(f32, f32, Vec<usize>)> = Vec::new();
    let mut order: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(idx, item)| !margin_stamps.contains(idx) && !in_figure(item))
        .map(|(idx, _)| idx)
        .collect();
    order.sort_by(|&a, &b| line_y(&items[b]).total_cmp(&line_y(&items[a])));
    for idx in order {
        let item = &items[idx];
        let y = line_y(item);
        if let Some(line) = grouped.last_mut()
            && (line.0 - y).abs() <= (line.1.min(item.font_size) * 0.2).min(2.)
        {
            line.1 = line.1.max(item.font_size);
            line.2.push(idx);
        } else {
            grouped.push((y, item.font_size, vec![idx]));
        }
    }
    if grouped.len() < 2 {
        return None;
    }
    let edge_candidate = |line: &(f32, f32, Vec<usize>), gap: f32| -> Option<Vec<usize>> {
        if gap < line.1 * 1.5 {
            return None;
        }
        if line.2.iter().any(|&idx| in_grid(&items[idx])) {
            return None;
        }
        let text: String = line
            .2
            .iter()
            .map(|&idx| items[idx].text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.chars().count() > 90 {
            return None;
        }
        Some(line.2.clone())
    };
    let top_cand = {
        let top = &grouped[0];
        let below = &grouped[1];
        (top.0 + top.1 >= frame.height * 0.88)
            .then(|| edge_candidate(top, top.0 - below.0))
            .flatten()
    };
    let bot_cand = {
        let bot = &grouped[grouped.len() - 1];
        let above = &grouped[grouped.len() - 2];
        (bot.0 <= frame.height * 0.12)
            .then(|| edge_candidate(bot, above.0 - bot.0))
            .flatten()
    };
    let mut subsets: Vec<Vec<usize>> = Vec::new();
    if let Some(b) = &bot_cand {
        subsets.push(b.clone());
    }
    if let Some(t) = &top_cand {
        subsets.push(t.clone());
    }
    if let (Some(t), Some(b)) = (&top_cand, &bot_cand) {
        let mut both = t.clone();
        both.extend(b.iter().copied());
        subsets.push(both);
    }
    // Some readers drop only an isolated folio from a line that
    // also holds a running title. Require an exact character delta.
    for line in [&top_cand, &bot_cand].into_iter().flatten() {
        for &index in line {
            let item = &items[index];
            let label = item.text.trim();
            if line.len() >= 2
                && (1..=5).contains(&label.len())
                && label.bytes().all(|c| c.is_ascii_digit())
                && (item.x < frame.width * 0.15 || item.x + item.width > frame.width * 0.85)
                && line.iter().all(|&j| {
                    j == index
                        || items[j].x > item.x + item.width + item.height * 1.5
                        || items[j].x + items[j].width < item.x - item.height * 1.5
                })
            {
                subsets.push(vec![index]);
            }
        }
    }
    for subset in subsets {
        let drop_text: String = subset.iter().map(|&idx| items[idx].text.as_str()).collect();
        let drop_counts = character_counts(&drop_text);
        if drop_counts.is_empty() {
            continue;
        }
        // Every dropped character must be genuinely absent from `baseline` (`read`).
        if drop_counts
            .iter()
            .any(|(c, &n)| count(all, c).saturating_sub(count(read, c)) < n)
        {
            continue;
        }
        let mut all_kept = all.clone();
        for (c, &n) in &drop_counts {
            if let Some(v) = all_kept.get_mut(c) {
                *v -= n;
                if *v == 0 {
                    all_kept.remove(c);
                }
            }
        }
        match outside {
            None => {
                if all_kept == *read {
                    return Some(subset.into_iter().collect());
                }
            }
            Some(outside) => {
                let mut outside_kept = outside.clone();
                for (c, &n) in &drop_counts {
                    if let Some(v) = outside_kept.get_mut(c) {
                        *v = v.saturating_sub(n);
                        if *v == 0 {
                            outside_kept.remove(c);
                        }
                    }
                }
                let ok = all_kept.keys().chain(read.keys()).all(|c| {
                    count(read, c) <= count(&all_kept, c)
                        && count(read, c) >= count(&outside_kept, c)
                });
                if ok {
                    return Some(subset.into_iter().collect());
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Style {
    bold: bool,
    italic: bool,
    underline: bool,
    strike: bool,
    code: bool,
    /// Raised (`1`) or lowered (`-1`) off the anchor's baseline.
    script: i8,
}

impl From<&TextItem> for Style {
    fn from(item: &TextItem) -> Self {
        let text = item.text.trim();
        Self {
            bold: item.is_bold,
            italic: item.is_italic,
            underline: item.is_underline,
            strike: item.is_strikeout,
            // A fixed-pitch run in prose is an inline code literal; a mono
            // link or bare URL is link styling, and a run holding a
            // backtick stays text rather than being escaped.
            code: item.fixed_pitch == Some(true)
                && !item.is_underline
                && !is_bare_url(text)
                && !text.contains('`')
                && item.baseline_shift == 0.,
            script: if item.baseline_shift > 0. {
                1
            } else if item.baseline_shift < 0. {
                -1
            } else {
                0
            },
        }
    }
}

/// Whether a run is nothing but a URL: one word starting with a scheme
/// (`https://…`) or `www.`, optionally in angle brackets. A word that only
/// contains one (`baseUrl="https://…"`) is code or prose, not a link.
fn is_bare_url(text: &str) -> bool {
    let text = text.strip_prefix('<').unwrap_or(text);
    if text.contains(char::is_whitespace) {
        return false;
    }
    if text.starts_with("www.") {
        return true;
    }
    text.find("://").is_some_and(|at| {
        let scheme = &text[..at];
        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
    })
}

struct Run {
    text: String,
    style: Style,
    /// The target of the link annotation over the run (see [`links::apply`]).
    link: Option<std::sync::Arc<str>>,
}

impl Run {
    /// Whether `next` continues this run: the same style and link.
    fn joins(&self, style: Style, link: Option<&std::sync::Arc<str>>) -> bool {
        self.style == style && self.link.as_ref() == link
    }
}

struct Line {
    items: Vec<TextItem>,
    y: f32,
    size: f32,
}

/// The baseline an item's line is set on: a script run's is its anchor's.
fn line_y(item: &TextItem) -> f32 {
    item.y - item.baseline_shift
}

/// A stable sort of text items. Its comparator is a trait object, so the two
/// orders `lines` sorts by share one compiled sort.
fn sort_items(
    items: &mut [TextItem],
    compare: &mut dyn FnMut(&TextItem, &TextItem) -> std::cmp::Ordering,
) {
    items.sort_by(|a, b| compare(a, b));
}

fn lines(mut items: Vec<TextItem>) -> Vec<Line> {
    sort_items(&mut items, &mut |a, b| {
        line_y(b).total_cmp(&line_y(a)).then(a.x.total_cmp(&b.x))
    });
    let mut result: Vec<Line> = Vec::new();
    for item in items {
        let y = line_y(&item);
        if let Some(line) = result.last_mut()
            && (line.y - y).abs() <= (line.size.min(item.font_size) * 0.2).min(2.)
        {
            line.size = line.size.max(item.font_size);
            line.items.push(item);
        } else {
            result.push(Line {
                y,
                size: item.font_size,
                items: vec![item],
            });
        }
    }
    for line in &mut result {
        sort_items(&mut line.items, &mut |a, b| a.x.total_cmp(&b.x));
    }
    attach_raised(&mut result);
    result
}

fn parenthesized_exponent(raised: &Line, below: &Line) -> bool {
    let [power] = raised.items.as_slice() else {
        return false;
    };
    power.text.starts_with('(')
        && power.text.ends_with(')')
        && power.text[1..power.text.len() - 1]
            .chars()
            .all(|c| c.is_alphanumeric() || c == ' ')
        && below.items.windows(2).any(|pair| {
            pair[0].text.ends_with(|c: char| c.is_ascii_digit())
                && (pair[0].x + pair[0].width - power.x).abs() < 0.5
                && (power.x + power.width - pair[1].x).abs() < 0.5
                && pair[1]
                    .text
                    .starts_with([',', '.', ')', ';', ':', '+', '-'])
        })
}

/// Short runs raised off a line that the extractor did not read as
/// superscripts (a reference's `^ a b` back-links, a footnote mark in
/// another face) join the line they are raised from: on a baseline of their
/// own they would form a line between it and the line above, and join the
/// paragraph above. Such a line has at most twelve characters, all smaller
/// than the line below, whose baseline is at most 0.6 of that line's size
/// below theirs (a superscript's raise), and stands within that line's extent, or two em before or
/// after it (a footnote's leading number), without overlapping any of its
/// runs. Its runs keep their raise, as script runs do.
fn attach_raised(lines: &mut Vec<Line>) {
    let mut index = 0;
    while index + 1 < lines.len() {
        let (raised, below) = (&lines[index], &lines[index + 1]);
        let rise = raised.y - below.y;
        let chars = raised
            .items
            .iter()
            .map(|i| i.text.trim().chars().count())
            .sum::<usize>();
        let start = below.items.first().map_or(0., |i| i.x);
        let end = below
            .items
            .iter()
            .map(|i| i.x + i.width)
            .fold(f32::NEG_INFINITY, f32::max);
        let fits = raised.items.iter().all(|item| {
            item.font_size <= below.size * 0.9
                && item.baseline_shift == 0.
                && item.x >= start - below.size * 2.
                && item.x + item.width <= end + below.size * 2.
                && below.items.iter().all(|other| {
                    item.x + item.width <= other.x + 0.5 || other.x + other.width <= item.x + 0.5
                })
        });
        // A parenthesized exponent can be longer than a footnote.
        // Require it to fill a single gap immediately after the base.
        let formula = (13..=32).contains(&chars) && parenthesized_exponent(raised, below);
        if (formula || (1..=12).contains(&chars)) && rise > 0. && rise <= below.size * 0.6 && fits {
            let raised = lines.remove(index);
            let below = &mut lines[index];
            for mut item in raised.items {
                item.baseline_shift = item.y - below.y;
                below.items.push(item);
            }
            sort_items(&mut below.items, &mut |a, b| a.x.total_cmp(&b.x));
        } else {
            index += 1;
        }
    }
}

/// A fraction bar can be just four points long. Do not infer one
/// from two scripts alone (isotope numbers and exponents use those).
/// Verify the visible bar spans exactly the stacked digits, on opposite
/// sides of the same baseline. The numerator can be drawn *after* the
/// denominator. Preserve both strings in a single inline fraction.
fn stacked_fractions(items: &mut Vec<TextItem>, rules: &[[f32; 3]]) {
    if rules.is_empty() || items.len().saturating_mul(rules.len()) > 500_000 {
        return;
    }
    let mut changed = false;
    for &[left, right, y] in rules {
        let mut runs = items.iter().enumerate().filter(|(_, t)| {
            (t.x + t.width * 0.5 - (left + right) * 0.5).abs() < 0.65
                && t.width <= right - left + 0.65
                && t.baseline_shift != 0.
                && (t.y - y).abs() < t.font_size
                && matches!(t.item_type, ItemType::Text)
                && (1..=6).contains(&t.text.len())
                && t.text.bytes().all(|c| c.is_ascii_digit())
                && !matches!(t.render_mode, Some(3 | 7))
                && valid(t)
        });
        let (Some(a), Some(b), None) = (runs.next(), runs.next(), runs.next()) else {
            continue;
        };
        let ((n, above), (m, below)) = if a.1.y > b.1.y { (a, b) } else { (b, a) };
        if above.baseline_shift <= 0.
            || below.baseline_shift >= 0.
            || (line_y(above) - line_y(below)).abs() > 0.3
            || (above.font_size - below.font_size).abs() > 0.4
            || (above.width.max(below.width) - (right - left)).abs() > 0.65
            || above.y < y
            || below.y + below.font_size * 0.6 > y
            || below.text.bytes().all(|c| c == b'0')
        {
            continue;
        }
        let text = format!("{}/{}", above.text, below.text);
        let baseline = line_y(above);
        let value = &mut items[n];
        value.x = left;
        value.width = right - left;
        value.y = baseline;
        value.baseline_shift = 0.;
        value.text = text;
        items[m].text.clear();
        changed = true;
    }
    if changed {
        items.retain(|t| !matches!(t.item_type, ItemType::Text) || !t.text.is_empty());
    }
}

fn runs(line: &Line) -> Vec<Run> {
    item_runs(&line.items)
}

fn item_runs(items: &[TextItem]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    let mut previous: Option<&TextItem> = None;
    for (index, item) in items.iter().enumerate() {
        let text = item.text.trim();
        if text.is_empty() {
            continue;
        }
        let next_non_empty = items[index + 1..]
            .iter()
            .find(|n| !n.text.trim().is_empty());
        let gap_space = |a: &TextItem, b: &TextItem| {
            a.text.ends_with(char::is_whitespace)
                || b.text.starts_with(char::is_whitespace)
                || b.x - (a.x + a.width) > b.font_size.min(a.font_size) * 0.12
        };
        let space = previous.is_some_and(|p| {
            gap_space(p, item)
                // A standalone horizontal dash (`─`) used as an inline em-dash
                // separator gets symmetric spacing when one side already carries
                // a word gap (e.g. a taller `─` overlapping the prior CJK run).
                || (text == "─"
                    && p.text.trim() != "─"
                    && next_non_empty.is_some_and(|n| n.text.trim() != "─" && gap_space(item, n)))
                || (p.text.trim() == "─"
                    && text != "─"
                    && out.last().is_some_and(|last| last.text.ends_with(" ─")))
        });
        let mut style = Style::from(item);
        // Use plain superscript digits in parenthesized powers.
        // Keep footnotes and numerators such as 2 1/2 out of this path.
        if !space
            && style.script > 0
            && !style.underline
            && !style.bold
            && !style.italic
            && !style.strike
            && items.get(index + 1).is_some_and(|next| {
                next.text.starts_with([')', ']', '}']) && next.baseline_shift == 0.
            })
            && previous.is_some_and(|item| {
                item.text.ends_with(|c: char| c.is_ascii_digit()) && item.baseline_shift == 0.
            })
            && (1..=5).contains(&text.len())
            && text.bytes().all(|c| c.is_ascii_digit())
            && matches!(item.item_type, ItemType::Text)
            && let Some(last) = out.last_mut()
            && last.link.is_none()
            && !last.style.code
        {
            let raised = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
            last.text
                .extend(text.bytes().map(|b| raised[(b - b'0') as usize]));
            previous = Some(item);
            continue;
        }
        if !space
            && previous.is_some_and(|p| p.fixed_pitch == Some(true) && p.text.ends_with('='))
            && text.chars().all(is_right_to_left)
        {
            style.code = true;
        }
        let link = match &item.item_type {
            ItemType::Link(target) => Some(std::sync::Arc::<str>::from(target.as_str())),
            _ => None,
        };
        if let Some(last) = out.last_mut()
            && last.joins(style, link.as_ref())
        {
            if space {
                last.text.push(' ');
            }
            last.text.push_str(text);
        } else {
            if space && let Some(last) = out.last_mut() {
                last.text.push(' ');
            }
            out.push(Run {
                text: text.into(),
                style,
                link,
            });
        }
        previous = Some(item);
    }
    out
}

fn append_runs(output: &mut Vec<Run>, source: Vec<Run>) {
    for (index, run) in source.into_iter().enumerate() {
        // A line joins the one above with a space, but for CJK text on both
        // sides of the break, which has none between its words.
        let spaced = |last: &Run| {
            !last.text.ends_with(char::is_whitespace)
                && !(last.text.chars().next_back().is_some_and(cjk_text)
                    && run.text.chars().next().is_some_and(cjk_text))
        };
        if let Some(last) = output.last_mut()
            && last.joins(run.style, run.link.as_ref())
        {
            if index == 0 && spaced(last) {
                last.text.push(' ');
            }
            last.text.push_str(&run.text);
        } else {
            if index == 0
                && let Some(last) = output.last_mut()
                && spaced(last)
            {
                last.text.push(' ');
            }
            output.push(run);
        }
    }
}

/// A CJK character or CJK punctuation (full-width forms included), which
/// a wrapped line joins without a space.
fn cjk_text(c: char) -> bool {
    is_cjk(c) || matches!(c as u32, 0x3000..=0x303F | 0xFF00..=0xFFEF)
}

/// The Markdown of a block's runs. Text is escaped as the other readers
/// escape it (`super::super::escape`): `<` only where it would open an HTML
/// tag, comment or entity, so `a < b`, `x -> y` and `Vec<String>` read as
/// written. Consecutive runs under one link annotation form one link, which
/// its underline is the styling of; a link whose text is its target is an
/// autolink.
fn markdown(runs: &[Run]) -> String {
    let mut output = String::new();
    // The link open in `output`: its target, where its text starts and that
    // text as the page shows it.
    let mut open: Option<(&std::sync::Arc<str>, usize, String)> = None;
    let close = |output: &mut String,
                 (target, start, shown): (&std::sync::Arc<str>, usize, String)| {
        let trimmed = output.trim_end().len();
        let space = trimmed < output.len();
        output.truncate(trimmed);
        if shown.trim() == &**target {
            output.replace_range(start.., &format!("<{target}>"));
        } else {
            output.insert(start, '[');
            output.push_str("](");
            output.push_str(target);
            output.push(')');
        }
        if space {
            output.push(' ');
        }
    };
    let non_empty: Vec<&Run> = runs.iter().filter(|r| !r.text.trim().is_empty()).collect();
    let mut i = 0;
    while i < non_empty.len() {
        let run = non_empty[i];
        if open
            .as_ref()
            .is_some_and(|(target, _, _)| run.link.as_ref() != Some(*target))
        {
            close(&mut output, open.take().expect("a link is open"));
        }
        if run.text.starts_with(char::is_whitespace) && !output.is_empty() && !output.ends_with(' ')
        {
            output.push(' ');
        }
        // Code is verbatim and exclusive: no emphasis or escaping inside.
        if run.style.code {
            let text = run.text.trim();
            match (&mut open, &run.link) {
                (Some((_, _, shown)), _) => {
                    if run.text.starts_with(char::is_whitespace) && !shown.is_empty() {
                        shown.push(' ');
                    }
                    shown.push_str(text);
                }
                (None, Some(target)) => open = Some((target, output.len(), text.to_owned())),
                (None, None) => {}
            }
            output.push('`');
            output.push_str(text);
            output.push('`');
            if run.text.ends_with(char::is_whitespace) {
                output.push(' ');
                if let Some((_, _, shown)) = &mut open {
                    shown.push(' ');
                }
            }
            i += 1;
            continue;
        }
        // Group consecutive non-code runs sharing the same link and outer
        // bold/italic emphasis so adjacent italic base + italic subscript runs
        // emit `*W<sub>0</sub>*` instead of broken `*W**<sub>0</sub>*`.
        let bold = run.style.bold;
        let italic = run.style.italic;
        let mut end = i + 1;
        while end < non_empty.len() {
            let next = non_empty[end];
            if next.style.code
                || next.style.bold != bold
                || next.style.italic != italic
                || next.link != run.link
            {
                break;
            }
            end += 1;
        }
        if open.is_none()
            && let Some(target) = &run.link
        {
            open = Some((target, output.len(), String::new()));
        }
        if bold {
            output.push_str("**");
        }
        if italic {
            output.push('*');
        }
        for (offset, member) in non_empty[i..end].iter().enumerate() {
            let text = member.text.trim();
            let need_space = offset > 0
                && (non_empty[i + offset - 1]
                    .text
                    .ends_with(char::is_whitespace)
                    || member.text.starts_with(char::is_whitespace));
            if need_space {
                output.push(' ');
                if let Some((_, _, shown)) = &mut open
                    && !shown.ends_with(' ')
                {
                    shown.push(' ');
                }
            } else if offset == 0
                && member.text.starts_with(char::is_whitespace)
                && let Some((_, _, shown)) = &mut open
                && !shown.is_empty()
                && !shown.ends_with(' ')
            {
                shown.push(' ');
            }
            if let Some((_, _, shown)) = &mut open {
                shown.push_str(text);
            }
            let style = member.style;
            // A link's underline is how the page shows it is a link.
            let underline = style.underline && member.link.is_none();
            if underline {
                output.push_str("<u>");
            }
            if style.strike {
                output.push_str("<s>");
            }
            let tag = match style.script {
                1 => Some("sup"),
                -1 => Some("sub"),
                _ => None,
            };
            if let Some(tag) = tag {
                output.push_str(&format!("<{tag}>"));
            }
            output.push_str(&super::super::escape(text));
            if let Some(tag) = tag {
                output.push_str(&format!("</{tag}>"));
            }
            if style.strike {
                output.push_str("</s>");
            }
            if underline {
                output.push_str("</u>");
            }
        }
        if italic {
            output.push('*');
        }
        if bold {
            output.push_str("**");
        }
        if non_empty[end - 1].text.ends_with(char::is_whitespace) {
            output.push(' ');
            if let Some((_, _, shown)) = &mut open {
                shown.push(' ');
            }
        }
        i = end;
    }
    if let Some(link) = open.take() {
        close(&mut output, link);
    }
    let output = output.trim();
    // A block whose text starts with `>` would be a quotation.
    if output.starts_with('>') {
        format!("\\{output}")
    } else {
        output.to_owned()
    }
}

/// Whether `item` is an icon: pictograph or dingbat characters only, set at
/// one and a half times the body text's size `body` or more.
fn icon(item: &TextItem, body: f32) -> bool {
    item.font_size >= body * 1.5
        && item.text.chars().any(|c| !c.is_whitespace())
        && item.text.chars().all(|c| {
            c.is_whitespace()
                || matches!(c as u32,
                    0x2190..=0x21FF | 0x2300..=0x23FF | 0x25A0..=0x25FF | 0x2600..=0x27BF
                    | 0x2900..=0x297F | 0x2B00..=0x2BFF | 0x1F300..=0x1FAFF)
        })
}

fn list_prefix(text: &str) -> Option<&str> {
    let text = text.trim_start();
    // A symbol font's bullets map to dingbats (`❖` is Word's Wingdings
    // diamond); they are list markers like `•`.
    for bullet in ["•", "●", "◦", "▪", "❖", "◆", "◇", "■", "➢", "- ", "* "] {
        if let Some(rest) = text.strip_prefix(bullet) {
            return Some(rest.trim_start());
        }
    }
    None
}

/// A bookmark is a formatting hint only. Match an entire line on the
/// destination page and render its visible runs, never the bookmark text.
#[derive(Default)]
pub(super) struct Outline {
    // Destination 0 marks a title that is ambiguous across pages.
    destinations: BTreeMap<String, (u32, usize)>,
    pages: BTreeMap<u32, BTreeMap<String, usize>>,
    cover: Option<String>,
    sidebar: bool,
    imprints: Vec<String>,
}

enum Matter {
    Imprint { heading: bool },
    Abstract(usize),
}
impl Matter {
    fn section(&self, index: usize) -> Option<(usize, usize)> {
        match *self {
            Self::Imprint { heading } => Some((if heading && index == 0 { 2 } else { 0 }, 0)),
            Self::Abstract(at) if index == 0 => Some((2, at - 2)),
            Self::Abstract(at) if index + 1 == at => Some((0, 0)),
            Self::Abstract(at) if index == at => Some((3, 0)),
            _ => None,
        }
    }
}

fn heading_key(chars: impl Iterator<Item = char>) -> String {
    use unicode_normalization::UnicodeNormalization;
    chars.filter(|c| !c.is_whitespace()).nfc().collect()
}

/// Strip a single short balanced trailing parenthetical annotation such as
/// `(about 50 minutes)` or `(4 × 50 minutes)` so a bookmark heading matches
/// its printed line when the printout appends a duration or subtitle note.
fn strip_parenthetical_suffix(text: &str) -> Option<&str> {
    let trimmed = text.trim_end();
    let (open, close) = if trimmed.ends_with(')') {
        ('(', ')')
    } else if trimmed.ends_with('）') {
        ('（', '）')
    } else {
        return None;
    };
    let start = trimmed.rfind(open)?;
    let inside = &trimmed[start + open.len_utf8()..trimmed.len() - close.len_utf8()];
    if inside.is_empty() || inside.chars().count() > 60 || inside.contains([open, close, '。']) {
        return None;
    }
    let base = trimmed[..start].trim_end();
    (!base.is_empty()).then_some(base)
}

impl Outline {
    fn add(&mut self, page: u32, title: &str, level: usize) {
        let key = heading_key(title.chars());
        if key.chars().take(2).count() == 2 && key.chars().any(char::is_alphabetic) {
            self.destinations
                .entry(key.clone())
                .and_modify(|dest| {
                    if *dest != (page, level) {
                        *dest = (0, 0);
                    }
                })
                .or_insert((page, level));
            self.pages
                .entry(page)
                .or_default()
                .entry(key)
                .or_insert(level);
        }
    }

    /// Unbookmarked publication details and a translated abstract are
    /// frequently printed larger than the body. A fully identified page
    /// should not give the author, copyright or ISBN a section level.
    fn matter(&self, lines: &[Line]) -> Option<Matter> {
        let page = lines.first()?.items.first()?.page;
        if page == 1 || self.cover.is_none() || self.pages.contains_key(&page) {
            return None;
        }
        let text = |line: &Line| heading_key(line.items.iter().flat_map(|i| i.text.chars()));
        if page < *self.pages.first_key_value()?.0 && lines.len() <= 36 {
            let copyright = lines
                .iter()
                .any(|line| line.items.iter().any(|i| i.text.contains('©')));
            if copyright && lines.iter().any(|line| text(line).starts_with("ISBN")) {
                let heading = matches!(
                    text(&lines[0]).as_str(),
                    "作者簡介"
                        | "作者简介"
                        | "作者介紹"
                        | "作者介绍"
                        | "Abouttheauthors"
                        | "Abouttheauthor"
                );
                return Some(Matter::Imprint { heading });
            }
        }
        if page > *self.pages.last_key_value()?.0 {
            // Require a short, oversized bold title, a distinct byline
            // and a bold Abstract label followed by actual text.
            let at = lines
                .iter()
                .take(6)
                .position(|l| text(l).eq_ignore_ascii_case("abstract"))?;
            if at >= 2
                && at + 1 < lines.len()
                && lines[at].items.iter().all(|i| i.is_bold)
                && lines[at - 1].items.iter().all(|i| !i.is_bold)
                && text(&lines[at - 1]).len() <= 140
                && lines[..at - 1].iter().all(|l| {
                    l.size > lines[at - 1].size
                        && (l.size - lines[0].size).abs() < 0.5
                        && l.items.iter().all(|i| i.is_bold)
                })
            {
                return Some(Matter::Abstract(at));
            }
        }
        None
    }

    /// Matching consecutive lines permits a long printed title to wrap.
    /// No match may cross a column, change type size or span a paragraph gap.
    fn section(&self, lines: &[Line], prominent_start: bool) -> Option<(usize, usize)> {
        if self.pages.is_empty() {
            return None;
        }
        let first = lines.first()?;
        let page = first.items.first()?.page;
        let titles = self.pages.get(&page);
        let cover = self
            .cover
            .as_ref()
            .filter(|_| page == 1 || (prominent_start && self.pages.keys().next() == Some(&page)));
        if titles.is_none() && cover.is_none() {
            return None;
        }
        let line_key = |line: &Line| {
            (line.items.iter().map(|i| i.text.len()).sum::<usize>() <= 1024)
                .then(|| heading_key(line.items.iter().flat_map(|i| i.text.chars())))
        };
        // The cover title may reappear at the start of the main text.
        // Distinguish it from a running header by requiring a smaller
        // top-level section heading immediately below the printed title.
        let starts_body = |next: &Line| {
            next.size < first.size && line_key(next).and_then(|key| titles?.get(&key)) == Some(&1)
        };
        let mut key = String::new();
        for (n, line) in lines.iter().take(TITLE_LINES).enumerate() {
            if (line.size - first.size).abs() > 0.5
                || (n > 0 && !(0.0..=line.size * 1.9).contains(&(lines[n - 1].y - line.y)))
            {
                break;
            }
            let prev_key_len = key.len();
            key.push_str(&line_key(line)?);
            if cover == Some(&key) && (page == 1 || lines.get(n + 1).is_some_and(starts_body)) {
                return Some((1, n));
            }
            if let Some(&level) = titles.and_then(|set| set.get(&key)) {
                return Some((
                    (level + usize::from(self.cover.is_some() || self.sidebar)).min(6),
                    n,
                ));
            }
            if let Some(set) = titles {
                let raw_line: String = line.items.iter().map(|i| i.text.as_str()).collect();
                if let Some(base) = strip_parenthetical_suffix(&raw_line) {
                    let mut base_key = String::with_capacity(prev_key_len + base.len());
                    base_key.push_str(&key[..prev_key_len]);
                    base_key.push_str(&heading_key(base.chars()));
                    if let Some(&level) = set.get(&base_key) {
                        return Some((
                            (level + usize::from(self.cover.is_some() || self.sidebar)).min(6),
                            n,
                        ));
                    }
                }
            }
            if !cover.is_some_and(|title| title.starts_with(&key))
                && !titles.is_some_and(|set| {
                    set.range::<str, _>((
                        std::ops::Bound::Included(key.as_str()),
                        std::ops::Bound::Unbounded,
                    ))
                    .next()
                    .is_some_and(|(s, _)| s.starts_with(&key))
                })
            {
                break;
            }
        }
        None
    }
}

/// Some diagrams use a distinct display face for a caption and the
/// short labels inside it. Preserve the boundary between a label and its
/// explanation even when both have the same point size.
fn emphasize_figure_labels(items: &mut [TextItem]) {
    let Some(caption) = items
        .iter()
        .find(|i| i.text.starts_with(['圖', '图']) && super::figure_caption(i.text.trim()))
    else {
        return;
    };
    let (y, size, font) = (caption.y, caption.font_size, caption.font.clone());
    let label = |i: &TextItem| {
        i.y < y
            && i.font == font
            && (i.font_size - size).abs() < 0.5
            && i.text.len() <= 72
            && i.text.chars().any(is_cjk)
            && !i.text.contains(['。', '，', '；', '：', '？'])
    };
    // The caption typeface must differ from the explanatory text. A
    // short final line of a regular paragraph is not a diagram label.
    if items.iter().any(|i| {
        i.font == font && i.y < y && (i.text.len() > 72 || i.text.contains(['。', '，', '；']))
    }) || !items.iter().any(|i| {
        i.y < y && i.font != font && (i.font_size - size).abs() < 0.5 && i.text.chars().any(is_cjk)
    }) || items.iter().filter(|i| label(i)).take(2).count() < 2
    {
        return;
    }
    for i in items.iter_mut().filter(|i| label(i)) {
        i.is_bold = true;
    }
}

fn is_compatibility_ideograph(c: char) -> bool {
    matches!(c, '\u{f900}'..='\u{faff}')
}

fn is_code_face_name(font: &str) -> bool {
    let lower = font.to_ascii_lowercase();
    if lower.contains("monotype") {
        return false;
    }
    [
        "courier",
        "consolas",
        "monaco",
        "menlo",
        "mono",
        "fixed",
        "terminal",
        "typewriter",
        "source code",
        "fira code",
        "jetbrains",
        "inconsolata",
        "dejavu sans mono",
        "liberation mono",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn cjk_print_run(i: &TextItem) -> bool {
    // Bound this exception to non-code faces: code containing CJK comments
    // in a programming font still belongs inside its fence.
    !is_code_face_name(&i.font)
        && i.text
            .chars()
            .any(|c| cjk_text(c) || is_compatibility_ideograph(c))
        && !i.text.contains(['{', '}', '=', '`', '<', '>'])
        && !i.text.trim_start().starts_with("//")
}

fn folio_id(i: &TextItem) -> (u32, u32, u32) {
    (i.page, i.x.to_bits(), i.y.to_bits())
}

/// A detached number in a side margin needs a document-wide sequence.
/// Repeated offsets, matching type and placement on at least three pages,
/// plus clear separation from the body, distinguish folios from measurements
/// or a numbered list. Outside edges may alternate on facing pages.
fn side_folios(
    pages: &BTreeMap<u32, Vec<TextItem>>,
    geometry: &BTreeMap<u32, PageGeometry>,
) -> HashSet<(u32, u32, u32)> {
    if pages.len() < 3 {
        return HashSet::new();
    }
    let mut sequences = BTreeMap::new();
    for (&page, items) in pages {
        let Some((frame, grids, bands, _)) = geometry.get(&page) else {
            continue;
        };
        let centered = |i: &TextItem| {
            i.y >= 0.
                && i.y <= frame.height * 0.085
                && (i.x + i.width / 2. - frame.width / 2.).abs() <= frame.width * 0.015
        };
        let mut candidates = items.iter().filter(|i| {
            if !matches!(i.item_type, ItemType::Text)
                || i.text.len() > 7
                || i.text.trim().is_empty()
                || i.font_size > 16.
                || !valid(i)
            {
                return false;
            }
            let outside = i.x.min(frame.width - i.x - i.width);
            (centered(i)
                || (outside >= 0.
                    && outside <= frame.width * 0.10
                    && i.y.min(frame.height - i.y) <= frame.height * 0.18))
                && i.text.trim().bytes().all(|b| b.is_ascii_digit())
        });
        let Some(i) = candidates.next() else { continue };
        if candidates.next().is_some() {
            continue;
        }
        let Ok(num) = i.text.trim().parse::<i64>() else {
            continue;
        };
        if num == 0
            || grids.iter().any(|g| {
                i.x >= g.xs[0]
                    && i.x <= g.xs[g.xs.len() - 1]
                    && i.y >= g.ys[0]
                    && i.y <= g.ys[g.ys.len() - 1]
            })
            || bands.iter().any(|b| {
                i.x >= b.left && i.x <= b.right && i.y >= b.ys[0] && i.y <= b.ys[b.ys.len() - 1]
            })
        {
            continue;
        }
        let left = i.x < frame.width / 2.;
        let margin = if centered(i) {
            -1.
        } else if left {
            i.x
        } else {
            frame.width - i.x - i.width
        };
        let mut letters = 0;
        let detached = items
            .iter()
            .filter(|x| {
                matches!(x.item_type, ItemType::Text)
                    && !std::ptr::eq(*x, i)
                    && !x.text.trim().is_empty()
            })
            .all(|x| {
                letters += x.text.len();
                if centered(i) {
                    (x.y - i.y).abs() >= i.font_size * 1.2
                } else if left {
                    x.x - i.x - i.width >= 2. * i.font_size
                } else {
                    i.x - x.x - x.width >= 2. * i.font_size
                }
            });
        if !detached || letters < 60 {
            continue;
        }
        let key = (
            i64::from(page) - num,
            i.font.as_str(),
            i.font_size.round() as i32,
            i.y.round() as i32,
            margin.round() as i32,
        );
        sequences
            .entry(key)
            .or_insert_with(Vec::new)
            .push(folio_id(i));
    }
    sequences
        .into_values()
        .filter(|rows| rows.len() >= 3 && rows.windows(3).any(|w| w[2].0 - w[0].0 <= 4))
        .flatten()
        .collect()
}

fn heading_level(line: &Line, sizes: &[f32]) -> usize {
    // A large initial does not turn its entire paragraph into a heading.
    let large = line
        .items
        .iter()
        .filter(|i| i.font_size >= line.size * 0.9)
        .map(|i| i.text.chars().count())
        .sum::<usize>();
    let all = line
        .items
        .iter()
        .map(|i| i.text.chars().count())
        .sum::<usize>();
    if large * 5 < all * 4 {
        return 0;
    }
    sizes
        .iter()
        .position(|s| (line.size - s).abs() <= s * 0.05)
        .map_or(0, |n| (n + 1).min(6))
}

/// Baseline gap, in the larger line's size, from which a line starts a new
/// block in the paragraph flow.
const NEW_BLOCK: f32 = 1.8;
/// How much larger than the body text a face of its own is a heading face
/// (see [`same_size_headings`]).
const LARGER: f32 = 1.04;
/// The characters at most of a heading line set right above its paragraph.
const SHORT_HEADING: usize = 24;

/// CJK text that reads as a sentence or a field, not a title (the page
/// reader's rules, Python markitai 1.3.0's too): it ends with, or holds
/// within, `。！？；`, ends with `，`, `、` or `：`, runs on past `，` for a
/// dozen characters, or is a `label：value` field with a label of at most
/// twelve characters.
fn cjk_sentence_or_field(text: &str) -> bool {
    let text = text.trim();
    let ends = |c: char| matches!(c, '。' | '！' | '？' | '；');
    let field = text.split_once('：').is_some_and(|(label, value)| {
        let label = label.trim();
        !label.is_empty()
            && label.chars().count() <= 12
            && !label.contains(['。', '，', '；'])
            && !value.trim().is_empty()
    });
    text.ends_with(|c: char| ends(c) || matches!(c, '，' | '、' | '：'))
        || text
            .char_indices()
            .any(|(at, c)| ends(c) && !text[at + c.len_utf8()..].trim().is_empty())
        || (text.contains('，') && text.chars().count() >= 12)
        || field
}

/// Which lines are headings set at the body size: a block of one or two
/// lines whose runs are all in a heading face (see [`Faces`]), neither
/// italic nor fixed-pitch, at the body size, set off from the text before
/// and after it (or next to a heading by size, or at the start or end of
/// the flow), and reading as a title: up to 14 words and 120 characters,
/// with a letter, not ending like a sentence (`.`, `,` or `;`) or, past
/// three words, like a lead-in (`:`). Such a block ranks below every
/// heading size (`<h4>` under `<h3>`). The extractor names a run merged
/// from several faces after its first, so a bold label opening a line
/// (`**1** The first approach…`) can look like a line in that face: the
/// lead-in rule and the set-off around the block keep such lines text.
///
/// A face of its own a little larger than the body text (by [`LARGER`])
/// is a heading face too, and a single short line in it, or in a bold face,
/// may sit right above its paragraph (`特别说明` at 11 pt over 10.4 pt body
/// text, as Python markitai 1.3.0 makes it a heading): it ends short of
/// the text's right edge and holds at most [`SHORT_HEADING`] characters.
/// CJK text that reads as a sentence or a `label：value` field is no
/// heading either way.
/// Figure/table/chart caption labels (`Figure 4.5. ...`, `Table 13.2. ...`,
/// `Fig. 2: ...`, `表 1 ...`) should stay bold/plain captions rather than
/// being promoted into ATX `#`/`##` headings. Never matches section titles
/// like `Table of Contents` or `List of Figures`.
fn is_caption_label(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Some(rest) = trimmed.strip_prefix(['图', '圖', '表']) {
        let rest = rest.trim_start();
        return rest.starts_with(|c: char| c.is_ascii_digit());
    }
    let lower = trimmed.to_ascii_lowercase();
    for prefix in [
        "figure", "fig.", "fig", "table", "tab.", "chart", "exhibit", "diagram",
    ] {
        let Some(after) = lower.strip_prefix(prefix) else {
            continue;
        };
        if !after.starts_with(|c: char| c.is_whitespace() || c == '\u{00A0}') {
            continue;
        }
        let rest = after.trim_start();
        let Some(token) = rest.split_whitespace().next() else {
            continue;
        };
        let label = token.trim_end_matches(['.', ':', '—', '–', '-', ')']);
        if label.is_empty() || label.len() > 12 {
            continue;
        }
        // Numbered labels: `1`, `4.5`, `4-9`, `13.2`, `A.1`, `S2`, `1a`, `I`, `II`, `IV`.
        let has_digit = label.bytes().any(|b| b.is_ascii_digit());
        let valid_num = has_digit
            && label
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'a'..=b'z'))
            && (label.as_bytes()[0].is_ascii_digit()
                || (label.len() >= 2
                    && label.as_bytes()[0].is_ascii_alphabetic()
                    && (label.as_bytes()[1].is_ascii_digit() || label.as_bytes()[1] == b'.')));
        let valid_roman = !has_digit
            && (1..=5).contains(&label.len())
            && label.bytes().all(|b| matches!(b, b'i' | b'v' | b'x'))
            && token.ends_with(['.', ':']);
        if valid_num || valid_roman {
            return true;
        }
    }
    false
}

/// Short structural chapter/part/section labels that legitimately end in a
/// period (`CHAPTER 7.`, `PART II.`, `SECTION 3.`).
fn is_structural_label_with_dot(text: &str) -> bool {
    let trimmed = text.trim();
    let Some(body) = trimmed.strip_suffix('.') else {
        return false;
    };
    let mut parts = body.split_whitespace();
    let (Some(first), Some(second), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let kind = matches!(
        first.to_ascii_uppercase().as_str(),
        "CHAPTER" | "PART" | "SECTION" | "APPENDIX" | "UNIT" | "MODULE"
    );
    let num = second
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'I' | b'V' | b'X' | b'A'..=b'Z'));
    kind && num && !second.is_empty() && second.len() <= 6
}

/// True when a short colon-ending label (`Steps for Using the Microscope:`,
/// `Employing Steps in the Scientific Method:`) is Title-Cased rather than a
/// lowercase prose lead-in sentence (`The following table lists the items:`).
fn is_title_cased_colon_heading(text: &str) -> bool {
    const MINOR: &[&str] = &[
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per",
        "the", "to", "via", "with",
    ];
    let mut words = text.trim_end_matches(':').split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    if !first.chars().next().is_some_and(char::is_uppercase) {
        return false;
    }
    let mut major = 0usize;
    let mut major_upper = 0usize;
    for w in words {
        let lower = w.to_ascii_lowercase();
        if MINOR.contains(&lower.as_str()) {
            continue;
        }
        major += 1;
        if w.chars().next().is_some_and(char::is_uppercase) {
            major_upper += 1;
        }
    }
    major > 0 && major_upper == major
}

fn same_size_headings(lines: &[Line], headings: &[f32], faces: &Faces) -> Vec<bool> {
    let larger = |line: &Line| line.size >= faces.body * LARGER;
    let face = |line: &Line| {
        let structural_label = {
            let t = line
                .items
                .iter()
                .map(|i| i.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            is_structural_label_with_dot(&t)
                && t.chars()
                    .filter(|c| c.is_alphabetic())
                    .all(char::is_uppercase)
        };
        heading_level(line, headings) == 0
            && line.size >= faces.body * 0.95
            && line.size <= faces.body * 1.15 + 0.05
            && line.items.iter().all(|item| {
                !item.is_italic
                    && item.fixed_pitch != Some(true)
                    && item.baseline_shift == 0.
                    && (structural_label
                        || (faces.body_font.as_deref() != Some(item.font.as_str())
                            && (faces.heading_fonts.contains(&item.font) || larger(line))))
            })
    };
    let right = lines
        .iter()
        .flat_map(|line| &line.items)
        .map(|item| item.x + item.width)
        .fold(f32::NEG_INFINITY, f32::max);
    let faced: Vec<bool> = lines.iter().map(face).collect();
    let apart = |above: &Line, below: &Line| {
        above.y - below.y > above.size.max(below.size) * NEW_BLOCK
            || heading_level(above, headings) > 0
            || heading_level(below, headings) > 0
    };
    let mut result = vec![false; lines.len()];
    let mut start = 0;
    while start < lines.len() {
        if !faced[start] {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < lines.len()
            && end - start < 3
            && faced[end]
            && !apart(&lines[end - 1], &lines[end])
        {
            end += 1;
        }
        let before = start == 0 || apart(&lines[start - 1], &lines[start]);
        let text = lines[start..end]
            .iter()
            .flat_map(|line| &line.items)
            .map(|item| item.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let words = text.split_whitespace().count();
        let line = &lines[start];
        let after = end == lines.len()
            || apart(&lines[end - 1], &lines[end])
            || (end - start == 1
                && (larger(line) || line.items.iter().all(|item| item.is_bold))
                && text.chars().count() <= SHORT_HEADING
                && line
                    .items
                    .iter()
                    .map(|item| item.x + item.width)
                    .fold(f32::NEG_INFINITY, f32::max)
                    < right - line.size * 4.);
        if end - start <= 2
            && before
            && after
            && (1..=14).contains(&words)
            && text.chars().count() <= 120
            && text.chars().any(char::is_alphabetic)
            && (!text.ends_with(['.', ',', ';']) || is_structural_label_with_dot(&text))
            && !(text.ends_with(':')
                && (words > 6 || (words > 3 && !is_title_cased_colon_heading(&text))))
            && list_prefix(&text).is_none()
            && !is_caption_label(&text)
            && !cjk_sentence_or_field(&text)
        {
            result[start..end].fill(true);
        }
        start = end;
    }
    result
}

/// For each line, the farthest right edge reached by the lines of `lines`
/// starting within a point and a half of it: the right edge of its column.
fn column_rights(lines: &[Line]) -> Vec<f32> {
    let edge = |line: &Line| {
        let start = line.items.first().map_or(0., |i| i.x);
        let end = line
            .items
            .iter()
            .map(|i| i.x + i.width)
            .fold(f32::NEG_INFINITY, f32::max);
        (start, end)
    };
    let mut buckets: BTreeMap<i32, f32> = BTreeMap::new();
    for line in lines {
        let (start, end) = edge(line);
        let bucket = buckets.entry((start * 2.).round() as i32).or_insert(end);
        *bucket = bucket.max(end);
    }
    lines
        .iter()
        .map(|line| {
            let key = (edge(line).0 * 2.).round() as i32;
            buckets
                .range(key - 3..=key + 3)
                .map(|(_, end)| *end)
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

/// Whether line `above` of `lines` ended short of its column (`right`) by
/// more than the first word of line `below` and an em and a quarter: wrapped
/// text fills each line but a paragraph's last, so `below` starts a new
/// block even without a gap (rows of a link list, lines a `<br>` breaks,
/// paragraphs set without spacing). A line ending in a hyphen continues, as
/// do a label of its own (four characters at most, no letter: a footnote's
/// number), a line followed by one starting in lower case, and a line of five
/// words or more ending within an em of where a neighbouring line of its
/// paragraph ends (the line below, or the line above from the same left
/// edge, each at the text's line pitch `pitch` when the flow shows one):
/// those lines keep a measure of their own, as text beside a floated figure
/// or in a narrower box does. One-line paragraphs of similar length set
/// a little further apart than that pitch are no such measure.
fn ended_early(lines: &[Line], above: usize, below: usize, right: f32, pitch: Option<f32>) -> bool {
    let (upper, lower) = (&lines[above], &lines[below]);
    let (Some(last), Some(first)) = (upper.items.last(), lower.items.first()) else {
        return false;
    };
    if last.text.trim_end().ends_with('-') {
        return false;
    }
    // A run-in definition starts a fresh paragraph even where
    // the preceding sentence happens to reach the same margin.
    if first.is_bold
        && !last.is_bold
        && last.text.trim_end().ends_with(['.', '?', '!'])
        && first.text.trim_start().starts_with(char::is_uppercase)
        && lower
            .items
            .iter()
            .take_while(|t| t.is_bold)
            .any(|i| i.text.trim_end().ends_with(['.', ':', '?']))
        && lower
            .items
            .iter()
            .any(|t| !t.is_bold && !t.text.trim().is_empty())
    {
        return true;
    }
    // A label of its own (a footnote's number, a marker) heads the line
    // below it.
    let label: String = upper.items.iter().map(|i| i.text.trim()).collect();
    if label.chars().count() <= 4 && !label.chars().any(char::is_alphabetic) {
        return false;
    }
    let end = |line: &Line| {
        line.items
            .iter()
            .map(|i| i.x + i.width)
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let start = |line: &Line| line.items.first().map_or(0., |i| i.x);
    let close = |other: &Line| (end(other) - end(upper)).abs() <= upper.size;
    // Two lines of one paragraph: at the text's pitch, when it is known.
    let leading = |top: &Line, bottom: &Line| {
        let gap = top.y - bottom.y;
        gap <= top.size.max(bottom.size) * NEW_BLOCK
            && pitch.is_none_or(|pitch| gap <= pitch + (top.size.max(bottom.size) * 0.1).max(1.))
    };
    // Only a line of running text keeps a measure: a short line (a link,
    // a name, a label) ends where its words do.
    let words: usize = upper
        .items
        .iter()
        .map(|i| i.text.split_whitespace().count())
        .sum();
    if words >= 5 && close(lower) && leading(upper, lower) {
        return false;
    }
    if words >= 5
        && let Some(before) = above.checked_sub(1).map(|i| &lines[i])
        && leading(before, upper)
        && (start(before) - start(upper)).abs() <= 1.5
        && close(before)
    {
        return false;
    }
    let text = first.text.trim_start();
    // A line going on in lower case continues the sentence above.
    if text.starts_with(char::is_lowercase) {
        return false;
    }
    let chars = text.chars().count().max(1);
    // CJK text breaks between any two characters (a closing mark goes with
    // the one before it), so the first unit that could have stood on the
    // line above is two characters, not a run up to the next space.
    let word = if text.starts_with(is_cjk) {
        2.min(chars)
    } else {
        text.split_whitespace()
            .next()
            .map_or(0, |w| w.chars().count())
    };
    let word_width = first.width * word as f32 / chars as f32;
    right - end(upper) > word_width + lower.size.max(upper.size) * 1.25
}

/// The line pitch of the flow's text, in points, when two pairs of lines
/// or more show it: the lower quartile of the baseline distances between
/// consecutive lines of one size starting at one left edge, within one and
/// [`NEW_BLOCK`] ems (paragraph spacing widens some of them).
fn line_pitch(lines: &[Line]) -> Option<f32> {
    let mut gaps: Vec<f32> = lines
        .windows(2)
        .filter_map(|pair| {
            let (upper, lower) = (&pair[0], &pair[1]);
            let (first, next) = (upper.items.first()?, lower.items.first()?);
            let gap = upper.y - lower.y;
            ((upper.size - lower.size).abs() <= 0.5
                && (first.x - next.x).abs() <= 1.5
                && gap >= upper.size
                && gap <= upper.size * NEW_BLOCK)
                .then_some(gap)
        })
        .collect();
    if gaps.len() < 2 {
        return None;
    }
    gaps.sort_by(f32::total_cmp);
    Some(gaps[(gaps.len() - 1) / 4])
}

/// Whether `below` continues the CJK line `above` wrapped, however widely
/// the page spaces its lines: `above` ends in CJK text, not at a sentence
/// end, within an em and a half of the right edge `right` of the flow's
/// text (CJK text fills every line of a paragraph but its last), and
/// `below` follows within 2.6 lines at the same size, starting between
/// three ems before it and six after (a clause's text hangs past its
/// number).
fn cjk_wrap(above: &Line, below: &Line, right: f32) -> bool {
    let Some(last) = above
        .items
        .last()
        .and_then(|item| item.text.trim_end().chars().next_back())
    else {
        return false;
    };
    let (Some(start), Some(next)) = (above.items.first(), below.items.first()) else {
        return false;
    };
    let end = above
        .items
        .iter()
        .map(|item| item.x + item.width)
        .fold(f32::NEG_INFINITY, f32::max);
    let gap = above.y - below.y;
    (is_cjk(last) || matches!(last as u32, 0x3000..=0x303F | 0xFF00..=0xFFEF))
        && !matches!(last, '。' | '！' | '？' | '；' | '：')
        && end >= right - above.size * 1.5
        && (below.size - above.size).abs() <= above.size * 0.1
        && gap > 0.
        && gap <= above.size * 2.6
        && next.x >= start.x - above.size * 3.
        && next.x <= start.x + above.size * 6.
}

/// A symbol a line may start with as a list marker that stays in the text
/// (`✅ True HEPA filter`): check marks, crosses, arrows, stars, shapes and
/// pictographs, followed by a space.
fn symbol_marker(text: &str) -> Option<char> {
    let mut chars = text.trim_start().chars();
    let symbol = chars.next()?;
    let next = chars.next()?;
    let symbol_range = matches!(symbol as u32,
        0x2190..=0x21FF | 0x2300..=0x23FF | 0x25A0..=0x25FF | 0x2600..=0x27BF
        | 0x27F0..=0x27FF | 0x2900..=0x297F | 0x2B00..=0x2BFF | 0x1F300..=0x1FAFF);
    // A variation selector may follow an emoji before the space.
    let spaced = next.is_whitespace()
        || (matches!(next, '\u{FE0E}' | '\u{FE0F}')
            && chars.next().is_some_and(char::is_whitespace));
    (symbol_range && spaced).then_some(symbol)
}

/// Gap between baselines, in the larger line's size, from which a line is
/// set off from the text above: prose leading is 1.2–1.5 em, a paragraph
/// or `<pre>` gap about two line heights.
const SET_OFF: f32 = 1.7;
/// Columns beyond which a run's position is layout, not indentation.
const MAX_CODE_COLUMN: usize = 160;

/// Whether a line is code: nine in ten of its characters set in a
/// fixed-pitch face. Opening a block, a mono-set link or bare URL is a link
/// style (a sidebar of references), not code — a command naming a URL is;
/// inside a block, a URL in a string literal is code too.
fn is_code(line: &Line, inside: bool) -> bool {
    let (mut mono, mut all) = (0, 0);
    for item in &line.items {
        let text = item.text.trim();
        let count = text.chars().count();
        all += count;
        let link = !inside && (item.is_underline || is_bare_url(text));
        if item.fixed_pitch == Some(true) && !link {
            mono += count;
        }
    }
    all > 0 && mono * 10 >= all * 9
}

/// A code block's lines (`None` for a blank line between them).
#[derive(Default)]
struct Code<'a> {
    lines: Vec<Option<&'a Line>>,
    pitch: Option<f32>,
}

impl<'a> Code<'a> {
    fn push(&mut self, line: &'a Line) {
        if let Some(Some(last)) = self.lines.last() {
            let gap = last.y - line.y;
            // A blank line leaves half again the block's pitch once one
            // is known, two em before: the first gap can be the blank line,
            // and a loosely set block's pitch is 1.75 em.
            let blank = match self.pitch {
                Some(pitch) => gap > pitch * 1.5,
                None => gap > line.size * 2.,
            };
            if blank {
                self.lines.push(None);
            } else if gap > 0. {
                self.pitch = Some(self.pitch.map_or(gap, |pitch| pitch.min(gap)));
            }
        }
        self.lines.push(Some(line));
    }

    /// The fenced block, each run placed at its column: the text lost its
    /// indentation and alignment to trimming and run splitting, and a
    /// fixed-pitch face gives both back as glyph advances from the block's
    /// left edge.
    fn fence(&mut self) -> Option<String> {
        let lines = std::mem::take(&mut self.lines);
        self.pitch = None;
        let written = lines.iter().flatten();
        let left = written
            .clone()
            .flat_map(|line| line.items.first())
            .map(|i| i.x)
            .fold(f32::INFINITY, f32::min);
        let (width, glyphs) = written
            .flat_map(|line| &line.items)
            .filter(|item| item.fixed_pitch == Some(true))
            .fold((0., 0), |(width, glyphs), item| {
                (width + item.width, glyphs + item.text.chars().count())
            });
        let advance = if glyphs > 0 {
            width / glyphs as f32
        } else {
            0.
        };
        let mut text = Vec::new();
        for line in &lines {
            let Some(line) = line else {
                text.push(String::new());
                continue;
            };
            let mut row = String::new();
            let mut previous: Option<&TextItem> = None;
            for item in &line.items {
                let columns = row.chars().count();
                let column = if advance > 0. {
                    ((item.x - left) / advance).round().max(0.) as usize
                } else {
                    0
                };
                if column > columns && column <= MAX_CODE_COLUMN {
                    row.extend(std::iter::repeat_n(' ', column - columns));
                } else if previous.is_some_and(|p| {
                    !p.text.ends_with(char::is_whitespace)
                        && !item.text.starts_with(char::is_whitespace)
                        && item.x - (p.x + p.width) > item.font_size.min(p.font_size) * 0.12
                }) {
                    row.push(' ');
                }
                row.push_str(&item.text);
                previous = Some(item);
            }
            text.push(row.trim_end().to_owned());
        }
        while text.last().is_some_and(String::is_empty) {
            text.pop();
        }
        let body = text.join("\n");
        if body.trim().is_empty() {
            return None;
        }
        // A fence longer than any backtick run inside the code.
        let mut longest = 0;
        let mut run = 0;
        for c in body.chars() {
            run = if c == '`' { run + 1 } else { 0 };
            longest = longest.max(run);
        }
        let fence = "`".repeat(longest.max(2) + 1);
        Some(format!("{fence}\n{body}\n{fence}"))
    }
}

/// A list item's marker: a bullet character, a painted bullet or a number.
struct Marker {
    /// Where the marker starts, for nesting.
    x: f32,
    /// `None` for a bullet, else the number with its delimiter (`3.`).
    number: Option<String>,
}

/// The painted bullets of a page's lines, by the position of the first item
/// of each bulleted line: where its bullet starts. The rule is the one the
/// page reader is given marks for (`pdf_inspector::painted_bullets::targets`):
/// a compact filled shape or ring at most half the text's size, ending no
/// more than two em before the line's first run with no other text close
/// before it, centred on the lower part of the text (a browser centres its
/// disc near the x-height), and dark or in the text's colour.
struct Bullets(Vec<((u32, u32), f32)>);

impl Bullets {
    fn new(items: &[TextItem], marks: &[Mark]) -> Self {
        Self(
            pdf_inspector::painted_bullets::targets(items, marks)
                .into_iter()
                .map(|(mark, item)| {
                    let item = &items[item];
                    ((item.x.to_bits(), item.y.to_bits()), marks[mark].x0)
                })
                .collect(),
        )
    }

    fn of(&self, line: &Line) -> Option<f32> {
        let first = line.items.first()?;
        let at = (first.x.to_bits(), first.y.to_bits());
        self.0.iter().find(|(item, _)| *item == at).map(|(_, x)| *x)
    }
}

/// Whether `line` stands beside `above` rather than below it: within three
/// quarters of an em, with no horizontal overlap. Two columns whose
/// baselines interleave (a bulleted sidebar beside an article) read as one
/// otherwise, each line of one joining the other's paragraph. A marker on
/// a line of its own, a short run such as a footnote mark set off its
/// line's baseline, or code (a highlighted listing's runs need not share a
/// baseline) is no column.
fn beside(above: &Line, line: &Line) -> bool {
    let short = |line: &Line| {
        line.items
            .iter()
            .flat_map(|i| i.text.chars())
            .filter(|c| !c.is_whitespace())
            .count()
            < 4
    };
    if short(above) || short(line) || is_code(above, true) || is_code(line, true) {
        return false;
    }
    let span = |line: &Line| {
        let start = line.items.first().map_or(0., |i| i.x);
        let end = line
            .items
            .iter()
            .map(|i| i.x + i.width)
            .fold(f32::NEG_INFINITY, f32::max);
        (start, end)
    };
    let marker = |line: &Line| {
        let text: String = line.items.iter().map(|i| i.text.as_str()).collect();
        list_prefix(&text).is_some_and(str::is_empty)
            || number_prefix(&text).is_some_and(|(_, rest)| rest.is_empty())
    };
    let ((a0, a1), (b0, b1)) = (span(above), span(line));
    above.y - line.y < above.size.min(line.size) * 0.75
        && (b0 >= a1 || a0 >= b1)
        && !marker(above)
        && !marker(line)
}

/// `1.`/`1)` (up to three digits) and the text after it, when a run starts
/// with a number followed by a space or nothing more.
fn number_prefix(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start();
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=3).contains(&digits) {
        return None;
    }
    let rest = &text[digits..];
    let delimiter = rest.chars().next().filter(|c| matches!(c, '.' | ')'))?;
    let after = &rest[1..];
    (after.is_empty() || after.starts_with(char::is_whitespace))
        .then(|| (&text[..digits + delimiter.len_utf8()], after.trim_start()))
}

fn flow(
    lines: &[Line],
    headings: &[f32],
    faces: &Faces,
    bullets: &Bullets,
    vocab: &Vocab,
) -> Option<String> {
    // Blocks with whether each is a list item: consecutive items are one
    // tight list.
    let mut blocks: Vec<(String, bool)> = Vec::new();
    let mut paragraph = Vec::new();
    let mut previous: Option<&Line> = None;
    // The index of `previous` in `lines` (see `ended_early`).
    let mut previous_index = 0;
    let same_size = same_size_headings(lines, headings, faces);
    let rights = column_rights(lines);
    let pitch = line_pitch(lines);
    // The right edge of the flow's text, which a wrapped CJK line reaches
    // (a centred title reaches only its own).
    let flow_right = lines
        .iter()
        .flat_map(|line| &line.items)
        .map(|item| item.x + item.width)
        .fold(f32::NEG_INFINITY, f32::max);
    // Lines starting with a symbol that two lines or more of the flow start
    // with are items of a list that keeps the symbol (`- ✅ HEPA filter`).
    let symbols: Vec<Option<char>> = lines
        .iter()
        .map(|line| {
            line.items
                .first()
                .and_then(|item| symbol_marker(&item.text))
        })
        .collect();
    let symbol_list = |index: usize| {
        symbols[index].filter(|symbol| symbols.iter().filter(|s| **s == Some(*symbol)).count() >= 2)
    };
    let mut previous_level = 0;
    let mut previous_from_outline = false;
    let mut paragraph_first_x: Option<f32> = None;
    let mut item: Option<String> = None;
    let mut list_left = 0f32;
    // A marker set on a line of its own, waiting for its item's text.
    let mut pending: Option<Marker> = None;
    let mut code = Code::default();
    let flush = |blocks: &mut Vec<(String, bool)>,
                 paragraph: &mut Vec<Run>,
                 mut level: usize,
                 from_outline: bool,
                 item: Option<&str>| {
        if paragraph.is_empty() {
            return;
        }
        // Guard against turning figure/table captions or long prose sentences
        // into headings when font-size tiers misclassify them.
        if level > 0 && !from_outline {
            let plain: String = paragraph.iter().map(|r| r.text.as_str()).collect();
            let trimmed = plain.trim();
            let char_count = trimmed.chars().count();
            let word_count = trimmed.split_whitespace().count();
            let ends_sentence = trimmed.ends_with(['.', '!', '?', '。', '！', '？']);
            let ends_lead_in = trimmed.ends_with([':', '：']);
            let has_internal_sentence = trimmed.contains(". ")
                && trimmed
                    .split(". ")
                    .skip(1)
                    .any(|rest| rest.trim_start().starts_with(char::is_uppercase));
            if is_caption_label(trimmed)
                || char_count > 240
                || word_count > 20
                || (word_count >= 16
                    && (ends_sentence || ends_lead_in || trimmed.ends_with([';', ','])))
                || (word_count >= 10 && ends_lead_in)
                || (char_count > 140 && ends_sentence && has_internal_sentence)
            {
                level = 0;
            }
        }
        // A heading keeps its links' text without their targets: a link
        // there is navigation (a site's name, a post's permalink), and the
        // heading names the document or section.
        if level > 0 {
            let mut unlinked: Vec<Run> = Vec::with_capacity(paragraph.len());
            for mut run in paragraph.drain(..) {
                run.link = None;
                match unlinked.last_mut() {
                    Some(last) if last.style == run.style => last.text.push_str(&run.text),
                    _ => unlinked.push(run),
                }
            }
            *paragraph = unlinked;
        }
        let content = markdown(paragraph);
        let prefix = if level > 0 {
            format!("{} ", "#".repeat(level))
        } else {
            item.unwrap_or_default().to_owned()
        };
        // A paragraph's own text starting like a heading, list item or
        // quotation (`# 1`, `+ note`, `2026. The year`) stays text.
        let content = if level == 0 && item.is_none() {
            super::super::literal_heading_marks(&content)
        } else {
            content
        };
        blocks.push((format!("{prefix}{content}"), item.is_some()));
        paragraph.clear();
    };
    let matter = faces.outline.matter(lines);
    let mut section_end = None;
    // Lines up to this index were set as a table of rows divided by `|`.
    let mut ruled_until = 0;
    for (index, line) in lines.iter().enumerate() {
        if index < ruled_until {
            continue;
        }
        let mut current = runs(line);
        if current.is_empty() {
            continue;
        }
        if index > 0 && beside(&lines[index - 1], line) {
            return None;
        }
        // Rows of text divided by `|` (two lines or more) are a table; one
        // such line, or the rows' neighbours, are blocks of their own, never
        // run into the paragraph beside them.
        if let Some(rows) = pipe_rows(lines, index)
            && heading_level(line, headings) == 0
        {
            flush(
                &mut blocks,
                &mut paragraph,
                previous_level,
                previous_from_outline,
                item.as_deref(),
            );
            item = None;
            if let Some(marker) = pending.take() {
                blocks.push((marker.number.unwrap_or_else(|| "-".into()), false));
            }
            ruled_until = index + rows.len();
            blocks.push((pipe_table(&rows), false));
            previous = None;
            previous_level = 0;
            previous_from_outline = false;
            continue;
        }
        // Code opens where a paragraph would: at the start, after a
        // heading, or set off from the text above. A single mono-set line
        // at ordinary leading continues its paragraph — an inline literal
        // wrapped onto a line of its own — but a run of two or more is a
        // block set without margins (AppKit prints `<pre>` that way).
        let continuing_title = section_end.is_some_and(|end| index <= end);
        let (section, from_outline) = if continuing_title {
            (Some(previous_level), previous_from_outline)
        } else if let Some((level, more)) = faces.outline.section(
            &lines[index..],
            index == 0 && line.size >= faces.body * TITLE_RATIO,
        ) {
            if level > 0 {
                section_end = Some(index + more);
            }
            (Some(level), level > 0)
        } else {
            let other = book::numbered(line, faces)
                .map(|tier| (tier, 0))
                .or_else(|| matter.as_ref()?.section(index))
                .map(|(level, more)| {
                    if level > 0 {
                        section_end = Some(index + more);
                    }
                    level
                });
            (other, false)
        };
        // A short section name is often centred with extra space between
        // its two ideographs. Keep the original glyphs and inline styles.
        if section.is_some_and(|level| level >= 2) {
            let mut letters = current
                .iter()
                .flat_map(|run| run.text.chars())
                .filter(|c| !c.is_whitespace());
            if let (Some(a), Some(b), None) = (letters.next(), letters.next(), letters.next())
                && crate::markdown::han(a)
                && crate::markdown::han(b)
            {
                for run in &mut current {
                    run.text.retain(|c| !c.is_whitespace());
                }
            }
        }
        let code_line = if section.is_some() {
            for span in &mut current {
                span.style.code = false;
            }
            false
        } else if code.lines.is_empty() {
            is_code(line, false)
                && (previous.is_none_or(|prev| {
                    previous_level > 0 || prev.y - line.y > prev.size.max(line.size) * SET_OFF
                }) || lines.get(index + 1).is_some_and(|next| {
                    let gap = line.y - next.y;
                    is_code(next, true) && gap > 0. && gap <= line.size.max(next.size) * 2.5
                }))
        } else {
            is_code(line, true)
        };
        if code_line {
            flush(
                &mut blocks,
                &mut paragraph,
                previous_level,
                previous_from_outline,
                item.as_deref(),
            );
            item = None;
            if let Some(marker) = pending.take() {
                blocks.push((marker.number.unwrap_or_else(|| "-".into()), false));
            }
            code.push(line);
            previous = Some(line);
            previous_index = index;
            previous_level = 0;
            previous_from_outline = false;
            continue;
        }
        if !code.lines.is_empty() {
            blocks.extend(code.fence().map(|fence| (fence, false)));
            // The prose after a block starts its own paragraph.
            previous = None;
        }
        let first_x = line.items[0].x;
        // A numbered or painted marker never turns a heading into an item
        // ("## 1. Start Here" keeps its level).
        let cover = faces
            .outline
            .cover
            .as_ref()
            .filter(|key| key.chars().any(is_cjk));
        let on_cover = cover.is_some() && line.items[0].page == 1;
        let heading = section.unwrap_or_else(|| match heading_level(line, headings) {
            _ if on_cover => 0,
            1 if cover.is_some_and(|title| {
                heading_key(line.items.iter().flat_map(|i| i.text.chars())) == *title
            }) =>
            {
                0
            }
            level if faces.outline.sidebar && level > 0 => (level + 1).min(6),
            1 if cover.is_some() => 2,
            0 if same_size[index] => (headings.len() + 1).min(6),
            level => level,
        });
        let marker = if heading == 0
            && let Some(marker) = pending.take()
        {
            Some(marker)
        } else if let Some(rest) = list_prefix(&current[0].text) {
            current[0].text = rest.to_owned();
            if current[0].text.is_empty() {
                current.remove(0);
            }
            Some(Marker {
                x: first_x,
                number: None,
            })
        } else if heading > 0 {
            None
        } else if let Some(x) = bullets.of(line) {
            Some(Marker { x, number: None })
        } else if symbol_list(index).is_some() {
            Some(Marker {
                x: first_x,
                number: None,
            })
        } else if let Some((number, rest)) = number_prefix(&current[0].text)
            // A number opens an item only where a new line of the text
            // could: at the start, in a list, after a gap or a heading, after a
            // line that ended early or introduced a list with a colon, or
            // shifted off the text above. Measure against the marker's own size
            // so a taller dash/symbol later on the line does not inflate the
            // gap threshold. A wrapped line of prose that happens to start with
            // "2. " stays prose.
            && previous.is_none_or(|prev| {
                let marker_size = line.items[0].font_size;
                item.is_some()
                    || previous_level > 0
                    || prev.y - line.y > prev.size.max(marker_size) * 1.8
                    || (first_x - prev.items[0].x).abs() > marker_size * 0.75
                    || ended_early(lines, previous_index, index, rights[previous_index], pitch)
                    || prev
                        .items
                        .last()
                        .is_some_and(|last| last.text.trim_end().ends_with([':', '：']))
            })
        {
            let number = number.to_owned();
            current[0].text = rest.to_owned();
            if current[0].text.is_empty() {
                current.remove(0);
            }
            Some(Marker {
                x: first_x,
                number: Some(number),
            })
        } else {
            None
        };
        if let Some(marker) = pending.take() {
            // The line after a lone marker was a heading.
            blocks.push((marker.number.unwrap_or_else(|| "-".into()), false));
        }
        if current.is_empty() {
            // Only the marker: its item's text is on the next line.
            flush(
                &mut blocks,
                &mut paragraph,
                previous_level,
                previous_from_outline,
                item.as_deref(),
            );
            item = None;
            pending = marker;
            previous = Some(line);
            previous_index = index;
            previous_level = 0;
            previous_from_outline = false;
            continue;
        }
        let is_list = marker.is_some();
        // Side-by-side prose and unruled tables need a reading-order model.
        // Keep the previous reader instead of concatenating their columns;
        // a list item beside other text is no exception (a bulleted sidebar
        // beside an article). Only a marker set as an item of its own may
        // stand apart from its text.
        let marker_item = is_list
            && line.items.first().is_some_and(|first| {
                list_prefix(&first.text).is_some_and(str::is_empty)
                    || number_prefix(&first.text).is_some_and(|(_, rest)| rest.is_empty())
            });
        // A detached folio on an isolated footer line is not a prose
        // column. Keep both fragments instead of abandoning the table
        // earlier on the page. No exception for intervening body lines.
        let footer = index + 1 == lines.len()
            && index > 0
            && line.y < line.size * 8.
            && lines[index - 1].y - line.y > line.size * 2.5
            && line.items.len() == 2
            && line.items[1]
                .text
                .trim()
                .split_once('-')
                .is_some_and(|(a, b)| {
                    [a, b].iter().all(|part| {
                        (1..=4).contains(&part.len()) && part.bytes().all(|c| c.is_ascii_digit())
                    })
                });
        if line
            .items
            .windows(2)
            .skip(usize::from(marker_item || footer))
            .any(|p| p[1].x - (p[0].x + p[0].width) > line.size * 3.)
            && !faces.split_margins.contains(&folio_id(&line.items[0]))
        {
            return None;
        }
        let level = if is_list { 0 } else { heading };
        let in_list = item.is_some();
        let hyphen_wrap = previous.is_some_and(|prev| {
            prev.items.last().is_some_and(|last| {
                let mut rev = last.text.trim_end().chars().rev();
                matches!(rev.next(), Some('-' | '\u{2010}'))
                    && rev.next().is_some_and(char::is_alphabetic)
            }) && line
                .items
                .first()
                .is_some_and(|first| first.text.trim_start().starts_with(char::is_lowercase))
        });
        let new_block = !continuing_title
            && previous.is_some_and(|prev| {
                let gap = prev.y - line.y;
                let wrapped = cjk_wrap(prev, line, flow_right);
                let hanging_outdent = paragraph_first_x.is_some_and(|start_x| {
                    prev.items[0].x > start_x + line.size * 0.8
                        && (line.items[0].x - start_x).abs() <= line.size * 0.4
                });
                let centered_bold_label = {
                    let prev_right = prev
                        .items
                        .iter()
                        .map(|i| i.x + i.width)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let line_right = line
                        .items
                        .iter()
                        .map(|i| i.x + i.width)
                        .fold(f32::NEG_INFINITY, f32::max);
                    prev.items.iter().all(|i| i.is_bold)
                        && line.items.iter().all(|i| !i.is_bold)
                        && prev.items[0].x > line.items[0].x + line.size * 0.5
                        && prev_right < line_right - line.size * 0.5
                        && prev
                            .items
                            .last()
                            .is_some_and(|last| !last.text.trim_end().ends_with(['，', ',', '、']))
                };
                let imprint_break =
                    matches!(matter, Some(Matter::Imprint { .. })) && !wrapped && !hyphen_wrap && {
                        let prev_right = prev
                            .items
                            .iter()
                            .map(|i| i.x + i.width)
                            .fold(f32::NEG_INFINITY, f32::max);
                        let prev_width = prev_right - prev.items[0].x;
                        prev.size > faces.body * 1.15
                            || prev_width < prev.size * 18.
                            || line.items[0].text.trim_start().starts_with(['©', '℗'])
                    };
                section.is_some_and(|level| level > 0)
                    || section_end == index.checked_sub(1)
                    || imprint_break
                    || (on_cover
                        && line.size > faces.body
                        && line.items.len() == 1
                        && line.items[0].text.chars().count() <= 6)
                    || level != previous_level
                    || is_list
                    || (gap > prev.size.max(line.size) * NEW_BLOCK && !wrapped)
                    || ended_early(lines, previous_index, index, rights[previous_index], pitch)
                    || (in_list && line.items[0].x + 2. < prev.items[0].x)
                    || (level == 0
                        && !in_list
                        && !wrapped
                        && !hyphen_wrap
                        && ((line.items[0].x - prev.items[0].x).abs() > line.size * 2.5
                            || hanging_outdent))
                    || (level == 0 && !in_list && centered_bold_label)
            });
        if new_block {
            flush(
                &mut blocks,
                &mut paragraph,
                previous_level,
                previous_from_outline,
                item.as_deref(),
            );
            item = None;
            paragraph_first_x = None;
        }
        if let Some(marker) = marker {
            // Nesting is measured from the list's leftmost marker; a list
            // starts again after any other block.
            let continuing = blocks.last().is_some_and(|(_, list)| *list);
            list_left = if continuing {
                list_left.min(marker.x)
            } else {
                marker.x
            };
            // A browser indents each nested list by 40px (2.5 em at 12pt);
            // right-aligned numbers stay within half an em of their column.
            let depth = (((marker.x - list_left) + line.size * 0.5) / (line.size * 2.))
                .floor()
                .clamp(0., 5.) as usize;
            let indent = "    ".repeat(depth);
            item = Some(match marker.number {
                Some(number) => format!("{indent}{number} "),
                None => format!("{indent}- "),
            });
        }
        if paragraph.is_empty() {
            paragraph_first_x = Some(first_x);
            append_runs(&mut paragraph, current);
        } else {
            append_wrapped_with_vocab(&mut paragraph, current, vocab, false);
        }
        previous = Some(line);
        previous_index = index;
        previous_level = level;
        previous_from_outline = level > 0 && from_outline;
    }
    flush(
        &mut blocks,
        &mut paragraph,
        previous_level,
        previous_from_outline,
        item.as_deref(),
    );
    blocks.extend(code.fence().map(|fence| (fence, false)));
    if let Some(marker) = pending {
        blocks.push((marker.number.unwrap_or_else(|| "-".into()), false));
    }
    let mut output = String::new();
    for (index, (block, list)) in blocks.iter().enumerate() {
        if index > 0 {
            let tight = *list && blocks[index - 1].1;
            output.push_str(if tight { "\n" } else { "\n\n" });
        }
        output.push_str(block);
    }
    Some(output)
}

/// The cells of a line of text divided by `|`: two cells or more, none of
/// them a bare symbol run, else `None`. Ignores `|` inside parentheses,
/// brackets, braces or inline backtick spans (such as mathematical conditional
/// probability `p(y | x)` or set comprehensions `{x | x > 0}`).
fn pipe_cells(line: &Line) -> Option<Vec<String>> {
    let text = markdown(&runs(line));
    if !text.contains('|') {
        return None;
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut paren: i32 = 0;
    let mut bracket: i32 = 0;
    let mut brace: i32 = 0;
    let mut in_code = false;
    let mut prev_backslash = false;
    for (idx, ch) in text.char_indices() {
        if prev_backslash {
            prev_backslash = false;
            continue;
        }
        match ch {
            '\\' => prev_backslash = true,
            '`' => in_code = !in_code,
            '(' if !in_code => paren += 1,
            ')' if !in_code => paren -= 1,
            '[' if !in_code => bracket += 1,
            ']' if !in_code => bracket -= 1,
            '{' if !in_code => brace += 1,
            '}' if !in_code => brace -= 1,
            '|' if !in_code && paren == 0 && bracket == 0 && brace == 0 => {
                parts.push(text[start..idx].trim().to_owned());
                start = idx + 1;
            }
            _ => {}
        }
    }
    if parts.is_empty() || paren != 0 || bracket != 0 || brace != 0 || in_code {
        return None;
    }
    parts.push(text[start..].trim().to_owned());
    let cells = if parts.first().is_some_and(String::is_empty) {
        parts[1..].to_vec()
    } else {
        parts
    };
    let cells = if cells.last().is_some_and(String::is_empty) {
        cells[..cells.len().saturating_sub(1)].to_vec()
    } else {
        cells
    };
    (cells.len() >= 2 && cells.iter().all(|cell| !cell.is_empty())).then_some(cells)
}

/// The rows of a table of `|`-divided lines that starts at `lines[start]`:
/// consecutive such lines, at least two.
fn pipe_rows(lines: &[Line], start: usize) -> Option<Vec<Vec<String>>> {
    let rows: Vec<Vec<String>> = lines[start..].iter().map_while(pipe_cells).collect();
    (rows.len() >= 2).then_some(rows)
}

/// Markdown for rows of cells: the first row is the header.
fn pipe_table(rows: &[Vec<String>]) -> String {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let row = |cells: &[String]| {
        let mut cells = cells.to_vec();
        cells.resize(columns, String::new());
        format!("| {} |", cells.join(" | "))
    };
    let mut lines = vec![row(&rows[0])];
    lines.push(format!("|{}|", vec![" --- "; columns].join("|")));
    lines.extend(rows[1..].iter().map(|cells| row(cells)));
    lines.join("\n")
}

struct Table {
    top: f32,
    bottom: f32,
    markdown: String,
    /// Column borders, left to right.
    xs: Vec<f32>,
    /// The Markdown of the cells of its first (header) row.
    header: Vec<String>,
    /// Whether that row is set apart as a header: bold throughout, above a
    /// row that is not.
    header_styled: bool,
    /// Height of the table's top row, in points, so a previous page whose
    /// bottom table could not fit this tall row still continues seamlessly.
    first_row_height: f32,
}

impl Table {
    /// Whether this table, at the top of its page, continues `ending`: the
    /// same column borders, a previous table low enough that this page's first
    /// row could not have fit below it, and a first row that repeats the
    /// header there or is no header of its own.
    fn continues(&self, ending: &Ending) -> bool {
        let Ending::Ruled {
            xs,
            header,
            bottom,
            frame_height,
        } = ending
        else {
            return false;
        };
        let low_enough = *bottom <= frame_height * CONTINUED_BAND
            || (*bottom - frame_height * 0.08 < self.first_row_height);
        low_enough
            && xs.len() == self.xs.len()
            && xs
                .iter()
                .zip(&self.xs)
                .all(|(a, b)| (a - b).abs() <= SAME_BORDER)
            && (*header == self.header || !self.header_styled)
    }
}

/// The header and the foot have rules, but the body has only whitespace.
/// A new row must start in multiple columns on a common baseline, with
/// extra leading compared with the wrapped lines of the preceding row.
fn split_body_rows(
    band: &HorizontalBand,
    xs: &[f32],
    inside: &[&TextItem],
    em: f32,
) -> Option<Vec<f32>> {
    if band.ys.len() != 3
        || xs.len() < 4
        || !(3.0..=72.0).contains(&em)
        || band.ys[2] - band.ys[1] > em * 4.
        || band.ys[1] - band.ys[0] < em * 6.
    {
        return None;
    }
    let mut lines: Vec<_> = inside
        .iter()
        .copied()
        .filter(|i| i.y < band.ys[1])
        .collect();
    lines.sort_by(|a, b| b.y.total_cmp(&a.y));
    let mut ys = vec![band.ys[2], band.ys[1]];
    let mut previous: Option<f32> = None;
    for row in lines.chunk_by(|a, b| (a.y - b.y).abs() < em * 0.2) {
        let y = row[0].y;
        if row
            .iter()
            .any(|i| (i.font_size - em).abs() > em * 0.2 || (i.y - y).abs() > em * 0.2)
        {
            return None;
        }
        if previous.is_none_or(|prev| prev - y >= em * 1.6) {
            let hits = row
                .iter()
                .map(|i| xs.partition_point(|&x| x < i.x + i.width * 0.5))
                .collect::<HashSet<_>>();
            if hits.len() < 2 {
                return None;
            }
            if let Some(prev) = previous {
                ys.push((prev + y + em) * 0.5);
            }
        }
        previous = Some(y);
    }
    if ys.len() < 4 || ys.len() > 512 || ys.len() * (xs.len() - 1) > 4096 {
        return None;
    }
    ys.push(band.ys[0]);
    ys.reverse();
    Some(ys)
}

/// Adjacent count headings ("#Items #Units ...") sometimes arrive as
/// one text run. Use the *data* gutters only with at least two complete
/// numeric rows and a one-to-one match to these visibly marked headings.
/// Returns `(at, original, piece_count)` so the caller can revert the split
/// if the band fails table validation.
fn separate_count_headings(
    band: &HorizontalBand,
    items: &mut Vec<TextItem>,
) -> Option<(usize, TextItem, usize)> {
    if band.ys.len() < 3 {
        return None;
    }
    let mid = band.ys[band.ys.len() - 2];
    let top = band.ys[band.ys.len() - 1];
    let (at, head) = items.iter().enumerate().find(|(_, t)| {
        t.y > mid
            && t.y < top
            && t.x >= band.left - 1.
            && t.x + t.width <= band.right + 1.
            && t.text.trim_start().starts_with('#')
            && t.text.contains(" #")
    })?;
    let labels = head.text.split_whitespace().collect::<Vec<_>>();
    if !(2..=12).contains(&labels.len())
        || !labels.iter().all(|w| w.starts_with('#') && w.len() > 1)
    {
        return None;
    }
    let mut data: Vec<_> = items
        .iter()
        .filter(|t| {
            t.x + t.width * 0.5 >= head.x
                && t.x + t.width * 0.5 <= head.x + head.width
                && t.y > band.ys[0]
                && t.y < mid
        })
        .collect();
    data.sort_by(|a, b| a.y.total_cmp(&b.y));
    let mut columns = vec![(f32::INFINITY, f32::NEG_INFINITY); labels.len()];
    let mut rows = 0;
    for row in data.chunk_by_mut(|a, b| (a.y - b.y).abs() < 1.) {
        if row.len() != labels.len() {
            return None;
        }
        row.sort_by(|a, b| a.x.total_cmp(&b.x));
        for ((x0, x1), run) in columns.iter_mut().zip(row) {
            if !run.text.trim().starts_with(|c: char| c.is_ascii_digit()) {
                return None;
            }
            *x0 = x0.min(run.x);
            *x1 = x1.max(run.x + run.width);
        }
        rows += 1;
    }
    if rows < 2
        || columns
            .windows(2)
            .any(|w| w[1].0 - w[0].1 < head.font_size * 0.45)
    {
        return None;
    }
    let original = head.clone();
    let pieces: Vec<_> = labels
        .into_iter()
        .zip(columns)
        .map(|(label, (left, right))| {
            let mut t = original.clone();
            t.text = label.to_owned();
            t.x = left;
            t.width = right - left;
            t
        })
        .collect();
    let piece_count = pieces.len();
    items.splice(at..=at, pieces);
    Some((at, original, piece_count))
}

/// Booktabs often draws only the outer edges, a header rule and a
/// total rule. Subdivide a data band only when every column has ink on
/// every baseline and at least two of its values are numeric. Wrapped
/// labels and sparse rows stay with the more conservative reader.
fn aligned_data_rows(
    band: &HorizontalBand,
    xs: &[f32],
    inside: &[&TextItem],
    em: f32,
) -> Option<Vec<f32>> {
    if xs.len() < 4 || !(3.0..=72.).contains(&em) || band.ys.len() > 512 {
        return None;
    }
    let mut ys = vec![band.ys[0]];
    let mut runs = inside.to_vec();
    runs.sort_by(|a, b| a.y.total_cmp(&b.y));
    let mut runs = runs.as_slice();
    for w in band.ys.windows(2) {
        let end = runs.partition_point(|t| t.y < w[1]);
        let data = &runs[..end];
        if w[1] - w[0] >= 2. * em && w[1] < *band.ys.last()? {
            let mut start = 0;
            let mut prev = None;
            let mut extra = Vec::new();
            while start < data.len() {
                let y = data[start].y;
                let count = data[start..].partition_point(|t| t.y <= y + 0.2 * em);
                let mut seen = 0u32;
                let mut numeric = 0u32;
                for run in &data[start..start + count] {
                    let cell = xs.partition_point(|x| *x < run.x + run.width * 0.5);
                    if cell == 0 || cell >= xs.len() || (run.font_size - em).abs() > em * 0.2 {
                        return None;
                    }
                    let bit = 1u32 << (cell - 1);
                    seen |= bit;
                    let text = run.text.trim();
                    if text.bytes().any(|b| b.is_ascii_digit())
                        && text
                            .chars()
                            .all(|c| c.is_ascii_digit() || "−+-,.%".contains(c))
                    {
                        numeric |= bit;
                    }
                }
                if seen.count_ones() as usize != xs.len() - 1 || numeric.count_ones() < 2 {
                    return None;
                }
                if let Some(last) = prev {
                    if y - last < em * 0.98 {
                        return None;
                    }
                    extra.push((last + y + em) * 0.5);
                }
                prev = Some(y);
                start += count;
            }
            ys.extend(extra);
        }
        runs = &runs[end..];
        ys.push(w[1]);
        if ys.len() > 512 || (ys.len() - 1) * (xs.len() - 1) > 4096 {
            return None;
        }
    }
    (ys.len() > band.ys.len()).then_some(ys)
}

/// A separate numbered caption can be closer to both tables than a
/// normal data row. Only accept a caption within the width of the band.
fn between_tables(band: &HorizontalBand, pair: &[f32], items: &[TextItem]) -> bool {
    let mut row: Vec<_> = items
        .iter()
        .filter(|i| {
            i.y > pair[0]
                && i.y < pair[1]
                && i.x >= band.left - 2.
                && i.x + i.width <= band.right + 2.
        })
        .collect();
    if row.is_empty() || row.len() > 48 || row.iter().any(|r| (r.y - row[0].y).abs() > 1.) {
        return false;
    }
    row.sort_by(|a, b| a.x.total_cmp(&b.x));
    let printed = row
        .iter()
        .flat_map(|r| r.text.chars())
        .filter(|c| !c.is_whitespace())
        .take(11)
        .collect::<String>();
    printed
        .strip_prefix("Table")
        .and_then(|s| s.split_once(':'))
        .is_some_and(|(n, _)| {
            !n.is_empty() && n.len() <= 4 && n.bytes().all(|c| c.is_ascii_digit())
        })
}

/// Tables with the same width can give the rule detector a single band.
/// An outlying gap containing text beyond a table edge is not a tall row.
/// Keep both sets of rules; each must still independently qualify as a table.
fn split_bands(mut band: HorizontalBand, items: &[TextItem]) -> Vec<HorizontalBand> {
    if band.ys.len() < 6 || !band.verticals.is_empty() {
        return vec![band];
    }
    let mut heights = band.ys.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
    heights.sort_by(f32::total_cmp);
    let cutoff = (heights[heights.len() / 2] * 2.5).max(40.);
    let mut splits = Vec::new();
    let mut start = 0;
    for (i, pair) in band.ys.windows(2).enumerate() {
        if i + 1 - start >= 3
            && band.ys.len() - i > 3
            && (between_tables(&band, pair, items)
                || (pair[1] - pair[0] > cutoff
                    && items.iter().any(|t| {
                        t.y > pair[0]
                            && t.y < pair[1]
                            && (t.x < band.left - 3. || t.x + t.width > band.right + 3.)
                    })))
        {
            splits.push(HorizontalBand {
                left: band.left,
                right: band.right,
                ys: band.ys[start..=i].to_vec(),
                verticals: Vec::new(),
            });
            start = i + 1;
        }
    }
    if start > 0 {
        band.ys.drain(..start);
    }
    splits.push(band);
    splits
}

/// Subdivide tall booktabs data bands (horizontal rules at top/header/bottom,
/// whitespace-separated body rows) even when some cells are sparse or hold
/// non-numeric labels/parentheses/uncertainty notations (`±`, `N/A`, `(0.12)`).
fn booktabs_data_rows(
    band: &HorizontalBand,
    xs: &[f32],
    inside: &[&TextItem],
    em: f32,
) -> Option<Vec<f32>> {
    if !band.verticals.is_empty()
        || band.ys.len() < 3
        || xs.len() < 3
        || !(3.0..=72.0).contains(&em)
        || band.ys.len() > 512
    {
        return None;
    }
    // If >= 4 horizontal rules already divide the table into roughly uniform
    // row bands, each band is already an individual ruled row — do not split.
    if band.ys.len() >= 4 {
        let heights: Vec<f32> = band.ys.windows(2).map(|w| w[1] - w[0]).collect();
        let min_h = heights.iter().copied().fold(f32::INFINITY, f32::min);
        let max_h = heights.iter().copied().fold(0.0f32, f32::max);
        if max_h <= min_h * 1.4 {
            return None;
        }
    }
    let mut ys = vec![band.ys[0]];
    let mut runs = inside.to_vec();
    runs.sort_by(|a, b| a.y.total_cmp(&b.y));
    let mut runs = runs.as_slice();
    let header_mid = band.ys[band.ys.len() - 2];
    for w in band.ys.windows(2) {
        let end = runs.partition_point(|t| t.y < w[1]);
        let data = &runs[..end];
        let min_band_h = if band.ys.len() == 3 {
            1.9 * em
        } else {
            3.2 * em
        };
        if w[1] <= header_mid + 0.5 && w[1] - w[0] >= min_band_h && !data.is_empty() {
            // Group runs into baselines (bottom-up).
            let mut baselines: Vec<(f32, usize, bool)> = Vec::new();
            let mut start = 0;
            while start < data.len() {
                let y = data[start].y;
                let count = data[start..].partition_point(|t| t.y <= y + 0.28 * em);
                let mut cols = HashSet::new();
                let mut all_bold = true;
                for run in &data[start..start + count] {
                    if (run.font_size - em).abs() > em * 0.35 {
                        return None;
                    }
                    let col = xs.partition_point(|x| *x < run.x + run.width * 0.5);
                    if col == 0 || col >= xs.len() {
                        return None;
                    }
                    // Reject a prose run that clearly crosses into an adjacent column.
                    if run.x < xs[col - 1] - em * 0.5 || run.x + run.width > xs[col] + em * 0.8 {
                        return None;
                    }
                    all_bold &= run.is_bold;
                    cols.insert(col - 1);
                }
                baselines.push((y, cols.len(), all_bold));
                start += count;
            }
            let min_rows = if band.ys.len() == 3 { 2 } else { 3 };
            let multi_col = baselines.iter().filter(|(_, c, _)| *c >= 2).count();
            // Do not split a multi-line ruled cell whose top line is bold
            // headers/labels paired with non-bold values directly beneath it.
            let paired_bold_value = baselines.len() == 2 && baselines[1].2 && !baselines[0].2;
            if baselines.len() >= min_rows
                && !paired_bold_value
                && multi_col * 5 >= baselines.len() * 3
            {
                let mut gaps: Vec<f32> = baselines
                    .windows(2)
                    .map(|p| p[1].0 - p[0].0)
                    .filter(|&g| g >= em * 0.85)
                    .collect();
                if gaps.is_empty() {
                    runs = &runs[end..];
                    ys.push(w[1]);
                    continue;
                }
                gaps.sort_by(f32::total_cmp);
                let med_gap = gaps[gaps.len() / 2];
                let mut extra = Vec::new();
                // Walk bottom-up: between consecutive baselines (lower=p[0], upper=p[1]),
                // a 1-column line is only valid as a tight wrapped continuation below a
                // multi-column row; a 1-column line after a large gap is ambiguous.
                if baselines.last().is_some_and(|(_, c, _)| *c < 2) {
                    return None;
                }
                for pair in baselines.windows(2) {
                    let (y_lo, cols_lo, _) = pair[0];
                    let (y_hi, cols_hi, _) = pair[1];
                    let dy = y_hi - y_lo;
                    if dy < em * 0.90 {
                        return None;
                    }
                    if cols_lo == 1 {
                        if cols_hi >= 2 && dy <= med_gap * 1.15 {
                            continue;
                        }
                        return None;
                    }
                    extra.push((y_lo + y_hi + em * 0.6) * 0.5);
                }
                ys.extend(extra);
            }
        }
        runs = &runs[end..];
        ys.push(w[1]);
        if ys.len() > 512 || (ys.len() - 1) * (xs.len() - 1) > 4096 {
            return None;
        }
    }
    (ys.len() > band.ys.len()).then_some(ys)
}

/// Resolve a 2-rule bounded table (top + bottom horizontal rules only, such as
/// a blank-column fill-in worksheet or a top/bottom-ruled academic table).
fn resolve_two_rule_band(band: &HorizontalBand, items: &[TextItem]) -> Option<Grid> {
    if band.ys.len() != 2 {
        return None;
    }
    let bottom = band.ys[0];
    let top = band.ys[1];
    let mut inside = Vec::new();
    let mut font_sizes = Vec::new();
    for item in items {
        let cx = item.x + item.width / 2.;
        let cy = item.y + item.height / 2.;
        if cx < band.left - 2. || cx > band.right + 2. || cy < bottom - 2. || cy > top + 2. {
            if item.y >= bottom
                && item.y <= top
                && item.x < band.right
                && item.x + item.width > band.left
            {
                return None;
            }
            continue;
        }
        if item.y < bottom - 2.0 || item.y + item.height > top + 2.5 {
            return None;
        }
        font_sizes.push(item.font_size);
        inside.push(item);
    }
    if inside.len() < 4 {
        return None;
    }
    font_sizes.sort_by(f32::total_cmp);
    let median_fs = font_sizes[font_sizes.len() / 2];
    if !(3.0..=24.0).contains(&median_fs) {
        return None;
    }
    // Group items into top-down lines by baseline.
    let mut sorted = inside.clone();
    sorted.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
    let mut rows: Vec<(f32, Vec<&TextItem>)> = Vec::new();
    for item in sorted {
        if let Some((y, row)) = rows.last_mut()
            && (*y - item.y).abs() <= median_fs * 0.35
        {
            row.push(item);
        } else {
            rows.push((item.y, vec![item]));
        }
    }
    if rows.len() < 3 || rows.len() > 128 {
        return None;
    }
    // Verify roughly uniform tabular font size (no embedded display headings).
    if inside
        .iter()
        .any(|i| (i.font_size - median_fs).abs() > median_fs * 0.35)
    {
        return None;
    }
    let item_right = |item: &TextItem| {
        let trimmed = item.text.trim_end();
        let ratio = if !item.text.is_empty() && trimmed.len() < item.text.len() {
            trimmed.chars().count() as f32 / item.text.chars().count().max(1) as f32
        } else {
            1.0
        };
        item.x + item.width * ratio
    };
    let min_gap = (median_fs * 0.55).max(3.5);
    // Try multi-row X clustering first (standard 2-rule multi-column tables).
    let mut intervals: Vec<(f32, f32)> = inside
        .iter()
        .map(|i| (i.x.max(band.left), item_right(i).min(band.right).max(i.x)))
        .collect();
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut clusters: Vec<(f32, f32, usize)> = Vec::new();
    for (x0, x1) in intervals {
        if let Some(last) = clusters.last_mut()
            && x0 <= last.1 + min_gap
        {
            last.1 = last.1.max(x1);
            last.2 += 1;
        } else {
            clusters.push((x0, x1, 1));
        }
    }
    let xs = if clusters.len() >= 2 && clusters.iter().filter(|c| c.2 >= 2).count() >= 2 {
        let mut borders = vec![band.left];
        for pair in clusters.windows(2) {
            borders.push((pair[0].1 + pair[1].0) * 0.5);
        }
        borders.push(band.right);
        borders
    } else {
        // Check for a blank-column fill-in worksheet table: header row splits
        // cleanly into >= 2 columns and every body row holds a short left-column
        // label strictly left of column 2 (leaving column 2+ blank for fill-in).
        let header_row = &rows[0].1;
        let mut h_items = header_row.clone();
        h_items.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut h_cols: Vec<(f32, f32)> = Vec::new();
        for item in h_items {
            let x0 = item.x.max(band.left);
            let x1 = item_right(item).min(band.right).max(x0);
            if let Some(last) = h_cols.last_mut()
                && x0 <= last.1 + min_gap
            {
                last.1 = last.1.max(x1);
            } else {
                h_cols.push((x0, x1));
            }
        }
        if h_cols.len() < 2 {
            return None;
        }
        let col2_left = h_cols[1].0;
        let body_fits_col1 = rows[1..].iter().all(|(_, row)| {
            let words: usize = row.iter().map(|i| i.text.split_whitespace().count()).sum();
            words <= 5
                && row
                    .iter()
                    .all(|i| item_right(i) <= col2_left - median_fs * 0.35)
        });
        if !body_fits_col1 {
            return None;
        }
        let mut borders = vec![band.left];
        for pair in h_cols.windows(2) {
            borders.push((pair[0].1 + pair[1].0) * 0.5);
        }
        borders.push(band.right);
        borders
    };
    if !(3..=33).contains(&xs.len()) || xs.windows(2).any(|w| w[1] - w[0] < 4.0) {
        return None;
    }
    // Build ascending `ys` splitting cleanly between consecutive row baselines.
    let mut ys = vec![top];
    for pair in rows.windows(2) {
        let dy = pair[0].0 - pair[1].0;
        if dy < median_fs * 0.90 {
            return None;
        }
        ys.push((pair[0].0 + pair[1].0 + median_fs * 0.6) * 0.5);
    }
    ys.push(bottom);
    ys.reverse();
    if ys.windows(2).any(|w| w[1] - w[0] < 4.0) || (xs.len() - 1) * (ys.len() - 1) > 4096 {
        return None;
    }
    Some(Grid {
        xs,
        ys,
        group_xs: Vec::new(),
    })
}

#[cfg(test)]
fn resolve_horizontal_band(band: &HorizontalBand, items: &[TextItem]) -> Option<Grid> {
    resolve_horizontal_band_in_frame(band, items, f32::INFINITY)
}

/// Infer column borders for a horizontal-ruled table band (`ys` given by
/// matching horizontal rules, optional internal `verticals`) by projecting
/// text items in each horizontal span between known vertical dividers onto
/// the X axis and splitting on clean vertical whitespace gutters.
fn resolve_horizontal_band_in_frame(
    band: &HorizontalBand,
    items: &[TextItem],
    frame_width: f32,
) -> Option<Grid> {
    if band.ys.len() == 2 {
        return resolve_two_rule_band(band, items);
    }
    resolve_band(band, items, true, frame_width)
        .or_else(|| resolve_band(band, items, false, frame_width))
}

fn resolve_band(
    band: &HorizontalBand,
    items: &[TextItem],
    compact: bool,
    frame_width: f32,
) -> Option<Grid> {
    let rows = band.ys.len().checked_sub(1)?;
    if rows < 2 {
        return None;
    }
    let bottom = band.ys[0];
    let top = band.ys[rows];
    let mut inside = Vec::new();
    let mut row_hits = HashSet::new();
    let mut font_sizes = Vec::new();
    for item in items {
        let cx = item.x + item.width / 2.;
        let cy = item.y + item.height / 2.;
        if cx < band.left - 2. || cx > band.right + 2. || cy < bottom - 2. || cy > top + 2. {
            // Outside text sharing Y and overlapping horizontally makes the band ambiguous.
            if item.y >= bottom
                && item.y <= top
                && item.x < band.right
                && item.x + item.width > band.left
            {
                return None;
            }
            continue;
        }
        let row = band.ys.windows(2).position(|w| cy >= w[0] && cy <= w[1])?;
        if item.y < band.ys[row] - 2.0 || item.y + item.height > band.ys[row + 1] + 2.5 {
            return None;
        }
        row_hits.insert(row);
        font_sizes.push(item.font_size);
        inside.push(item);
    }
    if inside.len() < 2 || row_hits.len() < 2 {
        return None;
    }
    font_sizes.sort_by(f32::total_cmp);
    let median_fs = font_sizes[font_sizes.len() / 2];
    let min_gap = (median_fs * if compact { 0.32 } else { 0.45 }).clamp(2.5, 6.0);

    let mut known = Vec::with_capacity(band.verticals.len() + 2);
    known.push(band.left);
    known.extend_from_slice(&band.verticals);
    known.push(band.right);

    let cluster_span = |subset: &[&TextItem], lo: f32, hi: f32| -> Vec<(f32, f32, usize)> {
        let mut intervals: Vec<(f32, f32)> = subset
            .iter()
            .filter(|item| {
                let cx = item.x + item.width / 2.;
                cx >= lo && cx <= hi
            })
            .map(|item| {
                // Trim trailing whitespace width estimate so a trailing space
                // doesn't bridge a clean column gutter.
                let trimmed = item.text.trim_end();
                let ratio = if !item.text.is_empty() && trimmed.len() < item.text.len() {
                    trimmed.chars().count() as f32 / item.text.chars().count().max(1) as f32
                } else {
                    1.0
                };
                let mut right = item.x + item.width * ratio;
                // An average glyph can be wider than a word space. A single
                // space before a change of typeface must not create a gutter
                // between runs whose printed extents actually touch.
                if !trimmed.is_empty() && &item.text[trimmed.len()..] == " " {
                    right = right.max(item.x + item.width - min_gap);
                }
                (item.x.max(lo), right.min(hi).max(item.x.max(lo)))
            })
            .collect();
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut clusters: Vec<(f32, f32, usize)> = Vec::new();
        for (x0, x1) in intervals {
            if let Some(last) = clusters.last_mut()
                && x0 <= last.1 + min_gap
            {
                last.1 = last.1.max(x1);
                last.2 += 1;
            } else {
                clusters.push((x0, x1, 1));
            }
        }
        clusters
    };

    let mut xs = vec![band.left];
    let mut used_body_only = false;
    let body_top = band.ys[band.ys.len() - 2];
    let body_items: Vec<&TextItem> = inside
        .iter()
        .copied()
        .filter(|i| i.y + i.height / 2. < body_top)
        .collect();
    for span in known.windows(2) {
        let (lo, hi) = (span[0], span[1]);
        let mut clusters = cluster_span(&inside, lo, hi);
        if (clusters.len() < 2 || clusters.iter().filter(|c| c.2 >= 2).count() < 2)
            && !body_items.is_empty()
        {
            let body_clusters = cluster_span(&body_items, lo, hi);
            if body_clusters.len() >= 2 && body_clusters.iter().filter(|c| c.2 >= 2).count() >= 2 {
                // Verify header items do not cross the body column borders
                // unless this is a valid multi-column group header.
                clusters = body_clusters;
                used_body_only = true;
            }
        }
        if clusters.len() >= 2 && clusters.iter().filter(|c| c.2 >= 2).count() >= 2 {
            // Short labels leave a large apparent gap before a prose
            // column. If every left edge fits an equal-width grid and
            // no text crosses a boundary, use the actual column measure
            // when deciding whether wrapped lines belong together.
            let step = (hi - lo) / clusters.len() as f32;
            let pad = clusters[0].0 - lo;
            let regular = pad <= median_fs
                && clusters.iter().enumerate().all(|(k, c)| {
                    let left = lo + step * k as f32;
                    (c.0 - left - pad).abs() <= 1.5 && c.1 <= left + step + 1.
                });
            for (k, pair) in clusters.windows(2).enumerate() {
                xs.push(if regular {
                    lo + step * (k + 1) as f32
                } else {
                    (pair[0].1 + pair[1].0) / 2.0
                });
            }
        }
        xs.push(hi);
    }
    // 1-column horizontal-ruled tables (such as boxed competency frameworks
    // with >= 4 horizontal rules, or narrow 3-rule booktabs single-column
    // tables with a short header): require strict geometric validation so
    // full-width decorative rules around ordinary paragraphs never match.
    if xs.len() == 2 {
        if compact {
            return None;
        }
        let width = band.right - band.left;
        let max_row_h = band
            .ys
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(0.0f32, f32::max);
        let multi_row_box = band.ys.len() >= 4 && max_row_h <= 80.0 && row_hits.len() >= 3;
        let header_words: usize = inside
            .iter()
            .filter(|i| i.y + i.height / 2. > body_top)
            .map(|i| i.text.split_whitespace().count())
            .sum();
        let narrow_booktabs_1col = band.ys.len() == 3
            && frame_width.is_finite()
            && width <= frame_width * 0.72
            && (1..=8).contains(&header_words)
            && !body_items.is_empty();
        if !multi_row_box && !narrow_booktabs_1col {
            return None;
        }
        return Some(Grid {
            xs,
            ys: band.ys.clone(),
            group_xs: Vec::new(),
        });
    }
    if !(3..=33).contains(&xs.len())
        || inside.len() < 4
        || (xs.len() - 1) * rows > 4096
        || xs.windows(2).any(|w| w[1] - w[0] < 4.0)
    {
        return None;
    }
    let body = aligned_data_rows(band, &xs, &inside, median_fs);
    let ys = if compact {
        body?
    } else {
        body.or_else(|| split_body_rows(band, &xs, &inside, median_fs))
            .or_else(|| booktabs_data_rows(band, &xs, &inside, median_fs))
            .unwrap_or_else(|| band.ys.clone())
    };
    let group_xs = if used_body_only {
        vec![band.left, band.right]
    } else {
        Vec::new()
    };
    Some(Grid { xs, ys, group_xs })
}

fn table(
    grid: &Grid,
    items: &mut Vec<TextItem>,
    vocab: &Vocab,
    relaxed_overhang: bool,
) -> Option<Table> {
    let rows = grid.ys.len() - 1;
    let columns = grid.xs.len() - 1;
    let left = grid.xs[0];
    let right = grid.xs[columns];
    let bottom = grid.ys[0];
    let top = grid.ys[rows];
    let trimmed_right = |item: &TextItem| {
        let trimmed = item.text.trim_end();
        let ratio = if !item.text.is_empty() && trimmed.len() < item.text.len() {
            trimmed.chars().count() as f32 / item.text.chars().count().max(1) as f32
        } else {
            1.0
        };
        item.x + item.width * ratio
    };
    let inside = |item: &TextItem| {
        let cx = item.x + item.width / 2.;
        let cy = item.y + item.height / 2.;
        if relaxed_overhang {
            cy >= bottom - 1.5
                && cy <= top + 2.
                && item.x >= left - 2.
                && cx >= left - 1.
                && cx <= right + 1.
                && item.x + item.width <= right + item.font_size * 1.1
        } else {
            item.y >= bottom - 1.0
                && item.y + item.height <= top + 2.
                && item.x >= left - 1.5
                && trimmed_right(item) <= right + 2.5
        }
    };
    let mut cells: Vec<Vec<TextItem>> = (0..rows * columns).map(|_| Vec::new()).collect();
    let mut selected = Vec::new();
    let mut had_overhang = relaxed_overhang;
    for (index, item) in items.iter().enumerate() {
        if !inside(item) {
            continue;
        }
        let item_right = trimmed_right(item);
        let (x, y) = if relaxed_overhang {
            (
                (item.x + item.width / 2.).clamp(left, right),
                (item.y + item.height / 2.).clamp(bottom, top),
            )
        } else {
            ((item.x + item_right) / 2., item.y + item.height / 2.)
        };
        let row = grid.ys.windows(2).position(|w| y >= w[0] && y <= w[1])?;
        let group = row + 1 == rows && !grid.group_xs.is_empty();
        let borders = if group { &grid.group_xs } else { &grid.xs };
        let slot = borders.windows(2).position(|w| x >= w[0] && x <= w[1])?;
        let column = if group {
            grid.xs.iter().position(|&edge| edge == borders[slot])?
        } else {
            slot
        };
        // A spanning run is evidence against a rectangular cell partition;
        // allow slight right-edge overhang (condensed font width estimates or
        // trailing whitespace) when it doesn't cross into the next column's text.
        let right_tol = if relaxed_overhang {
            (item.font_size * 1.1).max(2.0)
        } else {
            (item.font_size * 0.75).max(2.0)
        };
        if item_right > borders[slot + 1] + 1.0 {
            had_overhang = true;
        }
        if item.x < borders[slot] - 1.5
            || item_right > borders[slot + 1] + right_tol
            || item.y < grid.ys[row] - 2.0
            || item.y + item.height > grid.ys[row + 1] + 2.5
        {
            return None;
        }
        cells[(rows - row - 1) * columns + column].push(item.clone());
        selected.push(index);
    }
    let populated_rows = (0..rows)
        .filter(|&row| {
            cells[row * columns..(row + 1) * columns]
                .iter()
                .any(|c| !c.is_empty())
        })
        .count();
    let populated_cells = cells.iter().filter(|c| !c.is_empty()).count();
    if rows == 1 {
        // 1-row multi-column ruled summary box: require >= 2 columns with at
        // least 2 populated cells.
        if columns < 2 || populated_cells < 2 {
            return None;
        }
    } else if columns == 1 {
        // 1-column multi-row boxed table: require >= 2 populated rows.
        if populated_rows < 2 {
            return None;
        }
    } else if selected.len() < 3 || populated_rows < 2 {
        return None;
    }
    if had_overhang {
        // Ensure no slightly-overhanging item actually overlaps text in the
        // next column of the same row.
        for row in 0..rows {
            for col in 0..columns.saturating_sub(1) {
                let left_max = cells[row * columns + col]
                    .iter()
                    .map(&trimmed_right)
                    .fold(f32::NEG_INFINITY, f32::max);
                let right_min = cells[row * columns + col + 1]
                    .iter()
                    .map(|i| i.x)
                    .fold(f32::INFINITY, f32::min);
                if left_max > right_min + 1.0 {
                    return None;
                }
            }
        }
    }
    // Text straddling a border must not silently remain outside the table.
    if items
        .iter()
        .any(|i| i.y >= bottom && i.y <= top && i.x < right && i.x + i.width > left && !inside(i))
    {
        return None;
    }
    let padding = cell_padding(&grid.xs, &grid.group_xs, &cells);
    // Each row's cells, and whether its text is bold throughout.
    let mut rendered: Vec<(Vec<String>, bool)> = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut values = Vec::with_capacity(columns);
        let mut bold = true;
        for column in 0..columns {
            let cell = lines(std::mem::take(&mut cells[row * columns + column]));
            let (col_left, col_right) = cell_bounds(&grid.xs, &grid.group_xs, row, column);
            let measure = col_right - col_left - 2. * padding;
            let (mut value, cell_bold) = ruled_cell(&cell, measure, vocab);
            if row == 0
                && cell_bold
                && cell.len() == 2
                && cell.iter().all(|l| {
                    l.items.len() == 1 && l.items[0].text.trim().chars().all(char::is_alphabetic)
                })
            {
                if cell.iter().all(|l| l.items[0].is_italic) && value.contains("***<br>***") {
                    value = value.replace("***<br>***", " ");
                } else if cell.iter().all(|l| !l.items[0].is_italic) && value.contains("**<br>**") {
                    value = value.replace("**<br>**", " ");
                }
            }
            bold &= cell_bold;
            values.push(value);
        }
        rendered.push((values, bold));
    }
    if !grid.group_xs.is_empty() {
        // GFM has a single header row. Retain both levels for each
        // child field, including fields in the middle of a merged group.
        let (groups, _) = rendered.remove(0);
        let headers = &mut rendered.first_mut()?.0;
        let mut labelled = false;
        for pair in grid.group_xs.windows(2) {
            let start = grid.xs.iter().position(|&x| x == pair[0])?;
            let end = grid.xs.iter().position(|&x| x == pair[1])?;
            let parent = &groups[start];
            if end - start > 1 && headers[start..end].iter().any(String::is_empty) {
                return None;
            }
            for field in &mut headers[start..end] {
                if !parent.is_empty() {
                    labelled = true;
                    if field.is_empty() {
                        field.clone_from(parent)
                    } else {
                        *field = format!("{parent} · {field}");
                    }
                }
            }
        }
        if !labelled {
            return None;
        }
    }
    // An empty header row heads nothing: the first row with text is the
    // header. Two rows hold text, so one follows it.
    let first = rendered
        .iter()
        .position(|(values, _)| values.iter().any(|v| !v.is_empty()))?;
    let rendered = &rendered[first..];
    // For horizontal-ruled tables whose first row already carries paired
    // label+value data (like survey response grids where every row has its
    // own option labels and percentages), emit an empty header row so the
    // first data row isn't falsely styled as column headers for the rest.
    let headerless = relaxed_overhang
        && !rendered[0].1
        && rendered.len() >= 2
        && rendered[0]
            .0
            .iter()
            .filter(|v| v.contains("<br>") && v.chars().any(|c| c.is_ascii_digit()))
            .count()
            >= 2;
    let mut markdown = String::new();
    if headerless {
        markdown.push('|');
        markdown.push_str(&"|".repeat(columns));
        markdown.push('\n');
        markdown.push('|');
        markdown.push_str(&"---|".repeat(columns));
        markdown.push('\n');
        for (values, _) in rendered {
            markdown.push('|');
            for value in values {
                markdown.push_str(value);
                markdown.push('|');
            }
            markdown.push('\n');
        }
    } else {
        for (index, (values, _)) in rendered.iter().enumerate() {
            markdown.push('|');
            for value in values {
                markdown.push_str(value);
                markdown.push('|');
            }
            markdown.push('\n');
            if index == 0 {
                markdown.push('|');
                markdown.push_str(&"---|".repeat(columns));
                markdown.push('\n');
            }
        }
    }
    let header_styled =
        !headerless && rendered[0].1 && rendered.get(1).is_some_and(|(_, bold)| !bold);
    let heading_row = rows - first - usize::from(!grid.group_xs.is_empty());
    let first_row_height = grid.ys[heading_row] - grid.ys[heading_row - 1];
    let mut index = 0;
    let selected = selected.into_iter().collect::<HashSet<_>>();
    items.retain(|_| {
        let keep = !selected.contains(&index);
        index += 1;
        keep
    });
    Some(Table {
        top,
        bottom,
        markdown: markdown.trim_end().into(),
        xs: grid.xs.clone(),
        header: rendered[0].0.clone(),
        header_styled,
        first_row_height,
    })
}

fn markdown_cell(runs: &[Run]) -> String {
    markdown(runs).replace('|', "\\|")
}

fn cell_bounds(xs: &[f32], group_xs: &[f32], row: usize, column: usize) -> (f32, f32) {
    if row == 0
        && !group_xs.is_empty()
        && let Some(slot) = group_xs.windows(2).position(|w| w[0] == xs[column])
    {
        return (group_xs[slot], group_xs[slot + 1]);
    }
    (xs[column], xs[column + 1])
}

/// The padding of a ruled table's cells: the narrowest gap any of its text
/// leaves to a border of its cell (`cells` in rows of `xs.len() - 1`, using
/// `group_xs` spans for merged top-row group headers). A cell's text is set
/// left, right or centred between equal paddings, so the closest edge of some
/// run shows it; text touching a border (none) makes it zero, which only keeps
/// line breaks.
fn cell_padding(xs: &[f32], group_xs: &[f32], cells: &[Vec<TextItem>]) -> f32 {
    let columns = xs.len() - 1;
    cells
        .iter()
        .enumerate()
        .flat_map(|(index, cell)| {
            let (left, right) = cell_bounds(xs, group_xs, index / columns, index % columns);
            cell.iter()
                .map(move |item| (item.x - left).min(right - (item.x + item.width)))
        })
        .fold(f32::INFINITY, f32::min)
        .clamp(0., f32::MAX)
}

/// Fixed-width normalized paths may wrap after a complete selector.
/// A new root starts a new result. Do not apply this to JSON arrays or
/// arbitrary multi-line code; require every line to fit the grammar.
fn path_cell(lines: &[Line]) -> Option<String> {
    if lines.len() >= 2
        && lines.iter().all(|l| {
            let [t] = l.items.as_slice() else {
                return false;
            };
            let v = t.text.trim();
            Style::from(t).code
                && matches!(t.item_type, ItemType::Text)
                && v.starts_with("$.")
                && v.len() > 2
                && !v.contains(['|', '\u{60}', '\\'])
                && v.matches('[').count() == v.matches(']').count()
        })
    {
        return Some(
            lines
                .iter()
                .map(|l| format!("\u{60}{}\u{60}", l.items[0].text.trim()))
                .collect::<Vec<_>>()
                .join("<br>"),
        );
    }
    if lines.len() < 2 || !lines[0].items.first()?.text.trim().starts_with("$[") {
        return None;
    }
    let mut labels = Vec::<String>::new();
    for line in lines {
        if line.items.len() != 1 {
            return None;
        }
        let item = &line.items[0];
        if !Style::from(item).code || !matches!(item.item_type, ItemType::Text) {
            return None;
        }
        let text = item.text.trim();
        if text.contains(['|', '\u{60}', '\\']) {
            return None;
        }
        let mut selectors = text;
        if let Some(rest) = text.strip_prefix('$') {
            labels.push(String::new());
            selectors = rest;
        } else if labels.is_empty() || item.x + 1. < lines[0].items[0].x {
            return None;
        }
        if selectors.is_empty() {
            return None;
        }
        while !selectors.is_empty() {
            let (value, rest) = selectors.strip_prefix('[')?.split_once(']')?;
            if !value
                .strip_prefix('\'')
                .and_then(|v| v.strip_suffix('\''))
                .is_some_and(|name| !name.contains('\''))
                && (value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()))
            {
                return None;
            }
            selectors = rest;
        }
        labels.last_mut()?.push_str(text);
    }
    Some(
        labels
            .into_iter()
            .map(|s| format!("\u{60}{s}\u{60}"))
            .collect::<Vec<_>>()
            .join("<br>"),
    )
}

/// A ruled cell's Markdown, and whether its text is bold throughout: lines
/// the cell's width wrapped (see [`wraps_in_cell`]) rejoined as one, each
/// other line break a `<br>`.
fn ruled_cell(lines: &[Line], measure: f32, vocab: &Vocab) -> (String, bool) {
    let mut bold = true;
    if let Some(paths) = path_cell(lines) {
        return (paths, false);
    }
    let mut parts: Vec<Vec<Run>> = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let mut line_runs = runs(line);
        // Mixed-script cells can switch fonts just for a pair of
        // parentheses. Emphasising those alone breaks Markdown flanking.
        if line_runs
            .iter()
            .any(|r| !r.style.bold && !r.style.italic && r.text.chars().any(char::is_alphanumeric))
        {
            for run in &mut line_runs {
                if matches!(run.text.trim(), "(" | ")" | "[" | "]") {
                    run.style.bold = false;
                    run.style.italic = false;
                }
            }
        }
        bold &= line_runs.iter().all(|run| run.style.bold);
        match parts.last_mut() {
            Some(part) if wraps_in_cell(&lines[index - 1], line, measure, lines.len() == 2) => {
                append_wrapped_with_vocab(part, line_runs, vocab, true);
            }
            _ => parts.push(line_runs),
        }
    }
    let value = parts
        .iter()
        .map(|runs| markdown_cell(runs))
        .collect::<Vec<_>>()
        .join("<br>");
    (value, bold)
}

/// Whether line `below` of a ruled cell continues line `above`, which the
/// cell's width `measure` (between its paddings) wrapped: the first word of
/// `below` would not have fit after `above` (two characters of CJK text,
/// which breaks between any two but keeps a closing mark with the one before
/// it), at the size of `above`, at most [`NEW_BLOCK`] lines below it. A line
/// that ends early is a line break of the cell's own, as is one followed by a
/// list item or a numbered line, which starts a line where it falls.
fn wraps_in_cell(above: &Line, below: &Line, measure: f32, two_lines: bool) -> bool {
    let (Some(start), Some(first)) = (above.items.first(), below.items.first()) else {
        return false;
    };
    let end = above
        .items
        .iter()
        .map(|i| i.x + i.width)
        .fold(f32::NEG_INFINITY, f32::max);
    let text = first.text.trim_start();
    let gap = above.y - below.y;
    if (below.size - above.size).abs() > above.size * 0.1
        || gap <= 0.
        || gap > above.size.max(below.size) * NEW_BLOCK
        || list_prefix(text).is_some()
        || number_prefix(text).is_some()
    {
        return false;
    }
    let chars = text.chars().count().max(1);
    let cjk = text.starts_with(cjk_text);
    let word = if cjk {
        2.min(chars)
    } else {
        text.split_whitespace()
            .next()
            .map_or(0, |w| w.chars().count())
    };
    let space = if cjk { 0. } else { below.size * 0.25 };
    let word_width = first.width * word as f32 / chars as f32;
    // A proportional run's average advance only estimates the width of
    // the first word. Allow one narrow character at an otherwise full
    // line ending in a word, followed by ordinary lowercase prose. Keep
    // the exact test for stacked lists and longer cells.
    let allowance = if two_lines
        && word >= 4
        && chars > word
        && text.starts_with(char::is_lowercase)
        && above
            .items
            .last()
            .is_some_and(|i| i.text.trim_end().ends_with(char::is_alphabetic))
        && first.fixed_pitch != Some(true)
    {
        below.size * 0.25
    } else {
        0.
    };
    end - start.x + space + word_width > measure - allowance
}

/// Short lowercase conjunctions/prepositions that follow a suspended hyphen
/// (`short- and long-term`, `mid- to long-term`, `klein- und mittelgroßen`).
fn is_suspended_conjunction(word: &str) -> bool {
    matches!(
        word,
        "and" | "or" | "to" | "nor" | "und" | "oder" | "et" | "ou" | "y" | "o" | "e"
    )
}

#[cfg(test)]
fn append_wrapped(output: &mut Vec<Run>, source: Vec<Run>) {
    append_wrapped_with_vocab(output, source, &Vocab::default(), true);
}

/// Appends the runs of a wrapped continuation line to `output`, using the
/// document's vocabulary (`vocab`) to rejoin words broken across lines at a
/// soft hyphen (`transla-` `tion` -> `translation`, `us-` `ing` -> `using`),
/// joining attested or cell-wrapped compounds (`high-` `level` -> `high-level`,
/// `extra-` `ordinary` -> `extra-ordinary`, `10-` `12` -> `10-12`) without a
/// stray space, and keeping the space after suspended hyphens (`short- and`),
/// spaced dashes (`Monday - Friday`), or unattested prose breaks when
/// `join_unknown` is false.
fn append_wrapped_with_vocab(
    output: &mut Vec<Run>,
    source: Vec<Run>,
    vocab: &Vocab,
    join_unknown: bool,
) {
    let (Some(last), Some(first)) = (output.last(), source.first()) else {
        append_runs(output, source);
        return;
    };
    let last_trimmed = last.text.trim_end();
    if !last.style.code
        && !first.style.code
        && last.link.is_none()
        && first.link.is_none()
        && let Some((at, end, link)) = links::wrapped_address(last_trimmed, &first.text)
    {
        let style = last.style;
        let mut remaining = source.into_iter();
        let mut next = remaining.next().expect("a wrapped line has a first run");
        next.text.drain(..end);
        let last = output.last_mut().expect("a preceding line exists");
        last.text.truncate(at);
        if last.text.is_empty() {
            output.pop();
        }
        output.push(Run {
            text: link.to_string(),
            style,
            link: Some(link),
        });
        if !next.text.is_empty() {
            if next.text.trim().is_empty() {
                if let Some(url_run) = output.last_mut() {
                    url_run.text.push(' ');
                }
            } else {
                output.push(next);
            }
        }
        output.extend(remaining);
        return;
    }
    let Some(hyphen) = last_trimmed
        .chars()
        .last()
        .filter(|&c| matches!(c, '-' | '\u{2010}'))
    else {
        append_runs(output, source);
        return;
    };
    let before_hyphen = &last_trimmed[..last_trimmed.len() - hyphen.len_utf8()];
    let prefix: &str = before_hyphen
        .rsplit(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("");
    let next_trimmed = first.text.trim_start();
    let suffix: &str = next_trimmed
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("");
    if prefix.is_empty() || suffix.is_empty() || is_suspended_conjunction(suffix) {
        append_runs(output, source);
        return;
    }
    let alpha_pair = prefix.chars().all(char::is_alphabetic)
        && suffix.chars().all(char::is_alphabetic)
        && prefix.chars().count() >= 2
        && suffix.chars().count() >= 2
        && prefix.chars().count() + suffix.chars().count() <= 40;
    let prefix_lc = prefix.to_lowercase();
    let suffix_lc = suffix.to_lowercase();
    let joined = format!("{prefix_lc}{suffix_lc}");
    let hyphened = format!("{prefix_lc}-{suffix_lc}");
    // Preserve the spelling of identifiers. Rejoin a wrapped acronym
    // only if its exact capitalized form also occurs intact in prose.
    let capitalized = || {
        !first.style.code
            && !last.style.code
            && first.link.is_none()
            && last.link.is_none()
            && prefix
                .bytes()
                .chain(suffix.bytes())
                .all(|b| b.is_ascii_uppercase())
            && vocab.capitals.contains(&format!("{prefix}{suffix}"))
    };
    let drop_hyphen = alpha_pair
        && !vocab.hyphenated.contains(&hyphened)
        && (if suffix.starts_with(char::is_lowercase) {
            vocab.words.contains(&joined)
                || super::is_bound_dehyphen_pair(&prefix_lc, &suffix_lc)
                || super::is_stem_attested_dehyphen(&prefix_lc, &suffix_lc, &joined, &vocab.stems)
        } else {
            capitalized()
        });
    let keep_hyphen = !drop_hyphen
        && (join_unknown
            || !suffix.starts_with(char::is_lowercase)
            || (alpha_pair
                && (vocab.hyphenated.contains(&hyphened)
                    || (suffix.chars().count() >= 4
                        && vocab.words.contains(&prefix_lc)
                        && vocab.words.contains(&suffix_lc)))));
    if !drop_hyphen && !keep_hyphen {
        append_runs(output, source);
        return;
    }
    if let Some(last_mut) = output.last_mut() {
        let trimmed_len = last_mut.text.trim_end().len();
        last_mut.text.truncate(trimmed_len);
        if drop_hyphen {
            last_mut.text.pop();
        }
    }
    for (idx, mut run) in source.into_iter().enumerate() {
        if idx == 0 {
            let trimmed = run.text.trim_start();
            if trimmed.len() != run.text.len() {
                run.text = trimmed.to_owned();
            }
        }
        match output.last_mut() {
            Some(last) if last.joins(run.style, run.link.as_ref()) => last.text.push_str(&run.text),
            _ => output.push(run),
        }
    }
}

/// What `segment` makes of the lines between ruled tables.
struct Segment {
    markdown: String,
    /// Whether its first block is a table continuing the previous page's.
    continues: bool,
    /// The bottom and shape of a borderless table that is its last block.
    ending: Option<(f32, unruled::Shape)>,
}

/// Lines between ruled tables: borderless tables found among them, and the
/// paragraph flow around those.
fn segment(
    lines: &[Line],
    headings: &[f32],
    faces: &Faces,
    bullets: &Bullets,
    context: &Tables,
    continued: Option<&unruled::Shape>,
) -> Option<Segment> {
    if let Some((span, contents)) = contents::block(lines, &faces.outline) {
        let mut blocks = Vec::new();
        if span.start > 0 {
            blocks.push(flow(
                &lines[..span.start],
                headings,
                faces,
                bullets,
                context.vocab,
            )?);
        }
        blocks.push(contents);
        if span.end < lines.len() {
            blocks.push(flow(
                &lines[span.end..],
                headings,
                faces,
                bullets,
                context.vocab,
            )?);
        }
        return Some(Segment {
            markdown: blocks.join("\n\n"),
            continues: false,
            ending: None,
        });
    }
    let mut found = unruled::find(lines, *context.pitch, headings, continued, context.vocab);
    if !found.is_empty() && (context.tagged)() {
        found.clear();
    }
    let mut blocks = Vec::new();
    let mut start = 0;
    let mut ending = None;
    let mut continues = false;
    for table in found {
        if table.lines.start > start {
            blocks.push(flow(
                &lines[start..table.lines.start],
                headings,
                faces,
                bullets,
                context.vocab,
            )?);
        }
        continues |= table.continued && blocks.is_empty();
        blocks.push(table.markdown);
        start = table.lines.end;
        ending = Some((table.bottom, table.shape));
    }
    if start < lines.len() {
        blocks.push(flow(
            &lines[start..],
            headings,
            faces,
            bullets,
            context.vocab,
        )?);
        ending = None;
    }
    Some(Segment {
        markdown: blocks.join("\n\n"),
        continues,
        ending,
    })
}

/// A page's Markdown, whether it starts with a table continuing the
/// previous page's, and the bottom of a table ending it, with what a
/// continuation of that table keeps to.
struct Rendered {
    markdown: String,
    continues: bool,
    ending: Option<(f32, Ending)>,
}

/// Some printers overpaint an isolated "Page N" label, once as a
/// single run and once as two fragments. Do not discard a page
/// reference in a paragraph, a table, or a lone label without this
/// exact coverage and matching positions.
fn overprinted_folio(
    items: &[TextItem],
    frame: Frame,
    grids: &[Grid],
    bands: &[HorizontalBand],
) -> Option<[usize; 3]> {
    let low = items.iter().map(|i| i.y).reduce(f32::min)?;
    if low > frame.height * 0.12
        || items.len() <= 3
        || grids.iter().any(|g| g.ys[0] <= low)
        || bands.iter().any(|g| g.ys[0] <= low)
    {
        return None;
    }
    let line: Vec<_> = items
        .iter()
        .enumerate()
        .filter(|(_, i)| i.y - low < 1.)
        .collect();
    if line.len() != 3 {
        return None;
    }
    let (whole, run) = line
        .iter()
        .copied()
        .find(|(_, i)| i.text.trim().split_once(' ').is_some())?;
    let (prefix, number) = run.text.trim().split_once(' ')?;
    if !prefix.eq_ignore_ascii_case("page")
        || !(1..=4).contains(&number.len())
        || !number.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let (a, left) = line
        .iter()
        .copied()
        .find(|(_, i)| i.text.trim() == prefix)?;
    let (b, right) = line
        .iter()
        .copied()
        .find(|(_, i)| i.text.trim() == number)?;
    ((left.x - run.x).abs() < 0.5
        && (left.x + left.width - right.x).abs() < 0.5
        && (right.x + right.width - run.x - run.width).abs() < 0.5)
        .then_some([whole, a, b])
}

#[allow(clippy::too_many_arguments)]
fn render(
    mut items: Vec<TextItem>,
    faces: &Faces,
    frame: Frame,
    grids: Vec<Grid>,
    bands: Vec<HorizontalBand>,
    marks: &[Mark],
    baseline: &str,
    context: &mut Tables,
) -> Option<Rendered> {
    let headings = &faces.headings[..];
    // Link annotations carry a target, not page text: they mark the runs
    // they cover (see `links::apply`). Form-field values are page text whose
    // semantics this reconstruction does not know.
    if items.len() > MAX_PAGE_ITEMS
        || items
            .iter()
            .any(|i| matches!(i.item_type, ItemType::FormField))
    {
        return None;
    }
    let annotations = if context.figures.is_empty() {
        Vec::new()
    } else {
        items
            .iter()
            .filter(|i| !matches!(i.item_type, ItemType::Text))
            .cloned()
            .collect()
    };
    let links = links::LinkBox::collect(&items);
    items.retain(|i| matches!(i.item_type, ItemType::Text) && !i.text.trim().is_empty());
    // Text in a chart's box (a rotated axis title among it) or clipped outside
    // a chart Form's `/BBox` is carried by the chart's pixels, which
    // `render_figures` checks it fits.
    let in_figure = |i: &TextItem| {
        let (x, y) = (i.x + i.width / 2., i.y + i.height / 2.);
        [x, y].iter().all(|v| v.is_finite())
            && context.figures.iter().any(|f| {
                super::figures::matches_clipped(i, &f.clipped_text)
                    || (x >= f.bounds.x0 - 1.5
                        && x <= f.bounds.x1 + 1.5
                        && y >= f.bounds.y0 - 2.5
                        && y <= f.bounds.y1 + 2.5)
            })
    };
    let margin_stamps = vertical_margin_stamp_indices(&items, frame, context.figures);
    if items.is_empty()
        || items.iter().enumerate().any(|(idx, i)| {
            (!valid(i) && !in_figure(i) && !margin_stamps.contains(&idx))
                || i.x < -1.
                || i.y < -1.
                // A line may run past the right edge (its width is the
                // reader's estimate, and a producer need not wrap): it must
                // start on the page.
                || i.x > frame.width + 2.
                || i.y + i.height > frame.height + 2.
        })
    {
        return None;
    }
    let all_text = items.iter().map(|i| i.text.as_str()).collect::<String>();
    // Lines are assembled left to right here. Right-to-left text needs the
    // page reader's bidirectional ordering, which puts a line's runs in
    // reading order; a reading order is worth more than list or code
    // structure.
    if all_text.chars().any(is_right_to_left) && !inline_examples(&items, baseline) {
        return None;
    }
    let (mut all, mut read) = (character_counts(&all_text), character_counts(baseline));
    if all != read {
        overlapping_rows(baseline, &all, &mut read);
        if all != read && context.figures.is_empty() {
            repeated_power(&items, baseline, &all, &mut read);
        }
    }
    // The first reader may already have removed a marginal folio. Reconcile
    // that exact difference, never discard other unmatched glyphs.
    if all != read
        && !faces.side_folios.is_empty()
        && let Some(item) = items
            .iter()
            .find(|i| faces.side_folios.contains(&folio_id(i)))
    {
        let mut without = all.clone();
        for c in item.text.trim().chars() {
            if let Some(n) = without.get_mut(&c) {
                *n -= 1;
                if *n == 0 {
                    without.remove(&c);
                }
            }
        }
        if without == read {
            all = without;
        }
    }
    let mut dropped_indices: HashSet<usize> = margin_stamps.clone();
    if all != read {
        // First check if removing isolated page-edge folios/running furniture
        // accounts for the exact character difference with `baseline` (this also
        // strips page numbers on pages that hold vector charts whose ticks share
        // digits with the folio).
        if let Some(exact_edge) = stripped_edge_furniture_indices(
            &items,
            frame,
            &grids,
            &in_figure,
            &margin_stamps,
            &all,
            &read,
            None,
        ) {
            dropped_indices.extend(exact_edge);
        } else {
            // The page reader may miss labels a chart's pixels carry (it drops
            // some tick numbers), never text outside the charts.
            let outside = character_counts(
                &items
                    .iter()
                    .filter(|i| !in_figure(i))
                    .map(|i| i.text.as_str())
                    .collect::<String>(),
            );
            let count =
                |counts: &BTreeMap<char, usize>, c: &char| counts.get(c).copied().unwrap_or(0);
            let figures_reconciled = !context.figures.is_empty()
                && all.keys().chain(read.keys()).all(|c| {
                    count(&read, c) <= count(&all, c) && count(&read, c) >= count(&outside, c)
                });
            if !figures_reconciled {
                let edge_dropped = stripped_edge_furniture_indices(
                    &items,
                    frame,
                    &grids,
                    &in_figure,
                    &margin_stamps,
                    &all,
                    &read,
                    (!context.figures.is_empty()).then_some(&outside),
                )?;
                dropped_indices.extend(edge_dropped);
            }
        }
    }
    if let Some(repeated) = overprinted_folio(&items, frame, &grids, &bands) {
        dropped_indices.extend(repeated);
    }
    if !dropped_indices.is_empty() {
        let mut kept = Vec::with_capacity(items.len().saturating_sub(dropped_indices.len()));
        for (idx, item) in items.into_iter().enumerate() {
            if !dropped_indices.contains(&idx) {
                kept.push(item);
            }
        }
        items = kept;
    }
    // Only after reconciling all visible characters with the page reader.
    if !faces.side_folios.is_empty() {
        items.retain(|i| !faces.side_folios.contains(&folio_id(i)));
    }
    for i in &mut items {
        if i.text.as_bytes().contains(&0xef) && i.text.chars().any(is_compatibility_ideograph) {
            let mut plain = String::with_capacity(i.text.len());
            for c in i.text.chars() {
                if is_compatibility_ideograph(c) {
                    unicode_normalization::char::decompose_canonical(c, |u| plain.push(u));
                } else {
                    plain.push(c);
                }
            }
            i.text = plain;
        }
    }
    // A large icon (a symbol font's pointing hand before a section's title)
    // decorates the text beside it and is left out, as Python markitai
    // 1.3.0 drops a heading of glyphs only.
    items.retain(|item| !icon(item, faces.body));
    if items.is_empty() {
        return None;
    }
    if !context.figures.is_empty() {
        items.extend(annotations);
        return render_figures(items, faces, frame, grids, bands, marks, context);
    }
    emphasize_figure_labels(&mut items);
    let bullets = Bullets::new(&items, marks);
    // After the bullets, which are read from text items only.
    links::apply(&mut items, &links);
    let mut tables = Vec::new();
    // Adjacent numeric tables sometimes reach us as a single table
    // containing an empty column where the page gutter was.
    let paired = if grids.is_empty()
        && bands.is_empty()
        && baseline.contains("||")
        && let Some(pair) = paired_tables::grids(&items)
        && !(context.tagged)()
    {
        for grid in pair {
            tables.push(table(&grid, &mut items, context.vocab, false)?);
        }
        true
    } else {
        false
    };
    for grid in grids {
        let built = table(&grid, &mut items, context.vocab, false).or_else(|| {
            if grid.group_xs.is_empty() {
                return None;
            }
            let plain = Grid {
                xs: grid.group_xs,
                ys: grid.ys,
                group_xs: Vec::new(),
            };
            table(&plain, &mut items, context.vocab, false)
        });
        if let Some(table) = built {
            tables.push(table);
        }
    }
    for band in bands
        .into_iter()
        .flat_map(|b| split_bands(b, &items))
        .collect::<Vec<_>>()
    {
        let split = separate_count_headings(&band, &mut items);
        let built = resolve_horizontal_band_in_frame(&band, &items, frame.width).and_then(|grid| {
            if grid.xs.len() == 3
                && let Some(wide) = paired_tables::grouped(&band, &mut items)
            {
                Some(wide)
            } else {
                table(&grid, &mut items, context.vocab, true)
            }
        });
        if let Some(built_table) = built {
            tables.push(built_table);
        } else if let Some((at, original, piece_count)) = split {
            items.splice(at..at + piece_count, std::iter::once(original));
        }
    }
    tables.sort_by(|a, b| b.top.total_cmp(&a.top));
    if !paired && tables.windows(2).any(|t| t[0].bottom < t[1].top) {
        return None;
    }
    let all_lines = lines(items);
    let own_pitch = unruled::prose_pitch(&all_lines);
    let cover = tables
        .is_empty()
        .then(|| cover_regions(&all_lines, frame, faces.body))
        .flatten();
    let on_cover_page = cover.is_some();
    let parts = if let Some(cover) = cover {
        cover
    } else {
        page_regions(
            &all_lines,
            &tables,
            own_pitch.or(*context.pitch),
            headings,
            context.vocab,
        )
    };
    let parts = if parts.len() <= 1
        && !paired
        && let Some(columns) = continuous_columns(&all_lines, &tables, frame, faces.body)
    {
        columns
    } else {
        parts
    };
    if parts.len() <= 1 {
        if paired {
            return None;
        }
        if let Some(own) = own_pitch {
            *context.pitch = Some(own);
        }
        let page = body(&all_lines, tables, faces, &bullets, context, true)?;
        let markdown = page.blocks.join("\n\n");
        return (!markdown.is_empty()).then_some(Rendered {
            markdown,
            continues: page.continues,
            ending: page.ending,
        });
    }
    // Each region is read on its own, in reading order. The running text's
    // pitch is the one measured in the region with most lines that shows
    // one: lines merged across columns measure no pitch of the text.
    let items: Vec<&TextItem> = all_lines.iter().flat_map(|line| &line.items).collect();
    let mut tables: Vec<Option<Table>> = tables.into_iter().map(Some).collect();
    let mut regions = Vec::with_capacity(parts.len());
    for part in &parts {
        let region_items = part
            .iter()
            .filter(|&&index| index < items.len())
            .map(|&index| items[index].clone())
            .collect();
        // Element indices past the runs are the ruled tables, top first.
        let region_tables: Vec<Table> = part
            .iter()
            .filter_map(|&index| index.checked_sub(items.len()))
            .filter_map(|table| tables.get_mut(table).and_then(Option::take))
            .collect();
        regions.push((lines(region_items), region_tables));
    }
    if let Some(own) = regions
        .iter()
        .filter_map(|(lines, _)| unruled::prose_pitch(lines).map(|pitch| (lines.len(), pitch)))
        .max_by_key(|(count, _)| *count)
        .map(|(_, pitch)| pitch)
    {
        *context.pitch = Some(own);
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut continues = false;
    let mut ending = None;
    let mut previous_column: Option<(f32, f32, f32, f32, bool)> = None;
    for (index, (region_lines, region_tables)) in regions.into_iter().enumerate() {
        if on_cover_page && index != 1 {
            blocks.push(cover_text(&region_lines, faces.body));
            previous_column = None;
            continue;
        }
        let column = if !region_lines.is_empty() {
            let mut left = f32::INFINITY;
            let mut right = f32::NEG_INFINITY;
            for run in region_lines.iter().flat_map(|l| &l.items) {
                left = left.min(run.x);
                right = right.max(run.x + run.width);
            }
            let full_prose = region_tables.is_empty() && region_lines.len() >= 8;
            Some((
                left,
                right,
                region_lines[0].y,
                region_lines.last()?.y,
                full_prose,
            ))
        } else {
            None
        };
        if paired && region_tables.len() > 1 {
            return None;
        }
        let part = body(
            &region_lines,
            region_tables,
            faces,
            &bullets,
            context,
            index == 0,
        )?;
        continues |= part.continues;
        // A table continues on the next page from the last region only.
        ending = part.ending;
        let mut next = part.blocks.into_iter().filter(|b| !b.is_empty()).peekable();
        // Continuous columns, unlike aligned cards, can divide a sentence or list.
        if let (
            Some((prev_left, right, top, bottom, prev_prose)),
            Some((left, _, y, low, curr_prose)),
        ) = (previous_column, column)
            && let (Some(last), Some(first)) = (blocks.last_mut(), next.peek())
        {
            if left > right
                && prev_prose
                && curr_prose
                && y > bottom + frame.height * 0.5
                && top > low + frame.height * 0.5
                && column_continuation(last, first)
            {
                last.push(' ');
                last.push_str(next.next()?.as_str());
            } else if left > prev_left + frame.width * 0.25
                && left + 12.0 >= right
                && y > bottom + 24.0
                && column_list_continuation(last, first)
            {
                last.push('\n');
                last.push_str(next.next()?.as_str());
            }
        }
        blocks.extend(next);
        previous_column = column;
    }
    let markdown = blocks.join("\n\n");
    (!markdown.is_empty()).then_some(Rendered {
        markdown,
        continues,
        ending,
    })
}

/// Figures divide only unambiguous horizontal bands. The full page's text
/// agreement was checked before any labels are removed; each remaining band
/// still goes through the ordinary table, link and paragraph renderer.
fn render_figures(
    mut items: Vec<TextItem>,
    faces: &Faces,
    frame: Frame,
    mut grids: Vec<Grid>,
    mut hbands: Vec<HorizontalBand>,
    marks: &[Mark],
    context: &mut Tables,
) -> Option<Rendered> {
    let candidates: Vec<_> = context
        .figures
        .iter()
        .map(|f| super::figures::Candidate {
            chart: f.bounds,
            masked_images: Vec::new(),
            clipped_text: f.clipped_text.clone(),
        })
        .collect();
    if super::figures::resolve_regions(&items, &candidates).len() != candidates.len() {
        return None;
    }
    // Group figures into vertically ordered row bands; side-by-side subfigures
    // share a row band and are sorted left-to-right within it.
    let mut row_bands: Vec<Vec<&super::figures::Figure>> = Vec::new();
    for figure in context.figures {
        if let Some(band) = row_bands.last_mut() {
            let band_y0 = band
                .iter()
                .map(|f| f.bounds.y0)
                .fold(f32::INFINITY, f32::min);
            let band_y1 = band
                .iter()
                .map(|f| f.bounds.y1)
                .fold(f32::NEG_INFINITY, f32::max);
            if figure.bounds.y0 <= band_y1 && band_y0 <= figure.bounds.y1 {
                band.push(figure);
                continue;
            }
        }
        row_bands.push(vec![figure]);
    }
    for band in &mut row_bands {
        band.sort_by(|a, b| a.bounds.x0.total_cmp(&b.bounds.x0));
    }

    let mut blocks = Vec::new();
    let mut continues = false;
    let mut ending = None;
    for row in row_bands.iter().map(Some).chain(std::iter::once(None)) {
        let top = row.map_or(f32::NEG_INFINITY, |figs| {
            figs.iter()
                .map(|f| f.bounds.y1)
                .fold(f32::NEG_INFINITY, f32::max)
        });
        let bottom = row.map_or(f32::NEG_INFINITY, |figs| {
            figs.iter()
                .map(|f| f.bounds.y0)
                .fold(f32::INFINITY, f32::min)
        });
        let sub_captions = row.and_then(|figs| {
            if figs.len() < 2 {
                return None;
            }
            let charts: Vec<_> = figs.iter().map(|f| f.bounds).collect();
            let clipped: Vec<[f32; 2]> = figs
                .iter()
                .flat_map(|f| f.clipped_text.iter().copied())
                .collect();
            super::figures::subfigure_captions(&items, &charts, &clipped)
        });
        let caption_index_set: HashSet<usize> = sub_captions
            .as_ref()
            .map(|sc| sc.panels.iter().flatten().copied().collect())
            .unwrap_or_default();
        let mut panel_caption_items: Vec<Vec<TextItem>> = sub_captions
            .as_ref()
            .map(|sc| {
                sc.panels
                    .iter()
                    .map(|indices| {
                        let mut cap: Vec<TextItem> =
                            indices.iter().map(|&idx| items[idx].clone()).collect();
                        if !cap.is_empty() {
                            let x0 = cap.iter().map(|i| i.x).fold(f32::INFINITY, f32::min);
                            let x1 = cap
                                .iter()
                                .map(|i| i.x + i.width)
                                .fold(f32::NEG_INFINITY, f32::max);
                            let y0 = cap.iter().map(|i| i.y).fold(f32::INFINITY, f32::min);
                            let y1 = cap
                                .iter()
                                .map(|i| i.y + i.height)
                                .fold(f32::NEG_INFINITY, f32::max);
                            for annot in items
                                .iter()
                                .filter(|i| matches!(i.item_type, ItemType::Link(_)))
                            {
                                let ay0 = annot.y.min(annot.y + annot.height);
                                let ay1 = annot.y.max(annot.y + annot.height);
                                let ax0 = annot.x.min(annot.x + annot.width);
                                let ax1 = annot.x.max(annot.x + annot.width);
                                if ay1 >= y0 - 2.0
                                    && ay0 <= y1 + 2.0
                                    && ax1 >= x0 - 2.0
                                    && ax0 <= x1 + 2.0
                                {
                                    cap.push(annot.clone());
                                }
                            }
                        }
                        cap
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut band = Vec::new();
        let mut rest = Vec::new();
        for (idx, item) in items.into_iter().enumerate() {
            if caption_index_set.contains(&idx) {
                continue;
            }
            if row.is_some_and(|figs| {
                figs.iter()
                    .any(|f| super::figures::matches_clipped(&item, &f.clipped_text))
                    || (matches!(item.item_type, ItemType::Text)
                        && item.y + item.height >= bottom
                        && item.y - item.font_size * 0.25 <= top)
            }) {
                // Labels in this figure band's validated boxes (and text clipped outside
                // its Form `/BBox`) are carried by its pixels.
                continue;
            }
            if item.y > top {
                band.push(item);
            } else if row.is_none() || item.y < bottom {
                rest.push(item);
            }
        }
        items = rest;
        let mut band_grids = Vec::new();
        let mut remaining_grids = Vec::new();
        for grid in grids {
            let low = *grid.ys.first()?;
            let high = *grid.ys.last()?;
            if low > top {
                band_grids.push(grid);
            } else if high < bottom {
                remaining_grids.push(grid);
            } else if row.is_some_and(|figs| {
                figs.iter().any(|f| {
                    low >= f.bounds.y0
                        && high <= f.bounds.y1
                        && grid.xs.first().is_some_and(|x| *x >= f.bounds.x0)
                        && grid.xs.last().is_some_and(|x| *x <= f.bounds.x1)
                })
            }) {
                // Chart grids are part of the figure, never a Markdown table.
            } else {
                return None;
            }
        }
        grids = remaining_grids;
        let mut band_hbands = Vec::new();
        let mut remaining_hbands = Vec::new();
        for hband in hbands {
            let low = *hband.ys.first()?;
            let high = *hband.ys.last()?;
            if low > top {
                band_hbands.push(hband);
            } else if high < bottom {
                remaining_hbands.push(hband);
            } else if row.is_some_and(|figs| {
                figs.iter().any(|f| {
                    low >= f.bounds.y0
                        && high <= f.bounds.y1
                        && hband.left >= f.bounds.x0
                        && hband.right <= f.bounds.x1
                })
            }) {
                // Chart rules are part of the figure, never a Markdown table.
            } else {
                return None;
            }
        }
        hbands = remaining_hbands;
        if band.iter().any(|i| matches!(i.item_type, ItemType::Text)) {
            let baseline = band
                .iter()
                .filter(|i| matches!(i.item_type, ItemType::Text))
                .map(|i| i.text.as_str())
                .collect::<String>();
            let mut child = Tables {
                continued: if blocks.is_empty() {
                    context.continued
                } else {
                    None
                },
                pitch: context.pitch,
                tagged: context.tagged,
                figures: &[],
                vocab: context.vocab,
            };
            let ruled = !band_grids.is_empty() || !band_hbands.is_empty();
            match render(
                band.clone(),
                faces,
                frame,
                band_grids,
                band_hbands,
                marks,
                &baseline,
                &mut child,
            ) {
                Some(rendered) => {
                    continues |= rendered.continues;
                    ending = rendered.ending;
                    blocks.push(rendered.markdown);
                }
                // A band this reader declines (a table of one-line cells,
                // text side by side) is read as the page reader reads text,
                // unless it holds ruled tables, which only the page's rules
                // give.
                None if !ruled => {
                    ending = None;
                    blocks.push(reader_markdown(band, faces));
                }
                None => return None,
            }
        }
        if let Some(figs) = row {
            let caption_side = sub_captions.as_ref().map(|sc| sc.side);
            for (panel_idx, figure) in figs.iter().enumerate() {
                let caption_md = panel_caption_items
                    .get_mut(panel_idx)
                    .map(std::mem::take)
                    .filter(|cap| !cap.is_empty())
                    .map(|cap| {
                        let baseline = cap
                            .iter()
                            .filter(|i| matches!(i.item_type, ItemType::Text))
                            .map(|i| i.text.as_str())
                            .collect::<String>();
                        let mut child = Tables {
                            continued: None,
                            pitch: context.pitch,
                            tagged: context.tagged,
                            figures: &[],
                            vocab: context.vocab,
                        };
                        render(
                            cap.clone(),
                            faces,
                            frame,
                            Vec::new(),
                            Vec::new(),
                            marks,
                            &baseline,
                            &mut child,
                        )
                        .map(|r| r.markdown)
                        .unwrap_or_else(|| reader_markdown(cap, faces))
                    })
                    .filter(|s| !s.is_empty());
                let image_md = format!(
                    "![Chart on page {}](.markitai/assets/{})",
                    figure.page, figure.name
                );
                match caption_side {
                    Some(super::figures::CaptionSide::Above) => {
                        if let Some(cap) = caption_md {
                            blocks.push(cap);
                        }
                        blocks.push(image_md);
                    }
                    Some(super::figures::CaptionSide::Below) => {
                        blocks.push(image_md);
                        if let Some(cap) = caption_md {
                            blocks.push(cap);
                        }
                    }
                    None => blocks.push(image_md),
                }
            }
            ending = None;
        }
    }
    Some(Rendered {
        markdown: blocks.join("\n\n"),
        continues,
        ending,
    })
}

/// The page reader's Markdown of `items`' text, at the document's body size
/// and heading sizes.
fn reader_markdown(items: Vec<TextItem>, faces: &Faces) -> String {
    let items: Vec<TextItem> = items
        .into_iter()
        .filter(|item| matches!(item.item_type, ItemType::Text))
        .collect();
    let options = pdf_inspector::MarkdownOptions {
        base_font_size: Some(faces.body),
        heading_tiers: (!faces.headings.is_empty()).then(|| faces.headings.clone()),
        ..Default::default()
    };
    pdf_inspector::markdown::to_markdown_from_items(items, options)
        .trim()
        .to_owned()
}

/// What [`body`] makes of a region's lines.
struct Body {
    blocks: Vec<String>,
    /// Whether its first block is a table continuing the previous page's.
    continues: bool,
    /// The bottom of a table that is its last block, with what a
    /// continuation of that table keeps to.
    ending: Option<(f32, Ending)>,
}

/// The blocks of a region's lines and the ruled tables among them (`tables`,
/// top first): borderless tables and the paragraph flow between ruled ones.
/// Only the region that opens the page (`first`) may start with a table
/// continuing the previous page's.
fn body(
    all_lines: &[Line],
    tables: Vec<Table>,
    faces: &Faces,
    bullets: &Bullets,
    context: &Tables,
    first: bool,
) -> Option<Body> {
    let headings = &faces.headings[..];
    // A borderless table ending the previous page continues only in the
    // page's first lines.
    let unruled_continued = |start: usize, blocks: &[String]| match context.continued {
        Some(Ending::Unruled(shape)) if first && start == 0 && blocks.is_empty() => Some(shape),
        _ => None,
    };
    let mut start = 0;
    let mut blocks: Vec<String> = Vec::new();
    let mut ending = None;
    let mut continues = false;
    for table in tables {
        let end = start + all_lines[start..].partition_point(|line| line.y > table.top);
        if end > start {
            let continued = unruled_continued(start, &blocks);
            let part = segment(
                &all_lines[start..end],
                headings,
                faces,
                bullets,
                context,
                continued,
            )?;
            continues |= part.continues;
            blocks.push(part.markdown);
        }
        // Any non-table text beside it is ambiguous multi-column layout.
        if all_lines
            .get(end)
            .is_some_and(|line| line.y >= table.bottom)
        {
            return None;
        }
        // A ruled table opening the page may continue the previous page's.
        continues |= first
            && blocks.iter().all(|b| b.trim().is_empty())
            && context.continued.is_some_and(|e| table.continues(e));
        blocks.push(table.markdown);
        start = end;
        ending = Some((
            table.bottom,
            Ending::Ruled {
                xs: table.xs,
                header: table.header,
                bottom: table.bottom,
                frame_height: 0.,
            },
        ));
    }
    if start < all_lines.len() {
        let continued = unruled_continued(start, &blocks);
        let part = segment(
            &all_lines[start..],
            headings,
            faces,
            bullets,
            context,
            continued,
        )?;
        continues |= part.continues;
        blocks.push(part.markdown);
        ending = part
            .ending
            .map(|(bottom, shape)| (bottom, Ending::Unruled(shape)));
    }
    Some(Body {
        blocks,
        continues,
        ending,
    })
}

// Region segmentation.
//
// Where a page sets text in columns side by side (a sidebar beside an
// article, a newspaper's columns, a résumé's contact column), the columns'
// lines share baselines or interleave, and read across they mix the
// columns. The page is cut recursively, as an XY-cut does: into bands at
// whitespace across its width, and each band down the gutters between its
// columns. A gutter is taken only on strong evidence (`gutter_holds`); a
// page without one is a single region and reads exactly as before. Bands
// read top to bottom and a band's columns left to right (pages with
// right-to-left text never get here).

/// Region segmentation recurses into a column at most this deep.
const MAX_DEPTH: usize = 3;
/// An element wider than this fraction of its band spans columns.
const SPANNING: f32 = 0.6;

/// What region segmentation places: a text run, a ruled table, or the box
/// of a borderless table, which no gutter may cross.
struct Element<'a> {
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    /// The run; `None` for a table.
    item: Option<&'a TextItem>,
    /// A table's rows; none for a run.
    rows: usize,
}

impl Element<'_> {
    fn crosses(&self, gutter: Gutter) -> bool {
        self.left < gutter.right && self.right > gutter.left
    }

    fn centre(&self) -> f32 {
        (self.left + self.right) / 2.
    }
}

/// Whitespace down a band, between two of its columns.
#[derive(Clone, Copy)]
struct Gutter {
    left: f32,
    right: f32,
}

/// How a band divides.
enum Cut {
    /// Into columns at these gutters, left to right.
    Columns(Vec<Gutter>),
    /// Into bands above and below the lines that span its columns (a title
    /// over them, a paragraph across the page), top to bottom.
    Bands(Vec<Vec<usize>>),
    /// Not at all.
    Whole,
}

fn column_list_continuation(last: &str, first: &str) -> bool {
    let Some(end) = last.lines().next_back() else {
        return false;
    };
    let Some(start) = first.lines().next() else {
        return false;
    };
    let end_indent = end.len() - end.trim_start_matches(' ').len();
    let start_indent = start.len() - start.trim_start_matches(' ').len();
    if end_indent != start_indent {
        return false;
    }
    let end_t = &end[end_indent..];
    let start_t = &start[start_indent..];
    if end_t.starts_with("- ") && start_t.starts_with("- ") {
        return true;
    }
    let parse_ord = |s: &str| -> Option<(u32, char)> {
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        if !(1..=3).contains(&digits) {
            return None;
        }
        let rest = &s[digits..];
        let delim = rest.as_bytes().first().copied()?;
        if !matches!(delim, b'.' | b')') || !rest[1..].starts_with(' ') {
            return None;
        }
        Some((s[..digits].parse().ok()?, delim as char))
    };
    matches!(
        (parse_ord(end_t), parse_ord(start_t)),
        (Some((n, d1)), Some((m, d2))) if d1 == d2 && m == n + 1
    )
}

fn column_continuation(last: &str, first: &str) -> bool {
    let end = last.rsplit("\n\n").next().unwrap_or_default();
    let start = first.split("\n\n").next().unwrap_or_default();
    end.starts_with(char::is_alphabetic)
        && end.ends_with(char::is_lowercase)
        && start.starts_with(char::is_lowercase)
        && end.split_whitespace().take(10).count() == 10
        && start.split_whitespace().take(4).count() == 4
        && !end.contains('\n')
        && !start.contains('\n')
}

/// A continuous shaft of whitespace through two long text columns is
/// stronger than coincident paragraph starts within a small band. Only
/// use this for dense prose separated by a full-page central gutter.
fn continuous_columns(
    lines: &[Line],
    tables: &[Table],
    frame: Frame,
    em: f32,
) -> Option<Vec<Vec<usize>>> {
    if lines.len() < 20 {
        return None;
    }
    let mid = frame.width * 0.5;
    let (mut right, mut left) = (Vec::new(), Vec::new());
    let (mut lmax, mut rmin) = (0f32, frame.width);
    let mut elements = Vec::new();
    for (idx, t) in lines.iter().flat_map(|l| &l.items).enumerate() {
        let end = t.x + t.width;
        if end <= mid + 1. {
            left.push(idx);
            lmax = lmax.max(end);
        } else if t.x >= mid {
            right.push(idx);
            rmin = rmin.min(t.x);
        } else {
            return None;
        }
        elements.push(Element {
            left: t.x,
            right: end,
            bottom: t.y - t.font_size * 0.2,
            top: t.y + t.font_size * 0.8,
            item: Some(t),
            rows: 0,
        });
    }
    if rmin - lmax < 0.7 * em || left.len() < 12 || right.len() < 12 {
        return None;
    }
    for group in [&left, &right] {
        let col = side_lines(&elements, group);
        if col.len() < 12 || !prose(&col) || col[0].y - col.last()?.y < frame.height * 0.42 {
            return None;
        }
    }
    for (n, table) in tables.iter().enumerate() {
        if table.xs.last().copied()? <= mid + 1. {
            left.push(elements.len() + n);
        } else if *table.xs.first()? >= mid {
            right.push(elements.len() + n);
        } else {
            return None;
        }
    }
    Some(vec![left, right])
}

/// A cover may put a short, large title next to the first column of
/// normal text. A small imprint across the foot must not close the
/// gutter between them. Keep it as a separate final region.
fn cover_regions(lines: &[Line], frame: Frame, em: f32) -> Option<Vec<Vec<usize>>> {
    if lines.first()?.items.first()?.page != 1 || lines.len() < 12 {
        return None;
    }
    let mid = frame.width / 2.;
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut foot = Vec::new();
    let mut title = false;
    let mut start = f32::NEG_INFINITY;
    let mut end = f32::INFINITY;
    for (idx, item) in lines.iter().flat_map(|l| &l.items).enumerate() {
        if item.y < frame.height * 0.055 && item.font_size < em {
            foot.push(idx);
        } else if item.x + item.width < mid - em * 0.4 {
            title |= item.font_size > em * 2. && item.y > frame.height * 0.6 && item.is_bold;
            left.push(idx);
        } else if item.x > mid + em * 0.4 {
            start = start.max(item.y);
            end = end.min(item.y);
            right.push(idx);
        } else {
            return None;
        }
    }
    if !title || right.len() < 12 || start - end < frame.height * 0.4 || foot.is_empty() {
        return None;
    }
    Some(vec![left, right, foot])
}

/// Only used for a verified cover's title column and bottom imprint.
/// Delimited sidebar bullets form distinct entries, never part of a title.
fn cover_text(lines: &[Line], em: f32) -> String {
    let largest = lines.iter().map(|l| l.size).fold(0., f32::max);
    let mut blocks = Vec::<String>::new();
    let mut previous_title = false;
    for line in lines {
        if line.items.first().is_some_and(|i| i.text.trim() == "•") {
            let list = line
                .items
                .split(|i| i.text.trim() == "•")
                .filter(|part| !part.is_empty())
                .map(|part| format!("- {}", markdown(&item_runs(part))))
                .collect::<Vec<_>>()
                .join("\n");
            if !list.is_empty() {
                if let Some(last) = blocks.last_mut()
                    && last.starts_with("- ")
                {
                    last.push('\n');
                    last.push_str(&list);
                } else {
                    blocks.push(list);
                }
            }
            previous_title = false;
            continue;
        }
        let title = line.size > em * 2.
            && line
                .items
                .iter()
                .all(|item| item.font_size >= largest - 0.5 && item.is_bold);
        let mut parts = runs(line);
        if title {
            for run in &mut parts {
                run.style.bold = false;
            }
        }
        let text = markdown(&parts);
        if title
            && previous_title
            && let Some(last) = blocks.last_mut()
        {
            last.push(' ');
            last.push_str(&text);
        } else if title {
            blocks.push(format!("# {text}"));
        } else {
            blocks.push(super::super::literal_heading_marks(&text));
        }
        previous_title = title;
    }
    blocks.join("\n\n")
}

/// The regions of a page's lines (`lines`) and ruled tables (`tables`, top
/// first) in reading order, each as indices into the page's runs (in line
/// order) followed by its tables; one region (or none) when the page does
/// not divide. `pitch` is the running text's line pitch in em, when known.
fn page_regions(
    lines: &[Line],
    tables: &[Table],
    pitch: Option<f32>,
    headings: &[f32],
    vocab: &Vocab,
) -> Vec<Vec<usize>> {
    let mut elements: Vec<Element> = lines
        .iter()
        .flat_map(|line| &line.items)
        .map(|item| Element {
            left: item.x,
            right: item.x + item.width,
            bottom: item.y - item.font_size * 0.2,
            top: item.y + item.font_size * 0.8,
            item: Some(item),
            rows: 0,
        })
        .collect();
    elements.extend(tables.iter().map(|table| Element {
        left: table.xs[0],
        right: table.xs[table.xs.len() - 1],
        bottom: table.bottom,
        top: table.top,
        item: None,
        rows: table.markdown.lines().count().saturating_sub(1),
    }));
    let all: Vec<usize> = (0..elements.len()).collect();
    let parts = split(&elements, &all, pitch, 0);
    if parts.len() <= 1 {
        return parts;
    }
    // A borderless table keeps its columns together: its box is an obstacle
    // no gutter crosses. Looked for only on a page that divides.
    let found = unruled::find(lines, pitch, headings, None, vocab);
    if found.is_empty() {
        return sorted(parts);
    }
    for table in found {
        let items = lines[table.lines.clone()]
            .iter()
            .flat_map(|line| &line.items);
        let (mut left, mut right, mut bottom, mut top) = (
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        );
        for item in items {
            left = left.min(item.x);
            right = right.max(item.x + item.width);
            bottom = bottom.min(item.y - item.font_size * 0.2);
            top = top.max(item.y + item.font_size * 0.8);
        }
        elements.push(Element {
            left,
            right,
            bottom,
            top,
            item: None,
            rows: table.lines.len(),
        });
    }
    let all: Vec<usize> = (0..elements.len()).collect();
    sorted(split(&elements, &all, pitch, 0))
}

fn sorted(mut parts: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    for part in &mut parts {
        part.sort_unstable();
    }
    parts
}

/// The regions of `set`, in reading order: its bands top to bottom, a
/// band's columns left to right, and each column's own regions. Bands that
/// do not divide read together, as one region.
fn split(elements: &[Element], set: &[usize], pitch: Option<f32>, depth: usize) -> Vec<Vec<usize>> {
    let em = em_of(elements, set);
    // A band of whitespace across the page at least half again the text's
    // line pitch separates bands; a paragraph gap is narrower.
    let points = pitch.unwrap_or(1.2) * em;
    let mut layout = Vec::new();
    for band in bands(elements, set, points * 1.5) {
        lay_out(elements, band, points, &mut layout);
    }
    if layout.iter().all(|(_, gutters)| gutters.is_empty()) {
        return vec![set.to_vec()];
    }
    // Columns run on across whitespace their neighbours happen to share (a
    // paragraph gap in each at one height): a band whose gutters match the
    // band's above continues its columns, unless its columns start at one
    // height, as the cards of a grid's next row do.
    let mut sections: Vec<(Vec<usize>, Vec<Gutter>)> = Vec::new();
    for (band, gutters) in layout {
        if let Some((members, above)) = sections.last_mut()
            && let Some(shared) = matching(above, &gutters)
            && !starts_level(elements, &band, &gutters, em)
        {
            members.extend(band);
            *above = shared;
            continue;
        }
        sections.push((band, gutters));
    }
    let mut parts: Vec<Vec<usize>> = Vec::new();
    let mut whole = false;
    for (band, gutters) in sections {
        if gutters.is_empty() {
            match parts.last_mut() {
                Some(part) if whole => part.extend(band),
                _ => parts.push(band),
            }
            whole = true;
            continue;
        }
        whole = false;
        for column in columns_of(elements, &band, &gutters) {
            if depth + 1 < MAX_DEPTH {
                parts.extend(split(elements, &column, pitch, depth + 1));
            } else {
                parts.push(column);
            }
        }
    }
    parts
}

/// Each band of `band` that divides into columns, with its gutters, or that
/// does not, with none.
fn lay_out(
    elements: &[Element],
    band: Vec<usize>,
    pitch: f32,
    layout: &mut Vec<(Vec<usize>, Vec<Gutter>)>,
) {
    match cut(elements, &band, pitch) {
        Cut::Bands(bands) => {
            for band in bands {
                lay_out(elements, band, pitch, layout);
            }
        }
        Cut::Columns(gutters) => layout.push((band, gutters)),
        Cut::Whole => layout.push((band, Vec::new())),
    }
}

/// The gutters two bands' columns share, when both divide into as many
/// columns at overlapping gutters.
fn matching(above: &[Gutter], below: &[Gutter]) -> Option<Vec<Gutter>> {
    if above.is_empty() || above.len() != below.len() {
        return None;
    }
    above
        .iter()
        .zip(below)
        .map(|(a, b)| {
            let (left, right) = (a.left.max(b.left), a.right.min(b.right));
            (right > left).then_some(Gutter { left, right })
        })
        .collect()
}

/// Whether the columns of `band` between `gutters` start at one height:
/// their first baselines (or tables' tops) within a quarter em, and two
/// points, of each other.
fn starts_level(elements: &[Element], band: &[usize], gutters: &[Gutter], em: f32) -> bool {
    let starts: Vec<f32> = columns_of(elements, band, gutters)
        .iter()
        .map(|column| {
            column
                .iter()
                .map(|&index| {
                    let element = &elements[index];
                    element.item.map_or(element.top, line_y)
                })
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    let (low, high) = starts
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &y| {
            (l.min(y), h.max(y))
        });
    high - low <= (em * 0.25).max(2.)
}

/// The size most characters of `set` are set in.
fn em_of(elements: &[Element], set: &[usize]) -> f32 {
    let mut sizes: Vec<(f32, usize)> = set
        .iter()
        .filter_map(|&index| elements[index].item)
        .map(|item| {
            let count = item.text.chars().filter(|c| !c.is_whitespace()).count();
            (item.font_size, count.max(1))
        })
        .collect();
    sizes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: usize = sizes.iter().map(|(_, count)| count).sum();
    let mut seen = 0;
    for (size, count) in sizes {
        seen += count;
        if seen * 2 >= total {
            return size;
        }
    }
    12.
}

/// `set` cut at each band of whitespace across it at least `gap` high, top
/// to bottom.
fn bands(elements: &[Element], set: &[usize], gap: f32) -> Vec<Vec<usize>> {
    let mut order = set.to_vec();
    order.sort_by(|&a, &b| elements[b].top.total_cmp(&elements[a].top));
    let mut bands: Vec<(f32, Vec<usize>)> = Vec::new();
    for index in order {
        let element = &elements[index];
        match bands.last_mut() {
            Some((bottom, band)) if element.top > *bottom - gap => {
                *bottom = bottom.min(element.bottom);
                band.push(index);
            }
            _ => bands.push((element.bottom, vec![index])),
        }
    }
    bands.into_iter().map(|(_, band)| band).collect()
}

/// The members of `set` in each column between `gutters`, left to right.
fn columns_of(elements: &[Element], set: &[usize], gutters: &[Gutter]) -> Vec<Vec<usize>> {
    let mut columns = vec![Vec::new(); gutters.len() + 1];
    for &index in set {
        let centre = elements[index].centre();
        let column = gutters.iter().filter(|g| g.left < centre).count();
        columns[column].push(index);
    }
    columns
}

/// How `band` divides: the whitespace runs down it between the runs that do
/// not span it are candidate gutters, at least an em (and eight points)
/// wide. Lines spanning a candidate cut the band into the bands above and
/// below them when nothing stands beside them; otherwise they rule it out.
/// The candidates that hold (see [`gutter_holds`]) divide it into columns.
fn cut(elements: &[Element], band: &[usize], pitch: f32) -> Cut {
    if band.len() < 6 && band.iter().filter(|&&i| elements[i].rows > 0).count() < 2 {
        return Cut::Whole;
    }
    let em = em_of(elements, band);
    let (left, right) = band
        .iter()
        .map(|&index| &elements[index])
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), e| {
            (l.min(e.left), r.max(e.right))
        });
    let width = right - left;
    let mut spans: Vec<(f32, f32)> = band
        .iter()
        .map(|&index| &elements[index])
        .filter(|e| e.right - e.left <= width * SPANNING)
        .map(|e| (e.left, e.right))
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let narrowest = em.max(8.);
    let mut candidates = Vec::new();
    let mut reach: Option<f32> = None;
    for (start, end) in spans {
        if let Some(reach) = reach
            && start - reach >= narrowest
        {
            candidates.push(Gutter {
                left: reach,
                right: start,
            });
        }
        reach = Some(reach.map_or(end, |reach| reach.max(end)));
    }
    let mut gutters = Vec::new();
    for gutter in candidates {
        let crossing: Vec<usize> = band
            .iter()
            .copied()
            .filter(|&index| elements[index].crosses(gutter))
            .collect();
        if crossing.is_empty() {
            gutters.push(gutter);
        } else if let Some(bands) = around(elements, band, &crossing, em) {
            return Cut::Bands(bands);
        }
    }
    loop {
        if gutters.is_empty() {
            return Cut::Whole;
        }
        let columns = columns_of(elements, band, &gutters);
        let lines: Vec<Vec<SideLine>> = columns
            .iter()
            .map(|column| side_lines(elements, column))
            .collect();
        let spacing = word_spacing(&lines);
        // The narrowest failing candidate goes first: a river of word spaces
        // inside a justified column must not cost the real gutter beside it
        // its evidence.
        let failing = (0..gutters.len())
            .filter(|&index| {
                !gutter_holds(
                    elements,
                    [&columns[index], &columns[index + 1]],
                    [&lines[index], &lines[index + 1]],
                    gutters[index],
                    spacing,
                    em,
                    pitch,
                )
            })
            .min_by(|&a, &b| {
                let width = |g: Gutter| g.right - g.left;
                width(gutters[a]).total_cmp(&width(gutters[b]))
            });
        match failing {
            Some(index) => {
                gutters.remove(index);
            }
            None => return Cut::Columns(gutters),
        }
    }
}

/// The bands of `band` above, between and below the lines of its `crossing`
/// elements, when the rest of the band stands clear of those lines: a title
/// over columns, a paragraph across the page between them.
fn around(
    elements: &[Element],
    band: &[usize],
    crossing: &[usize],
    em: f32,
) -> Option<Vec<Vec<usize>>> {
    let tolerance = em * 0.25;
    // The lines the crossing elements stand on: they and whatever shares
    // their height.
    let mut rows: Vec<(f32, f32)> = crossing
        .iter()
        .map(|&index| (elements[index].bottom, elements[index].top))
        .collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut merged: Vec<(f32, f32)> = Vec::new();
    for (bottom, top) in rows {
        match merged.last_mut() {
            Some(last) if top > last.0 + tolerance => last.0 = last.0.min(bottom),
            _ => merged.push((bottom, top)),
        }
    }
    let on_row = |element: &Element| {
        merged.iter().position(|&(bottom, top)| {
            element.top - tolerance > bottom && element.bottom + tolerance < top
        })
    };
    // Bands alternate: the stretch above each row, then the row.
    let mut parts = vec![Vec::new(); merged.len() * 2 + 1];
    for &index in band {
        let element = &elements[index];
        let part = match on_row(element) {
            Some(row) => row * 2 + 1,
            None => {
                let centre = (element.bottom + element.top) / 2.;
                merged.iter().filter(|(bottom, _)| *bottom > centre).count() * 2
            }
        };
        parts[part].push(index);
    }
    // A run beside a spanning line, not on it, is a column beside it.
    for (row, &(bottom, top)) in merged.iter().enumerate() {
        if parts[row * 2 + 1].iter().any(|&index| {
            let element = &elements[index];
            element.bottom < bottom - tolerance || element.top > top + tolerance
        }) {
            return None;
        }
    }
    parts.retain(|part| !part.is_empty());
    (parts.len() >= 2).then_some(parts)
}

/// A line of a column, as gutter evidence needs it.
struct SideLine {
    y: f32,
    left: f32,
    right: f32,
    /// Words: spaced words, and a word for two CJK characters.
    words: f32,
    /// Whether it is set in a fixed-pitch face.
    code: bool,
    /// Gaps between its runs.
    gaps: Vec<f32>,
}

/// The lines of the runs of `set`, top to bottom, on the baselines
/// [`lines`] groups them by.
fn side_lines(elements: &[Element], set: &[usize]) -> Vec<SideLine> {
    let mut items: Vec<&TextItem> = set
        .iter()
        .filter_map(|&index| elements[index].item)
        .collect();
    items.sort_by(|a, b| line_y(b).total_cmp(&line_y(a)).then(a.x.total_cmp(&b.x)));
    let mut grouped: Vec<(f32, f32, Vec<&TextItem>)> = Vec::new();
    for item in items {
        let y = line_y(item);
        match grouped.last_mut() {
            Some((line, size, members))
                if (*line - y).abs() <= (size.min(item.font_size) * 0.2).min(2.) =>
            {
                *size = size.max(item.font_size);
                members.push(item);
            }
            _ => grouped.push((y, item.font_size, vec![item])),
        }
    }
    grouped
        .into_iter()
        .map(|(y, _, mut members)| {
            members.sort_by(|a, b| a.x.total_cmp(&b.x));
            let (mut words, mut mono, mut all) = (0., 0, 0);
            for item in &members {
                let cjk = item.text.chars().filter(|&c| is_cjk(c)).count();
                words += item.text.split_whitespace().count() as f32 + cjk as f32 / 2.;
                let count = item.text.trim().chars().count();
                all += count;
                if item.fixed_pitch == Some(true) {
                    mono += count;
                }
            }
            let gaps = members
                .windows(2)
                .map(|pair| pair[1].x - (pair[0].x + pair[0].width))
                .filter(|gap| *gap > 0.)
                .collect();
            SideLine {
                y,
                left: members[0].x,
                right: members
                    .iter()
                    .map(|item| item.x + item.width)
                    .fold(f32::NEG_INFINITY, f32::max),
                words,
                code: all > 0 && mono * 10 >= all * 9,
                gaps,
            }
        })
        .collect()
}

/// A Han, kana or Hangul character, which a line of CJK text sets without
/// spaces.
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF)
}

/// The widest gap between the runs of a line that most lines' gaps stay
/// within (the 95th percentile): a justified column spreads its words, and
/// a gutter must be clearly wider.
fn word_spacing(columns: &[Vec<SideLine>]) -> f32 {
    let mut gaps: Vec<f32> = columns
        .iter()
        .flatten()
        .flat_map(|line| line.gaps.iter().copied())
        .collect();
    if gaps.is_empty() {
        return 0.;
    }
    gaps.sort_by(f32::total_cmp);
    gaps[(gaps.len() - 1) * 95 / 100]
}

/// Whether a candidate gutter between two columns holds: it is half again
/// as wide as the band's word spacing; each column has two lines and three
/// runs or more (a table counts as one with its rows), and the columns
/// stand beside each other for two line pitches or more. Where half the
/// lines of the shorter column or more share a baseline with the other's,
/// the lines could be the rows of a borderless table or a key-value list,
/// and the gutter holds only when both columns read as running text and
/// their blocks do not break at the same heights, as table rows do.
fn gutter_holds(
    elements: &[Element],
    columns: [&[usize]; 2],
    lines: [&[SideLine]; 2],
    gutter: Gutter,
    spacing: f32,
    em: f32,
    pitch: f32,
) -> bool {
    // Two side-by-side tables with coincident tops supply their own
    // gutter evidence, independent of spaces in the nearby headings.
    if let [Some(a), Some(b)] =
        columns.map(|c| c.iter().map(|&i| &elements[i]).find(|e| e.rows >= 3))
        && (a.top - b.top).abs() < em * 0.25
    {
        return true;
    }
    if gutter.right - gutter.left < spacing * 1.5 {
        return false;
    }
    for (column, lines) in columns.iter().zip(lines) {
        let rows = lines.len() + column.iter().map(|&i| elements[i].rows).sum::<usize>();
        let runs: usize = column
            .iter()
            .map(|&i| if elements[i].item.is_some() { 1 } else { 3 })
            .sum();
        if rows < 2 || runs < 3 {
            return false;
        }
    }
    let extent = |column: &[usize]| {
        column
            .iter()
            .map(|&i| &elements[i])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(b, t), e| {
                (b.min(e.bottom), t.max(e.top))
            })
    };
    let ((bottom_a, top_a), (bottom_b, top_b)) = (extent(columns[0]), extent(columns[1]));
    if top_a.min(top_b) - bottom_a.max(bottom_b) < pitch * 2. {
        return false;
    }
    let [a, b] = lines;
    let (fewer, more) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let shared = fewer
        .iter()
        .filter(|line| more.iter().any(|other| (other.y - line.y).abs() <= 2.))
        .count();
    shared * 2 < fewer.len() || (prose(a) && prose(b) && !blocks_aligned(a, b, em))
}

/// Whether lines read as running text: three or more, half of them or more
/// filling seven tenths of the column's width, three and a half words a
/// line on average, and less than half of them code.
fn prose(lines: &[SideLine]) -> bool {
    if lines.len() < 3 {
        return false;
    }
    let left = lines.iter().map(|l| l.left).fold(f32::INFINITY, f32::min);
    let right = lines
        .iter()
        .map(|l| l.right)
        .fold(f32::NEG_INFINITY, f32::max);
    let full = lines
        .iter()
        .filter(|l| l.right - l.left >= (right - left) * 0.7)
        .count();
    let words = lines.iter().map(|l| l.words).sum::<f32>() / lines.len() as f32;
    let code = lines.iter().filter(|l| l.code).count();
    full * 2 >= lines.len() && words >= 3.5 && code * 2 < lines.len()
}

/// The heights at which a column's blocks start: below a baseline gap of
/// more than 1.4 times the column's usual one, and a third of an em more.
fn block_starts(lines: &[SideLine], em: f32) -> Vec<f32> {
    if lines.len() < 3 {
        return Vec::new();
    }
    let mut steps: Vec<f32> = lines.windows(2).map(|w| w[0].y - w[1].y).collect();
    steps.sort_by(f32::total_cmp);
    let usual = steps[steps.len() / 2];
    lines
        .windows(2)
        .filter(|w| {
            let step = w[0].y - w[1].y;
            step > usual * 1.4 && step > usual + em / 3.
        })
        .map(|w| w[1].y)
        .collect()
}

/// Whether two columns' blocks start at the same heights, two in three of
/// them or more: the rows of a table, or a grid of cards, not columns of
/// text whose paragraphs fall where they may.
fn blocks_aligned(a: &[SideLine], b: &[SideLine], em: f32) -> bool {
    let (a, b) = (block_starts(a, em), block_starts(b, em));
    let (fewer, more) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if fewer.is_empty() {
        return false;
    }
    let tolerance = (em * 0.25).max(2.);
    let matched = fewer
        .iter()
        .filter(|y| more.iter().any(|other| (other - *y).abs() <= tolerance))
        .count();
    matched * 3 >= fewer.len() * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::{
        Dictionary, Object, Stream,
        content::{Content, Operation},
        dictionary,
    };

    fn text(font: &str, size: i64, x: i64, y: i64, value: &str) -> Vec<Operation> {
        vec![
            Operation::new("BT", vec![]),
            Operation::new(
                "Tf",
                vec![Object::Name(font.as_bytes().into()), size.into()],
            ),
            Operation::new("Td", vec![x.into(), y.into()]),
            Operation::new("Tj", vec![Object::string_literal(value)]),
            Operation::new("ET", vec![]),
        ]
    }

    fn pdf(pages: Vec<Vec<Operation>>, rotate: Option<i64>) -> Vec<u8> {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages_id = pdf.new_object_id();
        let regular =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
        let bold = pdf.add_object(
            dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica-Bold"},
        );
        let mono =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Courier"});
        let resources =
            pdf.add_object(dictionary! {"Font"=>dictionary!{"F1"=>regular,"F2"=>bold,"F3"=>mono}});
        let mut kids = Vec::new();
        for operations in pages {
            let content = Content { operations }.encode().unwrap();
            let stream = pdf.add_object(Stream::new(Dictionary::new(), content));
            let mut page = dictionary! {"Type"=>"Page","Parent"=>pages_id,"Contents"=>stream,"Resources"=>resources};
            if let Some(rotate) = rotate {
                page.set("Rotate", rotate);
            }
            let id = pdf.add_object(page);
            kids.push(Object::Reference(id));
        }
        pdf.objects.insert(pages_id,dictionary!{"Type"=>"Pages","Count"=>kids.len() as i64,"Kids"=>kids,"MediaBox"=>vec![0.into(),0.into(),600.into(),800.into()]}.into());
        let catalog = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages_id});
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn a_printed_listing_is_fenced_with_its_indentation_and_blank_lines() {
        // A browser prints `<pre>` two line heights below its introduction,
        // in a smaller fixed-pitch face: 10pt Courier advances 6pt a glyph,
        // so a line starting 24pt further right is indented four columns.
        let mut page = text(
            "F1",
            12,
            40,
            700,
            "Here is a small program that prints a greeting:",
        );
        page.extend(text("F3", 10, 40, 675, "fn main() {"));
        page.extend(text("F3", 10, 64, 663, "println!(\"<hi>\");"));
        page.extend(text("F3", 10, 40, 651, "}"));
        page.extend(text("F3", 10, 40, 627, "// see https://example.com/a"));
        page.extend(text(
            "F1",
            12,
            40,
            600,
            "The program takes no arguments and prints one line",
        ));
        page.extend(text(
            "F1",
            12,
            40,
            586,
            "to its standard output before it exits normally.",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output.markdown.contains(
                "greeting:\n\n```\nfn main() {\n    println!(\"<hi>\");\n}\n\n// see https://example.com/a\n```\n\nThe program takes"
            ),
            "{}",
            output.markdown
        );
    }

    /// A filled `size`-point square with its lower left corner at (x, y):
    /// the bullet a browser paints for a `square` list item.
    fn bullet(x: f32, y: f32, size: f32) -> Vec<Operation> {
        vec![
            Operation::new("re", vec![x.into(), y.into(), size.into(), size.into()]),
            Operation::new("f", vec![]),
        ]
    }

    #[test]
    fn painted_bullets_and_numbers_make_lists() {
        // A browser paints list bullets as shapes, not characters: a
        // 4.5pt mark centred near the x-height, 0.75 em before the text. A
        // nested list is indented 30pt; a number may sit on a line of its
        // own above its item's text.
        let mut page = text("F1", 12, 40, 740, "Use contain when:");
        page.extend(bullet(56.5, 712.0, 4.5));
        page.extend(text(
            "F1",
            12,
            70,
            710,
            "You want to preserve the full image",
        ));
        page.extend(bullet(56.5, 695.5, 4.5));
        page.extend(text(
            "F1",
            12,
            70,
            693,
            "The image might have a different ratio",
        ));
        page.extend(bullet(86.5, 679.0, 4.5));
        page.extend(text("F1", 12, 100, 677, "Even inside a narrow card"));
        page.extend(text("F1", 12, 40, 645, "The steps are:"));
        page.extend(text("F1", 12, 52, 620, "1. Measure the box"));
        page.extend(text("F1", 12, 52, 604, "2."));
        page.extend(text(
            "F1",
            12,
            64,
            588,
            "Pick a mode that keeps what matters",
        ));
        page.extend(text(
            "F1",
            12,
            40,
            556,
            "Both modes keep the original file unchanged.",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output.markdown.contains(
                "Use contain when:\n\n- You want to preserve the full image\n- The image might have a different ratio\n    - Even inside a narrow card\n\nThe steps are:\n\n1. Measure the box\n2. Pick a mode that keeps what matters\n\nBoth modes keep"
            ),
            "{}",
            output.markdown
        );
    }

    /// The layout pass's Markdown for a one-page PDF, with the page's own
    /// rule grids and marks; `None` when it leaves the page to the reader.
    fn layout_page(ops: Vec<Operation>) -> Option<String> {
        let bytes = pdf(vec![ops], None);
        let loaded = pdf_inspector::LoadedPdf::load_mem(&bytes).unwrap();
        let doc = lopdf::Document::load_mem(&bytes).unwrap();
        let id = doc.get_pages()[&1];
        let frame = super::super::geometry::frame(&doc, id).unwrap();
        let (_, content) = super::super::inspect_page(&doc, id);
        let (grids, marks) = super::super::geometry::page_shapes(
            &content.unwrap().operations,
            frame,
            &super::super::geometry::rule_resources(&doc, id),
        );
        let baseline = loaded.pages_markdown(None).unwrap();
        let mut layout =
            Layout::read(Some(&loaded), &HashSet::from([1]), &BTreeMap::new()).unwrap();
        layout
            .page(
                1,
                frame,
                grids,
                Vec::new(),
                &super::super::geometry::PageMarks {
                    bullets: marks,
                    short_rules: Vec::new(),
                },
                &baseline.pages[0].markdown,
                &|| false,
            )
            .map(|(markdown, _)| markdown)
    }

    const SIDEBAR: [&str; 4] = [
        "River lantern",
        "Lantern orchard",
        "Orchard copper",
        "Copper meadow",
    ];

    /// A bulleted list at x 64, a line every 15pt from 720 down.
    fn sidebar() -> Vec<Operation> {
        let mut page = Vec::new();
        for (index, item) in SIDEBAR.iter().enumerate() {
            let y = 720 - 15 * index as i64;
            page.extend(bullet(52., y as f32 + 2., 4.5));
            page.extend(text("F1", 12, 64, y, item));
        }
        page
    }

    #[test]
    fn list_items_beside_other_text_read_as_a_column_of_their_own() {
        let words = "Main column words run on across the page.";
        assert!(layout_page(sidebar()).is_some_and(|m| m.starts_with("- River lantern\n- ")));
        // The article's lines interleave with the sidebar's, three points
        // lower (two would put them on its lines): the sidebar reads first.
        let mut page = sidebar();
        for index in 0..12 {
            page.extend(text("F1", 12, 220, 717 - 15 * index, words));
        }
        let items = SIDEBAR.map(|item| format!("- {item}")).join("\n");
        assert_eq!(
            layout_page(page),
            Some(format!("{items}\n\n{}", [words; 12].join(" ")))
        );
        // Short lines sharing the article's baselines could be a table's
        // labels: the page stays with the reader.
        let mut page = sidebar();
        for index in 0..12 {
            page.extend(text("F1", 12, 220, 720 - 15 * index, words));
        }
        assert_eq!(layout_page(page), None);
    }

    #[test]
    fn the_page_reader_reads_the_painted_bullets_of_a_page_left_to_it() {
        // Two runs far apart on one line keep the page with the page
        // reader, whose text is in the page's own coordinates: the page box
        // starts at (100, 100).
        let mut ops = vec![
            Operation::new("q", vec![]),
            Operation::new("cm", [1, 0, 0, 1, 100, 100].map(Object::from).to_vec()),
        ];
        ops.extend(sidebar());
        ops.extend(text("F1", 12, 40, 600, "Total"));
        ops.extend(text("F1", 12, 400, 600, "Four trees"));
        ops.push(Operation::new("Q", vec![]));
        let mut doc = lopdf::Document::load_mem(&pdf(vec![ops], None)).unwrap();
        let pages = doc
            .catalog()
            .unwrap()
            .get(b"Pages")
            .unwrap()
            .as_reference()
            .unwrap();
        doc.get_dictionary_mut(pages)
            .unwrap()
            .set("MediaBox", [100, 100, 700, 900].map(Object::from).to_vec());
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let markdown = super::super::extract(&bytes).unwrap().markdown;
        let items = SIDEBAR.map(|item| format!("- {item}")).join("\n");
        assert!(markdown.contains(&items), "{markdown}");
    }

    /// A stroked circle of radius `r` around (`x`, `y`), drawn with curves.
    fn ring(x: f32, y: f32, r: f32) -> Vec<Operation> {
        let k = 0.5523 * r;
        let curve = |p: [f32; 6]| Operation::new("c", p.iter().map(|&v| v.into()).collect());
        vec![
            Operation::new("m", vec![(x + r).into(), y.into()]),
            curve([x + r, y + k, x + k, y + r, x, y + r]),
            curve([x - k, y + r, x - r, y + k, x - r, y]),
            curve([x - r, y - k, x - k, y - r, x, y - r]),
            curve([x + k, y - r, x + r, y - k, x + r, y]),
            Operation::new("h", vec![]),
            Operation::new("S", vec![]),
        ]
    }

    #[test]
    fn only_a_mark_in_the_list_colour_shaped_as_a_bullet_makes_an_item() {
        let lines = ["Alder and ash", "Birch and beech", "Cedar and cypress"];
        let page = |mark: &dyn Fn(f32) -> Vec<Operation>| {
            let mut page = text("F1", 12, 40, 750, "Three kinds of tree grow here.");
            for (index, line) in lines.iter().enumerate() {
                let y = 720 - 15 * index as i64;
                page.extend(mark(y as f32));
                page.extend(text("F1", 12, 64, y, line));
            }
            page
        };
        let items = lines.map(|line| format!("- {line}")).join("\n");
        // A ring, as a nested list's bullet, makes items.
        let rings = layout_page(page(&|y| ring(54.25, y + 4.25, 2.25))).unwrap();
        assert!(rings.contains(&items), "{rings}");
        // A coloured swatch, a stroked box (a checkbox), or a square inside
        // the line does not.
        let red = |y: f32| {
            let mut ops = vec![Operation::new(
                "rg",
                vec![0.87.into(), 0.2.into(), 0.2.into()],
            )];
            ops.extend(bullet(52., y + 2., 4.5));
            ops.push(Operation::new("rg", vec![0.into(), 0.into(), 0.into()]));
            ops
        };
        let boxed = |y: f32| {
            vec![
                Operation::new(
                    "re",
                    vec![52.into(), (y + 2.).into(), 4.5.into(), 4.5.into()],
                ),
                Operation::new("S", vec![]),
            ]
        };
        let inline = |y: f32| bullet(130., y + 2., 4.5);
        for mark in [&red as &dyn Fn(f32) -> Vec<Operation>, &boxed, &inline] {
            let markdown = layout_page(page(mark)).unwrap();
            assert!(!markdown.contains("- "), "{markdown}");
        }
    }

    #[test]
    fn a_marker_set_apart_from_its_text_is_no_column() {
        // A numbered list with a wide hanging indent: the number is an item
        // of its own, four em before its text.
        let mut page = text("F1", 12, 40, 750, "Follow the steps.");
        for (index, step) in ["Open the valve", "Close the valve"].iter().enumerate() {
            let y = 720 - 15 * index as i64;
            page.extend(text("F1", 12, 40, y, &format!("{}.", index + 1)));
            page.extend(text("F1", 12, 100, y, step));
        }
        let markdown = layout_page(page).unwrap();
        assert!(
            markdown.contains("1. Open the valve\n2. Close the valve"),
            "{markdown}"
        );
    }

    #[test]
    fn a_footnote_mark_or_a_listing_off_the_baseline_is_no_column() {
        // A raised mark the extractor keeps as a line of its own, and a
        // highlighted listing whose runs stand on two baselines.
        let mut page = text("F1", 12, 40, 720, "A sentence that ends with a mark.");
        page.extend(text("F1", 8, 230, 725, "[a]"));
        page.extend(text("F1", 12, 40, 690, "The listing reads:"));
        page.extend(text("F3", 10, 40, 660, "#include"));
        page.extend(text("F3", 10, 100, 663, "<stdio.h>"));
        page.extend(text("F3", 10, 40, 645, "int main(void);"));
        assert!(layout_page(page).is_some());
    }

    #[test]
    fn a_raised_marker_stays_on_its_line_as_a_superscript() {
        // A browser `<sup>` (0.83 em, raised 0.4 em) holding a letter is a
        // script run of its own; a digit would fuse into its word.
        let mut page = text("F1", 12, 40, 740, "The claim holds");
        page.extend(text("F1", 10, 125, 745, "a"));
        page.extend(text("F1", 12, 131, 740, " in every case we measured."));
        page.extend(text(
            "F1",
            12,
            40,
            726,
            "A second sentence closes the paragraph.",
        ));
        // The painted bullet below needs the native layout, so the page
        // cannot pass through the page reader's own script rendering.
        page.extend(bullet(56.5, 697.0, 4.5));
        page.extend(text(
            "F1",
            12,
            70,
            695,
            "One listed point follows the paragraph",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output.markdown.contains(
                "The claim holds<sup>a</sup> in every case we measured. A second sentence closes the paragraph.\n\n- One listed point"
            ),
            "{}",
            output.markdown
        );
    }

    #[test]
    fn a_line_starting_with_a_number_inside_prose_is_not_an_item() {
        let mut page = text(
            "F1",
            12,
            40,
            740,
            "The report counts every visitor, and in the year",
        );
        page.extend(text(
            "F1",
            12,
            40,
            726,
            "2. edition it counted twice as many as the first.",
        ));
        page.extend(text(
            "F1",
            12,
            40,
            712,
            "The third edition repeats the method unchanged.",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output
                .markdown
                .contains("in the year 2. edition it counted twice"),
            "{}",
            output.markdown
        );
    }

    #[test]
    fn consecutive_listing_lines_without_margins_are_fenced() {
        // AppKit prints `<pre>` without margins: the listing sits at the
        // prose's own leading, so only its run of fixed-pitch lines shows it.
        let mut page = text("F1", 12, 40, 700, "Call the setup function like this:");
        page.extend(text("F3", 10, 40, 686, "setup({"));
        page.extend(text("F3", 10, 52, 674, "logging = true,"));
        page.extend(text("F3", 10, 40, 662, "})"));
        page.extend(text(
            "F1",
            12,
            40,
            648,
            "The call takes effect at once and returns nothing.",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output
                .markdown
                .contains("like this:\n\n```\nsetup({\n  logging = true,\n})\n```\n\nThe call"),
            "{}",
            output.markdown
        );
    }

    #[test]
    fn inline_fixed_pitch_words_are_code_and_a_browser_h3_is_a_heading() {
        // Chrome's `<h3>` is 1.17 em; a `<code>` word in prose is set in a
        // fixed-pitch face beside the proportional text.
        let mut page = text("F2", 14, 40, 740, "Choosing a mode");
        let mut line = text("F1", 12, 40, 710, "Set");
        line.extend(text("F3", 12, 63, 710, "mode"));
        line.extend(text(
            "F1",
            12,
            95,
            710,
            "to contain when the whole picture must stay visible.",
        ));
        page.extend(line);
        page.extend(text(
            "F1",
            12,
            40,
            696,
            "Cover crops the picture to the box it is given instead.",
        ));
        let output = super::super::extract(&pdf(vec![page], None)).unwrap();
        assert!(
            output.markdown.contains("# **Choosing a mode**"),
            "{}",
            output.markdown
        );
        assert!(
            output.markdown.contains("Set `mode` to contain when"),
            "{}",
            output.markdown
        );
    }

    #[test]
    fn real_pdf_uses_document_heading_sizes_and_geometric_paragraph_breaks() {
        let mut first = text("F2", 28, 40, 750, "A document title");
        first.extend(text("F2", 18, 40, 710, "Section on first page"));
        first.extend(text(
            "F1",
            12,
            40,
            675,
            "This first paragraph has a physical line wrap and",
        ));
        first.extend(text(
            "F1",
            12,
            40,
            661,
            "its continuation belongs to the same paragraph.",
        ));
        first.extend(text(
            "F1",
            12,
            40,
            625,
            "A separate paragraph starts after a larger gap.",
        ));
        first.extend(text(
            "F1",
            12,
            40,
            611,
            "Keep this second continuation with that paragraph.",
        ));
        let mut second = text("F2", 18, 40, 750, "Section on second page");
        second.extend(text(
            "F1",
            12,
            40,
            710,
            "Body text on another page must not promote its section",
        ));
        second.extend(text(
            "F1",
            12,
            40,
            696,
            "to the same heading level as the document title.",
        ));
        let output = super::super::extract(&pdf(vec![first, second], None)).unwrap();
        assert!(
            output.markdown.contains("# **A document title**"),
            "{}",
            output.markdown
        );
        assert!(output.markdown.contains("## **Section on first page**"));
        assert!(output.markdown.contains("## **Section on second page**"));
        assert!(output.markdown.contains("physical line wrap and its continuation belongs to the same paragraph.\n\nA separate paragraph"));
    }

    #[test]
    fn real_pdf_joins_continuous_bold_across_lines_without_styling_plain_neighbors() {
        let mut ops = text(
            "F1",
            12,
            40,
            750,
            "Regular paragraph with enough text to establish its body font.",
        );
        ops.extend(text("F2", 12, 40, 714, "Bold words continue onto"));
        ops.extend(text("F2", 12, 40, 700, "the next physical line."));
        ops.extend(text(
            "F1",
            12,
            40,
            660,
            "Plain text after the bold paragraph remains plain text.",
        ));
        let result = super::super::extract(&pdf(vec![ops], None)).unwrap();
        assert!(
            result
                .markdown
                .contains("**Bold words continue onto the next physical line.**"),
            "{}",
            result.markdown
        );
        assert!(!result.markdown.contains("**Plain text"));
    }

    /// The page reader reads bold from a font's name and flags, the layout
    /// reader also from its weight class, from the text runs both share.
    #[test]
    fn a_heavier_weight_alone_makes_layout_text_bold() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages_id = pdf.new_object_id();
        let regular =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
        let descriptor = pdf.add_object(dictionary! {"Type"=>"FontDescriptor","FontName"=>"Helvetica","Flags"=>32,"ItalicAngle"=>0,"FontWeight"=>600});
        let semibold = pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica","FontDescriptor"=>descriptor});
        let resources =
            pdf.add_object(dictionary! {"Font"=>dictionary!{"F1"=>regular,"F4"=>semibold}});
        let mut ops = text(
            "F1",
            12,
            40,
            750,
            "Regular paragraph with enough text to establish its body font.",
        );
        ops.extend(text(
            "F4",
            12,
            40,
            714,
            "Semibold words set apart by weight.",
        ));
        ops.extend(text(
            "F1",
            12,
            40,
            680,
            "Plain text after the semibold line remains plain text.",
        ));
        let content = Content { operations: ops }.encode().unwrap();
        let stream = pdf.add_object(Stream::new(Dictionary::new(), content));
        let page = pdf.add_object(dictionary! {"Type"=>"Page","Parent"=>pages_id,"Contents"=>stream,"Resources"=>resources});
        pdf.objects.insert(pages_id,dictionary!{"Type"=>"Pages","Count"=>1,"Kids"=>vec![page.into()],"MediaBox"=>vec![0.into(),0.into(),600.into(),800.into()]}.into());
        let catalog = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages_id});
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let baseline = pdf_inspector::extract_pages_markdown_mem(&bytes, None).unwrap();
        assert!(!baseline.pages[0].markdown.contains("**"));
        let markdown = super::super::extract(&bytes).unwrap().markdown;
        assert!(
            markdown.contains("**Semibold words set apart by weight.**"),
            "{markdown}"
        );
        assert!(!markdown.contains("**Plain text"), "{markdown}");
    }

    #[test]
    fn broken_printed_citations_retain_the_entire_web_address() {
        let plain = Style {
            bold: false,
            italic: false,
            underline: false,
            strike: false,
            code: false,
            script: 0,
        };
        let run = |s: &str| Run {
            text: s.into(),
            style: plain,
            link: None,
        };
        for (a, b, expected) in [
            (
                "來源：http://example.org/Ref_52/",
                "reviews/a_b.pdf Next",
                "來源：<http://example.org/Ref_52/reviews/a_b.pdf> Next",
            ),
            (
                "View https://example.org/read?",
                "ArticleID=923",
                "View <https://example.org/read?ArticleID=923>",
            ),
            (
                "來源：https://",
                "docs.example.org/notes.html。",
                "來源：<https://docs.example.org/notes.html>。",
            ),
        ] {
            let mut lines = vec![run(a)];
            append_wrapped(&mut lines, vec![run(b)]);
            assert_eq!(markdown(&lines), expected);
        }
        for (left, right) in [
            ("http://example.org/", "New section"),
            ("http://example.org/", "../secret.txt"),
            ("https://", "someone@example.org/path"),
            ("https://a.test/", "https://b.test/name.pdf"),
            ("https://a.test/action?", "token=example"),
            ("https://", "example.org/verify/123456"),
            ("https://", "example.org/a/continued-"),
            ("https://a.test/q?", "Introduction"),
            ("base=https://a.test/", "report.pdf"),
        ] {
            assert!(links::wrapped_address(left, right).is_none());
        }
    }

    #[test]
    fn broken_capitals_require_case_sensitive_unambiguous_prose_evidence() {
        let join = |evidence: &str| {
            let mut vocab = Vocab::default();
            vocab.observe(evidence);
            let run = |text: &str| Run {
                text: text.into(),
                link: None,
                style: Style {
                    bold: false,
                    italic: false,
                    underline: false,
                    strike: false,
                    code: false,
                    script: 0,
                },
            };
            let mut result = vec![run("Term (AB-")];
            append_wrapped_with_vocab(&mut result, vec![run("CDE),")], &vocab, false);
            markdown(&result)
        };
        assert_eq!(join("An ABCDE here"), "Term (ABCDE),");
        for evidence in ["An abcde here", "ABCDE and AB-CDE", "none", "ABCDE-"] {
            assert_eq!(join(evidence), "Term (AB-CDE),");
        }
    }

    #[test]
    fn wrapped_cell_lines_join_by_script_and_hyphen() {
        let plain = Style {
            bold: false,
            italic: false,
            underline: false,
            strike: false,
            code: false,
            script: 0,
        };
        let join = |lines: &[&str]| {
            let mut output = Vec::new();
            for line in lines {
                let run = Run {
                    text: (*line).into(),
                    style: plain,
                    link: None,
                };
                append_wrapped(&mut output, vec![run]);
            }
            markdown(&output)
        };
        for (lines, joined) in [
            (
                &["the old pilot boat before the rains", "go."][..],
                "the old pilot boat before the rains go.",
            ),
            (&["单元格文", "本，它"], "单元格文本，它"),
            (&["中文 English", "words"], "中文 English words"),
            (
                &["the extra-", "ordinary proposal"],
                "the extra-ordinary proposal",
            ),
            (&["a long‐", "term lease"], "a long‐term lease"),
            (&["Hinds-", "Radix"], "Hinds-Radix"),
            (&["pages 10-", "12"], "pages 10-12"),
            // A suspended hyphen and a spaced dash keep the space.
            (&["short-", "and long-term"], "short- and long-term"),
            (&["Monday -", "Friday"], "Monday - Friday"),
        ] {
            assert_eq!(join(lines), joined, "{lines:?}");
        }
    }

    #[test]
    fn real_pdf_ruled_table_keeps_header_blank_column_and_multiline_cell() {
        let mut ops = text(
            "F1",
            12,
            40,
            700,
            "This paragraph comes before a ruled table with four columns.",
        );
        for x in [40, 80, 330, 410, 520] {
            ops.push(Operation::new("m", vec![x.into(), 400.into()]));
            ops.push(Operation::new("l", vec![x.into(), 520.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        for y in [400, 440, 480, 520] {
            ops.push(Operation::new("m", vec![40.into(), y.into()]));
            ops.push(Operation::new("l", vec![520.into(), y.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        for (x, y, value) in [
            (86, 502, "Product"),
            (336, 502, "Count"),
            (416, 502, "Note"),
            (46, 462, "1"),
            (86, 462, "Long description"),
            (86, 448, "continues in the same cell"),
            (336, 462, "8"),
            (46, 422, "2"),
            (86, 422, "Short description"),
            (336, 422, "3"),
        ] {
            ops.extend(text("F1", 12, x, y, value));
        }
        ops.extend(text(
            "F1",
            12,
            40,
            350,
            "This paragraph comes after the table without losing any cells.",
        ));
        let result = super::super::extract(&pdf(vec![ops], None)).unwrap();
        assert!(result.markdown.contains("||Product|Count|Note|\n|---|---|---|---|\n|1|Long description<br>continues in the same cell|8||\n|2|Short description|3||"),"{}",result.markdown);
        assert!(
            result.markdown.find("before a ruled table").unwrap()
                < result.markdown.find("|Product|").unwrap()
        );
        assert!(
            result.markdown.find("|2|").unwrap() < result.markdown.find("after the table").unwrap()
        );
    }

    #[test]
    fn hidden_and_rotated_real_pdf_pages_keep_the_existing_reader() {
        for hidden in [false, true] {
            let mut ops = text(
                "F1",
                12,
                40,
                700,
                "Visible content remains on the existing page reader when layout is unsafe.",
            );
            if hidden {
                ops.push(Operation::new("Tr", vec![3.into()]));
                ops.extend(text(
                    "F1",
                    12,
                    40,
                    650,
                    "HIDDEN SECRET MUST NEVER ENTER THE RECONSTRUCTED TEXT",
                ));
            }
            let bytes = pdf(vec![ops], if hidden { None } else { Some(90) });
            let original = pdf_inspector::extract_pages_markdown_mem(&bytes, None).unwrap();
            let result = super::super::extract(&bytes).unwrap();
            assert_eq!(
                result.markdown,
                format!(
                    "<!-- Page number: 1 -->\n\n{}",
                    original.pages[0].markdown.trim()
                )
            );
            if hidden {
                // Both extraction paths exclude the nonpainting text. The
                // conservative layout gate still leaves the page unchanged.
                assert!(!original.pages[0].markdown.contains("HIDDEN SECRET"));
                assert!(!result.markdown.contains("HIDDEN SECRET"));
                assert!(
                    result.warnings.iter().any(|warning| warning
                        .contains("invisible text rendering mode")
                        && warning.contains("complete hidden-text filtering is not established"))
                );
            }
        }
    }

    /// Detection context for a page without a previous table or tags.
    fn untagged<'a>(pitch: &'a mut Option<f32>, vocab: &'a Vocab) -> Tables<'a> {
        Tables {
            continued: None,
            pitch,
            tagged: &|| false,
            figures: &[],
            vocab,
        }
    }

    #[test]
    fn malformed_geometry_and_disagreeing_text_decline_refinement() {
        let vocab = Vocab::default();
        let bytes = pdf(
            vec![text(
                "F1",
                12,
                40,
                700,
                "Valid native words make the independently authored source readable.",
            )],
            None,
        );
        let items = pdf_inspector::extract_text_with_positions_mem(&bytes).unwrap();
        let baseline = items
            .iter()
            .filter(|i| matches!(i.item_type, ItemType::Text))
            .map(|i| i.text.as_str())
            .collect::<String>();
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 600.,
            height: 800.,
        };
        assert!(
            render(
                items.clone(),
                &Faces::default(),
                frame,
                vec![],
                vec![],
                &[],
                "Different text from another decoder.",
                &mut untagged(&mut None, &vocab)
            )
            .is_none()
        );
        let mut hebrew = items.clone();
        hebrew[0].text = "שלום עולם".into();
        let hebrew_baseline = hebrew.iter().map(|i| i.text.as_str()).collect::<String>();
        assert!(
            render(
                hebrew,
                &Faces::default(),
                frame,
                vec![],
                vec![],
                &[],
                &hebrew_baseline,
                &mut untagged(&mut None, &vocab)
            )
            .is_none()
        );
        for (bad_x, bad_rotation) in [(f32::NAN, 0.), (-100., 0.), (40., 45.)] {
            let mut bad = items.clone();
            bad[0].x = bad_x;
            bad[0].rotation = bad_rotation;
            assert!(
                render(
                    bad,
                    &Faces::default(),
                    frame,
                    vec![],
                    vec![],
                    &[],
                    &baseline,
                    &mut untagged(&mut None, &vocab)
                )
                .is_none()
            );
        }
    }

    #[test]
    fn separate_prose_columns_do_not_become_one_paragraph_or_a_table() {
        let mut ops = Vec::new();
        for y in [700, 686, 672] {
            ops.extend(text("F1", 12, 40, y, "Left column paragraph."));
            ops.extend(text("F1", 12, 350, y, "Right column paragraph."));
        }
        let bytes = pdf(vec![ops], None);
        let loaded = pdf_inspector::LoadedPdf::load_mem(&bytes).unwrap();
        let mut layout =
            Layout::read(Some(&loaded), &HashSet::from([1]), &BTreeMap::new()).unwrap();
        let doc = lopdf::Document::load_mem(&bytes).unwrap();
        let id = doc.get_pages()[&1];
        let frame = super::super::geometry::frame(&doc, id).unwrap();
        let (_, content) = super::super::inspect_page(&doc, id);
        let grids = super::super::geometry::grids(
            &content.unwrap().operations,
            frame,
            &super::super::geometry::rule_resources(&doc, id),
        );
        let baseline = pdf_inspector::extract_pages_markdown_mem(&bytes, None).unwrap();
        assert!(
            layout
                .page(
                    1,
                    frame,
                    grids,
                    Vec::new(),
                    &Default::default(),
                    &baseline.pages[0].markdown,
                    &|| false
                )
                .is_none()
        );
    }

    /// A browser-printed ruled table continuing across pages, drawn like
    /// Chrome's print: a page background, per-cell border rectangles under a
    /// neutral graphics state, two-line notes around each row's baseline, and
    /// each page's last row reaching the bottom band where running folios live.
    #[test]
    fn printed_table_across_pages_keeps_every_row_and_edge_value() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages_id = pdf.new_object_id();
        let font =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
        let neutral = pdf.add_object(dictionary! {"ca"=>1,"BM"=>"Normal"});
        let resources = pdf.add_object(
            dictionary! {"Font"=>dictionary!{"F1"=>font},"ExtGState"=>dictionary!{"G3"=>neutral}},
        );
        let fill = |ops: &mut Vec<Operation>, color: f32, [x, y, w, h]: [f32; 4]| {
            ops.push(Operation::new(
                "rg",
                vec![color.into(), color.into(), color.into()],
            ));
            ops.push(Operation::new(
                "re",
                vec![x.into(), y.into(), w.into(), h.into()],
            ));
            ops.push(Operation::new("f", vec![]));
        };
        let words = |ops: &mut Vec<Operation>, x: f32, y: f32, value: &str| {
            ops.extend([
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec![Object::Name(b"F1".to_vec()), 9.into()]),
                Operation::new("Td", vec![x.into(), y.into()]),
                Operation::new("Tj", vec![Object::string_literal(value)]),
                Operation::new("ET", vec![]),
            ]);
        };
        let columns = [(51., 165.), (216., 165.), (381., 164.25)];
        let mut kids = Vec::new();
        let mut row = 0;
        for _ in 0..3 {
            let mut ops = vec![
                Operation::new("q", vec![]),
                Operation::new("gs", vec![Object::Name(b"G3".to_vec())]),
            ];
            fill(&mut ops, 0.96, [51., 48.63, 494.25, 743.25]);
            fill(&mut ops, 1., [51., 48.63, 494.25, 743.25]);
            let mut rows = vec![(764.88f32, 791.88f32)];
            rows.extend(
                (0..18).map(|n| (764.88 - 39.75 * (n + 1) as f32, 764.88 - 39.75 * n as f32)),
            );
            for (index, &(bottom, top)) in rows.iter().enumerate() {
                for (x, width) in columns {
                    if index == 0 {
                        fill(
                            &mut ops,
                            0.96,
                            [x + 0.75, bottom, width - 0.75, top - bottom - 0.75],
                        );
                    }
                    fill(&mut ops, 0.88, [x, bottom, 0.75, top - bottom]);
                    fill(&mut ops, 0.88, [x, top - 0.75, width, 0.75]);
                }
                fill(&mut ops, 0.88, [544.5, bottom, 0.75, top - bottom]);
            }
            for (x, width) in columns {
                fill(&mut ops, 0.88, [x, rows[rows.len() - 1].0, width, 0.75]);
            }
            ops.push(Operation::new("Q", vec![]));
            ops.push(Operation::new("rg", vec![0.into(), 0.into(), 0.into()]));
            for (x, value) in [(120.6, "Name"), (282.1, "Square"), (449.3, "Notes")] {
                words(&mut ops, x, 773., value);
            }
            for &(bottom, top) in &rows[1..] {
                row += 1;
                let baseline = (bottom + top) / 2. - 3.;
                words(&mut ops, 60.8, baseline, &format!("Row {row}"));
                words(&mut ops, 225.2, baseline, &(row * row).to_string());
                words(&mut ops, 389.7, baseline + 6.7, "long cell text long");
                words(&mut ops, 389.7, baseline - 6.7, "cell text");
            }
            let content = Content { operations: ops }.encode().unwrap();
            let stream = pdf.add_object(Stream::new(Dictionary::new(), content));
            let id = pdf.add_object(dictionary! {"Type"=>"Page","Parent"=>pages_id,"Contents"=>stream,"Resources"=>resources});
            kids.push(Object::Reference(id));
        }
        pdf.objects.insert(pages_id,dictionary!{"Type"=>"Pages","Count"=>3,"Kids"=>kids,"MediaBox"=>vec![0.into(),0.into(),595.92.into(),842.88.into()]}.into());
        let catalog = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages_id});
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let markdown = super::super::extract(&bytes).unwrap().markdown;
        // Each page repeats the header row: one table, its header once, and
        // the next pages keep only their markers.
        let rows = (1..=54)
            .map(|row| format!("|Row {row}|{}|long cell text long<br>cell text|", row * row))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            markdown.contains(&format!(
                "|Name|Square|Notes|\n|---|---|---|\n{rows}\n\n\
                 <!-- Page number: 2 -->\n\n<!-- Page number: 3 -->"
            )),
            "{markdown}"
        );
        assert_eq!(markdown.matches("|Name|Square|Notes|").count(), 1);
    }

    /// A ruled three-column table between the column borders `xs` from
    /// `top` down, rows 30pt high, each row's cells in its font.
    fn ruled(xs: [i64; 4], top: i64, rows: &[(&str, [String; 3])]) -> Vec<Operation> {
        let bottom = top - 30 * rows.len() as i64;
        let mut ops = Vec::new();
        let mut rule = |from: (i64, i64), to: (i64, i64)| {
            ops.push(Operation::new("m", vec![from.0.into(), from.1.into()]));
            ops.push(Operation::new("l", vec![to.0.into(), to.1.into()]));
            ops.push(Operation::new("S", vec![]));
        };
        for x in xs {
            rule((x, bottom), (x, top));
        }
        for k in 0..=rows.len() as i64 {
            rule((xs[0], top - 30 * k), (xs[3], top - 30 * k));
        }
        for (index, (font, values)) in rows.iter().enumerate() {
            let y = top - 20 - 30 * index as i64;
            for (x, value) in xs.iter().zip(values) {
                ops.extend(text(font, 12, x + 6, y, value));
            }
        }
        ops
    }

    const XS: [i64; 4] = [40, 200, 360, 520];

    /// `Row n | n² | note n` for each `n`, in `font`.
    fn numbered(font: &str, rows: std::ops::Range<i64>) -> Vec<(&str, [String; 3])> {
        rows.map(|n| {
            (
                font,
                [format!("Row {n}"), (n * n).to_string(), format!("note {n}")],
            )
        })
        .collect()
    }

    /// A ruled table of `XS` from `top` down: a bold header row when given,
    /// then the numbered rows `rows`.
    fn ruled_table(
        top: i64,
        header: Option<[&str; 3]>,
        rows: std::ops::Range<i64>,
    ) -> Vec<Operation> {
        let mut all: Vec<(&str, [String; 3])> = header
            .map(|header| ("F2", header.map(String::from)))
            .into_iter()
            .collect();
        all.extend(numbered("F1", rows));
        ruled(XS, top, &all)
    }

    const HEADER: [&str; 3] = ["Name", "Square", "Notes"];

    fn rows_markdown(rows: std::ops::Range<i64>) -> String {
        rows.map(|n| format!("|Row {n}|{}|note {n}|", n * n))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn a_ruled_table_cut_by_a_page_break_is_one_table() {
        // The table runs into the page's lowest fifth (it ends at 150 of
        // 800pt), and the next page opens with the same columns.
        let mut first = text("F1", 12, 40, 770, "The register follows.");
        first.extend(ruled_table(750, Some(HEADER), 1..20));
        let header = "|**Name**|**Square**|**Notes**|\n|---|---|---|";
        // The header row repeated, or no header row: either continues.
        for repeated in [Some(HEADER), None] {
            let mut second = ruled_table(770, repeated, 20..24);
            second.extend(text("F1", 12, 40, 560, "The register ends here."));
            let pages =
                super::super::extract_pages(&pdf(vec![first.clone(), second], None)).unwrap();
            assert!(pages.pages[1].continues_table);
            let markdown = pages.finish().unwrap().markdown;
            assert_eq!(
                markdown,
                format!(
                    "<!-- Page number: 1 -->\n\nThe register follows.\n\n{header}\n{}\n\n\
                     <!-- Page number: 2 -->\n\nThe register ends here.",
                    rows_markdown(1..24)
                )
            );
        }
    }

    #[test]
    fn explicit_page_provenance_keeps_table_rows_on_their_printed_page() {
        for header in [Some(HEADER), None] {
            let bytes = pdf(
                vec![
                    ruled_table(750, Some(HEADER), 1..20),
                    ruled_table(770, header, 20..24),
                ],
                None,
            );
            let read = |cfg| {
                super::super::extract_with_config(&bytes, &cfg)
                    .unwrap()
                    .markdown
            };
            let joined = read(serde_json::json!({}));
            assert!(joined.contains(&rows_markdown(1..24)));
            let marked = serde_json::json!({"output":{"page_markers":true}});
            let rag = serde_json::json!({"output":{"profile":"rag","page_markers":false}});
            let media = super::super::extract_pages_bounded_with_config(&bytes, 2, &marked)
                .unwrap()
                .finish_with_media()
                .unwrap();
            for md in [read(marked), read(rag), media.markdown] {
                let (first, second) = md.split_once("<!-- Page number: 2 -->").unwrap();
                assert!(first.contains(&rows_markdown(1..20)));
                assert!(!first.contains("Row 20"));
                assert!(second.contains(&rows_markdown(20..24)), "{second}");
                let titles = if header.is_some() {
                    "|**Name**|**Square**|**Notes**|"
                } else {
                    "||||"
                };
                assert!(second.contains(&format!("{titles}\n|---|---|---|\n|Row 20|")));
            }
        }
    }

    #[test]
    fn a_new_table_at_the_top_of_the_next_page_stays_a_table_of_its_own() {
        let mut first = text("F1", 12, 40, 770, "The register follows.");
        first.extend(ruled_table(750, Some(HEADER), 1..20));
        // A header of its own, with the same columns.
        let second = ruled_table(770, Some(["City", "Code", "Region"]), 20..24);
        let pages = super::super::extract_pages(&pdf(vec![first.clone(), second], None)).unwrap();
        assert!(!pages.pages[1].continues_table);
        let markdown = pages.finish().unwrap().markdown;
        assert!(
            markdown.contains(&format!(
                "<!-- Page number: 2 -->\n\n|**City**|**Code**|**Region**|\n|---|---|---|\n{}",
                rows_markdown(20..24)
            )),
            "{markdown}"
        );
        // Other column borders, or a caption above it: a new table.
        for second in [
            ruled([40, 240, 360, 520], 770, &numbered("F1", 20..24)),
            [
                text("F1", 12, 40, 775, "Cities by code."),
                ruled(XS, 750, &numbered("F1", 20..24)),
            ]
            .concat(),
        ] {
            let pages =
                super::super::extract_pages(&pdf(vec![first.clone(), second], None)).unwrap();
            assert!(!pages.pages[1].continues_table);
            let markdown = pages.finish().unwrap().markdown;
            assert_eq!(markdown.matches("|---|---|---|").count(), 2, "{markdown}");
        }
        // A first row in bold above other bold rows is not set apart as a
        // header: the table continues.
        let second = ruled(XS, 770, &numbered("F2", 20..24));
        let pages = super::super::extract_pages(&pdf(vec![first.clone(), second], None)).unwrap();
        assert!(pages.pages[1].continues_table);
        // A table ending well above the page's foot was not cut: a table
        // without a header at the top of the next page starts anew.
        let mut first = text("F1", 12, 40, 770, "The register follows.");
        first.extend(ruled_table(750, Some(HEADER), 1..6));
        let second = ruled_table(770, None, 20..24);
        let pages = super::super::extract_pages(&pdf(vec![first, second], None)).unwrap();
        assert!(!pages.pages[1].continues_table);
        let markdown = pages.finish().unwrap().markdown;
        assert!(
            markdown.contains(&format!(
                "{}\n\n<!-- Page number: 2 -->\n\n|Row 20|400|note 20|\n|---|---|---|\n{}",
                rows_markdown(1..6),
                rows_markdown(21..24)
            )),
            "{markdown}"
        );
    }

    #[test]
    fn an_empty_first_row_of_a_ruled_table_is_no_header() {
        // A row with nothing in it above the header row.
        let mut page = text("F1", 12, 40, 770, "The register follows.");
        page.extend(ruled_table(750, Some(["", "", ""]), 1..1));
        page.extend(ruled_table(720, Some(HEADER), 1..4));
        let markdown = super::super::extract(&pdf(vec![page], None))
            .unwrap()
            .markdown;
        assert!(
            markdown.contains(&format!(
                "The register follows.\n\n|**Name**|**Square**|**Notes**|\n|---|---|---|\n{}",
                rows_markdown(1..4)
            )),
            "{markdown}"
        );
    }

    /// Link annotations do not block refinement, and neither table cells nor
    /// a fixed-pitch code block define the body size that headings exceed.
    #[test]
    fn linked_page_with_small_table_and_code_keeps_prose_as_paragraphs() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages_id = pdf.new_object_id();
        let regular =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
        let bold = pdf.add_object(
            dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica-Bold"},
        );
        let code =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Courier"});
        let resources =
            pdf.add_object(dictionary! {"Font"=>dictionary!{"F1"=>regular,"F2"=>bold,"F3"=>code}});
        let mut ops = text("F2", 24, 40, 760, "Print acceptance");
        ops.extend(text(
            "F1",
            11,
            40,
            730,
            "A document with a small table and a code block.",
        ));
        ops.extend(text(
            "F1",
            11,
            40,
            710,
            "Visit the external site for details.",
        ));
        for y in [690, 680, 670, 660] {
            ops.extend(text(
                "F3",
                8,
                40,
                y,
                "code code code code code code code code code code code",
            ));
        }
        for x in [40, 200, 360, 520] {
            ops.push(Operation::new("m", vec![x.into(), 400.into()]));
            ops.push(Operation::new("l", vec![x.into(), 640.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        for y in (400..=640).step_by(20) {
            ops.push(Operation::new("m", vec![40.into(), y.into()]));
            ops.push(Operation::new("l", vec![520.into(), y.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        for (row, y) in (0..12).map(|index| 626 - 20 * index).enumerate() {
            ops.extend(text("F1", 9, 46, y, &format!("Row {row} label text")));
            ops.extend(text("F1", 9, 206, y, &format!("value {row} value")));
            ops.extend(text("F1", 9, 366, y, "long cell text long"));
        }
        let content = Content { operations: ops }.encode().unwrap();
        let stream = pdf.add_object(Stream::new(Dictionary::new(), content));
        let link = pdf.add_object(dictionary! {"Type"=>"Annot","Subtype"=>"Link","Rect"=>vec![40.into(),706.into(),240.into(),720.into()],"A"=>dictionary!{"S"=>"URI","URI"=>Object::string_literal("https://example.test/")}});
        let page = pdf.add_object(dictionary! {"Type"=>"Page","Parent"=>pages_id,"Contents"=>stream,"Resources"=>resources,"Annots"=>vec![link.into()]});
        pdf.objects.insert(pages_id,dictionary!{"Type"=>"Pages","Count"=>1,"Kids"=>vec![page.into()],"MediaBox"=>vec![0.into(),0.into(),600.into(),800.into()]}.into());
        let catalog = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages_id});
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let markdown = super::super::extract(&bytes).unwrap().markdown;
        assert!(markdown.contains("# **Print acceptance**"), "{markdown}");
        for prose in ["A document with a small table", "Visit the external site"] {
            let line = markdown.lines().find(|line| line.contains(prose)).unwrap();
            assert!(!line.starts_with('#'), "{line}\n{markdown}");
        }
        assert!(
            markdown.contains("|Row 0 label text|value 0 value|long cell text long|"),
            "{markdown}"
        );
    }

    #[test]
    fn real_pdf_keeps_formula_punctuation_and_literal_markdown_metacharacters() {
        let mut ops = text(
            "F1",
            12,
            40,
            700,
            "Formula prose: a - b + c = (d / e); [literal] * stars_under.",
        );
        ops.extend(text(
            "F1",
            12,
            40,
            686,
            "Keep signs and parentheses, then finish with punctuation!",
        ));
        let result = super::super::extract(&pdf(vec![ops], None)).unwrap();
        assert!(
            result
                .markdown
                .contains("a - b + c = (d / e); \\[literal\\] \\* stars\\_under."),
            "{}",
            result.markdown
        );
        assert!(
            result
                .markdown
                .contains("parentheses, then finish with punctuation!")
        );
    }

    #[test]
    fn first_page_field_table_keeps_value_columns_and_missing_affiliations() {
        let mut ops = runs_at(&[
            (40, 730, "Series:"),
            (170, 730, "Field guides"),
            (40, 714, "Volume:"),
            (170, 714, "12"),
            (40, 698, "Date:"),
            (170, 698, "June"),
            (40, 682, "Editors:"),
            (170, 682, "First"),
            (265, 682, "Second"),
            (360, 682, "Third"),
            (170, 666, "Orchard"),
            (360, 666, "Forest"),
        ]);
        ops.extend(text("F1", 20, 40, 625, "Annual guide"));
        let items = pdf_inspector::extract_text_with_positions_mem(&pdf(vec![ops], None)).unwrap();
        let before = "Series: Field guides\n\nVolume: 12\n\nDate: June\n\n|Editors:|First|Second|Third|\n|---|---|---|---|\n||Orchard||Forest|\n\n**Annual guide**\n\n## Part one";
        let mut md = before.to_owned();
        fields::restore(&mut md, &items);
        assert!(
            md.starts_with("| Series: | Field guides |  |  |\n| --- | --- | --- | --- |\n"),
            "{md}"
        );
        assert!(md.ends_with("| Editors: | First | Second | Third |\n|  | Orchard |  | Forest |\n\n# Annual guide\n\n## Part one"),"{md}");
        // Reject changes that would erase an existing link, replace a value,
        // or group a similarly worded block without column alignment.
        for original in [
            before.replace("June", "May"),
            before.replace("June", "[June](https://example.org)"),
            before.replace("**Annual guide**", "# Other publication"),
        ] {
            let mut result = original.clone();
            fields::restore(&mut result, &items);
            assert_eq!(result, original);
        }
        let mut shifted = items;
        shifted
            .iter_mut()
            .filter(|i| i.text.trim() == "12")
            .for_each(|i| i.x += 72.);
        let mut md = before.to_owned();
        fields::restore(&mut md, &shifted);
        assert_eq!(md, before);
    }

    #[test]
    fn contents_verifies_visible_titles_and_adjacent_folios_before_grouping() {
        let ops = runs_at(&[
            (40, 730, "Example"),
            (40, 710, "1. Animals"),
            (330, 710, "2"),
            (58, 690, "1.1. Birds"),
            (330, 690, "4"),
            (40, 670, "2. Botany"),
            (330, 670, "7"),
            (40, 640, "Body text"),
        ]);
        let mut items =
            pdf_inspector::extract_text_with_positions_mem(&pdf(vec![ops], None)).unwrap();
        let mut outline = Outline::default();
        outline.add(2, "1. Animals", 2);
        outline.add(4, "1.1. Birds", 3);
        outline.add(7, "2. Botany", 2);
        let mut rows = lines(items.clone());
        for row in &mut rows[1..4] {
            row.items[0].item_type = ItemType::Link("#pdf-here".into());
        }
        let (range, md) = contents::block(&rows, &outline).unwrap();
        assert_eq!(range, 1..4);
        assert_eq!(
            md,
            "- [1. Animals](#pdf-here) — 2\n  - [1.1. Birds](#pdf-here) — 4\n- [2. Botany](#pdf-here) — 7"
        );
        let number = items.iter_mut().find(|i| i.text.trim() == "4").unwrap();
        number.text = "5".into();
        assert!(contents::block(&lines(items), &outline).is_none());
        outline.add(3, "1. Animals", 2);
        assert!(contents::block(&rows, &outline).is_none());
    }

    #[test]
    fn ruled_table_uses_the_parent_and_child_labels_without_merging_their_values() {
        let mut ops = runs_at(&[
            (
                50,
                700,
                "Measurements of the local test groups with a common reference.",
            ),
            (50, 610, "Year"),
            (210, 610, "Readings"),
            (210, 570, "Start"),
            (360, 570, "End"),
            (50, 530, "2024"),
            (210, 530, "23"),
            (360, 530, "56"),
            (50, 490, "2025"),
            (210, 490, "56"),
            (360, 490, "82"),
            (
                50,
                390,
                "The table above shows all observations in the same unit.",
            ),
        ]);
        for (x, top) in [(40, 630), (200, 630), (350, 590), (500, 630)] {
            ops.push(Operation::new("m", vec![x.into(), 470.into()]));
            ops.push(Operation::new("l", vec![x.into(), top.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        for y in [470, 510, 550, 590, 630] {
            ops.push(Operation::new("m", vec![40.into(), y.into()]));
            ops.push(Operation::new("l", vec![500.into(), y.into()]));
            ops.push(Operation::new("S", vec![]));
        }
        let md = super::super::extract(&pdf(vec![ops], None))
            .unwrap()
            .markdown;
        assert!(
            md.contains(
                "|Year|Readings · Start|Readings · End|\n|---|---|---|\n|2024|23|56|\n|2025|56|82|"
            ),
            "{md}"
        );
    }

    #[test]
    fn whole_paragraphs_at_opposite_column_edges_can_form_one_sentence() {
        let last = "The sum of all items can be expressed as the total of";
        let first = "the purchases and taxes applicable to the transaction.";
        assert!(column_continuation(last, first));
        assert!(!column_continuation("A caption", first));
        assert!(!column_continuation(
            last,
            "A new sentence begins in the second column."
        ));
        assert!(!column_continuation(&format!("{last}."), first));
        assert!(!column_continuation(&format!("- {last}"), first));
    }

    /// Text runs at `(x, y)` in 12pt Helvetica.
    fn runs_at(cells: &[(i64, i64, &str)]) -> Vec<Operation> {
        cells
            .iter()
            .flat_map(|&(x, y, value)| text("F1", 12, x, y, value))
            .collect()
    }

    /// Four lines of running text from `top`, 15pt apart (1.25 em).
    fn prose_from(top: i64) -> Vec<Operation> {
        runs_at(&[
            (
                40,
                top,
                "The plans below differ in price, storage and the support they",
            ),
            (
                40,
                top - 15,
                "include. Each plan can be changed at the end of any month, and",
            ),
            (
                40,
                top - 30,
                "a change takes effect on the first day of the following month",
            ),
            (
                40,
                top - 45,
                "without any charge for the switch itself or for the new plan.",
            ),
        ])
    }

    /// The borderless tables the detector finds on one authored page.
    fn borderless(page: Vec<Operation>) -> Vec<String> {
        let bytes = pdf(vec![page], None);
        let items = pdf_inspector::extract_text_with_positions_mem(&bytes)
            .unwrap()
            .into_iter()
            .filter(|i| matches!(i.item_type, ItemType::Text) && !i.text.trim().is_empty())
            .collect();
        let lines = lines(items);
        unruled::find(
            &lines,
            unruled::prose_pitch(&lines),
            &[],
            None,
            &Vocab::default(),
        )
        .into_iter()
        .map(|table| table.markdown)
        .collect()
    }

    #[test]
    fn wrapped_top_aligned_cells_without_rules_are_rows_by_their_spacing() {
        // Each cell's lines follow at the running text's pitch (15pt); rows
        // are 6pt further apart. The header cells wrap too, and a note a
        // paragraph below starts at the first column without being a row.
        let mut page = prose_from(740);
        page.extend(runs_at(&[
            (200, 650, "Monthly"),
            (300, 650, "Storage"),
            (400, 650, "Support"),
            (200, 635, "fee"),
            (300, 635, "included"),
            (40, 614, "Starter plan for"),
            (200, 614, "9 EUR"),
            (300, 614, "10 GB"),
            (400, 614, "Email"),
            (40, 599, "small teams"),
            (40, 578, "Growth"),
            (200, 578, "29 EUR"),
            (300, 578, "100 GB"),
            (400, 578, "Chat and"),
            (400, 563, "email"),
            (40, 542, "Enterprise"),
            (200, 542, "Custom"),
            (300, 542, "Unlimited"),
            (400, 542, "Phone"),
            (40, 527, "agreement"),
            (40, 491, "Prices exclude tax."),
        ]));
        let markdown = super::super::extract(&pdf(vec![page], None))
            .unwrap()
            .markdown;
        assert!(
            markdown.contains(
                "for the new plan.\n\n\
                 ||Monthly fee|Storage included|Support|\n\
                 |---|---|---|---|\n\
                 |Starter plan for small teams|9 EUR|10 GB|Email|\n\
                 |Growth|29 EUR|100 GB|Chat and email|\n\
                 |Enterprise agreement|Custom|Unlimited|Phone|\n\nPrices exclude tax."
            ),
            "{markdown}"
        );
    }

    #[test]
    fn centred_rows_whose_labels_always_wrap_keep_their_label_column() {
        // No running text gives a pitch: a value centred between a label's
        // two lines shows they are one cell. No label shares a baseline with
        // the values, so the label column comes from the lines between them.
        let mut page = text("F2", 18, 40, 770, "Climate by region");
        page.extend(runs_at(&[
            (40, 740, "Measured over ten years at regional stations."),
            // A caption just above the table keeps to its first column.
            (40, 718, "Regional averages"),
            (220, 700, "North"),
            (320, 700, "South"),
            (420, 700, "East"),
            (40, 680, "Annual rainfall"),
            (220, 673, "812"),
            (320, 673, "640"),
            (420, 673, "455"),
            (40, 666, "in millimetres"),
            (40, 646, "Days of frost"),
            (220, 639, "31"),
            (320, 639, "18"),
            (420, 639, "9"),
            (40, 632, "per winter"),
            (40, 612, "Mean summer"),
            (220, 605, "17"),
            (320, 605, "21"),
            (420, 605, "24"),
            (40, 598, "temperature"),
            (40, 560, "Stations report every hour."),
        ]));
        let markdown = super::super::extract(&pdf(vec![page], None))
            .unwrap()
            .markdown;
        assert!(
            markdown.contains(
                "regional stations.\n\nRegional averages\n\n\
                 ||North|South|East|\n\
                 |---|---|---|---|\n\
                 |Annual rainfall in millimetres|812|640|455|\n\
                 |Days of frost per winter|31|18|9|\n\
                 |Mean summer temperature|17|21|24|\n\nStations report every hour."
            ),
            "{markdown}"
        );
    }

    #[test]
    fn a_small_cells_pitch_a_pixel_off_is_still_one_cell() {
        // A browser sets lines on whole pixels: in 9pt text one cell's line
        // pitch measures 10.5pt and another's 11.2pt, more than 6% apart.
        let mut page = Vec::new();
        let mut put = |x: f32, y: f32, value: &str| {
            page.extend([
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec![Object::Name(b"F1".to_vec()), 9.into()]),
                Operation::new("Td", vec![x.into(), y.into()]),
                Operation::new("Tj", vec![Object::string_literal(value)]),
                Operation::new("ET", vec![]),
            ])
        };
        for (x, value) in [(200., "Grade"), (300., "Width"), (400., "Depth")] {
            put(x, 700., value);
        }
        for (top, step, label, values) in [
            (680., 10.5, ["Oak board", "planed"], ["A", "180", "22"]),
            (655.5, 11.2, ["Pine strip", "rough sawn"], ["B", "95", "19"]),
            (630.3, 10.5, ["Ash panel", "kiln dried"], ["A", "240", "28"]),
        ] {
            put(40., top, label[0]);
            put(40., top - step, label[1]);
            for (x, value) in [200., 300., 400.].into_iter().zip(values) {
                put(x, top - step / 2., value);
            }
        }
        assert_eq!(
            borderless(page),
            [
                "||Grade|Width|Depth|\n|---|---|---|---|\n|Oak board planed|A|180|22|\n|Pine strip rough sawn|B|95|19|\n|Ash panel kiln dried|A|240|28|"
            ]
        );
    }

    #[test]
    fn side_by_side_paragraphs_are_not_a_borderless_table() {
        // Three columns of running text, their paragraphs a few points
        // apart and starting at different heights: aligned stretches of text
        // with gutters, but cells that read as sentences.
        let mut page = Vec::new();
        for (column, x, lengths) in [(0, 40, [4, 3, 5]), (1, 220, [3, 5, 4]), (2, 400, [5, 4, 3])] {
            let mut y = 720 - column * 8;
            for (paragraph, length) in lengths.into_iter().enumerate() {
                for line in 0..length {
                    let words = [
                        "harbour lanterns glow late",
                        "over quiet copper roofs",
                        "while the morning tide",
                        "turns along the old wall",
                    ];
                    page.extend(text(
                        "F1",
                        12,
                        x,
                        y,
                        words[(paragraph + line + column as usize) % 4],
                    ));
                    y -= 14;
                }
                y -= 8;
            }
        }
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn rows_of_single_lines_are_left_to_the_page_reader() {
        // No cell of the grid wraps, so nothing in it shows which spacing is
        // a cell's own (the note below, at the text's pitch, is no row):
        // the page reader's alignment-based tables cover such grids.
        let mut page = prose_from(760);
        for row in 0..6 {
            let y = 680 - row * 21;
            page.extend(runs_at(&[
                (40, y, "Item"),
                (200, y, "North"),
                (300, y, "South"),
                (400, y, "East"),
            ]));
        }
        page.extend(runs_at(&[(40, 554, "Values are"), (40, 539, "rounded.")]));
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    /// Centred rows as in `centred_rows_whose_labels_always_wrap_keep_their_label_column`,
    /// without the caption and the paragraphs around: the header, then rows
    /// whose two-line labels start at `top` and step 34pt down.
    fn centred(rows: &[(&str, &str, [&str; 3])]) -> Vec<Operation> {
        let mut page = runs_at(&[(220, 700, "North"), (320, 700, "South"), (420, 700, "East")]);
        for (index, (first, second, values)) in rows.iter().enumerate() {
            let top = 680 - 34 * index as i64;
            page.extend(runs_at(&[(40, top, first), (40, top - 14, second)]));
            for (x, value) in [220, 320, 420].into_iter().zip(values) {
                page.extend(runs_at(&[(x, top - 7, value)]));
            }
        }
        page
    }

    const RAINFALL: (&str, &str, [&str; 3]) =
        ("Annual rainfall", "in millimetres", ["812", "640", "455"]);
    const FROST: (&str, &str, [&str; 3]) = ("Days of frost", "per winter", ["31", "18", "9"]);
    const SUMMER: (&str, &str, [&str; 3]) = ("Mean summer", "temperature", ["17", "21", "24"]);

    #[test]
    fn a_borderless_table_needs_three_rows_each_of_two_cells() {
        // The rows of the centred example are found, but a row of a lone
        // label (a heading or a stray line) is no row.
        assert_eq!(borderless(centred(&[RAINFALL, FROST, SUMMER])).len(), 1);
        let closed = ("Closed for", "the winter", ["", "", ""]);
        assert_eq!(
            borderless(centred(&[RAINFALL, closed, FROST, SUMMER])),
            Vec::<String>::new()
        );
        // A header and one row are not enough either.
        let mut page = prose_from(780);
        page.extend(runs_at(&[
            (40, 690, "Plan"),
            (200, 690, "Monthly"),
            (300, 690, "Storage"),
            (400, 690, "Support"),
            (40, 669, "Starter plan for"),
            (200, 669, "9 EUR"),
            (300, 669, "10 GB"),
            (400, 669, "Email"),
            (40, 654, "small teams"),
        ]));
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn rows_of_two_cells_under_a_wide_header_are_not_a_table() {
        // Only the header fills three cells; each row below fills two.
        let mut page = prose_from(780);
        page.extend(runs_at(&[
            (40, 690, "Station"),
            (220, 690, "Mean"),
            (320, 690, "Peak"),
            (420, 690, "Days of"),
            (40, 675, "name"),
            (220, 675, "rain"),
            (320, 675, "wind"),
            (420, 675, "frost"),
            (40, 654, "North"),
            (220, 654, "812"),
            (40, 639, "ridge"),
            (40, 618, "South"),
            (320, 618, "41"),
            (40, 603, "valley"),
            (40, 582, "East"),
            (420, 582, "9"),
            (40, 567, "coast"),
        ]));
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn cells_that_read_as_paragraphs_are_not_a_borderless_table() {
        // Two of every row's four cells hold a sentence of 13 words or more.
        let mut page = prose_from(780);
        page.extend(runs_at(&[
            (160, 690, "Free plan"),
            (330, 690, "Pro plan"),
            (500, 690, "Price"),
        ]));
        for (top, label, free, pro, price) in [
            (
                669,
                "Members",
                [
                    "Five members can open",
                    "and edit shared files",
                    "from any of their devices",
                ],
                [
                    "Fifty members can open",
                    "and edit shared files",
                    "with history of every day",
                ],
                "9 EUR",
            ),
            (
                618,
                "Storage",
                [
                    "Ten gigabytes of space",
                    "for all the files the",
                    "team keeps in the folders",
                ],
                [
                    "One terabyte of space",
                    "for all the files the",
                    "team keeps in the folders",
                ],
                "19 EUR",
            ),
            (
                567,
                "Support",
                [
                    "Support by email within",
                    "two working days of the",
                    "first message from a user",
                ],
                [
                    "Support by phone within",
                    "two working hours of the",
                    "first message from a user",
                ],
                "29 EUR",
            ),
        ] {
            for (line, (free, pro)) in free.into_iter().zip(pro).enumerate() {
                let y = top - 15 * line as i64;
                page.extend(runs_at(&[(160, y, free), (330, y, pro)]));
            }
            page.extend(runs_at(&[(40, top - 15, label), (500, top - 15, price)]));
        }
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn a_cell_spanning_two_rows_declines_the_table() {
        // The note's two lines overlap the rows of both Alpha and Beta.
        let mut page = prose_from(780);
        page.extend(runs_at(&[
            (200, 690, "Group"),
            (300, 690, "Score"),
            (400, 690, "Note"),
            (40, 669, "Alpha"),
            (200, 669, "A"),
            (300, 669, "12"),
            (400, 666, "Both joined"),
            (400, 651, "in March"),
            (40, 648, "Beta"),
            (200, 648, "A"),
            (300, 648, "15"),
            (40, 627, "Gamma"),
            (200, 627, "B"),
            (300, 627, "9"),
            (400, 627, "New"),
            (40, 606, "Delta"),
            (200, 606, "B"),
            (300, 606, "11"),
            (400, 606, "New"),
        ]));
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn cells_whose_left_edges_drift_do_not_make_columns() {
        // The counts are centred: their left edges drift with their width
        // and no two rows share one. Taken as no column of its own, each
        // count would join the kind beside it ("Hard 7"); too few cells start
        // at a shared edge to tell the columns apart.
        let mut page = prose_from(780);
        page.extend(runs_at(&[
            (200, 690, "Kind"),
            (304, 690, "Count"),
            (400, 690, "Grade"),
        ]));
        for (top, label, kind, (x, count), grade) in [
            (669, ["Oak board", "planed"], "Hard", (330, "7"), "A"),
            (633, ["Pine strip", "rough"], "Soft", (324, "12"), "B"),
            (597, ["Ash panel", "dried"], "Hard", (318, "123"), "A"),
            (561, ["Elm beam", "oiled"], "Hard", (312, "1234"), "C"),
        ] {
            page.extend(runs_at(&[
                (40, top, label[0]),
                (200, top, kind),
                (x, top, count),
                (400, top, grade),
                (40, top - 15, label[1]),
            ]));
        }
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn columns_without_a_clear_gutter_are_not_a_borderless_table() {
        // Every gap between cells is 1.5 em: words of a line can be as far
        // apart. ("Oak" is 22pt wide at 12pt, "X" and "A" 8pt.)
        let mut page = runs_at(&[(80, 700, "A"), (106, 700, "B"), (132, 700, "C")]);
        for (index, (first, second)) in [("Oak", "red"), ("Ash", "dry"), ("Elm", "wet")]
            .into_iter()
            .enumerate()
        {
            let top = 680 - 34 * index as i64;
            page.extend(runs_at(&[
                (40, top, first),
                (40, top - 14, second),
                (80, top - 7, "X"),
                (106, top - 7, "X"),
                (132, top - 7, "X"),
            ]));
        }
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    #[test]
    fn a_row_step_between_a_cells_pitch_and_a_rows_is_no_evidence() {
        // Rows 16pt apart against a 15pt line pitch: neither the same cell
        // nor clearly a new row.
        let mut page = prose_from(760);
        page.extend(runs_at(&[
            (40, 680, "Starter plan for"),
            (200, 680, "9 EUR"),
            (300, 680, "10 GB"),
            (400, 680, "Email"),
            (40, 665, "small teams"),
            (40, 649, "Growth"),
            (200, 649, "29 EUR"),
            (300, 649, "100 GB"),
            (400, 649, "Chat and"),
            (400, 634, "email"),
            (40, 618, "Enterprise"),
            (200, 618, "Custom"),
            (300, 618, "Unlimited"),
            (400, 618, "Phone"),
        ]));
        assert_eq!(borderless(page), Vec::<String>::new());
    }

    /// A résumé after a two-column template: a contact sidebar at x 30 and
    /// the main column at x 220, the main column `shift` points lower (none
    /// puts the name and the first section's title on one baseline).
    fn resume(shift: i64) -> Vec<Operation> {
        let mut page = text("F2", 20, 30, 740, "JANE DOE");
        page.extend(text("F1", 11, 30, 720, "Software Engineer"));
        page.extend(text("F2", 10, 30, 680, "CONTACT"));
        for (index, line) in ["jane@example.com", "+1 555 0100", "San Francisco, CA"]
            .into_iter()
            .enumerate()
        {
            page.extend(text("F1", 9, 30, 662 - 14 * index as i64, line));
        }
        page.extend(text("F2", 10, 30, 600, "SKILLS"));
        for (index, line) in [
            "Rust, Go, Python",
            "Distributed systems",
            "Kubernetes",
            "SQL",
        ]
        .into_iter()
        .enumerate()
        {
            page.extend(text("F1", 9, 30, 582 - 14 * index as i64, line));
        }
        let y = 740 - shift;
        page.extend(text("F2", 13, 220, y, "EXPERIENCE"));
        page.extend(text("F2", 11, 220, y - 24, "Senior Engineer, Acme Corp"));
        page.extend(text("F1", 9, 220, y - 38, "2021 - Present"));
        page.extend(text(
            "F1",
            10,
            220,
            y - 55,
            "Led the migration of a monolith to services, reducing deploy times by sixty",
        ));
        page.extend(text(
            "F1",
            10,
            220,
            y - 70,
            "percent and improving reliability across the platform.",
        ));
        page.extend(text("F2", 13, 220, y - 130, "EDUCATION"));
        page.extend(text(
            "F2",
            11,
            220,
            y - 154,
            "B.S. Computer Science, State University",
        ));
        page.extend(text("F1", 9, 220, y - 168, "2013 - 2017"));
        page
    }

    #[test]
    fn a_sidebar_beside_the_main_column_reads_before_it() {
        for shift in [0, 7] {
            let markdown = layout_page(resume(shift)).unwrap_or_else(|| panic!("shift {shift}"));
            let at = |text: &str| {
                markdown
                    .find(text)
                    .unwrap_or_else(|| panic!("{text:?} missing (shift {shift}):\n{markdown}"))
            };
            assert!(markdown.starts_with("# **JANE DOE**\n\n"), "{markdown}");
            assert!(!markdown.contains("JANE DOE EXPERIENCE"), "{markdown}");
            assert!(markdown.contains("sixty percent"), "{markdown}");
            // The sidebar, top to bottom, then the main column.
            let order = [
                "JANE DOE",
                "Software Engineer",
                "CONTACT",
                "jane@example.com",
                "SKILLS",
                "Kubernetes",
                "SQL",
                "EXPERIENCE",
                "Senior Engineer",
                "sixty percent",
                "EDUCATION",
                "2013 - 2017",
            ];
            for pair in order.windows(2) {
                assert!(
                    at(pair[0]) < at(pair[1]),
                    "{pair:?} (shift {shift}):\n{markdown}"
                );
            }
        }
    }

    /// Running text set `lines` lines from `top` at `x`, 13pt apart in a
    /// 10pt face, each line six words of `words` taken in turn.
    fn column(x: i64, top: i64, lines: usize, words: &[&str]) -> Vec<Operation> {
        (0..lines)
            .flat_map(|line| {
                let start = line * 6 % words.len();
                let value = (0..6)
                    .map(|n| words[(start + n) % words.len()])
                    .collect::<Vec<_>>()
                    .join(" ");
                text("F1", 10, x, top - 13 * line as i64, &value)
            })
            .collect()
    }

    const LEFT: [&str; 7] = [
        "harbour", "lanterns", "glow", "late", "over", "quiet", "roofs",
    ];
    const RIGHT: [&str; 7] = ["morning", "tides", "turn", "along", "the", "stone", "wall"];

    #[test]
    fn two_columns_of_text_under_a_title_read_one_column_after_the_other() {
        // The columns share their baselines, a gutter of 40pt between them,
        // under a title across both.
        let mut page = text(
            "F2",
            18,
            60,
            760,
            "Reading order across two columns of running text",
        );
        page.extend(column(40, 730, 8, &LEFT));
        page.extend(column(320, 730, 8, &RIGHT));
        let markdown = layout_page(page).expect("the page divides");
        let blocks: Vec<&str> = markdown.split("\n\n").collect();
        assert_eq!(blocks.len(), 3, "{markdown}");
        assert!(blocks[0].starts_with("# **Reading order"), "{markdown}");
        assert!(
            blocks[1].starts_with("harbour lanterns") && !blocks[1].contains("morning"),
            "{markdown}"
        );
        assert!(
            blocks[2].starts_with("morning tides") && !blocks[2].contains("harbour"),
            "{markdown}"
        );
    }

    /// Justified text in a 160pt column at `x`: `lines` lines from `top`,
    /// 13pt apart in a 10pt face, four words of `words` a line spread over
    /// the column, each word a run of its own, as a narrow justified column
    /// is printed.
    fn justified(x: i64, top: i64, lines: usize, words: &[&str]) -> Vec<Operation> {
        // Helvetica's advances of the lower-case letters, in thousandths of
        // an em.
        const ADVANCES: [f32; 26] = [
            556., 556., 500., 556., 556., 278., 556., 556., 222., 222., 500., 222., 833., 556.,
            556., 556., 556., 333., 500., 278., 556., 500., 722., 500., 500., 500.,
        ];
        let width = |word: &str| {
            word.bytes()
                .map(|b| ADVANCES[(b - b'a') as usize] / 100.)
                .sum::<f32>()
        };
        let mut page = Vec::new();
        for line in 0..lines {
            let row: Vec<&str> = (0..4)
                .map(|n| words[(line * 4 + n) % words.len()])
                .collect();
            let gap = (160. - row.iter().map(|word| width(word)).sum::<f32>()) / 3.;
            let mut at = x as f32;
            for word in row {
                page.extend(text(
                    "F1",
                    10,
                    at.round() as i64,
                    top - 13 * line as i64,
                    word,
                ));
                at += width(word) + gap;
            }
        }
        page
    }

    #[test]
    fn justified_newspaper_columns_read_column_by_column() {
        // Three columns 24pt apart whose word runs share baselines: read
        // across, each line would run on into the next column's.
        let mut page = justified(
            40,
            740,
            10,
            &["cedar", "meadow", "ember", "canvas", "marble"],
        );
        page.extend(justified(
            224,
            740,
            10,
            &["harbor", "thread", "summit", "willow", "lantern"],
        ));
        page.extend(justified(
            408,
            740,
            10,
            &["copper", "maple", "window", "falcon", "pocket"],
        ));
        let markdown = layout_page(page).expect("the page divides");
        let blocks: Vec<&str> = markdown.split("\n\n").collect();
        assert_eq!(blocks.len(), 3, "{markdown}");
        assert!(
            blocks[0].starts_with("cedar meadow ember canvas marble cedar"),
            "{markdown}"
        );
        assert!(
            blocks[1].starts_with("harbor thread summit willow lantern harbor"),
            "{markdown}"
        );
        assert!(
            blocks[2].starts_with("copper maple window falcon pocket copper"),
            "{markdown}"
        );
    }

    #[test]
    fn a_grid_of_cards_reads_row_by_row() {
        // Two rows of two cards, each a title and three lines of text,
        // a card's lines starting at its row's height: a row's cards read
        // before the next row's.
        let mut page = Vec::new();
        for (row, top) in [(0, 740), (1, 640)] {
            for (card, x) in [(0, 40), (1, 320)] {
                page.extend(text(
                    "F2",
                    12,
                    x,
                    top,
                    &format!("Card {}", row * 2 + card + 1),
                ));
                page.extend(column(
                    x,
                    top - 18,
                    3,
                    if card == 0 { &LEFT } else { &RIGHT },
                ));
            }
        }
        let markdown = layout_page(page).expect("the page divides");
        let at = |text: &str| {
            markdown
                .find(text)
                .unwrap_or_else(|| panic!("{text}: {markdown}"))
        };
        assert!(at("Card 1") < at("Card 2"), "{markdown}");
        assert!(at("Card 2") < at("Card 3"), "{markdown}");
        assert!(at("Card 3") < at("Card 4"), "{markdown}");
    }

    #[test]
    fn a_borderless_table_whose_cells_wrap_is_not_cut_into_columns() {
        // Three columns of top-aligned cells sharing baselines, a cell
        // wrapping in each row: rows, not columns of text.
        let mut page = prose_from(760);
        for (row, label) in ["Starter plan", "Growth plan", "Enterprise plan"]
            .into_iter()
            .enumerate()
        {
            let y = 680 - 36 * row as i64;
            page.extend(runs_at(&[
                (40, y, label),
                (200, y, "Billed every"),
                (200, y - 15, "month"),
                (360, y, "Email and chat"),
                (360, y - 15, "support"),
            ]));
        }
        let markdown = super::super::extract(&pdf(vec![page], None))
            .unwrap()
            .markdown;
        assert!(
            markdown.contains("|Starter plan|Billed every month|Email and chat support|"),
            "{markdown}"
        );
    }

    #[test]
    fn a_key_value_list_or_a_caption_beside_text_does_not_divide_the_page() {
        // Labels and values on shared baselines: a list, not two columns.
        let mut page = Vec::new();
        for (row, (label, value)) in [
            ("Name", "Jane Doe"),
            ("Address", "1 Main Street, Springfield"),
            ("Phone", "555 0100"),
            ("Email", "jane@example.com"),
            ("Born", "1990"),
            ("City", "Springfield"),
            ("Team", "Platform"),
            ("Role", "Engineer"),
        ]
        .into_iter()
        .enumerate()
        {
            let y = 720 - 16 * row as i64;
            page.extend(runs_at(&[(40, y, label), (200, y, value)]));
        }
        assert_eq!(layout_page(page), None);
        // A one-line caption beside running text stands beside no column.
        let mut page = column(40, 730, 8, &LEFT);
        page.extend(text("F1", 9, 400, 704, "Figure 1: a lantern"));
        assert_eq!(layout_page(page), None);
    }

    #[test]
    fn adjacent_italic_base_and_script_runs_share_one_emphasis_span() {
        let italic = Style {
            bold: false,
            italic: true,
            underline: false,
            strike: false,
            code: false,
            script: 0,
        };
        let italic_sub = Style {
            script: -1,
            ..italic
        };
        let italic_sup = Style {
            script: 1,
            ..italic
        };
        let italic_ul = Style {
            underline: true,
            ..italic
        };
        let runs = vec![
            Run {
                text: "W".into(),
                style: italic,
                link: None,
            },
            Run {
                text: "0".into(),
                style: italic_sub,
                link: None,
            },
        ];
        assert_eq!(markdown(&runs), "*W<sub>0</sub>*");
        let runs = vec![
            Run {
                text: "p".into(),
                style: italic,
                link: None,
            },
            Run {
                text: "IO".into(),
                style: italic_sup,
                link: None,
            },
            Run {
                text: "θ".into(),
                style: italic_sub,
                link: None,
            },
        ];
        assert_eq!(markdown(&runs), "*p<sup>IO</sup><sub>θ</sub>*");
        let runs = vec![
            Run {
                text: "e".into(),
                style: italic_ul,
                link: None,
            },
            Run {
                text: "2".into(),
                style: italic_sup,
                link: None,
            },
        ];
        assert_eq!(markdown(&runs), "*<u>e</u><sup>2</sup>*");
    }

    #[test]
    fn bound_endings_repair_line_breaks_but_keep_compounds_and_short_fragments() {
        let text = "A recog- nized claim and an orga- nisation. Keep self- nized and ab- nise.";
        let vocabulary = HashSet::new();
        let out = super::super::dehyphenate_markdown(text, &vocabulary, &vocabulary, &vocabulary);
        assert_eq!(
            out,
            "A recognized claim and an organisation. Keep self- nized and ab- nise."
        );
    }

    #[test]
    fn document_wide_dehyphenation_rejoins_attested_inline_and_column_breaks_only() {
        let p1 = "Neural translation models use pre-training extensively.\n\nWe eval- uate compro-\n\nmises, computa- tional segmenta-\n\ntion, and pre-\n\ntraining. Models are evalu-\n ated for relia- bility and produce better re- sult details.";
        let p2 = "Such compromises improve evaluate results and bet-\n ter detail metrics. Keep blor- plex, ad- tion, short- and long-term, and com-\n\nuse untouched.";
        let mut words = HashSet::new();
        let mut hyphenated = HashSet::new();
        super::super::collect_page_vocab(p1, &mut words, &mut hyphenated);
        super::super::collect_page_vocab(p2, &mut words, &mut hyphenated);
        let stems = super::super::collect_doc_stems(&words);
        let fixed1 = super::super::rejoin_hyphenated_paragraphs(
            &super::super::dehyphenate_markdown(p1, &words, &stems, &hyphenated),
            &words,
            &stems,
            &hyphenated,
        );
        let fixed2 = super::super::rejoin_hyphenated_paragraphs(
            &super::super::dehyphenate_markdown(p2, &words, &stems, &hyphenated),
            &words,
            &stems,
            &hyphenated,
        );
        assert_eq!(
            fixed1,
            "Neural translation models use pre-training extensively.\n\nWe evaluate compromises, computational segmentation, and pre-training. Models are evaluated for reliability and produce better result details."
        );
        assert!(fixed2.contains("better detail metrics"), "{fixed2}");
        assert!(fixed2.contains("blor- plex"), "{fixed2}");
        assert!(fixed2.contains("ad- tion"), "{fixed2}");
        assert!(fixed2.contains("short- and long-term"), "{fixed2}");
        assert!(fixed2.contains("com-\n\nuse"), "{fixed2}");
    }

    #[test]
    fn secondary_body_size_is_not_promoted_to_heading_tier() {
        let mut ops = Vec::new();
        ops.extend(text("F2", 18, 72, 740, "Paper Title on Cryptography"));
        ops.extend(text("F2", 15, 72, 700, "1 Introduction"));
        // 9pt abstract slightly outnumbers 12pt body prose on a 1-page excerpt.
        for i in 0..15 {
            ops.extend(text(
                "F1",
                9,
                72,
                660 - i * 12,
                "This abstract describes fast arithmetic over optimal extension fields in detail.",
            ));
        }
        for i in 0..12 {
            ops.extend(text(
                "F1",
                12,
                72,
                440 - i * 16,
                "Elliptic curve cryptosystems rely on finite field arithmetic in modern software.",
            ));
        }
        let bytes = pdf(vec![ops], None);
        let md = super::super::extract(&bytes).unwrap().markdown;
        assert!(md.contains("# **Paper Title on Cryptography**"), "{md}");
        assert!(md.contains("## **1 Introduction**"), "{md}");
        assert!(
            !md.contains("### Elliptic curve"),
            "12pt secondary prose must not render as a heading: {md}"
        );
        assert!(md.contains("Elliptic curve cryptosystems"), "{md}");
    }
}
