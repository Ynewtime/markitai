//! EPUB: XHTML chapters in spine order, concatenated into one document with
//! chapter-scoped anchors so intra-book navigation survives.

use crate::error::ConvertError;
use crate::model::{
    AnchorId, Block, CellSlot, Document, ImageSource, Inline, LinkTarget, Note,
    inlines_to_plain_text,
};
use crate::package::limits;
use crate::package::xml::Element;
use crate::package::{Package, path};
use crate::shared::assets::{AssetSink, media_type_for};
use crate::shared::html::{HtmlCtx, Stylesheet};
use crate::shared::text::{clean_text, collapse_ws};
use crate::shared::uri::is_absolute_uri;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub fn parse(bytes: &[u8]) -> Result<Document, ConvertError> {
    let pkg = RefCell::new(Package::open(bytes)?);

    let container = pkg.borrow_mut().required_xml_part("META-INF/container.xml")?;
    let opf_path = select_opf_rootfile(&container)
        .ok_or_else(|| ConvertError::malformed_part("META-INF/container.xml", "no rootfile entry"))?
        .to_string();

    let opf = pkg.borrow_mut().required_xml_part(&opf_path)?;

    let mut doc = Document::default();
    if let Some(title) = opf.descendants_any("title").next().map(|t| t.text()) {
        let title = title.trim().to_string();
        if !title.is_empty() {
            doc.blocks.push(Block::heading(1, vec![Inline::plain(title)]));
        }
    }

    let mut manifest: HashMap<String, (String, String)> = HashMap::new();
    for item in opf.descendants_any("item") {
        if let (Some(id), Some(href)) = (item.attr_any("id"), item.attr_any("href")) {
            let media = item.attr_any("media-type").unwrap_or("").to_string();
            manifest.insert(id.to_string(), (href.to_string(), media));
        }
    }

    // Every spine part in spine order: non-linear items are auxiliary but
    // still publication content, and unusable parts degrade at parse time.
    // Intra-book links target these; links to any other resource stay
    // Relative.
    // A part holds one position in a reading order, and each repeat would
    // cost another parse of it and another copy of its anchor.
    let mut spine_entries = 0usize;
    let mut spine_paths: Vec<String> = Vec::new();
    let mut spine_parts: HashSet<String> = HashSet::new();
    for href in opf
        .descendants_any("itemref")
        .filter_map(|ir| ir.attr_any("idref"))
        .filter_map(|idref| manifest.get(idref))
        .map(|(href, _)| href.as_str())
    {
        spine_entries += 1;
        let target = match path::resolve(&opf_path, href) {
            Ok(t) => t,
            Err(e) => {
                log::warn!("skipping chapter with unresolvable href {href:?}: {e}");
                continue;
            }
        };
        if spine_parts.insert(target.path.clone()) {
            spine_paths.push(target.path);
        }
    }

    let assets = RefCell::new(AssetSink::new());
    let notes = RefCell::new(Vec::new());
    let cover_at = doc.blocks.len();
    let mut css_cache: HashMap<String, Option<String>> = HashMap::new();
    let mut svg_budget = SvgBudget::default();
    let mut converted = 0usize;
    for chapter_path in &spine_paths {
        let Some(tree) = pkg.borrow_mut().optional_xml_part(chapter_path)? else {
            log::warn!("skipping unusable chapter {chapter_path}");
            continue;
        };
        let ctx = ChapterCtx {
            pkg: &pkg,
            assets: &assets,
            chapter_path: chapter_path.clone(),
            spine_parts: &spine_parts,
            notes: &notes,
        };
        if let Some(body) = tree
            .child_elems()
            .find(|e| e.local == "html")
            .and_then(|h| h.child_elems().find(|e| e.local == "body"))
        {
            let css = chapter_stylesheet(&tree, chapter_path, &pkg, &mut css_cache)?;
            // Chapter-start anchor: renders only when a link targets this chapter.
            doc.blocks.push(Block::Paragraph(vec![Inline::Anchor(chapter_path.clone())]));
            doc.blocks.extend(crate::shared::html::to_blocks(body, &css, &ctx)?);
            converted += 1;
            continue;
        }
        if let Some(svg) = tree.child_elems().find(|e| e.local == "svg") {
            let css = chapter_stylesheet(&tree, chapter_path, &pkg, &mut css_cache)?;
            let svg_chapter = svg_chapter_blocks(svg, &css, &ctx, &mut svg_budget)?;
            doc.blocks.push(Block::Paragraph(vec![Inline::Anchor(chapter_path.clone())]));
            if !svg_chapter.has_visible_content {
                // Pure vector SVG spine item with no extractable visible text,
                // embedded image, or foreignObject content (metadata-only
                // `<title>`/`<desc>` does not suppress fallback): retain the SVG
                // document itself as an image asset.
                if let Some(bytes) = pkg.borrow_mut().optional_part(chapter_path)? {
                    let id = assets.borrow_mut().add(
                        "image/svg+xml".into(),
                        chapter_path.clone(),
                        &bytes,
                    )?;
                    doc.blocks.push(Block::Paragraph(vec![Inline::Image {
                        alt: svg_chapter.metadata_labels.join(" "),
                        source: ImageSource::Asset(id),
                    }]));
                } else {
                    doc.blocks.extend(svg_chapter.blocks);
                }
            } else {
                doc.blocks.extend(svg_chapter.blocks);
            }
            converted += 1;
            continue;
        }
        log::warn!("skipping chapter {chapter_path}: no body or svg element");
    }
    if spine_entries > 0 && converted == 0 {
        return Err(ConvertError::malformed("no chapter in the book could be read"));
    }
    // markitai: a cover the package names (EPUB 3's `cover-image` item, EPUB
    // 2's `<meta name="cover">`) that no page shows comes first, as a
    // reader's library shows it.
    if let Some(cover) = opf_cover(&opf, &manifest)
        && let Ok(target) = path::resolve(&opf_path, cover)
        && !assets.borrow().contains_part(&target.path)
        && let Some(bytes) = pkg.borrow_mut().optional_part(&target.path)?
    {
        let media = media_type_for(&target.path);
        let id = assets.borrow_mut().add(media, target.path, &bytes)?;
        doc.blocks.insert(
            cover_at,
            Block::Paragraph(vec![Inline::Image {
                alt: "Cover".into(),
                source: ImageSource::Asset(id),
            }]),
        );
    }

    doc.assets = std::mem::take(&mut assets.borrow_mut().assets);
    doc.notes = notes.into_inner();
    // markitai: a short link to a note (`<a href="#fn1">1</a>`) is its
    // reference mark, whatever the markup calls it. Notes are numbered
    // through the book in reading order: their chapter-scoped anchors
    // (`EPUB/text/ch001.xhtml#fn1`) are no label for a reader.
    let ids: HashMap<String, String> = doc
        .notes
        .iter()
        .enumerate()
        .map(|(n, note)| (note.id.clone(), (n + 1).to_string()))
        .collect();
    if !ids.is_empty() {
        for note in &mut doc.notes {
            note.id = ids[&note.id].clone();
        }
        mark_note_refs(&mut doc.blocks, &ids);
        for note in &mut doc.notes {
            mark_note_refs(&mut note.blocks, &ids);
        }
    }
    Ok(doc)
}

/// markitai: pick the OPF package `<rootfile>` from `META-INF/container.xml`:
/// prefer the first entry carrying `media-type="application/oebps-package+xml"`,
/// falling back to the first `<rootfile>` with a non-empty `full-path` only
/// when none specifies that media type.
fn select_opf_rootfile(container: &Element) -> Option<&str> {
    let mut fallback: Option<&str> = None;
    for rootfile in container.descendants_any("rootfile") {
        let Some(full_path) =
            rootfile.attr_any("full-path").map(str::trim).filter(|path| !path.is_empty())
        else {
            continue;
        };
        if rootfile
            .attr_any("media-type")
            .is_some_and(|mt| mt.trim().eq_ignore_ascii_case("application/oebps-package+xml"))
        {
            return Some(full_path);
        }
        if fallback.is_none() {
            fallback = Some(full_path);
        }
    }
    fallback
}

/// markitai: cumulative cap on duplicated inherited link-target bytes across
/// SVG spine chapters so a single `<a>` with a large URL enclosing tens of
/// thousands of `<text>` elements cannot amplify into gigabytes of link clones.
const MAX_SVG_DUPLICATED_LINK_BYTES: u64 = 1024 * 1024;

#[derive(Default)]
struct SvgBudget {
    emitted_bytes: u64,
    duplicated_link_bytes: u64,
    warned_link_cap: bool,
}

impl SvgBudget {
    fn charge_text(&mut self, bytes: usize) -> Result<(), ConvertError> {
        self.emitted_bytes = self.emitted_bytes.saturating_add(bytes as u64);
        if self.emitted_bytes > limits::MAX_EXPANSION_TEXT_BYTES {
            return Err(ConvertError::ResourceLimit {
                limit: "max_expansion_text_bytes",
                detail: format!(
                    "EPUB SVG content exceeds {} bytes",
                    limits::MAX_EXPANSION_TEXT_BYTES
                ),
            });
        }
        Ok(())
    }

    fn charge_blocks(&mut self, blocks: &[Block]) -> Result<(), ConvertError> {
        let bytes = svg_blocks_byte_len(blocks);
        self.emitted_bytes = self.emitted_bytes.saturating_add(bytes);
        if self.emitted_bytes > limits::MAX_EXPANSION_TEXT_BYTES {
            return Err(ConvertError::ResourceLimit {
                limit: "max_expansion_text_bytes",
                detail: format!(
                    "EPUB SVG content exceeds {} bytes",
                    limits::MAX_EXPANSION_TEXT_BYTES
                ),
            });
        }
        Ok(())
    }

    fn try_materialize_link(&mut self, link: &SvgLink) -> Option<LinkTarget> {
        let len = link.href.len() as u64;
        let uses = link.uses.get();
        if uses > 0
            && self.duplicated_link_bytes.saturating_add(len) > MAX_SVG_DUPLICATED_LINK_BYTES
        {
            if !self.warned_link_cap {
                log::warn!(
                    "SVG link duplication budget ({MAX_SVG_DUPLICATED_LINK_BYTES} bytes) exhausted; preserving remaining text without link wrappers"
                );
                self.warned_link_cap = true;
            }
            return None;
        }
        if self.emitted_bytes.saturating_add(len) > limits::MAX_EXPANSION_TEXT_BYTES {
            if !self.warned_link_cap {
                log::warn!(
                    "SVG output budget ({} bytes) reached for link targets; preserving remaining text without link wrappers",
                    limits::MAX_EXPANSION_TEXT_BYTES
                );
                self.warned_link_cap = true;
            }
            return None;
        }
        link.uses.set(uses.saturating_add(1));
        self.emitted_bytes = self.emitted_bytes.saturating_add(len);
        if uses > 0 {
            self.duplicated_link_bytes = self.duplicated_link_bytes.saturating_add(len);
        }
        Some(link.to_link_target())
    }
}

#[derive(Clone, Copy)]
enum SvgLinkKind {
    External,
    Relative,
    Anchor,
}

/// markitai: shared inherited SVG `<a>` link target (`Rc<str>`), allocated once
/// per `<a>` element and materialized into an owned `LinkTarget` only when the
/// cumulative SVG link/output budget permits.
struct SvgLink {
    kind: SvgLinkKind,
    href: Rc<str>,
    uses: Cell<usize>,
}

impl SvgLink {
    fn from_target(target: LinkTarget) -> Rc<Self> {
        let (kind, href) = match target {
            LinkTarget::External(s) => (SvgLinkKind::External, Rc::<str>::from(s)),
            LinkTarget::Relative(s) => (SvgLinkKind::Relative, Rc::<str>::from(s)),
            LinkTarget::Anchor(s) => (SvgLinkKind::Anchor, Rc::<str>::from(s)),
        };
        Rc::new(Self { kind, href, uses: Cell::new(0) })
    }

    fn to_link_target(&self) -> LinkTarget {
        let owned = self.href.as_ref().to_owned();
        match self.kind {
            SvgLinkKind::External => LinkTarget::External(owned),
            SvgLinkKind::Relative => LinkTarget::Relative(owned),
            SvgLinkKind::Anchor => LinkTarget::Anchor(owned),
        }
    }
}

fn svg_inlines_byte_len(inlines: &[Inline]) -> u64 {
    inlines
        .iter()
        .map(|inline| match inline {
            Inline::Text { text, .. }
            | Inline::Math(text)
            | Inline::NoteRef(text)
            | Inline::Anchor(text) => text.len() as u64,
            Inline::Link { content, target } => {
                let target_len = match target {
                    LinkTarget::External(s) | LinkTarget::Relative(s) | LinkTarget::Anchor(s) => {
                        s.len() as u64
                    }
                };
                svg_inlines_byte_len(content).saturating_add(target_len)
            }
            Inline::Image { alt, source } => {
                let src_len = match source {
                    ImageSource::External(s) => s.len() as u64,
                    ImageSource::Asset(_) | ImageSource::Unavailable => 0,
                };
                (alt.len() as u64).saturating_add(src_len)
            }
            Inline::LineBreak | Inline::Checkbox(_) => 1,
        })
        .fold(0u64, u64::saturating_add)
}

fn svg_blocks_byte_len(blocks: &[Block]) -> u64 {
    blocks
        .iter()
        .map(|block| match block {
            Block::Heading { content, .. } | Block::Paragraph(content) => {
                svg_inlines_byte_len(content)
            }
            Block::List(list) => list
                .items
                .iter()
                .map(|item| svg_blocks_byte_len(&item.blocks))
                .fold(0u64, u64::saturating_add),
            Block::Table(table) => table
                .grid
                .iter()
                .flatten()
                .map(|slot| match slot {
                    CellSlot::Origin(cell) => svg_blocks_byte_len(&cell.blocks),
                    CellSlot::Covered { .. } => 0,
                })
                .fold(0u64, u64::saturating_add),
            Block::BlockQuote(inner) => svg_blocks_byte_len(inner),
            Block::CodeBlock { text, .. } | Block::Math(text) => text.len() as u64,
            Block::Rule => 1,
        })
        .fold(0u64, u64::saturating_add)
}

#[derive(Default)]
struct SvgChapter {
    blocks: Vec<Block>,
    metadata_labels: Vec<String>,
    has_visible_content: bool,
}

/// markitai: extract readable blocks from an EPUB 3 SVG spine content document
/// (`image/svg+xml`): `<title>`, `<desc>`, `<text>` (with `<tspan>` / `<a>`),
/// embedded `<image>` elements, and `<foreignObject>` XHTML, skipping
/// `<defs>`/`<style>`/`<script>`/`<metadata>` subtrees.
fn svg_chapter_blocks(
    svg: &Element,
    css: &Stylesheet,
    ctx: &ChapterCtx<'_, '_>,
    budget: &mut SvgBudget,
) -> Result<SvgChapter, ConvertError> {
    let mut chapter = SvgChapter::default();
    collect_svg_blocks(svg, css, ctx, None, budget, &mut chapter)?;
    Ok(chapter)
}

fn collect_svg_blocks(
    elem: &Element,
    css: &Stylesheet,
    ctx: &ChapterCtx<'_, '_>,
    link: Option<&Rc<SvgLink>>,
    budget: &mut SvgBudget,
    chapter: &mut SvgChapter,
) -> Result<(), ConvertError> {
    for child in elem.child_elems() {
        match child.local.as_str() {
            "defs" | "style" | "script" | "metadata" | "symbol" | "clipPath" | "mask"
            | "pattern" | "marker" | "filter" | "linearGradient" | "radialGradient" => {}
            "title" | "desc" => {
                let text = collapse_ws(&clean_text(&child.text())).trim().to_string();
                if !text.is_empty() {
                    budget.charge_text(text.len())?;
                    chapter.metadata_labels.push(text.clone());
                    chapter.blocks.push(Block::Paragraph(vec![Inline::plain(text)]));
                }
            }
            "text" => {
                let mut inlines = Vec::new();
                collect_svg_text_inlines(child, ctx, link, budget, &mut inlines)?;
                if !crate::model::inlines_are_empty(&inlines) {
                    chapter.has_visible_content = true;
                    chapter.blocks.push(Block::Paragraph(inlines));
                }
            }
            "image" => {
                let alt = svg_accessible_label(child);
                let src = child.attr_any("href").or_else(|| child.attr_any("src")).unwrap_or("");
                let source = ctx.image_source(src)?;
                if source.is_some() || !alt.is_empty() {
                    let source = source.unwrap_or(ImageSource::Unavailable);
                    let src_len = match &source {
                        ImageSource::External(url) => url.len(),
                        ImageSource::Asset(_) | ImageSource::Unavailable => 0,
                    };
                    budget.charge_text(alt.len().saturating_add(src_len))?;
                    let image = Inline::Image { alt, source };
                    let inline = match link.and_then(|l| budget.try_materialize_link(l)) {
                        Some(target) => Inline::Link { content: vec![image], target },
                        None => image,
                    };
                    chapter.has_visible_content = true;
                    chapter.blocks.push(Block::Paragraph(vec![inline]));
                }
            }
            "foreignObject" => {
                let foreign = crate::shared::html::to_blocks(child, css, ctx)?;
                if !foreign.is_empty() {
                    budget.charge_blocks(&foreign)?;
                    chapter.has_visible_content = true;
                    chapter.blocks.extend(foreign);
                }
            }
            "a" => {
                let target = child
                    .attr_any("href")
                    .and_then(|href| ctx.link_target(href))
                    .map(SvgLink::from_target);
                collect_svg_blocks(child, css, ctx, target.as_ref().or(link), budget, chapter)?;
            }
            _ => collect_svg_blocks(child, css, ctx, link, budget, chapter)?,
        }
    }
    Ok(())
}

fn svg_accessible_label(elem: &Element) -> String {
    let mut parts = Vec::new();
    for child in elem.child_elems() {
        if matches!(child.local.as_str(), "title" | "desc") {
            let text = collapse_ws(&clean_text(&child.text())).trim().to_string();
            if !text.is_empty() {
                parts.push(text);
            }
        }
    }
    parts.join(" ")
}

/// markitai: true when a `<tspan>` explicitly repositions text (`x`/`y` or
/// non-zero `dx`/`dy`), indicating visual separation between adjacent spans.
fn svg_tspan_has_positioning(elem: &Element) -> bool {
    let has_abs = |name: &str| elem.attr_any(name).is_some_and(|v| !v.trim().is_empty());
    let has_nonzero_rel = |name: &str| {
        elem.attr_any(name).is_some_and(|v| {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                return false;
            }
            let numeric = trimmed.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '%');
            !matches!(numeric.parse::<f64>(), Ok(n) if n == 0.0)
        })
    };
    has_abs("x") || has_abs("y") || has_nonzero_rel("dx") || has_nonzero_rel("dy")
}

fn inlines_end_with_whitespace(inlines: &[Inline]) -> bool {
    match inlines.last() {
        Some(Inline::Text { text, .. }) => text.ends_with(char::is_whitespace),
        Some(Inline::Link { content, .. }) => inlines_end_with_whitespace(content),
        _ => false,
    }
}

fn trim_trailing_inline_ws(inlines: &mut [Inline]) {
    match inlines.last_mut() {
        Some(Inline::Text { text, .. }) => {
            let trimmed = text.trim_end();
            if trimmed.len() != text.len() {
                *text = trimmed.to_string();
            }
        }
        Some(Inline::Link { content, .. }) => trim_trailing_inline_ws(content),
        _ => {}
    }
}

fn collect_svg_text_inlines(
    elem: &Element,
    ctx: &ChapterCtx<'_, '_>,
    inherited_link: Option<&Rc<SvgLink>>,
    budget: &mut SvgBudget,
    out: &mut Vec<Inline>,
) -> Result<(), ConvertError> {
    let mut buf = String::new();
    let mut pending_sep = false;
    collect_svg_text_nodes(elem, ctx, inherited_link, budget, &mut buf, &mut pending_sep, out)?;
    flush_svg_text_buf(&mut buf, out, inherited_link, budget)?;
    trim_trailing_inline_ws(out);
    Ok(())
}

fn flush_svg_text_buf(
    buf: &mut String,
    out: &mut Vec<Inline>,
    link: Option<&Rc<SvgLink>>,
    budget: &mut SvgBudget,
) -> Result<(), ConvertError> {
    if buf.is_empty() {
        return Ok(());
    }
    let collapsed = collapse_ws(&clean_text(buf));
    let text = if out.is_empty() { collapsed.trim_start() } else { collapsed.as_str() };
    if !text.is_empty() {
        budget.charge_text(text.len())?;
        let inline = Inline::plain(text.to_string());
        match link.and_then(|l| budget.try_materialize_link(l)) {
            Some(target) => out.push(Inline::Link { content: vec![inline], target }),
            None => out.push(inline),
        }
    }
    buf.clear();
    Ok(())
}

fn collect_svg_text_nodes(
    elem: &Element,
    ctx: &ChapterCtx<'_, '_>,
    inherited_link: Option<&Rc<SvgLink>>,
    budget: &mut SvgBudget,
    buf: &mut String,
    pending_sep: &mut bool,
    out: &mut Vec<Inline>,
) -> Result<(), ConvertError> {
    use crate::package::xml::Node;
    for node in &elem.children {
        match node {
            Node::Text(t) => {
                if t.is_empty() {
                    continue;
                }
                if *pending_sep {
                    let starts_ws = t.starts_with(char::is_whitespace);
                    let prev_ends_ws = if !buf.is_empty() {
                        buf.ends_with(char::is_whitespace)
                    } else {
                        inlines_end_with_whitespace(out)
                    };
                    if !starts_ws && !prev_ends_ws && (!buf.is_empty() || !out.is_empty()) {
                        buf.push(' ');
                    }
                    *pending_sep = false;
                }
                buf.push_str(t);
            }
            Node::Elem(child) => match child.local.as_str() {
                "title" | "desc" | "defs" | "style" | "script" | "metadata" => {}
                "a" => {
                    if *pending_sep {
                        let prev_ends_ws = if !buf.is_empty() {
                            buf.ends_with(char::is_whitespace)
                        } else {
                            inlines_end_with_whitespace(out)
                        };
                        if !prev_ends_ws && (!buf.is_empty() || !out.is_empty()) {
                            buf.push(' ');
                        }
                        *pending_sep = false;
                    }
                    flush_svg_text_buf(buf, out, inherited_link, budget)?;
                    let target = child
                        .attr_any("href")
                        .and_then(|href| ctx.link_target(href))
                        .map(SvgLink::from_target);
                    let effective = target.as_ref().or(inherited_link);
                    let mut inner = Vec::new();
                    let mut inner_buf = String::new();
                    let mut inner_sep = false;
                    collect_svg_text_nodes(
                        child,
                        ctx,
                        None,
                        budget,
                        &mut inner_buf,
                        &mut inner_sep,
                        &mut inner,
                    )?;
                    flush_svg_text_buf(&mut inner_buf, &mut inner, None, budget)?;
                    if !crate::model::inlines_are_empty(&inner) {
                        match effective.and_then(|l| budget.try_materialize_link(l)) {
                            Some(target) => out.push(Inline::Link { content: inner, target }),
                            None => out.extend(inner),
                        }
                    }
                }
                _ => {
                    // `<tspan>` / `<textPath>`: preserve source whitespace
                    // inline without inserting spurious spaces unless explicit
                    // positioning (`x`/`y`/`dx`/`dy`) separates spans.
                    let had_preceding = !buf.is_empty() || !out.is_empty();
                    let positioned = child.local == "tspan" && svg_tspan_has_positioning(child);
                    let saved_sep = *pending_sep;
                    if positioned && had_preceding {
                        *pending_sep = true;
                    }
                    let before_buf = buf.len();
                    let before_out = out.len();
                    collect_svg_text_nodes(
                        child,
                        ctx,
                        inherited_link,
                        budget,
                        buf,
                        pending_sep,
                        out,
                    )?;
                    // Do not leak a positioning separator from an empty tspan.
                    if buf.len() == before_buf && out.len() == before_out {
                        *pending_sep = saved_sep;
                    }
                }
            },
        }
    }
    Ok(())
}

/// markitai: the href of the picture the package names as the book's cover:
/// the manifest item whose `properties` hold `cover-image` (EPUB 3), else the
/// item `<meta name="cover" content="…">` names by id (EPUB 2). Only an
/// image item counts.
fn opf_cover<'m>(
    opf: &Element,
    manifest: &'m HashMap<String, (String, String)>,
) -> Option<&'m str> {
    let image = |id: &str| {
        manifest
            .get(id)
            .filter(|(_, media)| media.starts_with("image/"))
            .map(|(href, _)| href.as_str())
    };
    opf.descendants_any("item")
        .find(|item| {
            item.attr_any("properties")
                .is_some_and(|value| value.split_whitespace().any(|word| word == "cover-image"))
        })
        .and_then(|item| item.attr_any("id"))
        .and_then(image)
        .or_else(|| {
            opf.descendants_any("meta")
                .find(|meta| meta.attr_any("name") == Some("cover"))
                .and_then(|meta| meta.attr_any("content"))
                .and_then(image)
        })
}

/// markitai: the longest link text read as a note's mark (`[12]`, `iv`, `*`).
const MAX_NOTE_MARK: usize = 8;

fn mark_note_refs(blocks: &mut [Block], ids: &HashMap<String, String>) {
    // markitai: longer prose linking to a note keeps its words, followed by
    // the note's reference: a link to the note's chapter-scoped anchor
    // (`#EPUB/c2.xhtml#fn1`) leads nowhere once the note is a definition.
    fn walk(inlines: &mut Vec<Inline>, ids: &HashMap<String, String>) {
        for inline in std::mem::take(inlines) {
            match inline {
                Inline::Link { content, target: LinkTarget::Anchor(id) }
                    if ids.contains_key(&id)
                        && !content.iter().any(|c| matches!(c, Inline::Image { .. }))
                        && inlines_to_plain_text(&content).trim().chars().count()
                            <= MAX_NOTE_MARK =>
                {
                    inlines.push(Inline::NoteRef(ids[&id].clone()));
                }
                Inline::Link { mut content, target: LinkTarget::Anchor(id) }
                    if ids.contains_key(&id) =>
                {
                    walk(&mut content, ids);
                    inlines.extend(content);
                    inlines.push(Inline::NoteRef(ids[&id].clone()));
                }
                Inline::Link { mut content, target } => {
                    walk(&mut content, ids);
                    inlines.push(Inline::Link { content, target });
                }
                other => inlines.push(other),
            }
        }
    }
    for block in blocks {
        match block {
            Block::Heading { content, .. } | Block::Paragraph(content) => walk(content, ids),
            Block::List(list) => {
                for item in &mut list.items {
                    mark_note_refs(&mut item.blocks, ids);
                }
            }
            Block::Table(table) => {
                for row in &mut table.grid {
                    for slot in row {
                        if let CellSlot::Origin(cell) = slot {
                            mark_note_refs(&mut cell.blocks, ids);
                        }
                    }
                }
            }
            Block::BlockQuote(inner) => mark_note_refs(inner, ids),
            Block::CodeBlock { .. } | Block::Rule | Block::Math(_) => {}
        }
    }
}

/// A chapter's CSS cascade: its linked stylesheets and inline `<style>`
/// blocks, in document order. Stylesheet parts are cached across chapters.
fn chapter_stylesheet(
    tree: &Element,
    chapter_path: &str,
    pkg: &RefCell<Package>,
    cache: &mut HashMap<String, Option<String>>,
) -> Result<Stylesheet, ConvertError> {
    let mut css = Stylesheet::default();
    let mut stack: Vec<&Element> = tree.child_elems().collect();
    stack.reverse();
    while let Some(elem) = stack.pop() {
        match elem.local.as_str() {
            "link" => {
                let rel = elem.attr_any("rel").unwrap_or("");
                let is_sheet = rel.split_whitespace().any(|r| r.eq_ignore_ascii_case("stylesheet"));
                if is_sheet && let Some(href) = elem.attr_any("href") {
                    let Ok(target) = path::resolve(chapter_path, href) else {
                        continue;
                    };
                    if !cache.contains_key(&target.path) {
                        let text = pkg
                            .borrow_mut()
                            .optional_part(&target.path)?
                            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
                        cache.insert(target.path.clone(), text);
                    }
                    if let Some(Some(text)) = cache.get(&target.path) {
                        css.add(text);
                    }
                }
            }
            "style" => css.add(&elem.text()),
            _ => {
                let start = stack.len();
                stack.extend(elem.child_elems());
                stack[start..].reverse();
            }
        }
    }
    Ok(css)
}

struct ChapterCtx<'a, 'b> {
    pkg: &'b RefCell<Package<'a>>,
    assets: &'b RefCell<AssetSink>,
    chapter_path: String,
    spine_parts: &'b HashSet<String>,
    /// markitai: the book's footnotes and endnotes, in reading order.
    notes: &'b RefCell<Vec<Note>>,
}

impl HtmlCtx for ChapterCtx<'_, '_> {
    fn link_target(&self, href: &str) -> Option<LinkTarget> {
        if href.is_empty() {
            return None;
        }
        if let Some(fragment) = href.strip_prefix('#') {
            let fragment = path::decode_fragment(fragment);
            return Some(LinkTarget::Anchor(scoped(&self.chapter_path, Some(&fragment))));
        }
        if is_absolute_uri(href) {
            return Some(LinkTarget::External(href.to_string()));
        }
        // Anchors only for converted spine documents; links to any other
        // package resource (images, downloads, non-linear content) keep
        // their relative form.
        match path::resolve(&self.chapter_path, href) {
            Ok(target) if self.spine_parts.contains(&target.path) => {
                Some(LinkTarget::Anchor(scoped(&target.path, target.fragment.as_deref())))
            }
            _ => Some(LinkTarget::Relative(href.to_string())),
        }
    }

    fn image_source(&self, src: &str) -> Result<Option<ImageSource>, ConvertError> {
        if src.is_empty() {
            return Ok(None);
        }
        if is_absolute_uri(src) {
            return Ok(Some(ImageSource::External(src.to_string())));
        }
        let Ok(target) = path::resolve(&self.chapter_path, src) else {
            return Ok(None);
        };
        match self.pkg.borrow_mut().optional_part(&target.path)? {
            Some(bytes) => {
                let media = media_type_for(&target.path);
                let id = self.assets.borrow_mut().add(media, target.path, &bytes)?;
                Ok(Some(ImageSource::Asset(id)))
            }
            None => Ok(None),
        }
    }

    fn anchor_id(&self, raw: &str) -> AnchorId {
        scoped(&self.chapter_path, Some(raw))
    }

    fn collects_notes(&self) -> bool {
        true
    }

    fn note(&self, note: Note) {
        self.notes.borrow_mut().push(note);
    }
}

/// Chapter-scoped anchor id: the chapter path itself targets the chapter
/// start; `path#fragment` targets an element inside it.
fn scoped(chapter_path: &str, fragment: Option<&str>) -> AnchorId {
    match fragment {
        Some(f) if !f.is_empty() => format!("{chapter_path}#{f}"),
        _ => chapter_path.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};

    /// markitai: a book of the given chapters, in spine order.
    fn book(chapters: &[&str]) -> Vec<u8> {
        let items: String = (0..chapters.len())
            .map(|i| {
                format!(r#"<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>"#)
            })
            .collect();
        let refs: String =
            (0..chapters.len()).map(|i| format!(r#"<itemref idref="c{i}"/>"#)).collect();
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        w.start_file("META-INF/container.xml", options).unwrap();
        w.write_all(
            br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="c.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
        )
        .unwrap();
        w.start_file("c.opf", options).unwrap();
        w.write_all(
            format!(
                r#"<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/><manifest>{items}</manifest><spine>{refs}</spine></package>"#
            )
            .as_bytes(),
        )
        .unwrap();
        for (i, body) in chapters.iter().enumerate() {
            w.start_file(format!("c{i}.xhtml"), options).unwrap();
            w.write_all(
                format!(
                    r#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>{body}</body></html>"#
                )
                .as_bytes(),
            )
            .unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn footnotes_are_markdown_footnotes_not_anchors_and_links() {
        // Pandoc's EPUB 3 (epub:type) and EPUB 2 (class) notes, each
        // chapter numbering its own from 1.
        let epub3 = r##"<section><h1>One</h1><p>A note.<a href="#fn1" class="footnote-ref" id="fnref1" epub:type="noteref">1</a> And <a href="#fn2" epub:type="noteref">2</a>.</p></section><section id="footnotes" class="footnotes footnotes-end-of-document" epub:type="footnotes"><hr /><aside epub:type="footnote" id="fn1"><p><a href="#fnref1" class="footnote-back" role="doc-backlink">1</a>. The first note, with <em>emphasis</em>.</p></aside><aside epub:type="footnote" id="fn2"><p><a href="#fnref2" class="footnote-back" role="doc-backlink">2</a>. The second note.</p></aside></section>"##;
        let epub2 = r##"<div><h1>Two</h1><p>Third.<a href="#fn1" class="footnote-ref" id="fnref1">1</a> See <a href="#fn1">the note on sources</a>.</p></div><div class="footnotes"><hr /><ol><li id="fn1"><p>The third note.<a href="#fnref1" class="footnote-back">↩︎</a></p></li></ol></div>"##;
        let doc = parse(&book(&[epub3, epub2])).unwrap();
        // Numbered through the book, not by their chapter-scoped anchors.
        let ids: Vec<&str> = doc.notes.iter().map(|note| note.id.as_str()).collect();
        assert_eq!(ids, ["1", "2", "3"]);
        let markdown = crate::render::markdown::document_to_markdown(&doc);
        assert!(markdown.contains("A note.[^1] And [^2]."), "{markdown}");
        assert!(markdown.contains("Third.[^3]"), "{markdown}");
        assert!(markdown.contains("[^1]: The first note, with *emphasis*."), "{markdown}");
        assert!(markdown.contains("[^2]: The second note."), "{markdown}");
        assert!(markdown.contains("[^3]: The third note."), "{markdown}");
        for stray in ["<a id", "c0.xhtml", "c1.xhtml", "↩", "---", "](#"] {
            assert!(!markdown.contains(stray), "{stray}: {markdown}");
        }
        // Prose linking to a note keeps its words, and points at the note.
        assert!(markdown.contains("See the note on sources[^3]."), "{markdown}");
    }

    /// markitai: a book of one chapter and a cover picture the package names
    /// as `manifest` and `metadata` give.
    fn covered_book(metadata: &str, cover_item: &str, chapter: &str) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        let parts = [
            (
                "META-INF/container.xml",
                r#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OPS/c.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#.to_string(),
            ),
            (
                "OPS/c.opf",
                format!(
                    r#"<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Invented</dc:title>{metadata}</metadata><manifest><item id="c0" href="Text/c0.xhtml" media-type="application/xhtml+xml"/>{cover_item}</manifest><spine><itemref idref="c0"/></spine></package>"#
                ),
            ),
            (
                "OPS/Text/c0.xhtml",
                format!(
                    r#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>{chapter}</body></html>"#
                ),
            ),
            ("OPS/Images/cover.png", "not decoded here".to_string()),
        ];
        for (name, body) in &parts {
            w.start_file(*name, options).unwrap();
            w.write_all(body.as_bytes()).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    /// markitai: the alt text of each picture the book's blocks show, in order.
    fn pictures(doc: &Document) -> Vec<String> {
        doc.blocks
            .iter()
            .filter_map(|block| match block {
                Block::Paragraph(inlines) => Some(inlines),
                _ => None,
            })
            .flatten()
            .filter_map(|inline| match inline {
                Inline::Image { alt, source: ImageSource::Asset(_) } => Some(alt.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_cover_only_the_package_names_comes_first() {
        let epub3 = r#"<item id="cv" properties="cover-image" href="Images/cover.png" media-type="image/png"/>"#;
        let epub2 = r#"<item id="cv" href="Images/cover.png" media-type="image/png"/>"#;
        for (metadata, item) in [("", epub3), (r#"<meta name="cover" content="cv"/>"#, epub2)] {
            let doc = parse(&covered_book(metadata, item, "<h1>One</h1><p>Text.</p>")).unwrap();
            assert_eq!(doc.assets.len(), 1, "{item}");
            assert_eq!(doc.assets[0].origin_part, "OPS/Images/cover.png");
            assert_eq!(pictures(&doc), ["Cover"]);
            // After the title, before the first chapter.
            assert!(matches!(&doc.blocks[1], Block::Paragraph(inlines)
                if matches!(inlines[..], [Inline::Image { .. }])));
        }
        // A page that shows it already: once, where the page has it.
        let doc = parse(&covered_book(
            "",
            epub3,
            r#"<p><img src="../Images/cover.png" alt="Front"/></p><h1>One</h1>"#,
        ))
        .unwrap();
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(pictures(&doc), ["Front"]);
        // A `cover` meta naming no image item names no cover.
        let doc = parse(&covered_book(r#"<meta name="cover" content="c0"/>"#, "", "<p>Text.</p>"))
            .unwrap();
        assert!(doc.assets.is_empty());
    }

    #[test]
    fn a_part_repeated_across_the_spine_is_read_once() {
        let items: String = (0..64)
            .map(|i| {
                format!(r#"<item id="i{i}" href="ch.xhtml" media-type="application/xhtml+xml"/>"#)
            })
            .collect();
        let refs: String = (0..64).map(|i| format!(r#"<itemref idref="i{i}"/>"#)).collect();
        let parts = [
            (
                "META-INF/container.xml",
                r#"<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                <rootfiles><rootfile full-path="c.opf"
                media-type="application/oebps-package+xml"/></rootfiles></container>"#
                    .to_string(),
            ),
            (
                "c.opf",
                format!(
                    r#"<?xml version="1.0"?>
                    <package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/>
                    <manifest>{items}</manifest><spine>{refs}</spine></package>"#
                ),
            ),
            (
                "ch.xhtml",
                r#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">
                <body><p>chapter text</p></body></html>"#
                    .to_string(),
            ),
        ];
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, body) in &parts {
            w.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            w.write_all(body.as_bytes()).unwrap();
        }

        let doc = parse(&w.finish().unwrap().into_inner()).unwrap();
        let text = doc
            .blocks
            .iter()
            .filter_map(|b| match b {
                Block::Paragraph(inlines) => Some(crate::model::inlines_to_plain_text(inlines)),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "chapter text", "sixty-four itemrefs naming one part");
    }

    #[test]
    fn rootfile_prefers_oebps_package_over_alternate_pdf_rendition() {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        let parts: &[(&str, &[u8])] = &[
            (
                "META-INF/container.xml",
                br#"<?xml version="1.0" encoding="UTF-8"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles>
                    <rootfile full-path="PDF/book.pdf" media-type="application/pdf"/>
                    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
                  </rootfiles>
                </container>"#,
            ),
            ("PDF/book.pdf", b"%PDF-1.4\n\xff\xfe\xfd binary pdf bytes"),
            (
                "OEBPS/content.opf",
                br#"<?xml version="1.0"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="3.0">
                  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Book</dc:title></metadata>
                  <manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>
                  <spine><itemref idref="c1"/></spine>
                </package>"#,
            ),
            (
                "OEBPS/ch1.xhtml",
                br#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hello from OPF.</p></body></html>"#,
            ),
        ];
        for (name, body) in parts {
            w.start_file(*name, opts).unwrap();
            w.write_all(body).unwrap();
        }
        let doc = parse(&w.finish().unwrap().into_inner()).unwrap();
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("Hello from OPF."), "{md}");
    }

    #[test]
    fn rootfile_falls_back_to_first_entry_when_media_type_is_absent() {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        let parts: &[(&str, &[u8])] = &[
            (
                "META-INF/container.xml",
                br#"<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles><rootfile full-path="content.opf"/></rootfiles>
                </container>"#,
            ),
            (
                "content.opf",
                br#"<?xml version="1.0"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="2.0">
                  <metadata/>
                  <manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>
                  <spine><itemref idref="c1"/></spine>
                </package>"#,
            ),
            (
                "ch1.xhtml",
                br#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><p>Fallback OK.</p></body></html>"#,
            ),
        ];
        for (name, body) in parts {
            w.start_file(*name, opts).unwrap();
            w.write_all(body).unwrap();
        }
        let doc = parse(&w.finish().unwrap().into_inner()).unwrap();
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("Fallback OK."), "{md}");
    }

    #[test]
    fn svg_spine_chapters_extract_text_metadata_images_and_vector_fallback() {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        let parts: &[(&str, &[u8])] = &[
            (
                "META-INF/container.xml",
                br#"<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles><rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/></rootfiles>
                </container>"#,
            ),
            (
                "EPUB/package.opf",
                br#"<?xml version="1.0"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="3.0">
                  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>SVG Book</dc:title></metadata>
                  <manifest>
                    <item id="s1" href="page1.svg" media-type="image/svg+xml"/>
                    <item id="s2" href="page2.svg" media-type="image/svg+xml"/>
                    <item id="img" href="fig.png" media-type="image/png"/>
                  </manifest>
                  <spine>
                    <itemref idref="s1"/>
                    <itemref idref="s2"/>
                  </spine>
                </package>"#,
            ),
            (
                "EPUB/page1.svg",
                br#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 100 100">
                  <defs><style>.fil0 { fill: red; }</style></defs>
                  <title>Diagram Title</title>
                  <desc>Diagram description</desc>
                  <g>
                    <metadata>ignored metadata</metadata>
                    <path d="M0 0 L10 10"/>
                    <text x="0" y="10">Test passes <tspan>with tspan</tspan></text>
                    <image xlink:href="fig.png"><title>Figure A</title></image>
                  </g>
                </svg>"#,
            ),
            (
                "EPUB/page2.svg",
                br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0 L10 10"/></svg>"#,
            ),
            ("EPUB/fig.png", b"png-bytes"),
        ];
        for (name, body) in parts {
            w.start_file(*name, opts).unwrap();
            w.write_all(body).unwrap();
        }
        let doc = parse(&w.finish().unwrap().into_inner()).unwrap();
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("Diagram Title"), "{md}");
        assert!(md.contains("Diagram description"), "{md}");
        assert!(md.contains("Test passes with tspan"), "{md}");
        assert!(!md.contains(".fil0"), "CSS inside defs must be skipped: {md}");
        assert!(!md.contains("ignored metadata"), "{md}");
        // Both fig.png (from page1) and pure-vector page2.svg are retained as assets.
        let origins: Vec<&str> = doc.assets.iter().map(|a| a.origin_part.as_str()).collect();
        assert_eq!(origins, ["EPUB/fig.png", "EPUB/page2.svg"]);
        assert_eq!(pictures(&doc), ["Figure A", ""]);
    }

    /// markitai: helper for single-chapter SVG spine EPUBs.
    fn svg_book(svg_body: &str) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        let parts: &[(&str, &[u8])] = &[
            (
                "META-INF/container.xml",
                br#"<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles><rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/></rootfiles>
                </container>"#,
            ),
            (
                "EPUB/package.opf",
                br#"<?xml version="1.0"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="3.0">
                  <metadata/>
                  <manifest>
                    <item id="s1" href="page1.svg" media-type="image/svg+xml"/>
                  </manifest>
                  <spine>
                    <itemref idref="s1"/>
                  </spine>
                </package>"#,
            ),
            ("EPUB/page1.svg", svg_body.as_bytes()),
        ];
        for (name, body) in parts {
            w.start_file(*name, opts).unwrap();
            w.write_all(body).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn svg_spine_large_link_wrapping_many_text_nodes_is_bounded_and_preserves_text() {
        // P0-3 regression: one <a> with a 64 KiB URL enclosing thousands of
        // <text> elements must not multiply owned LinkTarget strings into GiB.
        let long_url = format!("https://example.test/{}", "a".repeat(65_500));
        let mut svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg"><a href="{long_url}">"#);
        const TEXT_COUNT: usize = 4_096;
        for i in 0..TEXT_COUNT {
            svg.push_str(&format!("<text>item{i}</text>"));
        }
        svg.push_str("</a></svg>");

        let doc = parse(&svg_book(&svg)).unwrap();
        let mut linked = 0usize;
        let mut plain = 0usize;
        let mut total_link_bytes = 0u64;
        for block in &doc.blocks {
            if let Block::Paragraph(inlines) = block {
                for inline in inlines {
                    match inline {
                        Inline::Link { target: LinkTarget::External(url), .. } => {
                            linked += 1;
                            total_link_bytes += url.len() as u64;
                        }
                        Inline::Text { text, .. } if text.starts_with("item") => {
                            plain += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        assert!(linked >= 1, "first link(s) must survive");
        assert!(
            total_link_bytes <= MAX_SVG_DUPLICATED_LINK_BYTES + long_url.len() as u64,
            "link target bytes exceeded cap: {total_link_bytes}"
        );
        assert_eq!(linked + plain, TEXT_COUNT, "all text nodes must be preserved");
    }

    #[test]
    fn svg_tspan_preserves_word_joins_and_positioning_separation() {
        // P2-2 regression: adjacent <tspan> elements without positioning
        // attributes must not inject spurious spaces (`H 2O`), while positioned
        // `<tspan x/y/dx/dy>` keeps word separation.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <text>H<tspan>2</tspan>O and <tspan>Re</tspan><tspan>act</tspan></text>
          <text><tspan x="0" y="10">Line one</tspan><tspan x="0" y="25">Line two</tspan></text>
          <text><tspan>First</tspan><tspan dy="1.2em">Second</tspan><tspan dy="0">Joined</tspan></text>
          <text><tspan>Hello </tspan><tspan>world</tspan></text>
        </svg>"#;
        let doc = parse(&svg_book(svg)).unwrap();
        let md = crate::render::markdown::document_to_markdown(&doc);
        assert!(md.contains("H2O and React"), "{md}");
        assert!(!md.contains("H 2O"), "{md}");
        assert!(md.contains("Line one Line two"), "{md}");
        assert!(md.contains("First SecondJoined"), "{md}");
        assert!(md.contains("Hello world"), "{md}");
    }

    #[test]
    fn svg_metadata_only_title_does_not_suppress_vector_image_asset_fallback() {
        // P2-2 regression: <svg><title>Map</title><path .../></svg> has no
        // visible <text>, <image>, or <foreignObject>, so the SVG itself must
        // still be retained as an image asset with the title as alt text.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
          <title>Map</title>
          <desc>Regional outline</desc>
          <path d="M0 0 L50 50 L100 0 Z"/>
        </svg>"#;
        let doc = parse(&svg_book(svg)).unwrap();
        assert_eq!(doc.assets.len(), 1, "SVG vector chapter must be kept as asset");
        assert_eq!(doc.assets[0].origin_part, "EPUB/page1.svg");
        assert_eq!(doc.assets[0].media_type, "image/svg+xml");
        assert_eq!(pictures(&doc), ["Map Regional outline"]);
    }
}
