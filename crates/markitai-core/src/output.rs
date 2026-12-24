use crate::{Asset, ConversionOutput, Document, Error, Result, config};
use chrono::{Local, SecondsFormat};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

static OUTPUT_LOCK: Mutex<()> = Mutex::new(());
pub(crate) mod fence;
mod image_metadata;
#[doc(hidden)]
pub use image_metadata::newer_image_metadata;
mod iri;
pub(crate) mod stdout_assets;
pub(crate) mod text_only;

/// Relocate complete asset destinations when archiving Markdown and its assets.
#[doc(hidden)]
pub fn rewrite_asset_references(
    markdown: &str,
    replacements: &std::collections::HashMap<String, String>,
) -> String {
    crate::output_profiles::rewrite_asset_references(markdown, replacements)
}

/// A picture the model's answer keeps hidden (`<!-- ![alt](path) -->`, the scan
/// of a page it transcribed) still names the asset's published file: comments
/// are not rewritten with the visible references, so these are, by their exact
/// target.
fn rewrite_hidden_pictures(markdown: &str, replacements: &HashMap<String, String>) -> String {
    let mut output = String::with_capacity(markdown.len());
    for line in markdown.split_inclusive('\n') {
        let body = line.trim();
        if body.starts_with("<!-- ![") && body.ends_with("-->") {
            let mut line = line.to_owned();
            for (before, after) in replacements {
                line = line.replace(&format!("]({before})"), &format!("]({after})"));
            }
            output.push_str(&line);
        } else {
            output.push_str(line);
        }
    }
    output
}

/// `base` joined with a `/`-separated relative location (as Markdown links,
/// reports and indexes spell it) one component at a time, so the path uses the
/// platform's separator throughout (`\` on Windows) instead of a mix.
pub fn join_relative(base: &Path, relative: &str) -> std::path::PathBuf {
    relative
        .split('/')
        .filter(|part| !part.is_empty())
        .fold(base.to_path_buf(), |path, part| path.join(part))
}

pub fn check_path(path: &Path, allow_symlinks: bool) -> Result<()> {
    check_paths(&[path], allow_symlinks)
}

/// A user document may have trusted directory links above it, but its final
/// file entry still requires explicit permission to follow a link. Private
/// storage callers keep [`check_path`] and its stricter ancestor policy.
pub fn check_user_path(path: &Path, allow_symlinks: bool) -> Result<()> {
    check_user_paths(&[path], allow_symlinks, false)
}

/// An output directory's last component has the same trusted-directory policy
/// as its ancestors. This does not permit a document leaf or private metadata
/// directory to become a link merely because its target is a directory.
pub fn check_user_directory(path: &Path, allow_symlinks: bool) -> Result<()> {
    check_user_paths(&[path], allow_symlinks, true)
}

fn check_user_paths(paths: &[&Path], allow_symlinks: bool, directory: bool) -> Result<()> {
    let mut checked = Vec::new();
    check_user_paths_with_checked(paths, allow_symlinks, directory, &mut checked)
}

fn check_user_paths_with_checked(
    paths: &[&Path],
    allow_symlinks: bool,
    directory: bool,
    checked: &mut Vec<PathBuf>,
) -> Result<()> {
    if allow_symlinks {
        return Ok(());
    }
    for path in paths {
        check_user_links(path, directory, checked, &mut Vec::new())?;
    }
    Ok(())
}

#[derive(Default)]
struct DirCheck {
    /// Whether the target directory itself was observed as an existing
    /// non-symlink directory.
    existing_dir: bool,
    /// Whether every lexical ancestor of the target directory also satisfies
    /// strict [`check_path`] (no symlink at the target, and no non-root symlink
    /// above it).
    strict_ok: bool,
}

fn link_policy_error(path: &Path, reason: &str) -> Error {
    Error::InvalidInput(format!(
        "Symlink access is disabled: {} ({reason}; set output.allow_symlinks to true to follow it)",
        path.display()
    ))
}

fn check_user_links(
    path: &Path,
    directory: bool,
    checked: &mut Vec<std::path::PathBuf>,
    resolving: &mut Vec<crate::platform::FileId>,
) -> Result<()> {
    check_user_links_observed(path, directory, checked, resolving, None)
}

fn check_user_links_observed(
    path: &Path,
    directory: bool,
    checked: &mut Vec<std::path::PathBuf>,
    resolving: &mut Vec<crate::platform::FileId>,
    mut dir_check: Option<&mut DirCheck>,
) -> Result<()> {
    let absolute = std::path::absolute(path)?;
    for ancestor in absolute.ancestors() {
        let is_target = ancestor == absolute;
        // Check a document leaf even when an earlier member walked through it
        // as a directory. Only trusted directory observations are reusable.
        let leaf = is_target && !directory;
        if !leaf && checked.iter().any(|seen| seen == ancestor) {
            continue;
        }
        let metadata = match std::fs::symlink_metadata(ancestor) {
            Ok(metadata) => metadata,
            // Missing components are valid for a new output; the input reader
            // or directory creator reports ordinary inaccessible paths.
            Err(_) => continue,
        };
        if !metadata.file_type().is_symlink() {
            if is_target
                && metadata.is_dir()
                && let Some(check) = dir_check.as_deref_mut()
            {
                check.existing_dir = true;
            }
            if !leaf {
                checked.push(ancestor.to_owned());
            }
            continue;
        }
        if leaf {
            return Err(link_policy_error(ancestor, "document leaf is a link"));
        }
        let status = crate::platform::status(ancestor)
            .map_err(|_| link_policy_error(ancestor, "link ownership could not be verified"))?;
        if resolving.len() >= 40 || resolving.contains(&status.id()) {
            return Err(link_policy_error(
                ancestor,
                "link chain is cyclic or too deep",
            ));
        }
        let root_owned = crate::platform::root_owned(&metadata);
        if (is_target || !root_owned)
            && let Some(check) = dir_check.as_deref_mut()
        {
            check.strict_ok = false;
        }
        if !root_owned && !status.owned_by_current_user() {
            return Err(link_policy_error(
                ancestor,
                "directory link is not owned by this user",
            ));
        }
        let target = crate::platform::followed_status(ancestor).map_err(|_| {
            link_policy_error(
                ancestor,
                "directory target is missing, inaccessible or cyclic",
            )
        })?;
        if !target.metadata().is_dir() {
            return Err(link_policy_error(
                ancestor,
                "link target is not a directory",
            ));
        }
        if !root_owned && !target.owned_by_current_user() {
            return Err(link_policy_error(
                ancestor,
                "directory target is not owned by this user",
            ));
        }
        let target = std::fs::read_link(ancestor).map_err(|_| {
            link_policy_error(ancestor, "directory link target could not be inspected")
        })?;
        let target = if target.is_absolute() {
            target
        } else {
            ancestor.parent().unwrap_or(Path::new("")).join(target)
        };
        resolving.push(status.id());
        let result = check_user_links_observed(&target, true, checked, resolving, None);
        resolving.pop();
        result?;
        checked.push(ancestor.to_owned());
    }
    Ok(())
}

/// `check_path` for each path in order, under one observation: an ancestor
/// that several of them share (the common parent of a document family) is
/// examined once, never the leaf of another path. Every call observes the
/// filesystem afresh; nothing is retained after it returns.
pub(crate) fn check_paths(paths: &[&Path], allow_symlinks: bool) -> Result<()> {
    if allow_symlinks {
        return Ok(());
    }
    let mut observed: Vec<(PathBuf, Option<bool>)> = Vec::new();
    check_paths_observed(paths, paths.len() > 1, &mut observed)
}

fn check_paths_observed(
    paths: &[&Path],
    cache: bool,
    observed: &mut Vec<(PathBuf, Option<bool>)>,
) -> Result<()> {
    // (ancestor, symbolic link owned by root); `None` is an ordinary entry or
    // a failed lookup, which this policy has always ignored.
    for path in paths {
        let absolute = std::path::absolute(path)?;
        for ancestor in absolute.ancestors() {
            let link = match observed.iter().find(|(seen, _)| seen == ancestor) {
                Some((_, link)) => *link,
                None => {
                    let link = std::fs::symlink_metadata(ancestor)
                        .ok()
                        .filter(|metadata| metadata.file_type().is_symlink())
                        .map(|metadata| crate::platform::root_owned(&metadata));
                    if cache {
                        observed.push((ancestor.to_owned(), link));
                    }
                    link
                }
            };
            match link {
                None => (),
                Some(true) if ancestor != absolute => (),
                Some(_) => {
                    return Err(Error::InvalidInput(format!(
                        "Symlink access is disabled: {} (set output.allow_symlinks to true to follow it)",
                        ancestor.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Merge image-analysis entries (`asset`, `alt`, `desc`, `text`, …) into the
/// `images.json` index of `directory`, as a conversion with `--desc` does.
pub fn publish_image_descriptions(
    directory: &Path,
    entries: &[Value],
    source: &str,
    allow_symlinks: bool,
) -> Result<()> {
    let _guard = OUTPUT_LOCK
        .lock()
        .map_err(|_| Error::Conversion("Output lock poisoned".into()))?;
    image_metadata::publish(directory, entries, source, allow_symlinks)
}

pub fn split_frontmatter(text: &str) -> (Map<String, Value>, &str) {
    let rest = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"));
    if let Some(rest) = rest {
        let mut offset = 0;
        for line in rest.split_inclusive('\n') {
            let trimmed = line.strip_suffix('\n').unwrap_or(line);
            let trimmed = trimmed.strip_suffix('\r').unwrap_or(trimmed);
            if trimmed == "---" {
                if let Ok(Value::Object(meta)) = yaml_serde::from_str::<Value>(&rest[..offset]) {
                    let after = &rest[offset + line.len()..];
                    let body = after.trim_start_matches(['\r', '\n']);
                    return (meta, body);
                }
                break;
            }
            offset += line.len();
        }
    }
    (Map::new(), text)
}

/// Whether a YAML 1.1 loader (the reference's PyYAML) would resolve this plain
/// scalar as a boolean, number, null, timestamp, merge or value key instead of
/// a string. The reference writer quotes these, so readers keep strings.
fn yaml11_implicit(text: &str) -> bool {
    static PATTERN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF",
            r"|[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?",
            r"|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)",
            r"|[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+",
            r"|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+|~|null|Null|NULL|<<|=",
            r"|[0-9]{4}-[0-9]{2}-[0-9]{2}",
            r"|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[Tt]|[ \t]+)[0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]*)?",
            r"(?:[ \t]*(?:Z|[-+][0-9]{1,2}(?::[0-9]{2})?))?)$",
        ))
        .expect("valid YAML 1.1 resolver pattern")
    });
    text.is_empty() || PATTERN.is_match(text)
}

fn yaml_entry(key: &str, value: &Value) -> Result<String> {
    let failure = |e: yaml_serde::Error| Error::Conversion(e.to_string());
    let quoted = |text: &str| format!("'{}'", text.replace('\'', "''"));
    let plain_key = key
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        && !key.is_empty()
        && !yaml11_implicit(key);
    match value {
        Value::String(text) if plain_key && yaml11_implicit(text) => {
            Ok(format!("{key}: {}\n", quoted(text)))
        }
        Value::Array(items)
            if plain_key
                && items
                    .iter()
                    .all(|item| item.as_str().is_some_and(|text| !text.contains('\n')))
                && items
                    .iter()
                    .any(|item| item.as_str().is_some_and(yaml11_implicit)) =>
        {
            let mut entry = format!("{key}:\n");
            for text in items.iter().filter_map(Value::as_str) {
                if yaml11_implicit(text) {
                    entry.push_str(&format!("- {}\n", quoted(text)));
                } else {
                    entry.push_str("- ");
                    entry.push_str(&yaml_serde::to_string(text).map_err(failure)?);
                }
            }
            Ok(entry)
        }
        // A nested mapping (OKF's `generated`) quotes its own scalars the same way.
        Value::Object(fields) if plain_key && !fields.is_empty() && holds_implicit(value) => {
            yaml_mapping(key, fields.iter())
        }
        _ => yaml_serde::to_string(&json!({key:value})).map_err(failure),
    }
}

/// A block mapping whose fields are written in the given order.
fn yaml_mapping<'a>(
    key: &str,
    fields: impl Iterator<Item = (&'a String, &'a Value)>,
) -> Result<String> {
    let mut entry = format!("{key}:\n");
    for (name, field) in fields {
        for line in yaml_entry(name, field)?.lines() {
            entry.push_str("  ");
            entry.push_str(line);
            entry.push('\n');
        }
    }
    Ok(entry)
}

/// Whether a mapping holds, at any depth, a string a YAML 1.1 loader would not
/// read back as a string.
fn holds_implicit(value: &Value) -> bool {
    match value {
        Value::String(text) => yaml11_implicit(text),
        Value::Object(fields) => fields.values().any(holds_implicit),
        _ => false,
    }
}

/// A document's own facts a converter reports under `document_meta` (an
/// EPUB's OPF metadata), written after `source` as Python markitai writes
/// them: `authors` a list, the others plain text.
pub(crate) const DOCUMENT_FIELDS: [&str; 5] =
    ["authors", "language", "publisher", "date", "description"];

/// Front matter keys in the order they are written, the reference's order;
/// other keys follow in name order.
pub(crate) const FIELD_ORDER: [&str; 15] = [
    "title",
    "source",
    "author",
    "authors",
    "language",
    "publisher",
    "date",
    "site",
    "published",
    "modified",
    "canonical_url",
    "description",
    "tags",
    "markitai_processed",
    "fetch_strategy",
];

/// The `okf` profile's own keys, written first in Python markitai's
/// `okf_frontmatter` order (`type` leads, as OKF requires it); the rest
/// follow in [`FIELD_ORDER`], then in name order.
const OKF_FIELD_ORDER: [&str; 6] = [
    "type",
    "title",
    "description",
    "resource",
    "tags",
    "generated",
];

/// OKF's `generated` mapping, written `by` then `at` as Python markitai does.
const OKF_GENERATED_ORDER: [&str; 2] = ["by", "at"];

pub fn render(frontmatter: &Map<String, Value>, markdown: &str) -> Result<String> {
    render_profile(frontmatter, markdown, None)
}

/// Front matter in the key order of the output `profile` (`okf` has its own).
pub(crate) fn render_profile(
    frontmatter: &Map<String, Value>,
    markdown: &str,
    profile: Option<&str>,
) -> Result<String> {
    let okf = profile == Some("okf");
    let leading: &[&str] = if okf { &OKF_FIELD_ORDER } else { &[] };
    let mut yaml = String::new();
    let ordered = FIELD_ORDER.iter().filter(|key| !leading.contains(key));
    for key in leading.iter().chain(ordered) {
        let Some(value) = frontmatter.get(*key) else {
            continue;
        };
        match value {
            Value::Object(fields) if okf && *key == "generated" && !fields.is_empty() => {
                let ordered = OKF_GENERATED_ORDER
                    .iter()
                    .filter_map(|name| fields.get_key_value(*name));
                let rest = fields
                    .iter()
                    .filter(|(name, _)| !OKF_GENERATED_ORDER.contains(&name.as_str()));
                yaml.push_str(&yaml_mapping(key, ordered.chain(rest))?);
            }
            _ => yaml.push_str(&yaml_entry(key, value)?),
        }
    }
    for (key, value) in frontmatter {
        if !leading.contains(&key.as_str()) && !FIELD_ORDER.contains(&key.as_str()) {
            yaml.push_str(&yaml_entry(key, value)?);
        }
    }
    Ok(format!("---\n{yaml}---\n\n{markdown}"))
}

/// Render the same document bytes for CLI stdout and persisted files.
pub fn content(result: &ConversionOutput, cfg: &Value, enhanced: bool) -> Result<String> {
    let (body, prefix) = if enhanced {
        (
            result.llm_markdown.as_deref().unwrap_or(&result.markdown),
            result.pure_llm_prefix.as_deref(),
        )
    } else {
        (result.markdown.as_str(), result.pure_prefix.as_deref())
    };
    if result.text_only {
        return Ok(body.to_owned());
    }
    if config::enabled(cfg, "/llm/pure") && cfg["output"]["profile"] != "okf" {
        Ok(format!("{}{body}", prefix.unwrap_or("")))
    } else {
        let metadata = if enhanced {
            &result.frontmatter
        } else {
            result
                .base_frontmatter
                .as_ref()
                .unwrap_or(&result.frontmatter)
        };
        render_profile(
            metadata,
            body,
            cfg.pointer("/output/profile").and_then(Value::as_str),
        )
    }
}

/// Count the finished body into its front matter. Everything that writes a
/// document with front matter ends with this, so the count is of the text
/// written. A source's own front matter, which stays in the body, is not text.
pub(crate) fn set_word_count(metadata: &mut Map<String, Value>, markdown: &str) {
    let (_, body) = split_frontmatter(markdown);
    metadata.insert(
        "word_count".into(),
        json!(crate::word_count::count_markdown(body)),
    );
}

pub(crate) fn apply_profiles(result: &mut ConversionOutput, cfg: &Value) {
    if matches!(
        cfg.pointer("/output/profile").and_then(Value::as_str),
        Some("rag" | "obsidian")
    ) {
        for image in &mut result.images {
            if let Some(asset) = image.get("asset").and_then(Value::as_str)
                && let Some(suffix) = asset.strip_prefix(".markitai/assets/")
            {
                image["asset"] = format!("assets/{suffix}").into();
            }
        }
    }
    if let Some(markdown) = &mut result.llm_markdown {
        if let Some(base) = &mut result.base_frontmatter {
            crate::output_profiles::apply(&mut result.markdown, base, cfg);
        }
        crate::output_profiles::apply(markdown, &mut result.frontmatter, cfg);
        if result.frontmatter.is_empty() && config::enabled(cfg, "/llm/keep_base") {
            result.frontmatter = result.base_frontmatter.clone().unwrap_or_default();
        }
    } else {
        crate::output_profiles::apply(&mut result.markdown, &mut result.frontmatter, cfg);
        result.base_frontmatter = None;
    }
    if cfg["output"]["profile"] == "rag" {
        let mut notices = crate::output_profiles::table_warnings(&result.markdown);
        if let Some(markdown) = &result.llm_markdown {
            notices.extend(crate::output_profiles::table_warnings(markdown));
        }
        for warning in notices {
            if !result.warnings.contains(&warning) {
                result.warnings.push(warning);
            }
        }
    }
    // Keep boundaries throughout extraction and enhancement (including cached
    // results and screenshot alignment). This is a final-output preference,
    // off unless `output.page_markers` asks for the comments.
    if cfg.pointer("/output/page_markers").and_then(Value::as_bool) != Some(true) {
        // Only documents with a possible marker need a full literal-aware
        // scan. Preserve pagination from the final body, even if a prefix
        // turns out to be an example and nothing is removed.
        let has_markers =
            |s: &str| s.contains("<!-- Page number:") || s.contains("<!-- Slide number:");
        let base_has_markers = has_markers(&result.markdown);
        if let Some(markdown) = &mut result.llm_markdown {
            if has_markers(markdown) {
                result.paged_markdown = Some(markdown.clone());
                *markdown = crate::output_profiles::remove_page_markers(markdown);
            }
        } else if base_has_markers {
            result.paged_markdown = Some(result.markdown.clone());
        }
        if base_has_markers {
            let filtered =
                crate::output_profiles::without_markers(&result.markdown, &result.page_sources);
            if filtered != result.markdown {
                let original = std::mem::replace(&mut result.markdown, filtered);
                result.enhancement_source.get_or_insert(original);
            }
        }
    }
    // Last, so that each body's count is of its own final text. Pure (except
    // `okf`, which writes generated front matter) and text-only documents have
    // no generated front matter.
    if (!config::enabled(cfg, "/llm/pure") || cfg["output"]["profile"] == "okf")
        && !result.text_only
    {
        if let Some(markdown) = &result.llm_markdown {
            if let Some(base) = &mut result.base_frontmatter {
                set_word_count(base, &result.markdown);
            }
            set_word_count(&mut result.frontmatter, markdown);
        } else {
            set_word_count(&mut result.frontmatter, &result.markdown);
        }
    }
}

pub fn prepare(source: &str, name: &str, doc: &mut Document, cfg: &Value) -> ConversionOutput {
    // A result field, not front matter.
    let page_sources = doc
        .metadata
        .remove(crate::formats::PDF_PAGE_SOURCES)
        .map(|value| crate::PageSource::list_from(&value))
        .unwrap_or_default();
    let ocr_layout = doc.metadata.remove(crate::pdf_media::OCR_LAYOUT);
    let pdf_figures = doc.metadata.remove(crate::formats::PDF_FIGURES);
    let pure = config::enabled(cfg, "/llm/pure");
    let (mut meta, markdown, pure_prefix) = if pure {
        let (meta, body) = split_frontmatter(&doc.markdown);
        let prefix_len = doc.markdown.len() - body.len();
        (
            meta,
            body.to_owned(),
            (prefix_len > 0).then(|| doc.markdown[..prefix_len].to_owned()),
        )
    } else {
        (Map::new(), crate::markdown::normalize(&doc.markdown), None)
    };
    if !pure {
        let low_confidence = Path::new(name)
            .extension()
            .and_then(|v| v.to_str())
            .is_some_and(|v| ["csv", "tsv", "xml"].contains(&v.to_ascii_lowercase().as_str()));
        // The converter's title when it names the document, else the first
        // heading that does (any level, the historical permissive syntax,
        // headings in code blocks included), else the file name; every
        // candidate as plain text (`titles`). The enhanced output keeps
        // this title.
        let title = doc
            .metadata
            .get("title")
            .and_then(Value::as_str)
            .and_then(|title| crate::titles::usable_title(title, false))
            .or_else(|| {
                (!low_confidence)
                    .then(|| crate::titles::heading_title(&markdown))
                    .flatten()
            })
            .unwrap_or_else(|| {
                if low_confidence {
                    name.to_owned()
                } else {
                    Path::new(name)
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                }
            });
        meta.insert(
            "title".into(),
            json!(title.split_whitespace().collect::<Vec<_>>().join(" ")),
        );
        let source_value = if crate::is_url(source) {
            iri::readable_url(&redact_url(source))
        } else {
            name.to_string()
        };
        meta.insert("source".into(), json!(source_value));
        // A document's own facts its converter reports (an EPUB's authors,
        // language, publisher, date and description), for any source.
        if let Some(Value::Object(facts)) = doc.metadata.get("document_meta") {
            for key in DOCUMENT_FIELDS {
                match facts.get(key) {
                    Some(Value::Null) | None => {}
                    Some(Value::String(text)) if text.is_empty() => {}
                    Some(Value::Array(items)) if items.is_empty() => {}
                    Some(value) => {
                        meta.insert(key.into(), value.clone());
                    }
                }
            }
        }
        meta.insert(
            "markitai_processed".into(),
            json!(Local::now().to_rfc3339_opts(SecondsFormat::Millis, false)),
        );
        if crate::is_url(source) {
            for (key, value) in &doc.metadata {
                if ![
                    "title",
                    "source",
                    "description",
                    "tags",
                    "markitai_processed",
                    "language",
                    "format",
                    // Internal reader identity, not user-facing page metadata.
                    "converter",
                    "document_meta",
                    // Counted in the finished body (`set_word_count`), whichever
                    // reader or service the page came from.
                    "word_count",
                ]
                .contains(&key.as_str())
                    && !value.is_null()
                {
                    let value = match (key.as_str(), value) {
                        ("canonical_url", Value::String(url)) => json!(iri::readable_url(url)),
                        _ => value.clone(),
                    };
                    meta.insert(key.clone(), value);
                }
            }
        }
    }
    ConversionOutput {
        source: source.into(),
        markdown,
        pure_prefix,
        frontmatter: meta,
        warnings: std::mem::take(&mut doc.warnings),
        page_sources,
        ocr_layout,
        pdf_figures,
        ..Default::default()
    }
}

/// A URL as output metadata keeps it: no userinfo, each path segment that
/// carries a secret replaced by `REDACTED`, and no value of a query or
/// form-like fragment parameter that carries a secret (the fetch policy's
/// judgement of segments and parameter names, see [`log_url`]).
/// `text` with a known secret replaced by `marker`: everywhere when it is 4
/// characters or longer, and only where no letter or digit touches it when it
/// is shorter (a local server's placeholder key `x`, a user name `u`), which
/// would otherwise blank that letter throughout. An empty secret hides nothing.
pub fn hide_secret(text: &str, secret: &str, marker: &str) -> String {
    if secret.is_empty() {
        return text.to_owned();
    }
    if secret.chars().count() >= 4 {
        return text.replace(secret, marker);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(secret) {
        let end = start + secret.len();
        let before = rest[..start].chars().next_back();
        let after = rest[end..].chars().next();
        let alone =
            !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric);
        out.push_str(&rest[..start]);
        out.push_str(if alone { marker } else { secret });
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

pub fn redact_url(source: &str) -> String {
    let Ok(mut url) = url::Url::parse(source) else {
        return source.to_owned();
    };
    let repeated = secret_segment_values(&url);
    hide_userinfo_and_path_secrets(&mut url, "REDACTED");
    if let Some(query) = redacted_parameters(url.query(), &repeated) {
        url.set_query(Some(&query));
    }
    if let Some(fragment) = redacted_parameters(url.fragment(), &repeated) {
        url.set_fragment(Some(&fragment));
    }
    url.to_string()
}

/// The decoded text of each path segment that carries a secret: the same
/// token repeated as a query value (`/reset/k7Q2?id=k7Q2`) is that secret too.
fn secret_segment_values(url: &url::Url) -> Vec<String> {
    if url.cannot_be_a_base() {
        return Vec::new();
    }
    let path = url.path();
    let secret = crate::fetch::secret_path_segments(path);
    path.split('/')
        .enumerate()
        .filter(|(index, _)| secret.contains(index))
        .map(|(_, segment)| percent_decoded(segment).unwrap_or_else(|| segment.to_owned()))
        .collect()
}

/// A URL as a log line names it: what [`redact_url`] hides, with the path
/// segments marked `[REDACTED]`, and no query or fragment at all.
/// Text that is not a URL reads `[URL redacted]`.
pub fn log_url(source: &str) -> String {
    let Ok(mut url) = url::Url::parse(source) else {
        return "[URL redacted]".into();
    };
    hide_userinfo_and_path_secrets(&mut url, "[REDACTED]");
    url.set_query(None);
    url.set_fragment(None);
    url.into()
}

/// Drop a URL's userinfo and replace each path segment that carries a secret
/// (the fetch policy's [`crate::fetch::secret_path_segments`]) with `marker`.
fn hide_userinfo_and_path_secrets(url: &mut url::Url, marker: &str) {
    let _ = url.set_username("");
    let _ = url.set_password(None);
    if url.cannot_be_a_base() {
        return;
    }
    let secret = crate::fetch::secret_path_segments(url.path());
    if secret.is_empty() {
        return;
    }
    let path = url
        .path()
        .split('/')
        .enumerate()
        .map(|(index, segment)| {
            if secret.contains(&index) {
                marker
            } else {
                segment
            }
        })
        .collect::<Vec<_>>()
        .join("/");
    url.set_path(&path);
}

/// [`redact_url`] of a URL that carries userinfo or a secret parameter value,
/// `None` for one that carries neither, or only values already redacted (it
/// stays as written).
pub fn url_without_credentials(source: &str) -> Option<String> {
    let parsed = url::Url::parse(source).ok()?;
    let redacted = redact_url(source);
    (redacted != parsed.as_str()).then_some(redacted)
}

/// `name=value` parameters with each secret value replaced (a parameter named
/// like a secret, or a value that repeats one of the path's secret segments),
/// or `None` when none is secret and the text stays as written.
fn redacted_parameters(text: Option<&str>, repeated: &[String]) -> Option<String> {
    let pairs: Vec<(String, String)> = url::form_urlencoded::parse(text?.as_bytes())
        .into_owned()
        .collect();
    let secret = |key: &str, value: &str| {
        crate::fetch::secret_parameter(key) || repeated.iter().any(|token| token == value)
    };
    if !pairs.iter().any(|(key, value)| secret(key, value)) {
        return None;
    }
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in &pairs {
        serializer.append_pair(
            key,
            if secret(key, value) {
                "REDACTED"
            } else {
                value
            },
        );
    }
    Some(serializer.finish())
}

/// A configured address as a settings screen may show it: the text as
/// written, with userinfo and the value of every secret query or fragment
/// parameter (the fetch policy's judgement of its name) replaced by `…`, so
/// `https://user:pw@host/v1?token=x&v=2` reads `https://…@host/v1?token=…&v=2`.
/// An `env:NAME` reference names a variable and is returned as it is.
pub fn masked_url(source: &str) -> String {
    const MASK: &str = "\u{2026}";
    if source.trim_start().starts_with("env:") {
        return source.to_owned();
    }
    let (rest, fragment) = match source.split_once('#') {
        Some((rest, fragment)) => (rest, Some(fragment)),
        None => (source, None),
    };
    let (rest, query) = match rest.split_once('?') {
        Some((rest, query)) => (rest, Some(query)),
        None => (rest, None),
    };
    let (scheme, after) = match rest.find("://") {
        Some(at) => rest.split_at(at + 3),
        None => ("", rest),
    };
    let authority_end = after.find('/').unwrap_or(after.len());
    let (authority, path) = after.split_at(authority_end);
    let mut masked = String::from(scheme);
    match authority.rfind('@') {
        Some(at) => {
            masked.push_str(MASK);
            masked.push_str(&authority[at..]);
        }
        None => masked.push_str(authority),
    }
    masked.push_str(path);
    let parameters = |text: &str| {
        text.split('&')
            .map(|pair| {
                let name = pair.split_once('=').map_or(pair, |(name, _)| name);
                let decoded = url::form_urlencoded::parse(name.as_bytes())
                    .next()
                    .map(|(name, _)| name.into_owned())
                    .unwrap_or_default();
                if crate::fetch::secret_parameter(&decoded) {
                    format!("{name}={MASK}")
                } else {
                    pair.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("&")
    };
    if let Some(query) = query {
        masked.push('?');
        masked.push_str(&parameters(query));
    }
    if let Some(fragment) = fragment {
        masked.push('#');
        masked.push_str(&parameters(fragment));
    }
    masked
}

pub fn url_name(source: &str) -> String {
    let parsed = url::Url::parse(source).ok();
    let host = parsed
        .as_ref()
        .and_then(|u| u.host_str())
        .unwrap_or("page")
        .replace('.', "_");
    let host = match parsed.as_ref().and_then(|u| u.port()) {
        Some(port) => format!("{host}_{port}"),
        None => host,
    };
    // The parser percent-encodes every non-ASCII character of the path, so a
    // URL written as `/人是什么单位` would name its output `%E4%BA%BA….md`;
    // the segment is decoded when it decodes to UTF-8. A last segment that
    // carries a secret (the fetch policy's judgement, as metadata hides it) or
    // already reads `REDACTED` never names a file: the host does.
    let segment = parsed.as_ref().and_then(|u| {
        u.path_segments()?;
        let path = u.path();
        let segments: Vec<&str> = path.split('/').collect();
        let index = segments.iter().rposition(|s| !s.is_empty())?;
        let segment = segments[index];
        if segment == "REDACTED" || crate::fetch::secret_path_segments(path).contains(&index) {
            return None;
        }
        Some(percent_decoded(segment).unwrap_or_else(|| segment.to_owned()))
    });
    // A page named by a query (`item?id=8863`, `watch?v=abc`) carries its
    // identity there; without it two pages of one site share a name. A value
    // that repeats a secret path segment or reads as a secret itself does not.
    let identity = parsed
        .as_ref()
        .and_then(|u| identifying_query(u, &secret_segment_values(u)));
    let raw = match (segment, identity) {
        (Some(path), identity) if parsed.as_ref().is_some_and(|u| u.query().is_some()) => {
            match identity {
                Some(identity) if !path.contains(&identity) => format!("{host}_{path}_{identity}"),
                _ => format!("{host}_{path}"),
            }
        }
        (Some(path), _) => path,
        (None, Some(identity)) => format!("{host}_{identity}"),
        (None, None) => host,
    };
    let raw = parsed.as_ref().and_then(social_status_name).unwrap_or(raw);
    crate::output_name::sanitize(&raw, "unnamed")
}

/// Whether a query parameter names the page itself, as `id`, `v` (a video) or
/// `p` (a WordPress post) do, rather than a view of it, a search or tracking.
fn identifies(key: &str) -> bool {
    if matches!(
        key,
        "id" | "v" | "p" | "pid" | "tid" | "nid" | "aid" | "vid"
    ) {
        return true;
    }
    // `item`, `itemid` and `item_id`; a bare `page` is a page number.
    [
        "story", "article", "post", "topic", "thread", "item", "video", "doc", "page",
    ]
    .iter()
    .any(|noun| {
        key.strip_prefix(noun).is_some_and(|rest| {
            matches!(rest, "id" | "_id") || (rest.is_empty() && *noun != "page")
        })
    })
}

/// The value of the first identifying query parameter that is no secret
/// (`repeated`: the path's secret segments), reduced to letters, digits, `-`,
/// `_` and `.` and at most 64 characters.
fn identifying_query(url: &url::Url, repeated: &[String]) -> Option<String> {
    url.query_pairs().find_map(|(key, value)| {
        if !identifies(&key.to_ascii_lowercase())
            || repeated.iter().any(|token| *token == value)
            || crate::fetch::secret_value(&value)
        {
            return None;
        }
        let mut cleaned = String::new();
        for c in value.chars() {
            if c.is_alphanumeric() || c == '_' || c == '.' {
                cleaned.push(c);
            } else if !cleaned.ends_with('-') {
                cleaned.push('-');
            }
        }
        let cleaned: String = cleaned.trim_matches(['-', '.']).chars().take(64).collect();
        (!cleaned.is_empty()).then_some(cleaned)
    })
}

/// `<user>-status-<id>` for a post on X or Twitter or one of their mirrors,
/// whatever follows the id (`/photo/1`, `/video/1`, `/analytics`) and whatever
/// the query says.
fn social_status_name(url: &url::Url) -> Option<String> {
    let host = url.host_str()?.to_ascii_lowercase();
    let host = host
        .strip_prefix("www.")
        .or_else(|| host.strip_prefix("mobile."))
        .unwrap_or(&host);
    if ![
        "x.com",
        "twitter.com",
        "fxtwitter.com",
        "vxtwitter.com",
        "fixupx.com",
        "fixvx.com",
        "twittpr.com",
    ]
    .contains(&host)
    {
        return None;
    }
    let segments: Vec<&str> = url.path_segments()?.filter(|s| !s.is_empty()).collect();
    let at = segments
        .iter()
        .position(|s| s.eq_ignore_ascii_case("status") || s.eq_ignore_ascii_case("statuses"))?;
    let id = segments
        .get(at + 1)
        .filter(|id| id.len() <= 25 && !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))?;
    // `/i/web/status/<id>` has no user.
    let user = match segments.get(at.checked_sub(1)?)? {
        s if s.eq_ignore_ascii_case("web") && at >= 2 => segments[at - 2],
        s => s,
    };
    (user.len() <= 30 && user.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
        .then(|| format!("{user}-status-{id}"))
}

/// `%XX` sequences of a URL path segment as bytes, when the result is UTF-8.
fn percent_decoded(segment: &str) -> Option<String> {
    let bytes = segment.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && let Some(byte) = bytes
                .get(index + 1..index + 3)
                .and_then(|hex| std::str::from_utf8(hex).ok())
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
        {
            decoded.push(byte);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).ok()
}

/// The stem of the written Markdown: `output.filename` without `.md`, else
/// `output.reserved_stem`, else `name`. It must be one plain file name, so
/// `/`, `..` or `a/` can never place output outside `dir`.
pub fn resolved_stem<'a>(name: &'a str, cfg: &'a Value) -> Result<&'a str> {
    let stem = cfg
        .pointer("/output/filename")
        .and_then(Value::as_str)
        .map(|name| name.strip_suffix(".md").unwrap_or(name))
        .or_else(|| cfg.pointer("/output/reserved_stem").and_then(Value::as_str))
        .unwrap_or(name);
    if Path::new(stem).file_name() != Some(std::ffi::OsStr::new(stem)) {
        return Err(Error::InvalidInput("Output name must be a filename".into()));
    }
    Ok(stem)
}

pub fn should_skip(dir: &Path, name: &str, cfg: &Value) -> Result<bool> {
    if cfg.pointer("/output/on_conflict").and_then(Value::as_str) != Some("skip") {
        return Ok(false);
    }
    let name = resolved_stem(name, cfg)?;
    let base = dir.join(format!("{name}.md"));
    let llm = dir.join(format!("{name}.llm.md"));
    check_user_paths(
        &[&base, &llm],
        config::enabled(cfg, "/output/allow_symlinks"),
        false,
    )?;
    Ok(base.exists() || llm.exists())
}

/// Create the private state directory `path`, and any missing parent, owner-only
/// (0700 on Unix), refusing symbolic links anywhere in it. An existing directory
/// is used as it is.
pub fn create_private_dir(path: &Path) -> std::io::Result<()> {
    check_path(path, false).map_err(std::io::Error::other)?;
    crate::platform::private_directory()
        .recursive(true)
        .create(path)?;
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Private directory is not a regular directory",
        ));
    }
    Ok(())
}

/// Staging for user-facing outputs: documents, assets, sidecars and reports.
/// Like an ordinary new file and the reference writer, the final mode follows
/// the process umask rather than tempfile's private 0600. Ownership records,
/// receipts, locks and service state keep their own restrictive modes.
#[doc(hidden)]
pub fn deliverable_builder<'a, 'b>() -> tempfile::Builder<'a, 'b> {
    #[cfg_attr(not(unix), allow(unused_mut))] // Only Unix sets a mode.
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    builder
}

fn atomic_write(path: &Path, bytes: &[u8], overwrite: bool) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| Error::InvalidInput("Output has no parent".into()))?;
    let mut temp = deliverable_builder().tempfile_in(parent)?;
    temp.write_all(bytes)?;
    // The bytes precede the name; neither this write nor its rename was ever
    // followed by a directory synchronization.
    fence::order_staged(temp.as_file())?;
    if overwrite {
        crate::platform::persist(temp, path).map_err(|e| Error::Io(e.error))?;
    } else {
        crate::platform::persist_noclobber(temp, path).map_err(|e| Error::Io(e.error))?;
    }
    fence::note("published");
    Ok(())
}

/// Explicit native publication authority; no process-global callback is used.
#[doc(hidden)]
pub trait Publication: Send + Sync {
    fn skip_existing(&self) -> bool;
    fn publish(&self, path: &Path, bytes: &[u8]) -> Result<()>;
}

/// Exact final document bytes awaiting an explicitly owned publication.
#[doc(hidden)]
pub struct RenderedMember {
    pub path: std::path::PathBuf,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct PreparedOutput {
    pub(crate) members: Vec<RenderedMember>,
    metadata: Option<PreparedImageMetadata>,
}
struct PreparedImageMetadata {
    directory: std::path::PathBuf,
    images: Vec<Value>,
    source: String,
    allow_symlinks: bool,
}
impl PreparedOutput {
    pub(crate) fn finalize(self) -> Result<()> {
        if let Some(metadata) = self.metadata {
            let _guard = OUTPUT_LOCK
                .lock()
                .map_err(|_| Error::Conversion("Output lock poisoned".into()))?;
            image_metadata::publish(
                &metadata.directory,
                &metadata.images,
                &metadata.source,
                metadata.allow_symlinks,
            )?;
        }
        Ok(())
    }
}

pub(crate) enum Screenshots<'a> {
    New(&'a [Asset]),
    /// Document captures have frozen names and retain their native Markdown.
    PublishedPages(&'a [Asset]),
}

pub(crate) struct WritePolicy<'a, 'b> {
    pub(crate) publication: Option<&'a dyn Publication>,
    pub(crate) prepared: Option<&'b mut PreparedOutput>,
}

pub(crate) fn write_document_mode(
    dir: &Path,
    name: &str,
    result: &mut ConversionOutput,
    assets: &[Asset],
    screenshots: Screenshots<'_>,
    cfg: &Value,
    policy: WritePolicy<'_, '_>,
) -> Result<()> {
    let WritePolicy {
        publication,
        mut prepared,
    } = policy;
    let _guard = OUTPUT_LOCK
        .lock()
        .map_err(|_| Error::Conversion("Output lock poisoned".into()))?;
    let allow_symlinks = config::enabled(cfg, "/output/allow_symlinks");
    let mut checked_dirs = Vec::new();
    let mut dir_check = DirCheck {
        existing_dir: false,
        strict_ok: true,
    };
    if !allow_symlinks {
        check_user_links_observed(
            dir,
            true,
            &mut checked_dirs,
            &mut Vec::new(),
            Some(&mut dir_check),
        )?;
    }
    let explicit_name = cfg.pointer("/output/filename").and_then(Value::as_str);
    let name = resolved_stem(name, cfg)?;
    if !dir_check.existing_dir {
        std::fs::create_dir_all(dir)?;
    }
    // User aliases end at this boundary. Asset and image-index metadata below
    // the physical parent retains its strict no-follow path policy.
    let physical_dir = if allow_symlinks || (dir_check.existing_dir && dir_check.strict_ok) {
        None
    } else {
        check_path(dir, allow_symlinks)
            .is_err()
            .then(|| crate::platform::canonicalize(dir))
            .transpose()?
    };
    if physical_dir.is_some() || !dir_check.existing_dir {
        checked_dirs.clear();
    }
    let dir = physical_dir.as_deref().unwrap_or(dir);
    let mode = cfg
        .pointer("/output/on_conflict")
        .and_then(Value::as_str)
        .unwrap_or("rename");
    let mut stem = name.to_owned();
    let mut revision = 2;
    loop {
        let base = dir.join(format!("{stem}.md"));
        let enhanced = dir.join(format!("{stem}.llm.md"));
        check_user_paths_with_checked(
            &[&base, &enhanced],
            allow_symlinks,
            false,
            &mut checked_dirs,
        )?;
        if publication.is_some() || !base.exists() && !enhanced.exists() || mode == "overwrite" {
            break;
        }
        if mode == "skip" {
            result.skip_reason = Some("exists".into());
            result.markdown.clear();
            return Ok(());
        }
        stem = format!("{name}.v{revision}");
        revision += 1;
    }
    let visible = matches!(
        cfg.pointer("/output/profile").and_then(Value::as_str),
        Some("rag" | "obsidian")
    );
    let asset_prefix = if visible {
        "assets"
    } else {
        ".markitai/assets"
    };
    let mut replacements = HashMap::with_capacity(assets.len());
    let mut published: Vec<(PathBuf, &Vec<u8>)> = Vec::new();
    if !assets.is_empty() {
        let asset_dir = join_relative(dir, asset_prefix);
        let mut observed_assets: Vec<(PathBuf, Option<bool>)> = Vec::new();
        if !allow_symlinks {
            check_paths_observed(&[&asset_dir], true, &mut observed_assets)?;
        }
        let asset_dir_ready = std::fs::symlink_metadata(&asset_dir)
            .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_dir());
        if !asset_dir_ready {
            std::fs::create_dir_all(&asset_dir)?;
            observed_assets.clear();
        }
        for asset in assets {
            let extension = Path::new(&asset.name)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("bin");
            let safe_extension: String = extension
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .take(12)
                .collect();
            let safe_extension = if safe_extension.is_empty() {
                "bin"
            } else {
                safe_extension.as_str()
            };
            let digest = crate::hex(Sha256::digest(&asset.bytes));
            let filename = format!("{}.{}", &digest[..24], safe_extension);
            let path = asset_dir.join(&filename);
            if !allow_symlinks {
                check_paths_observed(&[&path], true, &mut observed_assets)?;
            }
            if !result.assets.contains(&path) {
                published.push((path.clone(), &asset.bytes));
            }
            let before = format!("{asset_prefix}/{}", asset.name);
            let after = format!("{asset_prefix}/{filename}");
            replacements.entry(before).or_insert(after);
            if !result.assets.contains(&path) {
                result.assets.push(path);
            }
        }
    }
    crate::asset_store::insert_or_verify_all(&published)?;
    if !replacements.is_empty() {
        result.markdown = rewrite_asset_references(&result.markdown, &replacements);
        if let Some(source) = &mut result.enhancement_source {
            *source = rewrite_asset_references(source, &replacements);
        }
        if let Some(paged) = &mut result.paged_markdown {
            *paged = rewrite_asset_references(paged, &replacements);
            *paged = rewrite_hidden_pictures(paged, &replacements);
        }
        if let Some(md) = &mut result.llm_markdown {
            *md = rewrite_asset_references(md, &replacements);
            *md = rewrite_hidden_pictures(md, &replacements);
        }
    }
    for image in &mut result.images {
        let asset = image
            .get("asset")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Conversion("Image analysis has no associated asset".into()))?;
        let published = replacements.get(asset).ok_or_else(|| {
            Error::Conversion("Image analysis refers to an asset that was not published".into())
        })?;
        image["asset"] = std::path::absolute(join_relative(dir, published))?
            .to_string_lossy()
            .as_ref()
            .into();
    }
    let (screenshots, published) = match screenshots {
        Screenshots::New(shots) => (shots, false),
        Screenshots::PublishedPages(shots) => (shots, true),
    };
    for screenshot in screenshots {
        let path = if published {
            let path = join_relative(dir, ".markitai/screenshots").join(&screenshot.name);
            check_path(&path, allow_symlinks)?;
            if screenshot_matches(&path, &screenshot.bytes)? != Some(true) {
                return Err(Error::Conversion("A published page screenshot changed during conversion; document publication stopped to preserve its references".into()));
            }
            path
        } else {
            publish_screenshot(dir, screenshot, allow_symlinks)?
        };
        if !result.screenshots.contains(&path) {
            result.screenshots.push(path);
        }
    }
    let capture_only = crate::is_url(&result.source)
        && !published
        && config::enabled(cfg, "/screenshot/screenshot_only")
        && !(config::enabled(cfg, "/llm/enabled") && config::enabled(cfg, "/llm/pure"));
    if !capture_only && (result.llm_markdown.is_none() || config::enabled(cfg, "/llm/keep_base")) {
        let path = dir.join(format!("{stem}.md"));
        let content = content(result, cfg, false)?;
        if let Some(prepared) = prepared.as_deref_mut() {
            prepared.members.push(RenderedMember {
                path: path.clone(),
                bytes: content.into_bytes(),
            });
        } else if let Some(publication) = publication {
            publication.publish(&path, content.as_bytes())?;
        } else {
            atomic_write(&path, content.as_bytes(), mode == "overwrite")?;
        }
        result.output_path = Some(path);
    }
    if result.llm_markdown.is_some() {
        let path = if explicit_name.is_some() && !config::enabled(cfg, "/llm/keep_base") {
            dir.join(format!("{stem}.md"))
        } else {
            dir.join(format!("{stem}.llm.md"))
        };
        let content = content(result, cfg, true)?;
        if let Some(prepared) = prepared.as_deref_mut() {
            prepared.members.push(RenderedMember {
                path: path.clone(),
                bytes: content.into_bytes(),
            });
        } else if let Some(publication) = publication {
            publication.publish(&path, content.as_bytes())?;
        } else {
            atomic_write(&path, content.as_bytes(), mode == "overwrite")?;
        }
        result.llm_output_path = Some(path);
    }
    if config::enabled(cfg, "/image/desc_enabled") && !result.images.is_empty() {
        let source = if crate::is_url(&result.source) {
            result
                .llm_output_path
                .as_ref()
                .or(result.output_path.as_ref())
                .and_then(|path| path.file_stem())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        } else {
            result.source.clone()
        };
        if let Some(prepared) = prepared {
            prepared.metadata = Some(PreparedImageMetadata {
                directory: dir.join(asset_prefix),
                images: result.images.clone(),
                source,
                allow_symlinks,
            });
        } else {
            image_metadata::publish(
                &dir.join(asset_prefix),
                &result.images,
                &source,
                allow_symlinks,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn relink_screenshots(markdown: &str, renames: &[(String, String)]) -> String {
    if renames.is_empty() {
        return markdown.to_owned();
    }
    let mut owned_comments = Vec::with_capacity(renames.len());
    let mut asset_map = HashMap::with_capacity(renames.len());
    for (old, new) in renames {
        asset_map.insert(
            format!(".markitai/screenshots/{old}"),
            format!(".markitai/screenshots/{new}"),
        );
        if let (Some(old_dest), Some(new_dest)) = (
            stdout_assets::comment_destination(old),
            stdout_assets::comment_destination(new),
        ) {
            owned_comments.push((old_dest, new_dest));
        }
    }
    let comments: HashMap<&str, String> = owned_comments
        .iter()
        .map(|(old, new)| (old.as_str(), new.clone()))
        .collect();
    stdout_assets::relink_comments(&rewrite_asset_references(markdown, &asset_map), &comments)
}

pub(crate) fn publish_page_screenshots(
    dir: &Path,
    screenshots: &mut [Asset],
    cfg: &Value,
) -> Result<()> {
    let _guard = OUTPUT_LOCK
        .lock()
        .map_err(|_| Error::Conversion("Output publication lock poisoned".into()))?;
    let allow_symlinks = config::enabled(cfg, "/output/allow_symlinks");
    let mut dir_check = DirCheck {
        existing_dir: false,
        strict_ok: true,
    };
    if !allow_symlinks {
        check_user_links_observed(
            dir,
            true,
            &mut Vec::new(),
            &mut Vec::new(),
            Some(&mut dir_check),
        )?;
    }
    if screenshots.is_empty() {
        return Ok(());
    }
    if !dir_check.existing_dir {
        std::fs::create_dir_all(dir)?;
    }
    let physical_dir = if allow_symlinks || (dir_check.existing_dir && dir_check.strict_ok) {
        None
    } else {
        check_path(dir, allow_symlinks)
            .is_err()
            .then(|| crate::platform::canonicalize(dir))
            .transpose()?
    };
    let dir = physical_dir.as_deref().unwrap_or(dir);
    for screenshot in screenshots {
        let path = publish_screenshot(dir, screenshot, allow_symlinks)?;
        screenshot.name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| Error::Conversion("Screenshot filename is not UTF-8".into()))?
            .to_owned();
    }
    Ok(())
}

fn publish_screenshot(
    dir: &Path,
    screenshot: &Asset,
    allow_symlinks: bool,
) -> Result<std::path::PathBuf> {
    let name = Path::new(&screenshot.name);
    if name.components().count() != 1
        || !matches!(name.components().next(), Some(Component::Normal(_)))
    {
        return Err(Error::InvalidInput(
            "Screenshot name must be a filename".into(),
        ));
    }
    let directory = join_relative(dir, ".markitai/screenshots");
    check_path(&directory, allow_symlinks)?;
    std::fs::create_dir_all(&directory)?;
    let stem = name.file_stem().unwrap_or_default().to_string_lossy();
    let extension = name.extension().unwrap_or_default().to_string_lossy();
    for revision in 1u64.. {
        let filename = if revision == 1 {
            screenshot.name.clone()
        } else {
            format!("{stem}.v{revision}.{extension}")
        };
        let path = directory.join(filename);
        check_path(&path, allow_symlinks)?;
        if screenshot_matches(&path, &screenshot.bytes)? == Some(false) {
            continue;
        }
        // Capture names remain recognizable. Changed captures get new names,
        // preserving images referenced by earlier results and history entries.
        crate::asset_store::insert_or_verify(&path, &screenshot.bytes)?;
        return Ok(path);
    }
    unreachable!("the revision range is unbounded")
}

fn screenshot_matches(path: &Path, expected: &[u8]) -> Result<Option<bool>> {
    use std::io::Read;
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file() {
        return Err(Error::InvalidInput(
            "Screenshot destination is not a regular file".into(),
        ));
    }
    if metadata.len() != expected.len() as u64 {
        return Ok(Some(false));
    }
    // Do not block if a concurrently changed destination becomes a FIFO.
    let mut file = crate::platform::open_read(path, true)?;
    if !file.metadata()?.is_file() {
        return Err(Error::InvalidInput(
            "Screenshot destination changed file type".into(),
        ));
    }
    let mut buffer = [0u8; 32 * 1024];
    for bytes in expected.chunks(buffer.len()) {
        match file.read_exact(&mut buffer[..bytes.len()]) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Ok(Some(false));
            }
            Err(error) => return Err(error.into()),
        }
        if &buffer[..bytes.len()] != bytes {
            return Ok(Some(false));
        }
    }
    Ok(Some(file.read(&mut buffer[..1])? == 0))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_hidden_picture_names_the_published_asset_and_other_comments_stay() {
        let replacements = HashMap::from([(
            ".markitai/assets/a.jpg".to_owned(),
            ".markitai/assets/0123.jpg".to_owned(),
        )]);
        let markdown = "<!-- ![Image on page 1](.markitai/assets/a.jpg) -->\n\n<!-- note ![x](.markitai/assets/a.jpg) -->\n\n![Seen](.markitai/assets/a.jpg)\n";
        assert_eq!(
            rewrite_hidden_pictures(markdown, &replacements),
            "<!-- ![Image on page 1](.markitai/assets/0123.jpg) -->\n\n<!-- note ![x](.markitai/assets/a.jpg) -->\n\n![Seen](.markitai/assets/a.jpg)\n"
        );
    }

    #[test]
    fn masked_urls_hide_userinfo_and_secret_parameters_and_keep_the_rest() {
        for (source, shown) in [
            (
                "https://user:password@example.test/private?token=secret&v=2",
                "https://\u{2026}@example.test/private?token=\u{2026}&v=2",
            ),
            (
                "https://api.example.test/v1?api_key=k&sig=s&api-version=2024-10-21",
                "https://api.example.test/v1?api_key=\u{2026}&sig=\u{2026}&api-version=2024-10-21",
            ),
            (
                "http://u@127.0.0.1:9133/v1",
                "http://\u{2026}@127.0.0.1:9133/v1",
            ),
            (
                "https://host/v1#access_token=t&x=1",
                "https://host/v1#access_token=\u{2026}&x=1",
            ),
            ("https://host/a@b/v1", "https://host/a@b/v1"),
            ("localhost:8000/v1?key=k", "localhost:8000/v1?key=\u{2026}"),
            ("user:pw@localhost:8000", "\u{2026}@localhost:8000"),
            ("https://api.openai.com/v1", "https://api.openai.com/v1"),
            ("env:OPENAI_API_BASE", "env:OPENAI_API_BASE"),
            ("", ""),
        ] {
            assert_eq!(masked_url(source), shown, "{source}");
        }
    }

    #[test]
    fn a_url_without_credentials_is_named_only_when_it_carried_some() {
        for (source, shown) in [
            (
                "http://alice:pw@example.test/a?api_key=k1&v=2",
                Some("http://example.test/a?api_key=REDACTED&v=2"),
            ),
            ("https://bob@example.test/", Some("https://example.test/")),
            (
                "https://example.test/a#access_token=t",
                Some("https://example.test/a#access_token=REDACTED"),
            ),
            // Nothing to remove: the address stays as written.
            ("https://example.test", None),
            ("https://example.test/a b?q=1", None),
            ("https://example.test/a?api_key=REDACTED", None),
            // A secret path segment is a credential too.
            (
                "http://127.0.0.1:8080/reset/Ab3dEf9GhIjK1mN2oP4qR7sT",
                Some("http://127.0.0.1:8080/reset/REDACTED"),
            ),
            ("https://example.test/reset/REDACTED", None),
            // The same secret repeated as a query value is hidden there too.
            (
                "https://example.test/reset/k7Q2mX9p?id=k7Q2mX9p&lang=en",
                Some("https://example.test/reset/REDACTED?id=REDACTED&lang=en"),
            ),
            ("not a url", None),
        ] {
            assert_eq!(
                url_without_credentials(source).as_deref(),
                shown,
                "{source}"
            );
        }
    }
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    fn write(
        dir: &Path,
        name: &str,
        result: &mut ConversionOutput,
        assets: &[Asset],
        cfg: &Value,
    ) -> Result<()> {
        write_document(dir, name, result, assets, Screenshots::New(&[]), cfg, None)
    }

    fn write_document(
        dir: &Path,
        name: &str,
        result: &mut ConversionOutput,
        assets: &[Asset],
        screenshots: Screenshots<'_>,
        cfg: &Value,
        publication: Option<&dyn Publication>,
    ) -> Result<()> {
        let policy = WritePolicy {
            publication,
            prepared: None,
        };
        write_document_mode(dir, name, result, assets, screenshots, cfg, policy)
    }

    struct FailAt {
        fail_at: usize,
        calls: Mutex<Vec<(PathBuf, Vec<u8>)>>,
    }
    impl Publication for FailAt {
        fn skip_existing(&self) -> bool {
            false
        }
        fn publish(&self, path: &Path, bytes: &[u8]) -> Result<()> {
            let count = {
                let mut calls = self.calls.lock().unwrap();
                calls.push((path.to_owned(), bytes.to_vec()));
                calls.len()
            };
            if count == self.fail_at {
                return Err(Error::Conversion("fixture publication denied".into()));
            }
            std::fs::write(path, bytes)?;
            Ok(())
        }
    }

    #[test]
    fn paired_publication_failure_preserves_successful_member_and_never_falls_back_or_renames() {
        for fail_at in [1, 2] {
            let root = tempfile::tempdir().unwrap();
            let base = root.path().join("fixed.md");
            let enhanced = root.path().join("fixed.llm.md");
            std::fs::write(&base, "old base bytes").unwrap();
            std::fs::write(&enhanced, "old enhanced bytes").unwrap();
            let base_bytes = "Base 世界 with two spaces  \n\n";
            let enhanced_bytes = "Enhanced body\n```text\n  literal  \n```\n";
            let mut result = ConversionOutput {
                markdown: base_bytes.into(),
                llm_markdown: Some(enhanced_bytes.into()),
                ..Default::default()
            };
            let publication = FailAt {
                fail_at,
                calls: Mutex::new(Vec::new()),
            };
            let cfg = json!({
                "llm":{"enabled":false,"pure":true,"keep_base":true},
                "output":{"on_conflict":"rename","reserved_stem":"fixed"}
            });
            let error = write_document(
                root.path(),
                "source.txt",
                &mut result,
                &[],
                Screenshots::New(&[]),
                &cfg,
                Some(&publication),
            )
            .unwrap_err();
            assert!(
                matches!(error, Error::Conversion(ref message) if message == "fixture publication denied")
            );
            let calls = publication.calls.lock().unwrap();
            assert_eq!(calls.len(), fail_at);
            assert_eq!(calls[0], (base.clone(), base_bytes.as_bytes().to_vec()));
            if fail_at == 1 {
                assert_eq!(std::fs::read(&base).unwrap(), b"old base bytes");
                assert!(result.output_path.is_none());
            } else {
                assert_eq!(
                    calls[1],
                    (enhanced.clone(), enhanced_bytes.as_bytes().to_vec())
                );
                assert_eq!(std::fs::read(&base).unwrap(), base_bytes.as_bytes());
                assert_eq!(result.output_path.as_ref(), Some(&base));
            }
            assert_eq!(std::fs::read(&enhanced).unwrap(), b"old enhanced bytes");
            assert!(result.llm_output_path.is_none());
            let mut names: Vec<_> = std::fs::read_dir(root.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            names.sort();
            assert_eq!(
                names,
                vec![
                    std::ffi::OsString::from("fixed.llm.md"),
                    std::ffi::OsString::from("fixed.md")
                ]
            );
        }
    }

    #[test]
    fn persisted_urls_lose_signatures_codes_and_fragment_tokens() {
        for (source, persisted) in [
            // An Azure SAS signature and an OAuth authorization code.
            (
                "https://acct.blob.core.windows.net/c/f.pdf?sv=2022-11-02&sig=abc%2Bdef&se=2026",
                "https://acct.blob.core.windows.net/c/f.pdf?sv=2022-11-02&sig=REDACTED&se=2026",
            ),
            (
                "https://app.test/callback?code=one-time&state=s1",
                "https://app.test/callback?code=REDACTED&state=s1",
            ),
            // An implicit-flow token in the fragment; a plain anchor stays.
            (
                "https://app.test/#access_token=abc&expires_in=3600",
                "https://app.test/#access_token=REDACTED&expires_in=3600",
            ),
            (
                "https://user:pass@example.test/a?api_key=k#section-2",
                "https://example.test/a?api_key=REDACTED#section-2",
            ),
            // Secret path segments: after a token route, named like a secret,
            // or long and random-looking; ordinary segments stay.
            (
                "http://127.0.0.1:8080/reset/Ab3dEf9GhIjK1mN2oP4qR7sT",
                "http://127.0.0.1:8080/reset/REDACTED",
            ),
            (
                "https://example.test/token=Zx9Yw8Vu7Ts6Rq5Po4Nm/page?v=2",
                "https://example.test/REDACTED/page?v=2",
            ),
            (
                "https://example.test/files/Kq8Lm2Np4Rt6Vx9Zb3Dg5Hj7Fw1Sy0Ac/missing",
                "https://example.test/files/REDACTED/missing",
            ),
            (
                "https://example.test/verify/123456?next=/home",
                "https://example.test/verify/REDACTED?next=/home",
            ),
            (
                "https://example.test/reset/how-to-reset-a-router",
                "https://example.test/reset/how-to-reset-a-router",
            ),
            (
                "https://example.test/wiki/%E4%B8%AD%E6%96%87",
                "https://example.test/wiki/%E4%B8%AD%E6%96%87",
            ),
            // Password spellings are secret names.
            (
                "https://example.test/a?pass=p1&pw=p2&passphrase=p3&v=2",
                "https://example.test/a?pass=REDACTED&pw=REDACTED&passphrase=REDACTED&v=2",
            ),
            // Nothing secret: the query is kept as written, not re-encoded.
            (
                "https://example.test/a?flag&q=a%20b&x=~#top",
                "https://example.test/a?flag&q=a%20b&x=~#top",
            ),
        ] {
            assert_eq!(redact_url(source), persisted, "{source}");
        }
    }

    /// The log and output metadata hide the same path segments and secret
    /// names; the log keeps no query or fragment at all.
    #[test]
    fn log_urls_hide_what_persisted_urls_hide_and_drop_the_query() {
        for (source, logged) in [
            (
                "http://alice:pw@127.0.0.1:8080/reset/Ab3dEf9GhIjK1mN2oP4qR7sT?pass=p1#t",
                "http://127.0.0.1:8080/reset/[REDACTED]",
            ),
            (
                "https://example.test/token=Zx9Yw8Vu7Ts6Rq5Po4Nm/page",
                "https://example.test/[REDACTED]/page",
            ),
            (
                "https://example.test/wiki/%E4%B8%AD%E6%96%87?q=1",
                "https://example.test/wiki/%E4%B8%AD%E6%96%87",
            ),
            ("not a url", "[URL redacted]"),
        ] {
            assert_eq!(log_url(source), logged, "{source}");
            if let Ok(mut persisted) = url::Url::parse(&redact_url(source)) {
                persisted.set_query(None);
                persisted.set_fragment(None);
                assert_eq!(persisted.as_str().replace("REDACTED", "[REDACTED]"), logged);
            }
        }
    }

    #[test]
    fn native_pdf_page_breaks_do_not_split_tight_lists_or_han_prose() {
        let pages = "<!-- Page number: 1 -->\n\n這一段介紹學生如何運用已經學\n\n<!-- Page number: 2 -->\n\n習的知識解決生活中的問題。\n\n- 第一項\n- 第二項\n\n<!-- Page number: 3 -->\n\n- 第三項\n- 第四項\n";
        let mut result = ConversionOutput {
            markdown: pages.into(),
            page_sources: (1..=3)
                .map(|page| crate::PageSource {
                    page,
                    source: "text".into(),
                    reason: "text layer trusted".into(),
                })
                .collect(),
            ..Default::default()
        };
        apply_profiles(&mut result, &json!({"output":{"page_markers":true}}));
        assert_eq!(result.markdown, pages);
        apply_profiles(&mut result, &json!({}));
        assert_eq!(
            result.markdown,
            "這一段介紹學生如何運用已經學習的知識解決生活中的問題。\n\n- 第一項\n- 第二項\n- 第三項\n- 第四項\n"
        );
        assert_eq!(result.paged_markdown.as_deref(), Some(pages));
        assert_eq!(result.enhancement_source(), pages);
    }

    #[test]
    fn page_marker_output_preference_covers_base_enhanced_and_pure_results() {
        let source = "<!-- Slide number: 1 -->\n# First\n\n<!-- Page number: 2 -->\n\n<!-- Slide number: 3 -->\nLast\n";
        for enabled in [true, false] {
            for enhanced in [true, false] {
                for pure in [true, false] {
                    let cfg = config::normalize(&json!({"output":{"page_markers":enabled},"llm":{"pure":pure,"keep_base":true}})).unwrap();
                    let mut result = ConversionOutput {
                        markdown: source.into(),
                        llm_markdown: enhanced.then(|| source.replace("Last", "Enhanced last")),
                        ..Default::default()
                    };
                    apply_profiles(&mut result, &cfg);
                    assert_eq!(result.markdown.contains("Slide number:"), enabled);
                    assert_eq!(result.markdown.contains("Page number:"), enabled);
                    assert_eq!(result.enhancement_source(), source);
                    let serialized = serde_json::to_value(&result).unwrap();
                    assert!(serialized.get("enhancement_source").is_none());
                    assert!(result.markdown.contains("# First"));
                    assert!(result.markdown.contains("Last"));
                    if let Some(markdown) = &result.llm_markdown {
                        assert_eq!(markdown.contains("Slide number:"), enabled);
                        assert_eq!(markdown.contains("Page number:"), enabled);
                        assert!(markdown.contains("Enhanced last"));
                    }
                }
            }
        }
        let mut result = ConversionOutput {
            markdown: source.into(),
            ..Default::default()
        };
        // Markers are off by default; the enhancement source keeps them.
        apply_profiles(&mut result, &config::defaults());
        assert_eq!(result.markdown, "# First\n\nLast\n");
        assert_eq!(result.enhancement_source(), source);
    }

    #[test]
    fn chained_enhancement_keeps_slide_boundaries_and_published_asset_paths() {
        for profile in [None, Some("obsidian"), Some("rag")] {
            let root = tempfile::tempdir().unwrap();
            let cfg =
                config::normalize(&json!({"output":{"page_markers":false,"profile":profile}}))
                    .unwrap();
            let asset = Asset {
                name: "original.png".into(),
                bytes: vec![1, 2, 3],
            };
            let digest = crate::hex(Sha256::digest(&asset.bytes));
            let prefix = if profile.is_some() {
                "assets"
            } else {
                ".markitai/assets"
            };
            let target = format!("{prefix}/{}.png", &digest[..24]);
            let mut result = ConversionOutput {
                markdown:"<!-- Slide number: 1 -->\n# Slide\n\n![Figure](.markitai/assets/original.png)\n".into(),
                ..Default::default()
            };
            apply_profiles(&mut result, &cfg);
            write(root.path(), "slides", &mut result, &[asset], &cfg).unwrap();
            assert!(result.markdown.contains(&target));
            assert!(result.enhancement_source().contains(&target));
            assert!(!result.enhancement_source().contains("original.png"));
            assert!(!result.markdown.contains("Slide number:"));
            // Enhancement keeps slide boundaries under every profile.
            assert!(result.enhancement_source().contains("Slide number:"));
            assert!(root.path().join(target).exists());
        }
    }

    #[test]
    fn frontmatter_quotes_implicit_strings_inside_a_nested_mapping() {
        // OKF's generation time: unquoted, a YAML reader takes it for a timestamp.
        let mut frontmatter = Map::new();
        frontmatter.insert(
            "generated".into(),
            json!({"at":"2026-10-22T10:49:28Z","by":"markitai/2.0.0","nested":{"mode":"yes","n":2}}),
        );
        let rendered = render(&frontmatter, "Body\n").unwrap();
        assert_eq!(
            rendered,
            "---\ngenerated:\n  at: '2026-10-22T10:49:28Z'\n  by: markitai/2.0.0\n  nested:\n    mode: 'yes'\n    n: 2\n---\n\nBody\n"
        );
        let (parsed, body) = split_frontmatter(&rendered);
        assert_eq!(Value::Object(parsed), Value::Object(frontmatter));
        assert_eq!(body, "Body\n");
    }

    #[test]
    fn frontmatter_quotes_yaml11_implicit_strings_like_the_reference_writer() {
        // Expected spellings were produced by PyYAML safe_dump, the reference writer.
        for (value, expected) in [
            (
                "2026-09-29T22:30:13.781+08:00",
                "'2026-09-29T22:30:13.781+08:00'",
            ),
            ("2026-09-29", "'2026-09-29'"),
            ("2026-9-9 1:02:03", "'2026-9-9 1:02:03'"),
            ("yes", "'yes'"),
            ("Off", "'Off'"),
            ("1:30", "'1:30'"),
            ("0x1F", "'0x1F'"),
            ("1_000", "'1_000'"),
            ("0755", "'0755'"),
            ("+1", "'+1'"),
            ("3.", "'3.'"),
            (".inf", "'.inf'"),
            ("~", "'~'"),
            ("null", "'null'"),
            ("", "''"),
            ("=", "'='"),
            ("<<", "'<<'"),
            ("plain text", "plain text"),
            ("y", "y"),
        ] {
            let mut frontmatter = Map::new();
            frontmatter.insert("markitai_processed".into(), json!(value));
            let rendered = render(&frontmatter, "Body\n").unwrap();
            assert_eq!(
                rendered,
                format!("---\nmarkitai_processed: {expected}\n---\n\nBody\n"),
                "{value:?}"
            );
            let parsed: serde_json::Value =
                yaml_serde::from_str(rendered.split("---\n").nth(1).unwrap()).unwrap();
            assert_eq!(parsed["markitai_processed"], json!(value), "{value:?}");
        }
        let mut frontmatter = Map::new();
        frontmatter.insert("tags".into(), json!(["2026", "o'clock", "on", "topic"]));
        frontmatter.insert("title".into(), json!("It's 2026-01-02"));
        let rendered = render(&frontmatter, "").unwrap();
        assert_eq!(
            rendered,
            "---\ntitle: It's 2026-01-02\ntags:\n- '2026'\n- o'clock\n- 'on'\n- topic\n---\n\n"
        );
    }
    #[test]
    fn screenshot_comparison_rejects_special_files_and_large_existing_payloads() {
        let root = tempfile::tempdir().unwrap();
        let large = root.path().join("large.jpg");
        std::fs::File::create(&large)
            .unwrap()
            .set_len(8 * 1024 * 1024 * 1024)
            .unwrap();
        assert_eq!(screenshot_matches(&large, b"small").unwrap(), Some(false));
        assert!(screenshot_matches(root.path(), b"x").is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let fifo = root.path().join("capture.jpg");
            let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
            assert!(screenshot_matches(&fifo, b"x").is_err());
        }
    }

    #[test]
    fn published_pdf_screenshots_fail_if_changed_before_document_write() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config::normalize(&json!({"llm":{"enabled":false}})).unwrap();
        let mut shots = [Asset {
            name: "report.page0001.jpg".into(),
            bytes: b"original capture".to_vec(),
        }];
        publish_page_screenshots(dir.path(), &mut shots, &cfg).unwrap();
        let capture = dir
            .path()
            .join(".markitai/screenshots")
            .join(&shots[0].name);
        std::fs::write(&capture, b"concurrent changed capture").unwrap();
        let mut result = ConversionOutput {
            source: "report.pdf".into(),
            markdown: "PDF body".into(),
            ..Default::default()
        };
        let error = write_document(
            dir.path(),
            "report.pdf",
            &mut result,
            &[],
            Screenshots::PublishedPages(&shots),
            &cfg,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("changed during conversion"));
        assert!(!dir.path().join("report.pdf.md").exists());
        assert!(!capture.with_file_name("report.page0001.v2.jpg").exists());
        assert_eq!(
            std::fs::read(&capture).unwrap(),
            b"concurrent changed capture"
        );
    }

    #[test]
    fn screenshot_only_publishes_all_tiles_and_preserves_previous_captures() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config::normalize(
            &json!({"screenshot":{"screenshot_only":true},"llm":{"enabled":false}}),
        )
        .unwrap();
        let mut result = ConversionOutput {
            source: "https://example.test/page".into(),
            ..Default::default()
        };
        let shots = [
            Asset {
                name: "example.test_page.full.jpg".into(),
                bytes: b"capture zero".to_vec(),
            },
            Asset {
                name: "example.test_page.full--1.jpg".into(),
                bytes: b"capture one".to_vec(),
            },
        ];
        write_document(
            dir.path(),
            "page",
            &mut result,
            &[],
            Screenshots::New(&shots),
            &cfg,
            None,
        )
        .unwrap();
        assert!(result.output_path.is_none() && result.llm_output_path.is_none());
        assert!(!dir.path().join("page.md").exists());
        assert_eq!(result.screenshots.len(), 2);
        for (path, shot) in result.screenshots.iter().zip(&shots) {
            assert_eq!(std::fs::read(path).unwrap(), shot.bytes);
        }
        let original = result.screenshots[0].clone();
        let mut second = ConversionOutput {
            source: result.source.clone(),
            ..Default::default()
        };
        let changed = [Asset {
            name: shots[0].name.clone(),
            bytes: b"updated capture".to_vec(),
        }];
        write_document(
            dir.path(),
            "page",
            &mut second,
            &[],
            Screenshots::New(&changed),
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(second.screenshots.len(), 1);
        assert_ne!(second.screenshots[0], original);
        assert_eq!(std::fs::read(original).unwrap(), shots[0].bytes);
        assert_eq!(
            std::fs::read(&second.screenshots[0]).unwrap(),
            changed[0].bytes
        );
        let invalid = Asset {
            name: "../escape.jpg".into(),
            bytes: vec![1],
        };
        assert!(publish_screenshot(dir.path(), &invalid, false).is_err());
        assert!(!dir.path().join("escape.jpg").exists());
    }

    #[test]
    fn css_resources_publish_exact_assets_in_both_outputs_and_visible_profiles() {
        let first = b"first css resource".to_vec();
        let second = b"second css resource".to_vec();
        let first_digest = crate::hex(Sha256::digest(&first));
        let second_digest = crate::hex(Sha256::digest(&second));
        let first_name = format!("{}.bin", &first_digest[..24]);
        let second_name = format!("{}.bin", &second_digest[..24]);
        let source = format!(
            "<div style=\"background:url(.markitai/assets/first.bin?x=1&amp;y=2#part);content:'url(.markitai/assets/first.bin)'\"></div>\n\
<style>\n\
@import '.markitai/assets/{first_name}';\n\
.image {{ background:image-set('.markitai/assets/first.bin' 1x, url(.markitai/assets/duplicate.bin) 2x); }}\n\
@font-face {{ src:url('.markitai/assets/{first_name}?v=1&x=2#face'); }}\n\
/* url(.markitai/assets/first.bin) */\n\
</style>\n\
`<style>.literal{{background:url(.markitai/assets/first.bin)}}</style>`\n"
        );
        for profile in ["default", "rag", "obsidian"] {
            let root = tempfile::tempdir().unwrap();
            let mut cfg = config::defaults();
            if profile != "default" {
                cfg["output"]["profile"] = json!(profile);
            }
            cfg["llm"]["keep_base"] = json!(true);
            cfg["llm"]["pure"] = json!(true);
            let prefix = if profile == "default" {
                ".markitai/assets"
            } else {
                "assets"
            };
            let expected = format!(
                "<div style=\"background:url({prefix}/{first_name}?x=1&amp;y=2#part);content:'url(.markitai/assets/first.bin)'\"></div>\n\
<style>\n\
@import '{prefix}/{second_name}';\n\
.image {{ background:image-set('{prefix}/{first_name}' 1x, url({prefix}/{first_name}) 2x); }}\n\
@font-face {{ src:url('{prefix}/{second_name}?v=1&x=2#face'); }}\n\
/* url(.markitai/assets/first.bin) */\n\
</style>\n\
`<style>.literal{{background:url(.markitai/assets/first.bin)}}</style>`\n"
            );
            let mut result = ConversionOutput {
                markdown: source.clone(),
                llm_markdown: Some(source.clone()),
                base_frontmatter: Some(Map::new()),
                ..Default::default()
            };
            apply_profiles(&mut result, &cfg);
            let assets = [
                Asset {
                    name: "first.bin".into(),
                    bytes: first.clone(),
                },
                Asset {
                    name: first_name.clone(),
                    bytes: second.clone(),
                },
                Asset {
                    name: "duplicate.bin".into(),
                    bytes: first.clone(),
                },
            ];
            write(root.path(), "document", &mut result, &assets, &cfg).unwrap();
            assert_eq!(result.markdown, expected, "{profile}");
            assert_eq!(result.llm_markdown.as_deref(), Some(expected.as_str()));
            assert_eq!(result.assets.len(), 2);
            for (name, bytes) in [(&first_name, &first), (&second_name, &second)] {
                assert_eq!(
                    std::fs::read(root.path().join(prefix).join(name)).unwrap(),
                    *bytes
                );
            }
            for path in [result.output_path.unwrap(), result.llm_output_path.unwrap()] {
                assert_eq!(std::fs::read_to_string(path).unwrap(), expected);
            }
        }
    }

    #[test]
    fn asset_publication_rewrites_original_paths_once_in_base_and_enhanced_outputs() {
        let first = b"first asset".to_vec();
        let second = b"different asset".to_vec();
        let first_digest = crate::hex(Sha256::digest(&first));
        let second_digest = crate::hex(Sha256::digest(&second));
        let first_name = format!("{}.bin", &first_digest[..24]);
        let second_name = format!("{}.bin", &second_digest[..24]);
        for profile in ["default", "rag", "obsidian"] {
            let root = tempfile::tempdir().unwrap();
            let mut cfg = config::defaults();
            cfg["output"]["profile"] = json!(profile);
            cfg["llm"]["keep_base"] = json!(true);
            cfg["llm"]["pure"] = json!(true);
            let prefix = if profile == "default" {
                ".markitai/assets"
            } else {
                "assets"
            };
            let source = format!(
                "[first]({prefix}/first.bin)\n[second]({prefix}/{first_name})\n[duplicate]({prefix}/duplicate.bin)\n`[literal]({prefix}/first.bin)`\n"
            );
            let expected = format!(
                "[first]({prefix}/{first_name})\n[second]({prefix}/{second_name})\n[duplicate]({prefix}/{first_name})\n`[literal]({prefix}/first.bin)`\n"
            );
            let mut result = ConversionOutput {
                markdown: source.clone(),
                llm_markdown: Some(source),
                ..Default::default()
            };
            let assets = [
                Asset {
                    name: "first.bin".into(),
                    bytes: first.clone(),
                },
                Asset {
                    name: first_name.clone(),
                    bytes: second.clone(),
                },
                Asset {
                    name: "duplicate.bin".into(),
                    bytes: first.clone(),
                },
                Asset {
                    name: "first.bin".into(),
                    bytes: second.clone(),
                },
            ];
            write(root.path(), "document", &mut result, &assets, &cfg).unwrap();
            assert_eq!(result.markdown, expected);
            assert_eq!(result.llm_markdown.as_deref(), Some(expected.as_str()));
            assert_eq!(result.assets.len(), 2);
            assert_eq!(
                std::fs::read(root.path().join(prefix).join(&first_name)).unwrap(),
                first
            );
            assert_eq!(
                std::fs::read(root.path().join(prefix).join(&second_name)).unwrap(),
                second
            );
            for path in [result.output_path.unwrap(), result.llm_output_path.unwrap()] {
                assert_eq!(std::fs::read_to_string(path).unwrap(), expected);
            }
        }
    }

    #[test]
    fn url_frontmatter_keeps_page_facts_but_not_reader_identity() {
        let mut document = Document {
            markdown: "# Page\n\nBody.".into(),
            ..Default::default()
        };
        for (key, value) in [
            ("domain", json!("example.test")),
            ("word_count", json!(3)),
            ("converter", json!("native-html")),
        ] {
            document.metadata.insert(key.into(), value);
        }
        let cfg = config::defaults();
        let mut output = prepare("https://example.test/page", "page", &mut document, &cfg);
        assert_eq!(output.frontmatter["domain"], "example.test");
        assert!(!output.frontmatter.contains_key("converter"));
        // A service's or an older cache entry's count is not this document's.
        assert!(!output.frontmatter.contains_key("word_count"));
        apply_profiles(&mut output, &cfg);
        assert_eq!(output.frontmatter["word_count"], 2);
    }

    #[test]
    fn each_written_body_has_the_count_of_its_own_words() {
        let mut document = Document {
            markdown: "---\ntitle: Source front matter\n---\n\n<!-- Page number: 1 -->\n\n# Report\n\nRead [the guide](https://example.test/a/b/c).\n".into(),
            ..Default::default()
        };
        let cfg = config::defaults();
        for (source, name) in [
            ("report.md", "report.md"),
            ("https://example.test/report", "report"),
        ] {
            let mut output = prepare(source, name, &mut document, &cfg);
            apply_profiles(&mut output, &cfg);
            assert_eq!(output.frontmatter["word_count"], 4, "{source}");

            let mut enhanced = prepare(source, name, &mut document, &cfg);
            enhanced.base_frontmatter = Some(enhanced.frontmatter.clone());
            enhanced.llm_markdown = Some("# Report\n\n读指南。\n".into());
            apply_profiles(&mut enhanced, &cfg);
            assert_eq!(enhanced.frontmatter["word_count"], 4, "{source}");
            assert_eq!(enhanced.base_frontmatter.unwrap()["word_count"], 4);
            enhanced.base_frontmatter = Some(Map::new());
            enhanced.llm_markdown = Some("读完整指南。\n".into());
            apply_profiles(&mut enhanced, &cfg);
            assert_eq!(enhanced.frontmatter["word_count"], 5, "{source}");
            assert_eq!(enhanced.base_frontmatter.unwrap()["word_count"], 4);
        }
    }

    #[test]
    fn pure_and_text_only_documents_gain_no_word_count() {
        let document = || Document {
            markdown: "Two words.\n".into(),
            ..Default::default()
        };
        let mut cfg = config::defaults();
        let mut text_only = prepare("scan.pdf", "scan.pdf", &mut document(), &cfg);
        text_only::apply(&mut text_only, None);
        apply_profiles(&mut text_only, &cfg);
        assert!(!text_only.frontmatter.contains_key("word_count"));
        cfg["llm"]["pure"] = json!(true);
        let mut pure = prepare("note.md", "note.md", &mut document(), &cfg);
        apply_profiles(&mut pure, &cfg);
        assert!(!pure.frontmatter.contains_key("word_count"));
    }

    #[test]
    fn a_page_address_reads_as_an_iri_in_source_and_canonical_url() {
        const ENCODED: &str =
            "https://ynewtime.com/posts/20251223-ai-%E5%BA%94%E7%94%A8%E6%A1%88%E4%BE%8B/";
        const READABLE: &str = "https://ynewtime.com/posts/20251223-ai-应用案例/";
        let mut document = Document {
            markdown: "# Page\n\nBody.".into(),
            ..Default::default()
        };
        document
            .metadata
            .insert("canonical_url".into(), json!(ENCODED));
        document.metadata.insert("site".into(), json!("昨日书"));
        let cfg = config::defaults();
        let output = prepare(ENCODED, "page", &mut document, &cfg);
        assert_eq!(output.frontmatter["source"], READABLE);
        assert_eq!(output.frontmatter["canonical_url"], READABLE);
        let rendered = render(&output.frontmatter, "Body\n").unwrap();
        assert!(!rendered.contains("%E5"), "{rendered}");
        // Valid YAML that reads back as the same address, keys in order.
        let (read, _) = split_frontmatter(&rendered);
        assert_eq!(read["source"], READABLE);
        let keys: Vec<&str> = rendered
            .lines()
            .skip(1)
            .filter_map(|line| line.split_once(':').map(|(key, _)| key))
            .take(5)
            .collect();
        assert_eq!(
            keys,
            [
                "title",
                "source",
                "site",
                "canonical_url",
                "markitai_processed"
            ]
        );
        // An address YAML would misread stays a string; ASCII escapes stay.
        let tricky = "https://x.test/%E4%B8%AD%3A%20#not-a-comment";
        let output = prepare(tricky, "page", &mut document, &cfg);
        let rendered = render(&output.frontmatter, "").unwrap();
        assert_eq!(
            split_frontmatter(&rendered).0["source"],
            "https://x.test/中%3A%20#not-a-comment"
        );
        // A file name is left alone.
        let output = prepare(
            "report%E4%B8%AD.pdf",
            "report%E4%B8%AD.pdf",
            &mut document,
            &cfg,
        );
        assert_eq!(output.frontmatter["source"], "report%E4%B8%AD.pdf");
    }

    #[test]
    fn a_title_is_plain_text_that_names_the_document() {
        let cfg = config::defaults();
        let title = |markdown: &str, explicit: Option<&str>| {
            let mut doc = Document {
                markdown: markdown.into(),
                ..Default::default()
            };
            if let Some(explicit) = explicit {
                doc.metadata.insert("title".into(), json!(explicit));
            }
            prepare(
                "示例-好医保（2025版）.pdf",
                "示例-好医保（2025版）.pdf",
                &mut doc,
                &cfg,
            )
            .frontmatter["title"]
                .clone()
        };
        let policy = "电子登记单\n\n###### **面积单位：平方千米**\n\n#   \u{f043} \u{f020}<sup>申请人享有的主要权利</sup>\n";
        assert_eq!(title(policy, Some("电子登记单")), "电子登记单");
        assert_eq!(title(policy, None), "面积单位：平方千米");
        // A junk explicit title falls to the first heading that names the
        // document, then to the file name.
        assert_eq!(
            title("# 2025\n\n## Real Title", Some("<sup></sup>20260521")),
            "Real Title"
        );
        assert_eq!(
            title("no heading here", Some("Untitled")),
            "示例-好医保（2025版）"
        );
        assert_eq!(
            title("#   \u{f043}<sup>申请人享有的主要权利</sup>", None),
            "申请人享有的主要权利"
        );
        assert_eq!(title("# Outlook<sup>1</sup>", None), "Outlook");
    }

    #[test]
    fn a_documents_own_facts_follow_source() {
        let mut document = Document {
            markdown: "Body".into(),
            ..Default::default()
        };
        document.metadata.insert("title".into(), json!("人月神话"));
        document.metadata.insert(
            "document_meta".into(),
            json!({"description":"本书","date":"2011-03-03","authors":["[美] 弗雷德里克·布鲁克斯"],
                   "publisher":"","language":"zh_CN"}),
        );
        let cfg = config::defaults();
        let output = prepare("book.epub", "book.epub", &mut document, &cfg);
        assert!(!output.frontmatter.contains_key("document_meta"));
        assert!(!output.frontmatter.contains_key("publisher"));
        let rendered = render(&output.frontmatter, "Body").unwrap();
        let yaml: Vec<&str> = rendered
            .lines()
            .filter(|line| !line.starts_with("markitai_processed"))
            .collect();
        assert_eq!(
            yaml.join("\n"),
            "---\ntitle: 人月神话\nsource: book.epub\nauthors:\n- '[美] 弗雷德里克·布鲁克斯'\n\
             language: zh_CN\ndate: '2011-03-03'\ndescription: 本书\n---\n\nBody"
        );
    }

    #[test]
    fn local_output_uses_workflow_title_and_preserves_original_frontmatter_as_body() {
        let input = "---\ntitle: Existing\ncustom: kept\n---\n\n# Heading\nBody  ";
        let mut document = Document {
            markdown: input.into(),
            ..Default::default()
        };
        document
            .metadata
            .insert("author".into(), json!("not a local frontmatter field"));
        let mut cfg = config::defaults();
        let normal = prepare("existing.md", "existing.md", &mut document, &cfg);
        assert_eq!(normal.frontmatter["title"], "Heading");
        // A heading's escapes and emphasis are not part of the title.
        for (heading, title) in [
            ("# ZZZ\\_Sheet\\_1", "ZZZ_Sheet_1"),
            (
                "## Notes on \\*stars\\* and C:\\\\temp",
                "Notes on *stars* and C:\\temp",
            ),
            ("# *Emphasized*", "Emphasized"),
            ("# [Linked](https://example.test) title", "Linked title"),
        ] {
            let mut heading_only = Document {
                markdown: format!("{heading}\n\nBody"),
                ..Default::default()
            };
            let output = prepare("sheet.numbers", "sheet.numbers", &mut heading_only, &cfg);
            assert_eq!(output.frontmatter["title"], title, "{heading}");
        }
        assert!(!normal.frontmatter.contains_key("author"));
        assert_eq!(
            normal.markdown,
            "---\ntitle: Existing\ncustom: kept\n---\n\n# Heading\n\nBody\n"
        );
        cfg["llm"]["pure"] = json!(true);
        let mut pure = prepare("existing.md", "existing.md", &mut document, &cfg);
        assert_eq!(
            pure.frontmatter,
            json!({"title":"Existing","custom":"kept"})
                .as_object()
                .unwrap()
                .clone()
        );
        assert_eq!(pure.markdown, "# Heading\nBody  ");
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "existing.md", &mut pure, &[], &cfg).unwrap();
        assert_eq!(
            std::fs::read_to_string(pure.output_path.unwrap()).unwrap(),
            input
        );
    }

    #[test]
    fn output_stems_are_single_file_names_for_every_writer_and_skip_probe() {
        let named = |filename: &str| json!({"output":{"filename":filename,"on_conflict":"skip"}});
        assert_eq!(
            resolved_stem("source.pdf", &json!({})).unwrap(),
            "source.pdf"
        );
        assert_eq!(resolved_stem("x", &named("report.md")).unwrap(), "report");
        let reserved = json!({"output":{"reserved_stem":"report.v2"}});
        assert_eq!(resolved_stem("x", &reserved).unwrap(), "report.v2");
        let dir = tempfile::tempdir().unwrap();
        // `/.md` used to pass the skip probe as `/`, which then checked `/.md`
        // outside the output directory; `a/` passed both checks as `a`.
        for filename in ["/.md", "a/.md", "../x.md", "a/b.md", ".md", "..", "."] {
            assert!(resolved_stem("x", &named(filename)).is_err(), "{filename}");
            assert!(
                should_skip(dir.path(), "x", &named(filename)).is_err(),
                "{filename}"
            );
        }
    }

    #[test]
    fn a_secret_last_segment_never_names_the_output() {
        // An invented token after a reset route, an opaque one on its own, and
        // the form serve's items keep once redacted: the host names the file.
        let token = "Zq7XmR2pVt9LwK4sNb8YcD3h";
        assert_eq!(
            url_name("https://example.test/reset/k7Q2mX9p"),
            "example_test"
        );
        assert_eq!(
            url_name(&format!("http://127.0.0.1:8080/share/{token}")),
            "127_0_0_1_8080"
        );
        assert_eq!(
            url_name("http://127.0.0.1:8080/share/REDACTED"),
            "127_0_0_1_8080"
        );
        assert_eq!(
            url_name(&format!("https://example.test/{token}?id=42")),
            "example_test_42"
        );
        // The secret repeated as an identifying query value does not name it
        // either, nor does a query value that reads as a secret by itself.
        assert_eq!(
            url_name("https://example.test/reset/k7Q2mX9p?id=k7Q2mX9p"),
            "example_test"
        );
        assert_eq!(
            url_name(&format!("https://example.test/share?id={token}")),
            "example_test_share"
        );
        // An ordinary identifying value still does.
        assert_eq!(
            url_name("https://example.test/item?id=8863"),
            "example_test_item_8863"
        );
        assert_eq!(
            url_name("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "www_youtube_com_watch_dQw4w9WgXcQ"
        );
        // An ordinary last segment still names it.
        assert_eq!(url_name("https://example.test/share/notes"), "notes");
        assert_eq!(url_name("mailto:someone@example.test"), "page");
    }

    #[test]
    fn url_names_are_portable_components_with_unicode_and_encoded_separators_kept() {
        assert_eq!(url_name("https://example.test/CON.txt"), "_CON.txt");
        assert_eq!(url_name("https://example.test/报告.pdf"), "报告.pdf");
        assert_eq!(url_name("https://example.test/two%2Fnames"), "two_names");
        assert_eq!(url_name("https://example.test/end%20.%20"), "end");
        let name = url_name(&format!("https://example.test/{}.pdf", "报告".repeat(100)));
        assert!(name.len() <= 180 && name.ends_with(".pdf"), "{name}");
    }

    #[test]
    fn structured_data_uses_full_name_and_explicit_titles_remain_authoritative() {
        let cfg = config::defaults();
        for name in ["data.csv", "data.tsv", "data.XML"] {
            let mut doc = Document {
                markdown: "# Untrusted data\nbody".into(),
                ..Default::default()
            };
            assert_eq!(
                prepare(name, name, &mut doc, &cfg).frontmatter["title"],
                name
            );
            doc.metadata.insert(
                "title".into(),
                json!("**[Explicit](https://example.test)**"),
            );
            assert_eq!(
                prepare(name, name, &mut doc, &cfg).frontmatter["title"],
                "Explicit"
            );
        }
    }

    #[test]
    fn okf_uses_utc_and_adds_generated_identity_in_pure_mode() {
        let mut cfg = config::defaults();
        cfg["output"]["profile"] = json!("okf");
        let mut doc = Document {
            markdown: "# Heading".into(),
            ..Default::default()
        };
        let mut normal = prepare("file.txt", "file.txt", &mut doc, &cfg);
        apply_profiles(&mut normal, &cfg);
        assert!(
            normal.frontmatter["generated"]["at"]
                .as_str()
                .unwrap()
                .ends_with('Z')
        );
        assert!(!normal.frontmatter.contains_key("source"));
        cfg["llm"]["pure"] = json!(true);
        let mut pure = prepare("file.txt", "file.txt", &mut doc, &cfg);
        apply_profiles(&mut pure, &cfg);
        assert!(pure.frontmatter["generated"].get("at").is_none());
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "file.txt", &mut pure, &[], &cfg).unwrap();
        let written = std::fs::read_to_string(pure.output_path.unwrap()).unwrap();
        assert_eq!(split_frontmatter(&written).0["type"], "Document");
        assert!(written.starts_with("---\ntype: Document\n"), "{written}");
    }

    #[test]
    fn okf_front_matter_leads_with_type_in_the_reference_order() {
        // Python markitai's okf_frontmatter: type, title, description,
        // resource, tags, generated {by, at}, then the other fields.
        let metadata = json!({"title":"Doc","resource":"sample.pdf","description":"A doc","tags":["a"],"type":"Document","fetch_strategy":"static","custom":1,"generated":{"at":"2026-08-25T01:42:09Z","by":"markitai/2.0.0"}});
        let metadata = metadata.as_object().unwrap();
        let rendered = render_profile(metadata, "Body\n", Some("okf")).unwrap();
        assert_eq!(
            rendered,
            "---\ntype: Document\ntitle: Doc\ndescription: A doc\nresource: sample.pdf\ntags:\n- a\n\
             generated:\n  by: markitai/2.0.0\n  at: '2026-08-25T01:42:09Z'\nfetch_strategy: static\n\
             custom: 1\n---\n\nBody\n"
        );
        let (parsed, _) = split_frontmatter(&rendered);
        assert_eq!(&parsed, metadata);
        // Without the profile the usual order stands.
        assert!(
            render(metadata, "")
                .unwrap()
                .starts_with("---\ntitle: Doc\ndescription: A doc\n")
        );
    }
    #[test]
    fn paired_conflicts_and_skip_preserve_existing_bytes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("report.pdf.llm.md"), "keep").unwrap();
        let mut result = ConversionOutput {
            markdown: "body".into(),
            ..Default::default()
        };
        let mut cfg = config::defaults();
        write(dir.path(), "report.pdf", &mut result, &[], &cfg).unwrap();
        assert!(result.output_path.unwrap().ends_with("report.pdf.v2.md"));
        cfg["output"]["on_conflict"] = json!("skip");
        let mut result = ConversionOutput::default();
        write(dir.path(), "report.pdf", &mut result, &[], &cfg).unwrap();
        assert_eq!(result.skip_reason.as_deref(), Some("exists"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("report.pdf.llm.md")).unwrap(),
            "keep"
        );
    }
    #[test]
    fn immediate_writes_order_each_assets_and_documents_bytes_before_its_name() {
        let root = tempfile::tempdir().unwrap();
        let cfg = config::defaults();
        let mut result = ConversionOutput {
            markdown: "![a](.markitai/assets/a.bin)\n".into(),
            ..Default::default()
        };
        let assets = [Asset {
            name: "a.bin".into(),
            bytes: b"asset bytes".to_vec(),
        }];
        fence::take();
        write(root.path(), "doc", &mut result, &assets, &cfg).unwrap();
        let ordered = fence::expected(root.path());
        // Asset, then document: each fence precedes its own rename.
        assert_eq!(fence::take(), [ordered, "published", ordered, "published"]);
        let mut again = ConversionOutput {
            markdown: "![a](.markitai/assets/a.bin)\n".into(),
            ..Default::default()
        };
        write(root.path(), "doc", &mut again, &assets, &cfg).unwrap();
        // The verified asset is reused; only the renamed document is staged.
        assert_eq!(fence::take(), [ordered, "published"]);
        assert!(again.output_path.unwrap().ends_with("doc.v2.md"));
    }
    #[test]
    fn malformed_frontmatter_remains_content() {
        let text = "---\ninvalid: [\n---\nbody";
        assert_eq!(split_frontmatter(text).1, text);
        assert_eq!(
            split_frontmatter("---\n---extra: kept\n---\nbody").0["---extra"],
            "kept"
        );
        assert_eq!(
            split_frontmatter("---\ntitle: 中文\n---\n\n# Body").0["title"],
            "中文"
        );
    }
    #[test]
    fn output_paths_cannot_escape_directory() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            write(
                dir.path(),
                "../bad",
                &mut ConversionOutput::default(),
                &[],
                &config::defaults()
            )
            .is_err()
        );
    }
}

#[cfg(all(test, unix))]
mod user_path_check_tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn user_directory_links_and_relative_middle_links_are_allowed_without_allowing_leaves() {
        let temp = tempfile::tempdir().unwrap();
        let root = crate::platform::canonicalize(temp.path()).unwrap();
        fs::create_dir_all(root.join("real/sub")).unwrap();
        fs::write(root.join("real/sub/doc.md"), b"document").unwrap();
        symlink("real/sub", root.join("alias")).unwrap();
        symlink("alias", root.join("middle")).unwrap();
        check_user_directory(&root.join("middle"), false).unwrap();
        check_user_path(&root.join("middle/doc.md"), false).unwrap();
        check_user_path(&root.join("middle/../future.md"), false).unwrap();
        assert!(check_user_path(&root.join("middle"), false).is_err());
        // A private directory check still refuses the same terminal link.
        assert!(check_path(&root.join("middle"), false).is_err());
        symlink("doc.md", root.join("real/sub/leaf.md")).unwrap();
        let error = check_user_path(&root.join("middle/leaf.md"), false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("leaf.md") && error.contains("document leaf"),
            "{error}"
        );
        check_user_path(&root.join("middle/leaf.md"), true).unwrap();
    }

    #[test]
    fn missing_cyclic_and_file_directory_targets_are_rejected_with_the_link_path() {
        let temp = tempfile::tempdir().unwrap();
        let root = crate::platform::canonicalize(temp.path()).unwrap();
        fs::write(root.join("file"), b"file").unwrap();
        for (name, target) in [
            ("broken", "missing"),
            ("cycle", "cycle"),
            ("not-dir", "file"),
        ] {
            symlink(target, root.join(name)).unwrap();
            let error = check_user_directory(&root.join(name), false)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(name) && error.contains("output.allow_symlinks"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_current_user_link_cannot_reach_another_users_directory() {
        let target = Path::new("/usr");
        if crate::platform::followed_status(target)
            .unwrap()
            .owned_by_current_user()
        {
            return; // A root-run test needs a separate-owner fixture.
        }
        let temp = tempfile::tempdir().unwrap();
        symlink(target, temp.path().join("other-owner")).unwrap();
        let error = check_user_directory(&temp.path().join("other-owner"), false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("directory target is not owned by this user"),
            "{error}"
        );
    }

    #[test]
    fn root_system_links_are_directories_but_remain_rejected_document_leaves() {
        let Some(link) = ["/tmp", "/var", "/etc"]
            .into_iter()
            .map(Path::new)
            .find(|path| {
                fs::symlink_metadata(path).is_ok_and(|meta| {
                    meta.file_type().is_symlink() && crate::platform::root_owned(&meta)
                })
            })
        else {
            return;
        };
        check_user_directory(link, false).unwrap();
        check_user_path(&link.join("markitai-missing-fixture.md"), false).unwrap();
        assert!(check_user_path(link, false).is_err());
    }
}

#[cfg(all(test, unix))]
mod path_check_tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn outcome(result: Result<()>) -> std::result::Result<(), String> {
        result.map_err(|error| error.to_string())
    }

    #[test]
    fn private_state_directories_are_owner_only_and_never_links() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        use std::fs;
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        let nested = root.path().join("a/b/c");
        create_private_dir(&nested).unwrap();
        for path in [
            root.path().join("a"),
            root.path().join("a/b"),
            nested.clone(),
        ] {
            assert_eq!(mode(&path), 0o700, "{}", path.display());
        }
        create_private_dir(&nested).unwrap();
        let link = root.path().join("link");
        symlink(&nested, &link).unwrap();
        assert!(create_private_dir(&link).is_err());
        // Run as root, the fixture link is root-owned: the policy trusts such a
        // link above a path as a system link (`/var` on macOS), as a leaf never.
        if !crate::platform::root_owned(&fs::symlink_metadata(&link).unwrap()) {
            assert!(create_private_dir(&link.join("below")).is_err());
        }
        let file = root.path().join("file");
        fs::write(&file, b"x").unwrap();
        assert!(create_private_dir(&file).is_err());
    }

    #[test]
    fn family_check_equals_separate_member_checks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("real/sub")).unwrap();
        std::fs::write(root.join("real/sub/file.md"), b"x").unwrap();
        symlink(root.join("real"), root.join("link")).unwrap();
        symlink(root.join("real/sub/file.md"), root.join("real/sub/leaf.md")).unwrap();
        let paths = [
            root.join("real/sub/file.md"),
            root.join("real/sub/file.llm.md"),
            root.join("real/sub/leaf.md"),
            root.join("link/sub/file.md"),
            root.join("missing/deeper/file.md"),
            root.join("real/sub/file.md/below"),
        ];
        for first in &paths {
            for second in &paths {
                for allow in [false, true] {
                    let separate =
                        check_path(first, allow).and_then(|()| check_path(second, allow));
                    assert_eq!(
                        outcome(check_paths(&[first, second], allow)),
                        outcome(separate),
                        "{first:?} {second:?} {allow}"
                    );
                    let separate_user =
                        check_user_path(first, allow).and_then(|()| check_user_path(second, allow));
                    assert_eq!(
                        outcome(check_user_paths(&[first, second], allow, false)),
                        outcome(separate_user),
                        "user paths {first:?} {second:?} {allow}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_member_leaf_is_never_taken_from_its_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("doc.md");
        let enhanced = dir.path().join("doc.llm.md");
        std::fs::write(&base, b"base").unwrap();
        symlink(&base, &enhanced).unwrap();
        let error = check_paths(&[&base, &enhanced], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("doc.llm.md"), "{error}");
        let error = check_paths(&[&enhanced, &base], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("doc.llm.md"), "{error}");
    }

    #[test]
    fn each_family_check_observes_a_replaced_parent_afresh() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("out");
        std::fs::create_dir(&parent).unwrap();
        let members = [parent.join("doc.md"), parent.join("doc.llm.md")];
        let members = [members[0].as_path(), members[1].as_path()];
        check_paths(&members, false).unwrap();
        // Substitute the shared parent with a link to another directory.
        std::fs::rename(&parent, dir.path().join("moved")).unwrap();
        symlink(dir.path().join("moved"), &parent).unwrap();
        if crate::platform::root_owned(&std::fs::symlink_metadata(&parent).unwrap()) {
            return; // Run as root: a root-owned parent link is a trusted system link.
        }
        let error = check_paths(&members, false).unwrap_err().to_string();
        assert!(error.contains("Symlink access is disabled"), "{error}");
        assert!(check_path(members[1], false).is_err());
        // Restore an ordinary directory: the next call accepts it again.
        std::fs::remove_file(&parent).unwrap();
        std::fs::rename(dir.path().join("moved"), &parent).unwrap();
        check_paths(&members, false).unwrap();
    }

    /// A root-owned system link is accepted above a path but not as its leaf,
    /// even when an earlier member of the same check walked through it.
    #[test]
    fn root_owned_link_exception_is_decided_for_each_member() {
        use std::os::unix::fs::MetadataExt;
        let system = ["/var", "/tmp", "/etc"]
            .into_iter()
            .map(Path::new)
            .find(|path| {
                std::fs::symlink_metadata(path)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink() && metadata.uid() == 0)
            });
        let Some(system) = system else {
            return; // No root-owned top-level link on this host.
        };
        let below = system.join("markitai-absent-member.md");
        check_path(&below, false).unwrap();
        assert!(check_path(system, false).is_err());
        assert!(check_paths(&[&below, system], false).is_err());
        check_paths(&[&below, &below], false).unwrap();
    }

    #[test]
    fn write_document_mode_preserves_leaf_and_asset_symlink_protection_with_dir_reuse() {
        let temp = tempfile::tempdir().unwrap();
        let root = crate::platform::canonicalize(temp.path()).unwrap();
        let real = root.join("real");
        std::fs::create_dir(&real).unwrap();
        let alias = root.join("alias");
        symlink(&real, &alias).unwrap();

        // Leaf symlink inside an existing plain directory is still rejected.
        let target_file = root.join("outside.md");
        std::fs::write(&target_file, b"outside").unwrap();
        symlink(&target_file, real.join("doc.md")).unwrap();
        let cfg = config::defaults();
        let mut result = ConversionOutput {
            source: "doc.txt".into(),
            markdown: "hello".into(),
            ..Default::default()
        };
        let err = write_document_mode(
            &real,
            "doc",
            &mut result,
            &[],
            Screenshots::New(&[]),
            &cfg,
            WritePolicy {
                publication: None,
                prepared: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("document leaf is a link"), "{err}");

        // User-owned directory symlink resolves to its physical parent for outputs & assets.
        let mut via_alias = ConversionOutput {
            source: "fresh.txt".into(),
            markdown: "![a](.markitai/assets/a.bin) ![b](.markitai/assets/b.bin)".into(),
            ..Default::default()
        };
        let assets = [
            Asset {
                name: "a.bin".into(),
                bytes: b"asset-a".to_vec(),
            },
            Asset {
                name: "b.bin".into(),
                bytes: b"asset-b".to_vec(),
            },
        ];
        write_document_mode(
            &alias,
            "fresh",
            &mut via_alias,
            &assets,
            Screenshots::New(&[]),
            &cfg,
            WritePolicy {
                publication: None,
                prepared: None,
            },
        )
        .unwrap();
        assert_eq!(
            via_alias.output_path.as_deref(),
            Some(real.join("fresh.md").as_path())
        );
        assert_eq!(via_alias.assets.len(), 2);
        assert!(
            via_alias
                .assets
                .iter()
                .all(|p| p.starts_with(&real) && p.is_file())
        );

        // Symlink asset directory is still rejected before creating or writing assets.
        let bad = root.join("bad");
        std::fs::create_dir_all(bad.join(".markitai")).unwrap();
        let elsewhere = root.join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, bad.join(".markitai/assets")).unwrap();
        let mut bad_result = ConversionOutput {
            source: "bad.txt".into(),
            markdown: "![a](.markitai/assets/a.bin)".into(),
            ..Default::default()
        };
        let err = write_document_mode(
            &bad,
            "bad",
            &mut bad_result,
            &assets[..1],
            Screenshots::New(&[]),
            &cfg,
            WritePolicy {
                publication: None,
                prepared: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("Symlink access is disabled"), "{err}");
    }
}

/// Windows has no root-owned system links; a junction is a link like any
/// symbolic link, in either spelling of the same path.
#[cfg(all(test, windows))]
mod windows_path_check_tests {
    use super::*;

    #[test]
    fn a_junction_on_the_path_is_a_link_for_the_policy() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = dir.path().join("link");
        let created = std::process::Command::new("cmd")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(&link)
            .arg(&real)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(created.success(), "mklink /J failed");
        for path in [
            link.clone(),
            link.join("doc.md"),
            link.join("nested").join("doc.md"),
        ] {
            assert!(check_path(&path, false).is_err(), "{path:?}");
            check_path(&path, true).unwrap();
        }
        check_path(&real.join("doc.md"), false).unwrap();
        let verbatim = std::fs::canonicalize(dir.path()).unwrap();
        check_path(&verbatim.join("real").join("doc.md"), false).unwrap();
        assert!(check_path(&verbatim.join("link").join("doc.md"), false).is_err());
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;
    struct NoPublish;
    impl Publication for NoPublish {
        fn skip_existing(&self) -> bool {
            false
        }
        fn publish(&self, _: &Path, _: &[u8]) -> Result<()> {
            panic!("preparation must not acknowledge immediate publication");
        }
    }
    #[test]
    fn prepared_images_wait_for_document_commit_and_keep_current_sidecar_on_failure() {
        for corrupt in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let mut cfg = config::defaults();
            cfg["image"]["desc_enabled"] = json!(true);
            let mut result = ConversionOutput {
                source: "authored.txt".into(),
                markdown: "![authored](.markitai/assets/image.bin)".into(),
                images: vec![
                    json!({"asset":".markitai/assets/image.bin","description":"authored description"}),
                ],
                ..Default::default()
            };
            let mut plan = PreparedOutput::default();
            write_document_mode(
                root.path(),
                "authored",
                &mut result,
                &[Asset {
                    name: "image.bin".into(),
                    bytes: b"authored pixels".to_vec(),
                }],
                Screenshots::New(&[]),
                &cfg,
                WritePolicy {
                    publication: Some(&NoPublish),
                    prepared: Some(&mut plan),
                },
            )
            .unwrap();
            assert_eq!(plan.members.len(), 1);
            assert!(!plan.members[0].path.exists());
            assert_eq!(result.assets.len(), 1);
            assert!(result.assets[0].is_file());
            let sidecar = root.path().join(".markitai/assets/images.json");
            assert!(!sidecar.exists());
            for member in std::mem::take(&mut plan.members) {
                std::fs::write(member.path, member.bytes).unwrap();
            }
            if corrupt {
                std::fs::write(&sidecar, b"authored invalid prior index").unwrap();
            }
            let finalized = plan.finalize();
            if corrupt {
                assert!(finalized.is_err());
                assert_eq!(
                    std::fs::read(&sidecar).unwrap(),
                    b"authored invalid prior index"
                );
                assert!(result.output_path.unwrap().is_file());
            } else {
                finalized.unwrap();
                let index: Value =
                    serde_json::from_slice(&std::fs::read(sidecar).unwrap()).unwrap();
                assert_eq!(index["images"][0]["description"], "authored description");
                assert_eq!(index["images"][0]["source"], "authored.txt");
            }
        }
    }
}
