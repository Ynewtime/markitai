//! What a URL item keeps of its page in the job's `snapshots/` folder, for
//! the workbench's Compare view (contract v1.14): the page it was converted
//! from (`<item>.html` / `<item>.pdf`, also downloadable in Files and `.zip`),
//! an on-demand Compare preview cache (`<item>.compare.html` /
//! `<item>.compare.pdf`, preview-only and never listed in Files or `.zip`), how
//! usable that page and its screenshots were when they were captured
//! (`<item>.capture.json`), where the screenshots show the page's blocks
//! (`<item>.blocks.json`) and, when the conversion saved no screenshots of its
//! own, compare screenshots (`<item>.shots/<n>.jpg`).
//! A PDF item that local OCR read keeps where its recognized lines and cut
//! out pictures are (`<item>.ocr.json`), for the Compare view of its pages.
//! None of them is a result file: they are not listed in a result and never
//! sent to a model; they go with the item.
use super::store;
use markitai_core::page_capture::{CaptureQuality, MAX_BLOCKS_BYTES, PageCapture};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// Compare screenshots an item keeps at most.
pub(super) const MAX_SHOTS: usize = 20;
/// The largest `capture.json` read.
const MAX_CAPTURE: u64 = 64 * 1024;

/// The names of an item's kept files inside `snapshots/`; none for an item
/// ID (from an older record) that is not a plain file name.
pub(super) struct Names {
    pub html: String,
    pub pdf: String,
    pub compare_html: String,
    pub compare_pdf: String,
    pub capture: String,
    pub blocks: String,
    pub shots: String,
    pub ocr: String,
    pub figures: String,
}

pub(super) fn names(item_id: &str) -> Option<Names> {
    let plain = !item_id.is_empty()
        && item_id.len() <= 64
        && item_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    plain.then(|| Names {
        html: format!("{item_id}.html"),
        pdf: format!("{item_id}.pdf"),
        compare_html: format!("{item_id}.compare.html"),
        compare_pdf: format!("{item_id}.compare.pdf"),
        capture: format!("{item_id}.capture.json"),
        blocks: format!("{item_id}.blocks.json"),
        shots: format!("{item_id}.shots"),
        ocr: format!("{item_id}.ocr.json"),
        figures: format!("{item_id}.figures.json"),
    })
}

/// Write `bytes` privately and atomically; a failure leaves nothing.
fn write(path: &Path, bytes: &[u8]) -> bool {
    let written = path.parent().ok_or(()).and_then(|parent| {
        let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|_| ())?;
        file.write_all(bytes).map_err(|_| ())?;
        file.persist(path).map(drop).map_err(|_| ())
    });
    if written.is_err() {
        let _ = fs::remove_file(path);
    }
    written.is_ok()
}

/// Keep what a conversion's page load left in `folder` (a job's or a staged
/// retry's `snapshots/`, already created privately). Each file is written on
/// its own; one that cannot be written is only missing. Block boxes are kept
/// only beside screenshots: the conversion's own (`screenshots`) or the
/// compare screenshots kept here.
pub(super) fn keep(folder: &Path, item_id: &str, capture: &PageCapture, screenshots: bool) {
    keep_with(folder, item_id, capture, screenshots, false, false);
}

/// Keep what a browser-captured HTML retry produced, recording `html_too_large`
/// when the raw HTML exceeded the Compare snapshot cap so Compare reports
/// `too_large` instead of triggering an unauthenticated live re-fetch.
pub(super) fn keep_captured(
    folder: &Path,
    item_id: &str,
    capture: &PageCapture,
    screenshots: bool,
    html_too_large: bool,
) {
    keep_with(folder, item_id, capture, screenshots, false, html_too_large);
}

/// Keep an on-demand Compare preview capture (`POST .../original/capture`) in
/// `folder`. Stored under `.compare.{html,pdf}` so it caches Compare rendering
/// without entering the item's downloadable Files list or `.zip` archive.
pub(super) fn keep_compare(folder: &Path, item_id: &str, capture: &PageCapture) {
    keep_with(folder, item_id, capture, false, true, false);
}

/// Whether the item's recorded `capture.json` marks the source HTML as too
/// large to retain as a Compare snapshot.
pub(super) fn capture_html_too_large(job: &Path, item_id: &str) -> bool {
    let Some(path) = kept(job, item_id, |names| &names.capture) else {
        return false;
    };
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    if bytes.len() as u64 > MAX_CAPTURE {
        return false;
    }
    serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|value| value.get("html_too_large").and_then(Value::as_bool))
        .unwrap_or(false)
}

fn keep_with(
    folder: &Path,
    item_id: &str,
    capture: &PageCapture,
    screenshots: bool,
    compare_only: bool,
    html_too_large: bool,
) {
    let Some(names) = names(item_id) else {
        return;
    };
    let (pdf_name, html_name) = if compare_only {
        (&names.compare_pdf, &names.compare_html)
    } else {
        (&names.pdf, &names.html)
    };
    if let Some(pdf) = &capture.pdf {
        write(&folder.join(pdf_name), pdf);
    }
    if let Some(html) = &capture.html {
        write(&folder.join(html_name), html.as_bytes());
    }
    let mut shots = 0;
    if !capture.compare_shots.is_empty() && !screenshots {
        let directory = folder.join(&names.shots);
        if markitai_core::output::create_private_dir(&directory).is_ok() {
            for (index, bytes) in capture.compare_shots.iter().take(MAX_SHOTS).enumerate() {
                if !write(&directory.join(format!("{}.jpg", index + 1)), bytes) {
                    break;
                }
                shots = index + 1;
            }
            if shots < capture.compare_shots.len().min(MAX_SHOTS) {
                // Tiles cut the page from its top: a gap would misplace the rest.
                let _ = fs::remove_dir_all(&directory);
                shots = 0;
            }
        }
    }
    let shown = screenshots || shots > 0;
    if let Some(blocks) = capture
        .blocks
        .as_ref()
        .filter(|blocks| shown && blocks.len() <= MAX_BLOCKS_BYTES)
    {
        write(&folder.join(&names.blocks), blocks);
    }
    if capture.page.is_some() || capture.screenshot.is_some() || html_too_large {
        let mut record = json!({
            "version": 1,
            "page": capture.page,
            "screenshot": capture.screenshot.as_ref().filter(|_| shown),
        });
        if html_too_large && let Some(map) = record.as_object_mut() {
            map.insert("html_too_large".into(), Value::Bool(true));
        }
        write(
            &folder.join(&names.capture),
            &serde_json::to_vec(&record).unwrap_or_default(),
        );
    }
}

/// The item's compare screenshots in order (`1.jpg`, `2.jpg`, … without a
/// gap), with their names inside the shots folder.
pub(super) fn shots(job: &Path, item_id: &str) -> Vec<(PathBuf, String)> {
    let Some(names) = names(item_id) else {
        return Vec::new();
    };
    let directory = job.join("snapshots").join(&names.shots);
    (1..=MAX_SHOTS)
        .map_while(|number| {
            let name = format!("{number}.jpg");
            store::safe_file(&directory, &name)
                .ok()
                .map(|path| (path, name))
        })
        .collect()
}

/// An item's kept file named by `pick`, if it is one.
pub(super) fn kept(job: &Path, item_id: &str, pick: fn(&Names) -> &String) -> Option<PathBuf> {
    let names = names(item_id)?;
    store::safe_file(&job.join("snapshots"), pick(&names)).ok()
}

/// Every file an item keeps in `job`'s `snapshots/`, as job-relative names
/// (`snapshots/…`), for deleting or replacing them with the item.
pub(super) fn files(job: &Path, item_id: &str) -> Vec<String> {
    let Some(names) = names(item_id) else {
        return Vec::new();
    };
    let snapshots = job.join("snapshots");
    let mut found: Vec<String> = [
        &names.html,
        &names.pdf,
        &names.compare_html,
        &names.compare_pdf,
        &names.capture,
        &names.blocks,
        &names.ocr,
        &names.figures,
    ]
    .into_iter()
    .filter(|name| store::safe_file(&snapshots, name).is_ok())
    .map(|name| format!("snapshots/{name}"))
    .collect();
    let directory = snapshots.join(&names.shots);
    if markitai_core::output::check_path(&directory, false).is_ok()
        && fs::symlink_metadata(&directory).is_ok_and(|meta| meta.is_dir())
        && let Ok(listed) = store::files(&directory)
    {
        found.extend(
            listed
                .into_iter()
                .map(|(name, _)| format!("snapshots/{}/{name}", names.shots)),
        );
    }
    found.sort();
    found
}

/// The largest `ocr.json` or `figures.json` kept and read.
const MAX_OCR_LAYOUT: u64 = 32 * 1024 * 1024;

/// Keep where an OCR'd PDF's recognized lines and pictures are
/// ([`markitai_core::ConversionOutput::ocr_layout`]) in `job`'s
/// `snapshots/`, replacing what an earlier attempt kept; a result without
/// one removes it. A layout that cannot be written is only missing.
pub(super) fn keep_ocr(job: &Path, item_id: &str, layout: Option<&Value>) {
    keep_layout(job, item_id, |names| &names.ocr, layout);
}

/// Keep where a PDF's vector charts kept as pictures are
/// ([`markitai_core::ConversionOutput::pdf_figures`]), as [`keep_ocr`].
pub(super) fn keep_figures(job: &Path, item_id: &str, layout: Option<&Value>) {
    keep_layout(job, item_id, |names| &names.figures, layout);
}

fn keep_layout(job: &Path, item_id: &str, pick: fn(&Names) -> &String, layout: Option<&Value>) {
    let Some(names) = names(item_id) else {
        return;
    };
    let name = pick(&names);
    let folder = job.join("snapshots");
    let path = folder.join(name);
    let bytes = layout
        .and_then(|layout| serde_json::to_vec(layout).ok())
        .filter(|bytes| bytes.len() as u64 <= MAX_OCR_LAYOUT);
    match bytes {
        Some(bytes) if markitai_core::output::create_private_dir(&folder).is_ok() => {
            write(&path, &bytes);
        }
        _ => {
            if store::safe_file(&folder, name).is_ok() {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

/// A version of an item's kept OCR layout (its size and modification time),
/// for caching what is read from it; `None` without one.
pub(super) fn ocr_version(job: &Path, item_id: &str) -> Option<String> {
    layout_version(job, item_id, |names| &names.ocr)
}

/// A version of an item's kept chart boxes, as [`ocr_version`].
pub(super) fn figures_version(job: &Path, item_id: &str) -> Option<String> {
    layout_version(job, item_id, |names| &names.figures)
}

fn layout_version(job: &Path, item_id: &str, pick: fn(&Names) -> &String) -> Option<String> {
    let metadata = fs::metadata(kept(job, item_id, pick)?).ok()?;
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |time| time.as_nanos());
    Some(format!("{}-{modified}", metadata.len()))
}

/// The kept OCR layout of an item's page `number`: `{"page", "width",
/// "height", "lines", "images"}`; `None` when the page was not OCR'd.
pub(super) fn ocr_page(job: &Path, item_id: &str, number: usize) -> Option<Value> {
    layout_page(job, item_id, |names| &names.ocr, number)
}

/// The boxes of the vector charts an item's page `number` keeps as
/// pictures, in the order its Markdown places them: `[{"bbox"}]`; `None`
/// when it keeps none.
pub(super) fn figures_page(job: &Path, item_id: &str, number: usize) -> Option<Vec<Value>> {
    let mut page = layout_page(job, item_id, |names| &names.figures, number)?;
    match page.get_mut("images")?.take() {
        Value::Array(images) => Some(images),
        _ => None,
    }
}

fn layout_page(
    job: &Path,
    item_id: &str,
    pick: fn(&Names) -> &String,
    number: usize,
) -> Option<Value> {
    let file = fs::File::open(kept(job, item_id, pick)?).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_OCR_LAYOUT + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_OCR_LAYOUT {
        return None;
    }
    let mut layout: Value = serde_json::from_slice(&bytes).ok()?;
    if layout["version"] != 1 {
        return None;
    }
    let pages = layout.get_mut("pages")?.as_array_mut()?;
    let index = pages
        .iter()
        .position(|page| page["page"].as_u64() == Some(number as u64))?;
    Some(pages.swap_remove(index))
}

/// Remove an item's shots folder once its files are gone (an empty folder
/// only; anything left in it stays).
pub(super) fn prune(job: &Path, item_id: &str) {
    if let Some(names) = names(item_id) {
        let _ = fs::remove_dir(job.join("snapshots").join(names.shots));
    }
}

/// Close a single-use browser runtime even if on-demand capture returns early.
struct BrowserGuard(markitai_core::BrowserRuntime);
impl Drop for BrowserGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Maximum browser timeout (in ms) for on-demand Compare URL capture.
const ON_DEMAND_BROWSER_TIMEOUT_MS: u64 = 30_000;

/// Fetch a URL's page snapshot (and, under `auto` with a local browser when
/// the static HTML is blank, JS-only or a challenge, its compare screenshots
/// and block boxes) without running LLM, OCR, remote services or writing
/// conversion outputs.
pub(super) fn capture_url(
    url: &str,
    base_cfg: &Value,
    public_only: bool,
) -> Result<PageCapture, markitai_core::Error> {
    let mut cfg = base_cfg.clone();
    cfg["llm"]["enabled"] = json!(false);
    cfg["ocr"]["enabled"] = json!(false);
    cfg["image"]["alt_enabled"] = json!(false);
    cfg["image"]["desc_enabled"] = json!(false);
    cfg["screenshot"]["enabled"] = json!(false);
    cfg["screenshot"]["screenshot_only"] = json!(false);
    cfg["cache"]["enabled"] = json!(false);
    cfg["cache"]["no_cache"] = json!(true);
    cfg["history"]["record"] = json!(false);
    cfg["output"]["allow_symlinks"] = json!(false);
    cfg["fetch"]["remote_consent"] = json!("never");
    cfg["fetch"]["cloudflare"]["convert_enabled"] = json!(false);
    // On-demand Compare capture always runs locally: remote readers return
    // Markdown without HTML snapshots or compare screenshots.
    if cfg["fetch"]["strategy"]
        .as_str()
        .is_some_and(|strategy| super::types::REMOTE_STRATEGIES.contains(&strategy))
    {
        cfg["fetch"]["strategy"] = json!("auto");
    }
    if cfg
        .pointer("/fetch/policy/strategy_priority")
        .and_then(Value::as_array)
        .is_some_and(|list| {
            !list
                .iter()
                .filter_map(Value::as_str)
                .any(|strategy| matches!(strategy, "static" | "playwright"))
        })
    {
        cfg["fetch"]["policy"]["strategy_priority"] = Value::Null;
    }
    if cfg["fetch"]["playwright"]["timeout"]
        .as_u64()
        .is_none_or(|ms| ms == 0 || ms > ON_DEMAND_BROWSER_TIMEOUT_MS)
    {
        cfg["fetch"]["playwright"]["timeout"] = json!(ON_DEMAND_BROWSER_TIMEOUT_MS);
    }
    let mut normalized = markitai_core::config::normalize(&cfg)?;
    markitai_core::preserve_snapshot_explicit_remote_consent(&cfg, &mut normalized);
    let cfg = normalized;
    let browser =
        BrowserGuard(markitai_core::BrowserRuntime::new(1)?.keeping_compare_screenshots());
    let mut capture = markitai_core::capture_url_original(
        url,
        &cfg,
        markitai_core::ConvertContext {
            explicit_fetch_strategy: None,
            llm_runtime: None,
            browser_runtime: Some(&browser.0),
            stdout_assets: None,
            public_only,
            remote_services_refused: true,
            explicit_remote_consent: None,
        },
    )?;
    if capture.pdf.is_some() {
        return Ok(capture);
    }
    let strategy = cfg["fetch"]["strategy"].as_str().unwrap_or("auto");
    let empty_capture =
        capture.pdf.is_none() && capture.html.is_none() && capture.compare_shots.is_empty();
    let blank_or_challenge = capture
        .page
        .as_ref()
        .is_some_and(|quality| quality.state != markitai_core::page_capture::CaptureState::Ok);
    let mut browser_err: Option<markitai_core::Error> = None;
    if strategy == "auto"
        && markitai_core::browser_available_for(&cfg)
        && capture.compare_shots.is_empty()
        && (blank_or_challenge || empty_capture)
    {
        let mut browser_cfg = cfg;
        browser_cfg["fetch"]["strategy"] = json!("playwright");
        match markitai_core::capture_url_original(
            url,
            &browser_cfg,
            markitai_core::ConvertContext {
                explicit_fetch_strategy: Some("playwright"),
                llm_runtime: None,
                browser_runtime: Some(&browser.0),
                stdout_assets: None,
                public_only,
                remote_services_refused: true,
                explicit_remote_consent: None,
            },
        ) {
            Ok(mut rendered)
                if !rendered.compare_shots.is_empty()
                    || rendered.html.is_some()
                    || rendered.pdf.is_some() =>
            {
                if rendered.html.is_none() && rendered.pdf.is_none() {
                    rendered.html = capture.html;
                    rendered.page = capture.page;
                }
                capture = rendered;
            }
            Ok(_) => {}
            Err(err) => {
                browser_err = Some(err);
            }
        }
    }
    if capture.pdf.is_some() || capture.html.is_some() || !capture.compare_shots.is_empty() {
        return Ok(capture);
    }
    if let Some(err) = browser_err {
        return Err(err);
    }
    Err(markitai_core::Error::Unsupported(
        "no web page snapshot could be captured for this URL".into(),
    ))
}

/// The recorded qualities of an item's views: `capture.json`'s `page` and
/// `screenshot`, or `None` when there is no usable record.
pub(super) fn recorded(path: &Path) -> Option<(Option<CaptureQuality>, Option<CaptureQuality>)> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(MAX_CAPTURE + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_CAPTURE {
        return None;
    }
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    if value["version"] != 1 {
        return None;
    }
    let quality = |key: &str| serde_json::from_value::<Option<CaptureQuality>>(value[key].clone());
    Some((quality("page").ok()?, quality("screenshot").ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use markitai_core::page_capture::CaptureState;

    fn quality(state: CaptureState) -> CaptureQuality {
        CaptureQuality {
            state,
            text_length: 120,
            title: Some("Invented".into()),
            reason: None,
        }
    }

    #[test]
    fn an_ocr_layout_is_kept_replaced_listed_and_read_by_page() {
        let job = tempfile::tempdir().unwrap();
        let layout = json!({"version":1,"pages":[
            {"page":2,"width":595.0,"height":842.0,"lines":[{"text":"Read","bbox":[1.0,2.0,3.0,4.0]}],"images":[]},
            {"page":3,"width":595.0,"height":842.0,"lines":[],"images":[{"bbox":[5.0,6.0,7.0,8.0]}]}]});
        keep_ocr(job.path(), "i1", Some(&layout));
        assert_eq!(files(job.path(), "i1"), ["snapshots/i1.ocr.json"]);
        assert!(ocr_version(job.path(), "i1").is_some());
        assert_eq!(ocr_page(job.path(), "i1", 3).unwrap(), layout["pages"][1]);
        assert!(ocr_page(job.path(), "i1", 1).is_none());
        // A retry that read no page by OCR leaves none behind.
        keep_ocr(job.path(), "i1", None);
        assert!(files(job.path(), "i1").is_empty() && ocr_version(job.path(), "i1").is_none());
        // Another version is not read.
        keep_ocr(
            job.path(),
            "i1",
            Some(&json!({"version":2,"pages":layout["pages"]})),
        );
        assert!(ocr_page(job.path(), "i1", 2).is_none());
    }

    #[test]
    fn chart_boxes_are_kept_beside_the_ocr_layout_and_read_by_page() {
        let job = tempfile::tempdir().unwrap();
        let figures =
            json!({"version":1,"pages":[{"page":2,"images":[{"bbox":[40.0,50.0,300.0,200.0]}]}]});
        keep_figures(job.path(), "i1", Some(&figures));
        assert_eq!(files(job.path(), "i1"), ["snapshots/i1.figures.json"]);
        assert!(
            figures_version(job.path(), "i1").is_some() && ocr_version(job.path(), "i1").is_none()
        );
        assert_eq!(
            figures_page(job.path(), "i1", 2).unwrap(),
            [json!({"bbox":[40.0,50.0,300.0,200.0]})]
        );
        assert!(
            figures_page(job.path(), "i1", 1).is_none() && ocr_page(job.path(), "i1", 2).is_none()
        );
        keep_figures(job.path(), "i1", None);
        assert!(files(job.path(), "i1").is_empty());
    }

    #[test]
    fn only_plain_item_ids_name_kept_files() {
        assert_eq!(names("i12").unwrap().shots, "i12.shots");
        for unsafe_id in ["", "..", "../meta", "a/b", "a\\b", ".hidden", "i1.html"] {
            assert!(names(unsafe_id).is_none(), "{unsafe_id}");
        }
    }

    #[test]
    fn a_capture_is_kept_privately_listed_and_read_back() {
        let job = tempfile::tempdir().unwrap();
        let folder = job.path().join("snapshots");
        markitai_core::output::create_private_dir(&folder).unwrap();
        let capture = PageCapture {
            html: Some("<p>page</p>".into()),
            pdf: None,
            page: Some(quality(CaptureState::Ok)),
            screenshot: Some(quality(CaptureState::Challenge)),
            compare_shots: vec![b"one".to_vec(), b"two".to_vec()],
            blocks: Some(br#"{"version":1,"width":1,"height":1,"blocks":[]}"#.to_vec()),
        };
        keep(&folder, "i1", &capture, false);
        assert_eq!(
            files(job.path(), "i1"),
            [
                "snapshots/i1.blocks.json",
                "snapshots/i1.capture.json",
                "snapshots/i1.html",
                "snapshots/i1.shots/1.jpg",
                "snapshots/i1.shots/2.jpg",
            ]
        );
        let kept_shots = shots(job.path(), "i1");
        assert_eq!(
            kept_shots
                .iter()
                .map(|(_, name)| name.as_str())
                .collect::<Vec<_>>(),
            ["1.jpg", "2.jpg"]
        );
        assert_eq!(fs::read(&kept_shots[1].0).unwrap(), b"two");
        #[cfg(unix)]
        for name in files(job.path(), "i1") {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(job.path().join(&name))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0, "{name}");
        }
        let (page, screenshot) =
            recorded(&kept(job.path(), "i1", |names| &names.capture).unwrap()).unwrap();
        assert_eq!(page, Some(quality(CaptureState::Ok)));
        assert_eq!(screenshot, Some(quality(CaptureState::Challenge)));
        // With screenshots of its own, no compare copy is kept; without any
        // screenshot neither blocks nor a screenshot quality are.
        keep(&folder, "i2", &capture, true);
        assert!(shots(job.path(), "i2").is_empty());
        assert!(kept(job.path(), "i2", |names| &names.blocks).is_some());
        let bare = PageCapture {
            compare_shots: Vec::new(),
            ..capture
        };
        keep(&folder, "i3", &bare, false);
        assert!(kept(job.path(), "i3", |names| &names.blocks).is_none());
        let (_, screenshot) =
            recorded(&kept(job.path(), "i3", |names| &names.capture).unwrap()).unwrap();
        assert!(screenshot.is_none());
        // An unreadable record is no record.
        fs::write(folder.join("i4.capture.json"), r#"{"version":2}"#).unwrap();
        assert!(recorded(&folder.join("i4.capture.json")).is_none());
        // Pruning leaves a folder that still holds files.
        prune(job.path(), "i1");
        assert_eq!(shots(job.path(), "i1").len(), 2);
        // On-demand Compare captures use separate preview-only filenames and stay listed for cleanup.
        let preview = PageCapture {
            html: Some("<p>preview</p>".into()),
            pdf: Some(b"%PDF-1.4".to_vec()),
            page: Some(quality(CaptureState::Ok)),
            screenshot: None,
            compare_shots: Vec::new(),
            blocks: None,
        };
        keep_compare(&folder, "i5", &preview);
        assert_eq!(
            files(job.path(), "i5"),
            [
                "snapshots/i5.capture.json",
                "snapshots/i5.compare.html",
                "snapshots/i5.compare.pdf",
            ]
        );
    }
}
