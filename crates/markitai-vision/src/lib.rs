//! Lean macOS Vision OCR backend, process-isolated reader protocol, and shared
//! OCR line/layout/CJK helpers.
//!
//! `markitai-vision-reader` depends solely on this crate (avoiding the full
//! `markitai-core` dependency graph during macOS wheel builds), while
//! `markitai-core` builds on it for both the Vision backend and the shared
//! line/layout/CJK/trace building blocks.

pub mod auto;
pub mod cjk;
pub mod layout;
pub mod pixels;
#[cfg(target_os = "macos")]
pub mod reader;
mod sort;
#[cfg(target_os = "macos")]
pub mod system_frameworks;
pub mod trace;
#[cfg(target_os = "macos")]
pub mod vision;

use std::fmt;

pub const MAX_LINES: usize = 10_000;
pub const MAX_TEXT: usize = 8 * 1024 * 1024;

/// Names the cause when Vision fails in a process translated by Rosetta.
pub const ROSETTA: &str = "under Rosetta translation";

/// Errors raised by bounded image preparation, language selection, or macOS
/// Vision recognition. Variants mirror `markitai-core`'s `Error` categories
/// across the reader pipe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Unsupported(String),
    TextRecognition(String),
    Config(String),
    Conversion(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(msg)
            | Self::TextRecognition(msg)
            | Self::Config(msg)
            | Self::Conversion(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn failure(message: &str) -> Error {
    Error::TextRecognition(format!("Local OCR: {message}"))
}

/// One recognized text line in top-left pixel coordinates.
///
/// The type parameter `M` carries optional pixel-derived marks attached later
/// during page assembly in `markitai-core`; Vision itself produces `Line<()>`.
#[derive(Clone, Debug, PartialEq)]
pub struct Line<M = ()> {
    pub text: String,
    pub confidence: f32,
    pub bounds: [f32; 4],
    /// The direction the text runs, from the line's top-left to its top-right
    /// corner, in top-left pixel coordinates: `[1, 0]` for upright text.
    pub direction: [f32; 2],
    /// Optional page-pixel marks attached during layout assembly.
    pub marks: M,
}

impl<M> Line<M> {
    pub fn map_marks<N>(self, f: impl FnOnce(M) -> N) -> Line<N> {
        Line {
            text: self.text,
            confidence: self.confidence,
            bounds: self.bounds,
            direction: self.direction,
            marks: f(self.marks),
        }
    }
}

/// Raw result of a Vision reading before Markdown page assembly.
#[derive(Clone, Debug, Default)]
pub struct VisionReading {
    pub lines: Vec<Line>,
    /// How many times the image was enlarged for the reading used; 1 when read
    /// at its own size.
    pub scale: f32,
    /// The Vision recognition language of the reading used.
    pub language: String,
    /// Set only under the default language policy when text lines were seen
    /// but could not be read confidently.
    pub unread: bool,
}

/// Top edge, then left edge: the order `columns` and `rows` start from. One
/// named comparator, so the two sorts share one compiled sort.
pub fn top_then_left<M>(a: &Line<M>, b: &Line<M>) -> std::cmp::Ordering {
    a.bounds[1]
        .total_cmp(&b.bounds[1])
        .then_with(|| a.bounds[0].total_cmp(&b.bounds[0]))
}

/// The Vision language a normalized `ocr.lang` spelling asks for.
pub fn tag(spelling: &str) -> String {
    match spelling {
        "zh" | "zh-cn" | "cn" | "ch" | "zh-hans" => "zh-Hans",
        "zh-tw" | "cht" | "chinese-cht" | "zh-hant" => "zh-Hant",
        "ja" | "jp" | "japan" => "ja-JP",
        "ko" | "korean" => "ko-KR",
        "ar" | "arabic" => "ar-SA",
        "en" => "en-US",
        "fr" | "french" => "fr-FR",
        "de" | "german" => "de-DE",
        "es" => "es-ES",
        "it" => "it-IT",
        "pt" => "pt-BR",
        other => other,
    }
    .to_owned()
}

pub fn supported_language(requested: &str, supported: &[String]) -> Result<String> {
    if let Some(exact) = supported
        .iter()
        .find(|tag| tag.eq_ignore_ascii_case(requested))
    {
        return Ok(exact.clone());
    }
    // Short ISO codes can select the engine's regional spelling; an explicitly
    // requested region/script is never silently replaced by another language.
    if !requested.contains('-') {
        let prefix = format!("{}-", requested.to_ascii_lowercase());
        if let Some(regional) = supported
            .iter()
            .find(|tag| tag.to_ascii_lowercase().starts_with(&prefix))
        {
            return Ok(regional.clone());
        }
    }
    Err(Error::Config(format!(
        "ocr.lang is not supported by the installed macOS Vision text recognizer ({requested}); \
         it reads {}",
        supported.join(", ")
    )))
}

/// The error for a failed Vision request. `reported` is the request's error
/// description, or `None` when Vision returned failure without one. Under
/// Rosetta (an x86_64 build on Apple silicon) every measured system fails the
/// request without an error, so the message names that cause and the remedy;
/// it does not claim anything about physical Intel Macs.
pub fn recognition_failure(reported: Option<&str>, translated: bool) -> Error {
    let detail = reported.unwrap_or("Vision reported failure without an error");
    if translated {
        failure(&format!(
            "Vision text recognition failed {ROSETTA} ({detail}); this x86_64 build is running on \
             Apple silicon, so use the native arm64 build for local OCR"
        ))
    } else {
        failure(&format!("Vision text recognition failed: {detail}"))
    }
}

pub fn pixel_bounds(rectangle: [f64; 4], width: u32, height: u32) -> Result<[f32; 4]> {
    let [x, y, w, h] = rectangle;
    if rectangle.iter().any(|n| !n.is_finite()) || w < 0.0 || h < 0.0 {
        return Err(failure("recognizer returned invalid text geometry"));
    }
    Ok([
        (x.clamp(0.0, 1.0) * f64::from(width)) as f32,
        ((1.0 - y - h).clamp(0.0, 1.0) * f64::from(height)) as f32,
        ((x + w).clamp(0.0, 1.0) * f64::from(width)) as f32,
        ((1.0 - y).clamp(0.0, 1.0) * f64::from(height)) as f32,
    ])
}

/// Whether macOS Vision text recognition is available on this OS version.
#[cfg(target_os = "macos")]
pub fn available() -> bool {
    objc2::available!(macos = 11.0)
}

/// The languages the accurate Vision recognizer of this system supports.
#[cfg(target_os = "macos")]
pub fn languages() -> Vec<String> {
    vision::languages()
}

/// For a Markitai executable, at the very start of `main`: see [`reader::start`].
#[cfg(target_os = "macos")]
pub fn start_reader(will_read: impl FnOnce() -> bool) {
    reader::start(will_read);
}

/// Have a reader starting while the image gets ready: see [`reader::prestart`].
#[cfg(target_os = "macos")]
pub fn prestart_reader() {
    reader::prestart();
}

/// All that `markitai-vision-reader` does: see [`reader::serve`].
#[cfg(target_os = "macos")]
pub fn serve() -> ! {
    reader::serve()
}

/// Recognize prepared pixels in the language `ocr.lang` names (`spelling`,
/// already normalized). Uses the isolated reader subprocess when available and
/// falls back to in-process Vision otherwise.
#[cfg(target_os = "macos")]
pub fn read(image: &pixels::Prepared, spelling: &str) -> Result<VisionReading> {
    match reader::read(image, spelling) {
        reader::Outcome::Read(result) => result,
        reader::Outcome::NoReader => read_here(image, spelling),
    }
}

/// One reading of an image in one language, after the enlarged second reading
/// of small text and the recovery of dropped characters.
#[cfg(target_os = "macos")]
struct Pass {
    lines: Vec<Line>,
    /// How many times the image was enlarged for these lines; 1 when read as is.
    scale: f32,
}

/// Read prepared pixels in one Vision language. Small Chinese or Japanese
/// text, and Chinese, Japanese or Korean text that the first reading missed,
/// are read a second time from an enlarged copy, and that reading replaces
/// the first.
#[cfg(target_os = "macos")]
fn pass(image: &pixels::Prepared, language: &str) -> Result<Pass> {
    let space = (image.width, image.height);
    let mut lap = trace::Lap::start();
    let read = pass_with(image, |image, may_enlarge| {
        vision::recognize(image, language, space, may_enlarge)
    });
    trace::line(format_args!("vision pass {language} ms={:.0}", lap.ms()));
    read
}

/// [`pass`] with all of Chinese, Japanese, Korean and English asked for at once
/// and the language detected by Vision.
#[cfg(target_os = "macos")]
fn pass_detecting(image: &pixels::Prepared) -> Result<Pass> {
    let space = (image.width, image.height);
    let mut lap = trace::Lap::start();
    let read = pass_with(image, |image, may_enlarge| {
        vision::recognize_detecting(image, space, may_enlarge)
    });
    trace::line(format_args!("vision pass detected ms={:.0}", lap.ms()));
    read
}

#[cfg(target_os = "macos")]
fn pass_with(
    image: &pixels::Prepared,
    read: impl Fn(&pixels::Prepared, bool) -> Result<vision::Reading>,
) -> Result<Pass> {
    let first = read(image, true)?;
    Ok(match first.enlarge {
        Some(factor) => {
            let larger = pixels::enlarge(image, factor)?;
            Pass {
                lines: read(&larger, false)?.lines,
                scale: factor,
            }
        }
        None => Pass {
            lines: first.lines,
            scale: 1.0,
        },
    })
}

/// The result of the reading used. Table cells it missed and numbers it
/// garbled are read again first, unless the page is turned.
#[cfg(target_os = "macos")]
fn finish(
    image: &pixels::Prepared,
    pass: Pass,
    language: &str,
    unread: bool,
) -> Result<VisionReading> {
    let mut lines = pass.lines;
    if !unread && layout::orientation(&lines) == layout::Turn::Upright {
        vision::reread(image, language, &mut lines);
    }
    // Vision that stopped responding is not a reading of the image.
    vision::responding()?;
    Ok(VisionReading {
        lines,
        scale: pass.scale,
        language: language.to_owned(),
        unread,
    })
}

/// [`read`] in this process, which a reader does; a program with no reader does
/// it too, and then a request that never returns is the error of
/// [`vision::responding`].
#[cfg(target_os = "macos")]
pub(crate) fn read_here(image: &pixels::Prepared, spelling: &str) -> Result<VisionReading> {
    if spelling == "en" {
        let policy = std::env::var("MARKITAI_OCR_VISION_POLICY").unwrap_or_default();
        return match policy.trim().to_ascii_lowercase().as_str() {
            "detect" => read_detect_default(image),
            "sequential" | "legacy" => read_default(image),
            _ if objc2::available!(macos = 13.0) => read_detect_default(image),
            _ => read_default(image),
        };
    }
    let language = tag(spelling);
    finish(image, pass(image, &language)?, &language, false)
}

#[cfg(target_os = "macos")]
const ENGLISH: &str = "en-US";
#[cfg(target_os = "macos")]
const CHINESE: &str = "zh-Hans";
#[cfg(target_os = "macos")]
const KOREAN: &str = "ko-KR";
#[cfg(target_os = "macos")]
const JAPANESE: &str = "ja-JP";

/// The default language policy on macOS 13+: a single multi-language Vision
/// request with automatic language detection (`setAutomaticallyDetectsLanguage`),
/// classifying the observed script for downstream aids (`en-US` keeps Latin
/// number mending; `zh-Hans`/`ja-JP`/`ko-KR` apply their respective CJK aids).
/// Falls back to an explicit Korean pass only when the multi-language reading
/// failed or returned weak, doubtful Chinese (Vision can read Hangul as low-
/// confidence Han).
#[cfg(target_os = "macos")]
fn read_detect_default(image: &pixels::Prepared) -> Result<VisionReading> {
    use auto::Verdict;
    use cjk::Script;
    let mut detected = pass_detecting(image)?;
    let script = auto::detected_script(&detected.lines);
    let verdict = auto::judge(&detected.lines);
    trace_pass("detected", &Ok(&detected), Some(verdict));
    // When multi-language detection finds no CJK script and is unsure (e.g.
    // low-resolution bitmap Latin where a Chinese-prioritized recognizer scores
    // 0.5), give pure `en-US` a pass before trying Korean or marking unread.
    if script.is_none() && verdict == Verdict::Failed {
        let english = pass(image, ENGLISH);
        if let Ok(english) = english {
            let en_verdict = auto::judge(&english.lines);
            trace_pass(ENGLISH, &Ok(&english), Some(en_verdict));
            if en_verdict != Verdict::Failed {
                return finish(image, english, ENGLISH, false);
            }
        }
    }
    let needs_korean = match script {
        Some(Script::Chinese) => {
            auto::credible(&detected.lines, Script::Japanese) < auto::CONVINCING
                && verdict != Verdict::Sound
        }
        None => verdict == Verdict::Failed,
        _ => false,
    };
    let mut elsewhere = false;
    if needs_korean {
        let korean = pass(image, KOREAN);
        trace_pass(KOREAN, &korean.as_ref(), None);
        if let Ok(korean) = korean {
            elsewhere = auto::saw(&korean.lines, &detected.lines);
            let ko_strength = auto::strength(&korean.lines, Script::Korean);
            let prev_strength = script
                .map(|s| auto::strength(&detected.lines, s))
                .unwrap_or(0.0);
            if auto::reads(&korean.lines, Script::Korean) && ko_strength > prev_strength {
                return finish(image, korean, KOREAN, false);
            }
        }
    }
    match script {
        Some(Script::Chinese) => finish(image, detected, CHINESE, false),
        Some(Script::Japanese) => finish(image, detected, JAPANESE, false),
        Some(Script::Korean) => finish(image, detected, KOREAN, false),
        None => {
            let unread = auto::unread(verdict, &detected.lines, elsewhere);
            if unread {
                detected.lines.retain(auto::sure);
            }
            finish(image, detected, ENGLISH, unread)
        }
    }
}

/// The default language policy ([`auto`]): English first, as for `en-US`. When
/// that reading found no text, or doubts a quarter of its lines, or is of one
/// or two confident lines (English returns confident Latin fragments for lines
/// that mix Latin with Chinese), the image is read as Chinese, which also reads
/// Latin, Japanese and Traditional Chinese. When English found no text or
/// doubts half of its lines it is read as Korean too, unless the Chinese
/// reading has enough credible letters to settle it (Vision's Chinese
/// recognizer makes confident Han of Hangul); the reading with the most text
/// of its script is kept. Text holding kana is read as Japanese once more,
/// which has its own aids. A reading that fails is not an error: the English
/// reading stands, as it always did, and the result is marked unread when text
/// was seen and not read.
#[cfg(target_os = "macos")]
fn read_default(image: &pixels::Prepared) -> Result<VisionReading> {
    use auto::Verdict;
    use cjk::Script;
    let english = pass(image, ENGLISH)?;
    let verdict = auto::judge(&english.lines);
    trace_pass(ENGLISH, &Ok(&english), Some(verdict));
    if verdict == Verdict::Sound {
        return finish(image, english, ENGLISH, false);
    }
    // The strongest reading so far: its language, lines and strength.
    let mut best: Option<(&str, Pass, f32)> = None;
    let mut elsewhere = false;
    let mut settled = false;
    // A Vision language this system lacks, or a failed reading, is not a
    // failure of the conversion: English has read the image.
    let chinese = pass(image, CHINESE);
    trace_pass(CHINESE, &chinese.as_ref(), None);
    if let Ok(chinese) = chinese {
        elsewhere = auto::saw(&chinese.lines, &english.lines);
        if auto::reads(&chinese.lines, Script::Japanese) {
            settled = auto::credible(&chinese.lines, Script::Japanese) >= auto::CONVINCING;
            let strength = auto::strength(&chinese.lines, Script::Japanese);
            best = Some((CHINESE, chinese, strength));
        }
    }
    let korean = (verdict == Verdict::Failed && !settled).then(|| pass(image, KOREAN));
    if let Some(korean) = &korean {
        trace_pass(KOREAN, &korean.as_ref(), None);
    }
    if let Some(Ok(korean)) = korean {
        elsewhere |= auto::saw(&korean.lines, &english.lines);
        let strength = auto::strength(&korean.lines, Script::Korean);
        if auto::reads(&korean.lines, Script::Korean)
            && best.as_ref().is_none_or(|(_, _, other)| strength > *other)
        {
            best = Some((KOREAN, korean, strength));
        }
    }
    let kana = matches!(&best, Some((CHINESE, pass, _)) if auto::japanese(&pass.lines));
    if kana && let Ok(japanese) = pass(image, JAPANESE) {
        let strength = auto::strength(&japanese.lines, Script::Japanese);
        let floor = best.as_ref().map_or(0.0, |(_, _, other)| *other);
        if auto::reads(&japanese.lines, Script::Japanese) && strength >= floor {
            best = Some((JAPANESE, japanese, strength));
        }
    }
    // No single language read the image, yet it is not plainly English: a page
    // that mixes Chinese, Japanese, Korean and Latin, or text that one
    // language's recognizer gives up on, is read once more with all of them
    // asked for and Vision detecting the language.
    if best.is_none() && verdict != Verdict::Sound {
        let all = pass_detecting(image);
        trace_pass("detected", &all.as_ref(), None);
        if let Ok(all) = all {
            let strength = [Script::Chinese, Script::Japanese, Script::Korean]
                .into_iter()
                .filter(|script| auto::reads(&all.lines, *script))
                .map(|script| auto::strength(&all.lines, script))
                .fold(0.0, f32::max);
            if strength > 0.0 || auto::judge(&all.lines) == Verdict::Sound {
                elsewhere = true;
                best = Some((CHINESE, all, strength));
            }
        }
    }
    match best {
        Some((language, pass, _)) => finish(image, pass, language, false),
        None => {
            let unread = auto::unread(verdict, &english.lines, elsewhere);
            let mut english = english;
            if unread {
                // What English makes of another script is not text: keep
                // only the lines it is sure of.
                english.lines.retain(auto::sure);
            }
            finish(image, english, ENGLISH, unread)
        }
    }
}

/// One line of `MARKITAI_OCR_TRACE` for a reading of the default policy: what a
/// language read, or why it could not, so that a page left unread can be told
/// from a language this system lacks.
#[cfg(target_os = "macos")]
fn trace_pass(
    language: &str,
    pass: &std::result::Result<&Pass, &Error>,
    verdict: Option<auto::Verdict>,
) {
    if !trace::enabled() {
        return;
    }
    match pass {
        Ok(pass) => {
            let sure = pass.lines.iter().filter(|line| auto::sure(line)).count();
            trace::line(format_args!(
                "engine=vision language={language} lines={} sure={sure} scale={} verdict={verdict:?}",
                pass.lines.len(),
                pass.scale
            ));
        }
        Err(error) => trace::line(format_args!(
            "engine=vision language={language} failed: {error}"
        )),
    }
}
