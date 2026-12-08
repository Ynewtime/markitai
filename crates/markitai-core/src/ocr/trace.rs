//! `MARKITAI_OCR_TRACE`: one line on stderr per scanned page and stage, for
//! finding where local OCR spends its time on a given machine. Off unless
//! the variable is a nonempty value other than `0`, `false` or `no`.
//!
//! A page's stages run alongside other pages' (pages in flight share the OCR
//! threads), so for clean per-stage numbers run with one page in flight:
//! `MARKITAI_OCR_THREADS=1`, or a short page range.

use std::cell::Cell;
use std::fmt::Arguments;
use std::io::Write;
use std::time::Instant;

/// The environment variable that turns the trace on.
const VARIABLE: &str = "MARKITAI_OCR_TRACE";

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(VARIABLE).is_ok_and(|value| {
            let value = value.trim().to_ascii_lowercase();
            !matches!(value.as_str(), "" | "0" | "false" | "no")
        })
    })
}

thread_local! {
    static PAGE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Name the page this thread works on in its trace lines. The page number
/// also orders the turns of the portable engine's detections (an earlier
/// page goes first).
pub(crate) fn set_page(number: usize) {
    PAGE.with(|page| page.set(Some(number)));
}

/// Forget the page this thread worked on: it goes on to other work.
pub(crate) fn clear_page() {
    PAGE.with(|page| page.set(None));
}

/// The page this thread works on, if a PDF page.
#[cfg_attr(not(feature = "portable-ocr"), allow(dead_code))]
pub(crate) fn page() -> Option<usize> {
    PAGE.with(Cell::get)
}

/// Write one trace line (when tracing), tagged with the thread's page.
pub(crate) fn line(text: Arguments<'_>) {
    if enabled() {
        let page = PAGE
            .with(Cell::get)
            .map_or(String::new(), |n| format!(" page={n}"));
        // Not `eprintln!`, which panics when nobody reads any more: a trace is no
        // reason to stop reading.
        let _ = writeln!(std::io::stderr(), "ocr-trace{page} {text}");
    }
}

/// Milliseconds between calls to [`Lap::ms`]; inert (zero) when not tracing.
pub(crate) struct Lap(Option<Instant>);

impl Lap {
    pub(crate) fn start() -> Lap {
        Lap(enabled().then(Instant::now))
    }

    /// Milliseconds since the start or the previous call.
    pub(crate) fn ms(&mut self) -> f64 {
        let Some(last) = self.0.as_mut() else {
            return 0.0;
        };
        let now = Instant::now();
        let ms = now.duration_since(*last).as_secs_f64() * 1e3;
        *last = now;
        ms
    }
}
