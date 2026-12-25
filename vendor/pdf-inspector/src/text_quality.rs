//! Text-quality detection: deciding when an extracted text layer is too broken
//! to serve and a page should fall back to OCR.
//!
//! Extraction can produce plausible-looking bytes that are actually garbage —
//! failed CID→Unicode mappings, broken ToUnicode CMaps, mojibake. These
//! detectors catch that and let callers set `needs_ocr`. They come in two
//! layers, sharing the same primitives:
//!
//! - **Markdown-level** ([`detect_encoding_issues`], [`is_garbage_text`],
//!   [`is_cid_garbage`]) run on a page's final markdown string. Used as a
//!   backstop on the region-extraction and whole-document paths.
//! - **Item/span-level** ([`analyze_text_quality`],
//!   [`region_items_have_decoding_issue`]) run on individual `TextItem`s and
//!   accumulate per-page evidence, so localized garbled spans on an otherwise
//!   clean page are caught without a single span having to condemn the page.
//!
//! Detection classes, roughly by signal:
//! - **Replacement runs**: U+FFFD clusters ([`has_replacement_text_run`]).
//! - **Private-use / C1-control runs**: CID passthrough landing in PUA or the
//!   C1 block ([`has_private_use_text_run`], [`has_cid_control_token`]).
//! - **Dollar-as-space**: `Word$Word$Word` from broken CMaps
//!   ([`has_dollar_as_space_pattern`]).
//! - **Non-alphanumeric dominance**: symbol soup ([`is_garbage_text`]).
//! - **Substitution-cipher letter statistics**: pure-ASCII output whose letter
//!   distribution is a permutation of natural language ([`CipherGarbleStats`]).

use crate::types::TextItem;
use crate::{add_ocr_reason, OCR_REASON_SUSPECTED_GARBLED_TEXT};
use std::collections::BTreeMap;

/// Detect broken font encodings in extracted markdown text.
///
/// Two heuristics:
/// 1. **U+FFFD**: Any replacement character indicates decode failures.
/// 2. **Dollar-as-space**: Pattern like `Word$Word$Word` where `$` is used as a
///    word separator due to broken ToUnicode CMaps. Triggers when either:
///    - More than 50% of `$` are between letters (clear substitution pattern), OR
///    - More than 20 letter-dollar-letter occurrences (even if some `$` are also
///      used as trailing/leading separators, 20+ is far beyond normal financial text).
pub(crate) fn detect_encoding_issues(markdown: &str) -> bool {
    // Heuristic 1: U+FFFD replacement characters
    if markdown.contains('\u{FFFD}') {
        return true;
    }

    // Heuristic 2: dollar-as-space pattern
    if has_dollar_as_space_pattern(markdown) {
        return true;
    }

    // Heuristic 3: substitution-cipher letter statistics (broken ToUnicode)
    let mut stats = CipherGarbleStats::default();
    stats.add_text(markdown);
    stats.looks_garbled()
}

fn has_dollar_as_space_pattern(markdown: &str) -> bool {
    if !markdown.contains('$') {
        return false;
    }
    let total_dollars = markdown.matches('$').count();
    if total_dollars > 10 {
        let bytes = markdown.as_bytes();
        let mut letter_dollar_letter = 0usize;
        for i in 1..bytes.len().saturating_sub(1) {
            if bytes[i] == b'$'
                && bytes[i - 1].is_ascii_alphabetic()
                && bytes[i + 1].is_ascii_alphabetic()
            {
                letter_dollar_letter += 1;
            }
        }
        if letter_dollar_letter > 20 || letter_dollar_letter * 2 > total_dollars {
            return true;
        }
    }

    false
}

/// English letter frequencies (percent, a–z). Used as a natural-language
/// reference: every Latin-script language in the eval corpus (Swedish,
/// Finnish, Turkish, German, romaji) scores ≥ 0.80 cosine similarity against
/// it, while substitution-cipher text scores ~0.53.
const ENGLISH_LETTER_FREQ: [f64; 26] = [
    8.2, 1.5, 2.8, 4.3, 12.7, 2.2, 2.0, 6.1, 7.0, 0.15, 0.8, 4.0, 2.4, 6.7, 7.5, 1.9, 0.1, 6.0,
    6.3, 9.1, 2.8, 1.0, 2.4, 0.15, 2.0, 0.07,
];

/// Letter statistics for detecting substitution-cipher garbling: broken
/// ToUnicode CMaps that shift every character by a per-range constant (e.g.
/// `Certificate` extracted as `8VceZWZTReV`). Such text is 100% printable
/// ASCII with word-like token lengths, so it defeats `is_garbage_text` and
/// produces no replacement characters — it needs its own discriminator.
#[derive(Debug, Default)]
struct CipherGarbleStats {
    /// Case-folded ASCII letter histogram.
    letter_counts: [u32; 26],
    ascii_letters: usize,
    ascii_vowels: usize,
    /// Accented Latin letters (Latin-1 Supplement through Latin Extended-B,
    /// plus Latin Extended Additional). Count toward Latin dominance only.
    latin_ext_letters: usize,
    non_latin_letters: usize,
    /// Adjacent ASCII-letter pairs, and how many of them switch from
    /// lowercase straight to uppercase mid-word.
    letter_bigrams: usize,
    case_shift_bigrams: usize,
}

impl CipherGarbleStats {
    fn add_text(&mut self, text: &str) {
        // markitai: long encoded fields (e.g. wrapped Base64) and hyphenated
        // uppercase/hex serial or product keys (e.g. `XXXXX-XXXXX-...`) are not
        // natural-language words. Their letter distributions can swamp a page
        // of readable prose. Only exclude the token from this histogram; all
        // decoding checks still see the original text.
        if text.len() >= 14 && text.as_bytes().iter().any(u8::is_ascii_digit) {
            for word in text.split_ascii_whitespace() {
                if !Self::encoded_field(word) && !Self::serial_key_token(word) {
                    self.add_prose(word);
                }
            }
        } else {
            self.add_prose(text);
        }
    }

    fn serial_key_token(word: &str) -> bool {
        let trimmed = word.trim_matches(|c: char| {
            matches!(c, '*' | '`' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '.')
        });
        let mut segments = 0usize;
        let mut alnum = 0usize;
        let mut digits = 0usize;
        let mut has_upper = false;
        let mut has_lower = false;
        let mut has_non_hex_lower = false;
        for seg in trimmed.split(['-', '\u{2010}', '\u{2011}', '\u{2012}', '\u{2013}']) {
            if !(2..=12).contains(&seg.len()) || !seg.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return false;
            }
            segments += 1;
            for b in seg.bytes() {
                alnum += 1;
                if b.is_ascii_digit() {
                    digits += 1;
                } else if b.is_ascii_uppercase() {
                    has_upper = true;
                } else if b.is_ascii_lowercase() {
                    has_lower = true;
                    if !matches!(b, b'a'..=b'f') {
                        has_non_hex_lower = true;
                    }
                }
            }
        }
        // Require >= 3 hyphenated segments, >= 12 alnum chars, >= 3 digits,
        // and uniform case (all-uppercase product/serial keys, or lowercase
        // hex UUIDs — never mixed-case substitution-cipher words).
        segments >= 3
            && alnum >= 12
            && digits >= 3
            && !(has_upper && has_lower)
            && !has_non_hex_lower
    }

    fn encoded_field(word: &str) -> bool {
        if word.len() < 48 {
            return false;
        }
        let data = word.trim_matches([':', ',', '`']).trim_end_matches('=');
        let (mut lower, mut upper, mut digits) = (0usize, 0usize, 0usize);
        for byte in data.bytes() {
            match byte {
                b'a'..=b'z' => lower += 1,
                b'A'..=b'Z' => upper += 1,
                b'0'..=b'9' => digits += 1,
                b'+' | b'/' | b'-' | b'_' => (),
                _ => return false,
            }
        }
        data.len() >= 48 && lower >= 4 && upper >= 4 && digits > 0
    }

    fn add_prose(&mut self, text: &str) {
        let mut prev: Option<char> = None;
        for ch in text.chars() {
            if ch.is_ascii_alphabetic() {
                let idx = (ch.to_ascii_lowercase() as u8 - b'a') as usize;
                self.letter_counts[idx] += 1;
                self.ascii_letters += 1;
                if matches!(ch.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u') {
                    self.ascii_vowels += 1;
                }
                if let Some(p) = prev {
                    self.letter_bigrams += 1;
                    if p.is_ascii_lowercase() && ch.is_ascii_uppercase() {
                        self.case_shift_bigrams += 1;
                    }
                }
                prev = Some(ch);
            } else {
                if ch.is_alphabetic() {
                    if matches!(ch as u32, 0xC0..=0x24F | 0x1E00..=0x1EFF) {
                        self.latin_ext_letters += 1;
                    } else {
                        self.non_latin_letters += 1;
                    }
                }
                prev = None;
            }
        }
    }

    /// Cosine similarity between the observed letter histogram and English
    /// letter frequencies. A shifted alphabet permutes the histogram, which
    /// destroys the similarity regardless of the shift amount.
    fn english_cosine(&self) -> f64 {
        if self.ascii_letters == 0 {
            return 1.0;
        }
        let n = self.ascii_letters as f64;
        let mut dot = 0.0;
        let mut norm_obs = 0.0;
        for (count, freq) in self.letter_counts.iter().zip(ENGLISH_LETTER_FREQ) {
            let p = *count as f64 / n;
            dot += p * freq;
            norm_obs += p * p;
        }
        let norm_en = ENGLISH_LETTER_FREQ
            .iter()
            .map(|f| f * f)
            .sum::<f64>()
            .sqrt();
        dot / (norm_obs.sqrt() * norm_en)
    }

    /// Cosine similarity between the observed histogram and English
    /// frequencies after sorting BOTH descending — i.e. comparing the *shape*
    /// of the frequency profile, ignoring which letter sits where. A
    /// substitution cipher is a bijection, so it preserves this shape exactly
    /// (att10k 0.97, arbitrary shifts 0.99) regardless of case or offset.
    /// Non-linguistic ASCII has a different profile: a small alphabet is far
    /// steeper (random DNA 0.74, hex dumps 0.81), so the shape diverges.
    fn english_shape_cosine(&self) -> f64 {
        if self.ascii_letters == 0 {
            return 1.0;
        }
        let n = self.ascii_letters as f64;
        let mut obs: [f64; 26] = std::array::from_fn(|i| self.letter_counts[i] as f64 / n);
        obs.sort_unstable_by(|a, b| b.total_cmp(a));
        let mut en = ENGLISH_LETTER_FREQ;
        en.sort_unstable_by(|a, b| b.total_cmp(a));

        let dot: f64 = obs.iter().zip(en).map(|(o, e)| o * e).sum();
        let norm_obs = obs.iter().map(|o| o * o).sum::<f64>().sqrt();
        let norm_en = en.iter().map(|e| e * e).sum::<f64>().sqrt();
        dot / (norm_obs * norm_en)
    }

    /// Thresholds validated against the 380-document pdf-evals snapshot
    /// corpus (0 false positives) and the garbled ParseBench `att10k` page
    /// (vowel ratio 0.245, case-shift rate 0.225, cosine 0.532). Closest
    /// legitimate document on each axis: vowel ratio 0.264 (circuit
    /// schematic), case-shift rate 0.021, cosine 0.801.
    fn looks_garbled(&self) -> bool {
        // Need a statistically meaningful, Latin-dominant sample.
        if self.ascii_letters < 200
            || self.non_latin_letters > self.ascii_letters + self.latin_ext_letters
        {
            return false;
        }

        // Real Latin-script text keeps vowels above ~30% of letters even in
        // acronym- and part-number-heavy documents; shifted text starves them.
        let vowel_ratio = self.ascii_vowels as f64 / self.ascii_letters as f64;
        if vowel_ratio > 0.30 {
            return false;
        }

        // Signal 1: lowercase→uppercase transitions inside words. A shifted
        // lowercase alphabet straddles the ASCII uppercase block ('i'→'Z',
        // 't'→'e'), so garbled words flip case constantly. Real documents
        // stay ≤ 0.02 even with camelCase identifiers.
        let case_shifts = self.letter_bigrams >= 100
            && self.case_shift_bigrams as f64 >= self.letter_bigrams as f64 * 0.10;

        // Signal 2: the histogram is a permutation of natural language — an
        // English-like frequency SHAPE (sorted cosine high) but with letters
        // in the wrong POSITIONS (unsorted cosine low). This is the signature
        // of a substitution cipher and is case-independent, so it catches
        // all-lowercase and all-uppercase shifts as well as case-straddling
        // ones. Genuinely non-linguistic ASCII that is merely "unlike English"
        // fails one of the two halves: DNA/hex dumps have too steep a profile
        // (shape cosine < 0.90), while protein sequences, ticker symbols and
        // base64 are not sufficiently unlike English in position (unsorted
        // cosine ≥ 0.60) — so none of them are routed to OCR.
        let permuted_language = self.english_cosine() < 0.60 && self.english_shape_cosine() >= 0.90;

        case_shifts || permuted_language
    }
}

#[derive(Debug, Default)]
pub(crate) struct TextQualityReport {
    pub(crate) pages_needing_ocr: Vec<u32>,
    pub(crate) has_encoding_issues: bool,
    pub(crate) reasons_by_page: BTreeMap<u32, Vec<String>>,
}

#[derive(Debug, Default)]
struct PageTextQualityEvidence {
    chars: usize,
    replacement_chars: usize,
    replacement_spans: usize,
    longest_replacement_run: usize,
    cipher_garble: CipherGarbleStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextSpanIssueKind {
    Replacement,
    Strong,
}

pub(crate) fn analyze_text_quality(items: &[TextItem]) -> TextQualityReport {
    let mut reasons_by_page = BTreeMap::new();
    let mut evidence_by_page = BTreeMap::<u32, PageTextQualityEvidence>::new();

    for item in items {
        if !matches!(item.item_type, crate::types::ItemType::Text) {
            continue;
        }

        let evidence = evidence_by_page.entry(item.page).or_default();
        evidence.chars += item.text.chars().filter(|ch| !ch.is_whitespace()).count();
        evidence.cipher_garble.add_text(&item.text);

        match text_span_decoding_issue_kind(&item.text) {
            Some(TextSpanIssueKind::Strong) => {
                add_ocr_reason(
                    &mut reasons_by_page,
                    item.page,
                    OCR_REASON_SUSPECTED_GARBLED_TEXT,
                );
            }
            Some(TextSpanIssueKind::Replacement) => {
                let stats = replacement_text_stats(&item.text);
                evidence.replacement_chars += stats.0;
                evidence.replacement_spans += 1;
                evidence.longest_replacement_run = evidence.longest_replacement_run.max(stats.1);
            }
            None => {}
        }
    }

    for (page, evidence) in evidence_by_page {
        if reasons_by_page.contains_key(&page) {
            continue;
        }
        if page_replacement_evidence_needs_ocr(&evidence) || evidence.cipher_garble.looks_garbled()
        {
            add_ocr_reason(
                &mut reasons_by_page,
                page,
                OCR_REASON_SUSPECTED_GARBLED_TEXT,
            );
        }
    }

    let pages_needing_ocr: Vec<u32> = reasons_by_page.keys().copied().collect();
    TextQualityReport {
        has_encoding_issues: !pages_needing_ocr.is_empty(),
        pages_needing_ocr,
        reasons_by_page,
    }
}

pub(crate) fn region_items_have_decoding_issue(items: &[TextItem]) -> bool {
    items.iter().any(|item| {
        matches!(item.item_type, crate::types::ItemType::Text)
            && text_span_has_decoding_issue(&item.text)
    })
}

fn text_span_has_decoding_issue(text: &str) -> bool {
    text_span_decoding_issue_kind(text).is_some()
}

fn text_span_decoding_issue_kind(text: &str) -> Option<TextSpanIssueKind> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }

    // markitai: C1 controls, private-use characters, U+FFFD and
    // high Latin-1 cannot occur in ASCII. Keep the two remaining tests.
    if text.is_ascii() {
        return (has_dollar_as_space_pattern(text) || is_garbage_text(text))
            .then_some(TextSpanIssueKind::Strong);
    }
    if has_dollar_as_space_pattern(text)
        || has_private_use_text_run(text)
        || is_cid_garbage(text)
        || has_cid_control_token(text)
    {
        return Some(TextSpanIssueKind::Strong);
    }

    if has_replacement_text_run(text) {
        return Some(TextSpanIssueKind::Replacement);
    }

    None
}

fn replacement_text_stats(text: &str) -> (usize, usize) {
    if !text.contains('\u{FFFD}') {
        return (0, 0);
    }
    let mut replacement = 0usize;
    let mut current_run = 0usize;
    let mut longest_run = 0usize;

    for ch in text.chars() {
        if ch == '\u{FFFD}' {
            replacement += 1;
            current_run += 1;
            longest_run = longest_run.max(current_run);
        } else {
            current_run = 0;
        }
    }

    (replacement, longest_run)
}

fn page_replacement_evidence_needs_ocr(evidence: &PageTextQualityEvidence) -> bool {
    if evidence.replacement_chars == 0 || evidence.chars == 0 {
        return false;
    }

    // If the entire page is only a short broken text layer, even a short
    // replacement run is enough evidence. On otherwise text-heavy pages,
    // require density so math formulas do not force full-page OCR.
    if evidence.chars <= 80 && evidence.longest_replacement_run >= 2 {
        return true;
    }

    let replacement_density_bps = evidence.replacement_chars * 10_000 / evidence.chars;
    let enough_bad_text = evidence.replacement_chars >= 12 && replacement_density_bps >= 500;
    let repeated_bad_spans = evidence.replacement_spans >= 3 && replacement_density_bps >= 250;
    let long_bad_run = evidence.longest_replacement_run >= 8 && replacement_density_bps >= 250;

    enough_bad_text || repeated_bad_spans || long_bad_run
}

fn has_replacement_text_run(text: &str) -> bool {
    let (replacement, longest_run) = replacement_text_stats(text);
    longest_run >= 2 || replacement >= 3
}

fn has_private_use_text_run(text: &str) -> bool {
    let mut total = 0usize;
    let mut private_use = 0usize;
    let mut current_run = 0usize;
    let mut longest_run = 0usize;

    for ch in text.chars() {
        if ch.is_whitespace() {
            current_run = 0;
            continue;
        }
        total += 1;
        if is_private_use_char(ch) {
            private_use += 1;
            current_run += 1;
            longest_run = longest_run.max(current_run);
        } else {
            current_run = 0;
        }
    }

    if private_use == 0 {
        return false;
    }

    longest_run >= 3 || (total >= 5 && private_use >= 2 && private_use * 2 >= total)
}

fn has_cid_control_token(text: &str) -> bool {
    text.split_whitespace().any(token_has_cid_control)
}

fn token_has_cid_control(token: &str) -> bool {
    let mut total = 0usize;
    let mut c1_control = 0usize;

    for ch in token.chars() {
        total += 1;
        if ('\u{0080}'..='\u{009F}').contains(&ch) {
            c1_control += 1;
        }
    }

    total >= 5 && c1_control >= 2 && c1_control * 20 >= total
}

fn is_private_use_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD
    )
}

/// Check if extracted text is predominantly garbage (non-alphanumeric).
///
/// Broken font encodings produce text like "----1-.-.-.___  --.-. .._ I_---."
/// where most characters are punctuation/symbols. Real text in any language
/// has >50% alphanumeric characters.
pub(crate) fn is_garbage_text(markdown: &str) -> bool {
    let mut alphanum = 0usize;
    let mut non_alphanum = 0usize;

    // A byte can contribute at most one character to the 50-character
    // floor. Only decorative leaders need lookahead.
    if markdown.len() < 50 {
        return false;
    }
    let mut chars = markdown.chars().peekable();
    while let Some(ch) = chars.next() {
        if matches!(ch, '.' | '_' | '·') {
            let mut n = 1;
            loop {
                if chars.next_if_eq(&ch).is_some() {
                    n += 1;
                    continue;
                }
                // markitai: also discount space-separated TOC dot leaders
                // (e.g. `. . . . .`) when >= 3 matching leader chars appear.
                let mut lookahead = chars.clone();
                if matches!(lookahead.next(), Some(' ' | '\u{00A0}'))
                    && lookahead.next() == Some(ch)
                {
                    chars.next();
                    chars.next();
                    n += 1;
                    continue;
                }
                break;
            }
            if n < 3 {
                non_alphanum += n;
            }
        } else if ch.is_alphanumeric() {
            alphanum += 1;
        } else if !ch.is_whitespace() && !matches!(ch, '#' | '*' | '|' | '-') {
            non_alphanum += 1;
        }
    }
    let total = alphanum + non_alphanum;
    total >= 50 && alphanum * 2 < total
}

/// Detect garbage from failed CID-to-Unicode mapping on Identity-H fonts.
///
/// When CID values don't correspond to Unicode codepoints, the raw bytes often
/// produce characters in the C1 control range (U+0080–U+009F) or Private Use
/// Area, mixed with random Latin Extended characters.  Valid text in any
/// language almost never contains C1 controls.  We also fall back to the
/// general `is_garbage_text` check for non-alphanumeric-heavy patterns.
pub(crate) fn is_cid_garbage(text: &str) -> bool {
    if is_garbage_text(text) {
        return true;
    }
    let mut total = 0usize;
    let mut c1_control = 0usize;
    let mut high_latin = 0usize;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        total += 1;
        // C1 control characters (U+0080–U+009F) — almost never in real text
        if ch == '·' {
            continue;
        }
        if ('\u{0080}'..='\u{009F}').contains(&ch) {
            c1_control += 1;
        }
        // High Latin-1 (U+00A0–U+00FF) — legitimate in Western European text
        // but when combined with ASCII in CID passthrough, indicates mojibake
        // from CID values being misinterpreted as Latin-1 characters.
        if ('\u{00A0}'..='\u{00FF}').contains(&ch) {
            high_latin += 1;
        }
    }
    if total < 5 {
        return false;
    }
    // If ≥5% of non-whitespace chars are C1 controls, it's garbage
    if c1_control >= 2 && c1_control * 20 >= total {
        return true;
    }
    // If ≥40% of non-whitespace chars are high Latin-1 AND the text has few
    // ASCII letters, it's likely CID-as-Latin-1 mojibake (Japanese/CJK PDFs
    // where CID values 0x80-0xFF become accented Latin characters).  Keep a
    // minimum length so short math tokens like "2×()×" do not route a clean
    // page to OCR.
    total >= 20
        && high_latin * 5 >= total * 2
        && text.bytes().filter(u8::is_ascii_alphabetic).count() * 3 < total
}

/// Fewest readable characters — letters and digits of any script, CJK
/// included — a page must keep for its text to stand on its own once runs
/// that could not be decoded were left out of it (markitai).
pub(crate) const MIN_READABLE_CHARS: u32 = 20;

/// A page's text before and after [`drop_undecodable_runs`] (markitai).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageTextTally {
    /// Non-whitespace characters of the page's text runs as extracted.
    pub(crate) chars: u32,
    /// Runs left out because they could not be decoded.
    pub(crate) dropped_runs: u32,
    /// Their non-whitespace characters.
    pub(crate) dropped_chars: u32,
    /// Letters and digits of the runs kept.
    pub(crate) readable: u32,
    /// U+FFFD characters of the runs kept: codes those runs show that no
    /// reading of the font decodes.
    pub(crate) replacement_chars: u32,
}

impl PageTextTally {
    /// Whether what was left out outweighs what was kept: more than half of
    /// the page's characters, or so much that fewer than
    /// [`MIN_READABLE_CHARS`] readable ones remain. The page then needs OCR
    /// as a whole.
    pub(crate) fn loss_dominates(&self) -> bool {
        self.dropped_runs > 0
            && (self.dropped_chars.saturating_mul(2) > self.chars
                || self.readable < MIN_READABLE_CHARS)
    }
}

/// Whether a text run could not be decoded at all and is left out of its
/// page (markitai): its text shows a strong sign of a failed decoding (see
/// [`text_span_decoding_issue_kind`]), or replacement characters make up
/// at least half of it, or it shows a run of them and no letter of any
/// script.
pub(crate) fn run_is_undecodable(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() {
        return false;
    }
    if text_span_decoding_issue_kind(text) == Some(TextSpanIssueKind::Strong) {
        return true;
    }
    let (replacement, longest_run) = replacement_text_stats(text);
    if replacement == 0 {
        return false;
    }
    let visible = text.chars().filter(|ch| !ch.is_whitespace()).count();
    replacement * 2 >= visible || (longest_run >= 2 && !text.chars().any(char::is_alphabetic))
}

/// Leave out of `items` the text runs that could not be decoded (see
/// [`run_is_undecodable`]), so that a run in a font no reading decodes
/// costs its page that run rather than all of its text (markitai). Returns
/// what is kept, and each page's tally of what was extracted, left out and
/// kept (pages with text runs only).
pub(crate) fn drop_undecodable_runs(
    items: Vec<TextItem>,
) -> (Vec<TextItem>, BTreeMap<u32, PageTextTally>) {
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let mut tallies = BTreeMap::<u32, PageTextTally>::new();
    let mut items = items;
    items.retain(|item| {
        if !matches!(item.item_type, crate::types::ItemType::Text) {
            return true;
        }
        let tally = tallies.entry(item.page).or_default();
        let visible = count(item.text.chars().filter(|ch| !ch.is_whitespace()).count());
        tally.chars = tally.chars.saturating_add(visible);
        if run_is_undecodable(&item.text) {
            tally.dropped_runs = tally.dropped_runs.saturating_add(1);
            tally.dropped_chars = tally.dropped_chars.saturating_add(visible);
            return false;
        }
        let readable = count(item.text.chars().filter(|ch| ch.is_alphanumeric()).count());
        let replaced = count(item.text.matches('\u{FFFD}').count());
        tally.readable = tally.readable.saturating_add(readable);
        tally.replacement_chars = tally.replacement_chars.saturating_add(replaced);
        true
    });
    (items, tallies)
}

/// [`detect_encoding_issues`] without its first heuristic (markitai): for
/// Markdown built from runs whose replacement characters
/// [`analyze_text_quality`] has weighed already, page by page.
pub(crate) fn detect_encoding_issues_beyond_replacement(markdown: &str) -> bool {
    if has_dollar_as_space_pattern(markdown) {
        return true;
    }
    let mut stats = CipherGarbleStats::default();
    stats.add_text(markdown);
    stats.looks_garbled()
}

#[cfg(test)]
mod run_tests {
    use super::*;

    fn item(page: u32, text: &str) -> TextItem {
        TextItem {
            text: text.to_string(),
            x: 10.0,
            y: 700.0,
            width: 120.0,
            height: 10.0,
            font: "Test".to_string(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: 10.0,
            page,
            is_bold: false,
            is_italic: false,
            font_weight: None,
            bold_source: None,
            fixed_pitch: None,
            fill_color: None,
            stroke_color: None,
            render_mode: None,
            is_underline: false,
            is_strikeout: false,
            rotation: 0.0,
            advance_known: true,
            item_type: crate::types::ItemType::Text,
            mcid: None,
            baseline_shift: 0.0,
        }
    }

    #[test]
    fn runs_that_did_not_decode_are_told_apart_from_runs_with_a_gap() {
        // Replacement characters make up half or more of the run.
        assert!(run_is_undecodable("\u{FFFD}\u{FFFD}\u{FFFD}"));
        assert!(run_is_undecodable("a\u{FFFD}"));
        // A run of them and no letter at all.
        assert!(run_is_undecodable("12 \u{FFFD}\u{FFFD} 34 56 78"));
        // Private-use code points: a strong sign of a failed decoding.
        assert!(run_is_undecodable("\u{E001}\u{E002}\u{E003}"));
        // A gap in text that reads.
        assert!(!run_is_undecodable("吾\u{FFFD}輩は猫である"));
        assert!(!run_is_undecodable("Plain text"));
        assert!(!run_is_undecodable("   "));
    }

    #[test]
    fn span_checks_keep_leaders_and_still_detect_ascii_and_c1_garbling() {
        for leader in [".", "_", "·"] {
            assert!(!run_is_undecodable(&format!(
                "Part 4 {} 157",
                leader.repeat(60)
            )));
        }
        assert!(!is_garbage_text(&"!".repeat(49)));
        assert!(run_is_undecodable(&"!".repeat(50)));
        assert!(run_is_undecodable("a$bc$d$ef$g$h$i$j$k$l$m$n$o"));
        assert!(run_is_undecodable("word\u{80}\u{91}"));
        assert_eq!(replacement_text_stats("normal"), (0, 0));
        assert_eq!(replacement_text_stats("a�b��c"), (3, 2));
    }

    #[test]
    fn dropping_runs_tallies_each_page() {
        let (kept, tallies) = drop_undecodable_runs(vec![
            item(1, "Readable heading"),
            item(1, "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
            item(1, "吾\u{FFFD}輩"),
            item(2, "Another page"),
        ]);
        let texts: Vec<&str> = kept.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["Readable heading", "吾\u{FFFD}輩", "Another page"]);
        assert_eq!(
            tallies[&1],
            PageTextTally {
                chars: 22,
                dropped_runs: 1,
                dropped_chars: 4,
                readable: 17,
                replacement_chars: 1,
            }
        );
        // Little text left: the loss outweighs what was kept.
        assert!(tallies[&1].loss_dominates());
        assert_eq!(tallies[&2].dropped_runs, 0);
        assert!(!tallies[&2].loss_dominates());
        let ample = PageTextTally {
            chars: 100,
            dropped_runs: 1,
            dropped_chars: 20,
            readable: 80,
            replacement_chars: 0,
        };
        assert!(!ample.loss_dominates());
        assert!(PageTextTally {
            dropped_chars: 60,
            ..ample
        }
        .loss_dominates());
    }

    #[test]
    fn encoded_data_is_not_prose_but_does_not_mask_bad_text() {
        let line = "cBxG7vPQwrUThmZ2".repeat(4);
        let block = format!("Example:\n:{}", format!("{line}\n ").repeat(8));
        assert!(!detect_encoding_issues_beyond_replacement(&block));
        assert!(!analyze_text_quality(&vec![item(1, &line); 8]).has_encoding_issues);
        let bad_words = "cBxG7vPQwrUThmZ2 ".repeat(30);
        assert!(detect_encoding_issues_beyond_replacement(&format!(
            "{block}\n{bad_words}"
        )));
        assert!(
            analyze_text_quality(&[item(1, &block), item(1, "word\u{80}\u{91}")])
                .has_encoding_issues
        );
        assert!(detect_encoding_issues(&format!("{block}\n\u{FFFD}")));
    }

    #[test]
    fn markdown_checks_beyond_replacement_still_catch_other_garbling() {
        assert!(!detect_encoding_issues_beyond_replacement("吾\u{FFFD}輩"));
        assert!(detect_encoding_issues("吾\u{FFFD}輩"));
        let dollars = "Word$Word$Word$Word$Word$Word$Word$Word$Word$Word$Word$Word";
        assert!(detect_encoding_issues_beyond_replacement(dollars));
    }

    #[test]
    fn spaced_dot_leaders_and_serial_keys_stay_readable() {
        // Space-separated TOC dot leaders (`. . .`) must be discounted just
        // like contiguous `...` leaders.
        let spaced_toc = format!("Chapter 1 {} 12", ". ".repeat(45));
        assert!(!is_garbage_text(&spaced_toc));
        assert!(!run_is_undecodable(&spaced_toc));
        // Non-leader punctuation garbage still triggers.
        assert!(is_garbage_text(&"-!?,:;".repeat(15)));

        // Pages dominated by hyphenated uppercase product/serial keys (with
        // ASCII `-` or U+2011 non-breaking hyphen `‑`) or lowercase hex UUIDs
        // must not trip the natural-language substitution-cipher detector.
        let keys = [
            "M6TF9\u{2011}8XQ2M\u{2011}YQK9F\u{2011}7TBB2\u{2011}XGG88",
            "MRX3F\u{2011}47B9T\u{2011}2487J\u{2011}KWKMF\u{2011}RPWBY",
            "QC986\u{2011}27D34\u{2011}6M3TY\u{2011}JJXP9\u{2011}TBGMD",
            "CM3HY-26VYW-6JRYC-X66GX-JVY2D",
            "550e8400-e29b-41d4-a716-446655440000",
        ]
        .join("\n");
        let page_text = format!("## Product Keys\n\n{}", format!("{keys}\n").repeat(6));
        assert!(!detect_encoding_issues_beyond_replacement(&page_text));
        assert!(
            !analyze_text_quality(&[item(1, &page_text)]).has_encoding_issues
        );

        // Genuine substitution-cipher garbling (case-straddling shifted letters)
        // must still be detected.
        let garbled = "8VceZWZTReV xYzPqRsTuV wXyZaBcDeF mNoPqRsTuV ".repeat(12);
        assert!(detect_encoding_issues_beyond_replacement(&garbled));
    }
}
