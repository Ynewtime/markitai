//! English or Chinese wording for every line the CLI prints for a person:
//! `--help` and usage errors, the commands' terminal output and the
//! diagnostics on stderr (see `reasons` for the ones built without a language).
//!
//! A nonempty `MARKITAI_LANG` decides on its own; otherwise the first of
//! `LC_ALL`, `LC_MESSAGES` and `LANG` that is set to something other than a
//! language-neutral locale (`C`, `POSIX`, or bare `UTF-8`) decides, in the
//! order POSIX gives them (the reference reads `LANG` before `LC_ALL`, so a
//! user who exports `LC_ALL` got English). A value that starts with `zh` in
//! any case selects Chinese; every other value selects English. With no
//! language environment setting, Windows uses its display language, then its
//! user locale; macOS uses its preferred languages list (`AppleLanguages`);
//! other systems use English. Variables come from the process first
//! and then from the same `.env` files that configuration selection reads.
//!
//! Chinese chosen by the locale or the system falls back to English where the
//! output cannot draw it: on Unix a locale with another character set than
//! UTF-8 (`zh_CN.GBK`; a GBK terminal would print mojibake), on Windows the
//! legacy console with a code page that is neither CJK nor UTF-8 (pipes and
//! files there are UTF-8). `MARKITAI_LANG=zh` is taken as asked.
//!
//! Only sentences meant for a person change. JSON, values shared with JSON
//! (check names, messages and hints), data on standard output, the file log
//! and exit codes stay as they are in every language.
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lang {
    En,
    Zh,
}

/// The language for this process, resolved once on first use.
pub(crate) fn lang() -> Lang {
    // Unit tests read English whatever the machine's language (a Chinese
    // Windows would otherwise pick Chinese); a test of the Chinese wording
    // passes `Lang::Zh` to the code it checks.
    if cfg!(test) {
        return Lang::En;
    }
    static LANG: OnceLock<Lang> = OnceLock::new();
    *LANG.get_or_init(|| {
        let fallback = system_locale();
        let vars = markitai_core::config::environment();
        match detect_with_locale(&vars, fallback.as_deref()) {
            Lang::Zh if !explicit(&vars) && !crate::term::cjk_capable() => Lang::En,
            lang => lang,
        }
    })
}

/// Whether `MARKITAI_LANG` chose the language.
fn explicit(vars: &HashMap<String, String>) -> bool {
    vars.get("MARKITAI_LANG")
        .is_some_and(|value| !value.is_empty())
}

#[cfg(windows)]
fn system_locale() -> Option<String> {
    use windows_sys::Win32::Globalization::{GetUserDefaultLocaleName, GetUserDefaultUILanguage};
    // UI language wins over the region format. LANGID's low 10 bits name the
    // language; all Chinese regions/scripts share LANG_CHINESE (0x04).
    if let Some(language) = ui_language(unsafe { GetUserDefaultUILanguage() }) {
        return Some(language.to_owned());
    }
    // LOCALE_NAME_MAX_LENGTH in the Windows SDK is 85 UTF-16 code units.
    let mut locale = [0u16; 85];
    let written = unsafe { GetUserDefaultLocaleName(locale.as_mut_ptr(), locale.len() as i32) };
    (written > 1)
        .then(|| String::from_utf16(&locale[..written as usize - 1]).ok())
        .flatten()
}

#[cfg(target_os = "macos")]
fn system_locale() -> Option<String> {
    use std::ffi::{CStr, c_char, c_void};

    type CFArrayRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CFIndex = isize;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFLocaleCopyPreferredLanguages() -> CFArrayRef;
        fn CFArrayGetCount(array: CFArrayRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(array: CFArrayRef, idx: CFIndex) -> CFTypeRef;
        fn CFStringGetCString(
            string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> u8;
        fn CFRelease(cf: CFTypeRef);
    }

    // SAFETY: `CFLocaleCopyPreferredLanguages` returns an owned CFArray of
    // CFString BCP-47 language tags (or null). `CFArrayGetValueAtIndex` returns
    // a borrowed element valid while `languages` is alive, and `languages` is
    // unconditionally released before returning.
    unsafe {
        let languages = CFLocaleCopyPreferredLanguages();
        if languages.is_null() {
            return None;
        }
        let result = if CFArrayGetCount(languages) > 0 {
            let first = CFArrayGetValueAtIndex(languages, 0);
            if first.is_null() {
                None
            } else {
                let mut buffer = [0 as c_char; 128];
                if CFStringGetCString(
                    first,
                    buffer.as_mut_ptr(),
                    buffer.len() as CFIndex,
                    K_CF_STRING_ENCODING_UTF8,
                ) != 0
                {
                    CStr::from_ptr(buffer.as_ptr())
                        .to_str()
                        .ok()
                        .filter(|value| !value.is_empty())
                        .map(str::to_owned)
                } else {
                    None
                }
            }
        } else {
            None
        };
        CFRelease(languages);
        result
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
fn system_locale() -> Option<String> {
    None
}

#[cfg(any(windows, test))]
fn ui_language(language: u16) -> Option<&'static str> {
    (language != 0).then_some(if language & 0x03ff == 0x04 {
        "zh"
    } else {
        "en"
    })
}

fn detect_with_locale(vars: &HashMap<String, String>, fallback: Option<&str>) -> Lang {
    let chosen = ["MARKITAI_LANG", "LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .find_map(|name| {
            vars.get(name).filter(|value| {
                // The C locale names no language; it never hides a later choice.
                !value.is_empty() && (name == "MARKITAI_LANG" || !is_c_locale(value))
            })
        });
    match chosen
        .map(String::as_str)
        .or(fallback)
        .and_then(|value| value.get(..2))
    {
        Some(prefix) if prefix.eq_ignore_ascii_case("zh") => Lang::Zh,
        _ => Lang::En,
    }
}

/// `C`, `POSIX`, their encoding variants such as `C.UTF-8`, and bare `UTF-8`
/// (which macOS terminals often set without a language prefix).
fn is_c_locale(value: &str) -> bool {
    value == "C"
        || value == "POSIX"
        || value.starts_with("C.")
        || value.starts_with("POSIX.")
        || value.eq_ignore_ascii_case("UTF-8")
        || value.eq_ignore_ascii_case("UTF8")
}

/// Formats the English or the Chinese literal for the active language, or for
/// an explicit one with `text!(lang => …)`. Both literals capture the caller's
/// variables, e.g. `text!("{n} ok", "{n} 项正常")`.
macro_rules! text {
    ($lang:expr => $en:literal, $zh:literal $(,)?) => {
        match $lang {
            $crate::app::i18n::Lang::En => format!($en),
            $crate::app::i18n::Lang::Zh => format!($zh),
        }
    };
    ($en:literal, $zh:literal $(,)?) => {
        text!($crate::app::i18n::lang() => $en, $zh)
    };
}

// Also nameable by path (`crate::app::i18n::text`) for modules outside `app`.
pub(crate) use text;

#[cfg(test)]
mod tests {
    use super::*;

    fn detected(pairs: &[(&str, &str)]) -> Lang {
        detect_with_locale(
            &pairs
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
            None,
        )
    }

    #[test]
    fn windows_display_language_is_a_fallback_after_environment_choices() {
        let vars = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        assert_eq!(detect_with_locale(&vars(&[]), Some("zh-Hans-CN")), Lang::Zh);
        assert_eq!(
            detect_with_locale(&vars(&[("LANG", "C.UTF-8")]), Some("zh-TW")),
            Lang::Zh
        );
        assert_eq!(
            detect_with_locale(&vars(&[("LANG", "UTF-8")]), Some("zh-Hans-CN")),
            Lang::Zh
        );
        assert_eq!(
            detect_with_locale(&vars(&[("LC_ALL", "utf8")]), Some("zh-Hans-CN")),
            Lang::Zh
        );
        assert_eq!(
            detect_with_locale(&vars(&[("MARKITAI_LANG", "en")]), Some("zh-CN")),
            Lang::En
        );
        assert_eq!(
            detect_with_locale(&vars(&[("LC_ALL", "en_US.UTF-8")]), Some("zh-CN")),
            Lang::En
        );
        assert_eq!(
            detect_with_locale(&vars(&[("LANG", "zh_CN.UTF-8")]), Some("en-US")),
            Lang::Zh
        );
        assert_eq!(detect_with_locale(&vars(&[]), None), Lang::En);
        for language in [0x0404, 0x0804, 0x0c04, 0x1004, 0x1404] {
            assert_eq!(ui_language(language), Some("zh"));
        }
        assert_eq!(ui_language(0x0409), Some("en"));
        assert_eq!(ui_language(0), None);
    }

    #[test]
    fn markitai_lang_then_the_locale_variables_choose_chinese_by_prefix() {
        assert_eq!(detected(&[]), Lang::En);
        assert_eq!(detected(&[("MARKITAI_LANG", "zh")]), Lang::Zh);
        assert_eq!(detected(&[("MARKITAI_LANG", "ZH_cn")]), Lang::Zh);
        assert_eq!(detected(&[("LANG", "zh_CN.UTF-8")]), Lang::Zh);
        assert_eq!(detected(&[("LC_ALL", "zh_TW.UTF-8")]), Lang::Zh);
        assert_eq!(detected(&[("LANG", "en_US.UTF-8")]), Lang::En);
        // A nonempty MARKITAI_LANG wins even when it names another language.
        assert_eq!(
            detected(&[("MARKITAI_LANG", "en"), ("LANG", "zh_CN.UTF-8")]),
            Lang::En
        );
        assert_eq!(
            detected(&[("MARKITAI_LANG", "fr"), ("LANG", "zh_CN.UTF-8")]),
            Lang::En
        );
        // An empty value is skipped.
        assert_eq!(
            detected(&[("MARKITAI_LANG", ""), ("LANG", "zh_CN.UTF-8")]),
            Lang::Zh
        );
        // LC_ALL, then LC_MESSAGES, then LANG, as POSIX orders them.
        assert_eq!(
            detected(&[("LANG", "en_US.UTF-8"), ("LC_ALL", "zh_CN.UTF-8")]),
            Lang::Zh
        );
        assert_eq!(
            detected(&[("LC_ALL", "en_US.UTF-8"), ("LANG", "zh_CN.UTF-8")]),
            Lang::En
        );
        assert_eq!(
            detected(&[("LC_MESSAGES", "zh_CN.UTF-8"), ("LANG", "en_US.UTF-8")]),
            Lang::Zh
        );
        assert_eq!(
            detected(&[("LC_ALL", "zh_CN.UTF-8"), ("LC_MESSAGES", "en_US.UTF-8")]),
            Lang::Zh
        );
        assert_eq!(
            detected(&[("LANG", ""), ("LC_ALL", "zh_CN.UTF-8")]),
            Lang::Zh
        );
        // The C locale names no language and does not hide a later one.
        for c in ["C", "POSIX", "C.UTF-8"] {
            assert_eq!(
                detected(&[("LC_ALL", c), ("LANG", "zh_CN.UTF-8")]),
                Lang::Zh,
                "{c}"
            );
            assert_eq!(
                detected(&[("LC_ALL", "zh_CN.UTF-8"), ("LANG", c)]),
                Lang::Zh
            );
            assert_eq!(detected(&[("LANG", c)]), Lang::En);
        }
        // MARKITAI_LANG is taken as written, even when it is `C`.
        assert_eq!(
            detected(&[("MARKITAI_LANG", "C"), ("LANG", "zh_CN.UTF-8")]),
            Lang::En
        );
        // Only a leading zh counts; nothing is trimmed.
        assert_eq!(detected(&[("MARKITAI_LANG", " zh")]), Lang::En);
        assert_eq!(detected(&[("MARKITAI_LANG", "z")]), Lang::En);
        assert_eq!(detected(&[("MARKITAI_LANG", "中文")]), Lang::En);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_preferred_language_returns_nonempty_bcp47_tag() {
        let locale = system_locale().expect("macOS always reports at least one preferred language");
        assert!(
            locale.len() >= 2 && locale.is_ascii(),
            "unexpected macOS preferred language tag: {locale:?}"
        );
    }
}
