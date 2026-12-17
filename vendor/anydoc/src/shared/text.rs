//! Shared text normalization.

/// Drop control characters and layout-only invisibles, convert NBSP to a
/// regular space, strip soft hyphens. Line breaks become single spaces; a
/// CRLF pair is one break. U+200C (ZWNJ) and U+200D (ZWJ) are **preserved**:
/// they carry meaning in Arabic/Indic shaping and emoji sequences.
pub fn clean_text(text: &str) -> String {
    clean_with_break(text, ' ')
}

// markitai: normalize CR/LF pairs and layout controls in a single pass.
fn clean_with_break(text: &str, line_break: char) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{a0}' => out.push(' '),
            '\u{ad}' | '\u{200b}' | '\u{feff}' => {}
            '\t' => out.push('\t'),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push(line_break);
            }
            '\n' => out.push(line_break),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// markitai: [`clean_text`] for a spreadsheet cell, whose line breaks (Alt+Enter
/// in Excel) are content: each break, a CRLF pair included, stays one `\n`.
pub fn clean_cell_text(text: &str) -> String {
    clean_with_break(text, '\n')
}

/// Collapse whitespace runs to single spaces.
pub fn collapse_ws(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{clean_cell_text, clean_text};

    #[test]
    fn cell_breaks_include_empty_lines_and_keep_joiners() {
        let s = "a\r\nb\r\rc\n\n\u{200d}\u{ad}d";
        assert_eq!(clean_text(s), "a b  c  \u{200d}d");
        assert_eq!(clean_cell_text(s), "a\nb\n\nc\n\n\u{200d}d");
    }

    #[test]
    fn join_controls_preserved() {
        assert_eq!(clean_text("می\u{200c}خواهم"), "می\u{200c}خواهم");
        assert_eq!(clean_text("👨\u{200d}👩\u{200d}👧"), "👨\u{200d}👩\u{200d}👧");
    }

    #[test]
    fn layout_invisibles_stripped() {
        assert_eq!(clean_text("a\u{ad}b\u{200b}c\u{feff}d\u{a0}e"), "abcd e");
    }
}
