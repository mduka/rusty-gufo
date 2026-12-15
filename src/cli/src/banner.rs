//! The two-line startup banner of interactive commands
//! (`src/cli/banner.cpp`).

use std::io::{IsTerminal, Write};

/// Whether `codeset` names UTF-8 (`CodesetIsUtf8`): glibc folds the
/// codeset's case and skips punctuation.
fn codeset_is_utf8(codeset: &str) -> bool {
    let mut expected = &b"utf8"[..];
    for byte in codeset.bytes().filter(u8::is_ascii_alphanumeric) {
        match expected.split_first() {
            Some((&first, rest)) if byte.to_ascii_lowercase() == first => expected = rest,
            _ => return false,
        }
    }
    expected.is_empty()
}

/// Whether a locale name advertises UTF-8: its codeset field, between `.`
/// and the optional `@modifier`, is what the C library resolves, and a name
/// without one advertises no codeset.
fn advertises_utf8(locale: &str) -> bool {
    let Some((_, codeset)) = locale.split_once('.') else {
        return false;
    };
    codeset_is_utf8(codeset.split_once('@').map_or(codeset, |(codeset, _)| codeset))
}

/// Whether the environment advertises a UTF-8 locale, so the banner can use
/// the rounded eyes and the middle dot without risking mojibake.
fn supports_unicode() -> bool {
    ["LC_ALL", "LC_CTYPE", "LANG"]
        .iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|value| !value.is_empty())
        .is_some_and(|locale| advertises_utf8(&locale))
}

/// `--json` keeps structured output machine-readable, and help pages read
/// better without the banner above them.
fn suppresses_banner(options: &[String]) -> bool {
    options.iter().any(|option| matches!(option.as_str(), "--json" | "--help" | "-h"))
}

/// Writes the banner to stderr when it is a terminal and `options` do not
/// ask for machine-readable output (`PrintStartupBanner`).
pub fn print_startup_banner(version: &str, options: &[String]) {
    if !std::io::stderr().is_terminal() || suppresses_banner(options) {
        return;
    }
    let color = std::env::var_os("NO_COLOR").is_none();
    let unicode = supports_unicode();
    let eyes = if unicode { "(◉,◉)" } else { "(o,o)" };
    let separator = if unicode { " · " } else { " - " };
    // The owl's eyes in orange.
    let (tint, bold, reset) =
        if color { ("\x1b[38;2;232;140;42m", "\x1b[1m", "\x1b[0m") } else { ("", "", "") };
    // No device query here: serve prints this before it exports
    // GPU_MAX_HW_QUEUES, which HIP reads once when it starts.
    let _ = write!(
        std::io::stderr().lock(),
        "  {tint},___,{reset}   {bold}gufo{reset} {version}\n  {tint}{eyes}{reset}   Fast LLM & \
         DiT inference{separator}RDNA 3.5\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The UTF-8 spellings glibc accepts select the Unicode banner, and
    /// other codesets, or none, the ASCII one (Gufo #1753,
    /// `banner_locale_test.py`).
    #[test]
    fn utf8_codeset_spellings() {
        for locale in ["C.UTF-8", "C.utf8", "C.UTF8", "C.utf-8", "en_US.UTF-8@euro", "de_DE.utf_8"]
        {
            assert!(advertises_utf8(locale), "{locale}");
        }
        for locale in ["C", "C.UTF8-QQ", "UTF-8", "POSIX", "en_US.ISO-8859-1", "C.utf", "C.@utf8"] {
            assert!(!advertises_utf8(locale), "{locale}");
        }
    }
}
