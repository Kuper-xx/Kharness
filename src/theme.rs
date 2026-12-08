use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Available color themes for the inline REPL and status output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeId {
    #[default]
    Violet,
    Cyan,
    Emerald,
    Amber,
    Rose,
    Mono,
}

impl ThemeId {
    pub const ALL: &'static [ThemeId] = &[
        ThemeId::Violet,
        ThemeId::Cyan,
        ThemeId::Emerald,
        ThemeId::Amber,
        ThemeId::Rose,
        ThemeId::Mono,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Violet => "violet",
            Self::Cyan => "cyan",
            Self::Emerald => "emerald",
            Self::Amber => "amber",
            Self::Rose => "rose",
            Self::Mono => "mono",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Violet => "Deep lavender borders and bright violet accents (default)",
            Self::Cyan => "Classic terminal cyan borders and sky highlights",
            Self::Emerald => "Mint-emerald frames and soft sage accents",
            Self::Amber => "Warm gold borders and honey-amber highlights",
            Self::Rose => "Coral-rose frames and soft magenta accents",
            Self::Mono => "Minimal monochrome grayscale framing",
        }
    }

    pub fn palette(self) -> ThemePalette {
        match self {
            Self::Violet => ThemePalette {
                border: "\x1b[38;5;141m",
                accent: "\x1b[1;38;5;177m",
                accent_plain: "\x1b[38;5;183m",
                muted: "\x1b[38;5;245m",
                selected: "\x1b[48;5;54;38;5;255m",
                ok: "\x1b[38;5;114m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
            Self::Cyan => ThemePalette {
                border: "\x1b[38;5;45m",
                accent: "\x1b[1;38;5;87m",
                accent_plain: "\x1b[38;5;117m",
                muted: "\x1b[38;5;245m",
                selected: "\x1b[48;5;23;38;5;255m",
                ok: "\x1b[38;5;114m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
            Self::Emerald => ThemePalette {
                border: "\x1b[38;5;78m",
                accent: "\x1b[1;38;5;121m",
                accent_plain: "\x1b[38;5;115m",
                muted: "\x1b[38;5;245m",
                selected: "\x1b[48;5;22;38;5;255m",
                ok: "\x1b[38;5;120m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
            Self::Amber => ThemePalette {
                border: "\x1b[38;5;214m",
                accent: "\x1b[1;38;5;222m",
                accent_plain: "\x1b[38;5;221m",
                muted: "\x1b[38;5;245m",
                selected: "\x1b[48;5;94;38;5;255m",
                ok: "\x1b[38;5;114m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
            Self::Rose => ThemePalette {
                border: "\x1b[38;5;211m",
                accent: "\x1b[1;38;5;218m",
                accent_plain: "\x1b[38;5;217m",
                muted: "\x1b[38;5;245m",
                selected: "\x1b[48;5;89;38;5;255m",
                ok: "\x1b[38;5;114m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
            Self::Mono => ThemePalette {
                border: "\x1b[38;5;250m",
                accent: "\x1b[1;38;5;255m",
                accent_plain: "\x1b[38;5;252m",
                muted: "\x1b[38;5;244m",
                selected: "\x1b[48;5;238;38;5;255m",
                ok: "\x1b[38;5;252m",
                error: "\x1b[38;5;203m",
                reset: "\x1b[0m",
            },
        }
    }
}

impl fmt::Display for ThemeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for ThemeId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "violet" => Ok(Self::Violet),
            "cyan" => Ok(Self::Cyan),
            "emerald" => Ok(Self::Emerald),
            "amber" => Ok(Self::Amber),
            "rose" => Ok(Self::Rose),
            "mono" => Ok(Self::Mono),
            other => Err(format!(
                "expected one of `violet`, `cyan`, `emerald`, `amber`, `rose`, `mono`, got `{other}`"
            )),
        }
    }
}

/// 256-color ANSI SGR palette for a theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub border: &'static str,
    pub accent: &'static str,
    pub accent_plain: &'static str,
    pub muted: &'static str,
    pub selected: &'static str,
    pub ok: &'static str,
    pub error: &'static str,
    pub reset: &'static str,
}

/// Renders a live preview card for `theme` fit to `width` columns.
pub fn render_theme_preview_lines(theme: ThemeId, width: usize, ansi: bool) -> Vec<String> {
    let box_width = width.clamp(28, 72);
    let inner = box_width.saturating_sub(4);

    let title = format!("preview · {}", theme.label());
    let title_fitted = fit_chars(&title, inner.saturating_sub(2));
    let top_dashes = inner.saturating_sub(title_fitted.chars().count() + 1);

    let sample_prompt_raw = "> Explain src/main.rs";
    let sample_prompt = fit_chars(sample_prompt_raw, inner);
    let prompt_pad = inner.saturating_sub(sample_prompt.chars().count());

    let sample_tool = fit_chars("[tool] git_status · ok", inner);
    let tool_pad = inner.saturating_sub(sample_tool.chars().count());

    let sample_footer = fit_chars("0.8s · in 1.2k · out 48", inner);
    let footer_pad = inner.saturating_sub(sample_footer.chars().count());

    if !ansi {
        return vec![
            format!("╭─ {title_fitted} {}╮", "─".repeat(top_dashes)),
            format!("│ {sample_prompt}{} │", " ".repeat(prompt_pad)),
            format!("│ {sample_tool}{} │", " ".repeat(tool_pad)),
            format!("│ {sample_footer}{} │", " ".repeat(footer_pad)),
            format!("╰{}╯", "─".repeat(inner + 2)),
        ];
    }

    let p = theme.palette();
    let prompt_after_prefix = sample_prompt
        .strip_prefix("> ")
        .unwrap_or(sample_prompt.as_str());
    let prompt_line = if sample_prompt.starts_with("> ") {
        format!(
            "{b}│{r} {a}> {r}{prompt_after_prefix}{}{b} │{r}",
            " ".repeat(prompt_pad),
            b = p.border,
            a = p.accent,
            r = p.reset,
        )
    } else {
        format!(
            "{b}│{r} {sample_prompt}{}{b} │{r}",
            " ".repeat(prompt_pad),
            b = p.border,
            r = p.reset,
        )
    };

    vec![
        format!(
            "{b}╭─ {a}{title_fitted}{r}{b} {}╮{r}",
            "─".repeat(top_dashes),
            b = p.border,
            a = p.accent,
            r = p.reset,
        ),
        prompt_line,
        format!(
            "{b}│{r} {ok}{sample_tool}{r}{}{b} │{r}",
            " ".repeat(tool_pad),
            b = p.border,
            ok = p.ok,
            r = p.reset,
        ),
        format!(
            "{b}│{r} {m}{sample_footer}{r}{}{b} │{r}",
            " ".repeat(footer_pad),
            b = p.border,
            m = p.muted,
            r = p.reset,
        ),
        format!("{b}╰{}╯{r}", "─".repeat(inner + 2), b = p.border, r = p.reset),
    ]
}

fn fit_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_theme_is_violet_and_roundtrips_all_variants() {
        assert_eq!(ThemeId::default(), ThemeId::Violet);
        for &theme in ThemeId::ALL {
            let parsed = theme.to_string().parse::<ThemeId>().expect("parse theme");
            assert_eq!(parsed, theme);
        }
        assert!("neon-pink".parse::<ThemeId>().is_err());
    }

    #[test]
    fn preview_lines_have_equal_plain_width_and_handle_narrow_terminals() {
        for width in [12, 28, 60, 100] {
            let lines = render_theme_preview_lines(ThemeId::Violet, width, false);
            assert_eq!(lines.len(), 5);
            let expected = lines[0].chars().count();
            for line in &lines {
                assert_eq!(line.chars().count(), expected);
            }
        }
    }
}
