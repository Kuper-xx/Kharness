use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use crossterm::cursor::{MoveRight, MoveUp};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{self, Clear, ClearType};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::agent::{AgentBudgetConfig, AgentSession};
use crate::config::{self, ProviderKind, ResolvedConfig, SandboxMode};
use crate::provider::codex_app::{
    ApprovalPolicy, CodexAppClient, ThreadOptions, TurnOutcome, TurnRunOptions,
};
use crate::provider::{self, ChatProvider, ProviderEvent, ToolCallStatus, Usage};
use crate::session::{self, Role, Session};
use crate::theme::{self, ThemeId, ThemePalette};
use crate::tools::{ToolContext, ToolRegistry};

const MAX_TOOL_PREVIEW_CHARS: usize = 100;
const AUTO_COMPACT_KEEP_RECENT: usize = 4;
const MAX_HISTORY_ENTRIES: usize = 500;
const MAX_SLASH_POPUP_ITEMS: usize = 8;

static VT_OUT_SUPPORTED: AtomicBool = AtomicBool::new(cfg!(not(windows)));
static VT_ERR_SUPPORTED: AtomicBool = AtomicBool::new(cfg!(not(windows)));

#[cfg(windows)]
mod win_console {
    use std::ffi::c_void;

    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    const CP_UTF8: u32 = 65001;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(nStdHandle: u32) -> *mut c_void;
        fn GetConsoleMode(hConsoleHandle: *mut c_void, lpMode: *mut u32) -> i32;
        fn SetConsoleMode(hConsoleHandle: *mut c_void, dwMode: u32) -> i32;
        fn SetConsoleOutputCP(wCodePageID: u32) -> i32;
        fn SetConsoleCP(wCodePageID: u32) -> i32;
    }

    fn enable_vt(std_handle_id: u32) -> bool {
        unsafe {
            let handle = GetStdHandle(std_handle_id);
            let invalid = (-1isize) as *mut c_void;
            if handle.is_null() || handle == invalid {
                return false;
            }
            let mut mode: u32 = 0;
            if GetConsoleMode(handle, &mut mode) == 0 {
                return false;
            }
            if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
                return true;
            }
            SetConsoleMode(
                handle,
                mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING,
            ) != 0
        }
    }

    pub fn init_console() -> (bool, bool) {
        unsafe {
            let _ = SetConsoleOutputCP(CP_UTF8);
            let _ = SetConsoleCP(CP_UTF8);
        }
        (enable_vt(STD_OUTPUT_HANDLE), enable_vt(STD_ERROR_HANDLE))
    }
}

#[cfg(not(windows))]
mod win_console {
    pub fn init_console() -> (bool, bool) {
        (true, true)
    }
}

/// Initializes UTF-8 and Virtual Terminal ANSI processing on the host console.
pub fn init_terminal() -> (bool, bool) {
    let (vt_out, vt_err) = win_console::init_console();
    VT_OUT_SUPPORTED.store(vt_out, Ordering::Relaxed);
    VT_ERR_SUPPORTED.store(vt_err, Ordering::Relaxed);
    (vt_out, vt_err)
}

/// Returns true when ANSI color output is appropriate for stdout/stderr.
pub fn use_ansi_out() -> bool {
    use_ansi(io::stdout().is_terminal()) && VT_OUT_SUPPORTED.load(Ordering::Relaxed)
}

pub fn use_ansi_err() -> bool {
    use_ansi(io::stderr().is_terminal()) && VT_ERR_SUPPORTED.load(Ordering::Relaxed)
}

/// Returns true when ANSI color output is appropriate for the given stream.
pub fn use_ansi(is_tty: bool) -> bool {
    is_tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

/// Reads stdin completely when it is piped/redirected; returns `None` on interactive TTYs or empty input.
pub fn read_piped_stdin() -> io::Result<Option<String>> {
    let stdin = io::stdin();
    if stdin.is_terminal() {
        return Ok(None);
    }

    let mut buf = String::new();
    stdin.lock().read_to_string(&mut buf)?;
    if buf.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(buf))
    }
}

/// Output formatting modes supported by `kharness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Stream,
    Buffered,
    JsonStream,
    JsonSummary,
}

impl OutputMode {
    pub fn from_flags(json: bool, stream: bool) -> Self {
        match (json, stream) {
            (false, true) => Self::Stream,
            (false, false) => Self::Buffered,
            (true, true) => Self::JsonStream,
            (true, false) => Self::JsonSummary,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct RecordedToolCall {
    id: String,
    name: String,
    arguments: String,
    status: ToolCallStatus,
    exit_code: Option<i32>,
}

#[derive(Debug, Serialize)]
struct JsonTurnSummary {
    schema_version: u32,
    session_id: Option<String>,
    text: String,
    tool_calls: Vec<RecordedToolCall>,
    usage: Option<Usage>,
    error: Option<String>,
}

/// Renders normalized `ProviderEvent`s to `stdout` / `stderr` according to `OutputMode`.
pub struct UiRenderer<WOut: Write, WErr: Write> {
    mode: OutputMode,
    out: WOut,
    err: WErr,
    ansi_err: bool,
    palette: ThemePalette,
    thinking_shown: bool,
    session_id: Option<String>,
    text_buf: String,
    wrote_stream_text: bool,
    last_ended_newline: bool,
    tool_calls: Vec<RecordedToolCall>,
    usage: Option<Usage>,
    error: Option<String>,
    had_error: bool,
    finished: bool,
}

impl UiRenderer<io::Stdout, io::Stderr> {
    pub fn stdio(mode: OutputMode) -> Self {
        Self::stdio_with_theme(mode, ThemeId::default())
    }

    pub fn stdio_with_theme(mode: OutputMode, theme: ThemeId) -> Self {
        init_terminal();
        let ansi_err = use_ansi_err();
        Self::with_writers(mode, io::stdout(), io::stderr(), ansi_err).with_palette(theme.palette())
    }
}

impl<WOut: Write, WErr: Write> UiRenderer<WOut, WErr> {
    pub fn with_writers(mode: OutputMode, out: WOut, err: WErr, ansi_err: bool) -> Self {
        Self {
            mode,
            out,
            err,
            ansi_err,
            palette: ThemeId::default().palette(),
            thinking_shown: false,
            session_id: None,
            text_buf: String::new(),
            wrote_stream_text: false,
            last_ended_newline: false,
            tool_calls: Vec::new(),
            usage: None,
            error: None,
            had_error: false,
            finished: false,
        }
    }

    pub fn with_palette(mut self, palette: ThemePalette) -> Self {
        self.palette = palette;
        self
    }

    /// Shows a single-line `… thinking` indicator on stderr until the first output arrives.
    pub fn show_thinking(&mut self) -> io::Result<()> {
        if self.mode == OutputMode::Stream && !self.thinking_shown {
            if self.ansi_err {
                write!(
                    self.err,
                    "{}… thinking{}",
                    self.palette.muted, self.palette.reset
                )?;
            } else {
                write!(self.err, "... thinking")?;
            }
            self.err.flush()?;
            self.thinking_shown = true;
        }
        Ok(())
    }

    fn clear_thinking(&mut self) -> io::Result<()> {
        if self.thinking_shown {
            if self.ansi_err {
                write!(self.err, "\r\x1b[2K")?;
            } else {
                writeln!(self.err)?;
            }
            self.err.flush()?;
            self.thinking_shown = false;
        }
        Ok(())
    }

    pub fn had_error(&self) -> bool {
        self.had_error
    }

    pub fn handle_event(&mut self, event: ProviderEvent) -> io::Result<()> {
        match &event {
            ProviderEvent::SessionStarted { session_id } => {
                self.session_id = Some(session_id.clone());
            }
            ProviderEvent::TextDelta { text } => match self.mode {
                OutputMode::Stream => {
                    if !text.is_empty() {
                        self.clear_thinking()?;
                        self.out.write_all(text.as_bytes())?;
                        self.out.flush()?;
                        self.wrote_stream_text = true;
                        self.last_ended_newline = text.ends_with('\n');
                    }
                }
                OutputMode::Buffered | OutputMode::JsonSummary => {
                    self.text_buf.push_str(text);
                }
                OutputMode::JsonStream => {}
            },
            ProviderEvent::ToolCallDelta {
                id,
                name,
                arguments_delta,
                status,
                exit_code,
            } => {
                self.record_tool_call(id, name, arguments_delta, *status, *exit_code);
                if matches!(self.mode, OutputMode::Stream | OutputMode::Buffered) {
                    self.clear_thinking()?;
                    self.render_tool_status(name, arguments_delta, *status, *exit_code)?;
                }
            }
            ProviderEvent::Usage(usage) => {
                self.usage = Some(usage.clone());
            }
            ProviderEvent::Done => {}
            ProviderEvent::Error { message } => {
                self.had_error = true;
                self.error = Some(message.clone());
                if matches!(self.mode, OutputMode::Stream | OutputMode::Buffered) {
                    self.clear_thinking()?;
                    if self.ansi_err {
                        writeln!(
                            self.err,
                            "{}error:{} {message}",
                            self.palette.error, self.palette.reset
                        )?;
                    } else {
                        writeln!(self.err, "error: {message}")?;
                    }
                    self.err.flush()?;
                }
            }
        }

        if self.mode == OutputMode::JsonStream {
            serde_json::to_writer(&mut self.out, &event).map_err(io::Error::other)?;
            self.out.write_all(b"\n")?;
            self.out.flush()?;
        }

        Ok(())
    }

    pub fn finish(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.clear_thinking()?;

        match self.mode {
            OutputMode::Stream => {
                if self.wrote_stream_text && !self.last_ended_newline {
                    self.out.write_all(b"\n")?;
                }
                self.out.flush()?;
            }
            OutputMode::Buffered => {
                if !self.text_buf.is_empty() {
                    self.out.write_all(self.text_buf.as_bytes())?;
                    if !self.text_buf.ends_with('\n') {
                        self.out.write_all(b"\n")?;
                    }
                }
                self.out.flush()?;
            }
            OutputMode::JsonStream => {
                self.out.flush()?;
            }
            OutputMode::JsonSummary => {
                let summary = JsonTurnSummary {
                    schema_version: 1,
                    session_id: self.session_id.take(),
                    text: std::mem::take(&mut self.text_buf),
                    tool_calls: std::mem::take(&mut self.tool_calls),
                    usage: self.usage.take(),
                    error: self.error.take(),
                };
                serde_json::to_writer(&mut self.out, &summary).map_err(io::Error::other)?;
                self.out.write_all(b"\n")?;
                self.out.flush()?;
            }
        }

        Ok(())
    }

    fn record_tool_call(
        &mut self,
        id: &str,
        name: &str,
        arguments_delta: &str,
        status: ToolCallStatus,
        exit_code: Option<i32>,
    ) {
        if let Some(existing) = self.tool_calls.iter_mut().find(|tc| tc.id == id) {
            if !arguments_delta.is_empty() && existing.arguments.is_empty() {
                existing.arguments = arguments_delta.to_string();
            }
            existing.status = status;
            if exit_code.is_some() {
                existing.exit_code = exit_code;
            }
        } else {
            self.tool_calls.push(RecordedToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments: arguments_delta.to_string(),
                status,
                exit_code,
            });
        }
    }

    fn render_tool_status(
        &mut self,
        name: &str,
        arguments_delta: &str,
        status: ToolCallStatus,
        exit_code: Option<i32>,
    ) -> io::Result<()> {
        let line = match status {
            ToolCallStatus::Started => {
                let preview = truncate_preview(arguments_delta, MAX_TOOL_PREVIEW_CHARS);
                if preview.is_empty() {
                    format!("[tool] {name}")
                } else {
                    format!("[tool] {name}: {preview}")
                }
            }
            ToolCallStatus::Failed => match exit_code {
                Some(code) => format!("[tool] {name} failed (exit {code})"),
                None => format!("[tool] {name} failed"),
            },
            ToolCallStatus::InProgress | ToolCallStatus::Completed => return Ok(()),
        };

        if self.ansi_err {
            writeln!(
                self.err,
                "{}{line}{}",
                self.palette.muted, self.palette.reset
            )?;
        } else {
            writeln!(self.err, "{line}")?;
        }
        self.err.flush()
    }
}

/// Interactive slash commands parsed at the REPL prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Budget(Option<String>),
    Themes(Option<String>),
    Profile(Option<String>),
    Model(Option<String>),
    Sandbox(Option<String>),
    Tools,
    Run(Option<String>),
    Clear,
    Compact,
    Stats,
    Exit,
    Unknown(String),
}

impl SlashCommand {
    pub fn parse(input: &str) -> Option<Self> {
        let trimmed = input.trim();
        if !trimmed.starts_with('/') {
            return None;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let arg = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        Some(match cmd {
            "/help" => Self::Help,
            "/budget" => Self::Budget(arg),
            "/themes" | "/theme" => Self::Themes(arg),
            "/profile" => Self::Profile(arg),
            "/model" => Self::Model(arg),
            "/sandbox" => Self::Sandbox(arg),
            "/tools" => Self::Tools,
            "/run" => Self::Run(arg),
            "/clear" => Self::Clear,
            "/compact" => Self::Compact,
            "/stats" => Self::Stats,
            "/exit" | "/quit" => Self::Exit,
            other => Self::Unknown(other.to_string()),
        })
    }
}

const SLASH_CATALOG: &[(&str, &str, bool)] = &[
    ("/budget", "Select context & token budget preset", true),
    ("/themes", "Select color theme with live preview", false),
    ("/profile", "Switch or inspect active profile", true),
    ("/model", "Switch or override active model", true),
    ("/sandbox", "Change execution sandbox mode", true),
    ("/tools", "List configured custom tools", false),
    ("/run", "Run a configured custom tool", true),
    ("/clear", "Start a new conversation thread", false),
    ("/compact", "Compact thread context", false),
    ("/stats", "Show session & token statistics", false),
    ("/help", "Show command help", false),
    ("/exit", "Quit kharness", false),
];

/// Filters slash commands matching `prefix` (when typing `/...` with no space).
pub fn filter_slash_commands(prefix: &str) -> Vec<(&'static str, &'static str, bool)> {
    let trimmed = prefix.trim();
    if !trimmed.starts_with('/') || trimmed.contains(char::is_whitespace) {
        return Vec::new();
    }
    let needle = trimmed.to_ascii_lowercase();
    let mut matches: Vec<(&'static str, &'static str, bool)> = SLASH_CATALOG
        .iter()
        .copied()
        .filter(|(cmd, _, _)| cmd.starts_with(&needle))
        .collect();
    if matches.is_empty() {
        matches = SLASH_CATALOG
            .iter()
            .copied()
            .filter(|(cmd, desc, _)| {
                cmd.contains(&needle) || desc.to_ascii_lowercase().contains(&needle[1..])
            })
            .collect();
    }
    matches.truncate(MAX_SLASH_POPUP_ITEMS);
    matches
}

/// Prompts the user on stderr/stdin to approve or decline a sensitive action.
pub fn prompt_approval(description: &str) -> bool {
    let mut err = io::stderr();
    let _ = write!(err, "\n[approve] {description} [y/N]: ");
    let _ = err.flush();

    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

struct RawModeGuard;

impl RawModeGuard {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
        init_terminal();
    }
}

#[derive(Debug, Default)]
struct ReplHistory {
    path: PathBuf,
    entries: Vec<String>,
}

impl ReplHistory {
    fn load(path: PathBuf) -> Self {
        let mut entries = Vec::new();
        if let Ok(raw) = fs::read_to_string(&path) {
            for line in raw.lines() {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    entries.push(trimmed.to_string());
                }
            }
            if entries.len() > MAX_HISTORY_ENTRIES {
                let drain = entries.len() - MAX_HISTORY_ENTRIES;
                entries.drain(0..drain);
            }
        }
        Self { path, entries }
    }

    fn push(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.entries.last().map(String::as_str) == Some(trimmed) {
            return;
        }
        self.entries.push(trimmed.to_string());
        if self.entries.len() > MAX_HISTORY_ENTRIES {
            let drain = self.entries.len() - MAX_HISTORY_ENTRIES;
            self.entries.drain(0..drain);
        }
    }

    fn save(&self) {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let body = if self.entries.is_empty() {
            String::new()
        } else {
            format!("{}\n", self.entries.join("\n"))
        };
        let _ = fs::write(&self.path, body);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum InputEvent {
    Line(String),
    Interrupted,
    Eof,
}

#[derive(Debug, Clone)]
struct SelectorItem {
    value: String,
    label: String,
    description: String,
    badge: Option<String>,
}

fn framed_box_width() -> usize {
    let cols = terminal::size().map(|(c, _)| c as usize).unwrap_or(80);
    cols.saturating_sub(1).clamp(38, 96)
}

/// Computes plain `(top, middle, bottom, cursor_col_offset)` for a 3-row rounded input frame.
fn framed_box_lines(
    buf: &[char],
    cursor: usize,
    box_width: usize,
    header: &str,
    footer: &str,
) -> (String, String, String, usize) {
    let box_width = box_width.max(12);
    let inner_width = box_width.saturating_sub(4);

    let top = if header.is_empty() {
        format!("╭{}╮", "─".repeat(inner_width + 2))
    } else {
        let header_fit: String = header.chars().take(inner_width.saturating_sub(2)).collect();
        let dashes = inner_width.saturating_sub(header_fit.chars().count() + 1);
        format!("╭─ {header_fit} {}╮", "─".repeat(dashes))
    };

    let text_cap = inner_width.saturating_sub(2);
    let cursor = cursor.min(buf.len());
    let scroll_start = if text_cap == 0 || cursor < text_cap {
        0
    } else {
        cursor + 1 - text_cap
    };
    let visible: String = buf
        .iter()
        .skip(scroll_start)
        .take(text_cap)
        .collect();
    let pad = text_cap.saturating_sub(visible.chars().count());
    let middle = format!("│ > {visible}{} │", " ".repeat(pad));
    let cursor_col = 4 + cursor.saturating_sub(scroll_start);

    let bottom = if footer.is_empty() {
        format!("╰{}╯", "─".repeat(inner_width + 2))
    } else {
        let footer_fit: String = footer.chars().take(inner_width.saturating_sub(2)).collect();
        let dashes = inner_width.saturating_sub(footer_fit.chars().count() + 1);
        format!("╰─ {footer_fit} {}╯", "─".repeat(dashes))
    };

    (top, middle, bottom, cursor_col)
}

struct FrameStyle<'a> {
    box_width: usize,
    header: &'a str,
    footer: &'a str,
    palette: ThemePalette,
    ansi: bool,
}

fn render_framed_box(
    stdout: &mut io::Stdout,
    buf: &[char],
    cursor: usize,
    style: &FrameStyle<'_>,
    popup: &[(&'static str, &'static str, bool)],
    popup_idx: usize,
) -> io::Result<(usize, usize)> {
    let box_width = style.box_width;
    let header = style.header;
    let footer = style.footer;
    let palette = style.palette;
    let ansi = style.ansi;
    let (top, middle, bottom, cursor_col) = framed_box_lines(buf, cursor, box_width, header, footer);

    if ansi {
        let inner_width = box_width.saturating_sub(4);
        let top_line = if header.is_empty() {
            format!("{b}{top}{r}", b = palette.border, r = palette.reset)
        } else {
            let header_fit: String = header.chars().take(inner_width.saturating_sub(2)).collect();
            let dashes = inner_width.saturating_sub(header_fit.chars().count() + 1);
            format!(
                "{b}╭─ {m}{header_fit}{r}{b} {}╮{r}",
                "─".repeat(dashes),
                b = palette.border,
                m = palette.muted,
                r = palette.reset,
            )
        };

        let text_cap = inner_width.saturating_sub(2);
        let cursor_clamped = cursor.min(buf.len());
        let scroll_start = if text_cap == 0 || cursor_clamped < text_cap {
            0
        } else {
            cursor_clamped + 1 - text_cap
        };
        let visible: String = buf.iter().skip(scroll_start).take(text_cap).collect();
        let pad = text_cap.saturating_sub(visible.chars().count());
        let mid_line = format!(
            "{b}│{r} {a}> {r}{visible}{}{b} │{r}",
            " ".repeat(pad),
            b = palette.border,
            a = palette.accent,
            r = palette.reset,
        );

        let bot_line = if footer.is_empty() {
            format!("{b}{bottom}{r}", b = palette.border, r = palette.reset)
        } else {
            let footer_fit: String = footer.chars().take(inner_width.saturating_sub(2)).collect();
            let dashes = inner_width.saturating_sub(footer_fit.chars().count() + 1);
            format!(
                "{b}╰─ {m}{footer_fit}{r}{b} {}╯{r}",
                "─".repeat(dashes),
                b = palette.border,
                m = palette.muted,
                r = palette.reset,
            )
        };

        write!(stdout, "{top_line}\r\n{mid_line}\r\n{bot_line}")?;
    } else {
        write!(stdout, "{top}\r\n{middle}\r\n{bottom}")?;
    }

    for (idx, (cmd, desc, _)) in popup.iter().enumerate() {
        let raw_row = format!("  {cmd:<11} {desc}");
        let fitted: String = raw_row.chars().take(box_width).collect();
        if ansi && idx == popup_idx {
            let pad = box_width.saturating_sub(fitted.chars().count());
            write!(
                stdout,
                "\r\n{}{fitted}{}{}",
                palette.selected,
                " ".repeat(pad),
                palette.reset
            )?;
        } else if ansi {
            write!(
                stdout,
                "\r\n  {a}{cmd:<11}{r} {m}{desc_fit}{r}",
                a = palette.accent_plain,
                m = palette.muted,
                r = palette.reset,
                desc_fit = desc
                    .chars()
                    .take(box_width.saturating_sub(14))
                    .collect::<String>(),
            )?;
        } else {
            let marker = if idx == popup_idx { '>' } else { ' ' };
            write!(stdout, "\r\n{marker} {cmd:<11} {desc}")?;
        }
    }

    let total_rows = 3 + popup.len();
    if total_rows > 2 {
        crossterm::execute!(stdout, MoveUp((total_rows - 2) as u16))?;
    }
    write!(stdout, "\r")?;
    if cursor_col > 0 {
        crossterm::execute!(stdout, MoveRight(cursor_col as u16))?;
    }
    stdout.flush()?;

    Ok((total_rows, cursor_col))
}

fn read_framed_input_blocking(
    header: &str,
    footer: &str,
    palette: ThemePalette,
    ansi: bool,
    history: &[String],
) -> io::Result<InputEvent> {
    if !io::stdin().is_terminal() {
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            return Ok(InputEvent::Eof);
        }
        return Ok(InputEvent::Line(line.trim_end_matches(&['\r', '\n'][..]).to_string()));
    }

    let _guard = RawModeGuard::enter()?;
    let mut stdout = io::stdout();

    let mut buf: Vec<char> = Vec::new();
    let mut cursor: usize = 0;
    let mut hist_pos: Option<usize> = None;
    let mut draft_before_hist: Vec<char> = Vec::new();
    let mut popup_idx: usize = 0;
    let mut box_width = framed_box_width();

    let initial_popup = Vec::new();
    let mut style = FrameStyle {
        box_width,
        header,
        footer,
        palette,
        ansi,
    };
    let (mut _total_rows, _) = render_framed_box(
        &mut stdout,
        &buf,
        cursor,
        &style,
        &initial_popup,
        popup_idx,
    )?;

    loop {
        let ev = event::read()?;
        match ev {
            Event::Resize(cols, _) => {
                box_width = (cols as usize).saturating_sub(1).clamp(38, 96);
                style.box_width = box_width;
            }
            Event::Key(KeyEvent {
                code,
                modifiers,
                kind: KeyEventKind::Press | KeyEventKind::Repeat,
                ..
            }) => {
                let text_now: String = buf.iter().collect();
                let popup = filter_slash_commands(&text_now);
                if !popup.is_empty() && popup_idx >= popup.len() {
                    popup_idx = 0;
                }

                if modifiers.contains(KeyModifiers::CONTROL) {
                    match code {
                        KeyCode::Char('c') => {
                            if buf.is_empty() {
                                clear_and_commit_box(&mut stdout, &[], &style)?;
                                return Ok(InputEvent::Interrupted);
                            }
                            buf.clear();
                            cursor = 0;
                            hist_pos = None;
                            popup_idx = 0;
                        }
                        KeyCode::Char('d') => {
                            if buf.is_empty() {
                                clear_and_commit_box(&mut stdout, &[], &style)?;
                                return Ok(InputEvent::Eof);
                            }
                        }
                        KeyCode::Char('u') => {
                            buf.clear();
                            cursor = 0;
                            hist_pos = None;
                            popup_idx = 0;
                        }
                        KeyCode::Char('a') => cursor = 0,
                        KeyCode::Char('e') => cursor = buf.len(),
                        _ => {}
                    }
                } else {
                    match code {
                        KeyCode::Enter => {
                            let final_text = if !popup.is_empty() {
                                popup[popup_idx].0.to_string()
                            } else {
                                text_now
                            };
                            let committed: Vec<char> = final_text.chars().collect();
                            clear_and_commit_box(&mut stdout, &committed, &style)?;
                            return Ok(InputEvent::Line(final_text));
                        }
                        KeyCode::Tab => {
                            if !popup.is_empty() {
                                let (cmd, _, takes_arg) = popup[popup_idx];
                                let mut filled = cmd.to_string();
                                if takes_arg {
                                    filled.push(' ');
                                }
                                buf = filled.chars().collect();
                                cursor = buf.len();
                                popup_idx = 0;
                            }
                        }
                        KeyCode::Esc => {
                            if !buf.is_empty() {
                                buf.clear();
                                cursor = 0;
                                hist_pos = None;
                                popup_idx = 0;
                            }
                        }
                        KeyCode::Backspace => {
                            if cursor > 0 {
                                buf.remove(cursor - 1);
                                cursor -= 1;
                                popup_idx = 0;
                            }
                        }
                        KeyCode::Delete => {
                            if cursor < buf.len() {
                                buf.remove(cursor);
                                popup_idx = 0;
                            }
                        }
                        KeyCode::Left => {
                            cursor = cursor.saturating_sub(1);
                        }
                        KeyCode::Right => {
                            if cursor < buf.len() {
                                cursor += 1;
                            }
                        }
                        KeyCode::Home => cursor = 0,
                        KeyCode::End => cursor = buf.len(),
                        KeyCode::Up => {
                            if !popup.is_empty() {
                                popup_idx = if popup_idx == 0 {
                                    popup.len() - 1
                                } else {
                                    popup_idx - 1
                                };
                            } else if !history.is_empty() {
                                match hist_pos {
                                    None => {
                                        draft_before_hist = buf.clone();
                                        let idx = history.len() - 1;
                                        hist_pos = Some(idx);
                                        buf = history[idx].chars().collect();
                                        cursor = buf.len();
                                    }
                                    Some(idx) if idx > 0 => {
                                        let new_idx = idx - 1;
                                        hist_pos = Some(new_idx);
                                        buf = history[new_idx].chars().collect();
                                        cursor = buf.len();
                                    }
                                    Some(_) => {}
                                }
                            }
                        }
                        KeyCode::Down => {
                            if !popup.is_empty() {
                                popup_idx = (popup_idx + 1) % popup.len();
                            } else if let Some(idx) = hist_pos {
                                if idx + 1 < history.len() {
                                    let new_idx = idx + 1;
                                    hist_pos = Some(new_idx);
                                    buf = history[new_idx].chars().collect();
                                    cursor = buf.len();
                                } else {
                                    hist_pos = None;
                                    buf = draft_before_hist.clone();
                                    cursor = buf.len();
                                }
                            }
                        }
                        KeyCode::Char(c) if !c.is_control() => {
                            buf.insert(cursor, c);
                            cursor += 1;
                            hist_pos = None;
                            popup_idx = 0;
                        }
                        _ => {}
                    }
                }
            }
            _ => continue,
        }

        // Move back to top border of current box and clear downward before redrawing
        crossterm::execute!(stdout, MoveUp(1))?;
        write!(stdout, "\r")?;
        crossterm::execute!(stdout, Clear(ClearType::FromCursorDown))?;

        let updated_text: String = buf.iter().collect();
        let next_popup = filter_slash_commands(&updated_text);
        if !next_popup.is_empty() && popup_idx >= next_popup.len() {
            popup_idx = 0;
        }
        (_total_rows, _) = render_framed_box(
            &mut stdout,
            &buf,
            cursor,
            &style,
            &next_popup,
            popup_idx,
        )?;
    }
}

fn clear_and_commit_box(
    stdout: &mut io::Stdout,
    buf: &[char],
    style: &FrameStyle<'_>,
) -> io::Result<()> {
    crossterm::execute!(stdout, MoveUp(1))?;
    write!(stdout, "\r")?;
    crossterm::execute!(stdout, Clear(ClearType::FromCursorDown))?;
    let empty_popup = Vec::new();
    let _ = render_framed_box(stdout, buf, buf.len(), style, &empty_popup, 0)?;
    // Cursor is currently on row 1 (middle); move down to row 2 and print newline below bottom border.
    write!(stdout, "\r\n\r\n")?;
    stdout.flush()
}

/// Runs an inline interactive selector (`↑`/`↓`, `Enter`, `Esc`) with optional live preview.
fn run_inline_selector_blocking(
    title: &str,
    items: &[SelectorItem],
    initial_idx: usize,
    palette: ThemePalette,
    ansi: bool,
    preview_fn: Option<&dyn Fn(usize, usize, bool) -> Vec<String>>,
) -> io::Result<Option<usize>> {
    if items.is_empty() {
        return Ok(None);
    }
    if !io::stdin().is_terminal() {
        return Ok(None);
    }

    let _guard = RawModeGuard::enter()?;
    let mut stdout = io::stdout();
    let mut selected = initial_idx.min(items.len() - 1);
    let mut width = framed_box_width();

    let mut rendered_rows = draw_selector(
        &mut stdout,
        title,
        items,
        selected,
        width,
        palette,
        ansi,
        preview_fn,
    )?;

    loop {
        let ev = event::read()?;
        match ev {
            Event::Resize(cols, _) => {
                width = (cols as usize).saturating_sub(1).clamp(38, 96);
            }
            Event::Key(KeyEvent {
                code,
                modifiers,
                kind: KeyEventKind::Press | KeyEventKind::Repeat,
                ..
            }) => {
                if modifiers.contains(KeyModifiers::CONTROL) && code == KeyCode::Char('c') {
                    clear_selector(&mut stdout, rendered_rows)?;
                    return Ok(None);
                }
                match code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        selected = if selected == 0 {
                            items.len() - 1
                        } else {
                            selected - 1
                        };
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        selected = (selected + 1) % items.len();
                    }
                    KeyCode::Enter => {
                        clear_selector(&mut stdout, rendered_rows)?;
                        return Ok(Some(selected));
                    }
                    KeyCode::Esc | KeyCode::Char('q') => {
                        clear_selector(&mut stdout, rendered_rows)?;
                        return Ok(None);
                    }
                    _ => continue,
                }
            }
            _ => continue,
        }

        clear_selector(&mut stdout, rendered_rows)?;
        rendered_rows = draw_selector(
            &mut stdout,
            title,
            items,
            selected,
            width,
            palette,
            ansi,
            preview_fn,
        )?;
    }
}

fn clear_selector(stdout: &mut io::Stdout, rendered_rows: usize) -> io::Result<()> {
    if rendered_rows > 1 {
        crossterm::execute!(stdout, MoveUp((rendered_rows - 1) as u16))?;
    }
    write!(stdout, "\r")?;
    crossterm::execute!(stdout, Clear(ClearType::FromCursorDown))?;
    stdout.flush()
}

#[allow(clippy::too_many_arguments)]
fn draw_selector(
    stdout: &mut io::Stdout,
    title: &str,
    items: &[SelectorItem],
    selected: usize,
    width: usize,
    palette: ThemePalette,
    ansi: bool,
    preview_fn: Option<&dyn Fn(usize, usize, bool) -> Vec<String>>,
) -> io::Result<usize> {
    let inner = width.saturating_sub(4);
    let title_fit: String = title.chars().take(inner.saturating_sub(2)).collect();
    let top_dashes = inner.saturating_sub(title_fit.chars().count() + 1);

    let mut lines: Vec<String> = Vec::new();
    if ansi {
        lines.push(format!(
            "{b}╭─ {a}{title_fit}{r}{b} {}╮{r}",
            "─".repeat(top_dashes),
            b = palette.border,
            a = palette.accent,
            r = palette.reset,
        ));
    } else {
        lines.push(format!("╭─ {title_fit} {}╮", "─".repeat(top_dashes)));
    }

    const MAX_VISIBLE_ITEMS: usize = 10;
    let total = items.len();
    let window_start = if total <= MAX_VISIBLE_ITEMS {
        0
    } else {
        let half = MAX_VISIBLE_ITEMS / 2;
        selected
            .saturating_sub(half)
            .min(total - MAX_VISIBLE_ITEMS)
    };
    let window_end = (window_start + MAX_VISIBLE_ITEMS).min(total);
    let visible_items = &items[window_start..window_end];

    let label_w = visible_items
        .iter()
        .map(|i| i.label.chars().count())
        .max()
        .unwrap_or(10)
        .clamp(8, 26);

    for (offset, item) in visible_items.iter().enumerate() {
        let idx = window_start + offset;
        let is_sel = idx == selected;
        let marker = if is_sel { '>' } else { ' ' };
        let badge = item
            .badge
            .as_deref()
            .map(|b| format!(" [{b}]"))
            .unwrap_or_default();
        let desc_max = inner.saturating_sub(label_w + 4 + badge.chars().count());
        let desc_fit: String = item.description.chars().take(desc_max).collect();
        let plain_content = format!(
            "{marker} {:<lw$}  {desc_fit}{badge}",
            item.label,
            lw = label_w
        );
        let pad = inner.saturating_sub(plain_content.chars().count());

        if ansi && is_sel {
            lines.push(format!(
                "{b}│{r} {s}{plain_content}{}{r} {b}│{r}",
                " ".repeat(pad),
                b = palette.border,
                s = palette.selected,
                r = palette.reset,
            ));
        } else if ansi {
            lines.push(format!(
                "{b}│{r} {marker} {a}{:<lw$}{r}  {m}{desc_fit}{r}{ok}{badge}{r}{} {b}│{r}",
                item.label,
                " ".repeat(pad),
                lw = label_w,
                b = palette.border,
                a = palette.accent_plain,
                m = palette.muted,
                ok = palette.ok,
                r = palette.reset,
            ));
        } else {
            lines.push(format!("│ {plain_content}{} │", " ".repeat(pad)));
        }
    }

    let hint = if total > MAX_VISIBLE_ITEMS {
        format!(
            "↑/↓ ({}/{}) · Enter select · Esc cancel",
            selected + 1,
            total
        )
    } else {
        "↑/↓ navigate · Enter select · Esc cancel".to_string()
    };
    let hint_fit: String = hint.chars().take(inner.saturating_sub(2)).collect();
    let bot_dashes = inner.saturating_sub(hint_fit.chars().count() + 1);
    if ansi {
        lines.push(format!(
            "{b}╰─ {m}{hint_fit}{r}{b} {}╯{r}",
            "─".repeat(bot_dashes),
            b = palette.border,
            m = palette.muted,
            r = palette.reset,
        ));
    } else {
        lines.push(format!("╰─ {hint_fit} {}╯", "─".repeat(bot_dashes)));
    }

    if let Some(preview) = preview_fn {
        lines.extend(preview(selected, width, ansi));
    }

    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            write!(stdout, "\r\n")?;
        }
        write!(stdout, "{line}")?;
    }
    stdout.flush()?;
    Ok(lines.len())
}

async fn select_option(
    title: String,
    items: Vec<SelectorItem>,
    initial_idx: usize,
    palette: ThemePalette,
    ansi: bool,
    preview_theme_ids: Option<Vec<ThemeId>>,
) -> Result<Option<usize>> {
    tokio::task::spawn_blocking(move || {
        let preview_cb = preview_theme_ids.map(|themes| {
            move |idx: usize, width: usize, use_ansi: bool| {
                theme::render_theme_preview_lines(themes[idx], width, use_ansi)
            }
        });
        let preview_ref: Option<&dyn Fn(usize, usize, bool) -> Vec<String>> = preview_cb
            .as_ref()
            .map(|f| f as &dyn Fn(usize, usize, bool) -> Vec<String>);
        run_inline_selector_blocking(&title, &items, initial_idx, palette, ansi, preview_ref)
    })
    .await?
    .map_err(Into::into)
}

enum ReplBackend {
    Codex(Box<CodexAppClient>),
    Native {
        provider: Box<dyn ChatProvider>,
        agent: AgentSession,
    },
}

impl ReplBackend {
    fn active_model<'a>(&'a self, resolved: &'a ResolvedConfig) -> Option<&'a str> {
        resolved.model.as_deref().or_else(|| match self {
            Self::Codex(client) => client.active_model(),
            Self::Native { .. } => None,
        })
    }

    fn set_active_model(&mut self, model: Option<String>) {
        if let Self::Codex(client) = self {
            client.set_active_model(model);
        }
    }
}

fn build_thread_options(resolved: &ResolvedConfig, cwd: &Path) -> ThreadOptions {
    ThreadOptions {
        cwd: cwd.to_path_buf(),
        sandbox: resolved.sandbox,
        model: resolved.model.clone(),
        system_prompt: resolved.effective_system_prompt().map(str::to_string),
        approval_policy: if resolved.yes || !resolved.config.tools.confirm_exec {
            ApprovalPolicy::Never
        } else {
            ApprovalPolicy::OnRequest
        },
    }
}

async fn init_repl_backend(
    resolved: &ResolvedConfig,
    cwd: &Path,
    session: &mut Session,
    resumed_flag: bool,
) -> Result<ReplBackend> {
    if resolved.provider.kind == ProviderKind::CodexCli {
        let binary = resolved
            .provider
            .binary
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .unwrap_or("codex")
            .to_string();

        let mut client = CodexAppClient::spawn(
            &binary,
            resolved.provider.timeout_secs,
            resolved.config.agent.minimal_context,
        )
        .await?;
        let thread_opts = build_thread_options(resolved, cwd);
        let thread_id =
            if let (true, Some(prev_tid)) = (resumed_flag, session.provider_thread_id.clone()) {
                client.resume_thread(&prev_tid, &thread_opts).await?
            } else {
                client.start_thread(&thread_opts).await?
            };
        session.set_provider_thread_id(thread_id)?;
        Ok(ReplBackend::Codex(Box::new(client)))
    } else {
        let provider = provider::build_chat_provider(resolved)?;
        let budget = AgentBudgetConfig::from_resolved(resolved);
        let agent = if resumed_flag && !session.turns.is_empty() {
            AgentSession::from_history_with_budget(
                resolved.effective_system_prompt(),
                &session.turns,
                budget,
            )
        } else {
            AgentSession::with_budget(resolved.effective_system_prompt(), budget)
        };
        Ok(ReplBackend::Native { provider, agent })
    }
}

/// Runs the interactive stylized inline REPL backed by `codex app-server --stdio` or native HTTP/SSE providers.
pub async fn run_repl(
    mut resolved: ResolvedConfig,
    cwd: PathBuf,
    resume: Option<String>,
) -> Result<()> {
    init_terminal();
    let ansi_out = use_ansi_out();
    let ansi_err = use_ansi_err();
    let mut active_theme = resolved.theme;

    let sessions_root = session::sessions_dir(&cwd);
    let mut session = match &resume {
        Some(selector) => Session::load(&sessions_root, selector)?,
        None => Session::create(
            &sessions_root,
            &resolved.profile_name,
            resolved.model.clone(),
            resolved.sandbox,
        )?,
    };

    if resolved.model.is_none() && session.model.is_some() {
        resolved.model = session.model.clone();
    }

    let resumed_flag = resume.is_some();
    let mut backend = init_repl_backend(&resolved, &cwd, &mut session, resumed_flag).await?;

    let effective_model = backend.active_model(&resolved).unwrap_or("<default>");

    print_repl_banner(
        &resolved,
        effective_model,
        &session,
        resumed_flag,
        active_theme.palette(),
        ansi_out,
    );

    if resumed_flag && !session.turns.is_empty() {
        print_resume_preview(session.recent_turns(4), active_theme.palette(), ansi_err);
    }

    let mut history = ReplHistory::load(session::history_path(&cwd));
    let tool_registry = Arc::new(ToolRegistry::from_config(&resolved.config.tools));

    println!();
    loop {
        let palette = active_theme.palette();
        let shown_model = backend
            .active_model(&resolved)
            .unwrap_or("<default>")
            .to_string();
        let est_ctx = match &backend {
            ReplBackend::Native { agent, .. } => agent.estimated_tokens(),
            ReplBackend::Codex(_) => session.estimated_context_tokens(),
        };
        let pct = (est_ctx * 100) / resolved.max_context_tokens.max(1);
        let eco_tag = if resolved.config.agent.minimal_context {
            "eco"
        } else {
            "full"
        };
        let header = format!(
            "{} · {} · ctx ~{}/{} ({pct}%) · {eco_tag}",
            resolved.profile_name,
            shown_model,
            format_tokens(est_ctx as u64),
            format_tokens(resolved.max_context_tokens as u64),
        );
        let footer = "/help · /budget · /model · /themes · Ctrl+D quit";
        let hist_snapshot = history.entries.clone();

        let input_ev = tokio::task::spawn_blocking(move || {
            read_framed_input_blocking(&header, footer, palette, ansi_out, &hist_snapshot)
        })
        .await??;

        let line = match input_ev {
            InputEvent::Line(line) => line,
            InputEvent::Interrupted => {
                if ansi_err {
                    eprintln!(
                        "{}^C (use /exit or Ctrl+D to quit){}",
                        palette.muted, palette.reset
                    );
                } else {
                    eprintln!("^C (use /exit or Ctrl+D to quit)");
                }
                continue;
            }
            InputEvent::Eof => break,
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        history.push(trimmed);

        if let Some(cmd) = SlashCommand::parse(trimmed) {
            match cmd {
                SlashCommand::Help => print_repl_help(palette, ansi_out),
                SlashCommand::Budget(None) => {
                    let presets = budget_presets();
                    let items: Vec<SelectorItem> = presets
                        .iter()
                        .map(|p| SelectorItem {
                            value: p.name.to_string(),
                            label: p.name.to_string(),
                            description: p.description.to_string(),
                            badge: (p.max_context_tokens == resolved.max_context_tokens
                                && p.minimal_context == resolved.config.agent.minimal_context)
                                .then(|| "active".to_string()),
                        })
                        .collect();
                    let initial = items
                        .iter()
                        .position(|i| i.badge.as_deref() == Some("active"))
                        .unwrap_or(1);
                    if let Some(idx) = select_option(
                        "Select context/usage budget preset".to_string(),
                        items,
                        initial,
                        palette,
                        ansi_out,
                        None,
                    )
                    .await?
                    {
                        apply_budget_preset(presets[idx], &mut resolved, &mut backend, palette, ansi_out);
                    }
                }
                SlashCommand::Budget(Some(name)) => {
                    let target = name.trim().to_ascii_lowercase();
                    if let Some(preset) = budget_presets()
                        .into_iter()
                        .find(|p| p.name.eq_ignore_ascii_case(&target))
                    {
                        apply_budget_preset(preset, &mut resolved, &mut backend, palette, ansi_out);
                    } else {
                        eprintln!(
                            "Unknown budget preset `{name}` (available: ultra, local-19k, balanced, full)."
                        );
                    }
                }
                SlashCommand::Themes(None) => {
                    let items: Vec<SelectorItem> = ThemeId::ALL
                        .iter()
                        .map(|&t| SelectorItem {
                            value: t.label().to_string(),
                            label: t.label().to_string(),
                            description: t.description().to_string(),
                            badge: (t == active_theme).then(|| "active".to_string()),
                        })
                        .collect();
                    let initial = ThemeId::ALL
                        .iter()
                        .position(|&t| t == active_theme)
                        .unwrap_or(0);
                    if let Some(idx) = select_option(
                        "Select theme (live preview below)".to_string(),
                        items,
                        initial,
                        palette,
                        ansi_out,
                        Some(ThemeId::ALL.to_vec()),
                    )
                    .await?
                    {
                        active_theme = ThemeId::ALL[idx];
                        resolved.theme = active_theme;
                        let new_p = active_theme.palette();
                        if ansi_out {
                            println!(
                                "{}Theme set to `{}`{}. (Persist with `[ui] theme = \"{}\"` in config.toml)",
                                new_p.ok, active_theme, new_p.reset, active_theme
                            );
                        } else {
                            println!(
                                "Theme set to `{active_theme}`. (Persist with `[ui] theme = \"{active_theme}\"` in config.toml)"
                            );
                        }
                    }
                }
                SlashCommand::Themes(Some(name)) => match name.parse::<ThemeId>() {
                    Ok(theme) => {
                        active_theme = theme;
                        resolved.theme = theme;
                        let new_p = active_theme.palette();
                        if ansi_out {
                            println!("{}Theme set to `{}`{}.", new_p.ok, active_theme, new_p.reset);
                        } else {
                            println!("Theme set to `{active_theme}`.");
                        }
                    }
                    Err(msg) => {
                        eprintln!("Invalid theme: {msg}");
                    }
                },
                SlashCommand::Profile(None) => {
                    let names: Vec<String> = resolved.config.profiles.keys().cloned().collect();
                    let items: Vec<SelectorItem> = names
                        .iter()
                        .map(|name| {
                            let prof = &resolved.config.profiles[name];
                            let model_str = prof.model.as_deref().unwrap_or("<default>");
                            let sb_str = prof
                                .sandbox
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| "inherit".to_string());
                            SelectorItem {
                                value: name.clone(),
                                label: name.clone(),
                                description: format!(
                                    "{} · model:{model_str} · sandbox:{sb_str}",
                                    prof.provider
                                ),
                                badge: (name == &resolved.profile_name)
                                    .then(|| "active".to_string()),
                            }
                        })
                        .collect();
                    let initial = names
                        .iter()
                        .position(|n| n == &resolved.profile_name)
                        .unwrap_or(0);
                    if let Some(idx) = select_option(
                        "Select profile".to_string(),
                        items,
                        initial,
                        palette,
                        ansi_out,
                        None,
                    )
                    .await?
                    {
                        switch_profile(
                            &names[idx],
                            &cwd,
                            &mut resolved,
                            &mut backend,
                            &mut session,
                        )
                        .await?;
                    }
                }
                SlashCommand::Profile(Some(name)) => {
                    switch_profile(
                        &name,
                        &cwd,
                        &mut resolved,
                        &mut backend,
                        &mut session,
                    )
                    .await?;
                }
                SlashCommand::Model(None) => {
                    let catalog = match &mut backend {
                        ReplBackend::Codex(client) => match client.list_models().await {
                            Ok(list) => list,
                            Err(err) => {
                                if ansi_err {
                                    eprintln!(
                                        "{}warning: failed to fetch Codex model catalog ({err}); showing configured models{}",
                                        palette.muted, palette.reset
                                    );
                                } else {
                                    eprintln!("warning: failed to fetch Codex model catalog ({err}); showing configured models");
                                }
                                Vec::new()
                            }
                        },
                        ReplBackend::Native { .. } => Vec::new(),
                    };

                    let current_model = backend.active_model(&resolved).map(str::to_string);

                    let mut items: Vec<SelectorItem> = Vec::new();
                    let mut seen_ids: Vec<String> = Vec::new();

                    for m in catalog {
                        if seen_ids.contains(&m.id) {
                            continue;
                        }
                        seen_ids.push(m.id.clone());
                        let is_active = current_model.as_deref() == Some(m.id.as_str());
                        let badge = match (is_active, m.is_default) {
                            (true, _) => Some("active".to_string()),
                            (false, true) => Some("default".to_string()),
                            (false, false) => None,
                        };
                        let desc = if m.description.is_empty() {
                            m.display_name.clone()
                        } else if m.display_name != m.id {
                            format!("{} — {}", m.display_name, m.description)
                        } else {
                            m.description.clone()
                        };
                        items.push(SelectorItem {
                            value: m.id.clone(),
                            label: m.id,
                            description: desc,
                            badge,
                        });
                    }

                    if let Some(curr) = &current_model
                        && !seen_ids.contains(curr)
                    {
                        seen_ids.push(curr.clone());
                        items.push(SelectorItem {
                            value: curr.clone(),
                            label: curr.clone(),
                            description: "Active model".to_string(),
                            badge: Some("active".to_string()),
                        });
                    }
                    for prof in resolved.config.profiles.values() {
                        if let Some(m) = &prof.model
                            && !seen_ids.contains(m)
                        {
                            seen_ids.push(m.clone());
                            items.push(SelectorItem {
                                value: m.clone(),
                                label: m.clone(),
                                description: "Configured profile model".to_string(),
                                badge: (current_model.as_deref() == Some(m.as_str()))
                                    .then(|| "active".to_string()),
                            });
                        }
                    }

                    let initial_idx = items
                        .iter()
                        .position(|i| {
                            current_model.as_deref() == Some(i.value.as_str())
                                || i.badge.as_deref() == Some("active")
                        })
                        .unwrap_or(0);

                    items.push(SelectorItem {
                        value: "__default__".to_string(),
                        label: "<provider-default>".to_string(),
                        description: "Clear model override and use provider default".to_string(),
                        badge: resolved.model.is_none().then(|| "override-off".to_string()),
                    });
                    items.push(SelectorItem {
                        value: "__custom__".to_string(),
                        label: "custom...".to_string(),
                        description: "Enter a custom model identifier".to_string(),
                        badge: None,
                    });

                    if let Some(idx) = select_option(
                        "Select model".to_string(),
                        items.clone(),
                        initial_idx,
                        palette,
                        ansi_out,
                        None,
                    )
                    .await?
                    {
                        let chosen = &items[idx].value;
                        if chosen == "__default__" {
                            resolved.model = None;
                            backend.set_active_model(None);
                            session.update_runtime_metadata(
                                &resolved.profile_name,
                                None,
                                resolved.sandbox,
                            )?;
                            println!("Model override cleared (using provider default).");
                        } else if chosen == "__custom__" {
                            let hist_snap = history.entries.clone();
                            let custom_ev = tokio::task::spawn_blocking(move || {
                                read_framed_input_blocking(
                                    "Enter custom model name",
                                    "Enter to apply · Esc to cancel",
                                    palette,
                                    ansi_out,
                                    &hist_snap,
                                )
                            })
                            .await??;
                            if let InputEvent::Line(m) = custom_ev {
                                let m = m.trim();
                                if !m.is_empty() {
                                    resolved.model = Some(m.to_string());
                                    backend.set_active_model(Some(m.to_string()));
                                    session.update_runtime_metadata(
                                        &resolved.profile_name,
                                        resolved.model.clone(),
                                        resolved.sandbox,
                                    )?;
                                    println!("Model override set to `{m}` for upcoming turns.");
                                }
                            }
                        } else {
                            resolved.model = Some(chosen.clone());
                            backend.set_active_model(Some(chosen.clone()));
                            session.update_runtime_metadata(
                                &resolved.profile_name,
                                resolved.model.clone(),
                                resolved.sandbox,
                            )?;
                            println!("Model override set to `{chosen}` for upcoming turns.");
                        }
                    }
                }
                SlashCommand::Model(Some(model)) => {
                    resolved.model = Some(model.clone());
                    backend.set_active_model(Some(model.clone()));
                    session.update_runtime_metadata(
                        &resolved.profile_name,
                        resolved.model.clone(),
                        resolved.sandbox,
                    )?;
                    println!("Model override set to `{model}` for upcoming turns.");
                }
                SlashCommand::Sandbox(None) => {
                    let modes = [
                        (SandboxMode::ReadOnly, "Read files only; block workspace edits"),
                        (SandboxMode::WorkspaceWrite, "Allow edits inside workspace"),
                        (SandboxMode::DangerFullAccess, "Unrestricted filesystem/command access"),
                    ];
                    let items: Vec<SelectorItem> = modes
                        .iter()
                        .map(|(m, desc)| SelectorItem {
                            value: m.to_string(),
                            label: m.to_string(),
                            description: (*desc).to_string(),
                            badge: (*m == resolved.sandbox).then(|| "active".to_string()),
                        })
                        .collect();
                    let initial = modes
                        .iter()
                        .position(|(m, _)| *m == resolved.sandbox)
                        .unwrap_or(0);
                    if let Some(idx) = select_option(
                        "Select sandbox mode".to_string(),
                        items,
                        initial,
                        palette,
                        ansi_out,
                        None,
                    )
                    .await?
                    {
                        apply_sandbox_change(
                            modes[idx].0,
                            &cwd,
                            &mut resolved,
                            &mut backend,
                            &mut session,
                        )
                        .await?;
                    }
                }
                SlashCommand::Sandbox(Some(mode_str)) => match mode_str.parse::<SandboxMode>() {
                    Ok(mode) => {
                        apply_sandbox_change(
                            mode,
                            &cwd,
                            &mut resolved,
                            &mut backend,
                            &mut session,
                        )
                        .await?;
                    }
                    Err(msg) => eprintln!("Invalid sandbox: {msg}"),
                },
                SlashCommand::Tools => {
                    let specs = tool_registry.list();
                    if specs.is_empty() {
                        println!("No custom tools configured (`[[tools.custom]]`).");
                    } else {
                        for spec in specs {
                            println!(
                                "  {:<16} [confirm={}, mutates={}] {}",
                                spec.name, spec.requires_confirm, spec.mutates_workspace, spec.description
                            );
                        }
                    }
                }
                SlashCommand::Run(None) => {
                    let specs = tool_registry.list();
                    if specs.is_empty() {
                        println!("No custom tools configured (`[[tools.custom]]`).");
                    } else {
                        let items: Vec<SelectorItem> = specs
                            .iter()
                            .map(|s| SelectorItem {
                                value: s.name.clone(),
                                label: s.name.clone(),
                                description: s.description.clone(),
                                badge: Some(format!(
                                    "confirm={} mutates={}",
                                    s.requires_confirm, s.mutates_workspace
                                )),
                            })
                            .collect();
                        if let Some(idx) = select_option(
                            "Select custom tool to run".to_string(),
                            items,
                            0,
                            palette,
                            ansi_out,
                            None,
                        )
                        .await?
                        {
                            run_repl_custom_tool(
                                &specs[idx].name,
                                Vec::new(),
                                &tool_registry,
                                &resolved,
                                &cwd,
                                palette,
                                ansi_err,
                            )
                            .await;
                        }
                    }
                }
                SlashCommand::Run(Some(rest)) => {
                    let mut parts = rest.split_whitespace();
                    let Some(tool_name) = parts.next() else {
                        eprintln!("Usage: /run <tool_name> [args...]");
                        continue;
                    };
                    let extra_args: Vec<String> = parts.map(str::to_string).collect();
                    run_repl_custom_tool(
                        tool_name,
                        extra_args,
                        &tool_registry,
                        &resolved,
                        &cwd,
                        palette,
                        ansi_err,
                    )
                    .await;
                }
                SlashCommand::Clear => {
                    let mut new_session = Session::create(
                        &sessions_root,
                        &resolved.profile_name,
                        resolved.model.clone(),
                        resolved.sandbox,
                    )?;
                    match &mut backend {
                        ReplBackend::Codex(client) => {
                            let opts = build_thread_options(&resolved, &cwd);
                            let new_tid = client.start_thread(&opts).await?;
                            new_session.set_provider_thread_id(new_tid)?;
                        }
                        ReplBackend::Native { agent, .. } => {
                            *agent = AgentSession::with_budget(
                                resolved.effective_system_prompt(),
                                AgentBudgetConfig::from_resolved(&resolved),
                            );
                        }
                    }
                    session = new_session;
                    println!("Started fresh conversation (session {}).", session.id);
                }
                SlashCommand::Compact => match &mut backend {
                    ReplBackend::Codex(client) => match client.compact_thread().await {
                        Ok(()) => {
                            session.record_compaction(
                                "compacted via /compact".to_string(),
                                AUTO_COMPACT_KEEP_RECENT,
                            )?;
                            println!(
                                "Compacted thread context (estimated ~{} tokens remaining).",
                                session.estimated_context_tokens()
                            );
                        }
                        Err(err) => eprintln!("Compaction failed: {err}"),
                    },
                    ReplBackend::Native { agent, .. } => {
                        let removed = agent.compact_now(AUTO_COMPACT_KEEP_RECENT);
                        session.record_compaction(
                            format!("compacted {removed} messages via /compact"),
                            AUTO_COMPACT_KEEP_RECENT,
                        )?;
                        println!(
                            "Compacted {removed} earlier messages (estimated ~{} tokens remaining).",
                            agent.estimated_tokens()
                        );
                    }
                },
                SlashCommand::Stats => {
                    print_session_stats(
                        &resolved,
                        &backend,
                        &session,
                        &tool_registry,
                        active_theme,
                    );
                }
                SlashCommand::Exit => {
                    if ansi_err {
                        eprintln!("{}Bye.{}", palette.muted, palette.reset);
                    } else {
                        eprintln!("Bye.");
                    }
                    break;
                }
                SlashCommand::Unknown(other) => {
                    eprintln!("Unknown command `{other}`. Type /help for available commands.");
                }
            }
            println!();
            continue;
        }

        // Regular conversational turn
        if let ReplBackend::Native { .. } = &backend
            && resolved
                .model
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
        {
            eprintln!(
                "Profile `{}` requires a model name; run `/model <name>` or set `model` in config.",
                resolved.profile_name
            );
            println!();
            continue;
        }

        session.append_turn(Role::User, trimmed)?;

        let mode = OutputMode::from_flags(resolved.json, resolved.stream);
        let mut renderer = UiRenderer::stdio_with_theme(mode, active_theme);
        let _ = renderer.show_thinking();

        let (tx, mut rx) = mpsc::channel(64);
        let (cancel_tx, cancel_rx) = oneshot::channel();
        let ctrl_c_task = tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                let _ = cancel_tx.send(());
            }
        });

        let turn_start = Instant::now();
        let mut assistant_text = String::new();
        let mut turn_usage: Option<Usage> = None;

        let tool_ctx = ToolContext::from_resolved(&resolved, cwd.clone());
        let turn_res: Result<TurnOutcome, crate::provider::ProviderError> = {
            let render_fut = async {
                while let Some(ev) = rx.recv().await {
                    match &ev {
                        ProviderEvent::TextDelta { text } => assistant_text.push_str(text),
                        ProviderEvent::Usage(u) => turn_usage = Some(u.clone()),
                        _ => {}
                    }
                    renderer.handle_event(ev)?;
                }
                Ok::<(), io::Error>(())
            };

            let (p_res, r_res) = match &mut backend {
                ReplBackend::Codex(client) => {
                    let turn_fut = client.run_turn(
                        trimmed,
                        TurnRunOptions {
                            model_override: resolved.model.as_deref(),
                            effort: resolved.reasoning_effort.as_deref(),
                            disable_reasoning_summary: resolved.config.agent.minimal_context,
                            auto_approve: resolved.yes || !resolved.config.tools.confirm_exec,
                        },
                        tx,
                        cancel_rx,
                        prompt_approval,
                    );
                    tokio::join!(turn_fut, render_fut)
                }
                ReplBackend::Native { provider, agent } => {
                    let model_name = resolved.model.as_deref().unwrap_or("");
                    let turn_fut = async {
                        let out = agent
                            .run_turn(
                                trimmed,
                                model_name,
                                resolved.profile.temperature,
                                provider.as_ref(),
                                Arc::clone(&tool_registry),
                                &tool_ctx,
                                tx,
                                cancel_rx,
                                prompt_approval,
                            )
                            .await?;
                        Ok(if out.interrupted {
                            TurnOutcome::Interrupted
                        } else {
                            TurnOutcome::Completed
                        })
                    };
                    tokio::join!(turn_fut, render_fut)
                }
            };
            ctrl_c_task.abort();
            r_res?;
            p_res
        };

        let elapsed_ms = u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        renderer.finish()?;

        if !assistant_text.is_empty() {
            session.append_turn(Role::Assistant, &assistant_text)?;
        }
        if let Some(u) = &turn_usage {
            session.append_usage(u, elapsed_ms)?;
        }

        match turn_res {
            Ok(TurnOutcome::Completed) => {
                print_turn_footer(
                    elapsed_ms,
                    turn_usage.as_ref(),
                    &session.id,
                    palette,
                    ansi_err,
                );
                if let ReplBackend::Codex(client) = &mut backend {
                    let soft_limit = resolved.max_context_tokens
                        * usize::from(resolved.config.agent.compact_threshold_pct)
                        / 100;
                    if session.turns.len() > resolved.config.agent.compact_keep_recent
                        && session.estimated_context_tokens() > soft_limit
                        && client.compact_thread().await.is_ok()
                    {
                        let _ = session.record_compaction(
                            "auto-compacted thread context".to_string(),
                            AUTO_COMPACT_KEEP_RECENT,
                        );
                        if ansi_err {
                            eprintln!(
                                "{}[auto-compacted context]{}",
                                palette.muted, palette.reset
                            );
                        } else {
                            eprintln!("[auto-compacted context]");
                        }
                    }
                }
            }
            Ok(TurnOutcome::Interrupted) => {
                if ansi_err {
                    eprintln!("{}[interrupted]{}", palette.muted, palette.reset);
                } else {
                    eprintln!("[interrupted]");
                }
            }
            Ok(TurnOutcome::Failed(msg)) => {
                if !renderer.had_error() {
                    eprintln!("Turn failed: {msg}");
                }
            }
            Err(err) => {
                eprintln!("Provider error: {err}");
            }
        }
        println!();
    }

    history.save();
    Ok(())
}

async fn switch_profile(
    name: &str,
    cwd: &Path,
    resolved: &mut ResolvedConfig,
    backend: &mut ReplBackend,
    session: &mut Session,
) -> Result<()> {
    let Some(prof) = resolved.config.profiles.get(name).cloned() else {
        let available: Vec<&str> = resolved
            .config
            .profiles
            .keys()
            .map(String::as_str)
            .collect();
        eprintln!(
            "Unknown profile `{name}` (available: {}).",
            available.join(", ")
        );
        return Ok(());
    };
    let Some(prov) = resolved.config.providers.get(&prof.provider).cloned() else {
        eprintln!(
            "Profile `{name}` references unknown provider `{}`.",
            prof.provider
        );
        return Ok(());
    };

    let mut next_resolved = resolved.clone();
    next_resolved.profile_name = name.to_string();
    next_resolved.provider_name = prof.provider.clone();
    next_resolved.model = prof.model.clone();
    next_resolved.sandbox = prof.sandbox.or(prov.sandbox).unwrap_or(SandboxMode::ReadOnly);
    next_resolved.max_context_tokens = prof
        .max_context_tokens
        .unwrap_or(next_resolved.config.agent.max_context_tokens);
    next_resolved.max_output_tokens = prof
        .max_output_tokens
        .or(next_resolved.config.agent.max_output_tokens);
    next_resolved.reasoning_effort = prof
        .reasoning_effort
        .clone()
        .or_else(|| next_resolved.config.agent.reasoning_effort.clone());
    let (prompt_text, prompt_file) = config::resolve_system_prompt(&next_resolved.config, &prof)?;
    next_resolved.resolved_system_prompt = prompt_text;
    next_resolved.system_prompt_file = prompt_file;
    next_resolved.profile = prof;
    next_resolved.provider = prov;

    let reuse_codex = next_resolved.provider.kind == ProviderKind::CodexCli
        && matches!(backend, ReplBackend::Codex(_));

    if reuse_codex {
        if let ReplBackend::Codex(client) = backend {
            let opts = build_thread_options(&next_resolved, cwd);
            let new_tid = client.start_thread(&opts).await?;
            session.set_provider_thread_id(new_tid)?;
        }
    } else {
        match init_repl_backend(&next_resolved, cwd, session, false).await {
            Ok(new_backend) => *backend = new_backend,
            Err(err) => {
                eprintln!(
                    "Failed to activate profile `{name}`: {err}. Keeping `{}`.",
                    resolved.profile_name
                );
                return Ok(());
            }
        }
    }

    *resolved = next_resolved;
    session.update_runtime_metadata(&resolved.profile_name, resolved.model.clone(), resolved.sandbox)?;

    let shown_model = backend.active_model(resolved).unwrap_or("<default>");
    println!(
        "Switched to profile `{}` ({} · model: {}, sandbox: {}).",
        resolved.profile_name, resolved.provider.kind, shown_model, resolved.sandbox
    );
    Ok(())
}

async fn apply_sandbox_change(
    mode: SandboxMode,
    cwd: &Path,
    resolved: &mut ResolvedConfig,
    backend: &mut ReplBackend,
    session: &mut Session,
) -> Result<()> {
    resolved.sandbox = mode;
    session.update_runtime_metadata(&resolved.profile_name, resolved.model.clone(), resolved.sandbox)?;
    if let ReplBackend::Codex(client) = backend {
        let opts = build_thread_options(resolved, cwd);
        let new_tid = client.start_thread(&opts).await?;
        session.set_provider_thread_id(new_tid)?;
        println!("Sandbox mode switched to `{mode}` (fresh thread started).");
    } else {
        println!("Sandbox mode switched to `{mode}`.");
    }
    Ok(())
}

async fn run_repl_custom_tool(
    tool_name: &str,
    extra_args: Vec<String>,
    tool_registry: &ToolRegistry,
    resolved: &ResolvedConfig,
    cwd: &Path,
    palette: ThemePalette,
    ansi_err: bool,
) {
    let args_json = if extra_args.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::json!({ "args": extra_args })
    };
    let ctx = ToolContext::from_resolved(resolved, cwd.to_path_buf());
    match tool_registry
        .execute_with_policy(tool_name, args_json, &ctx, prompt_approval)
        .await
    {
        Ok(output) => {
            if !output.content.is_empty() {
                println!("{}", output.content);
            }
            if ansi_err {
                eprintln!(
                    "{}[tool] {} exited {:?}{}{}",
                    palette.muted,
                    tool_name,
                    output.exit_code,
                    if output.truncated { " (truncated)" } else { "" },
                    palette.reset,
                );
            } else {
                eprintln!(
                    "[tool] {} exited {:?}{}",
                    tool_name,
                    output.exit_code,
                    if output.truncated { " (truncated)" } else { "" }
                );
            }
        }
        Err(err) => {
            eprintln!("Tool error: {err}");
        }
    }
}

fn format_repl_banner_lines(title: &str, line1: &str, line2: &str) -> [String; 4] {
    let inner_width = line1
        .chars()
        .count()
        .max(line2.chars().count())
        .max(title.chars().count() + 2);
    let top_dashes = inner_width.saturating_sub(title.chars().count() + 1);

    [
        format!("╭─ {title} {}╮", "─".repeat(top_dashes)),
        format!("│ {:<width$} │", line1, width = inner_width),
        format!("│ {:<width$} │", line2, width = inner_width),
        format!("╰{}╯", "─".repeat(inner_width + 2)),
    ]
}

fn print_repl_banner(
    resolved: &ResolvedConfig,
    model: &str,
    session: &Session,
    resumed: bool,
    palette: ThemePalette,
    ansi: bool,
) {
    let title = format!("kharness v{}", env!("CARGO_PKG_VERSION"));
    let session_tag = if resumed {
        format!("{} (resumed · {} msgs)", session.id, session.turns.len())
    } else {
        session.id.clone()
    };
    let line1 = format!(
        "profile: {}  ·  model: {}  ·  sandbox: {}",
        resolved.profile_name, model, resolved.sandbox
    );
    let line2 = format!(
        "provider: {} ({})  ·  session: {}",
        resolved.provider_name, resolved.provider.kind, session_tag
    );

    let [top, mid1, mid2, bottom] = format_repl_banner_lines(&title, &line1, &line2);
    let inner_width = line1
        .chars()
        .count()
        .max(line2.chars().count())
        .max(title.chars().count() + 2);
    let top_dashes = inner_width.saturating_sub(title.chars().count() + 1);

    println!();
    if ansi {
        println!(
            "{b}╭─ {a}{title}{r}{b} {}╮{r}",
            "─".repeat(top_dashes),
            b = palette.border,
            a = palette.accent,
            r = palette.reset,
        );
        println!(
            "{b}│{r} {:<width$} {b}│{r}",
            line1,
            width = inner_width,
            b = palette.border,
            r = palette.reset,
        );
        println!(
            "{b}│{r} {:<width$} {b}│{r}",
            line2,
            width = inner_width,
            b = palette.border,
            r = palette.reset,
        );
        println!(
            "{b}╰{}╯{r}",
            "─".repeat(inner_width + 2),
            b = palette.border,
            r = palette.reset,
        );
        println!(
            "{m}Type a message, / for command menu, /themes for theme preview, Ctrl+C to interrupt.{r}",
            m = palette.muted,
            r = palette.reset,
        );
    } else {
        println!("{top}");
        println!("{mid1}");
        println!("{mid2}");
        println!("{bottom}");
        println!(
            "Type a message, / for command menu, /themes for theme preview, Ctrl+C to interrupt."
        );
    }
}

fn print_resume_preview(turns: &[(Role, String)], palette: ThemePalette, ansi: bool) {
    if ansi {
        eprintln!("{}Recent context:{}", palette.muted, palette.reset);
    } else {
        eprintln!("Recent context:");
    }
    for (role, content) in turns {
        let label = match role {
            Role::User => "you",
            Role::Assistant => "ai",
        };
        let preview = truncate_preview(content, 88);
        if ansi {
            eprintln!("{}  {label}: {preview}{}", palette.muted, palette.reset);
        } else {
            eprintln!("  {label}: {preview}");
        }
    }
}

fn print_turn_footer(
    latency_ms: u64,
    usage: Option<&Usage>,
    session_id: &str,
    palette: ThemePalette,
    ansi: bool,
) {
    let secs = (latency_ms as f64) / 1000.0;
    let stats = match usage {
        Some(u) => format!(
            "{secs:.2}s · in {} (cached {}) · out {} · session {session_id}",
            format_tokens(u.input_tokens),
            format_tokens(u.cached_input_tokens),
            format_tokens(u.output_tokens),
        ),
        None => format!("{secs:.2}s · session {session_id}"),
    };
    if ansi {
        eprintln!("{}{stats}{}", palette.muted, palette.reset);
    } else {
        eprintln!("{stats}");
    }
}

#[derive(Debug, Clone, Copy)]
struct BudgetPreset {
    name: &'static str,
    description: &'static str,
    max_context_tokens: usize,
    max_output_tokens: Option<u32>,
    max_output_bytes: usize,
    minimal_context: bool,
}

fn budget_presets() -> [BudgetPreset; 4] {
    [
        BudgetPreset {
            name: "ultra",
            description: "8k ctx · 1k out · 2KB tool cap · minimal=on",
            max_context_tokens: 8_000,
            max_output_tokens: Some(1024),
            max_output_bytes: 2_048,
            minimal_context: true,
        },
        BudgetPreset {
            name: "local-19k",
            description: "16k ctx · 2k out · 4KB tool cap · minimal=on (19k local safe)",
            max_context_tokens: 16_000,
            max_output_tokens: Some(2048),
            max_output_bytes: 4_096,
            minimal_context: true,
        },
        BudgetPreset {
            name: "balanced",
            description: "32k ctx · 4k out · 8KB tool cap · minimal=on",
            max_context_tokens: 32_000,
            max_output_tokens: Some(4096),
            max_output_bytes: 8_192,
            minimal_context: true,
        },
        BudgetPreset {
            name: "full",
            description: "64k ctx · 4k out · 16KB tool cap · minimal=off",
            max_context_tokens: 64_000,
            max_output_tokens: Some(4096),
            max_output_bytes: 16_384,
            minimal_context: false,
        },
    ]
}

fn apply_budget_preset(
    preset: BudgetPreset,
    resolved: &mut ResolvedConfig,
    backend: &mut ReplBackend,
    palette: ThemePalette,
    ansi: bool,
) {
    resolved.max_context_tokens = preset.max_context_tokens;
    resolved.max_output_tokens = preset.max_output_tokens;
    resolved.config.agent.max_context_tokens = preset.max_context_tokens;
    resolved.config.agent.max_output_tokens = preset.max_output_tokens;
    resolved.config.agent.minimal_context = preset.minimal_context;
    resolved.config.tools.max_output_bytes = preset.max_output_bytes;

    if let ReplBackend::Native { agent, .. } = backend {
        agent.update_budget(AgentBudgetConfig::from_resolved(resolved));
    }

    if ansi {
        println!(
            "{}Budget preset `{}` applied{} ({}).",
            palette.ok, preset.name, palette.reset, preset.description
        );
    } else {
        println!(
            "Budget preset `{}` applied ({}).",
            preset.name, preset.description
        );
    }
}

fn print_repl_help(palette: ThemePalette, ansi: bool) {
    let commands = [
        ("/budget [preset]", "Choose context/usage budget preset (selector)"),
        ("/themes [name]", "Choose color theme (live preview when omitted)"),
        ("/profile [name]", "Show or switch configuration profile (selector)"),
        ("/model [name]", "Show or override model (selector)"),
        ("/sandbox [mode]", "Change sandbox mode (selector)"),
        ("/tools", "List configured custom tools"),
        ("/run [tool] [args]", "Run a configured custom tool (selector)"),
        ("/clear", "Start a new conversation thread and session"),
        ("/compact", "Compact thread context to reduce token usage"),
        ("/stats", "Show session tokens, turns, context estimate, and latency"),
        ("/exit", "Quit kharness (also /quit or Ctrl+D)"),
        ("/help", "Show this command reference"),
    ];
    for (cmd, desc) in commands {
        if ansi {
            println!(
                "  {}{cmd:<20}{} {desc}",
                palette.accent_plain, palette.reset
            );
        } else {
            println!("  {cmd:<20} {desc}");
        }
    }
}

fn print_session_stats(
    resolved: &ResolvedConfig,
    backend: &ReplBackend,
    session: &Session,
    tool_registry: &ToolRegistry,
    theme: ThemeId,
) {
    let model = backend.active_model(resolved).unwrap_or("<default>");
    println!("profile: {}", resolved.profile_name);
    println!("provider: {} ({})", resolved.provider_name, resolved.provider.kind);
    println!("model: {model}");
    println!("sandbox: {}", resolved.sandbox);
    println!("theme: {theme}");
    println!("session_id: {}", session.id);
    let est_ctx = match backend {
        ReplBackend::Codex(client) => {
            println!(
                "codex_thread_id: {}",
                client.thread_id().unwrap_or("<none>")
            );
            session.estimated_context_tokens()
        }
        ReplBackend::Native { agent, .. } => {
            let stats = agent.stats();
            println!(
                "pruned_tool_outputs: {} (~{} tokens saved)",
                stats.pruned_tool_outputs,
                stats.saved_bytes_from_pruning / 3
            );
            if let Some(last_in) = stats.last_reported_input_tokens {
                println!("last_reported_input_tokens: {last_in}");
            }
            let active_tools = if resolved.config.agent.minimal_context {
                tool_registry.list_for_sandbox(resolved.sandbox).len()
            } else {
                tool_registry.list().len()
            };
            println!(
                "active_tools: {active_tools}/{}",
                tool_registry.list().len()
            );
            stats.estimated_tokens
        }
    };
    let pct = (est_ctx * 100) / resolved.max_context_tokens.max(1);
    println!(
        "context_budget: ~{est_ctx} / {} tokens ({pct}%)",
        resolved.max_context_tokens
    );
    println!(
        "max_output_tokens: {}",
        resolved
            .max_output_tokens
            .map(|v| v.to_string())
            .unwrap_or_else(|| "<provider-default>".to_string())
    );
    println!(
        "tool_output_cap: {} bytes",
        resolved.config.tools.max_output_bytes
    );
    println!("minimal_context: {}", resolved.config.agent.minimal_context);
    if let Some(effort) = &resolved.reasoning_effort {
        println!("reasoning_effort: {effort}");
    }
    println!("messages: {}", session.turns.len());
    println!("compactions: {}", session.compactions);
    println!(
        "total_tokens: in={} cached={} out={} reasoning={}",
        session.total_usage.input_tokens,
        session.total_usage.cached_input_tokens,
        session.total_usage.output_tokens,
        session.total_usage.reasoning_output_tokens
    );
    if let Some(ms) = session.last_latency_ms {
        println!("last_latency: {:.2}s", (ms as f64) / 1000.0);
    }
}

fn format_tokens(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}k", (n as f64) / 1000.0)
    } else {
        n.to_string()
    }
}

fn truncate_preview(input: &str, max_chars: usize) -> String {
    let single_line = input.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_events() -> Vec<ProviderEvent> {
        vec![
            ProviderEvent::SessionStarted {
                session_id: "thread_1".to_string(),
            },
            ProviderEvent::ToolCallDelta {
                id: "item_1".to_string(),
                name: "command_execution".to_string(),
                arguments_delta: "cargo test".to_string(),
                status: ToolCallStatus::Started,
                exit_code: None,
            },
            ProviderEvent::ToolCallDelta {
                id: "item_1".to_string(),
                name: "command_execution".to_string(),
                arguments_delta: "cargo test".to_string(),
                status: ToolCallStatus::Completed,
                exit_code: Some(0),
            },
            ProviderEvent::TextDelta {
                text: "All good".to_string(),
            },
            ProviderEvent::Usage(Usage {
                input_tokens: 100,
                cached_input_tokens: 20,
                output_tokens: 10,
                reasoning_output_tokens: 0,
            }),
            ProviderEvent::Done,
        ]
    }

    #[test]
    fn stream_mode_writes_text_to_stdout_and_tools_to_stderr() {
        let mut renderer = UiRenderer::with_writers(OutputMode::Stream, Vec::new(), Vec::new(), false);
        for ev in sample_events() {
            renderer.handle_event(ev).expect("handle");
        }
        renderer.finish().expect("finish");

        assert!(!renderer.had_error());
        assert_eq!(String::from_utf8(renderer.out).unwrap(), "All good\n");
        assert_eq!(
            String::from_utf8(renderer.err).unwrap(),
            "[tool] command_execution: cargo test\n"
        );
    }

    #[test]
    fn buffered_mode_flushes_only_on_finish() {
        let mut renderer =
            UiRenderer::with_writers(OutputMode::Buffered, Vec::new(), Vec::new(), true);
        renderer
            .handle_event(ProviderEvent::TextDelta {
                text: "Hello ".to_string(),
            })
            .unwrap();
        assert!(renderer.out.is_empty());

        renderer
            .handle_event(ProviderEvent::TextDelta {
                text: "world".to_string(),
            })
            .unwrap();
        assert!(renderer.out.is_empty());

        renderer.finish().unwrap();
        assert_eq!(String::from_utf8(renderer.out).unwrap(), "Hello world\n");
    }

    #[test]
    fn json_stream_mode_emits_jsonl_events() {
        let mut renderer =
            UiRenderer::with_writers(OutputMode::JsonStream, Vec::new(), Vec::new(), false);
        for ev in sample_events() {
            renderer.handle_event(ev).unwrap();
        }
        renderer.finish().unwrap();

        let out = String::from_utf8(renderer.out).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 6);
        let parsed: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed["type"], "session_started");
        assert_eq!(parsed["session_id"], "thread_1");
        assert!(renderer.err.is_empty());
    }

    #[test]
    fn json_summary_mode_emits_single_json_object_and_tracks_errors() {
        let mut renderer =
            UiRenderer::with_writers(OutputMode::JsonSummary, Vec::new(), Vec::new(), false);
        for ev in sample_events() {
            renderer.handle_event(ev).unwrap();
        }
        renderer
            .handle_event(ProviderEvent::Error {
                message: "partial warning".to_string(),
            })
            .unwrap();
        renderer.finish().unwrap();

        assert!(renderer.had_error());
        assert!(renderer.err.is_empty());

        let out = String::from_utf8(renderer.out).unwrap();
        assert_eq!(out.lines().count(), 1);
        let parsed: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["session_id"], "thread_1");
        assert_eq!(parsed["text"], "All good");
        assert_eq!(parsed["usage"]["input_tokens"], 100);
        assert_eq!(parsed["tool_calls"][0]["status"], "completed");
        assert_eq!(parsed["tool_calls"][0]["exit_code"], 0);
        assert_eq!(parsed["error"], "partial warning");
    }

    #[test]
    fn slash_command_parser_handles_all_commands_and_normal_text() {
        assert_eq!(SlashCommand::parse("hello world"), None);
        assert_eq!(SlashCommand::parse("/help"), Some(SlashCommand::Help));
        assert_eq!(SlashCommand::parse("/budget"), Some(SlashCommand::Budget(None)));
        assert_eq!(
            SlashCommand::parse("/budget local-19k"),
            Some(SlashCommand::Budget(Some("local-19k".into())))
        );
        assert_eq!(SlashCommand::parse("/themes"), Some(SlashCommand::Themes(None)));
        assert_eq!(SlashCommand::parse("/theme"), Some(SlashCommand::Themes(None)));
        assert_eq!(
            SlashCommand::parse("/themes cyan"),
            Some(SlashCommand::Themes(Some("cyan".into())))
        );
        assert_eq!(SlashCommand::parse("/profile"), Some(SlashCommand::Profile(None)));
        assert_eq!(
            SlashCommand::parse("/profile openai-sub"),
            Some(SlashCommand::Profile(Some("openai-sub".into())))
        );
        assert_eq!(SlashCommand::parse("/model"), Some(SlashCommand::Model(None)));
        assert_eq!(
            SlashCommand::parse("  /model gpt-5-codex  "),
            Some(SlashCommand::Model(Some("gpt-5-codex".into())))
        );
        assert_eq!(SlashCommand::parse("/sandbox"), Some(SlashCommand::Sandbox(None)));
        assert_eq!(
            SlashCommand::parse("/sandbox workspace-write"),
            Some(SlashCommand::Sandbox(Some("workspace-write".into())))
        );
        assert_eq!(SlashCommand::parse("/tools"), Some(SlashCommand::Tools));
        assert_eq!(SlashCommand::parse("/run"), Some(SlashCommand::Run(None)));
        assert_eq!(
            SlashCommand::parse("/run git_status --short"),
            Some(SlashCommand::Run(Some("git_status --short".into())))
        );
        assert_eq!(SlashCommand::parse("/clear"), Some(SlashCommand::Clear));
        assert_eq!(SlashCommand::parse("/compact"), Some(SlashCommand::Compact));
        assert_eq!(SlashCommand::parse("/stats"), Some(SlashCommand::Stats));
        assert_eq!(SlashCommand::parse("/exit"), Some(SlashCommand::Exit));
        assert_eq!(SlashCommand::parse("/quit"), Some(SlashCommand::Exit));
        assert_eq!(
            SlashCommand::parse("/unknown arg"),
            Some(SlashCommand::Unknown("/unknown".into()))
        );
    }

    #[test]
    fn repl_banner_lines_have_identical_visible_width() {
        let lines = format_repl_banner_lines(
            "kharness v0.1.0",
            "profile: openai-sub  ·  model: gpt-5-codex  ·  sandbox: read-only",
            "provider: openai_sub (codex_cli)  ·  session: 1796593596-c7bc",
        );
        let widths: Vec<usize> = lines.iter().map(|l| l.chars().count()).collect();
        assert_eq!(widths[0], widths[1]);
        assert_eq!(widths[1], widths[2]);
        assert_eq!(widths[2], widths[3]);
    }

    #[test]
    fn framed_box_lines_preserve_exact_width_with_utf8_and_overflow() {
        let short: Vec<char> = "¿Cómo estás? áéíóú".chars().collect();
        let (t1, m1, b1, c1) = framed_box_lines(&short, short.len(), 50, "hdr", "ftr");
        assert_eq!(t1.chars().count(), 50);
        assert_eq!(m1.chars().count(), 50);
        assert_eq!(b1.chars().count(), 50);
        assert!(c1 < 48);

        let long: Vec<char> = "a".repeat(120).chars().collect();
        let (t2, m2, b2, c2) = framed_box_lines(&long, 90, 44, "hdr", "ftr");
        assert_eq!(t2.chars().count(), 44);
        assert_eq!(m2.chars().count(), 44);
        assert_eq!(b2.chars().count(), 44);
        assert!(c2 < 42);
    }

    #[test]
    fn filter_slash_commands_matches_prefixes_and_ignores_args() {
        let all = filter_slash_commands("/");
        assert!(!all.is_empty());
        assert!(all.len() <= MAX_SLASH_POPUP_ITEMS);

        let t_matches: Vec<&str> = filter_slash_commands("/t")
            .into_iter()
            .map(|(c, _, _)| c)
            .collect();
        assert_eq!(t_matches, vec!["/themes", "/tools"]);

        assert!(filter_slash_commands("/themes violet").is_empty());
        assert!(filter_slash_commands("hello").is_empty());
    }
}
