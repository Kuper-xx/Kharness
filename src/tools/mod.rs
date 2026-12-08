pub mod custom;
pub mod edit;
pub mod exec;
pub mod read;
pub mod search;
pub mod web;

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::config::{ResolvedConfig, SandboxMode, ToolsConfig};

/// Execution context passed to every tool invocation.
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub cwd: PathBuf,
    pub sandbox: SandboxMode,
    pub timeout_secs: u64,
    pub max_output_bytes: usize,
    pub default_read_lines: usize,
    pub default_search_results: usize,
    pub strip_ansi: bool,
    pub auto_approve: bool,
}

impl ToolContext {
    pub fn from_resolved(resolved: &ResolvedConfig, cwd: PathBuf) -> Self {
        Self {
            cwd,
            sandbox: resolved.sandbox,
            timeout_secs: resolved.config.tools.exec_timeout_secs,
            max_output_bytes: resolved.config.tools.max_output_bytes,
            default_read_lines: resolved.config.tools.default_read_lines,
            default_search_results: resolved.config.tools.default_search_results,
            strip_ansi: resolved.config.tools.strip_ansi,
            auto_approve: resolved.yes,
        }
    }

    #[cfg(test)]
    pub fn test_default(cwd: PathBuf, sandbox: SandboxMode) -> Self {
        Self {
            cwd,
            sandbox,
            timeout_secs: 15,
            max_output_bytes: 4_096,
            default_read_lines: 120,
            default_search_results: 20,
            strip_ansi: true,
            auto_approve: false,
        }
    }
}

/// Declarative metadata describing a registered tool.
#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
    pub requires_confirm: bool,
    pub mutates_workspace: bool,
}

/// Normalized result returned by any tool execution.
#[derive(Debug, Clone, Serialize)]
pub struct ToolOutput {
    pub content: String,
    pub exit_code: Option<i32>,
    pub truncated: bool,
    pub is_error: bool,
}

/// Errors produced when resolving, authorizing, or executing a tool.
#[derive(Debug, Error)]
pub enum ToolError {
    #[error("tool `{name}` not found")]
    NotFound { name: String },

    #[error("tool `{name}` denied by `{sandbox}` sandbox policy")]
    DeniedByPolicy { name: String, sandbox: SandboxMode },

    #[error("tool `{name}` execution cancelled by user")]
    DeniedByUser { name: String },

    #[error("invalid arguments for tool `{name}`: {message}")]
    InvalidArgs { name: String, message: String },

    #[error("failed to spawn tool `{name}` (`{binary}`): {source}")]
    SpawnFailed {
        name: String,
        binary: String,
        #[source]
        source: std::io::Error,
    },

    #[error("tool `{name}` timed out after {secs}s")]
    Timeout { name: String, secs: u64 },

    #[error("tool `{name}` I/O error: {source}")]
    Io {
        name: String,
        #[source]
        source: std::io::Error,
    },
}

/// Policy outcome before running a tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Allow,
    Prompt,
}

/// Evaluates sandbox and confirmation rules for `spec` under `ctx`.
pub fn evaluate_tool_policy(
    spec: &ToolSpec,
    ctx: &ToolContext,
) -> Result<ApprovalDecision, ToolError> {
    if spec.mutates_workspace && ctx.sandbox == SandboxMode::ReadOnly {
        return Err(ToolError::DeniedByPolicy {
            name: spec.name.clone(),
            sandbox: ctx.sandbox,
        });
    }
    if spec.requires_confirm && !ctx.auto_approve {
        return Ok(ApprovalDecision::Prompt);
    }
    Ok(ApprovalDecision::Allow)
}

/// Async tool interface implemented by built-in and custom tools.
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>>;
}

/// Registry holding configured tools by unique name.
pub struct ToolRegistry {
    tools: BTreeMap<String, Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn from_config(cfg: &ToolsConfig) -> Self {
        let mut tools: BTreeMap<String, Box<dyn Tool>> = BTreeMap::new();
        for name in &cfg.enabled {
            match name.as_str() {
                "read" => {
                    tools.insert("read".to_string(), Box::new(read::ReadTool));
                }
                "edit" => {
                    tools.insert("edit".to_string(), Box::new(edit::EditTool));
                }
                "search" => {
                    tools.insert("search".to_string(), Box::new(search::SearchTool));
                }
                "exec" => {
                    tools.insert(
                        "exec".to_string(),
                        Box::new(exec::ExecTool::new(cfg.confirm_exec)),
                    );
                }
                "web_search" => {
                    tools.insert("web_search".to_string(), Box::new(web::WebSearchTool));
                }
                "web_fetch" => {
                    tools.insert("web_fetch".to_string(), Box::new(web::WebFetchTool));
                }
                _ => {}
            }
        }
        for custom_cfg in &cfg.custom {
            tools.insert(
                custom_cfg.name.clone(),
                Box::new(custom::CustomTool::new(custom_cfg.clone())),
            );
        }
        Self { tools }
    }

    pub fn list(&self) -> Vec<ToolSpec> {
        self.tools.values().map(|t| t.spec()).collect()
    }

    /// Returns tools allowed under `sandbox` (omits mutating tools in `read-only` to save schema tokens).
    pub fn list_for_sandbox(&self, sandbox: SandboxMode) -> Vec<ToolSpec> {
        self.tools
            .values()
            .map(|t| t.spec())
            .filter(|spec| !(spec.mutates_workspace && sandbox == SandboxMode::ReadOnly))
            .collect()
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools.get(name).map(Box::as_ref)
    }

    /// Returns true if the named tool is non-mutating and requires no confirmation (safe for parallel execution).
    pub fn is_read_only(&self, name: &str) -> bool {
        self.get(name)
            .map(|t| {
                let s = t.spec();
                !s.mutates_workspace && !s.requires_confirm
            })
            .unwrap_or(false)
    }

    pub async fn execute_with_policy(
        &self,
        name: &str,
        args: Value,
        ctx: &ToolContext,
        confirm_fn: impl FnOnce(&str) -> bool,
    ) -> Result<ToolOutput, ToolError> {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::NotFound {
                name: name.to_string(),
            })?;

        let spec = tool.spec();
        if evaluate_tool_policy(&spec, ctx)? == ApprovalDecision::Prompt {
            let prompt = format_approval_prompt(&spec, &args);
            if !confirm_fn(&prompt) {
                return Err(ToolError::DeniedByUser {
                    name: spec.name,
                });
            }
        }

        tool.execute(args, ctx).await
    }
}

pub(crate) fn format_approval_prompt(spec: &ToolSpec, args: &Value) -> String {
    if spec.name == "exec"
        && let Some(cmd) = args.get("command").and_then(Value::as_str).map(str::trim)
        && !cmd.is_empty()
    {
        let mut chars = cmd.chars();
        let short: String = chars.by_ref().take(120).collect();
        let suffix = if chars.next().is_some() { "..." } else { "" };
        return format!("run exec: `{short}{suffix}`");
    }
    if spec.name == "edit"
        && let Some(path) = args.get("path").and_then(Value::as_str).map(str::trim)
        && !path.is_empty()
    {
        return format!("edit file `{path}`");
    }
    if let Some(arr) = args.get("args").and_then(Value::as_array) {
        let extra: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
        if !extra.is_empty() {
            return format!("run `{}` {}", spec.name, extra.join(" "));
        }
    }
    format!("run tool `{}` ({})", spec.name, spec.description)
}

/// Spawns `cmd`, enforces `timeout_secs`, and captures bounded `head + tail` stdout/stderr.
pub(crate) async fn run_command_captured(
    tool_name: &str,
    program: &str,
    mut cmd: Command,
    timeout_secs: u64,
    max_output_bytes: usize,
    strip_ansi: bool,
) -> Result<ToolOutput, ToolError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|source| ToolError::SpawnFailed {
        name: tool_name.to_string(),
        binary: program.to_string(),
        source,
    })?;

    let stdout = child.stdout.take().ok_or_else(|| ToolError::Io {
        name: tool_name.to_string(),
        source: std::io::Error::other("missing child stdout"),
    })?;
    let stderr = child.stderr.take().ok_or_else(|| ToolError::Io {
        name: tool_name.to_string(),
        source: std::io::Error::other("missing child stderr"),
    })?;

    let base_cap = max_output_bytes.max(64);
    let capture_cap = if strip_ansi {
        base_cap.saturating_mul(2)
    } else {
        base_cap
    };
    let wait_fut = async {
        let (out_res, err_res, status_res) = tokio::join!(
            read_bounded_head_tail(stdout, capture_cap),
            read_bounded_head_tail(stderr, capture_cap),
            child.wait()
        );
        Ok::<_, std::io::Error>((out_res?, err_res?, status_res?))
    };

    let (out_cap, err_cap, status) =
        match tokio::time::timeout(Duration::from_secs(timeout_secs), wait_fut).await {
            Ok(res) => res.map_err(|source| ToolError::Io {
                name: tool_name.to_string(),
                source,
            })?,
            Err(_) => {
                return Err(ToolError::Timeout {
                    name: tool_name.to_string(),
                    secs: timeout_secs,
                });
            }
        };

    let (content, truncated) =
        format_captured_outputs(out_cap, err_cap, max_output_bytes, strip_ansi);
    Ok(ToolOutput {
        content,
        exit_code: status.code(),
        truncated,
        is_error: !status.success(),
    })
}

/// Strips ANSI CSI/OSC escapes, progress-bar `\r` overwrites, trailing line whitespace,
/// and collapses consecutive blank lines to save model context tokens.
pub fn sanitize_command_output(raw: &str) -> String {
    let mut no_ansi = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some('(' | ')' | '*' | '+') => {
                    chars.next();
                    chars.next();
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
        } else {
            no_ansi.push(c);
        }
    }

    let ended_with_nl = no_ansi.ends_with('\n');
    let mut out_lines: Vec<String> = Vec::new();
    let mut blank_run = 0usize;

    for raw_line in no_ansi.split('\n') {
        let stripped_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let effective = stripped_cr.rsplit('\r').next().unwrap_or("");
        let trimmed = effective.trim_end_matches([' ', '\t']);
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out_lines.is_empty() {
                out_lines.push(String::new());
            }
        } else {
            blank_run = 0;
            out_lines.push(trimmed.to_string());
        }
    }

    while out_lines.last().is_some_and(String::is_empty) {
        out_lines.pop();
    }

    let mut joined = out_lines.join("\n");
    if ended_with_nl && !joined.is_empty() {
        joined.push('\n');
    }
    joined
}

struct StreamCapture {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total_bytes: usize,
    cap_bytes: usize,
}

impl StreamCapture {
    fn is_truncated(&self) -> bool {
        self.total_bytes > self.cap_bytes
    }

    fn into_untruncated_string(self) -> String {
        String::from_utf8_lossy(&self.head).into_owned()
    }

    fn format_bounded(
        mut self,
        max_bytes: usize,
        strip_ansi: bool,
        head_pct: usize,
    ) -> String {
        if self.total_bytes <= max_bytes && !strip_ansi {
            return self.into_untruncated_string();
        }
        let head_lossy = String::from_utf8_lossy(&self.head).into_owned();
        let head_str = if strip_ansi {
            sanitize_command_output(&head_lossy)
        } else {
            head_lossy
        };
        if !self.is_truncated() {
            return truncate_head_tail_ratio(&head_str, max_bytes, head_pct).0;
        }

        let tail_len = (self.total_bytes - self.head.len()).min(self.tail.len());
        let tail_slice_all: Vec<u8> = self
            .tail
            .make_contiguous()
            .iter()
            .rev()
            .take(tail_len)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let tail_lossy = String::from_utf8_lossy(&tail_slice_all).into_owned();
        let tail_str = if strip_ansi {
            sanitize_command_output(&tail_lossy)
        } else {
            tail_lossy
        };

        let max_marker = format!("\n... [{} bytes omitidos] ...\n", self.total_bytes);
        if max_bytes <= max_marker.len() {
            let end = floor_utf8(&head_str, max_bytes);
            return head_str[..end].to_string();
        }

        let pct = head_pct.clamp(10, 90);
        let budget = max_bytes - max_marker.len();
        let head_end = floor_utf8(&head_str, (budget * pct) / 100);
        let head_part = &head_str[..head_end];
        let tail_budget = budget - head_part.len();
        let tail_start = ceil_utf8(&tail_str, tail_str.len().saturating_sub(tail_budget));
        let tail_part = &tail_str[tail_start..];
        let omitted = self
            .total_bytes
            .saturating_sub(head_part.len() + tail_part.len());

        format!("{head_part}\n... [{omitted} bytes omitidos] ...\n{tail_part}")
    }
}

async fn read_bounded_head_tail<R: AsyncRead + Unpin>(
    mut reader: R,
    cap_bytes: usize,
) -> std::io::Result<StreamCapture> {
    let mut head = Vec::new();
    let mut tail = VecDeque::new();
    let mut total_bytes: usize = 0;
    let mut chunk = [0u8; 4096];

    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let slice = &chunk[..n];
        total_bytes = total_bytes.saturating_add(n);

        if head.len() < cap_bytes {
            let take = (cap_bytes - head.len()).min(n);
            head.extend_from_slice(&slice[..take]);
        }

        for &b in slice {
            if tail.len() == cap_bytes {
                tail.pop_front();
            }
            tail.push_back(b);
        }
    }

    Ok(StreamCapture {
        head,
        tail,
        total_bytes,
        cap_bytes,
    })
}

fn format_captured_outputs(
    stdout: StreamCapture,
    stderr: StreamCapture,
    max_output_bytes: usize,
    strip_ansi: bool,
) -> (String, bool) {
    const CMD_HEAD_PCT: usize = 25;

    if stdout.is_truncated() {
        return (
            stdout.format_bounded(max_output_bytes, strip_ansi, CMD_HEAD_PCT),
            true,
        );
    }
    if stderr.is_truncated() && stdout.total_bytes == 0 {
        return (
            stderr.format_bounded(max_output_bytes, strip_ansi, CMD_HEAD_PCT),
            true,
        );
    }

    let raw_out = stdout.into_untruncated_string();
    let out_str = if strip_ansi {
        sanitize_command_output(&raw_out)
    } else {
        raw_out
    };
    let err_str = if stderr.is_truncated() {
        stderr.format_bounded(max_output_bytes, strip_ansi, CMD_HEAD_PCT)
    } else {
        let raw_err = stderr.into_untruncated_string();
        if strip_ansi {
            sanitize_command_output(&raw_err)
        } else {
            raw_err
        }
    };

    let combined = if err_str.trim().is_empty() {
        out_str
    } else if out_str.is_empty() {
        format!("[stderr]\n{err_str}")
    } else if out_str.ends_with('\n') {
        format!("{out_str}[stderr]\n{err_str}")
    } else {
        format!("{out_str}\n[stderr]\n{err_str}")
    };

    truncate_head_tail_ratio(&combined, max_output_bytes, CMD_HEAD_PCT)
}

/// Truncates `input` using `head + "\n... [N bytes omitidos] ...\n" + tail` within `max_bytes`.
pub fn truncate_head_tail(input: &str, max_bytes: usize) -> (String, bool) {
    truncate_head_tail_ratio(input, max_bytes, 50)
}

/// Truncates `input` keeping `head_pct`% head and `100 - head_pct`% tail within `max_bytes`.
pub fn truncate_head_tail_ratio(
    input: &str,
    max_bytes: usize,
    head_pct: usize,
) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }

    let max_marker = format!("\n... [{} bytes omitidos] ...\n", input.len());
    if max_bytes <= max_marker.len() {
        let end = floor_utf8(input, max_bytes);
        return (input[..end].to_string(), true);
    }

    let pct = head_pct.clamp(10, 90);
    let budget = max_bytes - max_marker.len();
    let head_target = (budget * pct) / 100;
    let head = &input[..floor_utf8(input, head_target)];
    let tail_budget = budget - head.len();
    let tail_start = ceil_utf8(input, input.len().saturating_sub(tail_budget));
    let tail = &input[tail_start..];
    let omitted = input.len() - head.len() - tail.len();

    let formatted = format!("{head}\n... [{omitted} bytes omitidos] ...\n{tail}");
    debug_assert!(formatted.len() <= max_bytes);
    (formatted, true)
}

pub(crate) fn floor_utf8(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub(crate) fn ceil_utf8(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_head_tail_preserves_short_and_truncates_large_within_limit() {
        let short = "hello world";
        assert_eq!(truncate_head_tail(short, 64), (short.to_string(), false));
        assert_eq!(truncate_head_tail(short, short.len()), (short.to_string(), false));

        let large = format!("START_{}_END", "x".repeat(500));
        let (out, truncated) = truncate_head_tail(&large, 128);
        assert!(truncated);
        assert!(out.len() <= 128);
        assert!(out.starts_with("START_"));
        assert!(out.contains("bytes omitidos"));
        assert!(out.ends_with("_END"));
    }

    #[test]
    fn truncate_head_tail_handles_multibyte_utf8_safely() {
        let text = "áéíóú🚀".repeat(50);
        for limit in [0, 8, 40, 96, 150] {
            let (out, truncated) = truncate_head_tail(&text, limit);
            assert!(truncated);
            assert!(out.len() <= limit);
        }
    }

    #[test]
    fn evaluate_tool_policy_enforces_sandbox_and_confirmation() {
        let mutating_spec = ToolSpec {
            name: "write_file".to_string(),
            description: "writes".to_string(),
            parameters_schema: Value::Null,
            requires_confirm: true,
            mutates_workspace: true,
        };
        let readonly_ctx = ToolContext::test_default(PathBuf::from("."), SandboxMode::ReadOnly);
        let readonly_ctx = ToolContext {
            auto_approve: true,
            ..readonly_ctx
        };
        assert!(matches!(
            evaluate_tool_policy(&mutating_spec, &readonly_ctx),
            Err(ToolError::DeniedByPolicy { .. })
        ));

        let write_prompt_ctx = ToolContext {
            sandbox: SandboxMode::WorkspaceWrite,
            auto_approve: false,
            ..readonly_ctx.clone()
        };
        assert_eq!(
            evaluate_tool_policy(&mutating_spec, &write_prompt_ctx).unwrap(),
            ApprovalDecision::Prompt
        );

        let write_yes_ctx = ToolContext {
            auto_approve: true,
            ..write_prompt_ctx
        };
        assert_eq!(
            evaluate_tool_policy(&mutating_spec, &write_yes_ctx).unwrap(),
            ApprovalDecision::Allow
        );
    }

    #[test]
    fn registry_registers_enabled_builtins_and_read_only_classification() {
        let reg = ToolRegistry::from_config(&ToolsConfig::default());
        assert!(reg.is_read_only("read"));
        assert!(reg.is_read_only("search"));
        assert!(reg.is_read_only("web_search"));
        assert!(reg.is_read_only("web_fetch"));
        assert!(!reg.is_read_only("edit"));
        assert!(!reg.is_read_only("exec"));

        let ro_tools: Vec<String> = reg
            .list_for_sandbox(SandboxMode::ReadOnly)
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(ro_tools, vec!["read", "search", "web_fetch", "web_search"]);

        let ww_tools = reg.list_for_sandbox(SandboxMode::WorkspaceWrite);
        assert_eq!(ww_tools.len(), 6);
    }

    #[test]
    fn format_approval_prompt_highlights_exec_command_and_edit_path() {
        let exec_spec = ToolSpec {
            name: "exec".into(),
            description: "Run shell".into(),
            parameters_schema: Value::Null,
            requires_confirm: true,
            mutates_workspace: true,
        };
        assert_eq!(
            format_approval_prompt(&exec_spec, &serde_json::json!({"command": "pwd"})),
            "run exec: `pwd`"
        );

        let edit_spec = ToolSpec {
            name: "edit".into(),
            description: "Edit".into(),
            parameters_schema: Value::Null,
            requires_confirm: true,
            mutates_workspace: true,
        };
        assert_eq!(
            format_approval_prompt(&edit_spec, &serde_json::json!({"path": "src/main.rs"})),
            "edit file `src/main.rs`"
        );
    }

    #[test]
    fn sanitize_command_output_strips_ansi_cr_and_blank_runs() {
        let raw = "\x1b[32mPASS\x1b[0m   \r\nDownloading 10%\rDownloading 100%\r\n\r\n\r\n\r\ndone\x1b]0;title\x07\n";
        let clean = sanitize_command_output(raw);
        assert_eq!(clean, "PASS\nDownloading 100%\n\ndone\n");
    }

    #[test]
    fn truncate_head_tail_ratio_prefers_tail_when_requested() {
        let input = format!("{}{}", "A".repeat(200), "Z".repeat(200));
        let (out, truncated) = truncate_head_tail_ratio(&input, 160, 25);
        assert!(truncated);
        assert!(out.len() <= 160);
        let a_count = out.matches('A').count();
        let z_count = out.matches('Z').count();
        assert!(z_count > a_count * 2, "expected tail-heavy output: a={a_count} z={z_count}");
    }
}
