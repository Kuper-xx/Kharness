use std::fs::{self, File};
use std::future::Future;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde_json::{Value, json};

use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec, truncate_head_tail};

const MAX_DIR_ENTRIES: usize = 80;
const SKIP_DIR_LIST: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".kharness",
    "dist",
    "build",
    ".next",
    "vendor",
    "__pycache__",
    ".venv",
];

/// Built-in tool that reads text files by line window or lists directories compactly.
#[derive(Debug, Default)]
pub struct ReadTool;

impl Tool for ReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".to_string(),
            description: "Read file lines or list dir".to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File or dir path" },
                    "start_line": { "type": "integer", "minimum": 1, "description": "1-based start line" },
                    "end_line": { "type": "integer", "minimum": 1, "description": "1-based end line" }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            requires_confirm: false,
            mutates_workspace: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move { execute_read(&args, ctx) })
    }
}

pub(crate) fn resolve_tool_path(cwd: &Path, raw: &str) -> Result<PathBuf, ToolError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ToolError::InvalidArgs {
            name: "path".to_string(),
            message: "`path` must not be empty".to_string(),
        });
    }
    let p = PathBuf::from(trimmed);
    Ok(if p.is_absolute() { p } else { cwd.join(p) })
}

fn execute_read(args: &Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "read".to_string(),
            message: "missing string parameter `path`".to_string(),
        })?;
    let path = resolve_tool_path(&ctx.cwd, path_str)?;

    let start_line = match args.get("start_line") {
        None | Some(Value::Null) => 1usize,
        Some(v) => usize::try_from(v.as_u64().filter(|&n| n >= 1).ok_or_else(|| {
            ToolError::InvalidArgs {
                name: "read".to_string(),
                message: "`start_line` must be an integer >= 1".to_string(),
            }
        })?)
        .unwrap_or(1),
    };

    let explicit_end_line = match args.get("end_line") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            usize::try_from(v.as_u64().filter(|&n| n >= 1).ok_or_else(|| {
                ToolError::InvalidArgs {
                    name: "read".to_string(),
                    message: "`end_line` must be an integer >= 1".to_string(),
                }
            })?)
            .unwrap_or(usize::MAX),
        ),
    };

    if let Some(end_line) = explicit_end_line
        && end_line < start_line
    {
        return Err(ToolError::InvalidArgs {
            name: "read".to_string(),
            message: "`end_line` must be >= `start_line`".to_string(),
        });
    }

    if path.is_dir() {
        return read_dir_compact(&path, ctx.max_output_bytes);
    }

    let effective_end = explicit_end_line.unwrap_or_else(|| {
        start_line.saturating_add(ctx.default_read_lines.max(1).saturating_sub(1))
    });

    let file = File::open(&path).map_err(|source| ToolError::Io {
        name: "read".to_string(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut line_buf = String::new();
    let mut formatted = String::new();
    let mut total_lines = 0usize;

    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf).map_err(|source| ToolError::Io {
            name: "read".to_string(),
            source,
        })?;
        if bytes == 0 {
            break;
        }
        total_lines += 1;
        if total_lines < start_line {
            continue;
        }
        if total_lines <= effective_end {
            let clean_line = line_buf
                .strip_suffix('\n')
                .unwrap_or(&line_buf)
                .strip_suffix('\r')
                .unwrap_or_else(|| line_buf.strip_suffix('\n').unwrap_or(&line_buf))
                .trim_end();
            formatted.push_str(&format!("L{total_lines}: {clean_line}\n"));
        } else if explicit_end_line.is_some() {
            // Explicit bounded range requested; no need to count remaining lines.
            break;
        }
    }

    if formatted.is_empty() {
        formatted = format!(
            "(empty or no lines in {start_line}..={effective_end}; file has {total_lines} lines)"
        );
    } else if explicit_end_line.is_none() && total_lines > effective_end {
        let next = effective_end + 1;
        let next_end = next
            .saturating_add(ctx.default_read_lines.max(1).saturating_sub(1))
            .min(total_lines);
        formatted.push_str(&format!(
            "... [lines {next}..={total_lines} omitted; pass start_line={next}, end_line={next_end}]\n"
        ));
    }

    let (content, truncated) = truncate_head_tail(&formatted, ctx.max_output_bytes);
    Ok(ToolOutput {
        content,
        exit_code: Some(0),
        truncated,
        is_error: false,
    })
}

fn read_dir_compact(path: &Path, max_output_bytes: usize) -> Result<ToolOutput, ToolError> {
    let entries = fs::read_dir(path).map_err(|source| ToolError::Io {
        name: "read".to_string(),
        source,
    })?;

    let mut rows: Vec<(bool, String, u64)> = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        if is_dir && SKIP_DIR_LIST.contains(&name.as_str()) {
            continue;
        }
        rows.push((is_dir, name, meta.len()));
    }

    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let total = rows.len();
    let mut out = String::new();
    for (is_dir, name, len) in rows.into_iter().take(MAX_DIR_ENTRIES) {
        if is_dir {
            out.push_str(&format!("{name}/\n"));
        } else if len >= 1024 {
            out.push_str(&format!("{name} ({:.1}kB)\n", (len as f64) / 1024.0));
        } else {
            out.push_str(&format!("{name} ({len}B)\n"));
        }
    }
    if total > MAX_DIR_ENTRIES {
        out.push_str(&format!("... [{} more entries]\n", total - MAX_DIR_ENTRIES));
    }
    if out.is_empty() {
        out = "(empty directory)".to_string();
    }

    let (content, truncated) = truncate_head_tail(&out, max_output_bytes);
    Ok(ToolOutput {
        content,
        exit_code: Some(0),
        truncated,
        is_error: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxMode;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    #[tokio::test]
    async fn read_tool_reads_line_ranges_and_truncates() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kharness_read_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("sample.txt"), "one\ntwo\nthree\nfour\n").unwrap();

        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let out = ReadTool
            .execute(json!({"path": "sample.txt", "start_line": 2, "end_line": 3}), &ctx)
            .await
            .expect("read succeeds");
        assert_eq!(out.content, "L2: two\nL3: three\n");
        assert!(!out.truncated);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_tool_paginates_by_default_window_and_lists_dirs_compactly() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kharness_read_dir_{}_{}", std::process::id(), id));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("node_modules")).unwrap();

        let big: String = (1..=50).map(|i| format!("line {i}\n")).collect();
        fs::write(dir.join("src/long.txt"), big).unwrap();

        let mut ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        ctx.default_read_lines = 10;

        let out = ReadTool
            .execute(json!({"path": "src/long.txt"}), &ctx)
            .await
            .expect("paginated read");
        assert!(out.content.contains("L1: line 1"));
        assert!(out.content.contains("L10: line 10"));
        assert!(!out.content.contains("L11:"));
        assert!(out.content.contains("lines 11..=50 omitted; pass start_line=11, end_line=20"));

        let dir_out = ReadTool
            .execute(json!({"path": "."}), &ctx)
            .await
            .expect("dir listing");
        assert!(dir_out.content.contains("src/"));
        assert!(!dir_out.content.contains("node_modules"));

        let _ = fs::remove_dir_all(&dir);
    }
}
