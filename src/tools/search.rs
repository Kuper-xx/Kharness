use std::fs;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use serde_json::{Value, json};

use crate::tools::read::resolve_tool_path;
use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec, truncate_head_tail};

const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_SNIPPET_CHARS: usize = 110;
const SKIP_DIRS: &[&str] = &[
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
    ".idea",
    ".vscode",
];
const SKIP_FILES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lockb",
    "composer.lock",
    "poetry.lock",
];

/// Built-in recursive text search tool.
#[derive(Debug, Default)]
pub struct SearchTool;

impl Tool for SearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "search".to_string(),
            description: "Search UTF-8 text in files".to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Case-insensitive substring" },
                    "path": { "type": "string", "description": "Root file or dir" },
                    "max_results": { "type": "integer", "minimum": 1, "description": "Max matches" },
                    "files_only": { "type": "boolean", "description": "Return matching paths + counts only" }
                },
                "required": ["query"],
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
        Box::pin(async move { execute_search(&args, ctx) })
    }
}

fn execute_search(args: &Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "search".to_string(),
            message: "missing non-empty string parameter `query`".to_string(),
        })?;

    let root = match args.get("path").and_then(Value::as_str) {
        Some(p) => resolve_tool_path(&ctx.cwd, p)?,
        None => ctx.cwd.clone(),
    };

    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| ctx.default_search_results.max(1));

    let files_only = args
        .get("files_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let needle = query.to_ascii_lowercase();
    let mut matches = Vec::new();
    let mut collected = 0usize;
    walk_and_search(
        &ctx.cwd,
        &root,
        &needle,
        max_results,
        files_only,
        &mut collected,
        &mut matches,
    );

    let text = if matches.is_empty() {
        format!("No matches found for `{query}`.")
    } else {
        let truncated_note = if collected >= max_results {
            format!("\n... (reached max_results={max_results})")
        } else {
            String::new()
        };
        format!("{}{truncated_note}", matches.join("\n"))
    };

    let (content, truncated) = truncate_head_tail(&text, ctx.max_output_bytes);
    Ok(ToolOutput {
        content,
        exit_code: Some(0),
        truncated,
        is_error: false,
    })
}

fn should_skip_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if SKIP_FILES.contains(&name) {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".min.js") || lower.ends_with(".min.css") || lower.ends_with(".map")
}

fn walk_and_search(
    base_cwd: &Path,
    path: &Path,
    needle: &str,
    max_results: usize,
    files_only: bool,
    collected: &mut usize,
    out: &mut Vec<String>,
) {
    if *collected >= max_results {
        return;
    }

    let Ok(meta) = fs::metadata(path) else {
        return;
    };

    if meta.is_file() {
        if meta.len() > MAX_SEARCH_FILE_BYTES || should_skip_file(path) {
            return;
        }
        let Ok(bytes) = fs::read(path) else {
            return;
        };
        if bytes.iter().take(512).any(|&b| b == 0) {
            return;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return;
        };
        let rel = path
            .strip_prefix(base_cwd)
            .unwrap_or(path)
            .display()
            .to_string();

        if files_only {
            let file_count = text
                .lines()
                .filter(|line| line.to_ascii_lowercase().contains(needle))
                .count();
            if file_count > 0 {
                out.push(format!("{rel} ({file_count})"));
                *collected += 1;
            }
            return;
        }

        let mut file_hits: Vec<String> = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            if line.to_ascii_lowercase().contains(needle) {
                let snippet: String = line.trim().chars().take(MAX_SNIPPET_CHARS).collect();
                file_hits.push(format!("  L{}: {snippet}", idx + 1));
                *collected += 1;
                if *collected >= max_results {
                    break;
                }
            }
        }
        if !file_hits.is_empty() {
            out.push(format!("{rel}\n{}", file_hits.join("\n")));
        }
        return;
    }

    if meta.is_dir() {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        let mut children: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        children.sort();
        for child in children {
            if *collected >= max_results {
                break;
            }
            if child.is_dir()
                && let Some(name) = child.file_name().and_then(|s| s.to_str())
                && SKIP_DIRS.contains(&name)
            {
                continue;
            }
            walk_and_search(
                base_cwd,
                &child,
                needle,
                max_results,
                files_only,
                collected,
                out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxMode;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    #[tokio::test]
    async fn search_tool_finds_matches_and_skips_ignored_dirs() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kharness_search_{}_{}", std::process::id(), id));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn MagicSymbol() {}\n").unwrap();
        fs::write(dir.join("target/noise.txt"), "MagicSymbol in target\n").unwrap();

        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let out = SearchTool
            .execute(json!({"query": "magicsymbol"}), &ctx)
            .await
            .expect("search succeeds");
        assert!(out.content.contains("src"));
        assert!(out.content.contains("L1:") || out.content.contains(":1:"));
        assert!(!out.content.contains("noise.txt"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn search_tool_supports_files_only_groups_matches_and_skips_lockfiles() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kharness_search_fo_{}_{}", std::process::id(), id));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.lock"), "MagicToken lock noise\n").unwrap();
        fs::write(dir.join("bundle.min.js"), "MagicToken minified\n").unwrap();
        fs::write(
            dir.join("src/a.rs"),
            "fn one() { /* MagicToken */ }\nfn two() { /* MagicToken */ }\n",
        )
        .unwrap();

        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let fo = SearchTool
            .execute(json!({"query": "MagicToken", "files_only": true}), &ctx)
            .await
            .expect("files_only search");
        assert!(fo.content.contains("(2)"));
        assert!(!fo.content.contains("Cargo.lock"));
        assert!(!fo.content.contains("bundle.min.js"));

        let grouped = SearchTool
            .execute(json!({"query": "MagicToken"}), &ctx)
            .await
            .expect("grouped search");
        assert_eq!(grouped.content.matches("a.rs").count(), 1);
        assert!(grouped.content.contains("  L1:"));
        assert!(grouped.content.contains("  L2:"));

        let _ = fs::remove_dir_all(&dir);
    }
}
