use std::fs;
use std::future::Future;
use std::pin::Pin;

use serde_json::{Value, json};

use crate::tools::read::resolve_tool_path;
use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec};

/// Built-in tool for exact search/replace edits or creating/writing files.
#[derive(Debug, Default)]
pub struct EditTool;

impl Tool for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".to_string(),
            description: "Replace exact text or write file".to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path" },
                    "old_text": { "type": "string", "description": "Exact text to replace (omit to write file)" },
                    "new_text": { "type": "string", "description": "Replacement or file text" },
                    "replace_all": { "type": "boolean", "description": "Replace all matches" }
                },
                "required": ["path", "new_text"],
                "additionalProperties": false
            }),
            requires_confirm: true,
            mutates_workspace: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move { execute_edit(&args, ctx) })
    }
}

fn execute_edit(args: &Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "edit".to_string(),
            message: "missing string parameter `path`".to_string(),
        })?;
    let path = resolve_tool_path(&ctx.cwd, path_str)?;

    let new_text = args
        .get("new_text")
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "edit".to_string(),
            message: "missing string parameter `new_text`".to_string(),
        })?;

    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    match args.get("old_text").and_then(Value::as_str) {
        Some(old_text) => {
            if old_text.is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: "edit".to_string(),
                    message: "`old_text` must not be empty".to_string(),
                });
            }
            let current = fs::read_to_string(&path).map_err(|source| ToolError::Io {
                name: "edit".to_string(),
                source,
            })?;
            let count = current.matches(old_text).count();
            if count == 0 {
                return Err(ToolError::InvalidArgs {
                    name: "edit".to_string(),
                    message: format!("`old_text` not found in `{}`", path.display()),
                });
            }
            if count > 1 && !replace_all {
                return Err(ToolError::InvalidArgs {
                    name: "edit".to_string(),
                    message: format!(
                        "`old_text` matched {count} times in `{}`; set `replace_all: true` or provide more context",
                        path.display()
                    ),
                });
            }
            let updated = if replace_all {
                current.replace(old_text, new_text)
            } else {
                current.replacen(old_text, new_text, 1)
            };
            fs::write(&path, updated.as_bytes()).map_err(|source| ToolError::Io {
                name: "edit".to_string(),
                source,
            })?;
            Ok(ToolOutput {
                content: format!(
                    "Edited `{}` ({} replacement{}).",
                    path_str,
                    if replace_all { count } else { 1 },
                    if replace_all && count > 1 { "s" } else { "" }
                ),
                exit_code: Some(0),
                truncated: false,
                is_error: false,
            })
        }
        None => {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|source| ToolError::Io {
                    name: "edit".to_string(),
                    source,
                })?;
            }
            fs::write(&path, new_text.as_bytes()).map_err(|source| ToolError::Io {
                name: "edit".to_string(),
                source,
            })?;
            Ok(ToolOutput {
                content: format!("Wrote {} bytes to `{path_str}`.", new_text.len()),
                exit_code: Some(0),
                truncated: false,
                is_error: false,
            })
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
    async fn edit_tool_writes_replaces_and_rejects_ambiguous_matches() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kharness_edit_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir).unwrap();

        let ctx = ToolContext {
            auto_approve: true,
            ..ToolContext::test_default(dir.clone(), SandboxMode::WorkspaceWrite)
        };

        // Write new file
        let w = EditTool
            .execute(json!({"path": "sub/test.txt", "new_text": "alpha\nbeta\nalpha\n"}), &ctx)
            .await
            .expect("write succeeds");
        assert!(!w.is_error);

        // Ambiguous replace fails
        let err = EditTool
            .execute(json!({"path": "sub/test.txt", "old_text": "alpha", "new_text": "gamma"}), &ctx)
            .await
            .expect_err("ambiguous should fail");
        assert!(matches!(err, ToolError::InvalidArgs { .. }));

        // replace_all succeeds
        EditTool
            .execute(
                json!({"path": "sub/test.txt", "old_text": "alpha", "new_text": "gamma", "replace_all": true}),
                &ctx,
            )
            .await
            .expect("replace_all succeeds");
        assert_eq!(
            fs::read_to_string(dir.join("sub/test.txt")).unwrap(),
            "gamma\nbeta\ngamma\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
