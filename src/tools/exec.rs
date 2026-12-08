use std::future::Future;
use std::pin::Pin;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec, run_command_captured};

/// Built-in shell command execution tool (PowerShell on Windows, `sh` on Unix).
#[derive(Debug, Clone)]
pub struct ExecTool {
    requires_confirm: bool,
}

impl ExecTool {
    pub fn new(requires_confirm: bool) -> Self {
        Self { requires_confirm }
    }
}

impl Tool for ExecTool {
    fn spec(&self) -> ToolSpec {
        let desc = if cfg!(windows) {
            "Run PowerShell command in workspace"
        } else {
            "Run shell command in workspace"
        };
        ToolSpec {
            name: "exec".to_string(),
            description: desc.to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command" },
                    "timeout_secs": { "type": "integer", "minimum": 1, "description": "Timeout seconds" }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
            requires_confirm: self.requires_confirm,
            mutates_workspace: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move {
            let command_str = args
                .get("command")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ToolError::InvalidArgs {
                    name: "exec".to_string(),
                    message: "missing non-empty string parameter `command`".to_string(),
                })?;

            let timeout_secs = match args.get("timeout_secs") {
                None | Some(Value::Null) => ctx.timeout_secs,
                Some(v) => v.as_u64().filter(|&n| n >= 1).ok_or_else(|| {
                    ToolError::InvalidArgs {
                        name: "exec".to_string(),
                        message: "`timeout_secs` must be an integer >= 1".to_string(),
                    }
                })?,
            };

            let (program, cmd_args): (&str, [&str; 2]) = if cfg!(windows) {
                ("powershell", ["-NoProfile", "-Command"])
            } else {
                ("sh", ["-c", ""])
            };

            let mut cmd = Command::new(program);
            if cfg!(windows) {
                cmd.args(cmd_args).arg(command_str);
            } else {
                cmd.arg("-c").arg(command_str);
            }
            cmd.current_dir(&ctx.cwd);

            run_command_captured(
                "exec",
                program,
                cmd,
                timeout_secs,
                ctx.max_output_bytes,
                ctx.strip_ansi,
            )
            .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxMode;
    use std::path::PathBuf;

    #[tokio::test]
    async fn exec_tool_runs_command_and_captures_output() {
        let ctx = ToolContext {
            auto_approve: true,
            ..ToolContext::test_default(PathBuf::from("."), SandboxMode::WorkspaceWrite)
        };
        let out = ExecTool::new(false)
            .execute(json!({"command": "echo kharness_exec_ok"}), &ctx)
            .await
            .expect("exec succeeds");
        assert!(!out.is_error);
        assert!(out.content.contains("kharness_exec_ok"));
    }
}
