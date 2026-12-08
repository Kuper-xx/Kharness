use std::future::Future;
use std::pin::Pin;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::config::CustomToolConfig;
use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec, run_command_captured};

/// Declarative custom command tool loaded from `[[tools.custom]]`.
#[derive(Debug, Clone)]
pub struct CustomTool {
    config: CustomToolConfig,
}

impl CustomTool {
    pub fn new(config: CustomToolConfig) -> Self {
        Self { config }
    }
}

impl Tool for CustomTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.config.name.clone(),
            description: self.config.description.clone(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Extra CLI args"
                    }
                },
                "additionalProperties": false
            }),
            requires_confirm: self.config.confirm,
            mutates_workspace: self.config.mutates,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move {
            let extra_args = parse_extra_args(&self.config.name, &args)?;
            let program = &self.config.command[0];
            let mut cmd = Command::new(program);
            cmd.args(&self.config.command[1..])
                .args(&extra_args)
                .current_dir(&ctx.cwd);
            let timeout_secs = self.config.timeout_secs.unwrap_or(ctx.timeout_secs);
            run_command_captured(
                &self.config.name,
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

fn parse_extra_args(tool_name: &str, args: &Value) -> Result<Vec<String>, ToolError> {
    if args.is_null() {
        return Ok(Vec::new());
    }
    let Some(obj) = args.as_object() else {
        return Err(ToolError::InvalidArgs {
            name: tool_name.to_string(),
            message: "arguments must be a JSON object or null".to_string(),
        });
    };
    let Some(raw_args) = obj.get("args") else {
        return Ok(Vec::new());
    };
    let Some(arr) = raw_args.as_array() else {
        return Err(ToolError::InvalidArgs {
            name: tool_name.to_string(),
            message: "`args` must be an array of strings".to_string(),
        });
    };

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(ToolError::InvalidArgs {
                name: tool_name.to_string(),
                message: "all entries in `args` must be strings".to_string(),
            });
        };
        out.push(s.to_string());
    }
    Ok(out)
}
