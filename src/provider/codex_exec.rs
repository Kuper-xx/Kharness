use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::config::ProviderConfig;
use crate::provider::{Provider, ProviderError, ProviderEvent, ToolCallStatus, TurnRequest, Usage};

const DEFAULT_CODEX_BINARY: &str = "codex";
const MAX_STDERR_BYTES: usize = 16 * 1024;

/// Streaming provider backed by `codex exec --json`.
#[derive(Debug, Clone)]
pub struct CodexExecProvider {
    binary: String,
    timeout_secs: Option<u64>,
}

impl CodexExecProvider {
    pub fn from_config(cfg: &ProviderConfig) -> Self {
        let binary = cfg
            .binary
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .unwrap_or(DEFAULT_CODEX_BINARY)
            .to_string();

        Self {
            binary,
            timeout_secs: cfg.timeout_secs,
        }
    }

    async fn run_turn(
        &self,
        request: TurnRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<(), ProviderError> {
        let mut cmd = Command::new(&self.binary);
        cmd.arg("exec")
            .arg("--json")
            .arg("--ephemeral")
            .arg("--skip-git-repo-check")
            .arg("-s")
            .arg(request.sandbox.to_string())
            .arg("-C")
            .arg(&request.cwd);

        if request.minimal_context {
            cmd.arg("-c")
                .arg("mcp_servers={}")
                .arg("--disable")
                .arg("apps")
                .arg("--disable")
                .arg("browser_use")
                .arg("--disable")
                .arg("computer_use");
        }

        if let Some(effort) = request
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
        {
            cmd.arg("-c")
                .arg(format!("model_reasoning_effort=\"{effort}\""));
        }

        if let Some(model) = request
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            cmd.arg("-m").arg(model);
        }

        // Passing `-` makes codex read the prompt from stdin and wait for EOF.
        cmd.arg("-");

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|source| ProviderError::SpawnFailed {
            binary: self.binary.clone(),
            source,
        })?;

        if let Some(mut stdin) = child.stdin.take() {
            let formatted = format_prompt(&request);
            stdin.write_all(formatted.as_bytes()).await?;
            stdin.flush().await?;
            drop(stdin);
        }

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Io(std::io::Error::other("missing child stdout")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| ProviderError::Io(std::io::Error::other("missing child stderr")))?;

        let stderr_handle = tokio::spawn(read_capped_stderr(stderr, MAX_STDERR_BYTES));

        let mut parser = CodexJsonlParser::default();
        let mut emitted_error = false;
        let mut lines = BufReader::new(stdout).lines();

        while let Some(line) = lines.next_line().await? {
            for event in parser.parse_line(&line) {
                if matches!(event, ProviderEvent::Error { .. }) {
                    emitted_error = true;
                }
                if tx.send(event).await.is_err() {
                    return Ok(());
                }
            }
        }

        let status = child.wait().await?;
        let stderr_text = stderr_handle.await.unwrap_or_default();

        if !status.success() && !emitted_error {
            return Err(ProviderError::ProcessFailed {
                exit_code: status.code(),
                stderr: stderr_text,
            });
        }

        Ok(())
    }
}

impl Provider for CodexExecProvider {
    fn stream_turn<'a>(
        &'a self,
        request: TurnRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProviderError>> + Send + 'a>> {
        Box::pin(async move {
            match self.timeout_secs {
                Some(secs) => {
                    match tokio::time::timeout(Duration::from_secs(secs), self.run_turn(request, tx))
                        .await
                    {
                        Ok(result) => result,
                        Err(_) => Err(ProviderError::Timeout { secs }),
                    }
                }
                None => self.run_turn(request, tx).await,
            }
        })
    }
}

async fn read_capped_stderr(
    mut stderr: tokio::process::ChildStderr,
    max_bytes: usize,
) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];

    loop {
        match stderr.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buf.len() < max_bytes {
                    let remaining = max_bytes - buf.len();
                    buf.extend_from_slice(&chunk[..n.min(remaining)]);
                }
            }
        }
    }

    String::from_utf8_lossy(&buf).into_owned()
}

/// Builds the full prompt sent on `codex exec` stdin.
pub fn format_prompt(req: &TurnRequest) -> String {
    let mut out = String::new();

    if let Some(sp) = req
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str("<instructions>\n");
        out.push_str(sp);
        out.push_str("\n</instructions>\n\n");
    }

    out.push_str(&req.prompt);

    if let Some(stdin) = req
        .stdin_context
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        out.push_str("\n\n<stdin>\n");
        out.push_str(stdin);
        out.push_str("\n</stdin>");
    }

    out
}

/// Incremental, fault-tolerant parser for `codex exec --json` JSONL lines.
#[derive(Debug, Default)]
pub struct CodexJsonlParser {
    seen_text_len: HashMap<String, usize>,
    emitted_any_message: bool,
}

impl CodexJsonlParser {
    /// Parses a single JSONL line into zero or more normalized `ProviderEvent`s.
    pub fn parse_line(&mut self, line: &str) -> Vec<ProviderEvent> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }

        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Vec::new();
        };

        let Some(event_type) = value.get("type").and_then(Value::as_str) else {
            return Vec::new();
        };

        match event_type {
            "thread.started" => {
                if let Some(thread_id) = value.get("thread_id").and_then(Value::as_str) {
                    vec![ProviderEvent::SessionStarted {
                        session_id: thread_id.to_string(),
                    }]
                } else {
                    Vec::new()
                }
            }
            "item.started" | "item.updated" | "item.completed" => {
                let Some(item) = value.get("item") else {
                    return Vec::new();
                };
                self.parse_item_event(event_type, item)
            }
            "turn.completed" => {
                let mut events = Vec::with_capacity(2);
                if let Some(usage_obj) = value.get("usage")
                    && let Some(usage) = parse_usage(usage_obj)
                {
                    events.push(ProviderEvent::Usage(usage));
                }
                events.push(ProviderEvent::Done);
                events
            }
            "turn.failed" => {
                let message = value
                    .get("error")
                    .and_then(|err| err.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("turn failed")
                    .to_string();
                vec![ProviderEvent::Error { message }]
            }
            "error" => {
                let message = value
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("provider error")
                    .to_string();
                vec![ProviderEvent::Error { message }]
            }
            _ => Vec::new(),
        }
    }

    fn parse_item_event(&mut self, event_type: &str, item: &Value) -> Vec<ProviderEvent> {
        let Some(item_type) = item.get("type").and_then(Value::as_str) else {
            return Vec::new();
        };

        let id = item
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_string();

        match item_type {
            "agent_message" => {
                let Some(text) = item.get("text").and_then(Value::as_str) else {
                    return Vec::new();
                };
                self.emit_message_delta(&id, text)
            }
            "command_execution" => self.parse_command_execution(event_type, id, item),
            "mcp_tool_call" | "file_change" | "web_search" => {
                self.parse_generic_tool_item(event_type, id, item_type, item)
            }
            _ => Vec::new(),
        }
    }

    fn emit_message_delta(&mut self, id: &str, text: &str) -> Vec<ProviderEvent> {
        let prev_len = self.seen_text_len.get(id).copied().unwrap_or(0);
        let delta = if prev_len == 0 {
            text
        } else if text.len() > prev_len && text.is_char_boundary(prev_len) {
            &text[prev_len..]
        } else {
            return Vec::new();
        };

        if delta.is_empty() {
            return Vec::new();
        }

        self.seen_text_len.insert(id.to_string(), text.len());

        let mut out = String::new();
        if prev_len == 0 && self.emitted_any_message {
            out.push_str("\n\n");
        }
        out.push_str(delta);
        self.emitted_any_message = true;

        vec![ProviderEvent::TextDelta { text: out }]
    }

    fn parse_command_execution(
        &self,
        event_type: &str,
        id: String,
        item: &Value,
    ) -> Vec<ProviderEvent> {
        let command = item
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let exit_code = item
            .get("exit_code")
            .and_then(Value::as_i64)
            .and_then(|code| i32::try_from(code).ok());
        let raw_status = item.get("status").and_then(Value::as_str);

        let status = match event_type {
            "item.started" => ToolCallStatus::Started,
            "item.updated" => ToolCallStatus::InProgress,
            "item.completed" => {
                if exit_code == Some(0) || (exit_code.is_none() && raw_status == Some("completed"))
                {
                    ToolCallStatus::Completed
                } else {
                    ToolCallStatus::Failed
                }
            }
            _ => return Vec::new(),
        };

        vec![ProviderEvent::ToolCallDelta {
            id,
            name: "command_execution".to_string(),
            arguments_delta: command,
            status,
            exit_code,
        }]
    }

    fn parse_generic_tool_item(
        &self,
        event_type: &str,
        id: String,
        item_type: &str,
        item: &Value,
    ) -> Vec<ProviderEvent> {
        let status = match event_type {
            "item.started" => ToolCallStatus::Started,
            "item.completed" => {
                if item.get("status").and_then(Value::as_str) == Some("failed") {
                    ToolCallStatus::Failed
                } else {
                    ToolCallStatus::Completed
                }
            }
            _ => return Vec::new(),
        };

        let summary = item
            .get("tool")
            .or_else(|| item.get("query"))
            .or_else(|| item.get("path"))
            .or_else(|| item.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        vec![ProviderEvent::ToolCallDelta {
            id,
            name: item_type.to_string(),
            arguments_delta: summary,
            status,
            exit_code: None,
        }]
    }
}

fn parse_usage(obj: &Value) -> Option<Usage> {
    if !obj.is_object() {
        return None;
    }
    Some(Usage {
        input_tokens: obj.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        cached_input_tokens: obj
            .get("cached_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: obj
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        reasoning_output_tokens: obj
            .get("reasoning_output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxMode;
    use std::path::PathBuf;

    #[test]
    fn parses_real_single_message_jsonl_stream() {
        let lines = [
            r#"{"type":"thread.started","thread_id":"thr_test_1"}"#,
            r#"{"type":"turn.started"}"#,
            r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"OK"}}"#,
            r#"{"type":"turn.completed","usage":{"input_tokens":18429,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":5,"reasoning_output_tokens":0}}"#,
        ];

        let mut parser = CodexJsonlParser::default();
        let events: Vec<ProviderEvent> = lines
            .iter()
            .flat_map(|line| parser.parse_line(line))
            .collect();

        assert_eq!(
            events,
            vec![
                ProviderEvent::SessionStarted {
                    session_id: "thr_test_1".to_string()
                },
                ProviderEvent::TextDelta {
                    text: "OK".to_string()
                },
                ProviderEvent::Usage(Usage {
                    input_tokens: 18429,
                    cached_input_tokens: 0,
                    output_tokens: 5,
                    reasoning_output_tokens: 0,
                }),
                ProviderEvent::Done,
            ]
        );
    }

    #[test]
    fn parses_multi_message_and_command_execution_jsonl() {
        let lines = [
            r#"{"type":"thread.started","thread_id":"thr_test_2"}"#,
            r#"{"type":"turn.started"}"#,
            r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"I’ll check the package name in Cargo.toml."}}"#,
            r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"powershell.exe -Command 'Get-Content Cargo.toml'","aggregated_output":"","exit_code":null,"status":"in_progress"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"powershell.exe -Command 'Get-Content Cargo.toml'","aggregated_output":"[package]\r\nname = \"kharness\"","exit_code":0,"status":"completed"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"The package name is `kharness`."}}"#,
            r#"{"type":"turn.completed","usage":{"input_tokens":40024,"cached_input_tokens":28416,"cache_write_input_tokens":0,"output_tokens":83,"reasoning_output_tokens":0}}"#,
        ];

        let mut parser = CodexJsonlParser::default();
        let events: Vec<ProviderEvent> = lines
            .iter()
            .flat_map(|line| parser.parse_line(line))
            .collect();

        assert_eq!(
            events,
            vec![
                ProviderEvent::SessionStarted {
                    session_id: "thr_test_2".to_string(),
                },
                ProviderEvent::TextDelta {
                    text: "I’ll check the package name in Cargo.toml.".to_string(),
                },
                ProviderEvent::ToolCallDelta {
                    id: "item_1".to_string(),
                    name: "command_execution".to_string(),
                    arguments_delta: "powershell.exe -Command 'Get-Content Cargo.toml'".to_string(),
                    status: ToolCallStatus::Started,
                    exit_code: None,
                },
                ProviderEvent::ToolCallDelta {
                    id: "item_1".to_string(),
                    name: "command_execution".to_string(),
                    arguments_delta: "powershell.exe -Command 'Get-Content Cargo.toml'".to_string(),
                    status: ToolCallStatus::Completed,
                    exit_code: Some(0),
                },
                ProviderEvent::TextDelta {
                    text: "\n\nThe package name is `kharness`.".to_string(),
                },
                ProviderEvent::Usage(Usage {
                    input_tokens: 40024,
                    cached_input_tokens: 28416,
                    output_tokens: 83,
                    reasoning_output_tokens: 0,
                }),
                ProviderEvent::Done,
            ]
        );
    }

    #[test]
    fn incremental_item_updated_and_completed_do_not_duplicate_text() {
        let mut parser = CodexJsonlParser::default();

        let ev1 = parser.parse_line(
            r#"{"type":"item.updated","item":{"id":"item_0","type":"agent_message","text":"Hello"}}"#,
        );
        let ev2 = parser.parse_line(
            r#"{"type":"item.updated","item":{"id":"item_0","type":"agent_message","text":"Hello world"}}"#,
        );
        let ev3 = parser.parse_line(
            r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"Hello world"}}"#,
        );

        assert_eq!(
            ev1,
            vec![ProviderEvent::TextDelta {
                text: "Hello".to_string()
            }]
        );
        assert_eq!(
            ev2,
            vec![ProviderEvent::TextDelta {
                text: " world".to_string()
            }]
        );
        assert!(ev3.is_empty());
    }

    #[test]
    fn parses_errors_and_ignores_unknown_or_noise_lines() {
        let mut parser = CodexJsonlParser::default();

        assert!(parser.parse_line("").is_empty());
        assert!(parser.parse_line("Reading additional input from stdin...").is_empty());
        assert!(parser
            .parse_line(r#"{"type":"item.completed","item":{"id":"x","type":"reasoning","text":"hmm"}}"#)
            .is_empty());
        assert!(parser.parse_line(r#"{"type":"future.event","foo":1}"#).is_empty());

        assert_eq!(
            parser.parse_line(r#"{"type":"turn.failed","error":{"message":"rate limited"}}"#),
            vec![ProviderEvent::Error {
                message: "rate limited".to_string()
            }]
        );
        assert_eq!(
            parser.parse_line(r#"{"type":"error","message":"auth expired"}"#),
            vec![ProviderEvent::Error {
                message: "auth expired".to_string()
            }]
        );
    }

    #[test]
    fn format_prompt_handles_system_prompt_and_piped_stdin() {
        let plain = TurnRequest {
            prompt: "explain main.rs".to_string(),
            stdin_context: None,
            system_prompt: None,
            model: None,
            sandbox: SandboxMode::ReadOnly,
            cwd: PathBuf::from("."),
            minimal_context: true,
            reasoning_effort: None,
        };
        assert_eq!(format_prompt(&plain), "explain main.rs");

        let with_sys_and_stdin = TurnRequest {
            prompt: "analyze failure".to_string(),
            stdin_context: Some("error[E0308]: mismatched types".to_string()),
            system_prompt: Some("Be concise.".to_string()),
            model: None,
            sandbox: SandboxMode::ReadOnly,
            cwd: PathBuf::from("."),
            minimal_context: true,
            reasoning_effort: None,
        };
        assert_eq!(
            format_prompt(&with_sys_and_stdin),
            "<instructions>\nBe concise.\n</instructions>\n\nanalyze failure\n\n<stdin>\nerror[E0308]: mismatched types\n</stdin>"
        );
    }
}
