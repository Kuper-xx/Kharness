use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};

use crate::config::SandboxMode;
use crate::provider::{ProviderError, ProviderEvent, ToolCallStatus, Usage};

const MAX_STDERR_BYTES: usize = 16 * 1024;
const INTERRUPT_DRAIN_SECS: u64 = 3;

/// Approval policy sent when starting or resuming a Codex app-server thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalPolicy {
    Never,
    OnRequest,
}

impl ApprovalPolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Never => "never",
            Self::OnRequest => "on-request",
        }
    }
}

/// Thread configuration passed to `thread/start` and `thread/resume`.
#[derive(Debug, Clone)]
pub struct ThreadOptions {
    pub cwd: PathBuf,
    pub sandbox: SandboxMode,
    pub model: Option<String>,
    pub system_prompt: Option<String>,
    pub approval_policy: ApprovalPolicy,
}

/// Per-turn execution options passed to `CodexAppClient::run_turn`.
#[derive(Debug, Clone, Default)]
pub struct TurnRunOptions<'a> {
    pub model_override: Option<&'a str>,
    pub effort: Option<&'a str>,
    pub disable_reasoning_summary: bool,
    pub auto_approve: bool,
}

/// Metadata for a model exposed by `codex app-server`'s `model/list` RPC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: String,
    pub description: String,
    pub is_default: bool,
    pub hidden: bool,
}

/// Terminal status of an app-server turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnOutcome {
    Completed,
    Interrupted,
    Failed(String),
}

/// Pure stateful parser converting `codex app-server` v2 notifications into `ProviderEvent`s.
#[derive(Debug, Default)]
pub struct CodexAppParser {
    streamed_item_ids: HashSet<String>,
    emitted_any_message: bool,
}

impl CodexAppParser {
    /// Parses a single JSON-RPC notification `(method, params)` into events and optional turn completion.
    pub fn parse_notification(
        &mut self,
        method: &str,
        params: &Value,
    ) -> (Vec<ProviderEvent>, Option<TurnOutcome>) {
        match method {
            "item/agentMessage/delta" => {
                let item_id = params
                    .get("itemId")
                    .and_then(Value::as_str)
                    .unwrap_or("default");
                let delta = params.get("delta").and_then(Value::as_str).unwrap_or("");
                if delta.is_empty() {
                    return (Vec::new(), None);
                }

                let is_first_for_item = self.streamed_item_ids.insert(item_id.to_string());
                let mut text = String::new();
                if is_first_for_item && self.emitted_any_message {
                    text.push_str("\n\n");
                }
                text.push_str(delta);
                self.emitted_any_message = true;
                (vec![ProviderEvent::TextDelta { text }], None)
            }
            "item/started" | "item/completed" => {
                let Some(item) = params.get("item") else {
                    return (Vec::new(), None);
                };
                (self.parse_item(method, item), None)
            }
            "thread/tokenUsage/updated" => {
                let usage_obj = params
                    .get("tokenUsage")
                    .and_then(|tu| tu.get("last").or_else(|| tu.get("total")));
                if let Some(u) = usage_obj.and_then(parse_camel_usage) {
                    (vec![ProviderEvent::Usage(u)], None)
                } else {
                    (Vec::new(), None)
                }
            }
            "error" => {
                if params.get("willRetry").and_then(Value::as_bool) == Some(true) {
                    return (Vec::new(), None);
                }
                let message = params
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .or_else(|| params.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("provider error")
                    .to_string();
                (vec![ProviderEvent::Error { message }], None)
            }
            "turn/completed" => {
                let status = params
                    .get("turn")
                    .and_then(|t| t.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or("completed");
                match status {
                    "interrupted" => (vec![ProviderEvent::Done], Some(TurnOutcome::Interrupted)),
                    "failed" => {
                        let message = params
                            .get("turn")
                            .and_then(|t| t.get("error"))
                            .and_then(|e| e.get("message"))
                            .and_then(Value::as_str)
                            .unwrap_or("turn failed")
                            .to_string();
                        (
                            vec![
                                ProviderEvent::Error {
                                    message: message.clone(),
                                },
                                ProviderEvent::Done,
                            ],
                            Some(TurnOutcome::Failed(message)),
                        )
                    }
                    _ => (vec![ProviderEvent::Done], Some(TurnOutcome::Completed)),
                }
            }
            _ => (Vec::new(), None),
        }
    }

    fn parse_item(&mut self, method: &str, item: &Value) -> Vec<ProviderEvent> {
        let Some(item_type) = item.get("type").and_then(Value::as_str) else {
            return Vec::new();
        };
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_string();

        match item_type {
            "agentMessage" if method == "item/completed" => {
                if self.streamed_item_ids.contains(&id) {
                    return Vec::new();
                }
                let Some(text) = item.get("text").and_then(Value::as_str) else {
                    return Vec::new();
                };
                if text.is_empty() {
                    return Vec::new();
                }
                self.streamed_item_ids.insert(id);
                let mut out = String::new();
                if self.emitted_any_message {
                    out.push_str("\n\n");
                }
                out.push_str(text);
                self.emitted_any_message = true;
                vec![ProviderEvent::TextDelta { text: out }]
            }
            "commandExecution" => {
                let command = item
                    .get("command")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let exit_code = item
                    .get("exitCode")
                    .or_else(|| item.get("exit_code"))
                    .and_then(Value::as_i64)
                    .and_then(|c| i32::try_from(c).ok());
                let raw_status = item.get("status").and_then(Value::as_str);

                let status = if method == "item/started" {
                    ToolCallStatus::Started
                } else if exit_code == Some(0)
                    || (exit_code.is_none() && raw_status == Some("completed"))
                {
                    ToolCallStatus::Completed
                } else {
                    ToolCallStatus::Failed
                };

                vec![ProviderEvent::ToolCallDelta {
                    id,
                    name: "command_execution".to_string(),
                    arguments_delta: command,
                    status,
                    exit_code,
                }]
            }
            "fileChange" | "mcpToolCall" | "webSearch" => {
                let status = if method == "item/started" {
                    ToolCallStatus::Started
                } else if item.get("status").and_then(Value::as_str) == Some("failed") {
                    ToolCallStatus::Failed
                } else {
                    ToolCallStatus::Completed
                };
                let summary = item
                    .get("tool")
                    .or_else(|| item.get("query"))
                    .or_else(|| item.get("path"))
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();

                let normalized_name = match item_type {
                    "fileChange" => "file_change",
                    "mcpToolCall" => "mcp_tool_call",
                    "webSearch" => "web_search",
                    other => other,
                };

                vec![ProviderEvent::ToolCallDelta {
                    id,
                    name: normalized_name.to_string(),
                    arguments_delta: summary,
                    status,
                    exit_code: None,
                }]
            }
            _ => Vec::new(),
        }
    }
}

fn parse_camel_usage(obj: &Value) -> Option<Usage> {
    if !obj.is_object() {
        return None;
    }
    Some(Usage {
        input_tokens: obj
            .get("inputTokens")
            .or_else(|| obj.get("input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cached_input_tokens: obj
            .get("cachedInputTokens")
            .or_else(|| obj.get("cached_input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: obj
            .get("outputTokens")
            .or_else(|| obj.get("output_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        reasoning_output_tokens: obj
            .get("reasoningOutputTokens")
            .or_else(|| obj.get("reasoning_output_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

/// Persistent JSON-RPC client over `codex app-server --stdio`.
pub struct CodexAppClient {
    child: Child,
    stdin: ChildStdin,
    stdout_lines: Lines<BufReader<ChildStdout>>,
    _stderr_task: tokio::task::JoinHandle<String>,
    next_id: u64,
    timeout_secs: Option<u64>,
    thread_id: Option<String>,
    active_model: Option<String>,
}

impl CodexAppClient {
    /// Spawns `codex app-server --stdio` and completes the `initialize` / `initialized` handshake.
    pub async fn spawn(
        binary: &str,
        timeout_secs: Option<u64>,
        minimal_context: bool,
    ) -> Result<Self, ProviderError> {
        let mut cmd = Command::new(binary);
        cmd.arg("app-server");
        if minimal_context {
            cmd.arg("-c")
                .arg("mcp_servers={}")
                .arg("--disable")
                .arg("apps")
                .arg("--disable")
                .arg("browser_use")
                .arg("--disable")
                .arg("computer_use");
        }
        cmd.arg("--stdio")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|source| ProviderError::SpawnFailed {
            binary: binary.to_string(),
            source,
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProviderError::Io(std::io::Error::other("missing child stdin")))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Io(std::io::Error::other("missing child stdout")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| ProviderError::Io(std::io::Error::other("missing child stderr")))?;

        let stderr_task = tokio::spawn(read_capped_stderr(stderr, MAX_STDERR_BYTES));

        let mut client = Self {
            child,
            stdin,
            stdout_lines: BufReader::new(stdout).lines(),
            _stderr_task: stderr_task,
            next_id: 1,
            timeout_secs,
            thread_id: None,
            active_model: None,
        };

        client.initialize().await?;
        Ok(client)
    }

    pub fn thread_id(&self) -> Option<&str> {
        self.thread_id.as_deref()
    }

    pub fn active_model(&self) -> Option<&str> {
        self.active_model.as_deref()
    }

    pub fn set_active_model(&mut self, model: Option<String>) {
        self.active_model = model;
    }

    /// Queries all non-hidden models available for the active Codex login via `model/list`.
    pub async fn list_models(&mut self) -> Result<Vec<ModelInfo>, ProviderError> {
        let mut models = Vec::new();
        let mut cursor: Option<String> = None;

        loop {
            let mut params = serde_json::Map::new();
            params.insert("includeHidden".to_string(), Value::Bool(false));
            if let Some(c) = cursor.take() {
                params.insert("cursor".to_string(), Value::String(c));
            }

            let req_id = self
                .send_request("model/list", Value::Object(params))
                .await?;
            let result = self.await_response(req_id).await?;
            models.extend(parse_model_list_entries(&result));

            match result.get("nextCursor").and_then(Value::as_str) {
                Some(next) if !next.is_empty() => cursor = Some(next.to_string()),
                _ => break,
            }
        }

        Ok(models)
    }

    async fn initialize(&mut self) -> Result<(), ProviderError> {
        let params = json!({
            "clientInfo": {
                "name": "kharness",
                "title": "kharness",
                "version": env!("CARGO_PKG_VERSION"),
            }
        });
        let req_id = self.send_request("initialize", params).await?;
        self.await_response(req_id).await?;
        self.send_notification("initialized", None).await?;
        Ok(())
    }

    pub async fn start_thread(&mut self, opts: &ThreadOptions) -> Result<String, ProviderError> {
        let mut params = serde_json::Map::new();
        params.insert(
            "cwd".to_string(),
            Value::String(opts.cwd.to_string_lossy().into_owned()),
        );
        params.insert(
            "sandbox".to_string(),
            Value::String(opts.sandbox.to_string()),
        );
        params.insert(
            "approvalPolicy".to_string(),
            Value::String(opts.approval_policy.as_str().to_string()),
        );
        params.insert("ephemeral".to_string(), Value::Bool(false));

        if let Some(model) = opts
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            params.insert("model".to_string(), Value::String(model.to_string()));
        }
        if let Some(sp) = opts
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.insert(
                "developerInstructions".to_string(),
                Value::String(sp.to_string()),
            );
        }

        let req_id = self
            .send_request("thread/start", Value::Object(params))
            .await?;
        let result = self.await_response(req_id).await?;
        let thread_id = result
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ProviderError::Protocol("thread/start response missing `thread.id`".to_string())
            })?
            .to_string();

        self.active_model = result
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| opts.model.clone());
        self.thread_id = Some(thread_id.clone());
        Ok(thread_id)
    }

    pub async fn resume_thread(
        &mut self,
        thread_id: &str,
        opts: &ThreadOptions,
    ) -> Result<String, ProviderError> {
        let mut params = serde_json::Map::new();
        params.insert(
            "threadId".to_string(),
            Value::String(thread_id.to_string()),
        );
        params.insert(
            "cwd".to_string(),
            Value::String(opts.cwd.to_string_lossy().into_owned()),
        );
        params.insert(
            "sandbox".to_string(),
            Value::String(opts.sandbox.to_string()),
        );
        params.insert(
            "approvalPolicy".to_string(),
            Value::String(opts.approval_policy.as_str().to_string()),
        );

        if let Some(model) = opts
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            params.insert("model".to_string(), Value::String(model.to_string()));
        }
        if let Some(sp) = opts
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.insert(
                "developerInstructions".to_string(),
                Value::String(sp.to_string()),
            );
        }

        let req_id = self
            .send_request("thread/resume", Value::Object(params))
            .await?;
        let result = self.await_response(req_id).await?;
        let resumed_id = result
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .unwrap_or(thread_id)
            .to_string();

        self.active_model = result
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| opts.model.clone());
        self.thread_id = Some(resumed_id.clone());
        Ok(resumed_id)
    }

    pub async fn compact_thread(&mut self) -> Result<(), ProviderError> {
        let thread_id = self
            .thread_id
            .clone()
            .ok_or_else(|| ProviderError::Protocol("no active thread to compact".to_string()))?;
        let req_id = self
            .send_request("thread/compact/start", json!({ "threadId": thread_id }))
            .await?;
        self.await_response(req_id).await?;
        Ok(())
    }

    /// Runs a single turn on the active thread with streaming events, approval prompts, and Ctrl+C interrupt.
    pub async fn run_turn(
        &mut self,
        prompt: &str,
        run_opts: TurnRunOptions<'_>,
        tx: mpsc::Sender<ProviderEvent>,
        cancel_rx: oneshot::Receiver<()>,
        mut approval_fn: impl FnMut(&str) -> bool,
    ) -> Result<TurnOutcome, ProviderError> {
        let timeout_secs = self.timeout_secs;
        let fut = self.run_turn_inner(prompt, run_opts, tx, cancel_rx, &mut approval_fn);

        match timeout_secs {
            Some(secs) => match tokio::time::timeout(Duration::from_secs(secs), fut).await {
                Ok(res) => res,
                Err(_) => Err(ProviderError::Timeout { secs }),
            },
            None => fut.await,
        }
    }

    async fn run_turn_inner(
        &mut self,
        prompt: &str,
        run_opts: TurnRunOptions<'_>,
        tx: mpsc::Sender<ProviderEvent>,
        mut cancel_rx: oneshot::Receiver<()>,
        approval_fn: &mut impl FnMut(&str) -> bool,
    ) -> Result<TurnOutcome, ProviderError> {
        let thread_id = self
            .thread_id
            .clone()
            .ok_or_else(|| ProviderError::Protocol("no active thread started".to_string()))?;

        let mut params = serde_json::Map::new();
        params.insert("threadId".to_string(), Value::String(thread_id.clone()));
        params.insert(
            "input".to_string(),
            json!([{ "type": "text", "text": prompt }]),
        );
        if let Some(model) = run_opts
            .model_override
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            params.insert("model".to_string(), Value::String(model.to_string()));
        }
        if let Some(effort) = run_opts.effort.map(str::trim).filter(|e| !e.is_empty()) {
            params.insert("effort".to_string(), Value::String(effort.to_string()));
        }
        if run_opts.disable_reasoning_summary {
            params.insert("summary".to_string(), Value::String("none".to_string()));
        }
        let auto_approve = run_opts.auto_approve;

        let start_req_id = self
            .send_request("turn/start", Value::Object(params))
            .await?;

        let mut parser = CodexAppParser::default();
        let mut turn_id: Option<String> = None;
        let mut interrupted = false;

        // First wait for turn/start response (while still handling any notifications/requests).
        while turn_id.is_none() {
            let msg = self.read_json_message().await?;
            if let Some(id_val) = msg.get("id")
                && msg.get("method").is_none()
            {
                if id_val.as_u64() == Some(start_req_id) {
                    let result = extract_rpc_result(&msg)?;
                    turn_id = result
                        .get("turn")
                        .and_then(|t| t.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if turn_id.is_none() {
                        return Err(ProviderError::Protocol(
                            "turn/start response missing `turn.id`".to_string(),
                        ));
                    }
                }
                continue;
            }

            if let Some(outcome) = self
                .handle_incoming_message(&msg, &mut parser, auto_approve, approval_fn, &tx)
                .await?
            {
                return Ok(outcome);
            }
        }

        let active_turn_id = turn_id.expect("checked above");
        let mut interrupt_deadline: Option<tokio::time::Instant> = None;

        loop {
            let line_opt = tokio::select! {
                biased;
                _ = &mut cancel_rx, if !interrupted => {
                    interrupted = true;
                    let _ = self.send_request(
                        "turn/interrupt",
                        json!({
                            "threadId": thread_id,
                            "turnId": active_turn_id,
                        }),
                    ).await;
                    interrupt_deadline = Some(tokio::time::Instant::now() + Duration::from_secs(INTERRUPT_DRAIN_SECS));
                    continue;
                }
                _ = async {
                    if let Some(deadline) = interrupt_deadline {
                        tokio::time::sleep_until(deadline).await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                }, if interrupt_deadline.is_some() => {
                    let _ = tx.send(ProviderEvent::Done).await;
                    return Ok(TurnOutcome::Interrupted);
                }
                next_line = self.stdout_lines.next_line() => {
                    next_line?
                }
            };

            let Some(line) = line_opt else {
                let status = self.child.wait().await?;
                return Err(ProviderError::ProcessFailed {
                    exit_code: status.code(),
                    stderr: "app-server closed stdout unexpectedly".to_string(),
                });
            };

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };

            if let Some(outcome) = self
                .handle_incoming_message(&msg, &mut parser, auto_approve, approval_fn, &tx)
                .await?
            {
                return Ok(outcome);
            }
        }
    }

    async fn handle_incoming_message(
        &mut self,
        msg: &Value,
        parser: &mut CodexAppParser,
        auto_approve: bool,
        approval_fn: &mut impl FnMut(&str) -> bool,
        tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<Option<TurnOutcome>, ProviderError> {
        let has_id = msg.get("id").is_some();
        let method = msg.get("method").and_then(Value::as_str);

        match (has_id, method) {
            // Server -> Client JSON-RPC Request (requires response with matching id)
            (true, Some(method)) => {
                let id = msg.get("id").cloned().unwrap_or(Value::Null);
                let params = msg.get("params").unwrap_or(&Value::Null);
                match method {
                    "item/commandExecution/requestApproval" | "item/fileChange/requestApproval" => {
                        let decision = if auto_approve {
                            "accept"
                        } else {
                            let summary = format_approval_summary(method, params);
                            if approval_fn(&summary) {
                                "accept"
                            } else {
                                "decline"
                            }
                        };
                        self.send_raw(&json!({
                            "id": id,
                            "result": { "decision": decision }
                        }))
                        .await?;
                    }
                    _ => {
                        self.send_raw(&json!({
                            "id": id,
                            "error": {
                                "code": -32601,
                                "message": format!("unsupported server request: {method}")
                            }
                        }))
                        .await?;
                    }
                }
                Ok(None)
            }
            // Server -> Client Notification
            (false, Some(method)) => {
                let params = msg.get("params").unwrap_or(&Value::Null);
                let (events, outcome) = parser.parse_notification(method, params);
                for ev in events {
                    if tx.send(ev).await.is_err() {
                        break;
                    }
                }
                Ok(outcome)
            }
            // Response to an earlier non-turn request (e.g., turn/interrupt)
            (true, None) => Ok(None),
            (false, None) => Ok(None),
        }
    }

    async fn send_request(&mut self, method: &str, params: Value) -> Result<u64, ProviderError> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_raw(&payload).await?;
        Ok(id)
    }

    async fn send_notification(
        &mut self,
        method: &str,
        params: Option<Value>,
    ) -> Result<(), ProviderError> {
        let payload = match params {
            Some(p) => json!({ "method": method, "params": p }),
            None => json!({ "method": method }),
        };
        self.send_raw(&payload).await
    }

    async fn send_raw(&mut self, value: &Value) -> Result<(), ProviderError> {
        let mut line = serde_json::to_string(value)
            .map_err(|err| ProviderError::Protocol(err.to_string()))?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_json_message(&mut self) -> Result<Value, ProviderError> {
        loop {
            let Some(line) = self.stdout_lines.next_line().await? else {
                let status = self.child.wait().await?;
                return Err(ProviderError::ProcessFailed {
                    exit_code: status.code(),
                    stderr: "app-server closed stdout before responding".to_string(),
                });
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                return Ok(val);
            }
        }
    }

    async fn await_response(&mut self, expected_id: u64) -> Result<Value, ProviderError> {
        loop {
            let msg = self.read_json_message().await?;
            if let Some(id_val) = msg.get("id")
                && msg.get("method").is_none()
                && id_val.as_u64() == Some(expected_id)
            {
                return extract_rpc_result(&msg);
            }
            if let (Some(id), Some(method)) = (msg.get("id"), msg.get("method").and_then(Value::as_str)) {
                self.send_raw(&json!({
                    "id": id,
                    "error": {
                        "code": -32601,
                        "message": format!("unsupported server request during handshake: {method}")
                    }
                }))
                .await?;
            }
        }
    }
}

fn extract_rpc_result(msg: &Value) -> Result<Value, ProviderError> {
    if let Some(err) = msg.get("error") {
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("JSON-RPC error")
            .to_string();
        return Err(ProviderError::Protocol(message));
    }
    Ok(msg.get("result").cloned().unwrap_or(Value::Null))
}

fn parse_model_list_entries(result: &Value) -> Vec<ModelInfo> {
    let Some(items) = result.get("data").and_then(Value::as_array) else {
        return Vec::new();
    };

    let mut models = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item
            .get("model")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let display_name = item
            .get("displayName")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(id)
            .to_string();
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let is_default = item
            .get("isDefault")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hidden = item.get("hidden").and_then(Value::as_bool).unwrap_or(false);

        models.push(ModelInfo {
            id: id.to_string(),
            display_name,
            description,
            is_default,
            hidden,
        });
    }
    models
}

fn format_approval_summary(method: &str, params: &Value) -> String {
    if method == "item/commandExecution/requestApproval" {
        let cmd = params
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("<command>");
        if let Some(reason) = params.get("reason").and_then(Value::as_str) {
            format!("run `{cmd}` ({reason})")
        } else {
            format!("run `{cmd}`")
        }
    } else if let Some(reason) = params.get("reason").and_then(Value::as_str) {
        format!("apply file changes ({reason})")
    } else {
        "apply file changes".to_string()
    }
}

async fn read_capped_stderr(mut stderr: ChildStderr, max_bytes: usize) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_streams_deltas_without_duplicating_item_completed() {
        let mut parser = CodexAppParser::default();

        let (e1, o1) = parser.parse_notification(
            "item/agentMessage/delta",
            &json!({"threadId": "t1", "turnId": "u1", "itemId": "i1", "delta": "Hello"}),
        );
        let (e2, o2) = parser.parse_notification(
            "item/agentMessage/delta",
            &json!({"threadId": "t1", "turnId": "u1", "itemId": "i1", "delta": " world"}),
        );
        let (e3, o3) = parser.parse_notification(
            "item/completed",
            &json!({"threadId": "t1", "turnId": "u1", "item": {"id": "i1", "type": "agentMessage", "text": "Hello world"}}),
        );

        assert_eq!(e1, vec![ProviderEvent::TextDelta { text: "Hello".into() }]);
        assert_eq!(e2, vec![ProviderEvent::TextDelta { text: " world".into() }]);
        assert!(e3.is_empty());
        assert!(o1.is_none() && o2.is_none() && o3.is_none());
    }

    #[test]
    fn parser_separates_multiple_agent_messages_and_handles_tools() {
        let mut parser = CodexAppParser::default();

        let (e1, _) = parser.parse_notification(
            "item/agentMessage/delta",
            &json!({"itemId": "i0", "delta": "Checking..."}),
        );
        let (e2, _) = parser.parse_notification(
            "item/started",
            &json!({"item": {"id": "c1", "type": "commandExecution", "command": "dir"}}),
        );
        let (e3, _) = parser.parse_notification(
            "item/completed",
            &json!({"item": {"id": "c1", "type": "commandExecution", "command": "dir", "exitCode": 0, "status": "completed"}}),
        );
        let (e4, _) = parser.parse_notification(
            "item/agentMessage/delta",
            &json!({"itemId": "i2", "delta": "Done."}),
        );

        assert_eq!(e1, vec![ProviderEvent::TextDelta { text: "Checking...".into() }]);
        assert_eq!(
            e2,
            vec![ProviderEvent::ToolCallDelta {
                id: "c1".into(),
                name: "command_execution".into(),
                arguments_delta: "dir".into(),
                status: ToolCallStatus::Started,
                exit_code: None,
            }]
        );
        assert_eq!(
            e3,
            vec![ProviderEvent::ToolCallDelta {
                id: "c1".into(),
                name: "command_execution".into(),
                arguments_delta: "dir".into(),
                status: ToolCallStatus::Completed,
                exit_code: Some(0),
            }]
        );
        assert_eq!(e4, vec![ProviderEvent::TextDelta { text: "\n\nDone.".into() }]);
    }

    #[test]
    fn parser_maps_token_usage_turn_completed_and_errors() {
        let mut parser = CodexAppParser::default();

        let (u_ev, _) = parser.parse_notification(
            "thread/tokenUsage/updated",
            &json!({
                "threadId": "t1",
                "turnId": "u1",
                "tokenUsage": {
                    "last": {
                        "inputTokens": 1200,
                        "cachedInputTokens": 400,
                        "outputTokens": 45,
                        "reasoningOutputTokens": 10,
                        "totalTokens": 1255
                    },
                    "total": {
                        "inputTokens": 2400,
                        "cachedInputTokens": 800,
                        "outputTokens": 90,
                        "reasoningOutputTokens": 20,
                        "totalTokens": 2510
                    }
                }
            }),
        );
        assert_eq!(
            u_ev,
            vec![ProviderEvent::Usage(Usage {
                input_tokens: 1200,
                cached_input_tokens: 400,
                output_tokens: 45,
                reasoning_output_tokens: 10,
            })]
        );

        let (retry_ev, _) = parser.parse_notification(
            "error",
            &json!({"willRetry": true, "error": {"message": "transient"}}),
        );
        assert!(retry_ev.is_empty());

        let (err_ev, _) = parser.parse_notification(
            "error",
            &json!({"willRetry": false, "error": {"message": "fatal"}}),
        );
        assert_eq!(
            err_ev,
            vec![ProviderEvent::Error {
                message: "fatal".into()
            }]
        );

        let (done_ev, done_out) = parser.parse_notification(
            "turn/completed",
            &json!({"threadId": "t1", "turn": {"id": "u1", "status": "completed"}}),
        );
        assert_eq!(done_ev, vec![ProviderEvent::Done]);
        assert_eq!(done_out, Some(TurnOutcome::Completed));

        let (int_ev, int_out) = parser.parse_notification(
            "turn/completed",
            &json!({"threadId": "t1", "turn": {"id": "u2", "status": "interrupted"}}),
        );
        assert_eq!(int_ev, vec![ProviderEvent::Done]);
        assert_eq!(int_out, Some(TurnOutcome::Interrupted));

        let (fail_ev, fail_out) = parser.parse_notification(
            "turn/completed",
            &json!({"threadId": "t1", "turn": {"id": "u3", "status": "failed", "error": {"message": "bad"}}}),
        );
        assert_eq!(
            fail_ev,
            vec![
                ProviderEvent::Error {
                    message: "bad".into()
                },
                ProviderEvent::Done,
            ]
        );
        assert_eq!(fail_out, Some(TurnOutcome::Failed("bad".into())));
    }

    #[tokio::test]
    #[ignore = "requires live codex app-server login"]
    async fn live_app_server_multiturn_interrupt_and_resume() {
        let mut client = CodexAppClient::spawn("codex", Some(120), true)
            .await
            .expect("spawn app-server");

        let opts = ThreadOptions {
            cwd: std::env::current_dir().unwrap(),
            sandbox: SandboxMode::ReadOnly,
            model: None,
            system_prompt: Some("Reply concisely.".into()),
            approval_policy: ApprovalPolicy::Never,
        };

        let thread_id = client.start_thread(&opts).await.expect("start_thread");

        let live_run = TurnRunOptions {
            auto_approve: true,
            disable_reasoning_summary: true,
            ..Default::default()
        };

        // Turn 1: establish secret code
        let (tx1, mut rx1) = mpsc::channel(64);
        let (_cancel_tx1, cancel_rx1) = oneshot::channel();
        let out1 = client
            .run_turn(
                "Remember this secret code: 4242. Reply only with OK.",
                live_run.clone(),
                tx1,
                cancel_rx1,
                |_| false,
            )
            .await
            .expect("turn 1");
        assert_eq!(out1, TurnOutcome::Completed);
        while rx1.try_recv().is_ok() {}

        // Turn 2: verify memory in same persistent app-server process
        let (tx2, mut rx2) = mpsc::channel(64);
        let (_cancel_tx2, cancel_rx2) = oneshot::channel();
        let out2 = client
            .run_turn(
                "What was the secret code I just gave you? Reply with just the number.",
                live_run.clone(),
                tx2,
                cancel_rx2,
                |_| false,
            )
            .await
            .expect("turn 2");
        assert_eq!(out2, TurnOutcome::Completed);
        let mut t2_text = String::new();
        while let Ok(ev) = rx2.try_recv() {
            if let ProviderEvent::TextDelta { text } = ev {
                t2_text.push_str(&text);
            }
        }
        assert!(t2_text.contains("4242"), "expected 4242 in `{t2_text}`");

        // Turn 3: interrupt mid-stream, then verify session stays alive for Turn 4
        let (tx3, mut rx3) = mpsc::channel(64);
        let (cancel_tx3, cancel_rx3) = oneshot::channel();
        let cancel_trigger = tokio::spawn(async move {
            let mut cancel_tx = Some(cancel_tx3);
            while let Some(ev) = rx3.recv().await {
                if matches!(ev, ProviderEvent::TextDelta { .. })
                    && let Some(tx) = cancel_tx.take()
                {
                    let _ = tx.send(());
                }
            }
        });
        let out3 = client
            .run_turn(
                "Write a numbered list from 1 to 100, one item per line, with a short sentence on each line.",
                live_run.clone(),
                tx3,
                cancel_rx3,
                |_| false,
            )
            .await
            .expect("turn 3");
        let _ = cancel_trigger.await;
        assert_eq!(out3, TurnOutcome::Interrupted);

        // Turn 4: follow-up turn on same client after interrupt
        let (tx4, mut rx4) = mpsc::channel(64);
        let (_cancel_tx4, cancel_rx4) = oneshot::channel();
        let out4 = client
            .run_turn(
                "Reply with literally just READY.",
                live_run.clone(),
                tx4,
                cancel_rx4,
                |_| false,
            )
            .await
            .expect("turn 4");
        assert_eq!(out4, TurnOutcome::Completed);
        while rx4.try_recv().is_ok() {}
        drop(client);

        // Turn 5: fresh client + thread/resume
        let mut client2 = CodexAppClient::spawn("codex", Some(120), true)
            .await
            .expect("spawn second app-server");
        client2
            .resume_thread(&thread_id, &opts)
            .await
            .expect("resume_thread");
        let (tx5, mut rx5) = mpsc::channel(64);
        let (_cancel_tx5, cancel_rx5) = oneshot::channel();
        let out5 = client2
            .run_turn(
                "What was the secret code from earlier? Reply with just the number.",
                live_run,
                tx5,
                cancel_rx5,
                |_| false,
            )
            .await
            .expect("turn 5");
        assert_eq!(out5, TurnOutcome::Completed);
        let mut t5_text = String::new();
        while let Ok(ev) = rx5.try_recv() {
            if let ProviderEvent::TextDelta { text } = ev {
                t5_text.push_str(&text);
            }
        }
        assert!(t5_text.contains("4242"), "expected 4242 after resume in `{t5_text}`");
    }

    #[test]
    fn parses_model_list_entries_handles_complete_and_minimal_items() {
        let payload = json!({
            "data": [
                {
                    "id": "m1",
                    "model": "gpt-5.3-codex",
                    "displayName": "GPT-5.3 Codex",
                    "description": "Balanced coding model",
                    "isDefault": true,
                    "hidden": false
                },
                {
                    "id": "gpt-5.1-codex-mini",
                    "description": "Fast lightweight model"
                }
            ],
            "nextCursor": null
        });

        let parsed = parse_model_list_entries(&payload);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].id, "gpt-5.3-codex");
        assert_eq!(parsed[0].display_name, "GPT-5.3 Codex");
        assert!(parsed[0].is_default);
        assert_eq!(parsed[1].id, "gpt-5.1-codex-mini");
        assert_eq!(parsed[1].display_name, "gpt-5.1-codex-mini");
        assert!(!parsed[1].is_default);
    }

    #[tokio::test]
    #[ignore = "requires live codex app-server login"]
    async fn live_app_server_list_and_switch_models() {
        let mut client = CodexAppClient::spawn("codex", Some(120), true)
            .await
            .expect("spawn app-server");
        let models = client.list_models().await.expect("list_models");
        assert!(
            models.len() >= 2,
            "expected at least 2 models from model/list, got {}",
            models.len()
        );
        println!("Available Codex models ({}):", models.len());
        for m in &models {
            println!("  - {} ({}) default={} hidden={}", m.id, m.display_name, m.is_default, m.hidden);
        }

        let target = models
            .iter()
            .find(|m| !m.is_default && !m.hidden)
            .or_else(|| models.first())
            .expect("at least one model");

        let opts = ThreadOptions {
            cwd: std::env::current_dir().unwrap(),
            sandbox: SandboxMode::ReadOnly,
            model: Some(target.id.clone()),
            system_prompt: Some("Reply concisely.".into()),
            approval_policy: ApprovalPolicy::Never,
        };
        client.start_thread(&opts).await.expect("start_thread");

        let (tx, mut rx) = mpsc::channel(64);
        let (_cancel_tx, cancel_rx) = oneshot::channel();
        let outcome = client
            .run_turn(
                "Reply only OK",
                TurnRunOptions {
                    model_override: Some(&target.id),
                    disable_reasoning_summary: true,
                    auto_approve: true,
                    ..Default::default()
                },
                tx,
                cancel_rx,
                |_| false,
            )
            .await
            .expect("run_turn with switched model");
        assert_eq!(outcome, TurnOutcome::Completed);
        while rx.try_recv().is_ok() {}
    }
}
