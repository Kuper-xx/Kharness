use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use reqwest::Client;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::{Child, ChildStderr, Command};
use tokio::sync::{Mutex, mpsc};

use crate::config::ProviderConfig;
use crate::provider::sse::SseParser;
use crate::provider::{
    ChatCompletionRequest, ChatCompletionResult, ChatMessage, ChatProvider, ChatRole,
    ProviderError, ProviderEvent, ToolCallRequest, Usage,
};

const DEFAULT_TIMEOUT_SECS: u64 = 60;
const DEFAULT_SERVER_STARTUP_TIMEOUT_SECS: u64 = 90;
const MAX_SERVER_STDERR_BYTES: usize = 4096;

#[derive(Debug)]
struct ManagedServer {
    child: Child,
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Streaming OpenAI-compatible HTTP/SSE provider (OpenAI API, OpenRouter, Ollama, LM Studio, llama-server, vLLM).
#[derive(Debug, Clone)]
pub struct OpenAiCompatProvider {
    client: Client,
    base_url: String,
    api_key: Option<String>,
    server_command: Option<Vec<String>>,
    server_startup_timeout_secs: u64,
    managed_server: Arc<Mutex<Option<ManagedServer>>>,
}

impl OpenAiCompatProvider {
    pub fn from_config(cfg: &ProviderConfig) -> Result<Self, ProviderError> {
        let base_url = cfg
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ProviderError::Protocol("missing `base_url` for openai_compat".into()))?
            .trim_end_matches('/')
            .to_string();

        let api_key = match cfg
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(env_name) => {
                let key = std::env::var(env_name)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| ProviderError::MissingApiKey {
                        env: env_name.to_string(),
                    })?;
                Some(key)
            }
            None => None,
        };

        let mut provider = Self::from_parts(
            base_url,
            api_key,
            cfg.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS),
        )?;
        provider.server_command = cfg.server_command.clone();
        provider.server_startup_timeout_secs = cfg
            .server_startup_timeout_secs
            .unwrap_or(DEFAULT_SERVER_STARTUP_TIMEOUT_SECS)
            .max(1);
        Ok(provider)
    }

    pub fn from_parts(
        base_url: impl Into<String>,
        api_key: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()
            .map_err(|e| ProviderError::Http(e.to_string()))?;
        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
            server_command: None,
            server_startup_timeout_secs: DEFAULT_SERVER_STARTUP_TIMEOUT_SECS,
            managed_server: Arc::new(Mutex::new(None)),
        })
    }

    /// Ensures a local server is reachable before sending a request, starting `server_command` on demand if needed.
    pub async fn ensure_server_ready(&self) -> Result<(), ProviderError> {
        let Some(argv) = self.server_command.as_deref().filter(|a| !a.is_empty()) else {
            return Ok(());
        };

        let mut guard = self.managed_server.lock().await;

        if let Some(existing) = guard.as_mut() {
            if existing.child.try_wait()?.is_none()
                && is_server_ready(&self.client, &self.base_url).await
            {
                return Ok(());
            }
            // Server exited or stopped responding cleanly; drop and respawn below.
            *guard = None;
        }

        // Reuse an externally launched server (e.g. llama-server already running on base_url).
        if is_server_ready(&self.client, &self.base_url).await {
            return Ok(());
        }

        let program = &argv[0];
        let mut cmd = Command::new(program);
        cmd.args(&argv[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(parent) = Path::new(program).parent().filter(|p| !p.as_os_str().is_empty()) {
            cmd.current_dir(parent);
        }

        let mut child = cmd.spawn().map_err(|source| ProviderError::SpawnFailed {
            binary: program.clone(),
            source,
        })?;
        let stderr_pipe = child.stderr.take();
        let stderr_buf = Arc::new(StdMutex::new(String::new()));
        if let Some(pipe) = stderr_pipe {
            let buf_clone = Arc::clone(&stderr_buf);
            tokio::spawn(drain_capped_stderr(pipe, buf_clone));
        }

        eprintln!("[local] starting server...");
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs(self.server_startup_timeout_secs);

        loop {
            if let Some(status) = child.try_wait()? {
                tokio::time::sleep(Duration::from_millis(50)).await;
                let stderr = stderr_buf.lock().map(|s| s.clone()).unwrap_or_default();
                return Err(ProviderError::ProcessFailed {
                    exit_code: status.code(),
                    stderr,
                });
            }

            if is_server_ready(&self.client, &self.base_url).await {
                *guard = Some(ManagedServer { child });
                eprintln!("[local] server ready");
                return Ok(());
            }

            if tokio::time::Instant::now() >= deadline {
                let _ = child.start_kill();
                return Err(ProviderError::Timeout {
                    secs: self.server_startup_timeout_secs,
                });
            }

            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }
}

async fn drain_capped_stderr(mut pipe: ChildStderr, out: Arc<StdMutex<String>>) {
    let mut chunk = [0u8; 1024];
    loop {
        match pipe.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if let Ok(mut guard) = out.lock()
                    && guard.len() < MAX_SERVER_STDERR_BYTES
                {
                    let text = String::from_utf8_lossy(&chunk[..n]);
                    let rem = MAX_SERVER_STDERR_BYTES - guard.len();
                    let take = text.chars().take(rem).collect::<String>();
                    guard.push_str(&take);
                }
            }
        }
    }
}

async fn is_server_ready(client: &Client, base_url: &str) -> bool {
    let trimmed = base_url.trim_end_matches('/');
    let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    let health_url = format!("{root}/health");

    if let Ok(resp) = client
        .get(&health_url)
        .timeout(Duration::from_millis(500))
        .send()
        .await
        && resp.status().is_success()
    {
        return true;
    }

    let models_url = format!("{trimmed}/models");
    matches!(
        client
            .get(&models_url)
            .timeout(Duration::from_millis(500))
            .send()
            .await,
        Ok(resp) if resp.status().is_success()
    )
}

impl ChatProvider for OpenAiCompatProvider {
    fn stream_chat<'a>(
        &'a self,
        request: ChatCompletionRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Pin<Box<dyn Future<Output = Result<ChatCompletionResult, ProviderError>> + Send + 'a>> {
        Box::pin(async move {
            self.ensure_server_ready().await?;
            let url = format!("{}/chat/completions", self.base_url);
            let body = build_openai_payload(&request);

            let mut req_builder = self.client.post(&url).json(&body);
            if let Some(key) = &self.api_key {
                req_builder = req_builder.bearer_auth(key);
            }

            let mut resp = req_builder
                .send()
                .await
                .map_err(|e| ProviderError::Http(e.to_string()))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                let msg = format!("HTTP {status}: {}", err_body.trim());
                let _ = tx.send(ProviderEvent::Error { message: msg.clone() }).await;
                return Err(ProviderError::Http(msg));
            }

            let mut sse = SseParser::default();
            let mut text = String::new();
            let mut tool_calls_map: BTreeMap<usize, ToolCallRequest> = BTreeMap::new();
            let mut usage: Option<Usage> = None;

            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| ProviderError::Http(e.to_string()))?
            {
                for ev in sse.feed(&chunk) {
                    process_openai_sse_data(&ev.data, &mut text, &mut tool_calls_map, &mut usage, &tx)
                        .await?;
                }
            }

            for ev in sse.finish() {
                process_openai_sse_data(&ev.data, &mut text, &mut tool_calls_map, &mut usage, &tx)
                    .await?;
            }

            Ok(ChatCompletionResult {
                text,
                tool_calls: tool_calls_map.into_values().collect(),
                usage,
            })
        })
    }
}

fn build_openai_payload(req: &ChatCompletionRequest) -> Value {
    let messages: Vec<Value> = req.messages.iter().map(message_to_openai_json).collect();

    let mut payload = serde_json::Map::new();
    payload.insert("model".to_string(), Value::String(req.model.clone()));
    payload.insert("messages".to_string(), Value::Array(messages));
    payload.insert("stream".to_string(), Value::Bool(true));
    payload.insert(
        "stream_options".to_string(),
        json!({ "include_usage": true }),
    );
    if let Some(temp) = req.temperature {
        payload.insert("temperature".to_string(), json!(temp));
    }
    if let Some(max_tokens) = req.max_tokens {
        payload.insert("max_tokens".to_string(), json!(max_tokens));
    }
    if let Some(effort) = req
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        payload.insert(
            "reasoning_effort".to_string(),
            Value::String(effort.to_string()),
        );
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    }
                })
            })
            .collect();
        payload.insert("tools".to_string(), Value::Array(tools));
    }

    Value::Object(payload)
}

fn message_to_openai_json(msg: &ChatMessage) -> Value {
    match msg.role {
        ChatRole::System => json!({ "role": "system", "content": msg.content }),
        ChatRole::User => json!({ "role": "user", "content": msg.content }),
        ChatRole::Assistant => {
            if msg.tool_calls.is_empty() {
                json!({ "role": "assistant", "content": msg.content })
            } else {
                let calls: Vec<Value> = msg
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                let content_val = if msg.content.is_empty() {
                    Value::Null
                } else {
                    Value::String(msg.content.clone())
                };
                json!({
                    "role": "assistant",
                    "content": content_val,
                    "tool_calls": calls,
                })
            }
        }
        ChatRole::Tool => json!({
            "role": "tool",
            "tool_call_id": msg.tool_call_id.as_deref().unwrap_or(""),
            "content": msg.content,
        }),
    }
}

async fn process_openai_sse_data(
    raw_data: &str,
    text: &mut String,
    tool_calls_map: &mut BTreeMap<usize, ToolCallRequest>,
    usage_out: &mut Option<Usage>,
    tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), ProviderError> {
    let trimmed = raw_data.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return Ok(());
    }

    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return Ok(());
    };

    if let Some(err_obj) = val.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("OpenAI stream error")
            .to_string();
        let _ = tx.send(ProviderEvent::Error { message: msg.clone() }).await;
        return Err(ProviderError::Protocol(msg));
    }

    if let Some(u_obj) = val.get("usage").filter(|u| u.is_object()) {
        let parsed = Usage {
            input_tokens: u_obj.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            cached_input_tokens: u_obj
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
            output_tokens: u_obj
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            reasoning_output_tokens: u_obj
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
        };
        *usage_out = Some(parsed.clone());
        let _ = tx.send(ProviderEvent::Usage(parsed)).await;
    }

    if let Some(choices) = val.get("choices").and_then(Value::as_array)
        && let Some(first) = choices.first()
        && let Some(delta) = first.get("delta")
    {
        if let Some(chunk_text) = delta.get("content").and_then(Value::as_str)
            && !chunk_text.is_empty()
        {
            text.push_str(chunk_text);
            let _ = tx
                .send(ProviderEvent::TextDelta {
                    text: chunk_text.to_string(),
                })
                .await;
        }

        if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tc_arr {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = tool_calls_map.entry(idx).or_insert_with(|| ToolCallRequest {
                    id: format!("call_{idx}"),
                    name: String::new(),
                    arguments: String::new(),
                });
                if let Some(id) = tc.get("id").and_then(Value::as_str)
                    && !id.is_empty()
                {
                    entry.id = id.to_string();
                }
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str)
                        && !name.is_empty()
                    {
                        entry.name = name.to_string();
                    }
                    if let Some(args_delta) = func.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(args_delta);
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn streams_text_tool_calls_and_usage_from_mock_sse_server() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;

            let sse_body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"world\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":12}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider =
            OpenAiCompatProvider::from_parts(format!("http://{addr}/v1"), None, 10).unwrap();
        let (tx, mut rx) = mpsc::channel(32);
        let res = provider
            .stream_chat(
                ChatCompletionRequest {
                    model: "qwen2.5-coder:7b".into(),
                    messages: vec![ChatMessage::user("hi")],
                    tools: Vec::new(),
                    temperature: Some(0.1),
                    max_tokens: None,
                    reasoning_effort: None,
                },
                tx,
            )
            .await
            .expect("stream_chat succeeds");

        server.await.unwrap();

        assert_eq!(res.text, "Hello world");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].id, "call_1");
        assert_eq!(res.tool_calls[0].name, "read");
        assert_eq!(res.tool_calls[0].arguments, "{\"path\":\"Cargo.toml\"}");
        assert_eq!(
            res.usage,
            Some(Usage {
                input_tokens: 50,
                cached_input_tokens: 0,
                output_tokens: 12,
                reasoning_output_tokens: 0,
            })
        );

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(events.contains(&ProviderEvent::TextDelta {
            text: "Hello ".into()
        }));
        assert!(events.contains(&ProviderEvent::TextDelta {
            text: "world".into()
        }));
    }

    #[tokio::test]
    async fn ensure_server_ready_reuses_already_running_server_without_spawning() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf).await;
            let body = r#"{"status":"ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let cfg = ProviderConfig {
            kind: crate::config::ProviderKind::OpenaiCompat,
            binary: None,
            sandbox: None,
            base_url: Some(format!("http://{addr}/v1")),
            api_key_env: None,
            timeout_secs: Some(10),
            server_command: Some(vec!["nonexistent-binary-should-not-run".to_string()]),
            server_startup_timeout_secs: Some(2),
        };
        let provider = OpenAiCompatProvider::from_config(&cfg).unwrap();
        provider
            .ensure_server_ready()
            .await
            .expect("should reuse running mock server instead of spawning binary");

        server.await.unwrap();
    }
}
