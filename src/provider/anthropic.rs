use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::config::ProviderConfig;
use crate::provider::sse::SseParser;
use crate::provider::{
    ChatCompletionRequest, ChatCompletionResult, ChatProvider, ChatRole, ProviderError,
    ProviderEvent, ToolCallRequest, Usage,
};

const DEFAULT_ANTHROPIC_URL: &str = "https://api.anthropic.com";
const DEFAULT_ANTHROPIC_KEY_ENV: &str = "ANTHROPIC_API_KEY";
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Native Anthropic `/v1/messages` HTTP/SSE provider with prompt caching support.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    client: Client,
    base_url: String,
    api_key: String,
}

impl AnthropicProvider {
    pub fn from_config(cfg: &ProviderConfig) -> Result<Self, ProviderError> {
        let base_url = cfg
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_ANTHROPIC_URL)
            .trim_end_matches('/')
            .to_string();

        let env_name = cfg
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_ANTHROPIC_KEY_ENV);

        let api_key = std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| ProviderError::MissingApiKey {
                env: env_name.to_string(),
            })?;

        Self::from_parts(
            base_url,
            api_key,
            cfg.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS),
        )
    }

    pub fn from_parts(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        timeout_secs: u64,
    ) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()
            .map_err(|e| ProviderError::Http(e.to_string()))?;
        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
        })
    }
}

impl ChatProvider for AnthropicProvider {
    fn stream_chat<'a>(
        &'a self,
        request: ChatCompletionRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Pin<Box<dyn Future<Output = Result<ChatCompletionResult, ProviderError>> + Send + 'a>> {
        Box::pin(async move {
            let url = format!("{}/v1/messages", self.base_url);
            let body = build_anthropic_payload(&request);

            let mut resp = self
                .client
                .post(&url)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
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
            let mut state = AnthropicStreamState::default();

            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| ProviderError::Http(e.to_string()))?
            {
                for ev in sse.feed(&chunk) {
                    state
                        .handle_sse_event(ev.event.as_deref(), &ev.data, &tx)
                        .await?;
                }
            }

            for ev in sse.finish() {
                state
                    .handle_sse_event(ev.event.as_deref(), &ev.data, &tx)
                    .await?;
            }

            let usage = if state.saw_usage {
                let _ = tx.send(ProviderEvent::Usage(state.usage.clone())).await;
                Some(state.usage)
            } else {
                None
            };

            Ok(ChatCompletionResult {
                text: state.text,
                tool_calls: state.tool_calls.into_values().collect(),
                usage,
            })
        })
    }
}

fn build_anthropic_payload(req: &ChatCompletionRequest) -> Value {
    let mut system_blocks = Vec::new();
    let mut messages: Vec<Value> = Vec::new();
    let mut pending_tool_results: Vec<Value> = Vec::new();

    for msg in &req.messages {
        if msg.role != ChatRole::Tool && !pending_tool_results.is_empty() {
            messages.push(json!({
                "role": "user",
                "content": std::mem::take(&mut pending_tool_results),
            }));
        }

        match msg.role {
            ChatRole::System => {
                if !msg.content.trim().is_empty() {
                    system_blocks.push(json!({
                        "type": "text",
                        "text": msg.content,
                        "cache_control": { "type": "ephemeral" }
                    }));
                }
            }
            ChatRole::User => {
                messages.push(json!({
                    "role": "user",
                    "content": msg.content,
                }));
            }
            ChatRole::Assistant => {
                let mut blocks = Vec::new();
                if !msg.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": msg.content }));
                }
                for tc in &msg.tool_calls {
                    let parsed_input = serde_json::from_str::<Value>(&tc.arguments)
                        .unwrap_or_else(|_| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": parsed_input,
                    }));
                }
                messages.push(json!({
                    "role": "assistant",
                    "content": blocks,
                }));
            }
            ChatRole::Tool => {
                pending_tool_results.push(json!({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id.as_deref().unwrap_or(""),
                    "content": msg.content,
                }));
            }
        }
    }

    if !pending_tool_results.is_empty() {
        messages.push(json!({
            "role": "user",
            "content": pending_tool_results,
        }));
    }

    let mut payload = serde_json::Map::new();
    payload.insert("model".to_string(), Value::String(req.model.clone()));
    payload.insert(
        "max_tokens".to_string(),
        json!(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
    );
    payload.insert("stream".to_string(), Value::Bool(true));
    payload.insert("messages".to_string(), Value::Array(messages));
    if !system_blocks.is_empty() {
        payload.insert("system".to_string(), Value::Array(system_blocks));
    }
    if let Some(temp) = req.temperature {
        payload.insert("temperature".to_string(), json!(temp));
    }
    if !req.tools.is_empty() {
        let last_idx = req.tools.len() - 1;
        let tools: Vec<Value> = req
            .tools
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let mut tool_obj = json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters_schema,
                });
                if idx == last_idx
                    && let Some(map) = tool_obj.as_object_mut()
                {
                    map.insert(
                        "cache_control".to_string(),
                        json!({ "type": "ephemeral" }),
                    );
                }
                tool_obj
            })
            .collect();
        payload.insert("tools".to_string(), Value::Array(tools));
    }

    Value::Object(payload)
}

#[derive(Default)]
struct AnthropicStreamState {
    text: String,
    tool_calls: BTreeMap<usize, ToolCallRequest>,
    usage: Usage,
    saw_usage: bool,
}

impl AnthropicStreamState {
    async fn handle_sse_event(
        &mut self,
        event_name: Option<&str>,
        raw_data: &str,
        tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), ProviderError> {
        let trimmed = raw_data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            return Ok(());
        };

        let kind = event_name
            .or_else(|| val.get("type").and_then(Value::as_str))
            .unwrap_or("");

        match kind {
            "message_start" => {
                if let Some(u) = val.get("message").and_then(|m| m.get("usage")) {
                    self.saw_usage = true;
                    self.usage.input_tokens =
                        u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    self.usage.cached_input_tokens = u
                        .get("cache_read_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    self.usage.output_tokens =
                        u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                }
            }
            "content_block_start" => {
                let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(block) = val.get("content_block")
                    && block.get("type").and_then(Value::as_str) == Some("tool_use")
                {
                    let id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    self.tool_calls.insert(
                        idx,
                        ToolCallRequest {
                            id,
                            name,
                            arguments: String::new(),
                        },
                    );
                }
            }
            "content_block_delta" => {
                let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(delta) = val.get("delta") {
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                self.text.push_str(t);
                                let _ = tx
                                    .send(ProviderEvent::TextDelta {
                                        text: t.to_string(),
                                    })
                                    .await;
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(partial) =
                                delta.get("partial_json").and_then(Value::as_str)
                                && let Some(tc) = self.tool_calls.get_mut(&idx)
                            {
                                tc.arguments.push_str(partial);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "message_delta" => {
                if let Some(u) = val.get("usage") {
                    self.saw_usage = true;
                    if let Some(out) = u.get("output_tokens").and_then(Value::as_u64) {
                        self.usage.output_tokens = out;
                    }
                }
            }
            "error" => {
                let msg = val
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("Anthropic stream error")
                    .to_string();
                let _ = tx.send(ProviderEvent::Error { message: msg.clone() }).await;
                return Err(ProviderError::Protocol(msg));
            }
            _ => {}
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ChatMessage;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn streams_text_tool_use_and_usage_from_mock_anthropic_server() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;

            let sse_body = concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":80,\"cache_read_input_tokens\":30,\"output_tokens\":1}}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Checking \"}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"search\",\"input\":{}}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"query\\\":\\\"main\\\"}\"}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":22}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider =
            AnthropicProvider::from_parts(format!("http://{addr}"), "test-key", 10).unwrap();
        let (tx, _rx) = mpsc::channel(32);
        let res = provider
            .stream_chat(
                ChatCompletionRequest {
                    model: "claude-sonnet".into(),
                    messages: vec![
                        ChatMessage::system("Be concise."),
                        ChatMessage::user("search main"),
                    ],
                    tools: Vec::new(),
                    temperature: None,
                    max_tokens: None,
                    reasoning_effort: None,
                },
                tx,
            )
            .await
            .expect("anthropic stream_chat succeeds");

        server.await.unwrap();

        assert_eq!(res.text, "Checking ");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].id, "toolu_1");
        assert_eq!(res.tool_calls[0].name, "search");
        assert_eq!(res.tool_calls[0].arguments, "{\"query\":\"main\"}");
        assert_eq!(
            res.usage,
            Some(Usage {
                input_tokens: 80,
                cached_input_tokens: 30,
                output_tokens: 22,
                reasoning_output_tokens: 0,
            })
        );
    }
}
