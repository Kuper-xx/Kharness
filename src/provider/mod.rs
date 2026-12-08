pub mod anthropic;
pub mod codex_app;
pub mod codex_exec;
pub mod openai;
pub mod sse;

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use serde::Serialize;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::config::{ProviderKind, ResolvedConfig, SandboxMode};
use crate::tools::ToolSpec;

/// Token usage reported by a provider at turn completion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_output_tokens: u64,
}

/// Lifecycle state of an emitted tool execution/call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallStatus {
    Started,
    InProgress,
    Completed,
    Failed,
}

/// Normalized streaming event emitted by all LLM/agent providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProviderEvent {
    SessionStarted {
        session_id: String,
    },
    TextDelta {
        text: String,
    },
    ToolCallDelta {
        id: String,
        name: String,
        arguments_delta: String,
        status: ToolCallStatus,
        exit_code: Option<i32>,
    },
    Usage(Usage),
    Done,
    Error {
        message: String,
    },
}

/// Input parameters for a single CLI-backed provider turn.
#[derive(Debug, Clone)]
pub struct TurnRequest {
    pub prompt: String,
    pub stdin_context: Option<String>,
    pub system_prompt: Option<String>,
    pub model: Option<String>,
    pub sandbox: SandboxMode,
    pub cwd: PathBuf,
    pub minimal_context: bool,
    pub reasoning_effort: Option<String>,
}

/// Message role in a native HTTP/SSE chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Assembled tool invocation requested by an LLM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Chat message exchanged with native HTTP/SSE providers.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCallRequest>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Request sent to a native `ChatProvider`.
#[derive(Debug, Clone)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSpec>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
}

/// Assembled response returned by `ChatProvider::stream_chat`.
#[derive(Debug, Clone, Default)]
pub struct ChatCompletionResult {
    pub text: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub usage: Option<Usage>,
}

/// Errors produced while starting or running a provider turn.
#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("failed to spawn provider binary `{binary}`: {source}")]
    SpawnFailed {
        binary: String,
        #[source]
        source: std::io::Error,
    },

    #[error("provider I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("provider kind `{kind}` does not support this execution path")]
    UnsupportedProvider { kind: ProviderKind },

    #[error("provider process exited with code {exit_code:?}{}", format_stderr(.stderr))]
    ProcessFailed {
        exit_code: Option<i32>,
        stderr: String,
    },

    #[error("provider timed out after {secs}s")]
    Timeout { secs: u64 },

    #[error("provider protocol error: {0}")]
    Protocol(String),

    #[error("HTTP request error: {0}")]
    Http(String),

    #[error("missing API key in environment variable `{env}`")]
    MissingApiKey { env: String },

    #[error("provider `{provider}` requires a model name (set `model` in profile or pass `--model`)")]
    MissingModel { provider: String },
}

fn format_stderr(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!(": {trimmed}")
    }
}

/// Pluggable backend interface for CLI-backed turns (`codex exec`).
pub trait Provider: Send + Sync {
    fn stream_turn<'a>(
        &'a self,
        request: TurnRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProviderError>> + Send + 'a>>;
}

/// Native streaming chat completion provider (`openai_compat`, `anthropic`).
pub trait ChatProvider: Send + Sync {
    fn stream_chat<'a>(
        &'a self,
        request: ChatCompletionRequest,
        tx: mpsc::Sender<ProviderEvent>,
    ) -> Pin<Box<dyn Future<Output = Result<ChatCompletionResult, ProviderError>> + Send + 'a>>;
}

/// Constructs the CLI-backed `Provider` implementation.
pub fn build_provider(resolved: &ResolvedConfig) -> Result<Box<dyn Provider>, ProviderError> {
    match resolved.provider.kind {
        ProviderKind::CodexCli => Ok(Box::new(codex_exec::CodexExecProvider::from_config(
            &resolved.provider,
        ))),
        kind @ (ProviderKind::OpenaiCompat | ProviderKind::Anthropic) => {
            Err(ProviderError::UnsupportedProvider { kind })
        }
    }
}

/// Constructs a native HTTP/SSE `ChatProvider` for `openai_compat` or `anthropic`.
pub fn build_chat_provider(
    resolved: &ResolvedConfig,
) -> Result<Box<dyn ChatProvider>, ProviderError> {
    match resolved.provider.kind {
        ProviderKind::OpenaiCompat => Ok(Box::new(openai::OpenAiCompatProvider::from_config(
            &resolved.provider,
        )?)),
        ProviderKind::Anthropic => Ok(Box::new(anthropic::AnthropicProvider::from_config(
            &resolved.provider,
        )?)),
        ProviderKind::CodexCli => Err(ProviderError::UnsupportedProvider {
            kind: ProviderKind::CodexCli,
        }),
    }
}
