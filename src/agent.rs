use std::collections::HashSet;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinSet;

use crate::config::ResolvedConfig;
use crate::provider::{
    ChatCompletionRequest, ChatMessage, ChatProvider, ChatRole, ProviderError, ProviderEvent,
    ToolCallRequest, ToolCallStatus, Usage,
};
use crate::session::Role;
use crate::tools::{ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSpec, truncate_head_tail};

const MINIMAL_TOOLS_HINT: &str = "Tools: use search(files_only=true) to locate files, read small ranges, web_search for live/internet info, web_fetch for URLs, exec for commands, reply concisely.";

/// Token and pruning budget settings controlling `AgentSession`.
#[derive(Debug, Clone)]
pub struct AgentBudgetConfig {
    pub max_steps: usize,
    pub max_context_tokens: usize,
    pub max_output_tokens: Option<u32>,
    pub prune_tool_outputs: bool,
    pub keep_recent_tool_outputs: usize,
    pub compact_threshold_pct: u8,
    pub compact_keep_recent: usize,
    pub minimal_context: bool,
    pub reasoning_effort: Option<String>,
}

impl Default for AgentBudgetConfig {
    fn default() -> Self {
        Self {
            max_steps: 12,
            max_context_tokens: 16_000,
            max_output_tokens: Some(2048),
            prune_tool_outputs: true,
            keep_recent_tool_outputs: 2,
            compact_threshold_pct: 75,
            compact_keep_recent: 4,
            minimal_context: true,
            reasoning_effort: None,
        }
    }
}

impl AgentBudgetConfig {
    pub fn from_resolved(resolved: &ResolvedConfig) -> Self {
        Self {
            max_steps: resolved.config.agent.max_steps.max(1),
            max_context_tokens: resolved.max_context_tokens.max(256),
            max_output_tokens: resolved.max_output_tokens,
            prune_tool_outputs: resolved.config.agent.prune_tool_outputs,
            keep_recent_tool_outputs: resolved.config.agent.keep_recent_tool_outputs,
            compact_threshold_pct: resolved.config.agent.compact_threshold_pct.clamp(20, 95),
            compact_keep_recent: resolved.config.agent.compact_keep_recent.max(1),
            minimal_context: resolved.config.agent.minimal_context,
            reasoning_effort: resolved.reasoning_effort.clone(),
        }
    }
}

/// Live context-usage and token-saving metrics for a native `AgentSession`.
#[derive(Debug, Clone, Default)]
pub struct AgentContextStats {
    pub estimated_tokens: usize,
    pub pruned_tool_outputs: usize,
    pub saved_bytes_from_pruning: usize,
    pub last_reported_input_tokens: Option<u64>,
}

/// Summary returned by a completed or interrupted native agent turn.
#[derive(Debug, Clone, Default)]
pub struct AgentTurnOutput {
    pub text: String,
    pub usage: Option<Usage>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub steps: usize,
    pub interrupted: bool,
}

/// Stateful native conversation loop (`prompt -> stream -> tool calls -> repeat`).
#[derive(Debug, Clone)]
pub struct AgentSession {
    messages: Vec<ChatMessage>,
    budget: AgentBudgetConfig,
    pruned_tool_outputs: usize,
    saved_bytes_from_pruning: usize,
    last_reported_input_tokens: Option<u64>,
}

impl AgentSession {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(
        system_prompt: Option<&str>,
        max_steps: usize,
        max_context_tokens: usize,
    ) -> Self {
        let budget = AgentBudgetConfig {
            max_steps: max_steps.max(1),
            max_context_tokens: max_context_tokens.max(1),
            ..Default::default()
        };
        Self::with_budget(system_prompt, budget)
    }

    pub fn with_budget(system_prompt: Option<&str>, budget: AgentBudgetConfig) -> Self {
        let mut messages = Vec::new();
        if let Some(sp) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
            messages.push(ChatMessage::system(sp));
        }
        Self {
            messages,
            budget: AgentBudgetConfig {
                max_steps: budget.max_steps.max(1),
                max_context_tokens: budget.max_context_tokens.max(1),
                ..budget
            },
            pruned_tool_outputs: 0,
            saved_bytes_from_pruning: 0,
            last_reported_input_tokens: None,
        }
    }

    pub fn from_history_with_budget(
        system_prompt: Option<&str>,
        turns: &[(Role, String)],
        budget: AgentBudgetConfig,
    ) -> Self {
        let mut session = Self::with_budget(system_prompt, budget);
        for (role, content) in turns {
            match role {
                Role::User => session.messages.push(ChatMessage::user(content)),
                Role::Assistant => {
                    session
                        .messages
                        .push(ChatMessage::assistant(content, Vec::new()));
                }
            }
        }
        session
    }

    pub fn update_budget(&mut self, budget: AgentBudgetConfig) {
        self.budget = AgentBudgetConfig {
            max_steps: budget.max_steps.max(1),
            max_context_tokens: budget.max_context_tokens.max(1),
            ..budget
        };
    }

    pub fn stats(&self) -> AgentContextStats {
        AgentContextStats {
            estimated_tokens: self.estimated_tokens(),
            pruned_tool_outputs: self.pruned_tool_outputs,
            saved_bytes_from_pruning: self.saved_bytes_from_pruning,
            last_reported_input_tokens: self.last_reported_input_tokens,
        }
    }

    /// Estimates context tokens conservatively (~3 chars/token) across active messages.
    pub fn estimated_tokens(&self) -> usize {
        self.messages
            .iter()
            .map(|m| {
                4 + estimate_str_tokens(&m.content)
                    + m.tool_calls
                        .iter()
                        .map(|tc| 6 + estimate_str_tokens(&tc.name) + estimate_str_tokens(&tc.arguments))
                        .sum::<usize>()
            })
            .sum()
    }

    /// Compacts older non-system messages when estimated tokens exceed `max_context_tokens`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn compact_if_needed(&mut self) -> bool {
        if self.estimated_tokens() <= self.budget.max_context_tokens {
            return false;
        }
        self.compact_now(self.budget.compact_keep_recent) > 0
    }

    /// Compacts earlier non-system turns into a short summary, keeping at least `keep_recent` messages.
    pub fn compact_now(&mut self, keep_recent: usize) -> usize {
        let start_idx = usize::from(
            self.messages
                .first()
                .is_some_and(|m| m.role == ChatRole::System),
        );
        let non_system_len = self.messages.len().saturating_sub(start_idx);
        if non_system_len <= keep_recent {
            return 0;
        }

        let mut split_idx = self.messages.len() - keep_recent;
        // Avoid leaving orphaned tool results without their preceding assistant tool_calls.
        while split_idx > start_idx && self.messages[split_idx].role == ChatRole::Tool {
            split_idx -= 1;
        }
        if split_idx <= start_idx {
            return 0;
        }

        let compacted: Vec<ChatMessage> = self.messages.drain(start_idx..split_idx).collect();
        let removed_count = compacted.len();
        let mut summary_parts = Vec::new();
        for msg in compacted.iter().take(6) {
            let role_tag = match msg.role {
                ChatRole::System => "sys",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
                ChatRole::Tool => "tool",
            };
            let snippet: String = msg
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(100)
                .collect();
            if !snippet.is_empty() {
                summary_parts.push(format!("{role_tag}: {snippet}"));
            }
        }
        let summary_msg = ChatMessage::user(format!(
            "[Earlier context compacted ({removed_count} messages): {}]",
            summary_parts.join(" | ")
        ));
        self.messages.insert(start_idx, summary_msg);
        removed_count
    }

    fn prune_old_tool_outputs(&mut self, keep_recent: usize) {
        let tool_indices: Vec<usize> = self
            .messages
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m.role == ChatRole::Tool).then_some(i))
            .collect();

        if tool_indices.len() <= keep_recent {
            return;
        }

        let prune_upto = tool_indices.len() - keep_recent;
        for &idx in &tool_indices[..prune_upto] {
            let orig_len = self.messages[idx].content.len();
            if orig_len <= 180 || self.messages[idx].content.starts_with("[pruned tool output:") {
                continue;
            }
            let call_id = self.messages[idx].tool_call_id.clone();
            let label = call_id
                .as_deref()
                .and_then(|cid| self.describe_tool_call(idx, cid))
                .unwrap_or_else(|| "tool".to_string());
            let stub = format!("[pruned tool output: {label} · {orig_len}B; re-call if needed]");
            if stub.len() < orig_len {
                self.saved_bytes_from_pruning += orig_len - stub.len();
                self.pruned_tool_outputs += 1;
                self.messages[idx].content = stub;
            }
        }
    }

    fn describe_tool_call(&self, before_idx: usize, call_id: &str) -> Option<String> {
        for msg in self.messages[..before_idx].iter().rev() {
            if msg.role != ChatRole::Assistant {
                continue;
            }
            if let Some(tc) = msg.tool_calls.iter().find(|tc| tc.id == call_id) {
                let target = extract_concise_target(&tc.arguments);
                return Some(match target {
                    Some(t) => format!("{}({t})", tc.name),
                    None => tc.name.clone(),
                });
            }
        }
        None
    }

    fn enforce_pre_request_budget(&mut self, tools_tokens: usize) -> usize {
        let max_ctx = self.budget.max_context_tokens.max(256);
        let reserved_out = (self.budget.max_output_tokens.unwrap_or(1024) as usize).min(max_ctx / 3);
        let hard_budget = max_ctx.saturating_sub(reserved_out).max(256);
        let soft_budget =
            (hard_budget * usize::from(self.budget.compact_threshold_pct) / 100).max(256);

        if self.budget.prune_tool_outputs {
            self.prune_old_tool_outputs(self.budget.keep_recent_tool_outputs);
        }

        if self.estimated_tokens() + tools_tokens > soft_budget {
            self.compact_now(self.budget.compact_keep_recent);
        }

        if self.estimated_tokens() + tools_tokens > hard_budget {
            self.prune_old_tool_outputs(1);
            if self.estimated_tokens() + tools_tokens > hard_budget {
                self.compact_now(2);
            }
            while self.estimated_tokens() + tools_tokens > hard_budget {
                let Some((longest_idx, cur_len)) = self
                    .messages
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.role == ChatRole::Tool && m.content.len() > 256)
                    .max_by_key(|(_, m)| m.content.len())
                    .map(|(i, m)| (i, m.content.len()))
                else {
                    break;
                };
                let excess_tokens = (self.estimated_tokens() + tools_tokens) - hard_budget;
                let new_cap = cur_len.saturating_sub(excess_tokens * 3 + 64).max(160);
                let orig = &self.messages[longest_idx].content;
                let (truncated, _) = truncate_head_tail(orig, new_cap);
                self.messages[longest_idx].content = truncated;
            }
        }

        hard_budget
    }

    fn build_request_messages(&self, include_tools_hint: bool) -> Vec<ChatMessage> {
        let mut out = self.messages.clone();
        if include_tools_hint {
            if let Some(sys) = out.first_mut().filter(|m| m.role == ChatRole::System) {
                if !sys.content.contains(MINIMAL_TOOLS_HINT) {
                    if !sys.content.is_empty() {
                        sys.content.push_str("\n\n");
                    }
                    sys.content.push_str(MINIMAL_TOOLS_HINT);
                }
            } else {
                out.insert(0, ChatMessage::system(MINIMAL_TOOLS_HINT));
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_turn(
        &mut self,
        user_prompt: &str,
        model: &str,
        temperature: Option<f32>,
        provider: &dyn ChatProvider,
        registry: Arc<ToolRegistry>,
        tool_ctx: &ToolContext,
        tx: mpsc::Sender<ProviderEvent>,
        mut cancel_rx: oneshot::Receiver<()>,
        mut confirm_fn: impl FnMut(&str) -> bool,
    ) -> Result<AgentTurnOutput, ProviderError> {
        self.messages.push(ChatMessage::user(user_prompt));

        let tools_spec = if self.budget.minimal_context {
            registry.list_for_sandbox(tool_ctx.sandbox)
        } else {
            registry.list()
        };
        let include_tools_hint = self.budget.minimal_context && !tools_spec.is_empty();
        let tools_tokens =
            estimate_tools_tokens(&tools_spec) + if include_tools_hint { 32 } else { 0 };

        let mut accumulated_text = String::new();
        let mut total_usage: Option<Usage> = None;
        let mut steps = 0usize;
        let mut seen_calls: HashSet<(String, String)> = HashSet::new();

        for step in 0..self.budget.max_steps {
            steps = step + 1;
            let hard_budget = self.enforce_pre_request_budget(tools_tokens);

            let req = ChatCompletionRequest {
                model: model.to_string(),
                messages: self.build_request_messages(include_tools_hint),
                tools: tools_spec.clone(),
                temperature,
                max_tokens: self.budget.max_output_tokens,
                reasoning_effort: self.budget.reasoning_effort.clone(),
            };

            let result = tokio::select! {
                biased;
                _ = &mut cancel_rx => {
                    let _ = tx.send(ProviderEvent::Done).await;
                    return Ok(AgentTurnOutput {
                        text: accumulated_text,
                        usage: total_usage,
                        steps,
                        interrupted: true,
                    });
                }
                res = provider.stream_chat(req, tx.clone()) => res?,
            };

            if !result.text.is_empty() {
                if !accumulated_text.is_empty() {
                    accumulated_text.push_str("\n\n");
                }
                accumulated_text.push_str(&result.text);
            }
            if let Some(u) = &result.usage {
                self.last_reported_input_tokens = Some(u.input_tokens);
                let agg = total_usage.get_or_insert_with(Usage::default);
                agg.input_tokens = agg.input_tokens.saturating_add(u.input_tokens);
                agg.cached_input_tokens = agg
                    .cached_input_tokens
                    .saturating_add(u.cached_input_tokens);
                agg.output_tokens = agg.output_tokens.saturating_add(u.output_tokens);
                agg.reasoning_output_tokens = agg
                    .reasoning_output_tokens
                    .saturating_add(u.reasoning_output_tokens);
            }

            if result.tool_calls.is_empty() {
                self.messages
                    .push(ChatMessage::assistant(result.text, Vec::new()));
                let _ = tx.send(ProviderEvent::Done).await;
                return Ok(AgentTurnOutput {
                    text: accumulated_text,
                    usage: total_usage,
                    steps,
                    interrupted: false,
                });
            }

            self.messages.push(ChatMessage::assistant(
                result.text.clone(),
                result.tool_calls.clone(),
            ));

            // Dynamic per-step cap based on remaining context headroom.
            let used_tokens = self.estimated_tokens() + tools_tokens;
            let remaining_tokens = hard_budget.saturating_sub(used_tokens);
            let per_call_cap = ((remaining_tokens.saturating_mul(3))
                / result.tool_calls.len().max(1))
            .clamp(512, tool_ctx.max_output_bytes.max(64));
            let step_tool_ctx = ToolContext {
                max_output_bytes: per_call_cap,
                ..tool_ctx.clone()
            };

            let mut to_execute: Vec<(usize, ToolCallRequest)> = Vec::new();
            let mut slot_outcomes: Vec<Option<Result<ToolOutput, ToolError>>> =
                (0..result.tool_calls.len()).map(|_| None).collect();

            for (idx, tc) in result.tool_calls.iter().enumerate() {
                let key = canonical_tool_key(&tc.name, &tc.arguments);
                if !seen_calls.insert(key) {
                    let msg = format!(
                        "[duplicate call skipped: {} already ran with identical args this turn; reuse prior result or change arguments]",
                        tc.name
                    );
                    let _ = tx
                        .send(ProviderEvent::ToolCallDelta {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_delta: tc.arguments.clone(),
                            status: ToolCallStatus::Completed,
                            exit_code: Some(0),
                        })
                        .await;
                    slot_outcomes[idx] = Some(Ok(ToolOutput {
                        content: msg,
                        exit_code: Some(0),
                        truncated: false,
                        is_error: false,
                    }));
                    continue;
                }

                let _ = tx
                    .send(ProviderEvent::ToolCallDelta {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments_delta: tc.arguments.clone(),
                        status: ToolCallStatus::Started,
                        exit_code: None,
                    })
                    .await;
                to_execute.push((idx, tc.clone()));
            }

            if !to_execute.is_empty() {
                let exec_calls: Vec<ToolCallRequest> =
                    to_execute.iter().map(|(_, tc)| tc.clone()).collect();
                let all_read_only = exec_calls.iter().all(|tc| registry.is_read_only(&tc.name));

                let outcomes = if all_read_only && exec_calls.len() > 1 {
                    execute_parallel_read_only(&exec_calls, Arc::clone(&registry), &step_tool_ctx)
                        .await
                } else {
                    tokio::task::yield_now().await;
                    execute_sequential(
                        &exec_calls,
                        &registry,
                        &step_tool_ctx,
                        &mut confirm_fn,
                    )
                    .await
                };

                let mut mutated = false;
                for ((orig_idx, tc), res) in to_execute.into_iter().zip(outcomes) {
                    if !registry.is_read_only(&tc.name) && res.is_ok() {
                        mutated = true;
                    }
                    match &res {
                        Ok(out) => {
                            let status = if out.is_error {
                                ToolCallStatus::Failed
                            } else {
                                ToolCallStatus::Completed
                            };
                            let _ = tx
                                .send(ProviderEvent::ToolCallDelta {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    arguments_delta: String::new(),
                                    status,
                                    exit_code: out.exit_code,
                                })
                                .await;
                        }
                        Err(_) => {
                            let _ = tx
                                .send(ProviderEvent::ToolCallDelta {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    arguments_delta: String::new(),
                                    status: ToolCallStatus::Failed,
                                    exit_code: None,
                                })
                                .await;
                        }
                    }
                    slot_outcomes[orig_idx] = Some(res);
                }

                // Invalidate read-only dedup cache if a mutating tool changed workspace state.
                if mutated {
                    seen_calls.clear();
                }
            }

            for (tc, outcome_opt) in result.tool_calls.iter().zip(slot_outcomes) {
                match outcome_opt.expect("outcome populated") {
                    Ok(out) => {
                        self.messages
                            .push(ChatMessage::tool_result(&tc.id, out.content));
                    }
                    Err(err) => {
                        self.messages
                            .push(ChatMessage::tool_result(&tc.id, format!("Tool error: {err}")));
                    }
                }
            }

            if cancel_rx.try_recv().is_ok() {
                let _ = tx.send(ProviderEvent::Done).await;
                return Ok(AgentTurnOutput {
                    text: accumulated_text,
                    usage: total_usage,
                    steps,
                    interrupted: true,
                });
            }
        }

        let _ = tx
            .send(ProviderEvent::Error {
                message: format!("agent reached max_steps ({})", self.budget.max_steps),
            })
            .await;
        let _ = tx.send(ProviderEvent::Done).await;

        Ok(AgentTurnOutput {
            text: accumulated_text,
            usage: total_usage,
            steps,
            interrupted: false,
        })
    }
}

fn estimate_str_tokens(s: &str) -> usize {
    s.len().div_ceil(3)
}

fn estimate_tools_tokens(tools: &[ToolSpec]) -> usize {
    if tools.is_empty() {
        return 0;
    }
    let json_bytes = serde_json::to_string(tools).map(|s| s.len()).unwrap_or(0);
    json_bytes.div_ceil(3)
}

fn canonical_tool_key(name: &str, raw_args: &str) -> (String, String) {
    let trimmed = raw_args.trim();
    let norm = serde_json::from_str::<Value>(trimmed)
        .and_then(|v| serde_json::to_string(&v))
        .unwrap_or_else(|_| trimmed.to_string());
    (name.to_string(), norm)
}

fn extract_concise_target(raw_args: &str) -> Option<String> {
    let val = serde_json::from_str::<Value>(raw_args.trim()).ok()?;
    for key in ["path", "query", "command"] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                let short: String = trimmed.chars().take(48).collect();
                return Some(short);
            }
        }
    }
    None
}

fn parse_tool_args(raw: &str) -> Result<Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str::<Value>(trimmed).map_err(|e| format!("invalid JSON arguments: {e}"))
}

async fn execute_parallel_read_only(
    calls: &[ToolCallRequest],
    registry: Arc<ToolRegistry>,
    ctx: &ToolContext,
) -> Vec<Result<ToolOutput, ToolError>> {
    let mut set = JoinSet::new();
    for (idx, tc) in calls.iter().cloned().enumerate() {
        let reg = Arc::clone(&registry);
        let ctx_clone = ctx.clone();
        set.spawn(async move {
            let res = match parse_tool_args(&tc.arguments) {
                Ok(val) => reg.execute_with_policy(&tc.name, val, &ctx_clone, |_| true).await,
                Err(message) => Err(ToolError::InvalidArgs {
                    name: tc.name,
                    message,
                }),
            };
            (idx, res)
        });
    }

    let mut ordered: Vec<Option<Result<ToolOutput, ToolError>>> =
        (0..calls.len()).map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        if let Ok((idx, res)) = joined {
            ordered[idx] = Some(res);
        }
    }

    ordered
        .into_iter()
        .map(|slot| {
            slot.unwrap_or_else(|| {
                Err(ToolError::Io {
                    name: "parallel_tool".to_string(),
                    source: std::io::Error::other("parallel tool task panicked"),
                })
            })
        })
        .collect()
}

async fn execute_sequential(
    calls: &[ToolCallRequest],
    registry: &ToolRegistry,
    ctx: &ToolContext,
    confirm_fn: &mut impl FnMut(&str) -> bool,
) -> Vec<Result<ToolOutput, ToolError>> {
    let mut results = Vec::with_capacity(calls.len());
    for tc in calls {
        let res = match parse_tool_args(&tc.arguments) {
            Ok(val) => {
                registry
                    .execute_with_policy(&tc.name, val, ctx, &mut *confirm_fn)
                    .await
            }
            Err(message) => Err(ToolError::InvalidArgs {
                name: tc.name.clone(),
                message,
            }),
        };
        results.push(res);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{SandboxMode, ToolsConfig};
    use crate::provider::ChatCompletionResult;
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;

    struct MockChatProvider {
        responses: Mutex<VecDeque<ChatCompletionResult>>,
        recorded_requests: Mutex<Vec<ChatCompletionRequest>>,
    }

    impl MockChatProvider {
        fn new(items: Vec<ChatCompletionResult>) -> Self {
            Self {
                responses: Mutex::new(items.into_iter().collect()),
                recorded_requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl ChatProvider for MockChatProvider {
        fn stream_chat<'a>(
            &'a self,
            request: ChatCompletionRequest,
            tx: mpsc::Sender<ProviderEvent>,
        ) -> Pin<Box<dyn Future<Output = Result<ChatCompletionResult, ProviderError>> + Send + 'a>>
        {
            Box::pin(async move {
                self.recorded_requests.lock().unwrap().push(request);
                let next = self
                    .responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("mock response");
                if !next.text.is_empty() {
                    let _ = tx
                        .send(ProviderEvent::TextDelta {
                            text: next.text.clone(),
                        })
                        .await;
                }
                Ok(next)
            })
        }
    }

    #[tokio::test]
    async fn executes_parallel_read_only_tools_and_finishes_turn() {
        let dir = std::env::temp_dir().join(format!("kharness_agent_p_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hello agent").unwrap();

        let provider = MockChatProvider::new(vec![
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![
                    ToolCallRequest {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: r#"{"path":"note.txt"}"#.into(),
                    },
                    ToolCallRequest {
                        id: "c2".into(),
                        name: "search".into(),
                        arguments: r#"{"query":"agent"}"#.into(),
                    },
                ],
                usage: None,
            },
            ChatCompletionResult {
                text: "Found hello agent.".into(),
                tool_calls: Vec::new(),
                usage: Some(Usage {
                    input_tokens: 40,
                    cached_input_tokens: 0,
                    output_tokens: 8,
                    reasoning_output_tokens: 0,
                }),
            },
        ]);

        let registry = Arc::new(ToolRegistry::from_config(&ToolsConfig::default()));
        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let mut agent = AgentSession::new(Some("Be concise."), 12, 32_000);
        let (tx, mut rx) = mpsc::channel(32);
        let (_cancel_tx, cancel_rx) = oneshot::channel();

        let out = agent
            .run_turn("read note", "mock", None, &provider, registry, &ctx, tx, cancel_rx, |_| false)
            .await
            .expect("agent turn succeeds");

        assert_eq!(out.steps, 2);
        assert_eq!(out.text, "Found hello agent.");
        assert!(!out.interrupted);

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(events.contains(&ProviderEvent::Done));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn blocks_mutating_edit_in_readonly_and_allows_in_workspace_write() {
        let dir = std::env::temp_dir().join(format!("kharness_agent_m_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let registry = Arc::new(ToolRegistry::from_config(&ToolsConfig::default()));

        // Read-only denies edit and returns tool error to model
        let p_ro = MockChatProvider::new(vec![
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "edit".into(),
                    arguments: r#"{"path":"out.txt","new_text":"hi"}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: "blocked".into(),
                tool_calls: Vec::new(),
                usage: None,
            },
        ]);
        let ro_ctx = ToolContext {
            auto_approve: true,
            ..ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly)
        };
        let mut agent_ro = AgentSession::new(None, 5, 32_000);
        let (tx, _rx) = mpsc::channel(32);
        let (_c_tx, c_rx) = oneshot::channel();
        agent_ro
            .run_turn("write", "mock", None, &p_ro, Arc::clone(&registry), &ro_ctx, tx, c_rx, |_| true)
            .await
            .unwrap();
        assert!(!dir.join("out.txt").exists());

        // WorkspaceWrite + auto_approve writes file
        let p_ww = MockChatProvider::new(vec![
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "edit".into(),
                    arguments: r#"{"path":"out.txt","new_text":"hi"}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: "written".into(),
                tool_calls: Vec::new(),
                usage: None,
            },
        ]);
        let ww_ctx = ToolContext {
            sandbox: SandboxMode::WorkspaceWrite,
            ..ro_ctx
        };
        let mut agent_ww = AgentSession::new(None, 5, 32_000);
        let (tx2, _rx2) = mpsc::channel(32);
        let (_c_tx2, c_rx2) = oneshot::channel();
        agent_ww
            .run_turn("write", "mock", None, &p_ww, registry, &ww_ctx, tx2, c_rx2, |_| false)
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("out.txt")).unwrap(), "hi");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_if_needed_shrinks_history_when_over_threshold() {
        let mut agent = AgentSession::new(Some("sys"), 12, 50);
        for i in 0..8 {
            agent.messages.push(ChatMessage::user(format!("message {i} {}", "x".repeat(40))));
        }
        assert!(agent.estimated_tokens() > 50);
        assert!(agent.compact_if_needed());
        assert!(agent.messages.len() <= 6);
    }

    #[test]
    fn prunes_stale_tool_outputs_keeping_recent_ones_verbatim() {
        let budget = AgentBudgetConfig {
            prune_tool_outputs: true,
            keep_recent_tool_outputs: 2,
            ..Default::default()
        };
        let mut agent = AgentSession::with_budget(Some("sys"), budget);

        for i in 1..=4 {
            let call_id = format!("c{i}");
            agent.messages.push(ChatMessage::assistant(
                "",
                vec![ToolCallRequest {
                    id: call_id.clone(),
                    name: "read".into(),
                    arguments: format!(r#"{{"path":"src/f{i}.rs"}}"#),
                }],
            ));
            agent.messages.push(ChatMessage::tool_result(
                call_id,
                format!("content-{i} {}", "z".repeat(400)),
            ));
        }

        agent.prune_old_tool_outputs(2);
        assert_eq!(agent.pruned_tool_outputs, 2);
        assert!(agent.saved_bytes_from_pruning > 600);

        let tool_msgs: Vec<&str> = agent
            .messages
            .iter()
            .filter(|m| m.role == ChatRole::Tool)
            .map(|m| m.content.as_str())
            .collect();
        assert!(tool_msgs[0].starts_with("[pruned tool output: read(src/f1.rs)"));
        assert!(tool_msgs[1].starts_with("[pruned tool output: read(src/f2.rs)"));
        assert!(tool_msgs[2].starts_with("content-3 "));
        assert!(tool_msgs[3].starts_with("content-4 "));
    }

    #[tokio::test]
    async fn enforces_context_budget_mid_turn_for_19k_models() {
        let dir = std::env::temp_dir().join(format!("kharness_agent_budget_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let big_file: String = (1..=80).map(|i| format!("line-{i:03} {}\n", "a".repeat(80))).collect();
        std::fs::write(dir.join("big.txt"), big_file).unwrap();

        let provider = MockChatProvider::new(vec![
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: r#"{"path":"big.txt","start_line":1,"end_line":60}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c2".into(),
                    name: "read".into(),
                    arguments: r#"{"path":"big.txt","start_line":61,"end_line":80}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: "done".into(),
                tool_calls: Vec::new(),
                usage: None,
            },
        ]);

        let budget = AgentBudgetConfig {
            max_context_tokens: 1200,
            max_output_tokens: Some(300),
            keep_recent_tool_outputs: 1,
            compact_threshold_pct: 70,
            minimal_context: true,
            ..Default::default()
        };
        let registry = Arc::new(ToolRegistry::from_config(&ToolsConfig::default()));
        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let mut agent = AgentSession::with_budget(Some("concise"), budget);
        let (tx, _rx) = mpsc::channel(32);
        let (_c_tx, c_rx) = oneshot::channel();

        let out = agent
            .run_turn("read big", "mock", None, &provider, registry, &ctx, tx, c_rx, |_| false)
            .await
            .expect("budget turn succeeds");
        assert_eq!(out.text, "done");

        let reqs = provider.recorded_requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        // Every request respected max_output_tokens and remained compact under budget.
        for r in reqs.iter() {
            assert_eq!(r.max_tokens, Some(300));
            let msg_tokens: usize = r.messages.iter().map(|m| estimate_str_tokens(&m.content)).sum();
            assert!(msg_tokens < 1200, "msg_tokens exceeded budget: {msg_tokens}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn skips_duplicate_tool_calls_within_same_turn() {
        let dir = std::env::temp_dir().join(format!("kharness_agent_dup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hello dup").unwrap();

        let provider = MockChatProvider::new(vec![
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: r#"{"path": "note.txt"}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: String::new(),
                tool_calls: vec![ToolCallRequest {
                    id: "c2".into(),
                    name: "read".into(),
                    arguments: r#"{"path":"note.txt"}"#.into(),
                }],
                usage: None,
            },
            ChatCompletionResult {
                text: "done".into(),
                tool_calls: Vec::new(),
                usage: None,
            },
        ]);

        let registry = Arc::new(ToolRegistry::from_config(&ToolsConfig::default()));
        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let mut agent = AgentSession::new(Some("sys"), 6, 16_000);
        let (tx, _rx) = mpsc::channel(32);
        let (_c_tx, c_rx) = oneshot::channel();

        agent
            .run_turn("read note", "mock", None, &provider, registry, &ctx, tx, c_rx, |_| false)
            .await
            .unwrap();

        let dup_msg = agent
            .messages
            .iter()
            .filter(|m| m.role == ChatRole::Tool)
            .nth(1)
            .expect("second tool msg");
        assert!(dup_msg.content.contains("[duplicate call skipped:"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn filters_mutating_tools_in_readonly_minimal_context() {
        let dir = std::env::temp_dir().join(format!("kharness_agent_ro_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let provider = MockChatProvider::new(vec![ChatCompletionResult {
            text: "ok".into(),
            tool_calls: Vec::new(),
            usage: None,
        }]);
        let registry = Arc::new(ToolRegistry::from_config(&ToolsConfig::default()));
        let ctx = ToolContext::test_default(dir.clone(), SandboxMode::ReadOnly);
        let mut agent = AgentSession::with_budget(
            Some("sys"),
            AgentBudgetConfig {
                minimal_context: true,
                ..Default::default()
            },
        );
        let (tx, _rx) = mpsc::channel(16);
        let (_c_tx, c_rx) = oneshot::channel();

        agent
            .run_turn("hi", "mock", None, &provider, registry, &ctx, tx, c_rx, |_| false)
            .await
            .unwrap();

        let reqs = provider.recorded_requests.lock().unwrap();
        let sent_names: Vec<&str> = reqs[0].tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(sent_names, vec!["read", "search", "web_fetch", "web_search"]);
        assert!(reqs[0].messages[0].content.contains(MINIMAL_TOOLS_HINT));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
