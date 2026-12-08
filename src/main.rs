mod agent;
mod config;
mod provider;
mod session;
mod theme;
mod tools;
mod ui;

use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::Parser;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use crate::agent::{AgentBudgetConfig, AgentSession};
use crate::config::{CliOverrides, ProviderKind, ResolvedConfig, SandboxMode};
use crate::provider::codex_app::{
    ApprovalPolicy, CodexAppClient, ThreadOptions, TurnOutcome, TurnRunOptions,
};
use crate::provider::{ProviderError, ProviderEvent, TurnRequest, Usage};
use crate::session::{Role, Session};
use crate::tools::{ToolContext, ToolRegistry};
use crate::ui::{OutputMode, UiRenderer};

#[derive(Debug, Parser)]
#[command(
    name = "kharness",
    version,
    about = "Minimalist, fast, customizable AI agent harness"
)]
struct Cli {
    /// Prompt to run in one-shot mode (reads stdin if piped)
    prompt: Option<String>,

    /// Configuration profile to use
    #[arg(short, long, value_name = "NAME")]
    profile: Option<String>,

    /// Override the model for the active profile
    #[arg(short, long, value_name = "MODEL")]
    model: Option<String>,

    /// Override the sandbox mode
    #[arg(short, long, value_enum, value_name = "MODE")]
    sandbox: Option<SandboxMode>,

    /// Path to an explicit TOML configuration file
    #[arg(short, long, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Auto-confirm sensitive tool executions
    #[arg(short, long)]
    yes: bool,

    /// Emit machine-readable JSON output
    #[arg(long)]
    json: bool,

    /// Disable response streaming
    #[arg(long)]
    no_stream: bool,

    /// Do not read piped input from stdin
    #[arg(long)]
    no_stdin: bool,

    /// Resume a previous session by ID or `last`
    #[arg(long, value_name = "SESSION")]
    resume: Option<String>,

    /// Print the effective resolved configuration and exit
    #[arg(long)]
    print_config: bool,

    /// Execute a configured custom tool directly and exit
    #[arg(long, value_name = "NAME")]
    run_tool: Option<String>,

    /// Extra argument passed to --run-tool (repeatable)
    #[arg(long, value_name = "ARG")]
    tool_arg: Vec<String>,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    ui::init_terminal();
    let cli = Cli::parse();
    let json_errors = cli.json
        || std::env::var("KHARNESS_JSON").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });

    if let Err(err) = run(cli).await {
        if json_errors {
            let payload = json!({
                "schema_version": 1,
                "error": format!("{err:#}"),
            });
            println!("{payload}");
            std::process::exit(1);
        }
        return Err(err);
    }

    Ok(())
}

async fn run(cli: Cli) -> Result<()> {
    let overrides = CliOverrides {
        config_path: cli.config,
        profile: cli.profile,
        model: cli.model,
        sandbox: cli.sandbox,
        yes: cli.yes,
        json: cli.json,
        no_stream: cli.no_stream,
    };

    let cwd = std::env::current_dir()?;
    let resolved = config::load_resolved_config(&cwd, &overrides)?;

    if cli.print_config {
        print_resolved_config(&resolved);
        return Ok(());
    }

    if let Some(tool_name) = cli.run_tool {
        return run_custom_tool(&resolved, cwd, &tool_name, cli.tool_arg).await;
    }

    let piped_stdin = if cli.no_stdin {
        None
    } else {
        ui::read_piped_stdin()?
    };

    let explicit_stdin_prompt = cli.prompt.as_deref() == Some("-");
    let prompt_arg = if explicit_stdin_prompt {
        if piped_stdin.is_none() {
            bail!("prompt `-` requires non-empty input on stdin");
        }
        None
    } else {
        cli.prompt
    };

    let (prompt, stdin_context) = match (prompt_arg, piped_stdin) {
        (Some(p), Some(s)) => (p, Some(s)),
        (Some(p), None) => (p, None),
        (None, Some(s)) => (s, None),
        (None, None) => {
            return ui::run_repl(resolved, cwd, cli.resume).await;
        }
    };

    if resolved.provider.kind != ProviderKind::CodexCli {
        return run_oneshot_native(resolved, cwd, cli.resume, prompt, stdin_context).await;
    }

    if let Some(selector) = cli.resume {
        return run_oneshot_resumed(resolved, cwd, selector, prompt, stdin_context).await;
    }

    run_oneshot_exec(resolved, cwd, prompt, stdin_context).await
}

fn bound_stdin_context(raw: String, resolved: &ResolvedConfig) -> String {
    let cleaned = if resolved.config.tools.strip_ansi {
        tools::sanitize_command_output(&raw)
    } else {
        raw
    };
    let cap_bytes = resolved.max_context_tokens.saturating_mul(2).max(2048);
    tools::truncate_head_tail(&cleaned, cap_bytes).0
}

async fn run_oneshot_native(
    resolved: ResolvedConfig,
    cwd: PathBuf,
    resume_selector: Option<String>,
    prompt: String,
    stdin_context: Option<String>,
) -> Result<()> {
    let model = resolved
        .model
        .clone()
        .filter(|m| !m.trim().is_empty())
        .ok_or_else(|| ProviderError::MissingModel {
            provider: resolved.provider_name.clone(),
        })?;

    let chat_provider = provider::build_chat_provider(&resolved)?;
    let registry = Arc::new(ToolRegistry::from_config(&resolved.config.tools));
    let tool_ctx = ToolContext::from_resolved(&resolved, cwd.clone());

    let mut session = match &resume_selector {
        Some(selector) => {
            let dir = session::sessions_dir(&cwd);
            Some(Session::load(&dir, selector)?)
        }
        None => None,
    };

    let budget = AgentBudgetConfig::from_resolved(&resolved);
    let mut agent = match &session {
        Some(s) => AgentSession::from_history_with_budget(
            resolved.effective_system_prompt(),
            &s.turns,
            budget,
        ),
        None => AgentSession::with_budget(resolved.effective_system_prompt(), budget),
    };

    let bounded_stdin = stdin_context.map(|s| bound_stdin_context(s, &resolved));
    let full_prompt = match bounded_stdin {
        Some(stdin) if !stdin.trim().is_empty() => format!("{prompt}\n\n<stdin>\n{stdin}\n</stdin>"),
        _ => prompt,
    };
    if let Some(s) = &mut session {
        s.append_turn(Role::User, &full_prompt)?;
    }

    let output_mode = OutputMode::from_flags(resolved.json, resolved.stream);
    let mut ui = UiRenderer::stdio_with_theme(output_mode, resolved.theme);
    let (tx, mut rx) = mpsc::channel(64);
    let (cancel_tx, cancel_rx) = oneshot::channel();
    let ctrl_c_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = cancel_tx.send(());
        }
    });

    let interactive_stdin = std::io::stdin().is_terminal();
    let turn_start = Instant::now();
    let turn_fut = agent.run_turn(
        &full_prompt,
        &model,
        resolved.profile.temperature,
        chat_provider.as_ref(),
        registry,
        &tool_ctx,
        tx,
        cancel_rx,
        |desc| {
            if interactive_stdin {
                ui::prompt_approval(desc)
            } else {
                false
            }
        },
    );
    let render_fut = async {
        while let Some(ev) = rx.recv().await {
            ui.handle_event(ev)?;
        }
        Ok::<(), std::io::Error>(())
    };

    let (turn_res, render_res) = tokio::join!(turn_fut, render_fut);
    ctrl_c_task.abort();

    let elapsed_ms = u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    render_res?;
    ui.finish()?;

    let out = turn_res?;
    if let Some(s) = &mut session {
        if !out.text.is_empty() {
            s.append_turn(Role::Assistant, &out.text)?;
        }
        if let Some(u) = &out.usage {
            s.append_usage(u, elapsed_ms)?;
        }
    }

    if out.interrupted {
        std::process::exit(130);
    }
    if ui.had_error() {
        bail!("provider reported an error");
    }

    Ok(())
}

async fn run_oneshot_exec(
    resolved: ResolvedConfig,
    cwd: PathBuf,
    prompt: String,
    stdin_context: Option<String>,
) -> Result<()> {
    let provider = provider::build_provider(&resolved)?;
    let bounded_stdin = stdin_context.map(|s| bound_stdin_context(s, &resolved));
    let request = TurnRequest {
        prompt,
        stdin_context: bounded_stdin,
        system_prompt: resolved.effective_system_prompt().map(str::to_string),
        model: resolved.model.clone(),
        sandbox: resolved.sandbox,
        cwd,
        minimal_context: resolved.config.agent.minimal_context,
        reasoning_effort: resolved.reasoning_effort.clone(),
    };

    let output_mode = OutputMode::from_flags(resolved.json, resolved.stream);
    let mut ui = UiRenderer::stdio(output_mode);
    let (tx, mut rx) = mpsc::channel(64);

    enum Outcome {
        Done(Result<(), ProviderError>, std::io::Result<()>),
        Interrupted(std::io::Result<()>),
    }

    let outcome = {
        let turn_fut = provider.stream_turn(request, tx);
        let render_fut = async {
            while let Some(event) = rx.recv().await {
                ui.handle_event(event)?;
            }
            Ok::<(), std::io::Error>(())
        };

        tokio::select! {
            (p_res, u_res) = async { tokio::join!(turn_fut, render_fut) } => {
                Outcome::Done(p_res, u_res)
            }
            sig = tokio::signal::ctrl_c() => Outcome::Interrupted(sig),
        }
    };

    match outcome {
        Outcome::Interrupted(sig) => {
            if let Err(err) = sig {
                eprintln!("\nfailed to listen for Ctrl+C: {err}");
            } else {
                eprintln!("\nInterrupted.");
            }
            std::process::exit(130);
        }
        Outcome::Done(provider_res, ui_res) => {
            ui_res?;
            provider_res?;
            ui.finish()?;

            if ui.had_error() {
                bail!("provider reported an error");
            }
        }
    }

    Ok(())
}

async fn run_oneshot_resumed(
    resolved: ResolvedConfig,
    cwd: PathBuf,
    selector: String,
    prompt: String,
    stdin_context: Option<String>,
) -> Result<()> {
    if resolved.provider.kind != ProviderKind::CodexCli {
        return Err(ProviderError::UnsupportedProvider {
            kind: resolved.provider.kind,
        }
        .into());
    }

    let sessions_root = session::sessions_dir(&cwd);
    let mut session = Session::load(&sessions_root, &selector)?;

    let binary = resolved
        .provider
        .binary
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .unwrap_or("codex");

    let mut client = CodexAppClient::spawn(
        binary,
        resolved.provider.timeout_secs,
        resolved.config.agent.minimal_context,
    )
    .await?;
    let effective_model = resolved.model.clone().or_else(|| session.model.clone());
    let opts = ThreadOptions {
        cwd: cwd.clone(),
        sandbox: resolved.sandbox,
        model: effective_model.clone(),
        system_prompt: resolved.effective_system_prompt().map(str::to_string),
        approval_policy: if resolved.yes || !resolved.config.tools.confirm_exec {
            ApprovalPolicy::Never
        } else {
            ApprovalPolicy::OnRequest
        },
    };

    let thread_id = if let Some(prev_tid) = session.provider_thread_id.clone() {
        client.resume_thread(&prev_tid, &opts).await?
    } else {
        client.start_thread(&opts).await?
    };
    session.set_provider_thread_id(thread_id)?;

    let bounded_stdin = stdin_context.map(|s| bound_stdin_context(s, &resolved));
    let full_prompt = match bounded_stdin {
        Some(stdin) if !stdin.trim().is_empty() => format!("{prompt}\n\n<stdin>\n{stdin}\n</stdin>"),
        _ => prompt,
    };

    session.append_turn(Role::User, &full_prompt)?;

    let output_mode = OutputMode::from_flags(resolved.json, resolved.stream);
    let mut ui = UiRenderer::stdio(output_mode);
    let (tx, mut rx) = mpsc::channel(64);
    let (cancel_tx, cancel_rx) = oneshot::channel();
    let ctrl_c_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = cancel_tx.send(());
        }
    });

    let turn_start = Instant::now();
    let mut assistant_text = String::new();
    let mut turn_usage: Option<Usage> = None;

    let turn_fut = client.run_turn(
        &full_prompt,
        TurnRunOptions {
            model_override: effective_model.as_deref(),
            effort: resolved.reasoning_effort.as_deref(),
            disable_reasoning_summary: resolved.config.agent.minimal_context,
            auto_approve: resolved.yes || !resolved.config.tools.confirm_exec,
        },
        tx,
        cancel_rx,
        ui::prompt_approval,
    );
    let render_fut = async {
        while let Some(ev) = rx.recv().await {
            match &ev {
                ProviderEvent::TextDelta { text } => assistant_text.push_str(text),
                ProviderEvent::Usage(u) => turn_usage = Some(u.clone()),
                _ => {}
            }
            ui.handle_event(ev)?;
        }
        Ok::<(), std::io::Error>(())
    };

    let (turn_res, render_res) = tokio::join!(turn_fut, render_fut);
    ctrl_c_task.abort();

    let elapsed_ms = u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    render_res?;
    ui.finish()?;

    if !assistant_text.is_empty() {
        session.append_turn(Role::Assistant, &assistant_text)?;
    }
    if let Some(u) = &turn_usage {
        session.append_usage(u, elapsed_ms)?;
    }

    match turn_res? {
        TurnOutcome::Completed => {
            if ui.had_error() {
                bail!("provider reported an error");
            }
            Ok(())
        }
        TurnOutcome::Interrupted => std::process::exit(130),
        TurnOutcome::Failed(msg) => bail!("turn failed: {msg}"),
    }
}

async fn run_custom_tool(
    resolved: &ResolvedConfig,
    cwd: PathBuf,
    tool_name: &str,
    tool_args: Vec<String>,
) -> Result<()> {
    let registry = ToolRegistry::from_config(&resolved.config.tools);
    let ctx = ToolContext::from_resolved(resolved, cwd);
    let args_json = if tool_args.is_empty() {
        json!({})
    } else {
        json!({ "args": tool_args })
    };
    let interactive_stdin = std::io::stdin().is_terminal();

    let output = registry
        .execute_with_policy(tool_name, args_json, &ctx, |desc| {
            if interactive_stdin {
                ui::prompt_approval(desc)
            } else {
                false
            }
        })
        .await?;

    if resolved.json {
        let payload = json!({
            "schema_version": 1,
            "tool": tool_name,
            "exit_code": output.exit_code,
            "truncated": output.truncated,
            "is_error": output.is_error,
            "output": output.content,
        });
        println!("{payload}");
        if output.is_error {
            std::process::exit(output.exit_code.filter(|&c| c > 0).unwrap_or(1));
        }
        return Ok(());
    }

    if !output.content.is_empty() {
        if output.content.ends_with('\n') {
            print!("{}", output.content);
        } else {
            println!("{}", output.content);
        }
    }
    if output.is_error {
        bail!(
            "tool `{tool_name}` exited with code {:?}",
            output.exit_code
        );
    }

    Ok(())
}

fn print_resolved_config(resolved: &ResolvedConfig) {
    if resolved.json {
        let custom_tools: Vec<serde_json::Value> = resolved
            .config
            .tools
            .custom
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "command": t.command,
                    "confirm": t.confirm,
                    "timeout_secs": t.timeout_secs,
                    "mutates": t.mutates,
                })
            })
            .collect();
        let loaded_files: Vec<String> = resolved
            .loaded_files
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let payload = json!({
            "schema_version": 1,
            "profile": resolved.profile_name,
            "provider": resolved.provider_name,
            "provider_kind": resolved.provider.kind.to_string(),
            "model": resolved.model,
            "sandbox": resolved.sandbox.to_string(),
            "stream": resolved.stream,
            "yes": resolved.yes,
            "json": resolved.json,
            "theme": resolved.theme.to_string(),
            "max_steps": resolved.config.agent.max_steps,
            "max_context_tokens": resolved.max_context_tokens,
            "max_output_tokens": resolved.max_output_tokens,
            "minimal_context": resolved.config.agent.minimal_context,
            "max_output_bytes": resolved.config.tools.max_output_bytes,
            "reasoning_effort": resolved.reasoning_effort,
            "system_prompt": resolved.effective_system_prompt(),
            "system_prompt_file": resolved.system_prompt_file.as_ref().map(|p| p.display().to_string()),
            "custom_tools": custom_tools,
            "loaded_files": loaded_files,
        });
        println!("{payload}");
        return;
    }

    println!("profile: {}", resolved.profile_name);
    println!("provider: {} ({})", resolved.provider_name, resolved.provider.kind);
    println!(
        "model: {}",
        resolved.model.as_deref().unwrap_or("<provider-default>")
    );
    println!("sandbox: {}", resolved.sandbox);
    println!("stream: {}", resolved.stream);
    println!("yes: {}", resolved.yes);
    println!("json: {}", resolved.json);
    println!("theme: {}", resolved.theme);
    println!("max_steps: {}", resolved.config.agent.max_steps);
    println!("max_context_tokens: {}", resolved.max_context_tokens);
    println!(
        "max_output_tokens: {}",
        resolved
            .max_output_tokens
            .map(|v| v.to_string())
            .unwrap_or_else(|| "<provider-default>".to_string())
    );
    println!("minimal_context: {}", resolved.config.agent.minimal_context);
    println!("max_output_bytes: {}", resolved.config.tools.max_output_bytes);
    if let Some(effort) = &resolved.reasoning_effort {
        println!("reasoning_effort: {effort}");
    }
    if let Some(path) = &resolved.system_prompt_file {
        println!("system_prompt_file: {}", path.display());
    }
    println!("custom_tools: {}", resolved.config.tools.custom.len());
    if resolved.loaded_files.is_empty() {
        println!("loaded_files: <defaults-only>");
    } else {
        println!("loaded_files:");
        for file in &resolved.loaded_files {
            println!("  - {}", file.display());
        }
    }
}
