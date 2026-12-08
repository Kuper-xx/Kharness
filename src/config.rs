use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::theme::ThemeId;

const DEFAULT_PROFILE_NAME: &str = "openai-sub";
const DEFAULT_PROVIDER_NAME: &str = "openai_sub";
const DEFAULT_SYSTEM_PROMPT: &str = "Sos un asistente técnico conciso y directo.";

/// Errors returned while loading, merging, or validating `kharness` configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("explicit config file not found: `{path}`")]
    MissingExplicitConfig { path: PathBuf },

    #[error("failed to parse TOML config `{path}`: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: Box<toml::de::Error>,
    },

    #[error("profile `{name}` not found (available: {})", format_list(available))]
    ProfileNotFound { name: String, available: Vec<String> },

    #[error(
        "profile `{profile}` references unknown provider `{provider}` (available: {})",
        format_list(available)
    )]
    ProviderNotFound {
        profile: String,
        provider: String,
        available: Vec<String>,
    },

    #[error("invalid configuration value for `{field}`: {message}")]
    InvalidValue { field: String, message: String },

    #[error("failed to read system_prompt_file `{path}`: {source}")]
    SystemPromptFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn format_list(items: &[String]) -> String {
    if items.is_empty() {
        "<none>".to_string()
    } else {
        items.join(", ")
    }
}

/// Supported LLM provider backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    CodexCli,
    OpenaiCompat,
    Anthropic,
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CodexCli => f.write_str("codex_cli"),
            Self::OpenaiCompat => f.write_str("openai_compat"),
            Self::Anthropic => f.write_str("anthropic"),
        }
    }
}

/// Execution sandbox mode for tool/CLI operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    ReadOnly,
    WorkspaceWrite,
    DangerFullAccess,
}

impl fmt::Display for SandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadOnly => f.write_str("read-only"),
            Self::WorkspaceWrite => f.write_str("workspace-write"),
            Self::DangerFullAccess => f.write_str("danger-full-access"),
        }
    }
}

impl FromStr for SandboxMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read-only" => Ok(Self::ReadOnly),
            "workspace-write" => Ok(Self::WorkspaceWrite),
            "danger-full-access" => Ok(Self::DangerFullAccess),
            other => Err(format!(
                "expected one of `read-only`, `workspace-write`, `danger-full-access`, got `{other}`"
            )),
        }
    }
}

/// Top-level merged configuration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Config {
    pub default_profile: String,
    pub ui: UiConfig,
    pub agent: AgentConfig,
    pub providers: BTreeMap<String, ProviderConfig>,
    pub tools: ToolsConfig,
    pub profiles: BTreeMap<String, ProfileConfig>,
}

/// Interactive UI appearance configuration.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct UiConfig {
    pub theme: ThemeId,
}

impl Default for Config {
    fn default() -> Self {
        let mut providers = BTreeMap::new();
        providers.insert(
            DEFAULT_PROVIDER_NAME.to_string(),
            ProviderConfig {
                kind: ProviderKind::CodexCli,
                binary: Some("codex".to_string()),
                sandbox: Some(SandboxMode::ReadOnly),
                base_url: None,
                api_key_env: None,
                timeout_secs: Some(180),
                server_command: None,
                server_startup_timeout_secs: None,
            },
        );

        let mut profiles = BTreeMap::new();
        profiles.insert(
            DEFAULT_PROFILE_NAME.to_string(),
            ProfileConfig {
                provider: DEFAULT_PROVIDER_NAME.to_string(),
                model: None,
                temperature: None,
                system_prompt: None,
                system_prompt_file: None,
                sandbox: None,
                max_context_tokens: None,
                max_output_tokens: None,
                reasoning_effort: None,
            },
        );

        Self {
            default_profile: DEFAULT_PROFILE_NAME.to_string(),
            ui: UiConfig::default(),
            agent: AgentConfig::default(),
            providers,
            tools: ToolsConfig::default(),
            profiles,
        }
    }
}

/// Core agent behavior settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AgentConfig {
    pub system_prompt: Option<String>,
    pub system_prompt_file: Option<PathBuf>,
    pub max_steps: usize,
    pub max_context_tokens: usize,
    pub max_output_tokens: Option<u32>,
    pub minimal_context: bool,
    pub prune_tool_outputs: bool,
    pub keep_recent_tool_outputs: usize,
    pub compact_threshold_pct: u8,
    pub compact_keep_recent: usize,
    pub reasoning_effort: Option<String>,
    pub stream: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            system_prompt: Some(DEFAULT_SYSTEM_PROMPT.to_string()),
            system_prompt_file: None,
            max_steps: 12,
            max_context_tokens: 16_000,
            max_output_tokens: Some(2048),
            minimal_context: true,
            prune_tool_outputs: true,
            keep_recent_tool_outputs: 2,
            compact_threshold_pct: 75,
            compact_keep_recent: 4,
            reasoning_effort: None,
            stream: true,
        }
    }
}

/// Provider connection configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub binary: Option<String>,
    pub sandbox: Option<SandboxMode>,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub timeout_secs: Option<u64>,
    pub server_command: Option<Vec<String>>,
    pub server_startup_timeout_secs: Option<u64>,
}

/// Built-in and custom tool policy settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolsConfig {
    pub enabled: Vec<String>,
    pub confirm_exec: bool,
    pub exec_timeout_secs: u64,
    pub max_output_bytes: usize,
    pub default_read_lines: usize,
    pub default_search_results: usize,
    pub strip_ansi: bool,
    pub custom: Vec<CustomToolConfig>,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: vec![
                "read".to_string(),
                "edit".to_string(),
                "search".to_string(),
                "exec".to_string(),
                "web_search".to_string(),
                "web_fetch".to_string(),
            ],
            confirm_exec: true,
            exec_timeout_secs: 30,
            max_output_bytes: 4_096,
            default_read_lines: 120,
            default_search_results: 20,
            strip_ansi: true,
            custom: Vec::new(),
        }
    }
}

/// Declarative custom tool defined in TOML (`[[tools.custom]]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CustomToolConfig {
    pub name: String,
    pub description: String,
    pub command: Vec<String>,
    pub confirm: bool,
    pub timeout_secs: Option<u64>,
    pub mutates: bool,
}

/// Named profile combining a provider and optional per-profile overrides.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProfileConfig {
    pub provider: String,
    pub model: Option<String>,
    pub temperature: Option<f32>,
    pub system_prompt: Option<String>,
    pub system_prompt_file: Option<PathBuf>,
    pub sandbox: Option<SandboxMode>,
    pub max_context_tokens: Option<usize>,
    pub max_output_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawConfig {
    default_profile: Option<String>,
    ui: Option<RawUiConfig>,
    agent: Option<RawAgentConfig>,
    providers: BTreeMap<String, RawProviderConfig>,
    tools: Option<RawToolsConfig>,
    profiles: BTreeMap<String, RawProfileConfig>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawUiConfig {
    theme: Option<ThemeId>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawAgentConfig {
    system_prompt: Option<String>,
    system_prompt_file: Option<PathBuf>,
    max_steps: Option<usize>,
    max_context_tokens: Option<usize>,
    max_output_tokens: Option<u32>,
    minimal_context: Option<bool>,
    prune_tool_outputs: Option<bool>,
    keep_recent_tool_outputs: Option<usize>,
    compact_threshold_pct: Option<u8>,
    compact_keep_recent: Option<usize>,
    reasoning_effort: Option<String>,
    stream: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawProviderConfig {
    kind: Option<ProviderKind>,
    binary: Option<String>,
    sandbox: Option<SandboxMode>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    timeout_secs: Option<u64>,
    server_command: Option<Vec<String>>,
    server_startup_timeout_secs: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawToolsConfig {
    enabled: Option<Vec<String>>,
    confirm_exec: Option<bool>,
    exec_timeout_secs: Option<u64>,
    max_output_bytes: Option<usize>,
    default_read_lines: Option<usize>,
    default_search_results: Option<usize>,
    strip_ansi: Option<bool>,
    #[serde(default)]
    custom: Vec<RawCustomToolConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCustomToolConfig {
    name: String,
    description: String,
    command: Vec<String>,
    #[serde(default = "default_true")]
    confirm: bool,
    timeout_secs: Option<u64>,
    #[serde(default)]
    mutates: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawProfileConfig {
    provider: Option<String>,
    model: Option<String>,
    temperature: Option<f32>,
    system_prompt: Option<String>,
    system_prompt_file: Option<PathBuf>,
    sandbox: Option<SandboxMode>,
    max_context_tokens: Option<usize>,
    max_output_tokens: Option<u32>,
    reasoning_effort: Option<String>,
}

/// CLI flag overrides applied on top of files and environment variables.
#[derive(Debug, Clone, Default)]
pub struct CliOverrides {
    pub config_path: Option<PathBuf>,
    pub profile: Option<String>,
    pub model: Option<String>,
    pub sandbox: Option<SandboxMode>,
    pub yes: bool,
    pub json: bool,
    pub no_stream: bool,
}

#[derive(Debug, Clone, Default)]
struct EnvOverrides {
    profile: Option<String>,
    model: Option<String>,
    sandbox: Option<SandboxMode>,
    theme: Option<ThemeId>,
    yes: Option<bool>,
    json: Option<bool>,
    no_stream: Option<bool>,
}

impl EnvOverrides {
    fn from_lookup(env_get: &impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let profile = read_non_empty_env(env_get, "KHARNESS_PROFILE");
        let model = read_non_empty_env(env_get, "KHARNESS_MODEL");
        let sandbox = match read_non_empty_env(env_get, "KHARNESS_SANDBOX") {
            Some(val) => Some(val.parse::<SandboxMode>().map_err(|msg| {
                ConfigError::InvalidValue {
                    field: "KHARNESS_SANDBOX".to_string(),
                    message: msg,
                }
            })?),
            None => None,
        };
        let theme = match read_non_empty_env(env_get, "KHARNESS_THEME") {
            Some(val) => Some(val.parse::<ThemeId>().map_err(|msg| {
                ConfigError::InvalidValue {
                    field: "KHARNESS_THEME".to_string(),
                    message: msg,
                }
            })?),
            None => None,
        };
        let yes = read_bool_env(env_get, "KHARNESS_YES")?;
        let json = read_bool_env(env_get, "KHARNESS_JSON")?;
        let no_stream = read_bool_env(env_get, "KHARNESS_NO_STREAM")?;

        Ok(Self {
            profile,
            model,
            sandbox,
            theme,
            yes,
            json,
            no_stream,
        })
    }
}

fn read_non_empty_env(env_get: &impl Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    env_get(key).and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

fn read_bool_env(
    env_get: &impl Fn(&str) -> Option<String>,
    key: &str,
) -> Result<Option<bool>, ConfigError> {
    let Some(raw) = read_non_empty_env(env_get, key) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" => Ok(Some(false)),
        other => Err(ConfigError::InvalidValue {
            field: key.to_string(),
            message: format!("expected boolean (`true`/`false`/`1`/`0`), got `{other}`"),
        }),
    }
}

/// Fully merged and validated runtime configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedConfig {
    pub config: Config,
    pub profile_name: String,
    pub profile: ProfileConfig,
    pub provider_name: String,
    pub provider: ProviderConfig,
    pub model: Option<String>,
    pub sandbox: SandboxMode,
    pub stream: bool,
    pub yes: bool,
    pub json: bool,
    pub theme: ThemeId,
    pub max_context_tokens: usize,
    pub max_output_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub resolved_system_prompt: Option<String>,
    pub system_prompt_file: Option<PathBuf>,
    pub loaded_files: Vec<PathBuf>,
}

impl ResolvedConfig {
    /// Returns the active resolved system prompt (from `system_prompt_file` or inline `system_prompt`).
    pub fn effective_system_prompt(&self) -> Option<&str> {
        self.resolved_system_prompt.as_deref()
    }
}

fn resolve_relative_path(path: PathBuf, base_dir: Option<&Path>) -> PathBuf {
    if path.is_relative()
        && let Some(base) = base_dir
    {
        return base.join(path);
    }
    path
}

impl Config {
    fn apply_overlay(&mut self, raw: RawConfig, base_dir: Option<&Path>) -> Result<(), ConfigError> {
        if let Some(default_profile) = raw.default_profile {
            self.default_profile = default_profile;
        }

        if let Some(raw_ui) = raw.ui
            && let Some(theme) = raw_ui.theme
        {
            self.ui.theme = theme;
        }

        if let Some(raw_agent) = raw.agent {
            match (raw_agent.system_prompt, raw_agent.system_prompt_file) {
                (Some(sp), Some(spf)) => {
                    self.agent.system_prompt = Some(sp);
                    self.agent.system_prompt_file = Some(resolve_relative_path(spf, base_dir));
                }
                (Some(sp), None) => {
                    self.agent.system_prompt = Some(sp);
                    self.agent.system_prompt_file = None;
                }
                (None, Some(spf)) => {
                    self.agent.system_prompt = None;
                    self.agent.system_prompt_file = Some(resolve_relative_path(spf, base_dir));
                }
                (None, None) => {}
            }
            if let Some(max_steps) = raw_agent.max_steps {
                self.agent.max_steps = max_steps;
            }
            if let Some(max_context_tokens) = raw_agent.max_context_tokens {
                self.agent.max_context_tokens = max_context_tokens;
            }
            if let Some(max_output_tokens) = raw_agent.max_output_tokens {
                self.agent.max_output_tokens = Some(max_output_tokens);
            }
            if let Some(minimal_context) = raw_agent.minimal_context {
                self.agent.minimal_context = minimal_context;
            }
            if let Some(prune_tool_outputs) = raw_agent.prune_tool_outputs {
                self.agent.prune_tool_outputs = prune_tool_outputs;
            }
            if let Some(keep_recent_tool_outputs) = raw_agent.keep_recent_tool_outputs {
                self.agent.keep_recent_tool_outputs = keep_recent_tool_outputs;
            }
            if let Some(compact_threshold_pct) = raw_agent.compact_threshold_pct {
                self.agent.compact_threshold_pct = compact_threshold_pct;
            }
            if let Some(compact_keep_recent) = raw_agent.compact_keep_recent {
                self.agent.compact_keep_recent = compact_keep_recent;
            }
            if let Some(reasoning_effort) = raw_agent.reasoning_effort {
                self.agent.reasoning_effort = Some(reasoning_effort);
            }
            if let Some(stream) = raw_agent.stream {
                self.agent.stream = stream;
            }
        }

        for (name, raw_prov) in raw.providers {
            if let Some(existing) = self.providers.get_mut(&name) {
                if let Some(kind) = raw_prov.kind {
                    existing.kind = kind;
                }
                if let Some(binary) = raw_prov.binary {
                    existing.binary = Some(binary);
                }
                if let Some(sandbox) = raw_prov.sandbox {
                    existing.sandbox = Some(sandbox);
                }
                if let Some(base_url) = raw_prov.base_url {
                    existing.base_url = Some(base_url);
                }
                if let Some(api_key_env) = raw_prov.api_key_env {
                    existing.api_key_env = Some(api_key_env);
                }
                if let Some(timeout_secs) = raw_prov.timeout_secs {
                    existing.timeout_secs = Some(timeout_secs);
                }
                if let Some(server_command) = raw_prov.server_command {
                    existing.server_command = Some(server_command);
                }
                if let Some(startup_timeout) = raw_prov.server_startup_timeout_secs {
                    existing.server_startup_timeout_secs = Some(startup_timeout);
                }
            } else {
                let kind = raw_prov.kind.ok_or_else(|| ConfigError::InvalidValue {
                    field: format!("providers.{name}.kind"),
                    message: "new provider entry must specify `kind`".to_string(),
                })?;
                self.providers.insert(
                    name,
                    ProviderConfig {
                        kind,
                        binary: raw_prov.binary,
                        sandbox: raw_prov.sandbox,
                        base_url: raw_prov.base_url,
                        api_key_env: raw_prov.api_key_env,
                        timeout_secs: raw_prov.timeout_secs,
                        server_command: raw_prov.server_command,
                        server_startup_timeout_secs: raw_prov.server_startup_timeout_secs,
                    },
                );
            }
        }

        if let Some(raw_tools) = raw.tools {
            if let Some(enabled) = raw_tools.enabled {
                self.tools.enabled = enabled;
            }
            if let Some(confirm_exec) = raw_tools.confirm_exec {
                self.tools.confirm_exec = confirm_exec;
            }
            if let Some(exec_timeout_secs) = raw_tools.exec_timeout_secs {
                self.tools.exec_timeout_secs = exec_timeout_secs;
            }
            if let Some(max_output_bytes) = raw_tools.max_output_bytes {
                self.tools.max_output_bytes = max_output_bytes;
            }
            if let Some(default_read_lines) = raw_tools.default_read_lines {
                self.tools.default_read_lines = default_read_lines;
            }
            if let Some(default_search_results) = raw_tools.default_search_results {
                self.tools.default_search_results = default_search_results;
            }
            if let Some(strip_ansi) = raw_tools.strip_ansi {
                self.tools.strip_ansi = strip_ansi;
            }
            if !raw_tools.custom.is_empty() {
                let mut seen_in_overlay = HashSet::new();
                for raw_custom in raw_tools.custom {
                    if !seen_in_overlay.insert(raw_custom.name.clone()) {
                        return Err(ConfigError::InvalidValue {
                            field: "tools.custom".to_string(),
                            message: format!(
                                "duplicate custom tool name `{}` in config file",
                                raw_custom.name
                            ),
                        });
                    }
                    let custom = CustomToolConfig {
                        name: raw_custom.name,
                        description: raw_custom.description,
                        command: raw_custom.command,
                        confirm: raw_custom.confirm,
                        timeout_secs: raw_custom.timeout_secs,
                        mutates: raw_custom.mutates,
                    };
                    if let Some(existing) = self
                        .tools
                        .custom
                        .iter_mut()
                        .find(|tool| tool.name == custom.name)
                    {
                        *existing = custom;
                    } else {
                        self.tools.custom.push(custom);
                    }
                }
            }
        }

        for (name, raw_prof) in raw.profiles {
            if let Some(existing) = self.profiles.get_mut(&name) {
                if let Some(provider) = raw_prof.provider {
                    existing.provider = provider;
                }
                if let Some(model) = raw_prof.model {
                    existing.model = Some(model);
                }
                if let Some(temperature) = raw_prof.temperature {
                    existing.temperature = Some(temperature);
                }
                match (raw_prof.system_prompt, raw_prof.system_prompt_file) {
                    (Some(sp), Some(spf)) => {
                        existing.system_prompt = Some(sp);
                        existing.system_prompt_file = Some(resolve_relative_path(spf, base_dir));
                    }
                    (Some(sp), None) => {
                        existing.system_prompt = Some(sp);
                        existing.system_prompt_file = None;
                    }
                    (None, Some(spf)) => {
                        existing.system_prompt = None;
                        existing.system_prompt_file = Some(resolve_relative_path(spf, base_dir));
                    }
                    (None, None) => {}
                }
                if let Some(sandbox) = raw_prof.sandbox {
                    existing.sandbox = Some(sandbox);
                }
                if let Some(max_context_tokens) = raw_prof.max_context_tokens {
                    existing.max_context_tokens = Some(max_context_tokens);
                }
                if let Some(max_output_tokens) = raw_prof.max_output_tokens {
                    existing.max_output_tokens = Some(max_output_tokens);
                }
                if let Some(reasoning_effort) = raw_prof.reasoning_effort {
                    existing.reasoning_effort = Some(reasoning_effort);
                }
            } else {
                let provider = raw_prof
                    .provider
                    .filter(|p| !p.trim().is_empty())
                    .ok_or_else(|| ConfigError::InvalidValue {
                        field: format!("profiles.{name}.provider"),
                        message: "new profile entry must specify a non-empty `provider`"
                            .to_string(),
                    })?;
                self.profiles.insert(
                    name,
                    ProfileConfig {
                        provider,
                        model: raw_prof.model,
                        temperature: raw_prof.temperature,
                        system_prompt: raw_prof.system_prompt,
                        system_prompt_file: raw_prof
                            .system_prompt_file
                            .map(|spf| resolve_relative_path(spf, base_dir)),
                        sandbox: raw_prof.sandbox,
                        max_context_tokens: raw_prof.max_context_tokens,
                        max_output_tokens: raw_prof.max_output_tokens,
                        reasoning_effort: raw_prof.reasoning_effort,
                    },
                );
            }
        }

        Ok(())
    }

    fn validate(&self) -> Result<(), ConfigError> {
        if self.default_profile.trim().is_empty() {
            return Err(ConfigError::InvalidValue {
                field: "default_profile".to_string(),
                message: "must not be empty".to_string(),
            });
        }
        if self.agent.max_steps == 0 {
            return Err(ConfigError::InvalidValue {
                field: "agent.max_steps".to_string(),
                message: "must be >= 1".to_string(),
            });
        }
        if self.agent.max_context_tokens == 0 {
            return Err(ConfigError::InvalidValue {
                field: "agent.max_context_tokens".to_string(),
                message: "must be >= 1".to_string(),
            });
        }
        if let Some(max_out) = self.agent.max_output_tokens
            && max_out < 64
        {
            return Err(ConfigError::InvalidValue {
                field: "agent.max_output_tokens".to_string(),
                message: "must be >= 64".to_string(),
            });
        }
        if !(20..=95).contains(&self.agent.compact_threshold_pct) {
            return Err(ConfigError::InvalidValue {
                field: "agent.compact_threshold_pct".to_string(),
                message: "must be between 20 and 95".to_string(),
            });
        }
        if self.agent.compact_keep_recent == 0 {
            return Err(ConfigError::InvalidValue {
                field: "agent.compact_keep_recent".to_string(),
                message: "must be >= 1".to_string(),
            });
        }
        if let Some(effort) = &self.agent.reasoning_effort
            && effort.trim().is_empty()
        {
            return Err(ConfigError::InvalidValue {
                field: "agent.reasoning_effort".to_string(),
                message: "must not be empty when specified".to_string(),
            });
        }
        if self.tools.exec_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "tools.exec_timeout_secs".to_string(),
                message: "must be >= 1".to_string(),
            });
        }
        if self.tools.max_output_bytes < 64 {
            return Err(ConfigError::InvalidValue {
                field: "tools.max_output_bytes".to_string(),
                message: "must be >= 64".to_string(),
            });
        }
        if self.tools.default_read_lines < 10 {
            return Err(ConfigError::InvalidValue {
                field: "tools.default_read_lines".to_string(),
                message: "must be >= 10".to_string(),
            });
        }
        if self.tools.default_search_results == 0 {
            return Err(ConfigError::InvalidValue {
                field: "tools.default_search_results".to_string(),
                message: "must be >= 1".to_string(),
            });
        }

        let mut custom_names = HashSet::new();
        for (idx, tool) in self.tools.custom.iter().enumerate() {
            if tool.name.trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: format!("tools.custom[{idx}].name"),
                    message: "must not be empty".to_string(),
                });
            }
            if !custom_names.insert(tool.name.as_str()) {
                return Err(ConfigError::InvalidValue {
                    field: format!("tools.custom[{idx}].name"),
                    message: format!("duplicate custom tool name `{}`", tool.name),
                });
            }
            if tool.command.is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: format!("tools.custom[{idx}].command"),
                    message: "must contain at least an executable".to_string(),
                });
            }
            if tool.command[0].trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: format!("tools.custom[{idx}].command[0]"),
                    message: "executable must not be empty".to_string(),
                });
            }
            if tool.timeout_secs == Some(0) {
                return Err(ConfigError::InvalidValue {
                    field: format!("tools.custom[{idx}].timeout_secs"),
                    message: "must be >= 1".to_string(),
                });
            }
        }

        for (name, prov) in &self.providers {
            match prov.kind {
                ProviderKind::OpenaiCompat => {
                    let valid_url = prov
                        .base_url
                        .as_deref()
                        .map(|u| u.starts_with("http://") || u.starts_with("https://"))
                        .unwrap_or(false);
                    if !valid_url {
                        return Err(ConfigError::InvalidValue {
                            field: format!("providers.{name}.base_url"),
                            message: "openai_compat provider requires `base_url` starting with `http://` or `https://`".to_string(),
                        });
                    }
                }
                ProviderKind::CodexCli => {
                    if let Some(binary) = &prov.binary
                        && binary.trim().is_empty()
                    {
                        return Err(ConfigError::InvalidValue {
                            field: format!("providers.{name}.binary"),
                            message: "must not be empty when specified".to_string(),
                        });
                    }
                }
                ProviderKind::Anthropic => {}
            }

            if prov.timeout_secs == Some(0) {
                return Err(ConfigError::InvalidValue {
                    field: format!("providers.{name}.timeout_secs"),
                    message: "must be >= 1".to_string(),
                });
            }
            if let Some(cmd) = &prov.server_command {
                if cmd.is_empty() {
                    return Err(ConfigError::InvalidValue {
                        field: format!("providers.{name}.server_command"),
                        message: "must contain at least an executable".to_string(),
                    });
                }
                if cmd[0].trim().is_empty() {
                    return Err(ConfigError::InvalidValue {
                        field: format!("providers.{name}.server_command[0]"),
                        message: "executable must not be empty".to_string(),
                    });
                }
            }
            if prov.server_startup_timeout_secs == Some(0) {
                return Err(ConfigError::InvalidValue {
                    field: format!("providers.{name}.server_startup_timeout_secs"),
                    message: "must be >= 1".to_string(),
                });
            }
        }

        for (name, prof) in &self.profiles {
            if prof.provider.trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: format!("profiles.{name}.provider"),
                    message: "must not be empty".to_string(),
                });
            }
            if let Some(temp) = prof.temperature
                && (!temp.is_finite() || !(0.0..=2.0).contains(&temp))
            {
                return Err(ConfigError::InvalidValue {
                    field: format!("profiles.{name}.temperature"),
                    message: "must be finite and between 0.0 and 2.0".to_string(),
                });
            }
            if prof.max_context_tokens == Some(0) {
                return Err(ConfigError::InvalidValue {
                    field: format!("profiles.{name}.max_context_tokens"),
                    message: "must be >= 1".to_string(),
                });
            }
            if let Some(max_out) = prof.max_output_tokens
                && max_out < 64
            {
                return Err(ConfigError::InvalidValue {
                    field: format!("profiles.{name}.max_output_tokens"),
                    message: "must be >= 64".to_string(),
                });
            }
            if let Some(effort) = &prof.reasoning_effort
                && effort.trim().is_empty()
            {
                return Err(ConfigError::InvalidValue {
                    field: format!("profiles.{name}.reasoning_effort"),
                    message: "must not be empty when specified".to_string(),
                });
            }
        }

        Ok(())
    }
}

/// Returns the platform-specific default global configuration path.
pub fn default_global_config_path_with(env_get: &impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if cfg!(windows) {
        read_non_empty_env(env_get, "APPDATA")
            .map(|dir| PathBuf::from(dir).join("kharness").join("config.toml"))
    } else if let Some(xdg) = read_non_empty_env(env_get, "XDG_CONFIG_HOME") {
        Some(PathBuf::from(xdg).join("kharness").join("config.toml"))
    } else {
        read_non_empty_env(env_get, "HOME")
            .map(|home| PathBuf::from(home).join(".config").join("kharness").join("config.toml"))
    }
}

/// Walks up ancestors from `cwd` to locate `.kharness.toml`, stopping at a `.git` repo root.
pub fn find_project_config(cwd: &Path) -> Option<PathBuf> {
    for dir in cwd.ancestors() {
        let candidate = dir.join(".kharness.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
        if dir.join(".git").exists() {
            break;
        }
    }
    None
}

/// Resolves the active system prompt text and optional source file path for `profile`.
pub fn resolve_system_prompt(
    config: &Config,
    profile: &ProfileConfig,
) -> Result<(Option<String>, Option<PathBuf>), ConfigError> {
    if let Some(path) = &profile.system_prompt_file {
        return read_prompt_file(path);
    }
    if let Some(prompt) = profile.system_prompt.as_deref() {
        let trimmed = prompt.trim();
        return Ok((
            (!trimmed.is_empty()).then(|| trimmed.to_string()),
            None,
        ));
    }
    if let Some(path) = &config.agent.system_prompt_file {
        return read_prompt_file(path);
    }
    if let Some(prompt) = config.agent.system_prompt.as_deref() {
        let trimmed = prompt.trim();
        return Ok((
            (!trimmed.is_empty()).then(|| trimmed.to_string()),
            None,
        ));
    }
    Ok((None, None))
}

fn read_prompt_file(path: &Path) -> Result<(Option<String>, Option<PathBuf>), ConfigError> {
    let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::SystemPromptFile {
        path: path.to_path_buf(),
        source,
    })?;
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(&raw).trim();
    let content = (!trimmed.is_empty()).then(|| trimmed.to_string());
    Ok((content, Some(path.to_path_buf())))
}

/// Loads, merges, and validates configuration using defaults, config files, env vars, and CLI flags.
pub fn load_resolved_config(
    cwd: &Path,
    cli: &CliOverrides,
) -> Result<ResolvedConfig, ConfigError> {
    let env_get = |key: &str| std::env::var(key).ok();
    let (global_path, project_path, explicit_required) = match &cli.config_path {
        Some(explicit) => (Some(explicit.clone()), None, true),
        None => (
            default_global_config_path_with(&env_get),
            find_project_config(cwd),
            false,
        ),
    };

    load_resolved_config_with(
        global_path.as_deref(),
        project_path.as_deref(),
        explicit_required,
        cli,
        env_get,
    )
}

/// Testable configuration loader that accepts explicit paths and an environment lookup closure.
pub fn load_resolved_config_with(
    global_path: Option<&Path>,
    project_path: Option<&Path>,
    explicit_config_required: bool,
    cli: &CliOverrides,
    env_get: impl Fn(&str) -> Option<String>,
) -> Result<ResolvedConfig, ConfigError> {
    let mut config = Config::default();
    let mut loaded_files = Vec::new();

    if let Some(path) = global_path {
        if path.exists() {
            let raw = read_raw_config(path)?;
            config.apply_overlay(raw, path.parent())?;
            loaded_files.push(path.to_path_buf());
        } else if explicit_config_required {
            return Err(ConfigError::MissingExplicitConfig {
                path: path.to_path_buf(),
            });
        }
    }

    if let Some(path) = project_path
        && path.exists()
    {
        let raw = read_raw_config(path)?;
        config.apply_overlay(raw, path.parent())?;
        loaded_files.push(path.to_path_buf());
    }

    config.validate()?;

    let env = EnvOverrides::from_lookup(&env_get)?;

    let profile_name = cli
        .profile
        .clone()
        .or(env.profile)
        .unwrap_or_else(|| config.default_profile.clone());

    let profile = config
        .profiles
        .get(&profile_name)
        .cloned()
        .ok_or_else(|| ConfigError::ProfileNotFound {
            name: profile_name.clone(),
            available: config.profiles.keys().cloned().collect(),
        })?;

    let provider_name = profile.provider.clone();
    let provider = config
        .providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| ConfigError::ProviderNotFound {
            profile: profile_name.clone(),
            provider: provider_name.clone(),
            available: config.providers.keys().cloned().collect(),
        })?;

    let model = cli
        .model
        .clone()
        .or(env.model)
        .or_else(|| profile.model.clone());

    let sandbox = cli
        .sandbox
        .or(env.sandbox)
        .or(profile.sandbox)
        .or(provider.sandbox)
        .unwrap_or(SandboxMode::ReadOnly);

    let stream = if cli.no_stream || env.no_stream.unwrap_or(false) {
        false
    } else {
        config.agent.stream
    };

    let yes = cli.yes || env.yes.unwrap_or(false);
    let json = cli.json || env.json.unwrap_or(false);
    let theme = env.theme.unwrap_or(config.ui.theme);
    let max_context_tokens = profile
        .max_context_tokens
        .unwrap_or(config.agent.max_context_tokens);
    let max_output_tokens = profile.max_output_tokens.or(config.agent.max_output_tokens);
    let reasoning_effort = profile
        .reasoning_effort
        .clone()
        .or_else(|| config.agent.reasoning_effort.clone());
    let (resolved_system_prompt, system_prompt_file) = resolve_system_prompt(&config, &profile)?;

    Ok(ResolvedConfig {
        config,
        profile_name,
        profile,
        provider_name,
        provider,
        model,
        sandbox,
        stream,
        yes,
        json,
        theme,
        max_context_tokens,
        max_output_tokens,
        reasoning_effort,
        resolved_system_prompt,
        system_prompt_file,
        loaded_files,
    })
}

fn read_raw_config(path: &Path) -> Result<RawConfig, ConfigError> {
    let contents = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    toml::from_str::<RawConfig>(&contents).map_err(|source| ConfigError::Parse {
        path: path.to_path_buf(),
        source: Box::new(source),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kharness_test_{label}_{}_{}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn write_file(&self, rel: &str, content: &str) -> PathBuf {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).expect("create parent dirs");
            }
            std::fs::write(&full, content).expect("write temp file");
            full
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn env_from_pairs(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn defaults_resolve_to_openai_sub() {
        let resolved =
            load_resolved_config_with(None, None, false, &CliOverrides::default(), |_| None)
                .expect("defaults should resolve");

        assert_eq!(resolved.profile_name, "openai-sub");
        assert_eq!(resolved.provider_name, "openai_sub");
        assert_eq!(resolved.provider.kind, ProviderKind::CodexCli);
        assert_eq!(resolved.provider.binary.as_deref(), Some("codex"));
        assert_eq!(resolved.sandbox, SandboxMode::ReadOnly);
        assert!(resolved.stream);
        assert!(!resolved.yes);
        assert!(!resolved.json);
        assert!(resolved.loaded_files.is_empty());
    }

    #[test]
    fn planning_md_example_toml_parses_and_validates() {
        let dir = TempDir::new("planning_example");
        let cfg_path = dir.write_file(
            "config.toml",
            r#"
default_profile = "openai-sub"

[agent]
system_prompt = "Sos un asistente técnico conciso y directo."
# system_prompt_file = "./prompts/system.md"
max_steps = 12
max_context_tokens = 32000
stream = true

[providers.openai_sub]
kind = "codex_cli"
binary = "codex"
sandbox = "read-only"

[providers.openai_api]
kind = "openai_compat"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
timeout_secs = 60

[providers.local]
kind = "openai_compat"
base_url = "http://localhost:11434/v1"
api_key_env = ""
timeout_secs = 120

[tools]
enabled = ["read", "edit", "search", "exec"]
confirm_exec = true
exec_timeout_secs = 30
max_output_bytes = 16384

[[tools.custom]]
name = "git_status"
description = "Muestra el estado resumido del repositorio git actual"
command = ["git", "status", "--short"]
confirm = false

[profiles.openai-sub]
provider = "openai_sub"
model = "gpt-5-codex"

[profiles.openai-api]
provider = "openai_api"
model = "gpt-4.1-mini"
temperature = 0.2

[profiles.local]
provider = "local"
model = "qwen2.5-coder:7b"
temperature = 0.1
"#,
        );

        let resolved = load_resolved_config_with(
            Some(&cfg_path),
            None,
            true,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("Planning.md example TOML should validate");

        assert_eq!(resolved.profile_name, "openai-sub");
        assert_eq!(resolved.model.as_deref(), Some("gpt-5-codex"));
        assert_eq!(resolved.config.tools.custom.len(), 1);
        assert_eq!(resolved.config.tools.custom[0].name, "git_status");
        assert!(!resolved.config.tools.custom[0].confirm);
        assert_eq!(resolved.config.providers.len(), 3);
        assert_eq!(resolved.config.profiles.len(), 3);
    }

    #[test]
    fn precedence_hierarchy_defaults_global_project_env_cli() {
        let dir = TempDir::new("precedence");
        let global = dir.write_file(
            "global.toml",
            r#"
default_profile = "global-prof"

[agent]
max_steps = 20
stream = true

[providers.p1]
kind = "codex_cli"
binary = "codex"
sandbox = "read-only"

[profiles.global-prof]
provider = "p1"
model = "global-model"
sandbox = "read-only"

[profiles.project-prof]
provider = "p1"
model = "global-project-model"
sandbox = "workspace-write"
"#,
        );
        let project = dir.write_file(
            ".kharness.toml",
            r#"
default_profile = "project-prof"

[profiles.project-prof]
model = "project-model"
"#,
        );

        // 1) Files only: project beats global
        let files_only = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("files only");
        assert_eq!(files_only.profile_name, "project-prof");
        assert_eq!(files_only.model.as_deref(), Some("project-model"));
        assert_eq!(files_only.sandbox, SandboxMode::WorkspaceWrite);
        assert_eq!(files_only.config.agent.max_steps, 20);
        assert_eq!(files_only.loaded_files, vec![global.clone(), project.clone()]);

        // 2) Env overrides project
        let with_env = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &CliOverrides::default(),
            env_from_pairs(&[
                ("KHARNESS_PROFILE", "global-prof"),
                ("KHARNESS_MODEL", "env-model"),
                ("KHARNESS_SANDBOX", "danger-full-access"),
                ("KHARNESS_YES", "true"),
                ("KHARNESS_JSON", "1"),
                ("KHARNESS_NO_STREAM", "yes"),
            ]),
        )
        .expect("with env");
        assert_eq!(with_env.profile_name, "global-prof");
        assert_eq!(with_env.model.as_deref(), Some("env-model"));
        assert_eq!(with_env.sandbox, SandboxMode::DangerFullAccess);
        assert!(with_env.yes);
        assert!(with_env.json);
        assert!(!with_env.stream);

        // 3) CLI overrides env
        let cli = CliOverrides {
            config_path: None,
            profile: Some("project-prof".to_string()),
            model: Some("cli-model".to_string()),
            sandbox: Some(SandboxMode::ReadOnly),
            yes: false,
            json: false,
            no_stream: false,
        };
        let with_cli = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &cli,
            env_from_pairs(&[
                ("KHARNESS_PROFILE", "global-prof"),
                ("KHARNESS_MODEL", "env-model"),
                ("KHARNESS_SANDBOX", "danger-full-access"),
            ]),
        )
        .expect("with cli");
        assert_eq!(with_cli.profile_name, "project-prof");
        assert_eq!(with_cli.model.as_deref(), Some("cli-model"));
        assert_eq!(with_cli.sandbox, SandboxMode::ReadOnly);
    }

    #[test]
    fn partial_deep_merge_preserves_unspecified_fields_and_merges_custom_tools() {
        let dir = TempDir::new("deep_merge");
        let global = dir.write_file(
            "global.toml",
            r#"
[agent]
max_steps = 25
max_context_tokens = 64000

[[tools.custom]]
name = "git_status"
description = "global status"
command = ["git", "status"]
confirm = true

[[tools.custom]]
name = "cargo_check"
description = "check"
command = ["cargo", "check"]
confirm = false
"#,
        );
        let project = dir.write_file(
            ".kharness.toml",
            r#"
[agent]
max_steps = 8

[profiles.openai-sub]
model = "gpt-5-codex"

[[tools.custom]]
name = "git_status"
description = "short status"
command = ["git", "status", "--short"]
confirm = false
"#,
        );

        let resolved = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("deep merge should succeed");

        // Agent: max_steps overridden by project, max_context_tokens kept from global, stream kept from default
        assert_eq!(resolved.config.agent.max_steps, 8);
        assert_eq!(resolved.config.agent.max_context_tokens, 64_000);
        assert!(resolved.config.agent.stream);

        // Profile: provider preserved from default, model added by project
        assert_eq!(resolved.profile.provider, "openai_sub");
        assert_eq!(resolved.model.as_deref(), Some("gpt-5-codex"));

        // Custom tools: git_status replaced, cargo_check preserved
        assert_eq!(resolved.config.tools.custom.len(), 2);
        let git_status = resolved
            .config
            .tools
            .custom
            .iter()
            .find(|t| t.name == "git_status")
            .expect("git_status exists");
        assert_eq!(git_status.description, "short status");
        assert!(!git_status.confirm);
        assert!(resolved
            .config
            .tools
            .custom
            .iter()
            .any(|t| t.name == "cargo_check"));
    }

    #[test]
    fn error_unknown_toml_field_rejected() {
        let dir = TempDir::new("unknown_field");
        let cfg = dir.write_file(
            "config.toml",
            r#"
[agent]
not_a_real_setting = 123
"#,
        );

        let err = load_resolved_config_with(Some(&cfg), None, true, &CliOverrides::default(), |_| None)
            .expect_err("unknown field should fail");
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn error_missing_profile_and_missing_provider() {
        let cli = CliOverrides {
            profile: Some("does-not-exist".to_string()),
            ..Default::default()
        };
        let err = load_resolved_config_with(None, None, false, &cli, |_| None)
            .expect_err("missing profile should fail");
        assert!(matches!(err, ConfigError::ProfileNotFound { .. }));

        let dir = TempDir::new("missing_provider");
        let cfg = dir.write_file(
            "config.toml",
            r#"
default_profile = "broken"

[profiles.broken]
provider = "ghost_provider"
"#,
        );
        let err = load_resolved_config_with(Some(&cfg), None, true, &CliOverrides::default(), |_| None)
            .expect_err("missing provider should fail");
        assert!(matches!(err, ConfigError::ProviderNotFound { .. }));
    }

    #[test]
    fn error_validation_rules_enforced() {
        let dir = TempDir::new("validation");

        let zero_steps = dir.write_file(
            "zero_steps.toml",
            r#"
[agent]
max_steps = 0
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&zero_steps), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "agent.max_steps"
        ));

        let bad_temp = dir.write_file(
            "bad_temp.toml",
            r#"
[profiles.openai-sub]
temperature = 3.0
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_temp), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "profiles.openai-sub.temperature"
        ));

        let bad_url = dir.write_file(
            "bad_url.toml",
            r#"
[providers.bad_api]
kind = "openai_compat"
base_url = "ftp://example.com"
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_url), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "providers.bad_api.base_url"
        ));

        let empty_cmd = dir.write_file(
            "empty_cmd.toml",
            r#"
[[tools.custom]]
name = "empty"
description = "broken"
command = []
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&empty_cmd), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "tools.custom[0].command"
        ));
    }

    #[test]
    fn error_invalid_env_sandbox_and_missing_explicit_file() {
        let err = load_resolved_config_with(
            None,
            None,
            false,
            &CliOverrides::default(),
            env_from_pairs(&[("KHARNESS_SANDBOX", "invalid-mode")]),
        )
        .expect_err("invalid env sandbox should fail");
        assert!(matches!(
            err,
            ConfigError::InvalidValue { ref field, .. } if field == "KHARNESS_SANDBOX"
        ));

        let missing = PathBuf::from("nonexistent_kharness_config_12345.toml");
        let err = load_resolved_config_with(
            Some(&missing),
            None,
            true,
            &CliOverrides::default(),
            |_| None,
        )
        .expect_err("missing explicit config should fail");
        assert!(matches!(err, ConfigError::MissingExplicitConfig { .. }));
    }

    #[test]
    fn system_prompt_file_resolution_and_override_precedence() {
        let dir = TempDir::new("prompt_file");
        let prompt_path = dir.write_file("prompts/agent.md", "\u{feff}  Repo system prompt.  \n");
        let profile_prompt_path = dir.write_file("prompts/profile.md", "Profile system prompt.");
        let global_prompt_path = dir.write_file("global_prompt.md", "Global file prompt.");

        let global = dir.write_file(
            "global.toml",
            r#"
[agent]
system_prompt_file = "global_prompt.md"
"#,
        );
        let project = dir.write_file(
            ".kharness.toml",
            r#"
[agent]
system_prompt_file = "prompts/agent.md"

[profiles.custom-prof]
provider = "openai_sub"
system_prompt_file = "prompts/profile.md"
"#,
        );

        let resolved = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("agent system_prompt_file should load");
        assert_eq!(resolved.effective_system_prompt(), Some("Repo system prompt."));
        assert_eq!(resolved.system_prompt_file.as_deref(), Some(prompt_path.as_path()));

        // Inline repo system_prompt overrides global system_prompt_file
        let inline_override = dir.write_file(
            "inline_repo.toml",
            r#"
[agent]
system_prompt = "Inline repo override"
"#,
        );
        let resolved_inline = load_resolved_config_with(
            Some(&global),
            Some(&inline_override),
            false,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("inline override should beat global file");
        assert_eq!(resolved_inline.effective_system_prompt(), Some("Inline repo override"));
        assert!(resolved_inline.system_prompt_file.is_none());
        assert!(global_prompt_path.exists());

        // Profile-level system_prompt_file overrides [agent]
        let cli = CliOverrides {
            profile: Some("custom-prof".to_string()),
            ..Default::default()
        };
        let resolved_prof = load_resolved_config_with(
            Some(&global),
            Some(&project),
            false,
            &cli,
            |_| None,
        )
        .expect("profile prompt file should load");
        assert_eq!(
            resolved_prof.effective_system_prompt(),
            Some("Profile system prompt.")
        );
        assert_eq!(
            resolved_prof.system_prompt_file.as_deref(),
            Some(profile_prompt_path.as_path())
        );

        // Missing system_prompt_file returns ConfigError::SystemPromptFile
        let broken = dir.write_file(
            "broken.toml",
            r#"
[agent]
system_prompt_file = "prompts/does_not_exist.md"
"#,
        );
        let err = load_resolved_config_with(
            Some(&broken),
            None,
            true,
            &CliOverrides::default(),
            |_| None,
        )
        .expect_err("missing prompt file should fail");
        assert!(matches!(err, ConfigError::SystemPromptFile { .. }));
    }

    #[test]
    fn find_project_config_discovers_ancestor_and_stops_at_git_root() {
        let dir = TempDir::new("repo_discovery");
        let outer_cfg = dir.write_file(".kharness.toml", "[agent]\nmax_steps = 5\n");
        let repo_root = dir.path.join("repo");
        std::fs::create_dir_all(repo_root.join(".git")).unwrap();
        let nested = repo_root.join("src").join("nested");
        std::fs::create_dir_all(&nested).unwrap();

        // Should stop at `repo` (.git) and NOT leak to outer_cfg
        assert!(outer_cfg.exists());
        assert_eq!(find_project_config(&nested), None);

        let repo_cfg = dir.write_file("repo/.kharness.toml", "[agent]\nmax_steps = 9\n");
        assert_eq!(find_project_config(&nested), Some(repo_cfg));
    }

    #[test]
    fn ui_theme_defaults_to_violet_and_respects_toml_and_env() {
        let defaults = load_resolved_config_with(None, None, false, &CliOverrides::default(), |_| None)
            .expect("defaults");
        assert_eq!(defaults.theme, ThemeId::Violet);

        let dir = TempDir::new("ui_theme");
        let cfg = dir.write_file(
            ".kharness.toml",
            r#"
[ui]
theme = "emerald"
"#,
        );
        let from_toml = load_resolved_config_with(
            None,
            Some(&cfg),
            false,
            &CliOverrides::default(),
            |_| None,
        )
        .expect("toml theme");
        assert_eq!(from_toml.theme, ThemeId::Emerald);

        let from_env = load_resolved_config_with(
            None,
            Some(&cfg),
            false,
            &CliOverrides::default(),
            env_from_pairs(&[("KHARNESS_THEME", "amber")]),
        )
        .expect("env theme");
        assert_eq!(from_env.theme, ThemeId::Amber);
    }

    #[test]
    fn context_budget_defaults_profile_overrides_and_validation() {
        let defaults =
            load_resolved_config_with(None, None, false, &CliOverrides::default(), |_| None)
                .expect("defaults");
        assert_eq!(defaults.max_context_tokens, 16_000);
        assert_eq!(defaults.max_output_tokens, Some(2048));
        assert!(defaults.config.agent.minimal_context);
        assert!(defaults.config.agent.prune_tool_outputs);
        assert_eq!(defaults.config.agent.keep_recent_tool_outputs, 2);
        assert_eq!(defaults.config.agent.compact_threshold_pct, 75);
        assert_eq!(defaults.config.agent.compact_keep_recent, 4);
        assert_eq!(defaults.config.tools.max_output_bytes, 4_096);
        assert_eq!(defaults.config.tools.default_read_lines, 120);
        assert_eq!(defaults.config.tools.default_search_results, 20);
        assert!(defaults.config.tools.strip_ansi);

        let dir = TempDir::new("budget_overrides");
        let cfg = dir.write_file(
            ".kharness.toml",
            r#"
[agent]
max_context_tokens = 18000
max_output_tokens = 1536
minimal_context = false
reasoning_effort = "low"

[tools]
default_read_lines = 80
default_search_results = 15
strip_ansi = false

[profiles.local19k]
provider = "openai_sub"
max_context_tokens = 19000
max_output_tokens = 1024
reasoning_effort = "minimal"
"#,
        );

        let base_res =
            load_resolved_config_with(None, Some(&cfg), false, &CliOverrides::default(), |_| None)
                .expect("base cfg");
        assert_eq!(base_res.max_context_tokens, 18_000);
        assert_eq!(base_res.max_output_tokens, Some(1536));
        assert!(!base_res.config.agent.minimal_context);
        assert_eq!(base_res.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(base_res.config.tools.default_read_lines, 80);
        assert_eq!(base_res.config.tools.default_search_results, 15);
        assert!(!base_res.config.tools.strip_ansi);

        let prof_res = load_resolved_config_with(
            None,
            Some(&cfg),
            false,
            &CliOverrides {
                profile: Some("local19k".into()),
                ..Default::default()
            },
            |_| None,
        )
        .expect("profile override");
        assert_eq!(prof_res.max_context_tokens, 19_000);
        assert_eq!(prof_res.max_output_tokens, Some(1024));
        assert_eq!(prof_res.reasoning_effort.as_deref(), Some("minimal"));

        // Invalid threshold / output tokens rejected
        let bad_pct = dir.write_file(
            "bad_pct.toml",
            "[agent]\ncompact_threshold_pct = 99\n",
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_pct), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "agent.compact_threshold_pct"
        ));

        let bad_out = dir.write_file(
            "bad_out.toml",
            "[profiles.openai-sub]\nmax_output_tokens = 32\n",
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_out), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "profiles.openai-sub.max_output_tokens"
        ));

        let bad_read = dir.write_file(
            "bad_read.toml",
            "[tools]\ndefault_read_lines = 5\n",
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_read), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "tools.default_read_lines"
        ));
    }

    #[test]
    fn provider_server_command_parses_merges_and_validates() {
        let dir = TempDir::new("server_cmd");
        let cfg = dir.write_file(
            "config.toml",
            r#"
[providers.local]
kind = "openai_compat"
base_url = "http://127.0.0.1:8080/v1"
server_command = ["llama-server.exe", "-m", "model.gguf", "-c", "19000"]
server_startup_timeout_secs = 90
"#,
        );

        let resolved =
            load_resolved_config_with(Some(&cfg), None, true, &CliOverrides::default(), |_| None)
                .expect("valid server_command");
        let local = &resolved.config.providers["local"];
        assert_eq!(
            local.server_command.as_ref().expect("cmd"),
            &vec![
                "llama-server.exe".to_string(),
                "-m".to_string(),
                "model.gguf".to_string(),
                "-c".to_string(),
                "19000".to_string(),
            ]
        );
        assert_eq!(local.server_startup_timeout_secs, Some(90));

        let bad_cmd = dir.write_file(
            "bad_cmd.toml",
            r#"
[providers.local]
kind = "openai_compat"
base_url = "http://127.0.0.1:8080/v1"
server_command = []
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_cmd), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "providers.local.server_command"
        ));

        let bad_timeout = dir.write_file(
            "bad_timeout.toml",
            r#"
[providers.local]
kind = "openai_compat"
base_url = "http://127.0.0.1:8080/v1"
server_startup_timeout_secs = 0
"#,
        );
        assert!(matches!(
            load_resolved_config_with(Some(&bad_timeout), None, true, &CliOverrides::default(), |_| None),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "providers.local.server_startup_timeout_secs"
        ));
    }
}
