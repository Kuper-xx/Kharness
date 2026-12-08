use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::SandboxMode;
use crate::provider::Usage;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

/// Participant role in a stored conversation turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

/// Append-only JSONL record stored inside `.kharness/sessions/<id>.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionRecord {
    Meta {
        session_id: String,
        created_at_epoch_secs: u64,
        profile: String,
        model: Option<String>,
        sandbox: SandboxMode,
        provider_thread_id: Option<String>,
    },
    Turn {
        timestamp_epoch_secs: u64,
        role: Role,
        content: String,
    },
    Usage {
        timestamp_epoch_secs: u64,
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
        reasoning_output_tokens: u64,
        latency_ms: u64,
    },
    Compact {
        timestamp_epoch_secs: u64,
        summary: String,
        kept_turns: usize,
    },
}

/// Errors returned while creating, listing, or replaying JSONL sessions.
#[derive(Debug, Error)]
pub enum SessionError {
    #[error("session I/O error at `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse session record at `{path}` line {line}: {source}")]
    Parse {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },

    #[error("no session found matching `{selector}`")]
    NotFound { selector: String },

    #[error("session prefix `{selector}` is ambiguous (matches: {})", matches.join(", "))]
    AmbiguousPrefix {
        selector: String,
        matches: Vec<String>,
    },
}

/// Persistent append-only conversation session.
#[derive(Debug, Clone)]
pub struct Session {
    pub id: String,
    pub path: PathBuf,
    pub created_at_epoch_secs: u64,
    pub profile: String,
    pub model: Option<String>,
    pub sandbox: SandboxMode,
    pub provider_thread_id: Option<String>,
    pub turns: Vec<(Role, String)>,
    compacted_before_idx: usize,
    compaction_summaries: Vec<String>,
    pub total_usage: Usage,
    pub last_latency_ms: Option<u64>,
    pub compactions: usize,
    persisted: bool,
}

/// Returns `<cwd>/.kharness/sessions`.
pub fn sessions_dir(cwd: &Path) -> PathBuf {
    cwd.join(".kharness").join("sessions")
}

/// Returns `<cwd>/.kharness/history.txt`.
pub fn history_path(cwd: &Path) -> PathBuf {
    cwd.join(".kharness").join("history.txt")
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn generate_session_id(epoch_secs: u64) -> String {
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let mix = (u64::from(std::process::id()) << 12) ^ seq ^ (epoch_secs & 0xfff);
    format!("{epoch_secs}-{:04x}", mix & 0xffff)
}

impl Session {
    /// Creates an in-memory session handle; the `.jsonl` file is lazily created on first persisted turn.
    pub fn create(
        dir: &Path,
        profile: &str,
        model: Option<String>,
        sandbox: SandboxMode,
    ) -> Result<Self, SessionError> {
        let created_at_epoch_secs = now_epoch_secs();
        let mut id = generate_session_id(created_at_epoch_secs);
        let mut path = dir.join(format!("{id}.jsonl"));
        while path.exists() {
            id = generate_session_id(created_at_epoch_secs);
            path = dir.join(format!("{id}.jsonl"));
        }

        Ok(Self {
            id,
            path,
            created_at_epoch_secs,
            profile: profile.to_string(),
            model,
            sandbox,
            provider_thread_id: None,
            turns: Vec::new(),
            compacted_before_idx: 0,
            compaction_summaries: Vec::new(),
            total_usage: Usage::default(),
            last_latency_ms: None,
            compactions: 0,
            persisted: false,
        })
    }

    /// Loads a session by `"last"`, exact ID, or unique ID prefix.
    pub fn load(dir: &Path, selector: &str) -> Result<Self, SessionError> {
        let path = resolve_session_path(dir, selector)?;
        let file = fs::File::open(&path).map_err(|source| SessionError::Io {
            path: path.clone(),
            source,
        })?;
        let reader = BufReader::new(file);

        let fallback_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let mut session = Self {
            id: fallback_id,
            path: path.clone(),
            created_at_epoch_secs: 0,
            profile: String::new(),
            model: None,
            sandbox: SandboxMode::ReadOnly,
            provider_thread_id: None,
            turns: Vec::new(),
            compacted_before_idx: 0,
            compaction_summaries: Vec::new(),
            total_usage: Usage::default(),
            last_latency_ms: None,
            compactions: 0,
            persisted: true,
        };

        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|source| SessionError::Io {
                path: path.clone(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record: SessionRecord =
                serde_json::from_str(trimmed).map_err(|source| SessionError::Parse {
                    path: path.clone(),
                    line: idx + 1,
                    source,
                })?;

            match record {
                SessionRecord::Meta {
                    session_id,
                    created_at_epoch_secs,
                    profile,
                    model,
                    sandbox,
                    provider_thread_id,
                } => {
                    session.id = session_id;
                    session.created_at_epoch_secs = created_at_epoch_secs;
                    session.profile = profile;
                    session.model = model;
                    session.sandbox = sandbox;
                    if provider_thread_id.is_some() {
                        session.provider_thread_id = provider_thread_id;
                    }
                }
                SessionRecord::Turn { role, content, .. } => {
                    session.turns.push((role, content));
                }
                SessionRecord::Usage {
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    reasoning_output_tokens,
                    latency_ms,
                    ..
                } => {
                    session.total_usage.input_tokens =
                        session.total_usage.input_tokens.saturating_add(input_tokens);
                    session.total_usage.cached_input_tokens = session
                        .total_usage
                        .cached_input_tokens
                        .saturating_add(cached_input_tokens);
                    session.total_usage.output_tokens = session
                        .total_usage
                        .output_tokens
                        .saturating_add(output_tokens);
                    session.total_usage.reasoning_output_tokens = session
                        .total_usage
                        .reasoning_output_tokens
                        .saturating_add(reasoning_output_tokens);
                    session.last_latency_ms = Some(latency_ms);
                }
                SessionRecord::Compact {
                    summary,
                    kept_turns,
                    ..
                } => {
                    session.compactions += 1;
                    session.compacted_before_idx = session.turns.len().saturating_sub(kept_turns);
                    session.compaction_summaries.push(summary);
                }
            }
        }

        Ok(session)
    }

    pub fn set_provider_thread_id(&mut self, thread_id: String) -> Result<(), SessionError> {
        self.provider_thread_id = Some(thread_id);
        if self.persisted {
            self.append_meta_record()?;
        }
        Ok(())
    }

    pub fn update_runtime_metadata(
        &mut self,
        profile: &str,
        model: Option<String>,
        sandbox: SandboxMode,
    ) -> Result<(), SessionError> {
        self.profile = profile.to_string();
        self.model = model;
        self.sandbox = sandbox;
        if self.persisted {
            self.append_meta_record()?;
        }
        Ok(())
    }

    pub fn append_turn(&mut self, role: Role, content: &str) -> Result<(), SessionError> {
        self.ensure_persisted()?;
        self.turns.push((role, content.to_string()));
        self.append_record(&SessionRecord::Turn {
            timestamp_epoch_secs: now_epoch_secs(),
            role,
            content: content.to_string(),
        })
    }

    pub fn append_usage(&mut self, usage: &Usage, latency_ms: u64) -> Result<(), SessionError> {
        self.ensure_persisted()?;
        self.total_usage.input_tokens = self
            .total_usage
            .input_tokens
            .saturating_add(usage.input_tokens);
        self.total_usage.cached_input_tokens = self
            .total_usage
            .cached_input_tokens
            .saturating_add(usage.cached_input_tokens);
        self.total_usage.output_tokens = self
            .total_usage
            .output_tokens
            .saturating_add(usage.output_tokens);
        self.total_usage.reasoning_output_tokens = self
            .total_usage
            .reasoning_output_tokens
            .saturating_add(usage.reasoning_output_tokens);
        self.last_latency_ms = Some(latency_ms);

        self.append_record(&SessionRecord::Usage {
            timestamp_epoch_secs: now_epoch_secs(),
            input_tokens: usage.input_tokens,
            cached_input_tokens: usage.cached_input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_output_tokens: usage.reasoning_output_tokens,
            latency_ms,
        })
    }

    pub fn record_compaction(
        &mut self,
        summary: String,
        keep_recent_messages: usize,
    ) -> Result<(), SessionError> {
        self.ensure_persisted()?;
        self.compactions += 1;
        self.compacted_before_idx = self.turns.len().saturating_sub(keep_recent_messages);
        self.compaction_summaries.push(summary.clone());

        self.append_record(&SessionRecord::Compact {
            timestamp_epoch_secs: now_epoch_secs(),
            summary,
            kept_turns: keep_recent_messages,
        })
    }

    /// Estimates active context tokens (~4 chars/token) over post-compaction messages.
    pub fn estimated_context_tokens(&self) -> usize {
        let mut chars: usize = self
            .compaction_summaries
            .last()
            .map(|s| s.len())
            .unwrap_or(0);
        for (_, content) in &self.turns[self.compacted_before_idx..] {
            chars = chars.saturating_add(content.len());
        }
        chars.div_ceil(4)
    }

    /// Returns up to `max_messages` recent active turns for display on `--resume`.
    pub fn recent_turns(&self, max_messages: usize) -> &[(Role, String)] {
        let active = &self.turns[self.compacted_before_idx..];
        let start = active.len().saturating_sub(max_messages);
        &active[start..]
    }

    fn ensure_persisted(&mut self) -> Result<(), SessionError> {
        if self.persisted {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|source| SessionError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        self.persisted = true;
        self.append_meta_record()
    }

    fn append_meta_record(&self) -> Result<(), SessionError> {
        self.append_record(&SessionRecord::Meta {
            session_id: self.id.clone(),
            created_at_epoch_secs: self.created_at_epoch_secs,
            profile: self.profile.clone(),
            model: self.model.clone(),
            sandbox: self.sandbox,
            provider_thread_id: self.provider_thread_id.clone(),
        })
    }

    fn append_record(&self, record: &SessionRecord) -> Result<(), SessionError> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|source| SessionError::Io {
                path: self.path.clone(),
                source,
            })?;
        let line = serde_json::to_string(record).map_err(|source| SessionError::Parse {
            path: self.path.clone(),
            line: 0,
            source,
        })?;
        writeln!(file, "{line}").map_err(|source| SessionError::Io {
            path: self.path.clone(),
            source,
        })
    }
}

fn resolve_session_path(dir: &Path, selector: &str) -> Result<PathBuf, SessionError> {
    let selector = selector.trim();
    if selector.is_empty() {
        return Err(SessionError::NotFound {
            selector: selector.to_string(),
        });
    }

    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(SessionError::NotFound {
                selector: selector.to_string(),
            });
        }
        Err(source) => {
            return Err(SessionError::Io {
                path: dir.to_path_buf(),
                source,
            });
        }
    };

    let mut sessions: Vec<(String, PathBuf, SystemTime)> = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|source| SessionError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
        sessions.push((stem.to_string(), path, modified));
    }

    if sessions.is_empty() {
        return Err(SessionError::NotFound {
            selector: selector.to_string(),
        });
    }

    if selector == "last" {
        sessions.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.0.cmp(&a.0)));
        return Ok(sessions.into_iter().next().expect("non-empty").1);
    }

    if let Some((_, path, _)) = sessions.iter().find(|(id, _, _)| id == selector) {
        return Ok(path.clone());
    }

    let matches: Vec<(String, PathBuf)> = sessions
        .into_iter()
        .filter(|(id, _, _)| id.starts_with(selector))
        .map(|(id, p, _)| (id, p))
        .collect();

    match matches.len() {
        0 => Err(SessionError::NotFound {
            selector: selector.to_string(),
        }),
        1 => Ok(matches.into_iter().next().expect("single match").1),
        _ => Err(SessionError::AmbiguousPrefix {
            selector: selector.to_string(),
            matches: matches.into_iter().map(|(id, _)| id).collect(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kharness_session_test_{label}_{}_{}",
                std::process::id(),
                id
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn create_append_and_reload_by_id_and_last() {
        let dir = TempDir::new("reload");
        let mut s1 = Session::create(&dir.path, "openai-sub", Some("gpt-5".into()), SandboxMode::ReadOnly)
            .expect("create s1");
        // Not persisted until first turn
        assert!(!s1.path.exists());

        s1.set_provider_thread_id("thr_1".into()).unwrap();
        s1.append_turn(Role::User, "hello").unwrap();
        s1.append_turn(Role::Assistant, "hi there").unwrap();
        s1.append_usage(
            &Usage {
                input_tokens: 100,
                cached_input_tokens: 20,
                output_tokens: 15,
                reasoning_output_tokens: 0,
            },
            450,
        )
        .unwrap();

        assert!(s1.path.exists());

        let reloaded = Session::load(&dir.path, &s1.id).expect("load exact");
        assert_eq!(reloaded.id, s1.id);
        assert_eq!(reloaded.provider_thread_id.as_deref(), Some("thr_1"));
        assert_eq!(reloaded.turns.len(), 2);
        assert_eq!(reloaded.total_usage.input_tokens, 100);
        assert_eq!(reloaded.last_latency_ms, Some(450));

        let mut s2 = Session::create(&dir.path, "openai-sub", None, SandboxMode::WorkspaceWrite)
            .expect("create s2");
        s2.append_turn(Role::User, "second session").unwrap();

        let last = Session::load(&dir.path, "last").expect("load last");
        assert_eq!(last.id, s2.id);
    }

    #[test]
    fn prefix_lookup_handles_unique_ambiguous_and_missing() {
        let dir = TempDir::new("prefix");
        fs::write(
            dir.path.join("1000-abcd.jsonl"),
            r#"{"type":"meta","session_id":"1000-abcd","created_at_epoch_secs":1000,"profile":"openai-sub","model":null,"sandbox":"read-only","provider_thread_id":null}"#,
        )
        .unwrap();
        fs::write(
            dir.path.join("1000-abef.jsonl"),
            r#"{"type":"meta","session_id":"1000-abef","created_at_epoch_secs":1000,"profile":"openai-sub","model":null,"sandbox":"read-only","provider_thread_id":null}"#,
        )
        .unwrap();

        let unique = Session::load(&dir.path, "1000-abc").expect("unique prefix");
        assert_eq!(unique.id, "1000-abcd");

        let ambig = Session::load(&dir.path, "1000-ab").expect_err("ambiguous");
        assert!(matches!(ambig, SessionError::AmbiguousPrefix { .. }));

        let missing = Session::load(&dir.path, "9999").expect_err("missing");
        assert!(matches!(missing, SessionError::NotFound { .. }));
    }

    #[test]
    fn token_estimation_and_compaction_shrink_active_tokens() {
        let dir = TempDir::new("compact");
        let mut s = Session::create(&dir.path, "openai-sub", None, SandboxMode::ReadOnly).unwrap();
        s.append_turn(Role::User, &"a".repeat(400)).unwrap();
        s.append_turn(Role::Assistant, &"b".repeat(400)).unwrap();
        s.append_turn(Role::User, "short").unwrap();

        let before = s.estimated_context_tokens();
        assert_eq!(before, (400 + 400 + 5usize).div_ceil(4));

        s.record_compaction("summary".into(), 1).unwrap();
        let after = s.estimated_context_tokens();
        assert!(after < before);
        assert_eq!(after, ("summary".len() + "short".len()).div_ceil(4));

        let reloaded = Session::load(&dir.path, &s.id).unwrap();
        assert_eq!(reloaded.compactions, 1);
        assert_eq!(reloaded.estimated_context_tokens(), after);
        assert_eq!(reloaded.recent_turns(5).len(), 1);
    }
}
