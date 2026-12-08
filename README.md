# kharness

Minimalist, fast, low-resource AI agent harness written in Rust — built for **low context usage** (fits comfortably inside ~19k-token local models) while keeping startup ~11 ms, idle RAM ~5 MB, and binary size ~4.2 MB.

## Features

- **Multi-backend**:
  - **ChatGPT subscription** via local `codex app-server --stdio` / `codex exec` (uses each user's own `codex login`).
  - **Local LLMs** via `openai_compat` (Ollama, LM Studio, `llama-server`, vLLM), with optional lazy on-demand `server_command` auto-start and automatic reuse if already running.
  - **Cloud APIs**: OpenAI-compatible HTTP/SSE and Anthropic `/v1/messages` (with prompt caching).
- **Aggressive context & token savings**:
  - Default `16k` context budget (`local-19k` preset), `2048` max output tokens, `minimal_context = true`.
  - Tool schemas filtered by sandbox (`read-only` omits mutating tools).
  - Automatic pruning of stale tool outputs, anti-duplicate call guard, per-step dynamic byte caps, ANSI/progress-bar sanitization, and 25% head / 75% tail truncation.
- **Lightweight built-in tools + TOML custom tools**:
  - `read` (line windows & compact dir listing), `search` (grouped hits, `files_only`, lockfile skip), `edit`, `exec`, `web_search` (Bing RSS + DuckDuckGo + live weather), `web_fetch` (clean text extraction), plus declarative `[[tools.custom]]`.
- **Interactive stylized inline REPL**:
  - Rounded framed prompt, `/` command autocomplete, `↑`/`↓` interactive selectors, `/themes` live preview, `/budget` presets (`ultra`, `local-19k`, `balanced`, `full`), persistent `.kharness/sessions/*.jsonl`, and `--resume <id|last>`.

## Build from Source

Requires Rust (`stable` toolchain):

```sh
cargo build --release
```

The compiled binary is written to `target/release/kharness` (or `target\release\kharness.exe` on Windows).

## Quick Start

### 1. Create your personal config

Copy [config.example.toml](config.example.toml) to your user config folder (kept **outside** the git repo):

- **Windows**: `%APPDATA%\kharness\config.toml`
- **Linux / macOS**: `~/.config/kharness/config.toml`
- **Per-project override**: `.kharness.toml` in any repo root

> **Privacy note:** `kharness` never bundles credentials or local model paths. API keys are read from environment variables (`api_key_env`), Codex uses each user's own `codex login`, and session logs stay in `.kharness/` (gitignored).

### 2. Run

```sh
# Interactive REPL (default profile)
kharness

# Start directly with a local model profile
kharness -p local-ollama
kharness -p local-llama-server

# One-shot prompt or piped stdin
kharness "explain src/main.rs"
cargo test 2>&1 | kharness "summarize the failing tests"

# Resume last session
kharness --resume last
```

Inside the REPL, switch anytime with `/profile` or `/model`, or tune token limits live with `/budget`.

## Using Local Models (`Ollama`, `LM Studio`, `llama.cpp`)

1. Edit your global `config.toml` (`%APPDATA%\kharness\config.toml` or `~/.config/kharness/config.toml`):
   - **Ollama / LM Studio**: set `base_url = "http://127.0.0.1:11434/v1"` (or `:1234/v1`) and set `model = "<your-model>"` under `[profiles.local-ollama]`.
   - **`llama-server` (GGUF)**: update `server_command` with your `llama-server` binary and `.gguf` path under `[providers.local_llama_server]`. When you send a message in `-p local-llama-server`, `kharness` will reuse an already running server on that port or launch it automatically on demand.
2. Select it via `kharness -p <profile>` or `/profile` inside the REPL (or set `default_profile = "<profile>"` in `config.toml`).
3. Set `sandbox = "workspace-write"` on the profile if you want the model to use `exec` and `edit` (with `[approve]` confirmation unless `-y` / `confirm_exec = false`).

## REPL Commands

| Command | Description |
| :--- | :--- |
| `/budget [preset]` | Switch context/usage budget (`ultra`, `local-19k`, `balanced`, `full`) |
| `/profile [name]` | Switch provider/model profile |
| `/model [name]` | Select or override active model |
| `/sandbox [mode]` | Change `read-only` / `workspace-write` / `danger-full-access` |
| `/themes [name]` | Choose color theme with live preview (`violet`, `cyan`, `emerald`, `amber`, `rose`, `mono`) |
| `/tools` / `/run` | List or run `[[tools.custom]]` tools |
| `/compact` / `/clear` | Compact context or start a fresh session |
| `/stats` | Inspect context estimate, pruned outputs, and token usage |
| `/help` / `/exit` | Show command reference or quit |

## Verification

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```
