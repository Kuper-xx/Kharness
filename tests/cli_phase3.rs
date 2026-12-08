use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kharness_int_p3_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, content).expect("write temp file");
        full
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_kharness(cwd: &Path, global_appdata: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kharness"))
        .args(args)
        .current_dir(cwd)
        .env("APPDATA", global_appdata)
        .env("XDG_CONFIG_HOME", global_appdata)
        .env_remove("KHARNESS_PROFILE")
        .env_remove("KHARNESS_MODEL")
        .env_remove("KHARNESS_SANDBOX")
        .env_remove("KHARNESS_YES")
        .env_remove("KHARNESS_JSON")
        .env_remove("KHARNESS_NO_STREAM")
        .output()
        .expect("spawn kharness")
}

#[test]
fn system_prompt_file_and_nested_repo_discovery_via_print_config_json() {
    let dir = TempDir::new("prompt_discovery");
    let appdata = dir.path.join("appdata");
    fs::create_dir_all(&appdata).unwrap();
    fs::create_dir_all(dir.path.join(".git")).unwrap();

    let prompt_file = dir.write("prompts/repo.md", "Repo-specific prompt from file.");
    dir.write(
        ".kharness.toml",
        r#"
[agent]
system_prompt_file = "prompts/repo.md"
"#,
    );
    let nested = dir.path.join("a").join("b");
    fs::create_dir_all(&nested).unwrap();

    let out = run_kharness(&nested, &appdata, &["--print-config", "--json"]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid JSON from --print-config --json");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["system_prompt"], "Repo-specific prompt from file.");
    assert_eq!(
        json["system_prompt_file"],
        prompt_file.display().to_string()
    );

    // Missing system_prompt_file exits non-zero and emits JSON error with --json
    let broken = TempDir::new("missing_prompt_file");
    broken.write(
        ".kharness.toml",
        r#"
[agent]
system_prompt_file = "prompts/missing.md"
"#,
    );
    let err_out = run_kharness(&broken.path, &appdata, &["--print-config", "--json"]);
    assert!(!err_out.status.success());
    let err_json: serde_json::Value =
        serde_json::from_slice(&err_out.stdout).expect("valid JSON error");
    assert_eq!(err_json["schema_version"], 1);
    assert!(err_json["error"].as_str().is_some());
}

#[test]
fn custom_tool_execution_and_json_output() {
    let dir = TempDir::new("custom_exec");
    let appdata = dir.path.join("appdata");
    fs::create_dir_all(&appdata).unwrap();

    #[cfg(windows)]
    let cmd = r#"["cmd", "/C", "echo"]"#;
    #[cfg(not(windows))]
    let cmd = r#"["echo"]"#;

    dir.write(
        ".kharness.toml",
        &format!(
            r#"
[[tools.custom]]
name = "hello"
description = "Echo arguments"
command = {cmd}
confirm = false
"#
        ),
    );

    let out = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "hello", "--tool-arg", "world", "--json", "--no-stdin"],
    );
    assert!(
        out.status.success(),
        "stdout: {} stderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid tool JSON");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["tool"], "hello");
    assert_eq!(json["exit_code"], 0);
    assert_eq!(json["truncated"], false);
    assert_eq!(json["is_error"], false);
    assert!(
        json["output"]
            .as_str()
            .unwrap_or("")
            .contains("world")
    );
}

#[test]
fn custom_tool_timeout_kills_process_and_returns_json_error() {
    let dir = TempDir::new("custom_timeout");
    let appdata = dir.path.join("appdata");
    fs::create_dir_all(&appdata).unwrap();

    #[cfg(windows)]
    let cmd = r#"["powershell", "-NoProfile", "-Command", "Start-Sleep -Seconds 15"]"#;
    #[cfg(not(windows))]
    let cmd = r#"["sleep", "15"]"#;

    dir.write(
        ".kharness.toml",
        &format!(
            r#"
[[tools.custom]]
name = "sleeper"
description = "Sleeps past timeout"
command = {cmd}
confirm = false
timeout_secs = 1
"#
        ),
    );

    let start = Instant::now();
    let out = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "sleeper", "--json", "--no-stdin"],
    );
    let elapsed = start.elapsed();

    assert!(!out.status.success());
    assert!(elapsed.as_secs() < 10, "took too long: {elapsed:?}");

    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON error");
    assert_eq!(json["schema_version"], 1);
    let msg = json["error"].as_str().unwrap_or("");
    assert!(msg.contains("timed out"), "unexpected error: {msg}");
}

#[test]
fn custom_tool_head_tail_truncation_respects_max_output_bytes() {
    let dir = TempDir::new("head_tail");
    let appdata = dir.path.join("appdata");
    fs::create_dir_all(&appdata).unwrap();

    #[cfg(windows)]
    let cmd = r#"["powershell", "-NoProfile", "-Command", "Write-Output ('START_MARKER' + ('x' * 4000) + 'END_MARKER')"]"#;
    #[cfg(not(windows))]
    let cmd = r#"["sh", "-c", "printf 'START_MARKER'; printf 'x%.0s' $(seq 1 4000); printf 'END_MARKER\n'"]"#;

    dir.write(
        ".kharness.toml",
        &format!(
            r#"
[tools]
max_output_bytes = 256

[[tools.custom]]
name = "big_out"
description = "Emits >4KB output"
command = {cmd}
confirm = false
"#
        ),
    );

    let out = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "big_out", "--json", "--no-stdin"],
    );
    assert!(
        out.status.success(),
        "stdout: {} stderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["truncated"], true);

    let output = json["output"].as_str().expect("output string");
    assert!(
        output.len() <= 256,
        "output exceeded 256 bytes: {} bytes",
        output.len()
    );
    assert!(output.contains("START_MARKER"), "missing START_MARKER in `{output}`");
    assert!(output.contains("bytes omitidos"), "missing omitted marker in `{output}`");
    assert!(output.contains("END_MARKER"), "missing END_MARKER in `{output}`");
}

#[test]
fn custom_tool_sandbox_and_confirmation_policies() {
    let dir = TempDir::new("policies");
    let appdata = dir.path.join("appdata");
    fs::create_dir_all(&appdata).unwrap();

    #[cfg(windows)]
    let mut_cmd = r#"["cmd", "/C", "echo", "mutated"]"#;
    #[cfg(not(windows))]
    let mut_cmd = r#"["echo", "mutated"]"#;

    #[cfg(windows)]
    let conf_cmd = r#"["cmd", "/C", "echo", "confirmed"]"#;
    #[cfg(not(windows))]
    let conf_cmd = r#"["echo", "confirmed"]"#;

    dir.write(
        ".kharness.toml",
        &format!(
            r#"
[[tools.custom]]
name = "mutator"
description = "Mutating tool"
command = {mut_cmd}
confirm = true
mutates = true

[[tools.custom]]
name = "confirm_only"
description = "Needs confirmation"
command = {conf_cmd}
confirm = true
mutates = false
"#
        ),
    );

    // 1) Mutating tool denied in default read-only sandbox (even with --yes)
    let ro_out = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "mutator", "--yes", "--json", "--no-stdin"],
    );
    assert!(!ro_out.status.success());
    let ro_json: serde_json::Value = serde_json::from_slice(&ro_out.stdout).unwrap();
    assert!(ro_json["error"].as_str().unwrap_or("").contains("sandbox"));

    // 2) Mutating tool succeeds with workspace-write + --yes
    let ww_out = run_kharness(
        &dir.path,
        &appdata,
        &[
            "-s",
            "workspace-write",
            "--yes",
            "--run-tool",
            "mutator",
            "--json",
            "--no-stdin",
        ],
    );
    assert!(ww_out.status.success());
    let ww_json: serde_json::Value = serde_json::from_slice(&ww_out.stdout).unwrap();
    assert!(ww_json["output"].as_str().unwrap_or("").contains("mutated"));

    // 3) Confirm-required tool denied without --yes in non-TTY run
    let no_yes = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "confirm_only", "--json", "--no-stdin"],
    );
    assert!(!no_yes.status.success());
    let no_yes_json: serde_json::Value = serde_json::from_slice(&no_yes.stdout).unwrap();
    assert!(no_yes_json["error"].as_str().unwrap_or("").contains("cancelled"));

    // 4) Confirm-required tool succeeds with --yes
    let with_yes = run_kharness(
        &dir.path,
        &appdata,
        &["--run-tool", "confirm_only", "--yes", "--json", "--no-stdin"],
    );
    assert!(with_yes.status.success());
    let yes_json: serde_json::Value = serde_json::from_slice(&with_yes.stdout).unwrap();
    assert!(yes_json["output"].as_str().unwrap_or("").contains("confirmed"));
}
