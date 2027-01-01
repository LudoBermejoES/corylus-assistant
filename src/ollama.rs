//! Ollama HTTP backend implementation.
//!
//! Probes for an existing Ollama server, starts one if the binary is present,
//! or provisions a private copy into `<data_dir>/bin/` from a vendored zip.
//! All inference traffic stays on 127.0.0.1:11434.
//!
//! # Install strategy
//!
//! We never run `install.sh`, never call `sudo`, and never touch system paths.
//! Instead, `provision_ollama()` downloads a pre-built platform zip (produced by
//! `scripts/prepare_ollama.py` and uploaded to a GitHub Release), verifies its
//! SHA-256, and extracts the files into `<data_dir>/bin/`.  The Ollama server is
//! then started with `OLLAMA_MODELS=<data_dir>/models` so all model weights also
//! live under the app's own data directory and uninstall is a simple `rm -rf`.
//!
//! If the user already has a system Ollama on PATH we reuse it as-is (no model
//! relocation — they own that install).
//!
//! GPU support is a separate, consented add-on (see `gpu.rs`). The server's
//! output goes to `ollama-server.log` in the app log dir, which is also where
//! the backend Ollama picked (`inference compute … library=`) is read from.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender as Sender;
use tracing::{info, warn, error};

use futures_util::StreamExt;
use sha2::{Digest, Sha256};

use crate::{
    AssistantState, EngineConfig, Result,
    backend::{AssistantBackend, ChatMessage, ChatToken},
    error::AssistantError,
};

// ── Asset constants ────────────────────────────────────────────────────────────

const OLLAMA_VERSION: &str = "v0.30.10-1";

// SHA-256 of the repacked zips produced by scripts/prepare_ollama.py.
// Update these (and OLLAMA_VERSION above) whenever the script is re-run.
// Each constant is cfg-gated to the platform that consumes it in
// `platform_asset()`, so only the relevant one is compiled per target.
#[cfg(target_os = "macos")]
const OLLAMA_SHA256_MACOS_UNIVERSAL: &str =
    "11f889a1ab3c4b3f91561a3b54b2438a30029c271aa07da22e6f38e511fe4781";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const OLLAMA_SHA256_LINUX_X86_64: &str =
    "d6109b0be28b4b285ca49b435c82941f6d04cdfaadc08fa512e40a03668bb10a";
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const OLLAMA_SHA256_LINUX_AARCH64: &str =
    "8602ed350edf273d07e357aa60c328d5b6d4a79111bb1949987aa9f2bf738489";
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const OLLAMA_SHA256_WINDOWS_X86_64: &str =
    "a037da7ff3f49f7dfc2431a42686b3027a75ecb3e6684276e6b9f15938fb37cd";

// Base URL for the vendored zips on the rust-assistant GitHub Release.
pub(crate) const ASSET_BASE_URL: &str =
    "https://github.com/LudoBermejoES/corylus-assistant/releases/download";
// GitHub Release tag for the asset zips (may differ from OLLAMA_VERSION when
// we repack with fixes without bumping the upstream Ollama version).
const ASSET_RELEASE_TAG: &str = "v0.30.10";

// ── Misc constants ─────────────────────────────────────────────────────────────

const HEALTH_TIMEOUT_SECS: u64 = 3;
/// Name of the version marker file written after a successful private install.
const VERSION_FILE: &str = "ollama-version.json";
/// Server log in the app log dir, rotated to `.1` past this size at spawn.
const SERVER_LOG: &str = "ollama-server.log";
const SERVER_LOG_MAX_BYTES: u64 = 5 * 1024 * 1024;

// ── OllamaBackend ──────────────────────────────────────────────────────────────

pub struct OllamaBackend {
    pub config: EngineConfig,
    pub state: AssistantState,
    client: reqwest::Client,
    /// True when Corylus provisioned its own private Ollama binary.
    /// In that case we set OLLAMA_MODELS so weights stay under our data dir.
    pub(crate) engine_managed_install: bool,
    /// Set to true by the engine to abort an in-progress pull after the current chunk.
    cancel: Arc<AtomicBool>,
    /// App log dir for `ollama-server.log`; `<data_dir>/logs` until set.
    pub(crate) log_dir: Option<PathBuf>,
    /// The server we spawned this session, if any.
    child: Option<tokio::process::Child>,
    /// Log file and its length when the last server was spawned.
    spawn_log: Option<(PathBuf, u64)>,
    /// How long `ensure_server_running` waits for a freshly spawned server.
    pub(crate) server_start_timeout: Duration,
}

/// Takes the whole lines out of `pending`: a network chunk can end in the middle of one.
fn whole_lines(pending: &mut Vec<u8>) -> Vec<Vec<u8>> {
    let Some(end) = pending.iter().rposition(|&b| b == b'\n') else { return vec![] };
    let rest = pending.split_off(end + 1);
    let whole = std::mem::replace(pending, rest);
    whole.split(|&b| b == b'\n').filter(|line| !line.is_empty()).map(<[u8]>::to_vec).collect()
}

impl OllamaBackend {
    pub fn new(config: EngineConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("HTTP client build");
        Self {
            state: AssistantState::NotInstalled,
            config,
            client,
            engine_managed_install: false,
            cancel: Arc::new(AtomicBool::new(false)),
            log_dir: None,
            child: None,
            spawn_log: None,
            server_start_timeout: Duration::from_secs(30),
        }
    }

    pub fn set_cancel(&mut self, cancel: Arc<AtomicBool>) {
        self.cancel = cancel;
    }

    // ── Server health ──────────────────────────────────────────────────────────

    async fn server_alive(&self) -> bool {
        let alive = self.client
            .get(format!("{}/api/tags", self.config.ollama_endpoint))
            .timeout(Duration::from_secs(HEALTH_TIMEOUT_SECS))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        info!("[assistant] server_alive: {}", alive);
        alive
    }

    /// Download one model into Ollama's store unless it is there, telling `on_status`
    /// how far it is. Stops when the engine's cancel flag is set.
    pub(crate) async fn download(
        &self,
        model_id: &str,
        on_status: &(impl Fn(AssistantState) + Send + Sync),
    ) -> Result<()> {
        if self.model_present(model_id).await {
            info!("[assistant] model {} already present", model_id);
            return Ok(());
        }
        info!("[assistant] pulling model {}", model_id);
        on_status(AssistantState::Downloading { downloaded: 0, total: None });

        let resp = self
            .client
            .post(format!("{}/api/pull", self.config.ollama_endpoint))
            .json(&serde_json::json!({ "name": model_id, "stream": true }))
            .timeout(Duration::from_secs(3600))
            .send()
            .await?;
        if !resp.status().is_success() {
            let why = resp.text().await.unwrap_or_default();
            return Err(AssistantError::ModelNotAvailable(format!("{model_id}: {why}")));
        }

        let mut stream = resp.bytes_stream();
        let mut pending = Vec::new();
        while let Some(chunk) = stream.next().await {
            if self.cancel.load(Ordering::Relaxed) {
                info!("[assistant] pull cancelled by user");
                return Err(AssistantError::Internal("Download cancelled".into()));
            }
            pending.extend_from_slice(&chunk?);
            for line in whole_lines(&mut pending) {
                let Ok(val) = serde_json::from_slice::<serde_json::Value>(&line) else { continue };
                // Ollama answers 200 and says in the stream that it failed.
                if let Some(why) = val["error"].as_str() {
                    return Err(AssistantError::ModelNotAvailable(format!("{model_id}: {why}")));
                }
                if let Some(downloaded) = val["completed"].as_u64() {
                    on_status(AssistantState::Downloading { downloaded, total: val["total"].as_u64() });
                }
                if val["status"] == "success" {
                    info!("[assistant] model {} downloaded", model_id);
                    return Ok(());
                }
            }
        }
        Err(AssistantError::Internal(format!("the download of {model_id} ended before it was whole")))
    }

    /// Pull the embedding model if it is not yet present. Safe to call on every index.
    pub(crate) async fn ensure_embedding_model(&self) -> Result<()> {
        let embed_id = self.config.embedding_model.clone();
        if self.model_present(&embed_id).await {
            return Ok(());
        }
        info!("[assistant] embedding model {} not present, pulling now", embed_id);
        let resp = self
            .client
            .post(format!("{}/api/pull", self.config.ollama_endpoint))
            .json(&serde_json::json!({ "name": embed_id, "stream": true }))
            .send()
            .await
            .map_err(AssistantError::Http)?;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(AssistantError::Http)?;
            for line in chunk.split(|&b| b == b'\n') {
                if line.is_empty() { continue; }
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(line) {
                    if val.get("status").and_then(|v| v.as_str()) == Some("success") {
                        break;
                    }
                }
            }
        }
        info!("[assistant] embedding model {} ready", embed_id);
        Ok(())
    }

    pub(crate) async fn ensure_server_running(&mut self) -> Result<()> {
        info!("[assistant] ensure_server_running: checking if server is alive");
        if self.server_alive().await {
            info!("[assistant] ensure_server_running: server already alive");
            return Ok(());
        }
        info!("[assistant] ensure_server_running: server not alive, engine_managed_install={}", self.engine_managed_install);

        let bin = self.ollama_binary_path();
        let Some(bin_path) = bin else {
            warn!("[assistant] ensure_server_running: no ollama binary found");
            return Err(AssistantError::OllamaNotInstalled);
        };

        // Here and not after the download: an install that was made without it works again.
        #[cfg(unix)]
        if self.engine_managed_install {
            mark_runnable(&self.config.data_dir.join("bin"));
        }

        info!("[assistant] starting ollama serve from {}", bin_path.display());
        let mut cmd = tokio::process::Command::new(&bin_path);
        cmd.arg("serve");
        match self.open_server_log() {
            Ok((file, path, offset)) => {
                cmd.stdout(file.try_clone().map(std::process::Stdio::from).unwrap_or_else(|_| std::process::Stdio::null()))
                    .stderr(std::process::Stdio::from(file));
                info!("[assistant] ollama server log: {}", path.display());
                self.spawn_log = Some((path, offset));
            }
            Err(e) => {
                warn!("[assistant] cannot open ollama server log: {}", e);
                cmd.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
                self.spawn_log = None;
            }
        }

        if self.engine_managed_install {
            let models_dir = self.config.data_dir.join("models");
            cmd.env("OLLAMA_MODELS", &models_dir);
            // Also put the private bin dir on PATH so dylib/so resolution works
            let bin_dir = self.config.data_dir.join("bin");
            prepend_path_env(&mut cmd, &bin_dir);
            info!("[assistant] OLLAMA_MODELS={}", models_dir.display());
            // Only once GPU support was installed; otherwise Ollama picks as before.
            if let Some(gpu) = crate::gpu::load_state(&self.config.data_dir) {
                let lib = gpu.effective().llm_library();
                cmd.env("OLLAMA_LLM_LIBRARY", lib);
                info!("[assistant] OLLAMA_LLM_LIBRARY={}", lib);
            }
        }

        match cmd.spawn() {
            Ok(child) => {
                info!("[assistant] ollama serve spawned");
                self.child = Some(child);
            }
            Err(e) => {
                warn!("[assistant] failed to spawn ollama serve: {}", e);
                return Err(AssistantError::OllamaServerStart(format!("cannot launch {}: {e}", bin_path.display())));
            }
        }

        // Poll until the server answers, the child dies, or the timeout passes
        // (a cold GPU start can take well over the old 8 s).
        let deadline = tokio::time::Instant::now() + self.server_start_timeout;
        while tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(250)).await;
            if self.server_alive().await {
                info!("[assistant] ollama server started");
                return Ok(());
            }
            if let Some(Ok(Some(status))) = self.child.as_mut().map(|c| c.try_wait()) {
                self.child = None;
                warn!("[assistant] ollama serve exited early: {}", status);
                return Err(AssistantError::OllamaServerStart(format!("the server exited ({status}); see {SERVER_LOG}")));
            }
        }
        warn!("[assistant] ollama serve did not start in {:?}", self.server_start_timeout);
        Err(AssistantError::OllamaServerStart(format!("no answer after {}s; see {SERVER_LOG}", self.server_start_timeout.as_secs())))
    }

    /// Open `ollama-server.log` for appending, rotating it first when large.
    /// Returns the file, its path and its length (where this run starts).
    fn open_server_log(&self) -> std::io::Result<(std::fs::File, PathBuf, u64)> {
        let dir = self.log_dir.clone().unwrap_or_else(|| self.config.data_dir.join("logs"));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(SERVER_LOG);
        if std::fs::metadata(&path).map(|m| m.len() > SERVER_LOG_MAX_BYTES).unwrap_or(false) {
            let _ = std::fs::rename(&path, dir.join(format!("{SERVER_LOG}.1")));
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        let offset = file.metadata()?.len();
        Ok((file, path, offset))
    }

    /// Stop the server Corylus started: the child from this session and any
    /// process running from `<data_dir>/bin` (a server left by an earlier
    /// session, and its runners). Never touches a system Ollama.
    pub(crate) async fn stop_managed_server(&mut self) {
        if !self.engine_managed_install {
            return;
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.kill().await;
        }
        stop_programs_of(&self.config.data_dir.join("bin")).await;
        for _ in 0..20 {
            if !self.server_alive().await {
                break;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// `library=` values the last spawned server logged, waiting up to 20 s
    /// for GPU discovery to finish.
    async fn spawned_inference_libraries(&self) -> Vec<String> {
        let Some((path, offset)) = self.spawn_log.clone() else { return Vec::new() };
        for _ in 0..40 {
            if let Ok(bytes) = std::fs::read(&path) {
                let start = (offset as usize).min(bytes.len());
                let libs = crate::gpu::inference_libraries(&String::from_utf8_lossy(&bytes[start..]));
                if !libs.is_empty() {
                    return libs;
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        Vec::new()
    }

    /// Restart the managed server with the backend in `gpu.json` and check the
    /// log for it. On a mismatch, record why and fall back (CUDA → Vulkan if
    /// installed → CPU) until something comes up.
    pub(crate) async fn restart_and_verify(&mut self) -> Result<crate::gpu::GpuState> {
        let data_dir = self.config.data_dir.clone();
        let mut fell_back = false;
        loop {
            let mut state = crate::gpu::load_state(&data_dir).unwrap_or_default();
            let wanted = state.effective();
            self.stop_managed_server().await;
            self.ensure_server_running().await?;
            let observed = self.spawned_inference_libraries().await;
            info!("[assistant] gpu: wanted {:?}, Ollama reported {:?}", wanted, observed);
            if crate::gpu::libraries_include(&observed, wanted) {
                if !fell_back {
                    state.note = None; // keep the reason when this start is a fallback
                }
                crate::gpu::save_state(&data_dir, &state)?;
                return Ok(state);
            }
            let next = state.record_failure(wanted, &observed);
            warn!("[assistant] gpu: {}", state.note.as_deref().unwrap_or(""));
            crate::gpu::save_state(&data_dir, &state)?;
            if next.is_none() {
                return Ok(state);
            }
            fell_back = true;
        }
    }

    // ── Binary detection ───────────────────────────────────────────────────────

    /// Returns the path to use for `ollama` invocations, or `None` if neither
    /// the private copy nor a system install is present.
    ///
    /// Priority:
    ///   1. Private copy in `<data_dir>/bin/ollama[.exe]`  (managed by Corylus)
    ///   2. System Ollama on PATH                           (user's own install)
    fn ollama_binary_path(&self) -> Option<PathBuf> {
        let private = self.private_bin_path();
        if private.exists() {
            return Some(private);
        }
        which::which("ollama").ok()
    }

    fn private_bin_path(&self) -> PathBuf {
        let bin_name = if cfg!(target_os = "windows") { "ollama.exe" } else { "ollama" };
        self.config.data_dir.join("bin").join(bin_name)
    }

    fn ollama_binary_present(&self) -> bool {
        self.ollama_binary_path().is_some()
    }

    pub(crate) fn private_install_present(&self) -> bool {
        // Check the version marker so we know the install is complete, not partial.
        let marker = self.config.data_dir.join(VERSION_FILE);
        if !marker.exists() {
            return false;
        }
        let Ok(json) = std::fs::read_to_string(&marker) else { return false; };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&json) else { return false; };
        v.get("version").and_then(|s| s.as_str()) == Some(OLLAMA_VERSION)
    }

    // ── Model presence ─────────────────────────────────────────────────────────

    async fn model_present(&self, model_id: &str) -> bool {
        let Ok(resp) = self
            .client
            .get(format!("{}/api/tags", self.config.ollama_endpoint))
            .send()
            .await
        else {
            return false;
        };
        let Ok(body) = resp.json::<serde_json::Value>().await else {
            return false;
        };
        // Match exact tag (e.g. "qwen3:14b") or tag-less name matching ":latest"
        // (e.g. model_id "nomic-embed-text" matches "nomic-embed-text:latest").
        // Do NOT use prefix matching — "qwen3:1.7b" must not satisfy "qwen3:14b".
        body.get("models")
            .and_then(|m| m.as_array())
            .map(|arr| {
                arr.iter().any(|m| {
                    m.get("name")
                        .and_then(|n| n.as_str())
                        .map(|n| {
                            n == model_id
                                || (!model_id.contains(':')
                                    && n == format!("{}:latest", model_id))
                        })
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    }

    /// Return the names of all locally downloaded Ollama models.
    pub async fn list_local_models(&self) -> Result<Vec<String>> {
        let resp = self
            .client
            .get(format!("{}/api/tags", self.config.ollama_endpoint))
            .send()
            .await?;
        let body = resp.json::<serde_json::Value>().await?;
        let names = body
            .get("models")
            .and_then(|m| m.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("name").and_then(|n| n.as_str()).map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(names)
    }

    /// Delete a model from Ollama's local store (calls `DELETE /api/delete`).
    pub async fn delete_model(&self, model_id: &str) -> Result<()> {
        let resp = self
            .client
            .delete(format!("{}/api/delete", self.config.ollama_endpoint))
            .json(&serde_json::json!({ "name": model_id }))
            .send()
            .await?;
        if resp.status().is_success() {
            Ok(())
        } else {
            let msg = resp.text().await.unwrap_or_default();
            Err(AssistantError::OllamaInstallFailed(format!(
                "delete failed: {}",
                msg
            )))
        }
    }

    // ── Provision ──────────────────────────────────────────────────────────────

    async fn provision_ollama(
        &mut self,
        on_status: &(dyn Fn(AssistantState) + Sync),
    ) -> Result<()> {
        if self.private_install_present() {
            info!("[assistant] private Ollama {} already provisioned", OLLAMA_VERSION);
            self.engine_managed_install = true;
            return Ok(());
        }

        let (asset_name, sha256_expected) = platform_asset()?;
        let url = format!("{}/{}/{}", ASSET_BASE_URL, ASSET_RELEASE_TAG, asset_name);
        let bin_dir = self.config.data_dir.join("bin");
        tokio::fs::create_dir_all(&bin_dir).await?;

        info!("[assistant] downloading Ollama from {}", url);

        // ── Download with progress ────────────────────────────────────────────
        let part_path = self.config.data_dir.join("ollama.part");
        {
            let resp = self
                .client
                .get(&url)
                .timeout(Duration::from_secs(600))
                .send()
                .await
                .map_err(AssistantError::Http)?
                .error_for_status()
                .map_err(AssistantError::Http)?;

            let total = resp.content_length();
            let mut downloaded: u64 = 0;
            let mut stream = resp.bytes_stream();
            let mut file = tokio::fs::File::create(&part_path).await?;

            use tokio::io::AsyncWriteExt;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(AssistantError::Http)?;
                file.write_all(&chunk).await?;
                downloaded += chunk.len() as u64;
                on_status(AssistantState::Downloading { downloaded, total });
            }
            file.flush().await?;
        }

        // ── SHA-256 verify ────────────────────────────────────────────────────
        info!("[assistant] verifying Ollama zip checksum");
        {
            let data = tokio::fs::read(&part_path).await?;
            let actual = hex::encode(Sha256::digest(&data));
            if actual != sha256_expected {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(AssistantError::OllamaInstallFailed(format!(
                    "SHA-256 mismatch: expected {sha256_expected}, got {actual}"
                )));
            }
        }
        info!("[assistant] Ollama zip checksum ok");

        // ── Extract zip into bin_dir ──────────────────────────────────────────
        let part_path_clone = part_path.clone();
        let bin_dir_clone = bin_dir.clone();
        tokio::task::spawn_blocking(move || extract_zip(&part_path_clone, &bin_dir_clone))
            .await
            .map_err(|e| AssistantError::OllamaInstallFailed(e.to_string()))??;

        let _ = tokio::fs::remove_file(&part_path).await;

        // Write version marker
        let marker = serde_json::json!({ "version": OLLAMA_VERSION });
        tokio::fs::write(
            self.config.data_dir.join(VERSION_FILE),
            serde_json::to_string_pretty(&marker)?,
        )
        .await?;

        info!(
            "[assistant] Ollama {} provisioned at {}",
            OLLAMA_VERSION,
            bin_dir.display()
        );
        self.engine_managed_install = true;
        Ok(())
    }
}

// ── AssistantBackend impl ──────────────────────────────────────────────────────

impl AssistantBackend for OllamaBackend {
    fn probe(&mut self) -> AssistantState {
        let binary_present = self.ollama_binary_present();
        let private_install = self.private_install_present();
        info!("[assistant] probe: binary_present={} private_install={} data_dir={}", binary_present, private_install, self.config.data_dir.display());
        if binary_present {
            self.state = AssistantState::ServerDown;
        } else {
            self.state = AssistantState::NeedsInstall;
        }
        if private_install {
            self.engine_managed_install = true;
        }
        info!("[assistant] probe: state={:?} engine_managed_install={}", self.state, self.engine_managed_install);
        self.state.clone()
    }

    async fn ensure_ready(
        &mut self,
        on_status: impl Fn(AssistantState) + Send + Sync + 'static,
    ) -> Result<()> {
        on_status(AssistantState::NotInstalled);

        // Step 1: provision if neither private nor system Ollama is present
        if !self.ollama_binary_present() {
            on_status(AssistantState::NeedsInstall);
            self.provision_ollama(&on_status).await?;
        } else if self.private_install_present() {
            self.engine_managed_install = true;
        }

        // Step 2: start the server
        self.ensure_server_running().await?;
        on_status(AssistantState::ServerDown);

        // Step 3: pull the model
        self.pull_model(on_status).await
    }

    async fn pull_model(
        &mut self,
        on_status: impl Fn(AssistantState) + Send + Sync + 'static,
    ) -> Result<()> {
        self.ensure_server_running().await?;

        let model_id = self.config.model_id.clone();
        if self.model_present(&model_id).await {
            info!("[assistant] model {} already present", model_id);
            self.state = AssistantState::Ready;
            on_status(AssistantState::Ready);
            return Ok(());
        }

        if let Err(e) = self.download(&model_id, &on_status).await {
            // Left at Downloading, it would refuse every later pull.
            self.state = AssistantState::ServerDown;
            on_status(AssistantState::ServerDown);
            return Err(e);
        }

        self.state = AssistantState::Ready;
        on_status(AssistantState::Ready);
        info!("[assistant] model {} ready", model_id);

        // Also pull the embedding model if it differs from the chat model.
        let embed_id = self.config.embedding_model.clone();
        if embed_id != model_id {
            if self.model_present(&embed_id).await {
                info!("[assistant] embedding model {} already present", embed_id);
            } else {
                info!("[assistant] pulling embedding model {}", embed_id);
                on_status(AssistantState::Downloading { downloaded: 0, total: None });
                let resp = self
                    .client
                    .post(format!("{}/api/pull", self.config.ollama_endpoint))
                    .json(&serde_json::json!({ "name": embed_id, "stream": true }))
                    .timeout(Duration::from_secs(3600))
                    .send()
                    .await
                    .map_err(AssistantError::Http)?;
                let mut stream = resp.bytes_stream();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk.map_err(AssistantError::Http)?;
                    for line in chunk.split(|&b| b == b'\n') {
                        if line.is_empty() { continue; }
                        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(line) {
                            let completed = val.get("completed").and_then(|v| v.as_u64());
                            let total = val.get("total").and_then(|v| v.as_u64());
                            if let Some(downloaded) = completed {
                                on_status(AssistantState::Downloading { downloaded, total });
                            }
                            if val.get("status").and_then(|v| v.as_str()) == Some("success") {
                                break;
                            }
                        }
                    }
                }
                info!("[assistant] embedding model {} ready", embed_id);
            }
        }

        Ok(())
    }

    async fn chat(
        &mut self,
        messages: Vec<ChatMessage>,
        token_tx: Sender<ChatToken>,
        cancel_rx: tokio::sync::oneshot::Receiver<()>,
    ) -> Result<()> {
        info!("[assistant] chat: ensuring server running");
        self.ensure_server_running().await?;
        info!("[assistant] chat: sending {} messages to model {}", messages.len(), self.config.model_id);

        let payload = chat_payload(&self.config.model_id, &messages, self.config.context_window);

        let resp = self
            .client
            .post(format!("{}/api/chat", self.config.ollama_endpoint))
            .json(&payload)
            .timeout(Duration::from_secs(300))
            .send()
            .await
            .map_err(AssistantError::Http)?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            error!("[assistant] chat: Ollama returned HTTP {}: {}", status, body);
            return Err(AssistantError::Internal(format!("Ollama chat error {}: {}", status, body)));
        }

        let mut stream = resp.bytes_stream();
        let mut cancel_rx = cancel_rx;
        let mut pending = Vec::new();

        loop {
            tokio::select! {
                _ = &mut cancel_rx => {
                    let _ = token_tx.send(ChatToken { text: String::new(), done: true });
                    return Ok(());
                }
                chunk = stream.next() => {
                    let last = chunk.is_none();
                    match chunk {
                        Some(chunk) => pending.extend_from_slice(&chunk.map_err(AssistantError::Http)?),
                        // The last line may come without its end.
                        None => pending.push(b'\n'),
                    }
                    for line in whole_lines(&mut pending) {
                        let Ok(val) = serde_json::from_slice::<serde_json::Value>(&line) else { continue };
                        let done = val["done"].as_bool().unwrap_or(false);
                        let text = val["message"]["content"].as_str().unwrap_or("").to_string();
                        let _ = token_tx.send(ChatToken { text, done });
                        if done { return Ok(()); }
                    }
                    if last { return Ok(()); }
                }
            }
        }
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let payload = serde_json::json!({
            "model": self.config.embedding_model,
            "prompt": text,
        });
        let resp = self
            .client
            .post(format!("{}/api/embeddings", self.config.ollama_endpoint))
            .json(&payload)
            .send()
            .await
            .map_err(AssistantError::Http)?;
        let body: serde_json::Value = resp.json().await.map_err(AssistantError::Http)?;
        let embedding = body
            .get("embedding")
            .and_then(|e| e.as_array())
            .ok_or_else(|| AssistantError::Internal("missing embedding in response".into()))?;
        Ok(embedding
            .iter()
            .filter_map(|v| v.as_f64().map(|f| f as f32))
            .collect())
    }

    async fn is_server_alive(&self) -> bool {
        self.server_alive().await
    }

    fn status(&self) -> AssistantState {
        self.state.clone()
    }

    fn detect_ram_bytes(&self) -> Option<u64> {
        detect_system_ram()
    }
}

impl crate::rag::AsyncEmbedFn for OllamaBackend {
    async fn embed(&self, text: &str) -> crate::Result<Vec<f32>> {
        AssistantBackend::embed(self, text).await
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────────

/// Returns `(asset_filename, expected_sha256)` for the current platform/arch.
/// `keep_alive` is a top-level field of `/api/chat`; inside `options` Ollama ignores it.
fn chat_payload(model: &str, messages: &[ChatMessage], num_ctx: impl serde::Serialize) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "keep_alive": "10m",
        "options": { "num_ctx": num_ctx }
    })
}

fn platform_asset() -> Result<(String, &'static str)> {
    #[cfg(target_os = "macos")]
    {
        return Ok((
            format!("ollama-{}-macos-universal.zip", ASSET_RELEASE_TAG),
            OLLAMA_SHA256_MACOS_UNIVERSAL,
        ));
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        return Ok((
            format!("ollama-{}-linux-x86_64.zip", ASSET_RELEASE_TAG),
            OLLAMA_SHA256_LINUX_X86_64,
        ));
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        return Ok((
            format!("ollama-{}-linux-aarch64.zip", ASSET_RELEASE_TAG),
            OLLAMA_SHA256_LINUX_AARCH64,
        ));
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        return Ok((
            format!("ollama-{}-windows-x86_64.zip", ASSET_RELEASE_TAG),
            OLLAMA_SHA256_WINDOWS_X86_64,
        ));
    }
    #[allow(unreachable_code)]
    Err(AssistantError::OllamaInstallFailed(
        "Automatic Ollama install is not supported on this platform. \
         Please install Ollama manually from https://ollama.com"
            .into(),
    ))
}

/// Extract all entries from a zip into `dest_dir`, preserving subdirectory
/// structure.  This is used both for platform zips (flat or with lib/ subdir)
/// and any future layout.
pub(crate) fn extract_zip(zip_path: &Path, dest_dir: &Path) -> Result<()> {
    let file = std::fs::File::open(zip_path)
        .map_err(|e| AssistantError::OllamaInstallFailed(format!("open zip: {e}")))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| AssistantError::OllamaInstallFailed(format!("read zip: {e}")))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| AssistantError::OllamaInstallFailed(format!("zip entry {i}: {e}")))?;

        if entry.is_dir() {
            continue;
        }

        // Normalise path separators and strip any leading "." or absolute prefix
        let entry_name = entry.name().replace('\\', "/");
        let entry_name = entry_name.trim_start_matches("./").trim_start_matches('/');

        let out_path = dest_dir.join(entry_name);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| AssistantError::OllamaInstallFailed(format!("mkdir {}: {e}", parent.display())))?;
        }

        let mut out = std::fs::File::create(&out_path)
            .map_err(|e| AssistantError::OllamaInstallFailed(format!("create {}: {e}", out_path.display())))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| AssistantError::OllamaInstallFailed(format!("extract {entry_name}: {e}")))?;
    }
    Ok(())
}

/// Ends what runs from `bin_dir`: the server of this session or of an earlier one, and its runners, which hold the
/// memory of the models.
#[cfg_attr(not(any(windows, target_os = "linux", target_os = "macos")), allow(unused_variables))]
pub(crate) async fn stop_programs_of(bin_dir: &Path) {
    #[cfg(target_os = "windows")]
    {
        let prefix = format!("{}\\", bin_dir.display()).replace('\'', "''");
        let script = format!(
            "Get-Process | Where-Object {{ $_.Path -and $_.Path.StartsWith('{prefix}', [StringComparison]::OrdinalIgnoreCase) }} | Stop-Process -Force -ErrorAction SilentlyContinue"
        );
        let _ = tokio::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .status()
            .await;
    }
    #[cfg(target_os = "linux")]
    if let Ok(procs) = std::fs::read_dir("/proc") {
        for p in procs.flatten() {
            let exe = std::fs::read_link(p.path().join("exe"));
            if exe.is_ok_and(|e| e.starts_with(bin_dir)) {
                let _ = std::process::Command::new("kill").arg("-9").arg(p.file_name()).status();
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        // `pkill` takes a regular expression: any sign of the path matches itself.
        let plain = |c: char| if c.is_alphanumeric() || c == '/' { c } else { '.' };
        let path: String = bin_dir.to_string_lossy().chars().map(plain).collect();
        let _ = tokio::process::Command::new("/usr/bin/pkill").args(["-9", "-f", &format!("^{path}/")]).status().await;
    }
}

/// The zip gives no permissions: `ollama` runs `llama-server`, which is beside it, and some systems ask it of the
/// libraries too.
#[cfg(unix)]
fn mark_runnable(bin_dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    for path in std::fs::read_dir(bin_dir).into_iter().flatten().flatten().map(|e| e.path()) {
        let runs = path.is_file() && path.extension().is_none_or(|it| it == "dylib" || it == "so");
        let Some(mut perms) = runs.then(|| path.metadata().ok()).flatten().map(|m| m.permissions()) else {
            continue;
        };
        perms.set_mode(perms.mode() | 0o755);
        if let Err(e) = std::fs::set_permissions(&path, perms) {
            warn!("[assistant] {} cannot be marked as a program: {e}", path.display());
        }
    }
}

/// Prepend `dir` to the PATH environment variable for a spawned command.
fn prepend_path_env(cmd: &mut tokio::process::Command, dir: &Path) {
    let current = std::env::var("PATH").unwrap_or_default();
    let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
    cmd.env("PATH", format!("{}{sep}{current}", dir.display()));
}

/// Total physical RAM in bytes, or `None` where it cannot be read.
pub fn detect_system_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let data = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in data.lines() {
            if line.starts_with("MemTotal:") {
                let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        String::from_utf8(out.stdout).ok()?.trim().parse().ok()
    }
    #[cfg(target_os = "windows")]
    {
        // GlobalMemoryStatusEx from kernel32, declared here to avoid a windows-sys dependency.
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a correctly sized MEMORYSTATUSEX with dwLength set.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        (ok && status.total_phys > 0).then_some(status.total_phys)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

#[cfg(test)]
mod chat_payload_tests {
    use super::*;

    #[test]
    fn keep_alive_is_top_level_not_in_options() {
        let p = chat_payload("m", &[], 4096);
        assert_eq!(p["keep_alive"], "10m");
        assert!(p["options"].get("keep_alive").is_none());
        assert_eq!(p["options"]["num_ctx"], 4096);
    }

    #[cfg(unix)]
    #[test]
    fn every_program_of_the_engine_can_run() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        for name in ["ollama", "llama-server", "libllama.0.0.1.dylib", "notes.txt"] {
            let file = dir.path().join(name);
            std::fs::write(&file, "x").unwrap();
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
        mark_runnable(dir.path());
        let runs = |name: &str| dir.path().join(name).metadata().unwrap().permissions().mode() & 0o111 == 0o111;
        assert!(runs("ollama") && runs("llama-server") && runs("libllama.0.0.1.dylib"));
        assert!(!runs("notes.txt"));
    }
}
