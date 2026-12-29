//! Local runner-side source of truth for takes, jobs, and continuity profiles.
//!
//! All job/take/prompt metadata lives strictly on the user's own GPU machine
//! (persisted atomically to `<enclave_dir>/runner_state.json`). Cloudflare Worker
//! relays MCP tool calls over WebSocket RPC without storing any of this state in D1.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{Mutex, RwLock};

use super::inbox::CancellationToken;
use crate::gateway::{ControlError, ControlPlane};
use crate::model::{AckRequest, AckResponse, Inbox, RunnerMessageRequest, RunnerMessageResponse};

fn now_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedLocalState {
    #[serde(default)]
    takes: HashMap<String, Value>,
    #[serde(default)]
    jobs: HashMap<String, Value>,
    #[serde(default)]
    profiles: HashMap<String, Value>,
}

/// Thread-safe local JSON store persisted atomically on the runner enclave.
pub struct LocalRunnerStore {
    state_path: Option<PathBuf>,
    state: RwLock<PersistedLocalState>,
    cancels: Mutex<HashMap<String, CancellationToken>>,
}

impl LocalRunnerStore {
    /// Opens or initializes a persisted store at `state_path`.
    pub fn new(state_path: PathBuf) -> Self {
        let initial = std::fs::read(&state_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<PersistedLocalState>(&bytes).ok())
            .unwrap_or_default();
        Self {
            state_path: Some(state_path),
            state: RwLock::new(initial),
            cancels: Mutex::new(HashMap::new()),
        }
    }

    /// Creates an ephemeral in-memory store (used in unit tests or fallback callers).
    pub fn in_memory() -> Self {
        Self {
            state_path: None,
            state: RwLock::new(PersistedLocalState::default()),
            cancels: Mutex::new(HashMap::new()),
        }
    }

    fn persist_snapshot(path: &Path, snapshot: &PersistedLocalState) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let Ok(bytes) = serde_json::to_vec_pretty(snapshot) else {
            return;
        };
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    pub async fn enqueue_job(&self, mut take: Value, mut job: Value) -> (Value, Value, CancellationToken) {
        let take_id = take
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let job_id = job
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let now = now_sec();

        if let Some(obj) = take.as_object_mut() {
            obj.entry("status".to_string())
                .or_insert_with(|| json!("queued"));
            obj.entry("progress".to_string()).or_insert_with(|| json!(0));
            obj.entry("created_at".to_string())
                .or_insert_with(|| json!(now));
            obj.insert("updated_at".to_string(), json!(now));
        }

        // Resolve source_take_id -> source_asset_id locally if omitted by the stateless relay.
        let mut guard = self.state.write().await;
        if let Some(job_obj) = job.as_object_mut() {
            if let Some(payload_obj) = job_obj.get_mut("payload").and_then(|v| v.as_object_mut()) {
                let has_asset = payload_obj
                    .get("source_asset_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty());
                if !has_asset {
                    if let Some(src_take_id) = payload_obj
                        .get("source_take_id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                    {
                        if let Some(src_image) = guard
                            .takes
                            .get(&src_take_id)
                            .and_then(|t| t.get("image"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                        {
                            payload_obj.insert("source_asset_id".to_string(), json!(src_image));
                        }
                    }
                }
            }
            job_obj
                .entry("status".to_string())
                .or_insert_with(|| json!("queued"));
            job_obj
                .entry("created_at".to_string())
                .or_insert_with(|| json!(now));
            job_obj.insert("updated_at".to_string(), json!(now));
        }

        if !take_id.is_empty() {
            guard.takes.insert(take_id.clone(), take.clone());
        }
        if !job_id.is_empty() {
            guard.jobs.insert(job_id.clone(), job.clone());
        }
        let snapshot = self.state_path.as_ref().map(|_| guard.clone());
        drop(guard);

        if let (Some(path), Some(snap)) = (&self.state_path, snapshot) {
            Self::persist_snapshot(path, &snap);
        }

        let token = CancellationToken::default();
        if !job_id.is_empty() {
            self.cancels.lock().await.insert(job_id, token.clone());
        }
        (take, job, token)
    }

    pub async fn update_progress(&self, job_id: &str, progress: i64, stage: Option<&str>) -> bool {
        let mut guard = self.state.write().await;
        let now = now_sec();
        let take_id = guard
            .jobs
            .get_mut(job_id)
            .and_then(|j| {
                if let Some(obj) = j.as_object_mut() {
                    obj.insert("status".to_string(), json!("running"));
                    obj.insert("updated_at".to_string(), json!(now));
                }
                j.get("take_id").and_then(|v| v.as_str()).map(str::to_string)
            });
        let Some(tid) = take_id else {
            return false;
        };
        let clamped = progress.clamp(0, 100);
        if let Some(take_obj) = guard.takes.get_mut(&tid).and_then(|v| v.as_object_mut()) {
            take_obj.insert("status".to_string(), json!("generating"));
            take_obj.insert("progress".to_string(), json!(clamped));
            if let Some(st) = stage {
                take_obj.insert("stage".to_string(), json!(st));
            }
            take_obj.insert("updated_at".to_string(), json!(now));
        }
        let snapshot = self.state_path.as_ref().map(|_| guard.clone());
        drop(guard);

        if let (Some(path), Some(snap)) = (&self.state_path, snapshot) {
            Self::persist_snapshot(path, &snap);
        }
        true
    }

    pub async fn complete_job(
        &self,
        job_id: &str,
        status: &str,
        asset: Option<&str>,
        error_message: Option<&str>,
        elapsed_seconds: Option<f64>,
    ) -> bool {
        let mut guard = self.state.write().await;
        let now = now_sec();
        let take_id = guard.jobs.get_mut(job_id).and_then(|j| {
            if let Some(obj) = j.as_object_mut() {
                obj.insert("status".to_string(), json!(status));
                obj.insert("updated_at".to_string(), json!(now));
            }
            j.get("take_id").and_then(|v| v.as_str()).map(str::to_string)
        });
        let Some(tid) = take_id else {
            return false;
        };
        if let Some(take_obj) = guard.takes.get_mut(&tid).and_then(|v| v.as_object_mut()) {
            take_obj.insert("status".to_string(), json!(status));
            take_obj.insert(
                "progress".to_string(),
                json!(if status == "completed" { 100 } else { 0 }),
            );
            take_obj.insert(
                "stage".to_string(),
                json!(if status == "completed" {
                    "Completed"
                } else {
                    error_message.unwrap_or("Failed")
                }),
            );
            if let Some(a) = asset {
                take_obj.insert("image".to_string(), json!(a));
            }
            take_obj.insert(
                "error_message".to_string(),
                error_message.map(|e| json!(e)).unwrap_or(Value::Null),
            );
            if let Some(elapsed) = elapsed_seconds {
                take_obj.insert("elapsed_seconds".to_string(), json!(elapsed));
            }
            take_obj.insert("updated_at".to_string(), json!(now));
        }
        let snapshot = self.state_path.as_ref().map(|_| guard.clone());
        drop(guard);

        if let (Some(path), Some(snap)) = (&self.state_path, snapshot) {
            Self::persist_snapshot(path, &snap);
        }
        self.cancels.lock().await.remove(job_id);
        true
    }

    pub async fn get_take(&self, id: &str) -> Option<Value> {
        let guard = self.state.read().await;
        if let Some(take) = guard.takes.get(id) {
            return Some(take.clone());
        }
        if let Some(take_id) = guard
            .jobs
            .get(id)
            .and_then(|j| j.get("take_id"))
            .and_then(|v| v.as_str())
        {
            return guard.takes.get(take_id).cloned();
        }
        None
    }

    pub async fn list_takes(&self, limit: usize) -> Vec<Value> {
        let bounded = limit.clamp(1, 200);
        let guard = self.state.read().await;
        let mut takes: Vec<Value> = guard.takes.values().cloned().collect();
        takes.sort_by(|a, b| {
            let ta = a.get("created_at").and_then(|v| v.as_i64()).unwrap_or(0);
            let tb = b.get("created_at").and_then(|v| v.as_i64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        takes.truncate(bounded);
        takes
    }

    pub async fn cancel_job(&self, id: &str) -> bool {
        let mut guard = self.state.write().await;
        let now = now_sec();
        let mut changed = false;
        let mut cancelled_job_ids = Vec::new();

        for (jid, jval) in guard.jobs.iter_mut() {
            let matches_job = jid == id
                || jval
                    .get("take_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|tid| tid == id);
            if matches_job {
                if let Some(obj) = jval.as_object_mut() {
                    obj.insert("status".to_string(), json!("cancelled"));
                    obj.insert("updated_at".to_string(), json!(now));
                }
                cancelled_job_ids.push(jid.clone());
                changed = true;
            }
        }
        if let Some(take_obj) = guard.takes.get_mut(id).and_then(|v| v.as_object_mut()) {
            take_obj.insert("status".to_string(), json!("cancelled"));
            take_obj.insert("stage".to_string(), json!("Cancelled"));
            take_obj.insert("updated_at".to_string(), json!(now));
            changed = true;
        }
        let snapshot = if changed {
            self.state_path.as_ref().map(|_| guard.clone())
        } else {
            None
        };
        drop(guard);

        if let (Some(path), Some(snap)) = (&self.state_path, snapshot) {
            Self::persist_snapshot(path, &snap);
        }

        let mut cancels = self.cancels.lock().await;
        for jid in cancelled_job_ids {
            if let Some(tok) = cancels.remove(&jid) {
                tok.cancel();
            }
        }
        changed
    }

    pub async fn upsert_profile(&self, mut profile: Value) -> Value {
        let now = now_sec();
        let id = profile
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        if let Some(obj) = profile.as_object_mut() {
            obj.insert("id".to_string(), json!(id));
            obj.entry("created_at".to_string())
                .or_insert_with(|| json!(now));
            obj.insert("updated_at".to_string(), json!(now));
        }

        let mut guard = self.state.write().await;
        guard.profiles.insert(id, profile.clone());
        let snapshot = self.state_path.as_ref().map(|_| guard.clone());
        drop(guard);

        if let (Some(path), Some(snap)) = (&self.state_path, snapshot) {
            Self::persist_snapshot(path, &snap);
        }
        profile
    }

    pub async fn get_profile(&self, id: &str) -> Option<Value> {
        self.state.read().await.profiles.get(id).cloned()
    }

    pub async fn list_profiles(&self) -> Vec<Value> {
        let mut profiles: Vec<Value> = self.state.read().await.profiles.values().cloned().collect();
        profiles.sort_by(|a, b| {
            let ta = a.get("updated_at").and_then(|v| v.as_i64()).unwrap_or(0);
            let tb = b.get("updated_at").and_then(|v| v.as_i64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        profiles
    }
}

/// ControlPlane adapter that records all job progress/completion locally in
/// `LocalRunnerStore` (zero HTTP job/take writes to Cloudflare D1).
pub struct LocalControlPlane {
    store: Arc<LocalRunnerStore>,
    upstream: Option<Arc<dyn ControlPlane>>,
}

impl LocalControlPlane {
    pub fn new(store: Arc<LocalRunnerStore>, upstream: Option<Arc<dyn ControlPlane>>) -> Self {
        Self { store, upstream }
    }
}

#[async_trait]
impl ControlPlane for LocalControlPlane {
    async fn poll(&self) -> Result<Inbox, ControlError> {
        Ok(Inbox::default())
    }

    async fn acknowledge(&self, _request: AckRequest) -> Result<AckResponse, ControlError> {
        Ok(AckResponse {
            jobs_acked: 0,
            messages_acked: 0,
        })
    }

    async fn send_message(
        &self,
        request: RunnerMessageRequest,
    ) -> Result<RunnerMessageResponse, ControlError> {
        let p = &request.payload;
        if let Some(job_id) = p.get("job_id").and_then(|v| v.as_str()) {
            match request.kind.as_str() {
                "job_progress" => {
                    let progress = p.get("progress").and_then(|v| v.as_i64()).unwrap_or(0);
                    let stage = p.get("stage").and_then(|v| v.as_str());
                    self.store.update_progress(job_id, progress, stage).await;
                }
                "job_complete" => {
                    let asset = p
                        .get("asset_id")
                        .or_else(|| p.get("image"))
                        .and_then(|v| v.as_str());
                    let elapsed = p.get("elapsed_seconds").and_then(|v| v.as_f64());
                    self.store
                        .complete_job(job_id, "completed", asset, None, elapsed)
                        .await;
                }
                "job_failed" => {
                    let err = p.get("error").and_then(|v| v.as_str()).unwrap_or("Failed");
                    self.store
                        .complete_job(job_id, "failed", None, Some(err), None)
                        .await;
                }
                _ => {}
            }
        }
        Ok(RunnerMessageResponse {
            id: uuid::Uuid::new_v4().to_string(),
            client_message_id: request.client_message_id,
            created: true,
        })
    }

    fn auto_unload_models(&self) -> bool {
        self.upstream
            .as_ref()
            .is_some_and(|u| u.auto_unload_models())
    }

    async fn heartbeat(&self) -> Result<(), ControlError> {
        if let Some(u) = &self.upstream {
            u.heartbeat().await
        } else {
            Ok(())
        }
    }

    async fn download_asset(
        &self,
        asset_ref: &str,
        dest_dir: &Path,
    ) -> Result<PathBuf, ControlError> {
        if let Some(u) = &self.upstream {
            u.download_asset(asset_ref, dest_dir).await
        } else {
            Err(ControlError::Rejected(501))
        }
    }

    async fn upload_asset(&self, local_path: &Path, asset_id: &str) -> Result<(), ControlError> {
        if let Some(u) = &self.upstream {
            u.upload_asset(local_path, asset_id).await
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_store_persists_takes_jobs_cancels_and_profiles() {
        let dir = std::env::temp_dir().join(format!("rti_local_store_{}", uuid::Uuid::new_v4()));
        let path = dir.join("runner_state.json");
        let store = Arc::new(LocalRunnerStore::new(path.clone()));
        let plane = LocalControlPlane::new(store.clone(), None);

        let (take, _job, cancel_tok) = store
            .enqueue_job(
                json!({"id": "t-1", "prompt": "secret prompt", "model_id": "m.safetensors"}),
                json!({"id": "j-1", "take_id": "t-1", "job_type": "image_generate", "payload": {}}),
            )
            .await;
        assert_eq!(take["status"], "queued");

        let _ = plane
            .send_message(RunnerMessageRequest {
                client_message_id: "p-1".into(),
                kind: "job_progress".into(),
                payload: json!({"job_id": "j-1", "progress": 42, "stage": "Sampling"}),
            })
            .await
            .unwrap();
        let mid = store.get_take("t-1").await.unwrap();
        assert_eq!(mid["progress"], 42);
        assert_eq!(mid["stage"], "Sampling");

        let _ = plane
            .send_message(RunnerMessageRequest {
                client_message_id: "c-1".into(),
                kind: "job_complete".into(),
                payload: json!({"job_id": "j-1", "asset_id": "out.png", "elapsed_seconds": 3.5}),
            })
            .await
            .unwrap();

        // Reload from disk to verify atomic persistence.
        let reloaded = LocalRunnerStore::new(path.clone());
        let done = reloaded.get_take("t-1").await.unwrap();
        assert_eq!(done["status"], "completed");
        assert_eq!(done["image"], "out.png");
        assert_eq!(reloaded.list_takes(10).await.len(), 1);

        // Cancel sets status and fires CancellationToken.
        let _ = store
            .enqueue_job(
                json!({"id": "t-2", "prompt": "cancel me"}),
                json!({"id": "j-2", "take_id": "t-2", "job_type": "generate_take", "payload": {}}),
            )
            .await;
        assert!(store.cancel_job("t-2").await);
        assert!(!cancel_tok.cancelled()); // j-1 already completed

        // Profiles round-trip cleanly.
        let p = store
            .upsert_profile(json!({"id": "bible-1", "name": "Main Character"}))
            .await;
        assert_eq!(p["id"], "bible-1");
        assert_eq!(store.get_profile("bible-1").await.unwrap()["name"], "Main Character");
        assert_eq!(store.list_profiles().await.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
