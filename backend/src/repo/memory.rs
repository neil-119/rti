use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::sync::RwLock;

use crate::error::{ApiError, Result};
use crate::models::*;
use crate::repo::Repository;

/// In-memory repository used by default tests and as a lightweight dev store.
/// Stored as `serde_json::Value` documents partitioned by collection. Every read
/// is filtered by `tenant_id`.
#[derive(Clone)]
pub struct InMemoryRepository {
    data: Arc<RwLock<HashMap<&'static str, Vec<serde_json::Value>>>>,
}

impl Default for InMemoryRepository {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryRepository {
    pub fn new() -> Self {
        InMemoryRepository {
            data: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    async fn set<T: Serialize + Send + Sync>(&self, coll: &'static str, v: &T) -> Result<()> {
        let value = serde_json::to_value(v).map_err(err_internal)?;
        let mut map = self.data.write().await;
        let bucket = map.entry(coll).or_default();
        // Upsert by id.
        let id = value
            .get("id")
            .and_then(|s| s.as_str())
            .ok_or_else(|| ApiError::Internal("id missing".into()))?
            .to_string();
        if let Some(existing) = bucket
            .iter_mut()
            .find(|v| v.get("id").and_then(|s| s.as_str()) == Some(&id))
        {
            *existing = value;
        } else {
            bucket.push(value);
        }
        Ok(())
    }

    async fn get<T: DeserializeOwned>(
        &self,
        coll: &'static str,
        tenant_id: &str,
        id: &str,
    ) -> Result<Option<T>> {
        let map = self.data.read().await;
        let bucket = match map.get(coll) {
            Some(b) => b,
            None => return Ok(None),
        };
        for v in bucket.iter().rev() {
            let matches = v.get("id").and_then(|s| s.as_str()) == Some(id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id);
            if matches {
                return serde_json::from_value(v.clone())
                    .map(Some)
                    .map_err(err_internal);
            }
        }
        Ok(None)
    }

    async fn list<T: DeserializeOwned>(
        &self,
        coll: &'static str,
        tenant_id: &str,
    ) -> Result<Vec<T>> {
        let map = self.data.read().await;
        let bucket = match map.get(coll) {
            Some(b) => b,
            None => return Ok(Vec::new()),
        };
        let mut out = Vec::new();
        for v in bucket.iter().rev() {
            if v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id) {
                if let Ok(t) = serde_json::from_value::<T>(v.clone()) {
                    out.push(t);
                }
            }
        }
        Ok(out)
    }

    async fn delete(&self, coll: &'static str, tenant_id: &str, id: &str) -> Result<bool> {
        let mut map = self.data.write().await;
        let bucket = match map.get_mut(coll) {
            Some(b) => b,
            None => return Ok(false),
        };
        let before = bucket.len();
        bucket.retain(|v| {
            !(v.get("id").and_then(|s| s.as_str()) == Some(id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id))
        });
        Ok(bucket.len() != before)
    }

    async fn update<T: DeserializeOwned + Serialize + Send + Sync>(
        &self,
        coll: &'static str,
        tenant_id: &str,
        id: &str,
        updated: &T,
    ) -> Result<Option<T>> {
        if self.get::<T>(coll, tenant_id, id).await?.is_none() {
            return Ok(None);
        }
        self.set(coll, updated).await?;
        self.get(coll, tenant_id, id).await
    }
}

fn err_internal<E: std::fmt::Display>(e: E) -> ApiError {
    ApiError::Internal(e.to_string())
}

#[async_trait]
impl Repository for InMemoryRepository {
    async fn create_tenant(&self, t: &Tenant) -> Result<()> {
        self.set(COLL_TENANTS, t).await
    }
    async fn get_tenant(&self, id: &str) -> Result<Option<Tenant>> {
        let map = self.data.read().await;
        if let Some(bucket) = map.get(COLL_TENANTS) {
            for v in bucket {
                if v.get("id").and_then(|s| s.as_str()) == Some(id) {
                    return Ok(Some(
                        serde_json::from_value(v.clone()).map_err(err_internal)?,
                    ));
                }
            }
        }
        Ok(None)
    }
    async fn create_membership(&self, m: &TenantMembership) -> Result<()> {
        self.set(COLL_MEMBERSHIPS, m).await
    }
    async fn list_user_memberships(&self, firebase_uid: &str) -> Result<Vec<TenantMembership>> {
        let map = self.data.read().await;
        let mut out = Vec::new();
        if let Some(bucket) = map.get(COLL_MEMBERSHIPS) {
            for v in bucket {
                if v.get("firebase_uid").and_then(|s| s.as_str()) == Some(firebase_uid) {
                    out.push(serde_json::from_value(v.clone()).map_err(err_internal)?);
                }
            }
        }
        Ok(out)
    }
    async fn check_membership(
        &self,
        tenant_id: &str,
        firebase_uid: &str,
    ) -> Result<Option<TenantMembership>> {
        let map = self.data.read().await;
        if let Some(bucket) = map.get(COLL_MEMBERSHIPS) {
            for v in bucket {
                if v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                    && v.get("firebase_uid").and_then(|s| s.as_str()) == Some(firebase_uid)
                {
                    return Ok(Some(
                        serde_json::from_value(v.clone()).map_err(err_internal)?,
                    ));
                }
            }
        }
        Ok(None)
    }

    async fn create_team(&self, t: &Team) -> Result<()> {
        self.set(COLL_TEAMS, t).await
    }
    async fn get_team(&self, tenant_id: &str, id: &str) -> Result<Option<Team>> {
        self.get(COLL_TEAMS, tenant_id, id).await
    }
    async fn list_teams(&self, tenant_id: &str) -> Result<Vec<Team>> {
        self.list(COLL_TEAMS, tenant_id).await
    }
    async fn update_team(&self, t: &Team) -> Result<Option<Team>> {
        self.update(COLL_TEAMS, &t.tenant_id, &t.id, t).await
    }
    async fn delete_team(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_TEAMS, tenant_id, id).await
    }

    async fn create_team_membership(&self, m: &TeamMembership) -> Result<()> {
        self.set(COLL_TEAM_MEMBERSHIPS, m).await
    }
    async fn list_team_memberships(&self, tenant_id: &str, team_id: &str) -> Result<Vec<TeamMembership>> {
        let all: Vec<TeamMembership> = self.list(COLL_TEAM_MEMBERSHIPS, tenant_id).await?;
        Ok(all.into_iter().filter(|m| m.team_id == team_id).collect())
    }
    async fn list_user_team_memberships(&self, tenant_id: &str, firebase_uid: &str) -> Result<Vec<TeamMembership>> {
        let all: Vec<TeamMembership> = self.list(COLL_TEAM_MEMBERSHIPS, tenant_id).await?;
        Ok(all.into_iter().filter(|m| m.firebase_uid == firebase_uid).collect())
    }
    async fn delete_team_membership(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_TEAM_MEMBERSHIPS, tenant_id, id).await
    }

    async fn create_project(&self, p: &Project) -> Result<()> {
        self.set(COLL_PROJECTS, p).await
    }
    async fn get_project(&self, tenant_id: &str, id: &str) -> Result<Option<Project>> {
        self.get(COLL_PROJECTS, tenant_id, id).await
    }
    async fn list_projects(&self, tenant_id: &str, team_id: Option<&str>) -> Result<Vec<Project>> {
        let all: Vec<Project> = self.list(COLL_PROJECTS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|p| is_str_eq_v(p.team_id.as_str(), team_id))
            .collect())
    }
    async fn update_project(&self, p: &Project) -> Result<Option<Project>> {
        self.update(COLL_PROJECTS, &p.tenant_id, &p.id, p).await
    }
    async fn delete_project(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_PROJECTS, tenant_id, id).await
    }

    async fn create_season(&self, s: &Season) -> Result<()> {
        self.set(COLL_SEASONS, s).await
    }
    async fn get_season(&self, tenant_id: &str, id: &str) -> Result<Option<Season>> {
        self.get(COLL_SEASONS, tenant_id, id).await
    }
    async fn list_seasons(&self, tenant_id: &str, project_id: Option<&str>) -> Result<Vec<Season>> {
        let all: Vec<Season> = self.list(COLL_SEASONS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|s| is_str_eq_v(s.project_id.as_str(), project_id))
            .collect())
    }
    async fn update_season(&self, s: &Season) -> Result<Option<Season>> {
        self.update(COLL_SEASONS, &s.tenant_id, &s.id, s).await
    }
    async fn delete_season(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_SEASONS, tenant_id, id).await
    }

    async fn create_episode(&self, e: &Episode) -> Result<()> {
        self.set(COLL_EPISODES, e).await
    }
    async fn get_episode(&self, tenant_id: &str, id: &str) -> Result<Option<Episode>> {
        self.get(COLL_EPISODES, tenant_id, id).await
    }
    async fn list_episodes(
        &self,
        tenant_id: &str,
        season_id: Option<&str>,
    ) -> Result<Vec<Episode>> {
        let all: Vec<Episode> = self.list(COLL_EPISODES, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|e| is_str_eq_v(e.season_id.as_str(), season_id))
            .collect())
    }
    async fn update_episode(&self, e: &Episode) -> Result<Option<Episode>> {
        self.update(COLL_EPISODES, &e.tenant_id, &e.id, e).await
    }
    async fn delete_episode(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_EPISODES, tenant_id, id).await
    }

    async fn create_scene(&self, s: &Scene) -> Result<()> {
        self.set(COLL_SCENES, s).await
    }
    async fn get_scene(&self, tenant_id: &str, id: &str) -> Result<Option<Scene>> {
        self.get(COLL_SCENES, tenant_id, id).await
    }
    async fn list_scenes(&self, tenant_id: &str, episode_id: Option<&str>) -> Result<Vec<Scene>> {
        let all: Vec<Scene> = self.list(COLL_SCENES, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|s| is_str_eq_v(s.episode_id.as_str(), episode_id))
            .collect())
    }
    async fn update_scene(&self, s: &Scene) -> Result<Option<Scene>> {
        self.update(COLL_SCENES, &s.tenant_id, &s.id, s).await
    }
    async fn delete_scene(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_SCENES, tenant_id, id).await
    }

    async fn create_character(&self, c: &Character) -> Result<()> {
        self.set(COLL_CHARACTERS, c).await
    }
    async fn get_character(&self, tenant_id: &str, id: &str) -> Result<Option<Character>> {
        self.get(COLL_CHARACTERS, tenant_id, id).await
    }
    async fn list_characters(&self, tenant_id: &str, project_id: Option<&str>) -> Result<Vec<Character>> {
        let all: Vec<Character> = self.list(COLL_CHARACTERS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|c| match (c.project_id.as_deref(), project_id) {
                (Some(pid), Some(target)) => pid == target,
                (None, Some(_)) => true,
                (Some(_), None) => true,
                (None, None) => true,
            })
            .collect())
    }
    async fn update_character(&self, c: &Character) -> Result<Option<Character>> {
        self.update(COLL_CHARACTERS, &c.tenant_id, &c.id, c).await
    }
    async fn delete_character(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_CHARACTERS, tenant_id, id).await
    }

    async fn create_take(&self, t: &Take) -> Result<()> {
        self.set(COLL_TAKES, t).await
    }
    async fn get_take(&self, tenant_id: &str, id: &str) -> Result<Option<Take>> {
        self.get(COLL_TAKES, tenant_id, id).await
    }
    async fn list_takes(&self, tenant_id: &str, scene_id: Option<&str>) -> Result<Vec<Take>> {
        let all: Vec<Take> = self.list(COLL_TAKES, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|t| is_str_eq_v(t.scene_id.as_str(), scene_id))
            .collect())
    }
    async fn find_take_by_idempotency_key(
        &self,
        tenant_id: &str,
        key: &str,
    ) -> Result<Option<Take>> {
        let all: Vec<Take> = self.list(COLL_TAKES, tenant_id).await?;
        Ok(all
            .into_iter()
            .find(|t| t.idempotency_key.as_deref() == Some(key)))
    }
    async fn update_take(&self, t: &Take) -> Result<Option<Take>> {
        self.update(COLL_TAKES, &t.tenant_id, &t.id, t).await
    }
    async fn delete_take(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_TAKES, tenant_id, id).await
    }

    async fn upsert_runner(&self, r: &Runner) -> Result<()> {
        self.set(COLL_RUNNERS, r).await
    }
    async fn get_runner(&self, tenant_id: &str, id: &str) -> Result<Option<Runner>> {
        self.get(COLL_RUNNERS, tenant_id, id).await
    }
    async fn list_runners(&self, tenant_id: &str) -> Result<Vec<Runner>> {
        self.list(COLL_RUNNERS, tenant_id).await
    }
    async fn touch_runner(&self, tenant_id: &str, id: &str) -> Result<bool> {
        match self.get::<Runner>(COLL_RUNNERS, tenant_id, id).await? {
            Some(mut r) => {
                r.last_seen_at = Utc::now();
                r.status = RunnerStatus::Active;
                self.set(COLL_RUNNERS, &r).await?;
                Ok(true)
            }
            None => Ok(false),
        }
    }
    async fn delete_runner(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_RUNNERS, tenant_id, id).await
    }
    async fn get_runner_queue(
        &self,
        tenant_id: &str,
        runner_id: &str,
        owner_uid: &str,
    ) -> Result<Option<RunnerQueueResponse>> {
        let map = self.data.read().await;
        let runners = map.get(COLL_RUNNERS);
        let Some(runners) = runners else {
            return Ok(None);
        };
        let runner_val = runners.iter().find(|v| {
            v.get("id").and_then(|s| s.as_str()) == Some(runner_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
        });
        let Some(runner_val) = runner_val else {
            return Ok(None);
        };
        let runner: Runner = serde_json::from_value(runner_val.clone()).map_err(err_internal)?;
        if runner.firebase_uid != owner_uid {
            return Ok(None);
        }

        let now = Utc::now();
        let authoritative_models: Vec<String> = runner
            .inventory
            .iter()
            .filter(|item| {
                item.state == InventoryState::Installed
                    && (item.compatibility_state.eq_ignore_ascii_case("supported")
                        || item.compatibility_state.eq_ignore_ascii_case("ok"))
            })
            .map(|item| item.model_id.clone())
            .collect();

        let jobs_bucket = map.get(COLL_JOBS);
        let mut active_jobs = Vec::new();
        let mut raw_queued_candidates = Vec::new();

        let mut detected_warm_model = None;

        if let Some(bucket) = jobs_bucket {
            for v in bucket {
                if v.get("tenant_id").and_then(|s| s.as_str()) != Some(tenant_id) {
                    continue;
                }
                let status_str = v.get("status").and_then(|s| s.as_str()).unwrap_or("");
                let job_runner_id = v.get("runner_id").and_then(|s| s.as_str()).unwrap_or("");
                let job_owner_uid = v.get("owner_uid").and_then(|s| s.as_str()).unwrap_or("");
                let model_id = v.get("model_id").and_then(|s| s.as_str()).map(|s| s.to_string());

                let lease_exp = v.get("lease_expires_at")
                    .and_then(|s| s.as_str())
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&Utc));

                let created_at = v.get("created_at")
                    .and_then(|s| s.as_str())
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or(now);

                let attempts = v.get("attempts").and_then(|a| a.as_u64()).unwrap_or(0) as u32;
                let max_attempts = v.get("max_attempts").and_then(|m| m.as_u64()).unwrap_or(3) as u32;
                let next_attempt_at = v.get("next_attempt_at")
                    .and_then(|s| s.as_str())
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or(created_at);
                let priority = v.get("priority").and_then(|p| p.as_u64()).unwrap_or(0) as u32;
                let job_type = v.get("job_type").and_then(|s| s.as_str()).unwrap_or("take.ingest").to_string();
                let job_id = v.get("id").and_then(|s| s.as_str()).unwrap_or("").to_string();
                let payload = v.get("payload").cloned().unwrap_or(serde_json::Value::Null);
                let progress = v.get("progress").and_then(|p| p.as_u64()).map(|p| p as u8);
                let step = v.get("step").and_then(|p| p.as_u64()).map(|p| p as u32);
                let total_steps = v.get("total_steps").and_then(|p| p.as_u64()).map(|p| p as u32);
                let chunk = v.get("chunk").and_then(|p| p.as_u64()).map(|p| p as u32);
                let total_chunks = v.get("total_chunks").and_then(|p| p.as_u64()).map(|p| p as u32);
                let stage = v.get("stage").and_then(|s| s.as_str()).map(|s| s.to_string());

                let is_active = (status_str == "in_progress" || status_str == "received")
                    && job_runner_id == runner_id
                    && lease_exp.map(|exp| exp > now).unwrap_or(true);

                if is_active {
                    if detected_warm_model.is_none() && model_id.is_some() {
                        detected_warm_model = model_id.clone();
                    }
                    let age_secs = (now - created_at).num_seconds().max(0);
                    active_jobs.push(RunnerJobQueueItem {
                        id: job_id,
                        job_type,
                        model_id,
                        status: if status_str == "received" { JobStatus::Received } else { JobStatus::InProgress },
                        priority,
                        attempts,
                        created_at,
                        age_secs,
                        is_warm: true,
                        is_starving: age_secs > crate::models::STARVATION_TIMEOUT_SECS,
                        is_prioritized: priority > 0,
                        queue_rank: None,
                        lease_expires_at: lease_exp,
                        payload,
                        progress,
                        step,
                        total_steps,
                        chunk,
                        total_chunks,
                        stage,
                    });
                    continue;
                }

                let is_attempt_eligible = attempts < max_attempts && next_attempt_at <= now;
                let is_queued = (status_str == "queued"
                    || (status_str == "in_progress" && lease_exp.map(|exp| exp <= now).unwrap_or(false)))
                    && is_attempt_eligible;

                if is_queued {
                    let is_eligible = if let Some(ref m) = model_id {
                        (job_runner_id == runner_id || job_runner_id == "*")
                            && (job_owner_uid == owner_uid || job_owner_uid.is_empty())
                            && authoritative_models.contains(m)
                    } else {
                        job_runner_id == runner_id
                    };

                    if is_eligible {
                        raw_queued_candidates.push((
                            job_id,
                            job_type,
                            model_id,
                            attempts,
                            priority,
                            created_at,
                            payload,
                            progress,
                            step,
                            total_steps,
                            chunk,
                            total_chunks,
                            stage,
                        ));
                    }
                }
            }
        }

        struct ScoredCandidate {
            item: RunnerJobQueueItem,
            tier: u8,
        }

        let mut scored_candidates = Vec::new();
        for (job_id, job_type, model_id, attempts, priority, created_at, payload, progress, step, total_steps, chunk, total_chunks, stage) in raw_queued_candidates {
            let age_secs = (now - created_at).num_seconds().max(0);
            let is_starving = age_secs > crate::models::STARVATION_TIMEOUT_SECS;
            let is_emergency = age_secs > crate::models::EMERGENCY_STARVATION_SECS;
            let is_warm = detected_warm_model.is_some() && model_id.as_ref() == detected_warm_model.as_ref();
            let is_prioritized = priority > 0;

            let tier: u8 = if is_prioritized {
                if is_warm { 0 } else { 1 }
            } else if is_emergency && !is_warm {
                2
            } else if is_starving && is_warm {
                3
            } else if is_starving {
                4
            } else if is_warm {
                5
            } else {
                6
            };

            let item = RunnerJobQueueItem {
                id: job_id,
                job_type,
                model_id,
                status: JobStatus::Queued,
                priority,
                attempts,
                created_at,
                age_secs,
                is_warm,
                is_starving,
                is_prioritized,
                queue_rank: None,
                lease_expires_at: None,
                payload,
                progress,
                step,
                total_steps,
                chunk,
                total_chunks,
                stage,
            };

            scored_candidates.push(ScoredCandidate { item, tier });
        }

        scored_candidates.sort_by(|a, b| {
            if a.tier != b.tier {
                a.tier.cmp(&b.tier)
            } else if a.tier <= 1 {
                if a.item.priority != b.item.priority {
                    b.item.priority.cmp(&a.item.priority)
                } else {
                    a.item.created_at.cmp(&b.item.created_at)
                }
            } else {
                a.item.created_at.cmp(&b.item.created_at)
            }
        });

        let mut queued_jobs = Vec::new();
        for (idx, mut sc) in scored_candidates.into_iter().enumerate() {
            sc.item.queue_rank = Some(idx + 1);
            queued_jobs.push(sc.item);
        }

        Ok(Some(RunnerQueueResponse {
            runner_id: runner.id,
            runner_name: runner.name,
            capacity: runner.capacity,
            auto_unload_models: runner.auto_unload_models,
            warm_model_id: detected_warm_model,
            active_jobs,
            queued_jobs,
        }))
    }

    async fn create_job(&self, j: &Job) -> Result<()> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        if let Some(key) = &j.idempotency_key {
            for v in bucket.iter() {
                if v.get("tenant_id").and_then(|s| s.as_str()) != Some(&j.tenant_id) {
                    continue;
                }
                if v.get("idempotency_key").and_then(|s| s.as_str()) != Some(key) {
                    continue;
                }
                // Check owner-scoped idempotency for adaptive jobs
                if let Some(owner) = &j.owner_uid {
                    if v.get("owner_uid").and_then(|s| s.as_str()) == Some(owner) {
                        return Err(ApiError::Conflict("job with idempotency key already exists for this owner".to_string()));
                    }
                }
                // Check runner-scoped idempotency for legacy jobs
                if j.runner_id != "*" && v.get("runner_id").and_then(|s| s.as_str()) == Some(&j.runner_id) {
                    return Err(ApiError::Conflict("job with idempotency key already exists for this runner".to_string()));
                }
            }
        }
        let val = serde_json::to_value(j).map_err(err_internal)?;
        bucket.push(val);
        Ok(())
    }
    async fn get_job(&self, tenant_id: &str, id: &str) -> Result<Option<Job>> {
        self.get(COLL_JOBS, tenant_id, id).await
    }
    async fn delete_job(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_JOBS, tenant_id, id).await
    }
    async fn find_job_by_idempotency_key(
        &self,
        tenant_id: &str,
        runner_id: &str,
        key: &str,
    ) -> Result<Option<Job>> {
        let all: Vec<Job> = self.list(COLL_JOBS, tenant_id).await?;
        Ok(all
            .into_iter()
            .find(|j| j.runner_id == runner_id && j.idempotency_key.as_deref() == Some(key)))
    }
    async fn find_job_by_owner_idempotency_key(
        &self,
        tenant_id: &str,
        owner_uid: &str,
        key: &str,
    ) -> Result<Option<Job>> {
        let all: Vec<Job> = self.list(COLL_JOBS, tenant_id).await?;
        let canonical_key = canonical_adaptive_idempotency_key(owner_uid, key);
        Ok(all.into_iter().find(|j| {
            j.owner_uid.as_deref() == Some(owner_uid)
                && (j.idempotency_key.as_deref() == Some(&canonical_key)
                    || j.idempotency_key.as_deref() == Some(key))
        }))
    }
    async fn claim_next_job(&self, tenant_id: &str, runner_id: &str) -> Result<Option<Job>> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        let mut best_idx: Option<usize> = None;
        let mut best_priority = 0u32;
        let mut best_created_at = Utc::now();

        for (idx, v) in bucket.iter().enumerate() {
            let r_id = v.get("runner_id").and_then(|s| s.as_str());
            let has_model = v.get("model_id").and_then(|m| m.as_str()).is_some();
            // Wildcard jobs with model_id require adaptive claiming, but jobs
            // directly targeted at this runner can always be claimed.
            if r_id == Some("*") && has_model {
                continue;
            }
            let is_target = v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && matches!(r_id, Some(r) if r == runner_id || r == "*")
                && v.get("status").and_then(|s| s.as_str()) == Some("queued");
            if is_target {
                let prio = v.get("priority").and_then(|p| p.as_u64()).unwrap_or(0) as u32;
                let created = v.get("created_at")
                    .and_then(|s| s.as_str())
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or_else(Utc::now);

                let is_better = match best_idx {
                    None => true,
                    Some(_) => {
                        if prio > best_priority {
                            true
                        } else if prio == best_priority {
                            created < best_created_at
                        } else {
                            false
                        }
                    }
                };

                if is_better {
                    best_idx = Some(idx);
                    best_priority = prio;
                    best_created_at = created;
                }
            }
        }

        if let Some(idx) = best_idx {
            let v = &mut bucket[idx];
            let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
            j.status = JobStatus::InProgress;
            if j.runner_id == "*" {
                j.runner_id = runner_id.to_string();
            }
            j.attempts += 1;
            j.updated_at = Utc::now();
            j.next_attempt_at = Utc::now();
            *v = serde_json::to_value(&j).map_err(err_internal)?;
            return Ok(Some(j));
        }
        Ok(None)
    }
    async fn claim_adaptive_job(
        &self,
        tenant_id: &str,
        runner_id: &str,
        owner_uid: &str,
        eligible_model_ids: &[String],
        warm_model_id: Option<&str>,
        lease_duration: chrono::Duration,
    ) -> Result<Option<Job>> {
        let Some((clean_models, clamped_duration)) =
            sanitize_claim_request(eligible_model_ids, lease_duration)
        else {
            return Ok(None);
        };
        let now = Utc::now();
        let mut map = self.data.write().await;

        // 1. Authoritative runner verification under the SAME write lock
        let runners = map.entry(COLL_RUNNERS).or_default();
        let runner_val = runners.iter().find(|v| {
            v.get("id").and_then(|s| s.as_str()) == Some(runner_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
        });
        let Some(runner_val) = runner_val else {
            // Runner not found in this tenant -> fail closed
            return Ok(None);
        };

        let runner: Runner = serde_json::from_value(runner_val.clone()).map_err(err_internal)?;

        // Runner must belong to owner_uid
        if runner.firebase_uid != owner_uid {
            return Ok(None);
        }

        // Runner status must be Active
        if runner.status != RunnerStatus::Active {
            return Ok(None);
        }

        // Heartbeat freshness: last_seen_at must be fresh (<= 30s)
        if (now - runner.last_seen_at).num_seconds() > 30 {
            return Ok(None);
        }

        // Capacity must be positive
        if runner.capacity == 0 {
            return Ok(None);
        }

        // Authoritative inventory: Installed and explicitly supported/ok models (unknown executor fails closed)
        let authoritative_models: Vec<String> = runner
            .inventory
            .iter()
            .filter(|item| {
                item.state == InventoryState::Installed
                    && (item.compatibility_state.eq_ignore_ascii_case("supported")
                        || item.compatibility_state.eq_ignore_ascii_case("ok"))
            })
            .map(|item| item.model_id.clone())
            .collect();

        if authoritative_models.is_empty() {
            // No empty inventory claims
            return Ok(None);
        }

        // Intersect caller IDs with authoritative models
        let effective_models: Vec<String> = clean_models
            .iter()
            .filter(|id| authoritative_models.contains(id))
            .cloned()
            .collect();

        if effective_models.is_empty() {
            return Ok(None);
        }

        // Bounded capacity check: count active unexpired leases currently held by this runner
        let active_unexpired_leases = map
            .entry(COLL_JOBS)
            .or_default()
            .iter()
            .filter(|v| {
                v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                    && v.get("runner_id").and_then(|s| s.as_str()) == Some(runner_id)
                    && v.get("status").and_then(|s| s.as_str()) == Some("in_progress")
                    && v.get("lease_expires_at")
                        .and_then(|s| s.as_str())
                        .and_then(|exp| chrono::DateTime::parse_from_rfc3339(exp).ok())
                        .map(|exp_dt| exp_dt.with_timezone(&Utc) > now)
                        .unwrap_or(false)
            })
            .count();

        if active_unexpired_leases >= runner.capacity as usize {
            // Active unexpired leases >= declared bounded capacity
            return Ok(None);
        }

        // 2. Candidate scan over all eligible jobs in bucket (full scan without early break)
        struct Candidate {
            index: usize,
            tier: u8,
            priority_val: u32,
            created_at: DateTime<Utc>,
        }

        let mut best: Option<Candidate> = None;
        let bucket = map.entry(COLL_JOBS).or_default();

        for (idx, v) in bucket.iter().enumerate() {
            if v.get("tenant_id").and_then(|s| s.as_str()) != Some(tenant_id) {
                continue;
            }
            if v.get("owner_uid").and_then(|s| s.as_str()) != Some(owner_uid) {
                continue;
            }
            let status_str = v.get("status").and_then(|s| s.as_str());
            let is_queued = status_str == Some("queued");
            let is_expired = if status_str == Some("in_progress") {
                if let Some(exp_str) = v.get("lease_expires_at").and_then(|s| s.as_str()) {
                    chrono::DateTime::parse_from_rfc3339(exp_str)
                        .map(|dt| dt.with_timezone(&Utc) <= now)
                        .unwrap_or(false)
                } else {
                    false
                }
            } else {
                false
            };

            if !is_queued && !is_expired {
                continue;
            }

            let attempts = v.get("attempts").and_then(|a| a.as_u64()).unwrap_or(0) as u32;
            let max_attempts = v.get("max_attempts").and_then(|a| a.as_u64()).unwrap_or(5) as u32;
            if attempts >= max_attempts {
                continue;
            }

            if let Some(next_att_str) = v.get("next_attempt_at").and_then(|s| s.as_str()) {
                if let Ok(next_att) = chrono::DateTime::parse_from_rfc3339(next_att_str) {
                    if next_att.with_timezone(&Utc) > now {
                        continue;
                    }
                }
            }

            let Some(m_id) = v.get("model_id").and_then(|s| s.as_str()) else {
                continue;
            };

            if !effective_models.iter().any(|em| em == m_id) {
                continue;
            }

            let created_at = v.get("created_at")
                .and_then(|s| s.as_str())
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or(now);

            let priority_val = v.get("priority").and_then(|p| p.as_u64()).unwrap_or(0) as u32;
            let is_prioritized = priority_val > 0;
            let age_secs = (now - created_at).num_seconds().max(0);
            let is_starving = age_secs > crate::models::STARVATION_TIMEOUT_SECS;
            let is_emergency = age_secs > crate::models::EMERGENCY_STARVATION_SECS;
            let is_warm = warm_model_id == Some(m_id);

            // Anti-thrashing scheduling tiers:
            // Tier 0: Prioritized job matching warm model
            // Tier 1: Prioritized job on cold model
            // Tier 2: Emergency cold starvation (>3600s / 60m)
            // Tier 3: Warm starving (>1800s / 30m) - ANTI-THRASHING GUARANTEE
            // Tier 4: Cold starving (>1800s / 30m)
            // Tier 5: Warm fresh (<=1800s)
            // Tier 6: Cold fresh (<=1800s)
            let tier: u8 = if is_prioritized {
                if is_warm { 0 } else { 1 }
            } else if is_emergency && !is_warm {
                2
            } else if is_starving && is_warm {
                3
            } else if is_starving {
                4
            } else if is_warm {
                5
            } else {
                6
            };

            let candidate = Candidate {
                index: idx,
                tier,
                priority_val,
                created_at,
            };

            let is_better = match &best {
                None => true,
                Some(b) => {
                    if candidate.tier < b.tier {
                        true
                    } else if candidate.tier == b.tier {
                        if candidate.tier <= 1 {
                            if candidate.priority_val > b.priority_val {
                                true
                            } else if candidate.priority_val == b.priority_val {
                                candidate.created_at < b.created_at
                            } else {
                                false
                            }
                        } else {
                            candidate.created_at < b.created_at
                        }
                    } else {
                        false
                    }
                }
            };

            if is_better {
                best = Some(candidate);
            }
        }

        if let Some(c) = best {
            let v = &mut bucket[c.index];
            let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
            j.runner_id = runner_id.to_string();
            j.status = JobStatus::InProgress;
            j.attempts += 1;
            j.updated_at = now;
            j.fence_token += 1;
            j.lease_id = Some(crate::models::new_id());
            j.lease_expires_at = Some(now + clamped_duration);
            *v = serde_json::to_value(&j).map_err(err_internal)?;
            return Ok(Some(j));
        }

        Ok(None)
    }
    async fn renew_job_lease(
        &self,
        tenant_id: &str,
        runner_id: &str,
        job_id: &str,
        lease_id: &str,
        fence_token: u64,
        extension: chrono::Duration,
    ) -> Result<Option<Job>> {
        let now = Utc::now();
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            if v.get("id").and_then(|s| s.as_str()) == Some(job_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && v.get("runner_id").and_then(|s| s.as_str()) == Some(runner_id)
                && v.get("lease_id").and_then(|s| s.as_str()) == Some(lease_id)
                && v.get("status").and_then(|s| s.as_str()) == Some("in_progress")
            {
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                if j.fence_token != fence_token {
                    return Ok(None);
                }
                if let Some(exp) = j.lease_expires_at {
                    if exp <= now {
                        // Lease expired
                        return Ok(None);
                    }
                }
                j.lease_expires_at = Some(now + extension);
                j.updated_at = now;
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                return Ok(Some(j));
            }
        }
        Ok(None)
    }
    async fn finish_job(
        &self,
        tenant_id: &str,
        runner_id: &str,
        job_id: &str,
        lease_id: &str,
        fence_token: u64,
        success: bool,
        error: Option<&str>,
    ) -> Result<bool> {
        let now = Utc::now();
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            if v.get("id").and_then(|s| s.as_str()) == Some(job_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && v.get("runner_id").and_then(|s| s.as_str()) == Some(runner_id)
                && v.get("lease_id").and_then(|s| s.as_str()) == Some(lease_id)
                && v.get("status").and_then(|s| s.as_str()) == Some("in_progress")
            {
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                if j.fence_token != fence_token {
                    return Ok(false);
                }
                if let Some(exp) = j.lease_expires_at {
                    if exp <= now {
                        return Ok(false);
                    }
                }
                j.status = if success {
                    JobStatus::Completed
                } else {
                    JobStatus::Failed
                };
                if let Some(err) = error {
                    j.last_error = Some(err.to_string());
                }
                j.lease_id = None;
                j.lease_expires_at = None;
                j.updated_at = now;
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    async fn cancel_job(
        &self,
        tenant_id: &str,
        job_id: &str,
        owner_uid: Option<&str>,
    ) -> Result<bool> {
        let now = Utc::now();
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            if v.get("id").and_then(|s| s.as_str()) == Some(job_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
            {
                if let Some(owner) = owner_uid {
                    if v.get("owner_uid").and_then(|s| s.as_str()) != Some(owner) {
                        return Ok(false);
                    }
                }
                let status_str = v.get("status").and_then(|s| s.as_str()).unwrap_or("");
                if status_str == "completed" || status_str == "cancelled" {
                    return Ok(false);
                }
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                j.status = JobStatus::Cancelled;
                j.lease_id = None;
                j.lease_expires_at = None;
                j.fence_token += 1;
                j.updated_at = now;
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    async fn expire_job_leases(&self, tenant_id: &str, now: DateTime<Utc>) -> Result<usize> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        let mut count = 0;
        for v in bucket.iter_mut() {
            if v.get("tenant_id").and_then(|s| s.as_str()) != Some(tenant_id) {
                continue;
            }
            if v.get("status").and_then(|s| s.as_str()) != Some("in_progress") {
                continue;
            }
            let is_expired = if let Some(exp_str) = v.get("lease_expires_at").and_then(|s| s.as_str()) {
                chrono::DateTime::parse_from_rfc3339(exp_str)
                    .map(|dt| dt.with_timezone(&Utc) <= now)
                    .unwrap_or(false)
            } else {
                false
            };
            if is_expired {
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                if j.attempts >= j.max_attempts {
                    j.status = JobStatus::Failed;
                    j.last_error = Some("max_attempts_exceeded_on_lease_expiry".to_string());
                } else {
                    j.status = JobStatus::Queued;
                    j.runner_id = "*".to_string();
                }
                j.lease_id = None;
                j.lease_expires_at = None;
                j.updated_at = now;
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                count += 1;
            }
        }
        Ok(count)
    }
    async fn ack_job(&self, tenant_id: &str, runner_id: &str, job_id: &str) -> Result<()> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            // Adaptive jobs must not be acknowledged or completed via legacy ack_job
            if v.get("model_id").and_then(|m| m.as_str()).is_some() {
                continue;
            }
            let matches = v.get("id").and_then(|s| s.as_str()) == Some(job_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && v.get("runner_id").and_then(|s| s.as_str()) == Some(runner_id)
                && matches!(
                    v.get("status").and_then(|s| s.as_str()),
                    Some("in_progress" | "received")
                );
            if matches {
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                if j.status == JobStatus::Received {
                    return Ok(());
                }
                // Receipt means the runner received metadata. Generation is
                // intentionally not implemented, so it must not be completed.
                j.status = JobStatus::Received;
                j.updated_at = Utc::now();
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                return Ok(());
            }
        }
        Err(ApiError::NotFound)
    }
    async fn fail_job(&self, tenant_id: &str, job_id: &str, error: &str) -> Result<()> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            if v.get("id").and_then(|s| s.as_str()) == Some(job_id)
                && v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
            {
                let mut j = serde_json::from_value::<Job>(v.clone()).map_err(err_internal)?;
                j.status = JobStatus::Failed;
                j.last_error = Some(error.to_string());
                j.updated_at = Utc::now();
                *v = serde_json::to_value(&j).map_err(err_internal)?;
                return Ok(());
            }
        }
        Err(ApiError::NotFound)
    }
    async fn list_jobs(&self, tenant_id: &str, runner_id: Option<&str>) -> Result<Vec<Job>> {
        let all: Vec<Job> = self.list(COLL_JOBS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|j| is_str_eq_v(j.runner_id.as_str(), runner_id))
            .collect())
    }
    async fn update_job(&self, j: &Job) -> Result<()> {
        self.set(COLL_JOBS, j).await
    }

    async fn create_outbound(&self, m: &OutboundMessage) -> Result<()> {
        self.set(COLL_OUTBOUND, m).await
    }
    async fn get_outbound(&self, tenant_id: &str, id: &str) -> Result<Option<OutboundMessage>> {
        self.get(COLL_OUTBOUND, tenant_id, id).await
    }
    async fn list_outbound(
        &self,
        tenant_id: &str,
        runner_id: Option<&str>,
    ) -> Result<Vec<OutboundMessage>> {
        let all: Vec<OutboundMessage> = self.list(COLL_OUTBOUND, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|m| is_str_eq_v(m.runner_id.as_str(), runner_id))
            .collect())
    }
    async fn update_outbound(&self, m: &OutboundMessage) -> Result<()> {
        self.set(COLL_OUTBOUND, m).await
    }
    async fn due_outbound_for_retry(
        &self,
        tenant_id: &str,
        runner_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Vec<OutboundMessage>> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_OUTBOUND).or_default();
        let mut due = Vec::new();
        for v in bucket.iter_mut() {
            let is_target = v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && v.get("runner_id").and_then(|s| s.as_str()) == Some(runner_id);
            if !is_target {
                continue;
            }
            let mut m =
                serde_json::from_value::<OutboundMessage>(v.clone()).map_err(err_internal)?;
            if m.status == ReceiptStatus::Acked || m.status == ReceiptStatus::Failed {
                continue;
            }
            // Exhausted InFlight whose backoff has expired becomes terminal Failed
            // and is returned to nobody (not pushed to `due`).
            if m.status == ReceiptStatus::InFlight
                && m.next_attempt_at <= now
                && m.attempts >= m.max_attempts
            {
                m.status = ReceiptStatus::Failed;
                m.last_error = Some("max_delivery_attempts_exceeded".to_string());
                m.updated_at = now;
                *v = serde_json::to_value(&m).map_err(err_internal)?;
                continue;
            }
            // Eligible: Pending now, or InFlight only after its backoff expires.
            let eligible = m.status == ReceiptStatus::Pending
                || (m.status == ReceiptStatus::InFlight
                    && m.next_attempt_at <= now
                    && m.attempts < m.max_attempts);
            if !eligible {
                continue;
            }
            m.attempts += 1;
            m.status = ReceiptStatus::InFlight;
            m.updated_at = now;
            m.next_attempt_at =
                now + chrono::Duration::milliseconds(RECEIPT_RETRY_SAFETY_MS as i64);
            *v = serde_json::to_value(&m).map_err(err_internal)?;
            due.push(m);
        }
        Ok(due)
    }

    async fn create_runner_message(&self, message: &RunnerMessage) -> Result<bool> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_RUNNER_MESSAGES).or_default();
        let exists = bucket.iter().any(|value| {
            value.get("tenant_id").and_then(|v| v.as_str()) == Some(&message.tenant_id)
                && value.get("runner_id").and_then(|v| v.as_str()) == Some(&message.runner_id)
                && value.get("client_message_id").and_then(|v| v.as_str())
                    == Some(&message.client_message_id)
        });
        if exists {
            return Ok(false);
        }
        bucket.push(serde_json::to_value(message).map_err(err_internal)?);
        Ok(true)
    }

    async fn find_runner_message(
        &self,
        tenant_id: &str,
        runner_id: &str,
        client_message_id: &str,
    ) -> Result<Option<RunnerMessage>> {
        let map = self.data.read().await;
        let Some(bucket) = map.get(COLL_RUNNER_MESSAGES) else {
            return Ok(None);
        };
        for value in bucket.iter().rev() {
            let matches = value.get("tenant_id").and_then(|v| v.as_str()) == Some(tenant_id)
                && value.get("runner_id").and_then(|v| v.as_str()) == Some(runner_id)
                && value.get("client_message_id").and_then(|v| v.as_str())
                    == Some(client_message_id);
            if matches {
                return serde_json::from_value(value.clone())
                    .map(Some)
                    .map_err(err_internal);
            }
        }
        Ok(None)
    }

    async fn create_signal(&self, s: &SignalMessage) -> Result<()> {
        self.set(COLL_SIGNAL, s).await
    }
    async fn list_signal(&self, tenant_id: &str, room_id: &str) -> Result<Vec<SignalMessage>> {
        let all: Vec<SignalMessage> = self.list(COLL_SIGNAL, tenant_id).await?;
        Ok(all.into_iter().filter(|s| s.room_id == room_id).take(100).collect())
    }

    async fn delete_entire_tenant(&self, tenant_id: &str) -> Result<()> {
        let mut map = self.data.write().await;
        for (coll_name, bucket) in map.iter_mut() {
            if *coll_name == COLL_TENANTS {
                bucket.retain(|v| v.get("id").and_then(|s| s.as_str()) != Some(tenant_id));
            } else {
                bucket.retain(|v| v.get("tenant_id").and_then(|s| s.as_str()) != Some(tenant_id));
            }
        }
        Ok(())
    }
}

fn is_str_eq_v(field: &str, needle: Option<&str>) -> bool {
    match needle {
        None => true,
        Some(n) => field == n,
    }
}
