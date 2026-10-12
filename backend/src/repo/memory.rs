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

    async fn create_job(&self, j: &Job) -> Result<()> {
        self.set(COLL_JOBS, j).await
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
    async fn claim_next_job(&self, tenant_id: &str, runner_id: &str) -> Result<Option<Job>> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
            let is_target = v.get("tenant_id").and_then(|s| s.as_str()) == Some(tenant_id)
                && matches!(
                    v.get("runner_id").and_then(|s| s.as_str()),
                    Some(r) if r == runner_id || r == "*"
                )
                && v.get("status").and_then(|s| s.as_str()) == Some("queued");
            if is_target {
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
        }
        Ok(None)
    }
    async fn ack_job(&self, tenant_id: &str, runner_id: &str, job_id: &str) -> Result<()> {
        let mut map = self.data.write().await;
        let bucket = map.entry(COLL_JOBS).or_default();
        for v in bucket.iter_mut() {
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
        Ok(all.into_iter().filter(|s| s.room_id == room_id).collect())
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
