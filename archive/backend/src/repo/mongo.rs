use async_trait::async_trait;
use bson::{doc, Bson, Document};
use chrono::{DateTime, SecondsFormat, Utc};
use futures_util::TryStreamExt;
use mongodb::options::{FindOneAndUpdateOptions, ReplaceOptions, ReturnDocument, UpdateOptions};
use mongodb::{Client, Collection, Database};
use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::{ApiError, Result};
use crate::models::*;
use crate::repo::Repository;

/// MongoDB-backed repository. All queries are tenant-scoped. Documents are keyed
/// by `_id` = entity id; entity documents also carry `tenant_id` for scoped reads.
#[derive(Clone)]
pub struct MongoRepository {
    db: Database,
}

impl MongoRepository {
    pub async fn connect(uri: &str, database: &str) -> Result<Self> {
        let client = Client::with_uri_str(uri).await?;
        let db = client.database(database);

        use mongodb::{options::IndexOptions, IndexModel};

        let indexes = [
            (
                COLL_SIGNAL,
                IndexModel::builder()
                    .keys(doc! {"created_at": 1})
                    .options(
                        IndexOptions::builder()
                            .name("signal_created_at_ttl".to_string())
                            .expire_after(std::time::Duration::from_secs(3600))
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_MEMBERSHIPS,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "firebase_uid": 1})
                    .options(
                        IndexOptions::builder()
                            .name("membership_tenant_uid_unique".to_string())
                            .unique(true)
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_CHARACTERS,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "name": 1})
                    .options(
                        IndexOptions::builder()
                            .name("character_tenant_name".to_string())
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_TAKES,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "idempotency_key": 1})
                    .options(
                        IndexOptions::builder()
                            .name("take_idempotency_unique".to_string())
                            .unique(true)
                            .partial_filter_expression(
                                doc! {"idempotency_key": {"$type": "string"}},
                            )
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_JOBS,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "runner_id": 1, "idempotency_key": 1})
                    .options(
                        IndexOptions::builder()
                            .name("job_idempotency_unique".to_string())
                            .unique(true)
                            .partial_filter_expression(
                                doc! {"idempotency_key": {"$type": "string"}},
                            )
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_JOBS,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "owner_uid": 1, "idempotency_key": 1})
                    .options(
                        IndexOptions::builder()
                            .name("job_adaptive_idempotency_unique".to_string())
                            .unique(true)
                            .partial_filter_expression(
                                doc! {"idempotency_key": {"$type": "string"}, "owner_uid": {"$type": "string"}},
                            )
                            .build(),
                    )
                    .build(),
            ),
            (
                COLL_RUNNER_MESSAGES,
                IndexModel::builder()
                    .keys(doc! {"tenant_id": 1, "runner_id": 1, "client_message_id": 1})
                    .options(
                        IndexOptions::builder()
                            .name("runner_message_idempotency_unique".to_string())
                            .unique(true)
                            .build(),
                    )
                    .build(),
            ),
        ];
        for (collection, index) in indexes {
            db.collection::<Document>(collection)
                .create_index(index, None)
                .await?;
        }

        Ok(MongoRepository { db })
    }

    fn coll(&self, name: &str) -> Collection<Document> {
        self.db.collection(name)
    }

    async fn set<T: Serialize + Send + Sync>(&self, coll: &str, id: &str, v: &T) -> Result<()> {
        let mut doc = bson::to_document(v).map_err(bson_err)?;
        doc.insert("_id", id);
        self.coll(coll)
            .replace_one(
                doc! {"_id": id},
                doc,
                ReplaceOptions::builder().upsert(Some(true)).build(),
            )
            .await?;
        Ok(())
    }

    async fn get<T: DeserializeOwned + Send + Sync>(
        &self,
        coll: &str,
        tenant_id: &str,
        id: &str,
    ) -> Result<Option<T>> {
        let doc = self
            .coll(coll)
            .find_one(doc! {"_id": id, "tenant_id": tenant_id}, None)
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }

    async fn list<T: DeserializeOwned + Send + Sync>(
        &self,
        coll: &str,
        tenant_id: &str,
    ) -> Result<Vec<T>> {
        let mut cursor = self
            .coll(coll)
            .find(doc! {"tenant_id": tenant_id}, None)
            .await?;
        let mut out = Vec::new();
        while let Some(d) = cursor.try_next().await? {
            out.push(bson::from_document::<T>(d).map_err(bson_err)?);
        }
        Ok(out)
    }

    async fn delete(&self, coll: &str, tenant_id: &str, id: &str) -> Result<bool> {
        let r = self
            .coll(coll)
            .delete_one(doc! {"_id": id, "tenant_id": tenant_id}, None)
            .await?;
        Ok(r.deleted_count > 0)
    }

    async fn update<T: DeserializeOwned + Serialize + Send + Sync + Clone>(
        &self,
        coll: &str,
        tenant_id: &str,
        id: &str,
        updated: &T,
    ) -> Result<Option<T>> {
        if self.get::<T>(coll, tenant_id, id).await?.is_none() {
            return Ok(None);
        }
        self.set(coll, id, updated).await?;
        self.get(coll, tenant_id, id).await
    }

    pub fn now_bson() -> Bson {
        // Domain structs serialize chrono timestamps as RFC 3339 strings for
        // the HTTP API. Keep partial Mongo updates in that same representation
        // so a later bson::from_document round-trips the model consistently.
        Bson::String(Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true))
    }

    pub fn to_bson_dt(dt: DateTime<Utc>) -> Bson {
        Bson::String(dt.to_rfc3339_opts(SecondsFormat::Nanos, true))
    }

    pub fn build_runner_reservation_filter(
        runner_id: &str,
        tenant_id: &str,
        owner_uid: &str,
        clean_models: &[String],
        now: DateTime<Utc>,
    ) -> Document {
        doc! {
            "_id": runner_id,
            "tenant_id": tenant_id,
            "firebase_uid": owner_uid,
            "status": "active",
            "last_seen_at": {"$gte": Self::to_bson_dt(now - chrono::Duration::seconds(30))},
            "capacity": {"$gt": 0},
            "inventory": {
                "$elemMatch": {
                    "model_id": {"$in": clean_models},
                    "state": "installed",
                    "compatibility_state": {"$in": ["supported", "ok", "Supported", "OK"]}
                }
            },
            "$expr": {
                "$lt": [
                    {
                        "$size": {
                            "$filter": {
                                "input": {"$ifNull": ["$active_leases", []]},
                                "cond": {"$gt": ["$$this.expires_at", Self::to_bson_dt(now)]}
                            }
                        }
                    },
                    "$capacity"
                ]
            }
        }
    }

    pub fn build_runner_reservation_push(
        new_lease_id: &str,
        lease_expiry: DateTime<Utc>,
    ) -> Document {
        doc! {
            "$push": {
                "active_leases": {
                    "lease_id": new_lease_id,
                    "fence_token": 1i64,
                    "expires_at": Self::to_bson_dt(lease_expiry),
                    "job_id": Bson::Null,
                }
            }
        }
    }

    pub fn build_runner_slot_confirm(
        runner_id: &str,
        tenant_id: &str,
        new_lease_id: &str,
        job_id: &str,
        fence_token: u64,
    ) -> (Document, Document) {
        (
            doc! {
                "_id": runner_id,
                "tenant_id": tenant_id,
                "active_leases.lease_id": new_lease_id,
            },
            doc! {
                "$set": {
                    "active_leases.$.job_id": job_id,
                    "active_leases.$.fence_token": fence_token as i64,
                }
            },
        )
    }

    pub fn build_runner_slot_rollback(
        runner_id: &str,
        tenant_id: &str,
        new_lease_id: &str,
    ) -> (Document, Document) {
        (
            doc! {
                "_id": runner_id,
                "tenant_id": tenant_id,
                "active_leases.lease_id": new_lease_id,
            },
            doc! {
                "$pull": {"active_leases": {"lease_id": new_lease_id}}
            },
        )
    }

    pub fn build_runner_slot_renew(
        runner_id: &str,
        tenant_id: &str,
        lease_id: &str,
        fence_token: u64,
        new_expiry: DateTime<Utc>,
    ) -> (Document, Document) {
        (
            doc! {
                "_id": runner_id,
                "tenant_id": tenant_id,
                "active_leases.lease_id": lease_id,
                "active_leases.fence_token": fence_token as i64,
            },
            doc! {
                "$set": {"active_leases.$.expires_at": Self::to_bson_dt(new_expiry)}
            },
        )
    }

    pub fn build_runner_slot_finish(
        runner_id: &str,
        tenant_id: &str,
        lease_id: &str,
        fence_token: u64,
    ) -> (Document, Document) {
        (
            doc! {
                "_id": runner_id,
                "tenant_id": tenant_id,
                "active_leases.lease_id": lease_id,
                "active_leases.fence_token": fence_token as i64,
            },
            doc! {
                "$pull": {"active_leases": {"lease_id": lease_id}}
            },
        )
    }

    pub fn build_runner_slot_cancel(tenant_id: &str, job_id: &str) -> (Document, Document) {
        (
            doc! {
                "tenant_id": tenant_id,
                "active_leases.job_id": job_id,
            },
            doc! {
                "$pull": {"active_leases": {"job_id": job_id}}
            },
        )
    }

    pub fn build_runner_expired_slots_prune(tenant_id: &str, now: DateTime<Utc>) -> (Document, Document) {
        (
            doc! {"tenant_id": tenant_id},
            doc! {
                "$pull": {
                    "active_leases": {
                        "expires_at": {"$lte": Self::to_bson_dt(now)}
                    }
                }
            },
        )
    }
}

fn bson_err<E: std::fmt::Display>(e: E) -> ApiError {
    ApiError::Internal(format!("bson error: {e}"))
}

fn matches_parent(field: &str, needle: Option<&str>) -> bool {
    match needle {
        None => true,
        Some(n) => field == n,
    }
}

#[async_trait]
impl Repository for MongoRepository {
    async fn create_tenant(&self, t: &Tenant) -> Result<()> {
        self.set(COLL_TENANTS, &t.id, t).await
    }
    async fn get_tenant(&self, id: &str) -> Result<Option<Tenant>> {
        let doc = self
            .coll(COLL_TENANTS)
            .find_one(doc! {"_id": id}, None)
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }
    async fn create_membership(&self, m: &TenantMembership) -> Result<()> {
        self.set(COLL_MEMBERSHIPS, &m.id, m).await
    }
    async fn list_user_memberships(&self, firebase_uid: &str) -> Result<Vec<TenantMembership>> {
        let mut cursor = self
            .coll(COLL_MEMBERSHIPS)
            .find(doc! {"firebase_uid": firebase_uid}, None)
            .await?;
        let mut out = Vec::new();
        while let Some(d) = cursor.try_next().await? {
            out.push(bson::from_document::<TenantMembership>(d).map_err(bson_err)?);
        }
        Ok(out)
    }
    async fn check_membership(
        &self,
        tenant_id: &str,
        firebase_uid: &str,
    ) -> Result<Option<TenantMembership>> {
        let doc = self
            .coll(COLL_MEMBERSHIPS)
            .find_one(
                doc! {"tenant_id": tenant_id, "firebase_uid": firebase_uid},
                None,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }

    async fn create_team(&self, t: &Team) -> Result<()> {
        self.set(COLL_TEAMS, &t.id, t).await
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
        self.set(COLL_TEAM_MEMBERSHIPS, &m.id, m).await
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
        self.set(COLL_PROJECTS, &p.id, p).await
    }
    async fn get_project(&self, tenant_id: &str, id: &str) -> Result<Option<Project>> {
        self.get(COLL_PROJECTS, tenant_id, id).await
    }
    async fn list_projects(&self, tenant_id: &str, team_id: Option<&str>) -> Result<Vec<Project>> {
        let all: Vec<Project> = self.list(COLL_PROJECTS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|p| matches_parent(&p.team_id, team_id))
            .collect())
    }
    async fn update_project(&self, p: &Project) -> Result<Option<Project>> {
        self.update(COLL_PROJECTS, &p.tenant_id, &p.id, p).await
    }
    async fn delete_project(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_PROJECTS, tenant_id, id).await
    }

    async fn create_season(&self, s: &Season) -> Result<()> {
        self.set(COLL_SEASONS, &s.id, s).await
    }
    async fn get_season(&self, tenant_id: &str, id: &str) -> Result<Option<Season>> {
        self.get(COLL_SEASONS, tenant_id, id).await
    }
    async fn list_seasons(&self, tenant_id: &str, project_id: Option<&str>) -> Result<Vec<Season>> {
        let all: Vec<Season> = self.list(COLL_SEASONS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|s| matches_parent(&s.project_id, project_id))
            .collect())
    }
    async fn update_season(&self, s: &Season) -> Result<Option<Season>> {
        self.update(COLL_SEASONS, &s.tenant_id, &s.id, s).await
    }
    async fn delete_season(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_SEASONS, tenant_id, id).await
    }

    async fn create_episode(&self, e: &Episode) -> Result<()> {
        self.set(COLL_EPISODES, &e.id, e).await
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
            .filter(|e| matches_parent(&e.season_id, season_id))
            .collect())
    }
    async fn update_episode(&self, e: &Episode) -> Result<Option<Episode>> {
        self.update(COLL_EPISODES, &e.tenant_id, &e.id, e).await
    }
    async fn delete_episode(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_EPISODES, tenant_id, id).await
    }

    async fn create_scene(&self, s: &Scene) -> Result<()> {
        self.set(COLL_SCENES, &s.id, s).await
    }
    async fn get_scene(&self, tenant_id: &str, id: &str) -> Result<Option<Scene>> {
        self.get(COLL_SCENES, tenant_id, id).await
    }
    async fn list_scenes(&self, tenant_id: &str, episode_id: Option<&str>) -> Result<Vec<Scene>> {
        let all: Vec<Scene> = self.list(COLL_SCENES, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|s| matches_parent(&s.episode_id, episode_id))
            .collect())
    }
    async fn update_scene(&self, s: &Scene) -> Result<Option<Scene>> {
        self.update(COLL_SCENES, &s.tenant_id, &s.id, s).await
    }
    async fn delete_scene(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_SCENES, tenant_id, id).await
    }

    async fn create_character(&self, c: &Character) -> Result<()> {
        self.set(COLL_CHARACTERS, &c.id, c).await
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
        self.set(COLL_TAKES, &t.id, t).await
    }
    async fn get_take(&self, tenant_id: &str, id: &str) -> Result<Option<Take>> {
        self.get(COLL_TAKES, tenant_id, id).await
    }
    async fn list_takes(&self, tenant_id: &str, scene_id: Option<&str>) -> Result<Vec<Take>> {
        let all: Vec<Take> = self.list(COLL_TAKES, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|t| matches_parent(&t.scene_id, scene_id))
            .collect())
    }
    async fn find_take_by_idempotency_key(
        &self,
        tenant_id: &str,
        key: &str,
    ) -> Result<Option<Take>> {
        let doc = self
            .coll(COLL_TAKES)
            .find_one(doc! {"tenant_id": tenant_id, "idempotency_key": key}, None)
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }
    async fn update_take(&self, t: &Take) -> Result<Option<Take>> {
        self.update(COLL_TAKES, &t.tenant_id, &t.id, t).await
    }
    async fn delete_take(&self, tenant_id: &str, id: &str) -> Result<bool> {
        self.delete(COLL_TAKES, tenant_id, id).await
    }

    async fn upsert_runner(&self, r: &Runner) -> Result<()> {
        self.set(COLL_RUNNERS, &r.id, r).await
    }
    async fn get_runner(&self, tenant_id: &str, id: &str) -> Result<Option<Runner>> {
        self.get(COLL_RUNNERS, tenant_id, id).await
    }
    async fn list_runners(&self, tenant_id: &str) -> Result<Vec<Runner>> {
        self.list(COLL_RUNNERS, tenant_id).await
    }
    async fn touch_runner(&self, tenant_id: &str, id: &str) -> Result<bool> {
        let r = self
            .coll(COLL_RUNNERS)
            .update_one(
                doc! {"_id": id, "tenant_id": tenant_id},
                doc! {"$set": {"last_seen_at": Self::now_bson(), "status": "active"}},
                None,
            )
            .await?;
        Ok(r.matched_count > 0)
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
        let runner = self.get::<Runner>(COLL_RUNNERS, tenant_id, runner_id).await?;
        let Some(runner) = runner else {
            return Ok(None);
        };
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

        let all_jobs: Vec<Job> = self.list(COLL_JOBS, tenant_id).await?;
        let mut active_jobs = Vec::new();
        let mut raw_queued_candidates = Vec::new();
        let mut detected_warm_model = None;

        for job in all_jobs {
            let is_active = (job.status == JobStatus::InProgress || job.status == JobStatus::Received)
                && job.runner_id == runner_id
                && job.lease_expires_at.map(|exp| exp > now).unwrap_or(true);

            if is_active {
                if detected_warm_model.is_none() && job.model_id.is_some() {
                    detected_warm_model = job.model_id.clone();
                }
                let age_secs = (now - job.created_at).num_seconds().max(0);
                active_jobs.push(RunnerJobQueueItem {
                    id: job.id,
                    job_type: job.job_type,
                    model_id: job.model_id,
                    status: job.status,
                    priority: job.priority,
                    attempts: job.attempts,
                    created_at: job.created_at,
                    age_secs,
                    is_warm: true,
                    is_starving: age_secs > crate::models::STARVATION_TIMEOUT_SECS,
                    is_prioritized: job.priority > 0,
                    queue_rank: None,
                    lease_expires_at: job.lease_expires_at,
                    payload: job.payload,
                    progress: job.progress,
                    step: job.step,
                    total_steps: job.total_steps,
                    chunk: job.chunk,
                    total_chunks: job.total_chunks,
                    stage: job.stage,
                });
                continue;
            }

            let is_attempt_eligible = job.attempts < job.max_attempts && job.next_attempt_at <= now;
            let is_queued = (job.status == JobStatus::Queued
                || (job.status == JobStatus::InProgress && job.lease_expires_at.map(|exp| exp <= now).unwrap_or(false)))
                && is_attempt_eligible;

            if is_queued {
                let is_eligible = if let Some(ref m) = job.model_id {
                    (job.runner_id == runner_id || job.runner_id == "*")
                        && (job.owner_uid.as_deref() == Some(owner_uid) || job.owner_uid.is_none())
                        && authoritative_models.contains(m)
                } else {
                    job.runner_id == runner_id
                };

                if is_eligible {
                    raw_queued_candidates.push(job);
                }
            }
        }

        struct ScoredCandidate {
            item: RunnerJobQueueItem,
            tier: u8,
        }

        let mut scored_candidates = Vec::new();
        for job in raw_queued_candidates {
            let age_secs = (now - job.created_at).num_seconds().max(0);
            let is_starving = age_secs > crate::models::STARVATION_TIMEOUT_SECS;
            let is_emergency = age_secs > crate::models::EMERGENCY_STARVATION_SECS;
            let is_warm = detected_warm_model.is_some() && job.model_id.as_ref() == detected_warm_model.as_ref();
            let is_prioritized = job.priority > 0;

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
                id: job.id,
                job_type: job.job_type,
                model_id: job.model_id,
                status: JobStatus::Queued,
                priority: job.priority,
                attempts: job.attempts,
                created_at: job.created_at,
                age_secs,
                is_warm,
                is_starving,
                is_prioritized,
                queue_rank: None,
                lease_expires_at: None,
                payload: job.payload,
                progress: job.progress,
                step: job.step,
                total_steps: job.total_steps,
                chunk: job.chunk,
                total_chunks: job.total_chunks,
                stage: job.stage,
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
        self.set(COLL_JOBS, &j.id, j).await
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
        let doc = self
            .coll(COLL_JOBS)
            .find_one(
                doc! {"tenant_id": tenant_id, "runner_id": runner_id, "idempotency_key": key},
                None,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }
    async fn find_job_by_owner_idempotency_key(
        &self,
        tenant_id: &str,
        owner_uid: &str,
        key: &str,
    ) -> Result<Option<Job>> {
        let canonical_key = canonical_adaptive_idempotency_key(owner_uid, key);
        let doc = self
            .coll(COLL_JOBS)
            .find_one(
                doc! {
                    "tenant_id": tenant_id,
                    "owner_uid": owner_uid,
                    "$or": [
                        {"idempotency_key": &canonical_key},
                        {"idempotency_key": key}
                    ]
                },
                None,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }
    async fn claim_next_job(&self, tenant_id: &str, runner_id: &str) -> Result<Option<Job>> {
        let opts = FindOneAndUpdateOptions::builder()
            .return_document(Some(ReturnDocument::After))
            .sort(doc! {"priority": -1, "created_at": 1})
            .build();
        let doc = self
            .coll(COLL_JOBS)
            .find_one_and_update(
                doc! {
                    "tenant_id": tenant_id,
                    "status": "queued",
                    "$or": [
                        {"runner_id": runner_id},
                        {
                            "runner_id": "*",
                            "$or": [
                                {"model_id": {"$exists": false}},
                                {"model_id": null}
                            ]
                        }
                    ]
                },
                doc! {"$set": {"runner_id": runner_id, "status": "in_progress", "updated_at": Self::now_bson(), "next_attempt_at": Self::now_bson()}, "$inc": {"attempts": 1}},
                opts,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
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
        let lease_expiry = now + clamped_duration;
        let new_lease_id = crate::models::new_id();

        // Step 1: Durable Capacity Reservation & Authoritative Verification on COLL_RUNNERS
        // Atomically checks: runner exists in tenant, owner_uid matches, status is active,
        // fresh heartbeat (<= 30s), declared capacity > 0, installed + supported inventory,
        // and unexpired active leases < capacity.
        let reservation_filter = Self::build_runner_reservation_filter(
            runner_id,
            tenant_id,
            owner_uid,
            &clean_models,
            now,
        );
        let reservation_push = Self::build_runner_reservation_push(&new_lease_id, lease_expiry);

        let reserved = self
            .coll(COLL_RUNNERS)
            .find_one_and_update(reservation_filter, reservation_push, None)
            .await?;

        if reserved.is_none() {
            // Capacity full or runner not eligible -> fail closed
            return Ok(None);
        }

        // Step 2: Atomic job claim across processes
        let update = doc! {
            "$set": {
                "runner_id": runner_id,
                "status": "in_progress",
                "lease_id": &new_lease_id,
                "lease_expires_at": Self::to_bson_dt(lease_expiry),
                "updated_at": Self::now_bson(),
            },
            "$inc": {"attempts": 1, "fence_token": 1}
        };

        // Tier 1: Prioritized Warm (priority > 0 and model_id == warm_model_id)
        let doc_prio_warm = if let Some(warm_id) = warm_model_id {
            if clean_models.iter().any(|m| m == warm_id) {
                let f = doc! {
                    "tenant_id": tenant_id,
                    "owner_uid": owner_uid,
                    "model_id": warm_id,
                    "priority": {"$gt": 0},
                    "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                    "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                    "$or": [
                        {"status": "queued"},
                        {
                            "status": "in_progress",
                            "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                        }
                    ]
                };
                let opts = FindOneAndUpdateOptions::builder()
                    .return_document(Some(ReturnDocument::After))
                    .sort(doc! {"priority": -1, "created_at": 1})
                    .build();
                self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
            } else {
                None
            }
        } else {
            None
        };

        // Tier 2: Prioritized Any (priority > 0 for any model in clean_models)
        let doc_prio = match doc_prio_warm {
            Some(d) => Some(d),
            None => {
                let f = doc! {
                    "tenant_id": tenant_id,
                    "owner_uid": owner_uid,
                    "model_id": {"$in": &clean_models},
                    "priority": {"$gt": 0},
                    "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                    "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                    "$or": [
                        {"status": "queued"},
                        {
                            "status": "in_progress",
                            "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                        }
                    ]
                };
                let opts = FindOneAndUpdateOptions::builder()
                    .return_document(Some(ReturnDocument::After))
                    .sort(doc! {"priority": -1, "created_at": 1})
                    .build();
                self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
            }
        };

        // Tier 3: Emergency Cold Starving (> 3600s old on cold models)
        let doc_emergency = match doc_prio {
            Some(d) => Some(d),
            None => {
                let cold_models: Vec<String> = if let Some(warm_id) = warm_model_id {
                    clean_models.iter().filter(|m| m.as_str() != warm_id).cloned().collect()
                } else {
                    clean_models.clone()
                };
                if cold_models.is_empty() {
                    None
                } else {
                    let emergency_cutoff = now - chrono::Duration::seconds(crate::models::EMERGENCY_STARVATION_SECS);
                    let f = doc! {
                        "tenant_id": tenant_id,
                        "owner_uid": owner_uid,
                        "model_id": {"$in": &cold_models},
                        "created_at": {"$lte": Self::to_bson_dt(emergency_cutoff)},
                        "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                        "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                        "$or": [
                            {"status": "queued"},
                            {
                                "status": "in_progress",
                                "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                            }
                        ]
                    };
                    let opts = FindOneAndUpdateOptions::builder()
                        .return_document(Some(ReturnDocument::After))
                        .sort(doc! {"created_at": 1})
                        .build();
                    self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
                }
            }
        };

        // Tier 4: Warm Starving (> 1800s / 30m old for warm model) - PREVENTS LOAD/UNLOAD THRASHING
        let doc_warm_starve = match doc_emergency {
            Some(d) => Some(d),
            None => {
                if let Some(warm_id) = warm_model_id {
                    if clean_models.iter().any(|m| m == warm_id) {
                        let starvation_cutoff = now - chrono::Duration::seconds(crate::models::STARVATION_TIMEOUT_SECS);
                        let f = doc! {
                            "tenant_id": tenant_id,
                            "owner_uid": owner_uid,
                            "model_id": warm_id,
                            "created_at": {"$lte": Self::to_bson_dt(starvation_cutoff)},
                            "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                            "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                            "$or": [
                                {"status": "queued"},
                                {
                                    "status": "in_progress",
                                    "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                                }
                            ]
                        };
                        let opts = FindOneAndUpdateOptions::builder()
                            .return_document(Some(ReturnDocument::After))
                            .sort(doc! {"created_at": 1})
                            .build();
                        self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        // Tier 5: Cold Starving (> 1800s / 30m old across all eligible models)
        let doc_cold_starve = match doc_warm_starve {
            Some(d) => Some(d),
            None => {
                let starvation_cutoff = now - chrono::Duration::seconds(crate::models::STARVATION_TIMEOUT_SECS);
                let f = doc! {
                    "tenant_id": tenant_id,
                    "owner_uid": owner_uid,
                    "model_id": {"$in": &clean_models},
                    "created_at": {"$lte": Self::to_bson_dt(starvation_cutoff)},
                    "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                    "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                    "$or": [
                        {"status": "queued"},
                        {
                            "status": "in_progress",
                            "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                        }
                    ]
                };
                let opts = FindOneAndUpdateOptions::builder()
                    .return_document(Some(ReturnDocument::After))
                    .sort(doc! {"created_at": 1})
                    .build();
                self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
            }
        };

        // Tier 6: Warm Fresh
        let doc_warm_fresh = match doc_cold_starve {
            Some(d) => Some(d),
            None => {
                if let Some(warm_id) = warm_model_id {
                    if clean_models.iter().any(|m| m == warm_id) {
                        let f = doc! {
                            "tenant_id": tenant_id,
                            "owner_uid": owner_uid,
                            "model_id": warm_id,
                            "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                            "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                            "$or": [
                                {"status": "queued"},
                                {
                                    "status": "in_progress",
                                    "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                                }
                            ]
                        };
                        let opts = FindOneAndUpdateOptions::builder()
                            .return_document(Some(ReturnDocument::After))
                            .sort(doc! {"created_at": 1})
                            .build();
                        self.coll(COLL_JOBS).find_one_and_update(f, update.clone(), opts).await?
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        // Tier 7: General Cold Fresh
        let claimed_doc = match doc_warm_fresh {
            Some(d) => Some(d),
            None => {
                let f = doc! {
                    "tenant_id": tenant_id,
                    "owner_uid": owner_uid,
                    "model_id": {"$in": &clean_models},
                    "$expr": {"$lt": ["$attempts", "$max_attempts"]},
                    "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                    "$or": [
                        {"status": "queued"},
                        {
                            "status": "in_progress",
                            "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
                        }
                    ]
                };
                let opts = FindOneAndUpdateOptions::builder()
                    .return_document(Some(ReturnDocument::After))
                    .sort(doc! {"created_at": 1})
                    .build();
                self.coll(COLL_JOBS).find_one_and_update(f, update, opts).await?
            }
        };

        match claimed_doc {
            Some(d) => {
                let job: Job = bson::from_document(d).map_err(bson_err)?;
                // Reconcile: record job_id and fence_token on runner ledger slot
                let (confirm_filt, confirm_upd) = Self::build_runner_slot_confirm(
                    runner_id,
                    tenant_id,
                    &new_lease_id,
                    &job.id,
                    job.fence_token,
                );
                self.coll(COLL_RUNNERS)
                    .update_one(confirm_filt, confirm_upd, None)
                    .await
                    .ok();
                Ok(Some(job))
            }
            None => {
                // Queue was empty: roll back the reserved slot using CAS on lease_id
                let (rb_filt, rb_upd) =
                    Self::build_runner_slot_rollback(runner_id, tenant_id, &new_lease_id);
                self.coll(COLL_RUNNERS)
                    .update_one(rb_filt, rb_upd, None)
                    .await
                    .ok();
                Ok(None)
            }
        }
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
        let new_expiry = now + extension;
        let opts = FindOneAndUpdateOptions::builder()
            .return_document(Some(ReturnDocument::After))
            .build();
        let filter = doc! {
            "_id": job_id,
            "tenant_id": tenant_id,
            "runner_id": runner_id,
            "lease_id": lease_id,
            "fence_token": fence_token as i64,
            "status": "in_progress",
            "lease_expires_at": {"$gt": Self::to_bson_dt(now)}
        };
        let update = doc! {
            "$set": {
                "lease_expires_at": Self::to_bson_dt(new_expiry),
                "updated_at": Self::now_bson()
            }
        };
        let doc = self
            .coll(COLL_JOBS)
            .find_one_and_update(filter, update, opts)
            .await?;
        if let Some(d) = doc {
            let job: Job = bson::from_document(d).map_err(bson_err)?;
            let (renew_filt, renew_upd) =
                Self::build_runner_slot_renew(runner_id, tenant_id, lease_id, fence_token, new_expiry);
            self.coll(COLL_RUNNERS)
                .update_one(renew_filt, renew_upd, None)
                .await
                .ok();
            Ok(Some(job))
        } else {
            Ok(None)
        }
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
        let filter = doc! {
            "_id": job_id,
            "tenant_id": tenant_id,
            "runner_id": runner_id,
            "lease_id": lease_id,
            "fence_token": fence_token as i64,
            "status": "in_progress",
            "lease_expires_at": {"$gt": Self::to_bson_dt(now)}
        };
        let status = if success { "completed" } else { "failed" };
        let mut set_doc = doc! {
            "status": status,
            "updated_at": Self::now_bson()
        };
        if let Some(err) = error {
            set_doc.insert("last_error", err);
        }
        let update = doc! {
            "$set": set_doc,
            "$unset": {"lease_id": "", "lease_expires_at": ""}
        };
        let res = self.coll(COLL_JOBS).update_one(filter, update, None).await?;
        if res.matched_count > 0 {
            let (fin_filt, fin_upd) =
                Self::build_runner_slot_finish(runner_id, tenant_id, lease_id, fence_token);
            self.coll(COLL_RUNNERS)
                .update_one(fin_filt, fin_upd, None)
                .await
                .ok();
            Ok(true)
        } else {
            Ok(false)
        }
    }
    async fn cancel_job(
        &self,
        tenant_id: &str,
        job_id: &str,
        owner_uid: Option<&str>,
    ) -> Result<bool> {
        let mut filter = doc! {
            "_id": job_id,
            "tenant_id": tenant_id,
            "status": {"$nin": ["completed", "cancelled"]}
        };
        if let Some(owner) = owner_uid {
            filter.insert("owner_uid", owner);
        }
        let update = doc! {
            "$set": {
                "status": "cancelled",
                "updated_at": Self::now_bson()
            },
            "$inc": {"fence_token": 1},
            "$unset": {"lease_id": "", "lease_expires_at": ""}
        };
        let res = self.coll(COLL_JOBS).update_one(filter, update, None).await?;
        if res.matched_count > 0 {
            let (canc_filt, canc_upd) = Self::build_runner_slot_cancel(tenant_id, job_id);
            self.coll(COLL_RUNNERS)
                .update_many(canc_filt, canc_upd, None)
                .await
                .ok();
            Ok(true)
        } else {
            Ok(false)
        }
    }
    async fn expire_job_leases(&self, tenant_id: &str, now: DateTime<Utc>) -> Result<usize> {
        let filter = doc! {
            "tenant_id": tenant_id,
            "status": "in_progress",
            "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
        };
        let cursor = self.coll(COLL_JOBS).find(filter, None).await?;
        let expired_docs: Vec<Document> = cursor.try_collect().await?;
        let mut count = 0;
        for d in expired_docs {
            let job: Job = match bson::from_document(d) {
                Ok(j) => j,
                Err(_) => continue,
            };
            let Some(observed_lease_id) = job.lease_id else {
                continue;
            };
            let observed_fence = job.fence_token as i64;
            // Strict CAS filter: verify lease_id, fence_token, status, and expiry still match
            let cas_filter = doc! {
                "_id": &job.id,
                "tenant_id": tenant_id,
                "status": "in_progress",
                "lease_id": observed_lease_id,
                "fence_token": observed_fence,
                "lease_expires_at": {"$lte": Self::to_bson_dt(now)}
            };
            let update = if job.attempts >= job.max_attempts {
                doc! {
                    "$set": {
                        "status": "failed",
                        "last_error": "max_attempts_exceeded_on_lease_expiry",
                        "updated_at": Self::now_bson()
                    },
                    "$unset": {"lease_id": "", "lease_expires_at": ""}
                }
            } else {
                doc! {
                    "$set": {
                        "status": "queued",
                        "runner_id": "*",
                        "updated_at": Self::now_bson()
                    },
                    "$unset": {"lease_id": "", "lease_expires_at": ""}
                }
            };
            let r = self.coll(COLL_JOBS).update_one(cas_filter, update, None).await?;
            if r.matched_count > 0 {
                count += 1;
            }
        }
        let (prune_filt, prune_upd) = Self::build_runner_expired_slots_prune(tenant_id, now);
        self.coll(COLL_RUNNERS)
            .update_many(prune_filt, prune_upd, None)
            .await
            .ok();
        Ok(count)
    }
    async fn ack_job(&self, tenant_id: &str, runner_id: &str, job_id: &str) -> Result<()> {
        let r = self
            .coll(COLL_JOBS)
            .update_one(
                doc! {
                    "_id": job_id,
                    "tenant_id": tenant_id,
                    "runner_id": runner_id,
                    "status": {"$in": ["in_progress", "received"]},
                    "model_id": {"$exists": false}
                },
                // Acknowledgement proves receipt only; it never claims work
                // generation completed.
                doc! {"$set": {"status": "received", "updated_at": Self::now_bson()}},
                None,
            )
            .await?;
        if r.matched_count == 0 {
            Err(ApiError::NotFound)
        } else {
            Ok(())
        }
    }
    async fn fail_job(&self, tenant_id: &str, job_id: &str, error: &str) -> Result<()> {
        let r = self
            .coll(COLL_JOBS)
            .update_one(
                doc! {"_id": job_id, "tenant_id": tenant_id},
                doc! {"$set": {"status": "failed", "last_error": error, "updated_at": Self::now_bson()}},
                None,
            )
            .await?;
        if r.matched_count == 0 {
            Err(ApiError::NotFound)
        } else {
            Ok(())
        }
    }
    async fn list_jobs(&self, tenant_id: &str, runner_id: Option<&str>) -> Result<Vec<Job>> {
        let all: Vec<Job> = self.list(COLL_JOBS, tenant_id).await?;
        Ok(all
            .into_iter()
            .filter(|j| matches_parent(&j.runner_id, runner_id))
            .collect())
    }
    async fn update_job(&self, j: &Job) -> Result<()> {
        self.set(COLL_JOBS, &j.id, j).await
    }

    async fn create_outbound(&self, m: &OutboundMessage) -> Result<()> {
        self.set(COLL_OUTBOUND, &m.id, m).await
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
            .filter(|m| matches_parent(&m.runner_id, runner_id))
            .collect())
    }
    async fn update_outbound(&self, m: &OutboundMessage) -> Result<()> {
        self.set(COLL_OUTBOUND, &m.id, m).await
    }
    async fn due_outbound_for_retry(
        &self,
        tenant_id: &str,
        runner_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Vec<OutboundMessage>> {
        // Atomically terminate exhausted InFlight messages whose backoff expired,
        // so they are never selected or delivered again.
        self.coll(COLL_OUTBOUND)
            .update_many(
                doc! {
                    "tenant_id": tenant_id,
                    "runner_id": runner_id,
                    "status": "in_flight",
                    "next_attempt_at": {"$lte": Self::to_bson_dt(now)},
                    "$expr": {"$gte": ["$attempts", "$max_attempts"]},
                },
                doc! {"$set": {"status": "failed", "last_error": "max_delivery_attempts_exceeded", "updated_at": Self::now_bson()}},
                None,
            )
            .await?;

        let backoff_at = now + chrono::Duration::milliseconds(RECEIPT_RETRY_SAFETY_MS as i64);
        let opts = FindOneAndUpdateOptions::builder()
            .return_document(Some(ReturnDocument::After))
            .build();
        let mut due = Vec::new();
        loop {
            let filter = doc! {
                "$and": [
                    {"tenant_id": tenant_id},
                    {"runner_id": runner_id},
                    {"status": {"$in": ["pending", "in_flight"]}},
                    {"next_attempt_at": {"$lte": Self::to_bson_dt(now)}},
                    {"$expr": {"$lt": ["$attempts", "$max_attempts"]}},
                ]
            };
            let update = doc! {
                "$set": {"status": "in_flight", "updated_at": Self::now_bson(), "next_attempt_at": Self::to_bson_dt(backoff_at)},
                "$inc": {"attempts": 1},
            };
            let doc = self
                .coll(COLL_OUTBOUND)
                .find_one_and_update(filter, update, opts.clone())
                .await?;
            match doc {
                Some(d) => due.push(bson::from_document::<OutboundMessage>(d).map_err(bson_err)?),
                None => break,
            }
        }
        Ok(due)
    }

    async fn create_runner_message(&self, message: &RunnerMessage) -> Result<bool> {
        let document = bson::to_document(message).map_err(bson_err)?;
        // The stable id is derived from tenant + runner + client id. `$setOnInsert`
        // makes a concurrent replay a true idempotent no-op instead of relying
        // on a race-prone find-then-insert sequence.
        let result = self
            .coll(COLL_RUNNER_MESSAGES)
            .update_one(
                doc! {
                    "_id": &message.id,
                    "tenant_id": &message.tenant_id,
                    "runner_id": &message.runner_id,
                    "client_message_id": &message.client_message_id,
                },
                doc! {"$setOnInsert": document},
                UpdateOptions::builder().upsert(Some(true)).build(),
            )
            .await?;
        Ok(result.upserted_id.is_some())
    }

    async fn find_runner_message(
        &self,
        tenant_id: &str,
        runner_id: &str,
        client_message_id: &str,
    ) -> Result<Option<RunnerMessage>> {
        let doc = self
            .coll(COLL_RUNNER_MESSAGES)
            .find_one(
                doc! {
                    "tenant_id": tenant_id,
                    "runner_id": runner_id,
                    "client_message_id": client_message_id,
                },
                None,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }

    async fn create_signal(&self, s: &SignalMessage) -> Result<()> {
        let mut document = bson::to_document(s).map_err(bson_err)?;
        document.insert("_id", &s.id);
        document.insert("created_at", bson::DateTime::from_chrono(s.created_at));
        self.coll(COLL_SIGNAL).insert_one(document, None).await?;
        Ok(())
    }
    async fn list_signal(&self, tenant_id: &str, room_id: &str) -> Result<Vec<SignalMessage>> {
        let opts = mongodb::options::FindOptions::builder().limit(100).build();
        let mut cursor = self
            .coll(COLL_SIGNAL)
            .find(doc! {"tenant_id": tenant_id, "room_id": room_id}, opts)
            .await?;
        let mut out = Vec::new();
        while let Some(mut document) = cursor.try_next().await? {
            if let Ok(created_at) = document.get_datetime("created_at").cloned() {
                document.insert(
                    "created_at",
                    created_at
                        .to_chrono()
                        .to_rfc3339_opts(SecondsFormat::Nanos, true),
                );
            }
            out.push(bson::from_document::<SignalMessage>(document).map_err(bson_err)?);
        }
        Ok(out)
    }

    async fn delete_entire_tenant(&self, tenant_id: &str) -> Result<()> {
        let collections = [
            COLL_TENANTS,
            COLL_MEMBERSHIPS,
            COLL_PROJECTS,
            COLL_TEAMS,
            COLL_TEAM_MEMBERSHIPS,
            COLL_SEASONS,
            COLL_EPISODES,
            COLL_SCENES,
            COLL_TAKES,
            COLL_RUNNERS,
            COLL_JOBS,
            COLL_OUTBOUND,
            COLL_RUNNER_MESSAGES,
            COLL_CHARACTERS,
            COLL_SIGNAL,
        ];

        let filter = doc! { "tenant_id": tenant_id };
        for coll_name in collections.iter() {
            let _ = self
                .coll(coll_name)
                .delete_many(filter.clone(), None)
                .await?;
        }
        // Actually, for COLL_TENANTS, the ID is `_id`, not `tenant_id`
        // We should delete the tenant document itself too.
        let _ = self
            .coll(COLL_TENANTS)
            .delete_one(doc! { "_id": tenant_id }, None)
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mongo_reservation_filter_and_update_builders() {
        let now = Utc::now();
        let clean_models = vec!["wan-2.1".to_string(), "flux.1".to_string()];
        let filter = MongoRepository::build_runner_reservation_filter(
            "runner-1",
            "tenant-A",
            "owner-1",
            &clean_models,
            now,
        );

        assert_eq!(filter.get_str("_id").unwrap(), "runner-1");
        assert_eq!(filter.get_str("tenant_id").unwrap(), "tenant-A");
        assert_eq!(filter.get_str("firebase_uid").unwrap(), "owner-1");
        assert_eq!(filter.get_str("status").unwrap(), "active");
        assert!(filter.contains_key("last_seen_at"));
        assert!(filter.contains_key("capacity"));
        assert!(filter.contains_key("inventory"));
        assert!(filter.contains_key("$expr"));

        let push_upd = MongoRepository::build_runner_reservation_push(
            "lease-123",
            now + chrono::Duration::seconds(30),
        );
        assert!(push_upd.contains_key("$push"));
        let push_sub = push_upd.get_document("$push").unwrap();
        let slot = push_sub.get_document("active_leases").unwrap();
        assert_eq!(slot.get_str("lease_id").unwrap(), "lease-123");
        assert_eq!(slot.get_i64("fence_token").unwrap(), 1);
        assert!(matches!(slot.get("job_id"), Some(Bson::Null)));
    }

    #[test]
    fn test_mongo_slot_lifecycle_builders() {
        let now = Utc::now();

        // 1. Confirm slot
        let (c_filt, c_upd) =
            MongoRepository::build_runner_slot_confirm("r1", "t1", "l1", "j1", 5);
        assert_eq!(c_filt.get_str("_id").unwrap(), "r1");
        assert_eq!(c_filt.get_str("active_leases.lease_id").unwrap(), "l1");
        let set_doc = c_upd.get_document("$set").unwrap();
        assert_eq!(set_doc.get_str("active_leases.$.job_id").unwrap(), "j1");
        assert_eq!(set_doc.get_i64("active_leases.$.fence_token").unwrap(), 5);

        // 2. Rollback slot
        let (rb_filt, rb_upd) = MongoRepository::build_runner_slot_rollback("r1", "t1", "l1");
        assert_eq!(rb_filt.get_str("_id").unwrap(), "r1");
        let pull_doc = rb_upd.get_document("$pull").unwrap();
        let pull_sub = pull_doc.get_document("active_leases").unwrap();
        assert_eq!(pull_sub.get_str("lease_id").unwrap(), "l1");

        // 3. Renew slot
        let (rn_filt, rn_upd) =
            MongoRepository::build_runner_slot_renew("r1", "t1", "l1", 5, now);
        assert_eq!(rn_filt.get_i64("active_leases.fence_token").unwrap(), 5);
        assert!(rn_upd.contains_key("$set"));

        // 4. Finish slot
        let (f_filt, f_upd) =
            MongoRepository::build_runner_slot_finish("r1", "t1", "l1", 5);
        assert_eq!(f_filt.get_i64("active_leases.fence_token").unwrap(), 5);
        assert!(f_upd.contains_key("$pull"));

        // 5. Cancel slot
        let (ca_filt, ca_upd) = MongoRepository::build_runner_slot_cancel("t1", "j1");
        assert_eq!(ca_filt.get_str("active_leases.job_id").unwrap(), "j1");
        assert!(ca_upd.contains_key("$pull"));

        // 6. Prune expired slots
        let (pr_filt, pr_upd) = MongoRepository::build_runner_expired_slots_prune("t1", now);
        assert_eq!(pr_filt.get_str("tenant_id").unwrap(), "t1");
        assert!(pr_upd.contains_key("$pull"));
    }
}
