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

    fn now_bson() -> Bson {
        // Domain structs serialize chrono timestamps as RFC 3339 strings for
        // the HTTP API. Keep partial Mongo updates in that same representation
        // so a later bson::from_document round-trips the model consistently.
        Bson::String(Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true))
    }

    fn to_bson_dt(dt: DateTime<Utc>) -> Bson {
        Bson::String(dt.to_rfc3339_opts(SecondsFormat::Nanos, true))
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
    async fn claim_next_job(&self, tenant_id: &str, runner_id: &str) -> Result<Option<Job>> {
        let opts = FindOneAndUpdateOptions::builder()
            .return_document(Some(ReturnDocument::After))
            .build();
        let doc = self
            .coll(COLL_JOBS)
            .find_one_and_update(
                doc! {"tenant_id": tenant_id, "status": "queued", "runner_id": {"$in": [runner_id, "*"]}},
                doc! {"$set": {"runner_id": runner_id, "status": "in_progress", "updated_at": Self::now_bson(), "next_attempt_at": Self::now_bson()}, "$inc": {"attempts": 1}},
                opts,
            )
            .await?;
        match doc {
            Some(d) => bson::from_document(d).map(Some).map_err(bson_err),
            None => Ok(None),
        }
    }
    async fn ack_job(&self, tenant_id: &str, runner_id: &str, job_id: &str) -> Result<()> {
        let r = self
            .coll(COLL_JOBS)
            .update_one(
                doc! {"_id": job_id, "tenant_id": tenant_id, "runner_id": runner_id, "status": {"$in": ["in_progress", "received"]}},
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
        let mut cursor = self
            .coll(COLL_SIGNAL)
            .find(doc! {"tenant_id": tenant_id, "room_id": room_id}, None)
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
            COLL_SEASONS,
            COLL_EPISODES,
            COLL_SCENES,
            COLL_TAKES,
            COLL_RUNNERS,
            COLL_JOBS,
            COLL_OUTBOUND,
            COLL_RUNNER_MESSAGES,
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
