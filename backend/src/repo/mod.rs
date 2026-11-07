use crate::models::{TeamMembership, Tenant, TenantMembership};
pub mod memory;
pub mod mongo;

use async_trait::async_trait;
use chrono::{DateTime, Utc};

use crate::error::Result;
use crate::models::{
    Character, Episode, Job, OutboundMessage, Project, Runner, RunnerMessage, RunnerQueueResponse, Scene,
    Season, SignalMessage, Take, Team,
};

/// Persistence contract. Every query is scoped by an explicit `tenant_id`.
/// The in-memory repository backs default tests; the MongoDB adapter is used in
/// production. All methods are tenant-scoped and fail closed on unknown tenants.
#[async_trait]
pub trait Repository: Send + Sync {
    // tenants
    async fn create_tenant(&self, t: &Tenant) -> Result<()>;
    async fn get_tenant(&self, id: &str) -> Result<Option<Tenant>>;
    async fn create_membership(&self, m: &TenantMembership) -> Result<()>;
    async fn list_user_memberships(&self, firebase_uid: &str) -> Result<Vec<TenantMembership>>;
    async fn check_membership(
        &self,
        tenant_id: &str,
        firebase_uid: &str,
    ) -> Result<Option<TenantMembership>>;
    async fn delete_entire_tenant(&self, tenant_id: &str) -> Result<()>;

    // teams
    async fn create_team(&self, t: &Team) -> Result<()>;
    async fn get_team(&self, tenant_id: &str, id: &str) -> Result<Option<Team>>;
    async fn list_teams(&self, tenant_id: &str) -> Result<Vec<Team>>;
    async fn update_team(&self, t: &Team) -> Result<Option<Team>>;
    async fn delete_team(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // team memberships
    async fn create_team_membership(&self, m: &TeamMembership) -> Result<()>;
    async fn list_team_memberships(&self, tenant_id: &str, team_id: &str) -> Result<Vec<TeamMembership>>;
    async fn list_user_team_memberships(&self, tenant_id: &str, firebase_uid: &str) -> Result<Vec<TeamMembership>>;
    async fn delete_team_membership(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // projects
    async fn create_project(&self, p: &Project) -> Result<()>;
    async fn get_project(&self, tenant_id: &str, id: &str) -> Result<Option<Project>>;
    async fn list_projects(&self, tenant_id: &str, team_id: Option<&str>) -> Result<Vec<Project>>;
    async fn update_project(&self, p: &Project) -> Result<Option<Project>>;
    async fn delete_project(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // seasons
    async fn create_season(&self, s: &Season) -> Result<()>;
    async fn get_season(&self, tenant_id: &str, id: &str) -> Result<Option<Season>>;
    async fn list_seasons(&self, tenant_id: &str, project_id: Option<&str>) -> Result<Vec<Season>>;
    async fn update_season(&self, s: &Season) -> Result<Option<Season>>;
    async fn delete_season(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // episodes
    async fn create_episode(&self, e: &Episode) -> Result<()>;
    async fn get_episode(&self, tenant_id: &str, id: &str) -> Result<Option<Episode>>;
    async fn list_episodes(&self, tenant_id: &str, season_id: Option<&str>)
        -> Result<Vec<Episode>>;
    async fn update_episode(&self, e: &Episode) -> Result<Option<Episode>>;
    async fn delete_episode(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // scenes
    async fn create_scene(&self, s: &Scene) -> Result<()>;
    async fn get_scene(&self, tenant_id: &str, id: &str) -> Result<Option<Scene>>;
    async fn list_scenes(&self, tenant_id: &str, episode_id: Option<&str>) -> Result<Vec<Scene>>;
    async fn update_scene(&self, s: &Scene) -> Result<Option<Scene>>;
    async fn delete_scene(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // characters
    async fn create_character(&self, c: &Character) -> Result<()>;
    async fn get_character(&self, tenant_id: &str, id: &str) -> Result<Option<Character>>;
    async fn list_characters(&self, tenant_id: &str, project_id: Option<&str>) -> Result<Vec<Character>>;
    async fn update_character(&self, c: &Character) -> Result<Option<Character>>;
    async fn delete_character(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // takes
    async fn create_take(&self, t: &Take) -> Result<()>;
    async fn get_take(&self, tenant_id: &str, id: &str) -> Result<Option<Take>>;
    async fn list_takes(&self, tenant_id: &str, scene_id: Option<&str>) -> Result<Vec<Take>>;
    async fn find_take_by_idempotency_key(
        &self,
        tenant_id: &str,
        key: &str,
    ) -> Result<Option<Take>>;
    async fn update_take(&self, t: &Take) -> Result<Option<Take>>;
    async fn delete_take(&self, tenant_id: &str, id: &str) -> Result<bool>;

    // runners
    async fn upsert_runner(&self, r: &Runner) -> Result<()>;
    async fn get_runner(&self, tenant_id: &str, id: &str) -> Result<Option<Runner>>;
    async fn list_runners(&self, tenant_id: &str) -> Result<Vec<Runner>>;
    async fn touch_runner(&self, tenant_id: &str, id: &str) -> Result<bool>;
    async fn delete_runner(&self, tenant_id: &str, id: &str) -> Result<bool>;
    async fn get_runner_queue(
        &self,
        tenant_id: &str,
        runner_id: &str,
        owner_uid: &str,
    ) -> Result<Option<RunnerQueueResponse>>;

    // jobs
    async fn create_job(&self, j: &Job) -> Result<()>;
    async fn get_job(&self, tenant_id: &str, id: &str) -> Result<Option<Job>>;
    async fn delete_job(&self, tenant_id: &str, id: &str) -> Result<bool>;
    async fn find_job_by_idempotency_key(
        &self,
        tenant_id: &str,
        runner_id: &str,
        key: &str,
    ) -> Result<Option<Job>>;
    async fn find_job_by_owner_idempotency_key(
        &self,
        tenant_id: &str,
        owner_uid: &str,
        key: &str,
    ) -> Result<Option<Job>>;
    async fn claim_next_job(&self, tenant_id: &str, runner_id: &str) -> Result<Option<Job>>;
    async fn claim_adaptive_job(
        &self,
        tenant_id: &str,
        runner_id: &str,
        owner_uid: &str,
        eligible_model_ids: &[String],
        warm_model_id: Option<&str>,
        lease_duration: chrono::Duration,
    ) -> Result<Option<Job>>;
    async fn renew_job_lease(
        &self,
        tenant_id: &str,
        runner_id: &str,
        job_id: &str,
        lease_id: &str,
        fence_token: u64,
        extension: chrono::Duration,
    ) -> Result<Option<Job>>;
    async fn finish_job(
        &self,
        tenant_id: &str,
        runner_id: &str,
        job_id: &str,
        lease_id: &str,
        fence_token: u64,
        success: bool,
        error: Option<&str>,
    ) -> Result<bool>;
    async fn cancel_job(
        &self,
        tenant_id: &str,
        job_id: &str,
        owner_uid: Option<&str>,
    ) -> Result<bool>;
    async fn expire_job_leases(&self, tenant_id: &str, now: DateTime<Utc>) -> Result<usize>;
    async fn ack_job(&self, tenant_id: &str, runner_id: &str, job_id: &str) -> Result<()>;
    async fn fail_job(&self, tenant_id: &str, job_id: &str, error: &str) -> Result<()>;
    async fn list_jobs(&self, tenant_id: &str, runner_id: Option<&str>) -> Result<Vec<Job>>;
    async fn update_job(&self, j: &Job) -> Result<()>;

    // outbound messages / receipts
    async fn create_outbound(&self, m: &OutboundMessage) -> Result<()>;
    async fn get_outbound(&self, tenant_id: &str, id: &str) -> Result<Option<OutboundMessage>>;
    async fn list_outbound(
        &self,
        tenant_id: &str,
        runner_id: Option<&str>,
    ) -> Result<Vec<OutboundMessage>>;
    async fn update_outbound(&self, m: &OutboundMessage) -> Result<()>;
    async fn due_outbound_for_retry(
        &self,
        tenant_id: &str,
        runner_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Vec<OutboundMessage>>;

    // runner-originated metadata messages
    /// Creates once per tenant/runner/client message id. Returns `true` when
    /// inserted and `false` when the existing idempotent message was returned.
    async fn create_runner_message(&self, message: &RunnerMessage) -> Result<bool>;
    async fn find_runner_message(
        &self,
        tenant_id: &str,
        runner_id: &str,
        client_message_id: &str,
    ) -> Result<Option<RunnerMessage>>;

    // signaling (metadata only)
    async fn create_signal(&self, s: &SignalMessage) -> Result<()>;
    async fn list_signal(&self, tenant_id: &str, room_id: &str) -> Result<Vec<SignalMessage>>;
}
