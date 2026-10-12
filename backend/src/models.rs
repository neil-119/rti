use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const COLL_TEAMS: &str = "teams";
pub const COLL_TEAM_MEMBERSHIPS: &str = "team_memberships";
pub const COLL_TENANTS: &str = "tenants";
pub const COLL_MEMBERSHIPS: &str = "memberships";
pub const COLL_PROJECTS: &str = "projects";
pub const COLL_SEASONS: &str = "seasons";
pub const COLL_EPISODES: &str = "episodes";
pub const COLL_SCENES: &str = "scenes";
pub const COLL_TAKES: &str = "takes";
pub const COLL_RUNNERS: &str = "runners";
pub const COLL_JOBS: &str = "jobs";
pub const COLL_OUTBOUND: &str = "outbound";
/// Metadata emitted by runners. Kept separate from server-to-runner outbound
/// deliveries so runner messages can never be redelivered as jobs.
pub const COLL_RUNNER_MESSAGES: &str = "runner_messages";
pub const COLL_SIGNAL: &str = "signal";

pub fn now() -> DateTime<Utc> {
    Utc::now()
}

pub fn new_id() -> String {
    Uuid::new_v4().to_string()
}

// ---------------------------------------------------------------- tenants

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tenant {
    pub id: String,
    pub name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Owner,
    Member,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TenantMembership {
    pub id: String,
    pub tenant_id: String,
    #[serde(default)]
    pub firebase_uid: String,
    pub role: Role,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Tenant {
    pub fn new(name: String) -> Self {
        let ts = now();
        Tenant {
            id: new_id(),
            name,
            created_at: ts,
            updated_at: ts,
        }
    }
}

impl TenantMembership {
    pub fn new(tenant_id: &str, firebase_uid: &str, role: Role) -> Self {
        let ts = now();
        TenantMembership {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            firebase_uid: firebase_uid.to_string(),
            role,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- teams

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Team {
    pub id: String,
    pub tenant_id: String,
    pub name: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TeamCreate {
    pub name: String,
    pub description: Option<String>,
}

impl Team {
    pub fn new(tenant_id: &str, dto: TeamCreate) -> Self {
        let ts = now();
        Team {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            name: dto.name,
            description: dto.description,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- team memberships

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TeamMembership {
    pub id: String,
    pub tenant_id: String,
    pub team_id: String,
    pub firebase_uid: String,
    pub role: Role,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl TeamMembership {
    pub fn new(tenant_id: &str, team_id: &str, firebase_uid: &str, role: Role) -> Self {
        let ts = now();
        TeamMembership {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            team_id: team_id.to_string(),
            firebase_uid: firebase_uid.to_string(),
            role,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- projects

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Project {
    pub id: String,
    pub tenant_id: String,
    pub team_id: String,
    pub name: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProjectCreate {
    pub team_id: String,
    pub name: String,
    pub description: Option<String>,
}

impl Project {
    pub fn new(tenant_id: &str, dto: ProjectCreate) -> Self {
        let ts = now();
        Project {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            team_id: dto.team_id,
            name: dto.name,
            description: dto.description,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- seasons

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Season {
    pub id: String,
    pub tenant_id: String,
    pub project_id: String,
    pub number: i32,
    pub name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SeasonCreate {
    pub project_id: String,
    pub number: i32,
    pub name: String,
}

impl Season {
    pub fn new(tenant_id: &str, dto: SeasonCreate) -> Self {
        let ts = now();
        Season {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            project_id: dto.project_id,
            number: dto.number,
            name: dto.name,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- episodes

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Episode {
    pub id: String,
    pub tenant_id: String,
    pub season_id: String,
    pub number: i32,
    pub name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EpisodeCreate {
    pub season_id: String,
    pub number: i32,
    pub name: String,
}

impl Episode {
    pub fn new(tenant_id: &str, dto: EpisodeCreate) -> Self {
        let ts = now();
        Episode {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            season_id: dto.season_id,
            number: dto.number,
            name: dto.name,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- scenes

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scene {
    pub id: String,
    pub tenant_id: String,
    pub episode_id: String,
    pub number: i32,
    pub name: String,
    pub description: Option<String>,
    pub content: Option<String>,
    pub image: Option<String>,
    pub pos: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SceneCreate {
    pub episode_id: String,
    pub number: i32,
    pub name: String,
    pub description: Option<String>,
    pub content: Option<String>,
}

impl Scene {
    pub fn new(tenant_id: &str, dto: SceneCreate) -> Self {
        let ts = now();
        Scene {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            episode_id: dto.episode_id,
            number: dto.number,
            name: dto.name,
            description: dto.description,
            content: dto.content,
            image: None,
            pos: None,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- takes

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TakeStatus {
    Queued,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Take {
    pub id: String,
    pub tenant_id: String,
    pub scene_id: String,
    pub take_number: i32,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    pub status: TakeStatus,
    pub job_id: Option<String>,
    pub job_status: Option<JobStatus>,
    pub image: Option<String>,
    pub pos: Option<String>,
    pub duration: Option<String>,
    pub res: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TakeCreate {
    pub scene_id: String,
    pub take_number: i32,
    pub idempotency_key: Option<String>,
}

impl Take {
    pub fn new(tenant_id: &str, dto: &TakeCreate) -> Self {
        let ts = now();
        Take {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            scene_id: dto.scene_id.clone(),
            take_number: dto.take_number,
            idempotency_key: dto.idempotency_key.clone(),
            status: TakeStatus::Queued,
            job_id: None,
            job_status: None,
            image: None,
            pos: None,
            duration: None,
            res: None,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- catalog

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ModelReadinessState {
    Production,
    Beta,
    Experimental,
    Deprecated,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelDescriptor {
    pub id: String,
    pub provider: String,
    pub display_name: String,
    pub version: String,
    pub tags: Vec<String>,
    pub runtime_requirements: serde_json::Value,
    pub license: String,
    pub size_estimate_mb: u32,
    pub readiness_state: ModelReadinessState,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InventoryState {
    Installed,
    Available,
    Unavailable,
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunnerModelInventory {
    pub model_id: String,
    pub state: InventoryState,
    pub compatibility_state: String,
    pub diagnostic_code: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AcquisitionState {
    Requested,
    AwaitingApproval,
    PolicyDenied,
    Unsupported,
    Queued,
    Transferring,
    Verified,
    Available,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelAcquisitionRequest {
    pub id: String,
    pub tenant_id: String,
    pub runner_id: String,
    pub model_id: String,
    pub state: AcquisitionState,
    pub error_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

// ---------------------------------------------------------------- runners

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunnerStatus {
    Active,
    Idle,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Runner {
    pub id: String,
    pub tenant_id: String,
    #[serde(default)]
    pub firebase_uid: String,
    pub name: String,
    pub status: RunnerStatus,
    pub inventory: Vec<RunnerModelInventory>,
    pub last_seen_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunnerRegister {
    pub name: String,
}

impl Runner {
    pub fn new(tenant_id: &str, firebase_uid: &str, dto: RunnerRegister) -> Self {
        let ts = now();
        Runner {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            firebase_uid: firebase_uid.to_string(),
            name: dto.name,
            status: RunnerStatus::Active,
            inventory: Vec::new(),
            last_seen_at: ts,
            created_at: ts,
        }
    }
}

// ---------------------------------------------------------------- jobs

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    InProgress,
    /// The runner has durably acknowledged receipt. This is not generation.
    Received,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Job {
    pub id: String,
    pub tenant_id: String,
    pub runner_id: String,
    pub job_type: String,
    pub payload: serde_json::Value,
    pub status: JobStatus,
    pub attempts: u32,
    pub max_attempts: u32,
    pub idempotency_key: Option<String>,
    pub last_error: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub next_attempt_at: DateTime<Utc>,
}

impl Job {
    pub fn new(
        tenant_id: &str,
        runner_id: &str,
        job_type: &str,
        payload: serde_json::Value,
        idempotency_key: Option<String>,
        max_attempts: u32,
    ) -> Self {
        let ts = now();
        Job {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            runner_id: runner_id.to_string(),
            job_type: job_type.to_string(),
            payload,
            status: JobStatus::Queued,
            attempts: 0,
            max_attempts,
            idempotency_key,
            last_error: None,
            created_at: ts,
            updated_at: ts,
            next_attempt_at: ts,
        }
    }
}

// ---------------------------------------------------------------- outbound messages / receipts

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptStatus {
    Pending,
    InFlight,
    Acked,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutboundMessage {
    pub id: String,
    pub tenant_id: String,
    pub runner_id: String,
    pub kind: String,
    pub payload: serde_json::Value,
    pub status: ReceiptStatus,
    pub attempts: u32,
    pub max_attempts: u32,
    pub next_attempt_at: DateTime<Utc>,
    pub acked_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl OutboundMessage {
    pub fn new(
        tenant_id: &str,
        runner_id: &str,
        kind: &str,
        payload: serde_json::Value,
        max_attempts: u32,
    ) -> Self {
        let ts = now();
        OutboundMessage {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            runner_id: runner_id.to_string(),
            kind: kind.to_string(),
            payload,
            status: ReceiptStatus::Pending,
            attempts: 0,
            max_attempts,
            next_attempt_at: ts,
            acked_at: None,
            last_error: None,
            created_at: ts,
            updated_at: ts,
        }
    }
}

// ---------------------------------------------------------------- runner-originated messages

/// Bounded metadata posted by a runner to the control plane. Actual assets,
/// model bytes, and previews never use this collection or API path.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunnerMessage {
    pub id: String,
    pub tenant_id: String,
    pub runner_id: String,
    pub client_message_id: String,
    pub kind: String,
    pub payload: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

impl RunnerMessage {
    /// The stable id makes an identical tenant/runner/client message replay
    /// idempotent without trusting a client-provided server identifier.
    pub fn new(
        tenant_id: &str,
        runner_id: &str,
        client_message_id: &str,
        kind: &str,
        payload: serde_json::Value,
    ) -> Self {
        RunnerMessage {
            id: format!("runner:{tenant_id}:{runner_id}:{client_message_id}"),
            tenant_id: tenant_id.to_string(),
            runner_id: runner_id.to_string(),
            client_message_id: client_message_id.to_string(),
            kind: kind.to_string(),
            payload,
            created_at: now(),
        }
    }
}

/// Fixed future safety delay (ms) applied to a claimed outbound message's
/// `next_attempt_at` so it is not re-issued on the very next poll before its
/// retry becomes due.
pub const RECEIPT_RETRY_SAFETY_MS: u64 = 200;

// ---------------------------------------------------------------- signaling (metadata only)

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SignalMessage {
    pub id: String,
    pub tenant_id: String,
    pub room_id: String,
    pub kind: String,
    pub from_peer: String,
    pub to_peer: Option<String>,
    /// WebRTC metadata only (e.g. SDP offer/answer/ICE candidate metadata). Never media assets.
    pub metadata: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SignalCreate {
    pub room_id: String,
    pub kind: String,
    pub from_peer: String,
    pub to_peer: Option<String>,
    pub metadata: serde_json::Value,
}

impl SignalMessage {
    pub fn new(tenant_id: &str, dto: SignalCreate) -> Self {
        SignalMessage {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            room_id: dto.room_id,
            kind: dto.kind,
            from_peer: dto.from_peer,
            to_peer: dto.to_peer,
            metadata: dto.metadata,
            created_at: now(),
        }
    }
}

// ---------------------------------------------------------------- update DTOs

#[derive(Debug, Clone, Deserialize, Default)]
pub struct TeamUpdate {
    pub name: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ProjectUpdate {
    pub team_id: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct SeasonUpdate {
    pub project_id: Option<String>,
    pub number: Option<i32>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct EpisodeUpdate {
    pub season_id: Option<String>,
    pub number: Option<i32>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct SceneUpdate {
    pub episode_id: Option<String>,
    pub number: Option<i32>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub content: Option<String>,
    pub image: Option<String>,
    pub pos: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct TakeUpdate {
    pub image: Option<String>,
    pub pos: Option<String>,
    pub duration: Option<String>,
    pub res: Option<String>,
}

pub fn apply_team(mut t: Team, u: TeamUpdate) -> Team {
    if let Some(name) = u.name {
        t.name = name;
    }
    if let Some(desc) = u.description {
        t.description = Some(desc);
    }
    t.updated_at = now();
    t
}

pub fn apply_project(mut p: Project, u: ProjectUpdate) -> Project {
    if let Some(v) = u.team_id {
        p.team_id = v;
    }
    if let Some(v) = u.name {
        p.name = v;
    }
    if let Some(v) = u.description {
        p.description = Some(v);
    }
    p.updated_at = now();
    p
}

pub fn apply_season(mut s: Season, u: SeasonUpdate) -> Season {
    if let Some(v) = u.project_id {
        s.project_id = v;
    }
    if let Some(v) = u.number {
        s.number = v;
    }
    if let Some(v) = u.name {
        s.name = v;
    }
    s.updated_at = now();
    s
}

pub fn apply_episode(mut e: Episode, u: EpisodeUpdate) -> Episode {
    if let Some(v) = u.season_id {
        e.season_id = v;
    }
    if let Some(v) = u.number {
        e.number = v;
    }
    if let Some(v) = u.name {
        e.name = v;
    }
    e.updated_at = now();
    e
}

pub fn apply_scene(mut s: Scene, u: SceneUpdate) -> Scene {
    if let Some(v) = u.episode_id {
        s.episode_id = v;
    }
    if let Some(v) = u.number {
        s.number = v;
    }
    if let Some(v) = u.name {
        s.name = v;
    }
    if let Some(v) = u.description {
        s.description = Some(v);
    }
    if let Some(v) = u.content {
        s.content = Some(v);
    }
    if let Some(v) = u.image {
        s.image = Some(v);
    }
    if let Some(v) = u.pos {
        s.pos = Some(v);
    }
    s.updated_at = now();
    s
}

pub fn apply_take(mut t: Take, u: TakeUpdate) -> Take {
    if let Some(v) = u.image {
        t.image = Some(v);
    }
    if let Some(v) = u.pos {
        t.pos = Some(v);
    }
    if let Some(v) = u.duration {
        t.duration = Some(v);
    }
    if let Some(v) = u.res {
        t.res = Some(v);
    }
    t.updated_at = now();
    t
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RunnerUpdate {
    pub name: Option<String>,
    pub status: Option<RunnerStatus>,
    pub inventory: Option<Vec<RunnerModelInventory>>,
}

pub fn apply_runner(mut r: Runner, u: RunnerUpdate) -> Result<Runner, crate::error::ApiError> {
    if let Some(name) = u.name {
        r.name = name;
    }
    if let Some(status) = u.status {
        r.status = status;
    }
    if let Some(inventory) = u.inventory {
        if inventory.len() > 100 {
            return Err(crate::error::ApiError::BadRequest(
                "runner inventory exceeds maximum allowed length of 100".into(),
            ));
        }
        for item in &inventory {
            // Validate model_id
            if item.model_id.is_empty()
                || item.model_id.len() > 64
                || !item
                    .model_id
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '-')
            {
                return Err(crate::error::ApiError::BadRequest(format!(
                    "invalid model_id: {}",
                    item.model_id
                )));
            }
        }
        r.inventory = inventory;
    }
    r.last_seen_at = now();
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_runner_inventory_validation() {
        let runner = Runner::new("tenant1", "test-user", RunnerRegister { name: "r1".into() });

        let invalid_id = RunnerUpdate {
            name: None,
            status: None,
            inventory: Some(vec![RunnerModelInventory {
                model_id: "invalid_id!".into(),
                state: InventoryState::Installed,
                compatibility_state: "ok".into(),
                diagnostic_code: None,
            }]),
        };
        assert!(apply_runner(runner.clone(), invalid_id).is_err());

        let mut huge_inventory = Vec::new();
        for i in 0..101 {
            huge_inventory.push(RunnerModelInventory {
                model_id: format!("model-{}", i),
                state: InventoryState::Installed,
                compatibility_state: "ok".into(),
                diagnostic_code: None,
            });
        }
        let huge_update = RunnerUpdate {
            name: None,
            status: None,
            inventory: Some(huge_inventory),
        };
        assert!(apply_runner(runner.clone(), huge_update).is_err());

        let valid_update = RunnerUpdate {
            name: None,
            status: None,
            inventory: Some(vec![RunnerModelInventory {
                model_id: "valid-model-123".into(),
                state: InventoryState::Installed,
                compatibility_state: "ok".into(),
                diagnostic_code: None,
            }]),
        };
        let updated = apply_runner(runner, valid_update).unwrap();
        assert_eq!(updated.inventory.len(), 1);
        assert_eq!(updated.inventory[0].model_id, "valid-model-123");
    }
}
