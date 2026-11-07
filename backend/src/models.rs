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
pub const COLL_CHARACTERS: &str = "characters";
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_asset_id: Option<String>,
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
            render_job_id: None,
            render_status: None,
            render_asset_id: None,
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

// ---------------------------------------------------------------- characters

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CharacterAssetKind {
    Image,
    Audio,
    Video,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CharacterAsset {
    pub id: String,
    pub kind: CharacterAssetKind,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub is_default: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Character {
    pub id: String,
    pub tenant_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avatar_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_prompt_prefix: Option<String>,
    #[serde(default)]
    pub assets: Vec<CharacterAsset>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CharacterCreate {
    #[serde(default)]
    pub project_id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub avatar_url: Option<String>,
    #[serde(default)]
    pub default_prompt_prefix: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct CharacterUpdate {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub avatar_url: Option<String>,
    #[serde(default)]
    pub default_prompt_prefix: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CharacterAssetCreate {
    pub kind: CharacterAssetKind,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub is_default: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct CharacterAssetUpdate {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub is_default: Option<bool>,
}

impl Character {
    pub fn new(tenant_id: &str, dto: CharacterCreate) -> Self {
        let ts = now();
        Character {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            project_id: dto.project_id,
            name: dto.name,
            description: dto.description,
            avatar_url: dto.avatar_url,
            default_prompt_prefix: dto.default_prompt_prefix,
            assets: Vec::new(),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(default)]
    pub priority: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_duration: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_video: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_speech: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_ambient_audio: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_audio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_frame: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lip_sync: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_chunks: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_asset_ids: Option<Vec<String>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct TakeCreate {
    pub scene_id: String,
    pub take_number: i32,
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub priority: Option<u32>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub duration: Option<String>,
    #[serde(default)]
    pub res: Option<String>,
    #[serde(default)]
    pub quality: Option<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub first_frame: Option<String>,
    #[serde(default)]
    pub references: Option<Vec<String>>,
    #[serde(default)]
    pub continuation: Option<bool>,
    #[serde(default)]
    pub audio: Option<bool>,
    #[serde(default)]
    pub audio_duration: Option<String>,
    #[serde(default)]
    pub enable_video: Option<bool>,
    #[serde(default)]
    pub enable_speech: Option<bool>,
    #[serde(default)]
    pub video_ambient_audio: Option<bool>,
    #[serde(default)]
    pub speech_prompt: Option<String>,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub voice_description: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub lip_sync: Option<bool>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub progress: Option<u8>,
    #[serde(default)]
    pub step: Option<u32>,
    #[serde(default)]
    pub total_steps: Option<u32>,
    #[serde(default)]
    pub chunk: Option<u32>,
    #[serde(default)]
    pub total_chunks: Option<u32>,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub character_id: Option<String>,
    #[serde(default)]
    pub character_asset_ids: Option<Vec<String>>,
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
            duration: dto.duration.clone(),
            res: dto.res.clone(),
            quality: dto.quality.clone(),
            priority: dto.priority.unwrap_or(0),
            model_id: dto.model_id.clone(),
            prompt: dto.prompt.clone(),
            audio: dto.audio,
            audio_duration: dto.audio_duration.clone(),
            enable_video: dto.enable_video,
            enable_speech: dto.enable_speech,
            video_ambient_audio: dto.video_ambient_audio,
            speech_prompt: dto.speech_prompt.clone(),
            voice_id: dto.voice_id.clone(),
            voice_description: dto.voice_description.clone(),
            reference_audio: dto.reference_audio.clone(),
            first_frame: dto.first_frame.clone(),
            references: dto.references.clone(),
            continuation: dto.continuation,
            lip_sync: dto.lip_sync,
            speed: dto.speed,
            progress: dto.progress,
            step: dto.step,
            total_steps: dto.total_steps,
            chunk: dto.chunk,
            total_chunks: dto.total_chunks,
            stage: dto.stage.clone(),
            character_id: dto.character_id.clone(),
            character_asset_ids: dto.character_asset_ids.clone(),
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
    #[serde(default)]
    pub quants: Vec<String>,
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
pub struct RunnerLeaseSlot {
    pub lease_id: String,
    pub fence_token: u64,
    pub expires_at: DateTime<Utc>,
    #[serde(default)]
    pub job_id: Option<String>,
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
    #[serde(default = "default_runner_capacity")]
    pub capacity: u32,
    #[serde(default)]
    pub active_leases: Vec<RunnerLeaseSlot>,
    #[serde(default)]
    pub auto_unload_models: bool,
}

pub fn default_runner_capacity() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RunnerRegister {
    pub name: String,
    #[serde(default)]
    pub inventory: Option<Vec<RunnerModelInventory>>,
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
            inventory: dto.inventory.unwrap_or_default(),
            last_seen_at: ts,
            created_at: ts,
            capacity: 1,
            active_leases: Vec::new(),
            auto_unload_models: false,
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
    Cancelled,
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
    /// Optional model identifier for pool-based adaptive scheduling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Active fenced lease token/ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    /// Expiration timestamp for the current lease.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<DateTime<Utc>>,
    /// Monotonically increasing fencing token protecting against split-brain execution.
    #[serde(default)]
    pub fence_token: u64,
    /// Owner Firebase UID for tenant-isolated user boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_uid: Option<String>,
    /// Execution priority (higher runs first, guaranteed next if > 0).
    #[serde(default)]
    pub priority: u32,
    /// Execution progress percentage (0..=100) reported by the runner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_chunks: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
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
            model_id: None,
            lease_id: None,
            lease_expires_at: None,
            fence_token: 0,
            owner_uid: None,
            priority: 0,
            progress: None,
            step: None,
            total_steps: None,
            chunk: None,
            total_chunks: None,
            stage: None,
        }
    }

    pub fn new_adaptive(
        tenant_id: &str,
        owner_uid: &str,
        model_id: &str,
        job_type: &str,
        payload: serde_json::Value,
        idempotency_key: Option<String>,
        max_attempts: u32,
    ) -> Self {
        let ts = now();
        let namespaced_key = idempotency_key.map(|k| {
            if k.starts_with("owner:") {
                k
            } else {
                canonical_adaptive_idempotency_key(owner_uid, &k)
            }
        });
        Job {
            id: new_id(),
            tenant_id: tenant_id.to_string(),
            runner_id: "*".to_string(),
            job_type: job_type.to_string(),
            payload,
            status: JobStatus::Queued,
            attempts: 0,
            max_attempts,
            idempotency_key: namespaced_key,
            last_error: None,
            created_at: ts,
            updated_at: ts,
            next_attempt_at: ts,
            model_id: Some(model_id.to_string()),
            lease_id: None,
            lease_expires_at: None,
            fence_token: 0,
            owner_uid: Some(owner_uid.to_string()),
            priority: 0,
            progress: None,
            step: None,
            total_steps: None,
            chunk: None,
            total_chunks: None,
            stage: None,
        }
    }
}

pub fn canonical_adaptive_idempotency_key(owner_uid: &str, raw_key: &str) -> String {
    format!("owner:{}:{}:{}", owner_uid.len(), owner_uid, raw_key)
}

pub const MAX_CLAIM_MODELS: usize = 100;
pub const MAX_MODEL_ID_LEN: usize = 64;
pub const MIN_LEASE_SECS: i64 = 5;
pub const MAX_LEASE_SECS: i64 = 300;

pub fn sanitize_claim_request(
    eligible_model_ids: &[String],
    lease_duration: chrono::Duration,
) -> Option<(Vec<String>, chrono::Duration)> {
    if eligible_model_ids.is_empty() || eligible_model_ids.len() > MAX_CLAIM_MODELS {
        return None;
    }
    let mut clean_models = Vec::new();
    for m in eligible_model_ids {
        let trimmed = m.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_MODEL_ID_LEN {
            return None;
        }
        if !clean_models.contains(&trimmed.to_string()) {
            clean_models.push(trimmed.to_string());
        }
    }
    if clean_models.is_empty() {
        return None;
    }
    let clamped_duration = lease_duration.clamp(
        chrono::Duration::seconds(MIN_LEASE_SECS),
        chrono::Duration::seconds(MAX_LEASE_SECS),
    );
    Some((clean_models, clamped_duration))
}

/// Request to claim a job from the adaptive model pool.
#[derive(Debug, Clone, Deserialize)]
pub struct ClaimJobRequest {
    /// Supported/installed models currently eligible for execution on this runner.
    pub installed_model_ids: Vec<String>,
    /// Currently warm/loaded model in runner memory (if any).
    pub warm_model_id: Option<String>,
    /// Lease duration requested in seconds (bounded by server).
    #[serde(default = "default_lease_duration_secs")]
    pub lease_duration_secs: u32,
}

fn default_lease_duration_secs() -> u32 {
    30
}

/// Request to renew an active lease for a job in progress.
#[derive(Debug, Clone, Deserialize)]
pub struct RenewLeaseRequest {
    pub lease_id: String,
    pub fence_token: u64,
    #[serde(default = "default_lease_duration_secs")]
    pub extension_secs: u32,
}

/// Request to finish a job. Execution completion must be explicitly finished,
/// not conflated with metadata receipt acknowledgement.
#[derive(Debug, Clone, Deserialize)]
pub struct FinishJobRequest {
    pub lease_id: String,
    pub fence_token: u64,
    pub success: bool,
    pub error: Option<String>,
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
    pub render_job_id: Option<String>,
    pub render_status: Option<String>,
    pub render_asset_id: Option<String>,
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
    pub status: Option<TakeStatus>,
    pub image: Option<String>,
    pub pos: Option<String>,
    pub duration: Option<String>,
    pub res: Option<String>,
    pub quality: Option<String>,
    pub priority: Option<u32>,
    pub audio: Option<bool>,
    pub audio_duration: Option<String>,
    pub enable_video: Option<bool>,
    pub enable_speech: Option<bool>,
    pub video_ambient_audio: Option<bool>,
    pub speech_prompt: Option<String>,
    pub voice_id: Option<String>,
    pub voice_description: Option<String>,
    pub reference_audio: Option<String>,
    pub first_frame: Option<String>,
    pub references: Option<Vec<String>>,
    pub continuation: Option<bool>,
    pub lip_sync: Option<bool>,
    pub speed: Option<f32>,
    pub progress: Option<u8>,
    pub step: Option<u32>,
    pub total_steps: Option<u32>,
    pub chunk: Option<u32>,
    pub total_chunks: Option<u32>,
    pub stage: Option<String>,
    pub character_id: Option<String>,
    pub character_asset_ids: Option<Vec<String>>,
}

/// Starvation threshold in seconds: jobs waiting longer than 30 minutes are considered starving.
pub const STARVATION_TIMEOUT_SECS: i64 = 1800; // 30 minutes

/// Emergency starvation threshold in seconds: cold jobs waiting longer than 60 minutes
/// preempt warm processing to prevent permanent lockout.
pub const EMERGENCY_STARVATION_SECS: i64 = 3600; // 60 minutes

pub fn apply_take(mut t: Take, u: TakeUpdate) -> Take {
    if let Some(v) = u.status {
        t.status = v;
    }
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
    if let Some(v) = u.quality {
        t.quality = Some(v);
    }
    if let Some(v) = u.priority {
        t.priority = v;
    }
    if let Some(v) = u.audio {
        t.audio = Some(v);
    }
    if let Some(v) = u.audio_duration {
        t.audio_duration = Some(v);
    }
    if let Some(v) = u.enable_video {
        t.enable_video = Some(v);
    }
    if let Some(v) = u.enable_speech {
        t.enable_speech = Some(v);
    }
    if let Some(v) = u.video_ambient_audio {
        t.video_ambient_audio = Some(v);
    }
    if let Some(v) = u.speech_prompt {
        t.speech_prompt = Some(v);
    }
    if let Some(v) = u.voice_id {
        t.voice_id = Some(v);
    }
    if let Some(v) = u.voice_description {
        t.voice_description = Some(v);
    }
    if let Some(v) = u.reference_audio {
        t.reference_audio = Some(v);
    }
    if let Some(v) = u.first_frame {
        t.first_frame = Some(v);
    }
    if let Some(v) = u.references {
        t.references = Some(v);
    }
    if let Some(v) = u.continuation {
        t.continuation = Some(v);
    }
    if let Some(v) = u.lip_sync {
        t.lip_sync = Some(v);
    }
    if let Some(v) = u.speed {
        t.speed = Some(v);
    }
    if let Some(v) = u.progress {
        t.progress = Some(v);
    }
    if let Some(v) = u.step {
        t.step = Some(v);
    }
    if let Some(v) = u.total_steps {
        t.total_steps = Some(v);
    }
    if let Some(v) = u.chunk {
        t.chunk = Some(v);
    }
    if let Some(v) = u.total_chunks {
        t.total_chunks = Some(v);
    }
    if let Some(v) = u.stage {
        t.stage = Some(v);
    }
    if let Some(v) = u.character_id {
        t.character_id = Some(v);
    }
    if let Some(v) = u.character_asset_ids {
        t.character_asset_ids = Some(v);
    }
    t.updated_at = now();
    t
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunnerJobQueueItem {
    pub id: String,
    pub job_type: String,
    pub model_id: Option<String>,
    pub status: JobStatus,
    pub priority: u32,
    pub attempts: u32,
    pub created_at: DateTime<Utc>,
    pub age_secs: i64,
    pub is_warm: bool,
    pub is_starving: bool,
    pub is_prioritized: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub payload: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_chunks: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunnerQueueResponse {
    pub runner_id: String,
    pub runner_name: String,
    pub capacity: u32,
    #[serde(default)]
    pub auto_unload_models: bool,
    pub warm_model_id: Option<String>,
    pub active_jobs: Vec<RunnerJobQueueItem>,
    pub queued_jobs: Vec<RunnerJobQueueItem>,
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

pub fn apply_episode(mut ep: Episode, u: EpisodeUpdate) -> Episode {
    if let Some(v) = u.season_id {
        ep.season_id = v;
    }
    if let Some(v) = u.number {
        ep.number = v;
    }
    if let Some(v) = u.name {
        ep.name = v;
    }
    if let Some(v) = u.render_job_id {
        ep.render_job_id = Some(v);
    }
    if let Some(v) = u.render_status {
        ep.render_status = Some(v);
    }
    if let Some(v) = u.render_asset_id {
        ep.render_asset_id = Some(v);
    }
    ep.updated_at = now();
    ep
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


#[derive(Debug, Clone, Deserialize, Default)]
pub struct RunnerUpdate {
    pub name: Option<String>,
    pub status: Option<RunnerStatus>,
    pub inventory: Option<Vec<RunnerModelInventory>>,
    pub auto_unload_models: Option<bool>,
}

pub fn apply_runner(mut r: Runner, u: RunnerUpdate) -> Result<Runner, crate::error::ApiError> {
    if let Some(name) = u.name {
        r.name = name;
    }
    if let Some(status) = u.status {
        r.status = status;
    }
    if let Some(unload) = u.auto_unload_models {
        r.auto_unload_models = unload;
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
                    .all(|c| c.is_alphanumeric() || c == '-' || c == '_' || c == '.')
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
        let runner = Runner::new("tenant1", "test-user", RunnerRegister { name: "r1".into(), inventory: None });

        let invalid_id = RunnerUpdate {
            name: None,
            status: None,
            inventory: Some(vec![RunnerModelInventory {
                model_id: "invalid_id!".into(),
                state: InventoryState::Installed,
                compatibility_state: "ok".into(),
                diagnostic_code: None,
                quants: Vec::new(),
            }]),
            auto_unload_models: None,
        };
        assert!(apply_runner(runner.clone(), invalid_id).is_err());

        let mut huge_inventory = Vec::new();
        for i in 0..101 {
            huge_inventory.push(RunnerModelInventory {
                model_id: format!("model-{}", i),
                state: InventoryState::Installed,
                compatibility_state: "ok".into(),
                diagnostic_code: None,
                quants: Vec::new(),
            });
        }
        let huge_update = RunnerUpdate {
            name: None,
            status: None,
            inventory: Some(huge_inventory),
            auto_unload_models: None,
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
                quants: Vec::new(),
            }]),
            auto_unload_models: Some(true),
        };
        let updated = apply_runner(runner, valid_update).unwrap();
        assert!(updated.auto_unload_models);
        assert_eq!(updated.inventory.len(), 1);
        assert_eq!(updated.inventory[0].model_id, "valid-model-123");
    }

    #[test]
    fn test_legacy_job_deserialization_backward_compatibility() {
        let legacy_json = serde_json::json!({
            "id": "job-123",
            "tenant_id": "tenant-xyz",
            "runner_id": "runner-abc",
            "job_type": "take.ingest",
            "payload": {"take_id": "take-1"},
            "status": "queued",
            "attempts": 0,
            "max_attempts": 3,
            "idempotency_key": null,
            "last_error": null,
            "created_at": "2026-10-12T00:00:00Z",
            "updated_at": "2026-10-12T00:00:00Z",
            "next_attempt_at": "2026-10-12T00:00:00Z"
        });

        let job: Job = serde_json::from_value(legacy_json).expect("should deserialize legacy job");
        assert_eq!(job.id, "job-123");
        assert_eq!(job.status, JobStatus::Queued);
        assert_eq!(job.model_id, None);
        assert_eq!(job.lease_id, None);
        assert_eq!(job.lease_expires_at, None);
        assert_eq!(job.fence_token, 0);
    }

    #[test]
    fn test_adaptive_job_creation_and_cancelled_status() {
        let job = Job::new_adaptive(
            "tenant-1",
            "owner-uid-1",
            "wan-2.1-14b",
            "video.generate",
            serde_json::json!({"prompt": "sunset"}),
            Some("idem-456".into()),
            5,
        );
        assert_eq!(job.runner_id, "*");
        assert_eq!(job.owner_uid.as_deref(), Some("owner-uid-1"));
        assert_eq!(job.model_id.as_deref(), Some("wan-2.1-14b"));
        assert_eq!(job.status, JobStatus::Queued);
        assert_eq!(job.fence_token, 0);

        let cancelled_json = serde_json::to_string(&JobStatus::Cancelled).unwrap();
        assert_eq!(cancelled_json, "\"cancelled\"");
        let deserialized: JobStatus = serde_json::from_str(&cancelled_json).unwrap();
        assert_eq!(deserialized, JobStatus::Cancelled);
    }
}
