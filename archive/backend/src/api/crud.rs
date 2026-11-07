use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::{Deserialize, Serialize};

use super::resolve_claims;
use crate::error::{ApiError, Result};
use crate::models::*;
use crate::runner;
use crate::state::AppState;

async fn require_team(state: &AppState, tenant_id: &str, id: &str) -> Result<()> {
    if state.repo.get_team(tenant_id, id).await?.is_none() {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

async fn is_workspace_owner_or_team_member(
    state: &AppState,
    tenant_id: &str,
    team_id: &str,
    uid: &str,
) -> Result<bool> {
    // Check if user is Workspace Owner
    if let Ok(memberships) = state.repo.list_user_memberships(uid).await {
        if memberships
            .iter()
            .any(|m| m.tenant_id == tenant_id && m.role == Role::Owner)
        {
            return Ok(true);
        }
    }
    // Check if user is a member of the team
    if let Ok(team_members) = state.repo.list_team_memberships(tenant_id, team_id).await {
        if team_members.iter().any(|m| m.firebase_uid == uid) {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn can_modify_project(
    state: &AppState,
    tenant_id: &str,
    project_id: &str,
    uid: &str,
) -> Result<bool> {
    if let Some(project) = state.repo.get_project(tenant_id, project_id).await? {
        return is_workspace_owner_or_team_member(state, tenant_id, &project.team_id, uid).await;
    }
    Ok(false)
}

async fn can_modify_season(state: &AppState, tenant_id: &str, season_id: &str, uid: &str) -> Result<bool> {
    if let Some(season) = state.repo.get_season(tenant_id, season_id).await? {
        return can_modify_project(state, tenant_id, &season.project_id, uid).await;
    }
    Ok(false)
}

async fn can_modify_episode(state: &AppState, tenant_id: &str, episode_id: &str, uid: &str) -> Result<bool> {
    if let Some(episode) = state.repo.get_episode(tenant_id, episode_id).await? {
        return can_modify_season(state, tenant_id, &episode.season_id, uid).await;
    }
    Ok(false)
}

async fn can_modify_scene(state: &AppState, tenant_id: &str, scene_id: &str, uid: &str) -> Result<bool> {
    if let Some(scene) = state.repo.get_scene(tenant_id, scene_id).await? {
        return can_modify_episode(state, tenant_id, &scene.episode_id, uid).await;
    }
    Ok(false)
}

async fn can_modify_take(state: &AppState, tenant_id: &str, take_id: &str, uid: &str) -> Result<bool> {
    if let Some(take) = state.repo.get_take(tenant_id, take_id).await? {
        return can_modify_scene(state, tenant_id, &take.scene_id, uid).await;
    }
    Ok(false)
}

async fn can_modify_character(
    state: &AppState,
    tenant_id: &str,
    character_id: &str,
    uid: &str,
) -> Result<bool> {
    if let Some(character) = state.repo.get_character(tenant_id, character_id).await? {
        if let Some(pid) = &character.project_id {
            return can_modify_project(state, tenant_id, pid, uid).await;
        }
        return Ok(true);
    }
    Ok(false)
}

async fn delete_take_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    let Some(take) = state.repo.get_take(tenant_id, id).await? else {
        return Ok(false);
    };
    if let Some(job_id) = take.job_id.as_deref() {
        state.repo.delete_job(tenant_id, job_id).await?;
    }
    state.repo.delete_take(tenant_id, id).await
}

async fn delete_scene_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    if state.repo.get_scene(tenant_id, id).await?.is_none() {
        return Ok(false);
    }
    for take in state.repo.list_takes(tenant_id, Some(id)).await? {
        delete_take_tree(state, tenant_id, &take.id).await?;
    }
    state.repo.delete_scene(tenant_id, id).await
}

async fn delete_episode_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    if state.repo.get_episode(tenant_id, id).await?.is_none() {
        return Ok(false);
    }
    for scene in state.repo.list_scenes(tenant_id, Some(id)).await? {
        delete_scene_tree(state, tenant_id, &scene.id).await?;
    }
    state.repo.delete_episode(tenant_id, id).await
}

async fn delete_season_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    if state.repo.get_season(tenant_id, id).await?.is_none() {
        return Ok(false);
    }
    for episode in state.repo.list_episodes(tenant_id, Some(id)).await? {
        delete_episode_tree(state, tenant_id, &episode.id).await?;
    }
    state.repo.delete_season(tenant_id, id).await
}

async fn delete_project_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    if state.repo.get_project(tenant_id, id).await?.is_none() {
        return Ok(false);
    }
    for season in state.repo.list_seasons(tenant_id, Some(id)).await? {
        delete_season_tree(state, tenant_id, &season.id).await?;
    }
    for character in state.repo.list_characters(tenant_id, Some(id)).await? {
        if character.project_id.as_deref() == Some(id) {
            let _ = state.repo.delete_character(tenant_id, &character.id).await;
        }
    }
    state.repo.delete_project(tenant_id, id).await
}

async fn delete_team_tree(state: &AppState, tenant_id: &str, id: &str) -> Result<bool> {
    if state.repo.get_team(tenant_id, id).await?.is_none() {
        return Ok(false);
    }
    for project in state.repo.list_projects(tenant_id, Some(id)).await? {
        delete_project_tree(state, tenant_id, &project.id).await?;
    }
    for member in state.repo.list_team_memberships(tenant_id, id).await? {
        let _ = state.repo.delete_team_membership(tenant_id, &member.id).await;
    }
    state.repo.delete_team(tenant_id, id).await
}

async fn require_project(state: &AppState, tenant_id: &str, id: &str) -> Result<()> {
    if state.repo.get_project(tenant_id, id).await?.is_none() {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

async fn require_season(state: &AppState, tenant_id: &str, id: &str) -> Result<()> {
    if state.repo.get_season(tenant_id, id).await?.is_none() {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

async fn require_episode(state: &AppState, tenant_id: &str, id: &str) -> Result<()> {
    if state.repo.get_episode(tenant_id, id).await?.is_none() {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

async fn require_scene(state: &AppState, tenant_id: &str, id: &str) -> Result<()> {
    if state.repo.get_scene(tenant_id, id).await?.is_none() {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
pub struct TeamFilter {}

pub async fn list_team(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<Team>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state.repo.list_teams(&claims.tenant_id).await?;
    Ok(Json(items))
}

pub async fn create_team(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<TeamCreate>,
) -> Result<(StatusCode, Json<Team>)> {
    let claims = resolve_claims(&state, &headers).await?;
    let model = Team::new(&claims.tenant_id, dto);
    state.repo.create_team(&model).await?;
    let membership = TeamMembership::new(&claims.tenant_id, &model.id, &claims.uid, Role::Owner);
    state.repo.create_team_membership(&membership).await?;
    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn get_team(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Team>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_team(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn update_team(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<TeamUpdate>,
) -> Result<Json<Team>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can update this team".to_string(),
        ));
    }
    let existing = state
        .repo
        .get_team(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    let updated = apply_team(existing, dto);
    let saved = state
        .repo
        .update_team(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(saved))
}

pub async fn delete_team(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this team".to_string(),
        ));
    }
    if delete_team_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

// ---- generated resources (all take an optional parent filter) ----

#[derive(Debug, Default, Deserialize)]
pub struct ProjectFilter {
    pub team_id: Option<String>,
}
fn project_filter(f: &ProjectFilter) -> Option<String> {
    f.team_id.clone()
}

#[derive(Debug, Default, Deserialize)]
pub struct SeasonFilter {
    pub project_id: Option<String>,
}
fn season_filter(f: &SeasonFilter) -> Option<String> {
    f.project_id.clone()
}

#[derive(Debug, Default, Deserialize)]
pub struct EpisodeFilter {
    pub season_id: Option<String>,
}
fn episode_filter(f: &EpisodeFilter) -> Option<String> {
    f.season_id.clone()
}

#[derive(Debug, Default, Deserialize)]
pub struct SceneFilter {
    pub episode_id: Option<String>,
}
fn scene_filter(f: &SceneFilter) -> Option<String> {
    f.episode_id.clone()
}

// ---- projects (parent team must exist in the authenticated tenant) ----

pub async fn create_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<ProjectCreate>,
) -> Result<(StatusCode, Json<Project>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_team(&state, &claims.tenant_id, &dto.team_id).await?;
    if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, &dto.team_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can create projects in this team".to_string(),
        ));
    }
    let model = Project::new(&claims.tenant_id, dto);
    state.repo.create_project(&model).await?;

    let season = Season::new(
        &claims.tenant_id,
        SeasonCreate {
            project_id: model.id.clone(),
            number: 1,
            name: "Season 1".to_string(),
        },
    );
    if let Err(error) = state.repo.create_season(&season).await {
        let _ = state
            .repo
            .delete_project(&claims.tenant_id, &model.id)
            .await;
        return Err(error.into());
    }

    let episode = Episode::new(
        &claims.tenant_id,
        EpisodeCreate {
            season_id: season.id.clone(),
            number: 1,
            name: "Episode 1".to_string(),
        },
    );
    if let Err(error) = state.repo.create_episode(&episode).await {
        let _ = state
            .repo
            .delete_season(&claims.tenant_id, &season.id)
            .await;
        let _ = state
            .repo
            .delete_project(&claims.tenant_id, &model.id)
            .await;
        return Err(error.into());
    }

    let scene = Scene::new(
        &claims.tenant_id,
        SceneCreate {
            episode_id: episode.id.clone(),
            number: 1,
            name: "Scene 1".to_string(),
            description: None,
            content: None,
        },
    );
    if let Err(error) = state.repo.create_scene(&scene).await {
        let _ = state
            .repo
            .delete_episode(&claims.tenant_id, &episode.id)
            .await;
        let _ = state
            .repo
            .delete_season(&claims.tenant_id, &season.id)
            .await;
        let _ = state
            .repo
            .delete_project(&claims.tenant_id, &model.id)
            .await;
        return Err(error.into());
    }

    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn list_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ProjectFilter>,
) -> Result<Json<Vec<Project>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_projects(&claims.tenant_id, project_filter(&q).as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn get_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Project>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_project(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn update_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<ProjectUpdate>,
) -> Result<Json<Project>> {
    let claims = resolve_claims(&state, &headers).await?;
    let existing = state
        .repo
        .get_project(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, &existing.team_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only the owning team or workspace owner can modify project settings".to_string(),
        ));
    }
    if let Some(team_id) = dto.team_id.as_ref() {
        require_team(&state, &claims.tenant_id, team_id).await?;
        if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, team_id, &claims.uid).await? {
            return Err(ApiError::Forbidden(
                "cannot reassign project to a team you are not a member of".to_string(),
            ));
        }
    }
    let updated = apply_project(existing, dto);
    let saved = state
        .repo
        .update_project(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(saved))
}

pub async fn delete_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    let existing = state
        .repo
        .get_project(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    if !is_workspace_owner_or_team_member(&state, &claims.tenant_id, &existing.team_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only the owning team or workspace owner can delete this project".to_string(),
        ));
    }

    if delete_project_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

// ---- seasons (parent project must exist in the authenticated tenant) ----

pub async fn create_season(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<SeasonCreate>,
) -> Result<(StatusCode, Json<Season>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_project(&state, &claims.tenant_id, &dto.project_id).await?;
    if !can_modify_project(&state, &claims.tenant_id, &dto.project_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can create seasons in this project".to_string(),
        ));
    }
    let model = Season::new(&claims.tenant_id, dto);
    state.repo.create_season(&model).await?;
    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn list_season(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<SeasonFilter>,
) -> Result<Json<Vec<Season>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_seasons(&claims.tenant_id, season_filter(&q).as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn get_season(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Season>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_season(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn update_season(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<SeasonUpdate>,
) -> Result<Json<Season>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_season(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify this season".to_string(),
        ));
    }
    let existing = state
        .repo
        .get_season(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let Some(project_id) = dto.project_id.as_ref() {
        require_project(&state, &claims.tenant_id, project_id).await?;
        if !can_modify_project(&state, &claims.tenant_id, project_id, &claims.uid).await? {
            return Err(ApiError::Forbidden(
                "cannot move season to a project you are not a member of".to_string(),
            ));
        }
    }
    let updated = apply_season(existing, dto);
    let saved = state
        .repo
        .update_season(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(saved))
}

pub async fn delete_season(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_season(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this season".to_string(),
        ));
    }
    if delete_season_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

// ---- episodes (parent season must exist in the authenticated tenant) ----

pub async fn create_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<EpisodeCreate>,
) -> Result<(StatusCode, Json<Episode>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_season(&state, &claims.tenant_id, &dto.season_id).await?;
    if !can_modify_season(&state, &claims.tenant_id, &dto.season_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can create episodes in this season".to_string(),
        ));
    }
    let model = Episode::new(&claims.tenant_id, dto);
    state.repo.create_episode(&model).await?;
    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn list_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<EpisodeFilter>,
) -> Result<Json<Vec<Episode>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_episodes(&claims.tenant_id, episode_filter(&q).as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn get_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Episode>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_episode(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn update_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<EpisodeUpdate>,
) -> Result<Json<Episode>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_episode(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify this episode".to_string(),
        ));
    }
    let existing = state
        .repo
        .get_episode(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let Some(season_id) = dto.season_id.as_ref() {
        require_season(&state, &claims.tenant_id, season_id).await?;
        if !can_modify_season(&state, &claims.tenant_id, season_id, &claims.uid).await? {
            return Err(ApiError::Forbidden(
                "cannot move episode to a season you are not a member of".to_string(),
            ));
        }
    }
    let updated = apply_episode(existing, dto);
    let saved = state
        .repo
        .update_episode(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(saved))
}

pub async fn delete_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_episode(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this episode".to_string(),
        ));
    }
    if delete_episode_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

#[derive(Debug, Deserialize)]
pub struct RenderEpisodeRequest {
    #[serde(default)]
    pub transition: Option<String>,
    #[serde(default)]
    pub scene_takes: Option<std::collections::HashMap<String, String>>,
}

#[derive(Debug, Serialize)]
pub struct RenderEpisodeResponse {
    pub job_id: String,
    pub status: String,
    pub scenes_count: usize,
}

pub async fn render_episode(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(dto): Json<RenderEpisodeRequest>,
) -> Result<Json<RenderEpisodeResponse>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_episode(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can render this episode".to_string(),
        ));
    }
    let mut episode = state
        .repo
        .get_episode(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    // Fetch all scenes in this episode
    let mut scenes = state
        .repo
        .list_scenes(&claims.tenant_id, Some(&id))
        .await?;
    scenes.sort_by_key(|s| s.number);

    if scenes.is_empty() {
        return Err(ApiError::BadRequest("Episode has no scenes to render".to_string()));
    }

    // Collect promoted takes or latest completed take for each scene
    let mut render_scenes = Vec::new();
    for s in &scenes {
        let takes = state.repo.list_takes(&claims.tenant_id, Some(&s.id)).await?;
        // Priority 1: explicitly requested promoted take ID
        let explicit_take_id = dto.scene_takes.as_ref().and_then(|m| m.get(&s.id));
        let chosen_take = if let Some(req_take_id) = explicit_take_id {
            takes.iter().find(|t| t.id == *req_take_id && t.image.is_some())
                .or_else(|| takes.iter().rev().find(|t| t.image.is_some() && t.status == crate::models::TakeStatus::Completed))
                .or_else(|| takes.iter().rev().find(|t| t.image.is_some()))
        } else {
            takes.iter().rev().find(|t| t.image.is_some() && t.status == crate::models::TakeStatus::Completed)
                .or_else(|| takes.iter().rev().find(|t| t.image.is_some()))
        };

        if let Some(t) = chosen_take {
            if let Some(ref asset) = t.image {
                render_scenes.push(serde_json::json!({
                    "scene_id": s.id,
                    "scene_number": s.number,
                    "scene_name": s.name,
                    "take_id": t.id,
                    "asset_filename": asset,
                }));
            }
        }
    }

    if render_scenes.is_empty() {
        return Err(ApiError::BadRequest("No completed scene takes with video assets found in this episode".to_string()));
    }

    let runner_id = runner::resolve_target_runner_for_model(&*state.repo, &claims.tenant_id, &claims.uid, None).await?;

    let payload = serde_json::json!({
        "episode_id": episode.id,
        "episode_number": episode.number,
        "episode_name": episode.name,
        "scenes": render_scenes,
        "transition": dto.transition.unwrap_or_else(|| "cut".to_string()),
    });

    let mut job = crate::models::Job::new(
        &claims.tenant_id,
        &runner_id,
        "render_episode",
        payload,
        None,
        state.config.job_max_attempts,
    );
    job.owner_uid = Some(claims.uid.clone());
    state.repo.create_job(&job).await?;

    episode.render_job_id = Some(job.id.clone());
    episode.render_status = Some("queued".to_string());
    episode.updated_at = chrono::Utc::now();
    let _ = state.repo.update_episode(&episode).await;

    Ok(Json(RenderEpisodeResponse {
        job_id: job.id,
        status: "queued".to_string(),
        scenes_count: scenes.len(),
    }))
}

// ---- scenes (parent episode must exist in the authenticated tenant) ----

pub async fn create_scene(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<SceneCreate>,
) -> Result<(StatusCode, Json<Scene>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_episode(&state, &claims.tenant_id, &dto.episode_id).await?;
    if !can_modify_episode(&state, &claims.tenant_id, &dto.episode_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can create scenes in this episode".to_string(),
        ));
    }
    let model = Scene::new(&claims.tenant_id, dto);
    state.repo.create_scene(&model).await?;
    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn list_scene(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<SceneFilter>,
) -> Result<Json<Vec<Scene>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_scenes(&claims.tenant_id, scene_filter(&q).as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn get_scene(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Scene>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_scene(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn update_scene(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<SceneUpdate>,
) -> Result<Json<Scene>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_scene(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify this scene".to_string(),
        ));
    }
    let existing = state
        .repo
        .get_scene(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let Some(episode_id) = dto.episode_id.as_ref() {
        require_episode(&state, &claims.tenant_id, episode_id).await?;
        if !can_modify_episode(&state, &claims.tenant_id, episode_id, &claims.uid).await? {
            return Err(ApiError::Forbidden(
                "cannot move scene to an episode you are not a member of".to_string(),
            ));
        }
    }
    let updated = apply_scene(existing, dto);
    let saved = state
        .repo
        .update_scene(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(saved))
}

pub async fn delete_scene(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_scene(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this scene".to_string(),
        ));
    }
    if delete_scene_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

// ---- characters ----

#[derive(Debug, Default, Deserialize)]
pub struct CharacterFilter {
    pub project_id: Option<String>,
}

pub async fn list_character(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<CharacterFilter>,
) -> Result<Json<Vec<Character>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_characters(&claims.tenant_id, q.project_id.as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn get_character(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Character>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_character(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn create_character(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<CharacterCreate>,
) -> Result<(StatusCode, Json<Character>)> {
    let claims = resolve_claims(&state, &headers).await?;
    if let Some(pid) = &dto.project_id {
        require_project(&state, &claims.tenant_id, pid).await?;
        if !can_modify_project(&state, &claims.tenant_id, pid, &claims.uid).await? {
            return Err(ApiError::Forbidden(
                "only team members or workspace owner can create characters in this project".to_string(),
            ));
        }
    }
    let model = Character::new(&claims.tenant_id, dto);
    state.repo.create_character(&model).await?;
    Ok((StatusCode::CREATED, Json(model)))
}

pub async fn update_character(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<CharacterUpdate>,
) -> Result<Json<Character>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_character(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify this character".to_string(),
        ));
    }
    let mut existing = state
        .repo
        .get_character(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    if let Some(name) = dto.name {
        existing.name = name;
    }
    if let Some(desc) = dto.description {
        existing.description = Some(desc);
    }
    if let Some(avatar) = dto.avatar_url {
        existing.avatar_url = Some(avatar);
    }
    if let Some(prefix) = dto.default_prompt_prefix {
        existing.default_prompt_prefix = Some(prefix);
    }
    existing.updated_at = now();

    let updated = state
        .repo
        .update_character(&existing)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(updated))
}

pub async fn delete_character(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_character(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this character".to_string(),
        ));
    }
    let ok = state.repo.delete_character(&claims.tenant_id, &id).await?;
    if ok {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

pub async fn add_character_asset(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<CharacterAssetCreate>,
) -> Result<(StatusCode, Json<Character>)> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_character(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can add assets to this character".to_string(),
        ));
    }
    let mut existing = state
        .repo
        .get_character(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    let is_default = dto.is_default.unwrap_or(false);
    if is_default {
        for a in &mut existing.assets {
            if a.kind == dto.kind {
                a.is_default = false;
            }
        }
    }

    let asset = CharacterAsset {
        id: new_id(),
        kind: dto.kind,
        name: dto.name,
        url: dto.url,
        tags: dto.tags,
        reference_text: dto.reference_text,
        is_default,
        created_at: now(),
    };

    if existing.avatar_url.is_none() && asset.kind == CharacterAssetKind::Image {
        existing.avatar_url = Some(asset.url.clone());
    }

    existing.assets.push(asset);
    existing.updated_at = now();

    let updated = state
        .repo
        .update_character(&existing)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok((StatusCode::CREATED, Json(updated)))
}

pub async fn update_character_asset(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((id, asset_id)): Path<(String, String)>,
    Json(dto): Json<CharacterAssetUpdate>,
) -> Result<Json<Character>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_character(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify assets on this character".to_string(),
        ));
    }
    let mut existing = state
        .repo
        .get_character(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    let target_kind = existing
        .assets
        .iter()
        .find(|a| a.id == asset_id)
        .map(|a| a.kind)
        .ok_or(ApiError::NotFound)?;

    if dto.is_default == Some(true) {
        for a in &mut existing.assets {
            if a.kind == target_kind {
                a.is_default = false;
            }
        }
    }

    let mut found = false;
    for a in &mut existing.assets {
        if a.id == asset_id {
            if let Some(name) = dto.name {
                a.name = name;
            }
            if let Some(tags) = dto.tags {
                a.tags = tags;
            }
            if let Some(ref_text) = dto.reference_text {
                a.reference_text = Some(ref_text);
            }
            if let Some(is_def) = dto.is_default {
                a.is_default = is_def;
            }
            found = true;
            break;
        }
    }
    if !found {
        return Err(ApiError::NotFound);
    }
    existing.updated_at = now();

    let updated = state
        .repo
        .update_character(&existing)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(updated))
}

pub async fn delete_character_asset(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((id, asset_id)): Path<(String, String)>,
) -> Result<Json<Character>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_character(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can remove assets from this character".to_string(),
        ));
    }
    let mut existing = state
        .repo
        .get_character(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;

    let len_before = existing.assets.len();
    existing.assets.retain(|a| a.id != asset_id);
    if existing.assets.len() == len_before {
        return Err(ApiError::NotFound);
    }
    existing.updated_at = now();

    let updated = state
        .repo
        .update_character(&existing)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(updated))
}

// ---- takes: create additionally queues an idempotent runner job (receipt) ----

#[derive(Debug, Default, Deserialize)]
pub struct TakeFilter {
    pub scene_id: Option<String>,
}

pub async fn list_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TakeFilter>,
) -> Result<Json<Vec<Take>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let items = state
        .repo
        .list_takes(&claims.tenant_id, q.scene_id.as_deref())
        .await?;
    Ok(Json(items))
}

pub async fn create_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<TakeCreate>,
) -> Result<(StatusCode, Json<Take>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_scene(&state, &claims.tenant_id, &dto.scene_id).await?;
    if !can_modify_scene(&state, &claims.tenant_id, &dto.scene_id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can create takes in this scene".to_string(),
        ));
    }
    if dto.take_number <= 0 {
        return Err(ApiError::BadRequest(
            "take_number must be a positive integer".to_string(),
        ));
    }
    if let Some(speed) = dto.speed {
        if !speed.is_finite() || speed < 0.25 || speed > 3.0 {
            return Err(ApiError::BadRequest(
                "speed must be a finite number between 0.25 and 3.0".to_string(),
            ));
        }
    }
    if let Some(key) = dto.idempotency_key.as_deref() {
        if key.is_empty()
            || key.len() > 128
            || !key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            return Err(ApiError::BadRequest(
                "idempotency_key must be a 1-128 byte ASCII identifier".to_string(),
            ));
        }
        if let Some(existing) = state
            .repo
            .find_take_by_idempotency_key(&claims.tenant_id, key)
            .await?
        {
            if existing.scene_id == dto.scene_id && existing.take_number == dto.take_number {
                return Ok((StatusCode::OK, Json(existing)));
            }
            return Err(ApiError::Conflict(
                "idempotency key was already used with a different scene or take number"
                    .to_string(),
            ));
        }
    }
    let mut take = Take::new(&claims.tenant_id, &dto);
    state.repo.create_take(&take).await?;
    let runner_id = match runner::resolve_target_runner_for_model(
        &*state.repo,
        &claims.tenant_id,
        &claims.uid,
        take.model_id.as_deref(),
    )
    .await
    {
        Ok(runner_id) => runner_id,
        Err(error) => {
            let _ = state.repo.delete_take(&claims.tenant_id, &take.id).await;
            return Err(error);
        }
    };
    let queued = runner::queue_take_job(
        &*state.repo,
        &state.config,
        runner::TakeJobParams {
            tenant_id: &claims.tenant_id,
            scene_id: &take.scene_id,
            take_id: &take.id,
            take_number: take.take_number,
            runner_id: &runner_id,
            idempotency_key: dto.idempotency_key.as_deref(),
            model_id: take.model_id.as_deref(),
            prompt: take.prompt.as_deref(),
            duration: take.duration.as_deref(),
            res: take.res.as_deref(),
            quality: take.quality.as_deref(),
            quant: dto.quant.as_deref(),
            first_frame: dto.first_frame.as_deref(),
            references: dto.references.as_deref(),
            continuation: dto.continuation,
            audio: take.audio,
            audio_duration: take.audio_duration.as_deref(),
            enable_video: take.enable_video,
            enable_speech: take.enable_speech,
            video_ambient_audio: take.video_ambient_audio,
            speech_prompt: take.speech_prompt.as_deref(),
            voice_id: take.voice_id.as_deref(),
            voice_description: take.voice_description.as_deref(),
            reference_audio: take.reference_audio.as_deref(),
            lip_sync: take.lip_sync,
            speed: take.speed,
            owner_uid: &claims.uid,
        },
    )
    .await;
    let (job_id, job_status) = match queued {
        Ok(queued) => queued,
        Err(error) => {
            let _ = state.repo.delete_take(&claims.tenant_id, &take.id).await;
            return Err(error);
        }
    };
    take.job_id = Some(job_id.clone());
    take.job_status = Some(job_status);
    take.status = TakeStatus::Queued;
    if take.priority > 0 {
        if let Ok(Some(mut job)) = state.repo.get_job(&claims.tenant_id, &job_id).await {
            job.priority = take.priority;
            let _ = state.repo.update_job(&job).await;
        }
    }
    let take = match state.repo.update_take(&take).await {
        Ok(Some(take)) => take,
        Ok(None) => {
            state.repo.delete_job(&claims.tenant_id, &job_id).await?;
            return Err(ApiError::Internal(
                "queued take disappeared before update".to_string(),
            ));
        }
        Err(error) => {
            let _ = state.repo.delete_job(&claims.tenant_id, &job_id).await;
            let _ = state.repo.delete_take(&claims.tenant_id, &take.id).await;
            return Err(error.into());
        }
    };
    Ok((StatusCode::CREATED, Json(take)))
}

pub async fn get_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Take>> {
    let claims = resolve_claims(&state, &headers).await?;
    let item = state
        .repo
        .get_take(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(item))
}

pub async fn delete_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_take(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can delete this take".to_string(),
        ));
    }
    if delete_take_tree(&state, &claims.tenant_id, &id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::NotFound)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrioritizeRequest {
    #[serde(default = "default_priority")]
    pub priority: u32,
}

fn default_priority() -> u32 {
    1
}

pub async fn update_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(dto): Json<TakeUpdate>,
) -> Result<Json<Take>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_take(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can modify this take".to_string(),
        ));
    }
    let existing = state
        .repo
        .get_take(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    let new_priority = dto.priority;
    let updated = apply_take(existing, dto);
    let saved = state
        .repo
        .update_take(&updated)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let (Some(priority), Some(job_id)) = (new_priority, saved.job_id.as_ref()) {
        if let Ok(Some(mut job)) = state.repo.get_job(&claims.tenant_id, job_id).await {
            job.priority = priority;
            job.updated_at = chrono::Utc::now();
            let _ = state.repo.update_job(&job).await;
        }
    }
    Ok(Json(saved))
}

pub async fn prioritize_take(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    payload: Option<Json<PrioritizeRequest>>,
) -> Result<Json<Take>> {
    let claims = resolve_claims(&state, &headers).await?;
    if !can_modify_take(&state, &claims.tenant_id, &id, &claims.uid).await? {
        return Err(ApiError::Forbidden(
            "only team members or workspace owner can prioritize this take".to_string(),
        ));
    }
    let mut take = state
        .repo
        .get_take(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    let priority = payload.map(|p| p.0.priority).unwrap_or(1);
    take.priority = priority;
    take.updated_at = chrono::Utc::now();
    let saved = state
        .repo
        .update_take(&take)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let Some(job_id) = saved.job_id.as_ref() {
        if let Ok(Some(mut job)) = state.repo.get_job(&claims.tenant_id, job_id).await {
            job.priority = priority;
            job.updated_at = chrono::Utc::now();
            let _ = state.repo.update_job(&job).await;
        }
    }
    Ok(Json(saved))
}

pub async fn prioritize_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    payload: Option<Json<PrioritizeRequest>>,
) -> Result<Json<Job>> {
    let claims = resolve_claims(&state, &headers).await?;
    let mut job = state
        .repo
        .get_job(&claims.tenant_id, &id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if let Some(ref owner) = job.owner_uid {
        if owner != &claims.uid {
            return Err(ApiError::Forbidden("job does not belong to caller".to_string()));
        }
    }
    let priority = payload.map(|p| p.0.priority).unwrap_or(1);
    job.priority = priority;
    job.updated_at = chrono::Utc::now();
    state.repo.update_job(&job).await?;
    Ok(Json(job))
}
