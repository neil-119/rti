use std::time::Duration;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::error::{ApiError, Result};
use crate::models::{Job, JobStatus, OutboundMessage, ReceiptStatus, RunnerStatus};
use crate::repo::Repository;

pub const JOB_TYPE_TAKE_INGEST: &str = "take.ingest";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Inbox {
    pub jobs: Vec<Job>,
    pub messages: Vec<OutboundMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AckResult {
    pub jobs_acked: usize,
    pub messages_acked: usize,
}

pub struct RetryReport {
    pub retried: usize,
    pub failed: Vec<String>,
}

/// Picks the authenticated user's most recently active runner. If a model_id is
/// specified, prefers runners that have that model installed in their inventory.
pub async fn resolve_target_runner(
    repo: &dyn Repository,
    tenant_id: &str,
    firebase_uid: &str,
) -> Result<String> {
    resolve_target_runner_for_model(repo, tenant_id, firebase_uid, None).await
}

pub async fn resolve_target_runner_for_model(
    repo: &dyn Repository,
    tenant_id: &str,
    firebase_uid: &str,
    model_id: Option<&str>,
) -> Result<String> {
    let runners = repo.list_runners(tenant_id).await?;
    let active_runners: Vec<_> = runners
        .into_iter()
        .filter(|r| r.firebase_uid == firebase_uid && r.status == RunnerStatus::Active)
        .collect();

    if active_runners.is_empty() {
        return Err(ApiError::Conflict(
            "an active runner registered to this user is required".to_string(),
        ));
    }

    if let Some(m_id) = model_id {
        if let Some(capable) = active_runners
            .iter()
            .filter(|r| {
                r.inventory.iter().any(|item| {
                    item.model_id == m_id
                        && item.state == crate::models::InventoryState::Installed
                        && (item.compatibility_state.eq_ignore_ascii_case("supported")
                            || item.compatibility_state.eq_ignore_ascii_case("ok"))
                })
            })
            .max_by_key(|r| r.last_seen_at)
        {
            return Ok(capable.id.clone());
        }
    }

    if let Some(r) = active_runners.into_iter().max_by_key(|r| r.last_seen_at) {
        return Ok(r.id);
    }

    Err(ApiError::Conflict(
        "an active runner registered to this user is required".to_string(),
    ))
}

/// Queues an idempotent runner job for a created take. Returns the job id plus
/// its current status (the "receipt" for the take). Re-queueing with the same
/// idempotency key returns the existing job without duplicating work.
/// Immutable inputs describing a take-ingest job to queue.
pub struct TakeJobParams<'a> {
    pub tenant_id: &'a str,
    pub scene_id: &'a str,
    pub take_id: &'a str,
    pub take_number: i32,
    pub runner_id: &'a str,
    pub idempotency_key: Option<&'a str>,
    pub model_id: Option<&'a str>,
    pub prompt: Option<&'a str>,
    pub duration: Option<&'a str>,
    pub res: Option<&'a str>,
    pub quality: Option<&'a str>,
    pub quant: Option<&'a str>,
    pub first_frame: Option<&'a str>,
    pub references: Option<&'a [String]>,
    pub continuation: Option<bool>,
    pub audio: Option<bool>,
    pub audio_duration: Option<&'a str>,
    pub enable_video: Option<bool>,
    pub enable_speech: Option<bool>,
    pub video_ambient_audio: Option<bool>,
    pub speech_prompt: Option<&'a str>,
    pub voice_id: Option<&'a str>,
    pub voice_description: Option<&'a str>,
    pub reference_audio: Option<&'a str>,
    pub lip_sync: Option<bool>,
    pub speed: Option<f32>,
    pub owner_uid: &'a str,
}

pub async fn queue_take_job(
    repo: &dyn Repository,
    config: &Config,
    p: TakeJobParams<'_>,
) -> Result<(String, JobStatus)> {
    if let Some(key) = p.idempotency_key {
        if let Some(existing) = repo
            .find_job_by_idempotency_key(p.tenant_id, p.runner_id, key)
            .await?
        {
            return Ok((existing.id, existing.status));
        }
    }
    let mut job = if let Some(model_id) = p.model_id {
        let (width, height) = match p.res.unwrap_or("720p") {
            // Portrait modes (9:16)
            "360p_portrait" | "360x640" | "384x640" => (384, 640),
            "480p_portrait" | "480x854" | "544x960" => (544, 960),
            "720p_portrait" | "720x1280" | "704x1280" => (704, 1280),
            "1080p_portrait" | "1080x1920" | "1088x1920" => (1088, 1920),
            // Landscape modes (16:9)
            "360p" | "640x360" | "640x384" => (640, 384),
            "480p" | "854x480" | "960x544" => (960, 544),
            "1080p" | "1920x1080" | "1920x1088" => (1920, 1088),
            _ => (1280, 704),
        };
        let raw_duration: f64 = p
            .duration
            .map(|d| {
                let clean = d.trim_end_matches('s');
                if let Some((min, sec)) = clean.split_once(':') {
                    let m = min.parse::<f64>().unwrap_or(0.0);
                    let s = sec.parse::<f64>().unwrap_or(5.0);
                    if m.is_finite() && s.is_finite() && m >= 0.0 && s >= 0.0 {
                        m * 60.0 + s
                    } else {
                        5.0
                    }
                } else {
                    clean.parse::<f64>().unwrap_or(5.0)
                }
            })
            .unwrap_or(5.0);
        let duration_sec = if raw_duration.is_finite() {
            raw_duration.clamp(1.0, 15.0)
        } else {
            5.0
        };

        let is_preview = p.quality == Some("preview");
        let (steps, guidance_scale, final_width, final_height) = if is_preview {
            let half_w = ((width / 2 + 31) / 32) * 32;
            let half_h = ((height / 2 + 31) / 32) * 32;
            (4, 5.0, half_w.max(192), half_h.max(192))
        } else {
            (16, 7.5, width, height)
        };
        let num_frames = if is_preview {
            (duration_sec * 12.0).round().clamp(12.0, 180.0) as usize
        } else {
            (duration_sec * 24.0).round().clamp(24.0, 360.0) as usize
        };

        let mut payload = serde_json::json!({
            "take_id": p.take_id,
            "scene_id": p.scene_id,
            "take_number": p.take_number,
            "model_id": model_id,
            "prompt": p.prompt.unwrap_or(""),
            "width": final_width,
            "height": final_height,
            "duration": duration_sec,
            "quality": if is_preview { "preview" } else { "production" },
            "steps": steps,
            "guidance_scale": guidance_scale,
            "num_frames": num_frames,
        });

        if let Some(q) = p.quant {
            let trimmed_q = q.trim();
            if trimmed_q.len() > 16
                || !trimmed_q
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            {
                return Err(ApiError::BadRequest(
                    "quant must be a valid quantization identifier".to_string(),
                ));
            }
            payload["quant"] = serde_json::json!(trimmed_q);
        }
        if let Some(ff) = p.first_frame {
            let trimmed_ff = ff.trim();
            if trimmed_ff.len() > 255
                || trimmed_ff.contains("..")
                || trimmed_ff.contains('\0')
                || trimmed_ff.starts_with("data:")
            {
                return Err(ApiError::BadRequest(
                    "first_frame must be a valid asset reference, not a path traversal or data URI"
                        .to_string(),
                ));
            }
            payload["first_frame"] = serde_json::json!(trimmed_ff);
        }
        if let Some(refs) = p.references {
            if refs.len() > 16 {
                return Err(ApiError::BadRequest(
                    "references cannot exceed 16 asset identifiers".to_string(),
                ));
            }
            for r in refs {
                let tr = r.trim();
                if tr.len() > 255
                    || tr.contains("..")
                    || tr.contains('\0')
                    || tr.starts_with("data:")
                {
                    return Err(ApiError::BadRequest(
                        "reference item must be a valid asset identifier".to_string(),
                    ));
                }
            }
            payload["references"] = serde_json::json!(refs);
        }
        if let Some(c) = p.continuation {
            payload["continuation"] = serde_json::json!(c);
        }
        if let Some(audio) = p.audio {
            payload["audio"] = serde_json::json!(audio);
        }
        if let Some(audio_dur) = p.audio_duration {
            payload["audio_duration"] = serde_json::json!(audio_dur);
        }
        if let Some(ev) = p.enable_video {
            payload["enable_video"] = serde_json::json!(ev);
        }
        if let Some(es) = p.enable_speech {
            payload["enable_speech"] = serde_json::json!(es);
        }
        if let Some(vaa) = p.video_ambient_audio {
            payload["video_ambient_audio"] = serde_json::json!(vaa);
        }
        if let Some(sp) = p.speech_prompt {
            payload["speech_prompt"] = serde_json::json!(sp);
        }
        if let Some(vid) = p.voice_id {
            payload["voice_id"] = serde_json::json!(vid);
        }
        if let Some(vd) = p.voice_description {
            payload["voice_description"] = serde_json::json!(vd);
        }
        if let Some(ra) = p.reference_audio {
            let trimmed_ra = ra.trim();
            if trimmed_ra.len() > 255
                || trimmed_ra.contains("..")
                || trimmed_ra.contains('\0')
                || trimmed_ra.starts_with("data:")
            {
                return Err(ApiError::BadRequest(
                    "reference_audio must be a valid asset identifier, not a path traversal or data URI"
                        .to_string(),
                ));
            }
            payload["reference_audio"] = serde_json::json!(trimmed_ra);
        }
        if let Some(ls) = p.lip_sync {
            payload["lip_sync"] = serde_json::json!(ls);
        }
        if let Some(sp) = p.speed {
            payload["speed"] = serde_json::json!(sp);
        }

        let user_metadata = serde_json::json!({
            "prompt": p.prompt.unwrap_or(""),
            "speech_prompt": p.speech_prompt,
            "quant": p.quant,
            "first_frame": p.first_frame,
            "references": p.references,
            "audio": p.audio,
            "audio_duration": p.audio_duration,
            "enable_video": p.enable_video,
            "enable_speech": p.enable_speech,
            "video_ambient_audio": p.video_ambient_audio,
            "voice_id": p.voice_id,
            "voice_description": p.voice_description,
            "reference_audio": p.reference_audio,
            "lip_sync": p.lip_sync,
            "speed": p.speed,
        });
        crate::signal::validate_control_payload(&user_metadata, crate::signal::MAX_METADATA_BYTES)?;

        let mut j = Job::new(
            p.tenant_id,
            p.runner_id,
            "take_generate",
            payload,
            p.idempotency_key.map(|s| s.to_string()),
            config.job_max_attempts,
        );
        j.model_id = Some(model_id.to_string());
        j
    } else {
        let payload = serde_json::json!({
            "take_id": p.take_id,
            "scene_id": p.scene_id,
            "take_number": p.take_number,
        });
        Job::new(
            p.tenant_id,
            p.runner_id,
            JOB_TYPE_TAKE_INGEST,
            payload,
            p.idempotency_key.map(|s| s.to_string()),
            config.job_max_attempts,
        )
    };
    job.owner_uid = Some(p.owner_uid.to_string());
    repo.create_job(&job).await?;
    Ok((job.id, job.status))
}

/// Long-poll inbox: claims queued jobs and due outbound deliveries for a runner.
/// Returns immediately when work is available, otherwise waits up to `timeout_ms`.
pub async fn poll_inbox(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
    timeout_ms: u64,
) -> Result<Inbox> {
    let started = std::time::Instant::now();
    loop {
        let mut jobs = Vec::new();
        while let Some(j) = repo.claim_next_job(tenant_id, runner_id).await? {
            jobs.push(j);
        }
        let messages = claim_due_messages(repo, tenant_id, runner_id).await?;
        if !jobs.is_empty() || !messages.is_empty() {
            return Ok(Inbox { jobs, messages });
        }
        if started.elapsed().as_millis() as u64 >= timeout_ms {
            return Ok(Inbox::default());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Claims outbound messages due for (re)delivery, marking exhausted messages as
/// failed. Returns the set that should be delivered to the runner now.
pub async fn claim_due_messages(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
) -> Result<Vec<OutboundMessage>> {
    let now = Utc::now();
    repo.due_outbound_for_retry(tenant_id, runner_id, now).await
}

/// Explicit retry/backoff sweep over a tenant's runner outbound messages.
/// Marks messages past their max attempts as failed and reports the resume set.
pub async fn retry_sweep(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
) -> Result<RetryReport> {
    let now = Utc::now();
    let due = repo
        .due_outbound_for_retry(tenant_id, runner_id, now)
        .await?;
    let mut retried = 0;
    let mut failed = Vec::new();
    for m in due {
        if m.status == ReceiptStatus::Failed {
            failed.push(m.id.clone());
        } else {
            retried += 1;
        }
    }
    Ok(RetryReport { retried, failed })
}

/// Acknowledges processed jobs and outbound messages, persisting receipts.
pub async fn ack_items(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
    job_ids: &[String],
    message_ids: &[String],
) -> Result<AckResult> {
    let mut result = AckResult::default();
    for id in job_ids {
        acknowledge_job_received(repo, tenant_id, runner_id, id).await?;
        result.jobs_acked += 1;
    }
    for id in message_ids {
        ack_message(repo, tenant_id, runner_id, id).await?;
        result.messages_acked += 1;
    }
    Ok(result)
}

/// A runner acknowledgement is surfaced on the parent take as a received job
/// receipt. The take remains queued because no generation has happened yet.
async fn acknowledge_job_received(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
    job_id: &str,
) -> Result<()> {
    repo.ack_job(tenant_id, runner_id, job_id).await?;
    let Some(job) = repo.get_job(tenant_id, job_id).await? else {
        return Err(ApiError::NotFound);
    };
    let Some(take_id) = job.payload.get("take_id").and_then(|value| value.as_str()) else {
        return Ok(());
    };
    if let Some(mut take) = repo.get_take(tenant_id, take_id).await? {
        take.job_status = Some(JobStatus::Received);
        take.updated_at = Utc::now();
        repo.update_take(&take).await?;
    }
    Ok(())
}

async fn ack_message(
    repo: &dyn Repository,
    tenant_id: &str,
    runner_id: &str,
    id: &str,
) -> Result<()> {
    match repo.get_outbound(tenant_id, id).await? {
        Some(mut m) if m.runner_id == runner_id => {
            if m.status != ReceiptStatus::Acked {
                m.status = ReceiptStatus::Acked;
                m.acked_at = Some(Utc::now());
                m.updated_at = Utc::now();
                repo.update_outbound(&m).await?;
            }
            Ok(())
        }
        _ => Err(ApiError::NotFound),
    }
}
