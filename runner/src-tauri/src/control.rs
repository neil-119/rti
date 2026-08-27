use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::gateway::{ControlError, ControlPlane};
use crate::model::{AckRequest, RunnerMessageRequest, RunnerMessageResponse};

#[derive(Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PollOutcome {
    pub jobs_received: usize,
    pub messages_received: usize,
}

/// Performs a single metadata-only receive/ack cycle. It deliberately does not
/// inspect payloads as media, create generation work, or transfer asset bytes.
pub async fn poll_once(plane: &dyn ControlPlane) -> Result<PollOutcome, ControlError> {
    let inbox = plane.poll().await?;
    if inbox.jobs.is_empty() && inbox.messages.is_empty() {
        return Ok(PollOutcome::default());
    }

    for job in &inbox.jobs {
        crate::model::validate_metadata(&job.payload)
            .map_err(|e| ControlError::InvalidMetadata(e))?;
    }
    for message in &inbox.messages {
        crate::model::validate_metadata(&message.payload)
            .map_err(|e| ControlError::InvalidMetadata(e))?;
    }

    persist_inbox(&inbox).await?;

    let acknowledgement = plane
        .acknowledge(AckRequest {
            job_ids: inbox.jobs.iter().map(|job| job.id.clone()).collect(),
            message_ids: inbox
                .messages
                .iter()
                .map(|message| message.id.clone())
                .collect(),
        })
        .await?;
    Ok(PollOutcome {
        jobs_received: acknowledgement.jobs_acked,
        messages_received: acknowledgement.messages_acked,
    })
}

async fn persist_inbox(inbox: &crate::model::Inbox) -> Result<(), ControlError> {
    let payload = serde_json::to_vec(inbox).map_err(|_| ControlError::Persistence)?;
    let digest = format!("{:x}", Sha256::digest(&payload));
    let directory = std::env::temp_dir().join("rti_cache").join("receipts");
    tokio::fs::create_dir_all(&directory)
        .await
        .map_err(|_| ControlError::Persistence)?;
    let final_path = directory.join(format!("{digest}.json"));
    if tokio::fs::try_exists(&final_path)
        .await
        .map_err(|_| ControlError::Persistence)?
    {
        return Ok(());
    }

    let temporary_path = directory.join(format!("{digest}.tmp"));
    let mut file = tokio::fs::File::create(&temporary_path)
        .await
        .map_err(|_| ControlError::Persistence)?;
    file.write_all(&payload)
        .await
        .map_err(|_| ControlError::Persistence)?;
    file.flush().await.map_err(|_| ControlError::Persistence)?;
    file.sync_all()
        .await
        .map_err(|_| ControlError::Persistence)?;
    drop(file);
    match tokio::fs::rename(&temporary_path, &final_path).await {
        Ok(()) => Ok(()),
        Err(_) if tokio::fs::try_exists(&final_path).await.unwrap_or(false) => {
            let _ = tokio::fs::remove_file(&temporary_path).await;
            Ok(())
        }
        Err(_) => Err(ControlError::Persistence),
    }
}

/// Bounded cancellation-aware loop. Authentication is fail-closed at startup,
/// so application wiring does not start this until real Firebase login exists.
pub async fn poll_until_cancelled(
    plane: Arc<dyn ControlPlane>,
    cancel: CancellationToken,
) -> Result<PollOutcome, ControlError> {
    let mut total = PollOutcome::default();
    let mut backoff_ms = 50;
    let max_backoff_ms = 30_000;

    while !cancel.cancelled() {
        match poll_once(&*plane).await {
            Ok(outcome) => {
                total.jobs_received += outcome.jobs_received;
                total.messages_received += outcome.messages_received;
                if outcome == PollOutcome::default() {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                } else {
                    backoff_ms = 50; // reset on success
                }
            }
            Err(ControlError::Unauthenticated)
            | Err(ControlError::Rejected(401))
            | Err(ControlError::Rejected(403))
            | Err(ControlError::Rejected(404)) => {
                return Err(ControlError::Unauthenticated);
            }
            Err(_e) => {
                // Temporary failure, backoff with jitter (primitive pseudo-random for now without adding a rand dependency)
                let jitter = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .subsec_millis()
                    % 20; // 0-19 ms jitter
                tokio::time::sleep(Duration::from_millis(backoff_ms + jitter as u64)).await;
                backoff_ms = (backoff_ms * 2).min(max_backoff_ms);
            }
        }
    }
    Ok(total)
}

/// Posts independent runner metadata asynchronously. It is separate from ack:
/// receipt proves delivery; arbitrary runner control messages use this method.
pub async fn post_metadata(
    plane: &dyn ControlPlane,
    message: RunnerMessageRequest,
) -> Result<RunnerMessageResponse, ControlError> {
    plane.send_message(message).await
}
