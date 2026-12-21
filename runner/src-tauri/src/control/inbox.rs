use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::Semaphore;

use super::executor::process_job;
use crate::gateway::{ControlError, ControlPlane};
use crate::model::{AckRequest, RunnerMessageRequest, RunnerMessageResponse};

#[derive(Clone, Debug)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    sender: Arc<tokio::sync::watch::Sender<bool>>,
    receiver: tokio::sync::watch::Receiver<bool>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            sender: Arc::new(sender),
            receiver,
        }
    }
}

impl CancellationToken {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let _ = self.sender.send(true);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub async fn wait_for_cancellation(&self) {
        if self.cancelled() {
            return;
        }
        let mut rx = self.receiver.clone();
        if *rx.borrow() {
            return;
        }
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PollOutcome {
    pub jobs_received: usize,
    pub messages_received: usize,
}

async fn poll_and_ack(plane: &dyn ControlPlane) -> Result<(PollOutcome, Vec<crate::model::Job>), ControlError> {
    let inbox = plane.poll().await?;
    if inbox.jobs.is_empty() && inbox.messages.is_empty() {
        return Ok((PollOutcome::default(), Vec::new()));
    }

    for job in &inbox.jobs {
        if serde_json::to_vec(&job.payload)
            .map_err(|_| ControlError::InvalidMetadata("Job payload cannot serialize".into()))?
            .len()
            > 256 * 1024
        {
            return Err(ControlError::InvalidMetadata("Job payload exceeds 256 KiB".into()));
        }
        let is_media_job = matches!(
            job.job_type.as_str(),
            "take_generate"
                | "generate_take"
                | "image_generate"
                | "generate_image"
                | "edit_image"
                | "render_episode"
        );
        if !is_media_job {
            crate::model::validate_metadata(&job.payload)
                .map_err(ControlError::InvalidMetadata)?;
        }
    }
    for message in &inbox.messages {
        crate::model::validate_metadata(&message.payload).map_err(ControlError::InvalidMetadata)?;
    }

    persist_inbox(&inbox).await?;

    let acknowledgement = plane
        .acknowledge(AckRequest {
            job_ids: inbox.jobs.iter().map(|job| job.id.clone()).collect(),
            message_ids: inbox.messages.iter().map(|message| message.id.clone()).collect(),
        })
        .await?;

    let outcome = PollOutcome {
        jobs_received: acknowledgement.jobs_acked,
        messages_received: acknowledgement.messages_acked,
    };
    Ok((outcome, inbox.jobs))
}

/// Performs a single poll/ack/execute cycle sequentially (primarily for deterministic integration tests).
pub async fn poll_once(plane: &dyn ControlPlane) -> Result<PollOutcome, ControlError> {
    let (outcome, jobs) = poll_and_ack(plane).await?;
    for job in &jobs {
        let _ = process_job(plane, job).await;
    }
    Ok(outcome)
}

pub(crate) async fn persist_inbox(inbox: &crate::model::Inbox) -> Result<(), ControlError> {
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

/// Decoupled cancellation-aware control loop: polling and `/ack` stay responsive while GPU jobs run
/// asynchronously in spawned background tasks gated by a 1-permit GPU semaphore.
pub async fn poll_until_cancelled(
    plane: Arc<dyn ControlPlane>,
    cancel: CancellationToken,
) -> Result<PollOutcome, ControlError> {
    poll_until_cancelled_with_wakeup(plane, cancel, None, None).await
}

/// Decoupled cancellation-aware control loop with optional Hub WebSocket wakeup and best-effort
/// 60-second liveness heartbeats.
pub async fn poll_until_cancelled_with_wakeup(
    plane: Arc<dyn ControlPlane>,
    cancel: CancellationToken,
    wakeup: Option<Arc<tokio::sync::Notify>>,
    ws_connected: Option<Arc<AtomicBool>>,
) -> Result<PollOutcome, ControlError> {
    let mut total = PollOutcome::default();
    let mut backoff_ms = 50;
    let max_backoff_ms = 30_000;
    let mut idle_sleep_ms: u64 = if cfg!(test) { 50 } else { 1_000 };
    let env_idle_poll_max_ms: Option<u64> = std::env::var("RTI_IDLE_POLL_MAX_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v >= 500);
    let mut last_heartbeat = std::time::Instant::now();
    let gpu_semaphore = Arc::new(Semaphore::new(1));

    while !cancel.cancelled() {
        if !cfg!(test) && last_heartbeat.elapsed() >= Duration::from_secs(60) {
            let _ = plane.heartbeat().await;
            last_heartbeat = std::time::Instant::now();
        }

        let max_idle_sleep_ms: u64 = if let Some(v) = env_idle_poll_max_ms {
            v
        } else if cfg!(test) {
            50
        } else if ws_connected
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
        {
            60_000
        } else {
            15_000
        };

        let poll_started = std::time::Instant::now();
        let poll_res = tokio::select! {
            _ = cancel.wait_for_cancellation() => break,
            res = poll_and_ack(&*plane) => res,
        };

        match poll_res {
            Ok((outcome, jobs)) => {
                total.jobs_received += outcome.jobs_received;
                total.messages_received += outcome.messages_received;

                for job in jobs {
                    let plane_bg = plane.clone();
                    let cancel_bg = cancel.clone();
                    let sem_bg = gpu_semaphore.clone();
                    tokio::spawn(async move {
                        let Ok(_permit) = sem_bg.acquire_owned().await else {
                            return;
                        };
                        let take_id = job
                            .payload
                            .get("take_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        tokio::select! {
                            _ = cancel_bg.wait_for_cancellation() => {
                                let msg = RunnerMessageRequest {
                                    client_message_id: format!("cancel-{}", job.id),
                                    kind: "job_failed".to_string(),
                                    payload: serde_json::json!({
                                        "job_id": job.id,
                                        "take_id": take_id,
                                        "status": "failed",
                                        "error": "Job cancelled by session shutdown",
                                    }),
                                };
                                let _ = post_metadata(&*plane_bg, msg).await;
                            }
                            res = process_job(&*plane_bg, &job) => {
                                if let Err(err) = res {
                                    let msg = RunnerMessageRequest {
                                        client_message_id: format!("fail-control-{}", job.id),
                                        kind: "job_failed".to_string(),
                                        payload: serde_json::json!({
                                            "job_id": job.id,
                                            "take_id": take_id,
                                            "status": "failed",
                                            "error": err.to_string(),
                                        }),
                                    };
                                    let _ = post_metadata(&*plane_bg, msg).await;
                                }
                            }
                        }
                    });
                }

                if outcome == PollOutcome::default() {
                    let sleep_ms = if poll_started.elapsed() < Duration::from_millis(500) {
                        let cur = idle_sleep_ms;
                        idle_sleep_ms = (idle_sleep_ms * 2).min(max_idle_sleep_ms);
                        cur
                    } else {
                        50
                    };
                    let wakeup_fut = async {
                        if let Some(ref n) = wakeup {
                            n.notified().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    };
                    tokio::select! {
                        _ = cancel.wait_for_cancellation() => break,
                        _ = wakeup_fut => {
                            idle_sleep_ms = if cfg!(test) { 50 } else { 1_000 };
                        }
                        _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => {}
                    }
                } else {
                    backoff_ms = 50;
                    idle_sleep_ms = if cfg!(test) { 50 } else { 1_000 };
                }
            }
            Err(ControlError::Unauthenticated)
            | Err(ControlError::Rejected(401))
            | Err(ControlError::Rejected(403))
            | Err(ControlError::Rejected(404)) => {
                return Err(ControlError::Unauthenticated);
            }
            Err(_e) => {
                let jitter = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .subsec_millis()
                    % 20;
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(Duration::from_millis(backoff_ms + jitter as u64)) => {}
                }
                backoff_ms = (backoff_ms * 2).min(max_backoff_ms);
            }
        }
    }
    Ok(total)
}

/// Posts independent runner metadata asynchronously.
pub async fn post_metadata(
    plane: &dyn ControlPlane,
    message: RunnerMessageRequest,
) -> Result<RunnerMessageResponse, ControlError> {
    plane.send_message(message).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_cancellation_before_wait() {
        let token = CancellationToken::default();
        token.cancel();
        assert!(token.cancelled());
        tokio::time::timeout(Duration::from_millis(100), token.wait_for_cancellation())
            .await
            .expect("wait_for_cancellation should complete immediately when already cancelled");
    }

    #[tokio::test]
    async fn test_multiple_concurrent_waiters() {
        let token = CancellationToken::default();
        let mut handles = Vec::new();
        for _ in 0..10 {
            let t = token.clone();
            handles.push(tokio::spawn(async move {
                t.wait_for_cancellation().await;
            }));
        }

        tokio::time::sleep(Duration::from_millis(10)).await;
        token.cancel();

        for h in handles {
            tokio::time::timeout(Duration::from_secs(1), h)
                .await
                .expect("all waiters must complete without timeout")
                .expect("task must join cleanly");
        }
    }

    #[tokio::test]
    async fn test_concurrent_cancellation_and_wait() {
        let token = CancellationToken::default();
        let mut handles = Vec::new();

        for _ in 0..5 {
            let t = token.clone();
            handles.push(tokio::spawn(async move {
                t.wait_for_cancellation().await;
            }));
        }

        let mut cancel_handles = Vec::new();
        for _ in 0..5 {
            let t = token.clone();
            cancel_handles.push(tokio::spawn(async move {
                t.cancel();
            }));
        }

        for h in cancel_handles {
            h.await.unwrap();
        }
        for h in handles {
            tokio::time::timeout(Duration::from_secs(1), h)
                .await
                .expect("waiter must complete without hanging")
                .unwrap();
        }
        assert!(token.cancelled());
    }

    #[tokio::test]
    async fn test_poll_until_cancelled_wakes_immediately_on_notify() {
        use std::sync::atomic::AtomicUsize;

        struct CountingPlane {
            polls: Arc<AtomicUsize>,
            first_poll_done: Arc<tokio::sync::Notify>,
            second_poll_done: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl ControlPlane for CountingPlane {
            async fn poll(&self) -> Result<crate::model::Inbox, ControlError> {
                let n = self.polls.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 1 {
                    self.first_poll_done.notify_one();
                } else if n == 2 {
                    self.second_poll_done.notify_one();
                }
                Ok(crate::model::Inbox {
                    jobs: vec![],
                    messages: vec![],
                })
            }

            async fn acknowledge(
                &self,
                _request: AckRequest,
            ) -> Result<crate::model::AckResponse, ControlError> {
                Ok(crate::model::AckResponse {
                    jobs_acked: 0,
                    messages_acked: 0,
                })
            }

            async fn send_message(
                &self,
                request: RunnerMessageRequest,
            ) -> Result<RunnerMessageResponse, ControlError> {
                Ok(RunnerMessageResponse {
                    id: "msg-1".to_string(),
                    client_message_id: request.client_message_id,
                    created: true,
                })
            }
        }

        let polls = Arc::new(AtomicUsize::new(0));
        let first_poll_done = Arc::new(tokio::sync::Notify::new());
        let second_poll_done = Arc::new(tokio::sync::Notify::new());
        let plane: Arc<dyn ControlPlane> = Arc::new(CountingPlane {
            polls: polls.clone(),
            first_poll_done: first_poll_done.clone(),
            second_poll_done: second_poll_done.clone(),
        });

        let cancel = CancellationToken::default();
        let wakeup = Arc::new(tokio::sync::Notify::new());
        let ws_connected = Arc::new(AtomicBool::new(true));

        let handle = tokio::spawn(poll_until_cancelled_with_wakeup(
            plane,
            cancel.clone(),
            Some(wakeup.clone()),
            Some(ws_connected),
        ));

        tokio::time::timeout(Duration::from_secs(1), first_poll_done.notified())
            .await
            .expect("first poll should run immediately");
        let started = std::time::Instant::now();
        wakeup.notify_one();
        tokio::time::timeout(Duration::from_secs(1), second_poll_done.notified())
            .await
            .expect("second poll should wake up immediately");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(40),
            "expected immediate wakeup (<40ms), got {:?}",
            elapsed
        );

        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(1), handle)
            .await
            .expect("poll loop should exit cleanly")
            .unwrap();
    }
}
