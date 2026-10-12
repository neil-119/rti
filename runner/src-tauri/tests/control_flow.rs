use std::sync::Arc;

use async_trait::async_trait;
use rti_runner::control::{poll_once, post_metadata};
use rti_runner::gateway::{ControlError, ControlPlane};
use rti_runner::model::{
    AckRequest, AckResponse, Inbox, Job, RunnerMessageRequest, RunnerMessageResponse,
};

struct RecordingPlane {
    events: std::sync::Mutex<Vec<&'static str>>,
}

#[async_trait]
impl ControlPlane for RecordingPlane {
    async fn poll(&self) -> Result<Inbox, ControlError> {
        self.events.lock().unwrap().push("poll");
        Ok(Inbox {
            jobs: vec![Job {
                id: "job-1".into(),
                job_type: "take.ingest".into(),
                payload: serde_json::json!({"take_id": "take-1"}),
            }],
            messages: vec![],
        })
    }

    async fn acknowledge(&self, request: AckRequest) -> Result<AckResponse, ControlError> {
        self.events.lock().unwrap().push("ack");
        Ok(AckResponse {
            jobs_acked: request.job_ids.len(),
            messages_acked: request.message_ids.len(),
        })
    }

    async fn send_message(
        &self,
        request: RunnerMessageRequest,
    ) -> Result<RunnerMessageResponse, ControlError> {
        self.events.lock().unwrap().push("message");
        Ok(RunnerMessageResponse {
            id: "server-message-1".into(),
            client_message_id: request.client_message_id,
            created: true,
        })
    }
}

#[tokio::test]
async fn runner_polls_acknowledges_receipt_then_posts_independent_metadata() {
    let plane = Arc::new(RecordingPlane {
        events: std::sync::Mutex::new(Vec::new()),
    });
    let received = poll_once(&*plane).await.unwrap();
    assert_eq!(received.jobs_received, 1);
    assert_eq!(received.messages_received, 0);

    let response = post_metadata(
        &*plane,
        RunnerMessageRequest {
            client_message_id: "runner-received-1".into(),
            kind: "runner.job.received".into(),
            payload: serde_json::json!({"job_id": "job-1", "state": "received"}),
        },
    )
    .await
    .unwrap();
    assert!(response.created);
    assert_eq!(
        plane.events.lock().unwrap().as_slice(),
        ["poll", "ack", "message"]
    );
}

#[tokio::test]
async fn poll_rejects_data_plane_metadata() {
    struct BadPlane {}
    #[async_trait]
    impl ControlPlane for BadPlane {
        async fn poll(&self) -> Result<Inbox, ControlError> {
            Ok(Inbox {
                jobs: vec![Job {
                    id: "job-bad".into(),
                    job_type: "take.ingest".into(),
                    payload: serde_json::json!({"asset": {"bytes": [1, 2]}}),
                }],
                messages: vec![],
            })
        }
        async fn acknowledge(&self, _request: AckRequest) -> Result<AckResponse, ControlError> {
            Ok(AckResponse {
                jobs_acked: 1,
                messages_acked: 0,
            })
        }
        async fn send_message(
            &self,
            _request: RunnerMessageRequest,
        ) -> Result<RunnerMessageResponse, ControlError> {
            unimplemented!()
        }
    }

    let plane = Arc::new(BadPlane {});
    let result = poll_once(&*plane).await;
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        ControlError::InvalidMetadata(_)
    ));
}

#[tokio::test]
async fn poll_until_cancelled_stops_on_cancel() {
    use rti_runner::control::{poll_until_cancelled, CancellationToken};

    struct InfinitePlane {}
    #[async_trait]
    impl ControlPlane for InfinitePlane {
        async fn poll(&self) -> Result<Inbox, ControlError> {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            Ok(Inbox::default())
        }
        async fn acknowledge(&self, _r: AckRequest) -> Result<AckResponse, ControlError> {
            Ok(AckResponse {
                jobs_acked: 0,
                messages_acked: 0,
            })
        }
        async fn send_message(
            &self,
            _r: RunnerMessageRequest,
        ) -> Result<RunnerMessageResponse, ControlError> {
            unimplemented!()
        }
    }

    let plane = Arc::new(InfinitePlane {});
    let token = CancellationToken::default();
    let token_clone = token.clone();

    let handle = tokio::spawn(async move { poll_until_cancelled(plane, token_clone).await });

    // Allow it to start
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    token.cancel();

    let result = handle.await.unwrap();
    assert!(result.is_ok());
    assert_eq!(result.unwrap().jobs_received, 0);
}

#[tokio::test]
async fn poll_until_cancelled_stops_on_unauthenticated() {
    use rti_runner::control::{poll_until_cancelled, CancellationToken};

    struct UnauthPlane {}
    #[async_trait]
    impl ControlPlane for UnauthPlane {
        async fn poll(&self) -> Result<Inbox, ControlError> {
            Err(ControlError::Unauthenticated)
        }
        async fn acknowledge(&self, _r: AckRequest) -> Result<AckResponse, ControlError> {
            unimplemented!()
        }
        async fn send_message(
            &self,
            _r: RunnerMessageRequest,
        ) -> Result<RunnerMessageResponse, ControlError> {
            unimplemented!()
        }
    }

    let plane = Arc::new(UnauthPlane {});
    let token = CancellationToken::default();

    let result = poll_until_cancelled(plane, token).await;
    assert!(matches!(result, Err(ControlError::Unauthenticated)));
}

#[tokio::test]
async fn poll_until_cancelled_backs_off_on_transient_errors() {
    use rti_runner::control::{poll_until_cancelled, CancellationToken};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TransientErrorPlane {
        attempts: AtomicUsize,
    }
    #[async_trait]
    impl ControlPlane for TransientErrorPlane {
        async fn poll(&self) -> Result<Inbox, ControlError> {
            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            if attempt < 2 {
                Err(ControlError::Request)
            } else {
                Ok(Inbox {
                    jobs: vec![Job {
                        id: "job-2".into(),
                        job_type: "take.ingest".into(),
                        payload: serde_json::json!({"take_id": "t"}),
                    }],
                    messages: vec![],
                })
            }
        }
        async fn acknowledge(&self, _r: AckRequest) -> Result<AckResponse, ControlError> {
            Ok(AckResponse {
                jobs_acked: 1,
                messages_acked: 0,
            })
        }
        async fn send_message(
            &self,
            _r: RunnerMessageRequest,
        ) -> Result<RunnerMessageResponse, ControlError> {
            unimplemented!()
        }
    }

    let plane = Arc::new(TransientErrorPlane {
        attempts: AtomicUsize::new(0),
    });
    let token = CancellationToken::default();
    let token_clone = token.clone();

    let handle = tokio::spawn(async move { poll_until_cancelled(plane, token_clone).await });

    // First two polls will fail and backoff (50ms + 100ms + jitters), third will succeed.
    // Allow adequate time for Windows timer scheduling before cancelling.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    token.cancel();

    let result = handle.await.unwrap();
    assert!(result.is_ok());
    let outcome = result.unwrap();
    assert!(outcome.jobs_received >= 1);
}
