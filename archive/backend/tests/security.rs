use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use chrono::{Duration, Utc};
use tower::ServiceExt;

use rti_backend::api::router;
use rti_backend::auth::make_verifier;
use rti_backend::config::Config;
use rti_backend::error::ApiError;
use rti_backend::models::*;
use rti_backend::repo::memory::InMemoryRepository;
use rti_backend::repo::Repository;
use rti_backend::runner;
use rti_backend::signal::{build_message, validate_control_payload, MAX_PAYLOAD_BYTES};
use rti_backend::state::AppState;

async fn test_state(config: Config) -> AppState {
    let repo: Arc<dyn Repository> = Arc::new(InMemoryRepository::new());

    // Seed the database with tenants and memberships for tests
    use rti_backend::models::{Role, Tenant, TenantMembership};
    let now = chrono::Utc::now();

    let t_a = Tenant {
        id: "tenant-A".to_string(),
        name: "A".to_string(),
        created_at: now,
        updated_at: now,
    };
    let t_b = Tenant {
        id: "tenant-B".to_string(),
        name: "B".to_string(),
        created_at: now,
        updated_at: now,
    };
    let _ = repo.create_tenant(&t_a).await;
    let _ = repo.create_tenant(&t_b).await;

    let m_a = TenantMembership {
        id: uuid::Uuid::new_v4().to_string(),
        tenant_id: "tenant-A".to_string(),
        firebase_uid: "test-user".to_string(),
        role: Role::Owner,
        created_at: now,
        updated_at: now,
    };
    let m_b = TenantMembership {
        id: uuid::Uuid::new_v4().to_string(),
        tenant_id: "tenant-B".to_string(),
        firebase_uid: "test-user".to_string(),
        role: Role::Owner,
        created_at: now,
        updated_at: now,
    };
    let _ = repo.create_membership(&m_a).await;
    let _ = repo.create_membership(&m_b).await;
    let _ = repo
        .create_membership(&TenantMembership {
            id: uuid::Uuid::new_v4().to_string(),
            tenant_id: "tenant-A".to_string(),
            firebase_uid: "other-user".to_string(),
            role: Role::Member,
            created_at: now,
            updated_at: now,
        })
        .await;

    let auth = make_verifier(&config).await.unwrap();
    AppState::new(repo, auth, config)
}

fn auth_bearer(tenant: &str) -> String {
    format!("Bearer {tenant}:test-user")
}

async fn queue_take_job(
    repo: &InMemoryRepository,
    config: &Config,
    tenant: &str,
    runner_id: &str,
    idem: Option<&str>,
) -> (String, JobStatus) {
    runner::queue_take_job(
        repo,
        config,
        runner::TakeJobParams {
            tenant_id: tenant,
            owner_uid: "test-user",
            scene_id: "scene-1",
            take_id: "take-1",
            take_number: 1,
            runner_id,
            idempotency_key: idem,
            model_id: None,
            prompt: None,
            duration: None,
            res: None,
            quality: None,
            quant: None,
            first_frame: None,
            references: None,
            continuation: None,
            audio: None,
            audio_duration: None,
            enable_video: None,
            enable_speech: None,
            video_ambient_audio: None,
            speech_prompt: None,
            voice_id: None,
            voice_description: None,
            reference_audio: None,
            lip_sync: None,
            speed: None,
        },
    )
    .await
    .unwrap()
}

async fn request(
    app: axum::Router,
    method: Method,
    uri: &str,
    token: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    builder = builder.header(header::AUTHORIZATION, token);
    if let Some(rest) = token.strip_prefix("Bearer ") {
        if let Some(tenant) = rest.split(':').next() {
            builder = builder.header("X-RTI-Tenant-Id", tenant);
        }
    }
    let req = match body {
        Some(v) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    use http_body_util::BodyExt;
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, bytes)
}

#[tokio::test]
async fn tenant_isolation_and_cross_tenant_parent_rejection() {
    let app = router(test_state(Config::test()).await);

    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/teams",
        &auth_bearer("tenant-A"),
        Some(serde_json::json!({"name": "Alpha"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let team: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let team_id = team["id"].as_str().unwrap().to_string();

    // Tenant B cannot read tenant A's team.
    let (status, _) = request(
        app.clone(),
        Method::GET,
        &format!("/teams/{team_id}"),
        &auth_bearer("tenant-B"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Tenant B cannot list tenant A's team.
    let (status, body) = request(
        app.clone(),
        Method::GET,
        "/teams",
        &auth_bearer("tenant-B"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let list: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    assert!(list.is_empty());

    // Cross-tenant parent rejection: tenant B cannot create a project under the
    // team that belongs to tenant A.
    let (status, _) = request(
        app,
        Method::POST,
        "/projects",
        &auth_bearer("tenant-B"),
        Some(serde_json::json!({"team_id": team_id, "name": "intruder"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn registry_requires_auth() {
    let app = router(test_state(Config::test()).await);
    let (status, _) = request(
        app,
        Method::POST,
        "/teams",
        "",
        Some(serde_json::json!({"name": "anon"})),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn idempotent_queue_and_cross_runner_denial() {
    let repo = InMemoryRepository::new();
    let runner_a = Runner::new("tenant-A", "test-user", RunnerRegister { inventory: None, name: "a".into() });
    let runner_b = Runner::new("tenant-A", "test-user", RunnerRegister { inventory: None, name: "b".into() });
    repo.upsert_runner(&runner_a).await.unwrap();
    repo.upsert_runner(&runner_b).await.unwrap();

    let config = Config::test();
    let (job_id, _) =
        queue_take_job(&repo, &config, "tenant-A", &runner_a.id, Some("idem-key-1")).await;

    // Idempotent: replaying the same idempotency key returns the same job and
    // does not create a duplicate.
    let (job_id_2, _) =
        queue_take_job(&repo, &config, "tenant-A", &runner_a.id, Some("idem-key-1")).await;
    assert_eq!(job_id, job_id_2);
    assert_eq!(repo.list_jobs("tenant-A", None).await.unwrap().len(), 1);

    // Runner B must be denied ack of runner A's job.
    let denied = runner::ack_items(
        &repo,
        "tenant-A",
        &runner_b.id,
        std::slice::from_ref(&job_id),
        &[],
    )
    .await;
    assert!(denied.is_err());

    // Runner B cannot claim runner A's job; runner A can.
    assert!(repo
        .claim_next_job("tenant-A", &runner_b.id)
        .await
        .unwrap()
        .is_none());
    assert!(repo
        .claim_next_job("tenant-A", &runner_a.id)
        .await
        .unwrap()
        .is_some());
}

#[tokio::test]
async fn target_runner_is_bound_to_the_authenticated_identity() {
    let repo = InMemoryRepository::new();
    let runner = Runner::new(
        "tenant-A",
        "runner-owner",
        RunnerRegister {
            name: "private".into(),
            inventory: None,
        },
    );
    repo.upsert_runner(&runner).await.unwrap();

    assert_eq!(
        runner::resolve_target_runner(&repo, "tenant-A", "runner-owner")
            .await
            .unwrap(),
        runner.id
    );
    assert!(
        runner::resolve_target_runner(&repo, "tenant-A", "other-user")
            .await
            .is_err()
    );
}

#[tokio::test]
async fn receipt_retry_and_ack() {
    let repo = InMemoryRepository::new();
    let runner = Runner::new("tenant-A", "test-user", RunnerRegister { inventory: None, name: "a".into() });
    repo.upsert_runner(&runner).await.unwrap();
    let config = Config::test();

    let msg = OutboundMessage::new(
        "tenant-A",
        &runner.id,
        "task",
        serde_json::json!({"n": 1}),
        config.receipt_max_attempts,
    );
    repo.create_outbound(&msg).await.unwrap();

    let claimed = runner::claim_due_messages(&repo, "tenant-A", &runner.id)
        .await
        .unwrap();
    assert_eq!(claimed.len(), 1);
    assert_eq!(claimed[0].status, ReceiptStatus::InFlight);

    let res = runner::ack_items(&repo, "tenant-A", &runner.id, &[], &[claimed[0].id.clone()])
        .await
        .unwrap();
    assert_eq!(res.messages_acked, 1);
    let stored = repo
        .get_outbound("tenant-A", &claimed[0].id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.status, ReceiptStatus::Acked);
}

#[tokio::test]
async fn ack_marks_job_received_not_completed() {
    let repo = InMemoryRepository::new();
    let runner = Runner::new(
        "tenant-A",
        "test-user",
        RunnerRegister {
            name: "runner".into(),
            inventory: None,
        },
    );
    repo.upsert_runner(&runner).await.unwrap();
    let config = Config::test();
    let mut take = Take::new(
        "tenant-A",
        &TakeCreate {
            scene_id: "scene-1".into(),
            take_number: 1,
            idempotency_key: Some("receive-only".into()),
            priority: None,
            model_id: None,
            prompt: None,
            duration: None,
            res: None,
            quality: None,
            quant: None,
            first_frame: None,
            references: None,
            continuation: None,
            audio: None,
            audio_duration: None,
            enable_video: None,
            enable_speech: None,
            video_ambient_audio: None,
            speech_prompt: None,
            voice_id: None,
            voice_description: None,
            reference_audio: None,
            lip_sync: None,
            speed: None,
            progress: None,
            step: None,
            total_steps: None,
            chunk: None,
            total_chunks: None,
            stage: None,
            character_id: None,
            character_asset_ids: None,
        },
    );
    take.id = "take-1".into();
    repo.create_take(&take).await.unwrap();
    let (job_id, _) =
        queue_take_job(&repo, &config, "tenant-A", &runner.id, Some("receive-only")).await;

    assert!(repo
        .claim_next_job("tenant-A", &runner.id)
        .await
        .unwrap()
        .is_some());
    runner::ack_items(
        &repo,
        "tenant-A",
        &runner.id,
        std::slice::from_ref(&job_id),
        &[],
    )
    .await
    .unwrap();

    let stored = repo.get_job("tenant-A", &job_id).await.unwrap().unwrap();
    assert_eq!(stored.status, JobStatus::Received);
    assert_ne!(stored.status, JobStatus::Completed);
    assert_eq!(
        repo.get_take("tenant-A", "take-1")
            .await
            .unwrap()
            .unwrap()
            .job_status,
        Some(JobStatus::Received)
    );

    // A retry after a lost HTTP response is safe: receipt remains received.
    runner::ack_items(
        &repo,
        "tenant-A",
        &runner.id,
        std::slice::from_ref(&job_id),
        &[],
    )
    .await
    .unwrap();
    assert_eq!(
        repo.get_job("tenant-A", &job_id)
            .await
            .unwrap()
            .unwrap()
            .status,
        JobStatus::Received
    );
}

#[tokio::test]
async fn runner_messages_are_tenant_scoped_idempotent_and_metadata_only() {
    let app = router(test_state(Config::test()).await);
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/runners/register",
        &auth_bearer("tenant-A"),
        Some(serde_json::json!({"name": "runner-a"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let runner_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["runner"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let payload = serde_json::json!({"job_id": "job-1", "state": "received"});
    let request_body = serde_json::json!({
        "client_message_id": "receipt-1",
        "kind": "runner.job.received",
        "payload": payload,
    });
    let (status, body) = request(
        app.clone(),
        Method::POST,
        &format!("/runners/{runner_id}/messages"),
        &auth_bearer("tenant-A"),
        Some(request_body.clone()),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let first: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(first["client_message_id"], "receipt-1");
    assert_eq!(first["created"], true);

    let (status, body) = request(
        app.clone(),
        Method::POST,
        &format!("/runners/{runner_id}/messages"),
        &auth_bearer("tenant-A"),
        Some(request_body),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let replay: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(replay["id"], first["id"]);
    assert_eq!(replay["created"], false);

    // A runner id is tenant-bound; a different tenant cannot post to it.
    let (status, _) = request(
        app.clone(),
        Method::POST,
        &format!("/runners/{runner_id}/messages"),
        &auth_bearer("tenant-B"),
        Some(serde_json::json!({
            "client_message_id": "other-tenant",
            "kind": "runner.job.received",
            "payload": {"state": "received"},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    for payload in [
        serde_json::json!({"asset": {"bytes": [1, 2, 3]}}),
        serde_json::json!({"state": "x".repeat(64 * 1024 + 1)}),
    ] {
        let (status, _) = request(
            app.clone(),
            Method::POST,
            &format!("/runners/{runner_id}/messages"),
            &auth_bearer("tenant-A"),
            Some(serde_json::json!({
                "client_message_id": "rejectable",
                "kind": "runner.metadata",
                "payload": payload,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn runner_routes_are_scoped_to_the_registering_identity() {
    let app = router(test_state(Config::test()).await);
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/runners/register",
        &auth_bearer("tenant-A"),
        Some(serde_json::json!({"name": "private-runner"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let runner_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["runner"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let other = "Bearer tenant-A:other-user";

    let (status, body) = request(app.clone(), Method::GET, "/runners", other, None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(serde_json::from_slice::<Vec<serde_json::Value>>(&body)
        .unwrap()
        .is_empty());

    let (status, _) = request(
        app.clone(),
        Method::GET,
        &format!("/runners/{runner_id}/inbox?timeout_ms=0"),
        other,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _) = request(
        app,
        Method::POST,
        "/signal/messages",
        other,
        Some(serde_json::json!({
            "room_id": "room-1",
            "kind": "offer",
            "from_peer": runner_id,
            "to_peer": "other-user",
            "metadata": {"sdp": "short-control-value"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[test]
fn rejects_asset_like_and_oversized_payloads() {
    // Asset-like metadata key on the signaling route.
    let dto = SignalCreate {
        room_id: "room-1".into(),
        kind: "offer".into(),
        from_peer: "a".into(),
        to_peer: None,
        metadata: serde_json::json!({"asset": {"bytes": [1, 2, 3]}}),
    };
    assert!(build_message("tenant-A", dto).is_err());

    // Oversized control-plane payload.
    let big = serde_json::json!({"data": "x".repeat(MAX_PAYLOAD_BYTES + 1)});
    assert!(validate_control_payload(&big, MAX_PAYLOAD_BYTES).is_err());
}

fn json_id(body: &[u8]) -> String {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
    v["id"].as_str().unwrap().to_string()
}

#[test]
fn rejects_base64_and_long_scalar_bypass() {
    // Base64-looking value smuggled under an innocuous key.
    let b64 = "A".repeat(64);
    assert!(
        validate_control_payload(&serde_json::json!({"note": b64}), MAX_PAYLOAD_BYTES).is_err()
    );

    // Long scalar under a non-forbidden key exceeds the scalar cap.
    let long = "x".repeat((16 * 1024) + 1);
    assert!(
        validate_control_payload(&serde_json::json!({"description": long}), MAX_PAYLOAD_BYTES)
            .is_err()
    );
}

#[tokio::test]
async fn wildcard_job_binds_owner_and_cross_runner_denied() {
    let repo = InMemoryRepository::new();
    let runner1 = Runner::new(
        "tenant-A",
        "test-user",
        RunnerRegister { inventory: None, name: "r1".into() },
    );
    let runner2 = Runner::new(
        "tenant-A",
        "test-user",
        RunnerRegister { inventory: None, name: "r2".into() },
    );
    repo.upsert_runner(&runner1).await.unwrap();
    repo.upsert_runner(&runner2).await.unwrap();
    let config = Config::test();

    // Queue a wildcard job (no active runner was selected).
    let (job_id, _) = queue_take_job(&repo, &config, "tenant-A", "*", Some("wc-key")).await;

    // First runner claims the wildcard job; stored job becomes bound to runner1.
    let claimed = repo
        .claim_next_job("tenant-A", &runner1.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.runner_id, runner1.id);
    let stored = repo.get_job("tenant-A", &job_id).await.unwrap().unwrap();
    assert_eq!(stored.runner_id, runner1.id);

    // Second runner cannot claim or ack the bound job.
    assert!(repo
        .claim_next_job("tenant-A", &runner2.id)
        .await
        .unwrap()
        .is_none());
    assert!(runner::ack_items(
        &repo,
        "tenant-A",
        &runner2.id,
        std::slice::from_ref(&job_id),
        &[]
    )
    .await
    .is_err());

    // Owning runner can ack its claimed job.
    runner::ack_items(
        &repo,
        "tenant-A",
        &runner1.id,
        std::slice::from_ref(&job_id),
        &[],
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn retry_no_immediate_reclaim_and_final_failure() {
    let repo = InMemoryRepository::new();
    let runner = Runner::new("tenant-A", "test-user", RunnerRegister { inventory: None, name: "a".into() });
    repo.upsert_runner(&runner).await.unwrap();
    let config = Config::test();

    let base = Utc::now();
    let mut msg = OutboundMessage::new(
        "tenant-A",
        &runner.id,
        "task",
        serde_json::json!({"n": 1}),
        config.receipt_max_attempts,
    );
    msg.next_attempt_at = base;
    repo.create_outbound(&msg).await.unwrap();

    // First delivery at base.
    let d1 = repo
        .due_outbound_for_retry("tenant-A", &runner.id, base)
        .await
        .unwrap();
    assert_eq!(d1.len(), 1);
    assert_eq!(d1[0].attempts, 1);
    assert_eq!(d1[0].status, ReceiptStatus::InFlight);

    // No immediate second claim at the same time (backoff advances due time).
    let d1b = repo
        .due_outbound_for_retry("tenant-A", &runner.id, base)
        .await
        .unwrap();
    assert!(d1b.is_empty());

    let t2 = base + Duration::milliseconds(250);
    let d2 = repo
        .due_outbound_for_retry("tenant-A", &runner.id, t2)
        .await
        .unwrap();
    assert_eq!(d2.len(), 1);
    assert_eq!(d2[0].attempts, 2);

    let t3 = base + Duration::milliseconds(500);
    let d3 = repo
        .due_outbound_for_retry("tenant-A", &runner.id, t3)
        .await
        .unwrap();
    assert_eq!(d3.len(), 1);
    assert_eq!(d3[0].attempts, 3);
    assert_eq!(d3[0].status, ReceiptStatus::InFlight);

    // No further delivery after exhaustion; final expiry marks Failed and returns empty.
    let t4 = base + Duration::milliseconds(1000);
    let d4 = repo
        .due_outbound_for_retry("tenant-A", &runner.id, t4)
        .await
        .unwrap();
    assert!(d4.is_empty());
    let stored = repo
        .get_outbound("tenant-A", &msg.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.status, ReceiptStatus::Failed);

    // claim_due_messages never surfaces Failed records.
    let claimed = runner::claim_due_messages(&repo, "tenant-A", &runner.id)
        .await
        .unwrap();
    assert!(claimed.iter().all(|m| m.status != ReceiptStatus::Failed));
}

#[tokio::test]
async fn take_create_is_idempotent_by_key() {
    let app = router(test_state(Config::test()).await);
    let tok = auth_bearer("tenant-A");

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/teams",
        &tok,
        Some(serde_json::json!({"name": "t"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let team_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/projects",
        &tok,
        Some(serde_json::json!({"team_id": team_id, "name": "p"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let project_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/seasons",
        &tok,
        Some(serde_json::json!({"project_id": project_id, "number": 1, "name": "s"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let season_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/episodes",
        &tok,
        Some(serde_json::json!({"season_id": season_id, "number": 1, "name": "e"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let episode_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/scenes",
        &tok,
        Some(serde_json::json!({"episode_id": episode_id, "number": 1, "name": "sc"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let scene_id = json_id(&b);

    let (s, _) = request(
        app.clone(),
        Method::POST,
        "/runners/register",
        &tok,
        Some(serde_json::json!({"name": "take-runner"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);

    let take = serde_json::json!({"scene_id": scene_id, "take_number": 1, "idempotency_key": "take-key-1"});

    let (s1, b1) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(take.clone()),
    )
    .await;
    assert_eq!(s1, StatusCode::CREATED);
    let take_id1 = json_id(&b1);

    // Exact replay returns the existing take (200); no new take or job.
    let (s2, b2) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(take.clone()),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(json_id(&b2), take_id1);

    let (s3, b3) = request(
        app.clone(),
        Method::GET,
        &format!("/takes?scene_id={scene_id}"),
        &tok,
        None,
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
    let list: Vec<serde_json::Value> = serde_json::from_slice(&b3).unwrap();
    assert_eq!(list.len(), 1);

    // Same key with materially different payload is rejected.
    let (s4, _) = request(
        app,
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 99, "idempotency_key": "take-key-1"})),
    )
    .await;
    assert_eq!(s4, StatusCode::CONFLICT);
}

#[tokio::test]
async fn take_create_speed_bounds_validation() {
    let app = router(test_state(Config::test()).await);
    let tok = auth_bearer("tenant-A");

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/teams",
        &tok,
        Some(serde_json::json!({"name": "t-speed"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let team_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/projects",
        &tok,
        Some(serde_json::json!({"team_id": team_id, "name": "p-speed"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let project_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/seasons",
        &tok,
        Some(serde_json::json!({"project_id": project_id, "number": 1, "name": "s-speed"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let season_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/episodes",
        &tok,
        Some(serde_json::json!({"season_id": season_id, "number": 1, "name": "e-speed"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let episode_id = json_id(&b);

    let (s, b) = request(
        app.clone(),
        Method::POST,
        "/scenes",
        &tok,
        Some(serde_json::json!({"episode_id": episode_id, "number": 1, "name": "sc-speed"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let scene_id = json_id(&b);

    let (s, _) = request(
        app.clone(),
        Method::POST,
        "/runners/register",
        &tok,
        Some(serde_json::json!({"name": "speed-runner"})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);

    // Negative speed rejected
    let (s_neg, _) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 1, "speed": -1.5})),
    )
    .await;
    assert_eq!(s_neg, StatusCode::BAD_REQUEST);

    // Zero speed rejected
    let (s_zero, _) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 2, "speed": 0.0})),
    )
    .await;
    assert_eq!(s_zero, StatusCode::BAD_REQUEST);

    // Speed below 0.25 rejected
    let (s_low, _) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 3, "speed": 0.1})),
    )
    .await;
    assert_eq!(s_low, StatusCode::BAD_REQUEST);

    // Excessive speed (> 3.0) rejected
    let (s_high, _) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 4, "speed": 5.0})),
    )
    .await;
    assert_eq!(s_high, StatusCode::BAD_REQUEST);

    // Valid speed within bounds accepted (201 Created)
    let (s_ok, b_ok) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &tok,
        Some(serde_json::json!({"scene_id": scene_id, "take_number": 5, "speed": 1.15})),
    )
    .await;
    assert_eq!(s_ok, StatusCode::CREATED);
    let take_val: serde_json::Value = serde_json::from_slice(&b_ok).unwrap();
    assert_eq!(take_val["speed"], 1.15);
}

#[tokio::test]
async fn default_cors_denied() {
    let app = router(test_state(Config::test()).await);
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/healthz")
                .header("Origin", "https://evil.example")
                .header("Access-Control-Request-Method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.headers().get("access-control-allow-origin"), None);
}

#[tokio::test]
async fn explicit_cors_allowlist_applies() {
    let mut config = Config::test();
    config.cors_allow_origins = vec!["https://app.example".to_string()];
    let app = router(test_state(config).await);
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/healthz")
                .header("Origin", "https://app.example")
                .header("Access-Control-Request-Method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://app.example")
    );
}

#[tokio::test]
async fn adaptive_job_pool_claims_warm_first_and_fenced_leases() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";

    let mut r1 = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    r1.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    r1.inventory.push(RunnerModelInventory {
        model_id: "flux.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });

    let mut r2 = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r2".into() });
    r2.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });

    repo.upsert_runner(&r1).await.unwrap();
    repo.upsert_runner(&r2).await.unwrap();

    let job_wan = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({"prompt": "sunset"}),
        Some("idem-wan".into()),
        3,
    );
    let job_flux = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "flux.1",
        "image.generate",
        serde_json::json!({"prompt": "cat"}),
        Some("idem-flux".into()),
        3,
    );
    repo.create_job(&job_wan).await.unwrap();
    repo.create_job(&job_flux).await.unwrap();

    // 1. Legacy claim_next_job must NOT claim adaptive jobs
    assert!(repo.claim_next_job(tenant_id, &r1.id).await.unwrap().is_none());

    // 2. r1 claims with warm_model_id = "flux.1": should pick flux.1 first over wan.2.1
    let claimed_r1 = repo
        .claim_adaptive_job(
            tenant_id,
            &r1.id,
            owner_uid,
            &["wan-2.1".to_string(), "flux.1".to_string()],
            Some("flux.1"),
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .expect("r1 should claim warm job");

    assert_eq!(claimed_r1.model_id.as_deref(), Some("flux.1"));
    assert_eq!(claimed_r1.runner_id, r1.id);
    assert_eq!(claimed_r1.status, JobStatus::InProgress);
    assert_eq!(claimed_r1.fence_token, 1);
    let lease_id_1 = claimed_r1.lease_id.clone().unwrap();

    // 3. r2 claims remaining job (wan-2.1)
    let claimed_r2 = repo
        .claim_adaptive_job(
            tenant_id,
            &r2.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .expect("r2 should claim wan job");

    assert_eq!(claimed_r2.model_id.as_deref(), Some("wan-2.1"));
    assert_eq!(claimed_r2.runner_id, r2.id);

    // 4. Stale/wrong fence token renewal is rejected
    assert!(repo
        .renew_job_lease(tenant_id, &r1.id, &claimed_r1.id, &lease_id_1, 999, chrono::Duration::seconds(60))
        .await
        .unwrap()
        .is_none());

    // 5. Valid renewal succeeds
    let renewed = repo
        .renew_job_lease(tenant_id, &r1.id, &claimed_r1.id, &lease_id_1, 1, chrono::Duration::seconds(60))
        .await
        .unwrap()
        .expect("renewal should succeed");
    assert!(renewed.lease_expires_at.unwrap() > claimed_r1.lease_expires_at.unwrap());

    // 6. Finish job with success
    let finished = repo
        .finish_job(tenant_id, &r1.id, &claimed_r1.id, &lease_id_1, 1, true, None)
        .await
        .unwrap();
    assert!(finished);

    let stored = repo.get_job(tenant_id, &claimed_r1.id).await.unwrap().unwrap();
    assert_eq!(stored.status, JobStatus::Completed);
    assert!(stored.lease_id.is_none());

    // 7. Stale finish replay fails
    let stale_finish = repo
        .finish_job(tenant_id, &r1.id, &claimed_r1.id, &lease_id_1, 1, true, None)
        .await
        .unwrap();
    assert!(!stale_finish);
}

#[tokio::test]
async fn adaptive_job_tenant_and_owner_isolation() {
    let repo = InMemoryRepository::new();
    let job = Job::new_adaptive(
        "tenant-A",
        "user-owner",
        "model-x",
        "test.job",
        serde_json::json!({}),
        Some("idem-sec".into()),
        3,
    );
    repo.create_job(&job).await.unwrap();

    let mut runner_intruder = Runner::new("tenant-A", "user-intruder", RunnerRegister { inventory: None, name: "intruder".into() });
    runner_intruder.inventory.push(RunnerModelInventory {
        model_id: "model-x".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner_intruder).await.unwrap();

    // Intruder in same tenant cannot claim other user's adaptive job
    let claim_intruder = repo
        .claim_adaptive_job(
            "tenant-A",
            &runner_intruder.id,
            "user-intruder",
            &["model-x".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_intruder.is_none(), "Intruder runner must not claim other user's job");

    // Different tenant cannot claim either
    let claim_other_tenant = repo
        .claim_adaptive_job(
            "tenant-B",
            &runner_intruder.id,
            "user-owner",
            &["model-x".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_other_tenant.is_none(), "Cross tenant claim must fail closed");

    // Idempotency lookup by owner is isolated
    assert!(repo.find_job_by_owner_idempotency_key("tenant-A", "user-intruder", "idem-sec").await.unwrap().is_none());
    assert!(repo.find_job_by_owner_idempotency_key("tenant-A", "user-owner", "idem-sec").await.unwrap().is_some());
}

#[tokio::test]
async fn adaptive_job_lease_expiration_and_recovery() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";
    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    runner.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    let job = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({}),
        None,
        2, // max attempts = 2
    );
    repo.create_job(&job).await.unwrap();

    // Claim with a short lease (1 second)
    let claimed = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(1),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.attempts, 1);

    // Simulate time passing: sweep 5 seconds in future
    let future_time = Utc::now() + chrono::Duration::seconds(5);
    let expired_count = repo.expire_job_leases(tenant_id, future_time).await.unwrap();
    assert_eq!(expired_count, 1);

    // Job should be back to Queued with runner_id = "*"
    let recovered = repo.get_job(tenant_id, &job.id).await.unwrap().unwrap();
    assert_eq!(recovered.status, JobStatus::Queued);
    assert_eq!(recovered.runner_id, "*");

    // Second claim advances attempts to 2 (max_attempts)
    let claimed_2 = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(1),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed_2.attempts, 2);

    // Expire again: since attempts >= max_attempts, job should fail permanently
    let future_time_2 = future_time + chrono::Duration::seconds(5);
    let expired_count_2 = repo.expire_job_leases(tenant_id, future_time_2).await.unwrap();
    assert_eq!(expired_count_2, 1);

    let failed = repo.get_job(tenant_id, &job.id).await.unwrap().unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
}

#[tokio::test]
async fn adaptive_job_create_idempotency_collision_rejected() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";

    let job1 = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({"prompt": "orig"}),
        Some("idem-unique-1".into()),
        3,
    );
    repo.create_job(&job1).await.unwrap();

    // Duplicate create with same owner + tenant + idempotency_key must return Conflict
    let job_dup = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({"prompt": "duplicate"}),
        Some("idem-unique-1".into()),
        3,
    );
    let res = repo.create_job(&job_dup).await;
    assert!(res.is_err());
    match res.unwrap_err() {
        ApiError::Conflict(_) => {}
        other => panic!("expected ApiError::Conflict, got {:?}", other),
    }

    // Different owner with same idempotency key is permitted
    let job_other_owner = Job::new_adaptive(
        tenant_id,
        "user-2",
        "wan-2.1",
        "video.generate",
        serde_json::json!({"prompt": "other"}),
        Some("idem-unique-1".into()),
        3,
    );
    assert!(repo.create_job(&job_other_owner).await.is_ok());
}

#[tokio::test]
async fn adaptive_job_cancellation_fencing_and_terminal_guarantee() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";
    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    runner.inventory.push(RunnerModelInventory {
        model_id: "flux.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    let job = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "flux.1",
        "image.generate",
        serde_json::json!({}),
        Some("idem-cancel".into()),
        3,
    );
    repo.create_job(&job).await.unwrap();

    let claimed = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["flux.1".to_string()],
            None,
            chrono::Duration::seconds(60),
        )
        .await
        .unwrap()
        .unwrap();

    let lease_id = claimed.lease_id.clone().unwrap();
    let fence = claimed.fence_token;

    // Cancellation by other user is rejected
    assert!(!repo.cancel_job(tenant_id, &job.id, Some("intruder-user")).await.unwrap());

    // Cancellation by owner succeeds
    assert!(repo.cancel_job(tenant_id, &job.id, Some(owner_uid)).await.unwrap());

    let stored = repo.get_job(tenant_id, &job.id).await.unwrap().unwrap();
    assert_eq!(stored.status, JobStatus::Cancelled);
    assert!(stored.lease_id.is_none());

    // Once cancelled, runner cannot renew or finish the lease
    assert!(repo.renew_job_lease(tenant_id, &runner.id, &job.id, &lease_id, fence, chrono::Duration::seconds(30)).await.unwrap().is_none());
    assert!(!repo.finish_job(tenant_id, &runner.id, &job.id, &lease_id, fence, true, None).await.unwrap());

    // Nor can any runner reclaim a cancelled job
    assert!(repo.claim_adaptive_job(tenant_id, &runner.id, owner_uid, &["flux.1".to_string()], None, chrono::Duration::seconds(30)).await.unwrap().is_none());
}

#[tokio::test]
async fn adaptive_job_aging_fairness_supersedes_warm_preference() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";
    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    runner.inventory.push(RunnerModelInventory {
        model_id: "warm-model".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    runner.inventory.push(RunnerModelInventory {
        model_id: "cold-model".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    let mut starving_job = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "cold-model",
        "audio.generate",
        serde_json::json!({}),
        Some("cold-1".into()),
        3,
    );
    // Artificially age the cold job by 1900 seconds (> 1800s / 30m starvation cutoff)
    starving_job.created_at = Utc::now() - chrono::Duration::seconds(1900);
    repo.create_job(&starving_job).await.unwrap();

    // Fresh warm job arrives just now
    let warm_job = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "warm-model",
        "video.generate",
        serde_json::json!({}),
        Some("warm-1".into()),
        3,
    );
    repo.create_job(&warm_job).await.unwrap();

    // Runner is currently warm with "warm-model"
    let claimed = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["warm-model".to_string(), "cold-model".to_string()],
            Some("warm-model"),
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .unwrap();

    // Aging fairness guarantee: the starving cold job MUST be claimed before the warm job
    assert_eq!(claimed.id, starving_job.id);
    assert_eq!(claimed.model_id.as_deref(), Some("cold-model"));
}

#[tokio::test]
async fn adaptive_job_concurrent_claims_dispatch_distinct_jobs() {
    use std::sync::Arc;

    let repo = Arc::new(InMemoryRepository::new());
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";

    let mut r1 = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    r1.inventory.push(RunnerModelInventory {
        model_id: "shared-model".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    let mut r2 = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r2".into() });
    r2.inventory.push(RunnerModelInventory {
        model_id: "shared-model".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r1).await.unwrap();
    repo.upsert_runner(&r2).await.unwrap();

    // Create 4 jobs for the same model
    for i in 0..4 {
        let j = Job::new_adaptive(
            tenant_id,
            owner_uid,
            "shared-model",
            "video.generate",
            serde_json::json!({"idx": i}),
            Some(format!("idem-concurrent-{}", i)),
            3,
        );
        repo.create_job(&j).await.unwrap();
    }

    // Concurrently claim from two different runners
    let repo1 = repo.clone();
    let r1_id = r1.id.clone();
    let h1 = tokio::spawn(async move {
        repo1
            .claim_adaptive_job(
                tenant_id,
                &r1_id,
                owner_uid,
                &["shared-model".to_string()],
                None,
                chrono::Duration::seconds(30),
            )
            .await
            .unwrap()
    });

    let repo2 = repo.clone();
    let r2_id = r2.id.clone();
    let h2 = tokio::spawn(async move {
        repo2
            .claim_adaptive_job(
                tenant_id,
                &r2_id,
                owner_uid,
                &["shared-model".to_string()],
                None,
                chrono::Duration::seconds(30),
            )
            .await
            .unwrap()
    });

    let (c1, c2) = tokio::join!(h1, h2);
    let job1 = c1.unwrap().expect("r1 got a job");
    let job2 = c2.unwrap().expect("r2 got a job");

    // Both runners must have received distinct jobs
    assert_ne!(job1.id, job2.id, "Concurrent runners must claim distinct jobs");
    assert_ne!(job1.lease_id, job2.lease_id, "Each claim must have an independent lease token");
    assert_eq!(job1.runner_id, r1.id);
    assert_eq!(job2.runner_id, r2.id);
}

#[tokio::test]
async fn adaptive_scheduling_bounded_aging_fairness_scan_order() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";
    let now = Utc::now();

    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r1".into() });
    runner.inventory.push(RunnerModelInventory {
        model_id: "flux.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    runner.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    // Insert job 0 (first in bucket): warm model "flux.1", created right now (age 0)
    let mut job_warm = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "flux.1",
        "image.generate",
        serde_json::json!({}),
        Some("idem-warm".into()),
        3,
    );
    job_warm.created_at = now;
    repo.create_job(&job_warm).await.unwrap();

    // Insert job 1 (second in bucket): cold model "wan-2.1", created 1900s ago (starving, age > 1800s)
    let mut job_starving = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({}),
        Some("idem-starving".into()),
        3,
    );
    job_starving.created_at = now - chrono::Duration::seconds(1900);
    repo.create_job(&job_starving).await.unwrap();

    // Runner claims with warm_model_id = "flux.1".
    // Despite flux.1 being warm and placed first in the storage bucket,
    // the starving job (> 1800s) MUST be selected due to bounded aging fairness.
    let claimed = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["flux.1".to_string(), "wan-2.1".to_string()],
            Some("flux.1"),
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .expect("should claim a job");

    assert_eq!(
        claimed.id, job_starving.id,
        "Aging fairness must pick starving cold job (>1800s) over warm fresh job"
    );
    assert_eq!(claimed.model_id.as_deref(), Some("wan-2.1"));
}

#[tokio::test]
async fn adaptive_scheduling_authoritative_runner_and_inventory_checks() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";
    let now = Utc::now();

    let job = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({}),
        Some("idem-check".into()),
        3,
    );
    repo.create_job(&job).await.unwrap();

    // 1. Runner does not exist -> claim fails closed
    let claim_missing_runner = repo
        .claim_adaptive_job(
            tenant_id,
            "non-existent-runner",
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_missing_runner.is_none(), "Non-existent runner must fail closed");

    // 2. Runner owned by different user -> claim fails closed
    let mut r_other_owner = Runner::new(tenant_id, "user-intruder", RunnerRegister { inventory: None, name: "intruder".into() });
    r_other_owner.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_other_owner).await.unwrap();
    let claim_bad_owner = repo
        .claim_adaptive_job(
            tenant_id,
            &r_other_owner.id,
            owner_uid, // trying to claim for user-1
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_bad_owner.is_none(), "Owner mismatch must fail closed");

    // 3. Runner status is Idle -> claim fails closed
    let mut r_idle = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "idle".into() });
    r_idle.status = RunnerStatus::Idle;
    r_idle.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_idle).await.unwrap();
    let claim_idle = repo
        .claim_adaptive_job(
            tenant_id,
            &r_idle.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_idle.is_none(), "Idle runner must fail closed");

    // 4. Runner heartbeat stale (> 30s) -> claim fails closed
    let mut r_stale = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "stale".into() });
    r_stale.last_seen_at = now - chrono::Duration::seconds(60);
    r_stale.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_stale).await.unwrap();
    let claim_stale = repo
        .claim_adaptive_job(
            tenant_id,
            &r_stale.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_stale.is_none(), "Stale runner heartbeat must fail closed");

    // 5. Runner empty inventory -> claim fails closed
    let r_empty_inv = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "empty".into() });
    repo.upsert_runner(&r_empty_inv).await.unwrap();
    let claim_empty = repo
        .claim_adaptive_job(
            tenant_id,
            &r_empty_inv.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_empty.is_none(), "Empty runner inventory must fail closed");

    // 6. Model in runner inventory is Available, but not Installed -> claim fails closed
    let mut r_uninstalled = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "uninstalled".into() });
    r_uninstalled.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Available,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_uninstalled).await.unwrap();
    let claim_uninstalled = repo
        .claim_adaptive_job(
            tenant_id,
            &r_uninstalled.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_uninstalled.is_none(), "Uninstalled model must fail closed");

    // 7. Model is Installed, but compatibility_state is unsupported -> claim fails closed
    let mut r_unsupported = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "unsupported".into() });
    r_unsupported.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "unsupported".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_unsupported).await.unwrap();
    let claim_unsupported = repo
        .claim_adaptive_job(
            tenant_id,
            &r_unsupported.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_unsupported.is_none(), "Unsupported compatibility model must fail closed");

    // 7b. Model is Installed, but compatibility_state is empty ("") -> unknown executor fails closed
    let mut r_empty_compat = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "empty-compat".into() });
    r_empty_compat.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_empty_compat).await.unwrap();
    let claim_empty_compat = repo
        .claim_adaptive_job(
            tenant_id,
            &r_empty_compat.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_empty_compat.is_none(), "Installed model with empty compatibility_state must fail closed");

    // 7c. Claim request exceeding model count boundary (> 100) or oversized model ID (> 64 chars) fails closed
    let oversized_id = "a".repeat(65);
    let claim_oversized = repo
        .claim_adaptive_job(
            tenant_id,
            &r_empty_compat.id,
            owner_uid,
            &[oversized_id],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_oversized.is_none(), "Oversized model ID (>64) must fail closed");

    let too_many_models: Vec<String> = (0..101).map(|i| format!("model-{}", i)).collect();
    let claim_too_many = repo
        .claim_adaptive_job(
            tenant_id,
            &r_empty_compat.id,
            owner_uid,
            &too_many_models,
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_too_many.is_none(), "Claim with >100 models must fail closed");

    // 8. Fully compliant runner -> claim succeeds
    let mut r_valid = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "valid".into() });
    r_valid.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "supported".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&r_valid).await.unwrap();
    let claim_valid = repo
        .claim_adaptive_job(
            tenant_id,
            &r_valid.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(claim_valid.is_some(), "Active runner with installed model must succeed");
}

#[tokio::test]
async fn adaptive_scheduling_concurrent_10_claims_capacity_2_bounded() {
    use std::sync::Arc;

    let repo = Arc::new(InMemoryRepository::new());
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";

    // Runner declared with capacity = 2
    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r-cap2".into() });
    runner.capacity = 2;
    runner.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    // Create 6 available jobs
    for i in 0..6 {
        let job = Job::new_adaptive(
            tenant_id,
            owner_uid,
            "wan-2.1",
            "video.generate",
            serde_json::json!({"item": i}),
            Some(format!("idem-cap-{}", i)),
            3,
        );
        repo.create_job(&job).await.unwrap();
    }

    // Spawn 10 concurrent claim requests for this same runner
    let mut handles = Vec::new();
    for _ in 0..10 {
        let r = repo.clone();
        let r_id = runner.id.clone();
        handles.push(tokio::spawn(async move {
            r.claim_adaptive_job(
                tenant_id,
                &r_id,
                owner_uid,
                &["wan-2.1".to_string()],
                None,
                chrono::Duration::seconds(60),
            )
            .await
            .unwrap()
        }));
    }

    let mut successful_leases = Vec::new();
    let mut rejected_count = 0;
    for h in handles {
        match h.await.unwrap() {
            Some(j) => successful_leases.push(j),
            None => rejected_count += 1,
        }
    }

    // Exactly 2 claims must succeed, and exactly 8 must be rejected because capacity = 2
    assert_eq!(
        successful_leases.len(),
        2,
        "Capacity 2 runner must obtain exactly 2 active leases under 10 concurrent requests"
    );
    assert_eq!(rejected_count, 8, "8 requests must be rejected when capacity is saturated");
    assert_ne!(
        successful_leases[0].id, successful_leases[1].id,
        "The 2 claimed jobs must be distinct"
    );
    assert_ne!(
        successful_leases[0].lease_id, successful_leases[1].lease_id,
        "Each leased job must have a unique lease token"
    );
}

#[tokio::test]
async fn adaptive_scheduling_one_runner_multiple_model_queues() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_uid = "user-1";

    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "r-multi".into() });
    runner.capacity = 2;
    runner.inventory.push(RunnerModelInventory {
        model_id: "wan-2.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    runner.inventory.push(RunnerModelInventory {
        model_id: "flux.1".into(),
        state: InventoryState::Installed,
        compatibility_state: "ok".into(),
        diagnostic_code: None,
        quants: Vec::new(),
    });
    repo.upsert_runner(&runner).await.unwrap();

    let job_wan = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "wan-2.1",
        "video.generate",
        serde_json::json!({}),
        Some("idem-wan-1".into()),
        3,
    );
    let job_flux = Job::new_adaptive(
        tenant_id,
        owner_uid,
        "flux.1",
        "image.generate",
        serde_json::json!({}),
        Some("idem-flux-1".into()),
        3,
    );
    repo.create_job(&job_wan).await.unwrap();
    repo.create_job(&job_flux).await.unwrap();

    // Claim 1: claims wan-2.1
    let c1 = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["wan-2.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .expect("should claim wan job");
    assert_eq!(c1.model_id.as_deref(), Some("wan-2.1"));

    // Claim 2: claims flux.1 (active leases becomes 2 == capacity)
    let c2 = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["flux.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap()
        .expect("should claim flux job");
    assert_eq!(c2.model_id.as_deref(), Some("flux.1"));

    // Claim 3: capacity is 2 and 2 active unexpired leases exist -> must fail closed
    let c3 = repo
        .claim_adaptive_job(
            tenant_id,
            &runner.id,
            owner_uid,
            &["wan-2.1".to_string(), "flux.1".to_string()],
            None,
            chrono::Duration::seconds(30),
        )
        .await
        .unwrap();
    assert!(c3.is_none(), "Capacity saturated runner must not claim third job");
}

#[tokio::test]
async fn adaptive_scheduling_two_owners_same_idempotency_key() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-A";
    let owner_1 = "user-1";
    let owner_2 = "user-2";
    let key = "shared-batch-key";

    let job_1 = Job::new_adaptive(
        tenant_id,
        owner_1,
        "wan-2.1",
        "video.generate",
        serde_json::json!({"owner": 1}),
        Some(key.into()),
        3,
    );
    let job_2 = Job::new_adaptive(
        tenant_id,
        owner_2,
        "wan-2.1",
        "video.generate",
        serde_json::json!({"owner": 2}),
        Some(key.into()),
        3,
    );

    // Both jobs with identical idempotency keys but different owners must succeed
    repo.create_job(&job_1).await.unwrap();
    repo.create_job(&job_2).await.unwrap();

    // Looking up key for owner_1 finds job_1
    let found_1 = repo
        .find_job_by_owner_idempotency_key(tenant_id, owner_1, key)
        .await
        .unwrap()
        .expect("owner 1 job found");
    assert_eq!(found_1.id, job_1.id);

    // Looking up key for owner_2 finds job_2
    let found_2 = repo
        .find_job_by_owner_idempotency_key(tenant_id, owner_2, key)
        .await
        .unwrap()
        .expect("owner 2 job found");
    assert_eq!(found_2.id, job_2.id);

    // Looking up key for unrelated owner returns None
    let found_none = repo
        .find_job_by_owner_idempotency_key(tenant_id, "user-intruder", key)
        .await
        .unwrap();
    assert!(found_none.is_none());
}

#[tokio::test]
async fn adaptive_scheduling_anti_thrashing_drains_warm_starving_jobs() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-anti-thrash";
    let owner_uid = "user-thrash-test";
    let runner_id = "runner-anti-thrash";

    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "gpu-node".into() });
    runner.id = runner_id.to_string();
    runner.capacity = 1;
    runner.last_seen_at = Utc::now();
    runner.inventory = vec![
        RunnerModelInventory {
            model_id: "model-A".into(),
            state: InventoryState::Installed,
            compatibility_state: "supported".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        },
        RunnerModelInventory {
            model_id: "model-B".into(),
            state: InventoryState::Installed,
            compatibility_state: "supported".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        },
    ];
    repo.upsert_runner(&runner).await.unwrap();

    let now = Utc::now();

    // Model B has a starving job created 2000s ago (> 1800s / 30m)
    let mut job_b1 = Job::new_adaptive(tenant_id, owner_uid, "model-B", "task", serde_json::json!({}), Some("b1".into()), 3);
    job_b1.created_at = now - chrono::Duration::seconds(2000);
    repo.create_job(&job_b1).await.unwrap();

    // Model A has two starving jobs created 1950s and 1900s ago (> 1800s / 30m)
    let mut job_a1 = Job::new_adaptive(tenant_id, owner_uid, "model-A", "task", serde_json::json!({}), Some("a1".into()), 3);
    job_a1.created_at = now - chrono::Duration::seconds(1950);
    repo.create_job(&job_a1).await.unwrap();

    let mut job_a2 = Job::new_adaptive(tenant_id, owner_uid, "model-A", "task", serde_json::json!({}), Some("a2".into()), 3);
    job_a2.created_at = now - chrono::Duration::seconds(1900);
    repo.create_job(&job_a2).await.unwrap();

    // Runner currently has model-A warm loaded in VRAM
    let models = vec!["model-A".to_string(), "model-B".to_string()];
    let warm = Some("model-A");

    // First claim: Anti-thrashing guarantee: even though job_b1 is older (2000s > 1950s),
    // runner is warm on model-A and model-A has starving jobs. Runner must claim job_a1!
    let claim1 = repo.claim_adaptive_job(tenant_id, runner_id, owner_uid, &models, warm, chrono::Duration::seconds(30)).await.unwrap().expect("job claimed");
    assert_eq!(claim1.id, job_a1.id, "Anti-thrashing must drain warm starving jobs before cold model");

    // Finish job_a1
    repo.finish_job(tenant_id, runner_id, &claim1.id, claim1.lease_id.as_deref().unwrap(), claim1.fence_token, true, None).await.unwrap();

    // Second claim: Runner is still warm on model-A. Job a2 is 1900s old (starving).
    // Runner must claim job_a2 next instead of thrashing to model-B!
    let claim2 = repo.claim_adaptive_job(tenant_id, runner_id, owner_uid, &models, warm, chrono::Duration::seconds(30)).await.unwrap().expect("job claimed");
    assert_eq!(claim2.id, job_a2.id, "Anti-thrashing must continue draining warm model starving jobs");

    // Finish job_a2
    repo.finish_job(tenant_id, runner_id, &claim2.id, claim2.lease_id.as_deref().unwrap(), claim2.fence_token, true, None).await.unwrap();

    // Third claim: Model A has no starving jobs left. Now runner can switch to model-B!
    let claim3 = repo.claim_adaptive_job(tenant_id, runner_id, owner_uid, &models, warm, chrono::Duration::seconds(30)).await.unwrap().expect("job claimed");
    assert_eq!(claim3.id, job_b1.id, "When warm model starving jobs are drained, cold starving job is claimed");
}

#[tokio::test]
async fn adaptive_scheduling_user_prioritized_jobs_guaranteed_run_next() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-prio";
    let owner_uid = "user-prio-test";
    let runner_id = "runner-prio";

    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "gpu-node".into() });
    runner.id = runner_id.to_string();
    runner.capacity = 1;
    runner.last_seen_at = Utc::now();
    runner.inventory = vec![
        RunnerModelInventory {
            model_id: "model-A".into(),
            state: InventoryState::Installed,
            compatibility_state: "supported".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        },
        RunnerModelInventory {
            model_id: "model-B".into(),
            state: InventoryState::Installed,
            compatibility_state: "supported".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        },
    ];
    repo.upsert_runner(&runner).await.unwrap();

    let now = Utc::now();

    // Starving job on Model A (age 2000s > 1800s)
    let mut job_a_starve = Job::new_adaptive(tenant_id, owner_uid, "model-A", "task", serde_json::json!({}), Some("a-starve".into()), 3);
    job_a_starve.created_at = now - chrono::Duration::seconds(2000);
    repo.create_job(&job_a_starve).await.unwrap();

    // Critical starving job on Model B (age 4000s > 3600s emergency)
    let mut job_b_starve = Job::new_adaptive(tenant_id, owner_uid, "model-B", "task", serde_json::json!({}), Some("b-starve".into()), 3);
    job_b_starve.created_at = now - chrono::Duration::seconds(4000);
    repo.create_job(&job_b_starve).await.unwrap();

    // User prioritizes a brand new job on Model B (age 1s, priority = 1)
    let mut job_prioritized = Job::new_adaptive(tenant_id, owner_uid, "model-B", "task", serde_json::json!({}), Some("prio-job".into()), 3);
    job_prioritized.created_at = now - chrono::Duration::seconds(1);
    job_prioritized.priority = 1;
    repo.create_job(&job_prioritized).await.unwrap();

    let models = vec!["model-A".to_string(), "model-B".to_string()];
    let warm = Some("model-A");

    // The user-prioritized job MUST be claimed first despite being fresh and cold
    let claimed = repo.claim_adaptive_job(tenant_id, runner_id, owner_uid, &models, warm, chrono::Duration::seconds(30)).await.unwrap().expect("claimed");
    assert_eq!(claimed.id, job_prioritized.id, "Guaranteed next: prioritized job runs before starving and warm jobs");
}

#[tokio::test]
async fn adaptive_scheduling_runner_queue_order_and_rank() {
    let repo = InMemoryRepository::new();
    let tenant_id = "tenant-queue-view";
    let owner_uid = "user-queue";
    let runner_id = "runner-queue-1";

    let mut runner = Runner::new(tenant_id, owner_uid, RunnerRegister { inventory: None, name: "my-workstation".into() });
    runner.id = runner_id.to_string();
    runner.capacity = 2;
    runner.last_seen_at = Utc::now();
    runner.inventory = vec![
        RunnerModelInventory {
            model_id: "model-X".into(),
            state: InventoryState::Installed,
            compatibility_state: "supported".into(),
            diagnostic_code: None,
            quants: Vec::new(),
        },
    ];
    repo.upsert_runner(&runner).await.unwrap();

    let now = Utc::now();

    // Active in-progress job
    let mut active = Job::new_adaptive(tenant_id, owner_uid, "model-X", "task", serde_json::json!({}), Some("active-1".into()), 3);
    active.status = JobStatus::InProgress;
    active.runner_id = runner_id.to_string();
    active.lease_expires_at = Some(now + chrono::Duration::seconds(60));
    repo.create_job(&active).await.unwrap();

    // Queued normal job
    let mut queued1 = Job::new_adaptive(tenant_id, owner_uid, "model-X", "task", serde_json::json!({}), Some("q1".into()), 3);
    queued1.created_at = now - chrono::Duration::seconds(50);
    repo.create_job(&queued1).await.unwrap();

    // Queued prioritized job (should rank #1)
    let mut queued_prio = Job::new_adaptive(tenant_id, owner_uid, "model-X", "task", serde_json::json!({}), Some("qp".into()), 3);
    queued_prio.created_at = now - chrono::Duration::seconds(10);
    queued_prio.priority = 1;
    repo.create_job(&queued_prio).await.unwrap();

    let queue_res = repo.get_runner_queue(tenant_id, runner_id, owner_uid).await.unwrap().expect("queue returned");
    assert_eq!(queue_res.active_jobs.len(), 1);
    assert_eq!(queue_res.active_jobs[0].id, active.id);

    assert_eq!(queue_res.queued_jobs.len(), 2);
    // Rank 1 must be the prioritized job!
    assert_eq!(queue_res.queued_jobs[0].id, queued_prio.id);
    assert_eq!(queue_res.queued_jobs[0].queue_rank, Some(1));
    assert!(queue_res.queued_jobs[0].is_prioritized);

    // Rank 2 must be the normal job
    assert_eq!(queue_res.queued_jobs[1].id, queued1.id);
    assert_eq!(queue_res.queued_jobs[1].queue_rank, Some(2));
}

#[tokio::test]
async fn job_prioritization_requires_owner_authorization() {
    let state = test_state(Config::test()).await;
    let app = router(state.clone());

    let job = Job::new_adaptive(
        "tenant-A",
        "test-user",
        "model-A",
        "task",
        serde_json::json!({}),
        Some("owner-job".into()),
        3,
    );
    state.repo.create_job(&job).await.unwrap();

    // other-user attempts to prioritize test-user's job
    let (status, _) = request(
        app.clone(),
        Method::POST,
        &format!("/jobs/{}/prioritize", job.id),
        "Bearer tenant-A:other-user",
        Some(serde_json::json!({"priority": 10})),
    )
    .await;

    assert_eq!(status, StatusCode::FORBIDDEN);

    // test-user (owner) can prioritize their own job
    let (status_owner, _) = request(
        app,
        Method::POST,
        &format!("/jobs/{}/prioritize", job.id),
        "Bearer tenant-A:test-user",
        Some(serde_json::json!({"priority": 10})),
    )
    .await;

    assert_eq!(status_owner, StatusCode::OK);
}
