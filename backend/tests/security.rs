use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use chrono::{Duration, Utc};
use tower::ServiceExt;

use rti_backend::api::router;
use rti_backend::auth::make_verifier;
use rti_backend::config::Config;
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
            scene_id: "scene-1",
            take_id: "take-1",
            take_number: 1,
            runner_id,
            idempotency_key: idem,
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
    let runner_a = Runner::new("tenant-A", "test-user", RunnerRegister { name: "a".into() });
    let runner_b = Runner::new("tenant-A", "test-user", RunnerRegister { name: "b".into() });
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
    let runner = Runner::new("tenant-A", "test-user", RunnerRegister { name: "a".into() });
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
        RunnerRegister { name: "r1".into() },
    );
    let runner2 = Runner::new(
        "tenant-A",
        "test-user",
        RunnerRegister { name: "r2".into() },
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
    let runner = Runner::new("tenant-A", "test-user", RunnerRegister { name: "a".into() });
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
