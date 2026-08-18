use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use tower::ServiceExt;

use rti_backend::api::router;
use rti_backend::auth::make_verifier;
use rti_backend::config::Config;
use rti_backend::models::*;
use rti_backend::repo::mongo::MongoRepository;
use rti_backend::repo::Repository;
use rti_backend::state::AppState;

/// Env var that must be set to a reachable MongoDB when this ignored test is
/// explicitly selected. When unset, the `#[ignore]` attribute keeps default
/// `cargo test` runs fully offline (no network).
const E2E_MONGODB_URI: &str = "RTI_E2E_MONGODB_URI";

fn e2e_config(uri: &str, db_name: &str) -> Config {
    let mut config = Config::test();
    config.mongodb_uri = Some(uri.to_string());
    config.database_name = db_name.to_string();
    // Test auth is mounted only within this test's own Config; production
    // Firebase verification is never touched.
    config.allow_test_auth = true;
    config
}

fn auth(tenant: &str) -> String {
    format!("Bearer {tenant}:test-user")
}

fn parse(body: &[u8]) -> serde_json::Value {
    serde_json::from_slice(body).unwrap()
}

fn field(value: &serde_json::Value, key: &str) -> String {
    value[key].as_str().unwrap().to_string()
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
    let req = match body {
        Some(v) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, bytes)
}

/// Best-effort cleanup of the uniquely-named database via a raw mongodb
/// `Client`, independent of the repository connection. Run in a dedicated
/// runtime so it also works when unwinding from a panic.
struct DbCleanup {
    uri: String,
    db: String,
}

impl Drop for DbCleanup {
    fn drop(&mut self) {
        let uri = self.uri.clone();
        let db = self.db.clone();
        // Run cleanup on a separate OS thread with its own Tokio runtime so the
        // test executor's runtime is never nested/blocked. The wait is bounded
        // by a short timeout, so a slow or unreachable MongoDB only leaves an
        // orphaned unique database behind instead of hanging the test.
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                let _ = rt.block_on(async move {
                    if let Ok(client) = mongodb::Client::with_uri_str(&uri).await {
                        let _ = client.database(&db).drop(None).await;
                    }
                });
            }
            let _ = tx.send(());
        });
        let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
    }
}

#[tokio::test]
#[ignore]
async fn mongo_e2e_full_crud_runner_flow() {
    let uri = match std::env::var(E2E_MONGODB_URI) {
        Ok(uri) if !uri.is_empty() => uri,
        _ => panic!(
            "RTI_E2E_MONGODB_URI must be set to a reachable MongoDB to run the ignored E2E test"
        ),
    };
    let db_name = format!("rti_e2e_{}", uuid::Uuid::new_v4().simple());
    // The guard drops the uniquely-named database even if a later assertion
    // panics and unwinds the test future.
    let _guard = DbCleanup {
        uri: uri.clone(),
        db: db_name.clone(),
    };

    let config = e2e_config(&uri, &db_name);
    let repo: Arc<dyn Repository> = Arc::new(
        MongoRepository::connect(&uri, &db_name)
            .await
            .expect("MongoRepository::connect failed"),
    );
    let state = AppState {
        repo: repo.clone(),
        auth: make_verifier(&config).await.unwrap(),
        config,
    };
    let app = router(state);

    let tenant_a = "tenant-a";
    let tenant_b = "tenant-b";

    // team
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/teams",
        &auth(tenant_a),
        Some(serde_json::json!({"name": "Alpha"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let team_id = field(&parse(&body), "id");

    // project
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/projects",
        &auth(tenant_a),
        Some(serde_json::json!({"team_id": team_id, "name": "Project 1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let project_id = field(&parse(&body), "id");

    // season
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/seasons",
        &auth(tenant_a),
        Some(serde_json::json!({"project_id": project_id, "number": 1, "name": "Season 1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let season_id = field(&parse(&body), "id");

    // episode
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/episodes",
        &auth(tenant_a),
        Some(serde_json::json!({"season_id": season_id, "number": 1, "name": "Episode 1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let episode_id = field(&parse(&body), "id");

    // scene
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/scenes",
        &auth(tenant_a),
        Some(serde_json::json!({"episode_id": episode_id, "number": 1, "name": "Scene 1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let scene_id = field(&parse(&body), "id");

    // runner register and list
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/runners/register",
        &auth(tenant_a),
        Some(serde_json::json!({"name": "runner-1"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let register_value = parse(&body);
    let runner_id = register_value["runner"]["id"]
        .as_str()
        .expect("register response should include runner.id")
        .to_string();
    assert_eq!(register_value["runner"]["name"].as_str(), Some("runner-1"));

    let (status, body) = request(app.clone(), Method::GET, "/runners", &auth(tenant_a), None).await;
    assert_eq!(status, StatusCode::OK);
    let runners: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    assert!(runners
        .iter()
        .any(|r| r["id"].as_str() == Some(runner_id.as_str())));

    // take create/queue (queues an idempotent take.ingest job)
    let (status, body) = request(
        app.clone(),
        Method::POST,
        "/takes",
        &auth(tenant_a),
        Some(serde_json::json!({
            "scene_id": scene_id,
            "take_number": 1,
            "idempotency_key": "e2e-take-1"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let take_value = parse(&body);
    let take_id = field(&take_value, "id");
    let job_id = field(&take_value, "job_id");
    assert_eq!(take_value["status"], "queued");
    assert_eq!(take_value["job_status"], "queued");

    // runner inbox claims the queued job
    let (status, body) = request(
        app.clone(),
        Method::GET,
        &format!("/runners/{runner_id}/inbox?timeout_ms=0"),
        &auth(tenant_a),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let inbox: serde_json::Value = parse(&body);
    assert!(inbox["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|j| j["id"].as_str() == Some(job_id.as_str())));

    // idempotent ack: repeat the same job id, both requests succeed.
    let ack_body = serde_json::json!({"job_ids": [job_id]});
    for _ in 0..2 {
        let (status, body) = request(
            app.clone(),
            Method::POST,
            &format!("/runners/{runner_id}/ack"),
            &auth(tenant_a),
            Some(ack_body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(parse(&body)["jobs_acked"].as_u64().unwrap() >= 1);
    }

    // Receipt is Received, never Completed; the parent take stays Queued.
    let job = repo
        .get_job(tenant_a, &job_id)
        .await
        .unwrap()
        .expect("queued job missing after ack");
    assert_eq!(job.status, JobStatus::Received);
    assert_ne!(job.status, JobStatus::Completed);

    let (status, body) = request(
        app.clone(),
        Method::GET,
        &format!("/takes/{take_id}"),
        &auth(tenant_a),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let take = parse(&body);
    assert_eq!(take["status"], "queued");
    assert_eq!(take["job_status"], "received");

    // Cross-tenant runner access is rejected on both inbox and ack.
    let (status, _) = request(
        app.clone(),
        Method::GET,
        &format!("/runners/{runner_id}/inbox?timeout_ms=0"),
        &auth(tenant_b),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _) = request(
        app.clone(),
        Method::POST,
        &format!("/runners/{runner_id}/ack"),
        &auth(tenant_b),
        Some(serde_json::json!({"job_ids": [job_id]})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
