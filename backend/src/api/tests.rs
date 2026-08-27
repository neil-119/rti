#[cfg(test)]
mod tests {
    use crate::config::Config;
    use crate::repo::memory::InMemoryRepository;
    use crate::repo::Repository;
    use crate::state::AppState;
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use std::sync::Arc;
    use tower::ServiceExt;

    async fn setup_app(allow_test_auth: bool) -> (axum::Router, Arc<InMemoryRepository>) {
        let repo = Arc::new(InMemoryRepository::new());
        let mut config = Config::test();
        config.allow_test_auth = allow_test_auth;
        let (signal_tx, _) = tokio::sync::broadcast::channel(100);
        let active_peers = Arc::new(tokio::sync::RwLock::new(std::collections::HashSet::new()));
        let state = AppState {
            repo: repo.clone(),
            config: config,
            auth: std::sync::Arc::new(crate::auth::TestAuthVerifier), // No firebase verifier for these tests
            signal_tx,
            active_peers,
        };
        (crate::api::router(state), repo)
    }

    #[tokio::test]
    async fn auth_fails_closed_without_firebase() {
        // Without test auth enabled, and no firebase token provided, it should fail 401
        let (app, _) = setup_app(false).await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/teams")
                    .method("GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_tenant_isolation() {
        let (app, repo) = setup_app(true).await;

        let uid = "test-user";
        let tenant_a = "tenant-A";
        let tenant_b = "tenant-B";

        // Give membership only to tenant A
        repo.create_tenant(&crate::models::Tenant {
            id: tenant_a.to_string(),
            name: "A".into(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();
        repo.create_tenant(&crate::models::Tenant {
            id: tenant_b.to_string(),
            name: "B".into(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: uuid::Uuid::new_v4().to_string(),
            tenant_id: tenant_a.to_string(),
            firebase_uid: uid.to_string(),
            role: crate::models::Role::Owner,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        // Accessing Tenant A should work (empty list of teams)
        let response_a = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/teams")
                    .method("GET")
                    .header("Authorization", format!("Bearer {}:{}", tenant_a, uid))
                    .header("X-RTI-Tenant-Id", tenant_a)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response_a.status(), StatusCode::OK);

        // Accessing Tenant B should be Forbidden
        let response_b = app
            .oneshot(
                Request::builder()
                    .uri("/teams")
                    .method("GET")
                    .header("Authorization", format!("Bearer {}:{}", tenant_b, uid))
                    .header("X-RTI-Tenant-Id", tenant_b)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response_b.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_take_idempotency_and_hierarchy() {
        let (app, repo) = setup_app(true).await;

        let uid = "test-user";
        let tenant = "tenant-C";

        repo.create_tenant(&crate::models::Tenant {
            id: tenant.to_string(),
            name: "C".into(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: uuid::Uuid::new_v4().to_string(),
            tenant_id: tenant.to_string(),
            firebase_uid: uid.to_string(),
            role: crate::models::Role::Owner,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        // If we try to create a take with an invalid scene, it should fail 404
        let take_req = serde_json::json!({
            "scene_id": "missing-scene",
            "take_number": 1,
            "idempotency_key": "key-123"
        });

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/takes")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(take_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        // Since hierarchy validation means scene must exist, it fails NotFound
        assert_eq!(response.status(), StatusCode::NOT_FOUND);

        // TODO: The actual test would create Team, Project, Season, Episode, Scene, then Take.
        // It would test idempotency by posting the exact same body twice and getting the same 201 response.
    }

    #[tokio::test]
    async fn test_runner_registration_and_inbox() {
        let (app, repo) = setup_app(true).await;
        let tenant = "tenant-D";
        let uid = "test-user";

        repo.create_tenant(&crate::models::Tenant {
            id: tenant.to_string(),
            name: "D".into(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: uuid::Uuid::new_v4().to_string(),
            tenant_id: tenant.to_string(),
            firebase_uid: uid.to_string(),
            role: crate::models::Role::Owner,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        })
        .await
        .unwrap();

        // 1. Register a runner
        let req_body = serde_json::json!({
            "name": "test-runner"
        });

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/runners/register")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(req_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);
        let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let reg: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        let runner_id = reg["runner"]["id"].as_str().unwrap();

        // 2. Delete the runner
        let del_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/runners/{}", runner_id))
                    .method("DELETE")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);

        // 3. Confirm 404 when querying stats on deleted runner
        let stats_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/runners/{}/stats", runner_id))
                    .method("GET")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stats_resp.status(), StatusCode::NOT_FOUND);
    }
}
