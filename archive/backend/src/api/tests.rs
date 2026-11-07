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
        let state = AppState::new(
            repo.clone(),
            std::sync::Arc::new(crate::auth::TestAuthVerifier),
            config,
        );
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

    #[tokio::test]
    async fn test_secure_runner_code_exchange() {
        let (app, _) = setup_app(true).await;
        let tenant = "tenant-A";
        let uid = "test-user";
        let valid_id_token = format!("{}:{}", tenant, uid);
        let mismatched_id_token = format!("{}:other-user", tenant);

        // Verifier & Challenge
        use sha2::{Digest, Sha256};
        use base64::Engine;
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        let state_val = "secure-random-state-123456789";

        // 1. Identity mismatch must fail 403
        let mismatch_req = serde_json::json!({
            "code_challenge": challenge,
            "state": state_val,
            "id_token": mismatched_id_token,
            "refresh_token": "mock-refresh"
        });
        let mismatch_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-code")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("Content-Type", "application/json")
                    .body(Body::from(mismatch_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mismatch_resp.status(), StatusCode::FORBIDDEN);

        // 2. Request code with valid matching id_token
        let code_req = serde_json::json!({
            "code_challenge": challenge,
            "state": state_val,
            "id_token": valid_id_token,
            "refresh_token": "mock-firebase-refresh-token"
        });

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-code")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("Content-Type", "application/json")
                    .body(Body::from(code_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        let code = json["code"].as_str().unwrap().to_string();
        assert!(code.starts_with("rc_"));

        // 3. Exchange with wrong state fails 401 (and consumes code to prevent brute force)
        let bad_state_req = serde_json::json!({
            "code": code,
            "code_verifier": verifier,
            "state": "wrong-state-nonce-12345678"
        });
        let bad_state_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-exchange")
                    .method("POST")
                    .header("Content-Type", "application/json")
                    .body(Body::from(bad_state_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_state_resp.status(), StatusCode::UNAUTHORIZED);

        // 4. Request a fresh code for wrong-verifier test
        let resp2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-code")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("Content-Type", "application/json")
                    .body(Body::from(code_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let json2: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(resp2.into_body(), usize::MAX).await.unwrap()).unwrap();
        let code2 = json2["code"].as_str().unwrap().to_string();

        // Exchange with malformed verifier fails 400
        let malformed_verifier_req = serde_json::json!({
            "code": code2,
            "code_verifier": "too-short",
            "state": state_val
        });
        let malformed_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-exchange")
                    .method("POST")
                    .header("Content-Type", "application/json")
                    .body(Body::from(malformed_verifier_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(malformed_resp.status(), StatusCode::BAD_REQUEST);

        // Exchange with valid format but mismatched verifier fails 401
        let bad_verifier_req = serde_json::json!({
            "code": code2,
            "code_verifier": "wrong-verifier-padding-out-to-43-chars-long0",
            "state": state_val
        });
        let bad_verifier_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-exchange")
                    .method("POST")
                    .header("Content-Type", "application/json")
                    .body(Body::from(bad_verifier_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_verifier_resp.status(), StatusCode::UNAUTHORIZED);

        // 5. Request fresh code and exchange with correct verifier and state
        let resp3 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-code")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("Content-Type", "application/json")
                    .body(Body::from(code_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let json3: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(resp3.into_body(), usize::MAX).await.unwrap()).unwrap();
        let code3 = json3["code"].as_str().unwrap().to_string();

        let good_exchange_req = serde_json::json!({
            "code": code3,
            "code_verifier": verifier,
            "state": state_val
        });
        let good_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-exchange")
                    .method("POST")
                    .header("Content-Type", "application/json")
                    .body(Body::from(good_exchange_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(good_resp.status(), StatusCode::OK);
        let good_bytes = axum::body::to_bytes(good_resp.into_body(), usize::MAX).await.unwrap();
        let good_json: serde_json::Value = serde_json::from_slice(&good_bytes).unwrap();
        assert_eq!(good_json["id_token"].as_str().unwrap(), valid_id_token);
        assert_eq!(good_json["user_uid"].as_str().unwrap(), uid);

        // 6. Replay attempt with same code must fail 401
        let replay_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/auth/runner-exchange")
                    .method("POST")
                    .header("Content-Type", "application/json")
                    .body(Body::from(good_exchange_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(replay_resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_signal_ticket_creation_and_ownership() {
        let (app, repo) = setup_app(true).await;
        let tenant = "tenant-A";
        let uid = "test-user";
        let other_uid = "other-user";

        let now = chrono::Utc::now();
        repo.create_tenant(&crate::models::Tenant {
            id: tenant.to_string(),
            name: "Tenant A".into(),
            created_at: now,
            updated_at: now,
        })
        .await
        .unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: "m-user".into(),
            tenant_id: tenant.into(),
            firebase_uid: uid.into(),
            role: crate::models::Role::Member,
            created_at: now,
            updated_at: now,
        })
        .await
        .unwrap();

        // Create a runner owned by other_uid
        let other_runner_id = "other-runner-999";
        repo.upsert_runner(&crate::models::Runner {
            id: other_runner_id.to_string(),
            tenant_id: tenant.to_string(),
            firebase_uid: other_uid.to_string(),
            name: "Other Runner".into(),
            status: crate::models::RunnerStatus::Active,
            inventory: vec![],
            last_seen_at: now,
            created_at: now,
            capacity: 1,
            active_leases: vec![],
            auto_unload_models: false,
        })
        .await
        .unwrap();

        // 1. User cannot create a ticket claiming other_runner_id (Forbidden 403)
        let bad_ticket_req = serde_json::json!({
            "runner_id": other_runner_id
        });
        let bad_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/signal/ticket")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(bad_ticket_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::FORBIDDEN);

        // 2. User can create ticket for self
        let self_ticket_req = serde_json::json!({});
        let self_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/signal/ticket")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(self_ticket_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(self_resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(self_resp.into_body(), usize::MAX).await.unwrap();
        let ticket_json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert!(ticket_json["ticket"].as_str().unwrap().starts_with("st_"));
        assert_eq!(ticket_json["peer_id"].as_str().unwrap(), uid);

        // 3. Test real WebSocket connection, invalid ticket, valid ticket, presence and replay
        let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                eprintln!("Skipping live socket test: sandbox restricted socket binding ({})", e);
                return;
            }
            Err(e) => panic!("failed to bind listener: {}", e),
        };
        let addr = listener.local_addr().unwrap();
        let app_clone = app.clone();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app_clone).await;
        });

        // 3a. Invalid ticket -> 401
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = match tokio::net::TcpStream::connect(addr).await {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                eprintln!("Skipping live socket test: sandbox restricted TCP connect ({})", e);
                return;
            }
            Err(e) => panic!("failed to connect to listener: {}", e),
        };
        let req = format!(
            "GET /api/v1/signal/ws?ticket=st_invalid HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
            addr
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = vec![0u8; 1024];
        let n = stream.read(&mut buf).await.unwrap();
        let resp_str = String::from_utf8_lossy(&buf[..n]);
        assert!(resp_str.starts_with("HTTP/1.1 401"), "Expected 401, got: {}", resp_str);

        // 3b. Missing ticket -> 401
        let mut stream2 = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req2 = format!(
            "GET /api/v1/signal/ws HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
            addr
        );
        stream2.write_all(req2.as_bytes()).await.unwrap();
        let n2 = stream2.read(&mut buf).await.unwrap();
        let resp_str2 = String::from_utf8_lossy(&buf[..n2]);
        assert!(resp_str2.starts_with("HTTP/1.1 401"), "Expected 401, got: {}", resp_str2);

        // 3c. Valid ticket -> 101 Switching Protocols
        let valid_ticket = ticket_json["ticket"].as_str().unwrap();
        let mut stream3 = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req3 = format!(
            "GET /api/v1/signal/ws?ticket={} HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
            valid_ticket, addr
        );
        stream3.write_all(req3.as_bytes()).await.unwrap();
        let n3 = stream3.read(&mut buf).await.unwrap();
        let resp_str3 = String::from_utf8_lossy(&buf[..n3]);
        assert!(resp_str3.starts_with("HTTP/1.1 101"), "Expected 101, got: {}", resp_str3);

        // 3d. Replay attempt with same ticket must fail 401
        let mut stream_replay = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream_replay.write_all(req3.as_bytes()).await.unwrap();
        let n_rep = stream_replay.read(&mut buf).await.unwrap();
        let resp_rep = String::from_utf8_lossy(&buf[..n_rep]);
        assert!(resp_rep.starts_with("HTTP/1.1 401"), "Expected 401 on replay, got: {}", resp_rep);

        drop(stream3);
    }

    #[tokio::test]
    async fn test_ws_quota_exhaustion_and_peer_presence() {
        let repo = Arc::new(InMemoryRepository::new());
        let config = Config::test();
        let state = AppState::new(
            repo.clone(),
            std::sync::Arc::new(crate::auth::TestAuthVerifier),
            config,
        );

        let tenant = "tenant-1";
        let user = "user-1";
        let peer = "runner-1";

        // Multi-connection presence ref-counting
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 0);
        assert!(state.try_acquire_ws_slot(tenant, user, peer));
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 1);
        assert!(state.active_peers.read().unwrap().contains_key(peer));

        // Second connection for same peer (e.g. reconnection or multi-tab)
        assert!(state.try_acquire_ws_slot(tenant, user, peer));
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 2);

        // One socket closes - peer must remain online!
        state.release_ws_slot(tenant, user, peer);
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 1);
        assert!(state.active_peers.read().unwrap().contains_key(peer));

        // Fill up to max peer limit (MAX_PEER_WS is 5)
        for _ in 0..3 {
            assert!(state.try_acquire_ws_slot(tenant, user, peer));
        }
        assert!(state.try_acquire_ws_slot(tenant, user, peer));
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 5);

        // 6th connection for this peer must fail quota check
        assert!(!state.try_acquire_ws_slot(tenant, user, peer));

        // Release all
        for _ in 0..5 {
            state.release_ws_slot(tenant, user, peer);
        }
        assert_eq!(state.active_peers.read().unwrap().get(peer).copied().unwrap_or(0), 0);
        assert!(!state.active_peers.read().unwrap().contains_key(peer));

        // Test concurrent acquisition race prevention:
        // Spawn 50 tasks trying to acquire slot for user with max limit 20
        let mut handles = Vec::new();
        for _ in 0..50 {
            let state_clone = state.clone();
            handles.push(tokio::spawn(async move {
                state_clone.try_acquire_ws_slot("tenant-concurrent", "user-concurrent", &uuid::Uuid::new_v4().to_string())
            }));
        }
        let mut success_count = 0;
        for h in handles {
            if h.await.unwrap() {
                success_count += 1;
            }
        }
        assert_eq!(success_count, crate::state::MAX_USER_WS);
        {
            let quota = state.ws_quota.lock().unwrap();
            assert_eq!(quota.user_counts.get("user-concurrent").copied().unwrap_or(0), crate::state::MAX_USER_WS);
        }

        // Test RAII lease auto-release on drop
        {
            let lease = crate::state::WsSlotLease::try_acquire(state.clone(), "t-lease", "u-lease", "p-lease");
            assert!(lease.is_some());
            assert_eq!(state.active_peers.read().unwrap().get("p-lease").copied().unwrap_or(0), 1);
        }
        // Scope exited, lease dropped
        assert_eq!(state.active_peers.read().unwrap().get("p-lease").copied().unwrap_or(0), 0);
    }

    #[tokio::test]
    async fn test_project_team_authorization_delete() {
        let (app, repo) = setup_app(true).await;
        let tenant = "tenant-A";
        let _owner_uid = "owner-user";
        let member_uid = "team-member-user";
        let outsider_uid = "outsider-user";

        let now = chrono::Utc::now();
        repo.create_tenant(&crate::models::Tenant {
            id: tenant.to_string(),
            name: "Tenant A".into(),
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: "m-member".into(),
            tenant_id: tenant.into(),
            firebase_uid: member_uid.into(),
            role: crate::models::Role::Member,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: "m-outsider".into(),
            tenant_id: tenant.into(),
            firebase_uid: outsider_uid.into(),
            role: crate::models::Role::Member,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        // Create team
        let team_id = "alpha-team";
        repo.create_team(&crate::models::Team {
            id: team_id.into(),
            tenant_id: tenant.into(),
            name: "Alpha".into(),
            description: None,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        repo.create_team_membership(&crate::models::TeamMembership {
            id: "tm-1".into(),
            tenant_id: tenant.into(),
            team_id: team_id.into(),
            firebase_uid: member_uid.into(),
            role: crate::models::Role::Owner,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        // Create project owned by alpha-team
        let project_id = "project-1";
        repo.create_project(&crate::models::Project {
            id: project_id.into(),
            tenant_id: tenant.into(),
            team_id: team_id.into(),
            name: "Alpha Project".into(),
            description: None,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        // 1. Outsider cannot delete project (Forbidden 403)
        let outsider_del = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/projects/{}", project_id))
                    .method("DELETE")
                    .header("Authorization", format!("Bearer {}:{}", tenant, outsider_uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(outsider_del.status(), StatusCode::FORBIDDEN);

        // 2. Team member CAN delete project (No Content 204)
        let member_del = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/projects/{}", project_id))
                    .method("DELETE")
                    .header("Authorization", format!("Bearer {}:{}", tenant, member_uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(member_del.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_character_crud_and_asset_tagging() {
        let (app, repo) = setup_app(true).await;
        let tenant = "tenant-char";
        let uid = "char-user";
        let now = chrono::Utc::now();

        repo.create_tenant(&crate::models::Tenant {
            id: tenant.into(),
            name: "Char Tenant".into(),
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        repo.create_membership(&crate::models::TenantMembership {
            id: "m-char-owner".into(),
            tenant_id: tenant.into(),
            firebase_uid: uid.into(),
            role: crate::models::Role::Owner,
            created_at: now,
            updated_at: now,
        }).await.unwrap();

        // 1. Create character
        let create_char_body = serde_json::json!({
            "name": "Donald Trump",
            "description": "90s cartoon anime aesthetic",
            "default_prompt_prefix": "Cartoon 90s anime style, Donald Trump"
        });
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/characters")
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(serde_json::to_vec(&create_char_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let char_json: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        let char_id = char_json["id"].as_str().unwrap();
        assert_eq!(char_json["name"], "Donald Trump");

        // 2. Add image asset with tags
        let add_image_body = serde_json::json!({
            "kind": "image",
            "name": "Anime Wind-Up Pose",
            "url": "/assets/trump_anime_ref.png",
            "tags": ["anime", "action", "suit", "windup"],
            "is_default": true
        });
        let res2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/characters/{}/assets", char_id))
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(serde_json::to_vec(&add_image_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::CREATED);
        let char_with_img: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(res2.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(char_with_img["assets"].as_array().unwrap().len(), 1);
        let img_asset_id = char_with_img["assets"][0]["id"].as_str().unwrap().to_string();

        // 3. Add audio asset with tags and transcript
        let add_audio_body = serde_json::json!({
            "kind": "audio",
            "name": "Pokemon Shout",
            "url": "/assets/trump_pokemon_audio.wav",
            "tags": ["shout", "reference-speech", "catchphrase"],
            "reference_text": "I choose you! Go!",
            "is_default": true
        });
        let res3 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/characters/{}/assets", char_id))
                    .method("POST")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(serde_json::to_vec(&add_audio_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res3.status(), StatusCode::CREATED);
        let char_with_both: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(res3.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(char_with_both["assets"].as_array().unwrap().len(), 2);

        // 4. Update asset tags
        let update_tags_body = serde_json::json!({
            "tags": ["anime", "action", "suit", "windup", "closeup"]
        });
        let res4 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/characters/{}/assets/{}", char_id, img_asset_id))
                    .method("PATCH")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .header("Content-Type", "application/json")
                    .body(Body::from(serde_json::to_vec(&update_tags_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res4.status(), StatusCode::OK);
        let char_updated: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(res4.into_body(), usize::MAX).await.unwrap()).unwrap();
        let updated_tags = char_updated["assets"][0]["tags"].as_array().unwrap();
        assert!(updated_tags.iter().any(|t| t.as_str() == Some("closeup")));

        // 5. Delete asset
        let res5 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/characters/{}/assets/{}", char_id, img_asset_id))
                    .method("DELETE")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res5.status(), StatusCode::OK);
        let char_after_del: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(res5.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(char_after_del["assets"].as_array().unwrap().len(), 1);

        // 6. Delete character
        let res6 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/characters/{}", char_id))
                    .method("DELETE")
                    .header("Authorization", format!("Bearer {}:{}", tenant, uid))
                    .header("X-RTI-Tenant-Id", tenant)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res6.status(), StatusCode::NO_CONTENT);
    }
}
