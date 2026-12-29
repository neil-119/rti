pub mod auth;
pub mod config;
pub mod control;
pub mod enclave;
pub mod gateway;
pub mod hardware;
pub mod inference;
pub mod integrations;
pub mod lan_server;
pub mod mcp_stdio;
pub mod model;
pub mod model_store;
pub mod runner_setup;
pub mod session_lifecycle;
pub mod state;
pub mod transport;
pub mod webrtc;

#[cfg(feature = "desktop")]
pub mod commands;

pub use mcp_stdio::run_mcp_stdio_cli;
pub use runner_setup::{
    bootstrap_session, download_model_core, ensure_bootstrap_models_from_env,
    install_model_family_core, logout_internal, run_cli, run_download_model_cli,
    run_install_model_cli, run_logout_cli, run_upload_cli, start_asset_server_standalone,
};
#[cfg(feature = "desktop")]
pub use runner_setup::{login_via_browser_internal, run_login_cli};
pub use state::{
    append_log, cleanup_session_data_under_guard, commit_staged_session, default_session_store,
    logout_state, AppState, FileSessionStore, KeyringSessionStore, LogAppHandle, SessionStore,
    StagedSessionCommit,
};

#[cfg(feature = "desktop")]
pub fn run() {
    use tauri::Manager;

    tauri::Builder::default()
        .manage(AppState::from_environment())
        .setup(|app| {
            let app_handle = app.handle().clone();
            let is_headless = std::env::args()
                .any(|arg| arg == "--headless" || arg == "-headless" || arg == "--no-gui");

            if is_headless {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
                println!("[RTI Runner] Running in HEADLESS mode (no UI window).");
                append_log(
                    Some(&app_handle),
                    "Runner initialized in HEADLESS mode (UI hidden).",
                );
            } else {
                append_log(Some(&app_handle), "Runner application initialized.");
                // Guarantee the window appears even if frontend JS fails to invoke show_main_window.
                let fallback_handle = app_handle.clone();
                tauri::async_runtime::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(2500)).await;
                    if let Some(window) = fallback_handle.get_webview_window("main") {
                        if !window.is_visible().unwrap_or(true) {
                            let _ = window.show();
                        }
                    }
                });
            }

            let state_ref = app.state::<AppState>();
            if state_ref
                .auto_unload_models
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                println!("[RTI Runner] Auto-unload models when not in use: ENABLED (VRAM will be freed immediately).");
                append_log(
                    Some(&app_handle),
                    "[Settings] Auto-unload models when not in use is ENABLED.",
                );
            } else {
                println!("[RTI Runner] Auto-unload models when not in use: DISABLED (Models remain hot in VRAM).");
                append_log(
                    Some(&app_handle),
                    "[Settings] Auto-unload models when not in use is DISABLED.",
                );
            }

            let app_ctrl = app_handle.clone();
            tauri::async_runtime::spawn(async move {
                let state = app_ctrl.state::<AppState>();
                let state_clone = state.inner();
                if let Some(provider) = &state_clone.token_provider {
                    let snapshot_res = state_clone
                        .lifecycle
                        .snapshot_active(|_epoch| async {
                            let t = state_clone.tenant_id.lock().await.clone();
                            let r = state_clone.runner_id.lock().await.clone();
                            Ok::<bool, String>(t.is_none() || r.is_none())
                        })
                        .await;

                    match snapshot_res {
                        Ok((startup_epoch, needs_bootstrap)) => {
                            if provider.is_authenticated().await {
                                if needs_bootstrap {
                                    if let Err(e) = ensure_bootstrap_models_from_env().await {
                                        append_log(
                                            Some(&app_ctrl),
                                            &format!("[Models Error] Automatic model bootstrap failed: {}", e),
                                        );
                                        return;
                                    }

                                    let expected_uid = provider.expected_uid().await;
                                    if let Err(e) = bootstrap_session(
                                        state_clone,
                                        provider,
                                        expected_uid.as_deref(),
                                        startup_epoch,
                                    )
                                    .await
                                    {
                                        append_log(
                                            Some(&app_ctrl),
                                            &format!("Bootstrap failed: {}", e),
                                        );
                                    }
                                }
                                match state_clone
                                    .lifecycle
                                    .activate_restored_session::<String>(startup_epoch)
                                    .await
                                {
                                    Ok((epoch, control_token)) => {
                                        append_log(
                                            Some(&app_ctrl),
                                            "Authenticated session detected. Starting control loops...",
                                        );
                                        runner_setup::start_control_loop_with_handle(
                                            state_clone,
                                            app_ctrl.clone(),
                                            control_token,
                                            epoch,
                                        )
                                        .await;
                                    }
                                    Err(e) => {
                                        append_log(
                                            Some(&app_ctrl),
                                            &format!("Restored session activation skipped: {}", e),
                                        );
                                    }
                                }
                            } else if is_headless {
                                append_log(
                                    Some(&app_ctrl),
                                    "[Auth] Headless mode: no stored session found. Initiating browser authentication...",
                                );
                                if let Err(e) = login_via_browser_internal(state_clone, Some(&app_ctrl)).await {
                                    append_log(
                                        Some(&app_ctrl),
                                        &format!("[Auth] Headless login failed: {}", e),
                                    );
                                }
                            } else {
                                append_log(
                                    Some(&app_ctrl),
                                    "No authenticated session. Waiting for user login.",
                                );
                            }
                        }
                        Err(e) => {
                            append_log(
                                Some(&app_ctrl),
                                &format!("Restored session activation skipped due to in-flight login: {}", e),
                            );
                        }
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::show_main_window,
            commands::status,
            commands::login_via_browser,
            commands::logout,
            commands::send_metadata,
            commands::set_runner_name,
            commands::get_working_dir,
            commands::set_working_dir,
            commands::reset_working_dir,
            commands::import_asset,
            commands::save_asset_bytes,
            commands::delete_asset,
            commands::list_assets,
            commands::get_logs,
            commands::get_system_info,
            commands::get_model_catalog,
            commands::get_auto_recommendations,
            commands::download_model,
            commands::get_auto_download_plan,
            commands::install_model_family,
            commands::get_auto_unload_models,
            commands::set_auto_unload_models,
            commands::get_ai_integrations,
            commands::install_ai_integration,
            commands::uninstall_ai_integration
        ])
        .run(tauri::generate_context!())
        .expect("RTI runner failed to start");
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::auth::{CredentialStore, FirebaseTokenProvider};
    use crate::config::RunnerConfig;
    use crate::state::{
        cleanup_session_data_under_guard, commit_staged_session, logout_state, AppState,
        FileSessionStore, MockSessionStore, SessionStore, StagedSessionCommit,
    };
    use crate::runner_setup::start_asset_server_standalone;

    #[test]
    fn test_standalone_asset_server_is_disabled() {
        start_asset_server_standalone();
        let listener = std::net::TcpListener::bind("127.0.0.1:13338");
        assert!(listener.is_ok(), "Port 13338 must not be bound");
    }

    #[tokio::test]
    async fn test_injected_store_pending_login_logout() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        let (lease, cancel) = state.lifecycle.begin_login().await;
        assert!(!cancel.cancelled());

        let logout_res = logout_state(&state).await;
        assert!(logout_res.is_ok());
        assert!(cancel.cancelled(), "Pending login token must be cancelled on logout");

        let state_commit = state.clone();
        let commit_res = state
            .lifecycle
            .commit_login(lease, |_ep| async move {
                let session_data = serde_json::json!({
                    "tenant_id": "tenant-stale",
                    "runner_id": "runner-stale",
                    "runner_name": "stale",
                    "owner_uid": "uid-stale",
                })
                .to_string();
                state_commit
                    .session_store
                    .save_session(&session_data)
                    .map_err(|e| format!("Save failed: {}", e))?;
                *state_commit.runner_id.lock().await = Some("runner-stale".to_string());
                Ok::<(), String>(())
            })
            .await;

        assert!(commit_res.is_err(), "Commit with stale lease must be rejected");
        assert_eq!(store.load_session().unwrap(), None);
        assert_eq!(*state.runner_id.lock().await, None);
    }

    #[tokio::test]
    async fn test_injected_store_old_cleanup_after_session_b() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        let (lease_a, _) = state.lifecycle.begin_login().await;
        let state_a = state.clone();
        let (_, control_a) = state
            .lifecycle
            .commit_login(lease_a, |_| async move {
                let s_data = serde_json::json!({
                    "tenant_id": "tenant-a",
                    "runner_id": "runner-a",
                    "runner_name": "Runner A",
                    "owner_uid": "uid-a",
                })
                .to_string();
                state_a
                    .session_store
                    .save_session(&s_data)
                    .map_err(|e| format!("Save failed: {}", e))?;
                *state_a.runner_id.lock().await = Some("runner-a".to_string());
                Ok::<(), String>(())
            })
            .await
            .unwrap();

        let run_epoch_a = lease_a.epoch;
        assert!(!control_a.cancelled());
        assert_eq!(*state.runner_id.lock().await, Some("runner-a".to_string()));

        let _ = logout_state(&state).await;
        let (lease_b, _) = state.lifecycle.begin_login().await;
        let state_b = state.clone();
        let (_, control_b) = state
            .lifecycle
            .commit_login(lease_b, |_| async move {
                let s_data = serde_json::json!({
                    "tenant_id": "tenant-b",
                    "runner_id": "runner-b",
                    "runner_name": "Runner B",
                    "owner_uid": "uid-b",
                })
                .to_string();
                state_b
                    .session_store
                    .save_session(&s_data)
                    .map_err(|e| format!("Save failed: {}", e))?;
                *state_b.runner_id.lock().await = Some("runner-b".to_string());
                Ok::<(), String>(())
            })
            .await
            .unwrap();

        assert!(control_a.cancelled());
        assert!(!control_b.cancelled());
        assert_eq!(*state.runner_id.lock().await, Some("runner-b".to_string()));

        let state_old = state.clone();
        let invalidate_res = state
            .lifecycle
            .conditional_invalidate(run_epoch_a, |_ep| async move {
                cleanup_session_data_under_guard(&state_old).await
            })
            .await;

        assert!(invalidate_res.is_err());
        assert_eq!(*state.runner_id.lock().await, Some("runner-b".to_string()));
        assert!(!control_b.cancelled());
        let stored_json = store.load_session().unwrap().unwrap();
        assert!(stored_json.contains("runner-b"));
    }

    #[tokio::test]
    async fn test_injected_session_store_save_failure_rolls_back_credentials() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "verified-id-token",
                "refresh_token": "verified-refresh-token",
                "user_id": "uid-rollback",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = RunnerConfig {
            backend_url: url::Url::parse("http://127.0.0.1:8080").unwrap(),
            tenant_id: None,
            runner_id: None,
            firebase_project_id: "test-proj".to_string(),
            firebase_auth_domain: "test.firebase.com".to_string(),
            firebase_api_key: "test-api-key".to_string(),
            poll_timeout_ms: 1000,
            stun_url: "stun:stun.cloudflare.com:3478".to_string(),
        };

        let mock_cred_store = Arc::new(crate::auth::MockCredentialStore::new(None));
        let token_url = format!("{}/token", mock_server.uri());
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_cred_store.clone()),
            Some(token_url),
        ));

        let session_store = Arc::new(MockSessionStore::new(None));
        session_store
            .fail_saves
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let state = AppState::new_with_store(Some(config.clone()), Some(provider.clone()), session_store.clone());

        let (lease, _) = state.lifecycle.begin_login().await;
        let staged = StagedSessionCommit {
            tenant_id: "tenant-rollback".to_string(),
            runner_id: "runner-rollback".to_string(),
            runner_name: "Runner Rollback".to_string(),
            owner_uid: "uid-rollback".to_string(),
            id_token: "verified-id-token".to_string(),
            refresh_token: "verified-refresh-token".to_string(),
        };

        let commit_res = commit_staged_session(&state, provider.clone(), lease, staged.clone()).await;

        assert!(commit_res.is_err());
        let err_text = commit_res.unwrap_err();
        assert!(
            err_text.contains("Failed to save session data"),
            "Error must reflect session save failure: {}",
            err_text
        );

        let stored_cred = mock_cred_store.load_credential().unwrap();
        assert_eq!(stored_cred, None);
        assert!(!provider.is_authenticated().await);

        assert_eq!(*state.tenant_id.lock().await, None);
        assert_eq!(*state.runner_id.lock().await, None);
        assert_ne!(*state.runner_name.lock().await, Some("Runner Rollback".to_string()));
        assert_eq!(*state.owner_uid.lock().await, None);
        assert_eq!(session_store.load_session().unwrap(), None);

        let (lease2, _) = state.lifecycle.begin_login().await;
        mock_cred_store.set_fail_clears(true);
        let commit_res_fail_clear = commit_staged_session(&state, provider.clone(), lease2, staged).await;
        assert!(commit_res_fail_clear.is_err());
        let fail_clear_err = commit_res_fail_clear.unwrap_err();
        assert!(fail_clear_err.contains("credential rollback also failed"));
        assert!(!provider.is_authenticated().await);
    }

    #[tokio::test]
    async fn test_stale_delayed_update_rejected_after_logout_or_new_login() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        let (lease_a, _) = state.lifecycle.begin_login().await;
        let state_a = state.clone();
        let _ = state
            .lifecycle
            .commit_login(lease_a, |_| async move {
                *state_a.runner_name.lock().await = Some("Name A".to_string());
                Ok::<(), String>(())
            })
            .await
            .unwrap();

        let staged_epoch = lease_a.epoch;
        let _ = logout_state(&state).await;
        let (lease_b, _) = state.lifecycle.begin_login().await;
        let state_b = state.clone();
        let _ = state
            .lifecycle
            .commit_login(lease_b, |_| async move {
                *state_b.runner_name.lock().await = Some("Name B".to_string());
                Ok::<(), String>(())
            })
            .await
            .unwrap();

        let state_delayed = state.clone();
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let executed_clone = executed.clone();

        let update_res = state
            .lifecycle
            .execute_guarded_update(staged_epoch, |_ep| async move {
                executed_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                *state_delayed.runner_name.lock().await = Some("Stale Overwrite".to_string());
                Ok::<(), String>(())
            })
            .await;

        assert!(update_res.is_err());
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(*state.runner_name.lock().await, Some("Name B".to_string()));
    }

    #[tokio::test]
    async fn test_restoration_raced_with_new_login_cannot_start_loops_under_new_epoch() {
        let store = Arc::new(MockSessionStore::new(Some("{}".to_string())));
        let state = AppState::new_with_store(None, None, store.clone());

        let startup_epoch = state.lifecycle.current_epoch().await;
        let (_lease_b, _cancel_b) = state.lifecycle.begin_login().await;
        let activation_res = state
            .lifecycle
            .activate_restored_session::<String>(startup_epoch)
            .await;
        assert!(activation_res.is_err());
    }

    #[test]
    fn test_file_session_store_roundtrip_and_clear() {
        let dir = std::env::temp_dir().join(format!("rti_sess_test_{}", uuid::Uuid::new_v4()));
        let file = dir.join("state").join("session.json");
        let store = FileSessionStore::new(&file);

        assert_eq!(store.load_session().unwrap(), None);
        store.save_session(r#"{"runner_id":"spark-1"}"#).unwrap();
        assert_eq!(store.load_session().unwrap().as_deref(), Some(r#"{"runner_id":"spark-1"}"#));
        store.clear_session().unwrap();
        assert_eq!(store.load_session().unwrap(), None);
        store.clear_session().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
